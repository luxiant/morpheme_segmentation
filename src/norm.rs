//! Piecewise monotonic normalization view ([`NormalizedView`]), table-driven Indic script
//! normalizer ([`IndicScriptNormalizer`], [`indic_normalize_view`]), and static phonetic
//! bit-vector orthographic syllabifier ([`orthographic_syllabify`]).
//!
//! Enables language normalizers (such as zero-width stripping, width folding, precomposed nukta
//! decomposition, two-part vowel composition, Malayalam old chillu contraction, or phonemic RTL
//! canonicalization) to transform text while projecting every resulting span back onto valid UTF-8
//! character boundaries in the original input string. Uses a zero-allocation `Cow::Borrowed` fast
//! path when no edit occurs.

use std::borrow::Cow;
use std::ops::Range;

use spacy_infra::error::{Result, SpacyError};

use crate::chunk::{ScriptChunker, ScriptGroup};
use crate::limits::SegmenterLimits;

// DD:F-3 — Project normalized byte ranges back to valid non-empty UTF-8 ranges in original text without whitespace injection.
// DD:DQ-10 — Provide Cow::Borrowed fast path and piecewise monotonic EditSegment reverse projection.
// DD:DQ-91 — Implement conservative IndicScriptNormalizer defaults, Malayalam chillu ordering, and static bit-vector orthographic_syllabify.
// DD:DQ-92 — Preserve Assamese, Meetei Mayek, Ol Chiki, Sindhi Perso-Arabic, and Kashmiri Perso-Arabic phonemic distinctions.
// DD:DQ-105 — Provide sd_normalize_view and ks_normalize_view dynamic chunk normalizers across Perso-Arabic and Devanagari spans.

/// Monotonic alignment record pairing a byte range in the original text with its normalized counterpart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditSegment {
    /// Half-open byte offset range (`start..end`) in the original text.
    pub orig_range: Range<usize>,
    /// Half-open byte offset range (`start..end`) in the normalized text.
    pub norm_range: Range<usize>,
}

impl EditSegment {
    /// Creates an [`EditSegment`] linking `orig_range` in original text to `norm_range` in normalized text.
    #[must_use]
    pub const fn new(orig_range: Range<usize>, norm_range: Range<usize>) -> Self {
        Self {
            orig_range,
            norm_range,
        }
    }
}

/// Normalized string view paired with a piecewise monotonic reverse byte-offset map.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::norm::{EditSegment, NormalizedView};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let fast = NormalizedView::identity("hello");
/// assert!(!fast.is_modified());
/// assert_eq!(fast.project_to_original(0..5)?, 0..5);
///
/// // Fullwidth "ＡＢ" (6 bytes) normalized to ASCII "AB" (2 bytes).
/// let view = NormalizedView::from_edits(
///     "ＡＢ",
///     String::from("AB"),
///     vec![EditSegment::new(0..3, 0..1), EditSegment::new(3..6, 1..2)],
/// )?;
/// assert!(view.is_modified());
/// assert_eq!(view.project_to_original(0..1)?, 0..3);
/// assert_eq!(view.project_to_original(1..2)?, 3..6);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct NormalizedView<'a> {
    original: &'a str,
    normalized: Cow<'a, str>,
    edits: Vec<EditSegment>,
}

impl<'a> NormalizedView<'a> {
    /// Constructs an unmodified zero-copy [`NormalizedView`] over `original` (`Cow::Borrowed`).
    #[must_use]
    pub const fn identity(original: &'a str) -> Self {
        Self {
            original,
            normalized: Cow::Borrowed(original),
            edits: Vec::new(),
        }
    }

    /// Constructs a [`NormalizedView`] from an explicit contiguous monotonic partition of `edits`.
    ///
    /// When `edits` is empty and `normalized == original`, automatically falls back to the
    /// `Cow::Borrowed` fast path.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `edits` does not form a contiguous, monotonic,
    /// UTF-8 boundary-aligned partition covering `0..original.len()` and `0..normalized.len()`.
    pub fn from_edits(
        original: &'a str,
        normalized: impl Into<String>,
        edits: Vec<EditSegment>,
    ) -> Result<Self> {
        let norm_string = normalized.into();
        if edits.is_empty() {
            if norm_string == original {
                return Ok(Self::identity(original));
            }
            return Err(SpacyError::InvalidInput(String::from(
                "NormalizedView::from_edits requires edit segments when normalized text differs from original",
            )));
        }

        let mut orig_cursor = 0usize;
        let mut norm_cursor = 0usize;
        for (idx, seg) in edits.iter().enumerate() {
            if seg.orig_range.start != orig_cursor || seg.norm_range.start != norm_cursor {
                return Err(SpacyError::InvalidInput(format!(
                    "edit[{idx}] start ({}, {}) does not match expected contiguous cursor ({orig_cursor}, {norm_cursor})",
                    seg.orig_range.start, seg.norm_range.start
                )));
            }
            if seg.orig_range.start > seg.orig_range.end
                || seg.norm_range.start > seg.norm_range.end
            {
                return Err(SpacyError::InvalidInput(format!(
                    "edit[{idx}] has inverted range bounds"
                )));
            }
            if seg.orig_range.end > original.len() || seg.norm_range.end > norm_string.len() {
                return Err(SpacyError::InvalidInput(format!(
                    "edit[{idx}] exceeds original or normalized byte length"
                )));
            }
            if !original.is_char_boundary(seg.orig_range.end)
                || !norm_string.is_char_boundary(seg.norm_range.end)
            {
                return Err(SpacyError::InvalidInput(format!(
                    "edit[{idx}] end ({}, {}) does not align with UTF-8 character boundaries",
                    seg.orig_range.end, seg.norm_range.end
                )));
            }
            orig_cursor = seg.orig_range.end;
            norm_cursor = seg.norm_range.end;
        }

        if orig_cursor != original.len() || norm_cursor != norm_string.len() {
            return Err(SpacyError::InvalidInput(format!(
                "edit partition ends at ({orig_cursor}, {norm_cursor}) instead of full lengths ({}, {})",
                original.len(),
                norm_string.len()
            )));
        }

        if norm_string == original {
            return Ok(Self::identity(original));
        }

        Ok(Self {
            original,
            normalized: Cow::Owned(norm_string),
            edits,
        })
    }

    /// Returns the unmodified original input string slice.
    #[must_use]
    pub const fn original(&self) -> &'a str {
        self.original
    }

    /// Returns the normalized string slice used during Stage 2 matching.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.normalized.as_ref()
    }

    /// Returns `true` if normalization altered the original string (`Cow::Owned`).
    #[must_use]
    pub const fn is_modified(&self) -> bool {
        matches!(self.normalized, Cow::Owned(_))
    }

    /// Returns the underlying monotonic [`EditSegment`] partition (`empty` on the fast path).
    #[must_use]
    pub fn edits(&self) -> &[EditSegment] {
        &self.edits
    }

    /// Projects a half-open byte range `norm_span` in [`Self::as_str`] back to a valid,
    /// UTF-8 character-aligned byte range in [`Self::original`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `norm_span` is inverted, out of bounds,
    /// misaligned with UTF-8 boundaries in the normalized string, or collapses to an empty
    /// original range when `norm_span` itself is non-empty.
    pub fn project_to_original(&self, norm_span: Range<usize>) -> Result<Range<usize>> {
        let norm_str = self.as_str();
        if norm_span.start > norm_span.end || norm_span.end > norm_str.len() {
            return Err(SpacyError::InvalidInput(format!(
                "normalized span ({}..{}) is out of bounds for normalized length {}",
                norm_span.start,
                norm_span.end,
                norm_str.len()
            )));
        }
        if !norm_str.is_char_boundary(norm_span.start) || !norm_str.is_char_boundary(norm_span.end)
        {
            return Err(SpacyError::InvalidInput(format!(
                "normalized span ({}..{}) is not aligned to UTF-8 character boundaries",
                norm_span.start, norm_span.end
            )));
        }

        if self.edits.is_empty() {
            return Ok(norm_span);
        }

        if norm_span.is_empty() {
            let pos = self.map_boundary(norm_span.start);
            return Ok(pos..pos);
        }

        let orig_start = self.map_boundary(norm_span.start);
        let orig_end = self.map_boundary(norm_span.end);
        if orig_start >= orig_end {
            return Err(SpacyError::InvalidInput(format!(
                "non-empty normalized span ({}..{}) collapsed to empty original span ({orig_start}..{orig_end})",
                norm_span.start, norm_span.end
            )));
        }
        Ok(orig_start..orig_end)
    }

    fn map_boundary(&self, norm_pos: usize) -> usize {
        let norm_len = self.as_str().len();
        if norm_pos == 0 {
            return 0;
        }
        if norm_pos >= norm_len {
            return self.original.len();
        }

        // Attach zero-length deletion segments (such as stripped combining diacritics)
        // to the preceding token boundary by selecting the last segment whose norm_range.end == norm_pos.
        let mut last_exact_end: Option<usize> = None;
        for seg in &self.edits {
            if seg.norm_range.end == norm_pos {
                last_exact_end = Some(seg.orig_range.end);
            } else if seg.norm_range.start > norm_pos {
                break;
            }
        }
        if let Some(orig_pos) = last_exact_end {
            return orig_pos;
        }

        // Otherwise norm_pos lies strictly inside a single segment (seg.norm_range.start < norm_pos < seg.norm_range.end).
        for seg in &self.edits {
            if seg.norm_range.start < norm_pos && norm_pos < seg.norm_range.end {
                let rel_norm = norm_pos - seg.norm_range.start;
                let orig_len = seg.orig_range.len();
                let norm_seg_len = seg.norm_range.len();

                if orig_len == norm_seg_len {
                    let direct = seg.orig_range.start + rel_norm;
                    if self.original.is_char_boundary(direct) {
                        return direct;
                    }
                }

                let approx = seg.orig_range.start + (rel_norm * orig_len) / norm_seg_len;
                return snap_char_boundary_within(
                    self.original,
                    approx,
                    seg.orig_range.start,
                    seg.orig_range.end,
                );
            }
        }

        self.original.len()
    }
}

fn snap_char_boundary_within(
    text: &str,
    target: usize,
    min_bound: usize,
    max_bound: usize,
) -> usize {
    let clamped = target.clamp(min_bound, max_bound);
    if text.is_char_boundary(clamped) && clamped > min_bound {
        return clamped;
    }
    let mut down = clamped;
    while down > min_bound && !text.is_char_boundary(down) {
        down -= 1;
    }
    if down > min_bound {
        return down;
    }
    let mut up = clamped + 1;
    while up < max_bound && !text.is_char_boundary(up) {
        up += 1;
    }
    up.min(max_bound)
}

// ---------------------------------------------------------------------------
// Indic Script Monotonic Normalization (L1)
// ---------------------------------------------------------------------------

/// Writing script profile governing [`indic_normalize_view`] and [`orthographic_syllabify`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndicScript {
    /// Devanagari (`U+0900..=U+097F`, used by Hindi, Marathi, Nepali, Sanskrit, Konkani, Maithili, Dogri, Bodo, and Devanagari orthographies of Sindhi and Kashmiri).
    Devanagari,
    /// Bengali (`U+0980..=U+09FF`, Bengali preset).
    Bengali,
    /// Assamese (`U+0980..=U+09FF`, preserving Assamese `ৰ` `U+09F0` and `ৱ` `U+09F1` by default).
    Assamese,
    /// Gurmukhi (`U+0A00..=U+0A7F`, Punjabi).
    Gurmukhi,
    /// Gujarati (`U+0A80..=U+0AFF`, Gujarati).
    Gujarati,
    /// Odia (`U+0B00..=U+0B7F`, Odia).
    Odia,
    /// Tamil (`U+0B80..=U+0BFF`, Tamil).
    Tamil,
    /// Telugu (`U+0C00..=U+0C7F`, Telugu).
    Telugu,
    /// Kannada (`U+0C80..=U+0CFF`, Kannada).
    Kannada,
    /// Malayalam (`U+0D00..=U+0D7F`, Malayalam).
    Malayalam,
    /// Ol Chiki (`U+1C50..=U+1C7F`, Santali).
    OlChiki,
    /// Meetei Mayek (`U+ABC0..=U+ABFF`, `U+AAE0..=U+AAFF`, Manipuri).
    MeeteiMayek,
    /// Perso-Arabic Sindhi preset preserving Swash Kaf (`U+06AA` `ڪ`) distinct from Keheh (`U+06A9` `ک`) and Sindhi implosive/aspirate letters.
    SindhiArabic,
    /// Perso-Arabic Kashmiri preset preserving Kashmiri Yeh (`U+0620` `ؠ`), Wavy Hamza Below (`U+065F` `ٟ`), and phonemic vowel marks.
    KashmiriArabic,
}

impl IndicScript {
    /// Returns the canonical lowercase identifier for this [`IndicScript`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Devanagari => "devanagari",
            Self::Bengali => "bengali",
            Self::Assamese => "assamese",
            Self::Gurmukhi => "gurmukhi",
            Self::Gujarati => "gujarati",
            Self::Odia => "odia",
            Self::Tamil => "tamil",
            Self::Telugu => "telugu",
            Self::Kannada => "kannada",
            Self::Malayalam => "malayalam",
            Self::OlChiki => "ol_chiki",
            Self::MeeteiMayek => "meetei_mayek",
            Self::SindhiArabic => "sindhi_arabic",
            Self::KashmiriArabic => "kashmiri_arabic",
        }
    }

    /// Returns the 128-codepoint coordinated Unicode block base (`U+0900`..`U+0D00`) for
    /// Brahmi-derived scripts, or `None` for non-coordinated scripts.
    #[must_use]
    pub const fn brahmi_block_base(self) -> Option<u32> {
        match self {
            Self::Devanagari => Some(0x0900),
            Self::Bengali | Self::Assamese => Some(0x0980),
            Self::Gurmukhi => Some(0x0A00),
            Self::Gujarati => Some(0x0A80),
            Self::Odia => Some(0x0B00),
            Self::Tamil => Some(0x0B80),
            Self::Telugu => Some(0x0C00),
            Self::Kannada => Some(0x0C80),
            Self::Malayalam => Some(0x0D00),
            Self::OlChiki | Self::MeeteiMayek | Self::SindhiArabic | Self::KashmiriArabic => None,
        }
    }

    /// Returns `true` if this script belongs to one of the nine coordinated Brahmi blocks.
    #[must_use]
    pub const fn is_brahmi(self) -> bool {
        self.brahmi_block_base().is_some()
    }

    /// Returns `true` if this script uses a right-to-left Perso-Arabic orthography.
    #[must_use]
    pub const fn is_rtl(self) -> bool {
        matches!(self, Self::SindhiArabic | Self::KashmiriArabic)
    }
}

/// Optional nasal-consonant and anusvara canonicalization mode for Brahmi scripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum IndicNasalMode {
    /// Leave nasal consonants, viramas, and anusvara marks unchanged.
    #[default]
    DoNothing,
    /// Fold homorganic `nasal + virama` sequences immediately preceding a homorganic plosive into `anusvara`.
    ToAnusvaaraStrict,
    /// Fold any coordinated `nasal + virama` sequence into `anusvara` regardless of the following character.
    ToAnusvaaraRelaxed,
    /// Expand `anusvara` immediately preceding a coordinated plosive into its homorganic `nasal + virama`.
    ToNasalConsonants,
}

/// Configuration options governing [`indic_normalize_view`] and [`IndicScriptNormalizer`].
///
/// All destructive or phoneme-merging flags default to `false` (and [`Self::nasals_mode`] defaults
/// to [`IndicNasalMode::DoNothing`]) so lexical contrasts in Assamese (`ৰ`/`ৱ`), Odia (`ଵ`/`ୱ`),
/// Malayalam chillus, and nukta-marked loanwords remain intact unless explicitly requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndicNormOptions {
    /// Strip script nukta marks (`offset 0x3C`) after decomposing precomposed nukta consonants.
    pub remove_nuktas: bool,
    /// Optional homorganic nasal / anusvara conversion mode for Brahmi scripts.
    pub nasals_mode: IndicNasalMode,
    /// Expand Malayalam atomic chillus (`U+0D7A..=U+0D7F`) into `consonant + virama` (`U+0D4D`).
    pub normalize_chillus: bool,
    /// Remap Assamese `ৰ` (`U+09F0`) to `র` (`U+09B0`) and `ৱ` (`U+09F1`) to `ব` (`U+09AC`) when normalizing [`IndicScript::Assamese`].
    pub remap_assamese_chars: bool,
    /// Fold Odia `ଵ` (`U+0B35`) and `ୱ` (`U+0B71`) to `ବ` (`U+0B2C`) when normalizing [`IndicScript::Odia`].
    pub canonicalize_oriya_va: bool,
    /// Fold Brahmi chandra vowels and candrabindu marks (`0x00`/`0x01` -> `0x02`, `0x0D` -> `0x0F`, `0x11` -> `0x13`, `0x45` -> `0x47`, `0x49` -> `0x4B`).
    pub normalize_chandras: bool,
    /// Expand Gurmukhi `addak + consonant` (`U+0A71 + C`) into geminated `C + U+0A4D + C`.
    pub canonicalize_gurmukhi_addak: bool,
    /// Fold Gurmukhi `tippi` (`U+0A70`) to `bindi` (`U+0A02`).
    pub canonicalize_gurmukhi_tippi: bool,
    /// Replace standalone Gurmukhi vowel carriers `iri` (`U+0A72`) and `ura` (`U+0A73`) with `ਇ` (`U+0A07`) and `ਉ` (`U+0A09`).
    pub replace_gurmukhi_vowel_bases: bool,
    /// Replace Malayalam geminated `റ്റ` (`U+0D31 U+0D4D U+0D31`) with `ट्ट`-equivalent `ट्ट` (`U+0D1F U+0D4D U+0D1F`).
    pub correct_malayalam_geminated_tta: bool,
}

impl Default for IndicNormOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl IndicNormOptions {
    /// Creates conservative default [`IndicNormOptions`] with all phoneme-merging flags disabled.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            remove_nuktas: false,
            nasals_mode: IndicNasalMode::DoNothing,
            normalize_chillus: false,
            remap_assamese_chars: false,
            canonicalize_oriya_va: false,
            normalize_chandras: false,
            canonicalize_gurmukhi_addak: false,
            canonicalize_gurmukhi_tippi: false,
            replace_gurmukhi_vowel_bases: false,
            correct_malayalam_geminated_tta: false,
        }
    }

    /// Configures whether script nukta marks are stripped after precomposed decomposition.
    #[must_use]
    pub const fn with_remove_nuktas(mut self, remove_nuktas: bool) -> Self {
        self.remove_nuktas = remove_nuktas;
        self
    }

    /// Configures the Brahmi nasal / anusvara canonicalization mode.
    #[must_use]
    pub const fn with_nasals_mode(mut self, nasals_mode: IndicNasalMode) -> Self {
        self.nasals_mode = nasals_mode;
        self
    }

    /// Configures whether Malayalam atomic chillus expand to `consonant + virama`.
    #[must_use]
    pub const fn with_normalize_chillus(mut self, normalize_chillus: bool) -> Self {
        self.normalize_chillus = normalize_chillus;
        self
    }

    /// Configures whether Assamese `ৰ`/`ৱ` remap to Bengali `র`/`ব` under [`IndicScript::Assamese`].
    #[must_use]
    pub const fn with_remap_assamese_chars(mut self, remap_assamese_chars: bool) -> Self {
        self.remap_assamese_chars = remap_assamese_chars;
        self
    }

    /// Configures whether Odia `ଵ`/`ୱ` fold to `ବ` under [`IndicScript::Odia`].
    #[must_use]
    pub const fn with_canonicalize_oriya_va(mut self, canonicalize_oriya_va: bool) -> Self {
        self.canonicalize_oriya_va = canonicalize_oriya_va;
        self
    }

    /// Configures whether Brahmi chandra vowels and candrabindu marks fold to standard vowels and anusvara.
    #[must_use]
    pub const fn with_normalize_chandras(mut self, normalize_chandras: bool) -> Self {
        self.normalize_chandras = normalize_chandras;
        self
    }

    /// Configures whether Gurmukhi `addak + C` expands to `C + virama + C`.
    #[must_use]
    pub const fn with_canonicalize_gurmukhi_addak(mut self, flag: bool) -> Self {
        self.canonicalize_gurmukhi_addak = flag;
        self
    }

    /// Configures whether Gurmukhi `tippi` (`U+0A70`) folds to `bindi` (`U+0A02`).
    #[must_use]
    pub const fn with_canonicalize_gurmukhi_tippi(mut self, flag: bool) -> Self {
        self.canonicalize_gurmukhi_tippi = flag;
        self
    }

    /// Configures whether standalone Gurmukhi `iri`/`ura` vowel bases map to `ਇ`/`ਉ`.
    #[must_use]
    pub const fn with_replace_gurmukhi_vowel_bases(mut self, flag: bool) -> Self {
        self.replace_gurmukhi_vowel_bases = flag;
        self
    }

    /// Configures whether Malayalam `റ്റ` maps to `ട്ട`.
    #[must_use]
    pub const fn with_correct_malayalam_geminated_tta(mut self, flag: bool) -> Self {
        self.correct_malayalam_geminated_tta = flag;
        self
    }
}

/// Reusable `Send + Sync` table-driven normalizer binding an [`IndicScript`] and [`IndicNormOptions`].
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::{IndicNormOptions, IndicScript, IndicScriptNormalizer};
///
/// let norm = IndicScriptNormalizer::new(IndicScript::Malayalam);
/// let view = norm.normalize_view("അവ\u{0D28}\u{0D4D}\u{200D}");
/// assert_eq!(view.as_str(), "അവൻ");
/// assert_eq!(view.project_to_original(6..9).unwrap(), 6..15);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndicScriptNormalizer {
    script: IndicScript,
    options: IndicNormOptions,
}

impl IndicScriptNormalizer {
    /// Creates an [`IndicScriptNormalizer`] for `script` with conservative [`IndicNormOptions::default`].
    #[must_use]
    pub const fn new(script: IndicScript) -> Self {
        Self {
            script,
            options: IndicNormOptions::new(),
        }
    }

    /// Creates an [`IndicScriptNormalizer`] for `script` with explicit `options`.
    #[must_use]
    pub const fn with_options(script: IndicScript, options: IndicNormOptions) -> Self {
        Self { script, options }
    }

    /// Returns the target [`IndicScript`].
    #[must_use]
    pub const fn script(&self) -> IndicScript {
        self.script
    }

    /// Returns the active [`IndicNormOptions`].
    #[must_use]
    pub const fn options(&self) -> &IndicNormOptions {
        &self.options
    }

    /// Normalizes `text` into a piecewise monotonic [`NormalizedView`].
    #[must_use]
    pub fn normalize_view<'a>(&self, text: &'a str) -> NormalizedView<'a> {
        indic_normalize_view(text, self.script, &self.options)
    }
}

/// Builds a piecewise monotonic [`NormalizedView`] over `text` for `script` and `opts`.
///
/// Corresponds to the script normalizers in `indicnlp.normalize.indic_normalize`, adapted to
/// preserve lossless reverse byte projection without Moses punctuation space expansion
/// (`'—' -> " - "`) or synthetic word-final vowel insertion. Unmodified inputs take the
/// zero-allocation `Cow::Borrowed` fast path.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::{IndicNormOptions, IndicScript, indic_normalize_view};
///
/// // Clean text borrows the original slice without allocation.
/// let clean = indic_normalize_view("नमस्ते दुनिया।", IndicScript::Devanagari, &IndicNormOptions::new());
/// assert!(!clean.is_modified());
///
/// // Malayalam pre-5.1 three-codepoint ZWJ chillu contracts to atomic U+0D7B before ZWJ removal.
/// let ml = indic_normalize_view("അവ\u{0D28}\u{0D4D}\u{200D}", IndicScript::Malayalam, &IndicNormOptions::new());
/// assert_eq!(ml.as_str(), "അവൻ");
/// assert_eq!(ml.project_to_original(0..9).unwrap(), 0..15);
/// ```
#[must_use]
pub fn indic_normalize_view<'a>(
    text: &'a str,
    script: IndicScript,
    opts: &IndicNormOptions,
) -> NormalizedView<'a> {
    if text.is_empty() {
        return NormalizedView::identity(text);
    }

    let mut state = PassState::new(text);

    match script {
        IndicScript::SindhiArabic => {
            state.apply(|s| pass_sindhi_arabic(s, opts));
        }
        IndicScript::KashmiriArabic => {
            state.apply(pass_kashmiri_arabic);
        }
        IndicScript::OlChiki | IndicScript::MeeteiMayek => {
            state.apply(pass_common_zero_width_and_spaces);
        }
        IndicScript::Malayalam => {
            // Contract pre-Unicode 5.1 3-codepoint chillus (9B -> 3B) strictly before ZWJ removal.
            state.apply(pass_malayalam_old_chillus);
            if opts.normalize_chillus {
                state.apply(pass_malayalam_expand_chillus);
            }
            state.apply(pass_common_zero_width_and_spaces);
            apply_brahmi_base_passes(&mut state, 0x0D00, opts);
            state.apply(|s| pass_malayalam_post(s, opts));
        }
        IndicScript::Gurmukhi => {
            if opts.canonicalize_gurmukhi_addak {
                state.apply(pass_gurmukhi_addak);
            }
            if opts.canonicalize_gurmukhi_tippi {
                state.apply(pass_gurmukhi_tippi);
            }
            state.apply(|s| pass_gurmukhi_vowels(s, opts.replace_gurmukhi_vowel_bases));
            state.apply(pass_common_zero_width_and_spaces);
            apply_brahmi_base_passes(&mut state, 0x0A00, opts);
            state.apply(|s| pass_gurmukhi_post(s, opts));
        }
        IndicScript::Devanagari => {
            state.apply(pass_common_zero_width_and_spaces);
            apply_brahmi_base_passes(&mut state, 0x0900, opts);
            state.apply(|s| pass_devanagari_post(s, opts));
        }
        IndicScript::Bengali => {
            state.apply(pass_common_zero_width_and_spaces);
            apply_brahmi_base_passes(&mut state, 0x0980, opts);
            state.apply(|s| pass_bengali_assamese_post(s, false, opts));
        }
        IndicScript::Assamese => {
            state.apply(pass_common_zero_width_and_spaces);
            apply_brahmi_base_passes(&mut state, 0x0980, opts);
            state.apply(|s| pass_bengali_assamese_post(s, opts.remap_assamese_chars, opts));
        }
        IndicScript::Gujarati => {
            state.apply(pass_common_zero_width_and_spaces);
            apply_brahmi_base_passes(&mut state, 0x0A80, opts);
            state.apply(|s| pass_gujarati_post(s, opts));
        }
        IndicScript::Odia => {
            state.apply(pass_common_zero_width_and_spaces);
            apply_brahmi_base_passes(&mut state, 0x0B00, opts);
            state.apply(|s| pass_odia_post(s, opts));
        }
        IndicScript::Tamil => {
            state.apply(pass_common_zero_width_and_spaces);
            apply_brahmi_base_passes(&mut state, 0x0B80, opts);
            state.apply(pass_tamil_post);
        }
        IndicScript::Telugu => {
            state.apply(pass_common_zero_width_and_spaces);
            apply_brahmi_base_passes(&mut state, 0x0C00, opts);
            state.apply(|s| pass_telugu_post(s, opts));
        }
        IndicScript::Kannada => {
            state.apply(pass_common_zero_width_and_spaces);
            apply_brahmi_base_passes(&mut state, 0x0C80, opts);
            state.apply(|s| pass_kannada_post(s, opts));
        }
    }

    state.finish()
}

/// Builds a piecewise monotonic [`NormalizedView`] over Sindhi (`sd`) text spanning Perso-Arabic
/// and Devanagari chunks using default [`IndicNormOptions`].
///
/// Partitions `text` with [`ScriptChunker`], applying [`IndicScript::SindhiArabic`] (preserving
/// Swash Kaf `ڪ` `U+06AA` distinct from Keheh `ک` `U+06A9`, Sindhi implosives `ٻ/ڄ/ڏ/ڳ`, and word
/// signs `۽`/`۾`) to Perso-Arabic chunks and [`IndicScript::Devanagari`] to Devanagari chunks
/// without injecting whitespace. Unmodified inputs take the zero-allocation `Cow::Borrowed` fast
/// path.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `text` exceeds `limits.max_input_bytes`.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::SegmenterLimits;
/// use morpheme_segmentation::norm::sd_normalize_view;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let limits = SegmenterLimits::new();
/// let clean = sd_normalize_view("سنڌي ڪتاب ۽ हिन्दी पुस्तक।", &limits)?;
/// assert!(!clean.is_modified());
///
/// let mixed = sd_normalize_view("كِتَـاب کير۔ हिन्दी|", &limits)?;
/// assert_eq!(mixed.as_str(), "ڪتاب کير۔ हिन्दी।");
/// # Ok(())
/// # }
/// ```
pub fn sd_normalize_view<'a>(
    text: &'a str,
    limits: &SegmenterLimits,
) -> Result<NormalizedView<'a>> {
    sd_normalize_view_with_options(text, &IndicNormOptions::new(), limits)
}

/// Builds a piecewise monotonic [`NormalizedView`] over Sindhi (`sd`) text spanning Perso-Arabic
/// and Devanagari chunks with explicit [`IndicNormOptions`].
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `text` exceeds `limits.max_input_bytes`.
pub fn sd_normalize_view_with_options<'a>(
    text: &'a str,
    opts: &IndicNormOptions,
    limits: &SegmenterLimits,
) -> Result<NormalizedView<'a>> {
    normalize_dual_rtl_devanagari_view(text, IndicScript::SindhiArabic, opts, limits)
}

/// Builds a piecewise monotonic [`NormalizedView`] over Kashmiri (`ks`) text spanning Perso-Arabic
/// and Devanagari chunks using default [`IndicNormOptions`].
///
/// Partitions `text` with [`ScriptChunker`], applying [`IndicScript::KashmiriArabic`] (preserving
/// Kashmiri Yeh `ؠ` `U+0620`, Wavy Hamza Below `ٟ` `U+065F`, and phonemic vowel diacritics) to
/// Perso-Arabic chunks and [`IndicScript::Devanagari`] to Devanagari chunks without injecting
/// whitespace. Unmodified inputs take the zero-allocation `Cow::Borrowed` fast path.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `text` exceeds `limits.max_input_bytes`.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::SegmenterLimits;
/// use morpheme_segmentation::norm::ks_normalize_view;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let limits = SegmenterLimits::new();
/// let clean = ks_normalize_view("کٲشُر کِتابؠ कॉशुर।", &limits)?;
/// assert!(!clean.is_modified());
///
/// let mixed = ks_normalize_view("كٲشُر كِتـابؠ۔ कॉशुर|", &limits)?;
/// assert_eq!(mixed.as_str(), "کٲشُر کِتابؠ۔ कॉशुर।");
/// # Ok(())
/// # }
/// ```
pub fn ks_normalize_view<'a>(
    text: &'a str,
    limits: &SegmenterLimits,
) -> Result<NormalizedView<'a>> {
    ks_normalize_view_with_options(text, &IndicNormOptions::new(), limits)
}

/// Builds a piecewise monotonic [`NormalizedView`] over Kashmiri (`ks`) text spanning Perso-Arabic
/// and Devanagari chunks with explicit [`IndicNormOptions`].
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `text` exceeds `limits.max_input_bytes`.
pub fn ks_normalize_view_with_options<'a>(
    text: &'a str,
    opts: &IndicNormOptions,
    limits: &SegmenterLimits,
) -> Result<NormalizedView<'a>> {
    normalize_dual_rtl_devanagari_view(text, IndicScript::KashmiriArabic, opts, limits)
}

fn select_dual_chunk_script(chunk: &str, primary_rtl: IndicScript) -> IndicScript {
    for ch in chunk.chars() {
        match ScriptChunker::classify_char(ch) {
            ScriptGroup::Devanagari => return IndicScript::Devanagari,
            ScriptGroup::Arabic => return primary_rtl,
            _ => {}
        }
    }
    primary_rtl
}

fn normalize_dual_rtl_devanagari_view<'a>(
    text: &'a str,
    primary_rtl: IndicScript,
    opts: &IndicNormOptions,
    limits: &SegmenterLimits,
) -> Result<NormalizedView<'a>> {
    limits.validate_input_len(text)?;
    if text.is_empty() {
        return Ok(NormalizedView::identity(text));
    }

    let chunks = ScriptChunker::new().chunk(text);
    if chunks.len() == 1 {
        let script = select_dual_chunk_script(text, primary_rtl);
        return Ok(indic_normalize_view(text, script, opts));
    }

    let mut sub_views: Vec<(Range<usize>, NormalizedView<'a>)> = Vec::with_capacity(chunks.len());
    let mut any_modified = false;
    for range in chunks {
        let chunk_str = &text[range.clone()];
        let script = select_dual_chunk_script(chunk_str, primary_rtl);
        let sub = indic_normalize_view(chunk_str, script, opts);
        if sub.is_modified() {
            any_modified = true;
        }
        sub_views.push((range, sub));
    }

    if !any_modified {
        return Ok(NormalizedView::identity(text));
    }

    let mut combined_norm = String::with_capacity(text.len());
    let mut combined_edits = Vec::new();
    for (range, sub) in sub_views {
        let orig_base = range.start;
        let norm_base = combined_norm.len();
        if sub.is_modified() {
            combined_norm.push_str(sub.as_str());
            for seg in sub.edits() {
                combined_edits.push(EditSegment::new(
                    (orig_base + seg.orig_range.start)..(orig_base + seg.orig_range.end),
                    (norm_base + seg.norm_range.start)..(norm_base + seg.norm_range.end),
                ));
            }
        } else {
            let chunk_str = &text[range.clone()];
            combined_norm.push_str(chunk_str);
            combined_edits.push(EditSegment::new(
                range,
                norm_base..(norm_base + chunk_str.len()),
            ));
        }
    }

    NormalizedView::from_edits(text, combined_norm, combined_edits)
}

struct PassOutput {
    text: String,
    edits: Vec<EditSegment>,
}

struct PassState<'a> {
    original: &'a str,
    current: Option<PassOutput>,
}

impl<'a> PassState<'a> {
    const fn new(original: &'a str) -> Self {
        Self {
            original,
            current: None,
        }
    }

    fn apply(&mut self, pass_fn: impl FnOnce(&str) -> Option<PassOutput>) {
        let input = match &self.current {
            Some(cur) => cur.text.as_str(),
            None => self.original,
        };
        if let Some(next) = pass_fn(input) {
            self.current = Some(match self.current.take() {
                None => next,
                Some(prev) => PassOutput {
                    text: next.text,
                    edits: compose_edit_partitions(&prev.edits, &next.edits),
                },
            });
        }
    }

    fn finish(self) -> NormalizedView<'a> {
        match self.current {
            None => NormalizedView::identity(self.original),
            Some(cur) => {
                if cur.text == self.original || cur.edits.is_empty() {
                    return NormalizedView::identity(self.original);
                }
                debug_assert!(
                    NormalizedView::from_edits(self.original, cur.text.clone(), cur.edits.clone())
                        .is_ok()
                );
                NormalizedView {
                    original: self.original,
                    normalized: Cow::Owned(cur.text),
                    edits: cur.edits,
                }
            }
        }
    }
}

fn compose_edit_partitions(e1: &[EditSegment], e2: &[EditSegment]) -> Vec<EditSegment> {
    let mut out = Vec::with_capacity(e1.len().max(e2.len()));
    let mut i1 = 0usize;
    let mut i2 = 0usize;
    let mut orig_pos = 0usize;
    let mut out_pos = 0usize;

    while i1 < e1.len() || i2 < e2.len() {
        if i1 < e1.len() && e1[i1].norm_range.is_empty() {
            let r0 = e1[i1].orig_range.clone();
            orig_pos = r0.end;
            if !r0.is_empty() {
                out.push(EditSegment::new(r0, out_pos..out_pos));
            }
            i1 += 1;
            continue;
        }
        if i2 < e2.len() && e2[i2].orig_range.is_empty() {
            let r2 = e2[i2].norm_range.clone();
            out_pos = r2.end;
            if !r2.is_empty() {
                out.push(EditSegment::new(orig_pos..orig_pos, r2));
            }
            i2 += 1;
            continue;
        }
        if i1 >= e1.len() || i2 >= e2.len() {
            break;
        }

        let block_orig_start = orig_pos;
        let block_out_start = out_pos;
        let mut mid_1 = e1[i1].norm_range.end;
        let mut orig_1 = e1[i1].orig_range.end;
        i1 += 1;
        let mut mid_2 = e2[i2].orig_range.end;
        let mut out_2 = e2[i2].norm_range.end;
        i2 += 1;

        while mid_1 != mid_2 {
            if mid_1 < mid_2 {
                if i1 >= e1.len() {
                    break;
                }
                orig_1 = e1[i1].orig_range.end;
                mid_1 = e1[i1].norm_range.end;
                i1 += 1;
            } else {
                if i2 >= e2.len() {
                    break;
                }
                mid_2 = e2[i2].orig_range.end;
                out_2 = e2[i2].norm_range.end;
                i2 += 1;
            }
        }

        orig_pos = orig_1;
        out_pos = out_2;
        if block_orig_start < orig_pos || block_out_start < out_pos {
            out.push(EditSegment::new(
                block_orig_start..orig_pos,
                block_out_start..out_pos,
            ));
        }
    }

    out
}

struct PassBuilder {
    norm: String,
    edits: Vec<EditSegment>,
    modified: bool,
}

impl PassBuilder {
    fn with_capacity(byte_cap: usize) -> Self {
        Self {
            norm: String::with_capacity(byte_cap),
            edits: Vec::new(),
            modified: false,
        }
    }

    fn push_same(&mut self, orig_start: usize, ch: char) {
        let len = ch.len_utf8();
        let norm_start = self.norm.len();
        self.norm.push(ch);
        self.edits.push(EditSegment::new(
            orig_start..(orig_start + len),
            norm_start..(norm_start + len),
        ));
    }

    fn push_delete(&mut self, orig_range: Range<usize>) {
        let norm_pos = self.norm.len();
        self.edits
            .push(EditSegment::new(orig_range, norm_pos..norm_pos));
        self.modified = true;
    }

    fn push_replace_char(&mut self, orig_range: Range<usize>, replacement: char) {
        let norm_start = self.norm.len();
        self.norm.push(replacement);
        self.edits
            .push(EditSegment::new(orig_range, norm_start..self.norm.len()));
        self.modified = true;
    }

    fn push_replace_str(&mut self, orig_range: Range<usize>, replacement: &str) {
        let norm_start = self.norm.len();
        self.norm.push_str(replacement);
        self.edits
            .push(EditSegment::new(orig_range, norm_start..self.norm.len()));
        self.modified = true;
    }

    fn finish(self) -> Option<PassOutput> {
        if self.modified {
            Some(PassOutput {
                text: self.norm,
                edits: self.edits,
            })
        } else {
            None
        }
    }
}

const fn is_common_zero_width_delete(ch: char) -> bool {
    matches!(
        ch,
        '\u{FEFF}' | '\u{FFFE}' | '\u{2060}' | '\u{00AD}' | '\u{200C}' | '\u{200D}'
    )
}

const fn is_space_equivalent(ch: char) -> bool {
    matches!(ch, '\u{200B}' | '\u{00A0}')
}

fn pass_common_zero_width_and_spaces(input: &str) -> Option<PassOutput> {
    if !input
        .chars()
        .any(|c| is_common_zero_width_delete(c) || is_space_equivalent(c))
    {
        return None;
    }
    let mut b = PassBuilder::with_capacity(input.len());
    for (idx, ch) in input.char_indices() {
        let end = idx + ch.len_utf8();
        if is_common_zero_width_delete(ch) {
            b.push_delete(idx..end);
        } else if is_space_equivalent(ch) {
            b.push_replace_char(idx..end, ' ');
        } else {
            b.push_same(idx, ch);
        }
    }
    b.finish()
}

const fn offset_in_block(ch: char, base: u32) -> Option<u32> {
    let code = ch as u32;
    if code >= base && code < base + 0x80 {
        Some(code - base)
    } else {
        None
    }
}

const fn block_char(base: u32, offset: u32) -> Option<char> {
    char::from_u32(base + offset)
}

fn apply_brahmi_base_passes(state: &mut PassState<'_>, base: u32, opts: &IndicNormOptions) {
    if opts.normalize_chandras {
        state.apply(|s| pass_brahmi_chandras(s, base));
    }
    match opts.nasals_mode {
        IndicNasalMode::DoNothing => {}
        IndicNasalMode::ToAnusvaaraStrict => {
            state.apply(|s| pass_nasals_to_anusvaara(s, base, true))
        }
        IndicNasalMode::ToAnusvaaraRelaxed => {
            state.apply(|s| pass_nasals_to_anusvaara(s, base, false));
        }
        IndicNasalMode::ToNasalConsonants => {
            state.apply(|s| pass_anusvaara_to_nasal_consonants(s, base));
        }
    }
}

fn pass_brahmi_chandras(input: &str, base: u32) -> Option<PassOutput> {
    let map_offset = |off: u32| -> Option<u32> {
        match off {
            0x00 | 0x01 => Some(0x02),
            0x0D => Some(0x0F),
            0x11 => Some(0x13),
            0x45 => Some(0x47),
            0x49 => Some(0x4B),
            _ => None,
        }
    };
    if !input
        .chars()
        .any(|c| offset_in_block(c, base).and_then(map_offset).is_some())
    {
        return None;
    }
    let mut b = PassBuilder::with_capacity(input.len());
    for (idx, ch) in input.char_indices() {
        if let Some(target_off) = offset_in_block(ch, base).and_then(map_offset)
            && let Some(repl) = block_char(base, target_off)
        {
            b.push_replace_char(idx..(idx + ch.len_utf8()), repl);
        } else {
            b.push_same(idx, ch);
        }
    }
    b.finish()
}

const fn is_homorganic_nasal_pair(nasal_off: u32, plosive_off: u32) -> bool {
    matches!(
        (nasal_off, plosive_off),
        (0x19, 0x15..=0x18)
            | (0x1E, 0x1A..=0x1D)
            | (0x23, 0x1F..=0x22)
            | (0x28 | 0x29, 0x24..=0x27)
            | (0x2E, 0x2A..=0x2D)
    )
}

const fn is_coordinated_nasal_offset(off: u32) -> bool {
    matches!(off, 0x19 | 0x1E | 0x23 | 0x28 | 0x29 | 0x2E)
}

const fn homorganic_nasal_for_plosive(plosive_off: u32) -> Option<u32> {
    match plosive_off {
        0x15..=0x18 => Some(0x19),
        0x1A..=0x1D => Some(0x1E),
        0x1F..=0x22 => Some(0x23),
        0x24..=0x27 => Some(0x28),
        0x2A..=0x2D => Some(0x2E),
        _ => None,
    }
}

fn pass_nasals_to_anusvaara(input: &str, base: u32, strict: bool) -> Option<PassOutput> {
    let anusvaara = block_char(base, 0x02)?;
    let halant = block_char(base, 0x4D)?;
    if !input.contains(halant) {
        return None;
    }

    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len());
    let mut i = 0usize;
    while i < chars.len() {
        let (idx, ch) = chars[i];
        if i + 1 < chars.len()
            && chars[i + 1].1 == halant
            && let Some(nasal_off) = offset_in_block(ch, base)
            && is_coordinated_nasal_offset(nasal_off)
        {
            let matches_context = if strict {
                i + 2 < chars.len()
                    && offset_in_block(chars[i + 2].1, base)
                        .is_some_and(|p_off| is_homorganic_nasal_pair(nasal_off, p_off))
            } else {
                true
            };
            if matches_context {
                let end = chars[i + 1].0 + halant.len_utf8();
                b.push_replace_char(idx..end, anusvaara);
                i += 2;
                continue;
            }
        }
        b.push_same(idx, ch);
        i += 1;
    }
    b.finish()
}

fn pass_anusvaara_to_nasal_consonants(input: &str, base: u32) -> Option<PassOutput> {
    let anusvaara = block_char(base, 0x02)?;
    let halant = block_char(base, 0x4D)?;
    if !input.contains(anusvaara) {
        return None;
    }

    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len() + 8);
    let mut buf = [0u8; 8];
    for i in 0..chars.len() {
        let (idx, ch) = chars[i];
        if ch == anusvaara
            && i + 1 < chars.len()
            && let Some(p_off) = offset_in_block(chars[i + 1].1, base)
            && let Some(nasal_off) = homorganic_nasal_for_plosive(p_off)
            && let Some(nasal_ch) = block_char(base, nasal_off)
        {
            let n_len = nasal_ch.encode_utf8(&mut buf).len();
            let h_len = halant.encode_utf8(&mut buf[n_len..]).len();
            if let Ok(rep) = std::str::from_utf8(&buf[..(n_len + h_len)]) {
                b.push_replace_str(idx..(idx + ch.len_utf8()), rep);
                continue;
            }
        }
        b.push_same(idx, ch);
    }
    b.finish()
}

fn push_decomposed_nukta(
    b: &mut PassBuilder,
    orig_range: Range<usize>,
    base_consonant: char,
    nukta: char,
    remove_nuktas: bool,
) {
    if remove_nuktas {
        b.push_replace_char(orig_range, base_consonant);
    } else {
        let mut pair = [0u8; 8];
        let c_len = base_consonant.encode_utf8(&mut pair).len();
        let n_len = nukta.encode_utf8(&mut pair[c_len..]).len();
        if let Ok(s) = std::str::from_utf8(&pair[..(c_len + n_len)]) {
            b.push_replace_str(orig_range, s);
        }
    }
}

fn pass_devanagari_post(input: &str, opts: &IndicNormOptions) -> Option<PassOutput> {
    let mut b = PassBuilder::with_capacity(input.len());
    let mut prev_in_block = false;

    for (idx, ch) in input.char_indices() {
        let end = idx + ch.len_utf8();
        if ch == '\u{0972}' {
            b.push_replace_char(idx..end, '\u{090F}');
            prev_in_block = true;
            continue;
        }
        if let Some(base_c) = match ch {
            '\u{0929}' => Some('\u{0928}'),
            '\u{0931}' => Some('\u{0930}'),
            '\u{0934}' => Some('\u{0933}'),
            '\u{0958}' => Some('\u{0915}'),
            '\u{0959}' => Some('\u{0916}'),
            '\u{095A}' => Some('\u{0917}'),
            '\u{095B}' => Some('\u{091C}'),
            '\u{095C}' => Some('\u{0921}'),
            '\u{095D}' => Some('\u{0922}'),
            '\u{095E}' => Some('\u{092B}'),
            '\u{095F}' => Some('\u{092F}'),
            _ => None,
        } {
            push_decomposed_nukta(&mut b, idx..end, base_c, '\u{093C}', opts.remove_nuktas);
            prev_in_block = true;
            continue;
        }
        if opts.remove_nuktas && ch == '\u{093C}' {
            b.push_delete(idx..end);
            continue;
        }
        if ch == '|' {
            b.push_replace_char(idx..end, '\u{0964}');
            prev_in_block = true;
            continue;
        }
        if ch == ':' && prev_in_block {
            b.push_replace_char(idx..end, '\u{0903}');
            prev_in_block = false;
            continue;
        }
        b.push_same(idx, ch);
        prev_in_block = matches!(ch, '\u{0900}'..='\u{097F}');
    }
    b.finish()
}

fn pass_bengali_assamese_post(
    input: &str,
    remap_assamese: bool,
    opts: &IndicNormOptions,
) -> Option<PassOutput> {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len());
    let mut prev_in_block = false;
    let mut i = 0usize;

    while i < chars.len() {
        let (idx, ch) = chars[i];
        let end = idx + ch.len_utf8();

        // Two-part dependent vowels: ে + া -> ো, ে + ৗ -> ৌ.
        if ch == '\u{09C7}' && i + 1 < chars.len() {
            let (next_idx, next_ch) = chars[i + 1];
            if matches!(next_ch, '\u{09BE}' | '\u{09D7}') {
                let composed = if next_ch == '\u{09BE}' {
                    '\u{09CB}'
                } else {
                    '\u{09CC}'
                };
                b.push_replace_char(idx..(next_idx + next_ch.len_utf8()), composed);
                prev_in_block = true;
                i += 2;
                continue;
            }
        }

        if let Some(base_c) = match ch {
            '\u{09DC}' => Some('\u{09A1}'),
            '\u{09DD}' => Some('\u{09A2}'),
            '\u{09DF}' => Some('\u{09AF}'),
            _ => None,
        } {
            push_decomposed_nukta(&mut b, idx..end, base_c, '\u{09BC}', opts.remove_nuktas);
            prev_in_block = true;
            i += 1;
            continue;
        }

        if opts.remove_nuktas && ch == '\u{09BC}' {
            b.push_delete(idx..end);
            i += 1;
            continue;
        }

        if remap_assamese && matches!(ch, '\u{09F0}' | '\u{09F1}') {
            let repl = if ch == '\u{09F0}' {
                '\u{09B0}'
            } else {
                '\u{09AC}'
            };
            b.push_replace_char(idx..end, repl);
            prev_in_block = true;
            i += 1;
            continue;
        }

        if matches!(ch, '\u{09E4}' | '|' | '\u{09F7}') {
            b.push_replace_char(idx..end, '\u{0964}');
            prev_in_block = false;
            i += 1;
            continue;
        }

        if ch == '\u{09E5}' {
            b.push_replace_char(idx..end, '\u{0965}');
            prev_in_block = false;
            i += 1;
            continue;
        }

        if ch == ':' && prev_in_block {
            b.push_replace_char(idx..end, '\u{0983}');
            prev_in_block = false;
            i += 1;
            continue;
        }

        b.push_same(idx, ch);
        prev_in_block = matches!(ch, '\u{0980}'..='\u{09FF}');
        i += 1;
    }
    b.finish()
}

fn pass_gurmukhi_addak(input: &str) -> Option<PassOutput> {
    if !input.contains('\u{0A71}') {
        return None;
    }
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len() + 8);
    let mut buf = [0u8; 12];
    let mut i = 0usize;
    while i < chars.len() {
        let (idx, ch) = chars[i];
        if ch == '\u{0A71}' && i + 1 < chars.len() {
            let (next_idx, next_ch) = chars[i + 1];
            if !next_ch.is_whitespace() {
                let l1 = next_ch.encode_utf8(&mut buf).len();
                let l2 = '\u{0A4D}'.encode_utf8(&mut buf[l1..]).len();
                let l3 = next_ch.encode_utf8(&mut buf[(l1 + l2)..]).len();
                if let Ok(rep) = std::str::from_utf8(&buf[..(l1 + l2 + l3)]) {
                    b.push_replace_str(idx..(next_idx + next_ch.len_utf8()), rep);
                    i += 2;
                    continue;
                }
            }
        }
        b.push_same(idx, ch);
        i += 1;
    }
    b.finish()
}

fn pass_gurmukhi_tippi(input: &str) -> Option<PassOutput> {
    if !input.contains('\u{0A70}') {
        return None;
    }
    let mut b = PassBuilder::with_capacity(input.len());
    for (idx, ch) in input.char_indices() {
        if ch == '\u{0A70}' {
            b.push_replace_char(idx..(idx + ch.len_utf8()), '\u{0A02}');
        } else {
            b.push_same(idx, ch);
        }
    }
    b.finish()
}

fn pass_gurmukhi_vowels(input: &str, replace_bases: bool) -> Option<PassOutput> {
    if !input
        .chars()
        .any(|c| matches!(c, '\u{0A05}' | '\u{0A72}' | '\u{0A73}'))
    {
        return None;
    }
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len());
    let mut i = 0usize;
    while i < chars.len() {
        let (idx, ch) = chars[i];
        if i + 1 < chars.len() {
            let (next_idx, next_ch) = chars[i + 1];
            let composed = match (ch, next_ch) {
                ('\u{0A05}', '\u{0A3E}') => Some('\u{0A06}'),
                ('\u{0A72}', '\u{0A3F}') => Some('\u{0A07}'),
                ('\u{0A72}', '\u{0A40}') => Some('\u{0A08}'),
                ('\u{0A73}', '\u{0A41}') => Some('\u{0A09}'),
                ('\u{0A73}', '\u{0A42}') => Some('\u{0A0A}'),
                ('\u{0A72}', '\u{0A47}') => Some('\u{0A0F}'),
                ('\u{0A05}', '\u{0A48}') => Some('\u{0A10}'),
                ('\u{0A73}', '\u{0A4B}') => Some('\u{0A13}'),
                ('\u{0A05}', '\u{0A4C}') => Some('\u{0A14}'),
                _ => None,
            };
            if let Some(target) = composed {
                b.push_replace_char(idx..(next_idx + next_ch.len_utf8()), target);
                i += 2;
                continue;
            }
        }
        if replace_bases && matches!(ch, '\u{0A72}' | '\u{0A73}') {
            let repl = if ch == '\u{0A72}' {
                '\u{0A07}'
            } else {
                '\u{0A09}'
            };
            b.push_replace_char(idx..(idx + ch.len_utf8()), repl);
            i += 1;
            continue;
        }
        b.push_same(idx, ch);
        i += 1;
    }
    b.finish()
}

fn pass_gurmukhi_post(input: &str, opts: &IndicNormOptions) -> Option<PassOutput> {
    let mut b = PassBuilder::with_capacity(input.len());
    let mut prev_in_block = false;

    for (idx, ch) in input.char_indices() {
        let end = idx + ch.len_utf8();
        if let Some(base_c) = match ch {
            '\u{0A33}' => Some('\u{0A32}'),
            '\u{0A36}' => Some('\u{0A38}'),
            '\u{0A59}' => Some('\u{0A16}'),
            '\u{0A5A}' => Some('\u{0A17}'),
            '\u{0A5B}' => Some('\u{0A1C}'),
            '\u{0A5E}' => Some('\u{0A2B}'),
            _ => None,
        } {
            push_decomposed_nukta(&mut b, idx..end, base_c, '\u{0A3C}', opts.remove_nuktas);
            prev_in_block = true;
            continue;
        }
        if opts.remove_nuktas && ch == '\u{0A3C}' {
            b.push_delete(idx..end);
            continue;
        }
        if matches!(ch, '\u{0A64}' | '|') {
            b.push_replace_char(idx..end, '\u{0964}');
            prev_in_block = false;
            continue;
        }
        if ch == '\u{0A65}' {
            b.push_replace_char(idx..end, '\u{0965}');
            prev_in_block = false;
            continue;
        }
        if ch == ':' && prev_in_block {
            b.push_replace_char(idx..end, '\u{0A03}');
            prev_in_block = false;
            continue;
        }
        b.push_same(idx, ch);
        prev_in_block = matches!(ch, '\u{0A00}'..='\u{0A7F}');
    }
    b.finish()
}

fn pass_gujarati_post(input: &str, opts: &IndicNormOptions) -> Option<PassOutput> {
    let mut b = PassBuilder::with_capacity(input.len());
    let mut prev_in_block = false;

    for (idx, ch) in input.char_indices() {
        let end = idx + ch.len_utf8();
        if opts.remove_nuktas && ch == '\u{0ABC}' {
            b.push_delete(idx..end);
            continue;
        }
        if ch == '\u{0AE4}' {
            b.push_replace_char(idx..end, '\u{0964}');
            prev_in_block = false;
            continue;
        }
        if ch == '\u{0AE5}' {
            b.push_replace_char(idx..end, '\u{0965}');
            prev_in_block = false;
            continue;
        }
        if ch == ':' && prev_in_block {
            b.push_replace_char(idx..end, '\u{0A83}');
            prev_in_block = false;
            continue;
        }
        b.push_same(idx, ch);
        prev_in_block = matches!(ch, '\u{0A80}'..='\u{0AFF}');
    }
    b.finish()
}

fn pass_odia_post(input: &str, opts: &IndicNormOptions) -> Option<PassOutput> {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len());
    let mut prev_in_block = false;
    let mut i = 0usize;

    while i < chars.len() {
        let (idx, ch) = chars[i];
        let end = idx + ch.len_utf8();

        if i + 1 < chars.len() {
            let (next_idx, next_ch) = chars[i + 1];
            let composed = match (ch, next_ch) {
                // Two-part independent vowels (Unicode Table 12-22):
                ('\u{0B05}', '\u{0B3E}') => Some('\u{0B06}'),
                ('\u{0B0F}', '\u{0B57}') => Some('\u{0B10}'),
                ('\u{0B13}', '\u{0B57}') => Some('\u{0B14}'),
                // Two-part dependent vowels (including standard U+0B48 AI vowel sign):
                ('\u{0B47}', '\u{0B56}') => Some('\u{0B48}'),
                ('\u{0B47}', '\u{0B3E}') => Some('\u{0B4B}'),
                ('\u{0B47}', '\u{0B57}') => Some('\u{0B4C}'),
                _ => None,
            };
            if let Some(target) = composed {
                b.push_replace_char(idx..(next_idx + next_ch.len_utf8()), target);
                prev_in_block = true;
                i += 2;
                continue;
            }
        }

        if let Some(base_c) = match ch {
            '\u{0B5C}' => Some('\u{0B21}'),
            '\u{0B5D}' => Some('\u{0B22}'),
            _ => None,
        } {
            push_decomposed_nukta(&mut b, idx..end, base_c, '\u{0B3C}', opts.remove_nuktas);
            prev_in_block = true;
            i += 1;
            continue;
        }

        if opts.remove_nuktas && ch == '\u{0B3C}' {
            b.push_delete(idx..end);
            i += 1;
            continue;
        }

        if opts.canonicalize_oriya_va && matches!(ch, '\u{0B35}' | '\u{0B71}') {
            b.push_replace_char(idx..end, '\u{0B2C}');
            prev_in_block = true;
            i += 1;
            continue;
        }

        if matches!(ch, '\u{0B64}' | '\u{0B7C}') {
            b.push_replace_char(idx..end, '\u{0964}');
            prev_in_block = false;
            i += 1;
            continue;
        }

        if ch == '\u{0B65}' {
            b.push_replace_char(idx..end, '\u{0965}');
            prev_in_block = false;
            i += 1;
            continue;
        }

        if ch == ':' && prev_in_block {
            b.push_replace_char(idx..end, '\u{0B03}');
            prev_in_block = false;
            i += 1;
            continue;
        }

        b.push_same(idx, ch);
        prev_in_block = matches!(ch, '\u{0B00}'..='\u{0B7F}');
        i += 1;
    }
    b.finish()
}

fn pass_tamil_post(input: &str) -> Option<PassOutput> {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len());
    let mut prev_in_block = false;
    let mut i = 0usize;

    while i < chars.len() {
        let (idx, ch) = chars[i];
        let end = idx + ch.len_utf8();

        if i + 1 < chars.len() {
            let (next_idx, next_ch) = chars[i + 1];
            let composed = match (ch, next_ch) {
                ('\u{0B92}', '\u{0BD7}') => Some('\u{0B94}'),
                ('\u{0BC6}', '\u{0BBE}') => Some('\u{0BCA}'),
                ('\u{0BC7}', '\u{0BBE}') => Some('\u{0BCB}'),
                ('\u{0BC6}', '\u{0BD7}') => Some('\u{0BCC}'),
                _ => None,
            };
            if let Some(target) = composed {
                b.push_replace_char(idx..(next_idx + next_ch.len_utf8()), target);
                prev_in_block = true;
                i += 2;
                continue;
            }
        }

        if ch == '\u{0BE4}' {
            b.push_replace_char(idx..end, '\u{0964}');
            prev_in_block = false;
            i += 1;
            continue;
        }
        if ch == '\u{0BE5}' {
            b.push_replace_char(idx..end, '\u{0965}');
            prev_in_block = false;
            i += 1;
            continue;
        }
        if ch == ':' && prev_in_block {
            b.push_replace_char(idx..end, '\u{0B83}');
            prev_in_block = false;
            i += 1;
            continue;
        }

        b.push_same(idx, ch);
        prev_in_block = matches!(ch, '\u{0B80}'..='\u{0BFF}');
        i += 1;
    }
    b.finish()
}

fn pass_telugu_post(input: &str, opts: &IndicNormOptions) -> Option<PassOutput> {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len());
    let mut prev_in_block = false;
    let mut i = 0usize;

    while i < chars.len() {
        let (idx, ch) = chars[i];
        let end = idx + ch.len_utf8();

        if ch == '\u{0C46}' && i + 1 < chars.len() && chars[i + 1].1 == '\u{0C56}' {
            let (next_idx, next_ch) = chars[i + 1];
            b.push_replace_char(idx..(next_idx + next_ch.len_utf8()), '\u{0C48}');
            prev_in_block = true;
            i += 2;
            continue;
        }

        if opts.remove_nuktas && ch == '\u{0C3C}' {
            b.push_delete(idx..end);
            i += 1;
            continue;
        }
        if ch == '\u{0C64}' {
            b.push_replace_char(idx..end, '\u{0964}');
            prev_in_block = false;
            i += 1;
            continue;
        }
        if ch == '\u{0C65}' {
            b.push_replace_char(idx..end, '\u{0965}');
            prev_in_block = false;
            i += 1;
            continue;
        }
        if ch == ':' && prev_in_block {
            b.push_replace_char(idx..end, '\u{0C03}');
            prev_in_block = false;
            i += 1;
            continue;
        }

        b.push_same(idx, ch);
        prev_in_block = matches!(ch, '\u{0C00}'..='\u{0C7F}');
        i += 1;
    }
    b.finish()
}

fn pass_kannada_post(input: &str, opts: &IndicNormOptions) -> Option<PassOutput> {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len());
    let mut prev_in_block = false;
    let mut i = 0usize;

    while i < chars.len() {
        let (idx, ch) = chars[i];
        let end = idx + ch.len_utf8();

        // Three-part dependent vowel: ೆ + ೂ + ೕ -> ೋ.
        if ch == '\u{0CC6}'
            && i + 2 < chars.len()
            && chars[i + 1].1 == '\u{0CC2}'
            && chars[i + 2].1 == '\u{0CD5}'
        {
            let (end_idx, end_ch) = chars[i + 2];
            b.push_replace_char(idx..(end_idx + end_ch.len_utf8()), '\u{0CCB}');
            prev_in_block = true;
            i += 3;
            continue;
        }

        if i + 1 < chars.len() {
            let (next_idx, next_ch) = chars[i + 1];
            let composed = match (ch, next_ch) {
                ('\u{0CBF}', '\u{0CD5}') => Some('\u{0CC0}'),
                ('\u{0CC6}', '\u{0CD5}') => Some('\u{0CC7}'),
                ('\u{0CC6}', '\u{0CD6}') => Some('\u{0CC8}'),
                ('\u{0CC6}', '\u{0CC2}') => Some('\u{0CCA}'),
                ('\u{0CCA}', '\u{0CD5}') => Some('\u{0CCB}'),
                _ => None,
            };
            if let Some(target) = composed {
                b.push_replace_char(idx..(next_idx + next_ch.len_utf8()), target);
                prev_in_block = true;
                i += 2;
                continue;
            }
        }

        if opts.remove_nuktas && ch == '\u{0CBC}' {
            b.push_delete(idx..end);
            i += 1;
            continue;
        }
        if ch == '\u{0CE4}' {
            b.push_replace_char(idx..end, '\u{0964}');
            prev_in_block = false;
            i += 1;
            continue;
        }
        if ch == '\u{0CE5}' {
            b.push_replace_char(idx..end, '\u{0965}');
            prev_in_block = false;
            i += 1;
            continue;
        }
        if ch == ':' && prev_in_block {
            b.push_replace_char(idx..end, '\u{0C83}');
            prev_in_block = false;
            i += 1;
            continue;
        }

        b.push_same(idx, ch);
        prev_in_block = matches!(ch, '\u{0C80}'..='\u{0CFF}');
        i += 1;
    }
    b.finish()
}

const fn malayalam_old_chillu_target(consonant: char) -> Option<char> {
    match consonant {
        '\u{0D23}' => Some('\u{0D7A}'),
        '\u{0D28}' => Some('\u{0D7B}'),
        '\u{0D30}' => Some('\u{0D7C}'),
        '\u{0D32}' => Some('\u{0D7D}'),
        '\u{0D33}' => Some('\u{0D7E}'),
        '\u{0D15}' => Some('\u{0D7F}'),
        _ => None,
    }
}

const fn malayalam_chillu_base_consonant(chillu: char) -> Option<char> {
    match chillu {
        '\u{0D7A}' => Some('\u{0D23}'),
        '\u{0D7B}' => Some('\u{0D28}'),
        '\u{0D7C}' => Some('\u{0D30}'),
        '\u{0D7D}' => Some('\u{0D32}'),
        '\u{0D7E}' => Some('\u{0D33}'),
        '\u{0D7F}' => Some('\u{0D15}'),
        _ => None,
    }
}

fn pass_malayalam_old_chillus(input: &str) -> Option<PassOutput> {
    if !input.contains('\u{200D}') {
        return None;
    }
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len());
    let mut i = 0usize;
    while i < chars.len() {
        let (idx, ch) = chars[i];
        if i + 2 < chars.len()
            && chars[i + 1].1 == '\u{0D4D}'
            && chars[i + 2].1 == '\u{200D}'
            && let Some(chillu) = malayalam_old_chillu_target(ch)
        {
            let (zwj_idx, zwj_ch) = chars[i + 2];
            b.push_replace_char(idx..(zwj_idx + zwj_ch.len_utf8()), chillu);
            i += 3;
            continue;
        }
        b.push_same(idx, ch);
        i += 1;
    }
    b.finish()
}

fn pass_malayalam_expand_chillus(input: &str) -> Option<PassOutput> {
    if !input.chars().any(|c| matches!(c, '\u{0D7A}'..='\u{0D7F}')) {
        return None;
    }
    let mut b = PassBuilder::with_capacity(input.len() + 6);
    let mut buf = [0u8; 8];
    for (idx, ch) in input.char_indices() {
        if let Some(base_c) = malayalam_chillu_base_consonant(ch) {
            let l1 = base_c.encode_utf8(&mut buf).len();
            let l2 = '\u{0D4D}'.encode_utf8(&mut buf[l1..]).len();
            if let Ok(rep) = std::str::from_utf8(&buf[..(l1 + l2)]) {
                b.push_replace_str(idx..(idx + ch.len_utf8()), rep);
                continue;
            }
        }
        b.push_same(idx, ch);
    }
    b.finish()
}

fn pass_malayalam_post(input: &str, opts: &IndicNormOptions) -> Option<PassOutput> {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len());
    let mut prev_in_block = false;
    let mut i = 0usize;

    while i < chars.len() {
        let (idx, ch) = chars[i];
        let end = idx + ch.len_utf8();

        if opts.correct_malayalam_geminated_tta
            && ch == '\u{0D31}'
            && i + 2 < chars.len()
            && chars[i + 1].1 == '\u{0D4D}'
            && chars[i + 2].1 == '\u{0D31}'
        {
            let (end_idx, end_ch) = chars[i + 2];
            b.push_replace_str(
                idx..(end_idx + end_ch.len_utf8()),
                "\u{0D1F}\u{0D4D}\u{0D1F}",
            );
            prev_in_block = true;
            i += 3;
            continue;
        }

        if i + 1 < chars.len() {
            let (next_idx, next_ch) = chars[i + 1];
            let composed = match (ch, next_ch) {
                ('\u{0D46}', '\u{0D3E}') => Some('\u{0D4A}'),
                ('\u{0D47}', '\u{0D3E}') => Some('\u{0D4B}'),
                ('\u{0D46}', '\u{0D57}') => Some('\u{0D4C}'),
                _ => None,
            };
            if let Some(target) = composed {
                b.push_replace_char(idx..(next_idx + next_ch.len_utf8()), target);
                prev_in_block = true;
                i += 2;
                continue;
            }
        }

        if ch == '\u{0D57}' {
            b.push_replace_char(idx..end, '\u{0D4C}');
            prev_in_block = true;
            i += 1;
            continue;
        }
        if ch == '\u{0D64}' {
            b.push_replace_char(idx..end, '\u{0964}');
            prev_in_block = false;
            i += 1;
            continue;
        }
        if ch == '\u{0D65}' {
            b.push_replace_char(idx..end, '\u{0965}');
            prev_in_block = false;
            i += 1;
            continue;
        }
        if ch == ':' && prev_in_block {
            b.push_replace_char(idx..end, '\u{0D03}');
            prev_in_block = false;
            i += 1;
            continue;
        }

        b.push_same(idx, ch);
        prev_in_block = matches!(ch, '\u{0D00}'..='\u{0D7F}');
        i += 1;
    }
    b.finish()
}

const fn is_rtl_control_or_tatweel_delete(ch: char) -> bool {
    is_common_zero_width_delete(ch)
        || matches!(
            ch,
            '\u{061C}'
                | '\u{0640}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
        )
}

const fn rtl_lam_alef_ligature(ch: char) -> Option<&'static str> {
    match ch {
        '\u{FEF5}' | '\u{FEF6}' => Some("\u{0644}\u{0622}"),
        '\u{FEF7}' | '\u{FEF8}' => Some("\u{0644}\u{0623}"),
        '\u{FEF9}' | '\u{FEFA}' => Some("\u{0644}\u{0625}"),
        '\u{FEFB}' | '\u{FEFC}' => Some("\u{0644}\u{0627}"),
        _ => None,
    }
}

const fn fold_sindhi_presentation_char(ch: char) -> Option<char> {
    match ch {
        // Preserve distinct Sindhi Swash Kaf U+06AA (/k/) vs Keheh U+06A9 (/kʰ/):
        // Standard Arabic Kaf U+0643 and its presentation forms fold to Sindhi Swash Kaf U+06AA.
        '\u{0643}' | '\u{FED9}'..='\u{FEDC}' => Some('\u{06AA}'),
        '\u{FB8E}'..='\u{FB91}' => Some('\u{06A9}'),
        // Fold Farsi Yeh / Alef Maksura to Sindhi standard Yeh U+064A.
        '\u{06CC}' | '\u{0649}' | '\u{FEEF}'..='\u{FEF4}' | '\u{FBFC}'..='\u{FBFF}' => {
            Some('\u{064A}')
        }
        // Fold Heh Goal / Ae to Sindhi standard Heh U+0647, keeping Heh Doachashmee U+06BE intact.
        '\u{06C1}' | '\u{06D5}' | '\u{FEE9}'..='\u{FEEC}' | '\u{FBA6}'..='\u{FBA9}' => {
            Some('\u{0647}')
        }
        '\u{FBAA}'..='\u{FBAD}' => Some('\u{06BE}'),
        // Sindhi implosive, aspirate, and retroflex presentation forms:
        '\u{FB52}'..='\u{FB55}' => Some('\u{067B}'),
        '\u{FB56}'..='\u{FB59}' => Some('\u{067E}'),
        '\u{FB5A}'..='\u{FB5D}' => Some('\u{0680}'),
        '\u{FB5E}'..='\u{FB61}' => Some('\u{067A}'),
        '\u{FB62}'..='\u{FB65}' => Some('\u{067F}'),
        '\u{FB66}'..='\u{FB69}' => Some('\u{067D}'),
        '\u{FB6E}'..='\u{FB71}' => Some('\u{06A6}'),
        '\u{FB72}'..='\u{FB75}' => Some('\u{0684}'),
        '\u{FB76}'..='\u{FB79}' => Some('\u{0683}'),
        '\u{FB7A}'..='\u{FB7D}' => Some('\u{0686}'),
        '\u{FB7E}'..='\u{FB81}' => Some('\u{0687}'),
        '\u{FB82}' | '\u{FB83}' => Some('\u{068D}'),
        '\u{FB84}' | '\u{FB85}' => Some('\u{068C}'),
        '\u{FB86}' | '\u{FB87}' => Some('\u{068E}'),
        '\u{FB8C}' | '\u{FB8D}' => Some('\u{0699}'),
        '\u{FB92}'..='\u{FB95}' => Some('\u{06AF}'),
        '\u{FB96}'..='\u{FB99}' => Some('\u{06B3}'),
        '\u{FB9A}'..='\u{FB9D}' => Some('\u{06B1}'),
        '\u{FB9E}' | '\u{FB9F}' => Some('\u{06BA}'),
        '\u{FBA0}'..='\u{FBA3}' => Some('\u{06BB}'),
        '\u{0671}' => Some('\u{0627}'),
        _ => None,
    }
}

const fn is_sindhi_optional_diacritic(ch: char) -> bool {
    matches!(
        ch,
        '\u{0610}'..='\u{061A}'
            | '\u{064B}'..='\u{0652}'
            | '\u{0656}'..='\u{065E}'
            | '\u{0670}'
            | '\u{06D6}'..='\u{06DC}'
            | '\u{06DF}'..='\u{06E8}'
            | '\u{06EA}'..='\u{06ED}'
    )
}

fn pass_sindhi_arabic(input: &str, _opts: &IndicNormOptions) -> Option<PassOutput> {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len());
    let mut i = 0usize;

    while i < chars.len() {
        let (idx, ch) = chars[i];
        let end = idx + ch.len_utf8();

        if i + 1 < chars.len() {
            let (next_idx, next_ch) = chars[i + 1];
            let precomposed = match (ch, next_ch) {
                ('\u{0627}', '\u{0653}') => Some('\u{0622}'),
                ('\u{0627}', '\u{0654}') => Some('\u{0623}'),
                ('\u{0627}', '\u{0655}') => Some('\u{0625}'),
                ('\u{0648}', '\u{0654}') => Some('\u{0624}'),
                ('\u{064A}' | '\u{06CC}' | '\u{0649}', '\u{0654}') => Some('\u{0626}'),
                _ => None,
            };
            if let Some(target) = precomposed {
                b.push_replace_char(idx..(next_idx + next_ch.len_utf8()), target);
                i += 2;
                continue;
            }
        }

        if is_rtl_control_or_tatweel_delete(ch) || is_sindhi_optional_diacritic(ch) {
            b.push_delete(idx..end);
            i += 1;
            continue;
        }
        if is_space_equivalent(ch) {
            b.push_replace_char(idx..end, ' ');
            i += 1;
            continue;
        }
        if let Some(lig) = rtl_lam_alef_ligature(ch) {
            b.push_replace_str(idx..end, lig);
            i += 1;
            continue;
        }
        if let Some(folded) = fold_sindhi_presentation_char(ch) {
            b.push_replace_char(idx..end, folded);
            i += 1;
            continue;
        }

        b.push_same(idx, ch);
        i += 1;
    }
    b.finish()
}

const fn fold_kashmiri_presentation_char(ch: char) -> Option<char> {
    match ch {
        // Fold Arabic Kaf to Perso-Arabic Keheh U+06A9.
        '\u{0643}' | '\u{FED9}'..='\u{FEDC}' | '\u{FB8E}'..='\u{FB91}' => Some('\u{06A9}'),
        // Fold Arabic Yeh / Alef Maksura to Farsi Yeh U+06CC while strictly preserving
        // Kashmiri Yeh U+0620 (ؠ), Yeh With Small V U+06CE (ێ), and Yeh Barree U+06D2 (ے).
        '\u{064A}' | '\u{0649}' | '\u{FEEF}'..='\u{FEF4}' | '\u{FBFC}'..='\u{FBFF}' => {
            Some('\u{06CC}')
        }
        // Fold Arabic Heh / Ae to Heh Goal U+06C1 while preserving U+06BE (ھ) and U+06C2 (ۂ).
        '\u{0647}' | '\u{06D5}' | '\u{FEE9}'..='\u{FEEC}' | '\u{FBA6}'..='\u{FBA9}' => {
            Some('\u{06C1}')
        }
        '\u{FBAA}'..='\u{FBAD}' => Some('\u{06BE}'),
        '\u{FB56}'..='\u{FB59}' => Some('\u{067E}'),
        '\u{FB66}'..='\u{FB69}' => Some('\u{0679}'),
        '\u{FB7A}'..='\u{FB7D}' => Some('\u{0686}'),
        '\u{FB88}' | '\u{FB89}' => Some('\u{0688}'),
        '\u{FB8A}' | '\u{FB8B}' => Some('\u{0698}'),
        '\u{FB8C}' | '\u{FB8D}' => Some('\u{0691}'),
        '\u{FB92}'..='\u{FB95}' => Some('\u{06AF}'),
        '\u{FBAE}'..='\u{FBAF}' => Some('\u{06D2}'),
        '\u{0671}' => Some('\u{0627}'),
        _ => None,
    }
}

const fn is_kashmiri_non_phonemic_mark(ch: char) -> bool {
    // Preserve Kashmiri phonemic vowel marks U+064E..=U+0650, U+0653..=U+0657,
    // U+065A..=U+065B, U+065F (Wavy Hamza Below), and U+0670.
    matches!(
        ch,
        '\u{0610}'..='\u{061A}'
            | '\u{064B}'..='\u{064D}'
            | '\u{0651}'
            | '\u{0652}'
            | '\u{06D6}'..='\u{06DC}'
            | '\u{06DF}'..='\u{06E8}'
            | '\u{06EA}'..='\u{06ED}'
    )
}

fn pass_kashmiri_arabic(input: &str) -> Option<PassOutput> {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut b = PassBuilder::with_capacity(input.len());
    let mut i = 0usize;

    while i < chars.len() {
        let (idx, ch) = chars[i];
        let end = idx + ch.len_utf8();

        // Precompose Alef + Maddah -> U+0622 while leaving Alef + U+0654 / U+0655 / U+065F intact.
        if ch == '\u{0627}' && i + 1 < chars.len() && chars[i + 1].1 == '\u{0653}' {
            let (next_idx, next_ch) = chars[i + 1];
            b.push_replace_char(idx..(next_idx + next_ch.len_utf8()), '\u{0622}');
            i += 2;
            continue;
        }

        // Decompose Unicode 6.0 deprecated U+0673 (Alef With Wavy Hamza Below) to U+0627 + U+065F.
        if ch == '\u{0673}' {
            b.push_replace_str(idx..end, "\u{0627}\u{065F}");
            i += 1;
            continue;
        }

        if is_rtl_control_or_tatweel_delete(ch) || is_kashmiri_non_phonemic_mark(ch) {
            b.push_delete(idx..end);
            i += 1;
            continue;
        }
        if is_space_equivalent(ch) {
            b.push_replace_char(idx..end, ' ');
            i += 1;
            continue;
        }
        if let Some(lig) = rtl_lam_alef_ligature(ch) {
            b.push_replace_str(idx..end, lig);
            i += 1;
            continue;
        }
        if let Some(folded) = fold_kashmiri_presentation_char(ch) {
            b.push_replace_char(idx..end, folded);
            i += 1;
            continue;
        }

        b.push_same(idx, ch);
        i += 1;
    }
    b.finish()
}

// ---------------------------------------------------------------------------
// Static Phonetic Bit-Vector Orthographic Syllabifier (L1)
// ---------------------------------------------------------------------------

// Packed 38-bit phonetic feature vectors compiled offline from `indic_nlp_resources`
// (`all_script_phonetic_data.csv` and `tamil_script_phonetic_data.csv`, MIT License) across
// coordinated Brahmi block offsets `0x00..=0x6F` (`112` slots).
const PV_IS_VOWEL: u64 = 1 << 0;
const PV_IS_CONSONANT: u64 = 1 << 1;
const PV_IS_NUKTA: u64 = 1 << 2;
const PV_IS_ANUSVAAR: u64 = 1 << 4;
const PV_IS_MISC: u64 = 1 << 5;
const PV_IS_DEPENDENT_VOWEL: u64 = 1 << 12;
const PV_IS_PLOSIVE: u64 = 1 << 13;

const ALL_SCRIPT_PHONETIC_VECTORS: [u64; 112] = [
    0x0000_0000_0000,
    0x0000_0B00_0010,
    0x0000_0B00_0010,
    0x0000_0080_0020,
    0x0000_0000_0000,
    0x0028_9304_0841,
    0x0028_9304_0881,
    0x0021_3308_0941,
    0x0021_3308_0981,
    0x0011_9340_0941,
    0x0011_9340_0981,
    0x0022_9310_0941,
    0x0011_3320_0941,
    0x0022_2B0C_0A81,
    0x0022_330C_0A41,
    0x0022_330C_0A81,
    0x0029_B30C_0C41,
    0x0012_8B44_0A81,
    0x0012_9344_0A41,
    0x0012_9344_0A81,
    0x0039_9344_0C41,
    0x0000_1504_2002,
    0x0000_1484_2002,
    0x0000_1304_2002,
    0x0000_1284_2002,
    0x0000_0B04_2002,
    0x0000_1508_2002,
    0x0000_1488_2002,
    0x0000_1308_2002,
    0x0000_1288_2002,
    0x0000_0B08_2002,
    0x0000_1510_2002,
    0x0000_1490_2002,
    0x0000_1310_2002,
    0x0000_1290_2002,
    0x0000_0B10_2002,
    0x0000_1520_2002,
    0x0000_14A0_2002,
    0x0000_1320_2002,
    0x0000_12A0_2002,
    0x0000_0B20_2002,
    0x0000_0B20_2002,
    0x0000_1540_2002,
    0x0000_14C0_2002,
    0x0000_1340_2002,
    0x0000_12C0_2002,
    0x0000_0B40_2002,
    0x0000_1308_8002,
    0x0000_1322_0002,
    0x0000_1312_0002,
    0x0000_1321_0002,
    0x0000_1311_0002,
    0x0000_1310_8002,
    0x0000_1340_8002,
    0x0000_1488_4002,
    0x0000_1490_4002,
    0x0000_14A0_4002,
    0x0000_1284_4002,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0004,
    0x0000_0000_0000,
    0x0028_9304_1081,
    0x0021_3308_1141,
    0x0021_3308_1181,
    0x0011_9340_1141,
    0x0011_9340_1181,
    0x0022_9310_1141,
    0x0022_9310_1181,
    0x0022_2B0C_1281,
    0x0022_330C_1241,
    0x0022_330C_1281,
    0x0029_B30C_1441,
    0x0012_8B44_1281,
    0x0012_9344_1241,
    0x0012_9344_1281,
    0x0039_9344_1441,
    0x0000_0000_0008,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0022_9310_0981,
    0x0011_3320_0981,
    0x0011_3320_1141,
    0x0011_3320_1181,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
];

const TAMIL_SCRIPT_PHONETIC_VECTORS: [u64; 112] = [
    0x0000_0000_0000,
    0x0000_0B00_0010,
    0x0000_0B00_0010,
    0x0000_0080_0020,
    0x0000_0000_0000,
    0x0028_9304_0841,
    0x0028_9304_0881,
    0x0021_3308_0941,
    0x0021_3308_0981,
    0x0011_9340_0941,
    0x0011_9340_0981,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0022_2B0C_0A81,
    0x0022_330C_0A41,
    0x0022_330C_0A81,
    0x0029_B30C_0C41,
    0x0012_8B44_0A81,
    0x0012_9344_0A41,
    0x0012_9344_0A81,
    0x0039_9344_0C41,
    0x0000_1784_2002,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0B04_2002,
    0x0000_1788_2002,
    0x0000_0000_0000,
    0x0000_1308_2002,
    0x0000_0000_0000,
    0x0000_0B08_2002,
    0x0000_1790_2002,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0B10_2002,
    0x0000_17A0_2002,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0B20_2002,
    0x0000_0B20_2002,
    0x0000_17C0_2002,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0B40_2002,
    0x0000_1308_8002,
    0x0000_1322_0002,
    0x0000_1312_0002,
    0x0000_1321_0002,
    0x0000_1311_0002,
    0x0000_1310_8002,
    0x0000_1340_8002,
    0x0000_1488_4002,
    0x0000_1490_4002,
    0x0000_14A0_4002,
    0x0000_1284_4002,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0004,
    0x0000_0000_0000,
    0x0028_9304_1081,
    0x0021_3308_1141,
    0x0021_3308_1181,
    0x0011_9340_1141,
    0x0011_9340_1181,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0022_2B0C_1281,
    0x0022_330C_1241,
    0x0022_330C_1281,
    0x0029_B30C_1441,
    0x0012_8B44_1281,
    0x0012_9344_1241,
    0x0012_9344_1281,
    0x0039_9344_1441,
    0x0000_0000_0008,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
    0x0000_0000_0000,
];

const fn pv_is_valid(v: u64) -> bool {
    v != 0
}

const fn pv_is_vowel(v: u64) -> bool {
    (v & PV_IS_VOWEL) != 0
}

const fn pv_is_consonant(v: u64) -> bool {
    (v & PV_IS_CONSONANT) != 0
}

const fn pv_is_nukta(v: u64) -> bool {
    (v & PV_IS_NUKTA) != 0
}

const fn pv_is_anusvaar(v: u64) -> bool {
    (v & PV_IS_ANUSVAAR) != 0
}

const fn pv_is_misc(v: u64) -> bool {
    (v & PV_IS_MISC) != 0
}

const fn pv_is_dependent_vowel(v: u64) -> bool {
    pv_is_vowel(v) && (v & PV_IS_DEPENDENT_VOWEL) != 0
}

const fn pv_is_plosive(v: u64) -> bool {
    pv_is_consonant(v) && (v & PV_IS_PLOSIVE) != 0
}

const fn brahmi_phonetic_vector(ch: char, script: IndicScript, base: u32) -> u64 {
    let table = if matches!(script, IndicScript::Tamil) {
        &TAMIL_SCRIPT_PHONETIC_VECTORS
    } else {
        &ALL_SCRIPT_PHONETIC_VECTORS
    };

    // Map script-specific extensions and unnormalized precomposed letters / length marks to their
    // canonical coordinated phonetic offsets so unnormalized text syllabifies without splitting
    // Assamese `ৰ`/`ৱ`, Odia `ୱ`, or two-part vowel length marks away from their base akshara.
    let mapped_offset: Option<usize> = match ch {
        // Assamese Ra (U+09F0) and Wa (U+09F1), Odia Wa (U+0B71), Devanagari Chandra A (U+0972):
        '\u{09F0}' if matches!(script, IndicScript::Bengali | IndicScript::Assamese) => Some(0x30),
        '\u{09F1}' if matches!(script, IndicScript::Bengali | IndicScript::Assamese) => Some(0x35),
        '\u{0B71}' if matches!(script, IndicScript::Odia) => Some(0x35),
        '\u{0972}' if matches!(script, IndicScript::Devanagari) => Some(0x0D),
        // Precomposed nukta consonants across Devanagari, Bengali/Assamese, Gurmukhi, and Odia:
        '\u{0958}' if matches!(script, IndicScript::Devanagari) => Some(0x15),
        '\u{0959}' if matches!(script, IndicScript::Devanagari) => Some(0x16),
        '\u{095A}' if matches!(script, IndicScript::Devanagari) => Some(0x17),
        '\u{095B}' if matches!(script, IndicScript::Devanagari) => Some(0x1C),
        '\u{095C}' if matches!(script, IndicScript::Devanagari) => Some(0x21),
        '\u{095D}' if matches!(script, IndicScript::Devanagari) => Some(0x22),
        '\u{095E}' if matches!(script, IndicScript::Devanagari) => Some(0x2B),
        '\u{095F}' if matches!(script, IndicScript::Devanagari) => Some(0x2F),
        '\u{09DC}' if matches!(script, IndicScript::Bengali | IndicScript::Assamese) => Some(0x21),
        '\u{09DD}' if matches!(script, IndicScript::Bengali | IndicScript::Assamese) => Some(0x22),
        '\u{09DF}' if matches!(script, IndicScript::Bengali | IndicScript::Assamese) => Some(0x2F),
        '\u{0A59}' if matches!(script, IndicScript::Gurmukhi) => Some(0x16),
        '\u{0A5A}' if matches!(script, IndicScript::Gurmukhi) => Some(0x17),
        '\u{0A5B}' if matches!(script, IndicScript::Gurmukhi) => Some(0x1C),
        '\u{0A5E}' if matches!(script, IndicScript::Gurmukhi) => Some(0x2B),
        '\u{0B5C}' if matches!(script, IndicScript::Odia) => Some(0x21),
        '\u{0B5D}' if matches!(script, IndicScript::Odia) => Some(0x22),
        // Dependent vowel length marks (AI/AU/length marks at offsets 0x55..=0x57):
        '\u{09D7}' if matches!(script, IndicScript::Bengali | IndicScript::Assamese) => Some(0x4C),
        '\u{0B56}' if matches!(script, IndicScript::Odia) => Some(0x48),
        '\u{0B57}' if matches!(script, IndicScript::Odia) => Some(0x4C),
        '\u{0BD7}' if matches!(script, IndicScript::Tamil) => Some(0x4C),
        '\u{0C55}' if matches!(script, IndicScript::Telugu) => Some(0x47),
        '\u{0C56}' if matches!(script, IndicScript::Telugu) => Some(0x48),
        '\u{0CD5}' if matches!(script, IndicScript::Kannada) => Some(0x47),
        '\u{0CD6}' if matches!(script, IndicScript::Kannada) => Some(0x48),
        '\u{0D57}' if matches!(script, IndicScript::Malayalam) => Some(0x4C),
        _ => match offset_in_block(ch, base) {
            Some(off) if (off as usize) < table.len() => Some(off as usize),
            _ => None,
        },
    };

    match mapped_offset {
        Some(idx) => table[idx],
        None => 0,
    }
}

#[derive(Clone, Copy)]
struct VirtualSyllableUnit {
    p_vec: u64,
    orig_start: usize,
    orig_end: usize,
    locked_to_prev: bool,
}

/// Segments `word` into orthographic syllable (`akshara`) byte ranges in the original UTF-8 slice.
///
/// Implements the `orthographic_syllabify_improved` phonetic feature-vector transition rules from
/// `indicnlp.syllable.syllabifier` using compile-time static `112 × 38` bit-vector tables without
/// runtime file I/O. Handles Malayalam atomic and legacy ZWJ chillus (`U+0D7A..=U+0D7F`), Gurmukhi
/// `tippi` (`U+0A70`) and `addak` (`U+0A71`), Assamese `ৰ`/`ৱ`, Meetei Mayek `Apun Iyek`
/// (`U+ABED`/`U+AAF6`) clusters, Ol Chiki modifiers, and Perso-Arabic vocalized base-plus-mark
/// units.
///
/// # Returns
///
/// Ordered, non-empty, UTF-8 character-aligned byte ranges into `word`. For any whitespace-free
/// `word`, the returned ranges form a contiguous partition covering `0..word.len()`; whitespace
/// code points act as word separators and are never included inside a syllable range.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::{IndicScript, orthographic_syllabify};
///
/// let hi = "नमस्ते";
/// let hi_ranges = orthographic_syllabify(hi, IndicScript::Devanagari);
/// let hi_syllables: Vec<&str> = hi_ranges.iter().map(|r| &hi[r.clone()]).collect();
/// assert_eq!(hi_syllables, vec!["न", "म", "स्ते"]);
///
/// let ml = "മലയാളം";
/// let ml_ranges = orthographic_syllabify(ml, IndicScript::Malayalam);
/// let ml_syllables: Vec<&str> = ml_ranges.iter().map(|r| &ml[r.clone()]).collect();
/// assert_eq!(ml_syllables, vec!["മ", "ല", "യാ", "ളം"]);
/// ```
#[must_use]
pub fn orthographic_syllabify(word: &str, script: IndicScript) -> Vec<Range<usize>> {
    if word.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut seg_start: Option<usize> = None;
    for (idx, ch) in word.char_indices() {
        if ch.is_whitespace() {
            if let Some(s) = seg_start.take() {
                syllabify_non_whitespace_slice(&word[s..idx], s, script, &mut out);
            }
        } else if seg_start.is_none() {
            seg_start = Some(idx);
        }
    }
    if let Some(s) = seg_start {
        syllabify_non_whitespace_slice(&word[s..], s, script, &mut out);
    }
    out
}

fn syllabify_non_whitespace_slice(
    slice: &str,
    base_byte_offset: usize,
    script: IndicScript,
    out: &mut Vec<Range<usize>>,
) {
    if let Some(block_base) = script.brahmi_block_base() {
        syllabify_brahmi_slice(slice, base_byte_offset, script, block_base, out);
    } else {
        syllabify_non_brahmi_slice(slice, base_byte_offset, script, out);
    }
}

fn syllabify_brahmi_slice(
    slice: &str,
    base_byte_offset: usize,
    script: IndicScript,
    block_base: u32,
    out: &mut Vec<Range<usize>>,
) {
    let chars: Vec<(usize, char)> = slice.char_indices().collect();
    if chars.is_empty() {
        return;
    }

    let mut units: Vec<VirtualSyllableUnit> = Vec::with_capacity(chars.len() + 4);
    let mut i = 0usize;
    while i < chars.len() {
        let (rel_start, ch) = chars[i];
        let orig_start = base_byte_offset + rel_start;
        let orig_end = orig_start + ch.len_utf8();

        // Attach zero-width joiners (ZWNJ/ZWJ) directly to the preceding unit so joiners inside
        // unnormalized words never fracture an akshara or create zero-width standalone syllables.
        if matches!(ch, '\u{200C}' | '\u{200D}')
            && let Some(prev) = units.last_mut()
        {
            prev.orig_end = orig_end;
            i += 1;
            continue;
        }

        // Malayalam pre-5.1 three-codepoint ZWJ chillu (C + U+0D4D + U+200D):
        if script == IndicScript::Malayalam
            && i + 2 < chars.len()
            && chars[i + 1].1 == '\u{0D4D}'
            && chars[i + 2].1 == '\u{200D}'
            && malayalam_old_chillu_target(ch).is_some()
        {
            let zwj_end = base_byte_offset + chars[i + 2].0 + chars[i + 2].1.len_utf8();
            units.push(VirtualSyllableUnit {
                p_vec: brahmi_phonetic_vector(ch, script, block_base),
                orig_start,
                orig_end: zwj_end,
                locked_to_prev: false,
            });
            units.push(VirtualSyllableUnit {
                p_vec: brahmi_phonetic_vector('\u{0D4D}', script, block_base),
                orig_start,
                orig_end: zwj_end,
                locked_to_prev: true,
            });
            i += 3;
            continue;
        }

        // Malayalam atomic chillu (U+0D7A..=U+0D7F -> C + U+0D4D):
        if script == IndicScript::Malayalam
            && let Some(base_c) = malayalam_chillu_base_consonant(ch)
        {
            units.push(VirtualSyllableUnit {
                p_vec: brahmi_phonetic_vector(base_c, script, block_base),
                orig_start,
                orig_end,
                locked_to_prev: false,
            });
            units.push(VirtualSyllableUnit {
                p_vec: brahmi_phonetic_vector('\u{0D4D}', script, block_base),
                orig_start,
                orig_end,
                locked_to_prev: true,
            });
            i += 1;
            continue;
        }

        // Gurmukhi tippi (U+0A70 -> virtual bindi U+0A02):
        if script == IndicScript::Gurmukhi && ch == '\u{0A70}' {
            units.push(VirtualSyllableUnit {
                p_vec: brahmi_phonetic_vector('\u{0A02}', script, block_base),
                orig_start,
                orig_end,
                locked_to_prev: false,
            });
            i += 1;
            continue;
        }

        // Gurmukhi addak + consonant (U+0A71 + C -> virtual C + U+0A4D + C):
        if script == IndicScript::Gurmukhi && ch == '\u{0A71}' && i + 1 < chars.len() {
            let (next_rel, next_ch) = chars[i + 1];
            let next_vec = brahmi_phonetic_vector(next_ch, script, block_base);
            if pv_is_consonant(next_vec) {
                let pair_end = base_byte_offset + next_rel + next_ch.len_utf8();
                let halant_vec = brahmi_phonetic_vector('\u{0A4D}', script, block_base);
                units.push(VirtualSyllableUnit {
                    p_vec: next_vec,
                    orig_start,
                    orig_end: pair_end,
                    locked_to_prev: false,
                });
                units.push(VirtualSyllableUnit {
                    p_vec: halant_vec,
                    orig_start,
                    orig_end: pair_end,
                    locked_to_prev: true,
                });
                units.push(VirtualSyllableUnit {
                    p_vec: next_vec,
                    orig_start,
                    orig_end: pair_end,
                    locked_to_prev: true,
                });
                i += 2;
                continue;
            }
        }

        units.push(VirtualSyllableUnit {
            p_vec: brahmi_phonetic_vector(ch, script, block_base),
            orig_start,
            orig_end,
            locked_to_prev: false,
        });
        i += 1;
    }

    if units.is_empty() {
        return;
    }

    let mut cur_start = units[0].orig_start;
    let mut cur_end = units[0].orig_end;

    for idx in 0..units.len() {
        let u = units[idx];
        cur_end = cur_end.max(u.orig_end);

        if idx + 1 >= units.len() {
            break;
        }
        if units[idx + 1].locked_to_prev {
            continue;
        }

        let v = u.p_vec;
        let next_v = units[idx + 1].p_vec;
        let split_after =
            if !pv_is_valid(next_v) || pv_is_misc(next_v) || !pv_is_valid(v) || pv_is_misc(v) {
                true
            } else if pv_is_vowel(v) {
                let anu_nonplos = idx + 2 < units.len()
                    && pv_is_anusvaar(next_v)
                    && !pv_is_plosive(units[idx + 2].p_vec);
                let anu_eow = idx + 2 == units.len() && pv_is_anusvaar(next_v);
                !(anu_nonplos || anu_eow)
            } else if pv_is_consonant(v) || pv_is_nukta(v) {
                if pv_is_consonant(next_v)
                    || (pv_is_vowel(next_v) && !pv_is_dependent_vowel(next_v))
                {
                    true
                } else if pv_is_anusvaar(next_v) {
                    let anu_nonplos = idx + 2 < units.len() && !pv_is_plosive(units[idx + 2].p_vec);
                    let anu_eow = idx + 2 == units.len();
                    !(anu_nonplos || anu_eow)
                } else {
                    false
                }
            } else {
                false
            };

        if split_after && cur_start < cur_end {
            out.push(cur_start..cur_end);
            cur_start = units[idx + 1].orig_start.max(cur_end);
            cur_end = cur_start;
        }
    }

    if cur_start < cur_end {
        out.push(cur_start..cur_end);
    }
}

const fn is_non_brahmi_attaching_mark(ch: char, script: IndicScript) -> bool {
    if matches!(ch, '\u{200C}' | '\u{200D}' | '\u{0300}'..='\u{036F}') {
        return true;
    }
    match script {
        IndicScript::MeeteiMayek => matches!(
            ch,
            '\u{ABE3}'..='\u{ABEA}'
                | '\u{ABEC}'
                | '\u{ABED}'
                | '\u{AAEB}'..='\u{AAEF}'
                | '\u{AAF5}'
                | '\u{AAF6}'
        ),
        IndicScript::OlChiki => matches!(ch, '\u{1C78}'..='\u{1C7D}'),
        IndicScript::SindhiArabic | IndicScript::KashmiriArabic => matches!(
            ch,
            '\u{0610}'..='\u{061A}'
                | '\u{064B}'..='\u{065F}'
                | '\u{0670}'
                | '\u{06D6}'..='\u{06DC}'
                | '\u{06DF}'..='\u{06E8}'
                | '\u{06EA}'..='\u{06ED}'
        ),
        _ => false,
    }
}

const fn is_meetei_virama(ch: char) -> bool {
    matches!(ch, '\u{ABED}' | '\u{AAF6}')
}

fn syllabify_non_brahmi_slice(
    slice: &str,
    base_byte_offset: usize,
    script: IndicScript,
    out: &mut Vec<Range<usize>>,
) {
    let mut cur_start: Option<usize> = None;
    let mut cur_end = base_byte_offset;
    let mut prev_was_virama = false;

    for (rel_idx, ch) in slice.char_indices() {
        let orig_start = base_byte_offset + rel_idx;
        let orig_end = orig_start + ch.len_utf8();

        if cur_start.is_none() {
            cur_start = Some(orig_start);
            cur_end = orig_end;
            prev_was_virama = script == IndicScript::MeeteiMayek && is_meetei_virama(ch);
            continue;
        }

        if is_non_brahmi_attaching_mark(ch, script) || prev_was_virama {
            cur_end = orig_end;
        } else {
            if let Some(s) = cur_start
                && s < cur_end
            {
                out.push(s..cur_end);
            }
            cur_start = Some(orig_start);
            cur_end = orig_end;
        }
        prev_was_virama = script == IndicScript::MeeteiMayek && is_meetei_virama(ch);
    }

    if let Some(s) = cur_start
        && s < cur_end
    {
        out.push(s..cur_end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_path_borrows_original_without_edits() {
        let view = NormalizedView::identity("Rust 2026");
        assert!(!view.is_modified());
        assert!(view.edits().is_empty());
        assert_eq!(view.project_to_original(0..4).unwrap(), 0..4);
        assert_eq!(view.project_to_original(5..9).unwrap(), 5..9);
    }

    #[test]
    fn reverse_projection_preserves_diacritics_contractions_and_zwnj() {
        // Arabic "كِتَاب" -> "كتاب" (kasra at 2..4 and fatha at 6..8 stripped)
        let orig = "كِتَاب";
        let view = NormalizedView::from_edits(
            orig,
            String::from("كتاب"),
            vec![
                EditSegment::new(0..2, 0..2),
                EditSegment::new(2..4, 2..2),
                EditSegment::new(4..6, 2..4),
                EditSegment::new(6..8, 4..4),
                EditSegment::new(8..10, 4..6),
                EditSegment::new(10..12, 6..8),
            ],
        )
        .unwrap();
        let s1 = view.project_to_original(0..2).unwrap();
        let s2 = view.project_to_original(2..8).unwrap();
        assert_eq!(&orig[s1.clone()], "كِ");
        assert_eq!(&orig[s2.clone()], "تَاب");
        assert_eq!(s1.end, s2.start);
    }

    fn assert_lossless_word_projection(view: &NormalizedView<'_>) {
        let norm_str = view.as_str();
        let mut cursor = 0usize;
        let mut prev_orig_end = 0usize;
        for (idx, ch) in norm_str.char_indices() {
            if ch.is_whitespace() {
                if cursor < idx {
                    let orig = view.project_to_original(cursor..idx).unwrap();
                    assert!(orig.start < orig.end);
                    assert!(orig.start >= prev_orig_end);
                    assert!(view.original().is_char_boundary(orig.start));
                    assert!(view.original().is_char_boundary(orig.end));
                    prev_orig_end = orig.end;
                }
                cursor = idx + ch.len_utf8();
            }
        }
        if cursor < norm_str.len() {
            let orig = view.project_to_original(cursor..norm_str.len()).unwrap();
            assert!(orig.start < orig.end);
            assert!(orig.start >= prev_orig_end);
            assert!(view.original().is_char_boundary(orig.start));
            assert!(view.original().is_char_boundary(orig.end));
        }
    }

    #[test]
    fn indic_normalize_view_borrows_clean_text_and_never_expands_punctuation_spaces() {
        let opts = IndicNormOptions::new();
        for (script, sample) in [
            (IndicScript::Devanagari, "नमस्ते — दुनिया।"),
            (IndicScript::Bengali, "বাংলা — গান।"),
            (IndicScript::Assamese, "অসমীয়া ৰাজ্য আৰু ভাষা।"),
            (IndicScript::Gurmukhi, "ਪੰਜਾਬੀ ਭਾਸ਼ਾ।"),
            (IndicScript::Gujarati, "ગુજરાતી ભાષા।"),
            (IndicScript::Odia, "ଓଡ଼ିଆ ଵାଣୀ ଓ ୱେବ।"),
            (IndicScript::Tamil, "தமிழ் மொழி."),
            (IndicScript::Telugu, "తెలుగు భాష."),
            (IndicScript::Kannada, "ಕನ್ನಡ ಭಾಷೆ."),
            (IndicScript::Malayalam, "മലയാളം അവൻ."),
            (IndicScript::OlChiki, "ᱥᱟᱱᱛᱟᱲᱤ ᱯᱟᱹᱨᱥᱤ᱾"),
            (IndicScript::MeeteiMayek, "ꯃꯤꯇꯩꯂꯣꯟ ꯑꯁꯤ ꯅꯨꯡꯁꯤ꯫"),
            (IndicScript::SindhiArabic, "سنڌي ڪتاب ۽ کير"),
            (IndicScript::KashmiriArabic, "کٲشُر زَبان تہٕ کِتابؠ"),
        ] {
            let view = indic_normalize_view(sample, script, &opts);
            assert!(
                !view.is_modified(),
                "expected zero-copy fast path for clean {} sample: got '{}'",
                script.as_str(),
                view.as_str()
            );
            assert!(view.edits().is_empty());
        }
    }

    #[test]
    fn malayalam_old_three_codepoint_chillus_contract_before_zwj_deletion() {
        let opts = IndicNormOptions::new();
        // Old 3-codepoint chillus for all 6 Malayalam chillu consonants + standalone ZWJ + two-part vowel + au mark:
        let raw = "അവ\u{0D28}\u{0D4D}\u{200D} ക\u{0D46}\u{0D3E}ള\u{0D33}\u{0D4D}\u{200D} പ\u{0D57}ര\u{0D30}\u{0D4D}\u{200D} ക\u{200D}ഷ \u{0D23}\u{0D4D}\u{200D}\u{0D32}\u{0D4D}\u{200D}\u{0D15}\u{0D4D}\u{200D}";
        let view = indic_normalize_view(raw, IndicScript::Malayalam, &opts);
        assert!(view.is_modified());
        assert_eq!(view.as_str(), "അവൻ കൊളൾ പൌരർ കഷ ൺൽൿ");
        assert_lossless_word_projection(&view);

        // First word "അവൻ" is 9 normalized bytes and projects back to all 15 original bytes ("അവ\u{0D28}\u{0D4D}\u{200D}").
        assert_eq!(view.project_to_original(0..9).unwrap(), 0..15);

        // With normalize_chillus = true, both old ZWJ chillu and atomic chillu expand to C + virama.
        let expanded = indic_normalize_view(
            "അവ\u{0D28}\u{0D4D}\u{200D} അവൻ",
            IndicScript::Malayalam,
            &IndicNormOptions::new().with_normalize_chillus(true),
        );
        assert_eq!(expanded.as_str(), "അവന\u{0D4D} അവന\u{0D4D}");
        assert_lossless_word_projection(&expanded);
    }

    #[test]
    fn devanagari_assamese_gurmukhi_odia_and_dravidian_rules_preserve_phonemic_defaults() {
        // Devanagari precomposed nukta + Marathi chandra A + pipe + visarga colon:
        let dev = indic_normalize_view(
            "\u{0958}\u{095B} \u{0972}क्टोबर अंत:|",
            IndicScript::Devanagari,
            &IndicNormOptions::new(),
        );
        assert_eq!(dev.as_str(), "\u{0915}\u{093C}\u{091C}\u{093C} एक्टोबर अंतः।");
        assert_lossless_word_projection(&dev);

        let dev_no_nukta = indic_normalize_view(
            "\u{0958}\u{095B}",
            IndicScript::Devanagari,
            &IndicNormOptions::new().with_remove_nuktas(true),
        );
        assert_eq!(dev_no_nukta.as_str(), "कज");
        assert_eq!(dev_no_nukta.project_to_original(0..3).unwrap(), 0..3);
        assert_eq!(dev_no_nukta.project_to_original(3..6).unwrap(), 3..6);

        // Assamese preserves ৰ (U+09F0) and ৱ (U+09F1) by default, and remaps only when requested:
        let as_raw = "অসমী\u{09DF}া ৰাজ্য ৱেব|";
        let as_def = indic_normalize_view(as_raw, IndicScript::Assamese, &IndicNormOptions::new());
        assert_eq!(as_def.as_str(), "অসমীয\u{09BC}া ৰাজ্য ৱেব।");
        let as_remapped = indic_normalize_view(
            as_raw,
            IndicScript::Assamese,
            &IndicNormOptions::new().with_remap_assamese_chars(true),
        );
        assert_eq!(as_remapped.as_str(), "অসমীয\u{09BC}া রাজ্য বেব।");

        // Gurmukhi two-part independent vowels + optional addak/tippi:
        let pa_raw = "\u{0A05}\u{0A3E}ਦਮੀ \u{0A72}\u{0A3F}ੱਕ \u{0A73}\u{0A42}ਠ|";
        let pa_def = indic_normalize_view(pa_raw, IndicScript::Gurmukhi, &IndicNormOptions::new());
        assert_eq!(pa_def.as_str(), "ਆਦਮੀ ਇੱਕ ਊਠ।");
        assert_lossless_word_projection(&pa_def);

        let pa_exp = indic_normalize_view(
            "ਸੱਤ ਪੰਜਾਬ",
            IndicScript::Gurmukhi,
            &IndicNormOptions::new()
                .with_canonicalize_gurmukhi_addak(true)
                .with_canonicalize_gurmukhi_tippi(true),
        );
        assert_eq!(pa_exp.as_str(), "ਸਤ\u{0A4D}ਤ ਪ\u{0A02}ਜਾਬ");
        assert_lossless_word_projection(&pa_exp);

        // Odia corrects two-part AI (\u{0B47}\u{0B56} -> \u{0B48} `ୈ`) and preserves \u{0B35} `ଵ` by default:
        let or_raw = "କ\u{0B47}\u{0B56}ଳାସ କ\u{0B47}\u{0B3E}ଣ ଵାଣୀ\u{0B64}";
        let or_def = indic_normalize_view(or_raw, IndicScript::Odia, &IndicNormOptions::new());
        assert_eq!(or_def.as_str(), "କୈଳାସ কোଣ".replace("কো", "କୋ") + " ଵାଣୀ।");
        assert_lossless_word_projection(&or_def);

        let or_folded = indic_normalize_view(
            "ଵାଣୀ ୱେବ",
            IndicScript::Odia,
            &IndicNormOptions::new().with_canonicalize_oriya_va(true),
        );
        assert_eq!(or_folded.as_str(), "ବାଣୀ ବେବ");

        // Tamil, Telugu, and Kannada multi-part dependent vowels:
        let ta = indic_normalize_view(
            "க\u{0BC6}\u{0BBE}ம\u{0BC7}\u{0BBE} \u{0B92}\u{0BD7}வை\u{0BE4}",
            IndicScript::Tamil,
            &IndicNormOptions::new(),
        );
        assert_eq!(ta.as_str(), "கொமோ ஔவை।");
        assert_lossless_word_projection(&ta);

        let te = indic_normalize_view(
            "క\u{0C46}\u{0C56}లాసం\u{0C64}",
            IndicScript::Telugu,
            &IndicNormOptions::new(),
        );
        assert_eq!(te.as_str(), "కైలాసం।");

        let kn = indic_normalize_view(
            "ಕ\u{0CC6}\u{0CC2}\u{0CD5}ಟ ಕ\u{0CBF}\u{0CD5}ರ್ತಿ\u{0CE4}",
            IndicScript::Kannada,
            &IndicNormOptions::new(),
        );
        assert_eq!(kn.as_str(), "ಕೋಟ ಕೀರ್ತಿ।");
        assert_lossless_word_projection(&kn);
    }

    #[test]
    fn brahmi_nasal_modes_roundtrip_with_monotonic_projection() {
        let strict = indic_normalize_view(
            "गङ्गा पञ्च",
            IndicScript::Devanagari,
            &IndicNormOptions::new().with_nasals_mode(IndicNasalMode::ToAnusvaaraStrict),
        );
        assert_eq!(strict.as_str(), "गंगा पंच");
        assert_lossless_word_projection(&strict);

        let relaxed = indic_normalize_view(
            "जन्म",
            IndicScript::Devanagari,
            &IndicNormOptions::new().with_nasals_mode(IndicNasalMode::ToAnusvaaraRelaxed),
        );
        assert_eq!(relaxed.as_str(), "जंम");
        assert_lossless_word_projection(&relaxed);

        let expanded = indic_normalize_view(
            "गंगा पंच हिंदी",
            IndicScript::Devanagari,
            &IndicNormOptions::new().with_nasals_mode(IndicNasalMode::ToNasalConsonants),
        );
        assert_eq!(expanded.as_str(), "गङ्गा पञ्च हिन्दी");
        assert_lossless_word_projection(&expanded);
    }

    #[test]
    fn sindhi_and_kashmiri_rtl_presets_preserve_language_specific_phonemes() {
        // Sindhi: Arabic Kaf U+0643 -> Swash Kaf U+06AA (ڪ), Farsi Yeh U+06CC -> U+064A (ي),
        // while keeping Keheh U+06A9 (ک) distinct from U+06AA (ڪ) and stripping tashkeel/tatweel.
        let sd_raw = "كِتَـاب کير سنڌى ہن";
        let sd = indic_normalize_view(sd_raw, IndicScript::SindhiArabic, &IndicNormOptions::new());
        assert!(sd.is_modified());
        assert_eq!(sd.as_str(), "ڪتاب کير سنڌي هن");
        assert_lossless_word_projection(&sd);

        // Kashmiri: preserves U+0620 (ؠ), U+065F (ٟ), and vocalization marks (َ ُ ِ ٔ ٕ ٖ ٗ ٚ ٛ),
        // while folding Arabic Kaf U+0643 -> U+06A9, Arabic Yeh U+064A -> U+06CC, and decomposing U+0673.
        let ks_raw = "كٲشُر كِتـابؠ \u{0673} يِہ";
        let ks = indic_normalize_view(
            ks_raw,
            IndicScript::KashmiriArabic,
            &IndicNormOptions::new(),
        );
        assert!(ks.is_modified());
        assert_eq!(ks.as_str(), "کٲشُر کِتابؠ ا\u{065F} یِہ");
        assert_lossless_word_projection(&ks);
    }

    #[test]
    fn sd_and_ks_dynamic_chunk_normalizers_preserve_fast_path_and_project_mixed_scripts() {
        let limits = SegmenterLimits::new();

        // Unmodified mixed Perso-Arabic + Devanagari text stays on the Cow::Borrowed fast path.
        let sd_clean = "سنڌي ڪتاب ۽ٻه اسڪول ۾۔ सिन्धी पुस्तक।";
        let sd_fast = sd_normalize_view(sd_clean, &limits).unwrap();
        assert!(!sd_fast.is_modified());
        assert_eq!(sd_fast.as_str(), sd_clean);

        let ks_clean = "کٲشُر کِتابؠ سٟتؠ مَنٛز۔ कॉशुर किताब।";
        let ks_fast = ks_normalize_view(ks_clean, &limits).unwrap();
        assert!(!ks_fast.is_modified());
        assert_eq!(ks_fast.as_str(), ks_clean);

        // Mixed-script edits normalize Perso-Arabic and Devanagari chunks independently while
        // keeping ASCII '|' untouched inside Latin chunks and mapping every word back losslessly.
        let sd_mixed = "Hello | كِتَـاب کير ٻڄڏڳ ۽ اسكول ۾۔ \u{0958}लम:";
        let sd_view = sd_normalize_view(sd_mixed, &limits).unwrap();
        assert!(sd_view.is_modified());
        assert_eq!(
            sd_view.as_str(),
            "Hello | ڪتاب کير ٻڄڏڳ ۽ اسڪول ۾۔ क\u{093C}लमः"
        );
        assert_lossless_word_projection(&sd_view);

        let ks_mixed = "كٲشُر كِتـابؠ \u{0673} سٟتؠ مَنٛز۔ \u{095B}बान|";
        let ks_view = ks_normalize_view_with_options(
            ks_mixed,
            &IndicNormOptions::new().with_remove_nuktas(true),
            &limits,
        )
        .unwrap();
        assert!(ks_view.is_modified());
        assert_eq!(ks_view.as_str(), "کٲشُر کِتابؠ ا\u{065F} سٟتؠ مَنٛز۔ जबान।");
        assert_lossless_word_projection(&ks_view);

        // Input length limit violation returns SpacyError::InvalidInput.
        let tiny = SegmenterLimits::new().with_max_input_bytes(4);
        assert!(matches!(
            sd_normalize_view("سنڌي", &tiny),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            ks_normalize_view("کٲشُر", &tiny),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    #[test]
    fn orthographic_syllabify_matches_indic_phonetic_rules_and_partitions_words_losslessly() {
        let cases: &[(IndicScript, &str, &[&str])] = &[
            (IndicScript::Devanagari, "नमस्ते", &["न", "म", "स्ते"]),
            (IndicScript::Devanagari, "अंग्रेज़ी", &["अ", "ंग्रे", "ज़ी"]),
            (IndicScript::Devanagari, "क्षत्रिय", &["क्ष", "त्रि", "य"]),
            (IndicScript::Devanagari, "नमः", &["न", "म", "ः"]),
            (IndicScript::Bengali, "বাংলা", &["বাংলা"]),
            (IndicScript::Assamese, "অসমীয়া", &["অ", "স", "মী", "য়া"]),
            (IndicScript::Assamese, "ৰাজ্য", &["ৰা", "জ্য"]),
            (IndicScript::Gurmukhi, "ਪੰਜਾਬੀ", &["ਪ", "ੰਜਾ", "ਬੀ"]),
            (IndicScript::Gurmukhi, "ਸੱਤ", &["ਸ", "ੱਤ"]),
            (IndicScript::Gujarati, "ગુજરાતી", &["ગુ", "જ", "રા", "તી"]),
            (IndicScript::Odia, "ଓଡ଼ିଆ", &["ଓ", "ଡ଼ି", "ଆ"]),
            (IndicScript::Tamil, "தமிழ்", &["த", "மி", "ழ்"]),
            (IndicScript::Telugu, "తెలుగు", &["తె", "లు", "గు"]),
            (IndicScript::Kannada, "ಕನ್ನಡ", &["ಕ", "ನ್ನ", "ಡ"]),
            (IndicScript::Malayalam, "മലയാളം", &["മ", "ല", "യാ", "ളം"]),
            (IndicScript::Malayalam, "അവൻ", &["അ", "വ", "ൻ"]),
            (IndicScript::Malayalam, "അവന്റെ", &["അ", "വ", "ന്റെ"]),
            (
                IndicScript::MeeteiMayek,
                "ꯃꯤꯇꯩꯂꯣꯟ",
                &["ꯃꯤ", "ꯇꯩ", "ꯂꯣ", "ꯟ"],
            ),
            (IndicScript::OlChiki, "ᱯᱟᱹᱨᱥᱤ", &["ᱯ", "ᱟᱹ", "ᱨ", "ᱥ", "ᱤ"]),
            (
                IndicScript::KashmiriArabic,
                "کِتابؠ",
                &["کِ", "ت", "ا", "ب", "ؠ"],
            ),
        ];

        for &(script, word, expected) in cases {
            let ranges = orthographic_syllabify(word, script);
            assert!(!ranges.is_empty(), "empty syllables for {word}");
            assert_eq!(ranges[0].start, 0);
            assert_eq!(ranges.last().unwrap().end, word.len());
            for pair in ranges.windows(2) {
                assert!(pair[0].start < pair[0].end);
                assert_eq!(pair[0].end, pair[1].start);
            }
            let pieces: Vec<&str> = ranges.iter().map(|r| &word[r.clone()]).collect();
            assert_eq!(
                pieces,
                expected,
                "syllabification mismatch for {} ({})",
                word,
                script.as_str()
            );
        }
    }
}
