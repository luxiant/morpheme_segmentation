//! Tamil (`ta`) Nannool reverse-punarchi and postpositional agglutinative segmenter.
//!
//! Combines `tamil-toolkit` (`Apache-2.0`) Nannool punarchi, clitic, 8-case *vēṟṟumai*, and
//! Graul/Madras verbal paradigms, `thamizhi-morph` (`Apache-2.0`) morphotactic rules and verified
//! closed-class/adjectival/adverbial lexicons, and Wiktionary (`CC BY-SA 4.0`) non-derived Tamil
//! stems without external `foma` binaries or copyleft hyphenation/word-list data.

use std::collections::BTreeSet;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "bundled-dicts")]
use std::sync::OnceLock;

use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::{Result, SpacyError};

use crate::chunk::line_chunk_ranges;
use crate::engines::affix_fst::{
    FstAnalysisFormat, SandhiAgglutinativeEngine, SandhiStemEntry, ScannedTokenKind,
    WordPunctScanner, WordPunctScannerConfig, project_analyzed_words,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::b::ta_lex;
#[cfg(feature = "bundled-dicts")]
use crate::lexicon::BoundedResourceLoader;
use crate::limits::SegmenterLimits;
use crate::norm::{IndicNormOptions, IndicScript, NormalizedView, indic_normalize_view};
use crate::span::{RawMorphemeSpan, validate_monotonic_spans};

// DD:F-1 — Isolate Tamil segmentation completely from tamil-hyphen and GPL open-tamil/AUKBC word lists.
// DD:F-2 — Execute deterministic Nannool reverse-punarchi and suffix-slot lookups with i64 integer costs.
// DD:F-3 — Preserve lossless Tamil UTF-8 byte spans across pulli clusters, glides, and u-drop restorations.
// DD:F-4 — Share immutable Tamil tries and rules via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Validate that uncompressed ta_words.zlib stays within bundled lexicon byte ceilings.
// DD:DQ-11 — Enforce SegmenterLimits byte, entry, and FST visit bounds on external Tamil resources.
// DD:DQ-47 — Scan newline chunks with WordPunctScannerConfig::indic_abugida and project 3 granularities.
// DD:DQ-62 — Support optional external .hfstol FstRuntime overrides on TamilSegmenter.
// DD:DQ-90 — Apply monotonic Tamil script normalization via indic_normalize_view when enabled.
// DD:DQ-95 — Activate Tamil ("ta") under Archetype B while preserving deferred O-5 tracking.
// DD:DQ-96 — Use SandhiAgglutinativeEngine bounded search and atomic projection on fused vowel junctions.
// DD:DQ-98 — Implement Nannool reverse-punarchi, discourse clitics, 8 cases, plurals, and verb paradigms.
// DD:DQ-101 — Enforce SpacyError::Config when bundled-dicts is disabled without explicit lexicon overrides.

pub use ta_lex::{TA_STOP_WORDS, ta_like_num};

#[cfg(feature = "bundled-dicts")]
const MAX_BUNDLED_TA_RAW_BYTES: usize = 1_800_000;

#[cfg(feature = "bundled-dicts")]
static BUNDLED_TA_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/ta_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_TA_CORE: OnceLock<Arc<TamilCoreData>> = OnceLock::new();

#[derive(Debug, Clone)]
struct TamilCoreData {
    engine: SandhiAgglutinativeEngine,
    scanner: WordPunctScanner,
}

fn build_ta_scanner() -> Result<WordPunctScanner> {
    let config = WordPunctScannerConfig::indic_abugida()
        .with_preserve_internal_hyphen(true)
        .with_preserve_internal_apostrophe(true)
        .with_split_digit_letter_transitions(false)
        .with_group_repeated_end_punct(false);
    let exceptions = ta_lex::build_ta_exceptions();
    WordPunctScanner::with_exceptions(config, exceptions)
}

#[cfg(feature = "bundled-dicts")]
fn parse_ta_bundled_lexicon(text: &str) -> Result<(Vec<String>, Vec<SandhiStemEntry>)> {
    let mut lines = text.lines();
    let Some(header) = lines.next() else {
        return Err(SpacyError::Serialization {
            format: "ta_words",
            message: String::from("bundled Tamil lexicon is empty"),
        });
    };
    if header.trim() != "#TA_LEX_V1" {
        return Err(SpacyError::Serialization {
            format: "ta_words",
            message: format!("unexpected Tamil lexicon header '{header}'"),
        });
    }

    let mut section = "";
    let mut abbrevs = Vec::new();
    let mut stems = Vec::with_capacity(11_000);

    for raw_line in lines {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('@') {
            section = line.trim();
            continue;
        }
        match section {
            "@ABBREV" => {
                abbrevs.push(String::from(line.trim()));
            }
            "@STEMS" => {
                let mut cols = line.split('\t');
                let (Some(surf), Some(lem), Some(pcode), Some(mask_hex)) =
                    (cols.next(), cols.next(), cols.next(), cols.next())
                else {
                    continue;
                };
                if surf.is_empty() || lem.is_empty() {
                    continue;
                }
                let mask = u32::from_str_radix(mask_hex, 16).unwrap_or(1);
                let is_bound = (mask & ta_lex::CAT_TA_BOUND_OBL) != 0
                    && (mask & !ta_lex::CAT_TA_BOUND_OBL) == 0;
                let base_cost = if surf == lem { 0 } else { 120 };
                let mut entry = SandhiStemEntry::new(surf, lem, "TA_LEX")
                    .with_category_mask(mask)
                    .with_base_cost(base_cost)
                    .with_bound(is_bound);
                if let Some(upos) = ta_lex::parse_ta_pos_code(pcode) {
                    entry = entry.with_upos(upos);
                }
                stems.push(entry);
            }
            _ => {}
        }
    }

    Ok((abbrevs, stems))
}

fn parse_inline_ta_stem(raw: &str) -> Option<SandhiStemEntry> {
    let trimmed = raw.trim().trim_start_matches('\u{FEFF}');
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let cols: Vec<&str> = trimmed.split('\t').collect();
    let surf = cols[0].trim();
    if surf.is_empty() {
        return None;
    }
    let lem = cols
        .get(1)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or(surf);
    let mut entry = SandhiStemEntry::new(surf, lem, "TA_USER_STEM").with_category_mask(u32::MAX);
    if let Some(p) = cols
        .get(2)
        .and_then(|c| ta_lex::parse_ta_pos_code(c.trim()))
    {
        entry = entry.with_upos(p);
    }
    Some(entry)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_ta_core() -> Result<Arc<TamilCoreData>> {
    if let Some(existing) = BUNDLED_TA_CORE.get() {
        return Ok(Arc::clone(existing));
    }
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_TA_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    if raw_bytes.len() > MAX_BUNDLED_TA_RAW_BYTES {
        return Err(SpacyError::Config(format!(
            "bundled Tamil dictionary uncompressed size ({}) exceeds 1,800,000 B cap",
            raw_bytes.len()
        )));
    }
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Tamil dictionary is not valid UTF-8: {e}"),
    })?;
    let (_abbrevs, stems) = parse_ta_bundled_lexicon(text)?;
    let scanner = build_ta_scanner()?;
    let engine = SandhiAgglutinativeEngine::new(
        "ta",
        stems,
        ta_lex::build_ta_affix_rules(true),
        ta_lex::build_ta_sandhi_rules(true),
    )?
    .with_oov_guesser(ta_lex::build_ta_oov_guesser());
    let built = Arc::new(TamilCoreData { engine, scanner });
    if BUNDLED_TA_CORE.set(Arc::clone(&built)).is_err()
        && let Some(raced) = BUNDLED_TA_CORE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(built)
}

/// Configuration options for [`TamilSegmenter`].
#[derive(Debug, Clone)]
pub struct TamilOptions {
    /// Detach glide-separated and base-aligned discourse clitics (`-உம்`, `-ஆ`, `-ஏ`, `-ஓ`,
    /// `-தான்`, `-மட்டும்`, `-கூட`) in [`SegmentationGranularity::CliticSplit`] (`true` by default).
    pub split_clitics: bool,
    /// Apply Stage 1 monotonic Tamil script normalization (`true` by default).
    pub normalize_indic_script: bool,
    /// Enable phonological ending OOV stem inference (`true` by default).
    pub enable_oov_stem_guesser: bool,
    /// When `true`, ignores the embedded Tamil dictionary and uses only caller-supplied resources.
    pub replace_bundled_lexicon: bool,
    /// Additional Tamil stems (`<surface>` or `<surface>\t<lemma>[\t<pos>]`).
    pub additional_stems: BTreeSet<Box<str>>,
    /// Optional path to an external UTF-8 TSV user stem lexicon loaded via [`BoundedResourceLoader`].
    pub external_dict_path: Option<PathBuf>,
    /// Optional path to an external `.hfstol` transducer loaded via [`crate::lexicon::FstRuntime`].
    pub external_hfstol_path: Option<PathBuf>,
    /// Tag format expected when decoding [`Self::external_hfstol_path`] (`PlusSeparated` by default).
    pub fst_format: FstAnalysisFormat,
    /// Resource, entry, and FST traversal limits enforced during loading and segmentation.
    pub limits: SegmenterLimits,
}

impl Default for TamilOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl TamilOptions {
    /// Creates default [`TamilOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            split_clitics: true,
            normalize_indic_script: true,
            enable_oov_stem_guesser: true,
            replace_bundled_lexicon: false,
            additional_stems: BTreeSet::new(),
            external_dict_path: None,
            external_hfstol_path: None,
            fst_format: FstAnalysisFormat::PlusSeparated,
            limits: SegmenterLimits::default(),
        }
    }

    /// Configures whether discourse clitics detach in `CliticSplit`.
    #[must_use]
    pub const fn with_split_clitics(mut self, split: bool) -> Self {
        self.split_clitics = split;
        self
    }

    /// Enables or disables Stage 1 monotonic Tamil script normalization.
    #[must_use]
    pub const fn with_normalize_indic_script(mut self, normalize: bool) -> Self {
        self.normalize_indic_script = normalize;
        self
    }

    /// Enables or disables phonological OOV stem inference.
    #[must_use]
    pub const fn with_enable_oov_stem_guesser(mut self, enable: bool) -> Self {
        self.enable_oov_stem_guesser = enable;
        self
    }

    /// Appends custom Tamil stems (`<surface>` or `<surface>\t<lemma>`) to the active lexicon.
    #[must_use]
    pub fn with_additional_stems<I, S>(mut self, stems: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for item in stems {
            let trimmed = item.as_ref().trim();
            if !trimmed.is_empty() {
                self.additional_stems.insert(Box::from(trimmed));
            }
        }
        self
    }

    /// Replaces the bundled Tamil lexicon exclusively with `stems`.
    #[must_use]
    pub fn with_replace_stems<I, S>(mut self, stems: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.replace_bundled_lexicon = true;
        self.additional_stems.clear();
        self.with_additional_stems(stems)
    }

    /// Attaches an external UTF-8 TSV stem lexicon at `path`.
    #[must_use]
    pub fn with_external_dict_path(mut self, path: impl AsRef<Path>) -> Self {
        self.external_dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Replaces the bundled lexicon exclusively with the external TSV dictionary at `path`.
    #[must_use]
    pub fn with_replace_dict_path(mut self, path: impl AsRef<Path>) -> Self {
        self.replace_bundled_lexicon = true;
        self.external_dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Attaches an external `.hfstol` morphological transducer file at `path`.
    #[must_use]
    pub fn with_external_hfstol_path(mut self, path: impl AsRef<Path>) -> Self {
        self.external_hfstol_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Overrides the [`FstAnalysisFormat`] used for [`Self::external_hfstol_path`].
    #[must_use]
    pub const fn with_fst_format(mut self, fst_format: FstAnalysisFormat) -> Self {
        self.fst_format = fst_format;
        self
    }

    /// Overrides [`SegmenterLimits`] enforced during external resource loading.
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns `true` when filesystem dictionary or `.hfstol` paths are configured (`is_serializable() == false`).
    #[must_use]
    pub const fn uses_external_resources(&self) -> bool {
        self.external_dict_path.is_some() || self.external_hfstol_path.is_some()
    }
}

/// Pure-Rust Tamil (`ta`) Nannool reverse-punarchi and agglutinative segmenter.
#[derive(Debug, Clone)]
pub struct TamilSegmenter {
    core: Arc<TamilCoreData>,
    normalize_indic_script: bool,
}

impl TamilSegmenter {
    /// Constructs a [`TamilSegmenter`] with default [`TamilOptions`] and the bundled lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when compiled without `bundled-dicts`.
    pub fn new() -> Result<Self> {
        Self::with_options(TamilOptions::new())
    }

    /// Constructs a [`TamilSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] if `bundled-dicts` is disabled without custom stems, an
    /// external dictionary, or an external `.hfstol` file, or propagates bounded I/O errors.
    pub fn with_options(options: TamilOptions) -> Result<Self> {
        let has_custom = !options.additional_stems.is_empty()
            || options.external_dict_path.is_some()
            || options.external_hfstol_path.is_some();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon
            && !has_custom
            && options.split_clitics
            && options.enable_oov_stem_guesser
        {
            let core = bundled_ta_core()?;
            return Ok(Self {
                core,
                normalize_indic_script: options.normalize_indic_script,
            });
        }

        #[cfg(not(feature = "bundled-dicts"))]
        if !has_custom {
            return Err(SpacyError::Config(String::from(
                "TamilSegmenter requires `bundled-dicts` or explicit stems / external dictionary / `.hfstol` via TamilOptions",
            )));
        }

        let mut stems = Vec::new();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon {
            let loader = BoundedResourceLoader::new(options.limits);
            let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_TA_WORDS_ZLIB)?;
            BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                format: "utf8",
                message: format!("bundled Tamil dictionary is not valid UTF-8: {e}"),
            })?;
            let (_b_abbrevs, b_stems) = parse_ta_bundled_lexicon(text)?;
            stems = b_stems;
        }

        let mut inline_user_stems = Vec::new();
        for raw in &options.additional_stems {
            if let Some(entry) = parse_inline_ta_stem(raw) {
                if options.replace_bundled_lexicon && stems.is_empty() {
                    stems.push(entry.clone());
                }
                inline_user_stems.push(entry);
            }
        }

        let scanner = build_ta_scanner()?;
        let mut engine = SandhiAgglutinativeEngine::new(
            "ta",
            stems,
            ta_lex::build_ta_affix_rules(options.split_clitics),
            ta_lex::build_ta_sandhi_rules(options.split_clitics),
        )?;
        if options.enable_oov_stem_guesser {
            engine = engine.with_oov_guesser(ta_lex::build_ta_oov_guesser());
        }
        if !inline_user_stems.is_empty() {
            engine = engine.with_user_stems(inline_user_stems)?;
        }
        if let Some(ref dict_path) = options.external_dict_path {
            engine = engine.with_user_stems_file(dict_path, &options.limits)?;
        }
        if let Some(ref fst_path) = options.external_hfstol_path {
            engine =
                engine.with_external_hfstol_file(fst_path, options.fst_format, &options.limits)?;
        }

        Ok(Self {
            core: Arc::new(TamilCoreData { engine, scanner }),
            normalize_indic_script: options.normalize_indic_script,
        })
    }
}

impl RawSegmenter for TamilSegmenter {
    fn lang_code(&self) -> &str {
        "ta"
    }

    fn default_granularity(&self) -> SegmentationGranularity {
        SegmentationGranularity::CliticSplit
    }

    fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
        line_chunk_ranges(text)
    }

    fn normalize<'a>(&self, chunk: &'a str) -> Result<NormalizedView<'a>> {
        if self.normalize_indic_script {
            Ok(indic_normalize_view(
                chunk,
                IndicScript::Tamil,
                &IndicNormOptions::new(),
            ))
        } else {
            Ok(NormalizedView::identity(chunk))
        }
    }

    fn segment_normalized(
        &self,
        view: &NormalizedView<'_>,
        granularity: SegmentationGranularity,
        limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>> {
        let norm_text = view.as_str();
        limits.validate_input_len(norm_text)?;
        if norm_text.is_empty() {
            return Ok(Vec::new());
        }

        let tokens = self.core.scanner.scan_line(norm_text);
        let mut out_spans = Vec::with_capacity(tokens.len());

        for tok in tokens {
            let orig_span = view.project_to_original(tok.span.clone())?;
            let orig_surface = &view.original()[orig_span.clone()];
            match tok.kind {
                ScannedTokenKind::Exception(exc_idx) => {
                    let mut word = self
                        .core
                        .scanner
                        .expand_exception(norm_text, tok.span, exc_idx)?;
                    if view.is_modified() {
                        word.orig_span = orig_span;
                        for m in &mut word.morphemes {
                            if !m.orig_span.is_empty() {
                                m.orig_span = view.project_to_original(m.orig_span.clone())?;
                            }
                        }
                    }
                    out_spans.extend(project_analyzed_words(
                        view.original(),
                        &[word],
                        granularity,
                    )?);
                }
                ScannedTokenKind::Punct => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "TA_PUNCT")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Punct),
                    );
                }
                ScannedTokenKind::Symbol => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "TA_SYM")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Sym),
                    );
                }
                ScannedTokenKind::UrlOrEmail => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "TA_URL")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::X),
                    );
                }
                ScannedTokenKind::Numeric => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "TA_NUM")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Num),
                    );
                }
                ScannedTokenKind::Word => {
                    let word_spans =
                        self.core
                            .engine
                            .analyze_and_project(view, tok.span, granularity)?;
                    out_spans.extend(word_spans);
                }
            }
        }

        validate_monotonic_spans(view.original(), &out_spans)?;
        Ok(out_spans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "bundled-dicts")]
    use crate::engines::run_segmentation_pipeline;

    #[test]
    fn ta_lexical_attributes_support_decomposed_nfc_and_traditional_numerals() {
        assert_eq!(TA_STOP_WORDS.len(), 125);
        assert!(TA_STOP_WORDS.windows(2).all(|w| w[0] < w[1]));
        // Both decomposed (\u{0BC6}\u{0BBE}) and canonical NFC (\u{0BCA}) spellings of "பத்தொன்பது":
        assert!(ta_like_num("பத்தெ\u{0BBE}ன்பது"));
        assert!(ta_like_num("பத்தொன்பது"));
        // Traditional Tamil numeral symbols ௰ (10), ௱ (100), ௲ (1000):
        assert!(ta_like_num("௰"));
        assert!(ta_like_num("௱"));
        assert!(ta_like_num("௲"));
        assert!(ta_like_num("௨௰"));
        assert!(!ta_like_num("மரம்"));
    }

    #[cfg(feature = "bundled-dicts")]
    #[test]
    fn tamil_segmenter_handles_oblique_cases_plurals_clitics_and_protected_roots() {
        let seg = TamilSegmenter::new().unwrap();
        let limits = SegmenterLimits::default();

        // Citation nouns ending in -ஐ stay whole ("மலை", "குழந்தை").
        for root in ["மலை", "குழந்தை", "வேலை"] {
            let spans = run_segmentation_pipeline(
                &seg,
                root,
                SegmentationGranularity::CliticSplit,
                &limits,
            )
            .unwrap();
            assert_eq!(spans.len(), 1);
            assert_eq!(spans[0].lemma.as_deref(), Some(root));
        }

        // Oblique -த்து- + locative -இல் ("மரத்தில்" -> lemma "மரம்") and glide clitic ("மலையும்" -> "மலை" + "யும்").
        let text = "திரு. குமார் மரத்தில் மலையும் பார்த்தார்.";
        let spans =
            run_segmentation_pipeline(&seg, text, SegmentationGranularity::CliticSplit, &limits)
                .unwrap();
        let surfaces: Vec<&str> = spans.iter().map(|s| &text[s.orig_span.clone()]).collect();
        assert_eq!(surfaces[0], "திரு.");
        assert!(surfaces.contains(&"மரத்தில்"));
        let maram = spans
            .iter()
            .find(|s| &text[s.orig_span.clone()] == "மரத்தில்")
            .unwrap();
        assert_eq!(maram.lemma.as_deref(), Some("மரம்"));
        assert!(surfaces.contains(&"மலை"));
        assert!(surfaces.contains(&"யும்"));
    }
}
