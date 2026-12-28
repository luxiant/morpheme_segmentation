//! Archetype B line-level scanner, 3-tier granularity byte projector, bounded affix-stripping
//! state machine, monotonic RTL normalization builders, and Semitic clitic compatibility contracts.
//!
//! Provides shared `Send + Sync` Layer 3 infrastructure for the 9 Archetype B agglutinative,
//! clitic, and FST language families (`id`/`ms`, `tl`, `fa`, `ur`, `he`, `ar`, `tr`, `fi`, `hu`)
//! without backtracking regular expressions or `spacy_language::Language` dependencies.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::{Result, SpacyError};

pub use crate::chunk::{NonEmptyLines, iter_nonempty_lines, line_chunk_ranges};
use crate::chunk::{ScriptChunker, ScriptGroup};
use crate::engines::SegmentationGranularity;
use crate::lexicon::{FstRuntime, SafeDoubleArrayTrie};
use crate::norm::{EditSegment, NormalizedView};
use crate::span::{RawMorphemeSpan, RawSubMorpheme, validate_monotonic_spans};

// DD:F-3 — Enforce non-empty, contiguous, whitespace-free UTF-8 byte spans across granularity projections.
// DD:F-4 — Enforce #![deny(unsafe_code)], Send + Sync Arc structures, BTreeMap/BTreeSet determinism, and search caps.
// DD:DQ-4 — Provide clean-room pure-Rust affix and clitic engines without copyleft code.
// DD:DQ-8 — Project AnalyzedWord across WordWithMorph, CliticSplit (Archetype B default), and MorphemeSplit.
// DD:DQ-9 — Keep Layer 3 Archetype B engines decoupled from spacy_language::Language.
// DD:DQ-10 — Preserve Cow::Borrowed fast path and piecewise monotonic EditSegment reverse byte projection.
// DD:DQ-46 — Establish shared Archetype B scanning, projection, affix-stripping, and monotonic RTL normalization core.
// DD:DQ-47 — Combine newline chunking, WordPunctScanner, whitespace-free RTL normalization, and 3-tier span projection.
// DD:DQ-49 — Bound affix stripping depth and candidate branching with SafeDoubleArrayTrie root verification.
// DD:DQ-50 — Preserve discontinuous infixes inside contiguous stem spans while recording RawSubMorpheme offsets.
// DD:O-3 — Establish AffixRuleMachine and CliticCompatibilityEngine contracts for Archetype B.

/// Default maximum sequential affix-stripping depth per word in [`AffixRuleMachine`] (`6`).
pub const DEFAULT_MAX_AFFIX_STRIP_DEPTH: usize = 6;

/// Default maximum candidate branches explored per word in [`AffixRuleMachine`] (`64`).
pub const DEFAULT_MAX_AFFIX_BRANCH_CANDIDATES: usize = 64;

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<WordPunctScanner>();
    assert_send_sync::<AffixRuleMachine>();
    assert_send_sync::<RtlCharNormalizer>();
    assert_send_sync::<CliticCompatibilityEngine>();
};

// ---------------------------------------------------------------------------
// AnalyzedWord Intermediate Representation & Stage 3 Granularity Projector
// ---------------------------------------------------------------------------

/// Structural role assigned to a constituent morpheme inside an [`AnalyzedWord`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MorphemeRole {
    /// Leading syntactic clitic (split in `CliticSplit` and `MorphemeSplit`).
    Proclitic,
    /// Bound derivational or inflectional prefix (split only in `MorphemeSplit`).
    Prefix,
    /// Discontinuous stem-internal infix (kept inside its host stem across all granularities).
    Infix,
    /// Partial or full reduplication segment (kept attached to its stem core).
    Redup,
    /// Lexical root or stem core.
    Stem,
    /// Bound derivational or inflectional suffix (split only in `MorphemeSplit`).
    Suffix,
    /// Trailing syntactic clitic or copula clitic (split in `CliticSplit` and `MorphemeSplit`).
    Enclitic,
    /// Punctuation slice.
    Punct,
    /// Currency, mathematical, or emoji symbol slice.
    Symbol,
}

impl MorphemeRole {
    /// Returns the canonical lowercase identifier for this [`MorphemeRole`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Proclitic => "proclitic",
            Self::Prefix => "prefix",
            Self::Infix => "infix",
            Self::Redup => "redup",
            Self::Stem => "stem",
            Self::Suffix => "suffix",
            Self::Enclitic => "enclitic",
            Self::Punct => "punct",
            Self::Symbol => "symbol",
        }
    }

    /// Returns `true` when this morpheme role detaches as an independent token under `granularity`.
    #[must_use]
    pub const fn is_independent_in(self, granularity: SegmentationGranularity) -> bool {
        match granularity {
            SegmentationGranularity::WordWithMorph => false,
            SegmentationGranularity::CliticSplit => matches!(
                self,
                Self::Proclitic | Self::Enclitic | Self::Punct | Self::Symbol
            ),
            SegmentationGranularity::MorphemeSplit => matches!(
                self,
                Self::Proclitic
                    | Self::Prefix
                    | Self::Suffix
                    | Self::Enclitic
                    | Self::Punct
                    | Self::Symbol
            ),
        }
    }
}

/// Constituent morpheme descriptor inside an [`AnalyzedWord`].
///
/// Zero-length ranges (`orig_span.start == orig_span.end`) represent fused morphosyntactic
/// features that contribute `feats` without producing empty token slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzedMorpheme {
    /// Structural role governing Stage 3 boundary detachment.
    pub role: MorphemeRole,
    /// Half-open UTF-8 byte range (`start..end`) in the original chunk text.
    pub orig_span: Range<usize>,
    /// Optional normalized surface override (`NORM`) when detached as an independent token.
    pub norm_form: Option<Box<str>>,
    /// Optional base lemma (`LEMMA`).
    pub lemma: Option<Box<str>>,
    /// Optional coarse Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Deterministically sorted morphological feature key-value pairs.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Static diagnostic identifier of the rule or lexicon entry that produced this morpheme.
    pub rule_tag: &'static str,
}

impl AnalyzedMorpheme {
    /// Creates an [`AnalyzedMorpheme`] with `role`, `orig_span`, and `rule_tag`.
    #[must_use]
    pub fn new(role: MorphemeRole, orig_span: Range<usize>, rule_tag: &'static str) -> Self {
        Self {
            role,
            orig_span,
            norm_form: None,
            lemma: None,
            upos: None,
            feats: BTreeMap::new(),
            rule_tag,
        }
    }

    /// Sets the normalized surface form (`NORM`).
    #[must_use]
    pub fn with_norm_form(mut self, norm_form: impl Into<Box<str>>) -> Self {
        self.norm_form = Some(norm_form.into());
        self
    }

    /// Sets the base lemma (`LEMMA`).
    #[must_use]
    pub fn with_lemma(mut self, lemma: impl Into<Box<str>>) -> Self {
        self.lemma = Some(lemma.into());
        self
    }

    /// Sets the coarse Universal Dependencies part-of-speech tag (`POS`).
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }

    /// Inserts a morphological feature `key=value` pair.
    #[must_use]
    pub fn with_feat(mut self, key: impl Into<Box<str>>, value: impl Into<Box<str>>) -> Self {
        self.feats.insert(key.into(), value.into());
        self
    }

    fn to_raw_sub_morpheme(&self) -> RawSubMorpheme {
        let mut sub = RawSubMorpheme::new(self.orig_span.clone(), self.rule_tag);
        if let Some(ref lem) = self.lemma {
            sub.lemma = Some(lem.clone());
        }
        sub.upos = self.upos;
        sub.feats.clone_from(&self.feats);
        sub
    }
}

/// Intermediate morphological analysis of a single surface word or exception unit produced by
/// Stage 2 Archetype B analyzers before Stage 3 [`SegmentationGranularity`] projection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnalyzedWord {
    /// Half-open UTF-8 byte range (`start..end`) of the full word in the original chunk text.
    pub orig_span: Range<usize>,
    /// Optional word-level normalized surface string (`NORM`).
    pub norm_form: Option<Box<str>>,
    /// Optional word-level base lemma (`LEMMA`).
    pub lemma: Option<Box<str>>,
    /// Optional word-level Universal Dependencies part-of-speech tag (`POS`).
    pub upos: Option<Pos>,
    /// Deterministically sorted word-level morphological features.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Static diagnostic identifier of the word-level analysis path.
    pub rule_tag: &'static str,
    /// Ordered constituent morphemes covering or annotating [`Self::orig_span`].
    pub morphemes: Vec<AnalyzedMorpheme>,
}

impl AnalyzedWord {
    /// Creates a single-unit [`AnalyzedWord`] covering `orig_span` with `rule_tag`.
    #[must_use]
    pub fn new(orig_span: Range<usize>, rule_tag: &'static str) -> Self {
        Self {
            orig_span,
            norm_form: None,
            lemma: None,
            upos: None,
            feats: BTreeMap::new(),
            rule_tag,
            morphemes: Vec::new(),
        }
    }

    /// Sets the word-level normalized surface string (`NORM`).
    #[must_use]
    pub fn with_norm_form(mut self, norm_form: impl Into<Box<str>>) -> Self {
        self.norm_form = Some(norm_form.into());
        self
    }

    /// Sets the word-level base lemma (`LEMMA`).
    #[must_use]
    pub fn with_lemma(mut self, lemma: impl Into<Box<str>>) -> Self {
        self.lemma = Some(lemma.into());
        self
    }

    /// Sets the word-level Universal Dependencies part-of-speech tag (`POS`).
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }

    /// Inserts a word-level morphological feature `key=value` pair.
    #[must_use]
    pub fn with_feat(mut self, key: impl Into<Box<str>>, value: impl Into<Box<str>>) -> Self {
        self.feats.insert(key.into(), value.into());
        self
    }

    /// Replaces the constituent [`AnalyzedMorpheme`] list.
    #[must_use]
    pub fn with_morphemes(mut self, morphemes: Vec<AnalyzedMorpheme>) -> Self {
        self.morphemes = morphemes;
        self
    }

    /// Appends a single constituent [`AnalyzedMorpheme`].
    pub fn push_morpheme(&mut self, morpheme: AnalyzedMorpheme) {
        self.morphemes.push(morpheme);
    }
}

/// Projects an [`AnalyzedWord`] into one or more non-empty, monotonic [`RawMorphemeSpan`] records
/// according to `granularity`.
///
/// - [`SegmentationGranularity::WordWithMorph`] always emits a single span covering
///   `word.orig_span` and attaches non-empty constituent morphemes to `sub_morphemes`.
/// - [`SegmentationGranularity::CliticSplit`] detaches contiguous, whitespace-free leading
///   [`MorphemeRole::Proclitic`] and trailing [`MorphemeRole::Enclitic`] (plus standalone
///   `Punct`/`Symbol`) items while keeping prefixes, infixes, reduplications, stems, and suffixes
///   merged into a single contiguous stem-core span.
/// - [`SegmentationGranularity::MorphemeSplit`] additionally detaches contiguous
///   [`MorphemeRole::Prefix`] and [`MorphemeRole::Suffix`] items while keeping discontinuous
///   [`MorphemeRole::Infix`] and [`MorphemeRole::Redup`] segments fused with their stem core so
///   empty tokens (`E031`) and broken stem fragments never occur.
/// - Zero-length fused [`AnalyzedMorpheme`] entries never emit empty spans; their features merge
///   onto the host span.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `word.orig_span` or any constituent morpheme violates
/// UTF-8 character boundaries, falls outside `original_text`, overlaps out of order, or attempts
/// to split across a slice containing whitespace.
pub fn project_analyzed_word(
    original_text: &str,
    word: &AnalyzedWord,
    granularity: SegmentationGranularity,
) -> Result<Vec<RawMorphemeSpan>> {
    validate_non_empty_utf8_range(original_text, &word.orig_span, "AnalyzedWord::orig_span")?;

    let mut merged_word_feats = word.feats.clone();
    let mut non_empty_morphs: Vec<&AnalyzedMorpheme> = Vec::with_capacity(word.morphemes.len());
    let mut prev_end = word.orig_span.start;

    for (idx, morph) in word.morphemes.iter().enumerate() {
        if morph.orig_span.start > morph.orig_span.end {
            return Err(SpacyError::InvalidInput(format!(
                "AnalyzedWord morpheme[{idx}] ({}..{}) has inverted byte bounds",
                morph.orig_span.start, morph.orig_span.end
            )));
        }
        if morph.orig_span.start < word.orig_span.start || morph.orig_span.end > word.orig_span.end
        {
            return Err(SpacyError::InvalidInput(format!(
                "AnalyzedWord morpheme[{idx}] ({}..{}) falls outside word bounds ({}..{})",
                morph.orig_span.start,
                morph.orig_span.end,
                word.orig_span.start,
                word.orig_span.end
            )));
        }
        if !original_text.is_char_boundary(morph.orig_span.start)
            || !original_text.is_char_boundary(morph.orig_span.end)
        {
            return Err(SpacyError::InvalidInput(format!(
                "AnalyzedWord morpheme[{idx}] ({}..{}) does not align with UTF-8 character boundaries",
                morph.orig_span.start, morph.orig_span.end
            )));
        }
        if morph.orig_span.start < prev_end {
            return Err(SpacyError::InvalidInput(format!(
                "AnalyzedWord morpheme[{idx}] ({}..{}) overlaps previous morpheme end ({prev_end})",
                morph.orig_span.start, morph.orig_span.end
            )));
        }

        if morph.orig_span.is_empty() {
            for (k, v) in &morph.feats {
                merged_word_feats
                    .entry(k.clone())
                    .or_insert_with(|| v.clone());
            }
        } else {
            prev_end = morph.orig_span.end;
            non_empty_morphs.push(morph);
        }
    }

    let emit_single_word = || -> RawMorphemeSpan {
        let mut span = RawMorphemeSpan::new(word.orig_span.clone(), word.rule_tag);
        span.norm_form.clone_from(&word.norm_form);
        span.lemma.clone_from(&word.lemma);
        span.upos = word.upos;
        span.feats.clone_from(&merged_word_feats);
        if non_empty_morphs.len() > 1
            || non_empty_morphs
                .first()
                .is_some_and(|m| m.orig_span != word.orig_span || m.role == MorphemeRole::Infix)
        {
            span.sub_morphemes = non_empty_morphs
                .iter()
                .map(|m| m.to_raw_sub_morpheme())
                .collect();
        }
        span
    };

    if granularity == SegmentationGranularity::WordWithMorph || non_empty_morphs.len() <= 1 {
        let single = vec![emit_single_word()];
        validate_monotonic_spans(original_text, &single)?;
        return Ok(single);
    }

    let is_contiguous_whitespace_free_partition = {
        let mut cursor = word.orig_span.start;
        let mut ok = true;
        for m in &non_empty_morphs {
            if m.orig_span.start != cursor {
                ok = false;
                break;
            }
            let slice = &original_text[m.orig_span.clone()];
            if slice.chars().any(char::is_whitespace) {
                ok = false;
                break;
            }
            cursor = m.orig_span.end;
        }
        ok && cursor == word.orig_span.end
    };

    if !is_contiguous_whitespace_free_partition {
        let single = vec![emit_single_word()];
        validate_monotonic_spans(original_text, &single)?;
        return Ok(single);
    }

    let first_core = non_empty_morphs
        .iter()
        .position(|m| !m.role.is_independent_in(granularity));
    let last_core = non_empty_morphs
        .iter()
        .rposition(|m| !m.role.is_independent_in(granularity));

    let mut groups: Vec<&[&AnalyzedMorpheme]> = Vec::new();
    match (first_core, last_core) {
        (Some(fc), Some(lc)) => {
            for idx in 0..fc {
                groups.push(&non_empty_morphs[idx..=idx]);
            }
            groups.push(&non_empty_morphs[fc..=lc]);
            for idx in (lc + 1)..non_empty_morphs.len() {
                groups.push(&non_empty_morphs[idx..=idx]);
            }
        }
        _ => {
            for idx in 0..non_empty_morphs.len() {
                groups.push(&non_empty_morphs[idx..=idx]);
            }
        }
    }

    if groups.len() <= 1 {
        let single = vec![emit_single_word()];
        validate_monotonic_spans(original_text, &single)?;
        return Ok(single);
    }

    let mut out: Vec<RawMorphemeSpan> = Vec::with_capacity(groups.len());
    for grp in groups {
        let first = grp[0];
        let last = grp[grp.len() - 1];
        let span_range = first.orig_span.start..last.orig_span.end;
        let slice = &original_text[span_range.clone()];
        if slice.is_empty() || slice.chars().any(char::is_whitespace) {
            return Err(SpacyError::InvalidInput(format!(
                "projected split span ({}..{}) must be non-empty and free of whitespace",
                span_range.start, span_range.end
            )));
        }

        if grp.len() == 1 {
            let m = grp[0];
            let mut span = RawMorphemeSpan::new(m.orig_span.clone(), m.rule_tag);
            span.norm_form.clone_from(&m.norm_form);
            if let Some(ref lem) = m.lemma {
                span.lemma = Some(lem.clone());
            } else if m.role == MorphemeRole::Stem {
                span.lemma.clone_from(&word.lemma);
            }
            span.upos = m.upos.or(if m.role == MorphemeRole::Stem {
                word.upos
            } else {
                None
            });
            span.feats.clone_from(&m.feats);
            if m.role == MorphemeRole::Stem {
                for (k, v) in &merged_word_feats {
                    span.feats.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
            out.push(span);
        } else {
            let mut span = RawMorphemeSpan::new(span_range, word.rule_tag);
            let stem_lemma = grp
                .iter()
                .find(|m| m.role == MorphemeRole::Stem && m.lemma.is_some())
                .and_then(|m| m.lemma.clone())
                .or_else(|| word.lemma.clone());
            span.lemma = stem_lemma;
            span.upos = word.upos;
            span.feats.clone_from(&merged_word_feats);
            for m in grp {
                for (k, v) in &m.feats {
                    span.feats.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
            span.sub_morphemes = grp.iter().map(|m| m.to_raw_sub_morpheme()).collect();
            out.push(span);
        }
    }

    validate_monotonic_spans(original_text, &out)?;
    Ok(out)
}

/// Projects a slice of [`AnalyzedWord`] items sequentially into document-ordered
/// [`RawMorphemeSpan`] records under `granularity`.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if any word fails [`project_analyzed_word`] or if
/// consecutive words overlap in `original_text`.
pub fn project_analyzed_words(
    original_text: &str,
    words: &[AnalyzedWord],
    granularity: SegmentationGranularity,
) -> Result<Vec<RawMorphemeSpan>> {
    let mut out = Vec::with_capacity(words.len());
    for word in words {
        let spans = project_analyzed_word(original_text, word, granularity)?;
        out.extend(spans);
    }
    validate_monotonic_spans(original_text, &out)?;
    Ok(out)
}

fn validate_non_empty_utf8_range(text: &str, range: &Range<usize>, label: &str) -> Result<()> {
    if range.start >= range.end {
        return Err(SpacyError::InvalidInput(format!(
            "{label} ({}..{}) must be non-empty (start < end)",
            range.start, range.end
        )));
    }
    if range.end > text.len() {
        return Err(SpacyError::InvalidInput(format!(
            "{label} ({}..{}) exceeds text byte length {}",
            range.start,
            range.end,
            text.len()
        )));
    }
    if !text.is_char_boundary(range.start) || !text.is_char_boundary(range.end) {
        return Err(SpacyError::InvalidInput(format!(
            "{label} ({}..{}) does not align with UTF-8 character boundaries",
            range.start, range.end
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// WordPunctScanner (Backtracking-Free Line Scanner)
// ---------------------------------------------------------------------------

/// Single constituent piece of a [`StaticWordException`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticExceptionPiece {
    /// Expected surface substring of this piece (`concat(pieces.orth) == surface`).
    pub orth: &'static str,
    /// Optional normalized surface override (`NORM`).
    pub norm: Option<&'static str>,
    /// Optional base lemma (`LEMMA`).
    pub lemma: Option<&'static str>,
    /// Structural role assigned to this piece during Stage 3 granularity projection.
    pub role: MorphemeRole,
}

impl StaticExceptionPiece {
    /// Creates a [`StaticExceptionPiece`] with `orth` and `role`.
    #[must_use]
    pub const fn new(orth: &'static str, role: MorphemeRole) -> Self {
        Self {
            orth,
            norm: None,
            lemma: None,
            role,
        }
    }

    /// Sets the normalized surface form (`NORM`) for this piece.
    #[must_use]
    pub const fn with_norm(mut self, norm: &'static str) -> Self {
        self.norm = Some(norm);
        self
    }

    /// Sets the base lemma (`LEMMA`) for this piece.
    #[must_use]
    pub const fn with_lemma(mut self, lemma: &'static str) -> Self {
        self.lemma = Some(lemma);
        self
    }
}

/// Language-specific abbreviation or clitic-contraction exception protected by [`WordPunctScanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticWordException {
    /// Full surface string matched at a word boundary (for example `"Jan."`, `"tayo'y"`, `"ق.م"`).
    pub surface: &'static str,
    /// Constituent pieces whose concatenated `orth` slices equal `surface` (in characters).
    pub pieces: &'static [StaticExceptionPiece],
    /// When `true`, matches ASCII case variants (such as `"Tayo'y"` or `"TA'AT"`).
    pub case_insensitive_ascii: bool,
    /// Static diagnostic tag recorded when this exception matches.
    pub rule_tag: &'static str,
}

impl StaticWordException {
    /// Creates a single-piece [`StaticWordException`] preserving `surface` intact.
    #[must_use]
    pub const fn unit(
        surface: &'static str,
        pieces: &'static [StaticExceptionPiece],
        case_insensitive_ascii: bool,
        rule_tag: &'static str,
    ) -> Self {
        Self {
            surface,
            pieces,
            case_insensitive_ascii,
            rule_tag,
        }
    }
}

/// Configuration flags governing [`WordPunctScanner`] boundary decisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WordPunctScannerConfig {
    /// Keep single internal hyphens (`buku-buku`, `araw-araw`) inside word spans while still
    /// splitting double hyphens (`--`) as punctuation.
    pub preserve_internal_hyphen: bool,
    /// Keep single internal apostrophes (`Ma'arif`, `do'a`, `tayo'y`) inside word spans while
    /// detaching leading, trailing, or doubled quotes (`'Ang`, `Mabuhay''`).
    pub preserve_internal_apostrophe: bool,
    /// Split immediately at transitions between Latin letters and RTL (`Arabic`/`Hebrew`) letters
    /// (`Aliyaنے` -> `Aliya` + `نے`).
    pub split_latin_rtl_transitions: bool,
    /// Split immediately at transitions between alphabetic letters and digits (`20فیصد`, `عرض۶`).
    pub split_digit_letter_transitions: bool,
    /// Group consecutive sentence-ending marks (`!`, `?`, `؟`) into one punctuation token (`!!!`).
    pub group_repeated_end_punct: bool,
    /// Group paired ASCII single or double quotes (`''`, `""`) into a single punctuation token.
    pub group_double_quotes: bool,
}

impl Default for WordPunctScannerConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl WordPunctScannerConfig {
    /// Creates the default [`WordPunctScannerConfig`] for Archetype B languages.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            preserve_internal_hyphen: true,
            preserve_internal_apostrophe: true,
            split_latin_rtl_transitions: true,
            split_digit_letter_transitions: true,
            group_repeated_end_punct: false,
            group_double_quotes: true,
        }
    }

    /// Configures internal hyphen preservation.
    #[must_use]
    pub const fn with_preserve_internal_hyphen(mut self, flag: bool) -> Self {
        self.preserve_internal_hyphen = flag;
        self
    }

    /// Configures internal apostrophe preservation.
    #[must_use]
    pub const fn with_preserve_internal_apostrophe(mut self, flag: bool) -> Self {
        self.preserve_internal_apostrophe = flag;
        self
    }

    /// Configures unspaced Latin/RTL script transition splitting.
    #[must_use]
    pub const fn with_split_latin_rtl_transitions(mut self, flag: bool) -> Self {
        self.split_latin_rtl_transitions = flag;
        self
    }

    /// Configures unspaced digit/letter transition splitting.
    #[must_use]
    pub const fn with_split_digit_letter_transitions(mut self, flag: bool) -> Self {
        self.split_digit_letter_transitions = flag;
        self
    }

    /// Configures repeated terminal punctuation grouping (`!!!`, `؟؟`).
    #[must_use]
    pub const fn with_group_repeated_end_punct(mut self, flag: bool) -> Self {
        self.group_repeated_end_punct = flag;
        self
    }

    /// Configures consecutive quote pair grouping (`''`, `""`).
    #[must_use]
    pub const fn with_group_double_quotes(mut self, flag: bool) -> Self {
        self.group_double_quotes = flag;
        self
    }
}

/// Coarse token classification emitted by [`WordPunctScanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScannedTokenKind {
    /// Lexical or agglutinative word candidate (may contain internal ZWNJ, hyphen, or apostrophe).
    Word,
    /// HTTP/HTTPS/FTP/WWW link or email address.
    UrlOrEmail,
    /// Integer, decimal, fraction, or time expression across ASCII, Persian, or Arabic-Indic digits.
    Numeric,
    /// Matched language-specific [`StaticWordException`] at the given table index.
    Exception(usize),
    /// Single or grouped punctuation mark.
    Punct,
    /// Currency sign, mathematical operator, or emoji/symbol.
    Symbol,
}

/// Non-whitespace UTF-8 token slice produced by [`WordPunctScanner::scan_line`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScannedToken {
    /// Half-open byte offset range (`start..end`) inside the scanned line string.
    pub span: Range<usize>,
    /// Coarse classification of the scanned slice.
    pub kind: ScannedTokenKind,
}

/// Backtracking-free, deterministic line-internal word, number, URL, and punctuation scanner.
///
/// Indexing over [`StaticWordException`] entries uses a first-character `BTreeMap` bucket sorted
/// by descending byte length so longest-match lookup runs deterministically without regex engines.
#[derive(Debug, Clone)]
pub struct WordPunctScanner {
    config: WordPunctScannerConfig,
    exceptions: Arc<[StaticWordException]>,
    buckets: Arc<BTreeMap<char, Box<[usize]>>>,
}

impl Default for WordPunctScanner {
    fn default() -> Self {
        Self::with_config(WordPunctScannerConfig::default())
    }
}

impl WordPunctScanner {
    /// Creates a [`WordPunctScanner`] with default configuration and no static exceptions.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`WordPunctScanner`] with `config` and no static exceptions.
    #[must_use]
    pub fn with_config(config: WordPunctScannerConfig) -> Self {
        Self {
            config,
            exceptions: Arc::from([]),
            buckets: Arc::new(BTreeMap::new()),
        }
    }

    /// Builds a [`WordPunctScanner`] from `config` and validated `exceptions`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any exception has an empty `surface`, empty
    /// `pieces`, or piece characters whose concatenation disagrees with `surface`.
    pub fn with_exceptions(
        config: WordPunctScannerConfig,
        exceptions: Vec<StaticWordException>,
    ) -> Result<Self> {
        let mut temp_buckets: BTreeMap<char, Vec<usize>> = BTreeMap::new();

        for (idx, exc) in exceptions.iter().enumerate() {
            if exc.surface.is_empty() || exc.pieces.is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "StaticWordException[{idx}] must have non-empty surface and pieces"
                )));
            }
            let joined: String = exc.pieces.iter().map(|p| p.orth).collect();
            if joined != exc.surface {
                return Err(SpacyError::InvalidInput(format!(
                    "StaticWordException[{idx}] pieces '{joined}' do not concatenate to surface '{}'",
                    exc.surface
                )));
            }
            if exc.pieces.iter().any(|p| p.orth.is_empty()) {
                return Err(SpacyError::InvalidInput(format!(
                    "StaticWordException[{idx}] ('{}') contains an empty piece",
                    exc.surface
                )));
            }

            let Some(first_ch) = exc.surface.chars().next() else {
                continue;
            };
            if exc.case_insensitive_ascii && first_ch.is_ascii_alphabetic() {
                let lo = first_ch.to_ascii_lowercase();
                let hi = first_ch.to_ascii_uppercase();
                temp_buckets.entry(lo).or_default().push(idx);
                if hi != lo {
                    temp_buckets.entry(hi).or_default().push(idx);
                }
            } else {
                temp_buckets.entry(first_ch).or_default().push(idx);
            }
        }

        let mut finalized: BTreeMap<char, Box<[usize]>> = BTreeMap::new();
        for (ch, mut indices) in temp_buckets {
            indices.sort_by(|&a, &b| {
                exceptions[b]
                    .surface
                    .len()
                    .cmp(&exceptions[a].surface.len())
                    .then_with(|| a.cmp(&b))
            });
            indices.dedup();
            finalized.insert(ch, indices.into_boxed_slice());
        }

        Ok(Self {
            config,
            exceptions: Arc::from(exceptions),
            buckets: Arc::new(finalized),
        })
    }

    /// Returns the active [`WordPunctScannerConfig`].
    #[must_use]
    pub const fn config(&self) -> &WordPunctScannerConfig {
        &self.config
    }

    /// Returns the configured slice of [`StaticWordException`] entries.
    #[must_use]
    pub fn exceptions(&self) -> &[StaticWordException] {
        &self.exceptions
    }

    /// Expands a matched [`ScannedTokenKind::Exception`] at `token_span` in `line` into an
    /// [`AnalyzedWord`] populated with constituent [`AnalyzedMorpheme`] offsets and `NORM`/`LEMMA`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `exc_idx` is out of bounds or `token_span` does not
    /// match the character count of the referenced [`StaticWordException`].
    pub fn expand_exception(
        &self,
        line: &str,
        token_span: Range<usize>,
        exc_idx: usize,
    ) -> Result<AnalyzedWord> {
        validate_non_empty_utf8_range(line, &token_span, "exception token_span")?;
        let Some(exc) = self.exceptions.get(exc_idx) else {
            return Err(SpacyError::InvalidInput(format!(
                "exception index {exc_idx} out of bounds (len {})",
                self.exceptions.len()
            )));
        };

        let matched_slice = &line[token_span.clone()];
        if exc.pieces.len() == 1 {
            let piece = exc.pieces[0];
            let mut word = AnalyzedWord::new(token_span, exc.rule_tag);
            if let Some(norm) = piece.norm {
                word = word.with_norm_form(norm);
            }
            if let Some(lem) = piece.lemma {
                word = word.with_lemma(lem);
            }
            return Ok(word);
        }

        let mut char_offsets: Vec<usize> = matched_slice
            .char_indices()
            .map(|(off, _)| token_span.start + off)
            .collect();
        char_offsets.push(token_span.end);
        let total_piece_chars: usize = exc.pieces.iter().map(|p| p.orth.chars().count()).sum();
        if total_piece_chars + 1 != char_offsets.len() {
            return Err(SpacyError::InvalidInput(format!(
                "matched exception slice '{matched_slice}' character count disagrees with '{}'",
                exc.surface
            )));
        }

        let mut morphs = Vec::with_capacity(exc.pieces.len());
        let mut char_cursor = 0usize;
        for piece in exc.pieces {
            let piece_chars = piece.orth.chars().count();
            let start_b = char_offsets[char_cursor];
            let end_b = char_offsets[char_cursor + piece_chars];
            char_cursor += piece_chars;

            let mut m = AnalyzedMorpheme::new(piece.role, start_b..end_b, exc.rule_tag);
            if let Some(norm) = piece.norm {
                m = m.with_norm_form(norm);
            }
            if let Some(lem) = piece.lemma {
                m = m.with_lemma(lem);
            }
            morphs.push(m);
        }

        Ok(AnalyzedWord::new(token_span, exc.rule_tag).with_morphemes(morphs))
    }

    /// Scans `line` deterministically into non-overlapping, non-whitespace [`ScannedToken`] slices.
    #[must_use]
    pub fn scan_line(&self, line: &str) -> Vec<ScannedToken> {
        let mut tokens = Vec::new();
        let mut cursor = 0usize;

        while cursor < line.len() {
            let Some(ch) = line[cursor..].chars().next() else {
                break;
            };
            if ch.is_whitespace() {
                cursor += ch.len_utf8();
                continue;
            }

            if let Some((end, exc_idx)) = self.try_match_exception(line, cursor, ch) {
                tokens.push(ScannedToken {
                    span: cursor..end,
                    kind: ScannedTokenKind::Exception(exc_idx),
                });
                cursor = end;
                continue;
            }

            if let Some(end) = try_scan_url_or_email(line, cursor) {
                tokens.push(ScannedToken {
                    span: cursor..end,
                    kind: ScannedTokenKind::UrlOrEmail,
                });
                cursor = end;
                continue;
            }

            if is_supported_digit(ch) {
                let end = self.scan_numeric(line, cursor);
                tokens.push(ScannedToken {
                    span: cursor..end,
                    kind: ScannedTokenKind::Numeric,
                });
                cursor = end;
                continue;
            }

            if is_word_core_char(ch)
                || (is_inline_joiner(ch) && next_char_is_word_core(line, cursor + ch.len_utf8()))
            {
                let end = self.scan_word(line, cursor);
                tokens.push(ScannedToken {
                    span: cursor..end,
                    kind: ScannedTokenKind::Word,
                });
                cursor = end;
                continue;
            }

            let (end, kind) = self.scan_punct_or_symbol(line, cursor, ch);
            tokens.push(ScannedToken {
                span: cursor..end,
                kind,
            });
            cursor = end;
        }

        tokens
    }

    fn try_match_exception(
        &self,
        line: &str,
        start: usize,
        first_ch: char,
    ) -> Option<(usize, usize)> {
        let candidates = self.buckets.get(&first_ch)?;
        let tail = &line[start..];

        for &exc_idx in candidates.iter() {
            let exc = &self.exceptions[exc_idx];
            let matched_len = if exc.case_insensitive_ascii {
                let Some(len) = match_ascii_case_insensitive_prefix(tail, exc.surface) else {
                    continue;
                };
                len
            } else if tail.starts_with(exc.surface) {
                exc.surface.len()
            } else {
                continue;
            };

            let end = start + matched_len;
            if is_valid_exception_right_boundary(line, end, exc.surface) {
                return Some((end, exc_idx));
            }
        }

        None
    }

    fn scan_numeric(&self, line: &str, start: usize) -> usize {
        let mut cursor = start;
        while cursor < line.len() {
            let Some(ch) = line[cursor..].chars().next() else {
                break;
            };
            if is_supported_digit(ch) || is_combining_mark(ch) {
                cursor += ch.len_utf8();
                continue;
            }
            if matches!(ch, '.' | ',' | '\u{066B}' | '\u{066C}' | ':' | '/') {
                let after_sep = cursor + ch.len_utf8();
                if line[after_sep..]
                    .chars()
                    .next()
                    .is_some_and(is_supported_digit)
                {
                    cursor = after_sep;
                    continue;
                }
            }
            break;
        }
        cursor
    }

    fn scan_word(&self, line: &str, start: usize) -> usize {
        let mut cursor = start;
        let mut active_family: Option<WordScriptFamily> = None;

        while cursor < line.len() {
            let Some(ch) = line[cursor..].chars().next() else {
                break;
            };
            let ch_len = ch.len_utf8();

            if is_combining_mark(ch) || is_inline_joiner(ch) {
                cursor += ch_len;
                continue;
            }

            if is_supported_digit(ch) {
                if self.config.split_digit_letter_transitions {
                    break;
                }
                cursor += ch_len;
                continue;
            }

            if is_word_core_char(ch) {
                let fam = classify_word_script(ch);
                if self.config.split_latin_rtl_transitions
                    && let (Some(prev), Some(curr)) = (active_family, fam)
                    && prev != curr
                    && (prev == WordScriptFamily::Rtl || curr == WordScriptFamily::Rtl)
                {
                    break;
                }
                if fam.is_some() {
                    active_family = fam;
                }
                cursor += ch_len;
                continue;
            }

            if ch == '-' && self.config.preserve_internal_hyphen && cursor > start {
                let after = cursor + ch_len;
                if let Some(next_ch) = line[after..].chars().next()
                    && is_word_core_char(next_ch)
                {
                    let next_fam = classify_word_script(next_ch);
                    let incompatible_rtl = self.config.split_latin_rtl_transitions
                        && matches!(
                            (active_family, next_fam),
                            (Some(a), Some(b))
                                if a != b && (a == WordScriptFamily::Rtl || b == WordScriptFamily::Rtl)
                        );
                    if !incompatible_rtl {
                        cursor = after;
                        continue;
                    }
                }
            }

            if matches!(ch, '\'' | '\u{2019}')
                && self.config.preserve_internal_apostrophe
                && cursor > start
            {
                let after = cursor + ch_len;
                if let Some(next_ch) = line[after..].chars().next()
                    && is_word_core_char(next_ch)
                {
                    cursor = after;
                    continue;
                }
            }

            break;
        }

        cursor
    }

    fn scan_punct_or_symbol(
        &self,
        line: &str,
        start: usize,
        first_ch: char,
    ) -> (usize, ScannedTokenKind) {
        let first_end = start + first_ch.len_utf8();

        if first_ch == '.' && line[start..].starts_with("...") {
            let mut end = start + 3;
            while line[end..].starts_with('.') {
                end += 1;
            }
            return (end, ScannedTokenKind::Punct);
        }

        if first_ch == '-' && line[start..].starts_with("--") {
            let mut end = start + 2;
            while line[end..].starts_with('-') {
                end += 1;
            }
            return (end, ScannedTokenKind::Punct);
        }

        if self.config.group_double_quotes && matches!(first_ch, '\'' | '"') {
            let mut end = first_end;
            if line[end..].starts_with(first_ch) {
                end += first_ch.len_utf8();
                return (end, ScannedTokenKind::Punct);
            }
        }

        if self.config.group_repeated_end_punct && is_terminal_excl_or_quest(first_ch) {
            let mut end = first_end;
            while let Some(next_ch) = line[end..].chars().next() {
                if is_terminal_excl_or_quest(next_ch) {
                    end += next_ch.len_utf8();
                } else {
                    break;
                }
            }
            return (end, ScannedTokenKind::Punct);
        }

        let kind = if is_symbol_char(first_ch) {
            ScannedTokenKind::Symbol
        } else {
            ScannedTokenKind::Punct
        };

        let mut end = first_end;
        while let Some(next_ch) = line[end..].chars().next() {
            if is_combining_mark(next_ch) {
                end += next_ch.len_utf8();
            } else {
                break;
            }
        }
        (end, kind)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WordScriptFamily {
    Latin,
    Rtl,
    Other,
}

fn classify_word_script(ch: char) -> Option<WordScriptFamily> {
    match ScriptChunker::classify_char(ch) {
        ScriptGroup::Latin => Some(WordScriptFamily::Latin),
        ScriptGroup::Arabic | ScriptGroup::Hebrew => Some(WordScriptFamily::Rtl),
        ScriptGroup::ParagraphBreak | ScriptGroup::Neutral => None,
        _ => Some(WordScriptFamily::Other),
    }
}

fn match_ascii_case_insensitive_prefix(haystack: &str, pattern: &str) -> Option<usize> {
    let mut h_chars = haystack.char_indices();
    let mut last_end = 0usize;
    for p_ch in pattern.chars() {
        let (off, h_ch) = h_chars.next()?;
        if p_ch.is_ascii() && h_ch.is_ascii() {
            if !p_ch.eq_ignore_ascii_case(&h_ch) {
                return None;
            }
        } else if p_ch != h_ch {
            return None;
        }
        last_end = off + h_ch.len_utf8();
    }
    Some(last_end)
}

fn is_valid_exception_right_boundary(line: &str, end: usize, surface: &str) -> bool {
    if end >= line.len() {
        return true;
    }
    let Some(next_ch) = line[end..].chars().next() else {
        return true;
    };
    if next_ch.is_whitespace() {
        return true;
    }
    let ends_with_word_char = surface.chars().next_back().is_some_and(is_word_core_char);
    if ends_with_word_char {
        !is_word_core_char(next_ch)
            && !is_supported_digit(next_ch)
            && !is_combining_mark(next_ch)
            && next_ch != '-'
            && !matches!(next_ch, '\'' | '\u{2019}')
    } else {
        !is_word_core_char(next_ch) && !is_supported_digit(next_ch)
    }
}

fn try_scan_url_or_email(line: &str, start: usize) -> Option<usize> {
    let tail = &line[start..];
    let is_scheme = starts_with_ascii_ci(tail, "https://")
        || starts_with_ascii_ci(tail, "http://")
        || starts_with_ascii_ci(tail, "ftp://")
        || starts_with_ascii_ci(tail, "www.");

    if is_scheme {
        let raw_end = tail
            .char_indices()
            .find(|&(_, c)| c.is_whitespace() || matches!(c, '<' | '>' | '"' | '«' | '»'))
            .map_or(tail.len(), |(idx, _)| idx);
        let trimmed_len = trim_url_trailing_punct(&tail[..raw_end]);
        if trimmed_len > 4 && tail[..trimmed_len].contains('.') {
            return Some(start + trimmed_len);
        }
    }

    // Linear scan for ASCII email: local@domain.tld
    let bytes = tail.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && is_email_local_byte(bytes[i]) {
        i += 1;
    }
    if i == 0 || i >= bytes.len() || bytes[i] != b'@' {
        return None;
    }
    // Reject leading/trailing dot in local part
    if bytes[0] == b'.' || bytes[i - 1] == b'.' {
        return None;
    }
    i += 1;
    let domain_start = i;
    let mut last_dot = None;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'-' | b'.')) {
        if bytes[i] == b'.' {
            if i == domain_start || bytes[i - 1] == b'.' {
                break;
            }
            last_dot = Some(i);
        }
        i += 1;
    }
    while i > domain_start && matches!(bytes[i - 1], b'.' | b'-') {
        i -= 1;
        if last_dot.is_some_and(|d| d >= i) {
            last_dot = bytes[domain_start..i]
                .iter()
                .rposition(|&b| b == b'.')
                .map(|rel| domain_start + rel);
        }
    }
    let dot_pos = last_dot?;
    let tld = &bytes[(dot_pos + 1)..i];
    if tld.len() >= 2 && tld.iter().all(u8::is_ascii_alphabetic) {
        if i < tail.len()
            && tail[i..]
                .chars()
                .next()
                .is_some_and(|c| is_word_core_char(c) || is_supported_digit(c))
        {
            return None;
        }
        return Some(start + i);
    }
    None
}

fn starts_with_ascii_ci(text: &str, prefix: &str) -> bool {
    text.as_bytes()
        .get(..prefix.len())
        .is_some_and(|slice| slice.eq_ignore_ascii_case(prefix.as_bytes()))
}

fn is_email_local_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-')
}

fn trim_url_trailing_punct(mut url: &str) -> usize {
    let open_parens = url.bytes().filter(|&b| b == b'(').count();
    let mut close_parens = url.bytes().filter(|&b| b == b')').count();

    while let Some(ch) = url.chars().next_back() {
        let strip = match ch {
            ')' if close_parens > open_parens => {
                close_parens -= 1;
                true
            }
            '.' | ',' | ';' | ':' | '!' | '?' | '\u{061F}' | '\u{060C}' | '\u{061B}'
            | '\u{06D4}' | ']' | '}' | '\'' | '\u{2019}' => true,
            _ => false,
        };
        if strip {
            url = &url[..(url.len() - ch.len_utf8())];
        } else {
            break;
        }
    }
    url.len()
}

/// Returns `true` if `ch` is an ASCII (`0`–`9`), Persian (`۰`–`۹`), or Arabic-Indic (`٠`–`٩`) digit.
#[must_use]
pub const fn is_supported_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{06F0}'..='\u{06F9}' | '\u{0660}'..='\u{0669}')
}

fn is_inline_joiner(ch: char) -> bool {
    matches!(ch, '\u{200C}' | '\u{200D}')
}

fn next_char_is_word_core(text: &str, idx: usize) -> bool {
    text.get(idx..)
        .and_then(|s| s.chars().next())
        .is_some_and(is_word_core_char)
}

fn is_combining_mark(ch: char) -> bool {
    let cp = u32::from(ch);
    matches!(
        cp,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06ED
            | 0x08D3..=0x08FF
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0xFE70..=0xFE7F
            | 0xE0100..=0xE01EF
    )
}

fn is_word_core_char(ch: char) -> bool {
    if ch.is_whitespace() || is_supported_digit(ch) || is_symbol_char(ch) || is_punct_char(ch) {
        return false;
    }
    if ch.is_alphabetic() {
        return true;
    }
    let cp = u32::from(ch);
    // Include Arabic Tatweel (0x0640), standalone Hamza (0x0621), and presentation letters.
    matches!(
        cp,
        0x05D0..=0x05F2
            | 0x0620..=0x064A
            | 0x066E..=0x066F
            | 0x0671..=0x06D3
            | 0x06D5
            | 0x06EE..=0x06EF
            | 0x06FA..=0x06FC
            | 0x06FF
            | 0x0750..=0x077F
            | 0x08A0..=0x08CE
            | 0xFB1D..=0xFB4F
            | 0xFB50..=0xFD3D
            | 0xFD50..=0xFDF9
            | 0xFE80..=0xFEFC
    )
}

fn is_terminal_excl_or_quest(ch: char) -> bool {
    matches!(ch, '!' | '?' | '\u{061F}')
}

fn is_punct_char(ch: char) -> bool {
    if ch.is_ascii_punctuation()
        && !matches!(ch, '$' | '+' | '<' | '=' | '>' | '^' | '`' | '|' | '~')
    {
        return true;
    }
    matches!(
        ch,
        '\u{00A1}'
            | '\u{00AB}'
            | '\u{00B7}'
            | '\u{00BB}'
            | '\u{00BF}'
            | '\u{05BE}'
            | '\u{05C0}'
            | '\u{05C3}'
            | '\u{05C6}'
            | '\u{05F3}'
            | '\u{05F4}'
            | '\u{0609}'
            | '\u{060A}'
            | '\u{060C}'
            | '\u{060D}'
            | '\u{061B}'
            | '\u{061E}'
            | '\u{061F}'
            | '\u{066A}'..='\u{066D}'
            | '\u{06D4}'
            | '\u{2010}'..='\u{2027}'
            | '\u{2030}'..='\u{205E}'
            | '\u{3001}'..='\u{301F}'
            | '\u{FD3E}'
            | '\u{FD3F}'
    )
}

fn is_symbol_char(ch: char) -> bool {
    if matches!(ch, '$' | '+' | '<' | '=' | '>' | '^' | '`' | '|' | '~') {
        return true;
    }
    let cp = u32::from(ch);
    matches!(
        cp,
        0x00A2..=0x00A9
            | 0x00AC
            | 0x00AE..=0x00B1
            | 0x00D7
            | 0x00F7
            | 0x0600..=0x0608
            | 0x060E..=0x060F
            | 0x06DE
            | 0x06E9
            | 0x20A0..=0x20CF
            | 0x2100..=0x2BFF
            | 0xFDFC..=0xFDFD
            | 0x1F300..=0x1FAFF
    )
}

// ---------------------------------------------------------------------------
// Sub-Engine B1: Bounded AffixRuleMachine with SafeDoubleArrayTrie Validation
// ---------------------------------------------------------------------------

/// Direction of an affix stripping rule in [`AffixRuleMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AffixKind {
    /// Leading prefix or proclitic rule.
    Prefix,
    /// Trailing suffix or enclitic rule.
    Suffix,
}

/// Single deterministic affix-stripping rule with a minimum remaining stem character guard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffixStripRule {
    /// Whether this rule matches a prefix or a suffix.
    pub kind: AffixKind,
    /// Surface affix string to strip.
    pub affix: Box<str>,
    /// Optional stem allomorph restoration prefix/suffix applied after stripping.
    pub replacement: Box<str>,
    /// Minimum Unicode scalar count required in the remaining candidate stem.
    pub min_stem_chars: usize,
    /// Static diagnostic identifier emitted when this rule fires.
    pub rule_tag: &'static str,
}

impl AffixStripRule {
    /// Creates an [`AffixStripRule`] with explicit affix, allomorph replacement, minimum stem
    /// character length, and diagnostic tag.
    #[must_use]
    pub fn new(
        kind: AffixKind,
        affix: impl Into<Box<str>>,
        replacement: impl Into<Box<str>>,
        min_stem_chars: usize,
        rule_tag: &'static str,
    ) -> Self {
        Self {
            kind,
            affix: affix.into(),
            replacement: replacement.into(),
            min_stem_chars,
            rule_tag,
        }
    }
}

/// Single affix-stripping step recorded along a validated [`AffixStripCandidate`] path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedAffixStep {
    /// Direction of the stripped affix.
    pub kind: AffixKind,
    /// Stripped surface affix string.
    pub stripped_affix: Box<str>,
    /// Allomorph restoration string inserted after stripping (empty when none).
    pub restored_replacement: Box<str>,
    /// Static diagnostic rule tag of the fired [`AffixStripRule`].
    pub rule_tag: &'static str,
}

/// Validated root stem candidate discovered by [`AffixRuleMachine::search_root_candidates`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffixStripCandidate {
    /// Dictionary-verified root stem (`lemma`).
    pub stem: Box<str>,
    /// Number of sequential stripping rules applied to reach `stem` (`0` for direct root match).
    pub strip_depth: usize,
    /// Ordered sequence of applied [`AffixStripRule`] steps.
    pub steps: Vec<AppliedAffixStep>,
}

fn compare_affix_candidates(a: &AffixStripCandidate, b: &AffixStripCandidate) -> Ordering {
    // Deterministic tie-break: fewest stripping steps -> longest root byte length -> lexicographic lemma.
    a.strip_depth
        .cmp(&b.strip_depth)
        .then_with(|| b.stem.len().cmp(&a.stem.len()))
        .then_with(|| a.stem.cmp(&b.stem))
}

/// Immutable, thread-safe affix-stripping state machine backed by [`SafeDoubleArrayTrie`] root
/// validation, bounded depth, bounded candidate branching, and deterministic tie-breaking.
#[derive(Debug, Clone)]
pub struct AffixRuleMachine {
    lang_code: &'static str,
    rules: Arc<[AffixStripRule]>,
    root_lexicon: Arc<BTreeSet<Box<str>>>,
    root_trie: SafeDoubleArrayTrie,
    max_strip_depth: usize,
    max_branch_candidates: usize,
}

impl AffixRuleMachine {
    /// Creates an [`AffixRuleMachine`] for `lang_code` from immutable rules and root stems,
    /// compiling an internal [`SafeDoubleArrayTrie`] for lock-free root lookups.
    #[must_use]
    pub fn new(
        lang_code: &'static str,
        rules: Vec<AffixStripRule>,
        root_lexicon: BTreeSet<Box<str>>,
    ) -> Self {
        let sorted_pairs: Vec<(&str, u32)> = root_lexicon
            .iter()
            .filter_map(|s| {
                if s.is_empty() {
                    None
                } else {
                    Some((s.as_ref(), 1_u32))
                }
            })
            .collect();
        let root_trie = SafeDoubleArrayTrie::from_sorted_entries(&sorted_pairs)
            .unwrap_or_else(|_| SafeDoubleArrayTrie::empty());

        Self {
            lang_code,
            rules: Arc::from(rules),
            root_lexicon: Arc::new(root_lexicon),
            root_trie,
            max_strip_depth: DEFAULT_MAX_AFFIX_STRIP_DEPTH,
            max_branch_candidates: DEFAULT_MAX_AFFIX_BRANCH_CANDIDATES,
        }
    }

    /// Creates an [`AffixRuleMachine`] backed directly by a pre-built [`SafeDoubleArrayTrie`]
    /// without duplicating entries in a `BTreeSet`.
    #[must_use]
    pub fn from_trie(
        lang_code: &'static str,
        rules: Vec<AffixStripRule>,
        root_trie: SafeDoubleArrayTrie,
    ) -> Self {
        Self {
            lang_code,
            rules: Arc::from(rules),
            root_lexicon: Arc::new(BTreeSet::new()),
            root_trie,
            max_strip_depth: DEFAULT_MAX_AFFIX_STRIP_DEPTH,
            max_branch_candidates: DEFAULT_MAX_AFFIX_BRANCH_CANDIDATES,
        }
    }

    /// Overrides the maximum sequential stripping depth per word (default `6`).
    #[must_use]
    pub const fn with_max_strip_depth(mut self, max_strip_depth: usize) -> Self {
        self.max_strip_depth = max_strip_depth;
        self
    }

    /// Overrides the maximum candidate branches explored per word (default `64`).
    #[must_use]
    pub const fn with_max_branch_candidates(mut self, max_branch_candidates: usize) -> Self {
        self.max_branch_candidates = max_branch_candidates;
        self
    }

    /// Returns the canonical ISO language code of this rule machine.
    #[must_use]
    pub const fn lang_code(&self) -> &'static str {
        self.lang_code
    }

    /// Returns the immutable slice of configured [`AffixStripRule`] entries.
    #[must_use]
    pub fn rules(&self) -> &[AffixStripRule] {
        &self.rules
    }

    /// Borrows the backing [`SafeDoubleArrayTrie`] root lexicon.
    #[must_use]
    pub const fn root_trie(&self) -> &SafeDoubleArrayTrie {
        &self.root_trie
    }

    /// Returns the maximum sequential stripping depth permitted per word.
    #[must_use]
    pub const fn max_strip_depth(&self) -> usize {
        self.max_strip_depth
    }

    /// Returns the maximum candidate branches explored per word.
    #[must_use]
    pub const fn max_branch_candidates(&self) -> usize {
        self.max_branch_candidates
    }

    /// Returns `true` if `candidate` appears in the validated root lexicon.
    #[must_use]
    pub fn contains_root(&self, candidate: &str) -> bool {
        self.root_trie.exact_match(candidate).is_some() || self.root_lexicon.contains(candidate)
    }

    /// Explores bounded affix-stripping derivations for `word`, returning all dictionary-verified
    /// [`AffixStripCandidate`] results sorted by deterministic tie-break order
    /// (minimum stripping depth -> longest root byte length -> lexicographic `lemma`).
    #[must_use]
    pub fn search_root_candidates(&self, word: &str) -> Vec<AffixStripCandidate> {
        if word.is_empty() {
            return Vec::new();
        }

        let mut results: Vec<(usize, AffixStripCandidate)> = Vec::new();
        let mut discovery_idx = 0usize;

        if self.contains_root(word) {
            results.push((
                discovery_idx,
                AffixStripCandidate {
                    stem: Box::from(word),
                    strip_depth: 0,
                    steps: Vec::new(),
                },
            ));
            discovery_idx += 1;
        }

        if self.max_strip_depth == 0 || self.max_branch_candidates == 0 || self.rules.is_empty() {
            return results.into_iter().map(|(_, c)| c).collect();
        }

        let mut queue: VecDeque<(Box<str>, Vec<AppliedAffixStep>)> = VecDeque::new();
        let mut visited: BTreeSet<(usize, Box<str>)> = BTreeSet::new();
        visited.insert((0, Box::from(word)));
        queue.push_back((Box::from(word), Vec::new()));

        let mut explored_branches = 0usize;

        'bfs: while let Some((current, steps)) = queue.pop_front() {
            if steps.len() >= self.max_strip_depth {
                continue;
            }
            let next_depth = steps.len() + 1;

            for rule in self.rules.iter() {
                if rule.affix.is_empty() {
                    continue;
                }
                let next_form = match rule.kind {
                    AffixKind::Prefix => {
                        let Some(rest) = current.strip_prefix(rule.affix.as_ref()) else {
                            continue;
                        };
                        let mut buf = String::with_capacity(rule.replacement.len() + rest.len());
                        buf.push_str(&rule.replacement);
                        buf.push_str(rest);
                        buf
                    }
                    AffixKind::Suffix => {
                        let Some(rest) = current.strip_suffix(rule.affix.as_ref()) else {
                            continue;
                        };
                        let mut buf = String::with_capacity(rest.len() + rule.replacement.len());
                        buf.push_str(rest);
                        buf.push_str(&rule.replacement);
                        buf
                    }
                };

                if next_form == current.as_ref() || next_form.chars().count() < rule.min_stem_chars
                {
                    continue;
                }

                let next_box: Box<str> = next_form.into_boxed_str();
                if !visited.insert((next_depth, next_box.clone())) {
                    continue;
                }

                explored_branches += 1;
                let mut next_steps = Vec::with_capacity(next_depth);
                next_steps.extend_from_slice(&steps);
                next_steps.push(AppliedAffixStep {
                    kind: rule.kind,
                    stripped_affix: rule.affix.clone(),
                    restored_replacement: rule.replacement.clone(),
                    rule_tag: rule.rule_tag,
                });

                if self.contains_root(&next_box) {
                    results.push((
                        discovery_idx,
                        AffixStripCandidate {
                            stem: next_box.clone(),
                            strip_depth: next_depth,
                            steps: next_steps.clone(),
                        },
                    ));
                    discovery_idx += 1;
                }

                if next_depth < self.max_strip_depth {
                    queue.push_back((next_box, next_steps));
                }

                if explored_branches >= self.max_branch_candidates {
                    break 'bfs;
                }
            }
        }

        results.sort_by(|(idx_a, cand_a), (idx_b, cand_b)| {
            compare_affix_candidates(cand_a, cand_b).then_with(|| idx_a.cmp(idx_b))
        });

        results.into_iter().map(|(_, c)| c).collect()
    }

    /// Returns the highest-ranked dictionary-verified [`AffixStripCandidate`] for `word`, or
    /// `None` if no valid root can be reached within depth and branching limits.
    #[must_use]
    pub fn strip_to_root(&self, word: &str) -> Option<AffixStripCandidate> {
        self.search_root_candidates(word).into_iter().next()
    }
}

// ---------------------------------------------------------------------------
// Monotonic RTL NormalizedView Builders (No Whitespace Injection)
// ---------------------------------------------------------------------------

/// Streaming piecewise-monotonic [`NormalizedView`] builder that lazily allocates edit buffers
/// only when a normalization edit actually occurs and rejects whitespace injection into
/// non-whitespace source spans.
#[derive(Debug)]
pub struct MonotonicEditBuilder<'a> {
    original: &'a str,
    orig_cursor: usize,
    norm_buf: String,
    edits: Vec<EditSegment>,
    modified: bool,
}

impl<'a> MonotonicEditBuilder<'a> {
    /// Creates a [`MonotonicEditBuilder`] positioned at byte `0` of `original`.
    #[must_use]
    pub const fn new(original: &'a str) -> Self {
        Self {
            original,
            orig_cursor: 0,
            norm_buf: String::new(),
            edits: Vec::new(),
            modified: false,
        }
    }

    /// Returns the current byte cursor inside the original input string.
    #[must_use]
    pub const fn orig_cursor(&self) -> usize {
        self.orig_cursor
    }

    /// Advances over `orig_byte_len` unmodified bytes from the current cursor.
    ///
    /// Takes zero heap allocations while the input remains unmodified.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `orig_byte_len == 0`, exceeds remaining bytes, or
    /// lands off a UTF-8 character boundary.
    pub fn push_unchanged(&mut self, orig_byte_len: usize) -> Result<()> {
        let end = self.validate_step(orig_byte_len)?;
        if self.modified {
            let slice = &self.original[self.orig_cursor..end];
            let norm_start = self.norm_buf.len();
            self.norm_buf.push_str(slice);
            let norm_end = self.norm_buf.len();
            self.edits.push(EditSegment::new(
                self.orig_cursor..end,
                norm_start..norm_end,
            ));
        }
        self.orig_cursor = end;
        Ok(())
    }

    /// Deletes `orig_byte_len` bytes (`1 -> 0` diacritic, Tatweel, or redundant ZWNJ removal).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `orig_byte_len == 0`, exceeds remaining bytes, or
    /// lands off a UTF-8 character boundary.
    pub fn push_delete(&mut self, orig_byte_len: usize) -> Result<()> {
        let end = self.validate_step(orig_byte_len)?;
        self.materialize_prefix_if_needed();
        let norm_pos = self.norm_buf.len();
        self.edits
            .push(EditSegment::new(self.orig_cursor..end, norm_pos..norm_pos));
        self.orig_cursor = end;
        Ok(())
    }

    /// Replaces `orig_byte_len` bytes with `replacement` (`1 -> 1` character folding, `1 -> 2`
    /// whitespace-free ligature expansion such as `ﻻ -> لا`, `2 -> 1` composed character folding
    /// such as `آ -> آ`, or single-space-to-ZWNJ replacement).
    ///
    /// Rejects any edit that introduces whitespace characters into a source slice that did not
    /// originally consist of whitespace.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `orig_byte_len == 0`, exceeds remaining bytes,
    /// lands off a UTF-8 boundary, or injects whitespace into non-whitespace original text.
    pub fn push_replace(&mut self, orig_byte_len: usize, replacement: &str) -> Result<()> {
        let end = self.validate_step(orig_byte_len)?;
        let orig_slice = &self.original[self.orig_cursor..end];

        if orig_slice == replacement {
            return self.push_unchanged(orig_byte_len);
        }

        let orig_has_ws = orig_slice.chars().any(char::is_whitespace);
        let repl_has_ws = replacement.chars().any(char::is_whitespace);
        if repl_has_ws && !orig_has_ws {
            return Err(SpacyError::InvalidInput(format!(
                "monotonic RTL normalizer forbids injecting whitespace ({replacement:?}) into non-whitespace slice ({orig_slice:?})"
            )));
        }

        self.materialize_prefix_if_needed();
        let norm_start = self.norm_buf.len();
        self.norm_buf.push_str(replacement);
        let norm_end = self.norm_buf.len();
        self.edits.push(EditSegment::new(
            self.orig_cursor..end,
            norm_start..norm_end,
        ));
        self.orig_cursor = end;
        Ok(())
    }

    /// Finalizes the [`NormalizedView`], returning [`NormalizedView::identity`] (`Cow::Borrowed`)
    /// when no edit altered the original slice.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if the builder cursor has not consumed the entire
    /// `original` string or if edit validation fails.
    pub fn finish(self) -> Result<NormalizedView<'a>> {
        if self.orig_cursor != self.original.len() {
            return Err(SpacyError::InvalidInput(format!(
                "MonotonicEditBuilder finished at byte {} instead of full length {}",
                self.orig_cursor,
                self.original.len()
            )));
        }
        if !self.modified {
            return Ok(NormalizedView::identity(self.original));
        }
        NormalizedView::from_edits(self.original, self.norm_buf, self.edits)
    }

    fn validate_step(&self, orig_byte_len: usize) -> Result<usize> {
        if orig_byte_len == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "MonotonicEditBuilder edit step must cover at least 1 original byte",
            )));
        }
        let end = self.orig_cursor.checked_add(orig_byte_len).ok_or_else(|| {
            SpacyError::InvalidInput(String::from("MonotonicEditBuilder byte cursor overflow"))
        })?;
        if end > self.original.len() || !self.original.is_char_boundary(end) {
            return Err(SpacyError::InvalidInput(format!(
                "MonotonicEditBuilder step ({}..{end}) does not land on a valid UTF-8 boundary within length {}",
                self.orig_cursor,
                self.original.len()
            )));
        }
        Ok(end)
    }

    fn materialize_prefix_if_needed(&mut self) {
        if !self.modified {
            self.modified = true;
            self.norm_buf.reserve(self.original.len());
            if self.orig_cursor > 0 {
                let prefix = &self.original[..self.orig_cursor];
                self.norm_buf.push_str(prefix);
                self.edits
                    .push(EditSegment::new(0..self.orig_cursor, 0..self.orig_cursor));
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CharReplacementEntry {
    src: char,
    dst: Box<str>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PairReplacementEntry {
    pair: (char, char),
    dst: Box<str>,
}

/// Declarative, immutable Stage 1 character normalizer shared by RTL Archetype B segmenters
/// (`fa`, `ur`, `he`, `ar`).
///
/// Supports `2 -> 1` composed character folding, `1 -> 0` diacritic/Tatweel deletion, `1 -> 1`
/// variant character folding, `1 -> 2` whitespace-free ligature expansion, and optional repeated
/// `ZWNJ` (`\u{200C}`) collapsing while preserving the `Cow::Borrowed` zero-allocation fast path
/// on already normalized inputs.
#[derive(Debug, Clone)]
pub struct RtlCharNormalizer {
    deletions: Arc<[char]>,
    char_replacements: Arc<[CharReplacementEntry]>,
    pair_replacements: Arc<[PairReplacementEntry]>,
    collapse_repeated_zwnj: bool,
}

impl Default for RtlCharNormalizer {
    fn default() -> Self {
        Self {
            deletions: Arc::from([]),
            char_replacements: Arc::from([]),
            pair_replacements: Arc::from([]),
            collapse_repeated_zwnj: true,
        }
    }
}

impl RtlCharNormalizer {
    /// Builds a validated [`RtlCharNormalizer`] from deletion codepoints, single-character
    /// replacements, and two-character sequence replacements.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any replacement target is empty (use `deletions`
    /// for `1 -> 0` removal instead) or introduces whitespace into a non-whitespace source character.
    pub fn new<S1, S2>(
        deletions: impl IntoIterator<Item = char>,
        char_replacements: impl IntoIterator<Item = (char, S1)>,
        pair_replacements: impl IntoIterator<Item = ((char, char), S2)>,
        collapse_repeated_zwnj: bool,
    ) -> Result<Self>
    where
        S1: Into<Box<str>>,
        S2: Into<Box<str>>,
    {
        let del_set: BTreeSet<char> = deletions.into_iter().collect();

        let mut single_map: BTreeMap<char, Box<str>> = BTreeMap::new();
        for (src, dst_raw) in char_replacements {
            let dst: Box<str> = dst_raw.into();
            if dst.is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "RtlCharNormalizer replacement for U+{:04X} is empty; register deletions in the deletions set",
                    u32::from(src)
                )));
            }
            if dst.chars().any(char::is_whitespace) && !src.is_whitespace() {
                return Err(SpacyError::InvalidInput(format!(
                    "RtlCharNormalizer forbids whitespace replacement {dst:?} for non-whitespace U+{:04X}",
                    u32::from(src)
                )));
            }
            if dst.as_ref().chars().count() == 1 && dst.as_ref().starts_with(src) {
                continue;
            }
            single_map.insert(src, dst);
        }

        let mut pair_map: BTreeMap<(char, char), Box<str>> = BTreeMap::new();
        for ((c0, c1), dst_raw) in pair_replacements {
            let dst: Box<str> = dst_raw.into();
            if dst.is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "RtlCharNormalizer pair replacement for (U+{:04X}, U+{:04X}) must not be empty",
                    u32::from(c0),
                    u32::from(c1)
                )));
            }
            if dst.chars().any(char::is_whitespace) && !(c0.is_whitespace() || c1.is_whitespace()) {
                return Err(SpacyError::InvalidInput(format!(
                    "RtlCharNormalizer forbids whitespace pair replacement {dst:?} for non-whitespace pair"
                )));
            }
            pair_map.insert((c0, c1), dst);
        }

        let char_entries: Vec<CharReplacementEntry> = single_map
            .into_iter()
            .map(|(src, dst)| CharReplacementEntry { src, dst })
            .collect();
        let pair_entries: Vec<PairReplacementEntry> = pair_map
            .into_iter()
            .map(|(pair, dst)| PairReplacementEntry { pair, dst })
            .collect();

        Ok(Self {
            deletions: Arc::from(del_set.into_iter().collect::<Vec<_>>()),
            char_replacements: Arc::from(char_entries),
            pair_replacements: Arc::from(pair_entries),
            collapse_repeated_zwnj,
        })
    }

    /// Applies monotonic character normalization over `chunk`, returning a [`NormalizedView`].
    ///
    /// # Errors
    ///
    /// Propagates [`SpacyError::InvalidInput`] if edit boundary assembly detects an invariant violation.
    pub fn normalize<'a>(&self, chunk: &'a str) -> Result<NormalizedView<'a>> {
        if chunk.is_empty() {
            return Ok(NormalizedView::identity(chunk));
        }

        let mut builder = MonotonicEditBuilder::new(chunk);
        let mut prev_emitted_zwnj = false;
        let mut cursor = 0usize;

        while cursor < chunk.len() {
            let Some(ch0) = chunk[cursor..].chars().next() else {
                break;
            };
            let len0 = ch0.len_utf8();

            if !self.pair_replacements.is_empty()
                && let Some(ch1) = chunk[(cursor + len0)..].chars().next()
                && let Ok(pair_idx) = self
                    .pair_replacements
                    .binary_search_by_key(&(ch0, ch1), |entry| entry.pair)
            {
                let repl = self.pair_replacements[pair_idx].dst.as_ref();
                builder.push_replace(len0 + ch1.len_utf8(), repl)?;
                prev_emitted_zwnj = repl.ends_with('\u{200C}');
                cursor += len0 + ch1.len_utf8();
                continue;
            }

            if ch0 == '\u{200C}' && self.collapse_repeated_zwnj && prev_emitted_zwnj {
                builder.push_delete(len0)?;
                cursor += len0;
                continue;
            }

            if self.deletions.binary_search(&ch0).is_ok() {
                builder.push_delete(len0)?;
                cursor += len0;
                continue;
            }

            if let Ok(rep_idx) = self
                .char_replacements
                .binary_search_by_key(&ch0, |entry| entry.src)
            {
                let repl = self.char_replacements[rep_idx].dst.as_ref();
                builder.push_replace(len0, repl)?;
                prev_emitted_zwnj = repl.ends_with('\u{200C}');
                cursor += len0;
                continue;
            }

            builder.push_unchanged(len0)?;
            prev_emitted_zwnj = ch0 == '\u{200C}';
            cursor += len0;
        }

        builder.finish()
    }
}

// ---------------------------------------------------------------------------
// Sub-Engine B2 Contract: Semitic Clitic Compatibility Engine
// ---------------------------------------------------------------------------

/// Thread-safe proclitic-stem-enclitic compatibility engine with optional [`FstRuntime`] backing.
#[derive(Debug, Clone)]
pub struct CliticCompatibilityEngine {
    lang_code: &'static str,
    proclitic_to_stem_classes: Arc<BTreeMap<Box<str>, BTreeSet<Box<str>>>>,
    stem_to_enclitic_classes: Arc<BTreeMap<Box<str>, BTreeSet<Box<str>>>>,
    fst: FstRuntime,
}

impl CliticCompatibilityEngine {
    /// Creates a [`CliticCompatibilityEngine`] for `lang_code`.
    #[must_use]
    pub fn new(
        lang_code: &'static str,
        proclitic_to_stem_classes: BTreeMap<Box<str>, BTreeSet<Box<str>>>,
        stem_to_enclitic_classes: BTreeMap<Box<str>, BTreeSet<Box<str>>>,
        fst: FstRuntime,
    ) -> Self {
        Self {
            lang_code,
            proclitic_to_stem_classes: Arc::new(proclitic_to_stem_classes),
            stem_to_enclitic_classes: Arc::new(stem_to_enclitic_classes),
            fst,
        }
    }

    /// Returns the canonical ISO language code of this compatibility engine.
    #[must_use]
    pub const fn lang_code(&self) -> &'static str {
        self.lang_code
    }

    /// Checks whether `proclitic_class` may attach to `stem_class`.
    #[must_use]
    pub fn is_proclitic_compatible(&self, proclitic_class: &str, stem_class: &str) -> bool {
        self.proclitic_to_stem_classes
            .get(proclitic_class)
            .is_some_and(|allowed| allowed.contains(stem_class))
    }

    /// Checks whether `stem_class` may take `enclitic_class`.
    #[must_use]
    pub fn is_enclitic_compatible(&self, stem_class: &str, enclitic_class: &str) -> bool {
        self.stem_to_enclitic_classes
            .get(stem_class)
            .is_some_and(|allowed| allowed.contains(enclitic_class))
    }

    /// Borrows the underlying pure-Rust [`FstRuntime`].
    #[must_use]
    pub const fn fst(&self) -> &FstRuntime {
        &self.fst
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const JAN_PIECES: &[StaticExceptionPiece] =
        &[StaticExceptionPiece::new("Jan.", MorphemeRole::Stem).with_norm("Januari")];

    const SKOM_PIECES: &[StaticExceptionPiece] =
        &[StaticExceptionPiece::new("S.Kom.", MorphemeRole::Stem)];

    const TAYOY_PIECES: &[StaticExceptionPiece] = &[
        StaticExceptionPiece::new("tayo", MorphemeRole::Stem),
        StaticExceptionPiece::new("'y", MorphemeRole::Enclitic).with_norm("ay"),
    ];

    #[test]
    fn word_punct_scanner_protects_urls_numbers_exceptions_zwnj_hyphens_and_transitions() {
        let scanner = WordPunctScanner::with_exceptions(
            WordPunctScannerConfig::new(),
            vec![
                StaticWordException::unit("Jan.", JAN_PIECES, false, "ID_MONTH"),
                StaticWordException::unit("S.Kom.", SKOM_PIECES, false, "ID_DEGREE"),
                StaticWordException::unit("tayo'y", TAYOY_PIECES, true, "TL_CONTRACTION"),
            ],
        )
        .unwrap();

        let line = "(S.Kom.?) Jan. 20,000 buku-buku--Ma'arif https://spacy.io/test. user@example.org می‌روم 20فیصد Aliyaنے Tayo'y 'Ang''";
        let tokens = scanner.scan_line(line);
        let pairs: Vec<(&str, ScannedTokenKind)> = tokens
            .iter()
            .map(|t| (&line[t.span.clone()], t.kind))
            .collect();

        assert_eq!(
            pairs,
            vec![
                ("(", ScannedTokenKind::Punct),
                ("S.Kom.", ScannedTokenKind::Exception(1)),
                ("?", ScannedTokenKind::Punct),
                (")", ScannedTokenKind::Punct),
                ("Jan.", ScannedTokenKind::Exception(0)),
                ("20,000", ScannedTokenKind::Numeric),
                ("buku-buku", ScannedTokenKind::Word),
                ("--", ScannedTokenKind::Punct),
                ("Ma'arif", ScannedTokenKind::Word),
                ("https://spacy.io/test", ScannedTokenKind::UrlOrEmail),
                (".", ScannedTokenKind::Punct),
                ("user@example.org", ScannedTokenKind::UrlOrEmail),
                ("می\u{200c}روم", ScannedTokenKind::Word),
                ("20", ScannedTokenKind::Numeric),
                ("فیصد", ScannedTokenKind::Word),
                ("Aliya", ScannedTokenKind::Word),
                ("نے", ScannedTokenKind::Word),
                ("Tayo'y", ScannedTokenKind::Exception(2)),
                ("'", ScannedTokenKind::Punct),
                ("Ang", ScannedTokenKind::Word),
                ("''", ScannedTokenKind::Punct),
            ]
        );

        // Expand multi-piece contraction exception and verify 3-tier projection.
        let tayoy_tok = tokens
            .iter()
            .find(|t| &line[t.span.clone()] == "Tayo'y")
            .unwrap();
        let analyzed = scanner
            .expand_exception(line, tayoy_tok.span.clone(), 2)
            .unwrap();
        let clitic_spans =
            project_analyzed_word(line, &analyzed, SegmentationGranularity::CliticSplit).unwrap();
        assert_eq!(clitic_spans.len(), 2);
        assert_eq!(&line[clitic_spans[0].orig_span.clone()], "Tayo");
        assert_eq!(&line[clitic_spans[1].orig_span.clone()], "'y");
        assert_eq!(clitic_spans[1].norm_form.as_deref(), Some("ay"));
    }

    #[test]
    fn three_tier_granularity_projector_handles_clitics_prefixes_discontinuous_infixes_and_zero_length_feats()
     {
        // 1. Proclitic + Prefix + Stem + Suffix + Enclitic + zero-length fused feature:
        //    "kumembacanya" -> ku (0..2, Proclitic) + mem (2..5, Prefix) + baca (5..9, Stem) + kan (9..12, Suffix) + nya (12..15, Enclitic)
        let text = "kumembacakannya";
        let word = AnalyzedWord::new(0..text.len(), "AFFIX_TEST")
            .with_lemma("baca")
            .with_upos(Pos::Verb)
            .with_morphemes(vec![
                AnalyzedMorpheme::new(MorphemeRole::Proclitic, 0..2, "PRO_KU").with_lemma("ku"),
                AnalyzedMorpheme::new(MorphemeRole::Prefix, 2..5, "PRE_MEM"),
                AnalyzedMorpheme::new(MorphemeRole::Stem, 5..9, "ROOT").with_lemma("baca"),
                AnalyzedMorpheme::new(MorphemeRole::Stem, 9..9, "ZERO_VOICE")
                    .with_feat("Voice", "Act"),
                AnalyzedMorpheme::new(MorphemeRole::Suffix, 9..12, "SUF_KAN"),
                AnalyzedMorpheme::new(MorphemeRole::Enclitic, 12..15, "ENC_NYA").with_lemma("nya"),
            ]);

        // WordWithMorph -> 1 span, 5 non-empty sub_morphemes, zero-length feature absorbed
        let wwm =
            project_analyzed_word(text, &word, SegmentationGranularity::WordWithMorph).unwrap();
        assert_eq!(wwm.len(), 1);
        assert_eq!(&text[wwm[0].orig_span.clone()], "kumembacakannya");
        assert_eq!(wwm[0].lemma.as_deref(), Some("baca"));
        assert_eq!(wwm[0].feats.get("Voice").map(Box::as_ref), Some("Act"));
        assert_eq!(wwm[0].sub_morphemes.len(), 5);

        // CliticSplit -> "ku" + "membacakan" (with 3 sub_morphemes) + "nya"
        let cs = project_analyzed_word(text, &word, SegmentationGranularity::CliticSplit).unwrap();
        let cs_surfaces: Vec<&str> = cs.iter().map(|s| &text[s.orig_span.clone()]).collect();
        assert_eq!(cs_surfaces, vec!["ku", "membacakan", "nya"]);
        assert_eq!(cs[1].lemma.as_deref(), Some("baca"));
        assert_eq!(cs[1].sub_morphemes.len(), 3);
        assert_eq!(cs[1].feats.get("Voice").map(Box::as_ref), Some("Act"));

        // MorphemeSplit -> "ku" + "mem" + "baca" + "kan" + "nya"
        let ms =
            project_analyzed_word(text, &word, SegmentationGranularity::MorphemeSplit).unwrap();
        let ms_surfaces: Vec<&str> = ms.iter().map(|s| &text[s.orig_span.clone()]).collect();
        assert_eq!(ms_surfaces, vec!["ku", "mem", "baca", "kan", "nya"]);
        assert_eq!(ms[2].lemma.as_deref(), Some("baca"));

        // 2. Discontinuous Tagalog infix: "bumili" ("b" 0..1 + "um" 1..3 + "ili" 3..6)
        //    Even in MorphemeSplit, discontinuous Infix MUST stay inside the contiguous stem span!
        let tl_text = "bumili";
        let tl_word = AnalyzedWord::new(0..6, "TL_INFIX")
            .with_lemma("bili")
            .with_morphemes(vec![
                AnalyzedMorpheme::new(MorphemeRole::Stem, 0..1, "TL_STEM_HEAD"),
                AnalyzedMorpheme::new(MorphemeRole::Infix, 1..3, "TL_UM").with_lemma("um"),
                AnalyzedMorpheme::new(MorphemeRole::Stem, 3..6, "TL_STEM_TAIL").with_lemma("bili"),
            ]);

        for gran in [
            SegmentationGranularity::WordWithMorph,
            SegmentationGranularity::CliticSplit,
            SegmentationGranularity::MorphemeSplit,
        ] {
            let projected = project_analyzed_word(tl_text, &tl_word, gran).unwrap();
            assert_eq!(projected.len(), 1);
            assert_eq!(&tl_text[projected[0].orig_span.clone()], "bumili");
            assert_eq!(projected[0].lemma.as_deref(), Some("bili"));
            assert_eq!(projected[0].sub_morphemes.len(), 3);
        }
    }

    #[test]
    fn affix_rule_machine_enforces_depth_branch_caps_and_deterministic_tie_breaking() {
        let trie = SafeDoubleArrayTrie::build(&[
            ("kalah", 1),
            ("alah", 1),
            ("ajar", 1),
            ("tarik", 1),
            ("ari", 1),
        ])
        .unwrap();

        let rules = vec![
            AffixStripRule::new(AffixKind::Suffix, "kan", "", 3, "SUF_KAN"),
            AffixStripRule::new(AffixKind::Prefix, "meng", "", 3, "PRE_MENG_ZERO"),
            AffixStripRule::new(AffixKind::Prefix, "meng", "k", 3, "PRE_MENG_K"),
            AffixStripRule::new(AffixKind::Prefix, "men", "t", 3, "PRE_MEN_T"),
            AffixStripRule::new(AffixKind::Prefix, "men", "n", 3, "PRE_MEN_N"),
            AffixStripRule::new(AffixKind::Suffix, "k", "", 3, "SUF_K"),
        ];

        let machine = AffixRuleMachine::from_trie("id", rules, trie);
        assert_eq!(machine.lang_code(), "id");
        assert!(machine.contains_root("kalah"));
        assert!(!machine.contains_root("menarik"));

        // "mengalahkan" -> depth 2 yields both "kalah" (5 bytes) and "alah" (4 bytes).
        // Tie-break: equal strip_depth (2) -> longest root byte length ("kalah" > "alah").
        let candidates = machine.search_root_candidates("mengalahkan");
        assert!(!candidates.is_empty());
        assert_eq!(candidates[0].stem.as_ref(), "kalah");
        assert_eq!(candidates[0].strip_depth, 2);

        // "menarik": depth 1 ("men" -> "t" => "tarik", 5 bytes) beats depth 2 ("tarik" - "k" ... / "ari").
        let best_tarik = machine.strip_to_root("menarik").unwrap();
        assert_eq!(best_tarik.stem.as_ref(), "tarik");
        assert_eq!(best_tarik.strip_depth, 1);

        // Depth cap of 1 blocks 2-step derivation of "mengalahkan".
        let shallow = machine.clone().with_max_strip_depth(1);
        assert!(shallow.strip_to_root("mengalahkan").is_none());

        // Branch cap of 1 stops search deterministically without panic.
        let tight_branch = machine.with_max_branch_candidates(1);
        assert!(tight_branch.search_root_candidates("mengalahkan").len() <= 1);
    }

    #[test]
    fn rtl_char_normalizer_preserves_fast_path_projects_edits_and_rejects_whitespace_injection() {
        // Reject whitespace injection in single or pair replacements at construction time.
        assert!(matches!(
            RtlCharNormalizer::new(
                [],
                [('\u{FDFD}', "بسم الله")],
                Vec::<((char, char), &str)>::new(),
                true
            ),
            Err(SpacyError::InvalidInput(_))
        ));

        let normalizer = RtlCharNormalizer::new(
            ['\u{0640}', '\u{064E}', '\u{064F}', '\u{0650}', '\u{0651}'],
            [
                ('\u{0643}', "ک"),    // Arabic Kaf -> Persian/Urdu Keheh (1 -> 1)
                ('\u{064A}', "ی"),    // Arabic Yeh -> Farsi Yeh (1 -> 1)
                ('\u{FEFB}', "لا"),    // Lam-Alef ligature -> 2-char "لا" (1 -> 2, no space)
                ('\u{FDFC}', "ریال"), // Rial sign -> "ریال" (1 -> 4, no space)
            ],
            [(('ا', '\u{0653}'), "آ"), (('ا', '\u{0654}'), "أ")],
            true,
        )
        .unwrap();

        // 1. Unmodified text takes Cow::Borrowed zero-allocation fast path.
        let clean = "می\u{200c}روم کتاب";
        let fast_view = normalizer.normalize(clean).unwrap();
        assert!(!fast_view.is_modified());
        assert_eq!(fast_view.as_str(), clean);

        // 2. Combined 2->1 ("آب" -> "آب"), 1->0 diacritic + Tatweel + repeated ZWNJ deletion,
        //    1->1 Arabic Yeh/Kaf folding, and 1->2 ligature ("ﻻ") reverse-project cleanly!
        let noisy = "آبِ کِتـاب\u{200c}\u{200c}ها ﻻ 100﷼";
        let view = normalizer.normalize(noisy).unwrap();
        assert!(view.is_modified());
        assert_eq!(view.as_str(), "آب کتاب\u{200c}ها لا 100ریال");

        let scanner = WordPunctScanner::new();
        let scanned = scanner.scan_line(view.as_str());
        let orig_slices: Vec<&str> = scanned
            .iter()
            .map(|tok| {
                let orig_range = view.project_to_original(tok.span.clone()).unwrap();
                &noisy[orig_range]
            })
            .collect();
        assert_eq!(
            orig_slices,
            vec!["آبِ", "کِتـاب\u{200c}\u{200c}ها", "ﻻ", "100", "﷼"]
        );

        // 3. Direct MonotonicEditBuilder also rejects injecting whitespace into non-whitespace slices.
        let mut bad_builder = MonotonicEditBuilder::new("کردیا");
        assert!(matches!(
            bad_builder.push_replace("کردیا".len(), "کر دیا"),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
