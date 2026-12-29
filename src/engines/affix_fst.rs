//! Archetype B line-level scanner, 3-tier granularity byte projector, bounded affix-stripping
//! state machine, monotonic RTL normalization builders, Semitic clitic compatibility contracts,
//! morphotactic suffix-slot / external `.hfstol` FST integration, and Indic reverse-sandhi
//! agglutinative decomposition (`SandhiAgglutinativeEngine`).
//!
//! Provides shared `Send + Sync` Layer 3 infrastructure for Archetype B agglutinative, clitic,
//! reverse-sandhi, and FST language families without backtracking regular expressions or
//! `spacy_language::Language` dependencies.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::io::Read;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::{Result, SpacyError};

pub use crate::chunk::{NonEmptyLines, iter_nonempty_lines, line_chunk_ranges};
use crate::chunk::{ScriptChunker, ScriptGroup};
use crate::engines::SegmentationGranularity;
use crate::lexicon::{BoundedResourceLoader, FstRuntime, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;
use crate::norm::{EditSegment, NormalizedView};
use crate::span::{RawMorphemeSpan, RawSubMorpheme, validate_monotonic_spans};

// DD:F-2 — Rank Semitic clitic-stem-enclitic analyses with deterministic fixed-point i64 integer priority scores.
// DD:F-3 — Enforce non-empty, contiguous, whitespace-free UTF-8 byte spans across granularity projections.
// DD:F-4 — Enforce #![deny(unsafe_code)], Send + Sync Arc structures, BTreeMap/BTreeSet determinism, and search caps.
// DD:DQ-4 — Provide clean-room pure-Rust affix and clitic engines without copyleft code.
// DD:DQ-8 — Project AnalyzedWord across WordWithMorph, CliticSplit (Archetype B default), and MorphemeSplit.
// DD:DQ-9 — Keep Layer 3 Archetype B engines decoupled from spacy_language::Language.
// DD:DQ-10 — Preserve Cow::Borrowed fast path and piecewise monotonic EditSegment reverse byte projection.
// DD:DQ-11 — Enforce SegmenterLimits byte and entry caps on external BAMA and ALMORGEANA morphology loaders.
// DD:DQ-46 — Establish shared Archetype B scanning, projection, affix-stripping, and monotonic RTL normalization core.
// DD:DQ-47 — Combine newline chunking, WordPunctScanner, whitespace-free RTL normalization, and 3-tier span projection.
// DD:DQ-48 — Isolate copyleft Semitic analyzers via clean-room 3-slot compatibility matrices and bounded external loaders.
// DD:DQ-49 — Bound affix stripping depth and candidate branching with SafeDoubleArrayTrie root verification.
// DD:DQ-50 — Preserve discontinuous infixes inside contiguous stem spans while recording RawSubMorpheme offsets.
// DD:DQ-56 — Implement 3-trie TableAB/BC/AC CliticCompatibilityEngine, 64-candidate i64 ranker, and BAMA/.db loaders.
// DD:DQ-57 — Preserve word-internal Hebrew Gershayim and internal/trailing Unicode Geresh without breaking quote tokens.
// DD:DQ-58 — Support UD_Arabic-PADT definite-article attachment toggles and fused Lam-Alef norm composition.
// DD:DQ-62 — Implement Sub-Engine B3 MorphotacticFstEngine uniting root-trie morphotactics and external .hfstol adapters.
// DD:DQ-90 — Implement clean-room reverse-sandhi engine with bounded depth 6, branch cap 64, and atomic vowel-fusion projection.
// DD:DQ-95 — Expand Archetype B Layer 3 core for Sanskrit and Dravidian agglutinative language packs.
// DD:DQ-96 — Preserve abugida combining marks in WordPunctScanner and project FusedAtomic vowel sandhi atomically.
// DD:DQ-100 — Provide deterministic phonological ending OOV stem guesser hook for agglutinative paradigms.
// DD:DQ-101 — Enforce bounded external user stem and .hfstol loaders under SegmenterLimits.
// DD:O-3 — Establish AffixRuleMachine, CliticCompatibilityEngine, and MorphotacticFstEngine contracts for Archetype B.
// DD:O-5 — Provide shared Layer 3 reverse-sandhi and agglutinative engine infrastructure for scheduled Indic packs.

/// Default maximum sequential affix-stripping depth per word in [`AffixRuleMachine`] (`6`).
pub const DEFAULT_MAX_AFFIX_STRIP_DEPTH: usize = 6;

/// Default maximum candidate branches explored per word in [`AffixRuleMachine`] (`64`).
pub const DEFAULT_MAX_AFFIX_BRANCH_CANDIDATES: usize = 64;

/// Default maximum compatible clitic-stem-enclitic candidates evaluated per word in
/// [`CliticCompatibilityEngine`] (`64`).
pub const DEFAULT_MAX_CLITIC_CANDIDATES: usize = 64;

/// Default maximum reverse-sandhi and suffix decomposition depth per word in
/// [`SandhiAgglutinativeEngine`] (`6`).
pub const DEFAULT_MAX_SANDHI_DECOMP_DEPTH: usize = 6;

/// Default maximum candidate branches explored per search stage in
/// [`SandhiAgglutinativeEngine`] (`64`).
pub const DEFAULT_MAX_SANDHI_BRANCH_CANDIDATES: usize = 64;

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<WordPunctScanner>();
    assert_send_sync::<AffixRuleMachine>();
    assert_send_sync::<RtlCharNormalizer>();
    assert_send_sync::<CliticCompatibilityEngine>();
    assert_send_sync::<MorphotacticFstEngine>();
    assert_send_sync::<PhonologicalSuffixGuesser>();
    assert_send_sync::<SandhiAgglutinativeEngine>();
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
            if grp.iter().any(|m| m.norm_form.is_some()) {
                let mut composed = String::with_capacity(slice.len() + 4);
                for m in grp {
                    match &m.norm_form {
                        Some(nf) => composed.push_str(nf),
                        None => composed.push_str(&original_text[m.orig_span.clone()]),
                    }
                }
                span.norm_form = Some(composed.into_boxed_str());
            }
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
    /// Preserve single Hebrew acronym Gershayim (`"` or `\u{05F4}` `״`) between Hebrew letters and
    /// single Unicode Geresh (`\u{05F3}` `׳`) internally or at the end of a Hebrew token.
    pub preserve_hebrew_gershayim_geresh: bool,
    /// Preserve Indic abugida word-internal abbreviation signs (`॰` `U+0970` in `"डॉ॰"`, `"उ॰प्र॰"`),
    /// avagrahas (`ऽ` `U+093D`), viramas/pulli, atomic chillus (`ൺ..ൿ`), and ZWNJ/ZWJ while
    /// detaching single and double dandas (`।` `U+0964`, `॥` `U+0965`) as punctuation.
    pub preserve_indic_abugida_tokens: bool,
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
            preserve_hebrew_gershayim_geresh: false,
            preserve_indic_abugida_tokens: false,
        }
    }

    /// Creates an Indic abugida [`WordPunctScannerConfig`] preset enabling
    /// [`Self::preserve_indic_abugida_tokens`].
    #[must_use]
    pub const fn indic_abugida() -> Self {
        Self::new().with_preserve_indic_abugida_tokens(true)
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

    /// Configures Hebrew acronym Gershayim (`"` / `״`) and Unicode Geresh (`׳`) preservation.
    #[must_use]
    pub const fn with_preserve_hebrew_gershayim_geresh(mut self, flag: bool) -> Self {
        self.preserve_hebrew_gershayim_geresh = flag;
        self
    }

    /// Configures Indic abugida abbreviation-sign (`॰` `U+0970`) and token-integrity preservation.
    #[must_use]
    pub const fn with_preserve_indic_abugida_tokens(mut self, flag: bool) -> Self {
        self.preserve_indic_abugida_tokens = flag;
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
        let mut prev_base_is_hebrew = false;

        while cursor < line.len() {
            let Some(ch) = line[cursor..].chars().next() else {
                break;
            };
            let ch_len = ch.len_utf8();

            if is_combining_mark(ch) {
                cursor += ch_len;
                continue;
            }

            if is_inline_joiner(ch) {
                prev_base_is_hebrew = false;
                cursor += ch_len;
                continue;
            }

            if is_supported_digit(ch) {
                if self.config.split_digit_letter_transitions {
                    break;
                }
                prev_base_is_hebrew = false;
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
                prev_base_is_hebrew = is_hebrew_letter_char(ch);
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
                        prev_base_is_hebrew = false;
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
                    prev_base_is_hebrew = false;
                    cursor = after;
                    continue;
                }
            }

            if self.config.preserve_hebrew_gershayim_geresh && cursor > start && prev_base_is_hebrew
            {
                let after = cursor + ch_len;
                if matches!(ch, '"' | '\u{05F4}')
                    && next_non_combining_char(&line[after..]).is_some_and(is_hebrew_letter_char)
                {
                    prev_base_is_hebrew = false;
                    cursor = after;
                    continue;
                }
                if ch == '\u{05F3}' && !line[after..].starts_with('\u{05F3}') {
                    prev_base_is_hebrew = false;
                    cursor = after;
                    continue;
                }
            }

            if self.config.preserve_indic_abugida_tokens && cursor > start && ch == '\u{0970}' {
                prev_base_is_hebrew = false;
                cursor += ch_len;
                continue;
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
            | '\u{06D4}' | '\u{0964}' | '\u{0965}' | ']' | '}' | '\'' | '\u{2019}' => true,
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

/// Returns `true` if `ch` is a supported decimal or traditional numeral character across ASCII
/// (`0`–`9`), Persian (`۰`–`۹`), Arabic-Indic (`٠`–`٩`), Brahmi/Ol Chiki/Meetei Mayek decimal
/// digits, Tamil traditional numeral signs (`௰`, `௱`, `௲`), or Malayalam traditional numeral and
/// fraction signs (`൰`–`൸`).
#[must_use]
pub const fn is_supported_digit(ch: char) -> bool {
    ch.is_ascii_digit()
        || matches!(
            ch as u32,
            0x0660..=0x0669
                | 0x06F0..=0x06F9
                | 0x0966..=0x096F
                | 0x09E6..=0x09EF
                | 0x0A66..=0x0A6F
                | 0x0AE6..=0x0AEF
                | 0x0B66..=0x0B6F
                | 0x0BE6..=0x0BF2
                | 0x0C66..=0x0C6F
                | 0x0CE6..=0x0CEF
                | 0x0D66..=0x0D78
                | 0x1C50..=0x1C59
                | 0xABF0..=0xABF9
        )
}

/// Returns `true` if `ch` is an Indic abugida dependent vowel sign, virama/halant/pulli,
/// candrabindu, anusvara, visarga, nukta, or Vedic pitch/accent combining mark (`Mn`/`Mc`/`Me`).
#[must_use]
pub const fn is_abugida_combining_mark(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        // Devanagari
        0x0900..=0x0903
            | 0x093A..=0x093C
            | 0x093E..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            // Bengali-Assamese
            | 0x0981..=0x0983
            | 0x09BC
            | 0x09BE..=0x09C4
            | 0x09C7..=0x09C8
            | 0x09CB..=0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            | 0x09FE
            // Gurmukhi
            | 0x0A01..=0x0A03
            | 0x0A3C
            | 0x0A3E..=0x0A42
            | 0x0A47..=0x0A48
            | 0x0A4B..=0x0A4D
            | 0x0A51
            | 0x0A70..=0x0A71
            | 0x0A75
            // Gujarati
            | 0x0A81..=0x0A83
            | 0x0ABC
            | 0x0ABE..=0x0AC5
            | 0x0AC7..=0x0AC9
            | 0x0ACB..=0x0ACD
            | 0x0AE2..=0x0AE3
            | 0x0AFA..=0x0AFF
            // Odia
            | 0x0B01..=0x0B03
            | 0x0B3C
            | 0x0B3E..=0x0B44
            | 0x0B47..=0x0B48
            | 0x0B4B..=0x0B4D
            | 0x0B55..=0x0B57
            | 0x0B62..=0x0B63
            // Tamil (including pulli U+0BCD)
            | 0x0B82
            | 0x0BBE..=0x0BC2
            | 0x0BC6..=0x0BC8
            | 0x0BCA..=0x0BCD
            | 0x0BD7
            // Telugu
            | 0x0C00..=0x0C04
            | 0x0C3C
            | 0x0C3E..=0x0C44
            | 0x0C46..=0x0C48
            | 0x0C4A..=0x0C4D
            | 0x0C55..=0x0C56
            | 0x0C62..=0x0C63
            // Kannada
            | 0x0C81..=0x0C83
            | 0x0CBC
            | 0x0CBE..=0x0CC4
            | 0x0CC6..=0x0CC8
            | 0x0CCA..=0x0CCD
            | 0x0CD5..=0x0CD6
            | 0x0CE2..=0x0CE3
            | 0x0CF3
            // Malayalam (including vertical/circular viramas U+0D3B..=U+0D3C and chandrakkala U+0D4D)
            | 0x0D00..=0x0D03
            | 0x0D3B..=0x0D3C
            | 0x0D3E..=0x0D44
            | 0x0D46..=0x0D48
            | 0x0D4A..=0x0D4D
            | 0x0D57
            | 0x0D62..=0x0D63
            // Vedic Extensions & Devanagari Extended & Meetei Mayek combining marks
            | 0x1CD0..=0x1CD2
            | 0x1CD4..=0x1CE8
            | 0x1CED
            | 0x1CF4
            | 0x1CF7..=0x1CF9
            | 0xA8E0..=0xA8F1
            | 0xA8FF
            | 0xAAEB..=0xAAEF
            | 0xAAF5..=0xAAF6
            | 0xABE3..=0xABEA
            | 0xABEC..=0xABED
    )
}

fn is_inline_joiner(ch: char) -> bool {
    matches!(ch, '\u{200C}' | '\u{200D}')
}

fn is_hebrew_letter_char(ch: char) -> bool {
    matches!(
        u32::from(ch),
        0x05D0..=0x05EA | 0x05EF..=0x05F2 | 0xFB1D | 0xFB1F..=0xFB4F
    )
}

fn next_non_combining_char(text: &str) -> Option<char> {
    text.chars().find(|&c| !is_combining_mark(c))
}

fn next_char_is_word_core(text: &str, idx: usize) -> bool {
    text.get(idx..)
        .and_then(|s| s.chars().next())
        .is_some_and(is_word_core_char)
}

fn is_combining_mark(ch: char) -> bool {
    if is_abugida_combining_mark(ch) {
        return true;
    }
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
    // Include Arabic Tatweel (0x0640), standalone Hamza (0x0621), presentation letters,
    // Indic avagrahas (U+093D, U+09BD, U+0ABD, U+0B3D, U+0C3D, U+0CBD, U+0D3D), and
    // Malayalam atomic chillus (U+0D7A..=U+0D7F).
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
            | 0x093D
            | 0x09BD
            | 0x0ABD
            | 0x0B3D
            | 0x0C3D
            | 0x0CBD
            | 0x0D3D
            | 0x0D7A..=0x0D7F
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
            | '\u{0964}'
            | '\u{0965}'
            | '\u{0970}'
            | '\u{1C7E}'
            | '\u{1C7F}'
            | '\u{2010}'..='\u{2027}'
            | '\u{2030}'..='\u{205E}'
            | '\u{3001}'..='\u{301F}'
            | '\u{AAF0}'
            | '\u{AAF1}'
            | '\u{ABEB}'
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
// Sub-Engine B2: Semitic 3-Slot Clitic Compatibility Matrix Engine & Loaders
// ---------------------------------------------------------------------------

/// Constituent sub-segment inside a compound prefix or suffix entry of
/// [`CliticCompatibilityEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliticSubPiece {
    /// Unicode scalar count (`chars().count()`) covered by this sub-piece (`>= 1`).
    pub char_len: u16,
    /// Structural role assigned during Stage 3 granularity projection.
    pub role: MorphemeRole,
    /// Optional base lemma assigned when detached as an independent token.
    pub lemma: Option<Box<str>>,
    /// Optional normalized surface override (`NORM`), such as `"ال"` on elided `"ل"` in `"لل-"`.
    pub norm_form: Option<Box<str>>,
    /// Marks a definite-article morpheme (`ال-` or fused `ل-`) controlled by
    /// [`CliticCompatibilityEngine::split_definite_article`].
    pub is_definite_article: bool,
}

impl CliticSubPiece {
    /// Creates a [`CliticSubPiece`] covering `char_len` Unicode scalars with `role`.
    #[must_use]
    pub const fn new(char_len: u16, role: MorphemeRole) -> Self {
        Self {
            char_len,
            role,
            lemma: None,
            norm_form: None,
            is_definite_article: false,
        }
    }

    /// Sets the base lemma (`LEMMA`) for this sub-piece.
    #[must_use]
    pub fn with_lemma(mut self, lemma: impl Into<Box<str>>) -> Self {
        self.lemma = Some(lemma.into());
        self
    }

    /// Sets the normalized surface override (`NORM`) for this sub-piece.
    #[must_use]
    pub fn with_norm_form(mut self, norm_form: impl Into<Box<str>>) -> Self {
        self.norm_form = Some(norm_form.into());
        self
    }

    /// Marks whether this sub-piece represents a definite article.
    #[must_use]
    pub const fn with_definite_article(mut self, is_definite_article: bool) -> Self {
        self.is_definite_article = is_definite_article;
        self
    }
}

/// Prefix (`cat_A`) lexicon entry stored in [`CliticCompatibilityEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliticPrefixEntry {
    /// Unvocalized prefix surface string (empty `""` for a null prefix).
    pub surface: Box<str>,
    /// Numeric `cat_A` category identifier indexed into `TableAB` and `TableAC`.
    pub cat_id: u16,
    /// Ordered constituent sub-pieces whose `char_len` sum equals `surface.chars().count()`.
    pub pieces: Box<[CliticSubPiece]>,
    /// Static diagnostic identifier emitted when this entry participates in an analysis.
    pub rule_tag: &'static str,
}

impl CliticPrefixEntry {
    /// Creates a [`CliticPrefixEntry`] for `surface` and `cat_id`.
    ///
    /// When `surface` is non-empty, defaults to a single [`MorphemeRole::Proclitic`] sub-piece
    /// covering the full prefix character length unless overridden with [`Self::with_pieces`].
    #[must_use]
    pub fn new(surface: impl Into<Box<str>>, cat_id: u16, rule_tag: &'static str) -> Self {
        let surface: Box<str> = surface.into();
        let pieces = if surface.is_empty() {
            Box::from([])
        } else {
            let char_len = u16::try_from(surface.chars().count()).unwrap_or(u16::MAX);
            Box::from([
                CliticSubPiece::new(char_len, MorphemeRole::Proclitic).with_lemma(surface.as_ref())
            ])
        };
        Self {
            surface,
            cat_id,
            pieces,
            rule_tag,
        }
    }

    /// Overrides the constituent [`CliticSubPiece`] decomposition of this prefix.
    #[must_use]
    pub fn with_pieces(mut self, pieces: Vec<CliticSubPiece>) -> Self {
        self.pieces = pieces.into_boxed_slice();
        self
    }
}

/// Stem (`cat_B`) lexicon entry stored in [`CliticCompatibilityEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliticStemEntry {
    /// Unvocalized stem surface string (must be non-empty).
    pub surface: Box<str>,
    /// Numeric `cat_B` category identifier indexed into `TableAB` and `TableBC`.
    pub cat_id: u16,
    /// Representative unvocalized base lemma (`LEMMA`).
    pub lemma: Box<str>,
    /// Optional coarse Universal Dependencies part-of-speech hint (`POS`).
    pub upos: Option<Pos>,
    /// Static diagnostic identifier emitted when this stem entry matches.
    pub rule_tag: &'static str,
}

impl CliticStemEntry {
    /// Creates a [`CliticStemEntry`] with `surface`, `cat_id`, `lemma`, and `rule_tag`.
    #[must_use]
    pub fn new(
        surface: impl Into<Box<str>>,
        cat_id: u16,
        lemma: impl Into<Box<str>>,
        rule_tag: &'static str,
    ) -> Self {
        Self {
            surface: surface.into(),
            cat_id,
            lemma: lemma.into(),
            upos: None,
            rule_tag,
        }
    }

    /// Attaches a coarse Universal Dependencies [`Pos`] tag hint to this stem.
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }
}

/// Suffix (`cat_C`) lexicon entry stored in [`CliticCompatibilityEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliticSuffixEntry {
    /// Unvocalized suffix surface string (empty `""` for a null suffix).
    pub surface: Box<str>,
    /// Numeric `cat_C` category identifier indexed into `TableBC` and `TableAC`.
    pub cat_id: u16,
    /// Ordered constituent sub-pieces whose `char_len` sum equals `surface.chars().count()`.
    pub pieces: Box<[CliticSubPiece]>,
    /// Static diagnostic identifier emitted when this suffix entry matches.
    pub rule_tag: &'static str,
}

impl CliticSuffixEntry {
    /// Creates a [`CliticSuffixEntry`] for `surface` and `cat_id`.
    ///
    /// When `surface` is non-empty, defaults to a single [`MorphemeRole::Enclitic`] sub-piece
    /// covering the full suffix character length unless overridden with [`Self::with_pieces`].
    #[must_use]
    pub fn new(surface: impl Into<Box<str>>, cat_id: u16, rule_tag: &'static str) -> Self {
        let surface: Box<str> = surface.into();
        let pieces = if surface.is_empty() {
            Box::from([])
        } else {
            let char_len = u16::try_from(surface.chars().count()).unwrap_or(u16::MAX);
            Box::from([
                CliticSubPiece::new(char_len, MorphemeRole::Enclitic).with_lemma(surface.as_ref())
            ])
        };
        Self {
            surface,
            cat_id,
            pieces,
            rule_tag,
        }
    }

    /// Overrides the constituent [`CliticSubPiece`] decomposition of this suffix.
    #[must_use]
    pub fn with_pieces(mut self, pieces: Vec<CliticSubPiece>) -> Self {
        self.pieces = pieces.into_boxed_slice();
        self
    }
}

/// Specification assembling a three-slot [`CliticCompatibilityEngine`] via
/// [`CliticCompatibilityEngine::from_spec`].
#[derive(Debug, Clone)]
pub struct CliticEngineSpec {
    /// Canonical ISO language code (`"ar"`, `"he"`, etc.).
    pub lang_code: &'static str,
    /// Optional symbolic `cat_A` names indexed by `u16` identifier.
    pub cat_a_names: Vec<Box<str>>,
    /// Optional symbolic `cat_B` names indexed by `u16` identifier.
    pub cat_b_names: Vec<Box<str>>,
    /// Optional symbolic `cat_C` names indexed by `u16` identifier.
    pub cat_c_names: Vec<Box<str>>,
    /// Prefix (`cat_A`) entries, including empty-surface null prefixes.
    pub prefixes: Vec<CliticPrefixEntry>,
    /// Non-empty stem (`cat_B`) entries.
    pub stems: Vec<CliticStemEntry>,
    /// Suffix (`cat_C`) entries, including empty-surface null suffixes.
    pub suffixes: Vec<CliticSuffixEntry>,
    /// Allowed `(cat_A, cat_B)` compatibility pairs (`TableAB`).
    pub table_ab: Vec<(u16, u16)>,
    /// Allowed `(cat_B, cat_C)` compatibility pairs (`TableBC`).
    pub table_bc: Vec<(u16, u16)>,
    /// Allowed `(cat_A, cat_C)` compatibility pairs (`TableAC`).
    pub table_ac: Vec<(u16, u16)>,
    /// Fold Arabic `أ`/`إ`/`آ`/`ٱ` -> `ا`, `ى` -> `ي`, and `ة` -> `ه` (`1 -> 1` char lookup key).
    pub arabic_lookup_folding: bool,
    /// Detach definite-article sub-pieces (`is_definite_article == true`) in `CliticSplit`.
    pub split_definite_article: bool,
    /// Per-word cap on compatible `(prefix, stem, suffix)` candidates evaluated.
    pub max_candidates: usize,
    /// Optional backing [`FstRuntime`].
    pub fst: FstRuntime,
}

impl CliticEngineSpec {
    /// Creates an empty [`CliticEngineSpec`] for `lang_code` with default options.
    #[must_use]
    pub fn new(lang_code: &'static str) -> Self {
        Self {
            lang_code,
            cat_a_names: Vec::new(),
            cat_b_names: Vec::new(),
            cat_c_names: Vec::new(),
            prefixes: Vec::new(),
            stems: Vec::new(),
            suffixes: Vec::new(),
            table_ab: Vec::new(),
            table_bc: Vec::new(),
            table_ac: Vec::new(),
            arabic_lookup_folding: lang_code == "ar",
            split_definite_article: false,
            max_candidates: DEFAULT_MAX_CLITIC_CANDIDATES,
            fst: FstRuntime::empty(),
        }
    }

    /// Configures `1 -> 1` Arabic Alef/Yeh/Teh-Marbuta orthographic trie lookup folding.
    #[must_use]
    pub const fn with_arabic_lookup_folding(mut self, flag: bool) -> Self {
        self.arabic_lookup_folding = flag;
        self
    }

    /// Configures whether definite-article pieces detach in `CliticSplit`.
    #[must_use]
    pub const fn with_split_definite_article(mut self, flag: bool) -> Self {
        self.split_definite_article = flag;
        self
    }

    /// Overrides the maximum compatible candidates evaluated per word.
    #[must_use]
    pub const fn with_max_candidates(mut self, max_candidates: usize) -> Self {
        self.max_candidates = max_candidates;
        self
    }
}

/// Validated three-slot `(prefix, stem, suffix)` candidate ranked by fixed-point `i64` priority.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliticAnalysisCandidate {
    /// Fixed-point `i64` priority score (`is_direct_stem` -> fewest detached clitics -> longest stem bytes).
    pub priority_score: i64,
    /// `true` when both prefix and suffix are empty (direct single-stem lexicon match).
    pub is_direct_stem: bool,
    /// Count of constituent sub-pieces that detach in `CliticSplit`.
    pub detached_clitic_count: usize,
    /// UTF-8 byte length of the matched stem inside the normalized word slice.
    pub stem_byte_len: usize,
    /// Unicode scalar count covered by the prefix (`0` for null prefix).
    pub prefix_char_len: usize,
    /// Unicode scalar count covered by the stem (`>= 1`).
    pub stem_char_len: usize,
    /// Unicode scalar count covered by the suffix (`0` for null suffix).
    pub suffix_char_len: usize,
    /// Matched `(cat_A, cat_B, cat_C)` category identifier triple.
    pub cat_triple: (u16, u16, u16),
    /// Representative base lemma (`LEMMA`) from the matched stem entry.
    pub lemma: Box<str>,
    /// Coarse Universal Dependencies [`Pos`] tag hint from the matched stem entry.
    pub upos: Option<Pos>,
    /// Prefix constituent sub-pieces.
    pub prefix_pieces: Box<[CliticSubPiece]>,
    /// Suffix constituent sub-pieces.
    pub suffix_pieces: Box<[CliticSubPiece]>,
    /// Diagnostic rule tag from the matched stem entry.
    pub rule_tag: &'static str,
}

/// Folds an Arabic Unicode character into its `1 -> 1` unvocalized lookup key equivalent
/// (`أ`/`إ`/`آ`/`ٱ` -> `ا`, `ى` -> `ي`, `ة` -> `ه`), returning all other scalars unchanged.
#[must_use]
pub const fn fold_arabic_lookup_char(ch: char) -> char {
    match ch {
        '\u{0622}' | '\u{0623}' | '\u{0625}' | '\u{0671}' => '\u{0627}',
        '\u{0649}' => '\u{064A}',
        '\u{0629}' => '\u{0647}',
        other => other,
    }
}

fn fold_arabic_lookup_cow(text: &str, enabled: bool) -> Cow<'_, str> {
    if !enabled || !text.chars().any(|c| fold_arabic_lookup_char(c) != c) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(text.chars().map(fold_arabic_lookup_char).collect())
}

/// Decodes a Buckwalter ASCII transliteration string into Arabic Unicode.
///
/// Characters that already reside in Arabic Unicode blocks pass through unchanged so mixed or
/// pre-decoded strings remain idempotent.
#[must_use]
pub fn decode_buckwalter_to_arabic(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for ch in input.chars() {
        let mapped = match ch {
            '\'' => '\u{0621}', // ء
            '|' => '\u{0622}',  // آ
            '>' => '\u{0623}',  // أ
            '&' => '\u{0624}',  // ؤ
            '<' => '\u{0625}',  // إ
            '}' => '\u{0626}',  // ئ
            'A' => '\u{0627}',  // ا
            'b' => '\u{0628}',  // ب
            'p' => '\u{0629}',  // ة
            't' => '\u{062A}',  // ت
            'v' => '\u{062B}',  // ث
            'j' => '\u{062C}',  // ج
            'H' => '\u{062D}',  // ح
            'x' => '\u{062E}',  // خ
            'd' => '\u{062F}',  // د
            '*' => '\u{0630}',  // ذ
            'r' => '\u{0631}',  // ر
            'z' => '\u{0632}',  // ز
            's' => '\u{0633}',  // س
            '$' => '\u{0634}',  // ش
            'S' => '\u{0635}',  // ص
            'D' => '\u{0636}',  // ض
            'T' => '\u{0637}',  // ط
            'Z' => '\u{0638}',  // ظ
            'E' => '\u{0639}',  // ع
            'g' => '\u{063A}',  // غ
            '_' => '\u{0640}',  // ـ
            'f' => '\u{0641}',  // ف
            'q' => '\u{0642}',  // ق
            'k' => '\u{0643}',  // ك
            'l' => '\u{0644}',  // ل
            'm' => '\u{0645}',  // م
            'n' => '\u{0646}',  // ن
            'h' => '\u{0647}',  // ه
            'w' => '\u{0648}',  // و
            'Y' => '\u{0649}',  // ى
            'y' => '\u{064A}',  // ي
            'F' => '\u{064B}',  // Fathatan
            'N' => '\u{064C}',  // Dammatan
            'K' => '\u{064D}',  // Kasratan
            'a' => '\u{064E}',  // Fatha
            'u' => '\u{064F}',  // Damma
            'i' => '\u{0650}',  // Kasra
            '~' => '\u{0651}',  // Shadda
            'o' => '\u{0652}',  // Sukun
            '`' => '\u{0670}',  // Superscript Alef
            '{' => '\u{0671}',  // Alef Wasla ٱ
            'P' => '\u{067E}',  // پ
            'J' => '\u{0686}',  // چ
            'V' => '\u{06A4}',  // ڤ
            'G' => '\u{06AF}',  // گ
            other => other,
        };
        out.push(mapped);
    }
    out
}

fn is_arabic_diacritic_or_tatweel(ch: char) -> bool {
    matches!(
        u32::from(ch),
        0x0610..=0x061A | 0x0640 | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06ED
    )
}

fn strip_arabic_diacritics_and_wasla(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if is_arabic_diacritic_or_tatweel(ch) {
            continue;
        }
        if ch == '\u{0671}' {
            out.push('\u{0627}');
        } else {
            out.push(ch);
        }
    }
    out
}

fn contains_arabic_unicode(text: &str) -> bool {
    text.chars().any(|c| {
        matches!(
            u32::from(c),
            0x0600..=0x06FF | 0x0750..=0x08FF | 0xFB50..=0xFEFF
        )
    })
}

fn decode_maybe_buckwalter_unvocalized(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    if contains_arabic_unicode(raw) {
        strip_arabic_diacritics_and_wasla(raw)
    } else {
        strip_arabic_diacritics_and_wasla(&decode_buckwalter_to_arabic(raw))
    }
}

fn clean_semitic_lemma(raw_lex: &str) -> String {
    // Strip trailing homograph digits (`_1`, `_2`) and stem-vowel annotations (`-a`, `-u`, `-َ`).
    let without_homograph = raw_lex.split('_').next().unwrap_or(raw_lex);
    let base = without_homograph
        .split('-')
        .next()
        .unwrap_or(without_homograph);
    decode_maybe_buckwalter_unvocalized(base)
}

fn compute_clitic_priority_score(
    is_direct_stem: bool,
    detached_clitic_count: usize,
    stem_byte_len: usize,
) -> i64 {
    let direct_bits = i64::from(is_direct_stem) << 48;
    let clamped_clitics = i64::try_from(detached_clitic_count.min(4095)).unwrap_or(4095);
    let clitic_bits = (4095_i64 - clamped_clitics) << 32;
    let stem_bits = i64::try_from(stem_byte_len.min(0x7FFF_FFFF)).unwrap_or(0x7FFF_FFFF);
    direct_bits + clitic_bits + stem_bits
}

fn compare_clitic_candidates(a: &CliticAnalysisCandidate, b: &CliticAnalysisCandidate) -> Ordering {
    b.priority_score
        .cmp(&a.priority_score)
        .then_with(|| a.lemma.cmp(&b.lemma))
        .then_with(|| a.cat_triple.cmp(&b.cat_triple))
}

/// Thread-safe three-slot (`cat_A` proclitic/prefix, `cat_B` stem, `cat_C` suffix/enclitic)
/// morphological compatibility engine backed by immutable [`SafeDoubleArrayTrie`] indexes,
/// sorted `(u16, u16)` compatibility matrices (`TableAB`, `TableBC`, `TableAC`), bounded
/// candidate evaluation, fixed-point `i64` priority ranking, and optional [`FstRuntime`].
#[derive(Debug, Clone)]
pub struct CliticCompatibilityEngine {
    lang_code: &'static str,
    proclitic_to_stem_classes: Arc<BTreeMap<Box<str>, BTreeSet<Box<str>>>>,
    stem_to_enclitic_classes: Arc<BTreeMap<Box<str>, BTreeSet<Box<str>>>>,
    cat_a_index: Arc<BTreeMap<Box<str>, u16>>,
    cat_b_index: Arc<BTreeMap<Box<str>, u16>>,
    cat_c_index: Arc<BTreeMap<Box<str>, u16>>,
    prefix_trie: SafeDoubleArrayTrie,
    prefix_ranges: Arc<[(u32, u32)]>,
    prefix_entries: Arc<[CliticPrefixEntry]>,
    null_prefixes: Arc<[CliticPrefixEntry]>,
    stem_trie: SafeDoubleArrayTrie,
    stem_ranges: Arc<[(u32, u32)]>,
    stem_entries: Arc<[CliticStemEntry]>,
    suffix_trie: SafeDoubleArrayTrie,
    suffix_ranges: Arc<[(u32, u32)]>,
    suffix_entries: Arc<[CliticSuffixEntry]>,
    null_suffixes: Arc<[CliticSuffixEntry]>,
    max_suffix_chars: usize,
    table_ab: Arc<[(u16, u16)]>,
    table_bc: Arc<[(u16, u16)]>,
    table_ac: Arc<[(u16, u16)]>,
    arabic_lookup_folding: bool,
    split_definite_article: bool,
    max_candidates: usize,
    fst: FstRuntime,
}

impl CliticCompatibilityEngine {
    /// Creates a [`CliticCompatibilityEngine`] for `lang_code` from symbolic class maps and an
    /// optional [`FstRuntime`].
    #[must_use]
    pub fn new(
        lang_code: &'static str,
        proclitic_to_stem_classes: BTreeMap<Box<str>, BTreeSet<Box<str>>>,
        stem_to_enclitic_classes: BTreeMap<Box<str>, BTreeSet<Box<str>>>,
        fst: FstRuntime,
    ) -> Self {
        let mut cat_a_set: BTreeSet<Box<str>> = BTreeSet::new();
        let mut cat_b_set: BTreeSet<Box<str>> = BTreeSet::new();
        let mut cat_c_set: BTreeSet<Box<str>> = BTreeSet::new();

        for (a, bs) in &proclitic_to_stem_classes {
            cat_a_set.insert(a.clone());
            for b in bs {
                cat_b_set.insert(b.clone());
            }
        }
        for (b, cs) in &stem_to_enclitic_classes {
            cat_b_set.insert(b.clone());
            for c in cs {
                cat_c_set.insert(c.clone());
            }
        }

        let cat_a_map: BTreeMap<Box<str>, u16> = cat_a_set
            .into_iter()
            .enumerate()
            .filter_map(|(i, k)| u16::try_from(i).ok().map(|id| (k, id)))
            .collect();
        let cat_b_map: BTreeMap<Box<str>, u16> = cat_b_set
            .into_iter()
            .enumerate()
            .filter_map(|(i, k)| u16::try_from(i).ok().map(|id| (k, id)))
            .collect();
        let cat_c_map: BTreeMap<Box<str>, u16> = cat_c_set
            .into_iter()
            .enumerate()
            .filter_map(|(i, k)| u16::try_from(i).ok().map(|id| (k, id)))
            .collect();

        let mut ab_pairs = Vec::new();
        for (a, bs) in &proclitic_to_stem_classes {
            if let Some(&aid) = cat_a_map.get(a) {
                for b in bs {
                    if let Some(&bid) = cat_b_map.get(b) {
                        ab_pairs.push((aid, bid));
                    }
                }
            }
        }
        ab_pairs.sort_unstable();
        ab_pairs.dedup();

        let mut bc_pairs = Vec::new();
        for (b, cs) in &stem_to_enclitic_classes {
            if let Some(&bid) = cat_b_map.get(b) {
                for c in cs {
                    if let Some(&cid) = cat_c_map.get(c) {
                        bc_pairs.push((bid, cid));
                    }
                }
            }
        }
        bc_pairs.sort_unstable();
        bc_pairs.dedup();

        Self {
            lang_code,
            proclitic_to_stem_classes: Arc::new(proclitic_to_stem_classes),
            stem_to_enclitic_classes: Arc::new(stem_to_enclitic_classes),
            cat_a_index: Arc::new(cat_a_map),
            cat_b_index: Arc::new(cat_b_map),
            cat_c_index: Arc::new(cat_c_map),
            prefix_trie: SafeDoubleArrayTrie::empty(),
            prefix_ranges: Arc::from([]),
            prefix_entries: Arc::from([]),
            null_prefixes: Arc::from([]),
            stem_trie: SafeDoubleArrayTrie::empty(),
            stem_ranges: Arc::from([]),
            stem_entries: Arc::from([]),
            suffix_trie: SafeDoubleArrayTrie::empty(),
            suffix_ranges: Arc::from([]),
            suffix_entries: Arc::from([]),
            null_suffixes: Arc::from([]),
            max_suffix_chars: 0,
            table_ab: Arc::from(ab_pairs),
            table_bc: Arc::from(bc_pairs),
            table_ac: Arc::from([]),
            arabic_lookup_folding: lang_code == "ar",
            split_definite_article: false,
            max_candidates: DEFAULT_MAX_CLITIC_CANDIDATES,
            fst,
        }
    }

    /// Builds a three-slot [`CliticCompatibilityEngine`] from a validated [`CliticEngineSpec`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any stem entry has an empty surface or lemma, if
    /// any prefix/suffix sub-piece has `char_len == 0` or disagrees with its surface character
    /// count, or if trie construction fails.
    pub fn from_spec(mut spec: CliticEngineSpec) -> Result<Self> {
        let folding = spec.arabic_lookup_folding;

        // Build prefix trie and null-prefix slice.
        let mut null_prefixes = Vec::new();
        let mut grouped_prefixes: BTreeMap<Box<str>, Vec<CliticPrefixEntry>> = BTreeMap::new();
        for mut entry in spec.prefixes {
            let key: Box<str> = fold_arabic_lookup_cow(&entry.surface, folding)
                .into_owned()
                .into_boxed_str();
            let key_chars = key.chars().count();
            if key.is_empty() {
                if !entry.pieces.is_empty() {
                    return Err(SpacyError::InvalidInput(String::from(
                        "null CliticPrefixEntry ('') must not carry non-empty sub-pieces",
                    )));
                }
                null_prefixes.push(entry);
                continue;
            }
            if entry.pieces.is_empty() {
                let clen = u16::try_from(key_chars).map_err(|_| {
                    SpacyError::InvalidInput(String::from(
                        "prefix character length exceeds u16::MAX",
                    ))
                })?;
                entry.pieces = Box::from([CliticSubPiece::new(clen, MorphemeRole::Proclitic)
                    .with_lemma(entry.surface.as_ref())]);
            } else {
                validate_sub_pieces(&key, &entry.pieces, "CliticPrefixEntry")?;
            }
            grouped_prefixes.entry(key).or_default().push(entry);
        }
        let (prefix_trie, prefix_ranges, prefix_entries) = compile_indexed_trie(grouped_prefixes)?;

        // Build stem trie (empty stems are rejected).
        let mut grouped_stems: BTreeMap<Box<str>, Vec<CliticStemEntry>> = BTreeMap::new();
        for entry in spec.stems {
            if entry.surface.is_empty() || entry.lemma.is_empty() {
                return Err(SpacyError::InvalidInput(String::from(
                    "CliticStemEntry surface and lemma must be non-empty",
                )));
            }
            let key: Box<str> = fold_arabic_lookup_cow(&entry.surface, folding)
                .into_owned()
                .into_boxed_str();
            grouped_stems.entry(key).or_default().push(entry);
        }
        let (stem_trie, stem_ranges, stem_entries) = compile_indexed_trie(grouped_stems)?;

        // Build suffix trie and null-suffix slice.
        let mut null_suffixes = Vec::new();
        let mut max_suffix_chars = 0usize;
        let mut grouped_suffixes: BTreeMap<Box<str>, Vec<CliticSuffixEntry>> = BTreeMap::new();
        for mut entry in spec.suffixes {
            let key: Box<str> = fold_arabic_lookup_cow(&entry.surface, folding)
                .into_owned()
                .into_boxed_str();
            let key_chars = key.chars().count();
            if key.is_empty() {
                if !entry.pieces.is_empty() {
                    return Err(SpacyError::InvalidInput(String::from(
                        "null CliticSuffixEntry ('') must not carry non-empty sub-pieces",
                    )));
                }
                null_suffixes.push(entry);
                continue;
            }
            if entry.pieces.is_empty() {
                let clen = u16::try_from(key_chars).map_err(|_| {
                    SpacyError::InvalidInput(String::from(
                        "suffix character length exceeds u16::MAX",
                    ))
                })?;
                entry.pieces = Box::from([CliticSubPiece::new(clen, MorphemeRole::Enclitic)
                    .with_lemma(entry.surface.as_ref())]);
            } else {
                validate_sub_pieces(&key, &entry.pieces, "CliticSuffixEntry")?;
            }
            if key_chars > max_suffix_chars {
                max_suffix_chars = key_chars;
            }
            grouped_suffixes.entry(key).or_default().push(entry);
        }
        let (suffix_trie, suffix_ranges, suffix_entries) = compile_indexed_trie(grouped_suffixes)?;

        spec.table_ab.sort_unstable();
        spec.table_ab.dedup();
        spec.table_bc.sort_unstable();
        spec.table_bc.dedup();
        spec.table_ac.sort_unstable();
        spec.table_ac.dedup();

        let cat_a_index = build_symbol_index(&spec.cat_a_names)?;
        let cat_b_index = build_symbol_index(&spec.cat_b_names)?;
        let cat_c_index = build_symbol_index(&spec.cat_c_names)?;

        // Populate symbolic compatibility maps when symbolic category names are supplied.
        let mut proc_to_stem: BTreeMap<Box<str>, BTreeSet<Box<str>>> = BTreeMap::new();
        if !spec.cat_a_names.is_empty() && !spec.cat_b_names.is_empty() {
            for &(a, b) in &spec.table_ab {
                if let (Some(an), Some(bn)) = (
                    spec.cat_a_names.get(usize::from(a)),
                    spec.cat_b_names.get(usize::from(b)),
                ) {
                    proc_to_stem
                        .entry(an.clone())
                        .or_default()
                        .insert(bn.clone());
                }
            }
        }
        let mut stem_to_enc: BTreeMap<Box<str>, BTreeSet<Box<str>>> = BTreeMap::new();
        if !spec.cat_b_names.is_empty() && !spec.cat_c_names.is_empty() {
            for &(b, c) in &spec.table_bc {
                if let (Some(bn), Some(cn)) = (
                    spec.cat_b_names.get(usize::from(b)),
                    spec.cat_c_names.get(usize::from(c)),
                ) {
                    stem_to_enc
                        .entry(bn.clone())
                        .or_default()
                        .insert(cn.clone());
                }
            }
        }

        Ok(Self {
            lang_code: spec.lang_code,
            proclitic_to_stem_classes: Arc::new(proc_to_stem),
            stem_to_enclitic_classes: Arc::new(stem_to_enc),
            cat_a_index: Arc::new(cat_a_index),
            cat_b_index: Arc::new(cat_b_index),
            cat_c_index: Arc::new(cat_c_index),
            prefix_trie,
            prefix_ranges,
            prefix_entries,
            null_prefixes: Arc::from(null_prefixes),
            stem_trie,
            stem_ranges,
            stem_entries,
            suffix_trie,
            suffix_ranges,
            suffix_entries,
            null_suffixes: Arc::from(null_suffixes),
            max_suffix_chars,
            table_ab: Arc::from(spec.table_ab),
            table_bc: Arc::from(spec.table_bc),
            table_ac: Arc::from(spec.table_ac),
            arabic_lookup_folding: folding,
            split_definite_article: spec.split_definite_article,
            max_candidates: spec.max_candidates,
            fst: spec.fst,
        })
    }

    /// Loads a [`CliticCompatibilityEngine`] from standard BAMA 6-file streams
    /// (`dictPrefixes`, `dictStems`, `dictSuffixes`, `tableAB`, `tableBC`, `tableAC`),
    /// enforcing [`SegmenterLimits`] byte and cumulative entry bounds and decoding Buckwalter
    /// ASCII transliteration into Arabic Unicode.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] on stream read errors or [`SpacyError::InvalidInput`] if UTF-8
    /// validation fails, a row violates BAMA syntax, or [`SegmenterLimits`] caps are exceeded.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bama_readers<R1, R2, R3, R4, R5, R6>(
        lang_code: &'static str,
        dict_prefixes: R1,
        dict_stems: R2,
        dict_suffixes: R3,
        table_ab: R4,
        table_bc: R5,
        table_ac: R6,
        limits: SegmenterLimits,
    ) -> Result<Self>
    where
        R1: Read,
        R2: Read,
        R3: Read,
        R4: Read,
        R5: Read,
        R6: Read,
    {
        let loader = BoundedResourceLoader::new(limits);
        let pref_bytes = loader.read_bytes_from_reader(dict_prefixes)?;
        let stem_bytes = loader.read_bytes_from_reader(dict_stems)?;
        let suff_bytes = loader.read_bytes_from_reader(dict_suffixes)?;
        let ab_bytes = loader.read_bytes_from_reader(table_ab)?;
        let bc_bytes = loader.read_bytes_from_reader(table_bc)?;
        let ac_bytes = loader.read_bytes_from_reader(table_ac)?;

        let pref_text = decode_utf8_resource(&pref_bytes, "dictPrefixes")?;
        let stem_text = decode_utf8_resource(&stem_bytes, "dictStems")?;
        let suff_text = decode_utf8_resource(&suff_bytes, "dictSuffixes")?;
        let ab_text = decode_utf8_resource(&ab_bytes, "tableAB")?;
        let bc_text = decode_utf8_resource(&bc_bytes, "tableBC")?;
        let ac_text = decode_utf8_resource(&ac_bytes, "tableAC")?;

        parse_bama_six_texts(
            lang_code, pref_text, stem_text, suff_text, ab_text, bc_text, ac_text, &limits,
        )
    }

    /// Loads a [`CliticCompatibilityEngine`] from six explicit BAMA file paths under `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] if opening or reading any file fails, or
    /// [`SpacyError::InvalidInput`] on format or limit violations.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bama_files(
        lang_code: &'static str,
        dict_prefixes: impl AsRef<Path>,
        dict_stems: impl AsRef<Path>,
        dict_suffixes: impl AsRef<Path>,
        table_ab: impl AsRef<Path>,
        table_bc: impl AsRef<Path>,
        table_ac: impl AsRef<Path>,
        limits: SegmenterLimits,
    ) -> Result<Self> {
        let loader = BoundedResourceLoader::new(limits);
        let pref_bytes = loader.read_file_bytes(dict_prefixes)?;
        let stem_bytes = loader.read_file_bytes(dict_stems)?;
        let suff_bytes = loader.read_file_bytes(dict_suffixes)?;
        let ab_bytes = loader.read_file_bytes(table_ab)?;
        let bc_bytes = loader.read_file_bytes(table_bc)?;
        let ac_bytes = loader.read_file_bytes(table_ac)?;

        let pref_text = decode_utf8_resource(&pref_bytes, "dictPrefixes")?;
        let stem_text = decode_utf8_resource(&stem_bytes, "dictStems")?;
        let suff_text = decode_utf8_resource(&suff_bytes, "dictSuffixes")?;
        let ab_text = decode_utf8_resource(&ab_bytes, "tableAB")?;
        let bc_text = decode_utf8_resource(&bc_bytes, "tableBC")?;
        let ac_text = decode_utf8_resource(&ac_bytes, "tableAC")?;

        parse_bama_six_texts(
            lang_code, pref_text, stem_text, suff_text, ab_text, bc_text, ac_text, &limits,
        )
    }

    /// Loads a [`CliticCompatibilityEngine`] from a directory containing the standard six BAMA
    /// filenames (`dictPrefixes`, `dictStems`, `dictSuffixes`, `tableAB`, `tableBC`, `tableAC`).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] if any required file cannot be opened or read, or
    /// [`SpacyError::InvalidInput`] on format or [`SegmenterLimits`] violations.
    pub fn from_bama_dir(
        lang_code: &'static str,
        dir: impl AsRef<Path>,
        limits: SegmenterLimits,
    ) -> Result<Self> {
        let base = dir.as_ref();
        Self::from_bama_files(
            lang_code,
            base.join("dictPrefixes"),
            base.join("dictStems"),
            base.join("dictSuffixes"),
            base.join("tableAB"),
            base.join("tableBC"),
            base.join("tableAC"),
            limits,
        )
    }

    /// Loads a [`CliticCompatibilityEngine`] from a single ALMORGEANA / Camel Morph `.db` stream
    /// (`###PREFIXES###`, `###STEMS###`, `###SUFFIXES###`, `###TABLE AB###`, `###TABLE BC###`,
    /// `###TABLE AC###`) bounded by [`SegmenterLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] on stream read failures or [`SpacyError::InvalidInput`] on
    /// malformed `.db` rows, missing sections, or [`SegmenterLimits`] violations.
    pub fn from_almorgeana_db_reader<R: Read>(
        lang_code: &'static str,
        reader: R,
        limits: SegmenterLimits,
    ) -> Result<Self> {
        let loader = BoundedResourceLoader::new(limits);
        let bytes = loader.read_bytes_from_reader(reader)?;
        let text = decode_utf8_resource(&bytes, "ALMORGEANA .db")?;
        parse_almorgeana_db_text(lang_code, text, &limits)
    }

    /// Loads a [`CliticCompatibilityEngine`] from a local ALMORGEANA / Camel Morph `.db` file
    /// bounded by [`SegmenterLimits`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] if opening or reading `path` fails, or
    /// [`SpacyError::InvalidInput`] on malformed `.db` content or [`SegmenterLimits`] violations.
    pub fn from_almorgeana_db_file(
        lang_code: &'static str,
        path: impl AsRef<Path>,
        limits: SegmenterLimits,
    ) -> Result<Self> {
        let loader = BoundedResourceLoader::new(limits);
        let bytes = loader.read_file_bytes(path)?;
        let text = decode_utf8_resource(&bytes, "ALMORGEANA .db")?;
        parse_almorgeana_db_text(lang_code, text, &limits)
    }

    /// Overrides the maximum compatible candidates evaluated per word (default `64`).
    #[must_use]
    pub const fn with_max_candidates(mut self, max_candidates: usize) -> Self {
        self.max_candidates = max_candidates;
        self
    }

    /// Configures whether definite-article pieces detach in `CliticSplit`.
    #[must_use]
    pub const fn with_split_definite_article(mut self, split_definite_article: bool) -> Self {
        self.split_definite_article = split_definite_article;
        self
    }

    /// Configures `1 -> 1` Arabic Alef/Yeh/Teh-Marbuta lookup folding at query time.
    #[must_use]
    pub const fn with_arabic_lookup_folding(mut self, arabic_lookup_folding: bool) -> Self {
        self.arabic_lookup_folding = arabic_lookup_folding;
        self
    }

    /// Attaches an [`FstRuntime`] instance to this compatibility engine.
    #[must_use]
    pub fn with_fst(mut self, fst: FstRuntime) -> Self {
        self.fst = fst;
        self
    }

    /// Returns the canonical ISO language code of this compatibility engine.
    #[must_use]
    pub const fn lang_code(&self) -> &'static str {
        self.lang_code
    }

    /// Returns the configured per-word compatible candidate evaluation limit.
    #[must_use]
    pub const fn max_candidates(&self) -> usize {
        self.max_candidates
    }

    /// Returns `true` when definite-article sub-pieces detach in `CliticSplit`.
    #[must_use]
    pub const fn split_definite_article(&self) -> bool {
        self.split_definite_article
    }

    /// Returns `true` when `1 -> 1` Arabic Alef/Yeh/Teh-Marbuta lookup folding is active.
    #[must_use]
    pub const fn arabic_lookup_folding(&self) -> bool {
        self.arabic_lookup_folding
    }

    /// Borrows the prefix (`cat_A`) [`SafeDoubleArrayTrie`].
    #[must_use]
    pub const fn prefix_trie(&self) -> &SafeDoubleArrayTrie {
        &self.prefix_trie
    }

    /// Borrows the stem (`cat_B`) [`SafeDoubleArrayTrie`].
    #[must_use]
    pub const fn stem_trie(&self) -> &SafeDoubleArrayTrie {
        &self.stem_trie
    }

    /// Borrows the suffix (`cat_C`) [`SafeDoubleArrayTrie`].
    #[must_use]
    pub const fn suffix_trie(&self) -> &SafeDoubleArrayTrie {
        &self.suffix_trie
    }

    /// Returns the sorted `(cat_A, cat_B)` compatibility pair slice (`TableAB`).
    #[must_use]
    pub fn table_ab(&self) -> &[(u16, u16)] {
        &self.table_ab
    }

    /// Returns the sorted `(cat_B, cat_C)` compatibility pair slice (`TableBC`).
    #[must_use]
    pub fn table_bc(&self) -> &[(u16, u16)] {
        &self.table_bc
    }

    /// Returns the sorted `(cat_A, cat_C)` compatibility pair slice (`TableAC`).
    #[must_use]
    pub fn table_ac(&self) -> &[(u16, u16)] {
        &self.table_ac
    }

    /// Checks whether numeric `(cat_a, cat_b)` belongs to `TableAB`.
    #[must_use]
    pub fn is_ab_compatible(&self, cat_a: u16, cat_b: u16) -> bool {
        self.table_ab.binary_search(&(cat_a, cat_b)).is_ok()
    }

    /// Checks whether numeric `(cat_b, cat_c)` belongs to `TableBC`.
    #[must_use]
    pub fn is_bc_compatible(&self, cat_b: u16, cat_c: u16) -> bool {
        self.table_bc.binary_search(&(cat_b, cat_c)).is_ok()
    }

    /// Checks whether numeric `(cat_a, cat_c)` belongs to `TableAC`.
    #[must_use]
    pub fn is_ac_compatible(&self, cat_a: u16, cat_c: u16) -> bool {
        self.table_ac.binary_search(&(cat_a, cat_c)).is_ok()
    }

    /// Checks simultaneous three-way compatibility:
    /// `(cat_a, cat_b) in TableAB && (cat_b, cat_c) in TableBC && (cat_a, cat_c) in TableAC`.
    #[must_use]
    pub fn is_compatible_triple_ids(&self, cat_a: u16, cat_b: u16, cat_c: u16) -> bool {
        self.is_ab_compatible(cat_a, cat_b)
            && self.is_bc_compatible(cat_b, cat_c)
            && self.is_ac_compatible(cat_a, cat_c)
    }

    /// Checks whether symbolic `proclitic_class` may attach to `stem_class`.
    #[must_use]
    pub fn is_proclitic_compatible(&self, proclitic_class: &str, stem_class: &str) -> bool {
        if self
            .proclitic_to_stem_classes
            .get(proclitic_class)
            .is_some_and(|allowed| allowed.contains(stem_class))
        {
            return true;
        }
        if let (Some(&aid), Some(&bid)) = (
            self.cat_a_index.get(proclitic_class),
            self.cat_b_index.get(stem_class),
        ) {
            return self.is_ab_compatible(aid, bid);
        }
        false
    }

    /// Checks whether symbolic `stem_class` may take `enclitic_class`.
    #[must_use]
    pub fn is_enclitic_compatible(&self, stem_class: &str, enclitic_class: &str) -> bool {
        if self
            .stem_to_enclitic_classes
            .get(stem_class)
            .is_some_and(|allowed| allowed.contains(enclitic_class))
        {
            return true;
        }
        if let (Some(&bid), Some(&cid)) = (
            self.cat_b_index.get(stem_class),
            self.cat_c_index.get(enclitic_class),
        ) {
            return self.is_bc_compatible(bid, cid);
        }
        false
    }

    /// Checks whether symbolic `proclitic_class` and `enclitic_class` co-occur in `TableAC`.
    #[must_use]
    pub fn is_proclitic_enclitic_compatible(
        &self,
        proclitic_class: &str,
        enclitic_class: &str,
    ) -> bool {
        if let (Some(&aid), Some(&cid)) = (
            self.cat_a_index.get(proclitic_class),
            self.cat_c_index.get(enclitic_class),
        ) {
            return self.is_ac_compatible(aid, cid);
        }
        false
    }

    /// Borrows the underlying pure-Rust [`FstRuntime`].
    #[must_use]
    pub const fn fst(&self) -> &FstRuntime {
        &self.fst
    }

    /// Enumerates up to [`Self::max_candidates`] three-way compatible `(prefix, stem, suffix)`
    /// analyses for `normalized_word`, returning them sorted by deterministic fixed-point `i64`
    /// priority (direct unsplit stem match -> fewest detached clitics -> longest stem byte length
    /// -> lexicographic `lemma`).
    #[must_use]
    pub fn analyze_candidates(&self, normalized_word: &str) -> Vec<CliticAnalysisCandidate> {
        if normalized_word.is_empty() || self.max_candidates == 0 {
            return Vec::new();
        }
        if self.stem_trie.is_empty() {
            return Vec::new();
        }

        let mut norm_char_bytes: Vec<usize> =
            normalized_word.char_indices().map(|(off, _)| off).collect();
        let num_chars = norm_char_bytes.len();
        norm_char_bytes.push(normalized_word.len());

        let query = fold_arabic_lookup_cow(normalized_word, self.arabic_lookup_folding);
        let query_str = query.as_ref();
        let mut query_char_bytes: Vec<usize> =
            query_str.char_indices().map(|(off, _)| off).collect();
        query_char_bytes.push(query_str.len());
        if query_char_bytes.len() != norm_char_bytes.len() {
            return Vec::new();
        }

        // Collect valid prefix matches in ascending character-length order (null prefix 0 first).
        let mut matched_prefixes: Vec<(usize, &[CliticPrefixEntry])> = Vec::new();
        if !self.null_prefixes.is_empty() {
            matched_prefixes.push((0, &self.null_prefixes));
        }
        for m in self.prefix_trie.prefix_matches(query_str) {
            if m.end_byte < query_str.len()
                && let Ok(p_chars) = query_char_bytes.binary_search(&m.end_byte)
                && let Some(entries) =
                    slice_from_ranges(&self.prefix_entries, &self.prefix_ranges, m.value)
            {
                matched_prefixes.push((p_chars, entries));
            }
        }
        if matched_prefixes.is_empty() {
            return Vec::new();
        }

        // Collect valid suffix matches in ascending suffix length (`s_start == num_chars` first).
        let mut matched_suffixes: Vec<(usize, &[CliticSuffixEntry])> = Vec::new();
        if !self.null_suffixes.is_empty() {
            matched_suffixes.push((num_chars, &self.null_suffixes));
        }
        if self.max_suffix_chars > 0 && !self.suffix_trie.is_empty() {
            let earliest = num_chars.saturating_sub(self.max_suffix_chars).max(1);
            for s_start_chars in (earliest..num_chars).rev() {
                let s_byte = query_char_bytes[s_start_chars];
                if let Some(val) = self.suffix_trie.exact_match(&query_str[s_byte..])
                    && let Some(entries) =
                        slice_from_ranges(&self.suffix_entries, &self.suffix_ranges, val)
                {
                    matched_suffixes.push((s_start_chars, entries));
                }
            }
        }
        if matched_suffixes.is_empty() {
            return Vec::new();
        }

        let mut candidates: Vec<CliticAnalysisCandidate> = Vec::new();

        'outer: for &(p_chars, pref_slice) in &matched_prefixes {
            let p_qbyte = query_char_bytes[p_chars];
            for &(s_start_chars, suff_slice) in &matched_suffixes {
                if p_chars >= s_start_chars {
                    continue;
                }
                let s_qbyte = query_char_bytes[s_start_chars];
                let Some(stem_val) = self.stem_trie.exact_match(&query_str[p_qbyte..s_qbyte])
                else {
                    continue;
                };
                let Some(stem_slice) =
                    slice_from_ranges(&self.stem_entries, &self.stem_ranges, stem_val)
                else {
                    continue;
                };

                let is_direct_stem = p_chars == 0 && s_start_chars == num_chars;
                let stem_char_len = s_start_chars - p_chars;
                let suffix_char_len = num_chars - s_start_chars;
                let stem_byte_len = norm_char_bytes[s_start_chars] - norm_char_bytes[p_chars];

                for pref in pref_slice {
                    for stem in stem_slice {
                        if !self.is_ab_compatible(pref.cat_id, stem.cat_id) {
                            continue;
                        }
                        for suff in suff_slice {
                            if !self.is_bc_compatible(stem.cat_id, suff.cat_id)
                                || !self.is_ac_compatible(pref.cat_id, suff.cat_id)
                            {
                                continue;
                            }

                            let detached_clitic_count = pref
                                .pieces
                                .iter()
                                .filter(|piece| {
                                    let role = if piece.is_definite_article
                                        && self.split_definite_article
                                    {
                                        MorphemeRole::Proclitic
                                    } else {
                                        piece.role
                                    };
                                    role == MorphemeRole::Proclitic
                                })
                                .count()
                                + suff
                                    .pieces
                                    .iter()
                                    .filter(|piece| piece.role == MorphemeRole::Enclitic)
                                    .count();

                            let priority_score = compute_clitic_priority_score(
                                is_direct_stem,
                                detached_clitic_count,
                                stem_byte_len,
                            );

                            candidates.push(CliticAnalysisCandidate {
                                priority_score,
                                is_direct_stem,
                                detached_clitic_count,
                                stem_byte_len,
                                prefix_char_len: p_chars,
                                stem_char_len,
                                suffix_char_len,
                                cat_triple: (pref.cat_id, stem.cat_id, suff.cat_id),
                                lemma: stem.lemma.clone(),
                                upos: stem.upos,
                                prefix_pieces: pref.pieces.clone(),
                                suffix_pieces: suff.pieces.clone(),
                                rule_tag: stem.rule_tag,
                            });

                            if candidates.len() >= self.max_candidates {
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }

        candidates.sort_by(compare_clitic_candidates);
        candidates
    }

    /// Analyzes the normalized word at `norm_span` inside `view` and reverse-projects its
    /// highest-ranked compatible decomposition into an [`AnalyzedWord`] over `view.original()`.
    ///
    /// Returns `Ok(None)` when no three-way compatible `(prefix, stem, suffix)` candidate matches.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `norm_span` is empty, misaligned with UTF-8
    /// boundaries, or fails [`NormalizedView::project_to_original`].
    pub fn analyze_word_in_view(
        &self,
        view: &NormalizedView<'_>,
        norm_span: Range<usize>,
    ) -> Result<Option<AnalyzedWord>> {
        let norm_text = view.as_str();
        validate_non_empty_utf8_range(norm_text, &norm_span, "clitic norm_span")?;
        let norm_word = &norm_text[norm_span.clone()];

        let Some(best) = self.analyze_candidates(norm_word).into_iter().next() else {
            return Ok(None);
        };

        let orig_word_span = view.project_to_original(norm_span.clone())?;
        let mut word =
            AnalyzedWord::new(orig_word_span, best.rule_tag).with_lemma(best.lemma.clone());
        if let Some(upos) = best.upos {
            word = word.with_upos(upos);
        }
        if view.is_modified() {
            word = word.with_norm_form(norm_word);
        }

        let has_def = best.prefix_pieces.iter().any(|p| p.is_definite_article);
        if has_def && !self.split_definite_article {
            word = word.with_feat("Definite", "Def");
        }

        let mut word_char_offsets: Vec<usize> = norm_word
            .char_indices()
            .map(|(off, _)| norm_span.start + off)
            .collect();
        word_char_offsets.push(norm_span.end);

        let mut morphs: Vec<AnalyzedMorpheme> =
            Vec::with_capacity(best.prefix_pieces.len() + 1 + best.suffix_pieces.len());
        let mut char_cursor = 0usize;

        for piece in best.prefix_pieces.iter() {
            let next_cursor = char_cursor + usize::from(piece.char_len);
            let piece_norm_range = word_char_offsets[char_cursor]..word_char_offsets[next_cursor];
            let piece_orig_range = view.project_to_original(piece_norm_range.clone())?;
            char_cursor = next_cursor;

            let role = if piece.is_definite_article && self.split_definite_article {
                MorphemeRole::Proclitic
            } else {
                piece.role
            };
            let mut m = AnalyzedMorpheme::new(role, piece_orig_range, best.rule_tag);
            if let Some(ref lem) = piece.lemma {
                m = m.with_lemma(lem.clone());
            }
            if let Some(ref nf) = piece.norm_form {
                m = m.with_norm_form(nf.clone());
            } else if view.is_modified() {
                m = m.with_norm_form(&norm_text[piece_norm_range]);
            }
            if piece.is_definite_article {
                m = m.with_feat("Definite", "Def");
            }
            morphs.push(m);
        }

        let stem_end_cursor = char_cursor + best.stem_char_len;
        let stem_norm_range = word_char_offsets[char_cursor]..word_char_offsets[stem_end_cursor];
        let stem_orig_range = view.project_to_original(stem_norm_range.clone())?;
        char_cursor = stem_end_cursor;

        let mut stem_morph =
            AnalyzedMorpheme::new(MorphemeRole::Stem, stem_orig_range, best.rule_tag)
                .with_lemma(best.lemma.clone());
        if let Some(upos) = best.upos {
            stem_morph = stem_morph.with_upos(upos);
        }
        if view.is_modified() {
            stem_morph = stem_morph.with_norm_form(&norm_text[stem_norm_range]);
        }
        morphs.push(stem_morph);

        for piece in best.suffix_pieces.iter() {
            let next_cursor = char_cursor + usize::from(piece.char_len);
            let piece_norm_range = word_char_offsets[char_cursor]..word_char_offsets[next_cursor];
            let piece_orig_range = view.project_to_original(piece_norm_range.clone())?;
            char_cursor = next_cursor;

            let mut m = AnalyzedMorpheme::new(piece.role, piece_orig_range, best.rule_tag);
            if let Some(ref lem) = piece.lemma {
                m = m.with_lemma(lem.clone());
            }
            if let Some(ref nf) = piece.norm_form {
                m = m.with_norm_form(nf.clone());
            } else if view.is_modified() {
                m = m.with_norm_form(&norm_text[piece_norm_range]);
            }
            morphs.push(m);
        }

        // Guard against single-codepoint presentation-form ligatures (`ﻻ -> لا`) where a morpheme
        // boundary falls inside an indivisible original character.
        let strictly_partitioned = {
            let mut prev_end = word.orig_span.start;
            let mut ok = true;
            for m in &morphs {
                if m.orig_span.start != prev_end || m.orig_span.is_empty() {
                    ok = false;
                    break;
                }
                prev_end = m.orig_span.end;
            }
            ok && prev_end == word.orig_span.end
        };

        if strictly_partitioned {
            word = word.with_morphemes(morphs);
        }
        Ok(Some(word))
    }

    /// Convenience wrapper analyzing `text[word_span]` over an identity [`NormalizedView`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `word_span` is empty or misaligned with UTF-8 boundaries.
    pub fn analyze_word(
        &self,
        text: &str,
        word_span: Range<usize>,
    ) -> Result<Option<AnalyzedWord>> {
        let view = NormalizedView::identity(text);
        self.analyze_word_in_view(&view, word_span)
    }
}

fn validate_sub_pieces(key: &str, pieces: &[CliticSubPiece], label: &str) -> Result<()> {
    let expected_chars = key.chars().count();
    let mut sum_chars = 0usize;
    for (idx, p) in pieces.iter().enumerate() {
        if p.char_len == 0 {
            return Err(SpacyError::InvalidInput(format!(
                "{label} ('{key}') sub-piece[{idx}] must have char_len >= 1"
            )));
        }
        sum_chars += usize::from(p.char_len);
    }
    if sum_chars != expected_chars {
        return Err(SpacyError::InvalidInput(format!(
            "{label} ('{key}') sub-pieces sum to {sum_chars} chars, expected {expected_chars}"
        )));
    }
    Ok(())
}

type CompiledIndexedTrie<T> = (SafeDoubleArrayTrie, Arc<[(u32, u32)]>, Arc<[T]>);

fn compile_indexed_trie<T>(grouped: BTreeMap<Box<str>, Vec<T>>) -> Result<CompiledIndexedTrie<T>> {
    if grouped.is_empty() {
        return Ok((SafeDoubleArrayTrie::empty(), Arc::from([]), Arc::from([])));
    }
    let mut flat_entries: Vec<T> = Vec::new();
    let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(grouped.len());
    let mut keys: Vec<Box<str>> = Vec::with_capacity(grouped.len());

    for (key, bucket) in grouped {
        let start = u32::try_from(flat_entries.len()).map_err(|_| {
            SpacyError::InvalidInput(String::from("clitic lexicon entry offset exceeds u32::MAX"))
        })?;
        flat_entries.extend(bucket);
        let end = u32::try_from(flat_entries.len()).map_err(|_| {
            SpacyError::InvalidInput(String::from("clitic lexicon entry end exceeds u32::MAX"))
        })?;
        ranges.push((start, end));
        keys.push(key);
    }

    let mut trie_pairs: Vec<(&str, u32)> = Vec::with_capacity(keys.len());
    for (idx, key) in keys.iter().enumerate() {
        let range_id = u32::try_from(idx).map_err(|_| {
            SpacyError::InvalidInput(String::from("clitic trie key index exceeds u32::MAX"))
        })?;
        trie_pairs.push((key.as_ref(), range_id));
    }

    let trie = SafeDoubleArrayTrie::from_sorted_entries(&trie_pairs)?;
    Ok((trie, Arc::from(ranges), Arc::from(flat_entries)))
}

fn slice_from_ranges<'a, T>(
    entries: &'a [T],
    ranges: &[(u32, u32)],
    range_idx: u32,
) -> Option<&'a [T]> {
    let &(start, end) = ranges.get(usize::try_from(range_idx).ok()?)?;
    entries.get(usize::try_from(start).ok()?..usize::try_from(end).ok()?)
}

fn build_symbol_index(names: &[Box<str>]) -> Result<BTreeMap<Box<str>, u16>> {
    let mut out = BTreeMap::new();
    for (idx, name) in names.iter().enumerate() {
        let id = u16::try_from(idx).map_err(|_| {
            SpacyError::InvalidInput(String::from("clitic category table exceeds u16::MAX"))
        })?;
        out.insert(name.clone(), id);
    }
    Ok(out)
}

fn decode_utf8_resource<'a>(bytes: &'a [u8], label: &str) -> Result<&'a str> {
    std::str::from_utf8(bytes)
        .map_err(|e| SpacyError::InvalidInput(format!("{label} is not valid UTF-8: {e}")))
}

#[derive(Default)]
struct CategoryInterner {
    map: BTreeMap<Box<str>, u16>,
    names: Vec<Box<str>>,
}

impl CategoryInterner {
    fn intern(&mut self, name: &str) -> Result<u16> {
        if let Some(&id) = self.map.get(name) {
            return Ok(id);
        }
        let id = u16::try_from(self.names.len()).map_err(|_| {
            SpacyError::InvalidInput(format!(
                "clitic category count exceeds u16::MAX while interning '{name}'"
            ))
        })?;
        let boxed: Box<str> = name.into();
        self.names.push(boxed.clone());
        self.map.insert(boxed, id);
        Ok(id)
    }

    fn lookup(&self, name: &str) -> Option<u16> {
        self.map.get(name).copied()
    }
}

fn extract_bama_pos_payload(col3: &str) -> Option<&str> {
    if let Some(start) = col3.find("<pos>") {
        let rest = &col3[(start + 5)..];
        let end = rest.find("</pos>").unwrap_or(rest.len());
        let trimmed = rest[..end].trim().trim_matches('+');
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    for tok in col3.split_whitespace() {
        let trimmed = tok.trim_matches('+');
        if trimmed.contains('/') && !trimmed.starts_with("gloss:") {
            return Some(trimmed);
        }
    }
    None
}

fn map_coarse_pos_tag(raw_tag: &str) -> Option<Pos> {
    let upper = raw_tag.to_ascii_uppercase();
    if upper == "NOUN_PROP" || upper.contains("NOUN_PROP") {
        Some(Pos::Propn)
    } else if upper == "NOUN_NUM" || upper == "ADJ_NUM" || upper == "DIGIT" {
        Some(Pos::Num)
    } else if upper.starts_with("NOUN") {
        Some(Pos::Noun)
    } else if upper == "VERB"
        || upper == "PV"
        || upper == "IV"
        || upper == "CV"
        || upper.starts_with("PV_")
        || upper.starts_with("IV_")
    {
        Some(Pos::Verb)
    } else if upper.starts_with("ADJ") {
        Some(Pos::Adj)
    } else if upper.starts_with("ADV") {
        Some(Pos::Adv)
    } else if upper == "PREP" {
        Some(Pos::Adp)
    } else if upper.starts_with("PRON") {
        Some(Pos::Pron)
    } else if upper == "SUB_CONJ" || upper == "CONJ_SUB" {
        Some(Pos::Sconj)
    } else if upper == "CONJ" {
        Some(Pos::Cconj)
    } else if upper.starts_with("INTERJ") {
        Some(Pos::Intj)
    } else if upper.starts_with("PART") || upper == "DET" {
        Some(Pos::Part)
    } else if upper == "PUNC" {
        Some(Pos::Punct)
    } else {
        None
    }
}

fn is_verbal_subject_prefix_tag(tag: &str) -> bool {
    let upper = tag.to_ascii_uppercase();
    (upper.starts_with("IV") || upper.starts_with("CV") || upper.starts_with("PV"))
        && !upper.contains("SUFF")
        && !upper.contains("PART")
}

fn is_enclitic_pronoun_tag(tag: &str) -> bool {
    let upper = tag.to_ascii_uppercase();
    upper.contains("POSS_PRON")
        || upper.contains("SUFF_DO")
        || upper.contains("XVSUFF_DO")
        || upper.contains("IVSUFF_DO")
        || upper.contains("PVSUFF_DO")
        || upper.contains("CVSUFF_DO")
        || upper.ends_with("_PRON")
        || upper.contains("PRON_")
}

fn decompose_prefix_from_bw(
    surface: &str,
    bw_payload: Option<&str>,
    force_al_det: bool,
) -> Vec<CliticSubPiece> {
    if surface.is_empty() {
        return Vec::new();
    }
    let surf_chars: Vec<char> = surface.chars().collect();
    let total_chars = surf_chars.len();

    if let Some(bw) = bw_payload
        && !bw.is_empty()
    {
        let mut parsed_parts: Vec<(String, &str)> = Vec::new();
        for seg in bw.split('+') {
            if seg.is_empty() {
                continue;
            }
            if let Some((form_raw, tag_raw)) = seg.split_once('/') {
                if form_raw == "(null)" || tag_raw == "STEM" {
                    continue;
                }
                let unvoc = decode_maybe_buckwalter_unvocalized(form_raw);
                if !unvoc.is_empty() {
                    parsed_parts.push((unvoc, tag_raw));
                }
            }
        }

        if !parsed_parts.is_empty() {
            // Handle Arabic `ل + ال -> لل` (`li/PREP + Al/DET` where `Al` elides to 1-char `ل`).
            let mut lengths: Vec<usize> = parsed_parts
                .iter()
                .map(|(s, _)| s.chars().count())
                .collect();
            let sum_len: usize = lengths.iter().sum();
            if sum_len == total_chars + 1 {
                for idx in 0..parsed_parts.len() {
                    if parsed_parts[idx].1.eq_ignore_ascii_case("DET") && lengths[idx] == 2 {
                        lengths[idx] = 1;
                        break;
                    }
                }
            }

            if lengths.iter().sum::<usize>() == total_chars {
                let mut pieces = Vec::with_capacity(parsed_parts.len());
                let mut cursor = 0usize;
                for ((_, tag), plen) in parsed_parts.into_iter().zip(lengths) {
                    if plen == 0 {
                        continue;
                    }
                    let slice_str: String = surf_chars[cursor..(cursor + plen)].iter().collect();
                    cursor += plen;
                    let clen = u16::try_from(plen).unwrap_or(u16::MAX);
                    let is_det = tag.eq_ignore_ascii_case("DET");
                    if is_det {
                        let mut p = CliticSubPiece::new(clen, MorphemeRole::Prefix)
                            .with_lemma("ال")
                            .with_definite_article(true);
                        if slice_str == "ل" {
                            p = p.with_norm_form("ال");
                        }
                        pieces.push(p);
                    } else if is_verbal_subject_prefix_tag(tag) {
                        pieces.push(CliticSubPiece::new(clen, MorphemeRole::Prefix));
                    } else {
                        pieces.push(
                            CliticSubPiece::new(clen, MorphemeRole::Proclitic)
                                .with_lemma(slice_str),
                        );
                    }
                }
                if !pieces.is_empty() {
                    return pieces;
                }
            }
        }
    }

    let clen = u16::try_from(total_chars).unwrap_or(u16::MAX);
    if force_al_det || surface == "ال" {
        if surface == "لل" {
            return vec![
                CliticSubPiece::new(1, MorphemeRole::Proclitic).with_lemma("ل"),
                CliticSubPiece::new(1, MorphemeRole::Prefix)
                    .with_lemma("ال")
                    .with_norm_form("ال")
                    .with_definite_article(true),
            ];
        }
        if total_chars > 2 && surface.ends_with("ال") {
            let lead_len = u16::try_from(total_chars - 2).unwrap_or(1);
            let lead_str: String = surf_chars[..(total_chars - 2)].iter().collect();
            return vec![
                CliticSubPiece::new(lead_len, MorphemeRole::Proclitic).with_lemma(lead_str),
                CliticSubPiece::new(2, MorphemeRole::Prefix)
                    .with_lemma("ال")
                    .with_definite_article(true),
            ];
        }
        return vec![
            CliticSubPiece::new(clen, MorphemeRole::Prefix)
                .with_lemma("ال")
                .with_definite_article(true),
        ];
    }

    vec![CliticSubPiece::new(clen, MorphemeRole::Proclitic).with_lemma(surface)]
}

fn decompose_suffix_from_bw(surface: &str, bw_payload: Option<&str>) -> Vec<CliticSubPiece> {
    if surface.is_empty() {
        return Vec::new();
    }
    let surf_chars: Vec<char> = surface.chars().collect();
    let total_chars = surf_chars.len();

    if let Some(bw) = bw_payload
        && !bw.is_empty()
    {
        let mut enclitic_char_lens: Vec<usize> = Vec::new();
        let mut saw_any_tag = false;
        for seg in bw.split('+') {
            if seg.is_empty() {
                continue;
            }
            if let Some((form_raw, tag_raw)) = seg.split_once('/') {
                saw_any_tag = true;
                if form_raw == "(null)" || tag_raw == "STEM" {
                    continue;
                }
                let unvoc = decode_maybe_buckwalter_unvocalized(form_raw);
                if !unvoc.is_empty() && is_enclitic_pronoun_tag(tag_raw) {
                    enclitic_char_lens.push(unvoc.chars().count());
                }
            }
        }

        let enc_total: usize = enclitic_char_lens.iter().sum();
        if saw_any_tag && enc_total <= total_chars {
            let bound_len = total_chars - enc_total;
            let mut pieces = Vec::new();
            let mut cursor = 0usize;
            if bound_len > 0 {
                let clen = u16::try_from(bound_len).unwrap_or(u16::MAX);
                pieces.push(CliticSubPiece::new(clen, MorphemeRole::Suffix));
                cursor += bound_len;
            }
            for elen in enclitic_char_lens {
                if elen == 0 {
                    continue;
                }
                let slice_str: String = surf_chars[cursor..(cursor + elen)].iter().collect();
                cursor += elen;
                let clen = u16::try_from(elen).unwrap_or(u16::MAX);
                pieces
                    .push(CliticSubPiece::new(clen, MorphemeRole::Enclitic).with_lemma(slice_str));
            }
            if !pieces.is_empty() {
                return pieces;
            }
        }
    }

    let clen = u16::try_from(total_chars).unwrap_or(u16::MAX);
    vec![CliticSubPiece::new(clen, MorphemeRole::Enclitic).with_lemma(surface)]
}

#[allow(clippy::too_many_arguments)]
fn parse_bama_six_texts(
    lang_code: &'static str,
    pref_text: &str,
    stem_text: &str,
    suff_text: &str,
    ab_text: &str,
    bc_text: &str,
    ac_text: &str,
    limits: &SegmenterLimits,
) -> Result<CliticCompatibilityEngine> {
    let mut cat_a = CategoryInterner::default();
    let mut cat_b = CategoryInterner::default();
    let mut cat_c = CategoryInterner::default();
    let mut entry_counter = 0usize;

    let mut prefixes = Vec::new();
    for (line_idx, raw_line) in pref_text.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if line.trim().is_empty()
            || line.trim_start().starts_with(';')
            || line.trim_start().starts_with('#')
        {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 3 {
            return Err(SpacyError::InvalidInput(format!(
                "BAMA dictPrefixes line {} expected at least 3 tab-separated columns",
                line_idx + 1
            )));
        }
        entry_counter += 1;
        limits.validate_entry_count(entry_counter)?;

        let surf = decode_maybe_buckwalter_unvocalized(cols[0].trim());
        let cat_name = cols[2].trim();
        if cat_name.is_empty() {
            return Err(SpacyError::InvalidInput(format!(
                "BAMA dictPrefixes line {} has empty category",
                line_idx + 1
            )));
        }
        let cid = cat_a.intern(cat_name)?;
        let col3 = cols.get(3).copied().unwrap_or("");
        let bw_payload = extract_bama_pos_payload(col3);
        let pieces = decompose_prefix_from_bw(&surf, bw_payload, false);
        prefixes.push(CliticPrefixEntry::new(surf, cid, "BAMA_PREFIX").with_pieces(pieces));
    }

    let mut stems = Vec::new();
    let mut current_header_lemma: Option<String> = None;
    for (line_idx, raw_line) in stem_text.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed_start = line.trim_start();
        if trimmed_start.is_empty() || trimmed_start.starts_with('#') {
            continue;
        }
        if let Some(after_semi) = trimmed_start.strip_prefix(";;") {
            let candidate = after_semi.trim();
            if !candidate.is_empty() && !candidate.starts_with('-') {
                let first_tok = candidate.split_whitespace().next().unwrap_or("");
                let cleaned = clean_semitic_lemma(first_tok);
                if !cleaned.is_empty() {
                    current_header_lemma = Some(cleaned);
                }
            }
            continue;
        }
        if trimmed_start.starts_with(';') {
            continue;
        }

        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 3 {
            return Err(SpacyError::InvalidInput(format!(
                "BAMA dictStems line {} expected at least 3 tab-separated columns",
                line_idx + 1
            )));
        }
        entry_counter += 1;
        limits.validate_entry_count(entry_counter)?;

        let surf = decode_maybe_buckwalter_unvocalized(cols[0].trim());
        if surf.is_empty() {
            continue;
        }
        let cat_name = cols[2].trim();
        if cat_name.is_empty() {
            return Err(SpacyError::InvalidInput(format!(
                "BAMA dictStems line {} has empty category",
                line_idx + 1
            )));
        }
        let cid = cat_b.intern(cat_name)?;
        let col3 = cols.get(3).copied().unwrap_or("");
        let inline_lex = col3
            .split_whitespace()
            .find_map(|tok| tok.strip_prefix("lex:"))
            .map(clean_semitic_lemma)
            .filter(|s| !s.is_empty());
        let lemma = inline_lex
            .or_else(|| current_header_lemma.clone())
            .unwrap_or_else(|| {
                let voc = clean_semitic_lemma(cols[1].trim());
                if voc.is_empty() { surf.clone() } else { voc }
            });
        let upos = extract_bama_pos_payload(col3)
            .and_then(|bw| bw.rsplit_once('/').map(|(_, t)| t))
            .and_then(map_coarse_pos_tag);

        let mut entry = CliticStemEntry::new(surf, cid, lemma, "BAMA_STEM");
        if let Some(pos) = upos {
            entry = entry.with_upos(pos);
        }
        stems.push(entry);
    }

    let mut suffixes = Vec::new();
    for (line_idx, raw_line) in suff_text.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if line.trim().is_empty()
            || line.trim_start().starts_with(';')
            || line.trim_start().starts_with('#')
        {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 3 {
            return Err(SpacyError::InvalidInput(format!(
                "BAMA dictSuffixes line {} expected at least 3 tab-separated columns",
                line_idx + 1
            )));
        }
        entry_counter += 1;
        limits.validate_entry_count(entry_counter)?;

        let surf = decode_maybe_buckwalter_unvocalized(cols[0].trim());
        let cat_name = cols[2].trim();
        if cat_name.is_empty() {
            return Err(SpacyError::InvalidInput(format!(
                "BAMA dictSuffixes line {} has empty category",
                line_idx + 1
            )));
        }
        let cid = cat_c.intern(cat_name)?;
        let col3 = cols.get(3).copied().unwrap_or("");
        let bw_payload = extract_bama_pos_payload(col3);
        let pieces = decompose_suffix_from_bw(&surf, bw_payload);
        suffixes.push(CliticSuffixEntry::new(surf, cid, "BAMA_SUFFIX").with_pieces(pieces));
    }

    let table_ab = parse_compatibility_pair_lines(
        ab_text,
        &cat_a,
        &cat_b,
        "tableAB",
        &mut entry_counter,
        limits,
    )?;
    let table_bc = parse_compatibility_pair_lines(
        bc_text,
        &cat_b,
        &cat_c,
        "tableBC",
        &mut entry_counter,
        limits,
    )?;
    let table_ac = parse_compatibility_pair_lines(
        ac_text,
        &cat_a,
        &cat_c,
        "tableAC",
        &mut entry_counter,
        limits,
    )?;

    let mut spec = CliticEngineSpec::new(lang_code);
    spec.cat_a_names = cat_a.names;
    spec.cat_b_names = cat_b.names;
    spec.cat_c_names = cat_c.names;
    spec.prefixes = prefixes;
    spec.stems = stems;
    spec.suffixes = suffixes;
    spec.table_ab = table_ab;
    spec.table_bc = table_bc;
    spec.table_ac = table_ac;
    CliticCompatibilityEngine::from_spec(spec)
}

fn parse_compatibility_pair_lines(
    text: &str,
    left_cats: &CategoryInterner,
    right_cats: &CategoryInterner,
    label: &str,
    entry_counter: &mut usize,
    limits: &SegmenterLimits,
) -> Result<Vec<(u16, u16)>> {
    let mut pairs = Vec::new();
    for (line_idx, raw_line) in text.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with(';') || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let (Some(left), Some(right), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(SpacyError::InvalidInput(format!(
                "{label} line {} expected exactly 2 category columns, found '{trimmed}'",
                line_idx + 1
            )));
        };
        *entry_counter += 1;
        limits.validate_entry_count(*entry_counter)?;
        if let (Some(lid), Some(rid)) = (left_cats.lookup(left), right_cats.lookup(right)) {
            pairs.push((lid, rid));
        }
    }
    Ok(pairs)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AlmorgeanaSection {
    Header,
    Prefixes,
    Stems,
    Suffixes,
    TableAb,
    TableBc,
    TableAc,
}

fn parse_micro_logprob(raw: &str) -> i64 {
    let s = raw.trim();
    if s.is_empty() {
        return -99_000_000;
    }
    let (neg, rest) = if let Some(stripped) = s.strip_prefix('-') {
        (true, stripped)
    } else if let Some(stripped) = s.strip_prefix('+') {
        (false, stripped)
    } else {
        (false, s)
    };

    let (int_part_str, frac_part_str) = match rest.split_once('.') {
        Some((ip, fp)) => (ip, fp),
        None => (rest, ""),
    };
    let Ok(int_val) = int_part_str.parse::<i64>() else {
        return -99_000_000;
    };
    let mut frac_val = 0_i64;
    let mut scale = 100_000_i64;
    for b in frac_part_str.bytes().take(6) {
        if !b.is_ascii_digit() {
            return -99_000_000;
        }
        frac_val += i64::from(b - b'0') * scale;
        scale /= 10;
    }
    let combined = int_val.saturating_mul(1_000_000).saturating_add(frac_val);
    if neg { -combined } else { combined }
}

type StemDedupKey = (Box<str>, u16);
type StemDedupVal = (i64, Box<str>, Option<Pos>);

fn parse_almorgeana_db_text(
    lang_code: &'static str,
    text: &str,
    limits: &SegmenterLimits,
) -> Result<CliticCompatibilityEngine> {
    let mut section = AlmorgeanaSection::Header;
    let mut saw_any_db_section = false;
    let mut cat_a = CategoryInterner::default();
    let mut cat_b = CategoryInterner::default();
    let mut cat_c = CategoryInterner::default();
    let mut entry_counter = 0usize;

    let mut prefixes: Vec<CliticPrefixEntry> = Vec::new();
    let mut suffixes: Vec<CliticSuffixEntry> = Vec::new();
    // Deduplicate stems per (surface, cat_id) keeping highest integer micro-logprob then lexicographic lemma.
    let mut stem_best: BTreeMap<StemDedupKey, StemDedupVal> = BTreeMap::new();
    let mut raw_ab: Vec<(Box<str>, Box<str>)> = Vec::new();
    let mut raw_bc: Vec<(Box<str>, Box<str>)> = Vec::new();
    let mut raw_ac: Vec<(Box<str>, Box<str>)> = Vec::new();

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("###") && trimmed.ends_with("###") {
            section = match trimmed {
                "###PREFIXES###" => {
                    saw_any_db_section = true;
                    AlmorgeanaSection::Prefixes
                }
                "###STEMS###" => {
                    saw_any_db_section = true;
                    AlmorgeanaSection::Stems
                }
                "###SUFFIXES###" => {
                    saw_any_db_section = true;
                    AlmorgeanaSection::Suffixes
                }
                "###TABLE AB###" => {
                    saw_any_db_section = true;
                    AlmorgeanaSection::TableAb
                }
                "###TABLE BC###" => {
                    saw_any_db_section = true;
                    AlmorgeanaSection::TableBc
                }
                "###TABLE AC###" => {
                    saw_any_db_section = true;
                    AlmorgeanaSection::TableAc
                }
                _ => AlmorgeanaSection::Header,
            };
            continue;
        }
        if trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }

        match section {
            AlmorgeanaSection::Header => {}
            AlmorgeanaSection::Prefixes => {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() != 3 {
                    return Err(SpacyError::InvalidInput(format!(
                        "ALMORGEANA ###PREFIXES### line {} expected 3 tab-separated columns",
                        line_idx + 1
                    )));
                }
                entry_counter += 1;
                limits.validate_entry_count(entry_counter)?;

                let raw_surf = cols[0].trim();
                // Skip multi-word Tatweel (`ـ`) negative prefix entries (`ماـنا`) in Camel Morph DBs.
                if raw_surf.contains('\u{0640}') {
                    continue;
                }
                let fstr = cols[2];
                if fstr.contains("source:backoff") {
                    continue;
                }
                let surf = decode_maybe_buckwalter_unvocalized(raw_surf);
                let cid = cat_a.intern(cols[1].trim())?;
                let bw_val = extract_db_feat(fstr, "bw");
                let has_al = extract_db_feat(fstr, "prc0") == Some("Al_det");
                let pieces = decompose_prefix_from_bw(&surf, bw_val, has_al);
                prefixes.push(CliticPrefixEntry::new(surf, cid, "DB_PREFIX").with_pieces(pieces));
            }
            AlmorgeanaSection::Stems => {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() != 3 {
                    return Err(SpacyError::InvalidInput(format!(
                        "ALMORGEANA ###STEMS### line {} expected 3 tab-separated columns",
                        line_idx + 1
                    )));
                }
                entry_counter += 1;
                limits.validate_entry_count(entry_counter)?;

                let raw_surf = cols[0].trim();
                let fstr = cols[2];
                if raw_surf.is_empty()
                    || raw_surf == "NOAN"
                    || raw_surf.contains('\u{0640}')
                    || fstr.contains("source:backoff")
                {
                    continue;
                }
                let surf = decode_maybe_buckwalter_unvocalized(raw_surf);
                if surf.is_empty() {
                    continue;
                }
                let cid = cat_b.intern(cols[1].trim())?;
                let lex_raw = extract_db_feat(fstr, "lex").unwrap_or(raw_surf);
                let lemma_str = clean_semitic_lemma(lex_raw);
                let lemma: Box<str> = if lemma_str.is_empty() {
                    surf.clone().into_boxed_str()
                } else {
                    lemma_str.into_boxed_str()
                };
                let upos = extract_db_feat(fstr, "pos").and_then(map_coarse_pos_tag);
                let lp =
                    extract_db_feat(fstr, "lex_logprob").map_or(-99_000_000, parse_micro_logprob);

                let key = (surf.into_boxed_str(), cid);
                match stem_best.get_mut(&key) {
                    None => {
                        stem_best.insert(key, (lp, lemma, upos));
                    }
                    Some(existing) => {
                        if lp > existing.0 || (lp == existing.0 && lemma < existing.1) {
                            *existing = (lp, lemma, upos);
                        }
                    }
                }
            }
            AlmorgeanaSection::Suffixes => {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() != 3 {
                    return Err(SpacyError::InvalidInput(format!(
                        "ALMORGEANA ###SUFFIXES### line {} expected 3 tab-separated columns",
                        line_idx + 1
                    )));
                }
                entry_counter += 1;
                limits.validate_entry_count(entry_counter)?;

                let raw_surf = cols[0].trim();
                if raw_surf.contains('\u{0640}') {
                    continue;
                }
                let fstr = cols[2];
                if fstr.contains("source:backoff") {
                    continue;
                }
                let surf = decode_maybe_buckwalter_unvocalized(raw_surf);
                let cid = cat_c.intern(cols[1].trim())?;
                let bw_val = extract_db_feat(fstr, "bw");
                let pieces = decompose_suffix_from_bw(&surf, bw_val);
                suffixes.push(CliticSuffixEntry::new(surf, cid, "DB_SUFFIX").with_pieces(pieces));
            }
            AlmorgeanaSection::TableAb
            | AlmorgeanaSection::TableBc
            | AlmorgeanaSection::TableAc => {
                let mut parts = trimmed.split_whitespace();
                let (Some(left), Some(right), None) = (parts.next(), parts.next(), parts.next())
                else {
                    return Err(SpacyError::InvalidInput(format!(
                        "ALMORGEANA compatibility table line {} expected 2 columns, found '{trimmed}'",
                        line_idx + 1
                    )));
                };
                entry_counter += 1;
                limits.validate_entry_count(entry_counter)?;
                let pair = (Box::from(left), Box::from(right));
                match section {
                    AlmorgeanaSection::TableAb => raw_ab.push(pair),
                    AlmorgeanaSection::TableBc => raw_bc.push(pair),
                    AlmorgeanaSection::TableAc => raw_ac.push(pair),
                    _ => {}
                }
            }
        }
    }

    if !saw_any_db_section {
        return Err(SpacyError::InvalidInput(String::from(
            "ALMORGEANA .db input contained no recognized ###PREFIXES### / ###STEMS### / ###SUFFIXES### sections",
        )));
    }

    let mut stems = Vec::with_capacity(stem_best.len());
    for ((surf, cid), (_, lemma, upos)) in stem_best {
        let mut entry = CliticStemEntry::new(surf, cid, lemma, "DB_STEM");
        if let Some(pos) = upos {
            entry = entry.with_upos(pos);
        }
        stems.push(entry);
    }

    let table_ab: Vec<(u16, u16)> = raw_ab
        .into_iter()
        .filter_map(|(a, b)| Some((cat_a.lookup(&a)?, cat_b.lookup(&b)?)))
        .collect();
    let table_bc: Vec<(u16, u16)> = raw_bc
        .into_iter()
        .filter_map(|(b, c)| Some((cat_b.lookup(&b)?, cat_c.lookup(&c)?)))
        .collect();
    let table_ac: Vec<(u16, u16)> = raw_ac
        .into_iter()
        .filter_map(|(a, c)| Some((cat_a.lookup(&a)?, cat_c.lookup(&c)?)))
        .collect();

    let mut spec = CliticEngineSpec::new(lang_code);
    spec.cat_a_names = cat_a.names;
    spec.cat_b_names = cat_b.names;
    spec.cat_c_names = cat_c.names;
    spec.prefixes = prefixes;
    spec.stems = stems;
    spec.suffixes = suffixes;
    spec.table_ab = table_ab;
    spec.table_bc = table_bc;
    spec.table_ac = table_ac;
    CliticCompatibilityEngine::from_spec(spec)
}

fn extract_db_feat<'a>(feat_str: &'a str, key: &str) -> Option<&'a str> {
    for tok in feat_str.split_whitespace() {
        if let Some((k, v)) = tok.split_once(':')
            && k == key
        {
            return Some(v);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Sub-Engine B3: MorphotacticFstEngine & External .hfstol Output Adapters
// ---------------------------------------------------------------------------

/// Morphological analysis string format emitted by an external `.hfstol` transducer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FstAnalysisFormat {
    /// Omorfi-style bracketed feature-value tags (for example
    /// `"[WORD_ID=talo][UPOS=NOUN][NUM=SG][CASE=INE][CLIT=KIN]"`).
    OmorfiBracketed,
    /// emMorph-style bracketed tags (for example `"alma[/N][Ins]"` or `"vas[/N]+út[/N][Nom]"`).
    EmMorphBracketed,
    /// TRmorph-style angle-bracketed tags (for example `"ev<N><pl><loc>"`).
    TrMorphTagged,
    /// Plus-separated morphological tags (for example `"ev+NOUN+PL+LOC"`).
    PlusSeparated,
}

impl FstAnalysisFormat {
    /// Infers the [`FstAnalysisFormat`] of a raw transducer analysis string by its delimiters.
    #[must_use]
    pub fn detect(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.starts_with("[WORD_ID=")
            || trimmed.contains("][UPOS=")
            || trimmed.contains("][POS=")
        {
            Self::OmorfiBracketed
        } else if trimmed.contains("[/") {
            Self::EmMorphBracketed
        } else if trimmed.contains('<') && trimmed.ends_with('>') {
            Self::TrMorphTagged
        } else {
            Self::PlusSeparated
        }
    }
}

/// Structured lemma, part-of-speech, feature map, and morpheme tags decoded from an external FST
/// output string via [`parse_fst_analysis`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFstAnalysis {
    /// Reconstructed dictionary lemma (`WORD_ID` or leading stem).
    pub lemma: Box<str>,
    /// Optional Universal Dependencies coarse part-of-speech tag.
    pub upos: Option<Pos>,
    /// Deterministically sorted morphological feature `key=value` pairs.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Ordered raw morphological tags following the stem.
    pub morpheme_tags: Vec<Box<str>>,
    /// Optional trailing clitic tag when marked by the transducer (for example `"KIN"`, `"-e"`).
    pub clitic_tag: Option<Box<str>>,
    /// Fixed-point `i64` weight associated with this transduction path.
    pub weight: i64,
}

/// Parses a raw external `.hfstol` analysis output string according to `format`.
///
/// Returns `None` if `raw` is empty or fails to yield a non-empty base `lemma`.
#[must_use]
pub fn parse_fst_analysis(
    raw: &str,
    format: FstAnalysisFormat,
    weight: i64,
) -> Option<ParsedFstAnalysis> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    match format {
        FstAnalysisFormat::OmorfiBracketed => parse_omorfi_bracketed(trimmed, weight),
        FstAnalysisFormat::EmMorphBracketed => parse_emmorph_bracketed(trimmed, weight),
        FstAnalysisFormat::TrMorphTagged => parse_trmorph_tagged(trimmed, weight),
        FstAnalysisFormat::PlusSeparated => parse_plus_separated(trimmed, weight),
    }
}

fn parse_omorfi_bracketed(raw: &str, weight: i64) -> Option<ParsedFstAnalysis> {
    let mut lemma = String::new();
    let mut upos = None;
    let mut feats: BTreeMap<Box<str>, Box<str>> = BTreeMap::new();
    let mut morpheme_tags: Vec<Box<str>> = Vec::new();
    let mut clitic_tag: Option<Box<str>> = None;

    let mut rest = raw;
    while let Some(open) = rest.find('[') {
        let after_open = &rest[open + 1..];
        let close = after_open.find(']')?;
        let token = &after_open[..close];
        rest = &after_open[close + 1..];

        if let Some((k, v)) = token.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            match key {
                "WORD_ID" if !val.is_empty() => {
                    lemma.push_str(val);
                }
                "UPOS" | "POS" => {
                    if let Some(mapped) = map_fst_coarse_pos_tag(val) {
                        // Head of a Finnish compound is its final constituent.
                        upos = Some(mapped);
                    }
                }
                "NUM" | "NUMBER" => {
                    if let Some(num_val) = map_number_value(val) {
                        feats.insert(Box::from("Number"), Box::from(num_val));
                    }
                    morpheme_tags.push(Box::from(token));
                }
                "CASE" => {
                    if let Some(case_val) = map_case_value(val) {
                        feats.insert(Box::from("Case"), Box::from(case_val));
                    }
                    morpheme_tags.push(Box::from(token));
                }
                "TENSE" => {
                    if let Some(t_val) = map_tense_value(val) {
                        feats.insert(Box::from("Tense"), Box::from(t_val));
                    }
                    morpheme_tags.push(Box::from(token));
                }
                "VOICE" => {
                    let v_norm = match val.to_ascii_uppercase().as_str() {
                        "ACT" | "ACTIVE" => Some("Act"),
                        "PSS" | "PASS" | "PASSIVE" => Some("Pass"),
                        _ => None,
                    };
                    if let Some(vn) = v_norm {
                        feats.insert(Box::from("Voice"), Box::from(vn));
                    }
                    morpheme_tags.push(Box::from(token));
                }
                "PERS" | "PERSON" => {
                    apply_person_number_combo(val, &mut feats);
                    morpheme_tags.push(Box::from(token));
                }
                "POSS" => {
                    feats.insert(Box::from("Poss"), Box::from("Yes"));
                    morpheme_tags.push(Box::from(token));
                }
                "CLIT" | "CLITIC" if !val.is_empty() => {
                    let norm_clit = canonical_title_ascii(val);
                    feats.insert(Box::from("Clitic"), norm_clit.clone().into_boxed_str());
                    clitic_tag = Some(Box::from(val));
                    morpheme_tags.push(Box::from(token));
                }
                "BOUNDARY" => {
                    morpheme_tags.push(Box::from(token));
                }
                _ => {
                    morpheme_tags.push(Box::from(token));
                }
            }
        } else if !token.is_empty() {
            morpheme_tags.push(Box::from(token));
        }
    }

    if lemma.is_empty() {
        return None;
    }

    Some(ParsedFstAnalysis {
        lemma: lemma.into_boxed_str(),
        upos,
        feats,
        morpheme_tags,
        clitic_tag,
        weight,
    })
}

fn parse_emmorph_bracketed(raw: &str, weight: i64) -> Option<ParsedFstAnalysis> {
    let mut lemma = String::new();
    let mut upos = None;
    let mut feats: BTreeMap<Box<str>, Box<str>> = BTreeMap::new();
    let mut morpheme_tags: Vec<Box<str>> = Vec::new();
    let mut clitic_tag: Option<Box<str>> = None;

    for comp in raw.split('+') {
        let comp = comp.trim();
        if comp.is_empty() {
            continue;
        }
        let first_bracket = comp.find('[').unwrap_or(comp.len());
        let stem_part = comp[..first_bracket].trim();
        if !stem_part.is_empty() {
            lemma.push_str(stem_part);
        }

        let mut rest = &comp[first_bracket..];
        while let Some(open) = rest.find('[') {
            let after_open = &rest[open + 1..];
            let close = after_open.find(']')?;
            let tag = after_open[..close].trim();
            rest = &after_open[close + 1..];

            if let Some(pos_code) = tag.strip_prefix('/') {
                if let Some(mapped) = map_emmorph_pos(pos_code) {
                    upos = Some(mapped);
                }
            } else if !tag.is_empty() {
                apply_generic_morph_tag(tag, &mut feats, &mut clitic_tag);
                morpheme_tags.push(Box::from(tag));
            }
        }
    }

    if lemma.is_empty() {
        return None;
    }

    Some(ParsedFstAnalysis {
        lemma: lemma.into_boxed_str(),
        upos,
        feats,
        morpheme_tags,
        clitic_tag,
        weight,
    })
}

fn parse_trmorph_tagged(raw: &str, weight: i64) -> Option<ParsedFstAnalysis> {
    let first_lt = raw.find('<')?;
    let lemma_str = raw[..first_lt].trim();
    if lemma_str.is_empty() {
        return None;
    }

    let mut upos = None;
    let mut feats: BTreeMap<Box<str>, Box<str>> = BTreeMap::new();
    let mut morpheme_tags: Vec<Box<str>> = Vec::new();
    let mut clitic_tag: Option<Box<str>> = None;

    let mut rest = &raw[first_lt..];
    while let Some(open) = rest.find('<') {
        let after_open = &rest[open + 1..];
        let close = after_open.find('>')?;
        let raw_tag = after_open[..close].trim();
        rest = &after_open[close + 1..];
        if raw_tag.is_empty() {
            continue;
        }
        // Handle TRmorph sub-tags like `N:prop` or `V:caus`.
        let primary_tag = raw_tag.split(':').next().unwrap_or(raw_tag);
        if upos.is_none()
            && let Some(mapped) = map_fst_coarse_pos_tag(primary_tag)
        {
            upos = Some(mapped);
            if raw_tag.contains(":prop") {
                upos = Some(Pos::Propn);
            }
            continue;
        }
        apply_generic_morph_tag(primary_tag, &mut feats, &mut clitic_tag);
        morpheme_tags.push(Box::from(raw_tag));
    }

    Some(ParsedFstAnalysis {
        lemma: Box::from(lemma_str),
        upos,
        feats,
        morpheme_tags,
        clitic_tag,
        weight,
    })
}

fn parse_plus_separated(raw: &str, weight: i64) -> Option<ParsedFstAnalysis> {
    let mut parts = raw.split('+');
    let lemma_str = parts.next()?.trim();
    if lemma_str.is_empty() {
        return None;
    }

    let mut upos = None;
    let mut feats: BTreeMap<Box<str>, Box<str>> = BTreeMap::new();
    let mut morpheme_tags: Vec<Box<str>> = Vec::new();
    let mut clitic_tag: Option<Box<str>> = None;

    for raw_tag in parts {
        let tag = raw_tag.trim();
        if tag.is_empty() {
            continue;
        }
        if upos.is_none()
            && let Some(mapped) = map_fst_coarse_pos_tag(tag)
        {
            upos = Some(mapped);
            continue;
        }
        apply_generic_morph_tag(tag, &mut feats, &mut clitic_tag);
        morpheme_tags.push(Box::from(tag));
    }

    Some(ParsedFstAnalysis {
        lemma: Box::from(lemma_str),
        upos,
        feats,
        morpheme_tags,
        clitic_tag,
        weight,
    })
}

fn map_emmorph_pos(code: &str) -> Option<Pos> {
    let base = code.split('|').next().unwrap_or(code);
    if code.starts_with("N|Pro") || code.starts_with("Det|Pro") {
        return Some(Pos::Pron);
    }
    if code.starts_with("Det|Art") {
        return Some(Pos::Det);
    }
    match base {
        "N" => Some(Pos::Noun),
        "Prop" => Some(Pos::Propn),
        "V" => Some(Pos::Verb),
        "Adj" => Some(Pos::Adj),
        "Adv" => Some(Pos::Adv),
        "Num" => Some(Pos::Num),
        "Post" => Some(Pos::Adp),
        "Cnj" => Some(Pos::Cconj),
        "Det" => Some(Pos::Det),
        "Prev" => Some(Pos::Part),
        "Inj-Utt" => Some(Pos::Intj),
        "Punct" => Some(Pos::Punct),
        _ => map_fst_coarse_pos_tag(base),
    }
}

fn map_fst_coarse_pos_tag(tag: &str) -> Option<Pos> {
    match tag.to_ascii_uppercase().as_str() {
        "N" | "NOUN" => Some(Pos::Noun),
        "NP" | "PROP" | "PROPN" => Some(Pos::Propn),
        "V" | "VERB" => Some(Pos::Verb),
        "AUX" => Some(Pos::Aux),
        "A" | "ADJ" | "ADJECTIVE" => Some(Pos::Adj),
        "ADV" | "ADVERB" => Some(Pos::Adv),
        "PRN" | "PRON" | "PRONOUN" => Some(Pos::Pron),
        "NUM" | "CARDINAL" | "ORDINAL" => Some(Pos::Num),
        "ADP" | "POSTP" | "PREP" | "POSTPOSITION" => Some(Pos::Adp),
        "CNJ" | "CONJ" | "CCONJ" | "CONJUNCTION" => Some(Pos::Cconj),
        "SCONJ" => Some(Pos::Sconj),
        "DET" | "DEM" => Some(Pos::Det),
        "PART" | "QUES" | "QN" => Some(Pos::Part),
        "IJ" | "INTJ" | "INTERJ" | "INTERJECTION" => Some(Pos::Intj),
        "PUNC" | "PUNCT" => Some(Pos::Punct),
        "SYM" => Some(Pos::Sym),
        _ => None,
    }
}

fn map_number_value(val: &str) -> Option<&'static str> {
    match val.to_ascii_uppercase().as_str() {
        "SG" | "SING" | "1S" | "2S" | "3S" | "SG1" | "SG2" | "SG3" => Some("Sing"),
        "DU" | "DUAL" => Some("Dual"),
        "PL" | "PLUR" | "PLURAL" | "1P" | "2P" | "3P" | "PL1" | "PL2" | "PL3" => Some("Plur"),
        _ => None,
    }
}

fn map_case_value(val: &str) -> Option<&'static str> {
    match val.to_ascii_uppercase().as_str() {
        "NOM" | "NOMINATIVE" => Some("Nom"),
        "ACC" | "ACCUSATIVE" => Some("Acc"),
        "DAT" | "DATIVE" => Some("Dat"),
        "GEN" | "GENITIVE" => Some("Gen"),
        "LOC" | "LOCATIVE" => Some("Loc"),
        "ABL" | "ABLATIVE" => Some("Abl"),
        "INS" | "INST" | "INSTRUMENTAL" => Some("Ins"),
        "VOC" | "VOCATIVE" => Some("Voc"),
        "INE" => Some("Ine"),
        "ELA" => Some("Ela"),
        "ILL" => Some("Ill"),
        "ADE" => Some("Ade"),
        "ALL" | "ALLATIVE" => Some("All"),
        "PAR" | "PTV" => Some("Par"),
        "ESS" => Some("Ess"),
        "TRA" | "TRANSL" => Some("Tra"),
        "ABE" => Some("Abe"),
        "COM" | "SOC" | "SOCIATIVE" => Some("Com"),
        "SUP" | "SUPE" => Some("Sup"),
        "SUB" | "SUBL" => Some("Sub"),
        "DEL" => Some("Del"),
        "TER" => Some("Ter"),
        "CAU" => Some("Cau"),
        "EQU" => Some("Equ"),
        _ => None,
    }
}

fn map_tense_value(val: &str) -> Option<&'static str> {
    match val.to_ascii_uppercase().as_str() {
        "PST" | "PAST" => Some("Past"),
        "PRS" | "PRES" | "PRESENT" | "PROG" | "AOR" => Some("Pres"),
        "FUT" | "FUTURE" => Some("Fut"),
        _ => None,
    }
}

fn apply_person_number_combo(val: &str, feats: &mut BTreeMap<Box<str>, Box<str>>) {
    match val.to_ascii_uppercase().as_str() {
        "1S" | "SG1" | "1SG" => {
            feats.insert(Box::from("Person"), Box::from("1"));
            feats.insert(Box::from("Number"), Box::from("Sing"));
        }
        "2S" | "SG2" | "2SG" => {
            feats.insert(Box::from("Person"), Box::from("2"));
            feats.insert(Box::from("Number"), Box::from("Sing"));
        }
        "3S" | "SG3" | "3SG" => {
            feats.insert(Box::from("Person"), Box::from("3"));
            feats.insert(Box::from("Number"), Box::from("Sing"));
        }
        "1P" | "PL1" | "1PL" => {
            feats.insert(Box::from("Person"), Box::from("1"));
            feats.insert(Box::from("Number"), Box::from("Plur"));
        }
        "2P" | "PL2" | "2PL" => {
            feats.insert(Box::from("Person"), Box::from("2"));
            feats.insert(Box::from("Number"), Box::from("Plur"));
        }
        "3P" | "PL3" | "3PL" => {
            feats.insert(Box::from("Person"), Box::from("3"));
            feats.insert(Box::from("Number"), Box::from("Plur"));
        }
        _ => {}
    }
}

fn apply_generic_morph_tag(
    tag: &str,
    feats: &mut BTreeMap<Box<str>, Box<str>>,
    clitic_tag: &mut Option<Box<str>>,
) {
    let head = tag.split(':').next().unwrap_or(tag);
    if let Some(num_v) = map_number_value(head) {
        feats.insert(Box::from("Number"), Box::from(num_v));
    }
    if let Some(case_v) = map_case_value(head) {
        feats.insert(Box::from("Case"), Box::from(case_v));
        return;
    }
    if let Some(tense_v) = map_tense_value(head) {
        feats.insert(Box::from("Tense"), Box::from(tense_v));
        return;
    }
    apply_person_number_combo(head, feats);

    let upper = head.to_ascii_uppercase();
    if upper == "NEG" {
        feats.insert(Box::from("Polarity"), Box::from("Neg"));
    } else if upper == "PASS" {
        feats.insert(Box::from("Voice"), Box::from("Pass"));
    } else if upper == "CAUS" {
        feats.insert(Box::from("Voice"), Box::from("Cau"));
    } else if upper.starts_with("POSS")
        || matches!(
            upper.as_str(),
            "P1S" | "P2S" | "P3S" | "P1P" | "P2P" | "P3P"
        )
    {
        feats.insert(Box::from("Poss"), Box::from("Yes"));
    } else if upper.starts_with("PST.") {
        feats.insert(Box::from("Tense"), Box::from("Past"));
    } else if upper.starts_with("PRS.") {
        feats.insert(Box::from("Tense"), Box::from("Pres"));
    } else if matches!(
        upper.as_str(),
        "KIN" | "KAAN" | "KÄÄN" | "KO" | "KÖ" | "HAN" | "HÄN" | "PA" | "PÄ" | "QST" | "-E"
    ) {
        let norm_c = canonical_title_ascii(head.trim_start_matches('-'));
        feats.insert(Box::from("Clitic"), norm_c.into_boxed_str());
        *clitic_tag = Some(Box::from(head));
    }
}

fn canonical_title_ascii(s: &str) -> String {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::new();
    for ch in first.to_uppercase() {
        out.push(ch);
    }
    for ch in chars {
        for lo in ch.to_lowercase() {
            out.push(lo);
        }
    }
    out
}

/// Root stem entry indexed inside [`MorphotacticFstEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MorphotacticRootEntry {
    /// Surface stem lookup key stored in the engine's [`SafeDoubleArrayTrie`].
    pub surface_stem: Box<str>,
    /// Canonical dictionary lemma emitted when this stem matches.
    pub lemma: Box<str>,
    /// Optional Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Bitmask of morphological paradigm categories licensed by this root.
    pub category_mask: u32,
    /// Bitmask of morphophonemic properties (for example vowel-harmony or consonant-voicing flags).
    pub phon_flags: u32,
    /// Fixed-point integer base cost (`0` by default; lower values rank higher).
    pub base_weight: i64,
    /// When `true`, this stem is a bound oblique/allomorph stem and requires at least one stripped suffix.
    pub is_bound: bool,
    /// Static diagnostic rule tag for provenance tracking.
    pub rule_tag: &'static str,
}

impl MorphotacticRootEntry {
    /// Creates a [`MorphotacticRootEntry`] with default category mask (`1`) and zero weight.
    #[must_use]
    pub fn new(
        surface_stem: impl Into<Box<str>>,
        lemma: impl Into<Box<str>>,
        rule_tag: &'static str,
    ) -> Self {
        Self {
            surface_stem: surface_stem.into(),
            lemma: lemma.into(),
            upos: None,
            category_mask: 1,
            phon_flags: 0,
            base_weight: 0,
            is_bound: false,
            rule_tag,
        }
    }

    /// Sets the coarse Universal Dependencies part-of-speech tag.
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }

    /// Sets the morphological category bitmask (`category_mask`).
    #[must_use]
    pub const fn with_category_mask(mut self, category_mask: u32) -> Self {
        self.category_mask = category_mask;
        self
    }

    /// Sets the morphophonemic attribute bitmask (`phon_flags`).
    #[must_use]
    pub const fn with_phon_flags(mut self, phon_flags: u32) -> Self {
        self.phon_flags = phon_flags;
        self
    }

    /// Sets the base fixed-point `i64` weight.
    #[must_use]
    pub const fn with_base_weight(mut self, base_weight: i64) -> Self {
        self.base_weight = base_weight;
        self
    }

    /// Marks whether this root entry is a bound allomorph stem that requires at least one suffix.
    #[must_use]
    pub const fn with_bound(mut self, is_bound: bool) -> Self {
        self.is_bound = is_bound;
        self
    }
}

/// Ordered morphophonemic suffix or enclitic transition rule inside [`MorphotacticFstEngine`].
///
/// Right-to-left stripping transitions from larger `slot` numbers (outer enclitics and case
/// markers) toward smaller `slot` numbers (inner plural, possessive, or voice markers) while
/// preserving exact character-to-original-byte boundaries across stem allomorph restorations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MorphotacticSuffixRule {
    /// Morphotactic slot index (outer suffixes carry larger values than inner suffixes).
    pub slot: u16,
    /// When `true`, allows another rule in the same `slot` to strip after this rule.
    pub allow_same_slot: bool,
    /// Non-empty surface suffix stripped from the right edge of the working stem.
    pub surface_suffix: Box<str>,
    /// Number of trailing Unicode scalars on the remaining stem replaced by [`Self::stem_restoration`].
    pub stem_drop_chars: usize,
    /// Stem-final allomorph restoration characters substituted during inner lookup.
    pub stem_restoration: Box<str>,
    /// Minimum Unicode scalar count required in the restored stem after stripping.
    pub min_stem_chars: usize,
    /// Structural [`MorphemeRole`] (`Suffix` or `Enclitic`) governing Stage 3 detachment.
    pub role: MorphemeRole,
    /// Bitmask requiring `(root.category_mask & required_category_mask) != 0`.
    pub required_category_mask: u32,
    /// Bitmask requiring `(root.phon_flags & required_phon_mask) == required_phon_mask`.
    pub required_phon_mask: u32,
    /// Bitmask requiring `(root.phon_flags & forbidden_phon_mask) == 0`.
    pub forbidden_phon_mask: u32,
    /// Optional normalized surface override (`NORM`) when detached as an independent token.
    pub norm_override: Option<Box<str>>,
    /// Morphological feature `key=value` annotations contributed by this suffix.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Fixed-point integer transition penalty added when this suffix is stripped (default `1_000`).
    pub penalty_weight: i64,
    /// Static diagnostic identifier of this suffix rule.
    pub rule_tag: &'static str,
}

impl MorphotacticSuffixRule {
    /// Creates a [`MorphotacticSuffixRule`] at `slot` stripping `surface_suffix` with `role`.
    #[must_use]
    pub fn new(
        slot: u16,
        surface_suffix: impl Into<Box<str>>,
        role: MorphemeRole,
        required_category_mask: u32,
        rule_tag: &'static str,
    ) -> Self {
        Self {
            slot,
            allow_same_slot: false,
            surface_suffix: surface_suffix.into(),
            stem_drop_chars: 0,
            stem_restoration: Box::from(""),
            min_stem_chars: 2,
            role,
            required_category_mask,
            required_phon_mask: 0,
            forbidden_phon_mask: 0,
            norm_override: None,
            feats: BTreeMap::new(),
            penalty_weight: 1_000,
            rule_tag,
        }
    }

    /// Configures stem-final allomorph restoration (`stem_drop_chars` trailing characters replaced
    /// by `stem_restoration` during inner lookup).
    #[must_use]
    pub fn with_allomorph(
        mut self,
        stem_drop_chars: usize,
        stem_restoration: impl Into<Box<str>>,
    ) -> Self {
        self.stem_drop_chars = stem_drop_chars;
        self.stem_restoration = stem_restoration.into();
        self
    }

    /// Allows recursive stacking within the same morphotactic `slot`.
    #[must_use]
    pub const fn with_allow_same_slot(mut self, allow: bool) -> Self {
        self.allow_same_slot = allow;
        self
    }

    /// Overrides the minimum Unicode scalar count required in the restored stem.
    #[must_use]
    pub const fn with_min_stem_chars(mut self, min_stem_chars: usize) -> Self {
        self.min_stem_chars = min_stem_chars;
        self
    }

    /// Sets required and forbidden `phon_flags` masks verified against matched roots.
    #[must_use]
    pub const fn with_phon_constraints(
        mut self,
        required_phon_mask: u32,
        forbidden_phon_mask: u32,
    ) -> Self {
        self.required_phon_mask = required_phon_mask;
        self.forbidden_phon_mask = forbidden_phon_mask;
        self
    }

    /// Sets an optional `NORM` override for detached enclitic/suffix projection.
    #[must_use]
    pub fn with_norm_override(mut self, norm_override: impl Into<Box<str>>) -> Self {
        self.norm_override = Some(norm_override.into());
        self
    }

    /// Inserts a morphological feature `key=value` pair on this suffix rule.
    #[must_use]
    pub fn with_feat(mut self, key: impl Into<Box<str>>, value: impl Into<Box<str>>) -> Self {
        self.feats.insert(key.into(), value.into());
        self
    }

    /// Overrides the fixed-point `i64` transition penalty weight.
    #[must_use]
    pub const fn with_penalty_weight(mut self, penalty_weight: i64) -> Self {
        self.penalty_weight = penalty_weight;
        self
    }
}

/// Ranked root + suffix-chain decomposition discovered by [`MorphotacticFstEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MorphotacticCandidate {
    /// Verified dictionary lemma of the root.
    pub lemma: Box<str>,
    /// Optional Universal Dependencies part-of-speech tag of the root.
    pub upos: Option<Pos>,
    /// Cumulative fixed-point `i64` cost (root `base_weight` + stripped suffix penalties).
    pub total_weight: i64,
    /// Number of stripped suffixes/enclitics (`0` for direct root match).
    pub strip_depth: usize,
    /// Exact half-open UTF-8 byte range of the stem core in `chunk_text`.
    pub stem_orig_span: Range<usize>,
    /// Left-to-right ordered suffix and enclitic morphemes partitioning `stem_orig_span.end..word_end`.
    pub suffix_morphemes: Vec<AnalyzedMorpheme>,
    /// Combined word-level morphological features accumulated from root and suffix chain.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Diagnostic tag of the matched root entry.
    pub rule_tag: &'static str,
}

fn compare_morphotactic_candidates(
    a: &MorphotacticCandidate,
    b: &MorphotacticCandidate,
) -> Ordering {
    let a_stem_bytes = a.stem_orig_span.end.saturating_sub(a.stem_orig_span.start);
    let b_stem_bytes = b.stem_orig_span.end.saturating_sub(b.stem_orig_span.start);
    a.total_weight
        .cmp(&b.total_weight)
        .then_with(|| a.strip_depth.cmp(&b.strip_depth))
        .then_with(|| b_stem_bytes.cmp(&a_stem_bytes))
        .then_with(|| a.lemma.cmp(&b.lemma))
}

/// Sub-Engine B3 uniting a [`SafeDoubleArrayTrie`] root lexicon and ordered morphophonemic
/// suffix-slot stripping machine with an optional external `.hfstol` [`FstRuntime`] adapter.
#[derive(Debug, Clone)]
pub struct MorphotacticFstEngine {
    lang_code: &'static str,
    root_trie: SafeDoubleArrayTrie,
    root_groups: Arc<[Box<[MorphotacticRootEntry]>]>,
    suffix_rules: Arc<[MorphotacticSuffixRule]>,
    external_fst: Option<(FstRuntime, FstAnalysisFormat)>,
    max_strip_depth: usize,
    max_candidates: usize,
}

impl MorphotacticFstEngine {
    /// Compiles a [`MorphotacticFstEngine`] for `lang_code` from `roots` and `suffix_rules`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any root has an empty `surface_stem` or `lemma`, or
    /// if any suffix rule has an empty `surface_suffix` or non-suffix/enclitic role.
    pub fn new(
        lang_code: &'static str,
        roots: Vec<MorphotacticRootEntry>,
        mut suffix_rules: Vec<MorphotacticSuffixRule>,
    ) -> Result<Self> {
        let mut grouped: BTreeMap<Box<str>, Vec<MorphotacticRootEntry>> = BTreeMap::new();
        for root in roots {
            if root.surface_stem.is_empty() || root.lemma.is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "MorphotacticFstEngine ({lang_code}) root surface_stem and lemma must be non-empty"
                )));
            }
            grouped
                .entry(root.surface_stem.clone())
                .or_default()
                .push(root);
        }

        for (idx, rule) in suffix_rules.iter().enumerate() {
            if rule.surface_suffix.is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "MorphotacticSuffixRule[{idx}] in '{lang_code}' must have a non-empty surface_suffix"
                )));
            }
            if !matches!(rule.role, MorphemeRole::Suffix | MorphemeRole::Enclitic) {
                return Err(SpacyError::InvalidInput(format!(
                    "MorphotacticSuffixRule[{idx}] in '{lang_code}' must use Suffix or Enclitic role"
                )));
            }
        }

        // Deterministic evaluation order: outer slots first, longest suffix first, then rule_tag.
        suffix_rules.sort_by(|a, b| {
            b.slot
                .cmp(&a.slot)
                .then_with(|| b.surface_suffix.len().cmp(&a.surface_suffix.len()))
                .then_with(|| a.surface_suffix.cmp(&b.surface_suffix))
                .then_with(|| a.rule_tag.cmp(b.rule_tag))
        });

        let mut trie_pairs: Vec<(&str, u32)> = Vec::with_capacity(grouped.len());
        let mut group_vec: Vec<Box<[MorphotacticRootEntry]>> = Vec::with_capacity(grouped.len());

        for (idx, (_key, mut bucket)) in grouped.into_iter().enumerate() {
            bucket.sort_by(|a, b| {
                a.base_weight
                    .cmp(&b.base_weight)
                    .then_with(|| a.lemma.cmp(&b.lemma))
                    .then_with(|| a.category_mask.cmp(&b.category_mask))
            });
            let id = u32::try_from(idx).map_err(|_| {
                SpacyError::InvalidInput(String::from(
                    "MorphotacticFstEngine root group count exceeds u32::MAX",
                ))
            })?;
            group_vec.push(bucket.into_boxed_slice());
            let _ = id;
        }

        for (idx, grp) in group_vec.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let id = idx as u32;
            trie_pairs.push((grp[0].surface_stem.as_ref(), id));
        }

        let root_trie = if trie_pairs.is_empty() {
            SafeDoubleArrayTrie::empty()
        } else {
            SafeDoubleArrayTrie::from_sorted_entries(&trie_pairs)?
        };

        Ok(Self {
            lang_code,
            root_trie,
            root_groups: Arc::from(group_vec),
            suffix_rules: Arc::from(suffix_rules),
            external_fst: None,
            max_strip_depth: DEFAULT_MAX_AFFIX_STRIP_DEPTH,
            max_candidates: DEFAULT_MAX_AFFIX_BRANCH_CANDIDATES,
        })
    }

    /// Attaches a pre-loaded external `.hfstol` [`FstRuntime`] and its [`FstAnalysisFormat`].
    #[must_use]
    pub fn with_external_fst(mut self, fst: FstRuntime, format: FstAnalysisFormat) -> Self {
        self.external_fst = Some((fst, format));
        self
    }

    /// Streams and attaches an external `.hfstol` transducer from `reader` under `limits`.
    ///
    /// # Errors
    ///
    /// Propagates [`FstRuntime::from_hfstol_reader`] errors.
    pub fn with_external_hfstol_reader<R: Read>(
        mut self,
        reader: R,
        format: FstAnalysisFormat,
        limits: &SegmenterLimits,
    ) -> Result<Self> {
        let fst = FstRuntime::from_hfstol_reader(reader, limits)?;
        self.external_fst = Some((fst, format));
        Ok(self)
    }

    /// Loads and attaches an external `.hfstol` transducer from `path` under `limits`.
    ///
    /// # Errors
    ///
    /// Propagates [`FstRuntime::from_hfstol_file`] errors.
    pub fn with_external_hfstol_file(
        mut self,
        path: impl AsRef<Path>,
        format: FstAnalysisFormat,
        limits: &SegmenterLimits,
    ) -> Result<Self> {
        let fst = FstRuntime::from_hfstol_file(path, limits)?;
        self.external_fst = Some((fst, format));
        Ok(self)
    }

    /// Overrides the maximum right-to-left suffix stripping depth per word (default `6`).
    #[must_use]
    pub const fn with_max_strip_depth(mut self, max_strip_depth: usize) -> Self {
        self.max_strip_depth = max_strip_depth;
        self
    }

    /// Overrides the maximum candidate branches explored per word (default `64`).
    #[must_use]
    pub const fn with_max_candidates(mut self, max_candidates: usize) -> Self {
        self.max_candidates = max_candidates;
        self
    }

    /// Returns the canonical ISO language code of this engine.
    #[must_use]
    pub const fn lang_code(&self) -> &'static str {
        self.lang_code
    }

    /// Returns `true` when an external `.hfstol` [`FstRuntime`] is attached.
    #[must_use]
    pub const fn has_external_fst(&self) -> bool {
        self.external_fst.is_some()
    }

    /// Borrows the attached external `.hfstol` [`FstRuntime`], if present.
    #[must_use]
    pub fn external_fst(&self) -> Option<&FstRuntime> {
        self.external_fst.as_ref().map(|(fst, _)| fst)
    }

    /// Looks up all [`MorphotacticRootEntry`] records matching `stem` exactly.
    #[must_use]
    pub fn lookup_roots(&self, stem: &str) -> &[MorphotacticRootEntry] {
        let Some(group_id) = self.root_trie.exact_match(stem) else {
            return &[];
        };
        self.root_groups
            .get(group_id as usize)
            .map_or(&[], Box::as_ref)
    }

    /// Explores bounded right-to-left suffix-slot derivations over `lookup_word` while preserving
    /// exact character-aligned UTF-8 byte spans into `chunk_text[word_span]`.
    ///
    /// `lookup_word` must contain the same number of Unicode scalar values as
    /// `&chunk_text[word_span]` (for example after 1-to-1 Turkish `'İ' -> 'i'` / `'I' -> 'ı'`
    /// case-folding).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `word_span` is empty, misaligned with UTF-8
    /// boundaries, or disagrees in character count with `lookup_word`.
    pub fn search_builtin_candidates(
        &self,
        chunk_text: &str,
        word_span: Range<usize>,
        lookup_word: &str,
    ) -> Result<Vec<MorphotacticCandidate>> {
        validate_non_empty_utf8_range(chunk_text, &word_span, "morphotactic word_span")?;
        let orig_word = &chunk_text[word_span.clone()];
        let orig_bounds: Vec<(usize, usize)> = orig_word
            .char_indices()
            .map(|(rel, ch)| {
                let s = word_span.start + rel;
                (s, s + ch.len_utf8())
            })
            .collect();
        let lookup_chars: Vec<char> = lookup_word.chars().collect();
        if lookup_chars.len() != orig_bounds.len() {
            return Err(SpacyError::InvalidInput(format!(
                "MorphotacticFstEngine lookup_word char count ({}) disagrees with original span char count ({})",
                lookup_chars.len(),
                orig_bounds.len()
            )));
        }

        #[derive(Clone)]
        struct StripState {
            working_stem: String,
            char_bounds: Vec<(usize, usize)>,
            last_slot: u16,
            required_cat_union: u32,
            required_phon_mask: u32,
            forbidden_phon_mask: u32,
            accum_weight: i64,
            // Stored outer-to-inner; reversed when emitting a candidate.
            outer_to_inner_morphs: Vec<AnalyzedMorpheme>,
            accum_feats: BTreeMap<Box<str>, Box<str>>,
        }

        let mut candidates: Vec<MorphotacticCandidate> = Vec::new();

        // Direct root check (`strip_depth == 0`) skips bound allomorph stems (`is_bound == true`).
        for root in self.lookup_roots(lookup_word) {
            if root.is_bound {
                continue;
            }
            candidates.push(MorphotacticCandidate {
                lemma: root.lemma.clone(),
                upos: root.upos,
                total_weight: root.base_weight,
                strip_depth: 0,
                stem_orig_span: word_span.clone(),
                suffix_morphemes: Vec::new(),
                feats: BTreeMap::new(),
                rule_tag: root.rule_tag,
            });
        }

        if self.max_strip_depth == 0 || self.max_candidates == 0 || self.suffix_rules.is_empty() {
            candidates.sort_by(compare_morphotactic_candidates);
            return Ok(candidates);
        }

        let mut queue: VecDeque<StripState> = VecDeque::new();
        let mut visited: BTreeSet<(usize, u16, String)> = BTreeSet::new();
        queue.push_back(StripState {
            working_stem: String::from(lookup_word),
            char_bounds: orig_bounds,
            last_slot: u16::MAX,
            required_cat_union: u32::MAX,
            required_phon_mask: 0,
            forbidden_phon_mask: 0,
            accum_weight: 0,
            outer_to_inner_morphs: Vec::new(),
            accum_feats: BTreeMap::new(),
        });

        let mut explored = 0usize;

        'bfs: while let Some(state) = queue.pop_front() {
            if state.outer_to_inner_morphs.len() >= self.max_strip_depth {
                continue;
            }
            let next_depth = state.outer_to_inner_morphs.len() + 1;

            for rule in self.suffix_rules.iter() {
                let slot_ok = if rule.allow_same_slot {
                    rule.slot <= state.last_slot
                } else {
                    rule.slot < state.last_slot
                };
                if !slot_ok {
                    continue;
                }

                let next_cat_mask = state.required_cat_union & rule.required_category_mask;
                if next_cat_mask == 0 {
                    continue;
                }
                let next_req_phon = state.required_phon_mask | rule.required_phon_mask;
                let next_forb_phon = state.forbidden_phon_mask | rule.forbidden_phon_mask;
                if (next_req_phon & next_forb_phon) != 0 {
                    continue;
                }

                let Some(stem_before_restore) = state
                    .working_stem
                    .strip_suffix(rule.surface_suffix.as_ref())
                else {
                    continue;
                };

                let suffix_char_len = rule.surface_suffix.chars().count();
                if state.char_bounds.len() <= suffix_char_len {
                    continue;
                }
                let split_char_idx = state.char_bounds.len() - suffix_char_len;
                if split_char_idx < rule.stem_drop_chars {
                    continue;
                }

                let suffix_orig_start = state.char_bounds[split_char_idx].0;
                let suffix_orig_end = state.char_bounds[state.char_bounds.len() - 1].1;
                if suffix_orig_start >= suffix_orig_end {
                    continue;
                }

                // Build restored lookup stem and aligned per-char original byte bounds.
                let mut next_bounds = state.char_bounds[..split_char_idx].to_vec();
                let mut restored_stem =
                    String::with_capacity(stem_before_restore.len() + rule.stem_restoration.len());

                if rule.stem_drop_chars == 0 && rule.stem_restoration.is_empty() {
                    restored_stem.push_str(stem_before_restore);
                } else {
                    let keep_chars = split_char_idx - rule.stem_drop_chars;
                    for ch in stem_before_restore.chars().take(keep_chars) {
                        restored_stem.push(ch);
                    }
                    let anchor_bound = if rule.stem_drop_chars > 0 {
                        let first_dropped = state.char_bounds[keep_chars].0;
                        let last_dropped = state.char_bounds[split_char_idx - 1].1;
                        next_bounds.truncate(keep_chars);
                        (first_dropped, last_dropped)
                    } else {
                        // Pure insertion at the right edge of `next_bounds` (e.g. dropped final vowel).
                        let last_idx = next_bounds.len() - 1;
                        next_bounds[last_idx]
                    };

                    let rest_chars: Vec<char> = rule.stem_restoration.chars().collect();
                    if rest_chars.is_empty() {
                        // Dropped geminate character(s): fold `anchor_bound.1` into preceding char so
                        // `stem_orig_span.end == suffix_orig_start` stays contiguous!
                        if let Some(last_b) = next_bounds.last_mut() {
                            last_b.1 = anchor_bound.1;
                        } else {
                            continue;
                        }
                    } else {
                        for ch in rest_chars {
                            restored_stem.push(ch);
                            next_bounds.push(anchor_bound);
                        }
                    }
                }

                if next_bounds.len() < rule.min_stem_chars || next_bounds.is_empty() {
                    continue;
                }
                let stem_orig_start = next_bounds[0].0;
                let stem_orig_end = next_bounds[next_bounds.len() - 1].1;
                if stem_orig_start >= stem_orig_end || stem_orig_end != suffix_orig_start {
                    continue;
                }

                let mut morph = AnalyzedMorpheme::new(
                    rule.role,
                    suffix_orig_start..suffix_orig_end,
                    rule.rule_tag,
                );
                if rule.role == MorphemeRole::Enclitic {
                    morph = morph.with_lemma(rule.surface_suffix.clone());
                }
                if let Some(ref norm_ov) = rule.norm_override {
                    morph = morph.with_norm_form(norm_ov.clone());
                }
                for (k, v) in &rule.feats {
                    morph.feats.insert(k.clone(), v.clone());
                }

                let mut next_morphs = state.outer_to_inner_morphs.clone();
                next_morphs.push(morph);

                let mut next_feats = state.accum_feats.clone();
                for (k, v) in &rule.feats {
                    next_feats.entry(k.clone()).or_insert_with(|| v.clone());
                }
                let next_weight = state.accum_weight.saturating_add(rule.penalty_weight);

                for root in self.lookup_roots(&restored_stem) {
                    if (root.category_mask & next_cat_mask) == 0 {
                        continue;
                    }
                    if (root.phon_flags & next_req_phon) != next_req_phon {
                        continue;
                    }
                    // Stem-boundary adjacency constraints (`forbidden_phon_mask`, such as
                    // pre-vocalic voiced stems) apply strictly to the innermost suffix touching `root`.
                    if (root.phon_flags & rule.forbidden_phon_mask) != 0 {
                        continue;
                    }

                    let mut ordered_suffixes = next_morphs.clone();
                    ordered_suffixes.reverse();
                    candidates.push(MorphotacticCandidate {
                        lemma: root.lemma.clone(),
                        upos: root.upos,
                        total_weight: root.base_weight.saturating_add(next_weight),
                        strip_depth: next_depth,
                        stem_orig_span: stem_orig_start..stem_orig_end,
                        suffix_morphemes: ordered_suffixes,
                        feats: next_feats.clone(),
                        rule_tag: root.rule_tag,
                    });
                }

                let visit_key = (next_depth, rule.slot, restored_stem.clone());
                if visited.insert(visit_key) {
                    explored += 1;
                    queue.push_back(StripState {
                        working_stem: restored_stem,
                        char_bounds: next_bounds,
                        last_slot: rule.slot,
                        required_cat_union: next_cat_mask,
                        required_phon_mask: next_req_phon,
                        forbidden_phon_mask: next_forb_phon,
                        accum_weight: next_weight,
                        outer_to_inner_morphs: next_morphs,
                        accum_feats: next_feats,
                    });
                    if explored >= self.max_candidates {
                        break 'bfs;
                    }
                }
            }
        }

        candidates.sort_by(compare_morphotactic_candidates);
        Ok(candidates)
    }

    /// Analyzes `chunk_text[word_span]` (using 1-to-1 case-folded `lookup_word` for built-in root
    /// and suffix lookup), preferring an attached external `.hfstol` [`FstRuntime`] when present.
    ///
    /// # Errors
    ///
    /// Propagates [`FstRuntime::lookup_surface`] or [`Self::search_builtin_candidates`] errors.
    pub fn analyze_word_with_lookup(
        &self,
        chunk_text: &str,
        word_span: Range<usize>,
        lookup_word: &str,
    ) -> Result<Option<AnalyzedWord>> {
        validate_non_empty_utf8_range(chunk_text, &word_span, "morphotactic word_span")?;
        let orig_word = &chunk_text[word_span.clone()];

        if let Some((ref fst, format)) = self.external_fst {
            let mut fst_hits = fst.lookup_surface(orig_word)?;
            if fst_hits.is_empty() && lookup_word != orig_word {
                fst_hits = fst.lookup_surface(lookup_word)?;
            }
            for (raw_analysis, weight) in fst_hits {
                let effective_fmt = if matches!(format, FstAnalysisFormat::PlusSeparated)
                    && !raw_analysis.contains('+')
                {
                    FstAnalysisFormat::detect(&raw_analysis)
                } else {
                    format
                };
                if let Some(parsed) = parse_fst_analysis(&raw_analysis, effective_fmt, weight) {
                    let builtin = if lookup_word.chars().count() == orig_word.chars().count() {
                        self.search_builtin_candidates(chunk_text, word_span.clone(), lookup_word)?
                    } else {
                        Vec::new()
                    };

                    let aligned_builtin = builtin
                        .iter()
                        .find(|c| c.lemma.eq_ignore_ascii_case(&parsed.lemma))
                        .or_else(|| {
                            if parsed.clitic_tag.is_some() {
                                builtin.iter().find(|c| {
                                    c.suffix_morphemes
                                        .iter()
                                        .any(|m| m.role == MorphemeRole::Enclitic)
                                })
                            } else {
                                None
                            }
                        });

                    let mut word = AnalyzedWord::new(word_span.clone(), "EXTERNAL_HFSTOL")
                        .with_lemma(parsed.lemma.clone());
                    if let Some(pos) = parsed.upos {
                        word = word.with_upos(pos);
                    }
                    word.feats.clone_from(&parsed.feats);

                    if let Some(cand) = aligned_builtin {
                        let mut morphs = Vec::with_capacity(1 + cand.suffix_morphemes.len());
                        let mut stem_m = AnalyzedMorpheme::new(
                            MorphemeRole::Stem,
                            cand.stem_orig_span.clone(),
                            "EXTERNAL_HFSTOL_STEM",
                        )
                        .with_lemma(parsed.lemma);
                        if let Some(pos) = parsed.upos.or(cand.upos) {
                            stem_m = stem_m.with_upos(pos);
                        }
                        morphs.push(stem_m);
                        morphs.extend(cand.suffix_morphemes.iter().cloned());
                        word = word.with_morphemes(morphs);
                    } else {
                        let mut stem_m = AnalyzedMorpheme::new(
                            MorphemeRole::Stem,
                            word_span,
                            "EXTERNAL_HFSTOL_STEM",
                        )
                        .with_lemma(parsed.lemma);
                        if let Some(pos) = parsed.upos {
                            stem_m = stem_m.with_upos(pos);
                        }
                        stem_m.feats.clone_from(&parsed.feats);
                        word = word.with_morphemes(vec![stem_m]);
                    }
                    return Ok(Some(word));
                }
            }
        }

        let Some(best) = self
            .search_builtin_candidates(chunk_text, word_span.clone(), lookup_word)?
            .into_iter()
            .next()
        else {
            return Ok(None);
        };

        let mut word = AnalyzedWord::new(word_span, best.rule_tag).with_lemma(best.lemma.clone());
        if let Some(pos) = best.upos {
            word = word.with_upos(pos);
        }
        word.feats.clone_from(&best.feats);

        let mut morphs = Vec::with_capacity(1 + best.suffix_morphemes.len());
        let mut stem_m =
            AnalyzedMorpheme::new(MorphemeRole::Stem, best.stem_orig_span, best.rule_tag)
                .with_lemma(best.lemma);
        if let Some(pos) = best.upos {
            stem_m = stem_m.with_upos(pos);
        }
        morphs.push(stem_m);
        morphs.extend(best.suffix_morphemes);
        word = word.with_morphemes(morphs);

        Ok(Some(word))
    }

    /// Convenience wrapper analyzing `chunk_text[word_span]` using its exact surface characters.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::analyze_word_with_lookup`] errors.
    pub fn analyze_word(
        &self,
        chunk_text: &str,
        word_span: Range<usize>,
    ) -> Result<Option<AnalyzedWord>> {
        validate_non_empty_utf8_range(chunk_text, &word_span, "morphotactic word_span")?;
        let surface = &chunk_text[word_span.clone()];
        self.analyze_word_with_lookup(chunk_text, word_span, surface)
    }
}

// ---------------------------------------------------------------------------
// Sub-Engine B4: SandhiAgglutinativeEngine & Atomic Vowel-Coalescence Projector
// ---------------------------------------------------------------------------

/// Surface detachability of a reverse-sandhi or morphophonemic affix junction during Stage 3
/// [`SegmentationGranularity`] projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SandhiBoundaryKind {
    /// Junction aligns with a clean UTF-8 base-character boundary and may split into independent
    /// surface tokens when licensed by the active [`SegmentationGranularity`].
    Splittable,
    /// Junction fuses two morphemes inside a single abugida akshara or dependent vowel sign
    /// (for example Sanskrit `"चेति"` = `"च"` + `"इति"`), requiring atomic single-span preservation
    /// with decomposed `lemma`, UD `feats`, and `sub_morphemes` metadata.
    FusedAtomic,
}

/// Lexical stem or root entry indexed inside [`SandhiAgglutinativeEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandhiStemEntry {
    /// Surface stem string matched in target Indic UTF-8 script.
    pub surface_stem: Box<str>,
    /// Canonical dictionary lemma emitted when this stem matches.
    pub lemma: Box<str>,
    /// Optional Universal Dependencies coarse part-of-speech tag.
    pub upos: Option<Pos>,
    /// Bitmask of inflectional paradigm and sandhi categories licensed by this stem.
    pub category_mask: u32,
    /// Bitmask of morphophonemic stem properties.
    pub phon_flags: u32,
    /// Fixed-point integer base cost (`0` by default; lower values rank higher).
    pub base_cost: i64,
    /// When `true`, marks a bound oblique or combining stem that requires at least one suffix.
    pub is_bound: bool,
    /// Inherent morphological features contributed by this stem entry.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Static diagnostic identifier of the lexicon source.
    pub rule_tag: &'static str,
}

impl SandhiStemEntry {
    /// Creates a [`SandhiStemEntry`] with default category mask (`1`) and zero cost.
    #[must_use]
    pub fn new(
        surface_stem: impl Into<Box<str>>,
        lemma: impl Into<Box<str>>,
        rule_tag: &'static str,
    ) -> Self {
        Self {
            surface_stem: surface_stem.into(),
            lemma: lemma.into(),
            upos: None,
            category_mask: 1,
            phon_flags: 0,
            base_cost: 0,
            is_bound: false,
            feats: BTreeMap::new(),
            rule_tag,
        }
    }

    /// Sets the Universal Dependencies coarse part-of-speech tag.
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }

    /// Sets the inflectional/sandhi paradigm category bitmask.
    #[must_use]
    pub const fn with_category_mask(mut self, category_mask: u32) -> Self {
        self.category_mask = category_mask;
        self
    }

    /// Sets the morphophonemic property bitmask.
    #[must_use]
    pub const fn with_phon_flags(mut self, phon_flags: u32) -> Self {
        self.phon_flags = phon_flags;
        self
    }

    /// Overrides the fixed-point `i64` base cost.
    #[must_use]
    pub const fn with_base_cost(mut self, base_cost: i64) -> Self {
        self.base_cost = base_cost;
        self
    }

    /// Marks whether this stem is a bound oblique stem requiring at least one suffix.
    #[must_use]
    pub const fn with_bound(mut self, is_bound: bool) -> Self {
        self.is_bound = is_bound;
        self
    }

    /// Inserts an inherent morphological feature `key=value` pair.
    #[must_use]
    pub fn with_feat(mut self, key: impl Into<Box<str>>, value: impl Into<Box<str>>) -> Self {
        self.feats.insert(key.into(), value.into());
        self
    }
}

/// Post-stem agglutinative inflectional suffix or discourse enclitic transition rule evaluated by
/// [`SandhiAgglutinativeEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandhiAffixRule {
    /// Morphotactic slot index (outer enclitics carry larger values than inner case/plural/tense slots).
    pub slot: u16,
    /// When `true`, allows another affix in the same `slot` to strip sequentially.
    pub allow_same_slot: bool,
    /// Non-empty surface suffix stripped from the right edge of the working stem.
    pub surface_suffix: Box<str>,
    /// Number of trailing Unicode scalars on the remaining stem replaced by [`Self::stem_restoration`].
    pub stem_drop_chars: usize,
    /// Stem-final allomorph restoration characters substituted during inner lookup.
    pub stem_restoration: Box<str>,
    /// Minimum Unicode scalar count required in the restored stem after stripping.
    pub min_stem_chars: usize,
    /// Structural [`MorphemeRole`] (`Suffix` or `Enclitic`) governing Stage 3 detachment.
    pub role: MorphemeRole,
    /// Whether this affix boundary is [`SandhiBoundaryKind::Splittable`] or [`SandhiBoundaryKind::FusedAtomic`].
    pub boundary_kind: SandhiBoundaryKind,
    /// Optional canonical lemma recorded for this suffix or detached enclitic.
    pub canonical_lemma: Option<Box<str>>,
    /// Optional normalized surface override (`NORM`) when detached as an independent token.
    pub norm_override: Option<Box<str>>,
    /// Bitmask requiring `(stem.category_mask & required_category_mask) != 0`.
    pub required_category_mask: u32,
    /// Bitmask requiring `(stem.phon_flags & required_phon_mask) == required_phon_mask`.
    pub required_phon_mask: u32,
    /// Bitmask requiring `(stem.phon_flags & forbidden_phon_mask) == 0` at direct stem contact.
    pub forbidden_phon_mask: u32,
    /// Morphological feature `key=value` annotations contributed by this affix.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Fixed-point `i64` transition cost added when this affix is stripped (default `1_000`).
    pub cost: i64,
    /// Static diagnostic identifier of this affix rule.
    pub rule_tag: &'static str,
}

impl SandhiAffixRule {
    /// Creates a [`SandhiAffixRule`] at `slot` stripping `surface_suffix` with `role`.
    #[must_use]
    pub fn new(
        slot: u16,
        surface_suffix: impl Into<Box<str>>,
        role: MorphemeRole,
        required_category_mask: u32,
        rule_tag: &'static str,
    ) -> Self {
        let suffix_box: Box<str> = surface_suffix.into();
        let default_boundary = if suffix_box
            .chars()
            .next()
            .is_some_and(|c| is_combining_mark(c) || is_inline_joiner(c))
        {
            SandhiBoundaryKind::FusedAtomic
        } else {
            SandhiBoundaryKind::Splittable
        };
        Self {
            slot,
            allow_same_slot: false,
            surface_suffix: suffix_box,
            stem_drop_chars: 0,
            stem_restoration: Box::from(""),
            min_stem_chars: 1,
            role,
            boundary_kind: default_boundary,
            canonical_lemma: None,
            norm_override: None,
            required_category_mask,
            required_phon_mask: 0,
            forbidden_phon_mask: 0,
            feats: BTreeMap::new(),
            cost: 1_000,
            rule_tag,
        }
    }

    /// Configures stem-final allomorph restoration (`stem_drop_chars` trailing scalars replaced by
    /// `stem_restoration` during inner stem lookup).
    #[must_use]
    pub fn with_allomorph(
        mut self,
        stem_drop_chars: usize,
        stem_restoration: impl Into<Box<str>>,
    ) -> Self {
        self.stem_drop_chars = stem_drop_chars;
        self.stem_restoration = stem_restoration.into();
        self
    }

    /// Allows recursive stacking within the same morphotactic `slot`.
    #[must_use]
    pub const fn with_allow_same_slot(mut self, allow: bool) -> Self {
        self.allow_same_slot = allow;
        self
    }

    /// Overrides the minimum Unicode scalar count required in the restored stem.
    #[must_use]
    pub const fn with_min_stem_chars(mut self, min_stem_chars: usize) -> Self {
        self.min_stem_chars = min_stem_chars;
        self
    }

    /// Overrides the [`SandhiBoundaryKind`] of this affix junction.
    #[must_use]
    pub const fn with_boundary_kind(mut self, boundary_kind: SandhiBoundaryKind) -> Self {
        self.boundary_kind = boundary_kind;
        self
    }

    /// Sets the canonical lemma recorded for this suffix or detached enclitic.
    #[must_use]
    pub fn with_canonical_lemma(mut self, lemma: impl Into<Box<str>>) -> Self {
        self.canonical_lemma = Some(lemma.into());
        self
    }

    /// Sets an optional `NORM` override for detached enclitic/suffix projection.
    #[must_use]
    pub fn with_norm_override(mut self, norm_override: impl Into<Box<str>>) -> Self {
        self.norm_override = Some(norm_override.into());
        self
    }

    /// Sets required and forbidden `phon_flags` masks verified against matched stems.
    #[must_use]
    pub const fn with_phon_constraints(
        mut self,
        required_phon_mask: u32,
        forbidden_phon_mask: u32,
    ) -> Self {
        self.required_phon_mask = required_phon_mask;
        self.forbidden_phon_mask = forbidden_phon_mask;
        self
    }

    /// Inserts a morphological feature `key=value` pair contributed by this affix.
    #[must_use]
    pub fn with_feat(mut self, key: impl Into<Box<str>>, value: impl Into<Box<str>>) -> Self {
        self.feats.insert(key.into(), value.into());
        self
    }

    /// Overrides the fixed-point `i64` transition cost.
    #[must_use]
    pub const fn with_cost(mut self, cost: i64) -> Self {
        self.cost = cost;
        self
    }
}

/// Reverse-sandhi boundary transition rule decomposing a surface junction into restored left and
/// right constituents inside [`SandhiAgglutinativeEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandhiRewriteRule {
    /// Non-empty surface junction substring matched inside a working word (for example `"े"`, `"ोऽ"`, `"स्ते"`).
    pub surface_pattern: Box<str>,
    /// Number of leading Unicode scalars of [`Self::surface_pattern`] assigned to the left
    /// constituent's surface span when [`Self::boundary_kind`] is [`SandhiBoundaryKind::Splittable`].
    pub left_surface_chars: usize,
    /// Suffix appended to the slice preceding [`Self::surface_pattern`] to restore the left constituent.
    pub left_restoration: Box<str>,
    /// Prefix prepended to the slice following [`Self::surface_pattern`] to restore the right constituent.
    pub right_restoration: Box<str>,
    /// Whether the surface junction can split cleanly ([`SandhiBoundaryKind::Splittable`]) or
    /// coalesces inside a single akshara/matra ([`SandhiBoundaryKind::FusedAtomic`]).
    pub boundary_kind: SandhiBoundaryKind,
    /// When `true` (default), [`SandhiBoundaryKind::Splittable`] detaches in both `CliticSplit`
    /// and `MorphemeSplit`; when `false` (for lexical stem-stem compounds), detaches only in `MorphemeSplit`.
    pub split_in_clitic_mode: bool,
    /// Required category bitmask on the resolved left constituent.
    pub left_category_mask: u32,
    /// Required category bitmask on the resolved right constituent.
    pub right_category_mask: u32,
    /// Minimum Unicode scalar length of the restored left constituent.
    pub min_left_chars: usize,
    /// Minimum Unicode scalar length of the restored right constituent.
    pub min_right_chars: usize,
    /// Fixed-point `i64` sandhi transition cost (default `2_000`).
    pub cost: i64,
    /// Static diagnostic identifier of this sandhi rule.
    pub rule_tag: &'static str,
}

impl SandhiRewriteRule {
    /// Creates a [`SandhiRewriteRule`] matching `surface_pattern` and restoring
    /// `(left_restoration, right_restoration)` with `boundary_kind`.
    #[must_use]
    pub fn new(
        surface_pattern: impl Into<Box<str>>,
        left_surface_chars: usize,
        left_restoration: impl Into<Box<str>>,
        right_restoration: impl Into<Box<str>>,
        boundary_kind: SandhiBoundaryKind,
        rule_tag: &'static str,
    ) -> Self {
        Self {
            surface_pattern: surface_pattern.into(),
            left_surface_chars,
            left_restoration: left_restoration.into(),
            right_restoration: right_restoration.into(),
            boundary_kind,
            split_in_clitic_mode: true,
            left_category_mask: u32::MAX,
            right_category_mask: u32::MAX,
            min_left_chars: 1,
            min_right_chars: 1,
            cost: 2_000,
            rule_tag,
        }
    }

    /// Configures whether a [`SandhiBoundaryKind::Splittable`] junction detaches in `CliticSplit`
    /// (`true`, inter-word sandhi) or only in `MorphemeSplit` (`false`, lexical compound sandhi).
    #[must_use]
    pub const fn with_split_in_clitic_mode(mut self, split_in_clitic_mode: bool) -> Self {
        self.split_in_clitic_mode = split_in_clitic_mode;
        self
    }

    /// Restricts left and right constituent category bitmasks.
    #[must_use]
    pub const fn with_category_masks(
        mut self,
        left_category_mask: u32,
        right_category_mask: u32,
    ) -> Self {
        self.left_category_mask = left_category_mask;
        self.right_category_mask = right_category_mask;
        self
    }

    /// Overrides the minimum restored character lengths for left and right constituents.
    #[must_use]
    pub const fn with_min_chars(mut self, min_left_chars: usize, min_right_chars: usize) -> Self {
        self.min_left_chars = min_left_chars;
        self.min_right_chars = min_right_chars;
        self
    }

    /// Overrides the fixed-point `i64` sandhi transition cost.
    #[must_use]
    pub const fn with_cost(mut self, cost: i64) -> Self {
        self.cost = cost;
        self
    }
}

/// Candidate stem hypothesis synthesized by a [`SandhiOovGuesser`] after stripping at least one
/// licensed inflectional suffix or enclitic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandhiOovCandidate {
    /// Hypothesized canonical dictionary lemma.
    pub lemma: Box<str>,
    /// Optional coarse Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Category bitmask assigned to the guessed stem.
    pub category_mask: u32,
    /// Fixed-point `i64` OOV penalty cost (must exceed dictionary stem base costs so verified
    /// lexical roots always outrank guessed stems).
    pub cost_penalty: i64,
    /// Static diagnostic identifier of the guesser pattern.
    pub rule_tag: &'static str,
}

/// Deterministic phonological ending OOV stem guesser hook invoked by [`SandhiAgglutinativeEngine`]
/// when an inflected word's stripped stem is absent from the core dictionary.
pub trait SandhiOovGuesser: fmt::Debug + Send + Sync {
    /// Returns zero or more [`SandhiOovCandidate`] hypotheses for `candidate_stem` satisfying
    /// `required_category_mask`.
    fn guess_stems(
        &self,
        candidate_stem: &str,
        required_category_mask: u32,
    ) -> Vec<SandhiOovCandidate>;
}

/// Phonological stem-ending criterion used by [`SuffixEndingGuesserRule`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndingMatchKind {
    /// Stem ends with the exact UTF-8 suffix string (for example Kannada `"-ಇ"`, `"-ಉ"`, `"-ಎ"`, `"್"`).
    ExactSuffix(Box<str>),
    /// Stem ends with an inherent-vowel abugida base consonant inside `start_cp..=end_cp`
    /// (for example Kannada `0x0C95..=0x0CB9` carrying inherent `-ಅ`).
    InherentBaseConsonantRange(u32, u32),
}

/// Declarative stem-ending pattern inside [`PhonologicalSuffixGuesser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuffixEndingGuesserRule {
    /// Phonological stem-final match criterion.
    pub matcher: EndingMatchKind,
    /// Minimum Unicode scalar count required in the candidate stem.
    pub min_stem_chars: usize,
    /// Number of trailing Unicode scalars dropped from the stem when forming its base `lemma`.
    pub lemma_drop_chars: usize,
    /// Characters appended after dropping `lemma_drop_chars` when forming the base `lemma`.
    pub lemma_restoration: Box<str>,
    /// Optional coarse Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Paradigm category bitmask licensed by this ending class.
    pub category_mask: u32,
    /// Fixed-point `i64` OOV penalty cost (default `25_000`).
    pub cost_penalty: i64,
    /// Static diagnostic identifier of this guesser rule.
    pub rule_tag: &'static str,
}

impl SuffixEndingGuesserRule {
    /// Creates an exact-suffix [`SuffixEndingGuesserRule`].
    #[must_use]
    pub fn exact_suffix(
        suffix: impl Into<Box<str>>,
        min_stem_chars: usize,
        category_mask: u32,
        rule_tag: &'static str,
    ) -> Self {
        Self {
            matcher: EndingMatchKind::ExactSuffix(suffix.into()),
            min_stem_chars,
            lemma_drop_chars: 0,
            lemma_restoration: Box::from(""),
            upos: None,
            category_mask,
            cost_penalty: 25_000,
            rule_tag,
        }
    }

    /// Creates an inherent-vowel base-consonant range [`SuffixEndingGuesserRule`].
    #[must_use]
    pub fn inherent_consonant_range(
        start_cp: u32,
        end_cp: u32,
        min_stem_chars: usize,
        category_mask: u32,
        rule_tag: &'static str,
    ) -> Self {
        Self {
            matcher: EndingMatchKind::InherentBaseConsonantRange(start_cp, end_cp),
            min_stem_chars,
            lemma_drop_chars: 0,
            lemma_restoration: Box::from(""),
            upos: None,
            category_mask,
            cost_penalty: 25_000,
            rule_tag,
        }
    }

    /// Configures trailing lemma restoration (`lemma_drop_chars` replaced by `lemma_restoration`).
    #[must_use]
    pub fn with_lemma_restoration(
        mut self,
        lemma_drop_chars: usize,
        lemma_restoration: impl Into<Box<str>>,
    ) -> Self {
        self.lemma_drop_chars = lemma_drop_chars;
        self.lemma_restoration = lemma_restoration.into();
        self
    }

    /// Sets the coarse Universal Dependencies part-of-speech tag.
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }

    /// Overrides the fixed-point `i64` OOV penalty cost.
    #[must_use]
    pub const fn with_cost_penalty(mut self, cost_penalty: i64) -> Self {
        self.cost_penalty = cost_penalty;
        self
    }
}

/// Table-driven [`SandhiOovGuesser`] classifying unseen stems by their final phonological ending.
#[derive(Debug, Clone)]
pub struct PhonologicalSuffixGuesser {
    rules: Arc<[SuffixEndingGuesserRule]>,
}

impl PhonologicalSuffixGuesser {
    /// Constructs a [`PhonologicalSuffixGuesser`] from ordered [`SuffixEndingGuesserRule`] entries.
    #[must_use]
    pub fn new(rules: Vec<SuffixEndingGuesserRule>) -> Self {
        Self {
            rules: Arc::from(rules),
        }
    }

    /// Returns the configured [`SuffixEndingGuesserRule`] slice.
    #[must_use]
    pub fn rules(&self) -> &[SuffixEndingGuesserRule] {
        &self.rules
    }
}

impl SandhiOovGuesser for PhonologicalSuffixGuesser {
    fn guess_stems(
        &self,
        candidate_stem: &str,
        required_category_mask: u32,
    ) -> Vec<SandhiOovCandidate> {
        let chars: Vec<char> = candidate_stem.chars().collect();
        let Some(&last_ch) = chars.last() else {
            return Vec::new();
        };

        let mut out = Vec::new();
        for rule in self.rules.iter() {
            if (rule.category_mask & required_category_mask) == 0
                || chars.len() < rule.min_stem_chars
                || chars.len() < rule.lemma_drop_chars
            {
                continue;
            }
            let matched = match &rule.matcher {
                EndingMatchKind::ExactSuffix(sfx) => candidate_stem.ends_with(sfx.as_ref()),
                EndingMatchKind::InherentBaseConsonantRange(lo, hi) => {
                    let cp = u32::from(last_ch);
                    cp >= *lo && cp <= *hi
                }
            };
            if !matched {
                continue;
            }

            let keep = chars.len() - rule.lemma_drop_chars;
            let mut lemma =
                String::with_capacity(candidate_stem.len() + rule.lemma_restoration.len());
            for &ch in &chars[..keep] {
                lemma.push(ch);
            }
            lemma.push_str(&rule.lemma_restoration);
            if lemma.is_empty() {
                continue;
            }

            out.push(SandhiOovCandidate {
                lemma: lemma.into_boxed_str(),
                upos: rule.upos,
                category_mask: rule.category_mask,
                cost_penalty: rule.cost_penalty,
                rule_tag: rule.rule_tag,
            });
        }
        out
    }
}

/// Decomposed constituent morpheme inside a [`SandhiAnalysisCandidate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandhiConstituent {
    /// Structural [`MorphemeRole`] (`Stem`, `Suffix`, `Enclitic`, `Proclitic`, etc.).
    pub role: MorphemeRole,
    /// Half-open UTF-8 byte range (`start..end`) in `view.as_str()` (may be zero-length at word
    /// tail only when fused onto a shared final vowel sign).
    pub norm_span: Range<usize>,
    /// Boundary detachability between the preceding constituent and this constituent.
    pub boundary_from_prev: SandhiBoundaryKind,
    /// Whether a [`SandhiBoundaryKind::Splittable`] boundary detaches in `CliticSplit` (`true`)
    /// or only in `MorphemeSplit` (`false`).
    pub detach_in_clitic_split: bool,
    /// Canonical base lemma or morpheme gloss.
    pub lemma: Option<Box<str>>,
    /// Optional normalized surface string (`NORM`) when detached as an independent token.
    pub norm_form: Option<Box<str>>,
    /// Optional coarse Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Morphological feature `key=value` annotations contributed by this constituent.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Static diagnostic identifier of the rule or stem entry that produced this constituent.
    pub rule_tag: &'static str,
}

impl SandhiConstituent {
    #[must_use]
    const fn can_detach_from_prev(&self, granularity: SegmentationGranularity) -> bool {
        if matches!(self.boundary_from_prev, SandhiBoundaryKind::FusedAtomic) {
            return false;
        }
        match granularity {
            SegmentationGranularity::WordWithMorph => false,
            SegmentationGranularity::CliticSplit => self.detach_in_clitic_split,
            SegmentationGranularity::MorphemeSplit => true,
        }
    }
}

/// Ranked reverse-sandhi and agglutinative decomposition produced by [`SandhiAgglutinativeEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandhiAnalysisCandidate {
    /// Cumulative fixed-point `i64` cost across all matched stems, affixes, sandhi rules, and OOV penalties.
    pub total_cost: i64,
    /// Total number of constituent morpheme pieces (`1..=max_decomp_depth`).
    pub piece_count: usize,
    /// UTF-8 byte length of the leftmost resolved stem (used in deterministic tie-breaking).
    pub leftmost_stem_bytes: usize,
    /// Normalized canonical lemma sequence across constituents (used in deterministic tie-breaking).
    pub lemma_sequence: Vec<Box<str>>,
    /// Left-to-right ordered constituent morphemes covering the normalized word span.
    pub constituents: Vec<SandhiConstituent>,
    /// Primary diagnostic rule tag.
    pub rule_tag: &'static str,
}

fn compare_sandhi_candidates(a: &SandhiAnalysisCandidate, b: &SandhiAnalysisCandidate) -> Ordering {
    // Total-order tie-break (DQ-96):
    // 1. Cumulative fixed-point i64 cost ascending
    // 2. Fewest decomposed pieces ascending
    // 3. Longest leftmost stem UTF-8 byte length descending
    // 4. Normalized lemma sequence lexicographic ascending
    // 5. Rule tag ascending
    a.total_cost
        .cmp(&b.total_cost)
        .then_with(|| a.piece_count.cmp(&b.piece_count))
        .then_with(|| b.leftmost_stem_bytes.cmp(&a.leftmost_stem_bytes))
        .then_with(|| a.lemma_sequence.cmp(&b.lemma_sequence))
        .then_with(|| a.rule_tag.cmp(b.rule_tag))
}

#[derive(Clone)]
struct SingleUnitResolution {
    cost: i64,
    leftmost_stem_bytes: usize,
    constituents: Vec<SandhiConstituent>,
    lemmas: Vec<Box<str>>,
    rule_tag: &'static str,
}

/// Sub-Engine B4 uniting [`SafeDoubleArrayTrie`] stem lookup, right-to-left agglutinative affix
/// stripping, bounded reverse-sandhi junction decomposition, optional [`SandhiOovGuesser`]
/// inference, and [`BoundedResourceLoader`] external user stem / `.hfstol` overrides.
#[derive(Debug, Clone)]
pub struct SandhiAgglutinativeEngine {
    lang_code: &'static str,
    stem_trie: SafeDoubleArrayTrie,
    stem_groups: Arc<[Box<[SandhiStemEntry]>]>,
    user_stem_trie: SafeDoubleArrayTrie,
    user_stem_groups: Arc<[Box<[SandhiStemEntry]>]>,
    affix_rules: Arc<[SandhiAffixRule]>,
    sandhi_rules: Arc<[SandhiRewriteRule]>,
    sandhi_buckets: Arc<BTreeMap<char, Box<[usize]>>>,
    oov_guesser: Option<Arc<dyn SandhiOovGuesser>>,
    enable_oov_guesser: bool,
    external_fst: Option<(FstRuntime, FstAnalysisFormat)>,
    max_decomp_depth: usize,
    max_branch_candidates: usize,
}

impl SandhiAgglutinativeEngine {
    /// Compiles a [`SandhiAgglutinativeEngine`] for `lang_code` from immutable `stems`,
    /// `affix_rules`, and `sandhi_rules`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any stem has an empty `surface_stem` or `lemma`,
    /// if any affix rule has an empty `surface_suffix` or non-suffix/enclitic role, or if any
    /// sandhi rule has an empty `surface_pattern` or `left_surface_chars` exceeding its pattern
    /// character length.
    pub fn new(
        lang_code: &'static str,
        stems: Vec<SandhiStemEntry>,
        mut affix_rules: Vec<SandhiAffixRule>,
        mut sandhi_rules: Vec<SandhiRewriteRule>,
    ) -> Result<Self> {
        let (stem_trie, stem_groups) = compile_sandhi_stem_trie(lang_code, stems)?;

        for (idx, rule) in affix_rules.iter().enumerate() {
            if rule.surface_suffix.is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "SandhiAffixRule[{idx}] in '{lang_code}' must have a non-empty surface_suffix"
                )));
            }
            if !matches!(rule.role, MorphemeRole::Suffix | MorphemeRole::Enclitic) {
                return Err(SpacyError::InvalidInput(format!(
                    "SandhiAffixRule[{idx}] in '{lang_code}' must use Suffix or Enclitic role"
                )));
            }
        }

        // Deterministic evaluation order: outer slots first, longest suffix first, lowest cost, then rule_tag.
        affix_rules.sort_by(|a, b| {
            b.slot
                .cmp(&a.slot)
                .then_with(|| b.surface_suffix.len().cmp(&a.surface_suffix.len()))
                .then_with(|| a.cost.cmp(&b.cost))
                .then_with(|| a.surface_suffix.cmp(&b.surface_suffix))
                .then_with(|| a.rule_tag.cmp(b.rule_tag))
        });

        for (idx, rule) in sandhi_rules.iter().enumerate() {
            let pat_chars = rule.surface_pattern.chars().count();
            if pat_chars == 0 {
                return Err(SpacyError::InvalidInput(format!(
                    "SandhiRewriteRule[{idx}] in '{lang_code}' must have a non-empty surface_pattern"
                )));
            }
            if rule.left_surface_chars > pat_chars {
                return Err(SpacyError::InvalidInput(format!(
                    "SandhiRewriteRule[{idx}] in '{lang_code}' left_surface_chars ({}) exceeds surface_pattern char count ({pat_chars})",
                    rule.left_surface_chars
                )));
            }
        }

        // Deterministic sandhi rule ordering: lowest cost first, longest junction pattern first, then restorations.
        sandhi_rules.sort_by(|a, b| {
            a.cost
                .cmp(&b.cost)
                .then_with(|| b.surface_pattern.len().cmp(&a.surface_pattern.len()))
                .then_with(|| a.surface_pattern.cmp(&b.surface_pattern))
                .then_with(|| a.left_restoration.cmp(&b.left_restoration))
                .then_with(|| a.right_restoration.cmp(&b.right_restoration))
                .then_with(|| a.rule_tag.cmp(b.rule_tag))
        });

        let mut raw_buckets: BTreeMap<char, Vec<usize>> = BTreeMap::new();
        for (idx, rule) in sandhi_rules.iter().enumerate() {
            if let Some(first_ch) = rule.surface_pattern.chars().next() {
                raw_buckets.entry(first_ch).or_default().push(idx);
            }
        }
        let buckets: BTreeMap<char, Box<[usize]>> = raw_buckets
            .into_iter()
            .map(|(ch, vec)| (ch, vec.into_boxed_slice()))
            .collect();

        Ok(Self {
            lang_code,
            stem_trie,
            stem_groups,
            user_stem_trie: SafeDoubleArrayTrie::empty(),
            user_stem_groups: Arc::from([]),
            affix_rules: Arc::from(affix_rules),
            sandhi_rules: Arc::from(sandhi_rules),
            sandhi_buckets: Arc::new(buckets),
            oov_guesser: None,
            enable_oov_guesser: false,
            external_fst: None,
            max_decomp_depth: DEFAULT_MAX_SANDHI_DECOMP_DEPTH,
            max_branch_candidates: DEFAULT_MAX_SANDHI_BRANCH_CANDIDATES,
        })
    }

    /// Overrides the maximum decomposition depth per word (default `6`).
    #[must_use]
    pub const fn with_max_decomp_depth(mut self, max_decomp_depth: usize) -> Self {
        self.max_decomp_depth = max_decomp_depth;
        self
    }

    /// Overrides the maximum candidate branches explored per search stage (default `64`).
    #[must_use]
    pub const fn with_max_branch_candidates(mut self, max_branch_candidates: usize) -> Self {
        self.max_branch_candidates = max_branch_candidates;
        self
    }

    /// Attaches a phonological [`SandhiOovGuesser`] and enables OOV stem inference.
    #[must_use]
    pub fn with_oov_guesser(mut self, guesser: Arc<dyn SandhiOovGuesser>) -> Self {
        self.oov_guesser = Some(guesser);
        self.enable_oov_guesser = true;
        self
    }

    /// Enables or disables an attached [`SandhiOovGuesser`].
    #[must_use]
    pub const fn with_enable_oov_guesser(mut self, enable: bool) -> Self {
        self.enable_oov_guesser = enable;
        self
    }

    /// Attaches in-memory user stem entries overlaid ahead of the core stem dictionary.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any user stem has an empty `surface_stem` or `lemma`.
    pub fn with_user_stems(mut self, user_stems: Vec<SandhiStemEntry>) -> Result<Self> {
        let (trie, groups) = compile_sandhi_stem_trie(self.lang_code, user_stems)?;
        self.user_stem_trie = trie;
        self.user_stem_groups = groups;
        Ok(self)
    }

    /// Streams and parses tab-separated UTF-8 user stems (`surface[\tlemma[\tupos[\tcategory_mask]]]`)
    /// from `reader` under [`BoundedResourceLoader`] byte and entry limits.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] on stream read failure or [`SpacyError::InvalidInput`] if resource
    /// byte caps, entry caps, or column formats are violated.
    pub fn with_user_stems_reader<R: Read>(
        self,
        reader: R,
        limits: &SegmenterLimits,
    ) -> Result<Self> {
        let loader = BoundedResourceLoader::new(*limits);
        let bytes = loader.read_bytes_from_reader(reader)?;
        let text = std::str::from_utf8(&bytes).map_err(|e| {
            SpacyError::InvalidInput(format!(
                "external user stem lexicon for '{}' is not valid UTF-8: {e}",
                self.lang_code
            ))
        })?;
        let parsed = parse_user_sandhi_stems_tsv(self.lang_code, text, limits)?;
        self.with_user_stems(parsed)
    }

    /// Loads and parses a tab-separated UTF-8 user stem lexicon file from `path` under `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] if `path` cannot be read or [`SpacyError::InvalidInput`] if
    /// `limits` byte/entry bounds or UTF-8/TSV rules are violated.
    pub fn with_user_stems_file(
        self,
        path: impl AsRef<Path>,
        limits: &SegmenterLimits,
    ) -> Result<Self> {
        let loader = BoundedResourceLoader::new(*limits);
        let bytes = loader.read_file_bytes(path)?;
        let text = std::str::from_utf8(&bytes).map_err(|e| {
            SpacyError::InvalidInput(format!(
                "external user stem lexicon for '{}' is not valid UTF-8: {e}",
                self.lang_code
            ))
        })?;
        let parsed = parse_user_sandhi_stems_tsv(self.lang_code, text, limits)?;
        self.with_user_stems(parsed)
    }

    /// Attaches a pre-loaded external `.hfstol` [`FstRuntime`] and its [`FstAnalysisFormat`].
    #[must_use]
    pub fn with_external_fst(mut self, fst: FstRuntime, format: FstAnalysisFormat) -> Self {
        self.external_fst = Some((fst, format));
        self
    }

    /// Streams and attaches an external `.hfstol` transducer from `reader` under `limits`.
    ///
    /// # Errors
    ///
    /// Propagates [`FstRuntime::from_hfstol_reader`] errors.
    pub fn with_external_hfstol_reader<R: Read>(
        mut self,
        reader: R,
        format: FstAnalysisFormat,
        limits: &SegmenterLimits,
    ) -> Result<Self> {
        let fst = FstRuntime::from_hfstol_reader(reader, limits)?;
        self.external_fst = Some((fst, format));
        Ok(self)
    }

    /// Loads and attaches an external `.hfstol` transducer from `path` under `limits`.
    ///
    /// # Errors
    ///
    /// Propagates [`FstRuntime::from_hfstol_file`] errors.
    pub fn with_external_hfstol_file(
        mut self,
        path: impl AsRef<Path>,
        format: FstAnalysisFormat,
        limits: &SegmenterLimits,
    ) -> Result<Self> {
        let fst = FstRuntime::from_hfstol_file(path, limits)?;
        self.external_fst = Some((fst, format));
        Ok(self)
    }

    /// Returns the canonical ISO language code of this engine.
    #[must_use]
    pub const fn lang_code(&self) -> &'static str {
        self.lang_code
    }

    /// Returns the maximum decomposition depth permitted per word.
    #[must_use]
    pub const fn max_decomp_depth(&self) -> usize {
        self.max_decomp_depth
    }

    /// Returns the maximum candidate branches explored per search stage.
    #[must_use]
    pub const fn max_branch_candidates(&self) -> usize {
        self.max_branch_candidates
    }

    /// Returns `true` when an external `.hfstol` [`FstRuntime`] is attached.
    #[must_use]
    pub const fn has_external_fst(&self) -> bool {
        self.external_fst.is_some()
    }

    /// Borrows the attached external `.hfstol` [`FstRuntime`], if present.
    #[must_use]
    pub fn external_fst(&self) -> Option<&FstRuntime> {
        self.external_fst.as_ref().map(|(fst, _)| fst)
    }

    /// Returns `true` when an [`SandhiOovGuesser`] is attached and enabled.
    #[must_use]
    pub fn is_oov_guesser_enabled(&self) -> bool {
        self.enable_oov_guesser && self.oov_guesser.is_some()
    }

    /// Looks up core dictionary [`SandhiStemEntry`] records matching `stem` exactly.
    #[must_use]
    pub fn lookup_stems(&self, stem: &str) -> &[SandhiStemEntry] {
        let Some(gid) = self.stem_trie.exact_match(stem) else {
            return &[];
        };
        self.stem_groups.get(gid as usize).map_or(&[], Box::as_ref)
    }

    fn lookup_user_stems(&self, stem: &str) -> &[SandhiStemEntry] {
        let Some(gid) = self.user_stem_trie.exact_match(stem) else {
            return &[];
        };
        self.user_stem_groups
            .get(gid as usize)
            .map_or(&[], Box::as_ref)
    }

    fn collect_matching_stems<'a>(&'a self, stem: &str) -> Vec<&'a SandhiStemEntry> {
        let user = self.lookup_user_stems(stem);
        let core = self.lookup_stems(stem);
        let mut out = Vec::with_capacity(user.len() + core.len());
        out.extend(user.iter());
        out.extend(core.iter());
        out
    }

    /// Explores bounded reverse-sandhi and agglutinative suffix decompositions for
    /// `&view.as_str()[norm_word_span]`, returning all valid [`SandhiAnalysisCandidate`] items
    /// sorted by total-order tie-break rules.
    ///
    /// When an external `.hfstol` [`FstRuntime`] is attached and produces a valid analysis, its
    /// highest-ranked transduction takes precedence.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `norm_word_span` is empty or misaligned with UTF-8
    /// boundaries in `view.as_str()`, or if an attached external `.hfstol` query exceeds visit bounds.
    pub fn search_candidates(
        &self,
        view: &NormalizedView<'_>,
        norm_word_span: Range<usize>,
    ) -> Result<Vec<SandhiAnalysisCandidate>> {
        let norm_text = view.as_str();
        validate_non_empty_utf8_range(norm_text, &norm_word_span, "sandhi norm_word_span")?;
        let orig_word_span = view.project_to_original(norm_word_span.clone())?;
        let norm_word = &norm_text[norm_word_span.clone()];
        let orig_word = &view.original()[orig_word_span];

        if let Some((ref fst, format)) = self.external_fst {
            let mut hits = fst.lookup_surface(orig_word)?;
            if hits.is_empty() && norm_word != orig_word {
                hits = fst.lookup_surface(norm_word)?;
            }
            for (raw_analysis, weight) in hits {
                let eff_fmt = if matches!(format, FstAnalysisFormat::PlusSeparated)
                    && !raw_analysis.contains('+')
                {
                    FstAnalysisFormat::detect(&raw_analysis)
                } else {
                    format
                };
                if let Some(parsed) = parse_fst_analysis(&raw_analysis, eff_fmt, weight) {
                    let constituent = SandhiConstituent {
                        role: MorphemeRole::Stem,
                        norm_span: norm_word_span.clone(),
                        boundary_from_prev: SandhiBoundaryKind::Splittable,
                        detach_in_clitic_split: false,
                        lemma: Some(parsed.lemma.clone()),
                        norm_form: None,
                        upos: parsed.upos,
                        feats: parsed.feats,
                        rule_tag: "EXTERNAL_HFSTOL",
                    };
                    return Ok(vec![SandhiAnalysisCandidate {
                        total_cost: parsed.weight,
                        piece_count: 1,
                        leftmost_stem_bytes: norm_word.len(),
                        lemma_sequence: vec![parsed.lemma],
                        constituents: vec![constituent],
                        rule_tag: "EXTERNAL_HFSTOL",
                    }]);
                }
            }
        }

        if self.max_decomp_depth == 0 {
            return Ok(Vec::new());
        }

        let init_bounds: Vec<(usize, usize)> = norm_word
            .char_indices()
            .map(|(rel, ch)| {
                let s = norm_word_span.start + rel;
                (s, s + ch.len_utf8())
            })
            .collect();

        let mut candidates: Vec<SandhiAnalysisCandidate> = Vec::new();

        // 1. Direct stem + right-to-left suffix/enclitic analyses of the full word.
        for unit in self.analyze_single_unit(
            norm_word,
            &init_bounds,
            u32::MAX,
            self.max_decomp_depth,
            SandhiBoundaryKind::Splittable,
            false,
        ) {
            candidates.push(SandhiAnalysisCandidate {
                total_cost: unit.cost,
                piece_count: unit.constituents.len(),
                leftmost_stem_bytes: unit.leftmost_stem_bytes,
                lemma_sequence: unit.lemmas,
                constituents: unit.constituents,
                rule_tag: unit.rule_tag,
            });
        }

        if self.max_decomp_depth <= 1
            || self.max_branch_candidates == 0
            || self.sandhi_rules.is_empty()
        {
            candidates.sort_by(compare_sandhi_candidates);
            return Ok(candidates);
        }

        // 2. Bounded multi-constituent reverse-sandhi decomposition search.
        #[derive(Clone)]
        struct SandhiSearchState {
            prefix_constituents: Vec<SandhiConstituent>,
            prefix_lemmas: Vec<Box<str>>,
            leftmost_stem_bytes: usize,
            accum_cost: i64,
            next_boundary: SandhiBoundaryKind,
            next_detach_in_clitic: bool,
            required_right_cat_mask: u32,
            rem_text: String,
            rem_bounds: Vec<(usize, usize)>,
            lead_tag: &'static str,
        }

        let mut queue: VecDeque<SandhiSearchState> = VecDeque::new();
        let mut visited: BTreeSet<(usize, usize, String)> = BTreeSet::new();
        queue.push_back(SandhiSearchState {
            prefix_constituents: Vec::new(),
            prefix_lemmas: Vec::new(),
            leftmost_stem_bytes: 0,
            accum_cost: 0,
            next_boundary: SandhiBoundaryKind::Splittable,
            next_detach_in_clitic: false,
            required_right_cat_mask: u32::MAX,
            rem_text: String::from(norm_word),
            rem_bounds: init_bounds,
            lead_tag: "SANDHI_SPLIT",
        });

        let mut explored_branches = 0usize;

        'sandhi_bfs: while let Some(state) = queue.pop_front() {
            let used_pieces = state.prefix_constituents.len();
            if used_pieces > 0 {
                let remaining_depth = self.max_decomp_depth.saturating_sub(used_pieces);
                if remaining_depth > 0 {
                    for right_unit in self.analyze_single_unit(
                        &state.rem_text,
                        &state.rem_bounds,
                        state.required_right_cat_mask,
                        remaining_depth,
                        state.next_boundary,
                        state.next_detach_in_clitic,
                    ) {
                        let mut full_consts =
                            Vec::with_capacity(used_pieces + right_unit.constituents.len());
                        full_consts.extend_from_slice(&state.prefix_constituents);
                        full_consts.extend(right_unit.constituents);

                        let mut full_lemmas =
                            Vec::with_capacity(state.prefix_lemmas.len() + right_unit.lemmas.len());
                        full_lemmas.extend_from_slice(&state.prefix_lemmas);
                        full_lemmas.extend(right_unit.lemmas);

                        candidates.push(SandhiAnalysisCandidate {
                            total_cost: state.accum_cost.saturating_add(right_unit.cost),
                            piece_count: full_consts.len(),
                            leftmost_stem_bytes: state.leftmost_stem_bytes,
                            lemma_sequence: full_lemmas,
                            constituents: full_consts,
                            rule_tag: state.lead_tag,
                        });
                    }
                }
            }

            if used_pieces + 1 >= self.max_decomp_depth || state.rem_bounds.is_empty() {
                continue;
            }

            let rem_chars: Vec<(usize, char)> = state.rem_text.char_indices().collect();
            for (char_pos, &(byte_pos, ch)) in rem_chars.iter().enumerate() {
                let Some(rule_indices) = self.sandhi_buckets.get(&ch) else {
                    continue;
                };
                let tail_at_pos = &state.rem_text[byte_pos..];

                for &rule_idx in rule_indices.iter() {
                    let rule = &self.sandhi_rules[rule_idx];
                    if !tail_at_pos.starts_with(rule.surface_pattern.as_ref()) {
                        continue;
                    }
                    let pat_char_len = rule.surface_pattern.chars().count();
                    let after_pat_char = char_pos + pat_char_len;
                    if after_pat_char > rem_chars.len() {
                        continue;
                    }
                    let after_pat_byte = byte_pos + rule.surface_pattern.len();

                    // Reconstruct left and right strings.
                    let left_prefix = &state.rem_text[..byte_pos];
                    let right_suffix = &state.rem_text[after_pat_byte..];

                    let mut left_restored =
                        String::with_capacity(left_prefix.len() + rule.left_restoration.len());
                    left_restored.push_str(left_prefix);
                    left_restored.push_str(&rule.left_restoration);

                    let mut right_restored =
                        String::with_capacity(rule.right_restoration.len() + right_suffix.len());
                    right_restored.push_str(&rule.right_restoration);
                    right_restored.push_str(right_suffix);

                    // Guard against empty or self-recursive splits.
                    if left_restored.is_empty()
                        || right_restored.is_empty()
                        || right_restored == state.rem_text
                    {
                        continue;
                    }
                    let left_char_count = left_restored.chars().count();
                    let right_char_count = right_restored.chars().count();
                    if left_char_count < rule.min_left_chars
                        || right_char_count < rule.min_right_chars
                    {
                        continue;
                    }

                    // Build aligned character-to-normalized-byte bounds for left_restored and right_restored.
                    let split_surface_char = char_pos + rule.left_surface_chars;
                    let effective_boundary = if rule.boundary_kind == SandhiBoundaryKind::Splittable
                        && split_surface_char > 0
                        && split_surface_char < state.rem_bounds.len()
                    {
                        SandhiBoundaryKind::Splittable
                    } else {
                        SandhiBoundaryKind::FusedAtomic
                    };

                    let (left_bounds, right_bounds) = match effective_boundary {
                        SandhiBoundaryKind::Splittable => {
                            let left_end_b = state.rem_bounds[split_surface_char - 1].1;
                            let left_start_b = state.rem_bounds[0].0;
                            let mut lb: Vec<(usize, usize)> = state.rem_bounds[..char_pos].to_vec();
                            let left_anchor = if char_pos < split_surface_char {
                                (state.rem_bounds[char_pos].0, left_end_b)
                            } else {
                                (left_end_b, left_end_b)
                            };
                            let l_rest_chars: Vec<char> = rule.left_restoration.chars().collect();
                            if l_rest_chars.is_empty() {
                                if let Some(last) = lb.last_mut() {
                                    last.1 = left_end_b;
                                } else {
                                    lb.push((left_start_b, left_end_b));
                                }
                            } else {
                                for _ in l_rest_chars {
                                    lb.push(left_anchor);
                                }
                            }
                            if lb.len() != left_char_count {
                                continue;
                            }

                            let right_start_b = state.rem_bounds[split_surface_char].0;
                            let right_pat_end_b = if after_pat_char > split_surface_char {
                                state.rem_bounds[after_pat_char - 1].1
                            } else {
                                right_start_b
                            };
                            let mut rb: Vec<(usize, usize)> = Vec::with_capacity(right_char_count);
                            let r_rest_chars: Vec<char> = rule.right_restoration.chars().collect();
                            if r_rest_chars.is_empty() {
                                rb.extend_from_slice(&state.rem_bounds[after_pat_char..]);
                                if let Some(first) = rb.first_mut() {
                                    first.0 = right_start_b;
                                }
                            } else {
                                for _ in r_rest_chars {
                                    rb.push((right_start_b, right_pat_end_b));
                                }
                                rb.extend_from_slice(&state.rem_bounds[after_pat_char..]);
                            }
                            if rb.len() != right_char_count {
                                continue;
                            }
                            (lb, rb)
                        }
                        SandhiBoundaryKind::FusedAtomic => {
                            let fused_end_idx = after_pat_char.saturating_sub(1);
                            let fused_end_b = state.rem_bounds[fused_end_idx].1;
                            let left_start_b = state.rem_bounds[0].0;
                            let mut lb: Vec<(usize, usize)> = state.rem_bounds[..char_pos].to_vec();
                            let left_anchor = (state.rem_bounds[char_pos].0, fused_end_b);
                            let l_rest_chars: Vec<char> = rule.left_restoration.chars().collect();
                            if l_rest_chars.is_empty() {
                                if let Some(last) = lb.last_mut() {
                                    last.1 = fused_end_b;
                                } else {
                                    lb.push((left_start_b, fused_end_b));
                                }
                            } else {
                                for _ in l_rest_chars {
                                    lb.push(left_anchor);
                                }
                            }
                            if lb.len() != left_char_count {
                                continue;
                            }

                            let tail_bounds = &state.rem_bounds[after_pat_char..];
                            let right_anchor = match tail_bounds.first() {
                                Some(&(ts, _)) => (ts, ts),
                                None => (fused_end_b, fused_end_b),
                            };
                            let mut rb: Vec<(usize, usize)> = Vec::with_capacity(right_char_count);
                            for _ in rule.right_restoration.chars() {
                                rb.push(right_anchor);
                            }
                            rb.extend_from_slice(tail_bounds);
                            if rb.len() != right_char_count {
                                continue;
                            }
                            (lb, rb)
                        }
                    };

                    // Verify restored left constituent immediately against dictionary + affix budget.
                    let max_left_pieces = self.max_decomp_depth.saturating_sub(used_pieces + 1);
                    if max_left_pieces == 0 {
                        continue;
                    }
                    let left_units = self.analyze_single_unit(
                        &left_restored,
                        &left_bounds,
                        rule.left_category_mask,
                        max_left_pieces,
                        state.next_boundary,
                        state.next_detach_in_clitic,
                    );
                    let Some(best_left) = left_units.into_iter().next() else {
                        continue;
                    };

                    let next_used = used_pieces + best_left.constituents.len();
                    if next_used >= self.max_decomp_depth {
                        continue;
                    }
                    let right_start_anchor = right_bounds.first().map_or(0, |b| b.0);
                    let visit_key = (next_used, right_start_anchor, right_restored.clone());
                    if !visited.insert(visit_key) {
                        continue;
                    }

                    explored_branches += 1;
                    let mut next_consts = Vec::with_capacity(
                        state.prefix_constituents.len() + best_left.constituents.len(),
                    );
                    next_consts.extend_from_slice(&state.prefix_constituents);
                    next_consts.extend(best_left.constituents);

                    let mut next_lemmas =
                        Vec::with_capacity(state.prefix_lemmas.len() + best_left.lemmas.len());
                    next_lemmas.extend_from_slice(&state.prefix_lemmas);
                    next_lemmas.extend(best_left.lemmas);

                    let leftmost_bytes = if used_pieces == 0 {
                        best_left.leftmost_stem_bytes
                    } else {
                        state.leftmost_stem_bytes
                    };

                    queue.push_back(SandhiSearchState {
                        prefix_constituents: next_consts,
                        prefix_lemmas: next_lemmas,
                        leftmost_stem_bytes: leftmost_bytes,
                        accum_cost: state
                            .accum_cost
                            .saturating_add(best_left.cost)
                            .saturating_add(rule.cost),
                        next_boundary: effective_boundary,
                        next_detach_in_clitic: rule.split_in_clitic_mode,
                        required_right_cat_mask: rule.right_category_mask,
                        rem_text: right_restored,
                        rem_bounds: right_bounds,
                        lead_tag: if used_pieces == 0 {
                            rule.rule_tag
                        } else {
                            state.lead_tag
                        },
                    });

                    if explored_branches >= self.max_branch_candidates {
                        break 'sandhi_bfs;
                    }
                }
            }
        }

        candidates.sort_by(compare_sandhi_candidates);
        Ok(candidates)
    }

    /// Analyzes `&view.as_str()[norm_word_span]` and projects the winning decomposition (or a
    /// lossless unanalyzed single-word fallback when OOV) back onto `view.original()` under
    /// `granularity`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `norm_word_span` is empty or misaligned with UTF-8
    /// boundaries, or if an attached external `.hfstol` query exceeds visit bounds.
    pub fn analyze_and_project(
        &self,
        view: &NormalizedView<'_>,
        norm_word_span: Range<usize>,
        granularity: SegmentationGranularity,
    ) -> Result<Vec<RawMorphemeSpan>> {
        let orig_word_span = view.project_to_original(norm_word_span.clone())?;
        let candidates = self.search_candidates(view, norm_word_span.clone())?;
        if let Some(best) = candidates.first() {
            return project_sandhi_candidate_atomically(view, norm_word_span, best, granularity);
        }

        let orig_slice = &view.original()[orig_word_span.clone()];
        let norm_slice = &view.as_str()[norm_word_span];
        let mut fallback =
            RawMorphemeSpan::new(orig_word_span, "SANDHI_OOV_WORD").with_lemma(norm_slice);
        if norm_slice != orig_slice {
            fallback = fallback.with_norm_form(norm_slice);
        }
        let spans = vec![fallback];
        validate_monotonic_spans(view.original(), &spans)?;
        Ok(spans)
    }

    fn analyze_single_unit(
        &self,
        unit_text: &str,
        char_bounds: &[(usize, usize)],
        outer_category_mask: u32,
        max_pieces: usize,
        leading_boundary: SandhiBoundaryKind,
        leading_detach_in_clitic: bool,
    ) -> Vec<SingleUnitResolution> {
        if unit_text.is_empty() || char_bounds.is_empty() || max_pieces == 0 {
            return Vec::new();
        }

        let unit_start = char_bounds[0].0;
        let unit_end = char_bounds[char_bounds.len() - 1].1;
        let mut resolutions: Vec<SingleUnitResolution> = Vec::new();

        // 1. Direct stem match (requires `!is_bound`).
        for stem in self.collect_matching_stems(unit_text) {
            if stem.is_bound || (stem.category_mask & outer_category_mask) == 0 {
                continue;
            }
            let stem_bytes = unit_end.saturating_sub(unit_start);
            resolutions.push(SingleUnitResolution {
                cost: stem.base_cost,
                leftmost_stem_bytes: stem_bytes,
                constituents: vec![SandhiConstituent {
                    role: MorphemeRole::Stem,
                    norm_span: unit_start..unit_end,
                    boundary_from_prev: leading_boundary,
                    detach_in_clitic_split: leading_detach_in_clitic,
                    lemma: Some(stem.lemma.clone()),
                    norm_form: None,
                    upos: stem.upos,
                    feats: stem.feats.clone(),
                    rule_tag: stem.rule_tag,
                }],
                lemmas: vec![stem.lemma.clone()],
                rule_tag: stem.rule_tag,
            });
        }

        if max_pieces <= 1 || self.max_branch_candidates == 0 || self.affix_rules.is_empty() {
            resolutions.sort_by(compare_unit_resolutions);
            return resolutions;
        }

        #[derive(Clone)]
        struct AffixStripFrame {
            working_stem: String,
            bounds: Vec<(usize, usize)>,
            last_slot: u16,
            req_cat_mask: u32,
            req_phon_mask: u32,
            forb_phon_mask: u32,
            accum_cost: i64,
            outer_to_inner_affixes: Vec<SandhiConstituent>,
        }

        let max_affix_depth = max_pieces - 1;
        let mut queue: VecDeque<AffixStripFrame> = VecDeque::new();
        let mut visited: BTreeSet<(usize, u16, String)> = BTreeSet::new();
        queue.push_back(AffixStripFrame {
            working_stem: String::from(unit_text),
            bounds: char_bounds.to_vec(),
            last_slot: u16::MAX,
            req_cat_mask: outer_category_mask,
            req_phon_mask: 0,
            forb_phon_mask: 0,
            accum_cost: 0,
            outer_to_inner_affixes: Vec::new(),
        });

        let mut explored = 0usize;

        'affix_bfs: while let Some(frame) = queue.pop_front() {
            if frame.outer_to_inner_affixes.len() >= max_affix_depth {
                continue;
            }
            let next_depth = frame.outer_to_inner_affixes.len() + 1;

            for rule in self.affix_rules.iter() {
                let slot_ok = if rule.allow_same_slot {
                    rule.slot <= frame.last_slot
                } else {
                    rule.slot < frame.last_slot
                };
                if !slot_ok {
                    continue;
                }

                let next_cat_mask = frame.req_cat_mask & rule.required_category_mask;
                if next_cat_mask == 0 {
                    continue;
                }
                let next_req_phon = frame.req_phon_mask | rule.required_phon_mask;
                let next_forb_phon = frame.forb_phon_mask | rule.forbidden_phon_mask;
                if (next_req_phon & next_forb_phon) != 0 {
                    continue;
                }

                let Some(stem_before_restore) = frame
                    .working_stem
                    .strip_suffix(rule.surface_suffix.as_ref())
                else {
                    continue;
                };

                let suffix_chars = rule.surface_suffix.chars().count();
                if frame.bounds.len() <= suffix_chars {
                    continue;
                }
                let split_idx = frame.bounds.len() - suffix_chars;
                if split_idx < rule.stem_drop_chars {
                    continue;
                }

                let suffix_start_b = frame.bounds[split_idx].0;
                let suffix_end_b = frame.bounds[frame.bounds.len() - 1].1;

                let mut next_bounds = frame.bounds[..split_idx].to_vec();
                let mut restored_stem =
                    String::with_capacity(stem_before_restore.len() + rule.stem_restoration.len());

                if rule.stem_drop_chars == 0 && rule.stem_restoration.is_empty() {
                    restored_stem.push_str(stem_before_restore);
                } else {
                    let keep_chars = split_idx - rule.stem_drop_chars;
                    for ch in stem_before_restore.chars().take(keep_chars) {
                        restored_stem.push(ch);
                    }
                    let anchor = if rule.stem_drop_chars > 0 {
                        let first_d = frame.bounds[keep_chars].0;
                        let last_d = frame.bounds[split_idx - 1].1;
                        next_bounds.truncate(keep_chars);
                        (first_d, last_d)
                    } else if let Some(&last_b) = next_bounds.last() {
                        last_b
                    } else {
                        continue;
                    };

                    let rest_chars: Vec<char> = rule.stem_restoration.chars().collect();
                    if rest_chars.is_empty() {
                        if let Some(last_b) = next_bounds.last_mut() {
                            last_b.1 = anchor.1;
                        } else {
                            continue;
                        }
                    } else {
                        for _ in rest_chars {
                            next_bounds.push(anchor);
                        }
                        restored_stem.push_str(&rule.stem_restoration);
                    }
                }

                if next_bounds.len() < rule.min_stem_chars || next_bounds.is_empty() {
                    continue;
                }
                let stem_start_b = next_bounds[0].0;
                let stem_end_b = next_bounds[next_bounds.len() - 1].1;

                let affix_lemma = rule
                    .canonical_lemma
                    .clone()
                    .unwrap_or_else(|| rule.surface_suffix.clone());
                let affix_const = SandhiConstituent {
                    role: rule.role,
                    norm_span: suffix_start_b..suffix_end_b,
                    boundary_from_prev: rule.boundary_kind,
                    detach_in_clitic_split: rule.role == MorphemeRole::Enclitic,
                    lemma: Some(affix_lemma),
                    norm_form: rule.norm_override.clone(),
                    upos: None,
                    feats: rule.feats.clone(),
                    rule_tag: rule.rule_tag,
                };

                let mut next_affixes = frame.outer_to_inner_affixes.clone();
                next_affixes.push(affix_const);
                let next_cost = frame.accum_cost.saturating_add(rule.cost);

                let mut matched_dict_stem = false;
                for stem in self.collect_matching_stems(&restored_stem) {
                    if (stem.category_mask & next_cat_mask) == 0 {
                        continue;
                    }
                    if (stem.phon_flags & next_req_phon) != next_req_phon {
                        continue;
                    }
                    if (stem.phon_flags & rule.forbidden_phon_mask) != 0 {
                        continue;
                    }
                    matched_dict_stem = true;

                    let mut consts = Vec::with_capacity(1 + next_affixes.len());
                    consts.push(SandhiConstituent {
                        role: MorphemeRole::Stem,
                        norm_span: stem_start_b..stem_end_b,
                        boundary_from_prev: leading_boundary,
                        detach_in_clitic_split: leading_detach_in_clitic,
                        lemma: Some(stem.lemma.clone()),
                        norm_form: None,
                        upos: stem.upos,
                        feats: stem.feats.clone(),
                        rule_tag: stem.rule_tag,
                    });
                    let mut lemmas = Vec::with_capacity(1 + next_affixes.len());
                    lemmas.push(stem.lemma.clone());
                    for aff in next_affixes.iter().rev() {
                        if let Some(ref l) = aff.lemma {
                            lemmas.push(l.clone());
                        }
                        consts.push(aff.clone());
                    }

                    resolutions.push(SingleUnitResolution {
                        cost: stem.base_cost.saturating_add(next_cost),
                        leftmost_stem_bytes: stem_end_b.saturating_sub(stem_start_b),
                        constituents: consts,
                        lemmas,
                        rule_tag: stem.rule_tag,
                    });
                }

                if !matched_dict_stem
                    && self.enable_oov_guesser
                    && let Some(ref guesser) = self.oov_guesser
                {
                    for guess in guesser.guess_stems(&restored_stem, next_cat_mask) {
                        let mut consts = Vec::with_capacity(1 + next_affixes.len());
                        consts.push(SandhiConstituent {
                            role: MorphemeRole::Stem,
                            norm_span: stem_start_b..stem_end_b,
                            boundary_from_prev: leading_boundary,
                            detach_in_clitic_split: leading_detach_in_clitic,
                            lemma: Some(guess.lemma.clone()),
                            norm_form: None,
                            upos: guess.upos,
                            feats: BTreeMap::new(),
                            rule_tag: guess.rule_tag,
                        });
                        let mut lemmas = Vec::with_capacity(1 + next_affixes.len());
                        lemmas.push(guess.lemma.clone());
                        for aff in next_affixes.iter().rev() {
                            if let Some(ref l) = aff.lemma {
                                lemmas.push(l.clone());
                            }
                            consts.push(aff.clone());
                        }

                        resolutions.push(SingleUnitResolution {
                            cost: next_cost.saturating_add(guess.cost_penalty),
                            leftmost_stem_bytes: stem_end_b.saturating_sub(stem_start_b),
                            constituents: consts,
                            lemmas,
                            rule_tag: guess.rule_tag,
                        });
                    }
                }

                let visit_key = (next_depth, rule.slot, restored_stem.clone());
                if visited.insert(visit_key) {
                    explored += 1;
                    queue.push_back(AffixStripFrame {
                        working_stem: restored_stem,
                        bounds: next_bounds,
                        last_slot: rule.slot,
                        req_cat_mask: next_cat_mask,
                        req_phon_mask: next_req_phon,
                        forb_phon_mask: next_forb_phon,
                        accum_cost: next_cost,
                        outer_to_inner_affixes: next_affixes,
                    });
                    if explored >= self.max_branch_candidates {
                        break 'affix_bfs;
                    }
                }
            }
        }

        resolutions.sort_by(compare_unit_resolutions);
        resolutions
    }
}

fn compare_unit_resolutions(a: &SingleUnitResolution, b: &SingleUnitResolution) -> Ordering {
    a.cost
        .cmp(&b.cost)
        .then_with(|| a.constituents.len().cmp(&b.constituents.len()))
        .then_with(|| b.leftmost_stem_bytes.cmp(&a.leftmost_stem_bytes))
        .then_with(|| a.lemmas.cmp(&b.lemmas))
        .then_with(|| a.rule_tag.cmp(b.rule_tag))
}

type CompiledSandhiStemTable = (SafeDoubleArrayTrie, Arc<[Box<[SandhiStemEntry]>]>);

fn compile_sandhi_stem_trie(
    lang_code: &'static str,
    stems: Vec<SandhiStemEntry>,
) -> Result<CompiledSandhiStemTable> {
    if stems.is_empty() {
        return Ok((SafeDoubleArrayTrie::empty(), Arc::from([])));
    }
    let mut grouped: BTreeMap<Box<str>, Vec<SandhiStemEntry>> = BTreeMap::new();
    for stem in stems {
        if stem.surface_stem.is_empty() || stem.lemma.is_empty() {
            return Err(SpacyError::InvalidInput(format!(
                "SandhiAgglutinativeEngine ({lang_code}) stem surface_stem and lemma must be non-empty"
            )));
        }
        grouped
            .entry(stem.surface_stem.clone())
            .or_default()
            .push(stem);
    }

    let mut group_vec: Vec<Box<[SandhiStemEntry]>> = Vec::with_capacity(grouped.len());
    for (_key, mut bucket) in grouped {
        bucket.sort_by(|a, b| {
            a.base_cost
                .cmp(&b.base_cost)
                .then_with(|| a.lemma.cmp(&b.lemma))
                .then_with(|| a.category_mask.cmp(&b.category_mask))
                .then_with(|| a.rule_tag.cmp(b.rule_tag))
        });
        group_vec.push(bucket.into_boxed_slice());
    }

    let mut trie_pairs: Vec<(&str, u32)> = Vec::with_capacity(group_vec.len());
    for (idx, grp) in group_vec.iter().enumerate() {
        let id = u32::try_from(idx).map_err(|_| {
            SpacyError::InvalidInput(String::from(
                "SandhiAgglutinativeEngine stem group count exceeds u32::MAX",
            ))
        })?;
        trie_pairs.push((grp[0].surface_stem.as_ref(), id));
    }
    let trie = SafeDoubleArrayTrie::from_sorted_entries(&trie_pairs)?;
    Ok((trie, Arc::from(group_vec)))
}

fn parse_user_sandhi_stems_tsv(
    lang_code: &'static str,
    raw_text: &str,
    limits: &SegmenterLimits,
) -> Result<Vec<SandhiStemEntry>> {
    let text = raw_text.strip_prefix('\u{FEFF}').unwrap_or(raw_text);
    let mut entries = Vec::new();
    let mut count = 0usize;

    for (line_idx, raw_line) in text.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        count += 1;
        limits.validate_entry_count(count)?;

        let cols: Vec<&str> = trimmed.split('\t').collect();
        let surf = cols[0].trim();
        if surf.is_empty() || surf.chars().any(char::is_whitespace) {
            return Err(SpacyError::InvalidInput(format!(
                "user stem lexicon ({lang_code}) line {} has empty or whitespace-containing surface stem",
                line_idx + 1
            )));
        }
        let lemma = cols
            .get(1)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or(surf);
        let upos = cols
            .get(2)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .and_then(map_fst_coarse_pos_tag);
        let cat_mask = match cols.get(3).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            Some(raw_mask) => raw_mask.parse::<u32>().map_err(|_| {
                SpacyError::InvalidInput(format!(
                    "user stem lexicon ({lang_code}) line {} invalid u32 category_mask '{raw_mask}'",
                    line_idx + 1
                ))
            })?,
            None => u32::MAX,
        };

        let mut entry = SandhiStemEntry::new(surf, lemma, "USER_STEM")
            .with_category_mask(cat_mask)
            .with_base_cost(-500);
        if let Some(pos) = upos {
            entry = entry.with_upos(pos);
        }
        entries.push(entry);
    }

    Ok(entries)
}

/// Projects a [`SandhiAnalysisCandidate`] over `&view.as_str()[norm_word_span]` atomically onto
/// valid, non-empty, non-overlapping UTF-8 base-character spans in `view.original()` according to
/// `granularity`.
///
/// - [`SegmentationGranularity::WordWithMorph`] always emits a single span covering the full
///   original word while populating `lemma`, UD `feats`, and `sub_morphemes`.
/// - [`SegmentationGranularity::CliticSplit`] detaches only [`SandhiBoundaryKind::Splittable`]
///   junctions marked for clitic-level splitting (inter-word consonant/visarga/avagraha sandhi and
///   outer discourse enclitics) whose right-hand slice begins on a non-combining base character.
/// - [`SegmentationGranularity::MorphemeSplit`] additionally detaches [`SandhiBoundaryKind::Splittable`]
///   inflectional suffixes and compound constituents, while the abugida syllable integrity guard
///   keeps [`SandhiBoundaryKind::FusedAtomic`] vowel coalescences (such as `"चेति"` = `"च"` + `"इति"`)
///   and dependent-vowel (`Mn`/`Mc`/`Me`) boundaries fused on atomic original byte spans without
///   empty tokens (`E031`).
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `norm_word_span` or constituent normalized offsets fall
/// outside `view.as_str()` or fail UTF-8 boundary checks.
pub fn project_sandhi_candidate_atomically(
    view: &NormalizedView<'_>,
    norm_word_span: Range<usize>,
    candidate: &SandhiAnalysisCandidate,
    granularity: SegmentationGranularity,
) -> Result<Vec<RawMorphemeSpan>> {
    let norm_text = view.as_str();
    let orig_text = view.original();
    validate_non_empty_utf8_range(norm_text, &norm_word_span, "sandhi norm_word_span")?;
    let orig_word_span = view.project_to_original(norm_word_span)?;

    if candidate.constituents.is_empty() {
        let single = vec![RawMorphemeSpan::new(orig_word_span, candidate.rule_tag)];
        validate_monotonic_spans(orig_text, &single)?;
        return Ok(single);
    }

    // Map each constituent's normalized byte range onto original word bounds monotonically.
    let mut mapped_constituents: Vec<(&SandhiConstituent, Range<usize>)> =
        Vec::with_capacity(candidate.constituents.len());
    for c in &candidate.constituents {
        if c.norm_span.start > c.norm_span.end || c.norm_span.end > norm_text.len() {
            return Err(SpacyError::InvalidInput(format!(
                "SandhiConstituent norm_span ({}..{}) is inverted or exceeds normalized length {}",
                c.norm_span.start,
                c.norm_span.end,
                norm_text.len()
            )));
        }
        if !norm_text.is_char_boundary(c.norm_span.start)
            || !norm_text.is_char_boundary(c.norm_span.end)
        {
            return Err(SpacyError::InvalidInput(format!(
                "SandhiConstituent norm_span ({}..{}) is misaligned with UTF-8 boundaries",
                c.norm_span.start, c.norm_span.end
            )));
        }
        let raw_s = map_sandhi_norm_floor(view, c.norm_span.start)
            .clamp(orig_word_span.start, orig_word_span.end);
        let raw_e = map_sandhi_norm_ceil(view, c.norm_span.end).clamp(raw_s, orig_word_span.end);
        mapped_constituents.push((c, raw_s..raw_e));
    }

    struct AtomicGroup<'a> {
        orig_span: Range<usize>,
        members: Vec<(&'a SandhiConstituent, Range<usize>)>,
    }

    let mut groups: Vec<AtomicGroup<'_>> = Vec::new();
    let mut claimed_orig_end = orig_word_span.start;

    for (idx, (c, mapped_range)) in mapped_constituents.into_iter().enumerate() {
        let prev_group_start = groups
            .last()
            .map_or(orig_word_span.start, |g| g.orig_span.start);
        let split_candidate_start = mapped_range.start.max(claimed_orig_end);
        let can_start_new_group = if idx == 0 {
            true
        } else if !c.can_detach_from_prev(granularity)
            || split_candidate_start <= prev_group_start
            || split_candidate_start >= orig_word_span.end
            || mapped_range.end <= split_candidate_start
        {
            false
        } else {
            // Abugida syllable integrity & whitespace guard: never detach a slice starting with
            // an abugida combining mark (`Mn`/`Mc`/`Me`) or zero-width joiner, or containing spaces.
            let right_tail = &orig_text[split_candidate_start..orig_word_span.end];
            right_tail.chars().next().is_some_and(|first_ch| {
                !is_combining_mark(first_ch)
                    && !is_inline_joiner(first_ch)
                    && !first_ch.is_whitespace()
            })
        };

        if idx == 0 {
            let first_end = mapped_range
                .end
                .max(next_utf8_boundary(orig_text, orig_word_span.start))
                .min(orig_word_span.end);
            claimed_orig_end = first_end;
            groups.push(AtomicGroup {
                orig_span: orig_word_span.start..first_end,
                members: vec![(c, orig_word_span.start..first_end)],
            });
        } else if can_start_new_group {
            // Close previous group cleanly right at `split_candidate_start` so surface tokens
            // partition `orig_word_span` contiguously without dropped characters.
            if let Some(prev_grp) = groups.last_mut() {
                prev_grp.orig_span.end = split_candidate_start;
                if let Some(last_mem) = prev_grp.members.last_mut()
                    && last_mem.1.end < split_candidate_start
                {
                    last_mem.1.end = split_candidate_start;
                }
            }
            let grp_end = mapped_range
                .end
                .max(next_utf8_boundary(orig_text, split_candidate_start))
                .min(orig_word_span.end);
            claimed_orig_end = grp_end;
            groups.push(AtomicGroup {
                orig_span: split_candidate_start..grp_end,
                members: vec![(c, split_candidate_start..grp_end)],
            });
        } else if let Some(prev_grp) = groups.last_mut() {
            let new_end = prev_grp
                .orig_span
                .end
                .max(mapped_range.end)
                .min(orig_word_span.end);
            let mem_start = mapped_range
                .start
                .max(prev_grp.orig_span.start)
                .min(new_end);
            prev_grp.orig_span.end = new_end;
            claimed_orig_end = new_end;
            prev_grp.members.push((c, mem_start..new_end));
        }
    }

    // Ensure the final group covers up to `orig_word_span.end` contiguously.
    if let Some(last_grp) = groups.last_mut() {
        last_grp.orig_span.end = orig_word_span.end;
        if let Some(last_mem) = last_grp.members.last_mut()
            && last_mem.1.end < orig_word_span.end
        {
            last_mem.1.end = orig_word_span.end;
        }
    }

    let mut out: Vec<RawMorphemeSpan> = Vec::with_capacity(groups.len());
    for grp in groups {
        let orig_slice = &orig_text[grp.orig_span.clone()];
        if orig_slice.is_empty() || orig_slice.chars().any(char::is_whitespace) {
            return Err(SpacyError::InvalidInput(format!(
                "projected sandhi span ({}..{}) must be non-empty and free of whitespace",
                grp.orig_span.start, grp.orig_span.end
            )));
        }

        if grp.members.len() == 1 {
            let (m, _) = grp.members[0];
            let mut span = RawMorphemeSpan::new(grp.orig_span.clone(), m.rule_tag);
            span.lemma.clone_from(&m.lemma);
            span.upos = m.upos;
            span.feats.clone_from(&m.feats);
            if let Some(ref nf) = m.norm_form {
                if nf.as_ref() != orig_slice {
                    span.norm_form = Some(nf.clone());
                }
            } else if let Some(ref lem) = m.lemma
                && matches!(m.role, MorphemeRole::Proclitic | MorphemeRole::Enclitic)
                && lem.as_ref() != orig_slice
            {
                span.norm_form = Some(lem.clone());
            }
            out.push(span);
            continue;
        }

        // Multi-constituent fused or stem+suffix group.
        let head = grp.members[0].0;
        let mut span = RawMorphemeSpan::new(grp.orig_span.clone(), candidate.rule_tag);

        // Distinguish multi-word/clitic vowel-coalescence fusions (e.g. "चेति" = "च" + "इति")
        // from single-stem + inflectional suffix groups (e.g. "रामस्य" = "राम" + "स्य").
        let non_suffix_lemmas: Vec<&str> = grp
            .members
            .iter()
            .filter(|(m, _)| m.role != MorphemeRole::Suffix)
            .filter_map(|(m, _)| m.lemma.as_deref())
            .collect();
        let has_fused_atomic_junction = grp.members.iter().skip(1).any(|(m, _)| {
            m.boundary_from_prev == SandhiBoundaryKind::FusedAtomic
                && m.role != MorphemeRole::Suffix
        });

        if non_suffix_lemmas.len() >= 2 || has_fused_atomic_junction {
            let joined = if non_suffix_lemmas.is_empty() {
                grp.members
                    .iter()
                    .filter_map(|(m, _)| m.lemma.as_deref())
                    .collect::<Vec<_>>()
                    .join("+")
            } else {
                non_suffix_lemmas.join("+")
            }
            .into_boxed_str();
            span.lemma = Some(joined.clone());
            span.feats.insert(Box::from("FusedMorphemes"), joined);
        } else {
            span.lemma = grp
                .members
                .iter()
                .find(|(m, _)| m.role == MorphemeRole::Stem && m.lemma.is_some())
                .and_then(|(m, _)| m.lemma.clone())
                .or_else(|| head.lemma.clone());
        }

        span.upos = grp
            .members
            .iter()
            .rev()
            .find(|(m, _)| m.role == MorphemeRole::Stem && m.upos.is_some())
            .and_then(|(m, _)| m.upos)
            .or(head.upos);

        for &(m, _) in &grp.members {
            for (k, v) in &m.feats {
                span.feats.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }

        // Build monotonic, contiguous, non-empty `RawSubMorpheme` slices across `grp.orig_span`.
        let mut subs: Vec<RawSubMorpheme> = Vec::with_capacity(grp.members.len());
        let mut sub_cursor = grp.orig_span.start;

        for (mem_idx, &(m, ref mem_range)) in grp.members.iter().enumerate() {
            let eff_start = if mem_idx == 0 {
                grp.orig_span.start
            } else {
                mem_range.start.max(sub_cursor)
            };
            let eff_end = if mem_idx + 1 == grp.members.len() {
                grp.orig_span.end
            } else {
                mem_range.end.min(grp.orig_span.end)
            };

            if eff_end > eff_start {
                if let Some(prev) = subs.last_mut()
                    && prev.orig_span.end < eff_start
                {
                    prev.orig_span.end = eff_start;
                }
                let mut sub = RawSubMorpheme::new(eff_start..eff_end, m.rule_tag);
                sub.lemma.clone_from(&m.lemma);
                sub.upos = m.upos;
                sub.feats.clone_from(&m.feats);
                sub_cursor = eff_end;
                subs.push(sub);
            } else if let Some(prev) = subs.last_mut() {
                // Coalesce onto preceding atomic original codepoint slice so `sub_morphemes`
                // never contains empty or overlapping spans.
                if let Some(ref next_lem) = m.lemma {
                    let combined = match &prev.lemma {
                        Some(existing) => format!("{existing}+{next_lem}"),
                        None => next_lem.to_string(),
                    };
                    prev.lemma = Some(combined.into_boxed_str());
                }
                for (k, v) in &m.feats {
                    prev.feats.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
        }

        if let Some(last_sub) = subs.last_mut()
            && last_sub.orig_span.end < grp.orig_span.end
        {
            last_sub.orig_span.end = grp.orig_span.end;
        }
        span.sub_morphemes = subs;
        out.push(span);
    }

    validate_monotonic_spans(orig_text, &out)?;
    Ok(out)
}

fn map_sandhi_norm_floor(view: &NormalizedView<'_>, norm_pos: usize) -> usize {
    if !view.is_modified() {
        return norm_pos;
    }
    let norm_len = view.as_str().len();
    let orig = view.original();
    if norm_pos == 0 {
        return 0;
    }
    if norm_pos >= norm_len {
        return orig.len();
    }
    for seg in view.edits() {
        if norm_pos == seg.norm_range.start {
            return seg.orig_range.start;
        }
        if seg.norm_range.start < norm_pos && norm_pos < seg.norm_range.end {
            if seg.orig_range.len() == seg.norm_range.len() {
                let candidate = seg.orig_range.start + (norm_pos - seg.norm_range.start);
                if orig.is_char_boundary(candidate) {
                    return candidate;
                }
            }
            return seg.orig_range.start;
        }
    }
    orig.len()
}

fn map_sandhi_norm_ceil(view: &NormalizedView<'_>, norm_pos: usize) -> usize {
    if !view.is_modified() {
        return norm_pos;
    }
    let norm_len = view.as_str().len();
    let orig = view.original();
    if norm_pos == 0 {
        return 0;
    }
    if norm_pos >= norm_len {
        return orig.len();
    }
    let mut last_exact_end: Option<usize> = None;
    for seg in view.edits() {
        if seg.norm_range.end == norm_pos {
            last_exact_end = Some(seg.orig_range.end);
        } else if seg.norm_range.start > norm_pos {
            break;
        }
    }
    if let Some(end_pos) = last_exact_end {
        return end_pos;
    }
    for seg in view.edits() {
        if seg.norm_range.start < norm_pos && norm_pos < seg.norm_range.end {
            if seg.orig_range.len() == seg.norm_range.len() {
                let candidate = seg.orig_range.start + (norm_pos - seg.norm_range.start);
                if orig.is_char_boundary(candidate) {
                    return candidate;
                }
            }
            return seg.orig_range.end;
        }
    }
    orig.len()
}

fn next_utf8_boundary(text: &str, pos: usize) -> usize {
    if pos >= text.len() {
        return text.len();
    }
    let mut idx = pos + 1;
    while idx < text.len() && !text.is_char_boundary(idx) {
        idx += 1;
    }
    idx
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

    #[test]
    fn word_punct_scanner_preserves_hebrew_gershayim_and_geresh_without_breaking_quotes() {
        // Default scanner keeps `preserve_hebrew_gershayim_geresh == false` for non-Hebrew packs.
        let default_scanner = WordPunctScanner::new();
        let default_slices: Vec<&str> = default_scanner
            .scan_line("צה\"ל")
            .into_iter()
            .map(|t| &"צה\"ל"[t.span])
            .collect();
        assert_eq!(default_slices, vec!["צה", "\"", "ל"]);

        let he_scanner = WordPunctScanner::with_config(
            WordPunctScannerConfig::new().with_preserve_hebrew_gershayim_geresh(true),
        );
        let line = "\"שלום\" \"\" 'שלום' '' צה\"ל צה״ל רה\"מ בצה\"ל צ'ופצ'יק צ׳ופצ׳יק ג׳ אוג׳.";
        let tokens = he_scanner.scan_line(line);
        let pairs: Vec<(&str, ScannedTokenKind)> = tokens
            .iter()
            .map(|t| (&line[t.span.clone()], t.kind))
            .collect();

        assert_eq!(
            pairs,
            vec![
                ("\"", ScannedTokenKind::Punct),
                ("שלום", ScannedTokenKind::Word),
                ("\"", ScannedTokenKind::Punct),
                ("\"\"", ScannedTokenKind::Punct),
                ("'", ScannedTokenKind::Punct),
                ("שלום", ScannedTokenKind::Word),
                ("'", ScannedTokenKind::Punct),
                ("''", ScannedTokenKind::Punct),
                ("צה\"ל", ScannedTokenKind::Word),
                ("צה״ל", ScannedTokenKind::Word),
                ("רה\"מ", ScannedTokenKind::Word),
                ("בצה\"ל", ScannedTokenKind::Word),
                ("צ'ופצ'יק", ScannedTokenKind::Word),
                ("צ׳ופצ׳יק", ScannedTokenKind::Word),
                ("ג׳", ScannedTokenKind::Word),
                ("אוג׳", ScannedTokenKind::Word),
                (".", ScannedTokenKind::Punct),
            ]
        );
    }

    #[test]
    fn clitic_compatibility_engine_enforces_three_way_tables_tie_breaks_and_fused_projections() {
        // 1. Legacy 4-argument constructor remains backward-compatible.
        let mut proc_map: BTreeMap<Box<str>, BTreeSet<Box<str>>> = BTreeMap::new();
        proc_map.insert(Box::from("Pref-Wa"), BTreeSet::from([Box::from("N")]));
        let mut enc_map: BTreeMap<Box<str>, BTreeSet<Box<str>>> = BTreeMap::new();
        enc_map.insert(Box::from("N"), BTreeSet::from([Box::from("Suff-Poss")]));
        let legacy = CliticCompatibilityEngine::new("ar", proc_map, enc_map, FstRuntime::empty());
        assert_eq!(legacy.lang_code(), "ar");
        assert!(legacy.is_proclitic_compatible("Pref-Wa", "N"));
        assert!(!legacy.is_proclitic_compatible("Pref-Wa", "V"));
        assert!(legacy.is_enclitic_compatible("N", "Suff-Poss"));
        assert_eq!(legacy.fst().state_count(), 1);

        // 2. Build 3-slot Semitic specification testing TableAC filtering, i64 tie-break order,
        //    candidate caps, definite-article toggles, and `ل + ال -> لل` norm composition.
        //    Categories:
        //      cat_A: 0 = Pref-0, 1 = Pref-Wa, 2 = Pref-Al, 3 = Pref-Lil, 4 = Pref-Ka
        //      cat_B: 0 = N, 1 = V
        //      cat_C: 0 = Suff-0, 1 = Suff-Poss
        let mut spec = CliticEngineSpec::new("ar");
        spec.cat_a_names = vec![
            Box::from("Pref-0"),
            Box::from("Pref-Wa"),
            Box::from("Pref-Al"),
            Box::from("Pref-Lil"),
            Box::from("Pref-Ka"),
        ];
        spec.cat_b_names = vec![Box::from("N"), Box::from("V")];
        spec.cat_c_names = vec![Box::from("Suff-0"), Box::from("Suff-Poss")];

        spec.prefixes = vec![
            CliticPrefixEntry::new("", 0, "PREF_0"),
            CliticPrefixEntry::new("و", 1, "PREF_WA"),
            CliticPrefixEntry::new("ال", 2, "PREF_AL").with_pieces(vec![
                CliticSubPiece::new(2, MorphemeRole::Prefix)
                    .with_lemma("ال")
                    .with_definite_article(true),
            ]),
            CliticPrefixEntry::new("لل", 3, "PREF_LIL").with_pieces(vec![
                CliticSubPiece::new(1, MorphemeRole::Proclitic).with_lemma("ل"),
                CliticSubPiece::new(1, MorphemeRole::Prefix)
                    .with_lemma("ال")
                    .with_norm_form("ال")
                    .with_definite_article(true),
            ]),
            CliticPrefixEntry::new("ك", 4, "PREF_KA"),
        ];
        spec.stems = vec![
            CliticStemEntry::new("كتاب", 0, "كتاب", "STEM_KITAB").with_upos(Pos::Noun),
            CliticStemEntry::new("كتب", 1, "كتب", "STEM_KATABA").with_upos(Pos::Verb),
            CliticStemEntry::new("تب", 0, "تبة", "STEM_TAB").with_upos(Pos::Noun),
            // Homograph stem with identical length to verify lexicographic lemma tie-break:
            CliticStemEntry::new("علم", 0, "عالم", "STEM_ALIM").with_upos(Pos::Noun),
            CliticStemEntry::new("علم", 0, "علم", "STEM_ILM").with_upos(Pos::Noun),
        ];
        spec.suffixes = vec![
            CliticSuffixEntry::new("", 0, "SUFF_0"),
            CliticSuffixEntry::new("هم", 1, "SUFF_HUM"),
        ];

        spec.table_ab = vec![(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (3, 0), (4, 0)];
        spec.table_bc = vec![(0, 0), (0, 1), (1, 0)];
        // TableAC forbids definite article (`cat_A = 2` or `3`) with possessive enclitic (`cat_C = 1`).
        spec.table_ac = vec![
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (2, 0),
            (3, 0),
            (4, 0),
            (4, 1),
        ];

        let engine = CliticCompatibilityEngine::from_spec(spec).unwrap();
        assert!(engine.is_proclitic_compatible("Pref-Al", "N"));
        assert!(engine.is_enclitic_compatible("N", "Suff-Poss"));
        assert!(!engine.is_proclitic_enclitic_compatible("Pref-Al", "Suff-Poss"));

        // `*الكتابهم` passes TableAB and TableBC individually, yet TableAC blocks it!
        assert!(engine.analyze_candidates("الكتابهم").is_empty());
        // `وكتابهم` passes all three tables (`Pref-Wa`, `N`, `Suff-Poss`).
        let wakitabuhum = engine
            .analyze_word("وكتابهم", 0.."وكتابهم".len())
            .unwrap()
            .unwrap();
        let cs_spans = project_analyzed_word(
            "وكتابهم",
            &wakitabuhum,
            SegmentationGranularity::CliticSplit,
        )
        .unwrap();
        let cs_orth: Vec<&str> = cs_spans
            .iter()
            .map(|s| &"وكتابهم"[s.orig_span.clone()])
            .collect();
        assert_eq!(cs_orth, vec!["و", "كتاب", "هم"]);
        assert_eq!(cs_spans[1].lemma.as_deref(), Some("كتاب"));

        // Tie-break 1: Direct unsplit stem `"كتب"` (`Pref-0` + `"كتب"` + `Suff-0`) beats `"ك"` + `"تب"`.
        let kataba_cands = engine.analyze_candidates("كتب");
        assert_eq!(kataba_cands.len(), 2);
        assert!(kataba_cands[0].is_direct_stem);
        assert_eq!(kataba_cands[0].lemma.as_ref(), "كتب");

        // Tie-break 4: Equal score homographs (`"عالم"` vs `"علم"`) sort lexicographically by lemma.
        let ilm_cands = engine.analyze_candidates("علم");
        assert_eq!(ilm_cands.len(), 2);
        assert_eq!(ilm_cands[0].lemma.as_ref(), "عالم");
        assert_eq!(ilm_cands[1].lemma.as_ref(), "علم");

        // Candidate cap (`max_candidates = 1`) bounds evaluation deterministically.
        let capped = engine.clone().with_max_candidates(1);
        assert_eq!(capped.analyze_candidates("كتب").len(), 1);
        assert_eq!(capped.analyze_candidates("كتب")[0].lemma.as_ref(), "كتب");

        // Fused `للكتاب`:
        // - Default `split_definite_article = false` (`UD_Arabic-PADT`): `"ل"` + `"لكتاب"` (`norm_form = "الكتاب"`).
        let lilkitab = engine
            .analyze_word("للكتاب", 0.."للكتاب".len())
            .unwrap()
            .unwrap();
        let padt_spans =
            project_analyzed_word("للكتاب", &lilkitab, SegmentationGranularity::CliticSplit)
                .unwrap();
        assert_eq!(padt_spans.len(), 2);
        assert_eq!(&"للكتاب"[padt_spans[0].orig_span.clone()], "ل");
        assert_eq!(&"للكتاب"[padt_spans[1].orig_span.clone()], "لكتاب");
        assert_eq!(padt_spans[1].norm_form.as_deref(), Some("الكتاب"));
        assert_eq!(padt_spans[1].lemma.as_deref(), Some("كتاب"));
        assert_eq!(
            padt_spans[1].feats.get("Definite").map(Box::as_ref),
            Some("Def")
        );

        // - With `split_definite_article = true`: `"ل"` + `"ل"` (`norm_form = "ال"`) + `"كتاب"`.
        let split_def_engine = engine.with_split_definite_article(true);
        let lilkitab_d3 = split_def_engine
            .analyze_word("للكتاب", 0.."للكتاب".len())
            .unwrap()
            .unwrap();
        let d3_spans =
            project_analyzed_word("للكتاب", &lilkitab_d3, SegmentationGranularity::CliticSplit)
                .unwrap();
        assert_eq!(d3_spans.len(), 3);
        assert_eq!(&"للكتاب"[d3_spans[0].orig_span.clone()], "ل");
        assert_eq!(&"للكتاب"[d3_spans[1].orig_span.clone()], "ل");
        assert_eq!(d3_spans[1].norm_form.as_deref(), Some("ال"));
        assert_eq!(&"للكتاب"[d3_spans[2].orig_span.clone()], "كتاب");
    }

    #[test]
    fn clitic_compatibility_engine_loads_bama_files_and_almorgeana_db_under_bounded_limits() {
        assert_eq!(decode_buckwalter_to_arabic("ktAb"), "كتاب");
        assert_eq!(decode_buckwalter_to_arabic("<imokAn"), "إِمْكان");
        assert_eq!(decode_buckwalter_to_arabic("mktbp"), "مكتبة");
        assert_eq!(decode_buckwalter_to_arabic("makotabap"), "مَكْتَبَة");

        // 1. Synthetic BAMA 6-file directory in Buckwalter ASCII transliteration.
        let tmp_dir = std::env::temp_dir().join(format!(
            "morpheme_segmentation_bama_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let dict_prefixes = "; BAMA synthetic prefixes\n\
\t\tPref-0\t\n\
w\twa\tPref-Wa\tand <pos>wa/CONJ+</pos>\n\
wb\twabi\tNPref-WaBi\tand+with <pos>wa/CONJ+bi/PREP+</pos>\n\
Al\tAl\tNPref-Al\tthe <pos>Al/DET+</pos>\n\
ll\tlil\tNPref-Lil\tfor+the <pos>li/PREP+Al/DET+</pos>\n";

        let dict_stems = ";; kitAb_1\n\
ktAb\tkitAb\tN\tbook <pos>kitAb/NOUN</pos>\n\
;; makotabap_1\n\
mktb\tmakotab\tN-ap\tlibrary <pos>makotab/NOUN</pos>\n";

        let dict_suffixes = "\t\tSuff-0\t\n\
h\thu\tNSuff-Poss\this <pos>+hu/POSS_PRON_3MS</pos>\n\
p\tap\tNSuff-Fem\tfem.sg <pos>+ap/NSUFF_FEM_SG</pos>\n\
th\tahu\tNSuff-FemPoss\this <pos>+at/NSUFF_FEM_SG+hu/POSS_PRON_3MS</pos>\n";

        let table_ab = "Pref-0 N\nPref-0 N-ap\nPref-Wa N\nNPref-WaBi N\nNPref-Al N\nNPref-Al N-ap\nNPref-Lil N\n";
        let table_bc = "N Suff-0\nN NSuff-Poss\nN-ap NSuff-Fem\nN-ap NSuff-FemPoss\n";
        let table_ac = "Pref-0 Suff-0\nPref-0 NSuff-Poss\nPref-0 NSuff-Fem\nPref-0 NSuff-FemPoss\n\
Pref-Wa Suff-0\nPref-Wa NSuff-Poss\nNPref-WaBi Suff-0\nNPref-WaBi NSuff-Poss\n\
NPref-Al Suff-0\nNPref-Al NSuff-Fem\nNPref-Lil Suff-0\n";

        std::fs::write(tmp_dir.join("dictPrefixes"), dict_prefixes).unwrap();
        std::fs::write(tmp_dir.join("dictStems"), dict_stems).unwrap();
        std::fs::write(tmp_dir.join("dictSuffixes"), dict_suffixes).unwrap();
        std::fs::write(tmp_dir.join("tableAB"), table_ab).unwrap();
        std::fs::write(tmp_dir.join("tableBC"), table_bc).unwrap();
        std::fs::write(tmp_dir.join("tableAC"), table_ac).unwrap();

        let bama_engine =
            CliticCompatibilityEngine::from_bama_dir("ar", &tmp_dir, SegmenterLimits::default())
                .unwrap();

        // Vocalized input with Tashkeel projects back to exact original UTF-8 slices.
        let normalizer = RtlCharNormalizer::new(
            ['\u{064E}', '\u{064F}', '\u{0650}', '\u{0651}', '\u{0652}'],
            Vec::<(char, &str)>::new(),
            Vec::<((char, char), &str)>::new(),
            true,
        )
        .unwrap();
        let vocalized = "وَبِكِتَابِهِ";
        let view = normalizer.normalize(vocalized).unwrap();
        let analyzed = bama_engine
            .analyze_word_in_view(&view, 0..view.as_str().len())
            .unwrap()
            .unwrap();
        let projected =
            project_analyzed_word(vocalized, &analyzed, SegmentationGranularity::CliticSplit)
                .unwrap();
        let orig_pieces: Vec<&str> = projected
            .iter()
            .map(|s| &vocalized[s.orig_span.clone()])
            .collect();
        assert_eq!(orig_pieces, vec!["وَ", "بِ", "كِتَابِ", "هِ"]);
        assert_eq!(projected[2].lemma.as_deref(), Some("كتاب"));

        // Bound feminine suffix `ة` stays attached in CliticSplit while `تها` splits as `...ت` + `ها`/`ه`.
        let maktaba = "المكتبة";
        let mak_word = bama_engine
            .analyze_word(maktaba, 0..maktaba.len())
            .unwrap()
            .unwrap();
        let mak_cs =
            project_analyzed_word(maktaba, &mak_word, SegmentationGranularity::CliticSplit)
                .unwrap();
        assert_eq!(mak_cs.len(), 1);
        assert_eq!(&maktaba[mak_cs[0].orig_span.clone()], "المكتبة");
        assert_eq!(mak_cs[0].lemma.as_deref(), Some("مكتبة"));

        // Enforce SegmenterLimits entry and byte caps on BAMA loader.
        let tight_entries = SegmenterLimits::new().with_max_lexicon_entries(5);
        assert!(matches!(
            CliticCompatibilityEngine::from_bama_dir("ar", &tmp_dir, tight_entries),
            Err(SpacyError::InvalidInput(_))
        ));
        let tight_bytes = SegmenterLimits::new().with_max_resource_bytes(16);
        assert!(matches!(
            CliticCompatibilityEngine::from_bama_dir("ar", &tmp_dir, tight_bytes),
            Err(SpacyError::InvalidInput(_))
        ));

        let _ = std::fs::remove_dir_all(&tmp_dir);

        // 2. Synthetic single-file ALMORGEANA / Camel Morph `.db` loader.
        let sample_db = "\
###DEFINES###
DEFINE pos pos:noun pos:verb
###ORDER###
ORDER diac lex bw pos prc0 enc0 lex_logprob source
###PREFIXES###
\tP000\tdiac: bw: prc0:0 source:lex
ب\tP001\tdiac:بِ bw:بِ/PREP prc0:0 source:lex
بال\tP002\tdiac:بِٱل# bw:بِ/PREP+ال/DET prc0:Al_det source:lex
ماـنا\tP999\tdiac:مَاـنَأْ bw:ما/NEG_PART+ن/IV1P prc0:mA_neg source:lex
###STEMS###
امكان\tX001\tdiac:إِمْكَان lex:إِمْكَان_1 bw:إِمْكَان/NOUN pos:noun lex_logprob:-8.500000 source:lex
جامع\tX002\tdiac:جَامِع lex:جَامِعَة_1 bw:جَامِع/NOUN pos:noun lex_logprob:-7.200000 source:lex
NOAN\tX999\tdiac:NOAN lex:NOAN bw:NOAN/NOUN pos:noun source:backoff
###SUFFIXES###
\tS000\tdiac: bw: enc0:0 source:lex
ه\tS001\tdiac:َة bw:َة/NSUFF_FEM_SG enc0:0 source:lex
تها\tS002\tdiac:َتُهَا bw:َت/NSUFF_FEM_SG+ها/POSS_PRON_3FS enc0:3fs_poss source:lex
###TABLE AB###
P000 X001
P000 X002
P001 X001
P002 X001
P002 X002
###TABLE BC###
X001 S000
X002 S001
X002 S002
###TABLE AC###
P000 S000
P000 S001
P000 S002
P001 S000
P002 S000
P002 S001
";

        let db_engine = CliticCompatibilityEngine::from_almorgeana_db_reader(
            "ar",
            sample_db.as_bytes(),
            SegmenterLimits::default(),
        )
        .unwrap();

        // Orthographic `1 -> 1` lookup folding matches `"بالإمكان"` against `"بال"` + `"امكان"` with lemma `"إمكان"`.
        let bil_imkan = "بالإمكان";
        let imkan_word = db_engine
            .analyze_word(bil_imkan, 0..bil_imkan.len())
            .unwrap()
            .unwrap();
        let imkan_cs =
            project_analyzed_word(bil_imkan, &imkan_word, SegmentationGranularity::CliticSplit)
                .unwrap();
        let imkan_orth: Vec<&str> = imkan_cs
            .iter()
            .map(|s| &bil_imkan[s.orig_span.clone()])
            .collect();
        assert_eq!(imkan_orth, vec!["ب", "الإمكان"]);
        assert_eq!(imkan_cs[1].lemma.as_deref(), Some("إمكان"));

        // `"جامعتها"` -> `"جامعت"` (`lemma = "جامعة"`) + `"ها"` in CliticSplit.
        let jamiatuha = "جامعتها";
        let jam_word = db_engine
            .analyze_word(jamiatuha, 0..jamiatuha.len())
            .unwrap()
            .unwrap();
        let jam_cs =
            project_analyzed_word(jamiatuha, &jam_word, SegmentationGranularity::CliticSplit)
                .unwrap();
        let jam_orth: Vec<&str> = jam_cs
            .iter()
            .map(|s| &jamiatuha[s.orig_span.clone()])
            .collect();
        assert_eq!(jam_orth, vec!["جامعت", "ها"]);
        assert_eq!(jam_cs[0].lemma.as_deref(), Some("جامعة"));

        // Enforce SegmenterLimits on `.db` reader as well.
        assert!(matches!(
            CliticCompatibilityEngine::from_almorgeana_db_reader(
                "ar",
                sample_db.as_bytes(),
                SegmenterLimits::new().with_max_lexicon_entries(4),
            ),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    fn build_minimal_hfstol_bytes(weighted: bool, pairs: &[(&[&str], &str, f32)]) -> Vec<u8> {
        use crate::lexicon::{
            HFSTOL_MAGIC, HFSTOL_NO_SYMBOL_NUMBER, HFSTOL_NO_TABLE_INDEX,
            HFSTOL_TRANSITION_TARGET_TABLE_START,
        };

        let mut input_syms = vec![String::from("@_EPSILON_SYMBOL_@")];
        let mut out_only_syms: Vec<String> = Vec::new();

        for (in_toks, out_str, _) in pairs {
            for &tok in *in_toks {
                if !input_syms.iter().any(|s| s == tok) {
                    input_syms.push(String::from(tok));
                }
            }
            if !input_syms.iter().any(|s| s == out_str)
                && !out_only_syms.iter().any(|s| s == out_str)
            {
                out_only_syms.push(String::from(*out_str));
            }
        }

        let num_input = u16::try_from(input_syms.len()).unwrap();
        let mut all_syms = input_syms.clone();
        all_syms.extend(out_only_syms);
        let num_syms = u16::try_from(all_syms.len()).unwrap();

        let sym_id = |name: &str| -> u16 {
            u16::try_from(all_syms.iter().position(|s| s == name).unwrap()).unwrap()
        };

        // State 0 lives in IndexTable (`0 .. 1 + num_input`); intermediate and final chain states
        // live directly in TransitionTable (`>= HFSTOL_TRANSITION_TARGET_TABLE_START`).
        let mut index_entries =
            vec![(HFSTOL_NO_SYMBOL_NUMBER, HFSTOL_NO_TABLE_INDEX); usize::from(num_input) + 1];
        let mut trans_entries: Vec<(u16, u16, u32, f32)> = Vec::new();

        type TailBranch<'a> = (&'a [&'a str], u16, f32);
        type RootArcSpec = (u16, u32, f32);

        let mut by_first: BTreeMap<u16, Vec<TailBranch<'_>>> = BTreeMap::new();
        for (in_toks, out_str, w) in pairs {
            let first = sym_id(in_toks[0]);
            let out_id = sym_id(out_str);
            by_first
                .entry(first)
                .or_default()
                .push((&in_toks[1..], out_id, *w));
        }

        // First allocate direct chains for tails so we know their TransitionTable target addresses.
        let mut first_buckets_ready: Vec<(u16, Vec<RootArcSpec>)> = Vec::new();
        let mut total_arcs = 0_u32;

        for (first_sym, branches) in by_first {
            let mut root_arcs = Vec::new();
            for (rest_toks, final_out_sym, final_w) in branches {
                // Final leaf state in TransitionTable:
                let final_addr = HFSTOL_TRANSITION_TARGET_TABLE_START
                    + u32::try_from(trans_entries.len()).unwrap();
                trans_entries.push((HFSTOL_NO_SYMBOL_NUMBER, HFSTOL_NO_SYMBOL_NUMBER, 1, 0.0));
                trans_entries.push((
                    HFSTOL_NO_SYMBOL_NUMBER,
                    HFSTOL_NO_SYMBOL_NUMBER,
                    HFSTOL_NO_TABLE_INDEX,
                    0.0,
                ));

                let mut next_target = final_addr;
                for (rev_idx, &tok) in rest_toks.iter().rev().enumerate() {
                    let in_id = sym_id(tok);
                    let emit_id = if rev_idx == 0 { final_out_sym } else { 0 };
                    let arc_w = if rev_idx == 0 { final_w } else { 0.0 };
                    let st_addr = HFSTOL_TRANSITION_TARGET_TABLE_START
                        + u32::try_from(trans_entries.len()).unwrap();
                    trans_entries.push((in_id, emit_id, next_target, arc_w));
                    trans_entries.push((
                        HFSTOL_NO_SYMBOL_NUMBER,
                        HFSTOL_NO_SYMBOL_NUMBER,
                        HFSTOL_NO_TABLE_INDEX,
                        0.0,
                    ));
                    total_arcs += 1;
                    next_target = st_addr;
                }

                if rest_toks.is_empty() {
                    root_arcs.push((final_out_sym, next_target, final_w));
                } else {
                    root_arcs.push((0, next_target, 0.0));
                }
                total_arcs += 1;
            }
            first_buckets_ready.push((first_sym, root_arcs));
        }

        for (first_sym, root_arcs) in first_buckets_ready {
            let bucket_addr =
                HFSTOL_TRANSITION_TARGET_TABLE_START + u32::try_from(trans_entries.len()).unwrap();
            index_entries[1 + usize::from(first_sym)] = (first_sym, bucket_addr);
            for (out_id, dst, w) in root_arcs {
                trans_entries.push((first_sym, out_id, dst, w));
            }
            trans_entries.push((
                HFSTOL_NO_SYMBOL_NUMBER,
                HFSTOL_NO_SYMBOL_NUMBER,
                HFSTOL_NO_TABLE_INDEX,
                0.0,
            ));
        }

        let mut out = Vec::new();
        out.extend_from_slice(HFSTOL_MAGIC);
        let props: &[u8] = if weighted {
            b"version\x003.3\0type\0HFST_OLW\0\0"
        } else {
            b"version\x003.3\0type\0HFST_OL\0\0"
        };
        out.extend_from_slice(&u16::try_from(props.len()).unwrap().to_le_bytes());
        out.push(0);
        out.extend_from_slice(props);

        out.extend_from_slice(&num_input.to_le_bytes());
        out.extend_from_slice(&num_syms.to_le_bytes());
        out.extend_from_slice(&u32::try_from(index_entries.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&u32::try_from(trans_entries.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&(1_u32 + total_arcs).to_le_bytes());
        out.extend_from_slice(&total_arcs.to_le_bytes());
        out.extend_from_slice(&u32::from(weighted).to_le_bytes());
        for _ in 0..8 {
            out.extend_from_slice(&0_u32.to_le_bytes());
        }

        for s in &all_syms {
            out.extend_from_slice(s.as_bytes());
            out.push(0);
        }
        for (in_s, tgt) in index_entries {
            out.extend_from_slice(&in_s.to_le_bytes());
            out.extend_from_slice(&tgt.to_le_bytes());
        }
        for (in_s, out_s, tgt, w) in trans_entries {
            out.extend_from_slice(&in_s.to_le_bytes());
            out.extend_from_slice(&out_s.to_le_bytes());
            out.extend_from_slice(&tgt.to_le_bytes());
            if weighted {
                out.extend_from_slice(&w.to_bits().to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn parse_fst_analysis_supports_omorfi_emmorph_trmorph_and_plus_separated_formats() {
        let om = parse_fst_analysis(
            "[WORD_ID=kirja][UPOS=NOUN][BOUNDARY=COMPOUND][WORD_ID=kauppa][UPOS=NOUN][NUM=SG][CASE=INE][CLIT=KIN]",
            FstAnalysisFormat::OmorfiBracketed,
            250_000,
        )
        .unwrap();
        assert_eq!(om.lemma.as_ref(), "kirjakauppa");
        assert_eq!(om.upos, Some(Pos::Noun));
        assert_eq!(om.feats.get("Number").map(Box::as_ref), Some("Sing"));
        assert_eq!(om.feats.get("Case").map(Box::as_ref), Some("Ine"));
        assert_eq!(om.feats.get("Clitic").map(Box::as_ref), Some("Kin"));
        assert_eq!(om.clitic_tag.as_deref(), Some("KIN"));

        let em = parse_fst_analysis("alma[/N][Pl][Ins]", FstAnalysisFormat::EmMorphBracketed, 0)
            .unwrap();
        assert_eq!(em.lemma.as_ref(), "alma");
        assert_eq!(em.upos, Some(Pos::Noun));
        assert_eq!(em.feats.get("Number").map(Box::as_ref), Some("Plur"));
        assert_eq!(em.feats.get("Case").map(Box::as_ref), Some("Ins"));

        let trm = parse_fst_analysis(
            "İstanbul<N:prop><loc>",
            FstAnalysisFormat::TrMorphTagged,
            100_000,
        )
        .unwrap();
        assert_eq!(trm.lemma.as_ref(), "İstanbul");
        assert_eq!(trm.upos, Some(Pos::Propn));
        assert_eq!(trm.feats.get("Case").map(Box::as_ref), Some("Loc"));

        let plus =
            parse_fst_analysis("ev+NOUN+PL+ABL", FstAnalysisFormat::PlusSeparated, 0).unwrap();
        assert_eq!(plus.lemma.as_ref(), "ev");
        assert_eq!(plus.upos, Some(Pos::Noun));
        assert_eq!(plus.feats.get("Number").map(Box::as_ref), Some("Plur"));
        assert_eq!(plus.feats.get("Case").map(Box::as_ref), Some("Abl"));
    }

    #[test]
    fn morphotactic_fst_engine_projects_slots_allomorphs_turkish_casing_and_external_hfstol() {
        const CAT_NOUN: u32 = 1;
        const PHON_FRONT: u32 = 1 << 0;
        const PHON_BACK: u32 = 1 << 1;
        const PHON_VOICING: u32 = 1 << 2;

        let roots = vec![
            MorphotacticRootEntry::new("ev", "ev", "TR_NOUN")
                .with_upos(Pos::Noun)
                .with_category_mask(CAT_NOUN)
                .with_phon_flags(PHON_FRONT),
            MorphotacticRootEntry::new("istanbul", "İstanbul", "TR_PROPN")
                .with_upos(Pos::Propn)
                .with_category_mask(CAT_NOUN)
                .with_phon_flags(PHON_BACK),
            MorphotacticRootEntry::new("kitap", "kitap", "TR_NOUN")
                .with_upos(Pos::Noun)
                .with_category_mask(CAT_NOUN)
                .with_phon_flags(PHON_BACK | PHON_VOICING),
            MorphotacticRootEntry::new("talo", "talo", "FI_NOUN")
                .with_upos(Pos::Noun)
                .with_category_mask(CAT_NOUN)
                .with_phon_flags(PHON_BACK),
            MorphotacticRootEntry::new("alma", "alma", "HU_NOUN")
                .with_upos(Pos::Noun)
                .with_category_mask(CAT_NOUN)
                .with_phon_flags(PHON_BACK),
        ];

        let rules = vec![
            MorphotacticSuffixRule::new(40, "kin", MorphemeRole::Enclitic, CAT_NOUN, "FI_CLIT_KIN")
                .with_feat("Clitic", "Kin"),
            MorphotacticSuffixRule::new(30, "ssa", MorphemeRole::Suffix, CAT_NOUN, "FI_INE")
                .with_phon_constraints(PHON_BACK, 0)
                .with_feat("Case", "Ine"),
            MorphotacticSuffixRule::new(30, "de", MorphemeRole::Suffix, CAT_NOUN, "TR_LOC_FRONT")
                .with_phon_constraints(PHON_FRONT, 0)
                .with_feat("Case", "Loc"),
            MorphotacticSuffixRule::new(30, "da", MorphemeRole::Suffix, CAT_NOUN, "TR_LOC_BACK")
                .with_phon_constraints(PHON_BACK, 0)
                .with_feat("Case", "Loc"),
            // Voiced stop restoration (`kitab` + `ı` -> `kitap` + `ı`, testing 1-byte `b`/`p` & 2-byte `ı`).
            MorphotacticSuffixRule::new(30, "ı", MorphemeRole::Suffix, CAT_NOUN, "TR_ACC_VOICED")
                .with_allomorph(1, "p")
                .with_phon_constraints(PHON_BACK | PHON_VOICING, 0)
                .with_feat("Case", "Acc"),
            // Vowel-lengthening restoration (`almá` [5 B] + `val` [3 B] -> `alma` [4 B]).
            MorphotacticSuffixRule::new(30, "val", MorphemeRole::Suffix, CAT_NOUN, "HU_INS_LEN")
                .with_allomorph(1, "a")
                .with_phon_constraints(PHON_BACK, 0)
                .with_feat("Case", "Ins"),
            MorphotacticSuffixRule::new(10, "ler", MorphemeRole::Suffix, CAT_NOUN, "TR_PL_FRONT")
                .with_phon_constraints(PHON_FRONT, 0)
                .with_feat("Number", "Plur"),
        ];

        let engine = MorphotacticFstEngine::new("multi", roots.clone(), rules.clone()).unwrap();

        // 1. Multi-byte Turkish `'İ'` (2 bytes) -> `'i'` (1 byte) lookup preserves exact original bytes!
        let ist_text = "İstanbulda";
        let ist_word = engine
            .analyze_word_with_lookup(ist_text, 0..ist_text.len(), "istanbulda")
            .unwrap()
            .unwrap();
        assert_eq!(ist_word.lemma.as_deref(), Some("İstanbul"));
        let ist_ms =
            project_analyzed_word(ist_text, &ist_word, SegmentationGranularity::MorphemeSplit)
                .unwrap();
        let ist_pieces: Vec<&str> = ist_ms
            .iter()
            .map(|s| &ist_text[s.orig_span.clone()])
            .collect();
        assert_eq!(ist_pieces, vec!["İstanbul", "da"]);

        // 2. Multi-byte stem allomorph restoration (`"almával"` -> `"almá"` + `"val"`, lemma `"alma"`).
        let alma_text = "almával";
        let alma_word = engine
            .analyze_word(alma_text, 0..alma_text.len())
            .unwrap()
            .unwrap();
        assert_eq!(alma_word.lemma.as_deref(), Some("alma"));
        let alma_ms = project_analyzed_word(
            alma_text,
            &alma_word,
            SegmentationGranularity::MorphemeSplit,
        )
        .unwrap();
        let alma_pieces: Vec<&str> = alma_ms
            .iter()
            .map(|s| &alma_text[s.orig_span.clone()])
            .collect();
        assert_eq!(alma_pieces, vec!["almá", "val"]);

        // 3. Finnish case suffix stays attached in CliticSplit while `-kin` enclitic splits!
        let fi_text = "talossakin";
        let fi_word = engine
            .analyze_word(fi_text, 0..fi_text.len())
            .unwrap()
            .unwrap();
        let fi_cs =
            project_analyzed_word(fi_text, &fi_word, SegmentationGranularity::CliticSplit).unwrap();
        let fi_cs_pieces: Vec<&str> = fi_cs
            .iter()
            .map(|s| &fi_text[s.orig_span.clone()])
            .collect();
        assert_eq!(fi_cs_pieces, vec!["talossa", "kin"]);
        assert_eq!(fi_cs[0].lemma.as_deref(), Some("talo"));

        let fi_ms =
            project_analyzed_word(fi_text, &fi_word, SegmentationGranularity::MorphemeSplit)
                .unwrap();
        let fi_ms_pieces: Vec<&str> = fi_ms
            .iter()
            .map(|s| &fi_text[s.orig_span.clone()])
            .collect();
        assert_eq!(fi_ms_pieces, vec!["talo", "ssa", "kin"]);

        // 4. External synthetic `.hfstol` (`OmorfiBracketed`) overrides lemma/features cleanly.
        let hfstol_bytes = build_minimal_hfstol_bytes(
            true,
            &[(
                &["k", "ä", "s", "i", "k", "i", "n"],
                "[WORD_ID=käsi][UPOS=NOUN][NUM=SG][CASE=NOM][CLIT=KIN]",
                0.5,
            )],
        );
        let ext_engine = MorphotacticFstEngine::new("fi", roots, rules)
            .unwrap()
            .with_external_hfstol_reader(
                hfstol_bytes.as_slice(),
                FstAnalysisFormat::OmorfiBracketed,
                &SegmenterLimits::default(),
            )
            .unwrap();
        assert!(ext_engine.has_external_fst());

        let kasi_text = "käsikin";
        let kasi_word = ext_engine
            .analyze_word(kasi_text, 0..kasi_text.len())
            .unwrap()
            .unwrap();
        assert_eq!(kasi_word.lemma.as_deref(), Some("käsi"));
        assert_eq!(kasi_word.upos, Some(Pos::Noun));
        assert_eq!(kasi_word.feats.get("Clitic").map(Box::as_ref), Some("Kin"));
    }

    #[test]
    fn word_punct_scanner_preserves_indic_abugida_marks_avagraha_pulli_chillus_numerals_and_splits_dandas()
     {
        let scanner = WordPunctScanner::with_config(WordPunctScannerConfig::indic_abugida());
        let line = "धर्म தமிழ் വിദ്യാലയം कोऽहम् उ॰प्र॰ चेति। औषधम्॥ २५० ௨௱௫௰ ൲൰ ൳ रೋಬೋಟ್\u{200c}ಗಳನ್ನು";
        let tokens = scanner.scan_line(line);
        let pairs: Vec<(&str, ScannedTokenKind)> = tokens
            .iter()
            .map(|t| (&line[t.span.clone()], t.kind))
            .collect();

        assert_eq!(
            pairs,
            vec![
                ("धर्म", ScannedTokenKind::Word),
                ("தமிழ்", ScannedTokenKind::Word),
                ("വിദ്യാലയം", ScannedTokenKind::Word),
                ("कोऽहम्", ScannedTokenKind::Word),
                ("उ॰प्र॰", ScannedTokenKind::Word),
                ("चेति", ScannedTokenKind::Word),
                ("।", ScannedTokenKind::Punct),
                ("औषधम्", ScannedTokenKind::Word),
                ("॥", ScannedTokenKind::Punct),
                ("२५०", ScannedTokenKind::Numeric),
                ("௨௱௫௰", ScannedTokenKind::Numeric),
                ("൲൰", ScannedTokenKind::Numeric),
                ("൳", ScannedTokenKind::Numeric),
                ("रೋಬೋಟ್\u{200c}ಗಳನ್ನು", ScannedTokenKind::Word),
            ]
        );
    }

    #[test]
    fn sandhi_agglutinative_engine_projects_fused_atomic_vs_splittable_across_three_granularities()
    {
        use crate::norm::{IndicNormOptions, IndicScript, indic_normalize_view};

        const CAT_PART: u32 = 1 << 0;
        const CAT_NOUN: u32 = 1 << 1;
        const CAT_PRON: u32 = 1 << 2;

        let stems = vec![
            SandhiStemEntry::new("च", "च", "SA_PART")
                .with_upos(Pos::Cconj)
                .with_category_mask(CAT_PART),
            SandhiStemEntry::new("इति", "इति", "SA_PART")
                .with_upos(Pos::Part)
                .with_category_mask(CAT_PART),
            SandhiStemEntry::new("कः", "किम्", "SA_PRON")
                .with_upos(Pos::Pron)
                .with_category_mask(CAT_PRON)
                .with_feat("Case", "Nom"),
            SandhiStemEntry::new("अहम्", "अस्मद्", "SA_PRON")
                .with_upos(Pos::Pron)
                .with_category_mask(CAT_PRON)
                .with_feat("Person", "1"),
            SandhiStemEntry::new("राम", "राम", "SA_NOUN")
                .with_upos(Pos::Noun)
                .with_category_mask(CAT_NOUN),
            SandhiStemEntry::new("ആന", "ആന", "ML_NOUN")
                .with_upos(Pos::Noun)
                .with_category_mask(CAT_NOUN),
            SandhiStemEntry::new("അവൻ", "അവൻ", "ML_PRON")
                .with_upos(Pos::Pron)
                .with_category_mask(CAT_PRON),
        ];

        let affixes = vec![
            // Enclitic `-ഉം` after glide insertion (`ആനയും` -> `ആന` + `യും`, lemma `ഉം`).
            SandhiAffixRule::new(
                40,
                "യും",
                MorphemeRole::Enclitic,
                CAT_NOUN | CAT_PRON,
                "ML_CLIT_UM",
            )
            .with_canonical_lemma("ഉം")
            .with_feat("Clitic", "Um"),
            // Plural `-കൾ` (`ആനകൾ`) and accusative `-യെ` (`ആനകളെ` -> `-കളെ` or `-കൾ` + `-എ`).
            SandhiAffixRule::new(20, "स्य", MorphemeRole::Suffix, CAT_NOUN, "SA_GEN_SG")
                .with_feat("Case", "Gen")
                .with_feat("Number", "Sing"),
            // Dependent-vowel-initial instrumental `-ेण` (`रामेण`): starts with `े` (`U+0947` Mc),
            // so even in `MorphemeSplit` the abugida syllable integrity guard keeps it atomic!
            SandhiAffixRule::new(20, "ेण", MorphemeRole::Suffix, CAT_NOUN, "SA_INS_SG")
                .with_boundary_kind(SandhiBoundaryKind::Splittable)
                .with_feat("Case", "Ins")
                .with_feat("Number", "Sing"),
        ];

        let sandhi_rules = vec![
            // FusedAtomic vowel sandhi: `"चेति"` (`"च"` + `"इति"`, `a + i -> e` matra `े` U+0947).
            SandhiRewriteRule::new(
                "े",
                1,
                "",
                "इ",
                SandhiBoundaryKind::FusedAtomic,
                "SA_AC_GUNA_E",
            ),
            // Splittable visarga + avagraha sandhi: `"कोऽहम्"` -> `"को"` (`"कः"`) + `"ऽहम्"` (`"अहम्"`).
            SandhiRewriteRule::new(
                "ोऽ",
                1,
                "ः",
                "अ",
                SandhiBoundaryKind::Splittable,
                "SA_VISARGA_AVAGRAHA",
            ),
        ];

        let engine = SandhiAgglutinativeEngine::new("sa", stems, affixes, sandhi_rules).unwrap();

        // 1. `"चेति"` (`FusedAtomic`): remains a SINGLE surface token `"चेति"` across ALL 3
        //    granularities, with `lemma = "च+इति"`, `FusedMorphemes = "च+इति"`, and 2 sub_morphemes.
        let ceti = "चेति";
        let ceti_view = NormalizedView::identity(ceti);
        for gran in [
            SegmentationGranularity::WordWithMorph,
            SegmentationGranularity::CliticSplit,
            SegmentationGranularity::MorphemeSplit,
        ] {
            let spans = engine
                .analyze_and_project(&ceti_view, 0..ceti.len(), gran)
                .unwrap();
            assert_eq!(
                spans.len(),
                1,
                "FusedAtomic must stay atomic under {gran:?}"
            );
            assert_eq!(&ceti[spans[0].orig_span.clone()], "चेति");
            assert_eq!(spans[0].lemma.as_deref(), Some("च+इति"));
            assert_eq!(
                spans[0].feats.get("FusedMorphemes").map(Box::as_ref),
                Some("च+इति")
            );
            assert_eq!(spans[0].sub_morphemes.len(), 2);
            assert_eq!(spans[0].sub_morphemes[0].lemma.as_deref(), Some("च"));
            assert_eq!(spans[0].sub_morphemes[1].lemma.as_deref(), Some("इति"));
        }

        // 2. `"कोऽहम्"` (`Splittable`): single in `WordWithMorph`, splits into `"को"` + `"ऽहम्"`
        //    in `CliticSplit` and `MorphemeSplit`.
        let koham = "कोऽहम्";
        let koham_view = NormalizedView::identity(koham);
        let koham_wwm = engine
            .analyze_and_project(
                &koham_view,
                0..koham.len(),
                SegmentationGranularity::WordWithMorph,
            )
            .unwrap();
        assert_eq!(koham_wwm.len(), 1);
        assert_eq!(koham_wwm[0].sub_morphemes.len(), 2);

        let koham_cs = engine
            .analyze_and_project(
                &koham_view,
                0..koham.len(),
                SegmentationGranularity::CliticSplit,
            )
            .unwrap();
        let koham_surfaces: Vec<&str> = koham_cs
            .iter()
            .map(|s| &koham[s.orig_span.clone()])
            .collect();
        assert_eq!(koham_surfaces, vec!["को", "ऽहम्"]);
        assert_eq!(koham_cs[0].lemma.as_deref(), Some("किम्"));
        assert_eq!(koham_cs[1].lemma.as_deref(), Some("अस्मद्"));

        // 3. `"रामस्य"` vs `"रामेण"` in `CliticSplit` and `MorphemeSplit`:
        //    - `"रामस्य"` keeps suffix attached in `CliticSplit` (`lemma = "राम"`) and splits
        //      `["राम", "स्य"]` in `MorphemeSplit`.
        //    - `"रामेण"` keeps dependent-vowel-initial `ेण` attached even in `MorphemeSplit`!
        let ramasya = "रामस्य";
        let ramasya_view = NormalizedView::identity(ramasya);
        let rs_cs = engine
            .analyze_and_project(
                &ramasya_view,
                0..ramasya.len(),
                SegmentationGranularity::CliticSplit,
            )
            .unwrap();
        assert_eq!(rs_cs.len(), 1);
        assert_eq!(rs_cs[0].lemma.as_deref(), Some("राम"));
        assert_eq!(rs_cs[0].feats.get("Case").map(Box::as_ref), Some("Gen"));

        let rs_ms = engine
            .analyze_and_project(
                &ramasya_view,
                0..ramasya.len(),
                SegmentationGranularity::MorphemeSplit,
            )
            .unwrap();
        let rs_ms_surfaces: Vec<&str> = rs_ms
            .iter()
            .map(|s| &ramasya[s.orig_span.clone()])
            .collect();
        assert_eq!(rs_ms_surfaces, vec!["राम", "स्य"]);

        let ramena = "रामेण";
        let ramena_view = NormalizedView::identity(ramena);
        let rn_ms = engine
            .analyze_and_project(
                &ramena_view,
                0..ramena.len(),
                SegmentationGranularity::MorphemeSplit,
            )
            .unwrap();
        assert_eq!(
            rn_ms.len(),
            1,
            "dependent vowel matra must never detach alone"
        );
        assert_eq!(&ramena[rn_ms[0].orig_span.clone()], "रामेण");
        assert_eq!(rn_ms[0].lemma.as_deref(), Some("राम"));
        assert_eq!(rn_ms[0].feats.get("Case").map(Box::as_ref), Some("Ins"));
        assert_eq!(rn_ms[0].sub_morphemes.len(), 2);

        // 4. Malayalam archaic 9-byte ZWJ chillu (`"അവൻ\u{200D}"` = `\u{0D05}\u{0D35}\u{0D28}\u{0D4D}\u{200D}`)
        //    normalized to 3-byte atomic chillu (`"അവൻ"`) reverse-projects onto full 15 original bytes!
        let archaic_avan = "\u{0D05}\u{0D35}\u{0D28}\u{0D4D}\u{200D}";
        let ml_view = indic_normalize_view(
            archaic_avan,
            IndicScript::Malayalam,
            &IndicNormOptions::default(),
        );
        assert!(ml_view.is_modified());
        assert_eq!(ml_view.as_str(), "അവൻ");
        let ml_spans = engine
            .analyze_and_project(
                &ml_view,
                0..ml_view.as_str().len(),
                SegmentationGranularity::CliticSplit,
            )
            .unwrap();
        assert_eq!(ml_spans.len(), 1);
        assert_eq!(ml_spans[0].orig_span, 0..archaic_avan.len());
        assert_eq!(ml_spans[0].lemma.as_deref(), Some("അവൻ"));
    }

    #[test]
    fn sandhi_agglutinative_engine_enforces_bounds_tie_breaks_oov_guesser_user_stems_and_hfstol() {
        const CAT_NOUN: u32 = 1;

        // Homograph / equal-cost tie-break + depth/branch caps + OOV guesser + external overrides:
        let stems = vec![
            SandhiStemEntry::new("ಮನೆ", "ಮನೆ", "KN_NOUN")
                .with_upos(Pos::Noun)
                .with_category_mask(CAT_NOUN),
            // Two equal-cost stems of identical length to test lexicographic lemma tie-break:
            SandhiStemEntry::new("ಕರ", "ಕರ_b", "KN_B")
                .with_upos(Pos::Noun)
                .with_category_mask(CAT_NOUN),
            SandhiStemEntry::new("ಕರ", "ಕರ_a", "KN_A")
                .with_upos(Pos::Noun)
                .with_category_mask(CAT_NOUN),
        ];

        let affixes = vec![
            SandhiAffixRule::new(30, "ಗಳನ್ನು", MorphemeRole::Suffix, CAT_NOUN, "KN_PL_ACC")
                .with_feat("Case", "Acc")
                .with_feat("Number", "Plur")
                .with_cost(1_200),
            SandhiAffixRule::new(20, "ಯಲ್ಲಿ", MorphemeRole::Suffix, CAT_NOUN, "KN_LOC_GLIDE")
                .with_feat("Case", "Loc")
                .with_cost(1_000),
            SandhiAffixRule::new(10, "ಗಳು", MorphemeRole::Suffix, CAT_NOUN, "KN_PL")
                .with_feat("Number", "Plur")
                .with_cost(1_000),
        ];

        // Kannada phonological ending OOV stem guesser (`-ಎ` and inherent `-ಅ` base consonants).
        let guesser = Arc::new(PhonologicalSuffixGuesser::new(vec![
            SuffixEndingGuesserRule::exact_suffix("ೆ", 2, CAT_NOUN, "KN_GUESS_E")
                .with_upos(Pos::Noun)
                .with_cost_penalty(20_000),
            SuffixEndingGuesserRule::inherent_consonant_range(
                0x0C95,
                0x0CB9,
                2,
                CAT_NOUN,
                "KN_GUESS_A",
            )
            .with_upos(Pos::Noun)
            .with_cost_penalty(20_000),
        ]));

        let engine = SandhiAgglutinativeEngine::new("kn", stems, affixes, Vec::new())
            .unwrap()
            .with_oov_guesser(guesser);
        assert!(engine.is_oov_guesser_enabled());

        // 1. Lexicographic lemma tie-break (`"ಕರ_a"` beats `"ಕರ_b"` at equal cost/pieces/bytes).
        let kara_view = NormalizedView::identity("ಕರಗಳು");
        let kara_cands = engine
            .search_candidates(&kara_view, 0.."ಕರಗಳು".len())
            .unwrap();
        assert!(kara_cands.len() >= 2);
        assert_eq!(kara_cands[0].lemma_sequence[0].as_ref(), "ಕರ_a");

        // 2. Unseen stem `"ಶಾಲೆ"` in `"ಶಾಲೆಯಲ್ಲಿ"` is inferred by `PhonologicalSuffixGuesser`!
        let oov_word = "ಶಾಲೆಯಲ್ಲಿ";
        let oov_view = NormalizedView::identity(oov_word);
        let oov_cs = engine
            .analyze_and_project(
                &oov_view,
                0..oov_word.len(),
                SegmentationGranularity::CliticSplit,
            )
            .unwrap();
        assert_eq!(oov_cs.len(), 1);
        assert_eq!(oov_cs[0].lemma.as_deref(), Some("ಶಾಲೆ"));
        assert_eq!(oov_cs[0].upos, Some(Pos::Noun));
        assert_eq!(oov_cs[0].feats.get("Case").map(Box::as_ref), Some("Loc"));

        // Disabling OOV guesser falls back cleanly without error.
        let no_guess = engine.clone().with_enable_oov_guesser(false);
        assert!(!no_guess.is_oov_guesser_enabled());
        assert!(
            no_guess
                .search_candidates(&oov_view, 0..oov_word.len())
                .unwrap()
                .is_empty()
        );

        // 3. Depth cap `max_decomp_depth = 1` blocks 2-piece suffix stripping.
        let depth_1 = engine.clone().with_max_decomp_depth(1);
        assert!(
            depth_1
                .search_candidates(&NormalizedView::identity("ಮನೆಗಳು"), 0.."ಮನೆಗಳು".len())
                .unwrap()
                .is_empty()
        );

        // 4. Bounded user stem TSV loader (with UTF-8 BOM!) overrides OOV guesser and enforces caps.
        let user_tsv = "\u{FEFF}# Custom Kannada user stems\nಶಾಲೆ\tಶಾಲೆ_ಕಸ್ಟಮ್\tNOUN\t1\n";
        let with_user = engine
            .clone()
            .with_user_stems_reader(user_tsv.as_bytes(), &SegmenterLimits::default())
            .unwrap();
        let user_cs = with_user
            .analyze_and_project(
                &oov_view,
                0..oov_word.len(),
                SegmentationGranularity::CliticSplit,
            )
            .unwrap();
        assert_eq!(user_cs[0].lemma.as_deref(), Some("ಶಾಲೆ_ಕಸ್ಟಮ್"));

        let cap_err = engine.clone().with_user_stems_reader(
            user_tsv.as_bytes(),
            &SegmenterLimits::new().with_max_lexicon_entries(0),
        );
        assert!(matches!(cap_err, Err(SpacyError::InvalidInput(_))));

        // 5. External synthetic `.hfstol` (`TrMorphTagged` / `mlmorph` `<n><accusative>` style) override.
        let hfst_bytes =
            build_minimal_hfstol_bytes(true, &[(&["ആ", "ന", "യ", "െ"], "ആന<n><accusative>", 0.25)]);
        let hfst_engine = engine
            .with_external_hfstol_reader(
                hfst_bytes.as_slice(),
                FstAnalysisFormat::TrMorphTagged,
                &SegmenterLimits::default(),
            )
            .unwrap();
        assert!(hfst_engine.has_external_fst());
        let ml_word = "ആനയെ";
        let ml_spans = hfst_engine
            .analyze_and_project(
                &NormalizedView::identity(ml_word),
                0..ml_word.len(),
                SegmentationGranularity::CliticSplit,
            )
            .unwrap();
        assert_eq!(ml_spans.len(), 1);
        assert_eq!(ml_spans[0].lemma.as_deref(), Some("ആന"));
        assert_eq!(ml_spans[0].upos, Some(Pos::Noun));
        assert_eq!(ml_spans[0].feats.get("Case").map(Box::as_ref), Some("Acc"));
    }
}
