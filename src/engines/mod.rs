//! Shared segmentation traits, granularity contracts, five-stage pipeline driver, and archetype engines.
//!
//! Defines [`EngineArchetype`], [`SegmentationGranularity`], [`RawSegmenter`], and
//! [`run_segmentation_pipeline`], alongside feature-gated engine modules for Archetypes A–D.
//! Layer 3 modules never depend on `spacy_language::Language`.

use spacy_infra::error::{Result, SpacyError};

use crate::chunk::ScriptChunker;
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::{RawMorphemeSpan, validate_monotonic_spans};

// DD:DQ-8 — Freeze SegmentationGranularity defaults (CliticSplit for Archetype B, MorphemeSplit for Archetype D).
// DD:DQ-9 — Keep Layer 3 RawSegmenter and archetype engines independent of spacy_language::Language.
// DD:DQ-10 — Drive Stages 0 through 3 deterministically across ScriptChunker and NormalizedView.

#[cfg(feature = "archetype-b")]
pub mod affix_fst;
#[cfg(feature = "archetype-d")]
pub mod morph_lattice;
#[cfg(feature = "archetype-a")]
pub mod rule_pack;
#[cfg(feature = "archetype-c")]
pub mod trie_dag;

/// Pure-Rust segmentation engine family classifying each of the 39 supported language groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EngineArchetype {
    /// Whitespace, regular-expression affix, and exception rule-pack engine (25 languages).
    ArchetypeA,
    /// Agglutinative affix-stripping, clitic compatibility, and pure-Rust FST engine (9 language groups).
    ArchetypeB,
    /// Unspaced and syllable-combining Double-Array Trie / DAG / SCRDR engine (3 languages).
    ArchetypeC,
    /// Korean and Japanese candidate lattice and deterministic integer Viterbi engine (2 languages).
    ArchetypeD,
}

impl EngineArchetype {
    /// Returns the canonical default [`SegmentationGranularity`] for this engine archetype.
    #[must_use]
    pub const fn default_granularity(self) -> SegmentationGranularity {
        match self {
            Self::ArchetypeA | Self::ArchetypeC => SegmentationGranularity::WordWithMorph,
            Self::ArchetypeB => SegmentationGranularity::CliticSplit,
            Self::ArchetypeD => SegmentationGranularity::MorphemeSplit,
        }
    }

    /// Returns the Cargo feature flag gating this archetype (`"archetype-a"` .. `"archetype-d"`).
    #[must_use]
    pub const fn feature_name(self) -> &'static str {
        match self {
            Self::ArchetypeA => "archetype-a",
            Self::ArchetypeB => "archetype-b",
            Self::ArchetypeC => "archetype-c",
            Self::ArchetypeD => "archetype-d",
        }
    }
}

/// Output token boundary granularity shared by Archetype B and Archetype D engines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum SegmentationGranularity {
    /// Emit surface word tokens while storing stems, inflectional features, and sub-morphemes in metadata.
    #[default]
    WordWithMorph,
    /// Split syntactically independent surface clitics into separate tokens while keeping fused stems intact.
    CliticSplit,
    /// Split text into fine-grained lexical and functional morpheme tokens (default for Korean and Japanese).
    MorphemeSplit,
}

impl SegmentationGranularity {
    /// Returns the canonical configuration identifier for this granularity variant.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WordWithMorph => "word_with_morph",
            Self::CliticSplit => "clitic_split",
            Self::MorphemeSplit => "morpheme_split",
        }
    }

    /// Parses a [`SegmentationGranularity`] from its canonical string name without silent fallback.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `raw` does not match one of the three known names.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "word_with_morph" => Ok(Self::WordWithMorph),
            "clitic_split" => Ok(Self::CliticSplit),
            "morpheme_split" => Ok(Self::MorphemeSplit),
            other => Err(SpacyError::InvalidInput(format!(
                "unknown segmentation granularity '{other}' (expected 'word_with_morph', 'clitic_split', or 'morpheme_split')"
            ))),
        }
    }
}

/// Thread-safe low-level segmentation interface producing original-byte [`RawMorphemeSpan`] slices.
///
/// # Thread Safety & Determinism
///
/// Implementations must satisfy `Send + Sync` without hidden mutable state and return identical
/// spans for identical `(chunk, granularity, limits)` inputs across threads.
pub trait RawSegmenter: Send + Sync {
    /// Returns the canonical ISO language code handled by this segmenter.
    fn lang_code(&self) -> &str;

    /// Returns the default [`SegmentationGranularity`] used when callers do not override it.
    fn default_granularity(&self) -> SegmentationGranularity {
        SegmentationGranularity::WordWithMorph
    }

    /// Performs Stage 1 piecewise monotonic normalization over `chunk`.
    ///
    /// Defaults to [`NormalizedView::identity`] (`Cow::Borrowed` zero-copy fast path).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError`] if a custom normalizer detects invalid edit boundaries.
    fn normalize<'a>(&self, chunk: &'a str) -> Result<NormalizedView<'a>> {
        Ok(NormalizedView::identity(chunk))
    }

    /// Runs Stage 2 matching and Stage 3 granularity projection over `view`, returning spans
    /// projected back into `view.original()` byte coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError`] if lattice limits are exceeded or reverse projection fails.
    fn segment_normalized(
        &self,
        view: &NormalizedView<'_>,
        granularity: SegmentationGranularity,
        limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>>;
}

/// Executes Stages 0 through 3 of the non-destructive segmentation pipeline over `text`.
///
/// 1. **Stage 0 (`InputGuard` + [`ScriptChunker`])**: Validates `text.len() <= limits.max_input_bytes`
///    and partitions `text` at paragraph newlines and script transitions.
/// 2. **Stage 1 ([`RawSegmenter::normalize`])**: Builds a [`NormalizedView`] per chunk (`Cow::Borrowed` when unchanged).
/// 3. **Stages 2 & 3 ([`RawSegmenter::segment_normalized`])**: Segments each normalized chunk, shifts
///    chunk-relative byte offsets into document-global coordinates, and validates monotonic UTF-8 bounds.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `text` exceeds `limits.max_input_bytes` or if any emitted
/// span violates non-empty, monotonic UTF-8 boundary invariants.
pub fn run_segmentation_pipeline(
    segmenter: &dyn RawSegmenter,
    text: &str,
    granularity: SegmentationGranularity,
    limits: &SegmenterLimits,
) -> Result<Vec<RawMorphemeSpan>> {
    limits.validate_input_len(text)?;
    if text.is_empty() {
        return Ok(Vec::new());
    }

    let chunker = ScriptChunker::new();
    let chunks = chunker.chunk(text);
    let mut all_spans = Vec::new();

    for chunk_range in chunks {
        let chunk_slice = &text[chunk_range.clone()];
        let view = segmenter.normalize(chunk_slice)?;
        let chunk_spans = segmenter.segment_normalized(&view, granularity, limits)?;
        validate_monotonic_spans(chunk_slice, &chunk_spans)?;

        let base_offset = chunk_range.start;
        for mut span in chunk_spans {
            span.orig_span =
                (base_offset + span.orig_span.start)..(base_offset + span.orig_span.end);
            all_spans.push(span);
        }
    }

    validate_monotonic_spans(text, &all_spans)?;
    Ok(all_spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn granularity_defaults_and_strict_parsing_match_contract() {
        assert_eq!(
            EngineArchetype::ArchetypeA.default_granularity(),
            SegmentationGranularity::WordWithMorph
        );
        assert_eq!(
            EngineArchetype::ArchetypeB.default_granularity(),
            SegmentationGranularity::CliticSplit
        );
        assert_eq!(
            EngineArchetype::ArchetypeC.default_granularity(),
            SegmentationGranularity::WordWithMorph
        );
        assert_eq!(
            EngineArchetype::ArchetypeD.default_granularity(),
            SegmentationGranularity::MorphemeSplit
        );

        for g in [
            SegmentationGranularity::WordWithMorph,
            SegmentationGranularity::CliticSplit,
            SegmentationGranularity::MorphemeSplit,
        ] {
            assert_eq!(SegmentationGranularity::parse(g.as_str()).unwrap(), g);
        }
        assert!(matches!(
            SegmentationGranularity::parse("unknown_mode"),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
