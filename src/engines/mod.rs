//! Shared segmentation traits, granularity contracts, five-stage pipeline driver, and archetype engines.
//!
//! Defines [`EngineArchetype`], [`SegmentationGranularity`], [`RawSegmenter`], and
//! [`run_segmentation_pipeline`], alongside feature-gated engine modules for Archetypes A–D.
//! Layer 3 modules never depend on `spacy_language::Language`.

use std::ops::Range;

use spacy_infra::error::{Result, SpacyError};

use crate::chunk::ScriptChunker;
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::{RawMorphemeSpan, validate_monotonic_spans};

// DD:DQ-8 — Freeze SegmentationGranularity defaults (CliticSplit for Archetype B, MorphemeSplit for Archetype D).
// DD:DQ-9 — Keep Layer 3 RawSegmenter and archetype engines independent of spacy_language::Language.
// DD:DQ-10 — Drive Stages 0 through 3 deterministically across chunking and NormalizedView.
// DD:DQ-33 — Provide RawSegmenter::chunk_ranges so Archetype C segmenters chunk only at line breaks.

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

    /// Partitions `text` into coarse Stage 0 UTF-8 byte ranges before normalization and search.
    ///
    /// Defaults to [`ScriptChunker::chunk`], splitting at paragraph breaks and script transitions.
    /// Unspaced mixed-script engines override this hook to split strictly on line breaks (`\r\n`
    /// and `\n`) so inline multi-script vocabulary and lookahead context remain intact.
    fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
        ScriptChunker::new().chunk(text)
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
/// 1. **Stage 0 (`InputGuard` + [`RawSegmenter::chunk_ranges`])**: Validates
///    `text.len() <= limits.max_input_bytes` and partitions `text` via the segmenter's chunking
///    hook (defaulting to [`ScriptChunker`]).
/// 2. **Stage 1 ([`RawSegmenter::normalize`])**: Builds a [`NormalizedView`] per chunk (`Cow::Borrowed` when unchanged).
/// 3. **Stages 2 & 3 ([`RawSegmenter::segment_normalized`])**: Segments each normalized chunk, shifts
///    chunk-relative byte offsets into document-global coordinates, and validates monotonic UTF-8 bounds.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `text` exceeds `limits.max_input_bytes`, if
/// [`RawSegmenter::chunk_ranges`] returns empty, overlapping, or non-UTF-8-aligned ranges, or if
/// any emitted span violates non-empty, monotonic UTF-8 boundary invariants.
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

    let chunks = segmenter.chunk_ranges(text);
    let mut all_spans = Vec::new();
    let mut prev_chunk_end = 0usize;

    for (idx, chunk_range) in chunks.into_iter().enumerate() {
        if chunk_range.start >= chunk_range.end
            || chunk_range.end > text.len()
            || chunk_range.start < prev_chunk_end
            || !text.is_char_boundary(chunk_range.start)
            || !text.is_char_boundary(chunk_range.end)
        {
            return Err(SpacyError::InvalidInput(format!(
                "invalid Stage 0 chunk[{idx}] ({}..{}) for input length {} (previous end {prev_chunk_end})",
                chunk_range.start,
                chunk_range.end,
                text.len()
            )));
        }
        prev_chunk_end = chunk_range.end;

        let chunk_slice = &text[chunk_range.clone()];
        let view = segmenter.normalize(chunk_slice)?;
        let chunk_spans = segmenter.segment_normalized(&view, granularity, limits)?;
        validate_monotonic_spans(chunk_slice, &chunk_spans)?;

        let base_offset = chunk_range.start;
        for mut span in chunk_spans {
            span.orig_span =
                (base_offset + span.orig_span.start)..(base_offset + span.orig_span.end);
            for sub in &mut span.sub_morphemes {
                sub.orig_span =
                    (base_offset + sub.orig_span.start)..(base_offset + sub.orig_span.end);
            }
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

    struct DefaultChunkEchoSegmenter;

    impl RawSegmenter for DefaultChunkEchoSegmenter {
        fn lang_code(&self) -> &str {
            "xx"
        }

        fn segment_normalized(
            &self,
            view: &NormalizedView<'_>,
            _granularity: SegmentationGranularity,
            _limits: &SegmenterLimits,
        ) -> Result<Vec<RawMorphemeSpan>> {
            let s = view.as_str();
            let mut spans = Vec::new();
            let mut start: Option<usize> = None;
            for (idx, ch) in s.char_indices() {
                if ch.is_whitespace() {
                    if let Some(st) = start.take() {
                        spans.push(RawMorphemeSpan::new(
                            view.project_to_original(st..idx)?,
                            "DEF",
                        ));
                    }
                } else if start.is_none() {
                    start = Some(idx);
                }
            }
            if let Some(st) = start {
                spans.push(RawMorphemeSpan::new(
                    view.project_to_original(st..s.len())?,
                    "DEF",
                ));
            }
            Ok(spans)
        }
    }

    struct LineOnlyChunkSegmenter;

    impl RawSegmenter for LineOnlyChunkSegmenter {
        fn lang_code(&self) -> &str {
            "zh"
        }

        fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
            let mut out = Vec::new();
            let bytes = text.as_bytes();
            let mut line_start = 0usize;
            let mut i = 0usize;
            while i < bytes.len() {
                if bytes[i] == b'\n' {
                    let line_end = if i > line_start && bytes[i - 1] == b'\r' {
                        i - 1
                    } else {
                        i
                    };
                    if line_start < line_end {
                        out.push(line_start..line_end);
                    }
                    line_start = i + 1;
                }
                i += 1;
            }
            if line_start < bytes.len() {
                out.push(line_start..bytes.len());
            }
            out
        }

        fn segment_normalized(
            &self,
            view: &NormalizedView<'_>,
            _granularity: SegmentationGranularity,
            _limits: &SegmenterLimits,
        ) -> Result<Vec<RawMorphemeSpan>> {
            DefaultChunkEchoSegmenter.segment_normalized(
                view,
                SegmentationGranularity::WordWithMorph,
                &SegmenterLimits::default(),
            )
        }
    }

    struct InvalidChunkSegmenter;

    impl RawSegmenter for InvalidChunkSegmenter {
        fn lang_code(&self) -> &str {
            "xx"
        }

        fn chunk_ranges(&self, _text: &str) -> Vec<Range<usize>> {
            std::iter::once(0..1).collect() // Invalid UTF-8 boundary inside 3-byte Han character.
        }

        fn segment_normalized(
            &self,
            _view: &NormalizedView<'_>,
            _granularity: SegmentationGranularity,
            _limits: &SegmenterLimits,
        ) -> Result<Vec<RawMorphemeSpan>> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn chunk_ranges_hook_keeps_default_script_splitting_and_preserves_mixed_script_lines_on_override()
     {
        let text = "B超 100%\r\nHelloๆ";
        let limits = SegmenterLimits::default();

        // Default ScriptChunker splits Latin "B" from Han "超" and Latin "Hello" from Thai "ๆ".
        let default_spans = run_segmentation_pipeline(
            &DefaultChunkEchoSegmenter,
            text,
            SegmentationGranularity::WordWithMorph,
            &limits,
        )
        .unwrap();
        let default_surfaces: Vec<&str> = default_spans
            .iter()
            .map(|s| &text[s.orig_span.clone()])
            .collect();
        assert_eq!(default_surfaces, vec!["B", "超", "100%", "Hello", "ๆ"]);

        // Line-only chunk_ranges override preserves inline mixed-script runs intact per line.
        let line_spans = run_segmentation_pipeline(
            &LineOnlyChunkSegmenter,
            text,
            SegmentationGranularity::WordWithMorph,
            &limits,
        )
        .unwrap();
        let line_surfaces: Vec<&str> = line_spans
            .iter()
            .map(|s| &text[s.orig_span.clone()])
            .collect();
        assert_eq!(line_surfaces, vec!["B超", "100%", "Helloๆ"]);

        // Malformed UTF-8 chunk range fails with InvalidInput instead of panicking.
        assert!(matches!(
            run_segmentation_pipeline(
                &InvalidChunkSegmenter,
                "超",
                SegmentationGranularity::WordWithMorph,
                &limits,
            ),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    #[cfg(feature = "archetype-c")]
    #[test]
    fn trie_dag_line_chunk_ranges_integrates_with_pipeline_driver() {
        struct ArchetypeCLineDemo;

        impl RawSegmenter for ArchetypeCLineDemo {
            fn lang_code(&self) -> &str {
                "zh"
            }

            fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
                super::trie_dag::line_chunk_ranges(text)
            }

            fn segment_normalized(
                &self,
                view: &NormalizedView<'_>,
                granularity: SegmentationGranularity,
                limits: &SegmenterLimits,
            ) -> Result<Vec<RawMorphemeSpan>> {
                DefaultChunkEchoSegmenter.segment_normalized(view, granularity, limits)
            }
        }

        let text = "\nB超 100%\r\n\nHelloๆ\n";
        let spans = run_segmentation_pipeline(
            &ArchetypeCLineDemo,
            text,
            SegmentationGranularity::WordWithMorph,
            &SegmenterLimits::default(),
        )
        .unwrap();
        let surfaces: Vec<&str> = spans.iter().map(|s| &text[s.orig_span.clone()]).collect();
        assert_eq!(surfaces, vec!["B超", "100%", "Helloๆ"]);
    }
}
