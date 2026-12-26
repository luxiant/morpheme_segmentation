//! Pure-Rust rule-based word and morpheme segmentation infrastructure across 39 language
//! groups for [`spacy-resf`](https://docs.rs/spacy-resf).
//!
//! `spacy-resf-segmenters` (`spacy_segmenters`) isolates non-neural multilingual tokenization
//! and morphological analysis in an `Apache-2.0` satellite crate with unidirectional
//! dependencies on the MIT `spacy-resf` core crates (`spacy-resf-infra`, `spacy-resf-core`,
//! `spacy-resf-language`, and `spacy-resf-rules`).
//!
//! # Design Guarantees
//!
//! - **Safe Rust boundary:** Enforces `#![deny(unsafe_code)]` across every library and workspace target.
//! - **Lossless original text reconstruction:** Every normalization path and whitespace rule
//!   projects byte offsets back to valid UTF-8 boundaries so `Doc::text() == input` holds
//!   without empty-token (`E031`) failures.
//! - **Deterministic, non-ML execution:** Excludes neural weights, runtime training, and
//!   randomized `HashMap` iteration in favor of `BTreeMap` collections and fixed-point `i64`
//!   lattice scoring.
//! - **Lock-free concurrency and bounded I/O:** Shares lexicons and engines through immutable
//!   `Arc` buffers (`Send + Sync`) while enforcing explicit [`SegmenterLimits`] across input
//!   text, external files, and zlib decompression.
//!
//! # Feature Flags
//!
//! | Feature | Default | Effect | Dependency Impact |
//! | --- | --- | --- | --- |
//! | `default` | Yes | Enables `archetype-a` and `bundled-dicts` | Core `spacy-resf-*` crates only |
//! | `bundled-dicts` | Yes | Enables permissive embedded core lexicons (up to 2 MiB per language) | None |
//! | `archetype-a` | Yes | Enables `engines::rule_pack` compiler (`RulePackSpec`, `RulePackLanguageSpec`) | None |
//! | `archetype-b` | No | Enables `engines::affix_fst` contracts (9 agglutinative/clitic language groups) | None |
//! | `archetype-c` | No | Enables `engines::trie_dag` contracts (3 unspaced/syllable graph languages) | None |
//! | `archetype-d` | No | Enables `engines::morph_lattice` contracts (Korean and Japanese lattice engines) | None |
//! | `lang-<iso>` | No | Selects an individual language (`lang-en`, `lang-fr`, `lang-de`, `lang-ko`, `lang-ms` -> `lang-id`, etc.) | Activates matching `archetype-*` |
//! | `all-languages` | No | Enables all 40 `lang-*` flags across all 39 language groups | Core `spacy-resf-*` crates only |
//!
//! # Quick Start
//!
//! ```rust
//! use std::sync::Arc;
//! use spacy_infra::error::Result;
//! use spacy_segmenters::{
//!     BlankOptions, NormalizedView, RawMorphemeSpan, RawSegmenter, SegmentationGranularity,
//!     SegmenterLimits, language_with_segmenter,
//! };
//!
//! struct WhitespaceDemoSegmenter;
//!
//! impl RawSegmenter for WhitespaceDemoSegmenter {
//!     fn lang_code(&self) -> &str {
//!         "xx"
//!     }
//!
//!     fn segment_normalized(
//!         &self,
//!         view: &NormalizedView<'_>,
//!         _granularity: SegmentationGranularity,
//!         _limits: &SegmenterLimits,
//!     ) -> Result<Vec<RawMorphemeSpan>> {
//!         let text = view.as_str();
//!         let mut spans = Vec::new();
//!         let mut start: Option<usize> = None;
//!         for (idx, ch) in text.char_indices() {
//!             if ch.is_whitespace() {
//!                 if let Some(s) = start.take() {
//!                     spans.push(RawMorphemeSpan::new(view.project_to_original(s..idx)?, "WS"));
//!                 }
//!             } else if start.is_none() {
//!                 start = Some(idx);
//!             }
//!         }
//!         if let Some(s) = start {
//!             spans.push(RawMorphemeSpan::new(view.project_to_original(s..text.len())?, "WS"));
//!         }
//!         Ok(spans)
//!     }
//! }
//!
//! # fn main() -> Result<()> {
//! let nlp = language_with_segmenter(
//!     "xx",
//!     Arc::new(WhitespaceDemoSegmenter),
//!     BlankOptions::new().with_register_extensions(true),
//! )?;
//! let doc = nlp.call("Hello\u{3000}Rust!")?;
//! assert_eq!(doc.text(), "Hello\u{3000}Rust!");
//! assert_eq!(doc.len(), 3);
//! # Ok(())
//! # }
//! ```
//!
//! # Modules
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`limits`] | Defensive input, external resource, lexicon, and lattice size bounds ([`SegmenterLimits`]) |
//! | [`diag`] | Deterministic diagnostic trace types ([`ExplainStep`]) |
//! | [`span`] | Original-byte morpheme spans ([`RawMorphemeSpan`]) and monotonic UTF-8 boundary checks |
//! | [`norm`] | Piecewise monotonic normalization view ([`NormalizedView`]) with reverse byte projection |
//! | [`chunk`] | Linear-time paragraph and Unicode script-transition chunking ([`ScriptChunker`]) |
//! | [`lexicon`] | Immutable [`SafeDoubleArrayTrie`], [`FstRuntime`], and [`BoundedResourceLoader`] |
//! | [`engines`] | [`RawSegmenter`] trait, [`SegmentationGranularity`], five-stage pipeline driver, and Archetypes A–D |
//! | [`langs`] | Static 39-language-group (40 ISO code) catalog and explicit error routing |
//! | [`bridge`] | Lossless [`Doc`](spacy_core::Doc) builder, [`SegmenterDocTokenizer`], `Token._.morphemes`, and registry integration |
//!
//! # Compatibility and Integration Notes
//!
//! - Avoids global mutable singletons: register languages and factories into caller-owned
//!   [`LanguageRegistry`](spacy_language::LanguageRegistry) and
//!   [`RegistryHub`](spacy_infra::registry::RegistryHub) instances, or call [`blank`] /
//!   [`blank_with_options`] for self-contained setup.
//! - Active rule-pack language modules (`bg`, `bn`, `ca`, `cs`, `da`, `de`, `el`, `en`, `es`,
//!   `fr`, `hr`, `it`, `la`, `lt`, `mk`, `nb`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`,
//!   and `uk` — 25 languages total) instantiate validated `spacy-resf-language` tokenizers
//!   directly via [`blank`] or [`register_segmenter_languages`] when their corresponding
//!   `lang-<iso>` Cargo features are enabled.
//! - Deferred language packs (`15` remaining cataloged ISO codes across `14` language groups)
//!   never fall back silently to whitespace splitting; requesting an unimplemented pack returns
//!   [`SpacyError::Unimplemented`](spacy_infra::error::SpacyError::Unimplemented), while disabled
//!   or unknown ISO codes return [`SpacyError::Domain`](spacy_infra::error::SpacyError::Domain) (`E048`).

#![deny(unsafe_code)]

// DD:F-1 — Restrict crate source and bundled-dicts assets strictly to Apache-2.0-compatible permissive licenses.
// DD:F-4 — Enforce #![deny(unsafe_code)] and edition 2024 stable Rust across all crate targets.
// DD:DQ-1 — Publish crate under Apache-2.0 with unidirectional dependency on MIT spacy-resf core crates.
// DD:DQ-2 — Expose spacy_segmenters library crate from workspace root alongside crates/xtask.
// DD:DQ-3 — Consume spacy-resf-infra, spacy-resf-core, spacy-resf-language, and spacy-resf-rules via SemVer 1.x workspace dependencies.
// DD:DQ-9 — Organize crate into six unidirectional acyclic layers (L0 limits/diag through L5 bridge).
// DD:DQ-12 — Gate engines, bundled dictionaries, and 39 language families behind three-tier Cargo feature flags.
// DD:rej:copyleft-crate-license — Reject GPL/LGPL crate licensing in favor of standalone Apache-2.0 distribution.

pub mod bridge;
pub mod chunk;
pub mod diag;
pub mod engines;
pub mod langs;
pub mod lexicon;
pub mod limits;
pub mod norm;
pub mod span;

#[cfg(feature = "archetype-a")]
pub use bridge::annotate_doc_with_paradigm_analyzer;
pub use bridge::{
    BlankOptions, MORPHEMES_EXTENSION_NAME, MorphemeRecord, SEGMENTER_TOKENIZER_FACTORY,
    SegmenterDocTokenizer, SegmenterLanguageSpec, blank, blank_with_options, build_lossless_doc,
    get_token_morphemes, language_with_segmenter, register_morpheme_extensions,
    register_segmenter_languages, register_segmenter_registries, set_token_morphemes,
};
pub use chunk::{ScriptChunker, ScriptGroup};
pub use diag::ExplainStep;
#[cfg(feature = "archetype-a")]
pub use engines::rule_pack::{
    BaseExceptionFilterFn, BasePunctuationPreset, IsCurrencyFn, LikeNumFn, MorphParadigmAnalyzer,
    MorphParadigmCandidate, RulePackLanguageSpec, RulePackSpec, StaticExceptionRule,
    StaticExceptionToken, StaticNormEntry,
};
pub use engines::{
    EngineArchetype, RawSegmenter, SegmentationGranularity, run_segmentation_pipeline,
};
#[cfg(feature = "lang-bn")]
pub use langs::a::bn::{
    BengaliNormalizeOptions, bn_normalize_view, bn_normalize_view_with_options,
};
#[cfg(feature = "lang-la")]
pub use langs::a::la::{LatinEncliticOptions, segment_latin_enclitic_spans, split_latin_enclitic};
pub use langs::{
    LANGUAGE_CATALOG, LanguageCatalogEntry, create_language_spec, create_raw_segmenter,
    lookup_catalog_entry,
};
pub use lexicon::{
    BoundedResourceLoader, FstOutput, FstRuntime, FstState, FstTransition, MAX_BUNDLED_DICT_BYTES,
    SafeDoubleArrayTrie, TrieMatch,
};
pub use limits::SegmenterLimits;
pub use norm::{EditSegment, NormalizedView};
pub use span::{RawMorphemeSpan, validate_monotonic_spans};
