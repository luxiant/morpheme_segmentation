# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-28

### Added
- Release `morpheme_segmentation` `1.0.0` under Rust `1.95` (`edition = "2024"`), providing deterministic pure-Rust word and morpheme segmentation across 39 language families (40 ISO codes) with `default = ["all-languages"]` (including `bundled-dicts`) and selective Cargo feature flags (`lang-*`, `archetype-a` through `archetype-d`, `bundled-dicts`).
- Add the six-layer unidirectional segmentation architecture (`L0` `limits`/`diag` through `L5` `bridge`) and five-stage non-destructive pipeline (`SegmenterLimits`, `ScriptChunker`, `line_chunk_ranges`, piecewise monotonic `NormalizedView` reverse projection, `RawSegmenter` with `SegmentationGranularity::{WordWithMorph, CliticSplit, MorphemeSplit}`, and Stage 4 `build_lossless_doc` guaranteeing `Doc::text() == input`).
- Add Layer 2 immutable lexicon and transducer primitives (`SafeDoubleArrayTrie`, zero-allocation `PrefixMatchIter`, pure-Rust `.hfstol` binary `FstRuntime` supporting all six Flag Diacritic operators and fixed-point `i64` weight quantization, and streaming `BoundedResourceLoader`).
- Add Archetype A static rule-pack compilation (`engines::rule_pack`: `RulePackSpec`, `RulePackLanguageSpec`, `BasePunctuationPreset`, `MorphParadigmAnalyzer`, `LatinEncliticOptions`, and `bn_normalize_view`) across 25 languages (`bg`, `bn`, `ca`, `cs`, `da`, `de`, `el`, `en`, `es`, `fr`, `hr`, `it`, `la`, `lt`, `mk`, `nb`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `uk`).
- Add Archetype B agglutinative, clitic, RTL, and morphotactic FST segmentation (`engines::affix_fst`: `WordPunctScanner`, monotonic `RtlCharNormalizer`, `AffixRuleMachine`, three-slot `CliticCompatibilityEngine` with external BAMA and ALMORGEANA `.db` loaders, and `MorphotacticFstEngine` with external `.hfstol` tag adapters) across 9 language families and 10 ISO codes (`ar`, `fa`, `fi`, `he`, `hu`, `id`, `ms`, `tl`, `tr`, `ur`).
- Add Archetype C unspaced and syllable-combining dictionary-graph segmentation (`engines::trie_dag`: `DagShortestPathSolver`, `Q40` integer `DagWeightedDpSolver`, single-trie `BiMmSolver`, and flat-arena `ScrdrTree`) across Thai (`th`), Chinese (`zh`), and Vietnamese (`vi`).
- Add Archetype D morphological lattice segmentation (`engines::morph_lattice`: bounded `MorphLattice`, `HeuristicProfileScorer`, `StaticMatrixScorer` with `PROHIBITED_EDGE_PENALTY`, `CharCategoryOovProvider`, `NumericParser`, `JoinNumericPass`, `JoinKatakanaOovPass`, `JapaneseSplitMode::{A, B, C}`, and external MeCab/`mecab-ko`/UniDic/Sudachi CSV `StaticLatticeDictionary` loader) across Korean (`ko`) and Japanese (`ja`).
- Bundle 14 attributed compressed core lexicons (`resources/*.zlib`, each capped at 2 MiB uncompressed) behind `bundled-dicts`, with in-memory and external lexicon overrides exposed through language-specific `*Options` and `BlankOptions`.
- Add pluggable `spacy-resf` Layer 5 pipeline adapters (`SegmenterDocTokenizer`, `@tokenizers` factory `"morpheme_segmentation.SegmenterTokenizer.v1"`, `register_segmenter_languages`, `register_segmenter_registries`, `register_morpheme_extensions` for `Token._.morphemes`, `blank`, and `blank_with_options`).
- Add standalone offline runnable examples (`examples/basic_segmentation.rs`, `examples/morpheme_granularity.rs`, `examples/pipeline_integration.rs`), crate-wide Rustdoc documentation with `missing_docs = "deny"` and `broken_intra_doc_links = "deny"`, and dependency-free `cargo xtask` verification commands (`check-ledger`, `ci`, `release-check`).

### Security
- Enforce `#![deny(unsafe_code)]` across all library, example, benchmark, and `xtask` targets, excluding memory-mapped (`mmap`) loaders and C/C++ FFI.
- Enforce explicit byte, entry, depth, visit, and lattice-edge bounds (`SegmenterLimits` and `BoundedResourceLoader`) across input text (16 MiB default), external dictionaries, `.hfstol` transducers, `ScrdrTree` rule depth (64), and zlib decompression streams.
- Reject silent whitespace or empty-dictionary fallback: disabled or unregistered language codes return domain error `E048`, and dictionary-backed segmenters compiled without `bundled-dicts` return `SpacyError::Config` unless an explicit custom or external lexicon is configured.

### Scope Notes
- All Rust source code is licensed under `Apache-2.0`; the composite package SPDX expression (`Apache-2.0 AND CC-BY-4.0 AND CC-BY-SA-4.0`) covers the attributed vocabulary archives embedded when `bundled-dicts` is enabled (itemized in `NOTICE`). Building with `default-features = false` without `bundled-dicts` compiles pure `Apache-2.0` code only.
- Neural network tokenizers (`SentencePiece`), statistical disambiguation models, runtime parameter learners (`L-BFGS`), and `AGPL`/`GPL`/`LGPL` or non-commercial (`CC BY-NC-*`, `VLSP 2013`) assets are permanently excluded; full external dictionaries (`mecab-ipadic`, `SudachiDict`, `mecab-ko-dic`, BAMA, ALMORGEANA `.db`, `.hfstol`) load at runtime via `BoundedResourceLoader`.
