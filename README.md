# spacy-resf-segmenters

[![Crates.io](https://img.shields.io/crates/v/spacy-resf-segmenters.svg?style=flat)](https://crates.io/crates/spacy-resf-segmenters)
[![docs.rs](https://img.shields.io/docsrs/spacy-resf-segmenters?style=flat)](https://docs.rs/spacy-resf-segmenters)
[![CI](https://img.shields.io/github/actions/workflow/status/luxiant/morpheme_segmenter/ci.yml?style=flat)](https://github.com/luxiant/morpheme_segmenter/actions)
[![MSRV](https://img.shields.io/badge/MSRV-1.95-blue?style=flat)](#installation)
[![License](https://img.shields.io/crates/l/spacy-resf-segmenters.svg?style=flat)](LICENSE)

`spacy-resf-segmenters` (`spacy_segmenters`) is a pure-Rust rule-based word and morpheme segmentation crate targeting 39 language groups (40 ISO codes) for [`spacy-resf`](https://crates.io/crates/spacy-resf) v1.0 pipelines (aligned with Python `spaCy` v3 conventions). Released as an independent `Apache-2.0` satellite crate, it maintains unidirectional dependencies on the MIT `spacy-resf` core crates without adding neural runtimes, C/C++ bindings, or copyleft assets.

## Design Guarantees

- `#![deny(unsafe_code)]` enforced across all library, benchmark, and workspace automation targets.
- Lossless character and byte reconstruction (`Doc::text() == input`) across normalization edits (diacritic removal, character repetition collapsing, ZWNJ boundary substitution, and fullwidth folding) through piecewise monotonic [`NormalizedView`] reverse projection.
- Non-ML deterministic execution backed exclusively by `BTreeMap` collections, immutable [`SafeDoubleArrayTrie`] and [`FstRuntime`] tables, and fixed-point `i64` lattice scoring.
- Lock-free `Send + Sync` concurrency via `Arc`-shared lexicons and explicit registry injection (`LanguageRegistry` and `RegistryHub`) with zero global mutable state.
- Defensive execution bounds (`SegmenterLimits` and `BoundedResourceLoader`) capping input text bytes, external lexicon sizes, entry counts, lattice edge expansions, and `zlib` decompression output.

## Installation

Requires Rust `1.95` or later (`edition = "2024"`).

```bash
cargo add spacy-resf-segmenters
```

Or declare the dependency in `Cargo.toml`:

```toml
[dependencies]
spacy-resf-segmenters = "0.1"
```

### Feature Flags

The default build compiles pure-Rust core infrastructure alongside the Archetype A engine contract and embedded dictionary support, excluding optional archetype modules until requested.

| Feature | Default | Enabled Capabilities | Dependency Impact |
| --- | --- | --- | --- |
| `default` | Yes | Enables `archetype-a` and `bundled-dicts` | Core `spacy-resf-*` crates only |
| `bundled-dicts` | Yes | Permits embedded permissive lexicons (capped at 2 MiB uncompressed per language) | None |
| `archetype-a` | Yes | Whitespace, regex affix, and exception rule-pack compiler (`RulePackSpec`, `RulePackLanguageSpec`, `MorphParadigmAnalyzer`) across 25 languages | None |
| `archetype-b` | No | Agglutinative affix-stripping, clitic compatibility, and pure-Rust FST contracts (9 language groups) | None |
| `archetype-c` | No | Double-Array Trie DAG and clean-room SCRDR syllable tree contracts (3 languages) | None |
| `archetype-d` | No | Candidate morpheme lattice and `i64` heuristic/matrix Viterbi scorer contracts (`ko`, `ja`) | None |
| `lang-<iso>` | No | Enables a specific ISO language gate (`lang-en`, `lang-fr`, `lang-ru`, `lang-la`, `lang-bn`, `lang-ms` -> `lang-id`, etc.) | Enables matching `archetype-*` |
| `all-languages` | No | Enables all 40 `lang-*` flags across all 39 language groups | Core `spacy-resf-*` crates only |

## Quick Start

Enable individual language features (for example `features = ["lang-fr", "lang-de"]`) to construct pre-validated rule-pack pipelines directly with [`blank`], or attach a custom [`RawSegmenter`] via [`language_with_segmenter`]:

```rust
use std::sync::Arc;
use spacy_infra::error::Result;
use spacy_segmenters::{
    BlankOptions, NormalizedView, RawMorphemeSpan, RawSegmenter, SegmentationGranularity,
    SegmenterLimits, language_with_segmenter,
};

struct SimpleWhitespaceSegmenter;

impl RawSegmenter for SimpleWhitespaceSegmenter {
    fn lang_code(&self) -> &str {
        "xx"
    }

    fn segment_normalized(
        &self,
        view: &NormalizedView<'_>,
        _granularity: SegmentationGranularity,
        _limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>> {
        let mut spans = Vec::new();
        let text = view.as_str();
        let mut start = None;
        for (idx, ch) in text.char_indices() {
            if ch.is_whitespace() {
                if let Some(s) = start.take() {
                    spans.push(RawMorphemeSpan::new(view.project_to_original(s..idx)?, "WORD"));
                }
            } else if start.is_none() {
                start = Some(idx);
            }
        }
        if let Some(s) = start {
            spans.push(RawMorphemeSpan::new(view.project_to_original(s..text.len())?, "WORD"));
        }
        Ok(spans)
    }
}

fn main() -> Result<()> {
    #[cfg(feature = "lang-fr")]
    {
        let fr = spacy_segmenters::blank("fr")?;
        let doc = fr.call("Qu'est-ce que l'avion d'aujourd'hui?")?;
        assert_eq!(doc.text(), "Qu'est-ce que l'avion d'aujourd'hui?");
    }

    let nlp = language_with_segmenter(
        "xx",
        Arc::new(SimpleWhitespaceSegmenter),
        BlankOptions::new().with_register_extensions(true),
    )?;
    let doc = nlp.call("Lossless\u{3000}segmentation")?;
    assert_eq!(doc.text(), "Lossless\u{3000}segmentation");
    assert_eq!(doc.len(), 3);
    Ok(())
}
```

## Architecture

The workspace enforces a unidirectional acyclic hierarchy across two Cargo crates and six internal module layers (`L0` through `L5`). Core segmentation layers (`L0`–`L3`) remain decoupled from `spacy_language::Language`. See [docs/architecture.md](docs/architecture.md) for invariants, pipeline stages, and dependency isolation boundaries.

```text
spacy-resf-segmenters (src/lib.rs)
  └── L5 bridge (doc_builder, tokenizer, extensions, registry)
        └── L4 langs (40 ISO catalog, active rule packs in langs/a/*, & explicit error routing)
              └── L3 engines (RawSegmenter, rule_pack, affix_fst, trie_dag, morph_lattice)
                    └── L2 lexicon (SafeDoubleArrayTrie, FstRuntime, BoundedResourceLoader)
                          └── L1 span, norm, chunk
                                └── L0 limits, diag
```

| Crate | Layer / Role | Publishable |
| --- | --- | --- |
| `spacy-resf-segmenters` | Six-layer lossless segmentation pipeline, static rule packs, lexicon runtimes, and `spacy-resf` bridge | Yes |
| `xtask` | Dependency-free pure-Rust decision ledger validator and six-stage CI runner | No |

## Scope, Limitations, and Local Verification

| Category | Items |
| --- | --- |
| Supported | Active rule-pack tokenizers for all 25 whitespace, affix, and exception rule-pack languages (`bg`, `bn`, `ca`, `cs`, `da`, `de`, `el`, `en`, `es`, `fr`, `hr`, `it`, `la`, `lt`, `mk`, `nb`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `uk`) via `blank("<iso>")` and `LanguageRegistry`; `RulePackSpec` / `RulePackLanguageSpec` static rule compiler (`BasePunctuationPreset`, base-exception filtering, `LIKE_NUM` and `IS_CURRENCY` lexical attributes); pluggable `MorphParadigmAnalyzer` candidate projection onto `Token._.morphemes`; optional Classical Latin enclitic splitting (`LatinEncliticOptions`) and non-destructive Bengali abugida normalization (`bn_normalize_view`); five-stage lossless segmentation pipeline (`ScriptChunker`, `NormalizedView`, `RawSegmenter`, `build_lossless_doc`); `SafeDoubleArrayTrie`, `FstRuntime`, `BoundedResourceLoader`, `SegmenterDocTokenizer`, and offline JSONL parity and throughput harnesses |
| Deferred | Remaining 14 language groups (15 cataloged ISO codes: `ar`, `fa`, `fi`, `he`, `hu`, `id`/`ms`, `ja`, `ko`, `th`, `tl`, `tr`, `ur`, `vi`, `zh`) covering agglutinative/FST, unspaced/syllable graph, and Korean/Japanese morphological lattice packs (returning `SpacyError::Unimplemented` when feature-enabled or domain error `E048` when feature-disabled, without silent whitespace fallback) |
| Not Supported | Neural network tokenizers, runtime parameter training (`L-BFGS`), `unsafe` memory-mapped (`mmap`) resource loaders, and bundled copyleft (`AGPL`/`GPL`/`LGPL`) or non-commercial/share-alike (`CC BY-NC-SA`/`CC BY-SA`) dictionaries |

Run the canonical six-stage workspace verification suite, single-language feature checks, and throughput benchmark locally:

```bash
cargo xtask ci
cargo test --no-default-features --features "lang-fr"
cargo bench --bench throughput
```

## License and Attribution

Licensed under `Apache-2.0` ([LICENSE](LICENSE)).

Third-party license notices and attributions for `spacy-resf` (MIT), Python `spaCy` (MIT), and permissively licensed reference implementations (`Apache-2.0`, `MIT`, and `BSD-3-Clause`) are recorded in [NOTICE](NOTICE).
