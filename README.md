# spacy-resf-segmenters

[![Crates.io](https://img.shields.io/crates/v/spacy-resf-segmenters.svg?style=flat)](https://crates.io/crates/spacy-resf-segmenters)
[![docs.rs](https://img.shields.io/docsrs/spacy-resf-segmenters?style=flat)](https://docs.rs/spacy-resf-segmenters)
[![CI](https://img.shields.io/github/actions/workflow/status/luxiant/morpheme_segmenter/ci.yml?style=flat)](https://github.com/luxiant/morpheme_segmenter/actions)
[![MSRV](https://img.shields.io/badge/MSRV-1.95-blue?style=flat)](#installation)
[![License](https://img.shields.io/crates/l/spacy-resf-segmenters.svg?style=flat)](LICENSE)

`spacy-resf-segmenters` (`spacy_segmenters`) provides pure-Rust rule-based and dictionary-graph word and morpheme segmentation targeting 39 language groups (40 ISO codes) for [`spacy-resf`](https://crates.io/crates/spacy-resf) v1.0 pipelines (aligned with Python `spaCy` v3 conventions, `PyThaiNLP` 5.x `newmm`, `Jieba` 0.42 non-statistical DAG rules, and `RDRsegmenter` `SCRDR` rule evaluation). Distributed under the `Apache-2.0 AND CC-BY-SA-4.0` SPDX expression (`Apache-2.0` for all Rust source code, with individual `bundled-dicts` vocabulary files retaining their upstream data licenses), the crate maintains unidirectional dependencies on the MIT `spacy-resf` core crates without neural runtimes, C/C++ bindings, or GPL-family assets.

## Design Guarantees

- `#![deny(unsafe_code)]` enforced across all library, benchmark, and workspace automation targets.
- Lossless character and byte reconstruction (`Doc::text() == input`) across normalization edits and unspaced scripts through piecewise monotonic [`NormalizedView`] reverse projection and Stage 4 whitespace restoration.
- Non-ML deterministic execution backed exclusively by `BTreeMap` collections, zero-allocation [`PrefixMatchIter`] searches over immutable [`SafeDoubleArrayTrie`] tables, [`FstRuntime`] transducers, and pure-integer `Q40` fixed-point `i64` dynamic programming.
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
spacy-resf-segmenters = { version = "0.1", features = ["lang-en", "lang-th", "lang-zh", "lang-vi"] }
```

### Feature Flags

The default build compiles pure-Rust core infrastructure alongside the Archetype A rule-pack compiler and embedded dictionary support, excluding optional engine families until requested.

| Feature | Default | Enabled Capabilities | Dependency Impact |
| --- | --- | --- | --- |
| `default` | Yes | Enables `archetype-a` and `bundled-dicts` | Core `spacy-resf-*` crates only |
| `bundled-dicts` | Yes | Embeds compressed core vocabulary resources (capped at 2 MiB uncompressed per language) | None |
| `archetype-a` | Yes | Whitespace, regex affix, and exception rule-pack compiler (`RulePackSpec`, `RulePackLanguageSpec`, `MorphParadigmAnalyzer`) across 25 languages | None |
| `archetype-b` | No | Agglutinative affix-stripping, clitic compatibility, and pure-Rust FST contracts (9 language groups) | None |
| `archetype-c` | No | Line-chunked `TrieDagEngine` solvers (`DagShortestPathSolver`, `Q40` `DagWeightedDpSolver`, single-trie `BiMmSolver`) and flat-arena `ScrdrTree` parser/evaluator across `th`, `zh`, and `vi` | None |
| `archetype-d` | No | Candidate morpheme lattice and `i64` heuristic/matrix Viterbi scorer contracts (`ko`, `ja`) | None |
| `lang-<iso>` | No | Enables an individual ISO language pack (`lang-en`, `lang-fr`, `lang-ru`, `lang-th`, `lang-zh`, `lang-vi`, `lang-ms` -> `lang-id`, etc.) | Enables matching `archetype-*` |
| `all-languages` | No | Enables all 40 `lang-*` flags across all 39 language groups | Core `spacy-resf-*` crates only |

## Quick Start

Enable language features such as `lang-fr`, `lang-th`, `lang-zh`, and `lang-vi` (with `bundled-dicts` active by default, or supply custom vocabularies and `.RDR` rulesets via `BlankOptions` when `bundled-dicts` is disabled):

```rust
use spacy_infra::error::Result;
use spacy_segmenters::{BlankOptions, blank, blank_with_options, get_token_morphemes};

fn main() -> Result<()> {
    #[cfg(feature = "lang-fr")]
    {
        let fr = blank("fr")?;
        let doc = fr.call("Qu'est-ce que l'avion d'aujourd'hui?")?;
        assert_eq!(doc.text(), "Qu'est-ce que l'avion d'aujourd'hui?");
    }

    #[cfg(all(feature = "lang-th", feature = "bundled-dicts"))]
    {
        let th = blank("th")?;
        let doc = th.call("ฉันรักภาษาไทย 127.0.0.1")?;
        assert_eq!(doc.text(), "ฉันรักภาษาไทย 127.0.0.1");
    }

    #[cfg(all(feature = "lang-zh", feature = "bundled-dicts"))]
    {
        use spacy_segmenters::{ChineseJiebaOptions, ChineseSegmentMode};

        let zh = blank_with_options(
            "zh",
            BlankOptions::new().with_chinese_options(
                ChineseJiebaOptions::new()
                    .with_mode(ChineseSegmentMode::DagDp)
                    .with_tuned_word("B超检查"),
            ),
        )?;
        let doc = zh.call("今天做B超检查和node.js开发100%完成！")?;
        assert_eq!(doc.text(), "今天做B超检查和node.js开发100%完成！");
    }

    #[cfg(all(feature = "lang-vi", feature = "bundled-dicts"))]
    {
        use spacy_segmenters::{VietnameseOptions, VietnameseSegmentMode};

        let vi = blank_with_options(
            "vi",
            BlankOptions::new()
                .with_register_extensions(true)
                .with_vietnamese_options(
                    VietnameseOptions::new()
                        .with_mode(VietnameseSegmentMode::Rdr)
                        .with_rdr_rules_str("True : object.conclusion = \"NN\"\n"),
                ),
        )?;
        let doc = vi.call("Đại học Quốc gia Hà Nội")?;
        assert_eq!(doc.text(), "Đại học Quốc gia Hà Nội");
        let first = doc.get(0).expect("non-empty Doc");
        assert_eq!(first.norm_()?.as_ref(), "Đại_học");
        assert_eq!(get_token_morphemes(first)?.len(), 2);
    }

    Ok(())
}
```

## Architecture

The workspace enforces a unidirectional acyclic hierarchy across two Cargo crates and six internal module layers (`L0` through `L5`). Core segmentation layers (`L0`–`L3`) remain decoupled from `spacy_language::Language`. See [docs/architecture.md](docs/architecture.md) for invariants, pipeline stages, and dependency isolation boundaries.

```text
spacy-resf-segmenters (src/lib.rs, resources/*.zlib)
  └── L5 bridge (doc_builder, tokenizer, extensions, registry)
        └── L4 langs (40 ISO catalog, active packs in langs/a/* & langs/c/{th,zh,vi}, error routing)
              └── L3 engines (RawSegmenter, rule_pack, affix_fst, trie_dag, morph_lattice)
                    └── L2 lexicon (SafeDoubleArrayTrie, PrefixMatchIter, FstRuntime, BoundedResourceLoader)
                          └── L1 span, norm, chunk
                                └── L0 limits, diag
```

| Crate | Layer / Role | Publishable |
| --- | --- | --- |
| `spacy-resf-segmenters` | Six-layer lossless segmentation pipeline, static rule packs, Trie-DAG solvers, and `spacy-resf` bridge | Yes |
| `xtask` | Dependency-free pure-Rust decision ledger validator and six-stage CI runner | No |

## Scope, Limitations, and Local Verification

| Category | Items |
| --- | --- |
| Supported | 28 active language packs via `blank("<iso>")`, `blank_with_options`, and `LanguageRegistry`: 25 whitespace, affix, and exception rule-pack languages (`bg`, `bn`, `ca`, `cs`, `da`, `de`, `el`, `en`, `es`, `fr`, `hr`, `it`, `la`, `lt`, `mk`, `nb`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `uk`) plus all 3 unspaced and syllable-combining dictionary-graph languages — Thai (`th`: 29-rule `tcc_p` char state machine, `visited`-BFS `newmm`, char-window `safe_mode`, `CC0-1.0` `th_words.zlib`, `ThaiNewmmOptions`), Chinese (`zh`: `Jieba` non-HMM `DagDp` with pure-integer `Q40` log-frequency DP, single-trie `BiMm`, `suggest_freq` tuning, `MIT` `zh_dict_small.zlib`, `ChineseJiebaOptions`), and Vietnamese (`vi`: backtracking-free syllable/URL/date/number/abbreviation scanner, single-space `BiMm` and flat-arena `ScrdrTree` `Rdr` modes, space-preserved compound surfaces with underscore `norm_` and `Token._.morphemes` syllable projection, `CC BY-SA 4.0` Wiktionary `vi_words.zlib`, `VietnameseOptions`); `PrefixMatchIter`, `RawSegmenter::chunk_ranges`, `DagShortestPathSolver`, `DagWeightedDpSolver`, `BiMmSolver`, `ScrdrTree`, `MorphParadigmAnalyzer`, optional Classical Latin enclitic splitting (`LatinEncliticOptions`), non-destructive Bengali normalization (`bn_normalize_view`), and explicit configuration errors when `bundled-dicts` is disabled without custom lexicons |
| Deferred | 11 remaining language groups (12 cataloged ISO codes: `ar`, `fa`, `fi`, `he`, `hu`, `id`/`ms`, `ja`, `ko`, `tl`, `tr`, `ur`) covering 9 agglutinative/clitic/FST language families and Korean/Japanese morphological lattice engines (returning `SpacyError::Unimplemented` when feature-enabled or domain error `E048` when feature-disabled, without silent whitespace fallback) |
| Not Supported | Neural network tokenizers, runtime parameter training (`L-BFGS`), `unsafe` memory-mapped (`mmap`) resource loaders, and bundled `AGPL`/`GPL`/`LGPL` code or non-commercial/proprietary treebank derivatives (`CC BY-NC-*`, `VLSP 2013`) |

Run the canonical six-stage workspace verification suite, single-language feature profiles, and throughput benchmark locally:

```bash
cargo xtask ci
cargo test --no-default-features --features "lang-th,bundled-dicts"
cargo test --no-default-features --features "lang-zh,bundled-dicts"
cargo test --no-default-features --features "lang-vi,bundled-dicts"
cargo bench --bench throughput --all-features
```

## License and Attribution

Package SPDX license expression: `Apache-2.0 AND CC-BY-SA-4.0`.

- All Rust source code, tests, benchmarks, and workspace tooling are licensed under `Apache-2.0` ([LICENSE](LICENSE)).
- Embedded vocabulary resources enabled by `bundled-dicts` retain their upstream data licenses (`CC0-1.0` for `resources/th_words.zlib`, `MIT` for `resources/zh_dict_small.zlib`, and `CC BY-SA 4.0` for Wiktionary / `kaikki.org` headwords in `resources/vi_words.zlib`).

Detailed copyright notices and upstream attributions for `spacy-resf`, Python `spaCy`, `PyThaiNLP`, `Jieba`, `Wiktionary` / `kaikki.org`, `RDRsegmenter`, and other reference implementations are recorded in [NOTICE](NOTICE).
