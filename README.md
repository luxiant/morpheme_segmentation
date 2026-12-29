# morpheme_segmentation

[![Crates.io](https://img.shields.io/crates/v/morpheme_segmentation.svg?style=flat)](https://crates.io/crates/morpheme_segmentation)
[![docs.rs](https://img.shields.io/docsrs/morpheme_segmentation?style=flat)](https://docs.rs/morpheme_segmentation)
[![MSRV](https://img.shields.io/badge/MSRV-1.95-blue?style=flat)](#installation-and-feature-flags)
[![Edition](https://img.shields.io/badge/edition-2024-blue?style=flat)](#installation-and-feature-flags)
[![License](https://img.shields.io/crates/l/morpheme_segmentation.svg?style=flat)](LICENSE)

`morpheme_segmentation` is a standalone, pure safe Rust library for deterministic rule-based, finite-state, reverse-sandhi, dictionary-graph, and morphological lattice word and morpheme segmentation across 59 language families (60 active ISO codes, including all 22 Eighth Schedule languages of India). Its core segmentation layers (`L0`–`L3`) execute independently of any pipeline orchestrator under `#![deny(unsafe_code)]`, while its Layer 5 bridge provides pluggable `DocTokenizer`, `LanguageRegistry`, and `RegistryHub` (`"morpheme_segmentation.SegmenterTokenizer.v1"`) adapters for [`spacy-resf`](https://crates.io/crates/spacy-resf) (`v1.0`), whose modular pipeline architecture accepts external segmentation crates without coupling them to the core runtime. All Rust source code is licensed under `Apache-2.0`, and the 19 optional compressed core lexicons (`bundled-dicts`, each capped at 2 MiB uncompressed) retain their attributed upstream data licenses without neural weights, C/C++ FFI, or GPL-family assets.

## Design Guarantees and Key Capabilities

- **Safe Rust boundary:** Every library, example, benchmark, and `xtask` target enforces `#![deny(unsafe_code)]` without `mmap` loaders or native FFI bindings.
- **Lossless original text reconstruction:** Monotonic character normalization (`NormalizedView`, including 14-script `indic_normalize_view`, dual-script `sd_normalize_view` and `ks_normalize_view`, and static phonetic abugida `orthographic_syllabify`), atomic UTF-8 codepoint projection, and Stage 4 whitespace restoration guarantee `Doc::text() == input` across abugida combining marks, Ol Chiki and Meetei Mayek modifiers, diacritic stripping, colloquial contractions, right-to-left (`RTL`) scripts, and unspaced scripts.
- **Deterministic integer-only scoring:** Ordered `BTreeMap` tables, fixed-point `i64` profile and connection-matrix Viterbi scorers, quantized `.hfstol` weights, and `Q40` integer natural-logarithm dynamic programming produce byte-identical outputs across operating systems and thread counts.
- **Lock-free concurrent inference:** Shared tries, FST transducers, compatibility matrices, and language segmenters implement `Send + Sync` through immutable `Arc` slices and `OnceLock` initialization with zero mutable global registries.
- **Bounded untrusted I/O:** `SegmenterLimits` and `BoundedResourceLoader` enforce explicit caps on input text length (16 MiB default), external lexicon byte sizes, entry counts, lattice edge expansions, rule-tree depth, and zlib decompression streams.
- **Multi-granularity projection and pluggable adapters:** Call `RawSegmenter` directly over byte spans, or mount segmenters into `spacy-resf` pipelines across `WordWithMorph`, `CliticSplit`, and `MorphemeSplit` (plus `JapaneseSplitMode::{A, B, C}`) with sub-token records projected onto `Token._.morphemes`.

## Installation and Feature Flags

Requires Rust `1.95` or later (`edition = "2024"`).

```bash
cargo add morpheme_segmentation
```

The default configuration (`default = ["all-languages"]`) enables all 60 active `lang-*` feature flags across 59 language families (including all 22 Eighth Schedule languages of India) and all 19 embedded compressed dictionaries out of the box:

```toml
[dependencies]
morpheme_segmentation = "1.1"
```

For minimal binary footprints, disable default features and select only the required `lang-*` flags (adding `bundled-dicts` when using built-in lexicons for dictionary-backed languages, or omitting `bundled-dicts` when supplying external dictionaries at runtime):

```toml
[dependencies]
morpheme_segmentation = { version = "1.1", default-features = false, features = ["lang-en", "lang-ko", "lang-ja", "bundled-dicts"] }
```

### Feature Flags

| Feature | Default | Enabled Capabilities | Dependency Impact |
| --- | --- | --- | --- |
| `default` | Yes | Enables `all-languages` (all 60 active `lang-*` flags, all four engine archetypes, and `bundled-dicts`) | Core `spacy-resf-*` crates only |
| `all-languages` | Yes | Enables `bundled-dicts` and all 60 active `lang-*` flags across 59 language families | Core `spacy-resf-*` crates only |
| `bundled-dicts` | Yes | Embeds 19 zlib-compressed core lexicons (`resources/*.zlib`, <= 2 MiB uncompressed per language) | None |
| `archetype-a` | Yes | Whitespace, regex affix, and exception rule-pack compiler (`RulePackSpec`, `RulePackLanguageSpec`, `MorphParadigmAnalyzer`) and three-family `IndicLowResourceMorphAnalyzer` | None |
| `archetype-b` | Yes | `WordPunctScanner` (including `indic_abugida`), `RtlCharNormalizer`, `AffixRuleMachine`, `CliticCompatibilityEngine`, `.hfstol` `MorphotacticFstEngine`, and `SandhiAgglutinativeEngine` (`PhonologicalSuffixGuesser`, atomic vowel-sandhi projection) | None |
| `archetype-c` | Yes | `TrieDagEngine` solvers (`DagShortestPathSolver`, `Q40` `DagWeightedDpSolver`, `BiMmSolver`) and flat-arena `ScrdrTree` | None |
| `archetype-d` | Yes | Bounded `MorphLattice`, `HeuristicProfileScorer`, `StaticMatrixScorer`, `CharCategoryOovProvider`, path rewriters, `JapaneseSplitMode`, and external MeCab/`mecab-ko`/UniDic/Sudachi CSV `StaticLatticeDictionary` | None |
| `lang-<iso>` | Yes | Enables an individual ISO language pack under `default-features = false` (`lang-ms` also activates `lang-id`) | Activates matching `archetype-*` |

## Quick Start

```rust
use morpheme_segmentation::{
    BlankOptions, SegmentationGranularity, blank, blank_with_options, get_token_morphemes,
};
use spacy_infra::error::Result;

fn main() -> Result<()> {
    // 1. Out-of-the-box segmentation with lossless text preservation:
    for (lang, text) in [
        ("en", "Apple builds software, and Rust runs safely!"),
        ("ar", "قرأ الطالب الكتاب في المدرسة."),
        ("zh", "今天做B超检查100%完成！"),
        ("ja", "東京タワーの近くに住んでいます。"),
    ] {
        let nlp = blank(lang)?;
        let doc = nlp.call(text)?;
        assert_eq!(doc.text(), text);
    }

    // 2. Three-tier morphological granularity and Token._.morphemes inspection:
    let ko = blank_with_options(
        "ko",
        BlankOptions::new()
            .with_granularity(SegmentationGranularity::MorphemeSplit)
            .with_register_extensions(true),
    )?;
    let doc = ko.call("서울 타워 근처에 살고 있습니다.")?;
    assert_eq!(doc.text(), "서울 타워 근처에 살고 있습니다.");
    let first = doc.get(0).expect("non-empty segmented document");
    assert!(!get_token_morphemes(first)?.is_empty());

    // 3. Indic reverse-sandhi atomic vowel coalescence and ISO 639-2/3 alias routing:
    let sa = blank_with_options("san", BlankOptions::new().with_register_extensions(true))?;
    let sa_doc = sa.call("चेति कोऽहम् ।")?;
    assert_eq!(sa_doc.text(), "चेति कोऽहम् ।");
    assert_eq!(sa_doc.get(0).expect("fused sandhi token").lemma_()?.as_ref(), "च+इति");
    Ok(())
}
```

### Indic Normalization, Syllabification, and Paradigm Options

Use `indic_normalize_view` (or dual-script `sd_normalize_view` / `ks_normalize_view`) and `orthographic_syllabify` directly at Layer 1, or attach optional stem-verified morphological paradigm analyzers (`HindiMorphOptions` for `hi` and `IndicLowResourceMorphOptions` across Indo-Aryan, Tibeto-Burman, and Munda rule packs) without splitting original surface spans:

```rust
use morpheme_segmentation::{
    BlankOptions, IndicLowResourceMorphOptions, IndicMorphFamily, IndicNormOptions, IndicScript,
    blank_with_options, indic_normalize_view, orthographic_syllabify,
};
use spacy_infra::error::Result;

fn main() -> Result<()> {
    let view = indic_normalize_view(
        "അവ\u{0D28}\u{0D4D}\u{200D}",
        IndicScript::Malayalam,
        &IndicNormOptions::default(),
    );
    assert_eq!(view.as_str(), "അവൻ");
    assert_eq!(orthographic_syllabify("नमस्ते", IndicScript::Devanagari).len(), 3);

    let sat = blank_with_options(
        "sat",
        BlankOptions::new().with_low_resource_indic_morph_options(
            IndicLowResourceMorphOptions::new()
                .with_family(IndicMorphFamily::Munda)
                .with_extra_stems(["ᱚᱲᱟᱜ\tᱚᱲᱟᱜ\tNOUN"]),
        ),
    )?;
    let doc = sat.call("ᱚᱲᱟᱜᱨᱮ ᱵᱤᱨᱫᱟᱹᱜᱟᱲᱨᱮ᱾")?;
    assert_eq!(doc.get(0).expect("locative noun").lemma_()?.as_ref(), "ᱚᱲᱟᱜ");
    Ok(())
}
```

### Pluggable `spacy-resf` Registry Integration

`spacy-resf` decouples pipeline orchestration from concrete tokenizers so external crates can register custom `LanguageSpec` implementations and `@tokenizers` factories without global state:

```rust
use morpheme_segmentation::{register_segmenter_languages, register_segmenter_registries};
use spacy_infra::config::Config;
use spacy_infra::error::Result;
use spacy_infra::registry::RegistryHub;
use spacy_language::{FromConfigOptions, Language, LanguageRegistry};
use spacy_rules::builtin_factory_registry;

fn main() -> Result<()> {
    let mut lang_registry = LanguageRegistry::new();
    register_segmenter_languages(&mut lang_registry)?;
    let factory_registry = builtin_factory_registry()?;
    let mut registry_hub = RegistryHub::new();
    register_segmenter_registries(&mut registry_hub)?;

    let cfg = Config::from_str(
        r#"
[nlp]
lang = "ko"
pipeline = ["sentencizer"]

[nlp.tokenizer]
@tokenizers = "morpheme_segmentation.SegmenterTokenizer.v1"
lang = "ko"
granularity = "morpheme_split"

[components.sentencizer]
factory = "sentencizer"
"#,
    )?;

    let nlp = Language::from_config_with_options(
        &cfg,
        FromConfigOptions {
            lang_registry: Some(&lang_registry),
            factory_registry: Some(&factory_registry),
            registry_hub: Some(&registry_hub),
            ..FromConfigOptions::default()
        },
    )?;
    let doc = nlp.call("서울 타워 근처에 살고 있습니다! 오늘 날씨가 좋습니다.")?;
    assert_eq!(doc.sents()?.len(), 2);
    Ok(())
}
```

## Language Families, Engine Archetypes, and Bundled Lexicons

| Archetype | Engine Summary | Supported ISO Codes (59 Families / 60 Active ISO) | `spacy-resf` Adapter |
| --- | --- | --- | --- |
| Archetype A (40 active) | Static punctuation (including Indic dandas `।`/`॥`, Arabic `۔`, Ol Chiki Mucaad `᱾`/`᱿`, Meetei Cheikhei `꯫`, and combining-mark/apostrophe-safe affix classes), exceptions, lexical flags (`LIKE_NUM`, `IS_CURRENCY`), optional `HindiMorphOptions`, three-family `IndicLowResourceMorphOptions`, `LatinEncliticOptions`, and `bn_normalize_view` / `sd_normalize_view` / `ks_normalize_view` | `as`, `bg`, `bn`, `brx`, `ca`, `cs`, `da`, `de`, `doi`, `el`, `en`, `es`, `fr`, `gom`, `gu`, `hi`, `hr`, `it`, `ks`, `la`, `lt`, `mai`, `mk`, `mni`, `mr`, `nb`, `ne`, `nl`, `or`, `pa`, `pl`, `pt`, `ro`, `ru`, `sat`, `sd`, `sk`, `sl`, `sv`, `uk` | Native `LanguageSpec` / `Tokenizer` |
| Archetype B (14 active families · 15 active ISO) | `WordPunctScanner` (`indic_abugida`), monotonic `RtlCharNormalizer`, `AffixRuleMachine` (`id`/`ms`, `tl`, `fa`, `ur`), three-slot `CliticCompatibilityEngine` (`he`, `ar`), `.hfstol` `MorphotacticFstEngine` (`tr`, `fi`, `hu`), and `SandhiAgglutinativeEngine` (`sa`, `ta`, `ml`, `te`, `kn`) | `ar`, `fa`, `fi`, `he`, `hu`, `id`, `kn`, `ml`, `ms`, `sa`, `ta`, `te`, `tl`, `tr`, `ur` | `SegmenterDocTokenizer` (`DocTokenizer`) |
| Archetype C (3 active) | `TrieDagEngine` (`tcc_p` + `newmm` shortest-path BFS, `Q40` integer `DagDp`, single-trie `BiMm`) and flat-arena `ScrdrTree` (`Rdr`) | `th`, `vi`, `zh` | `SegmenterDocTokenizer` (`DocTokenizer`) |
| Archetype D (2 active) | Bounded `MorphLattice`, `HeuristicProfileScorer` (`ko`), `(4, 1)` `StaticMatrixScorer` (`ja`), `CharCategoryOovProvider`, `JoinNumericPass`, `JoinKatakanaOovPass`, `JapaneseSplitMode`, and external MeCab/`mecab-ko`/UniDic/Sudachi CSV loader | `ja`, `ko` | `SegmenterDocTokenizer` (`DocTokenizer`) |

### Bundled Lexicons (`bundled-dicts`)

| Resource File | ISO | Upstream Source | Data License |
| --- | --- | --- | --- |
| `resources/ar_words.zlib` | `ar` | NYUAD CAMeL Lab `camel_morph_msa_v1.0.db` | `CC-BY-4.0` |
| `resources/fa_words.zlib` | `fa` | Hazm verbs, abbreviations, and core word subset | `MIT` |
| `resources/fi_words.zlib` | `fi` | Kotus `Nykysuomen sanalista 2024` | `CC-BY-4.0` |
| `resources/he_words.zlib` | `he` | Wiktionary / `kaikki.org` unvocalized stems and possessed forms | `CC-BY-SA-4.0` |
| `resources/hu_words.zlib` | `hu` | Wiktionary / `kaikki.org` lemmas, oblique stems, and inflections | `CC-BY-SA-4.0` |
| `resources/id_words.zlib` | `id`, `ms` | Sastrawi `kata-dasar.txt` root lexicon | `MIT` |
| `resources/ja_words.zlib` | `ja` | JUMAN 7.0 core grammar/matrix/stems + Sudachi `char.def`/`unk.def`/`rewrite.def` | `BSD-3-Clause` + `Apache-2.0` |
| `resources/kn_words.zlib` | `kn` | Wiktionary / `kaikki.org` Kannada non-derived stems and clean inflections | `CC-BY-SA-4.0` |
| `resources/ko_words.zlib` | `ko` | Open Korean Text 33 core dictionaries + `entity-freq` scores | `Apache-2.0` |
| `resources/ml_words.zlib` | `ml` | `smc/mlmorph` 22 core `.lex` tables (`MIT`) + Wiktionary Malayalam stems (`CC-BY-SA-4.0`) | `MIT` + `CC-BY-SA-4.0` |
| `resources/sa_words.zlib` | `sa` | `ambuda-org/vidyut` Devanagari stems and 1,466 sandhi rules (`MIT`) + Wiktionary Sanskrit stems (`CC-BY-SA-4.0`) | `MIT` + `CC-BY-SA-4.0` |
| `resources/ta_words.zlib` | `ta` | `tamil-toolkit` + `thamizhi-morph` authored lexicons (`Apache-2.0`) + Wiktionary Tamil stems (`CC-BY-SA-4.0`) | `Apache-2.0` + `CC-BY-SA-4.0` |
| `resources/te_words.zlib` | `te` | Wiktionary / `kaikki.org` Telugu non-derived stems, irregular obliques, and clean inflections | `CC-BY-SA-4.0` |
| `resources/th_words.zlib` | `th` | PyThaiNLP `words_th.txt` | `CC0-1.0` |
| `resources/tl_words.zlib` | `tl` | Wiktionary / `kaikki.org` unaffixed Tagalog roots | `CC-BY-SA-4.0` |
| `resources/tr_words.zlib` | `tr` | Zemberek-NLP 9 Turkish root dictionaries + special roots | `Apache-2.0` |
| `resources/ur_words.zlib` | `ur` | UrduHack `WORDS_SPACE` / spaCy (`MIT`) + Wiktionary single words (`CC-BY-SA-4.0`) | `MIT` + `CC-BY-SA-4.0` |
| `resources/vi_words.zlib` | `vi` | Wiktionary / `kaikki.org` multi-syllable compound headwords | `CC-BY-SA-4.0` |
| `resources/zh_dict_small.zlib` | `zh` | Jieba `extra_dict/dict.txt.small` frequency lexicon | `MIT` |

## Architecture

The workspace comprises one publishable library crate (`morpheme_segmentation`) organized into six unidirectional layers (`L0` through `L5`) and one internal verification runner (`crates/xtask`). Layers `L0` through `L3` remain independent of `spacy_language::Language`. See [docs/architecture.md](docs/architecture.md) for invariants, data flow, and dependency isolation boundaries.

```text
morpheme_segmentation (src/lib.rs, examples/*.rs, resources/*.zlib)
  └── L5 bridge (doc_builder, tokenizer, extensions, registry)
        └── L4 langs (60 active ISO codes across langs/a/*, langs/b/*, langs/c/*, langs/d/*; internal *_lex and paradigm tables crate-private)
              └── L3 engines (RawSegmenter, rule_pack, affix_fst, trie_dag, morph_lattice)
                    └── L2 lexicon (SafeDoubleArrayTrie, PrefixMatchIter, FstRuntime [.hfstol], BoundedResourceLoader)
                          └── L1 span, norm, chunk (RawMorphemeSpan, NormalizedView, IndicScriptNormalizer, orthographic_syllabify, ScriptChunker)
                                └── L0 limits, diag (SegmenterLimits, ExplainStep)
```

| Crate / Layer | Path | Role | Publishable |
| --- | --- | --- | --- |
| `morpheme_segmentation` (`L0`–`L3`) | `src/{limits,diag,span,norm,chunk}.rs`, `src/lexicon/`, `src/engines/` | Bounds, lossless spans/views, 14-script Indic normalizer & abugida syllabifier, Double-Array Trie, `.hfstol` FST runtime, and four pure-Rust segmentation engines | Yes |
| `morpheme_segmentation` (`L4`–`L5`) | `src/langs/`, `src/bridge/`, `src/lib.rs` | 60-ISO active catalog across 59 language families, ISO 639-2/3 alias routing, language segmenters and options, lossless `Doc` builder, `Token._.morphemes`, and pluggable `spacy-resf` registry adapters | Yes |
| `xtask` | `crates/xtask/` | Dependency-free pure-Rust decision-ledger validator, six-stage CI runner, and five-stage `release-check` gate | No |

## Scope, Limitations, and Local Verification

| Category | Details |
| --- | --- |
| Supported | All 59 language families (60 active ISO codes, including all 22 Eighth Schedule languages of India: `as`, `bn`, `brx`, `doi`, `gom`, `gu`, `hi`, `kn`, `ks`, `mai`, `ml`, `mni`, `mr`, `ne`, `or`, `pa`, `sa`, `sat`, `sd`, `ta`, `te`, `ur`) via `RawSegmenter`, `blank`, `blank_with_options`, `LanguageRegistry`, and `RegistryHub` (`"morpheme_segmentation.SegmenterTokenizer.v1"`); `resolve_segmenter_lang_alias` ISO 639-2/3 alias routing; 14-script `indic_normalize_view`, dual-script `sd_normalize_view` and `ks_normalize_view`, and static phonetic `orthographic_syllabify`; `SandhiAgglutinativeEngine` with atomic vowel-coalescence projection and `PhonologicalSuffixGuesser`; optional non-splitting `HindiMorphOptions` and three-family `IndicLowResourceMorphOptions`; three-tier `SegmentationGranularity` and `JapaneseSplitMode::{A, B, C}`; `Token._.morphemes`; 19 embedded `bundled-dicts` lexicons; and bounded runtime loaders for external MeCab/`mecab-ko`/UniDic/Sudachi CSV directories, BAMA 6-file directories, ALMORGEANA `.db` tables, TSV stem lexicons, `.hfstol` transducers, and `.RDR` rule trees |
| Explicit Error Contracts | Disabled `lang-*` Cargo features or unregistered ISO codes return explicit domain error `E048` without silent whitespace fallback, and dictionary-backed segmenters compiled without `bundled-dicts` return `SpacyError::Config` unless a custom or external lexicon is supplied |
| Not Supported | Neural network tokenizers (`SentencePiece`), statistical disambiguation or `Morfessor` models (`model_15k_v25.bin`, HMM taggers), runtime parameter training (`L-BFGS`), `unsafe` memory-mapped (`mmap`) loaders, and bundled `AGPL`/`GPL`/`LGPL` code or non-commercial/proprietary treebank derivatives (`HebMorph`, `PyArabic`, `Omorfi`, `emMorph`, `VnCoreNLP`, `CC BY-NC-*`, `VLSP 2013`) |

Run the bundled offline examples, canonical six-stage CI suite, five-stage release gate, and throughput benchmark locally:

```bash
cargo run --example basic_segmentation
cargo run --example morpheme_granularity
cargo run --example pipeline_integration
cargo run --example indic_languages
cargo xtask ci
cargo xtask release-check
cargo bench --bench throughput
```

## License and Attribution

Package SPDX expression: `Apache-2.0 AND CC-BY-4.0 AND CC-BY-SA-4.0`.

- **Rust source code (`Apache-2.0`):** All Rust source files, clean-room segmentation engines, static rule compilers, examples, benchmarks, and `crates/xtask` automation are licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)). Building with `default-features = false` and without `bundled-dicts` compiles pure `Apache-2.0` crate code only.
- **Bundled lexicon data (`bundled-dicts`):** The 19 compressed vocabulary archives under `resources/*.zlib` retain their respective upstream data licenses (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC0-1.0`, `CC-BY-4.0`, and `CC-BY-SA-4.0`). Complete per-file copyright notices, preparation summaries, and upstream algorithm attributions are documented in [NOTICE](NOTICE).
