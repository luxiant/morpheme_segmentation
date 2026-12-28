# spacy-resf-segmenters

[![Crates.io](https://img.shields.io/crates/v/spacy-resf-segmenters.svg?style=flat)](https://crates.io/crates/spacy-resf-segmenters)
[![docs.rs](https://img.shields.io/docsrs/spacy-resf-segmenters?style=flat)](https://docs.rs/spacy-resf-segmenters)
[![CI](https://img.shields.io/github/actions/workflow/status/luxiant/morpheme_segmenter/ci.yml?style=flat)](https://github.com/luxiant/morpheme_segmenter/actions)
[![MSRV](https://img.shields.io/badge/MSRV-1.95-blue?style=flat)](#installation)
[![License](https://img.shields.io/crates/l/spacy-resf-segmenters.svg?style=flat)](LICENSE)

`spacy-resf-segmenters` (`spacy_segmenters`) provides pure-Rust rule-based, affix/clitic, finite-state transducer (`FST`), dictionary-graph, and morphological lattice word and morpheme segmentation across 39 language groups (40 ISO codes) for [`spacy-resf`](https://crates.io/crates/spacy-resf) v1.0 pipelines (aligned with Python `spaCy` v3 conventions, `JUMAN 7.0` Japanese inflection and connection-cost tables, `Sudachi` normalization, path rewriting, and `SplitMode` (`A`/`B`/`C`), `Open Korean Text` Korean morphological analysis, `MeCab` and `mecab-ko` connection-matrix Viterbi scoring, `Zemberek-NLP` and `TRmorph` Turkish morphotactics, Kotus `Nykysuomen sanalista` Finnish gradation classes, `NYUAD Camel Morph` MSA compatibility matrices, `Sastrawi` Enhanced Confix Stripping, `Hazm` Persian lemmatization, `UrduHack` deterministic boundary rules, `PyThaiNLP` 5.x `newmm`, `Jieba` 0.42 non-statistical DAG rules, and `RDRsegmenter` `SCRDR` rule evaluation). Distributed under the `Apache-2.0 AND CC-BY-4.0 AND CC-BY-SA-4.0` SPDX expression (`Apache-2.0` for all Rust source code, with individual `bundled-dicts` vocabulary files retaining their upstream data licenses), the crate maintains unidirectional dependencies on the MIT `spacy-resf` core crates without neural runtimes, C/C++ bindings, or GPL-family assets.

## Design Guarantees

- `#![deny(unsafe_code)]` enforced across all library, benchmark, and workspace automation targets.
- Lossless character and byte reconstruction (`Doc::text() == input`) across normalization edits, colloquial syllable contractions, right-to-left (`RTL`) scripts, and unspaced scripts through piecewise monotonic [`NormalizedView`] reverse projection, atomic UTF-8 codepoint snapping, and Stage 4 whitespace restoration.
- Non-ML deterministic execution backed exclusively by `BTreeMap` collections, zero-allocation [`PrefixMatchIter`] searches over immutable [`SafeDoubleArrayTrie`] tables, bounded [`AffixRuleMachine`], three-slot [`CliticCompatibilityEngine`] matrices, binary `.hfstol` [`FstRuntime`] transducers with all six Flag Diacritic operators, [`MorphotacticFstEngine`] slot analyzers, `10,000`-scaled fixed-point `i64` [`HeuristicProfileScorer`] and weighted [`StaticMatrixScorer`] lattice Viterbi solvers, [`JoinNumericPass`] and [`JoinKatakanaOovPass`] lattice path rewriters, [`JapaneseSplitMode`] multi-granularity projection, and pure-integer `Q40` fixed-point `i64` dynamic programming.
- Lock-free `Send + Sync` concurrency via reference-counted immutable lexicons and explicit registry injection (`LanguageRegistry` and `RegistryHub`) with zero global mutable state.
- Defensive execution bounds (`SegmenterLimits` and `BoundedResourceLoader`) capping input text bytes, external lexicon sizes, entry counts, lattice edge expansions, and `zlib` decompression output.

## Installation

Requires Rust `1.95` or later (`edition = "2024"`).

```bash
cargo add spacy-resf-segmenters
```

Or declare the dependency in `Cargo.toml`:

```toml
[dependencies]
spacy-resf-segmenters = { version = "0.1", features = ["lang-en", "lang-ja", "lang-ko", "lang-tr", "lang-fi", "lang-hu", "lang-ar", "lang-he", "lang-id", "lang-fa", "lang-th", "lang-zh", "lang-vi"] }
```

### Feature Flags

The default build compiles pure-Rust core infrastructure alongside the Archetype A rule-pack compiler and embedded dictionary support, excluding optional engine families until requested.

| Feature | Default | Enabled Capabilities | Dependency Impact |
| --- | --- | --- | --- |
| `default` | Yes | Enables `archetype-a` and `bundled-dicts` | Core `spacy-resf-*` crates only |
| `bundled-dicts` | Yes | Embeds compressed core vocabulary resources (capped at 2 MiB uncompressed per language) | None |
| `archetype-a` | Yes | Whitespace, regex affix, and exception rule-pack compiler (`RulePackSpec`, `RulePackLanguageSpec`, `MorphParadigmAnalyzer`) across 25 languages | None |
| `archetype-b` | No | `WordPunctScanner`, `AnalyzedWord` three-tier granularity projector, bounded `AffixRuleMachine`, three-slot `CliticCompatibilityEngine` (with external BAMA and ALMORGEANA `.db` loaders), `MorphotacticFstEngine` (with pure-Rust `.hfstol` `FstRuntime` and `TRmorph`/`Omorfi`/`emMorph` tag adapters), and monotonic `RtlCharNormalizer` across all 9 language groups (10 ISO codes) | None |
| `archetype-c` | No | Line-chunked `TrieDagEngine` solvers (`DagShortestPathSolver`, `Q40` `DagWeightedDpSolver`, single-trie `BiMmSolver`) and flat-arena `ScrdrTree` parser/evaluator across `th`, `zh`, and `vi` | None |
| `archetype-d` | No | Bounded `MorphLattice`, dual `i64` scorers (`HeuristicProfileScorer`, `StaticMatrixScorer` with `left-space-penalty-factor` and prohibited-edge penalties), Sudachi-compatible `CharCategoryOovProvider` (`char.def`/`unk.def`), `JoinNumericPass`, `JoinKatakanaOovPass`, `JapaneseSplitMode`, and external MeCab/`mecab-ko`/UniDic/Sudachi CSV static dictionary loader (`StaticLatticeDictionary`) across `ko` and `ja` | None |
| `lang-<iso>` | No | Enables an individual ISO language pack (`lang-en`, `lang-ja`, `lang-ko`, `lang-tr`, `lang-fi`, `lang-hu`, `lang-ar`, `lang-he`, `lang-id`, `lang-ms` -> `lang-id`, `lang-tl`, `lang-fa`, `lang-ur`, `lang-th`, `lang-zh`, `lang-vi`, etc.) | Enables matching `archetype-*` |
| `all-languages` | No | Enables all 40 `lang-*` flags across all 39 language groups | Core `spacy-resf-*` crates only |

## Quick Start

Enable language features such as `lang-fr`, `lang-ja`, `lang-ko`, `lang-ar`, `lang-he`, `lang-id`, `lang-fa`, `lang-th`, `lang-zh`, and `lang-vi` (with `bundled-dicts` active by default, or supply custom vocabularies and rulesets via `BlankOptions` when `bundled-dicts` is disabled):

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

    #[cfg(all(feature = "lang-ja", feature = "bundled-dicts"))]
    {
        let ja = blank("ja")?;
        let doc = ja.call("東京タワーの近くに住んでいます。")?;
        assert_eq!(doc.text(), "東京タワーの近くに住んでいます。");
    }

    #[cfg(all(feature = "lang-ko", feature = "bundled-dicts"))]
    {
        let ko = blank("ko")?;
        let doc = ko.call("서울 타워 근처에 살고 있습니다.")?;
        assert_eq!(doc.text(), "서울 타워 근처에 살고 있습니다.");
    }

    #[cfg(all(feature = "lang-tr", feature = "bundled-dicts"))]
    {
        let tr = blank("tr")?;
        let doc = tr.call("İstanbul'dan gelen öğrenciler kütüphanedeki kitapları inceledi.")?;
        assert_eq!(
            doc.text(),
            "İstanbul'dan gelen öğrenciler kütüphanedeki kitapları inceledi."
        );
    }

    #[cfg(all(feature = "lang-fi", feature = "bundled-dicts"))]
    {
        let fi = blank("fi")?;
        let doc = fi.call("Päätimme ettemme lähde ennen kuin talokin on valmis.")?;
        assert_eq!(
            doc.text(),
            "Päätimme ettemme lähde ennen kuin talokin on valmis."
        );
    }

    #[cfg(all(feature = "lang-hu", feature = "bundled-dicts"))]
    {
        let hu = blank("hu")?;
        let doc = hu.call("Tudod-e, hogy 2026-ban a víz 100°C-ben forr?")?;
        assert_eq!(doc.text(), "Tudod-e, hogy 2026-ban a víz 100°C-ben forr?");
    }

    #[cfg(all(feature = "lang-ar", feature = "bundled-dicts"))]
    {
        let ar = blank("ar")?;
        let doc = ar.call("قرأ الطالب الكتاب في المدرسة للكتاب.")?;
        assert_eq!(doc.text(), "قرأ الطالب الكتاب في المدرسة للكتاب.");
    }

    #[cfg(all(feature = "lang-he", feature = "bundled-dicts"))]
    {
        let he = blank("he")?;
        let doc = he.call("הילדים קראו את הספר בבית.")?;
        assert_eq!(doc.text(), "הילדים קראו את הספר בבית.");
    }

    #[cfg(all(feature = "lang-id", feature = "bundled-dicts"))]
    {
        let id = blank("id")?;
        let doc = id.call("Mereka membacakannya di perpustakaan.")?;
        assert_eq!(doc.text(), "Mereka membacakannya di perpustakaan.");
    }

    #[cfg(all(feature = "lang-fa", feature = "bundled-dicts"))]
    {
        let fa = blank("fa")?;
        let doc = fa.call("کتاب‌های پدرم روی میز است.")?;
        assert_eq!(doc.text(), "کتاب‌های پدرم روی میز است.");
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
        └── L4 langs (40 ISO catalog, all 40 packs active in langs/a/*, langs/b/{ar,fa,fi,he,hu,id,tl,tr,ur}, langs/c/{th,zh,vi} & langs/d/{ko,ja})
              └── L3 engines (RawSegmenter, rule_pack, affix_fst, trie_dag, morph_lattice)
                    └── L2 lexicon (SafeDoubleArrayTrie, PrefixMatchIter, FstRuntime [.hfstol], BoundedResourceLoader)
                          └── L1 span, norm, chunk
                                └── L0 limits, diag
```

| Crate | Layer / Role | Publishable |
| --- | --- | --- |
| `spacy-resf-segmenters` | Six-layer lossless segmentation pipeline, static rule packs, affix/clitic/FST/RTL analyzers, Trie-DAG solvers, morphological lattice engines, and `spacy-resf` bridge | Yes |
| `xtask` | Dependency-free pure-Rust decision ledger validator and six-stage CI runner | No |

## Scope, Limitations, and Local Verification

| Category | Items |
| --- | --- |
| Supported | All 40 ISO language codes across all 39 language groups via `blank("<iso>")`, `blank_with_options`, and `LanguageRegistry`: 25 whitespace, affix, and exception rule-pack languages (`bg`, `bn`, `ca`, `cs`, `da`, `de`, `el`, `en`, `es`, `fr`, `hr`, `it`, `la`, `lt`, `mk`, `nb`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `uk`); all 10 agglutinative, clitic, RTL, and FST language codes across 9 language groups: Turkish (`tr`: `MorphotacticFstEngine`, Turkish dotted/dotless `İ`/`ı` casing, two-way and four-way vowel harmony, stop voicing, vowel drop, gemination, `CompoundP3sgRoot`, apostrophe case protection, external `.dict` and `.hfstol` loaders, `Apache-2.0` `Zemberek-NLP` `tr_words.zlib`, `TurkishOptions`), Finnish (`fi`: clean-room Kotus 2024 gradation `*`/`*A`–`*M`, 15 nominal cases, possessive suffixes, 140 negative contractions, stem-verified `-kin/-kaan/-ko/-han/-pa` enclitic splitting, bounded 2-part compounds, colon inflections `VTT:ssa`/`14:s`, external `.hfstol` loader, `CC BY 4.0` Kotus `fi_words.zlib`, `FinnishOptions`), Hungarian (`hu`: clean-room three-way vowel harmony, `á->a`/`é->e` vowel-lengthening restoration, digraph-aware `-val/-vel` and `-vá/-vé` total consonant assimilation, `#OBLIQUE`/`#FORMS` lookup, `-e` interrogative clitic splitting, degree/temperature/date hyphen protection `100°C-ben`/`2026-ban`, external `.hfstol` loader, `CC BY-SA 4.0` Wiktionary `hu_words.zlib`, `HungarianOptions`), Arabic (`ar`: three-slot `CliticCompatibilityEngine`, `UD_Arabic-PADT` `CliticSplit`, lossless `ل+ال` `"ل"`+`"لكتاب"` projection, `14كم` digit-unit split, 16 safe abbreviations, external BAMA 6-file and ALMORGEANA `.db` loaders, `CC BY 4.0` Camel Morph MSA v1.0 `ar_words.zlib`, `ArabicOptions`), Hebrew (`he`: clean-room `מש״ה וכל״ב` proclitic slots, fused definite articles, `Gershayim`/`Geresh` preservation, two-tier `CC BY-SA 4.0` Wiktionary `he_words.zlib`, `HebrewOptions`), Indonesian and Malay (`id`, `ms`: `Sastrawi` 58-rule ECS disambiguator, separated `id`/`ms` lexical tables, `MIT` `id_words.zlib`, `MalayIndonesianOptions`), Tagalog (`tl`: clean-room focus/aspect prefixes, nasal assimilation, reduplication, discontinuous `-um-/-in-` infixes, `CC BY-SA 4.0` `tl_words.zlib`, `TagalogAffixOptions`), Persian (`fa`: monotonic `RTL` normalizer, `Hazm` `Conjugation` verb lemmatizer, enclitic split, `MIT` `fa_words.zlib`, `PersianHazmOptions`), and Urdu (`ur`: monotonic `RTL` normalizer, `WORDS_SPACE` and post-non-joiner splitters, composite `MIT` + `CC BY-SA 4.0` `ur_words.zlib`, `UrduOptions`); 3 unspaced or syllable-combining dictionary-graph languages: Thai (`th`: 29-rule `tcc_p`, `newmm`, `CC0-1.0` `th_words.zlib`), Chinese (`zh`: `Jieba` non-HMM `Q40` `DagDp` and `BiMm`, `MIT` `zh_dict_small.zlib`), and Vietnamese (`vi`: `BiMm` and flat-arena `ScrdrTree` `Rdr` modes, `CC BY-SA 4.0` `vi_words.zlib`); and 2 morphological lattice languages: Korean (`ko`: dual-backend `KoreanSegmenter` with `Open Korean Text` Hangul Jamo codec, monotonic colloquial/typo/coda-`ㄴ` normalizer, 21-branch plus `-르` irregular predicate conjugation and lemmatization, fixed-point `i64` `HeuristicProfileScorer`, three-tier `MorphemeSplit`/`CliticSplit`/`WordWithMorph` granularity, `spaCy` Korean `STOP_WORDS`, `TAG_MAP`, and `ko_like_num`, external `mecab-ko` static dictionary loader with `left-space-penalty-factor`, `Apache-2.0` `ko_words.zlib`, `KoreanOptions`) and Japanese (`ja`: hybrid `JapaneseSegmenter` with `Sudachi` monotonic normalizer, NFKC whitespace-expansion guard, prolonged-sound folding, and Kanji yomigana masking, `JUMAN 7.0` `katuyou` runtime inflection and `(4, 1)`-weighted `250x213` connection-matrix Viterbi search with prohibited-edge penalties, `Rendaku` left-context guard, `Rengo` idioms, 7 onomatopoeia mora matchers, `JoinNumericPass`, `JoinKatakanaOovPass`, `JapaneseSplitMode::{A, B, C}`, `spaCy` Japanese `STOP_WORDS`, UniDic `TAG_MAP`/`TAG_ORTH_MAP`/`TAG_BIGRAM_MAP`, and `ja_like_num`, external MeCab/UniDic/Sudachi CSV static dictionary loader, composite `BSD-3-Clause` + `Apache-2.0` `ja_words.zlib`, `JapaneseOptions`); plus pure-Rust `.hfstol` `FstRuntime`, `Token._.morphemes`, `MorphParadigmAnalyzer`, `LatinEncliticOptions`, `bn_normalize_view`, and explicit `SpacyError::Config` errors when `bundled-dicts` is disabled without custom lexicons |
| Deferred Languages | None: all 39 target language groups (40 cataloged ISO codes) are implemented; disabled features or unregistered ISO codes return domain error `E048` without silent whitespace fallback |
| Not Supported | Neural network tokenizers (including `SentencePiece`), statistical disambiguation models (`model_15k_v25.bin`), runtime parameter training (`L-BFGS`), `unsafe` memory-mapped (`mmap`) resource loaders, and bundled `AGPL`/`GPL`/`LGPL` code or non-commercial/proprietary treebank derivatives (`Omorfi`, `emMorph`, `HebMorph`, `PyArabic`, `CC BY-NC-*`, `VLSP 2013`) |

Run the canonical six-stage workspace verification suite, single-language feature profiles, and throughput benchmark locally:

```bash
cargo xtask ci
cargo test --no-default-features --features "lang-ja,bundled-dicts"
cargo test --no-default-features --features "lang-ja"
cargo test --no-default-features --features "lang-ko,bundled-dicts"
cargo test --no-default-features --features "lang-ko"
cargo test --no-default-features --features "lang-ko,lang-ja,bundled-dicts"
cargo test --no-default-features --features "archetype-d"
cargo bench --bench throughput --all-features
```

## License and Attribution

Package SPDX license expression: `Apache-2.0 AND CC-BY-4.0 AND CC-BY-SA-4.0`.

- All Rust source code, tests, benchmarks, and workspace tooling are licensed under `Apache-2.0` ([LICENSE](LICENSE)).
- Embedded vocabulary resources enabled by `bundled-dicts` retain their upstream data licenses:
  - `resources/th_words.zlib`: `CC0-1.0` (`PyThaiNLP` `words_th.txt`).
  - `resources/zh_dict_small.zlib`: `MIT` (`Jieba` `dict.txt.small`).
  - `resources/vi_words.zlib`: `CC BY-SA 4.0` (`Wiktionary` / `kaikki.org` Vietnamese headwords).
  - `resources/id_words.zlib`: `MIT` (`Sastrawi` `kata-dasar.txt`, shared by `id` and `ms`).
  - `resources/tl_words.zlib`: `CC BY-SA 4.0` (`Wiktionary` / `kaikki.org` Tagalog roots).
  - `resources/fa_words.zlib`: `MIT` (`Hazm` `verbs.dat`, `abbreviations.dat`, and core `words.dat` subset).
  - `resources/ur_words.zlib`: Composite `MIT` (`UrduHack` `WORDS_SPACE` and `spaCy` Urdu vocabulary) and `CC BY-SA 4.0` (`Wiktionary` / `kaikki.org` Urdu single-word headwords).
  - `resources/he_words.zlib`: `CC BY-SA 4.0` (`Wiktionary` / `kaikki.org` Hebrew unvocalized stems and possessed inflections).
  - `resources/ar_words.zlib`: `CC BY 4.0` (`NYUAD CAMeL Lab` `camel_morph_msa_v1.0.db` Modern Standard Arabic morphological tables).
  - `resources/tr_words.zlib`: `Apache-2.0` (`Zemberek-NLP` Turkish `.dict` lexicons and root attributes).
  - `resources/fi_words.zlib`: `CC BY 4.0` (Institute for the Languages of Finland / Kotus `Nykysuomen sanalista 2024` Finnish headwords and gradation paradigms).
  - `resources/hu_words.zlib`: `CC BY-SA 4.0` (`Wiktionary` / `kaikki.org` Hungarian base lemmas, oblique stems, and inflected forms).
  - `resources/ko_words.zlib`: `Apache-2.0` (`Open Korean Text` core 33 Korean dictionaries and `entity-freq` scores, excluding `wikipedia_title_nouns.txt`).
  - `resources/ja_words.zlib`: Composite `BSD-3-Clause` (`JUMAN 7.0` grammar, inflection, `250x213` connection cost matrix, core stem dictionaries, `Auto.dic`, `Rendaku.dic`, and `Rengo` idioms, excluding `Wikipedia.dic`) and `Apache-2.0` (`Sudachi` `char.def`, `unk.def`, and `rewrite.def`).

Detailed copyright notices and upstream attributions for `spacy-resf`, Python `spaCy`, `JUMAN 7.0`, `Sudachi`, `Open Korean Text`, `MeCab` and `mecab-ko`, `Zemberek-NLP`, `TRmorph`, Kotus (`Nykysuomen sanalista`), `NYUAD CAMeL Lab` (`Camel Morph`), `Sastrawi`, `Hazm`, `UrduHack`, `PyThaiNLP`, `Jieba`, `Wiktionary` / `kaikki.org`, `RDRsegmenter`, and other reference implementations are recorded in [NOTICE](NOTICE).
