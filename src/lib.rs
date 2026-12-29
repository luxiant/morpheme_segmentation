//! Deterministic pure-Rust word and morpheme segmentation across 59 language families (60 active
//! ISO codes, including all 22 Eighth Schedule languages of India), with pluggable
//! [`spacy-resf`](https://docs.rs/spacy-resf) pipeline adapters.
//!
//! `morpheme_segmentation` (`v1.1.0`) provides standalone non-neural multilingual tokenization,
//! Indic multi-script normalization and abugida syllabification, and morphological analysis whose
//! core segmentation layers (`L0`–`L3`) execute independently of any pipeline runtime, while
//! Layer 5 (`bridge`) mounts into `spacy-resf` via [`SegmenterDocTokenizer`],
//! [`LanguageRegistry`](spacy_language::LanguageRegistry), and
//! [`RegistryHub`](spacy_infra::registry::RegistryHub)
//! (`"morpheme_segmentation.SegmenterTokenizer.v1"`). All Rust source code is licensed under
//! `Apache-2.0`, and the 19 optional compressed core lexicons (`bundled-dicts`) retain their
//! attributed upstream data licenses (`Apache-2.0 AND CC-BY-4.0 AND CC-BY-SA-4.0`). Four standalone
//! offline examples (`basic_segmentation`, `morpheme_granularity`, `pipeline_integration`, and
//! `indic_languages`) accompany the crate.
//!
//! # Design Guarantees
//!
//! - **Safe Rust boundary:** Enforces `#![deny(unsafe_code)]` across every library and workspace target.
//! - **Lossless original text reconstruction:** Every normalization path, unspaced script
//!   scanner, and whitespace rule projects byte offsets back to valid UTF-8 boundaries so
//!   `Doc::text() == input` holds without empty-token (`E031`) failures.
//! - **Deterministic, non-ML execution:** Excludes neural weights, runtime training, and
//!   randomized `HashMap` iteration in favor of `BTreeMap` collections, zero-allocation
//!   [`PrefixMatchIter`] searches, and pure-integer `Q40` fixed-point `i64` dynamic programming.
//! - **Lock-free concurrency and bounded I/O:** Shares lexicons and engines through immutable
//!   reference-counted buffers (`Send + Sync`) while enforcing explicit [`SegmenterLimits`] across
//!   input text, external files, and zlib decompression.
//!
//! # Feature Flags
//!
//! | Feature | Default | Effect | Dependency Impact |
//! | --- | --- | --- | --- |
//! | `default` | Yes | Enables `all-languages` (all 60 cataloged `lang-*` flags, all four engine archetypes, and `bundled-dicts`) | Core `spacy-resf-*` crates only |
//! | `all-languages` | Yes (via `default`) | Enables `bundled-dicts` and all 60 active `lang-*` flags across 59 language families (including all 22 Eighth Schedule languages of India) | Core `spacy-resf-*` crates only |
//! | `bundled-dicts` | Yes (via `all-languages`) | Embeds 19 compressed core lexicons (up to 2 MiB uncompressed per language) | None |
//! | `archetype-a` | Yes (via `all-languages`) | Enables `engines::rule_pack` compiler (`RulePackSpec`, `RulePackLanguageSpec`, `MorphParadigmAnalyzer`) and three-family `IndicLowResourceMorphAnalyzer` | None |
//! | `archetype-b` | Yes (via `all-languages`) | Enables `engines::affix_fst` abugida scanner, three-tier granularity projector, affix machine, three-slot clitic matrix engine, `.hfstol` morphotactic FST engine, `SandhiAgglutinativeEngine`, and RTL normalizer | None |
//! | `archetype-c` | Yes (via `all-languages`) | Enables `engines::trie_dag` solvers (`DagShortestPathSolver`, `DagWeightedDpSolver`, `BiMmSolver`) and flat-arena `ScrdrTree` | None |
//! | `archetype-d` | Yes (via `all-languages`) | Enables `engines::morph_lattice` dual `i64` scorers (`HeuristicProfileScorer`, `StaticMatrixScorer`), `CharCategoryOovProvider`, `JoinNumericPass`, `JoinKatakanaOovPass`, `JapaneseSplitMode`, and external MeCab/`mecab-ko`/UniDic/Sudachi static dictionary loader | None |
//! | `lang-<iso>` | Yes (via `all-languages`) | Selects an individual language with `default-features = false` (`lang-en`, `lang-hi`, `lang-sa`, `lang-ta`, `lang-ml`, `lang-te`, `lang-kn`, `lang-sd`, `lang-ks`, `lang-gom`, `lang-sat`, `lang-mni`, `lang-mai`, `lang-doi`, `lang-brx`, `lang-ja`, `lang-ko`, `lang-tr`, `lang-fi`, `lang-hu`, `lang-ar`, `lang-he`, `lang-th`, `lang-zh`, `lang-vi`, `lang-ms` -> `lang-id`, etc.) | Activates matching `archetype-*` |
//!
//! # Quick Start
//!
//! ```rust
//! use morpheme_segmentation::{
//!     BlankOptions, NormalizedView, RawMorphemeSpan, RawSegmenter, SegmentationGranularity,
//!     SegmenterLimits, language_with_segmenter,
//! };
//! use spacy_infra::error::Result;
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
//! #[cfg(all(feature = "lang-ja", feature = "bundled-dicts"))]
//! {
//!     let ja_nlp = morpheme_segmentation::blank("ja")?;
//!     let ja_doc = ja_nlp.call("東京タワーの近くに住んでいます。")?;
//!     assert_eq!(ja_doc.text(), "東京タワーの近くに住んでいます。");
//! }
//!
//! #[cfg(all(feature = "lang-ko", feature = "bundled-dicts"))]
//! {
//!     let ko_nlp = morpheme_segmentation::blank("ko")?;
//!     let ko_doc = ko_nlp.call("서울 타워 근처에 살고 있습니다.")?;
//!     assert_eq!(ko_doc.text(), "서울 타워 근처에 살고 있습니다.");
//! }
//!
//! #[cfg(all(feature = "lang-tr", feature = "bundled-dicts"))]
//! {
//!     let tr_nlp = morpheme_segmentation::blank("tr")?;
//!     let tr_doc = tr_nlp.call("İstanbul'dan gelen öğrenciler kitapları inceledi.")?;
//!     assert_eq!(tr_doc.text(), "İstanbul'dan gelen öğrenciler kitapları inceledi.");
//! }
//!
//! #[cfg(all(feature = "lang-fi", feature = "bundled-dicts"))]
//! {
//!     let fi_nlp = morpheme_segmentation::blank("fi")?;
//!     let fi_doc = fi_nlp.call("Onko talokin jo valmis?")?;
//!     assert_eq!(fi_doc.text(), "Onko talokin jo valmis?");
//! }
//!
//! #[cfg(all(feature = "lang-hu", feature = "bundled-dicts"))]
//! {
//!     let hu_nlp = morpheme_segmentation::blank("hu")?;
//!     let hu_doc = hu_nlp.call("Tudod-e, hogy a víz 100°C-ben forr?")?;
//!     assert_eq!(hu_doc.text(), "Tudod-e, hogy a víz 100°C-ben forr?");
//! }
//!
//! #[cfg(all(feature = "lang-id", feature = "bundled-dicts"))]
//! {
//!     let id_nlp = morpheme_segmentation::blank("id")?;
//!     let id_doc = id_nlp.call("Mereka membacakannya di rumah.")?;
//!     assert_eq!(id_doc.text(), "Mereka membacakannya di rumah.");
//! }
//!
//! #[cfg(all(feature = "lang-ar", feature = "bundled-dicts"))]
//! {
//!     let ar_nlp = morpheme_segmentation::blank("ar")?;
//!     let ar_doc = ar_nlp.call("قرأ الطالب الكتاب في المدرسة.")?;
//!     assert_eq!(ar_doc.text(), "قرأ الطالب الكتاب في المدرسة.");
//! }
//!
//! #[cfg(all(feature = "lang-he", feature = "bundled-dicts"))]
//! {
//!     let he_nlp = morpheme_segmentation::blank("he")?;
//!     let he_doc = he_nlp.call("הילדים קראו בבית את הספר.")?;
//!     assert_eq!(he_doc.text(), "הילדים קראו בבית את הספר.");
//! }
//!
//! #[cfg(all(feature = "lang-fa", feature = "bundled-dicts"))]
//! {
//!     let fa_nlp = morpheme_segmentation::blank("fa")?;
//!     let fa_doc = fa_nlp.call("کتاب‌های پدرم اینجاست.")?;
//!     assert_eq!(fa_doc.text(), "کتاب‌های پدرم اینجاست.");
//! }
//!
//! #[cfg(all(feature = "lang-th", feature = "bundled-dicts"))]
//! {
//!     let th = morpheme_segmentation::blank("th")?;
//!     let th_doc = th.call("ฉันรักภาษาไทย")?;
//!     assert_eq!(th_doc.text(), "ฉันรักภาษาไทย");
//! }
//!
//! #[cfg(all(feature = "lang-zh", feature = "bundled-dicts"))]
//! {
//!     let zh = morpheme_segmentation::blank("zh")?;
//!     let zh_doc = zh.call("B超检查100%完成")?;
//!     assert_eq!(zh_doc.text(), "B超检查100%完成");
//! }
//!
//! #[cfg(all(feature = "lang-vi", feature = "bundled-dicts"))]
//! {
//!     use morpheme_segmentation::{VietnameseOptions, VietnameseSegmentMode, blank_with_options};
//!
//!     let vi = blank_with_options(
//!         "vi",
//!         BlankOptions::new()
//!             .with_register_extensions(true)
//!             .with_vietnamese_options(
//!                 VietnameseOptions::new()
//!                     .with_mode(VietnameseSegmentMode::Rdr)
//!                     .with_rdr_rules_str("True : object.conclusion = \"NN\"\n"),
//!             ),
//!     )?;
//!     let vi_doc = vi.call("Đại học Quốc gia")?;
//!     assert_eq!(vi_doc.text(), "Đại học Quốc gia");
//!     assert_eq!(vi_doc.get(0).unwrap().norm_()?.as_ref(), "Đại_học");
//! }
//!
//! #[cfg(feature = "lang-hi")]
//! {
//!     use morpheme_segmentation::{HindiMorphOptions, blank_with_options};
//!
//!     let hi_nlp = blank_with_options(
//!         "hin",
//!         BlankOptions::new().with_hindi_morph_options(HindiMorphOptions::new()),
//!     )?;
//!     let hi_doc = hi_nlp.call("लड़के ने कहानियाँ पढ़कर सुंदरता देखी।")?;
//!     assert_eq!(hi_doc.text(), "लड़के ने कहानियाँ पढ़कर सुंदरता देखी।");
//!     assert_eq!(hi_doc.get(0).unwrap().lemma_()?.as_ref(), "लड़का");
//! }
//!
//! #[cfg(all(feature = "lang-sa", feature = "bundled-dicts"))]
//! {
//!     let sa_nlp = morpheme_segmentation::blank("sa")?;
//!     let sa_doc = sa_nlp.call("चेति कोऽहम् ।")?;
//!     assert_eq!(sa_doc.text(), "चेति कोऽहम् ।");
//! }
//!
//! #[cfg(all(feature = "lang-ta", feature = "bundled-dicts"))]
//! {
//!     let ta_nlp = morpheme_segmentation::blank("ta")?;
//!     let ta_doc = ta_nlp.call("திரு. குமார் மரத்தில் பார்த்தார்.")?;
//!     assert_eq!(ta_doc.text(), "திரு. குமார் மரத்தில் பார்த்தார்.");
//! }
//!
//! #[cfg(all(feature = "lang-ml", feature = "bundled-dicts"))]
//! {
//!     let ml_nlp = morpheme_segmentation::blank("ml")?;
//!     let ml_doc = ml_nlp.call("കേരളത്തിൽ ആനയും കുട്ടികൾക്ക്.")?;
//!     assert_eq!(ml_doc.text(), "കേരളത്തിൽ ആനയും കുട്ടികൾക്ക്.");
//! }
//!
//! #[cfg(feature = "lang-sat")]
//! {
//!     use morpheme_segmentation::{
//!         IndicLowResourceMorphOptions, IndicMorphFamily, blank_with_options,
//!     };
//!
//!     let sat_nlp = blank_with_options(
//!         "sat",
//!         BlankOptions::new().with_low_resource_indic_morph_options(
//!             IndicLowResourceMorphOptions::new()
//!                 .with_family(IndicMorphFamily::Munda)
//!                 .with_extra_stems(["ᱚᱲᱟᱜ\tᱚᱲᱟᱜ\tNOUN"]),
//!         ),
//!     )?;
//!     let sat_doc = sat_nlp.call("ᱚᱲᱟᱜᱨᱮ ᱵᱤᱨᱫᱟᱹᱜᱟᱲᱨᱮ᱾")?;
//!     assert_eq!(sat_doc.text(), "ᱚᱲᱟᱜᱨᱮ ᱵᱤᱨᱫᱟᱹᱜᱟᱲᱨᱮ᱾");
//!     assert_eq!(sat_doc.get(0).unwrap().lemma_()?.as_ref(), "ᱚᱲᱟᱜ");
//! }
//!
//! let syllables = morpheme_segmentation::orthographic_syllabify(
//!     "नमस्ते",
//!     morpheme_segmentation::IndicScript::Devanagari,
//! );
//! assert_eq!(syllables.len(), 3);
//!
//! let nlp = language_with_segmenter(
//!     "xx",
//!     std::sync::Arc::new(WhitespaceDemoSegmenter),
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
//! | [`span`] | Original-byte morpheme spans ([`RawMorphemeSpan`], [`RawSubMorpheme`]) and monotonic UTF-8 boundary checks |
//! | [`norm`] | Piecewise monotonic normalization view ([`NormalizedView`]), 14-script Indic normalizer ([`indic_normalize_view`]), dual-script Sindhi/Kashmiri chunk normalizers, and static phonetic abugida syllabifier ([`orthographic_syllabify`]) |
//! | [`chunk`] | Linear-time paragraph, newline ([`line_chunk_ranges`]), and Unicode script-transition chunking ([`ScriptChunker`], including Brahmi, Ol Chiki, and Meetei Mayek) |
//! | [`lexicon`] | Immutable [`SafeDoubleArrayTrie`], [`PrefixMatchIter`], [`FstRuntime`], and [`BoundedResourceLoader`] |
//! | [`engines`] | [`RawSegmenter`] trait, [`SegmentationGranularity`], five-stage pipeline driver, and Archetypes A–D |
//! | [`langs`] | Static 59-language-group (60 active ISO code) catalog, ISO 639-2/3 alias resolution ([`resolve_segmenter_lang_alias`]), and explicit error routing |
//! | [`bridge`] | Lossless [`Doc`](spacy_core::Doc) builder, [`SegmenterDocTokenizer`], `Token._.morphemes`, and registry integration |
//!
//! # Compatibility and Integration Notes
//!
//! - **Pluggable `spacy-resf` integration without global state:** Register languages and the
//!   `"morpheme_segmentation.SegmenterTokenizer.v1"` `@tokenizers` factory into caller-owned
//!   [`LanguageRegistry`](spacy_language::LanguageRegistry) and
//!   [`RegistryHub`](spacy_infra::registry::RegistryHub) instances via
//!   [`register_segmenter_languages`] and [`register_segmenter_registries`], or call [`blank`] /
//!   [`blank_with_options`] for self-contained pipeline construction (accepting both canonical
//!   two- or three-letter ISO codes and ISO 639-2/3 aliases via [`resolve_segmenter_lang_alias`]).
//! - **Active language packs (59 language families / 60 ISO codes):** All 60 cataloged ISO codes
//!   are fully active: 40 Archetype A rule-pack languages (`as`, `bg`, `bn`, `brx`, `ca`, `cs`,
//!   `da`, `de`, `doi`, `el`, `en`, `es`, `fr`, `gom`, `gu`, `hi`, `hr`, `it`, `ks`, `la`, `lt`,
//!   `mai`, `mk`, `mni`, `mr`, `nb`, `ne`, `nl`, `or`, `pa`, `pl`, `pt`, `ro`, `ru`, `sat`, `sd`,
//!   `sk`, `sl`, `sv`, and `uk`, including optional [`HindiMorphOptions`],
//!   [`IndicLowResourceMorphOptions`], [`LatinEncliticOptions`], [`bn_normalize_view`],
//!   [`sd_normalize_view`], and [`ks_normalize_view`]), 15 Archetype B agglutinative, affix,
//!   clitic, reverse-sandhi, RTL, and FST ISO language codes across 14 language families (`ar`,
//!   `fa`, `fi`, `he`, `hu`, `id`, `kn`, `ml`, `ms`, `sa`, `ta`, `te`, `tl`, `tr`, and `ur`), 3
//!   Archetype C unspaced or syllable-combining dictionary-graph languages (`th`, `zh`, and `vi`),
//!   and 2 Archetype D morphological lattice languages (`ko` and `ja`) instantiate validated
//!   `spacy-resf` pipelines directly via [`blank`], [`blank_with_options`], or
//!   [`register_segmenter_languages`] when their corresponding `lang-<iso>` Cargo features are
//!   enabled. Embedded vocabulary files retain their attributed upstream data licenses
//!   (`Apache-2.0` for Zemberek-NLP tables in `resources/tr_words.zlib` and Open Korean Text core
//!   lexicons in `resources/ko_words.zlib`, composite `Apache-2.0` plus `CC BY-SA 4.0` for
//!   `tamil-toolkit`, `thamizhi-morph`, and Wiktionary Tamil tables in `resources/ta_words.zlib`,
//!   composite `BSD-3-Clause` plus `Apache-2.0` for `JUMAN 7.0`
//!   grammar/inflection/connection-matrix/stem tables and `Sudachi` character/rewrite definitions
//!   in `resources/ja_words.zlib`, `CC0-1.0` for `resources/th_words.zlib`, `MIT` for
//!   `resources/zh_dict_small.zlib`, `resources/id_words.zlib`, and `resources/fa_words.zlib`,
//!   `CC BY 4.0` for NYUAD Camel Morph MSA v1.0 tables in `resources/ar_words.zlib` and Kotus
//!   `Nykysuomen sanalista 2024` headwords in `resources/fi_words.zlib`, `CC BY-SA 4.0` for
//!   Wiktionary headwords in `resources/vi_words.zlib`, `resources/tl_words.zlib`,
//!   `resources/he_words.zlib`, `resources/hu_words.zlib`, `resources/te_words.zlib`, and
//!   `resources/kn_words.zlib`, and composite `MIT` plus `CC BY-SA 4.0` for
//!   `resources/ur_words.zlib`, `resources/sa_words.zlib`, and `resources/ml_words.zlib`). When
//!   `bundled-dicts` is disabled, dictionary-backed segmenters (`ar`, `fa`, `fi`, `he`, `hu`,
//!   `id`, `ja`, `kn`, `ko`, `ml`, `ms`, `sa`, `ta`, `te`, `tl`, `tr`, `ur`, `th`, `zh`, and
//!   `vi`) require an explicit custom or external lexicon through [`BlankOptions`] rather than
//!   degrading silently to character or whitespace splitting.
//! - **Explicit feature and registration diagnostics:** Calling a disabled `lang-<iso>` Cargo
//!   feature or an unregistered ISO code never falls back silently to whitespace splitting; it
//!   returns [`SpacyError::Domain`](spacy_infra::error::SpacyError::Domain) (`E048`).

#![deny(unsafe_code)]

// DD:F-1 — Keep Rust source under Apache-2.0 and permit <= 2 MiB attributed lexicons while isolating GPL/non-commercial assets.
// DD:F-4 — Enforce #![deny(unsafe_code)] and edition 2024 stable Rust across all crate targets.
// DD:DQ-1 — Declare Apache-2.0 AND CC-BY-4.0 AND CC-BY-SA-4.0 package license with unidirectional dependency on MIT spacy-resf core crates.
// DD:DQ-2 — Expose morpheme_segmentation v1.0.0 library crate from workspace root alongside crates/xtask.
// DD:DQ-3 — Consume spacy-resf-infra, spacy-resf-core, spacy-resf-language, and spacy-resf-rules via SemVer 1.x workspace dependencies.
// DD:DQ-9 — Organize crate into six unidirectional acyclic layers (L0 limits/diag through L5 bridge).
// DD:DQ-12 — Gate engines, bundled dictionaries, and 39 language families behind three-tier Cargo feature flags with all-languages default.
// DD:DQ-37 — Separate Apache-2.0 Rust code attribution from individual bundled-dicts vocabulary data licenses.
// DD:DQ-81 — Unify package and library identifier as morpheme_segmentation v1.0.0.
// DD:DQ-82 — Enable all-languages (including bundled-dicts) by default while supporting opt-out minimal builds.
// DD:DQ-83 — Freeze SemVer 1.0 public API surface, isolate internal lexicon helpers, and enforce missing_docs = "deny".
// DD:DQ-95 — Expose active Sanskrit (sa) and Dravidian (ta, ml, te, kn) Archetype B segmenter types behind lang-* features.
// DD:DQ-101 — Re-export only public Segmenter, Options, STOP_WORDS, and *_like_num items while keeping *_lex.rs private.
// DD:DQ-103 — Expose all 60 cataloged ISO codes across 59 language families as active without planned Unimplemented packs.
// DD:DQ-104 — Re-export IndicMorphFamily, IndicLowResourceMorphOptions, and IndicLowResourceMorphAnalyzer behind archetype-a.
// DD:DQ-105 — Re-export sd_normalize_view, ks_normalize_view, and dual-script Sindhi/Kashmiri rule-pack specs behind lang-sd and lang-ks.
// DD:DQ-106 — Re-export Santali (sat) Ol Chiki and Manipuri (mni) Meetei Mayek rule-pack specs, stop words, and like_num behind lang-sat and lang-mni.
// DD:DQ-107 — Re-export Konkani (gom), Maithili (mai), Dogri (doi), and Bodo (brx) rule-pack specs, stop words, and like_num behind their lang-* features.
// DD:DQ-109 — Preserve SemVer 1.0 public API compatibility under morpheme_segmentation v1.1.0 across 59 language families (60 ISO codes) and 19 bundled dictionaries.
// DD:DQ-112 — Document v1.1.0 60-ISO coverage, Indic normalization/syllabification/paradigm options, and four standalone examples in root Rustdoc.
// DD:rej:copyleft-crate-license — Reject GPL/LGPL crate licensing.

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
    get_segmenter_language_spec, get_token_morphemes, language_with_segmenter,
    register_morpheme_extensions, register_segmenter_languages, register_segmenter_registries,
    set_token_morphemes,
};
pub use chunk::{
    NonEmptyLines, ScriptChunker, ScriptGroup, iter_nonempty_lines, line_chunk_ranges,
};
pub use diag::ExplainStep;
#[cfg(feature = "archetype-b")]
pub use engines::affix_fst::{
    AffixKind, AffixRuleMachine, AffixStripCandidate, AffixStripRule, AnalyzedMorpheme,
    AnalyzedWord, AppliedAffixStep, CliticAnalysisCandidate, CliticCompatibilityEngine,
    CliticEngineSpec, CliticPrefixEntry, CliticStemEntry, CliticSubPiece, CliticSuffixEntry,
    DEFAULT_MAX_AFFIX_BRANCH_CANDIDATES, DEFAULT_MAX_AFFIX_STRIP_DEPTH,
    DEFAULT_MAX_CLITIC_CANDIDATES, DEFAULT_MAX_SANDHI_BRANCH_CANDIDATES,
    DEFAULT_MAX_SANDHI_DECOMP_DEPTH, EndingMatchKind, FstAnalysisFormat, MonotonicEditBuilder,
    MorphemeRole, MorphotacticCandidate, MorphotacticFstEngine, MorphotacticRootEntry,
    MorphotacticSuffixRule, ParsedFstAnalysis, PhonologicalSuffixGuesser, RtlCharNormalizer,
    SandhiAffixRule, SandhiAgglutinativeEngine, SandhiAnalysisCandidate, SandhiBoundaryKind,
    SandhiConstituent, SandhiOovCandidate, SandhiOovGuesser, SandhiRewriteRule, SandhiStemEntry,
    ScannedToken, ScannedTokenKind, StaticExceptionPiece, StaticWordException,
    SuffixEndingGuesserRule, WordPunctScanner, WordPunctScannerConfig, decode_buckwalter_to_arabic,
    fold_arabic_lookup_char, is_abugida_combining_mark, is_supported_digit, parse_fst_analysis,
    project_analyzed_word, project_analyzed_words, project_sandhi_candidate_atomically,
};
#[cfg(feature = "archetype-d")]
pub use engines::morph_lattice::{
    CHAR_BOUNDARY_NO_OOV_BOW, CHAR_BOUNDARY_NO_OOV_EOW, CharCategoryDef, CharCategoryInfo,
    CharCategoryOovProvider, CharCategoryTable, DEFAULT_MAX_OOV_GROUPING_CHARS,
    DEFAULT_MIN_KATAKANA_OOV_CHARS, DEFAULT_OVERSIZED_LINE_MAX_BYTES, DenseConnectionMatrix,
    HeuristicProfileScorer, JUMAN_SCORER_WEIGHTS, JapaneseSplitMode, JoinKatakanaOovPass,
    JoinNumericPass, LatticeCandidateProvider, LatticeEdgeMeta, LatticeNode, LatticeScorer,
    LatticeSubPart, LeftSpacePenaltyTable, MECAB_SCORER_WEIGHTS, MorphLattice, MorphLatticeEngine,
    NumericParseError, NumericParser, OktPos, OovCandidate, PROFILE_SCORE_SCALE,
    PROHIBITED_EDGE_PENALTY, PROHIBITED_MATRIX_CELL_SENTINEL, PosIdTable, PosSequenceAutomaton,
    ProfileCandidateToken, ProfileWeights, ProjectedPiece, StaticDictionaryBundle,
    StaticLatticeDictionary, StaticLexiconEntry, StaticMatrixScorer, UnkTemplate,
    has_josa_coda_mismatch, project_japanese_split_mode, project_pieces_atomically,
    split_oversized_line_ranges,
};
#[cfg(feature = "archetype-a")]
pub use engines::rule_pack::{
    BaseExceptionFilterFn, BasePunctuationPreset, IsCurrencyFn, LikeNumFn, MorphParadigmAnalyzer,
    MorphParadigmCandidate, RulePackLanguageSpec, RulePackSpec, StaticExceptionRule,
    StaticExceptionToken, StaticNormEntry,
};
#[cfg(feature = "archetype-c")]
pub use engines::trie_dag::{
    BiMmSolver, BiMmTieBreak, DagShortestPathSolver, DagWeightedDpSolver, FIXED_LN_ONE,
    FIXED_LN_SCALE_SHIFT, MAX_SCRDR_DEPTH, SCRDR_TAG_SENTINEL, SCRDR_WORD_SENTINEL, ScrdrAction,
    ScrdrContext, ScrdrNode, ScrdrOperator, ScrdrPredicate, ScrdrSlot, ScrdrTree, TrieDagEngine,
    WeightedDagEdge, fixed_ln_diff,
};
pub use engines::{
    EngineArchetype, RawSegmenter, SegmentationGranularity, run_segmentation_pipeline,
};
#[cfg(feature = "lang-as")]
pub use langs::a::r#as::{AS_STOP_WORDS, as_language_spec, as_like_num};
#[cfg(feature = "lang-bn")]
pub use langs::a::bn::{
    BengaliNormalizeOptions, bn_normalize_view, bn_normalize_view_with_options,
};
#[cfg(feature = "lang-brx")]
pub use langs::a::brx::{BRX_STOP_WORDS, brx_language_spec, brx_like_num};
#[cfg(feature = "lang-doi")]
pub use langs::a::doi::{DOI_STOP_WORDS, doi_language_spec, doi_like_num};
#[cfg(feature = "lang-gom")]
pub use langs::a::gom::{GOM_STOP_WORDS, gom_language_spec, gom_like_num};
#[cfg(feature = "lang-gu")]
pub use langs::a::gu::{GU_STOP_WORDS, gu_language_spec, gu_like_num};
#[cfg(feature = "lang-hi")]
pub use langs::a::hi::{
    HI_STOP_WORDS, HindiMorphAnalyzer, HindiMorphOptions, hi_language_spec, hi_like_num,
};
#[cfg(feature = "lang-ks")]
pub use langs::a::ks::{KS_STOP_WORDS, ks_language_spec, ks_like_num};
#[cfg(feature = "lang-la")]
pub use langs::a::la::{LatinEncliticOptions, segment_latin_enclitic_spans, split_latin_enclitic};
#[cfg(feature = "lang-mai")]
pub use langs::a::mai::{MAI_STOP_WORDS, mai_language_spec, mai_like_num};
#[cfg(feature = "lang-mni")]
pub use langs::a::mni::{MNI_STOP_WORDS, mni_language_spec, mni_like_num};
#[cfg(feature = "lang-mr")]
pub use langs::a::mr::{MR_STOP_WORDS, mr_language_spec, mr_like_num};
#[cfg(feature = "lang-ne")]
pub use langs::a::ne::{NE_STOP_WORDS, ne_language_spec, ne_like_num};
#[cfg(feature = "lang-or")]
pub use langs::a::or::{OR_STOP_WORDS, or_language_spec, or_like_num};
#[cfg(feature = "lang-pa")]
pub use langs::a::pa::{PA_STOP_WORDS, pa_language_spec, pa_like_num};
#[cfg(feature = "lang-sat")]
pub use langs::a::sat::{SAT_STOP_WORDS, sat_language_spec, sat_like_num};
#[cfg(feature = "lang-sd")]
pub use langs::a::sd::{SD_STOP_WORDS, sd_language_spec, sd_like_num};
#[cfg(feature = "archetype-a")]
pub use langs::a::{IndicLowResourceMorphAnalyzer, IndicLowResourceMorphOptions, IndicMorphFamily};
#[cfg(feature = "lang-ar")]
pub use langs::b::ar::{AR_STOP_WORDS, ArabicOptions, ArabicSegmenter, ar_like_num};
#[cfg(feature = "lang-fa")]
pub use langs::b::fa::{FA_STOP_WORDS, PersianHazmOptions, PersianHazmSegmenter, fa_like_num};
#[cfg(feature = "lang-fi")]
pub use langs::b::fi::{FI_STOP_WORDS, FinnishOptions, FinnishSegmenter, fi_like_num};
#[cfg(feature = "lang-he")]
pub use langs::b::he::{HE_STOP_WORDS, HebrewOptions, HebrewSegmenter, he_like_num};
#[cfg(feature = "lang-hu")]
pub use langs::b::hu::{HU_STOP_WORDS, HungarianOptions, HungarianSegmenter, hu_like_num};
#[cfg(feature = "lang-id")]
pub use langs::b::id::{
    ID_STOP_WORDS, MS_STOP_WORDS, MalayIndonesianOptions, MalayIndonesianSegmenter, id_is_currency,
    id_like_num, is_invalid_affix_pair, is_precedence_adjusted, ms_is_currency, ms_like_num,
};
#[cfg(feature = "lang-kn")]
pub use langs::b::kn::{KN_STOP_WORDS, KannadaOptions, KannadaSegmenter, kn_like_num};
#[cfg(feature = "lang-ml")]
pub use langs::b::ml::{ML_STOP_WORDS, MalayalamOptions, MalayalamSegmenter, ml_like_num};
#[cfg(feature = "lang-sa")]
pub use langs::b::sa::{SA_STOP_WORDS, SanskritOptions, SanskritSegmenter, sa_like_num};
#[cfg(feature = "lang-ta")]
pub use langs::b::ta::{TA_STOP_WORDS, TamilOptions, TamilSegmenter, ta_like_num};
#[cfg(feature = "lang-te")]
pub use langs::b::te::{TE_STOP_WORDS, TeluguOptions, TeluguSegmenter, te_like_num};
#[cfg(feature = "lang-tl")]
pub use langs::b::tl::{TL_STOP_WORDS, TagalogAffixOptions, TagalogAffixSegmenter, tl_like_num};
#[cfg(feature = "lang-tr")]
pub use langs::b::tr::{TR_STOP_WORDS, TurkishOptions, TurkishSegmenter, tr_like_num};
#[cfg(feature = "lang-ur")]
pub use langs::b::ur::{UR_STOP_WORDS, UrduOptions, UrduSegmenter, ur_like_num};
#[cfg(feature = "lang-th")]
pub use langs::c::th::{
    TH_STOP_WORDS, THAI_NEWMM_MAX_GRAPH_SIZE, THAI_SAFE_SCAN_BEGIN_CHARS, THAI_SAFE_SCAN_END_CHARS,
    ThaiNewmmOptions, ThaiNewmmSegmenter, th_like_num, valid_tcc_boundaries,
    valid_tcc_char_boundaries,
};
#[cfg(feature = "lang-vi")]
pub use langs::c::vi::{
    VI_STOP_WORDS, VietnameseOptions, VietnameseSegmentMode, VietnameseSegmenter,
    canonicalize_vi_tone_lower, normalize_vi_compound_key, vi_like_num,
};
#[cfg(feature = "lang-zh")]
pub use langs::c::zh::{
    ChineseJiebaOptions, ChineseJiebaSegmenter, ChineseSegmentMode, ZH_STOP_WORDS, zh_like_num,
};
#[cfg(feature = "lang-ja")]
pub use langs::d::ja::{
    JA_STOP_WORDS, JA_TAG_MAP, JapaneseOptions, JapaneseSegmenter, JapaneseUserEntry, ja_like_num,
    ja_normalize_view, ja_tag_to_pos, resolve_japanese_pos,
};
#[cfg(feature = "lang-ko")]
pub use langs::d::ko::{
    DOUBLE_CODAS, HANGUL_CODAS, HANGUL_ONSETS, HANGUL_VOWELS, HangulChar, KO_STOP_WORDS,
    KO_TAG_MAP, KoreanOptions, KoreanSegmenter, has_coda as ko_has_coda, ko_like_num,
    ko_normalize_view, ko_tag_to_pos, split_double_coda as ko_split_double_coda,
};
pub use langs::{
    LANGUAGE_CATALOG, LanguageCatalogEntry, create_language_spec, create_raw_segmenter,
    lookup_catalog_entry, resolve_segmenter_lang_alias,
};
pub use lexicon::{
    BoundedResourceLoader, DEFAULT_MAX_FST_VISITS, FST_EPSILON, FlagDiacriticOperation,
    FlagOperator, FstOutput, FstRuntime, FstState, FstTransition, HFSTOL_MAGIC,
    HFSTOL_NO_SYMBOL_NUMBER, HFSTOL_NO_TABLE_INDEX, HFSTOL_TRANSITION_TARGET_TABLE_START,
    HFSTOL_WEIGHT_SCALE, MAX_BUNDLED_DICT_BYTES, PrefixMatchIter, SafeDoubleArrayTrie, TrieMatch,
};
pub use limits::SegmenterLimits;
pub use norm::{
    EditSegment, IndicNasalMode, IndicNormOptions, IndicScript, IndicScriptNormalizer,
    NormalizedView, indic_normalize_view, orthographic_syllabify,
};
#[cfg(feature = "lang-ks")]
pub use norm::{ks_normalize_view, ks_normalize_view_with_options};
#[cfg(feature = "lang-sd")]
pub use norm::{sd_normalize_view, sd_normalize_view_with_options};
pub use span::{RawMorphemeSpan, RawSubMorpheme, validate_monotonic_spans};
