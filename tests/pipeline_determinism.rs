//! End-to-end `spacy-resf` pipeline integration, `DocBin` round-trip, multi-thread determinism,
//! `Token._.morphemes` extension, and deferred or feature-disabled language error tests.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;

use common::DummyNormalizingSegmenter;
use morpheme_segmentation::{
    BlankOptions, EngineArchetype, LANGUAGE_CATALOG, MorphemeRecord, SEGMENTER_TOKENIZER_FACTORY,
    SegmentationGranularity, SegmenterDocTokenizer, SegmenterLimits, blank, blank_with_options,
    create_language_spec, create_raw_segmenter, get_segmenter_language_spec, get_token_morphemes,
    language_with_segmenter, lookup_catalog_entry, register_morpheme_extensions,
    register_segmenter_languages, register_segmenter_registries, resolve_segmenter_lang_alias,
    set_token_morphemes,
};
use spacy_core::tokens::DocBin;
use spacy_core::vocab::Vocab;
use spacy_infra::error::SpacyError;
use spacy_infra::registry::RegistryHub;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::AddPipeOptions;
use spacy_language::tokenizer::DocTokenizer;
use spacy_rules::{Matcher, TokenPattern};

// DD:F-4 — Verify byte-identical multi-threaded inference and DocBin serialization across OS threads.
// DD:DQ-13 — Verify explicit Unimplemented { deferred_id } (O-2..O-4) and E048 errors without internal marker leakage.
// DD:DQ-14 — Verify Sentencizer/Matcher integration, RegistryHub registration, serializable branching, and E090.
// DD:DQ-17 — Validate offline end-to-end pipeline determinism and extension round-trips.
// DD:DQ-19 — Confirm implemented Archetype A packs construct native pipelines via blank and LanguageRegistry.
// DD:DQ-22 — Confirm blank("en") matches upstream spacy-resf-rules en norms, stop words, and like_num flags.
// DD:DQ-23 — Validate LIKE_NUM bindings, Sentencizer, and DocBin round-trips on compiled RulePackLanguageSpec languages.
// DD:DQ-24 — Validate end-to-end Sentencizer and DocBin round-trips across Western European Archetype A languages.
// DD:DQ-26 — Confirm all 25 Archetype A languages are implemented with zero O-1 Unimplemented errors while O-2..O-4 remain active.
// DD:DQ-27 — Validate LIKE_NUM and Slovenian IS_CURRENCY lexical attributes across Slavic and Baltic rule packs.
// DD:DQ-28 — Validate deterministic MorphParadigmAnalyzer candidate projection onto Token._.morphemes for ru and uk Docs.
// DD:DQ-29 — Validate Greek, Latin (including Roman numeral LIKE_NUM), and Bengali pipeline determinism.
// DD:DQ-30 — Validate end-to-end Sentencizer and DocBin round-trips across all 25 Archetype A languages.
// DD:DQ-32 — Confirm th and zh are active in LANGUAGE_CATALOG while vi preserves SpacyError::Unimplemented { deferred_id: "O-2" }.
// DD:DQ-35 — Validate Thai Sentencizer/Matcher/DocBin, STOP_WORDS/LIKE_NUM, multi-thread determinism, and external lexicon serializability.
// DD:DQ-36 — Validate Chinese DagDp/BiMm, suggest_freq, '#' userdict entries, STOP_WORDS/LIKE_NUM, and multi-thread determinism.
// DD:DQ-38 — Validate explicit SpacyError when bundled-dicts is disabled and direct BlankOptions custom lexicon injection.
// DD:DQ-40 — Confirm all 3 Archetype C languages (th, zh, vi) eliminate O-2 Unimplemented errors while O-3 and O-4 remain active.
// DD:DQ-41 — Validate flat-arena ScrdrTree evaluation, visit limits, and external .RDR file loading through Vietnamese pipelines.
// DD:DQ-43 — Validate Vietnamese BiMm/Rdr modes, single-space compound surface, underscore norm_, and multi-line Token._.morphemes projection.
// DD:DQ-44 — Validate Vietnamese bidirectional STOP_WORDS (3,513 entries), LIKE_NUM, Sentencizer, Matcher, and DocBin round-trips.
// DD:DQ-46 — Confirm fa, id, ms, tl, and ur are active under Archetype B while ar, fi, he, hu, and tr remain deferred under O-3.
// DD:DQ-47 — Validate 3-granularity Token._.morphemes byte-span integrity across active Archetype B pipelines.
// DD:DQ-49 — Validate Indonesian and Malay Sastrawi ECS pipelines, separated STOP_WORDS/LIKE_NUM/IS_CURRENCY, and external dictionaries.
// DD:DQ-50 — Validate Tagalog clean-room affix/infix pipeline, contractions, STOP_WORDS/LIKE_NUM, and external dictionaries.
// DD:DQ-51 — Validate Persian RTL WritingSystem, Hazm verb/noun lemmatization, clitics, STOP_WORDS/LIKE_NUM, and external words.dat.
// DD:DQ-52 — Validate Urdu RTL WritingSystem, WORDS_SPACE and post-non-joiner splits, STOP_WORDS/LIKE_NUM, and external lexicons.
// DD:DQ-53 — Validate BlankOptions custom lexicon overrides, is_serializable() == false on external files, and SpacyError::Config without bundled-dicts.
// DD:DQ-55 — Confirm ar and he are active under Archetype B while fi, hu, and tr remain deferred under O-3.
// DD:DQ-56 — Validate CliticCompatibilityEngine external BAMA 6-file and ALMORGEANA .db loading via Arabic pipelines.
// DD:DQ-57 — Validate Hebrew RTL WritingSystem, מש״ה וכל״ב proclitics, fused definite articles, Gershayim preservation, STOP_WORDS/LIKE_NUM, and external dictionaries.
// DD:DQ-58 — Validate Arabic RTL WritingSystem, UD_Arabic-PADT clitic splits, للكتاب fusion, 14كم unit splits, 16 safe exceptions, and STOP_WORDS/LIKE_NUM.
// DD:DQ-59 — Validate Semitic BlankOptions (hebrew_options, arabic_options), external-loader serializability, and no-dict SpacyError::Config errors.
// DD:DQ-61 — Confirm all 10 Archetype B languages (ar, fa, fi, he, hu, id, ms, tl, tr, ur) eliminate O-3 Unimplemented errors while O-4 (ja, ko) remains active.
// DD:DQ-62 — Validate external synthetic .hfstol file loading (TRmorph, Omorfi, emMorph formats) and Token._.morphemes projection across tr, fi, and hu pipelines.
// DD:DQ-63 — Validate Turkish morphophonemics, apostrophe inflections, multi-word NORM exceptions, STOP_WORDS/LIKE_NUM, and external dict/.hfstol serializability.
// DD:DQ-64 — Validate Finnish Kotus gradation, enclitic particle splitting, negative contractions, colon inflections, STOP_WORDS/LIKE_NUM, and external dict/.hfstol.
// DD:DQ-65 — Validate Hungarian vowel lengthening, digraph assimilation, -e interrogative clitic, temperature/date hyphens, STOP_WORDS/LIKE_NUM, and external dict/.hfstol.
// DD:DQ-66 — Validate BlankOptions (turkish_options, finnish_options, hungarian_options), SpacyError::Config without bundled-dicts, and multithreaded DocBin determinism.
// DD:DQ-68 — Confirm ko is active under Archetype D while only ja preserves SpacyError::Unimplemented { deferred_id: "O-4" }.
// DD:DQ-69 — Validate atomic UTF-8 reverse projection, dual i64 lattice scorers, and multithreaded Korean DocBin determinism.
// DD:DQ-70 — Validate Korean 3-tier SegmentationGranularity, Okt irregular predicate lemmas, and colloquial normalization.
// DD:DQ-72 — Validate external mecab-ko and Japanese static dictionary directory loading, left-space-penalty-factor switching, and is_serializable() == false.
// DD:DQ-73 — Validate Korean BlankOptions, STOP_WORDS (58), TAG_MAP (43 + OktPos), precision ko_like_num, and no-dict SpacyError::Config.
// DD:DQ-75 — Confirm all 40 ISO catalog entries across all 39 language groups are implemented with zero O-1..O-4 Unimplemented errors.
// DD:DQ-77 — Validate Japanese JUMAN 7.0 + Sudachi hybrid segmentation, katuyou lemmas, Rengo idioms, and onomatopoeia templates.
// DD:DQ-78 — Validate Japanese SplitMode::{A, B, C}, JoinNumericPass, JoinKatakanaOovPass, and external Sudachi/UniDic CSV dictionary bundles.
// DD:DQ-79 — Validate Japanese BlankOptions, STOP_WORDS (154), TAG_MAP (54) + TAG_ORTH_MAP + TAG_BIGRAM_MAP, precision ja_like_num, Sentencizer, Matcher, and multithreaded DocBin determinism.
// DD:DQ-81 — Verify "morpheme_segmentation.SegmenterTokenizer.v1" factory registration and config binding across pipelines.
// DD:DQ-85 — Validate all active ISO catalog entries end-to-end across blank, LanguageRegistry/RegistryHub, Sentencizer, Matcher, Token._.morphemes, DocBin round-trips, multithreaded determinism, and no-dict SpacyError::Config contracts.
// DD:DQ-87 — Verify 60-entry catalog active vs deferred O-5 SpacyError::Unimplemented { deferred_id: "O-5" } contracts.
// DD:DQ-92 — Verify ISO 639-2/3 three-letter Indic alias routing across lookup_catalog_entry, blank, LanguageRegistry, and SegmenterTokenizer.v1.
// DD:DQ-95 — Confirm 51 language families (52 ISO codes, including sa, ta, ml, te, kn) are active while 8 Indic codes remain deferred under O-5.
// DD:DQ-96 — Validate SandhiAgglutinativeEngine Token._.morphemes projection, external TSV stem files, and synthetic .hfstol overrides across sa, ta, ml, te, and kn.
// DD:DQ-97 — Validate Sanskrit BlankOptions, SA_STOP_WORDS (329), sa_like_num, fused ac-sandhi vs splittable avagraha/visarga sandhi, and san alias routing.
// DD:DQ-98 — Validate Tamil BlankOptions, TA_STOP_WORDS (125), ta_like_num (decomposed/NFC + ௰/௱/௲), Nannool punarchi, and tam alias routing.
// DD:DQ-99 — Validate Malayalam BlankOptions, ML_STOP_WORDS (9), ml_like_num (cleaned typos + ൰..൸ + num.fst), 10 cases, and mal alias routing.
// DD:DQ-100 — Validate Telugu and Kannada BlankOptions, STOP_WORDS, like_num, irregular obliques, OOV stem guesser, and tel/kan alias routing.
// DD:DQ-101 — Validate 20 dictionary-backed languages return SpacyError::Config without bundled-dicts and language-mismatch BlankOptions return SpacyError::Config.
// DD:DQ-103 — Confirm all 60 cataloged ISO codes across 59 language families are implemented with zero runtime SpacyError::Unimplemented branches anywhere in src/.
// DD:DQ-104 — Validate IndicLowResourceMorphOptions end-to-end across Indo-Aryan, Tibeto-Burman, and Munda pipelines (external TSV stems, OOV preservation, limits, mismatch errors).
// DD:DQ-105 — Validate Sindhi (sd / snd) and Kashmiri (ks / kas) RTL WritingSystem, dual-script Sentencizer (۔ and ।), STOP_WORDS, and like_num.
// DD:DQ-106 — Validate Santali (sat) Ol Chiki Mucaad (᱾/᱿) and Manipuri (mni) Meetei Mayek Cheikhei (꯫) Sentencizer, STOP_WORDS, and like_num.
// DD:DQ-107 — Validate Konkani (gom / kok), Maithili (mai), Dogri (doi / dgo), Bodo (brx), and the complete 60-ISO + 18-alias multithreaded DocBin determinism matrix.
// DD:O-5 — Confirm O-5 closure with all 20 scheduled Indic catalog entries active and historical deferred_id metadata preserved.

#[test]
fn pipeline_integrates_sentencizer_matcher_docbin_and_explain() {
    let mut nlp = language_with_segmenter(
        "xx",
        Arc::new(DummyNormalizingSegmenter),
        BlankOptions::new().with_register_extensions(true),
    )
    .unwrap();
    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let input = "ㅋㅋㅋㅋ 안녕! 東京\u{3000}２０２６ＡＩ 테스트.";
    let doc = nlp.call(input).unwrap();
    assert_eq!(doc.text(), input);

    // Sentencizer detects two sentences separated by '!'.
    let sents = doc.sents().unwrap();
    assert_eq!(sents.len(), 2);

    // Matcher matches normalized single-token ("ㅋㅋ") and multi-token script-split ("2026" + "ai") sequences.
    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add("LAUGH", vec![vec![TokenPattern::new().with_lemma("ㅋㅋ")]])
        .unwrap();
    matcher
        .add(
            "YEAR_AI_SEQ",
            vec![vec![
                TokenPattern::new().with_lemma("2026"),
                TokenPattern::new().with_lemma("ai"),
            ]],
        )
        .unwrap();
    let matches = matcher.call(&doc).unwrap();
    assert_eq!(matches.len(), 2);

    // Deterministic explain() output from active DocTokenizer.
    let explained = nlp.tokenizer().explain("ㅋㅋㅋㅋ!").unwrap();
    assert_eq!(
        explained,
        vec![
            (String::from("NORM_WORD"), String::from("ㅋㅋㅋㅋ")),
            (String::from("PUNCT"), String::from("!")),
        ]
    );

    // DocBin binary serialization round-trip preserves exact input text and token annotations.
    let mut bin = DocBin::new();
    bin.add(&doc).unwrap();
    let payload = bin.to_bytes().unwrap();
    let restored_docs = DocBin::from_bytes(&payload)
        .unwrap()
        .get_docs(Arc::clone(nlp.vocab()))
        .unwrap();
    assert_eq!(restored_docs.len(), 1);
    assert_eq!(restored_docs[0].text(), input);
    assert_eq!(restored_docs[0].sents().unwrap().len(), 2);
}

#[test]
fn multithreaded_pipeline_execution_is_byte_identical() {
    let mut nlp = language_with_segmenter(
        "xx",
        Arc::new(DummyNormalizingSegmenter),
        BlankOptions::new().with_register_extensions(true),
    )
    .unwrap();
    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();
    let shared_nlp = Arc::new(nlp);

    let corpus = [
        "السَّلَامُ عَلَيْكُمْ! می\u{200C}روم.",
        "ㅋㅋㅋㅋ 안녕하세요 ㅎㅎㅎㅎㅎ!",
        "東京\u{3000}２０２６ＡＩテスト. Rust 🦀!",
    ];

    let baseline_bytes = {
        let mut bin = DocBin::new();
        for text in corpus {
            let doc = shared_nlp.call(text).unwrap();
            assert_eq!(doc.text(), text);
            bin.add(&doc).unwrap();
        }
        bin.to_bytes().unwrap()
    };

    let mut handles = Vec::new();
    for _ in 0..8 {
        let worker_nlp = Arc::clone(&shared_nlp);
        handles.push(thread::spawn(move || {
            let mut bin = DocBin::new();
            for text in corpus {
                let doc = worker_nlp.call(text).unwrap();
                assert_eq!(doc.text(), text);
                bin.add(&doc).unwrap();
            }
            bin.to_bytes().unwrap()
        }));
    }

    for handle in handles {
        let thread_bytes = handle.join().unwrap();
        assert_eq!(thread_bytes, baseline_bytes);
    }
}

#[test]
fn morpheme_extensions_roundtrip_and_enforce_e090_on_duplicate_registration() {
    let vocab = Arc::new(Vocab::new());
    register_morpheme_extensions(&vocab, false).unwrap();

    let collision_err = register_morpheme_extensions(&vocab, false).unwrap_err();
    assert_eq!(collision_err.code(), Some("E090"));
    assert!(!collision_err.to_string().contains("DD:"));

    // Overwrite succeeds when force == true.
    register_morpheme_extensions(&vocab, true).unwrap();

    let tokenizer =
        SegmenterDocTokenizer::new(Arc::clone(&vocab), Arc::new(DummyNormalizingSegmenter));
    let mut doc = tokenizer.tokenize("evlerden").unwrap();
    assert_eq!(doc.len(), 1);

    // Auto-populated single span morpheme record can be read and replaced with fine-grained morphemes.
    let initial = get_token_morphemes(doc.get(0).unwrap()).unwrap();
    assert_eq!(initial.len(), 1);
    assert_eq!(initial[0].surface, "evlerden");

    let mut abl_feats = BTreeMap::new();
    abl_feats.insert(String::from("Case"), String::from("Abl"));
    let fine_grained = vec![
        MorphemeRecord {
            surface: String::from("ev"),
            lemma: Some(String::from("ev")),
            upos: Some(String::from("NOUN")),
            feats: BTreeMap::new(),
            byte_span: 0..2,
            rule_tag: String::from("ROOT"),
        },
        MorphemeRecord {
            surface: String::from("ler"),
            lemma: Some(String::from("+PL")),
            upos: None,
            feats: BTreeMap::new(),
            byte_span: 2..5,
            rule_tag: String::from("AFFIX_PL"),
        },
        MorphemeRecord {
            surface: String::from("den"),
            lemma: Some(String::from("+ABL")),
            upos: None,
            feats: abl_feats,
            byte_span: 5..8,
            rule_tag: String::from("AFFIX_ABL"),
        },
    ];
    set_token_morphemes(&mut doc, 0, &fine_grained).unwrap();
    assert_eq!(
        get_token_morphemes(doc.get(0).unwrap()).unwrap(),
        fine_grained
    );
}

#[test]
fn tokenizer_serializability_branches_between_in_memory_and_external_modes() {
    let vocab = Arc::new(Vocab::new());
    let in_mem = SegmenterDocTokenizer::with_options(
        Arc::clone(&vocab),
        Arc::new(DummyNormalizingSegmenter),
        SegmentationGranularity::MorphemeSplit,
        SegmenterLimits::new().with_max_input_bytes(4096),
        true,
    );
    assert!(in_mem.is_serializable());
    let bytes = in_mem.to_bytes(&[]).unwrap();

    let mut restored =
        SegmenterDocTokenizer::new(Arc::clone(&vocab), Arc::new(DummyNormalizingSegmenter));
    restored.from_bytes(&bytes, &[]).unwrap();
    assert_eq!(
        restored.granularity(),
        SegmentationGranularity::MorphemeSplit
    );
    assert_eq!(restored.limits().max_input_bytes, 4096);

    let external_mode = SegmenterDocTokenizer::with_options(
        vocab,
        Arc::new(DummyNormalizingSegmenter),
        SegmentationGranularity::CliticSplit,
        SegmenterLimits::default(),
        false,
    );
    assert!(!external_mode.is_serializable());
    assert!(matches!(
        external_mode.to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));
}

#[test]
fn registries_deferred_o3_to_o4_and_disabled_or_unknown_e048_contracts_hold() {
    let mut hub = RegistryHub::new();
    register_segmenter_registries(&mut hub).unwrap();
    assert!(hub.contains("tokenizers", SEGMENTER_TOKENIZER_FACTORY));

    let mut lang_reg = LanguageRegistry::new();
    register_segmenter_languages(&mut lang_reg).unwrap();

    // Unknown ISO codes always fail with domain error E048 without DD: leakage.
    for unknown in ["zz", "klingon", "xx"] {
        let err1 = blank(unknown).unwrap_err();
        assert_eq!(err1.code(), Some("E048"));
        assert!(!err1.to_string().contains("DD:"));

        let err2 = match create_raw_segmenter(unknown) {
            Ok(_) => panic!("expected E048 for unknown language code {unknown}"),
            Err(e) => e,
        };
        assert_eq!(err2.code(), Some("E048"));
        assert!(!err2.to_string().contains("DD:"));
    }

    // Verify all 60 ISO codes across 59 language groups (including historical O-1..O-5 deferred_id
    // tracking fields) are active, with zero unimplemented entries remaining.
    assert_eq!(LANGUAGE_CATALOG.len(), 60);
    for iso in ["ko", "ja"] {
        let entry = lookup_catalog_entry(iso).unwrap();
        assert!(entry.is_implemented, "expected '{iso}' to be implemented");
        assert_eq!(entry.deferred_id, "O-4");
    }
    for iso in ["sd", "ks", "gom", "sat", "mni", "mai", "doi", "brx"] {
        let entry = lookup_catalog_entry(iso).unwrap();
        assert!(entry.is_implemented, "expected '{iso}' to be implemented");
        assert_eq!(entry.deferred_id, "O-5");
    }

    let implemented_count = LANGUAGE_CATALOG.iter().filter(|e| e.is_implemented).count();
    let unimplemented_count = LANGUAGE_CATALOG
        .iter()
        .filter(|e| !e.is_implemented)
        .count();
    assert_eq!(implemented_count, 60);
    assert_eq!(unimplemented_count, 0);

    // Across the full 60-entry catalog:
    // - Every entry has `is_implemented == true` and never produces `SpacyError::Unimplemented`.
    // - Disabled languages return Domain(E048).
    // - Enabled languages construct a working Language pipeline via blank()
    //   (or return explicit SpacyError::Config for Archetypes B/C/D when bundled-dicts is disabled).
    for entry in LANGUAGE_CATALOG {
        assert!(
            entry.is_implemented,
            "catalog entry '{}' must be implemented",
            entry.lang_code
        );

        if entry.is_feature_enabled {
            assert!(lang_reg.contains(entry.lang_code));
            if matches!(
                entry.archetype,
                EngineArchetype::ArchetypeB
                    | EngineArchetype::ArchetypeC
                    | EngineArchetype::ArchetypeD
            ) && !cfg!(feature = "bundled-dicts")
            {
                let blank_err = blank(entry.lang_code).unwrap_err();
                assert!(matches!(blank_err, SpacyError::Config(_)));
                assert!(!blank_err.to_string().contains("DD:"));
            } else {
                let nlp = blank(entry.lang_code).unwrap();
                assert_eq!(nlp.lang(), entry.lang_code);
                let doc = nlp.call("Hello, world!").unwrap();
                assert_eq!(doc.text(), "Hello, world!");
            }
        } else {
            assert!(!lang_reg.contains(entry.lang_code));
            let blank_err = blank(entry.lang_code).unwrap_err();
            let raw_err = match create_raw_segmenter(entry.lang_code) {
                Ok(_) => panic!(
                    "expected E048 while {} feature is disabled",
                    entry.lang_code
                ),
                Err(e) => e,
            };
            assert!(!blank_err.to_string().contains("DD:"));
            assert!(!raw_err.to_string().contains("DD:"));
            assert_eq!(blank_err.code(), Some("E048"));
            assert_eq!(raw_err.code(), Some("E048"));
        }
    }

    let factory_reg = spacy_rules::builtin_factory_registry().unwrap();

    // Verify all 18 three-letter aliases for the 20 scheduled Indic languages resolve consistently
    // across `resolve_segmenter_lang_alias`, `lookup_catalog_entry`, `get_segmenter_language_spec`,
    // `blank`, and `blank_with_options` (with explicit `LanguageRegistry` + `RegistryHub`).
    let indic_three_letter_aliases = [
        ("hin", "hi"),
        ("mar", "mr"),
        ("guj", "gu"),
        ("pan", "pa"),
        ("ori", "or"),
        ("ory", "or"),
        ("asm", "as"),
        ("nep", "ne"),
        ("npi", "ne"),
        ("san", "sa"),
        ("tam", "ta"),
        ("mal", "ml"),
        ("tel", "te"),
        ("kan", "kn"),
        ("snd", "sd"),
        ("kas", "ks"),
        ("kok", "gom"),
        ("dgo", "doi"),
    ];
    for (alias, canon) in indic_three_letter_aliases {
        assert_eq!(resolve_segmenter_lang_alias(alias), canon);
        let entry = lookup_catalog_entry(alias).unwrap();
        assert_eq!(entry.lang_code, canon);
        assert!(entry.is_implemented);

        if entry.is_feature_enabled {
            let reg_spec = get_segmenter_language_spec(&lang_reg, alias).unwrap();
            assert_eq!(reg_spec.lang_code(), canon);

            if entry.archetype != EngineArchetype::ArchetypeA && !cfg!(feature = "bundled-dicts") {
                let err = blank(alias).unwrap_err();
                assert!(matches!(err, SpacyError::Config(_)));
                assert!(!err.to_string().contains("DD:"));
            } else {
                let nlp = blank(alias).unwrap();
                assert_eq!(nlp.lang(), canon);

                let reg_nlp = blank_with_options(
                    alias,
                    BlankOptions {
                        lang_registry: Some(&lang_reg),
                        factory_registry: Some(&factory_reg),
                        registry_hub: Some(&hub),
                        ..BlankOptions::default()
                    },
                )
                .unwrap();
                assert_eq!(reg_nlp.lang(), canon);
            }
        } else {
            assert_eq!(
                get_segmenter_language_spec(&lang_reg, alias)
                    .err()
                    .unwrap()
                    .code(),
                Some("E048")
            );
            assert_eq!(blank(alias).unwrap_err().code(), Some("E048"));
        }
    }
}

#[test]
fn all_40_archetype_a_languages_eliminate_unimplemented_errors() {
    let archetype_a_entries: Vec<_> = LANGUAGE_CATALOG
        .iter()
        .filter(|e| e.archetype == EngineArchetype::ArchetypeA)
        .collect();
    assert_eq!(archetype_a_entries.len(), 40);

    let active_a: Vec<_> = archetype_a_entries
        .iter()
        .copied()
        .filter(|e| e.is_implemented)
        .collect();
    assert_eq!(active_a.len(), 40);

    for entry in active_a {
        // Implemented Archetype A entries reject RawSegmenter instantiation with InvalidInput, never O-1.
        let raw_inst_err = match entry.instantiate_enabled() {
            Ok(_) => panic!(
                "expected InvalidInput on RawSegmenter path for Archetype A '{}'",
                entry.lang_code
            ),
            Err(e) => e,
        };
        assert!(matches!(raw_inst_err, SpacyError::InvalidInput(_)));
        assert!(!raw_inst_err.to_string().contains("DD:"));

        if entry.is_feature_enabled {
            let spec = create_language_spec(entry.lang_code).unwrap();
            assert_eq!(spec.lang_code(), entry.lang_code);

            let nlp = blank(entry.lang_code).unwrap();
            assert_eq!(nlp.lang(), entry.lang_code);
        } else {
            let spec_err = match create_language_spec(entry.lang_code) {
                Ok(_) => panic!(
                    "expected E048 for disabled Archetype A '{}'",
                    entry.lang_code
                ),
                Err(e) => e,
            };
            assert_eq!(spec_err.code(), Some("E048"));

            let blank_err = blank(entry.lang_code).unwrap_err();
            assert_eq!(blank_err.code(), Some("E048"));
        }
    }

    // Confirm zero remaining deferred entries anywhere in LANGUAGE_CATALOG carry O-1.
    for entry in LANGUAGE_CATALOG {
        if !entry.is_implemented {
            assert_ne!(
                entry.deferred_id, "O-1",
                "deferred entry '{}' must not reference closed O-1",
                entry.lang_code
            );
            assert_eq!(entry.deferred_id, "O-5");
        }
    }
}

#[test]
fn all_3_archetype_c_languages_eliminate_o2_unimplemented_errors() {
    let archetype_c_entries: Vec<_> = LANGUAGE_CATALOG
        .iter()
        .filter(|e| e.archetype == EngineArchetype::ArchetypeC)
        .collect();
    assert_eq!(archetype_c_entries.len(), 3);

    for entry in archetype_c_entries {
        assert!(
            entry.is_implemented,
            "Archetype C language '{}' must be implemented",
            entry.lang_code
        );

        if entry.is_feature_enabled {
            if cfg!(feature = "bundled-dicts") {
                let seg = create_raw_segmenter(entry.lang_code).unwrap();
                assert_eq!(seg.lang_code(), entry.lang_code);

                let nlp = blank(entry.lang_code).unwrap();
                assert_eq!(nlp.lang(), entry.lang_code);
            } else {
                let raw_err = match create_raw_segmenter(entry.lang_code) {
                    Ok(_) => panic!(
                        "expected SpacyError::Config without bundled-dicts for '{}'",
                        entry.lang_code
                    ),
                    Err(e) => e,
                };
                assert!(matches!(raw_err, SpacyError::Config(_)));
                assert!(!raw_err.to_string().contains("DD:"));

                let blank_err = blank(entry.lang_code).unwrap_err();
                assert!(matches!(blank_err, SpacyError::Config(_)));
                assert!(!blank_err.to_string().contains("DD:"));
            }
        } else {
            let raw_err = match create_raw_segmenter(entry.lang_code) {
                Ok(_) => panic!(
                    "expected E048 for disabled Archetype C '{}'",
                    entry.lang_code
                ),
                Err(e) => e,
            };
            assert_eq!(raw_err.code(), Some("E048"));

            let blank_err = blank(entry.lang_code).unwrap_err();
            assert_eq!(blank_err.code(), Some("E048"));
        }
    }

    // Confirm zero remaining deferred entries anywhere in LANGUAGE_CATALOG carry closed O-1..O-4.
    for entry in LANGUAGE_CATALOG {
        if !entry.is_implemented {
            assert_eq!(
                entry.deferred_id, "O-5",
                "unexpected deferred_id '{}' on '{}'",
                entry.deferred_id, entry.lang_code
            );
        }
    }
}

#[test]
fn active_archetype_a_languages_roundtrip_sentencizer_docbin_like_num_and_is_currency() {
    for entry in LANGUAGE_CATALOG {
        if entry.is_feature_enabled
            && entry.is_implemented
            && (entry.archetype == EngineArchetype::ArchetypeA || cfg!(feature = "bundled-dicts"))
        {
            let mut nlp = blank(entry.lang_code).unwrap();
            nlp.add_pipe("sentencizer", AddPipeOptions::default())
                .unwrap();

            let sample = "First test sentence! Second sentence 100.";
            let doc = nlp.call(sample).unwrap();
            assert_eq!(doc.text(), sample);
            assert_eq!(doc.sents().unwrap().len(), 2);

            let mut bin = DocBin::new();
            bin.add(&doc).unwrap();
            let restored = DocBin::from_bytes(&bin.to_bytes().unwrap())
                .unwrap()
                .get_docs(Arc::clone(nlp.vocab()))
                .unwrap();
            assert_eq!(restored.len(), 1);
            assert_eq!(restored[0].text(), sample);
            assert_eq!(restored[0].sents().unwrap().len(), 2);
        }
    }

    let like_num_cases: &[(&str, &[&str], &[&str])] = &[
        (
            "es",
            &["10", "1/2", "dos", "veintiséis", "billón", "ONCE"],
            &["perro", ","],
        ),
        (
            "fr",
            &["10", "1/2", "onze", "ONZIÈME", "quatre-vingt"],
            &["chien", ","],
        ),
        (
            "pt",
            &["10", "1/2", "onze", "QUADRAGÉSIMO", "1º", "2ª"],
            &["livro", ","],
        ),
        (
            "ca",
            &["10", "1/2", "un", "dos", "bilió", "dotze"],
            &["gos", ","],
        ),
        (
            "ro",
            &["10", "1/2", "doi", "doisprezece", "milion"],
            &["carte", ","],
        ),
        (
            "nl",
            &["10", "1/2", "elf", "ELFDE", "twintigste"],
            &["fiets", ","],
        ),
        (
            "da",
            &["10", "1/2", "elleve", "FØRSTE", "treoghalvfemsindstyvende"],
            &["hund", ","],
        ),
        (
            "sv",
            &["10", "1/2", "elva", "ELVA", "miljard"],
            &["hund", ","],
        ),
        (
            "pl",
            &["10", "1/2", "jeden", "jedenaście", "tysiąc", "DWADZIEŚCIA"],
            &["pies", ","],
        ),
        (
            "cs",
            &["10", "1/2", "jedna", "jedenáct", "tisíc", "DVA"],
            &["pes", ","],
        ),
        (
            "sk",
            &["10", "1/2", "jeden", "jedenásť", "tisíc", "DVA"],
            &["pes", ","],
        ),
        (
            "sl",
            &["10", "1/2", "štirinajst", "četrti", "milijon", "DESET"],
            &["miza", ","],
        ),
        (
            "ru",
            &["10", "1/2", "один", "одиннадцать", "первый", "ДЕСЯТЬ"],
            &["дом", ","],
        ),
        (
            "uk",
            &["10", "1/2", "один", "одинадцять", "тисяча", "мільйон"],
            &["ОДИН", "будинок"],
        ),
        (
            "bg",
            &["10", "1/2", "един", "единадесет", "хиляда", "МИЛИОН"],
            &["къща", ","],
        ),
        (
            "mk",
            &["10", "1/2", "еден", "единаесет", "илјада", "првиот"],
            &["куќа", ","],
        ),
        (
            "lt",
            &["10", "1/2", "vienas", "vienuolika", "tūkstantis", "ANTRAS"],
            &["namas", ","],
        ),
        (
            "el",
            &["10", "1/2", "ένα", "έντεκα", "χιλιάδες", "ΕΊΚΟΣΙ"],
            &["σπίτι", ","],
        ),
        (
            "la",
            &["10", "MMXXVI", "IIII", "ix", "quattuor", "TERTIUS"],
            &["canis", ","],
        ),
    ];

    for &(iso, positives, negatives) in like_num_cases {
        let entry = lookup_catalog_entry(iso).unwrap();
        if entry.is_feature_enabled {
            let nlp = blank(iso).unwrap();
            for &pos in positives {
                let word = pos.trim();
                let doc = nlp.call(word).unwrap();
                assert_eq!(doc.len(), 1, "expected single token for {iso}:{word:?}");
                assert!(
                    doc.get(0).unwrap().like_num(),
                    "expected like_num == true for {iso}:{word:?}"
                );
            }
            for &neg in negatives {
                let doc = nlp.call(neg).unwrap();
                assert_eq!(doc.len(), 1);
                assert!(
                    !doc.get(0).unwrap().like_num(),
                    "expected like_num == false for {iso}:{neg:?}"
                );
            }
        }
    }

    // Verify Slovenian IS_CURRENCY lexical attribute binding when lang-sl is enabled.
    let sl_entry = lookup_catalog_entry("sl").unwrap();
    if sl_entry.is_feature_enabled {
        let sl_nlp = blank("sl").unwrap();
        for currency_tok in ["evrov", "dolar", "€"] {
            let doc = sl_nlp.call(currency_tok).unwrap();
            assert_eq!(doc.len(), 1);
            assert!(
                doc.get(0).unwrap().is_currency(),
                "expected is_currency == true for sl:{currency_tok:?}"
            );
        }
        for non_currency in ["EVROV", "miza"] {
            let doc = sl_nlp.call(non_currency).unwrap();
            assert_eq!(doc.len(), 1);
            assert!(
                !doc.get(0).unwrap().is_currency(),
                "expected is_currency == false for sl:{non_currency:?}"
            );
        }
    }
}

#[cfg(feature = "lang-ru")]
#[test]
fn russian_pipeline_projects_morph_paradigm_analyzer_candidates_deterministically() {
    use morpheme_segmentation::{
        MorphParadigmAnalyzer, MorphParadigmCandidate, annotate_doc_with_paradigm_analyzer,
        blank_with_options,
    };
    use spacy_core::Pos;

    struct DummyRuParadigm;

    impl MorphParadigmAnalyzer for DummyRuParadigm {
        fn lang_code(&self) -> &'static str {
            "ru"
        }

        fn analyze_token(
            &self,
            surface: &str,
            _left_context: Option<&str>,
            right_context: Option<&str>,
        ) -> spacy_infra::error::Result<Vec<MorphParadigmCandidate>> {
            match surface {
                "стали" => {
                    let verb_score = if right_context == Some("работать") {
                        920
                    } else {
                        500
                    };
                    Ok(vec![
                        MorphParadigmCandidate::new("сталь", Some(Pos::Noun), 650, "ru:noun_gen")
                            .with_feat("Case", "Gen"),
                        MorphParadigmCandidate::new(
                            "стать",
                            Some(Pos::Verb),
                            verb_score,
                            "ru:verb_past",
                        )
                        .with_feat("Tense", "Past"),
                    ])
                }
                _ => Ok(Vec::new()),
            }
        }
    }

    let nlp = blank_with_options(
        "ru",
        BlankOptions::new().with_paradigm_analyzer(Arc::new(DummyRuParadigm)),
    )
    .unwrap();
    let input = "Люди стали работать и. о. директора.";
    let doc1 = nlp.call(input).unwrap();
    assert_eq!(doc1.text(), input);

    let mut doc2 = blank("ru").unwrap().call(input).unwrap();
    annotate_doc_with_paradigm_analyzer(&mut doc2, &DummyRuParadigm).unwrap();

    let m1 = get_token_morphemes(doc1.get(1).unwrap()).unwrap();
    let m2 = get_token_morphemes(doc2.get(1).unwrap()).unwrap();
    assert_eq!(m1, m2);
    assert_eq!(m1.len(), 2);
    assert_eq!(m1[0].lemma.as_deref(), Some("стать"));
    assert_eq!(m1[0].upos.as_deref(), Some("VERB"));
    assert_eq!(m1[1].lemma.as_deref(), Some("сталь"));
    assert_eq!(m1[1].upos.as_deref(), Some("NOUN"));
    assert_eq!(&doc1.text()[m1[0].byte_span.clone()], "стали");
}

#[cfg(feature = "lang-uk")]
#[test]
fn ukrainian_pipeline_projects_morph_paradigm_analyzer_candidates_deterministically() {
    use morpheme_segmentation::{
        MorphParadigmAnalyzer, MorphParadigmCandidate, annotate_doc_with_paradigm_analyzer,
        blank_with_options,
    };
    use spacy_core::Pos;

    struct DummyUkParadigm;

    impl MorphParadigmAnalyzer for DummyUkParadigm {
        fn lang_code(&self) -> &'static str {
            "uk"
        }

        fn analyze_token(
            &self,
            surface: &str,
            _left_context: Option<&str>,
            right_context: Option<&str>,
        ) -> spacy_infra::error::Result<Vec<MorphParadigmCandidate>> {
            match surface {
                "стали" => {
                    let verb_score = if right_context == Some("працювати") {
                        930
                    } else {
                        500
                    };
                    Ok(vec![
                        MorphParadigmCandidate::new("сталь", Some(Pos::Noun), 610, "uk:noun_gen")
                            .with_feat("Case", "Gen"),
                        MorphParadigmCandidate::new(
                            "стати",
                            Some(Pos::Verb),
                            verb_score,
                            "uk:verb_past",
                        )
                        .with_feat("Tense", "Past"),
                    ])
                }
                _ => Ok(Vec::new()),
            }
        }
    }

    let nlp = blank_with_options(
        "uk",
        BlankOptions::new().with_paradigm_analyzer(Arc::new(DummyUkParadigm)),
    )
    .unwrap();
    let input = "Люди стали працювати в університеті ім. Шевченка.";
    let doc1 = nlp.call(input).unwrap();
    assert_eq!(doc1.text(), input);

    let mut doc2 = blank("uk").unwrap().call(input).unwrap();
    annotate_doc_with_paradigm_analyzer(&mut doc2, &DummyUkParadigm).unwrap();

    let m1 = get_token_morphemes(doc1.get(1).unwrap()).unwrap();
    let m2 = get_token_morphemes(doc2.get(1).unwrap()).unwrap();
    assert_eq!(m1, m2);
    assert_eq!(m1.len(), 2);
    assert_eq!(m1[0].lemma.as_deref(), Some("стати"));
    assert_eq!(m1[0].upos.as_deref(), Some("VERB"));
    assert_eq!(m1[1].lemma.as_deref(), Some("сталь"));
    assert_eq!(m1[1].upos.as_deref(), Some("NOUN"));
    assert_eq!(&doc1.text()[m1[0].byte_span.clone()], "стали");
}

#[cfg(feature = "lang-th")]
#[test]
fn thai_pipeline_covers_sentencizer_matcher_docbin_threads_external_dict_and_nodict_contract() {
    use morpheme_segmentation::{ThaiNewmmOptions, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let nodict_err = blank("th").unwrap_err();
        assert!(matches!(nodict_err, SpacyError::Config(_)));
        assert!(!nodict_err.to_string().contains("DD:"));
    }

    let in_mem_words = [
        "สวัสดี",
        "ครับ",
        "ประเทศไทย",
        "สวยงาม",
        "มาก",
        "ยี่สิบเอ็ด",
        "เกี่ยวกับ",
    ];
    let mut nlp = blank_with_options(
        "tha", // Also exercises ISO-639-2/3 alias resolution on custom Thai options!
        BlankOptions::new()
            .with_register_extensions(true)
            .with_thai_options(ThaiNewmmOptions::new().with_replace_words(in_mem_words)),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "th");
    assert!(nlp.tokenizer().is_serializable());
    assert!(nlp.tokenizer().to_bytes(&[]).is_ok());

    // Stop words (1,006 entries) and LIKE_NUM (36 Thai numerals + Thai digits) on Vocab:
    assert!(nlp.vocab().is_stop_word("เกี่ยวกับ").unwrap());
    assert!(nlp.vocab().is_stop_word("555").unwrap());
    assert!(!nlp.vocab().is_stop_word("ประเทศไทย").unwrap());
    assert!(nlp.vocab().get_str("ยี่สิบเอ็ด").unwrap().like_num());
    assert!(nlp.vocab().get_str("๐๐๓").unwrap().like_num());
    assert!(!nlp.vocab().get_str("สวัสดี").unwrap().like_num());

    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();
    let sample = "สวัสดีครับ! ประเทศไทยสวยงามมาก.";
    let doc = nlp.call(sample).unwrap();
    assert_eq!(doc.text(), sample);
    assert_eq!(doc.sents().unwrap().len(), 2);

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add(
            "THAI_GREETING",
            vec![vec![
                TokenPattern::new().with_orth("สวัสดี"),
                TokenPattern::new().with_orth("ครับ"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&doc).unwrap().len(), 1);

    // Multi-threaded DocBin determinism:
    let shared_nlp = Arc::new(nlp);
    let expected_bin = {
        let mut bin = DocBin::new();
        bin.add(&shared_nlp.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let cloned = Arc::clone(&shared_nlp);
        handles.push(thread::spawn(move || {
            let d = cloned.call(sample).unwrap();
            assert_eq!(d.text(), sample);
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), expected_bin);
    }

    // External dictionary file via BoundedResourceLoader preserves '#' entries and sets is_serializable() == false.
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = std::env::temp_dir().join(format!(
        "spacy_seg_th_ext_{}_{}.txt",
        std::process::id(),
        stamp
    ));
    fs::write(&tmp_path, "#แท็กไทย\nสวัสดี\nครับ\n").unwrap();

    let ext_nlp = blank_with_options(
        "th",
        BlankOptions::new()
            .with_thai_options(ThaiNewmmOptions::new().with_replace_dict_path(&tmp_path)),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_path);

    assert!(!ext_nlp.tokenizer().is_serializable());
    assert!(matches!(
        ext_nlp.tokenizer().to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));
    let ext_doc = ext_nlp.call("#แท็กไทย สวัสดีครับ").unwrap();
    assert_eq!(ext_doc.text(), "#แท็กไทย สวัสดีครับ");
    assert_eq!(ext_doc.get(0).unwrap().text(), "#แท็กไทย");
}

#[cfg(feature = "lang-zh")]
#[test]
fn chinese_pipeline_covers_dag_bimm_suggest_freq_hash_userdict_threads_and_nodict_contract() {
    use morpheme_segmentation::{ChineseJiebaOptions, ChineseSegmentMode, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let nodict_err = blank("zh").unwrap_err();
        assert!(matches!(nodict_err, SpacyError::Config(_)));
        assert!(!nodict_err.to_string().contains("DD:"));
    }

    let base_entries = [
        ("的", 50_000),
        ("B超", 400),
        ("检查", 1200),
        ("今天", 2000),
        ("天气", 1800),
        ("研究", 1500),
        ("研究生", 1000),
        ("生命", 1600),
        ("中", 1400),
        ("将", 1300),
        ("中将", 900),
    ];

    let mut nlp = blank_with_options(
        "zho",
        BlankOptions::new().with_chinese_options(
            ChineseJiebaOptions::new()
                .with_replace_entries(base_entries)
                .with_tuned_word("天气好")
                .with_tuned_split(["中", "将"]),
        ),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "zh");
    assert!(nlp.tokenizer().is_serializable());
    assert!(nlp.tokenizer().to_bytes(&[]).is_ok());

    // Stop words (1,892 entries) and LIKE_NUM (fullwidth separators + compound numerals) on Vocab:
    assert!(nlp.vocab().is_stop_word("因为").unwrap());
    assert!(nlp.vocab().is_stop_word("但是").unwrap());
    assert!(!nlp.vocab().is_stop_word("B超").unwrap());
    assert!(nlp.vocab().get_str("三百五十一").unwrap().like_num());
    assert!(nlp.vocab().get_str("１，２３４。５６").unwrap().like_num());
    assert!(!nlp.vocab().get_str("检查").unwrap().like_num());

    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();
    let sample = "今天天气好! 今天中将做B超检查.";
    let doc = nlp.call(sample).unwrap();
    assert_eq!(doc.text(), sample);
    assert_eq!(doc.sents().unwrap().len(), 2);
    let toks: Vec<&str> = doc.iter().map(|t| t.text()).collect();
    assert_eq!(
        toks,
        vec![
            "今天",
            "天气好",
            "!",
            "今天",
            "中",
            "将",
            "做",
            "B超",
            "检查",
            "."
        ]
    );

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add(
            "B_ULTRASOUND",
            vec![vec![
                TokenPattern::new().with_orth("B超"),
                TokenPattern::new().with_orth("检查"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&doc).unwrap().len(), 1);

    // BiMm mode via BlankOptions:
    let bimm_nlp = blank_with_options(
        "zh",
        BlankOptions::new().with_chinese_options(
            ChineseJiebaOptions::new()
                .with_replace_entries(base_entries)
                .with_mode(ChineseSegmentMode::BiMm),
        ),
    )
    .unwrap();
    let bimm_doc = bimm_nlp.call("研究生命").unwrap();
    let bimm_toks: Vec<&str> = bimm_doc.iter().map(|t| t.text()).collect();
    assert_eq!(bimm_toks, vec!["研究", "生命"]);

    // Multi-threaded DocBin determinism:
    let shared_nlp = Arc::new(nlp);
    let expected_bin = {
        let mut bin = DocBin::new();
        bin.add(&shared_nlp.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let cloned = Arc::clone(&shared_nlp);
        handles.push(thread::spawn(move || {
            let d = cloned.call(sample).unwrap();
            assert_eq!(d.text(), sample);
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), expected_bin);
    }

    // External user dictionary preserving '#' words and 1-3 column formats (`is_serializable() == false`):
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_user = std::env::temp_dir().join(format!(
        "spacy_seg_zh_user_{}_{}.txt",
        std::process::id(),
        stamp
    ));
    fs::write(&tmp_user, "#热搜词 800 n\nC#开发 nz\n新专有名词\n").unwrap();

    let ext_zh = blank_with_options(
        "zh",
        BlankOptions::new().with_chinese_options(
            ChineseJiebaOptions::new()
                .with_replace_entries(base_entries)
                .with_user_dict_path(&tmp_user),
        ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_user);

    assert!(!ext_zh.tokenizer().is_serializable());
    assert!(matches!(
        ext_zh.tokenizer().to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));
    let ext_doc = ext_zh.call("#热搜词 C#开发 新专有名词").unwrap();
    assert_eq!(ext_doc.text(), "#热搜词 C#开发 新专有名词");
    let ext_toks: Vec<&str> = ext_doc.iter().map(|t| t.text()).collect();
    assert_eq!(ext_toks, vec!["#热搜词", "C#开发", "新专有名词"]);
}

#[cfg(feature = "lang-vi")]
#[test]
fn vietnamese_pipeline_covers_compounds_morphemes_stopwords_like_num_rdr_and_nodict_contract() {
    use morpheme_segmentation::{VietnameseOptions, VietnameseSegmentMode, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let nodict_err = blank("vi").unwrap_err();
        assert!(matches!(nodict_err, SpacyError::Config(_)));
        assert!(!nodict_err.to_string().contains("DD:"));
    }

    let custom_words = [
        "chúng_tôi",
        "đại_học",
        "quốc gia",
        "văn hoá",
        "văn bản",
        "ngôn ngữ",
        "khoa học",
    ];

    let mut nlp = blank_with_options(
        "viw", // Exercises spacy/util.py LANG_ALIASES ("viw" -> "vi") on direct VietnameseOptions attachment.
        BlankOptions::new()
            .with_register_extensions(true)
            .with_vietnamese_options(VietnameseOptions::new().with_replace_words(custom_words)),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "vi");
    assert!(nlp.tokenizer().is_serializable());
    assert!(nlp.tokenizer().to_bytes(&[]).is_ok());

    // Bidirectional stop words (3,513 entries: both underscore and space forms) + LIKE_NUM:
    assert!(nlp.vocab().is_stop_word("chúng_tôi").unwrap());
    assert!(nlp.vocab().is_stop_word("Chúng tôi").unwrap());
    assert!(nlp.vocab().is_stop_word("không").unwrap());
    assert!(!nlp.vocab().is_stop_word("đại học").unwrap());
    assert!(nlp.vocab().get_str("mười").unwrap().like_num());
    assert!(nlp.vocab().get_str("TRIỆU").unwrap().like_num());
    assert!(nlp.vocab().get_str("1.234,56").unwrap().like_num());
    assert!(nlp.vocab().get_str("+75").unwrap().like_num());
    assert!(nlp.vocab().get_str("3/4").unwrap().like_num());
    assert!(!nlp.vocab().get_str("trường").unwrap().like_num());

    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    // Multi-line input exercising:
    // 1) space-preserved compound surface ("Chúng tôi", "Đại học", "Quốc gia", "Văn hóa")
    // 2) underscore norm_ ("Chúng_tôi", "Đại_học", "Quốc_gia", "Văn_hóa")
    // 3) is_stop() == true on compound token "Chúng tôi"
    // 4) double-space non-merging ("văn  bản" -> "văn", "  ", "bản")
    // 5) multi-line global byte_span projection on Token._.morphemes (line 2 after '\n')!
    let sample = "Chúng tôi yêu Văn hóa!\nĐại học Quốc gia đọc văn  bản.";
    let doc = nlp.call(sample).unwrap();
    assert_eq!(doc.text(), sample);
    assert_eq!(doc.sents().unwrap().len(), 2);

    let toks: Vec<&str> = doc.iter().map(|t| t.text()).collect();
    assert_eq!(
        toks,
        vec![
            "Chúng tôi",
            "yêu",
            "Văn hóa",
            "!",
            "\n",
            "Đại học",
            "Quốc gia",
            "đọc",
            "văn",
            "  ",
            "bản",
            ".",
        ]
    );

    let t0 = doc.get(0).unwrap();
    assert_eq!(t0.text(), "Chúng tôi");
    assert_eq!(t0.norm_().unwrap().as_ref(), "Chúng_tôi");
    assert!(t0.is_stop());

    let t2 = doc.get(2).unwrap();
    assert_eq!(t2.text(), "Văn hóa");
    assert_eq!(t2.norm_().unwrap().as_ref(), "Văn_hóa");

    // Token 5 ("Đại học") sits on line 2 after "Chúng tôi yêu Văn hóa!\n" (base_offset > 0):
    let t5 = doc.get(5).unwrap();
    assert_eq!(t5.text(), "Đại học");
    assert_eq!(t5.norm_().unwrap().as_ref(), "Đại_học");
    assert!(!t5.is_stop());
    let m5 = get_token_morphemes(t5).unwrap();
    assert_eq!(m5.len(), 2);
    assert_eq!(m5[0].surface, "Đại");
    assert_eq!(&doc.text()[m5[0].byte_span.clone()], "Đại");
    assert_eq!(m5[1].surface, "học");
    assert_eq!(&doc.text()[m5[1].byte_span.clone()], "học");

    // Matcher matches underscore norm_ ("Đại_học") followed by surface orth ("Quốc gia"):
    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add(
            "NATIONAL_UNIV",
            vec![vec![
                TokenPattern::new().with_norm("Đại_học"),
                TokenPattern::new().with_orth("Quốc gia"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&doc).unwrap().len(), 1);

    // Multi-threaded DocBin determinism:
    let shared_nlp = Arc::new(nlp);
    let expected_bin = {
        let mut bin = DocBin::new();
        bin.add(&shared_nlp.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let cloned = Arc::clone(&shared_nlp);
        handles.push(thread::spawn(move || {
            let d = cloned.call(sample).unwrap();
            assert_eq!(d.text(), sample);
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), expected_bin);
    }

    // Synthetic clean-room .RDR ruleset:
    // 1) In-memory Rdr mode (`is_serializable() == true`)
    let synthetic_rdr = concat!(
        "True : object.conclusion = \"NN\"\n",
        "\tobject.tag == \"I\" : object.conclusion = \"I\"\n",
        "\t\tobject.prevWord1 == \"học\" and object.word == \"sinh\" and object.nextWord1 == \"giỏi\" : object.conclusion = \"B\"\n",
        "\tobject.tag == \"B\" : object.conclusion = \"B\"\n",
        "\t\tobject.prevWord1 == \"sinh\" and object.prevTag1 == \"I\" and object.word == \"giỏi\" : object.conclusion = \"I\"\n",
    );
    let in_mem_rdr_nlp = blank_with_options(
        "vi",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_vietnamese_options(
                VietnameseOptions::new()
                    .with_replace_words(["học sinh"])
                    .with_mode(VietnameseSegmentMode::Rdr)
                    .with_rdr_rules_str(synthetic_rdr),
            ),
    )
    .unwrap();
    assert!(in_mem_rdr_nlp.tokenizer().is_serializable());
    assert!(in_mem_rdr_nlp.tokenizer().to_bytes(&[]).is_ok());

    let rdr_sample = "Ông Nguyễn Văn An khen học sinh giỏi.";
    let rdr_doc = in_mem_rdr_nlp.call(rdr_sample).unwrap();
    assert_eq!(rdr_doc.text(), rdr_sample);
    let rdr_toks: Vec<&str> = rdr_doc.iter().map(|t| t.text()).collect();
    assert_eq!(
        rdr_toks,
        vec!["Ông", "Nguyễn Văn An", "khen", "học", "sinh giỏi", "."]
    );
    assert_eq!(
        rdr_doc.get(4).unwrap().norm_().unwrap().as_ref(),
        "sinh_giỏi"
    );
    let rdr_m4 = get_token_morphemes(rdr_doc.get(4).unwrap()).unwrap();
    assert_eq!(rdr_m4.len(), 2);
    assert_eq!(&rdr_doc.text()[rdr_m4[0].byte_span.clone()], "sinh");
    assert_eq!(&rdr_doc.text()[rdr_m4[1].byte_span.clone()], "giỏi");

    // 2) External temporary .RDR and '#' dictionary files (`is_serializable() == false`):
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp_dict = std::env::temp_dir().join(format!("spacy_seg_vi_dict_{pid}_{stamp}.txt"));
    let tmp_rdr = std::env::temp_dir().join(format!("spacy_seg_vi_rules_{pid}_{stamp}.RDR"));
    fs::write(&tmp_dict, "#thẻ_mới\nhọc sinh\n").unwrap();
    fs::write(&tmp_rdr, synthetic_rdr).unwrap();

    let ext_rdr_nlp = blank_with_options(
        "vi",
        BlankOptions::new().with_vietnamese_options(
            VietnameseOptions::new()
                .with_replace_dict_path(&tmp_dict)
                .with_mode(VietnameseSegmentMode::Rdr)
                .with_rdr_rules_path(&tmp_rdr),
        ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_dict);
    let _ = fs::remove_file(&tmp_rdr);

    assert!(!ext_rdr_nlp.tokenizer().is_serializable());
    assert!(matches!(
        ext_rdr_nlp.tokenizer().to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));
    let ext_doc = ext_rdr_nlp.call("#thẻ mới của học sinh giỏi").unwrap();
    assert_eq!(ext_doc.text(), "#thẻ mới của học sinh giỏi");
    let ext_toks: Vec<&str> = ext_doc.iter().map(|t| t.text()).collect();
    assert_eq!(ext_toks, vec!["#", "thẻ", "mới", "của", "học", "sinh giỏi"]);

    // Confirm a file whose ONLY line begins with '#' is preserved rather than discarded as a comment:
    let tmp_dict2 = std::env::temp_dir().join(format!("spacy_seg_vi_dict2_{pid}_{stamp}.txt"));
    fs::write(&tmp_dict2, "#thẻ_đơn\n").unwrap();
    let ext_hash_only_nlp = blank_with_options(
        "vi",
        BlankOptions::new()
            .with_vietnamese_options(VietnameseOptions::new().with_replace_dict_path(&tmp_dict2)),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_dict2);
    assert!(!ext_hash_only_nlp.tokenizer().is_serializable());
    let ext_bimm_doc = ext_hash_only_nlp.call("Xin chào").unwrap();
    assert_eq!(ext_bimm_doc.text(), "Xin chào");
}

#[test]
fn all_10_archetype_b_languages_eliminate_o3_unimplemented_errors() {
    let baseline_o3_b = ["ar", "fa", "fi", "he", "hu", "id", "ms", "tl", "tr", "ur"];
    let indic_active_b = ["kn", "ml", "sa", "ta", "te"];

    let all_b: Vec<_> = LANGUAGE_CATALOG
        .iter()
        .filter(|e| e.archetype == EngineArchetype::ArchetypeB)
        .collect();
    assert_eq!(all_b.len(), 15);

    for (iso, expected_deferred_id) in baseline_o3_b
        .into_iter()
        .map(|c| (c, "O-3"))
        .chain(indic_active_b.into_iter().map(|c| (c, "O-5")))
    {
        let entry = lookup_catalog_entry(iso).unwrap();
        assert!(
            entry.is_implemented,
            "expected Archetype B '{iso}' to be active"
        );
        assert_eq!(entry.deferred_id, expected_deferred_id);
        if entry.is_feature_enabled {
            if cfg!(feature = "bundled-dicts") {
                let seg = create_raw_segmenter(iso).unwrap();
                assert_eq!(seg.lang_code(), iso);
                let nlp = blank(iso).unwrap();
                assert_eq!(nlp.lang(), iso);
            } else {
                let raw_err = match create_raw_segmenter(iso) {
                    Ok(_) => panic!("expected SpacyError::Config without bundled-dicts for {iso}"),
                    Err(e) => e,
                };
                assert!(matches!(raw_err, SpacyError::Config(_)));
                assert!(!raw_err.to_string().contains("DD:"));

                let blank_err = blank(iso).unwrap_err();
                assert!(matches!(blank_err, SpacyError::Config(_)));
                assert!(!blank_err.to_string().contains("DD:"));
            }
        } else {
            let raw_err = match create_raw_segmenter(iso) {
                Ok(_) => panic!("expected E048 when '{iso}' feature is disabled"),
                Err(e) => e,
            };
            assert_eq!(raw_err.code(), Some("E048"));
            let blank_err = blank(iso).unwrap_err();
            assert_eq!(blank_err.code(), Some("E048"));
        }
    }

    // Zero unimplemented entries anywhere in the 60-entry catalog belong to Archetype B or reference closed `O-1`..`O-4`.
    let unimplemented_b: Vec<&str> = all_b
        .iter()
        .filter(|e| !e.is_implemented)
        .map(|e| e.lang_code)
        .collect();
    assert!(unimplemented_b.is_empty());

    let non_o5_unimplemented: Vec<&str> = LANGUAGE_CATALOG
        .iter()
        .filter(|e| !e.is_implemented && e.deferred_id != "O-5")
        .map(|e| e.lang_code)
        .collect();
    assert!(
        non_o5_unimplemented.is_empty(),
        "expected zero unimplemented catalog entries referencing closed O-1..O-4, found {non_o5_unimplemented:?}"
    );
}

#[cfg(feature = "lang-id")]
#[test]
fn malay_indonesian_pipelines_cover_id_ms_separation_morphemes_currency_threads_and_external_dict()
{
    use morpheme_segmentation::{MalayIndonesianOptions, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("id").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    let roots = [
        "baca", "buku", "pukul", "ambil", "laku", "langgan", "sekolah", "rumah",
    ];
    let mut id_nlp = blank_with_options(
        "ind",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_malay_indonesian_options(MalayIndonesianOptions::new().with_replace_roots(roots)),
    )
    .unwrap();
    assert_eq!(id_nlp.lang(), "id");
    assert!(id_nlp.tokenizer().is_serializable());
    assert!(id_nlp.vocab().is_stop_word("adalah").unwrap());
    assert!(id_nlp.vocab().get_str("sepuluh").unwrap().like_num());
    assert!(id_nlp.vocab().get_str("Rp").unwrap().is_currency());
    assert!(id_nlp.vocab().get_str("$").unwrap().is_currency());
    assert!(!id_nlp.vocab().get_str("buku").unwrap().is_currency());

    id_nlp
        .add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let sample = "Pada 20 Jul. kupukul bola!\nApakah bukumukah dibacanya?";
    let id_doc = id_nlp.call(sample).unwrap();
    assert_eq!(id_doc.text(), sample);
    assert_eq!(id_doc.sents().unwrap().len(), 2);
    // "Jul." normalizes to "Juli" in Indonesian (`id`):
    assert_eq!(id_doc.get(2).unwrap().text(), "Jul.");
    assert_eq!(id_doc.get(2).unwrap().norm_().unwrap().as_ref(), "Juli");

    // Verify WordWithMorph populates multi-record Token._.morphemes with exact global byte_span on line 2!
    let wwm_nlp = blank_with_options(
        "id",
        BlankOptions::new()
            .with_granularity(SegmentationGranularity::WordWithMorph)
            .with_register_extensions(true)
            .with_malay_indonesian_options(MalayIndonesianOptions::new().with_replace_roots(roots)),
    )
    .unwrap();
    let wwm_doc = wwm_nlp.call(sample).unwrap();
    assert_eq!(wwm_doc.text(), sample);
    for tok in wwm_doc.iter() {
        if !tok.is_space() {
            let recs = get_token_morphemes(tok).unwrap();
            assert!(!recs.is_empty());
            for r in &recs {
                assert_eq!(&wwm_doc.text()[r.byte_span.clone()], r.surface);
            }
        }
    }

    let mut matcher = Matcher::new(Arc::clone(id_nlp.vocab()));
    matcher
        .add(
            "BOOK_YOURS_Q",
            vec![vec![
                TokenPattern::new().with_lemma("buku"),
                TokenPattern::new().with_lemma("mu"),
                TokenPattern::new().with_lemma("kah"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&id_doc).unwrap().len(), 1);

    // Multi-threaded DocBin determinism:
    let shared = Arc::new(id_nlp);
    let baseline = {
        let mut bin = DocBin::new();
        bin.add(&shared.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let d = c.call(sample).unwrap();
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), baseline);
    }

    // Malay ("ms" / "msa") binding via shared BlankOptions::malay_indonesian_options:
    #[cfg(feature = "lang-ms")]
    {
        let ms_nlp = blank_with_options(
            "msa",
            BlankOptions::new().with_malay_indonesian_options(
                MalayIndonesianOptions::new().with_replace_roots(roots),
            ),
        )
        .unwrap();
        assert_eq!(ms_nlp.lang(), "ms");
        assert!(ms_nlp.vocab().get_str("RM").unwrap().is_currency());
        let ms_doc = ms_nlp.call("Mesyuarat pada 20 Jul. dan 25 Dis.").unwrap();
        // "Jul." normalizes to "Julai" (not "Juli") in Malay (`ms`):
        assert_eq!(ms_doc.get(3).unwrap().norm_().unwrap().as_ref(), "Julai");
        assert_eq!(ms_doc.get(6).unwrap().norm_().unwrap().as_ref(), "Disember");
    }

    // External dictionary file marks tokenizer non-serializable:
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!(
        "spacy_seg_id_ext_{}_{}.txt",
        std::process::id(),
        stamp
    ));
    fs::write(&tmp, "buku\nbaca\n").unwrap();
    let ext_nlp = blank_with_options(
        "id",
        BlankOptions::new().with_malay_indonesian_options(
            MalayIndonesianOptions::new().with_replace_dict_path(&tmp),
        ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp);
    assert!(!ext_nlp.tokenizer().is_serializable());
    assert!(matches!(
        ext_nlp.tokenizer().to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));
}

#[cfg(feature = "lang-tl")]
#[test]
fn tagalog_pipeline_covers_infixes_contractions_morphemes_stopwords_like_num_and_external_dict() {
    use morpheme_segmentation::{TagalogAffixOptions, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("tl").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    let roots = ["bili", "sulat", "aral", "linis", "tanong", "bayad", "araw"];
    let mut nlp = blank_with_options(
        "tgl",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_tagalog_options(TagalogAffixOptions::new().with_replace_roots(roots)),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "tl");
    assert!(nlp.tokenizer().is_serializable());
    assert!(nlp.vocab().is_stop_word("ang").unwrap());
    assert!(nlp.vocab().get_str("tatlumpu").unwrap().like_num());
    assert!(!nlp.vocab().get_str("araw").unwrap().like_num());

    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let sample = "Tayo'y nag-aral araw-araw!\nSa'yo bumili at sinulatan.";
    let doc = nlp.call(sample).unwrap();
    assert_eq!(doc.text(), sample);
    assert_eq!(doc.sents().unwrap().len(), 2);
    assert_eq!(doc.get(1).unwrap().text(), "'y");
    assert_eq!(doc.get(1).unwrap().norm_().unwrap().as_ref(), "ay");

    for tok in doc.iter() {
        if !tok.is_space() {
            let recs = get_token_morphemes(tok).unwrap();
            assert!(!recs.is_empty());
            for r in &recs {
                assert_eq!(&doc.text()[r.byte_span.clone()], r.surface);
            }
        }
    }

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add(
            "TAYO_AY",
            vec![vec![
                TokenPattern::new().with_lemma("tayo"),
                TokenPattern::new().with_norm("ay"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&doc).unwrap().len(), 1);

    let shared = Arc::new(nlp);
    let baseline = {
        let mut bin = DocBin::new();
        bin.add(&shared.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let d = c.call(sample).unwrap();
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), baseline);
    }

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!(
        "spacy_seg_tl_ext_{}_{}.txt",
        std::process::id(),
        stamp
    ));
    fs::write(&tmp, "bili\nsulat\n").unwrap();
    let ext_nlp = blank_with_options(
        "tl",
        BlankOptions::new()
            .with_tagalog_options(TagalogAffixOptions::new().with_replace_dict_path(&tmp)),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp);
    assert!(!ext_nlp.tokenizer().is_serializable());
}

#[cfg(feature = "lang-fa")]
#[test]
fn persian_pipeline_covers_rtl_writing_system_hazm_verbs_clitics_morphemes_and_external_words_dat()
{
    use morpheme_segmentation::{PersianHazmOptions, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("fa").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    let mut nlp = blank_with_options(
        "fas",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_persian_options(
                PersianHazmOptions::new()
                    .with_replace_words(["کتاب", "پدر", "خانه", "دانشگاه", "جدید"])
                    .with_replace_verbs(["رفت#رو", "خرید#خر", "#هست"]),
            ),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "fa");
    assert_eq!(nlp.vocab().writing_system().direction, "rtl");
    assert!(!nlp.vocab().writing_system().has_case);
    assert!(nlp.vocab().is_stop_word("از").unwrap());
    assert!(nlp.vocab().get_str("بیست").unwrap().like_num());
    assert!(nlp.vocab().get_str("۱۲۳").unwrap().like_num());
    assert!(!nlp.vocab().get_str("کتاب").unwrap().like_num());

    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let sample = "آیا پدرم به دانشگاه می\u{200C}رود؟\nاو كِتَابٌ خرید.";
    let doc = nlp.call(sample).unwrap();
    assert_eq!(doc.text(), sample);
    assert_eq!(doc.sents().unwrap().len(), 2);

    for tok in doc.iter() {
        if !tok.is_space() {
            let recs = get_token_morphemes(tok).unwrap();
            assert!(!recs.is_empty());
            for r in &recs {
                assert_eq!(&doc.text()[r.byte_span.clone()], r.surface);
            }
        }
    }

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add(
            "MY_FATHER",
            vec![vec![
                TokenPattern::new().with_lemma("پدر"),
                TokenPattern::new().with_lemma("م"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&doc).unwrap().len(), 1);

    let shared = Arc::new(nlp);
    let baseline = {
        let mut bin = DocBin::new();
        bin.add(&shared.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let d = c.call(sample).unwrap();
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), baseline);
    }

    // External words.dat TSV + verbs.dat (`#هست` leading-hash entry preserved!) sets is_serializable() == false:
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp_words = std::env::temp_dir().join(format!("spacy_seg_fa_words_{pid}_{stamp}.dat"));
    let tmp_verbs = std::env::temp_dir().join(format!("spacy_seg_fa_verbs_{pid}_{stamp}.dat"));
    fs::write(&tmp_words, "کتاب\t500\tN\nپدر\t400\tN\n").unwrap();
    fs::write(&tmp_verbs, "#هست\nرفت#رو\n").unwrap();

    let ext_nlp = blank_with_options(
        "fa",
        BlankOptions::new().with_persian_options(
            PersianHazmOptions::new()
                .with_replace_words_path(&tmp_words)
                .with_replace_verbs_path(&tmp_verbs),
        ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_words);
    let _ = fs::remove_file(&tmp_verbs);
    assert!(!ext_nlp.tokenizer().is_serializable());
    let ext_doc = ext_nlp.call("پدرم هست و می‌رود").unwrap();
    assert_eq!(ext_doc.text(), "پدرم هست و می‌رود");
    assert_eq!(ext_doc.get(2).unwrap().lemma_().unwrap().as_ref(), "#هست");
}

#[cfg(feature = "lang-ur")]
#[test]
fn urdu_pipeline_covers_rtl_writing_system_words_space_non_joiners_morphemes_and_external_dict() {
    use morpheme_segmentation::{UrduOptions, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("ur").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    let opts = UrduOptions::new()
        .with_replace_words(["پاکستان", "فیصد", "لاہور", "اردو", "ہونے", "ہونا", "کھانا"])
        .with_words_space_entry("کردیا", ["کر", "دیا"])
        .with_words_space_entry("جارہاہے", ["جا", "رہا", "ہے"]);

    let mut nlp = blank_with_options(
        "urd",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_urdu_options(opts.clone()),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "ur");
    assert_eq!(nlp.vocab().writing_system().direction, "rtl");
    assert!(!nlp.vocab().writing_system().has_case);
    assert!(nlp.vocab().is_stop_word("اور").unwrap());
    assert!(nlp.vocab().get_str("پچاس").unwrap().like_num());
    assert!(nlp.vocab().get_str("۲۰").unwrap().like_num());
    assert!(!nlp.vocab().get_str("پاکستان").unwrap().like_num());

    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let sample = "پَاکِسْتَان میں 20فیصد اضافہ كِرديا۔\nکیا وہ لاہورمیں جارہاہے؟";
    let doc = nlp.call(sample).unwrap();
    assert_eq!(doc.text(), sample);
    assert_eq!(doc.sents().unwrap().len(), 2);

    // Also verify WordWithMorph multi-sub-morpheme byte_span integrity on line 2:
    let wwm_nlp = blank_with_options(
        "ur",
        BlankOptions::new()
            .with_granularity(SegmentationGranularity::WordWithMorph)
            .with_register_extensions(true)
            .with_urdu_options(opts),
    )
    .unwrap();
    let wwm_doc = wwm_nlp.call(sample).unwrap();
    assert_eq!(wwm_doc.text(), sample);
    for tok in wwm_doc.iter() {
        if !tok.is_space() {
            let recs = get_token_morphemes(tok).unwrap();
            assert!(!recs.is_empty());
            for r in &recs {
                assert_eq!(&wwm_doc.text()[r.byte_span.clone()], r.surface);
            }
        }
    }

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add(
            "TWENTY_PERCENT",
            vec![vec![
                TokenPattern::new().with_orth("20"),
                TokenPattern::new().with_lemma("فیصد"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&doc).unwrap().len(), 1);

    let shared = Arc::new(nlp);
    let baseline = {
        let mut bin = DocBin::new();
        bin.add(&shared.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let d = c.call(sample).unwrap();
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), baseline);
    }

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!(
        "spacy_seg_ur_ext_{}_{}.txt",
        std::process::id(),
        stamp
    ));
    fs::write(&tmp, "پاکستان\nکردیا\tکر دیا\n").unwrap();
    let ext_nlp = blank_with_options(
        "ur",
        BlankOptions::new().with_urdu_options(UrduOptions::new().with_replace_dict_path(&tmp)),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp);
    assert!(!ext_nlp.tokenizer().is_serializable());
    let ext_doc = ext_nlp.call("پاکستان کردیا").unwrap();
    assert_eq!(ext_doc.text(), "پاکستان کردیا");
    assert_eq!(ext_doc.len(), 3);
}

#[cfg(feature = "lang-he")]
#[test]
fn hebrew_pipeline_covers_rtl_proclitics_fused_articles_gershayim_possessives_morphemes_and_external_dict()
 {
    use morpheme_segmentation::{HebrewOptions, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("he").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    let opts = HebrewOptions::new()
        .with_replace_words([
            "בית",
            "הייטק",
            "מוקד",
            "ספר",
            "ילד",
            "ילדים",
            "עיר",
            "חדש",
            "שלום",
        ])
        .with_extra_possessed(["ספרנו", "ביתו"]);

    let mut nlp = blank_with_options(
        "heb",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_hebrew_options(opts.clone()),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "he");
    assert!(nlp.tokenizer().is_serializable());
    assert_eq!(nlp.vocab().writing_system().direction, "rtl");
    assert!(!nlp.vocab().writing_system().has_case);
    assert!(nlp.vocab().is_stop_word("של").unwrap());
    assert!(nlp.vocab().is_stop_word("את").unwrap());
    assert!(nlp.vocab().get_str("אחד").unwrap().like_num());
    assert!(nlp.vocab().get_str("מליון").unwrap().like_num());
    assert!(nlp.vocab().get_str("10,000").unwrap().like_num());
    assert!(nlp.vocab().get_str("1/2").unwrap().like_num());
    assert!(!nlp.vocab().get_str("כלב").unwrap().like_num());

    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let sample = "הילדים קראו \"שלום\" בבית!\nבצה\"ל השקיעו בהייטק ולמוקד ג׳ ספרנו.";
    let doc = nlp.call(sample).unwrap();
    assert_eq!(doc.text(), sample);
    assert_eq!(doc.sents().unwrap().len(), 2);

    let toks: Vec<&str> = doc.iter().map(|t| t.text()).collect();
    assert_eq!(
        toks,
        vec![
            "ה",
            "ילדים",
            "קראו",
            "\"",
            "שלום",
            "\"",
            "ב",
            "בית",
            "!",
            "\n",
            "ב",
            "צה\"ל",
            "השקיעו",
            "ב",
            "הייטק",
            "ו",
            "ל",
            "מוקד",
            "ג׳",
            "ספרנו",
            ".",
        ]
    );

    // Verify fused definite article `Definite=Def` feature and exact global byte_span on both lines:
    let bayit_tok = doc.get(7).unwrap();
    assert_eq!(bayit_tok.text(), "בית");
    let bayit_recs = get_token_morphemes(bayit_tok).unwrap();
    assert_eq!(
        bayit_recs[0].feats.get("Definite").map(String::as_str),
        Some("Def")
    );

    let hitech_tok = doc.get(14).unwrap();
    assert_eq!(hitech_tok.text(), "הייטק");
    let hitech_recs = get_token_morphemes(hitech_tok).unwrap();
    assert_eq!(
        hitech_recs[0].feats.get("Definite").map(String::as_str),
        Some("Def")
    );

    let moked_tok = doc.get(17).unwrap();
    assert_eq!(moked_tok.text(), "מוקד");
    let moked_recs = get_token_morphemes(moked_tok).unwrap();
    assert_eq!(
        moked_recs[0].feats.get("Definite").map(String::as_str),
        Some("Def")
    );

    for tok in doc.iter() {
        if !tok.is_space() {
            let recs = get_token_morphemes(tok).unwrap();
            assert!(!recs.is_empty());
            for r in &recs {
                assert_eq!(&doc.text()[r.byte_span.clone()], r.surface);
            }
        }
    }

    // Verify `split_possessive_suffixes: true` detaches `ספרנו` -> `ספר` + `נו`:
    let poss_nlp = blank_with_options(
        "he",
        BlankOptions::new().with_hebrew_options(opts.with_split_possessive_suffixes(true)),
    )
    .unwrap();
    let poss_doc = poss_nlp.call("ספרנו החדש").unwrap();
    let poss_toks: Vec<&str> = poss_doc.iter().map(|t| t.text()).collect();
    assert_eq!(poss_toks, vec!["ספר", "נו", "ה", "חדש"]);

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add(
            "IN_IDF",
            vec![vec![
                TokenPattern::new().with_lemma("ב"),
                TokenPattern::new().with_orth("צה\"ל"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&doc).unwrap().len(), 1);

    let shared = Arc::new(nlp);
    let baseline = {
        let mut bin = DocBin::new();
        bin.add(&shared.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let d = c.call(sample).unwrap();
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), baseline);
    }

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!(
        "spacy_seg_he_ext_{}_{}.txt",
        std::process::id(),
        stamp
    ));
    fs::write(&tmp, "#STEMS\nבית\nספר\n#POSSESSED\nספרנו\n").unwrap();
    let ext_nlp = blank_with_options(
        "he",
        BlankOptions::new().with_hebrew_options(HebrewOptions::new().with_replace_dict_path(&tmp)),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp);
    assert!(!ext_nlp.tokenizer().is_serializable());
    assert!(matches!(
        ext_nlp.tokenizer().to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));
    let ext_doc = ext_nlp.call("בבית ספרנו").unwrap();
    assert_eq!(ext_doc.text(), "בבית ספרנו");
    assert_eq!(ext_doc.len(), 3);
}

#[cfg(feature = "lang-ar")]
#[test]
fn arabic_pipeline_covers_rtl_camel_morph_clitics_lil_fusion_units_exceptions_bama_db_and_external_dict()
 {
    use morpheme_segmentation::{ArabicOptions, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("ar").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    let opts = ArabicOptions::new().with_replace_stems([
        ("كتاب", "كتاب"),
        ("مدرسة", "مدرسة"),
        ("كم", "كم"),
        ("أنا", "أنا"),
        ("سنة", "سنة"),
    ]);

    let mut nlp = blank_with_options(
        "ara",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_arabic_options(opts.clone()),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "ar");
    assert!(nlp.tokenizer().is_serializable());
    assert_eq!(nlp.vocab().writing_system().direction, "rtl");
    assert!(!nlp.vocab().writing_system().has_case);
    assert!(nlp.vocab().is_stop_word("في").unwrap());
    assert!(nlp.vocab().is_stop_word("أنا").unwrap());
    assert!(nlp.vocab().get_str("382").unwrap().like_num());
    assert!(nlp.vocab().get_str("٣٨٢").unwrap().like_num());
    assert!(nlp.vocab().get_str("۱۲۳").unwrap().like_num());
    assert!(nlp.vocab().get_str("ﻋﺸﺮﺓ").unwrap().like_num());
    assert!(nlp.vocab().get_str("عشرة").unwrap().like_num());
    assert!(!nlp.vocab().get_str("كتاب").unwrap().like_num());

    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let sample = "أنا قرأت 14كم من كِتـَابِهِم!\nللكتاب سنة 1445 .هـ اهـ.";
    let doc = nlp.call(sample).unwrap();
    assert_eq!(doc.text(), sample);
    assert_eq!(doc.sents().unwrap().len(), 2);

    // Confirm `أنا` is NOT overwritten by classical Hadith abbreviation `أنبأنا`:
    assert_eq!(doc.get(0).unwrap().text(), "أنا");
    assert_eq!(doc.get(0).unwrap().norm_().unwrap().as_ref(), "أنا");

    // Confirm `14كم` -> `14` + `كم`, and `للكتاب` -> `ل` + `لكتاب` (`norm_ = "الكتاب"`, `lemma_ = "كتاب"`):
    let toks: Vec<&str> = doc.iter().map(|t| t.text()).collect();
    assert_eq!(
        toks,
        vec![
            "أنا",
            "قرأت",
            "14",
            "كم",
            "من",
            "كِتـَابِ",
            "هِم",
            "!",
            "\n",
            "ل",
            "لكتاب",
            "سنة",
            "1445",
            ".هـ",
            "اهـ",
            ".",
        ]
    );
    assert_eq!(doc.get(10).unwrap().norm_().unwrap().as_ref(), "الكتاب");
    assert_eq!(doc.get(10).unwrap().lemma_().unwrap().as_ref(), "كتاب");
    assert_eq!(doc.get(13).unwrap().norm_().unwrap().as_ref(), "هجري");
    assert_eq!(doc.get(14).unwrap().norm_().unwrap().as_ref(), "انتهى");

    // Verify WordWithMorph and CliticSplit Token._.morphemes global byte_span integrity across lines:
    let wwm_nlp = blank_with_options(
        "ar",
        BlankOptions::new()
            .with_granularity(SegmentationGranularity::WordWithMorph)
            .with_register_extensions(true)
            .with_arabic_options(opts.clone()),
    )
    .unwrap();
    let wwm_doc = wwm_nlp.call(sample).unwrap();
    assert_eq!(wwm_doc.text(), sample);
    for d in [&doc, &wwm_doc] {
        for tok in d.iter() {
            if !tok.is_space() {
                let recs = get_token_morphemes(tok).unwrap();
                assert!(!recs.is_empty());
                for r in &recs {
                    assert_eq!(&d.text()[r.byte_span.clone()], r.surface);
                }
            }
        }
    }

    // Verify `split_definite_article: true` detaches `ال-` and fused `ل`:
    let d3_nlp = blank_with_options(
        "ar",
        BlankOptions::new().with_arabic_options(opts.with_split_definite_article(true)),
    )
    .unwrap();
    let d3_doc = d3_nlp.call("والمدرسة للكتاب").unwrap();
    let d3_toks: Vec<&str> = d3_doc.iter().map(|t| t.text()).collect();
    assert_eq!(d3_toks, vec!["و", "ال", "مدرسة", "ل", "ل", "كتاب"]);
    assert_eq!(d3_doc.get(4).unwrap().norm_().unwrap().as_ref(), "ال");

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add(
            "FOR_THE_BOOK",
            vec![vec![
                TokenPattern::new().with_lemma("ل"),
                TokenPattern::new().with_norm("الكتاب"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&doc).unwrap().len(), 1);

    let shared = Arc::new(nlp);
    let baseline = {
        let mut bin = DocBin::new();
        bin.add(&shared.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let d = c.call(sample).unwrap();
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), baseline);
    }

    // 1) External ALMORGEANA `.db` loader via BlankOptions (`is_serializable() == false`):
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp_db = std::env::temp_dir().join(format!("spacy_seg_ar_alm_{pid}_{stamp}.db"));
    let db_content = concat!(
        "###DEFINES###\n",
        "DEFINE pos pos:noun\n",
        "###ORDER###\n",
        "ORDER diac lex bw pos prc0 prc1 enc0 source\n",
        "###PREFIXES###\n",
        "\tP000\tdiac: bw: prc0:0 source:lex\n",
        "ب\tP001\tdiac:بِ bw:بِ/PREP prc0:0 prc1:bi_prep source:lex\n",
        "لل\tP002\tdiac:لِل# bw:لِ/PREP+ال/DET prc0:Al_det prc1:li_prep source:lex\n",
        "###STEMS###\n",
        "كتاب\tX001\tdiac:كِتَاب lex:كِتاب_1 bw:كِتَاب/NOUN pos:noun source:lex\n",
        "###SUFFIXES###\n",
        "\tS000\tdiac: bw: enc0:0 source:lex\n",
        "هم\tS001\tdiac:هُم bw:هُم/POSS_PRON_3MP enc0:3mp_poss source:lex\n",
        "###TABLE AB###\n",
        "P000 X001\n",
        "P001 X001\n",
        "P002 X001\n",
        "###TABLE BC###\n",
        "X001 S000\n",
        "X001 S001\n",
        "###TABLE AC###\n",
        "P000 S000\n",
        "P000 S001\n",
        "P001 S000\n",
        "P001 S001\n",
        "P002 S000\n",
    );
    fs::write(&tmp_db, db_content).unwrap();
    let db_nlp = blank_with_options(
        "ar",
        BlankOptions::new()
            .with_arabic_options(ArabicOptions::new().with_almorgeana_db_path(&tmp_db)),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_db);
    assert!(!db_nlp.tokenizer().is_serializable());
    let db_doc = db_nlp.call("بكتابهم للكتاب").unwrap();
    assert_eq!(db_doc.text(), "بكتابهم للكتاب");
    let db_toks: Vec<&str> = db_doc.iter().map(|t| t.text()).collect();
    assert_eq!(db_toks, vec!["ب", "كتاب", "هم", "ل", "لكتاب"]);

    // 2) External BAMA 6-file Buckwalter directory loader via BlankOptions (`is_serializable() == false`):
    let tmp_bama_dir = std::env::temp_dir().join(format!("spacy_seg_ar_bama_{pid}_{stamp}"));
    fs::create_dir_all(&tmp_bama_dir).unwrap();
    fs::write(
        tmp_bama_dir.join("dictPrefixes"),
        "\t\tPref-0\t\nwb\twabi\tNPref-WaBi\tand+with <pos>wa/CONJ+bi/PREP+</pos>\n",
    )
    .unwrap();
    fs::write(
        tmp_bama_dir.join("dictStems"),
        ";; kitAb_1\nktAb\tkitAb\tN\tbook <pos>kitAb/NOUN</pos>\n",
    )
    .unwrap();
    fs::write(
        tmp_bama_dir.join("dictSuffixes"),
        "\t\tSuff-0\t\nhm\thum\tNSuff-hm\ttheir <pos>+hum/POSS_PRON_3MP</pos>\n",
    )
    .unwrap();
    fs::write(tmp_bama_dir.join("tableAB"), "Pref-0 N\nNPref-WaBi N\n").unwrap();
    fs::write(tmp_bama_dir.join("tableBC"), "N Suff-0\nN NSuff-hm\n").unwrap();
    fs::write(
        tmp_bama_dir.join("tableAC"),
        "Pref-0 Suff-0\nPref-0 NSuff-hm\nNPref-WaBi Suff-0\nNPref-WaBi NSuff-hm\n",
    )
    .unwrap();
    let bama_nlp = blank_with_options(
        "ar",
        BlankOptions::new()
            .with_arabic_options(ArabicOptions::new().with_bama_dir_path(&tmp_bama_dir)),
    )
    .unwrap();
    let _ = fs::remove_dir_all(&tmp_bama_dir);
    assert!(!bama_nlp.tokenizer().is_serializable());
    let bama_doc = bama_nlp.call("وبكتابهم").unwrap();
    assert_eq!(bama_doc.text(), "وبكتابهم");
    let bama_toks: Vec<&str> = bama_doc.iter().map(|t| t.text()).collect();
    assert_eq!(bama_toks, vec!["و", "ب", "كتاب", "هم"]);
}

/// Serializes a self-contained weighted `HFST_OLW` `.hfstol` binary mapping whole-word input
/// symbols (`(surface, analysis_output, weight)`) from indexed start state `0` to final direct
/// state `1` without any GPL transducer binary dependencies.
#[cfg(any(
    feature = "lang-tr",
    feature = "lang-fi",
    feature = "lang-hu",
    feature = "lang-sa",
    feature = "lang-ta",
    feature = "lang-ml",
    feature = "lang-te",
    feature = "lang-kn"
))]
fn serialize_synthetic_word_hfstol(mappings: &[(&str, &str, f32)]) -> Vec<u8> {
    use morpheme_segmentation::{
        HFSTOL_MAGIC, HFSTOL_NO_SYMBOL_NUMBER, HFSTOL_NO_TABLE_INDEX,
        HFSTOL_TRANSITION_TARGET_TABLE_START,
    };

    let mut input_syms: Vec<&str> = vec!["@_EPSILON_SYMBOL_@"];
    let mut output_syms: Vec<&str> = Vec::new();
    for &(surf, out, _) in mappings {
        if !input_syms.contains(&surf) {
            input_syms.push(surf);
        }
        if !output_syms.contains(&out) {
            output_syms.push(out);
        }
    }
    let num_input = u16::try_from(input_syms.len()).unwrap();
    let mut all_syms = input_syms.clone();
    for out_s in &output_syms {
        if !all_syms.contains(out_s) {
            all_syms.push(out_s);
        }
    }
    let num_symbols = u16::try_from(all_syms.len()).unwrap();
    let sym_id =
        |s: &str| -> u16 { u16::try_from(all_syms.iter().position(|x| x == &s).unwrap()).unwrap() };

    // State 0 in IndexTable: 1 finality header + `num_input` symbol slots.
    let mut index_entries: Vec<(u16, u32)> =
        vec![(HFSTOL_NO_SYMBOL_NUMBER, HFSTOL_NO_TABLE_INDEX); 1 + usize::from(num_input)];
    // Direct final state 1 at TransitionTable[0..2]: finality record + sentinel terminator.
    let final_state_target = HFSTOL_TRANSITION_TARGET_TABLE_START;
    let mut trans_entries: Vec<(u16, u16, u32, f32)> = vec![
        (HFSTOL_NO_SYMBOL_NUMBER, HFSTOL_NO_SYMBOL_NUMBER, 1, 0.0),
        (
            HFSTOL_NO_SYMBOL_NUMBER,
            HFSTOL_NO_SYMBOL_NUMBER,
            HFSTOL_NO_TABLE_INDEX,
            0.0,
        ),
    ];

    for (in_idx, &surf) in input_syms.iter().enumerate().skip(1) {
        let in_id = u16::try_from(in_idx).unwrap();
        let rel_t0 = u32::try_from(trans_entries.len()).unwrap();
        index_entries[1 + in_idx] = (in_id, HFSTOL_TRANSITION_TARGET_TABLE_START + rel_t0);
        for &(m_surf, m_out, w) in mappings {
            if m_surf == surf {
                trans_entries.push((in_id, sym_id(m_out), final_state_target, w));
            }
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
    let props = b"version\x003.3\0type\0HFST_OLW\0\0";
    out.extend_from_slice(&u16::try_from(props.len()).unwrap().to_le_bytes());
    out.push(0_u8);
    out.extend_from_slice(props);

    out.extend_from_slice(&num_input.to_le_bytes());
    out.extend_from_slice(&num_symbols.to_le_bytes());
    out.extend_from_slice(&u32::try_from(index_entries.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&u32::try_from(trans_entries.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&2_u32.to_le_bytes()); // 2 states
    out.extend_from_slice(&u32::try_from(mappings.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&1_u32.to_le_bytes()); // weighted = true
    for _ in 0..8 {
        out.extend_from_slice(&0_u32.to_le_bytes());
    }

    for sym in &all_syms {
        out.extend_from_slice(sym.as_bytes());
        out.push(0_u8);
    }
    for &(i_sym, target) in &index_entries {
        out.extend_from_slice(&i_sym.to_le_bytes());
        out.extend_from_slice(&target.to_le_bytes());
    }
    for &(i_sym, o_sym, target, w) in &trans_entries {
        out.extend_from_slice(&i_sym.to_le_bytes());
        out.extend_from_slice(&o_sym.to_le_bytes());
        out.extend_from_slice(&target.to_le_bytes());
        out.extend_from_slice(&w.to_bits().to_le_bytes());
    }
    out
}

#[cfg(feature = "lang-tr")]
#[test]
fn turkish_pipeline_covers_morphophonemics_apostrophes_norms_stopwords_like_num_and_external_hfstol()
 {
    use morpheme_segmentation::{FstAnalysisFormat, TurkishOptions, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("tr").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    let opts = TurkishOptions::new().with_replace_dict_lines([
        "İstanbul [P:Noun,Prop]",
        "kitap [P:Noun]",
        "burun [P:Noun; A:LastVowelDrop]",
        "şehir [P:Noun; A:LastVowelDrop]",
        "hak [P:Noun; A:Doubling,NoVoicing]",
        "zeytinyağı [P:Noun; A:CompoundP3sg; Roots:zeytin-yağ]",
        "incelemek [P:Verb]",
        "kullanmak [P:Verb]",
        "bulmak [P:Verb]",
    ]);

    let mut nlp = blank_with_options(
        "tur",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_turkish_options(opts.clone()),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "tr");
    assert!(nlp.tokenizer().is_serializable());
    assert!(nlp.vocab().is_stop_word("ancak").unwrap());
    assert!(nlp.vocab().is_stop_word("ve").unwrap());
    assert!(nlp.vocab().get_str("birinci").unwrap().like_num());
    assert!(nlp.vocab().get_str("BİRİNCİ").unwrap().like_num());
    assert!(nlp.vocab().get_str("BIRINCI").unwrap().like_num());
    assert!(nlp.vocab().get_str("100üncü").unwrap().like_num());
    assert!(!nlp.vocab().get_str("kitap").unwrap().like_num());

    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let sample = "İstanbul'dan AB kitabımız geldi!\nŞehrin zeytinyağları kullanılmıyordu.";
    let doc = nlp.call(sample).unwrap();
    assert_eq!(doc.text(), sample);
    assert_eq!(doc.sents().unwrap().len(), 2);
    assert_eq!(doc.get(0).unwrap().text(), "İstanbul'dan");
    assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "İstanbul");
    assert_eq!(
        doc.get(1).unwrap().norm_().unwrap().as_ref(),
        "Avrupa Birliği"
    );
    assert_eq!(doc.get(2).unwrap().lemma_().unwrap().as_ref(), "kitap");
    assert_eq!(doc.get(6).unwrap().lemma_().unwrap().as_ref(), "şehir");
    assert_eq!(doc.get(7).unwrap().lemma_().unwrap().as_ref(), "zeytinyağı");
    assert_eq!(doc.get(8).unwrap().lemma_().unwrap().as_ref(), "kullan");

    for tok in doc.iter() {
        if !tok.is_space() {
            let recs = get_token_morphemes(tok).unwrap();
            assert!(!recs.is_empty());
            for r in &recs {
                assert_eq!(&doc.text()[r.byte_span.clone()], r.surface);
            }
        }
    }

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add(
            "EU_BOOK",
            vec![vec![
                TokenPattern::new().with_norm("Avrupa Birliği"),
                TokenPattern::new().with_lemma("kitap"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&doc).unwrap().len(), 1);

    let shared = Arc::new(nlp);
    let baseline = {
        let mut bin = DocBin::new();
        bin.add(&shared.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let d = c.call(sample).unwrap();
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), baseline);
    }

    // External synthetic TRmorph-format `.hfstol` file (`is_serializable() == false`):
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_fst = std::env::temp_dir().join(format!(
        "spacy_seg_tr_fst_{}_{}.hfstol",
        std::process::id(),
        stamp
    ));
    let fst_bytes = serialize_synthetic_word_hfstol(&[
        ("evlerden", "ev<N><pl><abl>", 0.25),
        ("okudum", "oku<V><past><1s>", 0.10),
    ]);
    fs::write(&tmp_fst, fst_bytes).unwrap();
    let fst_nlp = blank_with_options(
        "tr",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_turkish_options(
                TurkishOptions::new()
                    .with_replace_roots(["ev", "oku"])
                    .with_external_hfstol_path(&tmp_fst)
                    .with_fst_format(FstAnalysisFormat::TrMorphTagged),
            ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_fst);
    assert!(!fst_nlp.tokenizer().is_serializable());
    assert!(matches!(
        fst_nlp.tokenizer().to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));
    let fst_doc = fst_nlp.call("evlerden okudum").unwrap();
    assert_eq!(fst_doc.text(), "evlerden okudum");
    assert_eq!(fst_doc.get(0).unwrap().lemma_().unwrap().as_ref(), "ev");
    assert_eq!(fst_doc.get(1).unwrap().lemma_().unwrap().as_ref(), "oku");
    let fst_m0 = get_token_morphemes(fst_doc.get(0).unwrap()).unwrap();
    assert!(!fst_m0.is_empty());
    assert_eq!(fst_m0[0].lemma.as_deref(), Some("ev"));
}

#[cfg(feature = "lang-fi")]
#[test]
fn finnish_pipeline_covers_gradation_enclitics_contractions_colons_stopwords_like_num_and_external_hfstol()
 {
    use morpheme_segmentation::{FinnishOptions, FstAnalysisFormat, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("fi").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    let opts = FinnishOptions::new().with_replace_dict_lines([
        "talo\ts\t1",
        "katu\ts\t1*F",
        "kirja\ts\t9",
        "tulla\tv\t67",
        "päättää\tv\t53*C",
    ]);

    let mut nlp = blank_with_options(
        "fin",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_finnish_options(opts),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "fi");
    assert!(nlp.tokenizer().is_serializable());
    assert!(nlp.vocab().is_stop_word("mutta").unwrap());
    assert!(nlp.vocab().is_stop_word("että").unwrap());
    assert!(nlp.vocab().get_str("kolmetoista").unwrap().like_num());
    assert!(nlp.vocab().get_str("miljoona").unwrap().like_num());
    assert!(!nlp.vocab().get_str("talo").unwrap().like_num());

    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let sample = "Päätimme ettemme tule!\nOnko talokin VTT:ssa n:o 14:s?";
    let doc = nlp.call(sample).unwrap();
    assert_eq!(doc.text(), sample);
    assert_eq!(doc.sents().unwrap().len(), 2);
    let toks: Vec<&str> = doc.iter().map(|t| t.text()).collect();
    assert_eq!(
        toks,
        vec![
            "Päätimme",
            "ett",
            "emme",
            "tule",
            "!",
            "\n",
            "On",
            "ko",
            "talo",
            "kin",
            "VTT:ssa",
            "n:o",
            "14:s",
            "?"
        ]
    );
    assert_eq!(doc.get(1).unwrap().norm_().unwrap().as_ref(), "että");
    assert_eq!(doc.get(6).unwrap().lemma_().unwrap().as_ref(), "olla");
    assert_eq!(doc.get(8).unwrap().lemma_().unwrap().as_ref(), "talo");

    for tok in doc.iter() {
        if !tok.is_space() {
            let recs = get_token_morphemes(tok).unwrap();
            assert!(!recs.is_empty());
            for r in &recs {
                assert_eq!(&doc.text()[r.byte_span.clone()], r.surface);
            }
        }
    }

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add(
            "HOUSE_TOO",
            vec![vec![
                TokenPattern::new().with_lemma("talo"),
                TokenPattern::new().with_orth("kin"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&doc).unwrap().len(), 1);

    let shared = Arc::new(nlp);
    let baseline = {
        let mut bin = DocBin::new();
        bin.add(&shared.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let d = c.call(sample).unwrap();
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), baseline);
    }

    // External synthetic Omorfi-format `.hfstol` file (`is_serializable() == false`):
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_fst = std::env::temp_dir().join(format!(
        "spacy_seg_fi_fst_{}_{}.hfstol",
        std::process::id(),
        stamp
    ));
    let fst_bytes = serialize_synthetic_word_hfstol(&[(
        "talossakin",
        "[WORD_ID=talo][UPOS=NOUN][NUM=SG][CASE=INE][CLIT=KIN]",
        0.5,
    )]);
    fs::write(&tmp_fst, fst_bytes).unwrap();
    let fst_nlp = blank_with_options(
        "fi",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_finnish_options(
                FinnishOptions::new()
                    .with_replace_dict_lines(["talo\ts\t1"])
                    .with_external_hfstol_path(&tmp_fst)
                    .with_fst_format(FstAnalysisFormat::OmorfiBracketed),
            ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_fst);
    assert!(!fst_nlp.tokenizer().is_serializable());
    let fst_doc = fst_nlp.call("talossakin").unwrap();
    assert_eq!(fst_doc.text(), "talossakin");
    let fst_toks: Vec<&str> = fst_doc.iter().map(|t| t.text()).collect();
    assert_eq!(fst_toks, vec!["talossa", "kin"]);
    assert_eq!(fst_doc.get(0).unwrap().lemma_().unwrap().as_ref(), "talo");
    let fst_m0 = get_token_morphemes(fst_doc.get(0).unwrap()).unwrap();
    assert!(!fst_m0.is_empty());
}

#[cfg(feature = "lang-hu")]
#[test]
fn hungarian_pipeline_covers_assimilation_e_clitic_degrees_stopwords_like_num_and_external_hfstol()
{
    use morpheme_segmentation::{FstAnalysisFormat, HungarianOptions, blank_with_options};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("hu").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    let opts = HungarianOptions::new()
        .with_replace_words(["alma", "kéz", "busz", "király", "tud", "lakik", "ló"])
        .with_oblique_stem("lov", "ló")
        .with_direct_form("tudod", "tud");

    let mut nlp = blank_with_options(
        "hun",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_hungarian_options(opts),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "hu");
    assert!(nlp.tokenizer().is_serializable());
    assert!(nlp.vocab().is_stop_word("hogy").unwrap());
    assert!(nlp.vocab().is_stop_word("és").unwrap());
    assert!(nlp.vocab().get_str("harmincöt").unwrap().like_num());
    assert!(nlp.vocab().get_str("második").unwrap().like_num());
    assert!(nlp.vocab().get_str("15.").unwrap().like_num());
    assert!(!nlp.vocab().get_str("alma").unwrap().like_num());

    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let sample = "Tudod-e az almával és kézzel?\n2026-ban 100°C-ben és 20 °C.";
    let doc = nlp.call(sample).unwrap();
    assert_eq!(doc.text(), sample);
    assert_eq!(doc.sents().unwrap().len(), 2);
    let toks: Vec<&str> = doc.iter().map(|t| t.text()).collect();
    assert_eq!(
        toks,
        vec![
            "Tudod",
            "-e",
            "az",
            "almával",
            "és",
            "kézzel",
            "?",
            "\n",
            "2026-ban",
            "100°C-ben",
            "és",
            "20",
            "°C",
            "."
        ]
    );
    assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "tud");
    assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "-e");
    assert_eq!(doc.get(3).unwrap().lemma_().unwrap().as_ref(), "alma");
    assert_eq!(doc.get(5).unwrap().lemma_().unwrap().as_ref(), "kéz");

    for tok in doc.iter() {
        if !tok.is_space() {
            let recs = get_token_morphemes(tok).unwrap();
            assert!(!recs.is_empty());
            for r in &recs {
                assert_eq!(&doc.text()[r.byte_span.clone()], r.surface);
            }
        }
    }

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher
        .add(
            "KNOW_Q",
            vec![vec![
                TokenPattern::new().with_lemma("tud"),
                TokenPattern::new().with_orth("-e"),
            ]],
        )
        .unwrap();
    assert_eq!(matcher.call(&doc).unwrap().len(), 1);

    let shared = Arc::new(nlp);
    let baseline = {
        let mut bin = DocBin::new();
        bin.add(&shared.call(sample).unwrap()).unwrap();
        bin.to_bytes().unwrap()
    };
    let mut handles = Vec::new();
    for _ in 0..4 {
        let c = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            let d = c.call(sample).unwrap();
            let mut bin = DocBin::new();
            bin.add(&d).unwrap();
            bin.to_bytes().unwrap()
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), baseline);
    }

    // External synthetic emMorph-format `.hfstol` file (`is_serializable() == false`):
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_fst = std::env::temp_dir().join(format!(
        "spacy_seg_hu_fst_{}_{}.hfstol",
        std::process::id(),
        stamp
    ));
    let fst_bytes = serialize_synthetic_word_hfstol(&[("almával", "alma[/N][Ins]", 0.0)]);
    fs::write(&tmp_fst, fst_bytes).unwrap();
    let fst_nlp = blank_with_options(
        "hu",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_hungarian_options(
                HungarianOptions::new()
                    .with_replace_words(["alma"])
                    .with_external_hfstol_path(&tmp_fst)
                    .with_fst_format(FstAnalysisFormat::EmMorphBracketed),
            ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_fst);
    assert!(!fst_nlp.tokenizer().is_serializable());
    let fst_doc = fst_nlp.call("almával").unwrap();
    assert_eq!(fst_doc.text(), "almával");
    assert_eq!(fst_doc.get(0).unwrap().lemma_().unwrap().as_ref(), "alma");
    let fst_m0 = get_token_morphemes(fst_doc.get(0).unwrap()).unwrap();
    assert_eq!(fst_m0.len(), 2);
    assert_eq!(fst_m0[0].lemma.as_deref(), Some("alma"));
}

#[cfg(feature = "lang-ko")]
#[test]
fn korean_pipeline_covers_granularities_tags_morphemes_stopwords_like_num_and_external_mecab_ko_dir()
 {
    use morpheme_segmentation::{KoreanOptions, blank_with_options};
    use spacy_core::parts_of_speech::Pos;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("ko").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    // Alias "kor" -> "ko" with in-memory custom user nouns (`is_serializable() == true`).
    let mut custom_nlp = blank_with_options(
        "kor",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_korean_options(KoreanOptions::new().with_extra_nouns(["뇬뇨", "츄쵸", "서울"])),
    )
    .unwrap();
    assert_eq!(custom_nlp.lang(), "ko");
    assert!(custom_nlp.tokenizer().is_serializable());
    assert!(custom_nlp.tokenizer().to_bytes(&[]).is_ok());

    // Writing system (`ltr`, `has_case = false`, `has_letters = false`):
    assert_eq!(custom_nlp.vocab().writing_system().direction, "ltr");
    assert!(!custom_nlp.vocab().writing_system().has_case);
    assert!(!custom_nlp.vocab().writing_system().has_letters);

    // 58 unique Korean STOP_WORDS + precision ko_like_num:
    assert!(custom_nlp.vocab().is_stop_word("그리고").unwrap());
    assert!(custom_nlp.vocab().is_stop_word("그러나").unwrap());
    assert!(custom_nlp.vocab().is_stop_word("있").unwrap());
    assert!(custom_nlp.vocab().is_stop_word("되").unwrap());
    assert!(custom_nlp.vocab().is_stop_word("않").unwrap());
    assert!(!custom_nlp.vocab().is_stop_word("서울").unwrap());

    for num_tok in [
        "10",
        "1/2",
        "하나",
        "스물다섯",
        "삼백오십만",
        "3억",
        "百",
        "二十三",
    ] {
        assert!(
            custom_nlp.vocab().get_str(num_tok).unwrap().like_num(),
            "expected like_num == true for {num_tok:?}"
        );
    }
    for non_num in ["이유", "일요일", "백화점", "서울"] {
        assert!(
            !custom_nlp.vocab().get_str(non_num).unwrap().like_num(),
            "expected like_num == false for {non_num:?}"
        );
    }

    custom_nlp
        .add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();
    let user_doc = custom_nlp.call("뇬뇨뇬뇨츄쵸! 서울.").unwrap();
    assert_eq!(user_doc.text(), "뇬뇨뇬뇨츄쵸! 서울.");
    assert_eq!(user_doc.sents().unwrap().len(), 2);
    let user_toks: Vec<&str> = user_doc.iter().map(|t| t.text()).collect();
    assert_eq!(user_toks, vec!["뇬뇨", "뇬뇨", "츄쵸", "!", "서울", "."]);

    #[cfg(feature = "bundled-dicts")]
    {
        // Default MorphemeSplit, CliticSplit, and WordWithMorph + Token::tag_(), Pos, Token._.morphemes, and multithreaded DocBin.
        let mut ko_nlp =
            blank_with_options("ko", BlankOptions::new().with_register_extensions(true)).unwrap();
        ko_nlp
            .add_pipe("sentencizer", AddPipeOptions::default())
            .unwrap();

        let sample = "한국어를 먹었다!\n친구를 불러 입니닼ㅋㅋㅋㅋ.";
        let doc = ko_nlp.call(sample).unwrap();
        assert_eq!(doc.text(), sample);
        assert_eq!(doc.sents().unwrap().len(), 2);

        let toks: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            toks,
            vec![
                "한국어",
                "를",
                "먹",
                "었",
                "다",
                "!",
                "\n",
                "친구",
                "를",
                "불러",
                "입",
                "니닼",
                "ㅋㅋㅋㅋ",
                "."
            ]
        );
        assert_eq!(doc.get(0).unwrap().pos(), Pos::Noun);
        assert_eq!(doc.get(0).unwrap().tag_().unwrap().as_ref(), "Noun");
        assert_eq!(doc.get(1).unwrap().pos(), Pos::Adp);
        assert_eq!(doc.get(1).unwrap().tag_().unwrap().as_ref(), "Josa");
        assert_eq!(doc.get(2).unwrap().pos(), Pos::Verb);
        assert_eq!(doc.get(2).unwrap().lemma_().unwrap().as_ref(), "먹다");
        assert_eq!(doc.get(9).unwrap().lemma_().unwrap().as_ref(), "부르다");
        assert_eq!(doc.get(10).unwrap().lemma_().unwrap().as_ref(), "이다");
        assert_eq!(doc.get(11).unwrap().norm_().unwrap().as_ref(), "니다");
        assert_eq!(doc.get(12).unwrap().norm_().unwrap().as_ref(), "ㅋㅋㅋ");

        for tok in doc.iter() {
            if !tok.is_space() {
                let recs = get_token_morphemes(tok).unwrap();
                assert!(!recs.is_empty());
                for r in &recs {
                    assert_eq!(&doc.text()[r.byte_span.clone()], r.surface);
                }
            }
        }

        let clitic_nlp = blank_with_options(
            "ko",
            BlankOptions::new()
                .with_granularity(SegmentationGranularity::CliticSplit)
                .with_register_extensions(true),
        )
        .unwrap();
        let clitic_doc = clitic_nlp.call("한국어를 먹었다.").unwrap();
        let clitic_toks: Vec<&str> = clitic_doc.iter().map(|t| t.text()).collect();
        assert_eq!(clitic_toks, vec!["한국어", "를", "먹었다", "."]);
        assert_eq!(
            clitic_doc.get(2).unwrap().lemma_().unwrap().as_ref(),
            "먹다"
        );
        assert_eq!(
            get_token_morphemes(clitic_doc.get(2).unwrap())
                .unwrap()
                .len(),
            3
        );

        let word_nlp = blank_with_options(
            "ko",
            BlankOptions::new()
                .with_granularity(SegmentationGranularity::WordWithMorph)
                .with_register_extensions(true),
        )
        .unwrap();
        let word_doc = word_nlp.call("한국어를 먹었다.").unwrap();
        let word_toks: Vec<&str> = word_doc.iter().map(|t| t.text()).collect();
        assert_eq!(word_toks, vec!["한국어를", "먹었다", "."]);
        assert_eq!(
            get_token_morphemes(word_doc.get(0).unwrap()).unwrap().len(),
            2
        );

        let mut matcher = Matcher::new(Arc::clone(ko_nlp.vocab()));
        matcher
            .add(
                "EAT_PAST",
                vec![vec![
                    TokenPattern::new().with_lemma("먹다"),
                    TokenPattern::new().with_orth("었"),
                ]],
            )
            .unwrap();
        assert_eq!(matcher.call(&doc).unwrap().len(), 1);

        let shared = Arc::new(ko_nlp);
        let baseline = {
            let mut bin = DocBin::new();
            bin.add(&shared.call(sample).unwrap()).unwrap();
            bin.to_bytes().unwrap()
        };
        let mut handles = Vec::new();
        for _ in 0..4 {
            let c = Arc::clone(&shared);
            handles.push(thread::spawn(move || {
                let d = c.call(sample).unwrap();
                let mut bin = DocBin::new();
                bin.add(&d).unwrap();
                bin.to_bytes().unwrap()
            }));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), baseline);
        }
    }

    // Synthetic external `mecab-ko` static dictionary bundle directory exercising:
    // - `left-space-penalty-factor` switching between unspaced particle `JKB` and spaced noun `NNG`
    // - 12-column `mecab-ko-dic` compound `VV+EC` (`expression` decomposition) + `TAG_MAP` UPOS
    // - `is_serializable() == false` contract for external directory resources.
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_dir = std::env::temp_dir().join(format!(
        "spacy_seg_mecab_ko_{}_{}",
        std::process::id(),
        stamp
    ));
    fs::create_dir_all(&tmp_dir).unwrap();
    fs::write(
        tmp_dir.join("char.def"),
        "DEFAULT 0 1 0\nSPACE 0 1 0\nHANGUL 0 1 2\n0x0020 SPACE\n0xAC00..0xD7A3 HANGUL\n",
    )
    .unwrap();
    fs::write(
        tmp_dir.join("unk.def"),
        "DEFAULT,0,0,5000,SY,*,*,*,*,*,*,*\nSPACE,0,0,0,SP,*,*,*,*,*,*,*\nHANGUL,1,1,4000,NNG,*,*,*,*,*,*,*\n",
    )
    .unwrap();
    fs::write(
        tmp_dir.join("matrix.def"),
        concat!(
            "4 4\n",
            "0 0 0\n0 1 0\n0 2 0\n0 3 0\n",
            "1 0 0\n1 1 200\n1 2 -500\n1 3 0\n",
            "2 0 0\n2 1 0\n2 2 0\n2 3 0\n",
            "3 0 0\n3 1 0\n3 2 0\n3 3 0\n",
        ),
    )
    .unwrap();
    fs::write(
        tmp_dir.join("pos-id.def"),
        "NNG,* 10\nJKB,* 20\nVV+EC,* 30\nSF,* 40\n",
    )
    .unwrap();
    fs::write(
        tmp_dir.join("dicrc"),
        "cost-factor = 800\nleft-space-penalty-factor = 20,6000\n",
    )
    .unwrap();
    fs::write(
        tmp_dir.join("dic.csv"),
        concat!(
            "화학,1,1,500,NNG,*,T,화학,*,*,*,*\n",
            "이외,1,1,600,NNG,*,F,이외,*,*,*,*\n",
            "이외,2,2,400,JKB,*,F,이외,*,*,*,*\n",
            "알려,3,3,300,VV+EC,*,F,알려,Inflect,VV,EC,알리/VV/*+어/EC/*\n",
            ".,0,0,100,SF,*,*,*,*,*,*,*\n",
        ),
    )
    .unwrap();

    let ext_nlp = blank_with_options(
        "ko",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_korean_options(
                KoreanOptions::new()
                    .with_normalize(false)
                    .with_external_mecab_dic_dir(&tmp_dir),
            ),
    )
    .unwrap();
    let _ = fs::remove_dir_all(&tmp_dir);

    assert!(!ext_nlp.tokenizer().is_serializable());
    assert!(matches!(
        ext_nlp.tokenizer().to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));

    // Unspaced "화학이외" prefers `JKB` (`Pos::Adp`) due to favorable `1 -> 2` transition cost (`-500`).
    let unspaced = ext_nlp.call("화학이외.").unwrap();
    assert_eq!(unspaced.text(), "화학이외.");
    assert_eq!(unspaced.get(1).unwrap().text(), "이외");
    assert_eq!(unspaced.get(1).unwrap().tag_().unwrap().as_ref(), "JKB");
    assert_eq!(unspaced.get(1).unwrap().pos(), Pos::Adp);

    // Spaced "화학 이외 알려." triggers `left-space-penalty-factor = 20,6000` on `JKB` (`pos_id = 20`),
    // switching `"이외"` to `NNG` (`Pos::Noun`) and mapping `"알려"` (`VV+EC`) to `tag_ = "VV"`, `Pos::Verb`, `lemma_ = "알리"`.
    let spaced = ext_nlp.call("화학 이외 알려.").unwrap();
    assert_eq!(spaced.text(), "화학 이외 알려.");
    assert_eq!(spaced.get(1).unwrap().text(), "이외");
    assert_eq!(spaced.get(1).unwrap().tag_().unwrap().as_ref(), "NNG");
    assert_eq!(spaced.get(1).unwrap().pos(), Pos::Noun);
    assert_eq!(spaced.get(2).unwrap().text(), "알려");
    assert_eq!(spaced.get(2).unwrap().tag_().unwrap().as_ref(), "VV");
    assert_eq!(spaced.get(2).unwrap().pos(), Pos::Verb);
    assert_eq!(spaced.get(2).unwrap().lemma_().unwrap().as_ref(), "알리");
    assert_eq!(spaced.get(3).unwrap().pos(), Pos::Punct);
}

#[test]
fn all_60_catalog_iso_codes_across_59_language_groups_eliminate_all_unimplemented_errors() {
    assert_eq!(LANGUAGE_CATALOG.len(), 60);
    let active_entries: Vec<_> = LANGUAGE_CATALOG
        .iter()
        .filter(|e| e.is_implemented)
        .collect();
    let deferred_entries: Vec<_> = LANGUAGE_CATALOG
        .iter()
        .filter(|e| !e.is_implemented)
        .collect();
    assert_eq!(active_entries.len(), 60);
    assert_eq!(deferred_entries.len(), 0);

    for entry in active_entries {
        assert!(matches!(
            entry.deferred_id,
            "O-1" | "O-2" | "O-3" | "O-4" | "O-5"
        ));

        if entry.is_feature_enabled {
            let res = blank(entry.lang_code);
            assert!(
                !matches!(res, Err(SpacyError::Unimplemented { .. })),
                "enabled active ISO '{}' returned SpacyError::Unimplemented",
                entry.lang_code
            );
        } else {
            let err = blank(entry.lang_code).unwrap_err();
            assert_eq!(err.code(), Some("E048"));
            assert!(!matches!(err, SpacyError::Unimplemented { .. }));
        }
    }
}

#[cfg(feature = "lang-ja")]
#[test]
fn japanese_pipeline_covers_split_modes_tags_morphemes_stopwords_like_num_and_external_csv_dir() {
    use morpheme_segmentation::{
        JapaneseOptions, JapaneseSplitMode, JapaneseUserEntry, blank_with_options,
    };
    use spacy_core::parts_of_speech::Pos;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("ja").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    // Alias "jpn" -> "ja" with in-memory custom user entries (`is_serializable() == true`).
    let mut custom_nlp = blank_with_options(
        "jpn",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_japanese_options(JapaneseOptions::new().with_extra_entries([
                JapaneseUserEntry::proper_noun("東京"),
                JapaneseUserEntry::noun("タワー"),
            ])),
    )
    .unwrap();
    assert_eq!(custom_nlp.lang(), "ja");
    assert!(custom_nlp.tokenizer().is_serializable());
    assert!(custom_nlp.tokenizer().to_bytes(&[]).is_ok());

    // Writing system (`ltr`, `has_case = false`, `has_letters = false`):
    assert_eq!(custom_nlp.vocab().writing_system().direction, "ltr");
    assert!(!custom_nlp.vocab().writing_system().has_case);
    assert!(!custom_nlp.vocab().writing_system().has_letters);

    // 154 unique Japanese STOP_WORDS + precision ja_like_num:
    for sw in [
        "あ", "ある", "これ", "する", "です", "ます", "の", "は", "一",
    ] {
        assert!(
            custom_nlp.vocab().is_stop_word(sw).unwrap(),
            "expected '{sw}' in Japanese STOP_WORDS"
        );
    }
    assert!(!custom_nlp.vocab().is_stop_word("東京").unwrap());

    for num_tok in [
        "0",
        "100",
        "1,000",
        "１，２３４．５",
        "1/2",
        "二千二十六",
        "百二十三万",
        "一億五千万",
        "零",
        "〇",
    ] {
        assert!(
            custom_nlp.vocab().get_str(num_tok).unwrap().like_num(),
            "expected like_num == true for {num_tok:?}"
        );
    }
    for non_num in ["100円", "二千二十六年", "東京", "一つ"] {
        assert!(
            !custom_nlp.vocab().get_str(non_num).unwrap().like_num(),
            "expected like_num == false for {non_num:?}"
        );
    }

    custom_nlp
        .add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();
    let custom_doc = custom_nlp.call("東京タワー。東京！東京？").unwrap();
    assert_eq!(custom_doc.text(), "東京タワー。東京！東京？");
    assert_eq!(custom_doc.sents().unwrap().len(), 3);

    #[cfg(feature = "bundled-dicts")]
    {
        let mut ja_nlp =
            blank_with_options("ja", BlankOptions::new().with_register_extensions(true)).unwrap();
        ja_nlp
            .add_pipe("sentencizer", AddPipeOptions::default())
            .unwrap();

        let sample = "東京タワーの近くに住んでいます。徳島(とくしま)に行く！一緒に勉強しますか？";
        let doc = ja_nlp.call(sample).unwrap();
        assert_eq!(doc.text(), sample);
        assert_eq!(doc.sents().unwrap().len(), 3);

        assert_eq!(doc.get(0).unwrap().text(), "東京");
        assert_eq!(
            doc.get(0).unwrap().tag_().unwrap().as_ref(),
            "名詞-固有名詞-地名-一般"
        );
        assert_eq!(doc.get(0).unwrap().pos(), Pos::Propn);
        assert_eq!(doc.get(5).unwrap().text(), "住ん");
        assert_eq!(doc.get(5).unwrap().lemma_().unwrap().as_ref(), "住む");
        assert_eq!(doc.get(5).unwrap().pos(), Pos::Verb);
        assert_eq!(doc.get(10).unwrap().text(), "徳島(とくしま)");
        assert_eq!(doc.get(10).unwrap().norm_().unwrap().as_ref(), "徳島");
        assert_eq!(doc.get(10).unwrap().lemma_().unwrap().as_ref(), "徳島");

        // TAG_BIGRAM_MAP verification: `勉強` (`名詞-普通名詞-サ変可能`) + `し` (`動詞-非自立可能`) -> `VERB` + `AUX`!
        let study_idx = doc
            .iter()
            .position(|t| t.text() == "勉強")
            .expect("expected 勉強 token");
        assert_eq!(doc.get(study_idx).unwrap().pos(), Pos::Verb);
        assert_eq!(doc.get(study_idx + 1).unwrap().pos(), Pos::Aux);

        for tok in doc.iter() {
            if !tok.is_space() {
                let recs = get_token_morphemes(tok).unwrap();
                assert!(!recs.is_empty());
                for r in &recs {
                    assert_eq!(&doc.text()[r.byte_span.clone()], r.surface);
                }
            }
        }

        // SplitMode::B (`CliticSplit`) and SplitMode::C (`WordWithMorph`) with `Token._.morphemes`:
        let b_nlp = blank_with_options(
            "ja",
            BlankOptions::new()
                .with_register_extensions(true)
                .with_japanese_options(
                    JapaneseOptions::new().with_split_mode(JapaneseSplitMode::B),
                ),
        )
        .unwrap();
        let b_doc = b_nlp.call("選挙管理委員会に行く。").unwrap();
        let b_toks: Vec<&str> = b_doc.iter().map(|t| t.text()).collect();
        assert_eq!(b_toks, vec!["選挙", "管理", "委員会", "に", "行く", "。"]);
        assert_eq!(get_token_morphemes(b_doc.get(2).unwrap()).unwrap().len(), 2);

        let c_nlp = blank_with_options(
            "ja",
            BlankOptions::new()
                .with_register_extensions(true)
                .with_japanese_options(
                    JapaneseOptions::new().with_split_mode(JapaneseSplitMode::C),
                ),
        )
        .unwrap();
        let c_doc = c_nlp.call("選挙管理委員会に行く。").unwrap();
        let c_toks: Vec<&str> = c_doc.iter().map(|t| t.text()).collect();
        assert_eq!(c_toks, vec!["選挙管理委員会", "に", "行く", "。"]);
        assert_eq!(get_token_morphemes(c_doc.get(0).unwrap()).unwrap().len(), 4);

        let mut matcher = Matcher::new(Arc::clone(ja_nlp.vocab()));
        matcher
            .add(
                "LIVE_NEAR",
                vec![vec![
                    TokenPattern::new().with_lemma("住む"),
                    TokenPattern::new().with_orth("で"),
                ]],
            )
            .unwrap();
        assert_eq!(matcher.call(&doc).unwrap().len(), 1);

        // Multi-threaded `Send + Sync` DocBin determinism:
        let shared = Arc::new(ja_nlp);
        let baseline = {
            let mut bin = DocBin::new();
            bin.add(&shared.call(sample).unwrap()).unwrap();
            bin.to_bytes().unwrap()
        };
        let mut handles = Vec::new();
        for _ in 0..4 {
            let c = Arc::clone(&shared);
            handles.push(thread::spawn(move || {
                let d = c.call(sample).unwrap();
                let mut bin = DocBin::new();
                bin.add(&d).unwrap();
                bin.to_bytes().unwrap()
            }));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), baseline);
        }
    }

    // Synthetic external Sudachi-format CSV dictionary bundle (`Split_A` / `Split_B` columns)
    // verifying `SplitMode::A/B/C` switching and `is_serializable() == false`:
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_dir = std::env::temp_dir().join(format!(
        "spacy_seg_sudachi_ja_{}_{}",
        std::process::id(),
        stamp
    ));
    fs::create_dir_all(&tmp_dir).unwrap();
    fs::write(
        tmp_dir.join("char.def"),
        "DEFAULT 0 1 0\nSPACE 0 1 0\nKANJI 0 0 2\nHIRAGANA 0 1 2\n0x0020 SPACE\n0x3041..0x309F HIRAGANA\n0x4E00..0x9FFF KANJI\n",
    )
    .unwrap();
    fs::write(
        tmp_dir.join("unk.def"),
        "DEFAULT,0,0,5000,補助記号,一般,*,*,*,*\nSPACE,0,0,5000,空白,*,*,*,*,*\nKANJI,1,1,6000,名詞,普通名詞,一般,*,*,*\nHIRAGANA,1,1,6000,名詞,普通名詞,一般,*,*,*\n",
    )
    .unwrap();
    fs::write(
        tmp_dir.join("matrix.def"),
        "3 3\n0 0 0\n0 1 0\n0 2 0\n1 0 0\n1 1 100\n1 2 50\n2 0 0\n2 1 100\n2 2 100\n",
    )
    .unwrap();
    fs::write(
        tmp_dir.join("lex.csv"),
        concat!(
            "Surface,Left_ID,Right_ID,Cost,Headword,POS1,POS2,POS3,POS4,POS5,POS6,Normalized_Form,Dictionary_Form,Split_A,Split_B\n",
            "選挙,-1,-1,3000,選挙,名詞,普通名詞,サ変可能,*,*,*,選挙,選挙,*,*\n",
            "管理,-1,-1,3000,管理,名詞,普通名詞,サ変可能,*,*,*,管理,管理,*,*\n",
            "委員,-1,-1,3000,委員,名詞,普通名詞,一般,*,*,*,委員,委員,*,*\n",
            "会,-1,-1,3000,会,名詞,普通名詞,一般,*,*,*,会,会,*,*\n",
            "委員会,-1,-1,2800,委員会,名詞,普通名詞,一般,*,*,*,委員会,委員会,2/3,*\n",
            "選挙管理委員会,1,1,2000,選挙管理委員会,名詞,固有名詞,一般,*,*,*,選挙管理委員会,選挙管理委員会,0/1/2/3,0/1/4\n",
            "です,2,2,1000,です,助動詞,*,*,*,助動詞-デス,終止形-一般,です,です,*,*\n",
        ),
    )
    .unwrap();

    let ext_a = blank_with_options(
        "ja",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_japanese_options(
                JapaneseOptions::new()
                    .with_split_mode(JapaneseSplitMode::A)
                    .with_external_mecab_dic_dir(&tmp_dir),
            ),
    )
    .unwrap();
    let ext_b = blank_with_options(
        "ja",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_japanese_options(
                JapaneseOptions::new()
                    .with_split_mode(JapaneseSplitMode::B)
                    .with_external_mecab_dic_dir(&tmp_dir),
            ),
    )
    .unwrap();
    let ext_c = blank_with_options(
        "ja",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_japanese_options(
                JapaneseOptions::new()
                    .with_split_mode(JapaneseSplitMode::C)
                    .with_external_mecab_dic_dir(&tmp_dir),
            ),
    )
    .unwrap();
    let _ = fs::remove_dir_all(&tmp_dir);

    assert!(!ext_a.tokenizer().is_serializable());
    assert!(matches!(
        ext_a.tokenizer().to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));

    let da = ext_a.call("選挙管理委員会です").unwrap();
    let db = ext_b.call("選挙管理委員会です").unwrap();
    let dc = ext_c.call("選挙管理委員会です").unwrap();
    assert_eq!(
        da.iter().map(|t| t.text()).collect::<Vec<_>>(),
        vec!["選挙", "管理", "委員", "会", "です"]
    );
    assert_eq!(
        db.iter().map(|t| t.text()).collect::<Vec<_>>(),
        vec!["選挙", "管理", "委員会", "です"]
    );
    assert_eq!(
        dc.iter().map(|t| t.text()).collect::<Vec<_>>(),
        vec!["選挙管理委員会", "です"]
    );
    assert_eq!(dc.get(0).unwrap().pos(), Pos::Propn);
    assert_eq!(dc.get(1).unwrap().pos(), Pos::Aux);
    assert_eq!(get_token_morphemes(dc.get(0).unwrap()).unwrap().len(), 4);
}

fn collect_rs_files_under(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let mut entries: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_rs_files_under(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

#[test]
fn catalog_marks_all_60_iso_codes_implemented_and_src_contains_zero_unimplemented_branches() {
    assert_eq!(
        SEGMENTER_TOKENIZER_FACTORY,
        "morpheme_segmentation.SegmenterTokenizer.v1"
    );
    assert_eq!(LANGUAGE_CATALOG.len(), 60);
    for entry in LANGUAGE_CATALOG {
        assert!(
            entry.is_implemented,
            "catalog entry '{}' ({}) carrying {} must have is_implemented == true",
            entry.lang_code, entry.language_name, entry.deferred_id
        );
        assert!(matches!(
            entry.deferred_id,
            "O-1" | "O-2" | "O-3" | "O-4" | "O-5"
        ));
    }

    let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut rs_files = Vec::new();
    collect_rs_files_under(&src_dir, &mut rs_files);
    assert!(!rs_files.is_empty());

    let unimpl_token = concat!("SpacyError::", "Unimplemented");
    for file in rs_files {
        let content = std::fs::read_to_string(&file).unwrap();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            let code_part = trimmed.split("//").next().unwrap_or("");
            assert!(
                !code_part.contains(unimpl_token),
                "unexpected runtime {} branch remaining in production code at {}:{}",
                unimpl_token,
                file.display(),
                idx + 1
            );
        }
    }
}

#[cfg(not(feature = "bundled-dicts"))]
#[test]
fn all_20_dictionary_backed_languages_return_config_error_when_bundled_dicts_disabled() {
    const DICT_BACKED_ISOS: [&str; 20] = [
        "ar", "fa", "fi", "he", "hu", "id", "ja", "kn", "ko", "ml", "ms", "sa", "ta", "te", "th",
        "tl", "tr", "ur", "vi", "zh",
    ];
    for iso in DICT_BACKED_ISOS {
        let entry = lookup_catalog_entry(iso).expect("registered catalog ISO");
        let blank_err = match blank(iso) {
            Ok(_) => panic!("expected error for '{iso}' when bundled-dicts is disabled"),
            Err(err) => err,
        };
        assert!(!blank_err.to_string().contains("DD:"));
        if entry.is_feature_enabled {
            assert!(
                matches!(blank_err, SpacyError::Config(_)),
                "expected SpacyError::Config for enabled language '{iso}' without bundled-dicts, got {blank_err:?}"
            );
            let raw_err = match create_raw_segmenter(iso) {
                Ok(_) => {
                    panic!("expected raw segmenter error for '{iso}' without bundled-dicts")
                }
                Err(err) => err,
            };
            assert!(
                matches!(raw_err, SpacyError::Config(_)),
                "expected SpacyError::Config from create_raw_segmenter('{iso}'), got {raw_err:?}"
            );
        } else {
            assert_eq!(blank_err.code(), Some("E048"));
        }
    }
}

#[cfg(all(feature = "all-languages", feature = "bundled-dicts"))]
#[test]
fn all_60_active_iso_languages_pass_blank_registry_sentencizer_matcher_morphemes_docbin_and_multithread_matrix()
 {
    use spacy_core::tokens::{DEFAULT_DOCBIN_ATTRS, token::Token};
    use spacy_infra::config::ConfigValue;
    use spacy_rules::builtin_factory_registry;

    const SAMPLES: [(&str, &str); 60] = [
        ("ar", "قرأ الطالب الكتاب! ذهب المعلم إلى المدرسة."),
        ("as", "ড° শইকীয়া গুৱাহাটীলৈ গৈছিল। আমি অসমীয়া কিতাপ পঢ়োঁ॥"),
        ("bg", "Това е първото изречение! Второто изречение работи."),
        ("bn", "বাংলা ভাষা সুন্দর! আমরা বই পড়ি."),
        ("brx", "आं न'आव दं। बियो द' बिजाब फरायो॥"),
        ("ca", "L'avió vola alt! Avui fa bon dia."),
        ("cs", "Tohle je první věta! Druhá věta funguje dobře."),
        ("da", "Dette er den første sætning! Solen skinner i dag."),
        ("de", "Das ist der erste Satz! Morgen gehen wir spazieren."),
        ("doi", "अऊं जम्मू च रौह्न्नां। कु'न आया हा ते कि'यां गेआ॥"),
        ("el", "Αυτή είναι η πρώτη πρόταση! Ο ήλιος λάμπει σήμερα."),
        ("en", "Apple builds fast tools! Rust runs safely."),
        ("es", "¡Hola mundo! El avión sale hoy."),
        ("fa", "کتاب‌های پدرم اینجاست! فردا به مدرسه می‌روم."),
        ("fi", "Onko talokin jo valmis? Aurinko paistaa tänään."),
        ("fr", "L'avion part aujourd'hui! Il fait beau."),
        ("gom", "हांव कोंकणी उलयतां। Hanv ani ami aiz xallent vetat."),
        ("gu", "ડૉ. પટેલ અમદાવાદ ગયા છે. ગુજરાત સુંદર રાજ્ય છે।"),
        ("he", "הילדים קראו בבית את הספר! השמש זורחת היום."),
        ("hi", "डॉ. शर्मा उ॰प्र॰ गए। आज मौसम बहुत सुंदर है॥"),
        ("hr", "Ovo je prva rečenica! Danas je lijep dan."),
        ("hu", "Tudod-e, hogy a víz forr? A könyv az asztalon van."),
        ("id", "Mereka membacakannya di rumah! Hari ini cerah."),
        ("it", "L'aereo parte oggi! Domani sarà bel tempo."),
        (
            "ja",
            "東京タワーの近くに住んでいます。明日は晴れるでしょう！",
        ),
        ("kn", "ಯು.ಕೆ. ಶಾಲೆಯೇ ಮನೆಯಲ್ಲಿ ಇದೆ! ಡಾ. ಕುಮಾರ್ ಪುಸ್ತಕಗಳನ್ನು ಓದುತ್ತಾರೆ."),
        (
            "ko",
            "서울 타워 근처에 살고 있습니다! 오늘 날씨가 좋습니다.",
        ),
        ("ks", "کٲشُر چھُ باغَس مَنٛز سٟتؠ۔ कॉशुर छु बागस मंज़।"),
        ("la", "Senatus populusque Romanus! Alea iacta est."),
        ("lt", "Tai yra pirmas sakinys! Šiandien šviečia saulė."),
        ("mai", "हम मिथिला मे रहैत छी। पं. झा दरभंगा गेलाह॥"),
        ("mk", "Ова е првата реченица! Денес е убав ден."),
        (
            "ml",
            "കേരളത്തിൽ ആനയും മരങ്ങളും ഉണ്ട്! കുട്ടികൾ പുസ്തകം പഠിച്ചുകൊണ്ടിരുന്നു.",
        ),
        ("mni", "ꯑꯩꯈꯣꯏ ꯃꯤꯇꯩꯂꯣꯟ ꯄꯥꯔꯤ꯫ ꯃꯈꯣꯏ ꯁꯩꯔꯥꯡ ꯁꯛꯂꯤ꯫"),
        ("mr", "प्रा. देशमुख पुण्याला गेले। महाराष्ट्र सुंदर राज्य आहे."),
        (
            "ms",
            "Mereka membacakannya di sekolah! Cuaca hari ini baik.",
        ),
        ("nb", "Dette er den første setningen! Solen skinner i dag."),
        ("ne", "डा. श्रेष्ठ काठमाडौँ गए। आज मौसम सफा छ॥"),
        ("nl", "Dit is de eerste zin! Vandaag schijnt de zon."),
        ("or", "ଡଃ. ମହାନ୍ତି ଭୁବନେଶ୍ୱର ଗଲେ। ଆଜି ପାଗ ଭଲ ଅଛି॥"),
        ("pa", "ਡਾ. ਸਿੰਘ ਅੰਮ੍ਰਿਤਸਰ 'ਚ ਰਹਿੰਦੇ ਹਨ। ਅੱਜ ਮੌਸਮ ਵਧੀਆ ਹੈ॥"),
        ("pl", "To jest pierwsze zdanie! Dzisiaj świeci słońce."),
        ("pt", "O avião parte hoje! Amanhã fará bom tempo."),
        (
            "ro",
            "Acesta este primul exemplu! Soarele strălucește astăzi.",
        ),
        ("ru", "Это первое предложение! Сегодня светит солнце."),
        ("sa", "मनसि व्याकुले चक्षुः पश्यन्नपि न पश्यति। हितम् आरण्यं औषधम्॥"),
        ("sat", "ᱤᱧ ᱚᱲᱟᱜ ᱨᱮ ᱢᱮᱱᱟᱜᱼᱟ᱾ ᱟᱵᱚ ᱯᱚᱛᱚᱵ ᱵᱚᱱ ᱯᱟᱲᱦᱟᱣᱟ᱿"),
        (
            "sd",
            "سنڌي ڪتاب ۽ اسڪول ۾ شاگرد آهن۔ सिन्धी स्कूल में शागिर्द आहिनि।",
        ),
        ("sk", "Toto je prvá veta! Dnes svieti slnko."),
        ("sl", "To je prvi stavek! Danes sije sonce."),
        ("sv", "Detta är den första meningen! Solen skiner i dag."),
        (
            "ta",
            "திரு. குமார் மரத்தில் மலையும் பார்த்தார்! குழந்தைகள் புத்தகம் படிக்கிறார்கள்.",
        ),
        ("te", "డా. రావు ఇంటిలో పుస్తకాలు చదివారు! నువ్వు ఎక్కడ ఉన్నావ్?"),
        ("th", "ฉันรักภาษาไทย! วันนี้อากาศดีมาก."),
        ("tl", "Maganda ang panahon ngayon! Nagbabasa sila ng libro."),
        (
            "tr",
            "İstanbul'dan gelen öğrenciler kitapları inceledi! Hava çok güzel.",
        ),
        ("uk", "Це перше речення! Сьогодні світить сонце."),
        ("ur", "پاکستان میں موسم اچھا ہے! طلبہ کتاب پڑھ رہے ہیں."),
        ("vi", "Đại học Quốc gia Hà Nội rất đẹp! Hôm nay trời nắng."),
        ("zh", "今天做B超检查100%完成！明天继续努力。"),
    ];

    assert_eq!(SAMPLES.len(), LANGUAGE_CATALOG.len());
    for ((iso, _), entry) in SAMPLES.iter().zip(LANGUAGE_CATALOG.iter()) {
        assert_eq!(*iso, entry.lang_code);
        assert!(entry.is_feature_enabled);
        assert!(entry.is_implemented);
    }

    let mut lang_reg = LanguageRegistry::new();
    register_segmenter_languages(&mut lang_reg).unwrap();
    let factory_reg = builtin_factory_registry().unwrap();
    let mut hub = RegistryHub::new();
    register_segmenter_registries(&mut hub).unwrap();
    assert!(hub.contains("tokenizers", "morpheme_segmentation.SegmenterTokenizer.v1"));
    assert!(!hub.contains(
        "tokenizers",
        &format!("{}.SegmenterTokenizer.v1", concat!("spacy_", "segmenters"))
    ));

    let mut prepared: Vec<(
        &'static str,
        &'static str,
        Arc<spacy_language::Language>,
        Vec<u8>,
    )> = Vec::with_capacity(SAMPLES.len());

    for (iso, sample) in SAMPLES {
        let entry = lookup_catalog_entry(iso).unwrap();

        // 1. Direct `blank(iso)` instantiation and lossless reconstruction:
        let direct_nlp = blank(iso).unwrap();
        assert_eq!(direct_nlp.lang(), iso);
        let direct_doc = direct_nlp.call(sample).unwrap();
        assert_eq!(
            direct_doc.text(),
            sample,
            "lossless text mismatch for '{iso}'"
        );
        assert!(
            direct_doc.len() >= 4,
            "expected >= 4 tokens for '{iso}', got {}",
            direct_doc.len()
        );

        // 2. `LanguageRegistry` + `RegistryHub` ("morpheme_segmentation.SegmenterTokenizer.v1") build:
        let mut reg_nlp = spacy_language::blank_with_options(
            iso,
            spacy_language::BlankOptions {
                lang_registry: Some(&lang_reg),
                factory_registry: Some(&factory_reg),
                registry_hub: Some(&hub),
                ..spacy_language::BlankOptions::default()
            },
        )
        .unwrap();
        if entry.archetype != EngineArchetype::ArchetypeA {
            assert_eq!(
                reg_nlp
                    .config()
                    .get_value("nlp.tokenizer.@tokenizers")
                    .unwrap(),
                &ConfigValue::String(String::from("morpheme_segmentation.SegmenterTokenizer.v1")),
                "unexpected @tokenizers config for '{iso}'"
            );
        }

        // 3. `Token._.morphemes`, `Sentencizer`, `Matcher`, and `DocBin` round-trip:
        register_morpheme_extensions(reg_nlp.vocab(), false).unwrap();
        assert!(Token::has_extension(reg_nlp.vocab(), "morphemes").unwrap());
        reg_nlp
            .add_pipe("sentencizer", AddPipeOptions::default())
            .unwrap();

        let doc = reg_nlp.call(sample).unwrap();
        assert_eq!(doc.text(), sample);
        assert_eq!(doc.len(), direct_doc.len());
        for idx in 0..doc.len() {
            let a = direct_doc.get(idx).unwrap();
            let b = doc.get(idx).unwrap();
            assert_eq!(a.text(), b.text());
            assert_eq!(a.whitespace_(), b.whitespace_());
            assert_eq!(a.pos(), b.pos());
            assert_eq!(a.tag_().unwrap(), b.tag_().unwrap());
            assert_eq!(a.lemma_().unwrap(), b.lemma_().unwrap());
            assert_eq!(a.norm_().unwrap(), b.norm_().unwrap());
        }

        let sents = doc.sents().unwrap();
        assert!(
            sents.len() >= 2,
            "expected Sentencizer to split '{iso}' into >= 2 sentences, got {}",
            sents.len()
        );

        let target_tok = doc
            .iter()
            .find(|t| !t.is_space() && !t.is_punct())
            .expect("expected non-space non-punct token");
        let mut matcher = Matcher::new(Arc::clone(reg_nlp.vocab()));
        matcher
            .add(
                "FIRST_CONTENT_TOKEN",
                vec![vec![TokenPattern::new().with_orth(target_tok.text())]],
            )
            .unwrap();
        let hits = matcher.call(&doc).unwrap();
        assert!(
            !hits.is_empty(),
            "expected Matcher hit for '{iso}' token {:?}",
            target_tok.text()
        );

        let morphs = get_token_morphemes(target_tok).unwrap();
        if entry.archetype != EngineArchetype::ArchetypeA {
            assert!(
                !morphs.is_empty(),
                "expected populated Token._.morphemes on '{iso}' ({:?})",
                entry.archetype
            );
            for rec in &morphs {
                assert_eq!(&doc.text()[rec.byte_span.clone()], rec.surface);
            }
        }

        let mut bin = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
        bin.add(&doc).unwrap();
        let bytes = bin.to_bytes().unwrap();
        let restored = DocBin::from_bytes(&bytes)
            .unwrap()
            .get_docs(Arc::clone(reg_nlp.vocab()))
            .unwrap();
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].text(), sample);
        assert_eq!(restored[0].len(), doc.len());
        assert_eq!(restored[0].sents().unwrap().len(), sents.len());

        prepared.push((iso, sample, Arc::new(reg_nlp), bytes));
    }

    // 4. Multi-OS-thread byte-level determinism across all 40 ISO pipelines concurrently:
    let shared_matrix = Arc::new(prepared);
    let mut handles = Vec::with_capacity(4);
    for _ in 0..4 {
        let matrix = Arc::clone(&shared_matrix);
        handles.push(thread::spawn(move || {
            for (iso, sample, nlp, baseline_bytes) in matrix.iter() {
                let doc = nlp.call(sample).unwrap();
                assert_eq!(doc.text(), *sample);
                let mut bin = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true).unwrap();
                bin.add(&doc).unwrap();
                let worker_bytes = bin.to_bytes().unwrap();
                assert_eq!(
                    &worker_bytes, baseline_bytes,
                    "multithreaded DocBin byte drift detected for '{iso}'"
                );
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
}

// DD:DQ-89 — Verify HindiMorphOptions nominal, verbal, and derivational lemmatization, UD Morphology, Token._.morphemes, external user lexicons, and limit/config error contracts.
// DD:DQ-92 — Verify 3-letter Indic aliases (hin, mar, guj, pan, ori, ory, asm, nep, npi, san, tam, mal, tel, kan, snd, kas, kok, dgo) across blank and blank_with_options.
// DD:DQ-93 — Verify Sentencizer danda (।/॥) sentence splitting and trailing matra punctuation across the 7 Indo-Aryan rule packs.
#[cfg(feature = "lang-hi")]
#[test]
fn hindi_pipeline_covers_morph_options_lemmas_morphology_external_lexicon_and_limits() {
    use morpheme_segmentation::{HindiMorphAnalyzer, HindiMorphOptions};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    // 1. Baseline blank("hi") and 3-letter alias blank("hin") preserve surface tokens and Sentencizer danda boundaries.
    let mut base_hi = blank("hin").unwrap();
    assert_eq!(base_hi.lang(), "hi");
    base_hi
        .add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();
    let danda_text = "डॉ. शर्मा उ॰प्र॰ गए। वे कल लौटेंगे॥ आज छुट्टी है.";
    let base_doc = base_hi.call(danda_text).unwrap();
    assert_eq!(base_doc.text(), danda_text);
    assert_eq!(base_doc.sents().unwrap().len(), 3);
    assert_eq!(base_doc.get(0).unwrap().norm_().unwrap().as_ref(), "डॉक्टर");
    assert_eq!(
        base_doc.get(2).unwrap().norm_().unwrap().as_ref(),
        "उत्तर प्रदेश"
    );

    // 2. Language mismatch on BlankOptions::hindi_morph_options returns SpacyError::Config.
    let mismatch_err = match blank_with_options(
        "zz_non_hi",
        BlankOptions::new().with_hindi_morph_options(HindiMorphOptions::new()),
    ) {
        Ok(_) => panic!("expected SpacyError::Config when hindi_morph_options targets non-Hindi"),
        Err(e) => e,
    };
    assert!(matches!(mismatch_err, SpacyError::Config(_)));
    assert!(!mismatch_err.to_string().contains("DD:"));

    // 3. HindiMorphOptions writes top-1 lemma + UD Morphology onto Doc tokens AND ranked candidates onto Token._.morphemes without splitting surface spans.
    let hi_morph_nlp = blank_with_options(
        "hin",
        BlankOptions::new().with_hindi_morph_options(HindiMorphOptions::new()),
    )
    .unwrap();
    let morph_text = "लड़के ने कहानियाँ और किताबें पढ़कर सुंदरता देखी। वह दूधवाला करता गया।";
    let morph_doc = hi_morph_nlp.call(morph_text).unwrap();
    assert_eq!(morph_doc.text(), morph_text);

    // "लड़के" followed by oblique postposition "ने" -> lemma "लड़का", Case=Acc, Gender=Masc, Number=Sing
    let t_ladke = morph_doc.get(0).unwrap();
    assert_eq!(t_ladke.text(), "लड़के");
    assert_eq!(t_ladke.lemma_().unwrap().as_ref(), "लड़का");
    let ladke_morph = t_ladke.morph().unwrap().to_string();
    assert!(
        ladke_morph.contains("Case=Acc") && ladke_morph.contains("Gender=Masc"),
        "unexpected morph for लड़के before ने: {ladke_morph}"
    );
    let ladke_records = get_token_morphemes(t_ladke).unwrap();
    assert!(ladke_records.len() >= 2);
    assert_eq!(ladke_records[0].lemma.as_deref(), Some("लड़का"));
    assert_eq!(&morph_doc.text()[ladke_records[0].byte_span.clone()], "लड़के");

    // Verify expected lemmas across key inflected and derived tokens in the sentence.
    let token_lemmas: Vec<(&str, String)> = morph_doc
        .iter()
        .map(|t| (t.text(), t.lemma_().unwrap().to_string()))
        .collect();
    for (surf, expected_lemma) in [
        ("लड़के", "लड़का"),
        ("कहानियाँ", "कहानी"),
        ("किताबें", "किताब"),
        ("सुंदरता", "सुंदर"),
        ("दूधवाला", "दूध"),
        ("करता", "कर"),
        ("गया", "जा"),
    ] {
        let found = token_lemmas
            .iter()
            .find(|(s, _)| *s == surf)
            .unwrap_or_else(|| panic!("missing token {surf}"));
        assert_eq!(found.1, expected_lemma, "unexpected lemma for {surf}");
    }

    // 4. Backward compatibility with BlankOptions::paradigm_analyzer (DQ-28).
    let compat_nlp = blank_with_options(
        "hi",
        BlankOptions::new().with_paradigm_analyzer(Arc::new(HindiMorphAnalyzer::new())),
    )
    .unwrap();
    let compat_doc = compat_nlp.call("बचपन में पढ़ने गया।").unwrap();
    assert_eq!(compat_doc.text(), "बचपन में पढ़ने गया।");
    let bachpan_recs = get_token_morphemes(compat_doc.get(0).unwrap()).unwrap();
    assert_eq!(bachpan_recs[0].lemma.as_deref(), Some("बच्चा"));

    // 5. External temporary user stem lexicon file via BoundedResourceLoader + limit and missing-file errors.
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = std::env::temp_dir().join(format!(
        "morpheme_seg_hi_stems_{}_{}.txt",
        std::process::id(),
        stamp
    ));
    fs::write(
        &tmp_path,
        "# Custom Hindi stems\nसमोसा\tNOUN_M_AA\nशोधपत्रिका\tNOUN_F\n",
    )
    .unwrap();

    let ext_nlp = blank_with_options(
        "hi",
        BlankOptions::new().with_hindi_morph_options(
            HindiMorphOptions::new().with_user_stem_lexicon_path(&tmp_path),
        ),
    )
    .unwrap();
    let ext_doc = ext_nlp.call("समोसे और शोधपत्रिकाएँ").unwrap();
    assert_eq!(ext_doc.get(0).unwrap().lemma_().unwrap().as_ref(), "समोसा");
    assert_eq!(
        ext_doc.get(2).unwrap().lemma_().unwrap().as_ref(),
        "शोधपत्रिका"
    );

    // Entry cap violation returns SpacyError::InvalidInput.
    let entry_cap_err = match blank_with_options(
        "hi",
        BlankOptions::new().with_hindi_morph_options(
            HindiMorphOptions::new()
                .with_user_stem_lexicon_path(&tmp_path)
                .with_limits(SegmenterLimits::new().with_max_lexicon_entries(1)),
        ),
    ) {
        Ok(_) => {
            panic!("expected InvalidInput when external stem count exceeds max_lexicon_entries")
        }
        Err(e) => e,
    };
    assert!(matches!(entry_cap_err, SpacyError::InvalidInput(_)));

    // Byte cap violation returns SpacyError::InvalidInput.
    let byte_cap_err = match blank_with_options(
        "hi",
        BlankOptions::new().with_hindi_morph_options(
            HindiMorphOptions::new()
                .with_user_stem_lexicon_path(&tmp_path)
                .with_limits(SegmenterLimits::new().with_max_resource_bytes(8)),
        ),
    ) {
        Ok(_) => panic!("expected InvalidInput when external stem file exceeds max_resource_bytes"),
        Err(e) => e,
    };
    assert!(matches!(byte_cap_err, SpacyError::InvalidInput(_)));

    let _ = fs::remove_file(&tmp_path);

    // Missing file returns SpacyError::Io.
    let missing_err = match blank_with_options(
        "hi",
        BlankOptions::new().with_hindi_morph_options(
            HindiMorphOptions::new().with_user_stem_lexicon_path(&tmp_path),
        ),
    ) {
        Ok(_) => panic!("expected SpacyError::Io for deleted user stem file"),
        Err(e) => e,
    };
    assert!(matches!(missing_err, SpacyError::Io(_)));
}

#[cfg(feature = "lang-sa")]
#[test]
fn sanskrit_pipeline_covers_sandhi_morphemes_stopwords_like_num_external_dict_and_hfstol() {
    use morpheme_segmentation::{FstAnalysisFormat, SanskritOptions};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        let err = blank("sa").unwrap_err();
        assert!(matches!(err, SpacyError::Config(_)));
        assert!(!err.to_string().contains("DD:"));
    }

    // Language mismatch returns SpacyError::Config.
    let mismatch = match blank_with_options(
        "zz_non_sa",
        BlankOptions::new().with_sanskrit_options(SanskritOptions::new()),
    ) {
        Ok(_) => panic!("expected SpacyError::Config on language mismatch"),
        Err(e) => e,
    };
    assert!(matches!(mismatch, SpacyError::Config(_)));

    let mut custom_nlp = blank_with_options(
        "san",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_sanskrit_options(
                SanskritOptions::new().with_replace_stems(["धर्म\tधर्म\tN", "वन\tवन\tN"]),
            ),
    )
    .unwrap();
    assert_eq!(custom_nlp.lang(), "sa");
    assert!(custom_nlp.tokenizer().is_serializable());
    assert!(custom_nlp.vocab().is_stop_word("अपि").unwrap());
    assert!(custom_nlp.vocab().is_stop_word("एव").unwrap());
    assert!(custom_nlp.vocab().get_str("१०८").unwrap().like_num());
    assert!(custom_nlp.vocab().get_str("पञ्चविंशति").unwrap().like_num());
    assert!(!custom_nlp.vocab().get_str("धर्म").unwrap().like_num());

    custom_nlp
        .add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();
    let d = custom_nlp.call("धर्मेण वने। धर्मस्य॥").unwrap();
    assert_eq!(d.text(), "धर्मेण वने। धर्मस्य॥");
    assert_eq!(d.sents().unwrap().len(), 2);
    assert_eq!(d.get(0).unwrap().lemma_().unwrap().as_ref(), "धर्म");

    // External user stem TSV file + synthetic `.hfstol` override (`is_serializable() == false`):
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|dur| dur.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp_dict = std::env::temp_dir().join(format!("morpheme_seg_sa_dict_{pid}_{stamp}.tsv"));
    let tmp_fst = std::env::temp_dir().join(format!("morpheme_seg_sa_fst_{pid}_{stamp}.hfstol"));
    fs::write(&tmp_dict, "ग्रन्थशाला\tग्रन्थशाला\tNOUN\n").unwrap();
    let fst_bytes = serialize_synthetic_word_hfstol(&[("राजपुरुषः", "राजन्+Noun+पुरुष+Nom+Sg", 0.2)]);
    fs::write(&tmp_fst, fst_bytes).unwrap();

    let ext_nlp = blank_with_options(
        "sa",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_sanskrit_options(
                SanskritOptions::new()
                    .with_replace_dict_path(&tmp_dict)
                    .with_external_hfstol_path(&tmp_fst)
                    .with_fst_format(FstAnalysisFormat::PlusSeparated),
            ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_dict);
    let _ = fs::remove_file(&tmp_fst);
    assert!(!ext_nlp.tokenizer().is_serializable());
    assert!(matches!(
        ext_nlp.tokenizer().to_bytes(&[]),
        Err(SpacyError::Serialization { .. })
    ));
    let ext_doc = ext_nlp.call("ग्रन्थशालायां राजपुरुषः।").unwrap();
    assert_eq!(ext_doc.text(), "ग्रन्थशालायां राजपुरुषः।");
    assert_eq!(
        ext_doc.get(0).unwrap().lemma_().unwrap().as_ref(),
        "ग्रन्थशाला"
    );
    assert_eq!(ext_doc.get(1).unwrap().lemma_().unwrap().as_ref(), "राजन्");

    #[cfg(feature = "bundled-dicts")]
    {
        let bundled =
            blank_with_options("sa", BlankOptions::new().with_register_extensions(true)).unwrap();
        let cheti = bundled.call("चेति कोऽहम्।").unwrap();
        assert_eq!(cheti.text(), "चेति कोऽहम्।");
        assert_eq!(cheti.get(0).unwrap().text(), "चेति");
        let m0 = get_token_morphemes(cheti.get(0).unwrap()).unwrap();
        assert_eq!(m0.len(), 2);
        assert_eq!(m0[0].lemma.as_deref(), Some("च"));
        assert_eq!(m0[1].lemma.as_deref(), Some("इति"));
    }
}

#[cfg(feature = "lang-ta")]
#[test]
fn tamil_pipeline_covers_punarchi_traditional_numerals_external_dict_and_hfstol() {
    use morpheme_segmentation::{FstAnalysisFormat, TamilOptions};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        assert!(matches!(blank("ta").unwrap_err(), SpacyError::Config(_)));
    }
    assert!(matches!(
        blank_with_options(
            "zz_non_ta",
            BlankOptions::new().with_tamil_options(TamilOptions::new()),
        ),
        Err(SpacyError::Config(_))
    ));

    let nlp = blank_with_options(
        "tam",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_tamil_options(TamilOptions::new().with_replace_stems(["மரம்", "மலை"])),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "ta");
    assert!(nlp.tokenizer().is_serializable());
    assert!(nlp.vocab().is_stop_word("மற்றும்").unwrap());
    assert!(nlp.vocab().get_str("பத்தெ\u{0BBE}ன்பது").unwrap().like_num());
    assert!(nlp.vocab().get_str("பத்தொன்பது").unwrap().like_num());
    assert!(nlp.vocab().get_str("௲").unwrap().like_num());
    assert!(!nlp.vocab().get_str("மரம்").unwrap().like_num());

    let doc = nlp.call("மரத்தில் மலையும்.").unwrap();
    assert_eq!(doc.text(), "மரத்தில் மலையும்.");
    assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "மரம்");
    assert_eq!(doc.get(1).unwrap().text(), "மலை");
    assert_eq!(doc.get(2).unwrap().text(), "யும்");

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|dur| dur.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp_dict = std::env::temp_dir().join(format!("morpheme_seg_ta_dict_{pid}_{stamp}.tsv"));
    let tmp_fst = std::env::temp_dir().join(format!("morpheme_seg_ta_fst_{pid}_{stamp}.hfstol"));
    fs::write(&tmp_dict, "நூலகம்\tநூலகம்\tNOUN\n").unwrap();
    let fst_bytes = serialize_synthetic_word_hfstol(&[("கணினியில்", "கணினி+Noun+Loc", 0.1)]);
    fs::write(&tmp_fst, fst_bytes).unwrap();

    let ext_nlp = blank_with_options(
        "ta",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_tamil_options(
                TamilOptions::new()
                    .with_replace_dict_path(&tmp_dict)
                    .with_external_hfstol_path(&tmp_fst)
                    .with_fst_format(FstAnalysisFormat::PlusSeparated),
            ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_dict);
    let _ = fs::remove_file(&tmp_fst);
    assert!(!ext_nlp.tokenizer().is_serializable());
    let ext_doc = ext_nlp.call("நூலகத்தில் கணினியில்").unwrap();
    assert_eq!(ext_doc.get(0).unwrap().lemma_().unwrap().as_ref(), "நூலகம்");
    assert_eq!(ext_doc.get(1).unwrap().lemma_().unwrap().as_ref(), "கணினி");
}

#[cfg(feature = "lang-ml")]
#[test]
fn malayalam_pipeline_covers_chillus_traditional_numerals_external_dict_and_hfstol() {
    use morpheme_segmentation::{FstAnalysisFormat, MalayalamOptions};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        assert!(matches!(blank("ml").unwrap_err(), SpacyError::Config(_)));
    }
    assert!(matches!(
        blank_with_options(
            "zz_non_ml",
            BlankOptions::new().with_malayalam_options(MalayalamOptions::new()),
        ),
        Err(SpacyError::Config(_))
    ));

    let nlp = blank_with_options(
        "mal",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_malayalam_options(MalayalamOptions::new().with_replace_stems(["കേരളം", "ആന"])),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "ml");
    assert!(nlp.tokenizer().is_serializable());
    assert!(nlp.vocab().is_stop_word("ആണ്").unwrap());
    assert!(nlp.vocab().get_str("പതിമൂന്ന്").unwrap().like_num());
    assert!(nlp.vocab().get_str("൲").unwrap().like_num());
    assert!(!nlp.vocab().get_str("മലയാളം").unwrap().like_num());

    let archaic = "കേരളത്തി\u{0D32}\u{0D4D}\u{200D} ആനയും.";
    let doc = nlp.call(archaic).unwrap();
    assert_eq!(doc.text(), archaic);
    assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "കേരളം");
    assert_eq!(doc.get(1).unwrap().text(), "ആന");
    assert_eq!(doc.get(2).unwrap().text(), "യും");

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|dur| dur.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp_dict = std::env::temp_dir().join(format!("morpheme_seg_ml_dict_{pid}_{stamp}.tsv"));
    let tmp_fst = std::env::temp_dir().join(format!("morpheme_seg_ml_fst_{pid}_{stamp}.hfstol"));
    fs::write(&tmp_dict, "വിദ്യാലയം\tവിദ്യാലയം\tNOUN\n").unwrap();
    let fst_bytes = serialize_synthetic_word_hfstol(&[("ഗ്രന്ഥശാലയിൽ", "ഗ്രന്ഥശാല+Noun+Loc", 0.1)]);
    fs::write(&tmp_fst, fst_bytes).unwrap();

    let ext_nlp = blank_with_options(
        "ml",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_malayalam_options(
                MalayalamOptions::new()
                    .with_replace_dict_path(&tmp_dict)
                    .with_external_hfstol_path(&tmp_fst)
                    .with_fst_format(FstAnalysisFormat::PlusSeparated),
            ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_dict);
    let _ = fs::remove_file(&tmp_fst);
    assert!(!ext_nlp.tokenizer().is_serializable());
    let ext_doc = ext_nlp.call("വിദ്യാലയത്തിൽ ഗ്രന്ഥശാലയിൽ").unwrap();
    assert_eq!(
        ext_doc.get(0).unwrap().lemma_().unwrap().as_ref(),
        "വിദ്യാലയം"
    );
    assert_eq!(ext_doc.get(1).unwrap().lemma_().unwrap().as_ref(), "ഗ്രന്ഥശാല");
}

#[cfg(feature = "lang-te")]
#[test]
fn telugu_pipeline_covers_irregular_obliques_numerals_external_dict_and_hfstol() {
    use morpheme_segmentation::{FstAnalysisFormat, TeluguOptions};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        assert!(matches!(blank("te").unwrap_err(), SpacyError::Config(_)));
    }
    assert!(matches!(
        blank_with_options(
            "zz_non_te",
            BlankOptions::new().with_telugu_options(TeluguOptions::new()),
        ),
        Err(SpacyError::Config(_))
    ));

    let nlp = blank_with_options(
        "tel",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_telugu_options(TeluguOptions::new().with_replace_stems(["పుస్తకము", "నది"])),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "te");
    assert!(nlp.tokenizer().is_serializable());
    assert!(nlp.vocab().is_stop_word("మరియు").unwrap());
    assert!(
        nlp.vocab()
            .get_str("ఇరవ\u{0C46}\u{0C56}")
            .unwrap()
            .like_num()
    );
    assert!(nlp.vocab().get_str("ఇరవై").unwrap().like_num());
    assert!(!nlp.vocab().get_str("నది").unwrap().like_num());

    let doc = nlp.call("పుస్తకాలు నదియే.").unwrap();
    assert_eq!(doc.text(), "పుస్తకాలు నదియే.");
    assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "పుస్తకము");
    assert_eq!(doc.get(1).unwrap().text(), "నది");
    assert_eq!(doc.get(2).unwrap().text(), "యే");

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|dur| dur.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp_dict = std::env::temp_dir().join(format!("morpheme_seg_te_dict_{pid}_{stamp}.tsv"));
    let tmp_fst = std::env::temp_dir().join(format!("morpheme_seg_te_fst_{pid}_{stamp}.hfstol"));
    fs::write(&tmp_dict, "గ్రంథాలయం\tగ్రంథాలయం\tNOUN\n").unwrap();
    let fst_bytes = serialize_synthetic_word_hfstol(&[("పాఠశాలలో", "పాఠశాల+Noun+Loc", 0.1)]);
    fs::write(&tmp_fst, fst_bytes).unwrap();

    let ext_nlp = blank_with_options(
        "te",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_telugu_options(
                TeluguOptions::new()
                    .with_replace_dict_path(&tmp_dict)
                    .with_external_hfstol_path(&tmp_fst)
                    .with_fst_format(FstAnalysisFormat::PlusSeparated),
            ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_dict);
    let _ = fs::remove_file(&tmp_fst);
    assert!(!ext_nlp.tokenizer().is_serializable());
    let ext_doc = ext_nlp.call("గ్రంథాలయంలో పాఠశాలలో").unwrap();
    assert_eq!(
        ext_doc.get(0).unwrap().lemma_().unwrap().as_ref(),
        "గ్రంథాలయం"
    );
    assert_eq!(ext_doc.get(1).unwrap().lemma_().unwrap().as_ref(), "పాఠశాల");
}

#[cfg(feature = "lang-kn")]
#[test]
fn kannada_pipeline_covers_oov_guesser_numerals_external_dict_and_hfstol() {
    use morpheme_segmentation::{FstAnalysisFormat, KannadaOptions};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[cfg(not(feature = "bundled-dicts"))]
    {
        assert!(matches!(blank("kn").unwrap_err(), SpacyError::Config(_)));
    }
    assert!(matches!(
        blank_with_options(
            "zz_non_kn",
            BlankOptions::new().with_kannada_options(KannadaOptions::new()),
        ),
        Err(SpacyError::Config(_))
    ));

    let nlp = blank_with_options(
        "kan",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_kannada_options(KannadaOptions::new().with_replace_stems(["ಶಾಲೆ"])),
    )
    .unwrap();
    assert_eq!(nlp.lang(), "kn");
    assert!(nlp.tokenizer().is_serializable());
    assert!(nlp.vocab().is_stop_word("ಮತ್ತು").unwrap());
    assert!(nlp.vocab().get_str("೨೦೨೬").unwrap().like_num());
    assert!(nlp.vocab().get_str("ಶತಕೋಟಿ").unwrap().like_num());
    assert!(!nlp.vocab().get_str("ಶಾಲೆ").unwrap().like_num());

    // OOV stem guesser recovers `ಹೊಣೆಗಾರಿಕೆ` from `ಹೊಣೆಗಾರಿಕೆಯನ್ನು` even with a 1-word lexicon!
    let doc = nlp.call("ಶಾಲೆಯೇ ಹೊಣೆಗಾರಿಕೆಯನ್ನು.").unwrap();
    assert_eq!(doc.text(), "ಶಾಲೆಯೇ ಹೊಣೆಗಾರಿಕೆಯನ್ನು.");
    assert_eq!(doc.get(0).unwrap().text(), "ಶಾಲೆ");
    assert_eq!(doc.get(1).unwrap().text(), "ಯೇ");
    assert_eq!(doc.get(2).unwrap().lemma_().unwrap().as_ref(), "ಹೊಣೆಗಾರಿಕೆ");

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|dur| dur.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let tmp_dict = std::env::temp_dir().join(format!("morpheme_seg_kn_dict_{pid}_{stamp}.tsv"));
    let tmp_fst = std::env::temp_dir().join(format!("morpheme_seg_kn_fst_{pid}_{stamp}.hfstol"));
    fs::write(&tmp_dict, "ಗ್ರಂಥಾಲಯ\tಗ್ರಂಥಾಲಯ\tNOUN\n").unwrap();
    let fst_bytes = serialize_synthetic_word_hfstol(&[("ವಿಶ್ವವಿದ್ಯಾಲಯದಲ್ಲಿ", "ವಿಶ್ವವಿದ್ಯಾಲಯ+Noun+Loc", 0.1)]);
    fs::write(&tmp_fst, fst_bytes).unwrap();

    let ext_nlp = blank_with_options(
        "kn",
        BlankOptions::new()
            .with_register_extensions(true)
            .with_kannada_options(
                KannadaOptions::new()
                    .with_replace_dict_path(&tmp_dict)
                    .with_external_hfstol_path(&tmp_fst)
                    .with_fst_format(FstAnalysisFormat::PlusSeparated),
            ),
    )
    .unwrap();
    let _ = fs::remove_file(&tmp_dict);
    let _ = fs::remove_file(&tmp_fst);
    assert!(!ext_nlp.tokenizer().is_serializable());
    let ext_doc = ext_nlp.call("ಗ್ರಂಥಾಲಯದಲ್ಲಿ ವಿಶ್ವವಿದ್ಯಾಲಯದಲ್ಲಿ").unwrap();
    assert_eq!(
        ext_doc.get(0).unwrap().lemma_().unwrap().as_ref(),
        "ಗ್ರಂಥಾಲಯ"
    );
    assert_eq!(
        ext_doc.get(1).unwrap().lemma_().unwrap().as_ref(),
        "ವಿಶ್ವವಿದ್ಯಾಲಯ"
    );
}

#[cfg(all(
    feature = "lang-sd",
    feature = "lang-ks",
    feature = "lang-gom",
    feature = "lang-sat",
    feature = "lang-mni",
    feature = "lang-mai",
    feature = "lang-doi",
    feature = "lang-brx"
))]
#[test]
fn low_resource_indic_three_family_morph_options_pipeline_covers_external_tsv_lemmas_morphemes_and_error_contracts()
 {
    use morpheme_segmentation::{IndicLowResourceMorphOptions, IndicMorphFamily};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    // 1. RTL WritingSystem, 3-letter aliases, STOP_WORDS, and LIKE_NUM across all 8 packs:
    for (alias_or_iso, expected_canon, expect_rtl, stop_sample, num_sample, non_num) in [
        ("snd", "sd", true, "۽", "۲۰۲۶", "ڪتاب"),
        ("kas", "ks", true, "مَنٛز", "اَکھ", "کٲشُر"),
        ("kok", "gom", false, "hanv", "postis", "गोंय"),
        ("sat", "sat", false, "ᱨᱮ", "᱒᱐᱒᱖", "ᱚᱲᱟᱜ"),
        ("mni", "mni", false, "ꯑꯗꯨꯕꯨ", "꯹", "ꯃꯤꯇꯩꯂꯣꯟ"),
        ("mai", "mai", false, "अछि", "छओ", "मिथिला"),
        ("dgo", "doi", false, "कु'न", "त्रै", "डोगरी"),
        ("brx", "brx", false, "आरो", "द'", "बर'"),
    ] {
        let nlp = blank(alias_or_iso).unwrap();
        assert_eq!(nlp.lang(), expected_canon);
        assert_eq!(
            nlp.vocab().writing_system().direction,
            if expect_rtl { "rtl" } else { "ltr" }
        );
        assert!(
            nlp.vocab().is_stop_word(stop_sample).unwrap(),
            "expected '{stop_sample}' to be stop word for '{expected_canon}'"
        );
        assert!(
            nlp.vocab().get_str(num_sample).unwrap().like_num(),
            "expected '{num_sample}' to be like_num for '{expected_canon}'"
        );
        assert!(
            !nlp.vocab().get_str(non_num).unwrap().like_num(),
            "expected '{non_num}' not to be like_num for '{expected_canon}'"
        );
    }

    // 2. Language-mismatch contracts on BlankOptions::low_resource_indic_morph_options:
    let non_lr_mismatch = match blank_with_options(
        "zz_non_lr",
        BlankOptions::new()
            .with_low_resource_indic_morph_options(IndicLowResourceMorphOptions::new()),
    ) {
        Ok(_) => panic!("expected SpacyError::Config for unsupported low-resource language"),
        Err(e) => e,
    };
    assert!(matches!(non_lr_mismatch, SpacyError::Config(_)));
    assert!(!non_lr_mismatch.to_string().contains("DD:"));

    let cross_lang_mismatch = match blank_with_options(
        "gom",
        BlankOptions::new().with_low_resource_indic_morph_options(
            IndicLowResourceMorphOptions::for_lang("sat").with_family(IndicMorphFamily::Munda),
        ),
    ) {
        Ok(_) => {
            panic!("expected SpacyError::Config when option lang_code disagrees with pipeline")
        }
        Err(e) => e,
    };
    assert!(matches!(cross_lang_mismatch, SpacyError::Config(_)));

    // 3. Family 1 — Indo-Aryan (`gom` / alias `kok` and `sd` / alias `snd`) with external TSV stem lexicon:
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let gom_tsv = std::env::temp_dir().join(format!("morpheme_seg_gom_stems_{pid}_{stamp}.tsv"));
    fs::write(
        &gom_tsv,
        "# Konkani stems (Devanagari & Romi)\nघर\tघर\tNOUN\nghor\tghor\tNOUN\n",
    )
    .unwrap();

    let gom_nlp = blank_with_options(
        "kok",
        BlankOptions::new().with_low_resource_indic_morph_options(
            IndicLowResourceMorphOptions::new().with_user_stem_lexicon_path(&gom_tsv),
        ),
    )
    .unwrap();
    let gom_doc = gom_nlp.call("घरांत अज्ञातशब्द ghorant.").unwrap();
    assert_eq!(gom_doc.text(), "घरांत अज्ञातशब्द ghorant.");
    let t_gharant = gom_doc.get(0).unwrap();
    assert_eq!(t_gharant.text(), "घरांत");
    assert_eq!(t_gharant.lemma_().unwrap().as_ref(), "घर");
    assert!(t_gharant.morph().unwrap().to_string().contains("Case=Loc"));
    let gharant_recs = get_token_morphemes(t_gharant).unwrap();
    assert!(!gharant_recs.is_empty());
    assert_eq!(gharant_recs[0].lemma.as_deref(), Some("घर"));
    assert_eq!(&gom_doc.text()[gharant_recs[0].byte_span.clone()], "घरांत");
    // Unregistered OOV token must NOT be blindly stem-truncated:
    assert_eq!(gom_doc.get(1).unwrap().text(), "अज्ञातशब्द");
    assert_eq!(gom_doc.get(1).unwrap().lemma_().unwrap().as_ref(), "");
    assert_eq!(gom_doc.get(2).unwrap().lemma_().unwrap().as_ref(), "ghor");

    // Resource limit enforcement (entry cap & byte cap) + missing file Io error:
    let entry_cap_err = match blank_with_options(
        "gom",
        BlankOptions::new().with_low_resource_indic_morph_options(
            IndicLowResourceMorphOptions::new()
                .with_user_stem_lexicon_path(&gom_tsv)
                .with_limits(SegmenterLimits::new().with_max_lexicon_entries(1)),
        ),
    ) {
        Ok(_) => panic!("expected InvalidInput on max_lexicon_entries overflow"),
        Err(e) => e,
    };
    assert!(matches!(entry_cap_err, SpacyError::InvalidInput(_)));

    let byte_cap_err = match blank_with_options(
        "gom",
        BlankOptions::new().with_low_resource_indic_morph_options(
            IndicLowResourceMorphOptions::new()
                .with_user_stem_lexicon_path(&gom_tsv)
                .with_limits(SegmenterLimits::new().with_max_resource_bytes(8)),
        ),
    ) {
        Ok(_) => panic!("expected InvalidInput on max_resource_bytes overflow"),
        Err(e) => e,
    };
    assert!(matches!(byte_cap_err, SpacyError::InvalidInput(_)));

    let _ = fs::remove_file(&gom_tsv);
    let missing_err = match blank_with_options(
        "gom",
        BlankOptions::new().with_low_resource_indic_morph_options(
            IndicLowResourceMorphOptions::new().with_user_stem_lexicon_path(&gom_tsv),
        ),
    ) {
        Ok(_) => panic!("expected Io error for missing external stem lexicon"),
        Err(e) => e,
    };
    assert!(matches!(missing_err, SpacyError::Io(_)));

    // Indo-Aryan RTL (`sd` / `snd`):
    let sd_nlp = blank_with_options(
        "snd",
        BlankOptions::new().with_low_resource_indic_morph_options(
            IndicLowResourceMorphOptions::new().with_extra_stems(["ڪتاب\tڪتاب\tNOUN"]),
        ),
    )
    .unwrap();
    let sd_doc = sd_nlp.call("ڪتابن ۾۔").unwrap();
    assert_eq!(sd_doc.text(), "ڪتابن ۾۔");
    assert_eq!(sd_doc.get(0).unwrap().lemma_().unwrap().as_ref(), "ڪتاب");
    assert!(
        sd_doc
            .get(0)
            .unwrap()
            .morph()
            .unwrap()
            .to_string()
            .contains("Number=Plur")
    );

    // 4. Family 2 — Tibeto-Burman (`brx` Devanagari and `mni` Meetei Mayek):
    let brx_nlp = blank_with_options(
        "brx",
        BlankOptions::new().with_low_resource_indic_morph_options(
            IndicLowResourceMorphOptions::new().with_extra_stems(["बिजाब\tबिजाब\tNOUN"]),
        ),
    )
    .unwrap();
    let brx_doc = brx_nlp.call("बिजाबफोरखौ मिथिगौ।").unwrap();
    assert_eq!(brx_doc.text(), "बिजाबफोरखौ मिथिगौ।");
    assert_eq!(brx_doc.get(0).unwrap().text(), "बिजाबफोरखौ");
    assert_eq!(brx_doc.get(0).unwrap().lemma_().unwrap().as_ref(), "बिजाब");
    let brx_morph = brx_doc.get(0).unwrap().morph().unwrap().to_string();
    assert!(brx_morph.contains("Case=Acc") && brx_morph.contains("Number=Plur"));
    assert_eq!(brx_doc.get(1).unwrap().lemma_().unwrap().as_ref(), "");

    let mni_nlp = blank_with_options(
        "mni",
        BlankOptions::new().with_low_resource_indic_morph_options(
            IndicLowResourceMorphOptions::new().with_extra_stems(["ꯂꯥꯏꯔꯤꯛ\tꯂꯥꯏꯔꯤꯛ\tNOUN"]),
        ),
    )
    .unwrap();
    let mni_doc = mni_nlp.call("ꯂꯥꯏꯔꯤꯛꯁꯤꯡꯒꯤ ꯃꯃꯜ꯫").unwrap();
    assert_eq!(mni_doc.text(), "ꯂꯥꯏꯔꯤꯛꯁꯤꯡꯒꯤ ꯃꯃꯜ꯫");
    assert_eq!(mni_doc.get(0).unwrap().lemma_().unwrap().as_ref(), "ꯂꯥꯏꯔꯤꯛ");
    let mni_morph = mni_doc.get(0).unwrap().morph().unwrap().to_string();
    assert!(mni_morph.contains("Case=Gen") && mni_morph.contains("Number=Plur"));

    // 5. Family 3 — Munda (`sat` Ol Chiki plain-text external stem file):
    let sat_txt = std::env::temp_dir().join(format!("morpheme_seg_sat_stems_{pid}_{stamp}.txt"));
    fs::write(&sat_txt, "ᱚᱲᱟᱜ\nᱯᱚᱛᱚᱵ\n").unwrap();
    let sat_nlp = blank_with_options(
        "sat",
        BlankOptions::new().with_low_resource_indic_morph_options(
            IndicLowResourceMorphOptions::new().with_user_stem_lexicon_path(&sat_txt),
        ),
    )
    .unwrap();
    let _ = fs::remove_file(&sat_txt);
    let sat_doc = sat_nlp.call("ᱚᱲᱟᱜᱨᱮ ᱯᱚᱛᱚᱵᱠᱚ ᱵᱤᱨᱫᱟᱹᱜᱟᱲᱨᱮ᱾").unwrap();
    assert_eq!(sat_doc.text(), "ᱚᱲᱟᱜᱨᱮ ᱯᱚᱛᱚᱵᱠᱚ ᱵᱤᱨᱫᱟᱹᱜᱟᱲᱨᱮ᱾");
    assert_eq!(sat_doc.get(0).unwrap().lemma_().unwrap().as_ref(), "ᱚᱲᱟᱜ");
    assert!(
        sat_doc
            .get(0)
            .unwrap()
            .morph()
            .unwrap()
            .to_string()
            .contains("Case=Loc")
    );
    assert_eq!(sat_doc.get(1).unwrap().lemma_().unwrap().as_ref(), "ᱯᱚᱛᱚᱵ");
    assert!(
        sat_doc
            .get(1)
            .unwrap()
            .morph()
            .unwrap()
            .to_string()
            .contains("Number=Plur")
    );
    // Unregistered stem `ᱵᱤᱨᱫᱟᱹᱜᱟᱲ` stays untruncated:
    assert_eq!(sat_doc.get(2).unwrap().lemma_().unwrap().as_ref(), "");
}
