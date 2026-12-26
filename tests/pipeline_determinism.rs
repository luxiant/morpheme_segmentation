//! End-to-end `spacy-resf` pipeline integration, `DocBin` round-trip, multi-thread determinism,
//! `Token._.morphemes` extension, and deferred or feature-disabled language error tests.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::thread;

use common::DummyNormalizingSegmenter;
use spacy_core::tokens::DocBin;
use spacy_core::vocab::Vocab;
use spacy_infra::error::SpacyError;
use spacy_infra::registry::RegistryHub;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::AddPipeOptions;
use spacy_language::tokenizer::DocTokenizer;
use spacy_rules::{Matcher, TokenPattern};
use spacy_segmenters::{
    BlankOptions, EngineArchetype, LANGUAGE_CATALOG, MorphemeRecord, SEGMENTER_TOKENIZER_FACTORY,
    SegmentationGranularity, SegmenterDocTokenizer, SegmenterLimits, blank, create_language_spec,
    create_raw_segmenter, get_token_morphemes, language_with_segmenter, lookup_catalog_entry,
    register_morpheme_extensions, register_segmenter_languages, register_segmenter_registries,
    set_token_morphemes,
};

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
fn registries_deferred_o2_to_o4_and_disabled_or_unknown_e048_contracts_hold() {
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

    // Verify remaining O-2, O-3, and O-4 deferred errors directly on representative deferred catalog entries.
    for (iso, expected_deferred) in [("th", "O-2"), ("tr", "O-3"), ("ko", "O-4")] {
        let entry = lookup_catalog_entry(iso).unwrap();
        assert!(!entry.is_implemented);
        assert_eq!(entry.deferred_id, expected_deferred);
        let err = match entry.instantiate_enabled() {
            Ok(_) => panic!("expected deferred error for {iso}"),
            Err(e) => e,
        };
        assert!(
            matches!(err, SpacyError::Unimplemented { deferred_id } if deferred_id == expected_deferred),
            "expected Unimplemented({expected_deferred}), got {err:?}"
        );
        assert!(!err.to_string().contains("DD:"));
    }

    // Across the full 40-entry catalog:
    // - Disabled languages return Domain(E048).
    // - Enabled and implemented languages construct a working Language pipeline via blank().
    // - Enabled and still-deferred languages return Unimplemented(deferred_id).
    for entry in LANGUAGE_CATALOG {
        if entry.is_feature_enabled {
            assert!(lang_reg.contains(entry.lang_code));
            if entry.is_implemented {
                let nlp = blank(entry.lang_code).unwrap();
                assert_eq!(nlp.lang(), entry.lang_code);
                let doc = nlp.call("Hello, world!").unwrap();
                assert_eq!(doc.text(), "Hello, world!");
            } else {
                let blank_err = blank(entry.lang_code).unwrap_err();
                let raw_err = match create_raw_segmenter(entry.lang_code) {
                    Ok(_) => panic!("expected error while {} is deferred", entry.lang_code),
                    Err(e) => e,
                };
                assert!(!blank_err.to_string().contains("DD:"));
                assert!(!raw_err.to_string().contains("DD:"));
                assert!(matches!(
                    blank_err,
                    SpacyError::Unimplemented { deferred_id } if deferred_id == entry.deferred_id
                ));
                assert!(matches!(
                    raw_err,
                    SpacyError::Unimplemented { deferred_id } if deferred_id == entry.deferred_id
                ));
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
}

#[test]
fn all_25_archetype_a_languages_eliminate_o1_unimplemented_errors() {
    let archetype_a_entries: Vec<_> = LANGUAGE_CATALOG
        .iter()
        .filter(|e| e.archetype == EngineArchetype::ArchetypeA)
        .collect();
    assert_eq!(archetype_a_entries.len(), 25);

    for entry in archetype_a_entries {
        assert!(
            entry.is_implemented,
            "Archetype A language '{}' must be implemented",
            entry.lang_code
        );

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
        }
    }
}

#[test]
fn active_archetype_a_languages_roundtrip_sentencizer_docbin_like_num_and_is_currency() {
    for entry in LANGUAGE_CATALOG {
        if entry.is_feature_enabled && entry.is_implemented {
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
    use spacy_core::Pos;
    use spacy_segmenters::{
        MorphParadigmAnalyzer, MorphParadigmCandidate, annotate_doc_with_paradigm_analyzer,
        blank_with_options,
    };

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
    use spacy_core::Pos;
    use spacy_segmenters::{
        MorphParadigmAnalyzer, MorphParadigmCandidate, annotate_doc_with_paradigm_analyzer,
        blank_with_options,
    };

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
