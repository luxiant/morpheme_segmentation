//! End-to-end `spacy-resf` pipeline integration, `DocBin` round-trip, multi-thread determinism,
//! `Token._.morphemes` extension (`E090`), and deferred (`O-1`..`O-4`) / disabled (`E048`) tests.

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
    BlankOptions, LANGUAGE_CATALOG, MorphemeRecord, SEGMENTER_TOKENIZER_FACTORY,
    SegmentationGranularity, SegmenterDocTokenizer, SegmenterLimits, blank, create_raw_segmenter,
    get_token_morphemes, language_with_segmenter, lookup_catalog_entry,
    register_morpheme_extensions, register_segmenter_languages, register_segmenter_registries,
    set_token_morphemes,
};

// DD:F-4 — Verify byte-identical multi-threaded inference and DocBin serialization across OS threads.
// DD:DQ-13 — Verify explicit Unimplemented { deferred_id } (O-1..O-4) and E048 errors without internal marker leakage.
// DD:DQ-14 — Verify Sentencizer/Matcher integration, RegistryHub registration, serializable branching, and E090.
// DD:DQ-17 — Validate offline end-to-end pipeline determinism and extension round-trips.
// DD:DQ-19 — Confirm 12 implemented Archetype A packs construct pipelines while 13 remaining packs preserve O-1.
// DD:DQ-22 — Confirm blank("en") matches upstream spacy-resf-rules en norms, stop words, and like_num flags.
// DD:DQ-23 — Validate LIKE_NUM bindings, Sentencizer, and DocBin round-trips on compiled RulePackLanguageSpec languages.
// DD:DQ-24 — Validate end-to-end Sentencizer and DocBin round-trips across all enabled Archetype A languages.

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
fn registries_deferred_o1_to_o4_and_disabled_or_unknown_e048_contracts_hold() {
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

    // Verify O-1, O-2, O-3, and O-4 deferred errors directly on representative deferred catalog entries.
    for (iso, expected_deferred) in [("pl", "O-1"), ("th", "O-2"), ("tr", "O-3"), ("ko", "O-4")] {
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
fn remaining_13_archetype_a_languages_preserve_o1_deferred_contract() {
    let remaining_o1 = [
        "pl", "cs", "sk", "hr", "sl", "ru", "uk", "bg", "mk", "lt", "el", "la", "bn",
    ];
    assert_eq!(remaining_o1.len(), 13);

    for iso in remaining_o1 {
        let entry = lookup_catalog_entry(iso).unwrap();
        assert!(
            !entry.is_implemented,
            "{iso} must remain deferred until 1-2"
        );
        assert_eq!(entry.deferred_id, "O-1");

        let direct_err = match entry.instantiate_enabled() {
            Ok(_) => panic!("expected O-1 deferred error for {iso}"),
            Err(e) => e,
        };
        assert!(matches!(
            direct_err,
            SpacyError::Unimplemented { deferred_id: "O-1" }
        ));
        assert!(!direct_err.to_string().contains("DD:"));

        let blank_err = blank(iso).unwrap_err();
        if entry.is_feature_enabled {
            assert!(matches!(
                blank_err,
                SpacyError::Unimplemented { deferred_id: "O-1" }
            ));
        } else {
            assert_eq!(blank_err.code(), Some("E048"));
        }
    }
}

#[test]
fn active_archetype_a_languages_roundtrip_sentencizer_docbin_and_like_num() {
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
}
