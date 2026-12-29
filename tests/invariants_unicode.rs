//! Unicode boundary, normalization reverse-projection, lossless reconstruction, and input-limit tests.

mod common;

use std::sync::Arc;

use common::DummyNormalizingSegmenter;
use morpheme_segmentation::{
    EngineArchetype, LANGUAGE_CATALOG, RawSegmenter, SegmentationGranularity,
    SegmenterDocTokenizer, SegmenterLimits, blank,
};
use spacy_core::parts_of_speech::Pos;
use spacy_core::vocab::Vocab;
use spacy_infra::error::SpacyError;
use spacy_language::tokenizer::DocTokenizer;

// DD:F-3 — Verify Doc::text() == input across empty, whitespace, diacritic, ZWNJ, Jamo, fullwidth, and emoji inputs.
// DD:DQ-10 — Exercise Stage 0-4 pipeline including Cow::Borrowed fast path and Pos::Space emission.
// DD:DQ-17 — Run offline Unicode and input-bound invariant tests using a deterministic dummy normalizer.
// DD:DQ-21 — Verify lossless UTF-8 reconstruction across Western European diacritics, apostrophes, colons, and emojis.
// DD:DQ-24 — Verify Doc::text() == input and non-empty token invariants across enabled Western European languages.
// DD:DQ-29 — Verify lossless reconstruction across Greek polytonic, Latin optional enclitic splits, and Bengali NormalizedView edits.
// DD:DQ-30 — Verify Doc::text() == input and non-empty token invariants across all 25 Archetype A languages.
// DD:DQ-33 — Verify newline-chunked Archetype C languages preserve inline mixed scripts and exact original UTF-8 text.
// DD:DQ-35 — Verify Thai combining marks and char-indexed safe_mode long texts reconstruct original UTF-8 text without panics.
// DD:DQ-36 — Verify Chinese mixed Han-Latin-emoji-fullwidth-space texts reconstruct original UTF-8 text in DagDp and BiMm modes.
// DD:DQ-43 — Verify Vietnamese stacked diacritics, intra-compound single spaces, and non-ASCII spaces preserve lossless Doc::text() == input.
// DD:DQ-47 — Verify all 3 SegmentationGranularity tiers preserve Doc::text() == input and emit zero empty tokens across Archetype B.
// DD:DQ-49 — Verify Indonesian and Malay clitics, infixes, hyphenated reduplications, and apostrophes reconstruct losslessly.
// DD:DQ-50 — Verify Tagalog contractions and discontinuous -um-/-in- infixes reconstruct losslessly across all 3 granularities.
// DD:DQ-51 — Verify Persian monotonic RTL normalization, ZWNJ edits, and clitics reconstruct original UTF-8 text losslessly.
// DD:DQ-52 — Verify Urdu monotonic RTL normalization, WORDS_SPACE joins, and post-non-joiner splits reconstruct original text losslessly.
// DD:DQ-90 — Verify ScriptChunker preserves Brahmi 9-block, Ol Chiki, and Meetei Mayek U+ABEC/U+ABED combining clusters without mid-grapheme splits.
// DD:DQ-91 — Verify IndicScriptNormalizer monotonic projection, Malayalam old ZWJ chillus, Assamese ৰ/ৱ, Odia U+0B48 fix, Sindhi/Kashmiri RTL presets, and lossless orthographic_syllabify.
// DD:DQ-93 — Verify Doc::text() == input across all 7 new Indo-Aryan rule-pack languages on dandas, matras, nuktas, CRLF, and emojis.
// DD:DQ-96 — Verify atomic vowel-fusion sandhi projection emits zero empty tokens and preserves Doc::text() == input across all 3 granularities.
// DD:DQ-97 — Verify Sanskrit Devanagari ac/hal/visarga/avagraha sandhi, dandas, and numerals reconstruct losslessly across all 3 granularities.
// DD:DQ-98 — Verify Tamil pulli, Nannool reverse-punarchi, clitics, and traditional numerals ௰/௱/௲ reconstruct losslessly across all 3 granularities.
// DD:DQ-99 — Verify Malayalam archaic 9B -> 3B ZWJ chillu contractions, 10 cases, and traditional numerals ൰..൸ reconstruct losslessly across all 3 granularities.
// DD:DQ-100 — Verify Telugu and Kannada sandhi, irregular obliques, ZWNJ loanword plurals, and OOV stem guesser reconstruct losslessly across all 3 granularities.
// DD:DQ-105 — Verify sd_normalize_view and ks_normalize_view mixed-script monotonic reverse projection and dual-script RTL Doc::text() == input invariants.
// DD:DQ-106 — Verify Ol Chiki (sat) modifier marks and Mucaad punctuation and Meetei Mayek (mni) Lum/Apun Iyek and Cheikhei reconstruct losslessly with zero empty tokens.
// DD:DQ-107 — Verify Konkani (gom), Maithili (mai), Dogri (doi), and Bodo (brx, glottal-stop apostrophes) reconstruct losslessly across emojis, CRLF, and consecutive spaces.

#[test]
fn empty_and_whitespace_only_inputs_preserve_exact_text() {
    let vocab = Arc::new(Vocab::new());
    let tokenizer = SegmenterDocTokenizer::new(vocab, Arc::new(DummyNormalizingSegmenter));

    let empty_doc = tokenizer.tokenize("").unwrap();
    assert_eq!(empty_doc.len(), 0);
    assert_eq!(empty_doc.text(), "");

    for ws in [" ", "  ", "\t", "\r\n", "\u{3000}", " \t\r\n\u{3000}"] {
        let doc = tokenizer.tokenize(ws).unwrap();
        assert_eq!(doc.text(), ws, "failed lossless reconstruction for {ws:?}");
        assert!(!doc.is_empty());
        for tok in doc.iter() {
            assert!(!tok.text().is_empty());
            assert_eq!(tok.pos(), Pos::Space);
        }
    }
}

#[test]
fn unmodified_text_takes_zero_copy_cow_borrowed_fast_path() {
    let seg = DummyNormalizingSegmenter;
    let view = seg.normalize("Plain ASCII and 한글 음절").unwrap();
    assert!(!view.is_modified());
    assert!(view.edits().is_empty());
}

#[test]
fn normalizing_segmenter_preserves_original_text_across_all_four_edit_classes_and_emojis() {
    let vocab = Arc::new(Vocab::new());
    let tokenizer = SegmenterDocTokenizer::new(vocab, Arc::new(DummyNormalizingSegmenter));

    let cases = [
        // Arabic combining harakat (mid-word, word-final, and leading combining mark)
        "السَّلَامُ عَلَيْكُمْ!",
        "\u{064E}كِتَابٌ جَدِيدٌ",
        // Korean repeated expressive Jamo contraction
        "ㅋㅋㅋㅋ 안녕하세요 ㅎㅎㅎㅎㅎ ㅠㅠㅠ",
        // Persian ZWNJ intra-word boundary substitution
        "می\u{200C}روم به کتاب\u{200C}خانه.",
        // Japanese fullwidth alphanumeric folding + ideographic space (\u{3000})
        "東京\u{3000}２０２６ＡＩテスト完了!",
        // Mixed multilingual + multi-scalar ZWJ family and flag emojis + CRLF/tab whitespace
        "👨‍👩‍👧‍👦 🦀 السَّلَامُ می\u{200C}روم ㅋㅋㅋㅋ ＡＢＣ１２３\r\n\t끝?!",
    ];

    for input in cases {
        let doc = tokenizer.tokenize(input).unwrap();
        assert_eq!(
            doc.text(),
            input,
            "Doc::text() mismatch on input: {input:?}"
        );
        for tok in doc.iter() {
            assert!(
                !tok.text().is_empty(),
                "token text must never be empty (E031 invariant)"
            );
        }
    }

    // Verify normalized form and lemma on contracted Korean Jamo and folded fullwidth tokens.
    let ko_doc = tokenizer.tokenize("ㅋㅋㅋㅋ 반갑습니다").unwrap();
    assert_eq!(ko_doc.get(0).unwrap().text(), "ㅋㅋㅋㅋ");
    assert_eq!(ko_doc.get(0).unwrap().lemma_().unwrap().as_ref(), "ㅋㅋ");
    assert_eq!(ko_doc.get(0).unwrap().norm_().unwrap().as_ref(), "ㅋㅋ");

    let fw_doc = tokenizer.tokenize("ＡＩ ２０２６").unwrap();
    assert_eq!(fw_doc.get(0).unwrap().text(), "ＡＩ");
    assert_eq!(fw_doc.get(0).unwrap().lemma_().unwrap().as_ref(), "ai");
    assert_eq!(fw_doc.get(1).unwrap().text(), "２０２６");
    assert_eq!(fw_doc.get(1).unwrap().lemma_().unwrap().as_ref(), "2026");
    assert_eq!(fw_doc.get(1).unwrap().pos(), Pos::Num);
}

#[test]
fn exceeding_max_input_bytes_by_one_returns_invalid_input_error() {
    let vocab = Arc::new(Vocab::new());
    let limits = SegmenterLimits::new().with_max_input_bytes(16);
    let tokenizer = SegmenterDocTokenizer::with_options(
        vocab,
        Arc::new(DummyNormalizingSegmenter),
        SegmentationGranularity::WordWithMorph,
        limits,
        true,
    );

    let exact = "0123456789abcdef";
    assert_eq!(exact.len(), 16);
    assert_eq!(tokenizer.tokenize(exact).unwrap().text(), exact);

    let over_by_one = "0123456789abcdefg";
    assert_eq!(over_by_one.len(), 17);
    let err = tokenizer.tokenize(over_by_one).unwrap_err();
    assert!(matches!(err, SpacyError::InvalidInput(_)));
    assert!(!err.to_string().contains("DD:"));
}

#[test]
fn enabled_archetype_a_languages_preserve_lossless_unicode_text_and_non_empty_tokens() {
    let inputs = [
        "",
        " ",
        "   \t\r\n  ",
        "   Leading and   consecutive\nnewlines\tand\u{3000}ideographic spaces.  ",
        "«L'home d'aujourd'hui» — 20°C, 25%, col·legi, ș.a.m.d., Ärzt:in, 13. mai, EU:s 🦀👨‍👩‍👧‍👦\r\n\tfin!",
        "Рекоменду\u{0301}я и. о. т. д. яйца\u{0300} 100%; BTC-jev 10. decembra, žemiausią n-tosios ?!",
        "μῆνιν ἄειδε, θεά, Πηληϊάδεω Ἀχιλῆος· 500χλμ. Senatus populusque Romanus nobiscum Kal. Ian.",
        "ডঃ খালেদ বললেন ঢাকায় ৩৫ ডিগ্রি সে.। কাঁঠাল-এর ৩*৩=৬?",
        "डॉ. शर्मा उ॰प्र॰ गए। છે. ਡਾ. ਸਿੰਘ ਪੰਜਾਬ 'ਚ ੧੦ ਕਿ.ਮੀ. ਤੁਰੇ॥ ଡଃ. ମହାନ୍ତି ଓ ড° শইকীয়া वि.सं. २०८०!\r\n",
        "ڊاڪٽر. سومرو ڪتاب ۽ اسڪول ۾ ١٢۔ کٲشُر سٟتؠ مَنٛز؟ ᱥᱟᱱᱛᱟᱲᱤ ᱢᱮᱱᱟᱜᱼᱟ᱾ ꯃꯤꯇꯩꯂꯣꯟ ꯈ꯭ꯋꯥꯏ ꯀ\u{ABEC}ꯂ\u{ABED}ꯃ꯫ बर' न'आव द', कु'न!\r\n\t🦀",
    ];

    for entry in LANGUAGE_CATALOG {
        if entry.is_feature_enabled && entry.is_implemented {
            if matches!(
                entry.archetype,
                EngineArchetype::ArchetypeB
                    | EngineArchetype::ArchetypeC
                    | EngineArchetype::ArchetypeD
            ) && !cfg!(feature = "bundled-dicts")
            {
                assert!(blank(entry.lang_code).is_err());
                continue;
            }
            let nlp = blank(entry.lang_code).unwrap();
            for input in inputs {
                let doc = nlp.call(input).unwrap();
                assert_eq!(
                    doc.text(),
                    input,
                    "lossless text mismatch for '{}' on {input:?}",
                    entry.lang_code
                );
                for tok in doc.iter() {
                    assert!(
                        !tok.text().is_empty(),
                        "empty token emitted for '{}' on {input:?}",
                        entry.lang_code
                    );
                }
            }
        }
    }
}

#[cfg(feature = "lang-la")]
#[test]
fn latin_optional_enclitic_segmentation_preserves_lossless_doc_and_protects_exceptions() {
    use morpheme_segmentation::{
        LatinEncliticOptions, NormalizedView, build_lossless_doc, segment_latin_enclitic_spans,
        split_latin_enclitic,
    };

    // Baseline spaCy Latin pipeline keeps enclitics attached while splitting -cum contractions.
    let nlp = blank("la").unwrap();
    let baseline_input = "Senatus populusque Romanus nobiscum.";
    let baseline_doc = nlp.call(baseline_input).unwrap();
    assert_eq!(baseline_doc.text(), baseline_input);
    let baseline_tokens: Vec<&str> = baseline_doc.iter().map(|t| t.text()).collect();
    assert_eq!(
        baseline_tokens,
        vec!["Senatus", "populusque", "Romanus", "nobis", "cum", "."]
    );

    // Optional clean-room enclitic splitter splits -que/-ne/-ve and protects exception forms.
    let opts = LatinEncliticOptions::new().with_extra_exception("Galliaque");
    assert_eq!(
        split_latin_enclitic("populusque", &opts),
        Some(("populus", "que"))
    );
    assert_eq!(
        split_latin_enclitic("POPVLVSQVE", &opts),
        Some(("POPVLVS", "QVE"))
    );
    assert_eq!(
        split_latin_enclitic("videsne", &opts),
        Some(("vides", "ne"))
    );
    assert_eq!(split_latin_enclitic("plusve", &opts), Some(("plus", "ve")));
    assert_eq!(split_latin_enclitic("plusue", &opts), Some(("plus", "ue")));
    assert_eq!(split_latin_enclitic("galliaqve", &opts), None);

    for protected in [
        "neque", "atque", "ATQVE", "ubique", "vbique", "itaque", "plerique", "quisque", "quaeque",
        "quodque", "undique", "utique", "vtiqve", "sine", "bene", "paene", "sane", "ve", "VE",
        "ue",
    ] {
        assert_eq!(
            split_latin_enclitic(protected, &opts),
            None,
            "expected {protected} to remain unsplit"
        );
    }

    let raw = "  Senatus populusque Romanus,\r\n\tatque ubique videsne plusve?! ";
    let view = NormalizedView::identity(raw);
    let spans = segment_latin_enclitic_spans(&view, &opts, &SegmenterLimits::default()).unwrap();
    let doc = build_lossless_doc(Arc::new(Vocab::new()), raw, &spans).unwrap();
    assert_eq!(doc.text(), raw);
    for tok in doc.iter() {
        assert!(!tok.text().is_empty());
    }
}

#[cfg(feature = "lang-bn")]
#[test]
fn bengali_normalize_view_projects_abugida_edits_to_lossless_doc_without_moses_expansion() {
    use morpheme_segmentation::{
        BengaliNormalizeOptions, RawMorphemeSpan, bn_normalize_view,
        bn_normalize_view_with_options, build_lossless_doc,
    };

    let limits = SegmenterLimits::default();

    // Unmodified Bengali text (including em-dash '—') takes zero-allocation Cow::Borrowed fast path.
    let unmodified = "বাংলা — একটি মধুর ভাষা।";
    let fast_view = bn_normalize_view(unmodified, &limits).unwrap();
    assert!(!fast_view.is_modified());
    assert_eq!(fast_view.as_str(), unmodified);

    // Nukta decomposition, two-part dependent vowel composition, ZWNJ/ZWJ removal, NBSP folding,
    // visarga normalization, and virama normalization preserve exact lossless original text.
    let raw = "  ড়\u{200C}ঢ়\u{200D}য়\u{00A0}ক\u{09C7}\u{09BE}ক\u{09C7}\u{09D7} ড: গান|\u{09E5}\r\n";
    let view = bn_normalize_view(raw, &limits).unwrap();
    assert!(view.is_modified());
    assert_eq!(
        view.as_str(),
        "  ড\u{09BC}ঢ\u{09BC}য\u{09BC} কোকৌ ডঃ গান।॥\r\n"
    );

    let mut spans = Vec::new();
    let norm = view.as_str();
    let mut start = None;
    for (idx, ch) in norm.char_indices() {
        if ch.is_whitespace() {
            if let Some(s) = start.take() {
                spans.push(RawMorphemeSpan::new(
                    view.project_to_original(s..idx).unwrap(),
                    "BN_NORM",
                ));
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        spans.push(RawMorphemeSpan::new(
            view.project_to_original(s..norm.len()).unwrap(),
            "BN_NORM",
        ));
    }

    let doc = build_lossless_doc(Arc::new(Vocab::new()), raw, &spans).unwrap();
    assert_eq!(doc.text(), raw);
    for tok in doc.iter() {
        assert!(!tok.text().is_empty());
    }

    // Optional nukta stripping also projects back to exact original UTF-8 spans.
    let nukta_stripped = bn_normalize_view_with_options(
        raw,
        &BengaliNormalizeOptions::new().with_remove_nuktas(true),
        &limits,
    )
    .unwrap();
    assert_eq!(nukta_stripped.as_str(), "  ডঢয কোকৌ ডঃ গান।॥\r\n");
    let first_orig = nukta_stripped
        .project_to_original(2..2 + "ডঢয".len())
        .unwrap();
    assert_eq!(&raw[first_orig], "ড়\u{200C}ঢ়\u{200D}য়");
}

#[cfg(feature = "lang-th")]
#[test]
fn thai_combining_marks_and_safe_mode_long_repetitions_preserve_lossless_text() {
    use morpheme_segmentation::{BlankOptions, ThaiNewmmOptions, blank_with_options};

    let custom_words = [
        "ด้าน",
        "หน้า",
        "ด้านหน้า",
        "ผม",
        "กิน",
        "ข้าว",
        "บ้าน",
        "ใหญ่",
        "ไทย",
        "ประเทศ",
        "ประเทศไทย",
        "พิสูจน์",
        "ได้",
        "ค่ะ",
        "ก",
        "กก",
        "กา",
    ];
    let safe_nlp = blank_with_options(
        "th",
        BlankOptions::new().with_thai_options(
            ThaiNewmmOptions::new()
                .with_replace_words(custom_words)
                .with_safe_mode(true),
        ),
    )
    .unwrap();

    let tricky_inputs = [
        String::new(),
        String::from(" \t\r\n\u{3000} "),
        String::from("์ๅ่แมวเฉียบ ั่้๊๋์ ก\u{0E48}\u{0E49}\u{0E4C} 👨‍👩‍👧‍👦🦀"),
        "ด้านหน้า".repeat(220),
        "ผมกินข้าวabc 123 ที่บ้านใหญ่\u{3000}ไทย\r\n".repeat(18),
        format!("{}   {}", "ก".repeat(180), "ด้านหน้า".repeat(40)),
    ];

    for input in &tricky_inputs {
        let doc = safe_nlp.call(input).unwrap();
        assert_eq!(doc.text(), input);
        for tok in doc.iter() {
            assert!(!tok.text().is_empty());
        }
    }

    #[cfg(feature = "bundled-dicts")]
    {
        let bundled_safe = blank_with_options(
            "th",
            BlankOptions::new().with_thai_options(ThaiNewmmOptions::new().with_safe_mode(true)),
        )
        .unwrap();
        for input in &tricky_inputs {
            let doc = bundled_safe.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }
    }
}

#[cfg(feature = "lang-zh")]
#[test]
fn chinese_mixed_han_ascii_emoji_and_ideographic_spaces_preserve_lossless_text() {
    use morpheme_segmentation::{
        BlankOptions, ChineseJiebaOptions, ChineseSegmentMode, blank_with_options,
    };

    let entries = [
        ("B超", 500),
        ("检查", 1200),
        ("清华大学", 3000),
        ("研究", 1500),
        ("研究生", 1000),
        ("生命", 1600),
    ];

    for mode in [ChineseSegmentMode::DagDp, ChineseSegmentMode::BiMm] {
        let nlp = blank_with_options(
            "zh",
            BlankOptions::new().with_chinese_options(
                ChineseJiebaOptions::new()
                    .with_replace_entries(entries)
                    .with_mode(mode),
            ),
        )
        .unwrap();

        let cases = [
            "",
            "  \t\r\n\u{3000}",
            "  B超检查\u{3000}node.js 100%完成！👨‍👩‍👧‍👦🦀\r\n第二行C++与c#测试  ",
            "研究生命的起源——《红楼梦》１，２３４。５６",
        ];

        for &input in &cases {
            let doc = nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }
    }
}

#[cfg(feature = "lang-vi")]
#[test]
fn vietnamese_stacked_diacritics_compounds_and_whitespace_preserve_lossless_text() {
    use morpheme_segmentation::{
        BlankOptions, VietnameseOptions, VietnameseSegmentMode, blank_with_options,
    };

    let custom_words = [
        "đại_học",
        "quốc gia",
        "ngôn ngữ",
        "văn bản",
        "văn hoá",
        "thành phố",
        "hồ chí minh",
        "việt nam",
    ];
    let synthetic_rdr = concat!(
        "True : object.conclusion = \"NN\"\n",
        "\tobject.tag == \"B\" : object.conclusion = \"B\"\n",
        "\t\tobject.prevWord1 == \"tiếng\" and object.word == \"việt\" : object.conclusion = \"I\"\n",
    );

    let bimm_nlp = blank_with_options(
        "vi",
        BlankOptions::new().with_vietnamese_options(
            VietnameseOptions::new()
                .with_replace_words(custom_words)
                .with_mode(VietnameseSegmentMode::BiMm),
        ),
    )
    .unwrap();

    let rdr_nlp = blank_with_options(
        "vi",
        BlankOptions::new().with_vietnamese_options(
            VietnameseOptions::new()
                .with_replace_words(custom_words)
                .with_mode(VietnameseSegmentMode::Rdr)
                .with_rdr_rules_str(synthetic_rdr),
        ),
    )
    .unwrap();

    let cases = [
        "",
        "  \t\r\n\u{3000}",
        "  Nguyễn Văn Ước được học tại Đại học Quốc gia\u{3000}Thành phố Hồ Chí Minh! 👨‍👩‍👧‍👦🦀\r\n\tVăn hóa & Văn hoá  ",
        "Đây là văn  bản\tvăn\u{3000}bản và văn bản bằng tiếng Việt.",
        "Tp. Đà Nẵng ngày 27/12/2026: 1.250.000₫ (12,5%) — info@vnu.edu.vn https://vnu.edu.vn/vi.",
    ];

    for nlp in [&bimm_nlp, &rdr_nlp] {
        for &input in &cases {
            let doc = nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }
    }

    #[cfg(feature = "bundled-dicts")]
    {
        let bundled_nlp = blank("vi").unwrap();
        for &input in &cases {
            let doc = bundled_nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }
    }
}

#[cfg(feature = "lang-id")]
#[test]
fn malay_indonesian_three_granularities_preserve_lossless_text_without_empty_tokens() {
    use morpheme_segmentation::{BlankOptions, MalayIndonesianOptions, blank_with_options};

    let custom_roots = [
        "baca", "buku", "pukul", "ambil", "laku", "langgan", "kerja", "rata", "malaikat", "nikmat",
        "untung", "baik",
    ];
    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  Kupukul bukumukah? Mereka membacakannya di rumah! 👨‍👩‍👧‍👦🦀\r\n\tMalaikat-malaikat-Nya & nikmat-Ku  ",
        "(Ma'arif?) berkata kepada S.Kom. tentang buku-buku, sayur-mayur, dan Jokowi-Ahok...dia--pergi.",
        "Kinerja rerata pelangganmukah Rp1.500.000 (12,5%) pada 15 Jan. dan 20 Jul. 2026.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        let id_nlp = blank_with_options(
            "id",
            BlankOptions::new()
                .with_granularity(gran)
                .with_register_extensions(true)
                .with_malay_indonesian_options(
                    MalayIndonesianOptions::new().with_replace_roots(custom_roots),
                ),
        )
        .unwrap();

        for &input in &cases {
            let doc = id_nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }

        #[cfg(feature = "lang-ms")]
        {
            let ms_nlp = blank_with_options(
                "ms",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true)
                    .with_malay_indonesian_options(
                        MalayIndonesianOptions::new_malay().with_replace_roots(custom_roots),
                    ),
            )
            .unwrap();
            for &input in &cases {
                let doc = ms_nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

#[cfg(feature = "lang-tl")]
#[test]
fn tagalog_discontinuous_infixes_and_contractions_preserve_lossless_text_across_all_granularities()
{
    use morpheme_segmentation::{BlankOptions, TagalogAffixOptions, blank_with_options};

    let custom_roots = [
        "bili", "sulat", "basa", "kain", "aral", "linis", "tanong", "bayad", "tulong", "kahoy",
        "puno", "araw", "ibig", "nood",
    ];
    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  Tayo'y bumili at bumibili sa'yo! Ano'ng sinulat at sinulatan niya? 👨‍👩‍👧‍👦🦀\r\n\tPapa'no 'di mag-aaral  ",
        "Isa'y naglilinis, baya'y mangahoy, siya'y mamumuno, at nawa'y araw-araw bayaran ang tulungan.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        let nlp = blank_with_options(
            "tl",
            BlankOptions::new()
                .with_granularity(gran)
                .with_register_extensions(true)
                .with_tagalog_options(TagalogAffixOptions::new().with_replace_roots(custom_roots)),
        )
        .unwrap();

        for &input in &cases {
            let doc = nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }

        // Discontinuous infix `-um-` (`bumili`) never shatters into empty or inverted spans even in MorphemeSplit.
        let inf_doc = nlp.call("bumili sinulatan").unwrap();
        assert_eq!(inf_doc.text(), "bumili sinulatan");
        assert_eq!(inf_doc.get(0).unwrap().text(), "bumili");
        if gran == SegmentationGranularity::MorphemeSplit {
            assert_eq!(inf_doc.get(1).unwrap().text(), "sinulat");
            assert_eq!(inf_doc.get(2).unwrap().text(), "an");
        }
    }
}

#[cfg(feature = "lang-fa")]
#[test]
fn persian_rtl_monotonic_edits_zwnj_and_clitics_preserve_lossless_text_across_all_granularities() {
    use morpheme_segmentation::{
        BlankOptions, PersianHazmOptions, PersianHazmSegmenter, blank_with_options,
    };

    let seg = PersianHazmSegmenter::with_options(
        PersianHazmOptions::new()
            .with_replace_words(["کتاب", "پدر", "خانه", "جدید", "بزرگ", "اینجا", "خوب"])
            .with_replace_verbs(["رفت#رو", "دید#بین", "نوشت#نویس"]),
    )
    .unwrap();

    // Clean Persian text with already-canonical ZWNJ takes the zero-copy Cow::Borrowed fast path.
    let clean = "کتاب\u{200C}های پدرم روی میز است.";
    let clean_view = seg.normalize(clean).unwrap();
    assert!(!clean_view.is_modified());

    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  من به دانشگاه می\u{200C}روم و میروم! او كِتَابٌ جَدِيدٌ و ۱۲کتاب خرید. 👨‍👩‍👧‍👦🦀\r\n\tکتابهای پدرم و خانه\u{200C}ام خوبست؟  ",
        "«پردازش زبان طبیعی» — در سال ۱۴۰۵ ه.ش و ۵۰۰ ق.م و قرن پنجم .ق بررسی شد.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        let nlp = blank_with_options(
            "fa",
            BlankOptions::new()
                .with_granularity(gran)
                .with_register_extensions(true)
                .with_persian_options(
                    PersianHazmOptions::new()
                        .with_replace_words([
                            "کتاب",
                            "پدر",
                            "خانه",
                            "جدید",
                            "بزرگ",
                            "اینجا",
                            "خوب",
                            "دانشگاه",
                        ])
                        .with_replace_verbs(["رفت#رو", "دید#بین", "خرید#خر"]),
                ),
        )
        .unwrap();

        for &input in &cases {
            let doc = nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }
    }
}

#[cfg(feature = "lang-ur")]
#[test]
fn urdu_rtl_monotonic_edits_and_unspaced_joins_preserve_lossless_text_across_all_granularities() {
    use morpheme_segmentation::{BlankOptions, UrduOptions, UrduSegmenter, blank_with_options};

    let opts = UrduOptions::new()
        .with_replace_words([
            "پاکستان",
            "فیصد",
            "لاہور",
            "اردو",
            "خدا",
            "کتاب",
            "آزاد",
            "ہونے",
            "ہونا",
            "کھانا",
        ])
        .with_words_space_entry("کردیا", ["کر", "دیا"])
        .with_words_space_entry("جارہاہے", ["جا", "رہا", "ہے"]);

    let seg = UrduSegmenter::with_options(opts.clone()).unwrap();
    let clean = "میرا پاکستان خوبصورت ہے۔";
    let clean_view = seg.normalize(clean).unwrap();
    assert!(!clean_view.is_modified());

    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  پَاکِسْتَان میں 20فیصد اضافہ كِرديا! Aliyaنے اردوکا مطالعہ کیا۔ 👨‍👩‍👧‍👦🦀\r\n\tوہ لاہورمیں جارہاہے؟  ",
        "خدانے انسان کو علم دیا، کھانے اور ہونے کے بعد ملک آزادہے۔",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        let nlp = blank_with_options(
            "ur",
            BlankOptions::new()
                .with_granularity(gran)
                .with_register_extensions(true)
                .with_urdu_options(opts.clone()),
        )
        .unwrap();

        for &input in &cases {
            let doc = nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }
    }
}

// DD:DQ-57 — Verify lossless Doc::text() == input across all 3 granularities on Hebrew Niqqud, fused definite articles, and Gershayim acronyms.
#[cfg(feature = "lang-he")]
#[test]
fn hebrew_rtl_niqqud_fused_articles_and_gershayim_preserve_lossless_text_across_all_granularities()
{
    use morpheme_segmentation::{BlankOptions, HebrewOptions, HebrewSegmenter, blank_with_options};

    let base_opts = HebrewOptions::new()
        .with_replace_words([
            "בית",
            "הייטק",
            "מוקד",
            "ספר",
            "מדינה",
            "ילד",
            "ילדים",
            "חדש",
            "שלום",
            "קומקום",
            "עברית",
            "ישראל",
        ])
        .with_extra_possessed(["ספרנו", "ביתו"]);

    let seg = HebrewSegmenter::with_options(base_opts.clone()).unwrap();
    let clean = "הילדים קראו בבית בצה\"ל";
    let clean_view = seg.normalize(clean).unwrap();
    assert!(!clean_view.is_modified());

    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  שָׁלוֹם \u{FB4F} לָכֶם בַּבַּיִת הֶחָדָשׁ! בצה\"ל ורה\"מ בהייטק למוקד 100 👨‍👩‍👧‍👦🦀\r\n\t\"שלום\" לצ'ופצ'יק לצ׳ופצ׳יק ביום ג׳ ספרנו  ",
        "כשהמורה נכנס\u{200F} אל \u{FB31}ית הספר, התלמידים קראו את ספרנו.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        for split_poss in [false, true] {
            let nlp = blank_with_options(
                "he",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true)
                    .with_hebrew_options(
                        base_opts.clone().with_split_possessive_suffixes(split_poss),
                    ),
            )
            .unwrap();

            for &input in &cases {
                let doc = nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

// DD:DQ-58 — Verify lossless Doc::text() == input across all 3 granularities on Arabic Tashkeel, Tatweel abbreviations, لل- fusion, and 14كم units.
#[cfg(feature = "lang-ar")]
#[test]
fn arabic_rtl_tashkeel_tatweel_lil_fusion_and_units_preserve_lossless_text_across_all_granularities()
 {
    use morpheme_segmentation::{ArabicOptions, ArabicSegmenter, BlankOptions, blank_with_options};

    let base_opts = ArabicOptions::new().with_replace_stems([
        ("كتاب", "كتاب"),
        ("مدرسة", "مدرسة"),
        ("جامعة", "جامعة"),
        ("كم", "كم"),
        ("أنا", "أنا"),
        ("سلام", "سلام"),
    ]);

    let seg = ArabicSegmenter::with_options(base_opts.clone()).unwrap();
    let clean = "أنا في المدرسة للكتاب";
    let clean_view = seg.normalize(clean).unwrap();
    assert!(!clean_view.is_modified());

    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  السَّلَامُ \u{FEFB} كِتـَابُهُمْ للكتاب 14كم سنة ١٤٤٥ .هـ و ٣٨٢ ق.م اهـ! 👨‍👩‍👧‍👦🦀\r\n\tفي الشـ و الظـ تفاصيل أيضـ ص.ب 1250  ",
        "وقد نجح ليكون بذلك في جامعتها وبها.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        for split_def in [false, true] {
            let nlp = blank_with_options(
                "ar",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true)
                    .with_arabic_options(base_opts.clone().with_split_definite_article(split_def)),
            )
            .unwrap();

            for &input in &cases {
                let doc = nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

// DD:DQ-63 — Verify lossless Doc::text() == input across all 3 granularities on Turkish İ/ı casing, apostrophe inflections, and numerals.
#[cfg(feature = "lang-tr")]
#[test]
fn turkish_dotted_i_apostrophes_and_morphophonemics_preserve_lossless_text_across_all_granularities()
 {
    use morpheme_segmentation::{BlankOptions, TurkishOptions, blank_with_options};

    let base_opts = TurkishOptions::new().with_replace_dict_lines([
        "İstanbul [P:Noun,Prop]",
        "Ankara [P:Noun,Prop]",
        "kitap [P:Noun]",
        "burun [P:Noun; A:LastVowelDrop]",
        "şehir [P:Noun; A:LastVowelDrop]",
        "hak [P:Noun; A:Doubling,NoVoicing]",
        "zeytinyağı [P:Noun; A:CompoundP3sg; Roots:zeytin-yağ]",
        "incelemek [P:Verb]",
        "kullanmak [P:Verb]",
        "bulmak [P:Verb]",
    ]);

    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  İSTANBUL'DAN ve Ank.'da 1914'teki AB kararını Dr.la & A.B.D.'de inceledi! 👨‍👩‍👧‍👦🦀\r\n\t-4ten +6ya 9’daki 2-3-1987 3-B  ",
        "Kitabımız burnu şehrin hakkı zeytinyağları kullanılmıyordu bulamadım https://www.duygu.com.tr'dan.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        for split_apos in [false, true] {
            let nlp = blank_with_options(
                "tr",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true)
                    .with_turkish_options(base_opts.clone().with_split_apostrophe_case(split_apos)),
            )
            .unwrap();

            for &input in &cases {
                let doc = nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

// DD:DQ-64 — Verify lossless Doc::text() == input across all 3 granularities on Finnish gradation, enclitic particles, contractions, and colon inflections.
#[cfg(feature = "lang-fi")]
#[test]
fn finnish_gradation_enclitics_contractions_and_colons_preserve_lossless_text_across_all_granularities()
 {
    use morpheme_segmentation::{BlankOptions, FinnishOptions, blank_with_options};

    let base_opts = FinnishOptions::new().with_replace_dict_lines([
        "talo\ts\t1",
        "katu\ts\t1*F",
        "käsi\ts\t27",
        "kirja\ts\t9",
        "kauppa\ts\t9*B",
        "tulla\tv\t67",
        "päättää\tv\t53*C",
    ]);

    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  Päätimme ettemme tule! Talokin, talossani ja kadulla onko kirjoja? 👨‍👩‍👧‍👦🦀\r\n\tVTT:ssa EU:n n:o 14:s 1700-luvulle taide-elokuva  ",
        "Miksei ja vaikkeivat käy kirjakaupassa ennen v:ta 2026, esim. klo 15.30.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        for split_enc in [true, false] {
            let nlp = blank_with_options(
                "fi",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true)
                    .with_finnish_options(
                        base_opts.clone().with_split_enclitic_particles(split_enc),
                    ),
            )
            .unwrap();

            for &input in &cases {
                let doc = nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

// DD:DQ-65 — Verify lossless Doc::text() == input across all 3 granularities on Hungarian vowel lengthening, digraph assimilation, -e clitics, and temperatures.
#[cfg(feature = "lang-hu")]
#[test]
fn hungarian_lengthening_assimilation_e_clitic_and_degrees_preserve_lossless_text_across_all_granularities()
 {
    use morpheme_segmentation::{BlankOptions, HungarianOptions, blank_with_options};

    let base_opts = HungarianOptions::new()
        .with_replace_words([
            "alma", "zene", "kéz", "busz", "király", "tud", "lakik", "ló", "bokor",
        ])
        .with_oblique_stem("lov", "ló")
        .with_oblique_stem("bokr", "bokor")
        .with_direct_form("tudod", "tud");

    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  Tudod-e, hogy almával, kézzel, busszal és királlyal jöttek? 👨‍👩‍👧‍👦🦀\r\n\tLakik-e vs Lakik-elem és (lakik)-e!  ",
        "2026-ban a 99° és 99°-ben, 100°C-ben, 100°C. meg 20 °C. valamint -0,99%-ben és 5$-ban.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        for split_q in [true, false] {
            let nlp = blank_with_options(
                "hu",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true)
                    .with_hungarian_options(
                        base_opts.clone().with_split_interrogative_clitic(split_q),
                    ),
            )
            .unwrap();

            for &input in &cases {
                let doc = nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

// DD:DQ-69 — Verify atomic UTF-8 reverse projection on single-codepoint colloquial Korean fusions without empty tokens.
// DD:DQ-70 — Verify lossless Doc::text() == input across all 3 granularities on Korean colloquial text, Hanja, fullwidth spaces, and emojis.
#[cfg(feature = "lang-ko")]
#[test]
fn korean_colloquial_fusions_and_mixed_scripts_preserve_lossless_text_across_all_granularities() {
    use morpheme_segmentation::{BlankOptions, KoreanOptions, blank_with_options};

    let custom_opts = KoreanOptions::new().with_extra_nouns(["뇬뇨", "츄쵸", "서울", "타워"]);
    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  입니닼ㅋㅋㅋㅋ 오노딘가 땡큐우우우우우! 👨‍👩‍👧‍👦🦀\r\n\t부(富)는 1982~1983\u{3000}서울  ",
        "안됔ㅋㅋㅋㅋ 무의식중에 손들어버려섴ㅋㅋㅋㅋ 머구뮤ㅠㅠ 가쟝 용기있는 사람이 머굼 되는거즤?",
        "『9시 반의 당구』, 사과·배·복숭아… mechanickim@openkoreantext.org @nlpenguin #이쁜자전거 $twtr",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        let nlp = blank_with_options(
            "ko",
            BlankOptions::new()
                .with_granularity(gran)
                .with_register_extensions(true)
                .with_korean_options(custom_opts.clone()),
        )
        .unwrap();

        for &input in &cases {
            let doc = nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }

        #[cfg(feature = "bundled-dicts")]
        {
            let bundled_nlp = blank_with_options(
                "ko",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true),
            )
            .unwrap();
            for &input in &cases {
                let doc = bundled_nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

// DD:DQ-76 — Verify Japanese 3-stage monotonic Sudachi normalization, 50+ whitespace-creating NFKC codepoint guards, prolonged marks, and yomigana masking preserve lossless text.
// DD:DQ-78 — Verify Japanese SplitMode::{A, B, C} (3-tier SegmentationGranularity) lossless UTF-8 projection without empty tokens.
#[cfg(feature = "lang-ja")]
#[test]
fn japanese_nfkc_whitespace_guards_yomigana_and_split_modes_preserve_lossless_text() {
    use morpheme_segmentation::{
        BlankOptions, JapaneseOptions, JapaneseUserEntry, blank_with_options,
    };

    // Every single Unicode scalar whose compatibility decomposition starts with or introduces
    // whitespace (`U+00A8 ¨`, `U+00AF ¯`, `U+00B4 ´`, `U+00B8 ¸`, `U+02D8`..`U+02DD`,
    // `U+037A ͺ`, `U+0384`..`U+0385`, `U+1FBD`..`U+1FFE`, `U+2017 ‗`, `U+203E ‾`,
    // `U+309B ゛`, `U+309C ゜`, `U+FBB2`..`U+FBC1`, `U+FDFA ﷺ`, `U+FDFB ﷻ`,
    // `U+FE70`..`U+FE7E`, `U+FF3E ＾`, `U+FF40 ｀`, `U+FFE3 ￣`) must remain non-whitespace.
    let ws_expanding_guard_sample = concat!(
        "東京¨タワー¯近く´¸˘˙˚˛˜˝ͺ΄΅",
        "᾽῾῀῁῍῎῏῝῞῟῭΅´῾‗‾゛゜",
        "﮲﮳﮴﮵﮶﮷﮸﮹﮺﮻ﯼﯽﯾﯿ﯀﯁ﷺﷻ",
        "ﹰﹱﹲﹴﹶﹷﹻﹼﹽﹾ＾｀￣完"
    );

    let custom_opts = JapaneseOptions::new().with_extra_entries([
        JapaneseUserEntry::proper_noun("東京"),
        JapaneseUserEntry::noun("タワー"),
        JapaneseUserEntry::proper_noun("徳島"),
        JapaneseUserEntry::noun("選挙"),
        JapaneseUserEntry::noun("管理"),
        JapaneseUserEntry::noun("委員"),
        JapaneseUserEntry::noun("会"),
    ]);

    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  ㈱東京\u{3000}タワー… 徳島(とくしま)に行(い)く! 👨‍👩‍👧‍👦🦀\r\n\t徳島（とくしま） エーービ〜〜〜シ〰〰  ",
        "選挙管理委員会と客室乗務員、二千二十六年四月100万円、アイウエオとァイウ。",
        ws_expanding_guard_sample,
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        for ignore_yomi in [true, false] {
            let nlp = blank_with_options(
                "ja",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true)
                    .with_japanese_options(custom_opts.clone().with_ignore_yomigana(ignore_yomi)),
            )
            .unwrap();

            for &input in &cases {
                let doc = nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
            let guard_doc = nlp.call(ws_expanding_guard_sample).unwrap();
            assert!(
                guard_doc.iter().all(|t| !t.is_space()),
                "NFKC whitespace-expanding codepoints must never emit Pos::Space tokens"
            );

            #[cfg(feature = "bundled-dicts")]
            {
                let bundled_nlp = blank_with_options(
                    "ja",
                    BlankOptions::new()
                        .with_granularity(gran)
                        .with_register_extensions(true)
                        .with_japanese_options(
                            JapaneseOptions::new().with_ignore_yomigana(ignore_yomi),
                        ),
                )
                .unwrap();
                for &input in &cases {
                    let doc = bundled_nlp.call(input).unwrap();
                    assert_eq!(doc.text(), input);
                    for tok in doc.iter() {
                        assert!(!tok.text().is_empty());
                    }
                }
                let bundled_guard = bundled_nlp.call(ws_expanding_guard_sample).unwrap();
                assert!(bundled_guard.iter().all(|t| !t.is_space()));
            }
        }
    }
}

// DD:DQ-69 — Stress-test deterministic oversized single-line splitting across max_lattice_edges_per_chunk on Korean and Japanese inputs.
// DD:DQ-79 — Verify Korean (ko) and Japanese (ja) oversized multi-sentence single-line inputs preserve Doc::text() == input without panic or E031.
#[cfg(all(
    any(feature = "lang-ko", feature = "lang-ja"),
    feature = "bundled-dicts"
))]
#[test]
fn korean_and_japanese_oversized_single_line_stress_splits_deterministically_within_lattice_edge_bounds()
 {
    use morpheme_segmentation::{BlankOptions, SegmenterLimits, blank_with_options};

    // Tight lattice edge ceiling (`1024`) forces `split_oversized_line_ranges` to subdivide
    // multi-kilobyte single-line inputs at deterministic sentence/clause boundaries without
    // hitting `max_lattice_edges_per_chunk` or producing empty tokens.
    let tight_limits = SegmenterLimits::new().with_max_lattice_edges_per_chunk(1024);

    #[cfg(feature = "lang-ko")]
    {
        let ko_unit = "서울 타워 근처에 살고 있는 연구원들이 아름다운 강아지와 공원을 걸었다가 노래를 불러 입니닼ㅋㅋㅋㅋ! ";
        let ko_oversized: String = std::iter::repeat_n(ko_unit, 80).collect();
        assert!(ko_oversized.len() > 8_192 && !ko_oversized.contains('\n'));

        for gran in [
            SegmentationGranularity::MorphemeSplit,
            SegmentationGranularity::CliticSplit,
            SegmentationGranularity::WordWithMorph,
        ] {
            let ko_nlp = blank_with_options(
                "ko",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_limits(tight_limits)
                    .with_register_extensions(true),
            )
            .unwrap();
            let doc1 = ko_nlp.call(&ko_oversized).unwrap();
            let doc2 = ko_nlp.call(&ko_oversized).unwrap();
            assert_eq!(doc1.text(), ko_oversized);
            assert_eq!(doc1.len(), doc2.len());
            for (t1, t2) in doc1.iter().zip(doc2.iter()) {
                assert!(!t1.text().is_empty());
                assert_eq!(t1.text(), t2.text());
            }
        }
    }

    #[cfg(feature = "lang-ja")]
    {
        let ja_unit = "東京タワーの近くに住んでいる選挙管理委員会の研究員が二千二十六年四月に100万円で徳島(とくしま)に行く電車に乗りました。";
        let ja_oversized: String = std::iter::repeat_n(ja_unit, 80).collect();
        assert!(ja_oversized.len() > 9_000 && !ja_oversized.contains('\n'));

        for gran in [
            SegmentationGranularity::MorphemeSplit,
            SegmentationGranularity::CliticSplit,
            SegmentationGranularity::WordWithMorph,
        ] {
            let ja_nlp = blank_with_options(
                "ja",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_limits(tight_limits)
                    .with_register_extensions(true),
            )
            .unwrap();
            let doc1 = ja_nlp.call(&ja_oversized).unwrap();
            let doc2 = ja_nlp.call(&ja_oversized).unwrap();
            assert_eq!(doc1.text(), ja_oversized);
            assert_eq!(doc1.len(), doc2.len());
            for (t1, t2) in doc1.iter().zip(doc2.iter()) {
                assert!(!t1.text().is_empty());
                assert_eq!(t1.text(), t2.text());
            }
        }
    }
}

#[test]
fn indic_multiscript_normalizer_syllabifier_chunker_and_indo_aryan_packs_preserve_lossless_unicode()
{
    use morpheme_segmentation::{
        IndicNasalMode, IndicNormOptions, IndicScript, RawMorphemeSpan, ScriptChunker, ScriptGroup,
        build_lossless_doc, indic_normalize_view, orthographic_syllabify,
    };

    // 1. Malayalam old 3-codepoint ZWJ chillus (9B -> 3B) contract BEFORE ZWJ removal.
    let ml_raw = "ണ\u{0D4D}\u{200D} ന\u{0D4D}\u{200D} ര\u{0D4D}\u{200D} ല\u{0D4D}\u{200D} ള\u{0D4D}\u{200D} ക\u{0D4D}\u{200D}";
    let ml_view = indic_normalize_view(ml_raw, IndicScript::Malayalam, &IndicNormOptions::new());
    assert!(ml_view.is_modified());
    assert_eq!(ml_view.as_str(), "ൺ ൻ ർ ൽ ൾ ൿ");
    assert_eq!(
        ml_view.project_to_original(0.."ൺ".len()).unwrap(),
        0.."ണ\u{0D4D}\u{200D}".len()
    );

    // 2. Odia two-part dependent AI (\u{0B47}\u{0B56} -> \u{0B48} `ୈ`) and default U+0B35 preservation.
    let or_raw = "କ\u{0B47}\u{0B56}ଳାସ \u{0B35}ନ";
    let or_view = indic_normalize_view(or_raw, IndicScript::Odia, &IndicNormOptions::new());
    assert_eq!(or_view.as_str(), "କୈଳାସ \u{0B35}ନ");
    let or_canon_va = indic_normalize_view(
        or_raw,
        IndicScript::Odia,
        &IndicNormOptions::new().with_canonicalize_oriya_va(true),
    );
    assert_eq!(or_canon_va.as_str(), "କୈଳାସ ବନ");

    // 3. Assamese preserves ৰ (U+09F0) and ৱ (U+09F1) by default without folding to Bengali র/ব.
    let as_clean = "অসমীয়া ভাষা আৰু গুৱাহাটী — সুন্দৰ।";
    let as_fast = indic_normalize_view(as_clean, IndicScript::Assamese, &IndicNormOptions::new());
    assert!(!as_fast.is_modified());
    assert!(as_fast.as_str().contains('\u{09F0}'));
    assert!(as_fast.as_str().contains('\u{09F1}'));

    // 4. Sindhi (U+06AA Swash Kaf vs U+06A9 Keheh) and Kashmiri (U+0620, U+065F) RTL phoneme preservation.
    let sd_raw = "سنڌي \u{06AA}تاب \u{06A9}تاب\u{200C}";
    let sd_view = indic_normalize_view(sd_raw, IndicScript::SindhiArabic, &IndicNormOptions::new());
    assert!(sd_view.as_str().contains('\u{06AA}'));
    assert!(sd_view.as_str().contains('\u{06A9}'));

    let ks_raw = "کٲشُر زَبان \u{0620}\u{065F}\u{200D}";
    let ks_view = indic_normalize_view(
        ks_raw,
        IndicScript::KashmiriArabic,
        &IndicNormOptions::new(),
    );
    assert!(ks_view.as_str().contains('\u{0620}'));
    assert!(ks_view.as_str().contains('\u{065F}'));

    // 5. ScriptChunker keeps Meetei Mayek U+ABEC/U+ABED, Ol Chiki, Brahmi combining marks, and ZWNJ/ZWJ attached.
    let multiscript = "नमस्ते\u{200D}त्र ᱚᱞ ᱪᱤᱠᱤ᱾ ꯃꯤꯇꯩ\u{ABEC} ꯃꯌꯦꯛ\u{ABED}꯫ ગુજરાતી છે.";
    assert_eq!(ScriptChunker::classify_char('न'), ScriptGroup::Devanagari);
    assert_eq!(ScriptChunker::classify_char('ᱚ'), ScriptGroup::OlChiki);
    assert_eq!(ScriptChunker::classify_char('ꯃ'), ScriptGroup::MeeteiMayek);
    assert_eq!(ScriptChunker::classify_char('ગ'), ScriptGroup::Gujarati);
    let chunks = ScriptChunker::new().chunk(multiscript);
    assert!(chunks.len() >= 4);
    let mut cursor = 0usize;
    for range in &chunks {
        assert_eq!(range.start, cursor);
        assert!(multiscript.is_char_boundary(range.end));
        let slice = &multiscript[range.clone()];
        let first = slice.chars().next().unwrap();
        assert!(
            !matches!(first, '\u{ABEC}' | '\u{ABED}' | '\u{200C}' | '\u{200D}'),
            "combining/joiner mark split away from base cluster: {slice:?}"
        );
        cursor = range.end;
    }
    assert_eq!(cursor, multiscript.len());

    // 6. orthographic_syllabify partitions words into lossless contiguous original-byte ranges across all scripts.
    let syll_cases = [
        (IndicScript::Devanagari, "स्वतंत्रता"),
        (IndicScript::Bengali, "বিশ্ববিদ্যালয়"),
        (IndicScript::Assamese, "গুৱাহাটীৰ"),
        (IndicScript::Gurmukhi, "ਅੰਮ੍ਰਿਤਸਰ"),
        (IndicScript::Gujarati, "ગુજરાતી"),
        (IndicScript::Odia, "ଭୁବନେଶ୍ୱର"),
        (IndicScript::Tamil, "தமிழ்நாடு"),
        (IndicScript::Telugu, "హైదరాబాదు"),
        (IndicScript::Kannada, "ಬೆಂಗಳೂರು"),
        (IndicScript::Malayalam, "മലയാളംൾ"),
        (IndicScript::OlChiki, "ᱥᱟᱱᱛᱟᱲᱤ"),
        (IndicScript::MeeteiMayek, "ꯃꯅꯤꯄꯨꯔ\u{ABEC}\u{ABED}"),
    ];
    for (script, word) in syll_cases {
        let ranges = orthographic_syllabify(word, script);
        assert!(!ranges.is_empty(), "empty syllables for {script:?}");
        let mut pos = 0usize;
        for r in &ranges {
            assert_eq!(r.start, pos);
            assert!(r.start < r.end);
            assert!(word.is_char_boundary(r.end));
            pos = r.end;
        }
        assert_eq!(pos, word.len());
    }

    // 7. Reverse projection from indic_normalize_view (with nasal conversion) into build_lossless_doc preserves exact UTF-8 text.
    let hi_mixed = "  हिंदी\u{200C}—भाषी\u{3000}कंप्यूटर और गंगा|\r\n\t👨‍👩‍👧‍👦🦀  ";
    let hi_view = indic_normalize_view(
        hi_mixed,
        IndicScript::Devanagari,
        &IndicNormOptions::new().with_nasals_mode(IndicNasalMode::ToNasalConsonants),
    );
    assert!(hi_view.is_modified());
    let mut spans = Vec::new();
    let norm = hi_view.as_str();
    let mut st = None;
    for (idx, ch) in norm.char_indices() {
        if ch.is_whitespace() {
            if let Some(s) = st.take() {
                spans.push(RawMorphemeSpan::new(
                    hi_view.project_to_original(s..idx).unwrap(),
                    "INDIC",
                ));
            }
        } else if st.is_none() {
            st = Some(idx);
        }
    }
    if let Some(s) = st {
        spans.push(RawMorphemeSpan::new(
            hi_view.project_to_original(s..norm.len()).unwrap(),
            "INDIC",
        ));
    }
    let projected_doc = build_lossless_doc(Arc::new(Vocab::new()), hi_mixed, &spans).unwrap();
    assert_eq!(projected_doc.text(), hi_mixed);
}

#[cfg(feature = "lang-sa")]
#[test]
fn sanskrit_sandhi_and_avagraha_preserve_lossless_text_across_all_three_granularities() {
    use morpheme_segmentation::{BlankOptions, SanskritOptions, blank_with_options};

    let custom_stems = ["च", "इति", "किम्", "अस्मद्", "को", "अहम्", "धर्म", "बल", "बुद्धि"];
    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  चेति कोऽहम् । यस्य बुद्धिर्बलं तस्य निर्बुद्धेस्तु कुतो बलम्? 👨‍👩‍👧‍👦🦀\r\n\tउ॰प्र॰ १०८ ॥  ",
        "मनसि व्याकुले चक्षुः पश्यन्नपि न पश्यति । हितम् आरण्यं औषधम् ॥",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        let custom_nlp = blank_with_options(
            "sa",
            BlankOptions::new()
                .with_granularity(gran)
                .with_register_extensions(true)
                .with_sanskrit_options(SanskritOptions::new().with_replace_stems(custom_stems)),
        )
        .unwrap();
        for &input in &cases {
            let doc = custom_nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }

        #[cfg(feature = "bundled-dicts")]
        {
            let bundled_nlp = blank_with_options(
                "sa",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true),
            )
            .unwrap();
            for &input in &cases {
                let doc = bundled_nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
            // Vowel-fusion ac-sandhi "चेति" must never split mid-akshara into an empty or unaligned span.
            let cheti = bundled_nlp.call("चेति").unwrap();
            assert_eq!(cheti.text(), "चेति");
            assert_eq!(cheti.len(), 1);
            assert_eq!(cheti.get(0).unwrap().text(), "चेति");
        }
    }
}

#[cfg(feature = "lang-ta")]
#[test]
fn tamil_pulli_punarchi_and_traditional_numerals_preserve_lossless_text_across_all_granularities() {
    use morpheme_segmentation::{BlankOptions, TamilOptions, blank_with_options};

    let custom_stems = ["மரம்", "மலை", "வீடு", "குழந்தை", "பார்", "படி"];
    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  திரு. குமார் மரத்தில் மலையும் பார்த்தார்! ௰ ௱ ௲ ௨௰ 👨‍👩‍👧‍👦🦀\r\n\tபத்தெ\u{0BBE}ன்பது யு.கே.  ",
        "வீட்டில் குழந்தைகள் புத்தகங்களைப் படிக்கிறார்கள்.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        let custom_nlp = blank_with_options(
            "ta",
            BlankOptions::new()
                .with_granularity(gran)
                .with_register_extensions(true)
                .with_tamil_options(TamilOptions::new().with_replace_stems(custom_stems)),
        )
        .unwrap();
        for &input in &cases {
            let doc = custom_nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }

        #[cfg(feature = "bundled-dicts")]
        {
            let bundled_nlp = blank_with_options(
                "ta",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true),
            )
            .unwrap();
            for &input in &cases {
                let doc = bundled_nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

#[cfg(feature = "lang-ml")]
#[test]
fn malayalam_archaic_chillus_and_traditional_numerals_preserve_lossless_text_across_all_granularities()
 {
    use morpheme_segmentation::{BlankOptions, MalayalamOptions, blank_with_options};

    let custom_stems = ["കേരളം", "ആന", "മരം", "കുട്ടി", "ആടുക", "പഠിക്കുക"];
    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  കേരളത്തി\u{0D32}\u{0D4D}\u{200D} ആനയും മരങ്ങളും ഉണ്ട്! ൰ ൱ ൲ ൳ 👨‍👩‍👧‍👦🦀\r\n\tഒ\u{0D28}\u{0D4D}\u{200D}പത് എന്താണ്\u{200C}?  ",
        "കുട്ടികൾക്ക് ആടിക്കൊണ്ടിരിക്കുന്നു; നീലത്താമര പൂത്തു.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        let custom_nlp = blank_with_options(
            "ml",
            BlankOptions::new()
                .with_granularity(gran)
                .with_register_extensions(true)
                .with_malayalam_options(MalayalamOptions::new().with_replace_stems(custom_stems)),
        )
        .unwrap();
        for &input in &cases {
            let doc = custom_nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }

        #[cfg(feature = "bundled-dicts")]
        {
            let bundled_nlp = blank_with_options(
                "ml",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true),
            )
            .unwrap();
            for &input in &cases {
                let doc = bundled_nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

#[cfg(feature = "lang-te")]
#[test]
fn telugu_obliques_and_sandhi_preserve_lossless_text_across_all_three_granularities() {
    use morpheme_segmentation::{BlankOptions, TeluguOptions, blank_with_options};

    let custom_stems = ["ఇల్లు", "కన్ను", "చేయి", "నీరు", "నది", "పుస్తకము"];
    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  డా. రావు ఇంటిలో కంటికి నీటిలో నదియే చూశారు! ఇరవ\u{0C46}\u{0C56} ౨౦౨౬ 👨‍👩‍👧‍👦🦀\r\n\tయూ.కె. రూ. 100  ",
        "చేతితో పుస్తకాలు చదివారు; అతనుకూడా వచ్చాడు.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        let custom_nlp = blank_with_options(
            "te",
            BlankOptions::new()
                .with_granularity(gran)
                .with_register_extensions(true)
                .with_telugu_options(TeluguOptions::new().with_replace_stems(custom_stems)),
        )
        .unwrap();
        for &input in &cases {
            let doc = custom_nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }

        #[cfg(feature = "bundled-dicts")]
        {
            let bundled_nlp = blank_with_options(
                "te",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true),
            )
            .unwrap();
            for &input in &cases {
                let doc = bundled_nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

#[cfg(feature = "lang-kn")]
#[test]
fn kannada_zwnj_plurals_adesha_sandhi_and_oov_guesser_preserve_lossless_text_across_all_granularities()
 {
    use morpheme_segmentation::{BlankOptions, KannadaOptions, blank_with_options};

    let custom_stems = ["ನುಡಿ", "ಮನೆ", "ಶಾಲೆ", "ಹೊಸ", "ಕನ್ನಡ", "ಮಾಡು"];
    let cases = [
        "",
        " \t\r\n\u{3000} ",
        "  ಯು.ಕೆ. ಶಾಲೆಯೇ ಮನೆಯಲ್ಲಿ ರೋಬೋಟ್\u{200C}ಗಳನ್ನು ಮತ್ತು ಹೊಣೆಗಾರಿಕೆಯನ್ನು ನೋಡುತ್ತಿದೆ! ೧೦೦ ೨೦೨೬ 👨‍👩‍👧‍👦🦀\r\n\tಹೊಸಗನ್ನಡ  ",
        "ಡಾ. ಕುಮಾರ್ ಡಾಲರ್ಗಳಿಗೆ ಪುಸ್ತಕಗಳನ್ನು ಖರೀದಿಸಲು ಬಂದರು.",
    ];

    for gran in [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ] {
        let custom_nlp = blank_with_options(
            "kn",
            BlankOptions::new()
                .with_granularity(gran)
                .with_register_extensions(true)
                .with_kannada_options(KannadaOptions::new().with_replace_stems(custom_stems)),
        )
        .unwrap();
        for &input in &cases {
            let doc = custom_nlp.call(input).unwrap();
            assert_eq!(doc.text(), input);
            for tok in doc.iter() {
                assert!(!tok.text().is_empty());
            }
        }

        #[cfg(feature = "bundled-dicts")]
        {
            let bundled_nlp = blank_with_options(
                "kn",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true),
            )
            .unwrap();
            for &input in &cases {
                let doc = bundled_nlp.call(input).unwrap();
                assert_eq!(doc.text(), input);
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

#[cfg(all(feature = "lang-sd", feature = "lang-ks"))]
#[test]
fn sd_and_ks_normalize_view_mixed_scripts_project_to_lossless_doc_and_preserve_fast_path() {
    use morpheme_segmentation::{
        RawMorphemeSpan, build_lossless_doc, ks_normalize_view, sd_normalize_view,
    };

    let limits = SegmenterLimits::default();

    let clean_sd = "سنڌي ڪتاب ۽ اسڪول ۾ ١٢۔ सिन्धी पुस्तक।";
    let fast_sd = sd_normalize_view(clean_sd, &limits).unwrap();
    assert!(!fast_sd.is_modified());
    assert_eq!(fast_sd.as_str(), clean_sd);

    let clean_ks = "کٲشُر چھُ باغَس مَنٛز سٟتؠ۔ कॉशुर छु बागस मंज़।";
    let fast_ks = ks_normalize_view(clean_ks, &limits).unwrap();
    assert!(!fast_ks.is_modified());
    assert_eq!(fast_ks.as_str(), clean_ks);

    let dirty_sd = "  كِتَـاب\u{200F} کير ۽ اسكول ۾۔ सिन्धी\u{200C} क़िताब|\r\n\t🦀 ";
    let sd_view = sd_normalize_view(dirty_sd, &limits).unwrap();
    assert!(sd_view.is_modified());

    let mut sd_spans = Vec::new();
    let sd_str = sd_view.as_str();
    let mut start = None;
    for (idx, ch) in sd_str.char_indices() {
        if ch.is_whitespace() {
            if let Some(s) = start.take() {
                sd_spans.push(RawMorphemeSpan::new(
                    sd_view.project_to_original(s..idx).unwrap(),
                    "SD_NORM",
                ));
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        sd_spans.push(RawMorphemeSpan::new(
            sd_view.project_to_original(s..sd_str.len()).unwrap(),
            "SD_NORM",
        ));
    }
    let sd_doc = build_lossless_doc(Arc::new(Vocab::new()), dirty_sd, &sd_spans).unwrap();
    assert_eq!(sd_doc.text(), dirty_sd);
    for tok in sd_doc.iter() {
        assert!(!tok.text().is_empty());
    }

    let dirty_ks = "  كٲشُـر\u{200E} سٟتؠ مَنٛز۔ कॉशुर\u{200D} किताब|\r\n\t👨‍👩‍👧‍👦 ";
    let ks_view = ks_normalize_view(dirty_ks, &limits).unwrap();
    assert!(ks_view.is_modified());

    let mut ks_spans = Vec::new();
    let ks_str = ks_view.as_str();
    let mut kstart = None;
    for (idx, ch) in ks_str.char_indices() {
        if ch.is_whitespace() {
            if let Some(s) = kstart.take() {
                ks_spans.push(RawMorphemeSpan::new(
                    ks_view.project_to_original(s..idx).unwrap(),
                    "KS_NORM",
                ));
            }
        } else if kstart.is_none() {
            kstart = Some(idx);
        }
    }
    if let Some(s) = kstart {
        ks_spans.push(RawMorphemeSpan::new(
            ks_view.project_to_original(s..ks_str.len()).unwrap(),
            "KS_NORM",
        ));
    }
    let ks_doc = build_lossless_doc(Arc::new(Vocab::new()), dirty_ks, &ks_spans).unwrap();
    assert_eq!(ks_doc.text(), dirty_ks);
    for tok in ks_doc.iter() {
        assert!(!tok.text().is_empty());
    }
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
fn eight_new_indic_languages_preserve_lossless_text_with_zero_empty_tokens() {
    let cases: &[(&str, &[&str])] = &[
        (
            "sd",
            &[
                "",
                "  \t\r\n ",
                "  ڊاڪٽر. سومرو سنڌي ڪتاب ۽ اسڪول ۾ ١٢+٣٤۔ सिन्धी पुस्तक॥ 👨‍👩‍👧‍👦🦀\r\n",
            ],
        ),
        (
            "ks",
            &[
                "",
                "  \t\r\n ",
                "  ڈاکٹر. کٲشُر چھُ باغَس مَنٛز سٟتؠ؟ कॉशुर छु बागस मंज़। 👨‍👩‍👧‍👦🦀\r\n",
            ],
        ),
        (
            "gom",
            &[
                "",
                "  \t\r\n ",
                "  डॉ. नायक आनी प्रा. कामत ५ कि.मी. चलले। Hanv ani Dr. Fernandes Goem gele! 🦀\r\n",
            ],
        ),
        (
            "sat",
            &[
                "",
                "  \t\r\n ",
                "  ᱥᱟᱱᱛᱟᱲᱤ ᱚᱲᱟᱜ ᱨᱮ ᱢᱮᱱᱟᱜᱼᱟ᱾ ᱑᱐+᱒᱐=᱓᱐᱿ ᱮᱴᱟᱜᱼᱤᱡ 🦀👨‍👩‍👧‍👦\r\n",
            ],
        ),
        (
            "mni",
            &[
                "",
                "  \t\r\n ",
                "  ꯑꯩꯈꯣꯏ ꯃꯤꯇꯩꯂꯣꯟ ꯈ꯭ꯋꯥꯏ ꯀ\u{ABEC}ꯂ\u{ABED}ꯃ ꯹ ꯆꯥ ꯂꯤꯁꯤꯡ꯫꫰꫱ মসি বাংলা। 🦀\r\n",
            ],
        ),
        (
            "mai",
            &[
                "",
                "  \t\r\n ",
                "  पं. झा आ डॉ. मिश्र मिथिला-संस्कृति मे ५ कि.मी. चललाह॥ 🦀\r\n",
            ],
        ),
        (
            "doi",
            &[
                "",
                "  \t\r\n ",
                "  डॉ. शर्मा ते कु'न इ'नें जम्मू-कश्मीर च ५ कि.मी. गेआ॥ 🦀\r\n",
            ],
        ),
        (
            "brx",
            &[
                "",
                "  \t\r\n ",
                "  डॉ. बसुमतारी आरो \"बर'\" न'आव द', न'। १०+२०=३०॥ 👨‍👩‍👧‍👦🦀\r\n",
            ],
        ),
    ];

    for &(iso, samples) in cases {
        let nlp = blank(iso).unwrap();
        for &sample in samples {
            let doc = nlp.call(sample).unwrap();
            assert_eq!(doc.text(), sample, "lossless mismatch for {iso}");
            for tok in doc.iter() {
                assert!(!tok.text().is_empty(), "empty token emitted for {iso}");
            }
        }
    }

    // Explicitly verify Bodo glottal-stop apostrophe words remain intact before punctuation and inside quotes.
    let brx_nlp = blank("brx").unwrap();
    let brx_doc = brx_nlp.call("\"बर'\" न'आव द', न'।").unwrap();
    let brx_words: Vec<&str> = brx_doc.iter().map(|t| t.text()).collect();
    assert_eq!(
        brx_words,
        vec!["\"", "बर'", "\"", "न'आव", "द'", ",", "न'", "।"]
    );
}
