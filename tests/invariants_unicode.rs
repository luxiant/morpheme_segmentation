//! Unicode boundary, normalization reverse-projection, lossless reconstruction, and input-limit tests.

mod common;

use std::sync::Arc;

use common::DummyNormalizingSegmenter;
use spacy_core::parts_of_speech::Pos;
use spacy_core::vocab::Vocab;
use spacy_infra::error::SpacyError;
use spacy_language::tokenizer::DocTokenizer;
use spacy_segmenters::{
    LANGUAGE_CATALOG, RawSegmenter, SegmentationGranularity, SegmenterDocTokenizer,
    SegmenterLimits, blank,
};

// DD:F-3 — Verify Doc::text() == input across empty, whitespace, diacritic, ZWNJ, Jamo, fullwidth, and emoji inputs.
// DD:DQ-10 — Exercise Stage 0-4 pipeline including Cow::Borrowed fast path and Pos::Space emission.
// DD:DQ-17 — Run offline Unicode and input-bound invariant tests using a deterministic dummy normalizer.
// DD:DQ-21 — Verify lossless UTF-8 reconstruction across Western European diacritics, apostrophes, colons, and emojis.
// DD:DQ-24 — Verify Doc::text() == input and non-empty token invariants across all enabled Archetype A languages.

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
    ];

    for entry in LANGUAGE_CATALOG {
        if entry.is_feature_enabled && entry.is_implemented {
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
