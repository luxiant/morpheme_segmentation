//! Offline multilingual word and morpheme segmentation across Archetypes A–D with lossless text checks.
//!
//! Run with: `cargo run --example basic_segmentation`

#![deny(unsafe_code)]

use morpheme_segmentation::blank;
use spacy_infra::error::Result;

fn main() -> Result<()> {
    let cases = [
        (
            "en",
            "ltr",
            "Apple builds software, and\u{3000}Rust   runs safely!",
        ),
        ("ar", "rtl", "قرأ الطالب الكتاب في المدرسة."),
        ("zh", "ltr", "今天做B超检查和Rust开发100%完成！"),
        ("ko", "ltr", "서울 타워 근처에 살고 있습니다."),
    ];

    let mut total_tokens = 0_usize;
    for (lang, expected_dir, input) in cases {
        let nlp = blank(lang)?;
        assert_eq!(nlp.lang(), lang);
        assert_eq!(nlp.vocab().writing_system().direction, expected_dir);

        let doc = nlp.call(input)?;
        assert_eq!(doc.text(), input);
        assert!(doc.len() >= 4);

        let mut reconstructed = String::with_capacity(input.len());
        for tok in doc.iter() {
            assert!(!tok.text().is_empty());
            reconstructed.push_str(tok.text());
            reconstructed.push_str(tok.whitespace_());
        }
        assert_eq!(reconstructed, input);
        total_tokens += doc.len();
    }

    println!(
        "basic_segmentation ok: {} languages, {} tokens, lossless original text preserved",
        cases.len(),
        total_tokens
    );
    Ok(())
}
