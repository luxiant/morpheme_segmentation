//! Offline three-tier segmentation granularity comparison and `Token._.morphemes` inspection example.
//!
//! Run with: `cargo run --example morpheme_granularity`

#![deny(unsafe_code)]

use morpheme_segmentation::{
    BlankOptions, SegmentationGranularity, blank_with_options, get_token_morphemes,
};
use spacy_infra::error::Result;

fn run_three_granularities(lang: &str, input: &str) -> Result<(usize, usize, usize, usize)> {
    let granularities = [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ];

    let mut counts = [0_usize; 3];
    let mut verified_records = 0_usize;

    for (idx, granularity) in granularities.into_iter().enumerate() {
        let nlp = blank_with_options(
            lang,
            BlankOptions::new()
                .with_granularity(granularity)
                .with_register_extensions(true),
        )?;
        let doc = nlp.call(input)?;
        assert_eq!(doc.text(), input);
        counts[idx] = doc.len();

        for tok in doc.iter() {
            if tok.is_space() {
                continue;
            }
            let records = get_token_morphemes(tok)?;
            assert!(!records.is_empty());
            for rec in &records {
                assert_eq!(&doc.text()[rec.byte_span.clone()], rec.surface);
                assert!(!rec.rule_tag.is_empty());
                if let Some(ref lemma) = rec.lemma {
                    assert!(!lemma.is_empty());
                }
                verified_records += 1;
            }
        }
    }

    assert!(counts[0] <= counts[1]);
    assert!(counts[1] <= counts[2]);
    assert!(counts[0] < counts[2]);

    Ok((counts[0], counts[1], counts[2], verified_records))
}

fn main() -> Result<()> {
    let (ko_w, ko_c, ko_m, ko_recs) =
        run_three_granularities("ko", "서울 타워 근처에 살고 있습니다.")?;
    let (ar_w, ar_c, ar_m, ar_recs) = run_three_granularities("ar", "وبالكتاب قرأ الطالب للكتاب.")?;
    let (tr_w, tr_c, tr_m, tr_recs) =
        run_three_granularities("tr", "İstanbul'dan gelen öğrenciler kitapları inceledi.")?;

    let total_records = ko_recs + ar_recs + tr_recs;
    println!(
        "morpheme_granularity ok: ko={ko_w}/{ko_c}/{ko_m}, ar={ar_w}/{ar_c}/{ar_m}, tr={tr_w}/{tr_c}/{tr_m}, {total_records} morpheme records"
    );
    Ok(())
}
