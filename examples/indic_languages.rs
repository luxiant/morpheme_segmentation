//! Offline Indic multi-script normalization, syllabification, sandhi segmentation, and paradigm analysis example.
//!
//! Run with: `cargo run --example indic_languages`

#![deny(unsafe_code)]

use morpheme_segmentation::{
    BlankOptions, IndicNormOptions, IndicScript, blank, blank_with_options, get_token_morphemes,
    indic_normalize_view, orthographic_syllabify,
};
use spacy_infra::error::Result;
use spacy_language::language::AddPipeOptions;

fn main() -> Result<()> {
    // 1. Layer 1 monotonic Indic normalization and static phonetic abugida syllabification.
    let norm_opts = IndicNormOptions::default();

    let ml_archaic = "അവ\u{0D28}\u{0D4D}\u{200D} കേരളത്തിൽ";
    let ml_view = indic_normalize_view(ml_archaic, IndicScript::Malayalam, &norm_opts);
    assert_eq!(ml_view.as_str(), "അവൻ കേരളത്തിൽ");
    assert_eq!(
        ml_view.project_to_original(0..ml_view.as_str().len())?,
        0..ml_archaic.len()
    );

    let sd_raw = "سنڌي ڪتاب\u{200C} ۽ اسڪول ۾";
    let sd_view = indic_normalize_view(sd_raw, IndicScript::SindhiArabic, &norm_opts);
    assert_eq!(sd_view.as_str(), "سنڌي ڪتاب ۽ اسڪول ۾");
    assert!(sd_view.as_str().contains('ڪ') && sd_view.as_str().contains('۽'));
    assert_eq!(
        sd_view.project_to_original(0..sd_view.as_str().len())?,
        0..sd_raw.len()
    );

    let hi_word = "नमस्ते";
    let hi_ranges = orthographic_syllabify(hi_word, IndicScript::Devanagari);
    let hi_syllables: Vec<&str> = hi_ranges.iter().map(|r| &hi_word[r.clone()]).collect();
    assert_eq!(hi_syllables, vec!["न", "म", "स्ते"]);

    let ml_word = "മലയാളം";
    let ml_ranges = orthographic_syllabify(ml_word, IndicScript::Malayalam);
    let ml_syllables: Vec<&str> = ml_ranges.iter().map(|r| &ml_word[r.clone()]).collect();
    assert_eq!(ml_syllables, vec!["മ", "ല", "യാ", "ളം"]);
    let total_syllables = hi_syllables.len() + ml_syllables.len();

    // 2. Archetype B Sanskrit (sa), Tamil (ta), and Malayalam (ml) reverse-sandhi & agglutination.
    let sa_input = "चेति कोऽहम् धर्मेण ।";
    let sa_nlp = blank_with_options("san", BlankOptions::new().with_register_extensions(true))?;
    let sa_doc = sa_nlp.call(sa_input)?;
    assert_eq!(sa_doc.text(), sa_input);
    let ceti = sa_doc.get(0).expect("atomic fused sandhi token");
    assert_eq!(ceti.text(), "चेति");
    assert_eq!(ceti.lemma_()?.as_ref(), "च+इति");
    let ceti_morphs = get_token_morphemes(ceti)?;
    assert!(ceti_morphs.len() >= 2);
    assert_eq!(ceti_morphs[0].lemma.as_deref(), Some("च"));
    assert_eq!(ceti_morphs[1].lemma.as_deref(), Some("इति"));
    assert_eq!(
        &sa_doc.text()[ceti_morphs[0].byte_span.clone()],
        ceti_morphs[0].surface
    );
    assert_eq!(sa_doc.get(1).expect("ko token").text(), "को");
    assert_eq!(sa_doc.get(2).expect("aham token").text(), "ऽहम्");

    let ta_input = "திரு. குமார் மரத்தில் மலையும் பார்த்தார்.";
    let ta_doc = blank("tam")?.call(ta_input)?;
    assert_eq!(ta_doc.text(), ta_input);
    assert_eq!(
        ta_doc.get(2).expect("locative noun").lemma_()?.as_ref(),
        "மரம்"
    );
    assert_eq!(ta_doc.get(3).expect("stem before clitic").text(), "மலை");
    assert_eq!(
        ta_doc.get(4).expect("clitic token").lemma_()?.as_ref(),
        "உம்"
    );

    let ml_input = "കേരളത്തിൽ കുട്ടികൾക്ക് പുസ്തകങ്ങൾ നൽകി.";
    let ml_doc = blank("mal")?.call(ml_input)?;
    assert_eq!(ml_doc.text(), ml_input);
    assert_eq!(ml_doc.get(0).expect("locative").lemma_()?.as_ref(), "കേരളം");
    assert_eq!(
        ml_doc.get(1).expect("dative plural").lemma_()?.as_ref(),
        "കുട്ടി"
    );
    assert_eq!(ml_doc.get(2).expect("plural").lemma_()?.as_ref(), "പുസ്തകം");

    // 3. Non-Brahmi Santali (sat, Ol Chiki Mucaad `᱾`) and Manipuri (mni, Meetei Cheikhei `꯫`).
    let mut sat_nlp = blank("sat")?;
    sat_nlp.add_pipe("sentencizer", AddPipeOptions::default())?;
    let sat_input = "ᱥᱟᱱᱛᱟᱲᱤ ᱯᱟᱹᱨᱥᱤ ᱱᱟᱯᱟᱭ ᱠᱟᱱᱟ᱾ ᱤᱧ ᱚᱲᱟᱜ ᱨᱮ ᱢᱮᱱᱟᱜᱼᱟ᱾";
    let sat_doc = sat_nlp.call(sat_input)?;
    assert_eq!(sat_doc.text(), sat_input);
    assert_eq!(sat_doc.sents()?.len(), 2);

    let mut mni_nlp = blank("mni")?;
    mni_nlp.add_pipe("sentencizer", AddPipeOptions::default())?;
    let mni_input = "ꯃꯤꯇꯩꯂꯣꯟ ꯑꯩꯈꯣꯏꯒꯤ ꯃꯃꯥꯂꯣꯟ ꯅꯤ꯫ ꯃꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꯫";
    let mni_doc = mni_nlp.call(mni_input)?;
    assert_eq!(mni_doc.text(), mni_input);
    assert_eq!(mni_doc.sents()?.len(), 2);
    let total_sents = sat_doc.sents()?.len() + mni_doc.sents()?.len();

    // 4. Optional Archetype A paradigm analysis (Hindi and three low-resource language families).
    let hi_docs = {
        #[cfg(feature = "lang-hi")]
        {
            use morpheme_segmentation::HindiMorphOptions;

            let hi_input = "लड़के ने कहानियाँ पढ़कर सुंदरता देखी।";
            let hi_doc = blank_with_options(
                "hin",
                BlankOptions::new().with_hindi_morph_options(HindiMorphOptions::new()),
            )?
            .call(hi_input)?;
            assert_eq!(hi_doc.text(), hi_input);
            assert_eq!(
                hi_doc.get(0).expect("oblique noun").lemma_()?.as_ref(),
                "लड़का"
            );
            1_usize
        }
        #[cfg(not(feature = "lang-hi"))]
        {
            0_usize
        }
    };

    let (low_resource_docs, paradigm_families) = {
        #[cfg(feature = "archetype-a")]
        {
            use morpheme_segmentation::{IndicLowResourceMorphOptions, IndicMorphFamily};

            let gom_input = "घरांत अपरिचितशब्द.";
            let gom_doc = blank_with_options(
                "kok",
                BlankOptions::new().with_low_resource_indic_morph_options(
                    IndicLowResourceMorphOptions::new()
                        .with_family(IndicMorphFamily::IndoAryan)
                        .with_extra_stems(["घर\tघर\tNOUN"]),
                ),
            )?
            .call(gom_input)?;
            assert_eq!(gom_doc.text(), gom_input);
            assert_eq!(
                gom_doc.get(0).expect("verified stem").lemma_()?.as_ref(),
                "घर"
            );
            assert_eq!(
                gom_doc.get(1).expect("OOV preserved").lemma_()?.as_ref(),
                ""
            );

            let brx_input = "बिजाबफोरखौ मिथिगौ।";
            let brx_doc = blank_with_options(
                "brx",
                BlankOptions::new().with_low_resource_indic_morph_options(
                    IndicLowResourceMorphOptions::new()
                        .with_family(IndicMorphFamily::TibetoBurman)
                        .with_extra_stems(["बिजाब\tबिजाब\tNOUN"]),
                ),
            )?
            .call(brx_input)?;
            assert_eq!(brx_doc.text(), brx_input);
            assert_eq!(
                brx_doc.get(0).expect("verified stem").lemma_()?.as_ref(),
                "बिजाब"
            );

            let sat_morph_input = "ᱚᱲᱟᱜᱨᱮ ᱯᱚᱛᱚᱵᱠᱚ᱾";
            let sat_morph_doc = blank_with_options(
                "sat",
                BlankOptions::new().with_low_resource_indic_morph_options(
                    IndicLowResourceMorphOptions::new()
                        .with_family(IndicMorphFamily::Munda)
                        .with_extra_stems(["ᱚᱲᱟᱜ\tᱚᱲᱟᱜ\tNOUN", "ᱯᱚᱛᱚᱵ\tᱯᱚᱛᱚᱵ\tNOUN"]),
                ),
            )?
            .call(sat_morph_input)?;
            assert_eq!(sat_morph_doc.text(), sat_morph_input);
            assert_eq!(
                sat_morph_doc.get(0).expect("locative").lemma_()?.as_ref(),
                "ᱚᱲᱟᱜ"
            );
            assert_eq!(
                sat_morph_doc.get(1).expect("plural").lemma_()?.as_ref(),
                "ᱯᱚᱛᱚᱵ"
            );
            (3_usize, 3_usize)
        }
        #[cfg(not(feature = "archetype-a"))]
        {
            (0_usize, 0_usize)
        }
    };

    let total_docs = 5_usize + hi_docs + low_resource_docs;
    println!(
        "indic_languages ok: {total_syllables} syllables, {total_docs} segmented docs, {total_sents} sents, {paradigm_families} paradigm families verified"
    );
    Ok(())
}
