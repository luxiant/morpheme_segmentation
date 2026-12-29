//! Offline seven-dimension integrity probe suite auditing all 22 Eighth Schedule languages of
//! India (`as`, `bn`, `brx`, `doi`, `gom`, `gu`, `hi`, `kn`, `ks`, `mai`, `ml`, `mni`, `mr`,
//! `ne`, `or`, `pa`, `sa`, `sat`, `sd`, `ta`, `te`, `ur`) and their 18 ISO 639-2/3 three-letter
//! aliases without network access or Python runtimes.

#![deny(unsafe_code)]

// DD:DQ-110 — Verify all 22 scheduled Indian languages and 18 aliases across seven bte-probes-aligned integrity dimensions.
// DD:DQ-90 — Verify Brahmi 9-block, Ol Chiki, and Meetei Mayek combining clusters never fracture across chunk or token boundaries.
// DD:DQ-91 — Verify 14-script IndicScriptNormalizer monotonic projection, Malayalam old ZWJ chillus, Odia U+0B48, and abugida syllabification.
// DD:DQ-92 — Verify unified ISO 639-2/3 three-letter alias routing across all scheduled Indic pipelines.
// DD:DQ-96 — Verify SandhiAgglutinativeEngine atomic vowel-coalescence projection and bounded deterministic decomposition.
// DD:DQ-103 — Confirm all 22 scheduled Indian languages are active in LANGUAGE_CATALOG with zero runtime Unimplemented branches.
// DD:DQ-104 — Verify three-family IndicLowResourceMorphOptions stem-verified lemmatization and OOV non-truncation contracts.
// DD:F-3 — Guarantee Doc::text() == input and zero empty tokens across every script, joiner, and granularity tier.
// DD:F-4 — Guarantee byte-identical multithreaded DocBin outputs across OS threads.

use std::sync::Arc;
use std::thread;

use morpheme_segmentation::{
    BlankOptions, EngineArchetype, IndicNormOptions, IndicScript, LANGUAGE_CATALOG,
    SegmentationGranularity, blank_with_options, get_token_morphemes, indic_normalize_view,
    lookup_catalog_entry, orthographic_syllabify, resolve_segmenter_lang_alias,
};
use spacy_core::tokens::DocBin;
use spacy_infra::error::SpacyError;
use spacy_language::Language;
use spacy_language::language::AddPipeOptions;

/// All 22 Eighth Schedule languages of India in sorted canonical ISO order.
const SCHEDULED_22_INDIC_ISOS: [&str; 22] = [
    "as", "bn", "brx", "doi", "gom", "gu", "hi", "kn", "ks", "mai", "ml", "mni", "mr", "ne", "or",
    "pa", "sa", "sat", "sd", "ta", "te", "ur",
];

/// All 18 three-letter ISO 639-2/3 aliases covering the 20 Indic expansions (plus `ben`/`urd` verified alongside).
const INDIC_18_THREE_LETTER_ALIASES: [(&str, &str); 18] = [
    ("asm", "as"),
    ("dgo", "doi"),
    ("guj", "gu"),
    ("hin", "hi"),
    ("kan", "kn"),
    ("kas", "ks"),
    ("kok", "gom"),
    ("mal", "ml"),
    ("mar", "mr"),
    ("nep", "ne"),
    ("npi", "ne"),
    ("ori", "or"),
    ("ory", "or"),
    ("pan", "pa"),
    ("san", "sa"),
    ("snd", "sd"),
    ("tam", "ta"),
    ("tel", "te"),
];

/// Returns `Some(Language)` when `lang_or_alias` is compiled in the active Cargo profile (with
/// `bundled-dicts` when required by Archetype B), while asserting explicit `E048` / `Config`
/// error contracts when disabled.
fn instantiate_probe_pipeline(lang_or_alias: &str, options: BlankOptions) -> Option<Language> {
    let canon = resolve_segmenter_lang_alias(lang_or_alias);
    let entry = lookup_catalog_entry(lang_or_alias)
        .unwrap_or_else(|| panic!("missing catalog entry for '{lang_or_alias}'"));
    assert_eq!(entry.lang_code, canon);
    assert!(
        entry.is_implemented,
        "scheduled Indic language '{canon}' must be marked implemented"
    );

    if !entry.is_feature_enabled {
        let err = match blank_with_options(lang_or_alias, options) {
            Ok(_) => panic!("expected E048 when feature for '{canon}' is disabled"),
            Err(e) => e,
        };
        match err {
            SpacyError::Domain { code, .. } => assert_eq!(code, "E048"),
            other => panic!("expected E048 domain error for disabled '{canon}', got {other:?}"),
        }
        return None;
    }

    if entry.archetype == EngineArchetype::ArchetypeB && !cfg!(feature = "bundled-dicts") {
        let err = match blank_with_options(lang_or_alias, options) {
            Ok(_) => panic!("expected SpacyError::Config for '{canon}' without bundled-dicts"),
            Err(e) => e,
        };
        assert!(
            matches!(err, SpacyError::Config(_)),
            "expected Config error for '{canon}' without bundled-dicts, got {err:?}"
        );
        assert!(!err.to_string().contains("DD:"));
        return None;
    }

    let nlp = blank_with_options(lang_or_alias, options)
        .unwrap_or_else(|e| panic!("failed to instantiate pipeline for '{lang_or_alias}': {e}"));
    assert_eq!(nlp.lang(), canon);
    Some(nlp)
}

/// Returns `true` if `ch` is a dependent vowel matra, virama/halant/pulli, nukta, anusvara,
/// candrabindu, visarga, length mark, Vedic pitch accent, Meetei combining mark, or Arabic
/// harakat combining mark that must never detach from a preceding valid base letter into a
/// standalone orphan token during baseline segmentation.
const fn is_indic_combining_mark(ch: char) -> bool {
    matches!(
        ch as u32,
        // Arabic / Perso-Arabic harakat & Kashmiri vowel marks
        0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06ED
            // Devanagari
            | 0x0900..=0x0903
            | 0x093A..=0x093C
            | 0x093E..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            // Bengali-Assamese
            | 0x0981..=0x0983
            | 0x09BC
            | 0x09BE..=0x09C4
            | 0x09C7..=0x09C8
            | 0x09CB..=0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            | 0x09FE
            // Gurmukhi
            | 0x0A01..=0x0A03
            | 0x0A3C
            | 0x0A3E..=0x0A42
            | 0x0A47..=0x0A48
            | 0x0A4B..=0x0A4D
            | 0x0A51
            | 0x0A70..=0x0A71
            | 0x0A75
            // Gujarati
            | 0x0A81..=0x0A83
            | 0x0ABC
            | 0x0ABE..=0x0AC5
            | 0x0AC7..=0x0AC9
            | 0x0ACB..=0x0ACD
            | 0x0AE2..=0x0AE3
            | 0x0AFA..=0x0AFF
            // Odia
            | 0x0B01..=0x0B03
            | 0x0B3C
            | 0x0B3E..=0x0B44
            | 0x0B47..=0x0B48
            | 0x0B4B..=0x0B4D
            | 0x0B55..=0x0B57
            | 0x0B62..=0x0B63
            // Tamil
            | 0x0B82
            | 0x0BBE..=0x0BC2
            | 0x0BC6..=0x0BC8
            | 0x0BCA..=0x0BCD
            | 0x0BD7
            // Telugu
            | 0x0C00..=0x0C04
            | 0x0C3C
            | 0x0C3E..=0x0C44
            | 0x0C46..=0x0C48
            | 0x0C4A..=0x0C4D
            | 0x0C55..=0x0C56
            | 0x0C62..=0x0C63
            // Kannada
            | 0x0C81..=0x0C83
            | 0x0CBC
            | 0x0CBE..=0x0CC4
            | 0x0CC6..=0x0CC8
            | 0x0CCA..=0x0CCD
            | 0x0CD5..=0x0CD6
            | 0x0CE2..=0x0CE3
            // Malayalam
            | 0x0D00..=0x0D03
            | 0x0D3B..=0x0D3C
            | 0x0D3E..=0x0D44
            | 0x0D46..=0x0D48
            | 0x0D4A..=0x0D4D
            | 0x0D57
            | 0x0D62..=0x0D63
            // Vedic Extensions & Devanagari Extended
            | 0x1CD0..=0x1CE8
            | 0x1CED
            | 0x1CF4
            | 0x1CF8..=0x1CF9
            | 0xA8E0..=0xA8F1
            | 0xA8FF
            // Meetei Mayek Extensions & Main Block combining signs
            | 0xAAEB..=0xAAEF
            | 0xAAF5..=0xAAF6
            | 0xABE3..=0xABEA
            | 0xABEC..=0xABED
    )
}

#[test]
fn probe_1_unicode_script_and_assigned_codepoint_coverage_across_all_22_indic_languages() {
    // Representative assigned scalar values & multi-consonant conjunct aksharas across:
    // - 9 Brahmi blocks (Devanagari, Bengali-Assamese, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam)
    // - Ol Chiki (U+1C50..=U+1C7F)
    // - Meetei Mayek (U+ABC0..=U+ABFF) & Meetei Mayek Extensions (U+AAE0..=U+AAFF)
    // - Indic Perso-Arabic (Sindhi implosives + word signs ۽/۾, Kashmiri U+0620/U+065F/U+0672/U+06EF, Urdu)
    // - Vedic Extensions (U+0951..=U+0954, U+1CD0..=U+1CFF, U+A8E0..=U+A8FF)
    let script_specimens: &[(&str, &str)] = &[
        (
            "devanagari_conjuncts_and_avagraha",
            "अ आ इ ई ऋ ऌ क्ष्ण स्त्री र्त्स्न्य द्वन्द्व कोऽहम् उ॰प्र॰ राष्ट्रियं धर्मः । ॥",
        ),
        (
            "bengali_assamese_conjuncts_and_ro_wo",
            "অ আ ঋ ক্ষ্মী স্ত্রী খণ্ড-ৎ অসমীয়া ৰাজ্য আৰু ৱেবছাইট চন্দ্ৰবিন্দু চাঁদ ।",
        ),
        (
            "gurmukhi_tippi_addak_yakash",
            "ਅ ਇ ਊ ਪ੍ਰੋਗਰਾਮ ਸਿੱਖਿਆ ਅੰਮ੍ਰਿਤਸਰ ਖ਼ਾਲਸਾ ਗ਼ਜ਼ਲ ਫ਼ਤਿਹ ੜ ੑ ੵ ।",
        ),
        (
            "gujarati_conjuncts_and_avagraha",
            "અ આ જ્ઞાન સ્ત્રી રાષ્ટ્રીય વિદ્યાલય ઽ ૐ છે.",
        ),
        (
            "odia_conjuncts_and_wa",
            "ଅ ଆ କ୍ଷ୍ମୀ ସ୍ତ୍ରୀ ଓଡ଼ିଆ ୱେବସାଇଟ ୈ ୌ ଡ଼ ଢ଼ ।",
        ),
        (
            "tamil_pulli_aytham_and_two_part_vowels",
            "அ ஆ ஃ க்ஷ ஸ்ரீ தமிழ் பல்கலைக்கழகம் மொழி கோவில் கௌரவம் .",
        ),
        (
            "telugu_conjuncts_and_length_marks",
            "అ ఆ క్ష్మీ స్త్రీ విద్యాలయము తెలుగు ఽ ఋ ౠ .",
        ),
        (
            "kannada_conjuncts_and_length_marks",
            "ಅ ಆ ಕ್ಷ್ಮೀ ಸ್ತ್ರೀ ವಿಶ್ವವಿದ್ಯಾಲಯ ಕನ್ನಡ ಽ ಋ ೠ .",
        ),
        (
            "malayalam_atomic_chillus_and_conjuncts",
            "അ ആ ക്ഷ്മീ സ്ത്രീ വിദ്യാലയം ൺ ൻ ർ ൽ ൾ ൿ ൎ കേരളം .",
        ),
        (
            "ol_chiki_letters_and_modifiers",
            "ᱚᱛᱜᱝᱞᱟᱠᱡᱢᱣᱤᱥᱦᱧᱨᱩᱪᱫᱬᱭᱮᱯᱰᱱᱲᱳᱴᱵᱶᱷᱸᱹᱺᱻᱼᱽ ᱥᱟᱱᱛᱟᱲᱤ ᱢᱮᱱᱟᱜᱼᱟ᱾ ᱿",
        ),
        (
            "meetei_mayek_main_and_extensions",
            "ꯀꯁꯂꯃꯄꯅꯆꯇꯈꯉꯊꯋꯌꯍꯎꯏꯐꯑꯒꯓꯔꯕꯖꯗꯘꯙꯚꯛꯜꯝꯞꯟꯠꯡꯢ ꫠꫡꫢꫫ꫶ ꯃꯤꯇꯩꯂꯣꯟ ꯈ꯭ꯋꯥꯏ ꯀ\u{ABEC}ꯂ\u{ABED}ꯃ꯫ ꫰ ꫱",
        ),
        (
            "perso_arabic_sindhi_kashmiri_urdu",
            "سنڌي ڪتاب ٻار ڄاڻ ڏينهن ڳوٺ ۽ اسڪول ۾۔ کٲشُر سٟتؠ مَنٛز بۯ؟ پَاکِسْتَان ٹرین ڈالر۔",
        ),
        (
            "vedic_extensions_and_accents",
            "अ॒ग्निमी॑ळे पु॒रोहि॑तं य॒ज्ञस्य॑ दे॒वमृ॒त्विज॑म् \u{1CD0}\u{1CE1} \u{A8E0}\u{A8F3} ॥",
        ),
    ];

    let combined_omnibus: String = script_specimens
        .iter()
        .map(|(_, sample)| *sample)
        .collect::<Vec<_>>()
        .join("\n");

    assert_eq!(SCHEDULED_22_INDIC_ISOS.len(), 22);
    for entry in LANGUAGE_CATALOG {
        if SCHEDULED_22_INDIC_ISOS.contains(&entry.lang_code) {
            assert!(entry.is_implemented);
        }
    }

    let mut active_languages = 0_usize;
    for iso in SCHEDULED_22_INDIC_ISOS {
        let Some(nlp) = instantiate_probe_pipeline(iso, BlankOptions::new()) else {
            continue;
        };
        active_languages += 1;

        for (label, sample) in script_specimens {
            let doc = nlp
                .call(sample)
                .unwrap_or_else(|e| panic!("Probe 1 failed on '{iso}' [{label}]: {e}"));
            assert_eq!(doc.text(), *sample, "byte mismatch on '{iso}' [{label}]");

            let mut reconstructed = String::with_capacity(sample.len());
            for tok in doc.iter() {
                assert!(
                    !tok.text().is_empty(),
                    "empty token emitted on '{iso}' [{label}]"
                );
                reconstructed.push_str(tok.text());
                reconstructed.push_str(tok.whitespace_());
            }
            assert_eq!(
                reconstructed, *sample,
                "token+whitespace reconstruction mismatch on '{iso}' [{label}]"
            );
            assert!(
                reconstructed.chars().eq(sample.chars()),
                "Unicode scalar sequence drift on '{iso}' [{label}]"
            );
        }

        let omni_doc = nlp.call(&combined_omnibus).unwrap();
        assert_eq!(omni_doc.text(), combined_omnibus);
    }

    // Verify all 18 three-letter aliases (+ ben -> bn, urd -> ur) resolve and round-trip losslessly.
    let mut active_aliases = 0_usize;
    for (alias, expected_canon) in INDIC_18_THREE_LETTER_ALIASES
        .into_iter()
        .chain([("ben", "bn"), ("urd", "ur")])
    {
        assert_eq!(resolve_segmenter_lang_alias(alias), expected_canon);
        if let Some(nlp) = instantiate_probe_pipeline(alias, BlankOptions::new()) {
            assert_eq!(nlp.lang(), expected_canon);
            let doc = nlp.call(&combined_omnibus).unwrap();
            assert_eq!(doc.text(), combined_omnibus);
            if INDIC_18_THREE_LETTER_ALIASES
                .iter()
                .any(|(a, _)| *a == alias)
            {
                active_aliases += 1;
            }
        }
    }

    if cfg!(feature = "all-languages") {
        assert_eq!(active_languages, 22);
        assert_eq!(active_aliases, 18);
    }
}

#[test]
fn probe_2_utf8_boundary_and_orphan_combining_mark_integrity() {
    // Words dense with dependent vowels, viramas/pullis, nuktas, tone marks, and mid-word modifiers
    // followed immediately by punctuation, spaces, digits, and dandas.
    let combining_stress_inputs: &[&str] = &[
        "डॉ. शर्मा ने राष्ट्रीय कार्यक्रमों में हिस्सा लिया। स्त्रीत्व और स्वास्थ्य!",
        "অসমীয়া ভাষা আৰু বাংলা ভাষাত ক্ষ্মী, ডঃ শইকীয়া ৩৫ ডিগ্রি সে.।",
        "ਪੰਜਾਬੀ ਸਿੱਖਿਆ ਪ੍ਰਣਾਲੀ ਵਿੱਚ ਖ਼ਾਸ ਗੁਣਵੱਤਾ ਹੈ॥ छे. ગુજરાતી જ્ઞાન!",
        "ଓଡ଼ିଆ ଭାଷାରେ ବୈଜ୍ଞାନିକ ଅନୁସନ୍ଧାନ। திரு. குமார் மரத்தில் புத்தகங்களைப் படித்தார்.",
        "విద్యాలయంలో విద్యార్థులు పుస్తకాలు చదివారు. ವಿಶ್ವವಿದ್ಯಾಲಯದಲ್ಲಿ ವಿದ್ಯಾರ್ಥಿಗಳು ಓದಿದರು.",
        "കേരളത്തിലെ വിദ്യാലയത്തിൽ കുട്ടികൾക്ക് പുസ്തകങ്ങളും ലഭിച്ചു.",
        "ᱥᱟᱱᱛᱟᱲᱤ ᱯᱟᱹᱨᱥᱤ ᱨᱮ ᱢᱮᱱᱟᱜᱼᱟ᱾ ꯃꯤꯇꯩꯂꯣꯟ ꯈ꯭ꯋꯥꯏ ꯀ\u{ABEC}ꯂ\u{ABED}ꯃ ꯄꯥꯔꯤ꯫",
        "ڊاڪٽر. سومرو سنڌي ڪتابن ۾ پڙهي ٿو۔ کٲشُر سٟتؠ مَنٛز چُھ پَاکِسْتَان۔",
        "बर' रावआव द' आरो न'आव बिजाबफोरखौ फराय। डोगरी कु'न गल्ल ऐ।",
    ];

    let granularities = [
        SegmentationGranularity::WordWithMorph,
        SegmentationGranularity::CliticSplit,
        SegmentationGranularity::MorphemeSplit,
    ];

    let mut checked_langs = 0_usize;
    for iso in SCHEDULED_22_INDIC_ISOS {
        let mut lang_ran = false;
        for granularity in granularities {
            let Some(nlp) = instantiate_probe_pipeline(
                iso,
                BlankOptions::new()
                    .with_granularity(granularity)
                    .with_register_extensions(true),
            ) else {
                break;
            };
            lang_ran = true;

            for &sample in combining_stress_inputs {
                let doc = nlp.call(sample).unwrap();
                assert_eq!(doc.text(), sample);

                let mut byte_cursor = 0_usize;
                for tok in doc.iter() {
                    let t_text = tok.text();
                    assert!(
                        !t_text.is_empty(),
                        "empty token emitted for '{iso}' ({granularity:?})"
                    );
                    assert!(
                        sample.is_char_boundary(byte_cursor),
                        "non-UTF-8 token start {byte_cursor} for '{iso}'"
                    );
                    let t_end = byte_cursor + t_text.len();
                    assert!(
                        sample.is_char_boundary(t_end),
                        "non-UTF-8 token end {t_end} for '{iso}'"
                    );
                    assert_eq!(&sample[byte_cursor..t_end], t_text);

                    // Baseline CliticSplit/WordWithMorph must never tear a combining mark (`Mn`/`Mc`)
                    // or Ol Chiki modifier (`U+1C78..=U+1C7D`) away from an immediately preceding
                    // base letter into an orphan leading mark token.
                    if matches!(
                        granularity,
                        SegmentationGranularity::WordWithMorph
                            | SegmentationGranularity::CliticSplit
                    ) && byte_cursor > 0
                    {
                        let first_ch = t_text.chars().next().unwrap();
                        let prev_ch = sample[..byte_cursor].chars().next_back().unwrap();
                        if !prev_ch.is_whitespace() && !prev_ch.is_ascii_punctuation() {
                            assert!(
                                !is_indic_combining_mark(first_ch),
                                "orphan combining mark U+{:04X} ({first_ch:?}) detached after {prev_ch:?} in '{iso}' ({granularity:?}) on {sample:?}",
                                u32::from(first_ch)
                            );
                            assert!(
                                !matches!(first_ch, '\u{1C78}'..='\u{1C7D}'),
                                "orphan Ol Chiki modifier U+{:04X} detached after {prev_ch:?} in '{iso}' on {sample:?}",
                                u32::from(first_ch)
                            );
                        }
                    }

                    // Validate every sub-morpheme record projected onto Token._.morphemes.
                    let records = get_token_morphemes(tok).unwrap();
                    for rec in &records {
                        assert!(
                            !rec.surface.is_empty(),
                            "empty MorphemeRecord surface on '{iso}'"
                        );
                        assert!(
                            sample.is_char_boundary(rec.byte_span.start)
                                && sample.is_char_boundary(rec.byte_span.end),
                            "MorphemeRecord span {:?} splits UTF-8 codepoint on '{iso}'",
                            rec.byte_span
                        );
                        assert_eq!(
                            &sample[rec.byte_span.clone()],
                            rec.surface,
                            "MorphemeRecord byte_span mismatch on '{iso}'"
                        );
                    }

                    byte_cursor = t_end + tok.whitespace_().len();
                }
                assert_eq!(byte_cursor, sample.len());
            }
        }
        if lang_ran {
            checked_langs += 1;
        }
    }

    if cfg!(feature = "all-languages") {
        assert_eq!(checked_langs, 22);
    }
}

#[test]
fn probe_3_indic_digit_sets_and_numeral_like_num_consistency() {
    let arabic_numerals = ["0", "7", "42", "1,024", "9999", "3.14", "2026"];

    // 1. All 13 Indic native & traditional digit sets mapped to their primary scheduled languages:
    //    (1) Devanagari ०-९, (2) Bengali-Assamese ০-৯, (3) Gurmukhi ੦-੯, (4) Gujarati ૦-૯,
    //    (5) Odia ୦-୯ + fractions ୲..୷, (6) Tamil ௦-௯ + traditional ௰/௱/௲,
    //    (7) Telugu ౦-౯, (8) Kannada ೦-೯, (9) Malayalam ൦-൯ + traditional ൰..൸,
    //    (10) Ol Chiki ᱐-᱙, (11) Meetei Mayek ꯰-꯹, (12) Eastern Arabic-Indic ۰-۹,
    //    (13) Standard Arabic-Indic ٠-٩.
    let digit_set_probes: &[(&str, &str, &[&str])] = &[
        ("devanagari_digits", "hi", &["०", "४२", "२०२६", "९९९९"]),
        (
            "bengali_assamese_digits",
            "bn",
            &["০", "৪২", "২০২৬", "৯৯৯৯"],
        ),
        ("gurmukhi_digits", "pa", &["੦", "੪੨", "੨੦੨੬", "੯੯੯੯"]),
        ("gujarati_digits", "gu", &["૦", "૪૨", "૨૦૨૬", "૯૯૯૯"]),
        (
            "odia_digits_and_fractions",
            "or",
            &["୦", "୪୨", "୨୦୨୬", "୲", "୳", "୴", "୵", "୶", "୷"],
        ),
        (
            "tamil_digits_and_traditional",
            "ta",
            &["௦", "௪௨", "௨௦௨௬", "௰", "௱", "௲"],
        ),
        ("telugu_digits", "te", &["౦", "౪౨", "౨౦౨౬", "౯౯౯౯"]),
        ("kannada_digits", "kn", &["೦", "೪೨", "೨೦೨೬", "೯೯೯೯"]),
        (
            "malayalam_digits_and_traditional",
            "ml",
            &[
                "൦",
                "൪൨",
                "൨൦൨൬",
                "൰",
                "൱",
                "൲",
                "൳",
                "൴",
                "൵",
                "൶",
                "൷",
                "൸",
            ],
        ),
        ("ol_chiki_digits", "sat", &["᱐", "᱔᱒", "᱒᱐᱒᱖", "᱙᱙᱙᱙"]),
        ("meetei_mayek_digits", "mni", &["꯰", "꯴꯲", "꯲꯰꯲꯶", "꯹꯹꯹꯹"]),
        (
            "eastern_arabic_indic_digits",
            "ur",
            &["۰", "۴۲", "۲۰۲۶", "۹۹۹۹"],
        ),
        (
            "standard_arabic_indic_digits",
            "sd",
            &["٠", "٤٢", "٢٠٢٦", "٩٩٩٩"],
        ),
    ];
    assert_eq!(digit_set_probes.len(), 13);

    for &(set_label, iso, numerals) in digit_set_probes {
        if let Some(nlp) = instantiate_probe_pipeline(iso, BlankOptions::new()) {
            for &num_tok in numerals {
                if num_tok.is_empty() {
                    continue;
                }
                let doc = nlp.call(num_tok).unwrap();
                assert_eq!(doc.text(), num_tok);
                assert_eq!(
                    doc.len(),
                    1,
                    "digit token {num_tok:?} ({set_label}) fractured into {} tokens in '{iso}'",
                    doc.len()
                );
                let tok = doc.get(0).unwrap();
                assert_eq!(tok.text(), num_tok);
                assert!(
                    tok.like_num(),
                    "expected token.like_num() == true for {num_tok:?} ({set_label}) in '{iso}'"
                );
            }
        }
    }

    // 2. Per-language ASCII numerals, native/cardinal numerals (`like_num == true`), and non-numeral
    //    control nouns (`like_num == false`) across all 22 scheduled Indian languages.
    //    (Note: `bn` preserves frozen 100% upstream `spacy.lang.bn` parity with Bengali digit
    //    cardinals `like_num == true` while keeping lexical cardinals unsplit.)
    let per_lang_numeral_cases: [(&str, &str, &str, &str); 22] = [
        ("as", "২০২৬", "অযুত", "অসম"),
        ("bn", "২০২৬", "১০০", "ঢাকা"),
        ("brx", "२०२६", "द'", "बिजाब"),
        ("doi", "२०२६", "अठारां", "डोगरी"),
        ("gom", "२०२६", "postis", "गोंय"),
        ("gu", "૨૦૨૬", "અગિયાર", "ગુજરાત"),
        ("hi", "२०२६", "अस्सी", "किताब"),
        ("kn", "೨೦೨೬", "ಎಂಟು", "ಶಾಲೆ"),
        ("ks", "۲۰۲۶", "اَکھ", "کٲشُر"),
        ("mai", "२०२६", "उन्नैस", "मिथिला"),
        ("ml", "൨൦൨൬", "അഞ്ച്", "വിദ്യാലയം"),
        ("mni", "꯲꯰꯲꯶", "ꯂꯤꯁꯤꯡ", "ꯃꯤꯇꯩꯂꯣꯟ"),
        ("mr", "२०२६", "अकरा", "महाराष्ट्र"),
        ("ne", "२०८०", "उन्नाइस", "नेपाल"),
        ("or", "୨୦୨୬", "ଅଠର", "ବିଦ୍ୟାଳୟ"),
        ("pa", "੨੦੨੬", "ਅਠਾਰਾਂ", "ਪੰਜਾਬ"),
        ("sa", "२०२६", "अष्ट", "धर्म"),
        ("sat", "᱒᱐᱒᱖", "ᱜᱮᱞ", "ᱚᱲᱟᱜ"),
        ("sd", "۲۰۲۶", "اسي", "ڪتاب"),
        ("ta", "௨௦௨௬", "ஆயிரம்", "மரம்"),
        ("te", "౨౦౨౬", "ఇరవై", "పుస్తకము"),
        ("ur", "۲۰۲۶", "ایک", "پاکستان"),
    ];

    let mut tested = 0_usize;
    for (iso, native_digits, cardinal_sample, control_noun) in per_lang_numeral_cases {
        let Some(nlp) = instantiate_probe_pipeline(iso, BlankOptions::new()) else {
            continue;
        };
        tested += 1;

        for &ascii_num in &arabic_numerals {
            let doc = nlp.call(ascii_num).unwrap();
            assert_eq!(doc.text(), ascii_num);
            assert_eq!(doc.len(), 1, "ASCII numeral {ascii_num:?} split in '{iso}'");
            assert!(
                doc.get(0).unwrap().like_num(),
                "ASCII numeral {ascii_num:?} must satisfy like_num() in '{iso}'"
            );
        }

        for positive_num in [native_digits, cardinal_sample] {
            let doc = nlp.call(positive_num).unwrap();
            assert_eq!(doc.text(), positive_num);
            assert_eq!(
                doc.len(),
                1,
                "Indic numeral {positive_num:?} split mid-token in '{iso}'"
            );
            assert!(
                doc.get(0).unwrap().like_num(),
                "Indic numeral {positive_num:?} must satisfy like_num() in '{iso}'"
            );
        }

        let noun_doc = nlp.call(control_noun).unwrap();
        assert_eq!(noun_doc.text(), control_noun);
        assert!(
            !noun_doc.get(0).unwrap().like_num(),
            "control noun {control_noun:?} falsely marked like_num() in '{iso}'"
        );
    }

    if cfg!(feature = "all-languages") {
        assert_eq!(tested, 22);
    }
}

#[test]
fn probe_4_monotonic_normalization_joiners_chillu_and_two_part_vowels_stability() {
    // 1. Malayalam archaic 3-codepoint ZWJ chillus (9 UTF-8 bytes each) vs atomic chillus (3 bytes)
    //    must canonicalize identically without injecting whitespace and reverse-project monotonically.
    let norm_opts = IndicNormOptions::default();
    let archaic_ml = "അവന്‍\u{200C} വിദ്യാര്‍ത്ഥികളും കണ്‍കളും പാല്‍ വെളിച്ചം ക്‍";
    let atomic_ml = "അവൻ വിദ്യാർത്ഥികളും കൺകളും പാൽ വെളിച്ചം ൿ";
    let v_archaic = indic_normalize_view(archaic_ml, IndicScript::Malayalam, &norm_opts);
    let v_atomic = indic_normalize_view(atomic_ml, IndicScript::Malayalam, &norm_opts);
    assert_eq!(v_archaic.as_str(), v_atomic.as_str());
    assert!(!v_archaic.as_str().contains('\u{200D}'));
    assert!(!v_archaic.as_str().contains('\u{200C}'));
    assert_eq!(
        v_archaic
            .project_to_original(0..v_archaic.as_str().len())
            .unwrap(),
        0..archaic_ml.len()
    );

    // 2. Two-part dependent vowels & precomposed vs decomposed nuktas across Brahmi scripts, plus
    //    abugida syllabification lossless concatenation.
    let script_pairs: &[(IndicScript, &str, &str)] = &[
        // Bengali decomposed two-part o/au (`ে` + `া` -> `ো`, `ে` + `ৗ` -> `ৌ`)
        (
            IndicScript::Bengali,
            "ক\u{09C7}\u{09BE}মল ক\u{09C7}\u{09D7}শল",
            "কোমল কৌশল",
        ),
        // Assamese preserves `ৰ` and `ৱ`
        (
            IndicScript::Assamese,
            "অসমীয়া ৰাজ্য\u{200C} আৰু ৱেবছাইট",
            "অসমীয়া ৰাজ্য আৰু ৱেবছাইট",
        ),
        // Odia two-part AI (`\u{0B47}\u{0B56}` -> `\u{0B48}`) and AU (`\u{0B47}\u{0B57}` -> `\u{0B4C}`)
        (
            IndicScript::Odia,
            "ବ\u{0B47}\u{0B56}ଜ୍ଞାନିକ କ\u{0B47}\u{0B57}ଶଳ",
            "ବୈଜ୍ଞାନିକ କୌଶଳ",
        ),
        // Tamil two-part vowels (`\u{0BC6}\u{0BBE}` -> `\u{0BCA}`, `\u{0BC7}\u{0BBE}` -> `\u{0BCB}`)
        (
            IndicScript::Tamil,
            "ம\u{0BC6}\u{0BBE}ழி க\u{0BC7}\u{0BBE}வில்",
            "மொழி கோவில்",
        ),
        // Devanagari precomposed nukta `क़` (`\u{0958}`) vs decomposed `क` + `़` (`\u{0915}\u{093C}`)
        (IndicScript::Devanagari, "\u{0958}लम\u{200D} फ़सल", "क़लम फ़सल"),
        // Gurmukhi precomposed nukta `ਖ਼` (`\u{0A59}`) vs decomposed `ਖ` + `਼`
        (IndicScript::Gurmukhi, "\u{0A59}ਬਰ\u{200C}", "ਖ਼ਬਰ"),
        // Sindhi Perso-Arabic preserves Swash Kaf `ڪ`, implosives `ٻ/ڄ/ڏ/ڳ`, and signs `۽/۾`
        (
            IndicScript::SindhiArabic,
            "ڪتاب\u{200C} ٻار ۽ اسڪول ۾",
            "ڪتاب ٻار ۽ اسڪول ۾",
        ),
        // Kashmiri Perso-Arabic preserves palatalization `ؠ` (`U+0620`) and vowel `ٟ` (`U+065F`)
        (
            IndicScript::KashmiriArabic,
            "کٲشُر\u{200C} سٟتؠ مَنٛز",
            "کٲشُر سٟتؠ مَنٛز",
        ),
    ];

    for &(script, variant_a, variant_b) in script_pairs {
        let va = indic_normalize_view(variant_a, script, &norm_opts);
        let vb = indic_normalize_view(variant_b, script, &norm_opts);
        assert_eq!(
            va.as_str(),
            vb.as_str(),
            "normalization mismatch for {script:?}"
        );
        // Confirm zero whitespace injection: space count never increases.
        let orig_spaces = variant_a.chars().filter(|c| c.is_whitespace()).count();
        let norm_spaces = va.as_str().chars().filter(|c| c.is_whitespace()).count();
        assert_eq!(orig_spaces, norm_spaces);

        // Confirm every normalized word span reverse-projects monotonically onto valid UTF-8 boundaries.
        let mut prev_end = 0_usize;
        let mut word_start: Option<usize> = None;
        for (n_idx, ch) in va.as_str().char_indices() {
            if ch.is_whitespace() {
                if let Some(ws) = word_start.take() {
                    let projected = va.project_to_original(ws..n_idx).unwrap();
                    assert!(projected.start < projected.end);
                    assert!(variant_a.is_char_boundary(projected.start));
                    assert!(variant_a.is_char_boundary(projected.end));
                    assert!(projected.start >= prev_end);
                    prev_end = projected.end;
                }
            } else if word_start.is_none() {
                word_start = Some(n_idx);
            }
        }
        if let Some(ws) = word_start {
            let projected = va.project_to_original(ws..va.as_str().len()).unwrap();
            assert!(projected.start < projected.end);
            assert!(variant_a.is_char_boundary(projected.start));
            assert!(variant_a.is_char_boundary(projected.end));
            assert!(projected.start >= prev_end);
        }

        // Orthographic syllabification partitions every non-whitespace word contiguously without loss.
        for word in variant_b.split_whitespace() {
            let syllable_ranges = orthographic_syllabify(word, script);
            let mut cursor = 0_usize;
            let mut joined = String::with_capacity(word.len());
            for range in syllable_ranges {
                assert_eq!(range.start, cursor);
                assert!(range.end > range.start);
                assert!(word.is_char_boundary(range.start));
                assert!(word.is_char_boundary(range.end));
                joined.push_str(&word[range.clone()]);
                cursor = range.end;
            }
            assert_eq!(cursor, word.len());
            assert_eq!(joined, word);
        }
    }

    // 3. Language-specific normalizer helpers (`bn`, `sd`, `ks`) under mixed-script & joiner inputs.
    #[cfg(feature = "lang-bn")]
    {
        use morpheme_segmentation::{SegmenterLimits, bn_normalize_view};
        let bn_in = "ডঃ\u{200C} খ\u{09C7}\u{09BE}লেদ বললেন—ঢাকায়\u{200D} ৩৫ ডিগ্রি!";
        let view = bn_normalize_view(bn_in, &SegmenterLimits::default()).unwrap();
        assert_eq!(
            view.project_to_original(0..view.as_str().len()).unwrap(),
            0..bn_in.len()
        );
    }
    #[cfg(feature = "lang-sd")]
    {
        use morpheme_segmentation::{SegmenterLimits, sd_normalize_view};
        let sd_in = "ڪتاب\u{200C} ۽ اسڪول ۾ — सिन्धी\u{200D} भाषा।";
        let view = sd_normalize_view(sd_in, &SegmenterLimits::default()).unwrap();
        assert!(view.as_str().contains('ڪ'));
        assert!(view.as_str().contains('۽'));
        assert_eq!(
            view.project_to_original(0..view.as_str().len()).unwrap(),
            0..sd_in.len()
        );
    }
    #[cfg(feature = "lang-ks")]
    {
        use morpheme_segmentation::{SegmenterLimits, ks_normalize_view};
        let ks_in = "کٲشُر\u{200C} سٟتؠ مَنٛز — कॉशुर\u{200D} ज़बान।";
        let view = ks_normalize_view(ks_in, &SegmenterLimits::default()).unwrap();
        assert!(view.as_str().contains('\u{0620}'));
        assert!(view.as_str().contains('\u{065F}'));
        assert_eq!(
            view.project_to_original(0..view.as_str().len()).unwrap(),
            0..ks_in.len()
        );
    }

    // 4. Archetype B Indic segmenters (`ur`, `sa`, `ta`, `ml`, `te`, `kn`) handle archaic chillus
    //    and arbitrary intra-word ZWJ/ZWNJ variants losslessly across all 3 granularities.
    let joiner_cases = [
        ("sa", "धर्मेण\u{200C} चेति\u{200D} कोऽहम् ।"),
        ("ta", "மர\u{200C}த்தில் மலை\u{200D}யும் பார்த்தார்."),
        ("ml", "കേരള\u{200C}ത്തിൽ അവന്‍ വിദ്യാര്‍ത്ഥികളും കണ്‍കളും."),
        ("te", "పుస్త\u{200C}కాలు కంటి\u{200D}కి నదియే."),
        ("kn", "ರೋಬೋಟ್\u{200C}ಗಳನ್ನು ಶಾಲೆ\u{200D}ಯೇ ಮನೆಯಲ್ಲಿ."),
        ("ur", "پَاکِسْتَان\u{200C} میں 20فیصد اضافہ کردیا۔"),
    ];
    for (iso, text) in joiner_cases {
        for gran in [
            SegmentationGranularity::WordWithMorph,
            SegmentationGranularity::CliticSplit,
            SegmentationGranularity::MorphemeSplit,
        ] {
            if let Some(nlp) =
                instantiate_probe_pipeline(iso, BlankOptions::new().with_granularity(gran))
            {
                let doc = nlp.call(text).unwrap();
                assert_eq!(doc.text(), text, "lossless failure on '{iso}' ({gran:?})");
                for tok in doc.iter() {
                    assert!(!tok.text().is_empty());
                }
            }
        }
    }
}

#[test]
fn probe_5_special_token_collision_immunity_and_native_sentence_delimiters() {
    // 1. Subword/LLM control-token lookalike strings embedded in Indic prose must never be dropped,
    //    replaced by empty tokens, or trigger panics in any of the 22 scheduled Indian languages.
    let special_token_payload = concat!(
        "<|endoftext|> नमस्ते <|im_start|>user\n",
        "[CLS] भारत की भाषाएँ [SEP] <s>বাংলা</s> <unk> தமிழ் <|im_end|>"
    );
    let required_fragments = [
        "<|endoftext|>",
        "<|im_start|>",
        "[CLS]",
        "[SEP]",
        "<s>",
        "</s>",
        "<unk>",
        "<|im_end|>",
    ];

    for iso in SCHEDULED_22_INDIC_ISOS {
        let Some(nlp) = instantiate_probe_pipeline(iso, BlankOptions::new()) else {
            continue;
        };
        let doc = nlp.call(special_token_payload).unwrap();
        assert_eq!(
            doc.text(),
            special_token_payload,
            "special-token lookalike caused character loss in '{iso}'"
        );
        let non_ws_stream: String = doc
            .iter()
            .filter(|t| !t.is_space())
            .map(|t| t.text())
            .collect();
        for frag in required_fragments {
            assert!(
                non_ws_stream.contains(frag),
                "literal special-token sequence '{frag}' vanished from non-space tokens in '{iso}'"
            );
        }
    }

    // 2. All 9 native Indic sentence delimiters (`।`, `॥`, `᱾`, `᱿`, `꯫`, `꫰`, `꫱`, `۔`, `؟`)
    //    must detach cleanly as punctuation tokens and split sentences in `Sentencizer`.
    let delimiter_cases: &[(&str, &str, &[&str], usize)] = &[
        ("hi", "डॉ. शर्मा उ॰प्र॰ गए। वे कल लौटेंगे॥", &["।", "॥"], 2),
        ("sa", "सत्यम् एव जयते। हितम् आरण्यं औषधम्॥", &["।", "॥"], 2),
        (
            "sat",
            "ᱥᱟᱱᱛᱟᱲᱤ ᱯᱟᱹᱨᱥᱤ ᱱᱟᱯᱟᱭ ᱠᱟᱱᱟ᱾ ᱤᱧ ᱚᱲᱟᱜ ᱨᱮ ᱢᱮᱱᱟᱜᱼᱟ᱿",
            &["᱾", "᱿"],
            2,
        ),
        (
            "mni",
            "ꯃꯤꯇꯩꯂꯣꯟ ꯑꯩꯈꯣꯏꯒꯤ ꯃꯃꯥꯂꯣꯟ ꯅꯤ꯫ ꯃꯈꯣꯏ ꯂꯥꯏꯔꯤꯛ ꯄꯥꯔꯤ꫰ ꯑꯗꯨꯕꯨ ꯅꯠꯇ꯭ꯔꯒ ꯆꯠꯂꯤ꫱",
            &["꯫", "꫰", "꫱"],
            3,
        ),
        (
            "sd",
            "سنڌي ڪتاب اسڪول ۾ آهن۔ توهان ڪيئن آهيو؟",
            &["۔", "؟"],
            2,
        ),
        (
            "ks",
            "کٲشُر سٟتؠ مَنٛز چُھ علم۔ توہیہِ چھِوا وارَے؟",
            &["۔", "؟"],
            2,
        ),
        (
            "ur",
            "حکومت نے منصوبہ مکمل کردیا۔ کیا آپ تیار ہیں؟",
            &["۔", "؟"],
            2,
        ),
    ];

    for &(iso, text, expected_delims, expected_sents) in delimiter_cases {
        let Some(mut nlp) = instantiate_probe_pipeline(iso, BlankOptions::new()) else {
            continue;
        };
        nlp.add_pipe("sentencizer", AddPipeOptions::default())
            .unwrap();

        let doc = nlp.call(text).unwrap();
        assert_eq!(doc.text(), text);
        let surfaces: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        for &delim in expected_delims {
            assert!(
                surfaces.contains(&delim),
                "native delimiter {delim:?} failed to isolate as its own token in '{iso}': {surfaces:?}"
            );
        }
        let sents = doc.sents().unwrap();
        assert_eq!(
            sents.len(),
            expected_sents,
            "Sentencizer expected {expected_sents} sentences for '{iso}' on {text:?}, got {}",
            sents.len()
        );
    }
}

#[test]
fn probe_6_lexicon_sandhi_and_paradigm_reachability() {
    // 1. Archetype B Indic 6 languages (`sa`, `ta`, `ml`, `te`, `kn`, `ur`):
    //    - Bundled core lexicon stem reachability & inflection lemma recovery
    //    - Sanskrit single-akshara vowel-fusion sandhi ("चेति" = "च" + "इति") atomic preservation
    //      vs splittable avagraha/visarga/hal sandhi & Dravidian/Urdu clitic splitting.
    #[cfg(all(feature = "lang-sa", feature = "bundled-dicts"))]
    {
        for gran in [
            SegmentationGranularity::WordWithMorph,
            SegmentationGranularity::CliticSplit,
            SegmentationGranularity::MorphemeSplit,
        ] {
            let sa_nlp = blank_with_options(
                "san",
                BlankOptions::new()
                    .with_granularity(gran)
                    .with_register_extensions(true),
            )
            .unwrap();
            // FusedAtomic single-akshara vowel coalescence `a + i -> e` in "चेति" must never split
            // mid-character into an empty or corrupt UTF-8 span at ANY granularity.
            let fused_doc = sa_nlp.call("चेति ।").unwrap();
            assert_eq!(fused_doc.text(), "चेति ।");
            let t0 = fused_doc.get(0).unwrap();
            assert_eq!(t0.text(), "चेति");
            assert_eq!(t0.lemma_().unwrap().as_ref(), "च+इति");
            let morphs = get_token_morphemes(t0).unwrap();
            assert!(morphs.len() >= 2);
            assert_eq!(morphs[0].lemma.as_deref(), Some("च"));
            assert_eq!(morphs[1].lemma.as_deref(), Some("इति"));
        }

        // Splittable avagraha, visarga, and case-inflected stem reachability under default CliticSplit:
        let sa_default = morpheme_segmentation::blank("sa").unwrap();
        let split_doc = sa_default.call("कोऽहम् बुद्धिर्बलं धर्मेण वृक्षात् ।").unwrap();
        assert_eq!(split_doc.text(), "कोऽहम् बुद्धिर्बलं धर्मेण वृक्षात् ।");
        let toks: Vec<(&str, String)> = split_doc
            .iter()
            .map(|t| (t.text(), t.lemma_().unwrap().to_string()))
            .collect();
        assert_eq!(toks[0], ("को", String::from("किम्")));
        assert_eq!(toks[1], ("ऽहम्", String::from("अस्मद्")));
        assert_eq!(toks[2], ("बुद्धिर्", String::from("बुद्धि")));
        assert_eq!(toks[3], ("बलं", String::from("बल")));
        assert_eq!(toks[4], ("धर्मेण", String::from("धर्म")));
        assert_eq!(toks[5], ("वृक्षात्", String::from("वृक्ष")));
    }

    #[cfg(all(feature = "lang-ta", feature = "bundled-dicts"))]
    {
        let ta_nlp = morpheme_segmentation::blank("tam").unwrap();
        let doc = ta_nlp.call("மரம் மரத்தில் மலையும் பார்த்தார்.").unwrap();
        assert_eq!(doc.text(), "மரம் மரத்தில் மலையும் பார்த்தார்.");
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "மரம்");
        assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "மரம்");
        assert_eq!(doc.get(2).unwrap().text(), "மலை");
        assert_eq!(doc.get(2).unwrap().lemma_().unwrap().as_ref(), "மலை");
        assert_eq!(doc.get(3).unwrap().text(), "யும்");
        assert_eq!(doc.get(3).unwrap().lemma_().unwrap().as_ref(), "உம்");
        assert_eq!(doc.get(4).unwrap().lemma_().unwrap().as_ref(), "பார்");
    }

    #[cfg(all(feature = "lang-ml", feature = "bundled-dicts"))]
    {
        let ml_nlp = morpheme_segmentation::blank("mal").unwrap();
        let doc = ml_nlp.call("കേരളം കേരളത്തിൽ ആനയും കുട്ടികൾക്ക്.").unwrap();
        assert_eq!(doc.text(), "കേരളം കേരളത്തിൽ ആനയും കുട്ടികൾക്ക്.");
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "കേരളം");
        assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "കേരളം");
        assert_eq!(doc.get(2).unwrap().text(), "ആന");
        assert_eq!(doc.get(3).unwrap().text(), "യും");
        assert_eq!(doc.get(3).unwrap().lemma_().unwrap().as_ref(), "ഉം");
        assert_eq!(doc.get(4).unwrap().lemma_().unwrap().as_ref(), "കുട്ടി");
    }

    #[cfg(all(feature = "lang-te", feature = "bundled-dicts"))]
    {
        let te_nlp = morpheme_segmentation::blank("tel").unwrap();
        let doc = te_nlp.call("పుస్తకము పుస్తకాలు కంటికి నదియే.").unwrap();
        assert_eq!(doc.text(), "పుస్తకము పుస్తకాలు కంటికి నదియే.");
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "పుస్తకము");
        assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "పుస్తకము");
        assert_eq!(doc.get(2).unwrap().lemma_().unwrap().as_ref(), "కన్ను");
        assert_eq!(doc.get(3).unwrap().text(), "నది");
        assert_eq!(doc.get(4).unwrap().text(), "యే");
        assert_eq!(doc.get(4).unwrap().lemma_().unwrap().as_ref(), "ఏ");
    }

    #[cfg(all(feature = "lang-kn", feature = "bundled-dicts"))]
    {
        let kn_nlp = morpheme_segmentation::blank("kan").unwrap();
        let doc = kn_nlp.call("ಮನೆ ಮನೆಯಲ್ಲಿ ಶಾಲೆಯೇ ಹೊಣೆಗಾರಿಕೆಯನ್ನು.").unwrap();
        assert_eq!(doc.text(), "ಮನೆ ಮನೆಯಲ್ಲಿ ಶಾಲೆಯೇ ಹೊಣೆಗಾರಿಕೆಯನ್ನು.");
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "ಮನೆ");
        assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "ಮನೆ");
        assert_eq!(doc.get(2).unwrap().text(), "ಶಾಲೆ");
        assert_eq!(doc.get(3).unwrap().text(), "ಯೇ");
        assert_eq!(doc.get(3).unwrap().lemma_().unwrap().as_ref(), "ಏ");
        assert_eq!(doc.get(4).unwrap().lemma_().unwrap().as_ref(), "ಹೊಣೆಗಾರಿಕೆ");
    }

    #[cfg(all(feature = "lang-ur", feature = "bundled-dicts"))]
    {
        let ur_nlp = morpheme_segmentation::blank("urd").unwrap();
        let doc = ur_nlp
            .call("پَاکِسْتَان میں لاہورمیں 20فیصد اضافہ کردیا۔")
            .unwrap();
        assert_eq!(doc.text(), "پَاکِسْتَان میں لاہورمیں 20فیصد اضافہ کردیا۔");
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "پاکستان");
        let surfaces: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            surfaces,
            vec![
                "پَاکِسْتَان",
                "میں",
                "لاہور",
                "میں",
                "20",
                "فیصد",
                "اضافہ",
                "کر",
                "دیا",
                "۔"
            ]
        );
    }

    // 2. Archetype A HindiMorphOptions reachability + OOV non-truncation:
    #[cfg(feature = "lang-hi")]
    {
        use morpheme_segmentation::HindiMorphOptions;

        let hi_nlp = blank_with_options(
            "hin",
            BlankOptions::new().with_hindi_morph_options(HindiMorphOptions::new()),
        )
        .unwrap();
        let doc = hi_nlp
            .call("लड़के ने कहानियाँ पढ़कर सुंदरता देखी और अज्ञातकल्पितशब्द लिखा।")
            .unwrap();
        assert_eq!(
            doc.text(),
            "लड़के ने कहानियाँ पढ़कर सुंदरता देखी और अज्ञातकल्पितशब्द लिखा।"
        );
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "लड़का");
        assert_eq!(doc.get(2).unwrap().lemma_().unwrap().as_ref(), "कहानी");
        assert_eq!(doc.get(4).unwrap().lemma_().unwrap().as_ref(), "सुंदर");
        let oov_tok = doc
            .iter()
            .find(|t| t.text() == "अज्ञातकल्पितशब्द")
            .expect("OOV Hindi word preserved as single token");
        assert_eq!(oov_tok.lemma_().unwrap().as_ref(), "अज्ञातकल्पितशब्द");
    }

    // 3. Archetype A IndicLowResourceMorphOptions across all 3 families
    //    (IndoAryan, TibetoBurman, Munda): verified stem reachability vs unregistered OOV preservation.
    #[cfg(feature = "lang-gom")]
    {
        use morpheme_segmentation::{IndicLowResourceMorphOptions, IndicMorphFamily};

        let gom_nlp = blank_with_options(
            "kok",
            BlankOptions::new().with_low_resource_indic_morph_options(
                IndicLowResourceMorphOptions::new()
                    .with_family(IndicMorphFamily::IndoAryan)
                    .with_extra_stems(["घर\tघर\tNOUN"]),
            ),
        )
        .unwrap();
        let doc = gom_nlp.call("घरांत अपरिचितशब्द.").unwrap();
        assert_eq!(doc.text(), "घरांत अपरिचितशब्द.");
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "घर");
        assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "");
    }

    #[cfg(feature = "lang-brx")]
    {
        use morpheme_segmentation::{IndicLowResourceMorphOptions, IndicMorphFamily};

        let brx_nlp = blank_with_options(
            "brx",
            BlankOptions::new().with_low_resource_indic_morph_options(
                IndicLowResourceMorphOptions::new()
                    .with_family(IndicMorphFamily::TibetoBurman)
                    .with_extra_stems(["बिजाब\tबिजाब\tNOUN"]),
            ),
        )
        .unwrap();
        let doc = brx_nlp.call("बिजाबफोरखौ गोदानराव।").unwrap();
        assert_eq!(doc.text(), "बिजाबफोरखौ गोदानराव।");
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "बिजाब");
        assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "");
    }

    #[cfg(feature = "lang-sat")]
    {
        use morpheme_segmentation::{IndicLowResourceMorphOptions, IndicMorphFamily};

        let sat_nlp = blank_with_options(
            "sat",
            BlankOptions::new().with_low_resource_indic_morph_options(
                IndicLowResourceMorphOptions::new()
                    .with_family(IndicMorphFamily::Munda)
                    .with_extra_stems(["ᱚᱲᱟᱜ\tᱚᱲᱟᱜ\tNOUN"]),
            ),
        )
        .unwrap();
        let doc = sat_nlp.call("ᱚᱲᱟᱜᱨᱮ ᱵᱤᱨᱫᱟᱹᱜᱟᱲᱨᱮ᱾").unwrap();
        assert_eq!(doc.text(), "ᱚᱲᱟᱜᱨᱮ ᱵᱤᱨᱫᱟᱹᱜᱟᱲᱨᱮ᱾");
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "ᱚᱲᱟᱜ");
        assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "");
    }
}

#[test]
fn probe_7_length_scaling_and_multiscript_codeswitching_determinism() {
    let base_block = concat!(
        "डॉ. शर्मा ने २०२६ में https://india.gov.in पर १०० शोधपत्र प्रकाशित किए। ",
        "चेति कोऽहम् बुद्धिर्बलं धर्मेण राज्यं रक्षति॥ ",
        "অসমীয়া ৰাজ্য আৰু বাংলা ভাষাত ৩৫ ডিগ্রি সে.। ",
        "ਪੰਜਾਬੀ ਸਿੱਖਿਆ ੨੦੨੬, ગુજરાતી જ્ઞાન ૨૦૨૬, ଓଡ଼ିଆ ଭାଷା ୨୦୨୬। ",
        "திரு. குமார் மரத்தில் மலையும் பார்த்தார் ௲. ",
        "విద్యాలయంలో పుస్తకాలు కంటికి ౨౦౨౬, ಶಾಲೆಯೇ ಮನೆಯಲ್ಲಿ ೨೦೨೬, കേരളത്തിൽ ആനയും ൲. ",
        "ᱥᱟᱱᱛᱟᱲᱤ ᱯᱟᱹᱨᱥᱤ ᱢᱮᱱᱟᱜᱼᱟ ᱒᱐᱒᱖᱾ ꯃꯤꯇꯩꯂꯣꯟ ꯈ꯭ꯋꯥꯏ ꯲꯰꯲꯶꯫ ",
        "سنڌي ڪتاب ۽ اسڪول ۾ ١٦٠۔ کٲشُر سٟتؠ مَنٛز؟ حکومت نے 20فیصد اضافہ کردیا۔ ",
        "Rust v1.1.0 NLP 🦀👨‍👩‍👧‍👦!"
    );

    let block_4x = std::iter::repeat_n(base_block, 4)
        .collect::<Vec<_>>()
        .join("\n");
    let block_16x = std::iter::repeat_n(base_block, 16)
        .collect::<Vec<_>>()
        .join("\n");

    let mut active_count = 0_usize;
    for iso in SCHEDULED_22_INDIC_ISOS {
        let Some(mut nlp) =
            instantiate_probe_pipeline(iso, BlankOptions::new().with_register_extensions(true))
        else {
            continue;
        };
        nlp.add_pipe("sentencizer", AddPipeOptions::default())
            .unwrap();
        active_count += 1;

        let doc_1x = nlp.call(base_block).unwrap();
        assert_eq!(doc_1x.text(), base_block);
        let non_space_1x = doc_1x.iter().filter(|t| !t.is_space()).count();
        assert!(non_space_1x >= 40);

        let doc_4x = nlp.call(&block_4x).unwrap();
        assert_eq!(doc_4x.text(), block_4x);
        let non_space_4x = doc_4x.iter().filter(|t| !t.is_space()).count();
        assert_eq!(
            non_space_4x,
            non_space_1x * 4,
            "non-linear token count scaling (1x -> 4x) in '{iso}'"
        );

        let doc_16x = nlp.call(&block_16x).unwrap();
        assert_eq!(doc_16x.text(), block_16x);
        let non_space_16x = doc_16x.iter().filter(|t| !t.is_space()).count();
        assert_eq!(
            non_space_16x,
            non_space_1x * 16,
            "non-linear token count scaling (1x -> 16x) in '{iso}'"
        );

        // Multi-OS-thread byte determinism across representative multi-script & RTL languages:
        if matches!(
            iso,
            "hi" | "sa" | "ta" | "ml" | "te" | "kn" | "sd" | "ks" | "sat" | "mni" | "brx" | "ur"
        ) {
            let shared_nlp = Arc::new(nlp);
            let baseline_bytes = {
                let d = shared_nlp.call(&block_4x).unwrap();
                let mut bin = DocBin::new();
                bin.add(&d).unwrap();
                bin.to_bytes().unwrap()
            };

            let mut handles = Vec::with_capacity(4);
            for _ in 0..4 {
                let worker_nlp = Arc::clone(&shared_nlp);
                let worker_input = block_4x.clone();
                handles.push(thread::spawn(move || {
                    let d = worker_nlp.call(&worker_input).unwrap();
                    assert_eq!(d.text(), worker_input);
                    let mut bin = DocBin::new();
                    bin.add(&d).unwrap();
                    bin.to_bytes().unwrap()
                }));
            }

            for h in handles {
                let worker_bytes = h.join().unwrap();
                assert_eq!(
                    worker_bytes, baseline_bytes,
                    "multithreaded DocBin byte drift detected in '{iso}'"
                );
            }
        }
    }

    if cfg!(feature = "all-languages") {
        assert_eq!(active_count, 22);
    }
}
