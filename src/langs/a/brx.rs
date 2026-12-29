//! Bodo (`brx`) Archetype A Devanagari rule-pack language specification.
//!
//! Compiles Devanagari punctuation, single and double dandas (`।`/`॥`), abbreviations (`डॉ.`,
//! `प्रो.`, `श्री.`, `कि.मी.`), glottal-stop apostrophe preservation (`द'`, `न'`, `ल'`, `न'आव`),
//! clean-room Tibeto-Burman reference-grammar closed-class stop words ([`BRX_STOP_WORDS`]), and
//! Bodo Devanagari numeral detection ([`brx_like_num`], including native cardinals `से`, `नै`,
//! `थाम`, `ब्रै`, `बा`, `द'`, `स्नि`, `दाइन`, `गु`, `जि`, `जौ`, `रोजा`).

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::{
    build_devanagari_apostrophe_safe_infixes, build_devanagari_apostrophe_safe_suffixes,
    build_indic_prefixes,
};

// DD:F-3 — Preserve Devanagari combining marks and Bodo glottal-stop apostrophe words (द', न', ल') without splitting.
// DD:DQ-83 — Keep internal cardinal lookup tables and helper predicates private to this module.
// DD:DQ-88 — Keep Archetype A Bodo rule-pack free of bundled .zlib open-class archives.
// DD:DQ-103 — Activate Bodo (brx) in LANGUAGE_CATALOG as an implemented scheduled Indic language.
// DD:DQ-104 — Build clean-room Tibeto-Burman Bodo closed-class stop words and cardinal numeral tables.
// DD:DQ-107 — Protect Bodo glottal-stop apostrophe words and bind dandas, abbreviations, and numerals in brx_language_spec.
// DD:O-5 — Fulfill scheduled Indic language pack implementation for Bodo (brx).

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("ई.", &[StaticExceptionToken::with_norm("ई.", "ईस्वी")]),
    StaticExceptionRule::new(
        "कि.मी.",
        &[StaticExceptionToken::with_norm("कि.मी.", "किलोमीटर")],
    ),
    StaticExceptionRule::new("डॉ.", &[StaticExceptionToken::with_norm("डॉ.", "डॉक्टर")]),
    StaticExceptionRule::new("डॉ॰", &[StaticExceptionToken::with_norm("डॉ॰", "डॉक्टर")]),
    StaticExceptionRule::new("प्रो.", &[StaticExceptionToken::with_norm("प्रो.", "प्रोफेसर")]),
    StaticExceptionRule::new("रु.", &[StaticExceptionToken::with_norm("रु.", "रुपया")]),
    StaticExceptionRule::new("श्री.", &[StaticExceptionToken::with_norm("श्री.", "श्रीमान")]),
    StaticExceptionRule::new(
        "श्रीमती.",
        &[StaticExceptionToken::with_norm("श्रीमती.", "श्रीमती")],
    ),
    StaticExceptionRule::new("श्री॰", &[StaticExceptionToken::with_norm("श्री॰", "श्रीमान")]),
    StaticExceptionRule::new("स्व.", &[StaticExceptionToken::with_norm("स्व.", "स्वर्गीय")]),
];

/// Sorted Bodo closed-class stop-word table (`86` Devanagari entries).
pub const BRX_STOP_WORDS: &[&str] = &[
    "आं",
    "आंखौ",
    "आंनि",
    "आंनो",
    "आरो",
    "आव",
    "उनाव",
    "एबा",
    "खौ",
    "गाबोन",
    "गाव",
    "गावनि",
    "गासै",
    "गासैबो",
    "गाहायाव",
    "गेजेराव",
    "गैया",
    "गैयै",
    "गोनां",
    "जागोन",
    "जाबाय",
    "जाहाथे",
    "जेबो",
    "जों",
    "जोंखौ",
    "जोंनि",
    "थां",
    "थाखाय",
    "दं",
    "दङ",
    "दा",
    "दिनै",
    "नंगौ",
    "नङा",
    "नाथाय",
    "नि",
    "निफ्राय",
    "नो",
    "नों",
    "नोंखौ",
    "नोंथां",
    "नोंथांमोन",
    "नोंनि",
    "नोंसोर",
    "फै",
    "बबे",
    "बबेयाव",
    "बादि",
    "बाहेराव",
    "बि",
    "बिखौ",
    "बिनि",
    "बियो",
    "बिसोर",
    "बे",
    "बेखायनो",
    "बेखौ",
    "बेनि",
    "बेफोर",
    "बेयाव",
    "बेयो",
    "बै",
    "बैफोर",
    "बैयाव",
    "बैयो",
    "बो",
    "ब्ला",
    "ब्लाबो",
    "मा",
    "मानो",
    "मानोना",
    "माबोरै",
    "माब्ला",
    "मैया",
    "मोन",
    "रावबो",
    "ल'",
    "लागै",
    "सायाव",
    "सिगाङाव",
    "सिङाव",
    "सिम",
    "सेराव",
    "सो",
    "सोर",
    "होनना",
];

const BRX_NUM_WORDS: &[&str] = &[
    "खौथि",
    "गु",
    "गुजि",
    "जि",
    "जिगु",
    "जिथाम",
    "जिद'",
    "जिदाइन",
    "जिद’",
    "जिनै",
    "जिबा",
    "जिब्रै",
    "जिसे",
    "जिस्नि",
    "जौ",
    "जौसे",
    "थाम",
    "थामजि",
    "द'",
    "द'जि",
    "दाइन",
    "दाइनजि",
    "द’",
    "द’जि",
    "नै",
    "नैजि",
    "बा",
    "बाजि",
    "ब्रै",
    "ब्रैजि",
    "मोनगु",
    "मोनथाम",
    "मोनद'",
    "मोनदाइन",
    "मोनद’",
    "मोननै",
    "मोनबा",
    "मोनब्रै",
    "मोनसे",
    "मोनस्नि",
    "रोजा",
    "रोजासे",
    "लाख",
    "लाथिख'",
    "लाथिख’",
    "शून्य",
    "से",
    "स्नि",
    "स्निजि",
];

const fn is_brx_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0966}'..='\u{096F}')
}

fn is_brx_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_brx_digit)
}

/// Returns `true` if `text` has the lexical form of a Bodo Devanagari or ASCII numeral.
#[must_use]
pub fn brx_like_num(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let stripped = trimmed
        .strip_prefix(['+', '-', '±', '~'])
        .unwrap_or(trimmed);
    if stripped.is_empty() {
        return false;
    }
    if let Some((num, denom)) = stripped.split_once('/') {
        return is_brx_digit_seq(num) && is_brx_digit_seq(denom);
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_brx_digit_seq(&compact) {
        return true;
    }
    BRX_NUM_WORDS.binary_search(&stripped).is_ok()
}

/// Builds the declarative [`RulePackSpec`] for Bodo (`brx`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("brx");
    spec.prefixes = build_indic_prefixes();
    spec.suffixes = build_devanagari_apostrophe_safe_suffixes("");
    spec.infixes = build_devanagari_apostrophe_safe_infixes();
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = BRX_STOP_WORDS;
    spec.like_num = Some(brx_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Bodo (`brx`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn brx_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`brx_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    brx_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bodo_rule_pack_protects_glottal_stop_apostrophes_and_recognizes_native_numerals() {
        for pair in BRX_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted stop words: {:?}", pair);
        }
        for pair in BRX_NUM_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted num words: {:?}", pair);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(pair[0].surface < pair[1].surface);
        }

        assert!(brx_like_num("२०२६"));
        assert!(brx_like_num("से"));
        assert!(brx_like_num("द'"));
        assert!(brx_like_num("स्नि"));
        assert!(brx_like_num("रोजा"));
        assert!(!brx_like_num("बर'"));

        let spec = brx_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let doc = tok
            .tokenize("डॉ. बसुमतारी आरो आं न'आव द' बिजाब दं। न', द'।")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "डॉ.",
                "बसुमतारी",
                "आरो",
                "आं",
                "न'आव",
                "द'",
                "बिजाब",
                "दं",
                "।",
                "न'",
                ",",
                "द'",
                "।",
            ]
        );
    }
}
