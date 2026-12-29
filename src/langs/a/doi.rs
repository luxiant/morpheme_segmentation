//! Dogri (`doi`, ISO 639-2/3 alias `dgo`) Archetype A Devanagari rule-pack language specification.
//!
//! Compiles Devanagari punctuation, single and double dandas (`।`/`॥`), honorific and unit
//! abbreviations (`डॉ.`, `प्रो.`, `श्री.`, `कि.मी.`), apostrophe-safe tone orthography (`कु'न`,
//! `इ'नें`, `कि'यां`), clean-room reference-grammar closed-class stop words ([`DOI_STOP_WORDS`]),
//! and Dogri Devanagari numeral detection ([`doi_like_num`]).

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::{
    build_devanagari_apostrophe_safe_suffixes, build_indic_infixes, build_indic_prefixes,
};

// DD:F-3 — Preserve Devanagari combining marks and Dogri tone-apostrophe word spans.
// DD:DQ-83 — Keep internal cardinal lookup tables and helper predicates private to this module.
// DD:DQ-88 — Keep Archetype A Dogri rule-pack free of bundled .zlib open-class archives.
// DD:DQ-103 — Activate Dogri (doi / dgo) in LANGUAGE_CATALOG as an implemented scheduled Indic language.
// DD:DQ-104 — Build clean-room Dogri closed-class stop words and cardinal numeral tables from standard grammar.
// DD:DQ-107 — Bind Devanagari affix rules, abbreviations, dandas, and numerals in doi_language_spec.
// DD:O-5 — Fulfill scheduled Indic language pack implementation for Dogri (doi).

const DEVANAGARI_WORD_CHARS: &str = "\u{0900}-\u{0963}\u{0971}-\u{097F}";
const DEVANAGARI_DIGITS: &str = "\u{0966}-\u{096F}";

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("ई.", &[StaticExceptionToken::with_norm("ई.", "ईस्वी")]),
    StaticExceptionRule::new(
        "कि.मी.",
        &[StaticExceptionToken::with_norm("कि.मी.", "किलोमीटर")],
    ),
    StaticExceptionRule::new("डॉ.", &[StaticExceptionToken::with_norm("डॉ.", "डॉक्टर")]),
    StaticExceptionRule::new("डॉ॰", &[StaticExceptionToken::with_norm("डॉ॰", "डॉक्टर")]),
    StaticExceptionRule::new("पं.", &[StaticExceptionToken::with_norm("पं.", "पंडित")]),
    StaticExceptionRule::new("प्रो.", &[StaticExceptionToken::with_norm("प्रो.", "प्रोफेसर")]),
    StaticExceptionRule::new("रु.", &[StaticExceptionToken::with_norm("रु.", "रुपये")]),
    StaticExceptionRule::new("श्री.", &[StaticExceptionToken::with_norm("श्री.", "श्रीमान")]),
    StaticExceptionRule::new(
        "श्रीमती.",
        &[StaticExceptionToken::with_norm("श्रीमती.", "श्रीमती")],
    ),
    StaticExceptionRule::new("श्री॰", &[StaticExceptionToken::with_norm("श्री॰", "श्रीमान")]),
    StaticExceptionRule::new("स्व.", &[StaticExceptionToken::with_norm("स्व.", "स्वर्गीय")]),
];

/// Sorted Dogri closed-class stop-word table (`108` Devanagari entries).
pub const DOI_STOP_WORDS: &[&str] = &[
    "अंदर",
    "अऊं",
    "अग्गें",
    "अज्ज",
    "अपना",
    "अपनी",
    "अपने",
    "अस",
    "असां",
    "असें",
    "आं",
    "आस्तै",
    "इ'नें",
    "इंदा",
    "इत्थें",
    "इस",
    "इसी",
    "उ'नें",
    "उंदा",
    "उत्थें",
    "उप्पर",
    "उस",
    "उसी",
    "एह्",
    "ऐ",
    "ओ",
    "ओह्",
    "कदों",
    "कने",
    "कन्नै",
    "करदा",
    "करदी",
    "करदे",
    "कल",
    "कि",
    "कि'यां",
    "किश",
    "की",
    "कीह्",
    "कु'न",
    "कुत्थें",
    "केह्",
    "कोई",
    "कोला",
    "गी",
    "गे",
    "गेआ",
    "गेई",
    "गै",
    "च",
    "जां",
    "जे",
    "जेकर",
    "जेह्ड़ा",
    "जेह्ड़ी",
    "जो",
    "तक्क",
    "तगर",
    "तां",
    "तुंदा",
    "तुगी",
    "तुस",
    "तुसां",
    "तुसें",
    "तूं",
    "ते",
    "तेरा",
    "तेरी",
    "तेरे",
    "थमां",
    "दा",
    "दियां",
    "दी",
    "दे",
    "न",
    "ना",
    "ने",
    "नेईं",
    "पर",
    "पिच्छें",
    "बगैर",
    "बाह्र",
    "बिना",
    "बी",
    "मगर",
    "मत",
    "मिगी",
    "में",
    "मेरा",
    "मेरी",
    "मेरे",
    "रहा",
    "लेई",
    "विच",
    "सकदा",
    "सब",
    "साढ़ा",
    "साढ़ी",
    "साढ़े",
    "सारे",
    "हा",
    "हियां",
    "ही",
    "हुण",
    "हे",
    "होआ",
    "होई",
    "होए",
];

const DOI_NUM_WORDS: &[&str] = &[
    "अट्ठ",
    "अठारां",
    "अस्सी",
    "इक्क",
    "उन्नी",
    "करोड़",
    "चार",
    "चाली",
    "चौथा",
    "चौदां",
    "छे",
    "तेरां",
    "त्रीआ",
    "त्रीह्",
    "त्रै",
    "दऊ",
    "दस",
    "दूआ",
    "दो",
    "नब्बे",
    "नौ",
    "पंज",
    "पंजमां",
    "पंज्जाह्",
    "पंदरां",
    "पैह्ला",
    "पैह्ली",
    "बारां",
    "बीह्",
    "यारां",
    "लक्ख",
    "शून्य",
    "सट्ठ",
    "सतारां",
    "सत्त",
    "सत्तर",
    "सिफर",
    "सोलां",
    "सौ",
    "हजार",
];

const fn is_doi_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0966}'..='\u{096F}')
}

fn is_doi_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_doi_digit)
}

/// Returns `true` if `text` has the lexical form of a Dogri Devanagari or ASCII numeral or ordinal.
#[must_use]
pub fn doi_like_num(text: &str) -> bool {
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
        return is_doi_digit_seq(num) && is_doi_digit_seq(denom);
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_doi_digit_seq(&compact) {
        return true;
    }
    DOI_NUM_WORDS.binary_search(&stripped).is_ok()
}

/// Builds the declarative [`RulePackSpec`] for Dogri (`doi`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("doi");
    spec.prefixes = build_indic_prefixes();
    spec.suffixes = build_devanagari_apostrophe_safe_suffixes("");
    spec.infixes = build_indic_infixes(DEVANAGARI_WORD_CHARS, DEVANAGARI_DIGITS);
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = DOI_STOP_WORDS;
    spec.like_num = Some(doi_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Dogri (`doi`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn doi_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`doi_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    doi_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dogri_rule_pack_preserves_tone_apostrophes_abbreviations_and_checks_like_num() {
        for pair in DOI_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted stop words: {:?}", pair);
        }
        for pair in DOI_NUM_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted num words: {:?}", pair);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(pair[0].surface < pair[1].surface);
        }

        assert!(doi_like_num("२०२६"));
        assert!(doi_like_num("इक्क"));
        assert!(doi_like_num("त्रै"));
        assert!(doi_like_num("पैह्ला"));
        assert!(!doi_like_num("डोगरी"));

        let spec = doi_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let doc = tok.tokenize("डॉ. शर्मा ते कु'न जम्मू च ५ कि.मी. गेआ।").unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "डॉ.",
                "शर्मा",
                "ते",
                "कु'न",
                "जम्मू",
                "च",
                "५",
                "कि.मी.",
                "गेआ",
                "।",
            ]
        );
    }
}
