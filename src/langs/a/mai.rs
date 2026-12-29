//! Maithili (`mai`) Archetype A Devanagari rule-pack language specification.
//!
//! Compiles Devanagari punctuation, single and double dandas (`।`/`॥`), honorific and unit
//! abbreviations (`डॉ.`, `पं.`, `प्रो.`, `श्री.`, `कि.मी.`), clean-room reference-grammar
//! closed-class stop words ([`MAI_STOP_WORDS`]), and Maithili Devanagari numeral detection
//! ([`mai_like_num`]).

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::{build_indic_infixes, build_indic_prefixes, build_indic_suffixes};

// DD:F-3 — Preserve Devanagari combining marks and word spans without destructive stem truncation.
// DD:DQ-83 — Keep internal cardinal lookup tables and helper predicates private to this module.
// DD:DQ-88 — Keep Archetype A Maithili rule-pack free of bundled .zlib open-class archives.
// DD:DQ-103 — Activate Maithili (mai) in LANGUAGE_CATALOG as an implemented scheduled Indic language.
// DD:DQ-104 — Build clean-room Maithili closed-class stop words and cardinal numeral tables from standard grammar.
// DD:DQ-107 — Bind Devanagari affix rules, abbreviations, dandas, and numerals in mai_language_spec.
// DD:O-5 — Fulfill scheduled Indic language pack implementation for Maithili (mai).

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
    StaticExceptionRule::new("पं॰", &[StaticExceptionToken::with_norm("पं॰", "पंडित")]),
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

/// Sorted Maithili closed-class stop-word table (`101` Devanagari entries).
pub const MAI_STOP_WORDS: &[&str] = &[
    "अछि",
    "अपन",
    "अपना",
    "अहाँ",
    "अहाँक",
    "अहाँकेँ",
    "आ",
    "आइ",
    "आगाँ",
    "आब",
    "ई",
    "ईसभ",
    "उपर",
    "एतय",
    "एवं",
    "ओ",
    "ओतय",
    "ओसभ",
    "क",
    "ककर",
    "ककरा",
    "कखन",
    "कतय",
    "कारण",
    "काल्हि",
    "किएक",
    "किछु",
    "किवा",
    "की",
    "के",
    "केँ",
    "केना",
    "कोन",
    "गेल",
    "गैल",
    "छथि",
    "छल",
    "छलहुँ",
    "छलाह",
    "छलीह",
    "छी",
    "छै",
    "छैक",
    "जँ",
    "जकाँ",
    "जखन",
    "जदि",
    "जाइत",
    "जे",
    "जेना",
    "तँ",
    "तक",
    "तखन",
    "तथा",
    "ताहि",
    "तूँ",
    "तेना",
    "तोँ",
    "तोरा",
    "तोहर",
    "द्वारा",
    "धरि",
    "नहि",
    "नीचाँ",
    "नै",
    "पर",
    "परन्तु",
    "पाछाँ",
    "बाहर",
    "बिनु",
    "बीच",
    "भी",
    "भीतर",
    "भेल",
    "मात्र",
    "मुदा",
    "मे",
    "रहल",
    "लग",
    "लागि",
    "लेल",
    "लोकनि",
    "वा",
    "सँ",
    "संग",
    "सकैत",
    "सब",
    "सभ",
    "सभक",
    "से",
    "हएत",
    "हम",
    "हमर",
    "हमरा",
    "हमसभ",
    "हिनक",
    "हिनका",
    "हुनक",
    "हुनका",
    "हो",
    "होएत",
];

const MAI_NUM_WORDS: &[&str] = &[
    "अठारह",
    "अस्सी",
    "आठ",
    "उन्नैस",
    "एक",
    "एकैस",
    "एगारह",
    "करोड़",
    "चारि",
    "चालीस",
    "चौथ",
    "चौदह",
    "चौबीस",
    "छः",
    "छओ",
    "तिन",
    "तीन",
    "तीस",
    "तेइस",
    "तेरह",
    "तेसर",
    "दस",
    "दुइ",
    "दू",
    "दोसर",
    "नओ",
    "नब्बे",
    "नौ",
    "पचास",
    "पच्चीस",
    "पन्द्रह",
    "पहिल",
    "पाँच",
    "पाँचम",
    "पांच",
    "बाइस",
    "बारह",
    "बीस",
    "लाख",
    "शून्य",
    "सत्तरि",
    "सत्रह",
    "सय",
    "साठि",
    "सात",
    "सोलह",
    "सौ",
    "हजार",
];

const fn is_mai_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0966}'..='\u{096F}')
}

fn is_mai_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_mai_digit)
}

/// Returns `true` if `text` has the lexical form of a Maithili Devanagari or ASCII numeral or ordinal.
#[must_use]
pub fn mai_like_num(text: &str) -> bool {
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
        return is_mai_digit_seq(num) && is_mai_digit_seq(denom);
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_mai_digit_seq(&compact) {
        return true;
    }
    MAI_NUM_WORDS.binary_search(&stripped).is_ok()
}

/// Builds the declarative [`RulePackSpec`] for Maithili (`mai`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("mai");
    spec.prefixes = build_indic_prefixes();
    spec.suffixes = build_indic_suffixes(DEVANAGARI_WORD_CHARS, DEVANAGARI_DIGITS, "");
    spec.infixes = build_indic_infixes(DEVANAGARI_WORD_CHARS, DEVANAGARI_DIGITS);
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = MAI_STOP_WORDS;
    spec.like_num = Some(mai_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Maithili (`mai`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn mai_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`mai_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    mai_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maithili_rule_pack_preserves_abbreviations_splits_dandas_and_checks_like_num() {
        for pair in MAI_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted stop words: {:?}", pair);
        }
        for pair in MAI_NUM_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted num words: {:?}", pair);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(pair[0].surface < pair[1].surface);
        }

        assert!(mai_like_num("२०२६"));
        assert!(mai_like_num("दुइ"));
        assert!(mai_like_num("छओ"));
        assert!(mai_like_num("पहिल"));
        assert!(!mai_like_num("मिथिला"));

        let spec = mai_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let doc = tok
            .tokenize("पं. झा आ डॉ. मिश्र मिथिला मे ५ कि.मी. चललाह।")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "पं.",
                "झा",
                "आ",
                "डॉ.",
                "मिश्र",
                "मिथिला",
                "मे",
                "५",
                "कि.मी.",
                "चललाह",
                "।",
            ]
        );
    }
}
