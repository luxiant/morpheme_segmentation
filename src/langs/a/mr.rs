//! Marathi (`mr`) Archetype A rule-pack language specification.
//!
//! Compiles Devanagari punctuation, single and double dandas (`।`/`॥`), Marathi honorific and
//! calendar abbreviations (`इ.स.`, `डॉ.`, `प्रा.`, `सौ.`, `चि.`, `ता.`), stop words
//! ([`MR_STOP_WORDS`], `174` entries), and Devanagari numeral detection ([`mr_like_num`]) into a
//! deterministic [`RulePackLanguageSpec`].

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::{build_indic_infixes, build_indic_prefixes, build_indic_suffixes};

// DD:F-3 — Preserve Devanagari dependent vowel and combining marks without mid-cluster splitting.
// DD:DQ-88 — Keep Archetype A Marathi rule-pack self-contained without bundled .zlib lexicons.
// DD:DQ-93 — Compile spaCy Marathi stop words (174), abbreviations, dandas, and Devanagari mr_like_num.

const DEVANAGARI_WORD_CHARS: &str = "\u{0900}-\u{0963}\u{0971}-\u{097F}";
const DEVANAGARI_DIGITS: &str = "\u{0966}-\u{096F}";

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("इ.", &[StaticExceptionToken::with_norm("इ.", "इत्यादी")]),
    StaticExceptionRule::new(
        "इ.स.",
        &[StaticExceptionToken::with_norm("इ.स.", "इसवी सन")],
    ),
    StaticExceptionRule::new(
        "इ.स.पू.",
        &[StaticExceptionToken::with_norm("इ.स.पू.", "इसवी सन पूर्व")],
    ),
    StaticExceptionRule::new(
        "कि.ग्रॅ.",
        &[StaticExceptionToken::with_norm("कि.ग्रॅ.", "किलोग्रॅम")],
    ),
    StaticExceptionRule::new(
        "कि.मी.",
        &[StaticExceptionToken::with_norm("कि.मी.", "किलोमीटर")],
    ),
    StaticExceptionRule::new("क्र.", &[StaticExceptionToken::with_norm("क्र.", "क्रमांक")]),
    StaticExceptionRule::new("चि.", &[StaticExceptionToken::with_norm("चि.", "चिरंजीव")]),
    StaticExceptionRule::new("डॉ.", &[StaticExceptionToken::with_norm("डॉ.", "डॉक्टर")]),
    StaticExceptionRule::new("ता.", &[StaticExceptionToken::with_norm("ता.", "तारीख")]),
    StaticExceptionRule::new("पृ.", &[StaticExceptionToken::with_norm("पृ.", "पृष्ठ")]),
    StaticExceptionRule::new(
        "प्रा.",
        &[StaticExceptionToken::with_norm("प्रा.", "प्राध्यापक")],
    ),
    StaticExceptionRule::new("प्रो.", &[StaticExceptionToken::with_norm("प्रो.", "प्रोफेसर")]),
    StaticExceptionRule::new("रु.", &[StaticExceptionToken::with_norm("रु.", "रुपये")]),
    StaticExceptionRule::new("श्री.", &[StaticExceptionToken::with_norm("श्री.", "श्रीमान")]),
    StaticExceptionRule::new(
        "श्रीमती.",
        &[StaticExceptionToken::with_norm("श्रीमती.", "श्रीमती")],
    ),
    StaticExceptionRule::new(
        "सौ.",
        &[StaticExceptionToken::with_norm("सौ.", "सौभाग्यवती")],
    ),
    StaticExceptionRule::new("स्व.", &[StaticExceptionToken::with_norm("स्व.", "स्वर्गीय")]),
];

/// Sorted Marathi stop-word table (`174` entries adapted from `spacy/lang/mr/stop_words.py`).
pub const MR_STOP_WORDS: &[&str] = &[
    "अतरी",
    "अधिक",
    "अनेक",
    "अशी",
    "असलयाचे",
    "असलेल्या",
    "असा",
    "असून",
    "असे",
    "असो",
    "आघवें",
    "आज",
    "आणि",
    "आता",
    "आतां",
    "आपण",
    "आपल्या",
    "आला",
    "आली",
    "आले",
    "आहे",
    "आहेत",
    "इये",
    "एक",
    "एका",
    "एकें",
    "एथ",
    "एऱ्हवीं",
    "ऐसा",
    "ऐसी",
    "ऐसें",
    "कमी",
    "करणयात",
    "करी",
    "करून",
    "कर्म",
    "का",
    "कां",
    "कांहीं",
    "काम",
    "काय",
    "काही",
    "किरीटी",
    "किवा",
    "की",
    "कीं",
    "कीजे",
    "कीर",
    "केला",
    "केली",
    "केले",
    "केलें",
    "कोटी",
    "गा",
    "गेल्या",
    "घेऊन",
    "जंव",
    "जया",
    "जरी",
    "जाण",
    "जात",
    "जाहला",
    "जी",
    "जे",
    "जें",
    "जेणें",
    "जेथ",
    "जेवीं",
    "जैसा",
    "जैसी",
    "जैसें",
    "जो",
    "झाला",
    "झाली",
    "झाले",
    "झालेल्या",
    "टा",
    "ठायीं",
    "तंव",
    "तया",
    "तर",
    "तरि",
    "तरी",
    "तसेच",
    "ता",
    "तिये",
    "ती",
    "तीन",
    "तुज",
    "तूं",
    "ते",
    "तें",
    "तेंचि",
    "तेणें",
    "तेथ",
    "तैं",
    "तैसा",
    "तैसी",
    "तैसे",
    "तो",
    "त्या",
    "त्याचा",
    "त्याची",
    "त्याच्या",
    "त्याना",
    "त्यानी",
    "त्यामुळे",
    "त्री",
    "दिली",
    "दिसे",
    "देवा",
    "दोन",
    "न",
    "ना",
    "नाना",
    "नाहीं",
    "नोहे",
    "पडे",
    "पण",
    "पम",
    "परयतन",
    "परी",
    "पां",
    "पाटील",
    "पैं",
    "म",
    "मग",
    "मज",
    "माझें",
    "मातें",
    "मात्र",
    "माहिती",
    "मी",
    "मीचि",
    "मुबी",
    "म्हणजे",
    "म्हणाले",
    "म्हणून",
    "म्हणे",
    "म्हणोनि",
    "या",
    "याचा",
    "याची",
    "याच्या",
    "याना",
    "यानी",
    "ये",
    "येणार",
    "येणें",
    "येत",
    "येथील",
    "येथे",
    "लाख",
    "लागे",
    "व",
    "व्यकत",
    "सकळ",
    "सर्व",
    "सागित्ले",
    "सुरू",
    "हजार",
    "हा",
    "ही",
    "हे",
    "हें",
    "हो",
    "होऊनि",
    "होणार",
    "होत",
    "होता",
    "होती",
    "होते",
    "होय",
    "होये",
];

/// Sorted Marathi cardinal and ordinal number words.
const MR_NUM_WORDS: &[&str] = &[
    "अकरा",
    "अठरा",
    "अठ्ठावन्न",
    "अठ्ठावीस",
    "अठ्ठेचाळीस",
    "अठ्ठेताळ",
    "अठ्ठेताळीस",
    "अडतीस",
    "अब्ज",
    "आठ",
    "आठवा",
    "आठवी",
    "आठवे",
    "एक",
    "एकतीस",
    "एकवीस",
    "एकावन्न",
    "एकेचाळीस",
    "एकोणचाळीस",
    "एकोणतीस",
    "एकोणपन्नास",
    "एकोणसाठ",
    "एकोणीस",
    "ऐंशी",
    "करोड",
    "कोटी",
    "चवथा",
    "चव्वीस",
    "चव्वेचाळीस",
    "चार",
    "चाळीस",
    "चोवीस",
    "चौतीस",
    "चौथा",
    "चौथी",
    "चौथे",
    "चौदा",
    "चौपन्न",
    "छत्तीस",
    "छप्पन",
    "तिसरा",
    "तिसरी",
    "तिसरे",
    "तीन",
    "तीस",
    "तेरा",
    "तेवीस",
    "तेहतीस",
    "त्रेचाळीस",
    "त्रेपन्न",
    "दहा",
    "दहावा",
    "दुसरा",
    "दुसरी",
    "दुसरे",
    "दोन",
    "नऊ",
    "नववा",
    "नव्वद",
    "नव्व्याण्णव",
    "पंचवीस",
    "पंचावन्न",
    "पंचेचाळीस",
    "पंधरा",
    "पन्नास",
    "पस्तीस",
    "पहिला",
    "पहिली",
    "पहिले",
    "पाच",
    "पाचवा",
    "पाव",
    "बत्तीस",
    "बारा",
    "बावन्न",
    "बावीस",
    "बे",
    "बेचाळीस",
    "लक्ष",
    "लाख",
    "वीस",
    "शंभर",
    "शून्य",
    "शेहेचाळीस",
    "सतरा",
    "सत्तर",
    "सत्तावन्न",
    "सत्तावीस",
    "सत्तेचाळीस",
    "सदतीस",
    "सव्वीस",
    "सहा",
    "सहावा",
    "साठ",
    "सात",
    "सातवा",
    "सोळा",
    "हजार",
];

const fn is_mr_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0966}'..='\u{096F}')
}

fn is_mr_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_mr_digit)
}

/// Returns `true` if `text` has the lexical form of a Marathi or ASCII numeral, fraction, or ordinal.
#[must_use]
pub fn mr_like_num(text: &str) -> bool {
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
        return is_mr_digit_seq(num) && is_mr_digit_seq(denom);
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_mr_digit_seq(&compact) {
        return true;
    }
    let lowered = stripped.to_lowercase();
    if MR_NUM_WORDS.binary_search(&lowered.as_str()).is_ok() {
        return true;
    }
    for suffix in ["वा", "वी", "वे", "व्या"] {
        if let Some(stem) = lowered.strip_suffix(suffix)
            && !stem.is_empty()
            && (is_mr_digit_seq(stem) || MR_NUM_WORDS.binary_search(&stem).is_ok())
        {
            return true;
        }
    }
    false
}

/// Builds the declarative [`RulePackSpec`] for Marathi (`mr`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("mr");
    spec.prefixes = build_indic_prefixes();
    spec.suffixes = build_indic_suffixes(DEVANAGARI_WORD_CHARS, DEVANAGARI_DIGITS, "");
    spec.infixes = build_indic_infixes(DEVANAGARI_WORD_CHARS, DEVANAGARI_DIGITS);
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = MR_STOP_WORDS;
    spec.like_num = Some(mr_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Marathi (`mr`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn mr_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`mr_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    mr_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marathi_rule_pack_preserves_abbreviations_splits_matra_periods_and_checks_like_num() {
        assert_eq!(MR_STOP_WORDS.len(), 174);
        for pair in MR_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1]);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(pair[0].surface < pair[1].surface);
        }

        assert!(mr_like_num("२०२६"));
        assert!(mr_like_num("शंभर"));
        assert!(mr_like_num("कोटी"));
        assert!(mr_like_num("पहिला"));
        assert!(!mr_like_num("महाराष्ट्र"));

        let spec = mr_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();
        let doc = tok
            .tokenize("प्रा. देशमुख आणि डॉ. पाटील मुंबई-पुणे रस्त्याने ५ कि.मी. चालले.")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "प्रा.",
                "देशमुख",
                "आणि",
                "डॉ.",
                "पाटील",
                "मुंबई",
                "-",
                "पुणे",
                "रस्त्याने",
                "५",
                "कि.मी.",
                "चालले",
                "."
            ]
        );
    }
}
