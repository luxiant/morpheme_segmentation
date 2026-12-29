//! Goan Konkani (`gom`, ISO 639-2/3 alias `kok`) Archetype A rule-pack language specification.
//!
//! Compiles Devanagari and co-used Romi (Latin) Konkani punctuation, single and double dandas
//! (`।`/`॥`), honorific and unit abbreviations (`डॉ.`, `श्री.`, `प्रा.`, `सौ.`, `कि.मी.`, `Dr.`,
//! `Prof.`), sorted closed-class stop words ([`GOM_STOP_WORDS`]), and Devanagari plus Romi
//! Konkani numeral detection ([`gom_like_num`]).

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::{build_indic_infixes, build_indic_prefixes, build_indic_suffixes};

// DD:F-3 — Preserve Devanagari combining vowel signs and Romi Konkani word boundaries without mid-cluster cuts.
// DD:DQ-83 — Keep internal cardinal lookup tables and helper predicates private to this module.
// DD:DQ-88 — Keep Archetype A Konkani rule-pack free of bundled .zlib open-class archives.
// DD:DQ-103 — Activate Konkani (gom / kok) in LANGUAGE_CATALOG as an implemented scheduled Indic language.
// DD:DQ-104 — Bind Wiktionary-purified Devanagari and forms-verified Romi Konkani closed-class stop words and numerals.
// DD:DQ-107 — Support Devanagari and Romi Latin Konkani tokens, abbreviations, dandas, and numerals in gom_language_spec.
// DD:O-5 — Fulfill scheduled Indic language pack implementation for Konkani (gom).

const DEVANAGARI_WORD_CHARS: &str = "\u{0900}-\u{0963}\u{0971}-\u{097F}";
const DEVANAGARI_DIGITS: &str = "\u{0966}-\u{096F}";

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("Dr.", &[StaticExceptionToken::with_norm("Dr.", "Doctor")]),
    StaticExceptionRule::new(
        "Prof.",
        &[StaticExceptionToken::with_norm("Prof.", "Professor")],
    ),
    StaticExceptionRule::new(
        "Smt.",
        &[StaticExceptionToken::with_norm("Smt.", "Shrimati")],
    ),
    StaticExceptionRule::new("Sr.", &[StaticExceptionToken::with_norm("Sr.", "Senhor")]),
    StaticExceptionRule::new(
        "इ.स.",
        &[StaticExceptionToken::with_norm("इ.स.", "इसवी सन")],
    ),
    StaticExceptionRule::new(
        "कि.मी.",
        &[StaticExceptionToken::with_norm("कि.मी.", "किलोमीटर")],
    ),
    StaticExceptionRule::new("डॉ.", &[StaticExceptionToken::with_norm("डॉ.", "डॉक्टर")]),
    StaticExceptionRule::new("डॉ॰", &[StaticExceptionToken::with_norm("डॉ॰", "डॉक्टर")]),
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
    StaticExceptionRule::new("श्री॰", &[StaticExceptionToken::with_norm("श्री॰", "श्रीमान")]),
    StaticExceptionRule::new(
        "सौ.",
        &[StaticExceptionToken::with_norm("सौ.", "सौभाग्यवती")],
    ),
    StaticExceptionRule::new("स्व.", &[StaticExceptionToken::with_norm("स्व.", "स्वर्गीय")]),
];

/// Sorted Konkani closed-class stop-word table (`141` Devanagari and Romi Latin entries).
pub const GOM_STOP_WORDS: &[&str] = &[
    "aiz",
    "ami",
    "anga",
    "ani",
    "asa",
    "asat",
    "ata",
    "bhayar",
    "bhitor",
    "faleam",
    "fokt",
    "fuddem",
    "halim",
    "hanv",
    "hem",
    "hi",
    "ho",
    "hoi",
    "kal",
    "kenna",
    "kidem",
    "kidyak",
    "konn",
    "koxem",
    "lagim",
    "lagun",
    "madi",
    "mhaka",
    "mhonnun",
    "na",
    "nhoi",
    "nu",
    "oxem",
    "porot",
    "punn",
    "puro",
    "soglem",
    "soglle",
    "suddham",
    "tar",
    "tem",
    "thanga",
    "ti",
    "to",
    "tor",
    "tu",
    "tumi",
    "va",
    "xivai",
    "zalear",
    "अशें",
    "आता",
    "आतां",
    "आनी",
    "आमकां",
    "आमचो",
    "आमि",
    "आमी",
    "आयज",
    "आसली",
    "आसलें",
    "आसलो",
    "आसा",
    "आसात",
    "कडल्यान",
    "कशें",
    "कारण",
    "काल",
    "कितें",
    "किदें",
    "किद्याक",
    "केन्ना",
    "कोण",
    "खंय",
    "खातीर",
    "जाली",
    "जालें",
    "जालो",
    "जाल्यार",
    "तर",
    "तरी",
    "तशें",
    "तांकां",
    "ताका",
    "ताची",
    "ताचें",
    "ताचो",
    "ती",
    "तीं",
    "तुका",
    "तुजो",
    "तुमकां",
    "तुमि",
    "तुमी",
    "तू",
    "तूं",
    "ते",
    "तें",
    "तो",
    "त्यो",
    "थंय",
    "थांगा",
    "ना",
    "नांत",
    "नू",
    "न्हय",
    "परत",
    "पुरो",
    "पूण",
    "फक्त",
    "फाल्यां",
    "फुडें",
    "भायर",
    "भितर",
    "मदी",
    "मदीं",
    "मुखार",
    "म्हजी",
    "म्हजें",
    "म्हजो",
    "म्हणून",
    "म्हाका",
    "लागीं",
    "लागून",
    "वा",
    "शिवाय",
    "सगलें",
    "सगळे",
    "सग्ळे",
    "सुद्धां",
    "हय",
    "हांगा",
    "हांव",
    "हाका",
    "हाचो",
    "ही",
    "हीं",
    "हे",
    "हें",
    "हो",
    "ह्यो",
];

const GOM_NUM_WORDS: &[&str] = &[
    "att",
    "bara",
    "challis",
    "char",
    "chouda",
    "dedd",
    "dha",
    "don",
    "ek",
    "ekonnis",
    "ekvis",
    "hozar",
    "ikra",
    "kotti",
    "lakh",
    "nav",
    "nov",
    "novvod",
    "oddez",
    "oimxim",
    "othra",
    "pach",
    "panch",
    "poilem",
    "poilo",
    "ponchavon",
    "pondra",
    "ponnas",
    "postis",
    "sat",
    "satth",
    "so",
    "sot'tor",
    "sotra",
    "sottor",
    "sov",
    "sovla",
    "tera",
    "tin",
    "tis",
    "vis",
    "xembor",
    "अठरा",
    "अडेज",
    "अड्डेच",
    "आट",
    "आठ",
    "इक्रा",
    "एक",
    "एकवीस",
    "एकोणीस",
    "ऐंशी",
    "कोटी",
    "चार",
    "चाळीस",
    "चौदा",
    "णव",
    "णव्वद",
    "तिसरो",
    "तीन",
    "तीस",
    "तेरा",
    "दुसरो",
    "देड",
    "दोन",
    "दोनि",
    "धा",
    "पंचावन",
    "पंदरा",
    "पन्नास",
    "पयली",
    "पयलें",
    "पयलो",
    "पस्तीस",
    "पांच",
    "पाच",
    "बारा",
    "लाख",
    "वीस",
    "शंभर",
    "शून्य",
    "स",
    "सतरा",
    "सत्तर",
    "साठ",
    "सात",
    "सो",
    "सोळा",
    "हजार",
];

const fn is_gom_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0966}'..='\u{096F}')
}

fn is_gom_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_gom_digit)
}

/// Returns `true` if `text` has the lexical form of a Konkani numeral in Devanagari, Romi Latin,
/// or ASCII digits and number words.
#[must_use]
pub fn gom_like_num(text: &str) -> bool {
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
        return is_gom_digit_seq(num) && is_gom_digit_seq(denom);
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_gom_digit_seq(&compact) {
        return true;
    }
    let lowered = stripped.to_lowercase();
    GOM_NUM_WORDS.binary_search(&lowered.as_str()).is_ok()
}

/// Builds the declarative [`RulePackSpec`] for Konkani (`gom`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("gom");
    spec.prefixes = build_indic_prefixes();
    spec.suffixes = build_indic_suffixes(DEVANAGARI_WORD_CHARS, DEVANAGARI_DIGITS, "");
    spec.infixes = build_indic_infixes(DEVANAGARI_WORD_CHARS, DEVANAGARI_DIGITS);
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = GOM_STOP_WORDS;
    spec.like_num = Some(gom_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Konkani (`gom`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn gom_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`gom_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    gom_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn konkani_rule_pack_supports_devanagari_and_romi_stop_words_abbreviations_and_numerals() {
        for pair in GOM_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted stop words: {:?}", pair);
        }
        for pair in GOM_NUM_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted num words: {:?}", pair);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(pair[0].surface < pair[1].surface);
        }

        assert!(GOM_STOP_WORDS.binary_search(&"हांव").is_ok());
        assert!(GOM_STOP_WORDS.binary_search(&"hanv").is_ok());
        assert!(GOM_STOP_WORDS.binary_search(&"punn").is_ok());
        assert!(GOM_STOP_WORDS.binary_search(&"-च").is_err());
        assert!(
            GOM_STOP_WORDS
                .iter()
                .chain(GOM_NUM_WORDS.iter())
                .all(|w| !w.chars().any(|c| ('\u{0C80}'..='\u{0CFF}').contains(&c)))
        );

        assert!(gom_like_num("२०२६"));
        assert!(gom_like_num("शंभर"));
        assert!(gom_like_num("postis"));
        assert!(gom_like_num("Panch"));
        assert!(!gom_like_num("गोंय"));

        let spec = gom_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let doc = tok
            .tokenize("डॉ. नायक आनी प्रा. कामत ५ कि.मी. चलले। Hanv ani ami घरा गेले.")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "डॉ.",
                "नायक",
                "आनी",
                "प्रा.",
                "कामत",
                "५",
                "कि.मी.",
                "चलले",
                "।",
                "Hanv",
                "ani",
                "ami",
                "घरा",
                "गेले",
                ".",
            ]
        );
    }
}
