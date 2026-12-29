//! Nepali (`ne`) Archetype A rule-pack language specification.
//!
//! Compiles Devanagari punctuation, single and double dandas (`।`/`॥`), Nepali abbreviations
//! (`वि.सं.`, `ई.स.`, `डा.`, `प्रा.`, `कि.मि.`), stop words ([`NE_STOP_WORDS`], `488` entries),
//! and deduplicated Nepali numeral detection ([`ne_like_num`]) into a [`RulePackLanguageSpec`]
//! without binding the destructive suffix-truncating stemmer to baseline `NORM`.

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::{build_indic_infixes, build_indic_prefixes, build_indic_suffixes};

// DD:F-3 — Preserve Devanagari combining vowel signs and consonant conjuncts without mid-cluster splitting.
// DD:DQ-88 — Keep Archetype A Nepali rule-pack self-contained without bundled .zlib lexicons.
// DD:DQ-93 — Compile spaCy Nepali stop words (488), abbreviations, dandas, and deduplicated ne_like_num without destructive stemmer NORM.

const DEVANAGARI_WORD_CHARS: &str = "\u{0900}-\u{0963}\u{0971}-\u{097F}";
const DEVANAGARI_DIGITS: &str = "\u{0966}-\u{096F}";

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new(
        "ई.स.",
        &[StaticExceptionToken::with_norm("ई.स.", "ईस्वी सन्")],
    ),
    StaticExceptionRule::new(
        "कि.ग्रा.",
        &[StaticExceptionToken::with_norm("कि.ग्रा.", "किलोग्राम")],
    ),
    StaticExceptionRule::new(
        "कि.मि.",
        &[StaticExceptionToken::with_norm("कि.मि.", "किलोमिटर")],
    ),
    StaticExceptionRule::new("डा.", &[StaticExceptionToken::with_norm("डा.", "डाक्टर")]),
    StaticExceptionRule::new("डॉ.", &[StaticExceptionToken::with_norm("डॉ.", "डाक्टर")]),
    StaticExceptionRule::new("पं.", &[StaticExceptionToken::with_norm("पं.", "पण्डित")]),
    StaticExceptionRule::new("पृ.", &[StaticExceptionToken::with_norm("पृ.", "पृष्ठ")]),
    StaticExceptionRule::new(
        "प्रा.",
        &[StaticExceptionToken::with_norm("प्रा.", "प्राध्यापक")],
    ),
    StaticExceptionRule::new("प्रो.", &[StaticExceptionToken::with_norm("प्रो.", "प्रोफेसर")]),
    StaticExceptionRule::new(
        "मि.लि.",
        &[StaticExceptionToken::with_norm("मि.लि.", "मिलिलिटर")],
    ),
    StaticExceptionRule::new("रु.", &[StaticExceptionToken::with_norm("रु.", "रुपैयाँ")]),
    StaticExceptionRule::new(
        "वि.सं.",
        &[StaticExceptionToken::with_norm("वि.सं.", "विक्रम संवत्")],
    ),
    StaticExceptionRule::new("श्री.", &[StaticExceptionToken::with_norm("श्री.", "श्रीमान्")]),
    StaticExceptionRule::new(
        "श्रीमती.",
        &[StaticExceptionToken::with_norm("श्रीमती.", "श्रीमती")],
    ),
    StaticExceptionRule::new(
        "से.मि.",
        &[StaticExceptionToken::with_norm("से.मि.", "सेन्टिमिटर")],
    ),
    StaticExceptionRule::new("स्व.", &[StaticExceptionToken::with_norm("स्व.", "स्वर्गीय")]),
];

/// Sorted Nepali stop-word table (`488` entries adapted from `spacy/lang/ne/stop_words.py`).
pub const NE_STOP_WORDS: &[&str] = &[
    "अक्सर",
    "अगाडि",
    "अगाडी",
    "अघि",
    "अझै",
    "अठार",
    "अथवा",
    "अनि",
    "अनुसार",
    "अन्तर्गत",
    "अन्य",
    "अन्यत्र",
    "अन्यथा",
    "अब",
    "अरु",
    "अरुलाई",
    "अरू",
    "अर्को",
    "अर्थात",
    "अर्थात्",
    "अलग",
    "अलि",
    "अवस्था",
    "अहिले",
    "आए",
    "आएका",
    "आएको",
    "आज",
    "आजको",
    "आठ",
    "आत्म",
    "आदि",
    "आदिलाई",
    "आफनो",
    "आफू",
    "आफूलाई",
    "आफै",
    "आफैँ",
    "आफ्नै",
    "आफ्नो",
    "आयो",
    "उ",
    "उक्त",
    "उदाहरण",
    "उनको",
    "उनलाई",
    "उनले",
    "उनि",
    "उनी",
    "उनीहरुको",
    "उन्नाइस",
    "उप",
    "उसको",
    "उसलाई",
    "उसले",
    "उहालाई",
    "ऊ",
    "एउटा",
    "एउटै",
    "एक",
    "एकदम",
    "एघार",
    "ओठ",
    "औ",
    "औं",
    "कता",
    "कति",
    "कतै",
    "कम",
    "कमसेकम",
    "कसरि",
    "कसरी",
    "कसै",
    "कसैको",
    "कसैलाई",
    "कसैले",
    "कसैसँग",
    "कस्तो",
    "कहाँबाट",
    "कहिलेकाहीं",
    "का",
    "काम",
    "कारण",
    "कि",
    "किन",
    "किनभने",
    "कुन",
    "कुनै",
    "कुन्नी",
    "कुरा",
    "कृपया",
    "के",
    "केहि",
    "केही",
    "को",
    "कोहि",
    "कोहिपनि",
    "कोही",
    "कोहीपनि",
    "क्रमशः",
    "गए",
    "गएको",
    "गएर",
    "गयौ",
    "गरि",
    "गरी",
    "गरे",
    "गरेका",
    "गरेको",
    "गरेर",
    "गरौं",
    "गर्छ",
    "गर्छन्",
    "गर्छु",
    "गर्दा",
    "गर्दै",
    "गर्न",
    "गर्नु",
    "गर्नुपर्छ",
    "गर्ने",
    "गैर",
    "घर",
    "चार",
    "चाले",
    "चाहनुहुन्छ",
    "चाहन्छु",
    "चाहिं",
    "चाहिंले",
    "चाहिए",
    "चाहीं",
    "चाहेको",
    "चाहेर",
    "चोटी",
    "चौथो",
    "चौध",
    "छ",
    "छन",
    "छन्",
    "छु",
    "छू",
    "छैन",
    "छैनन्",
    "छौ",
    "छौं",
    "जता",
    "जताततै",
    "जना",
    "जनाको",
    "जनालाई",
    "जनाले",
    "जब",
    "जबकि",
    "जबकी",
    "जसको",
    "जसबाट",
    "जसमा",
    "जसरी",
    "जसलाई",
    "जसले",
    "जस्ता",
    "जस्तै",
    "जस्तो",
    "जस्तोसुकै",
    "जहाँ",
    "जान",
    "जाने",
    "जाहिर",
    "जुन",
    "जुनै",
    "जे",
    "जो",
    "जोपनि",
    "जोपनी",
    "झैं",
    "ठाउँमा",
    "ठीक",
    "ठूलो",
    "त",
    "तता",
    "तत्काल",
    "तथा",
    "तथापि",
    "तथापी",
    "तदनुसार",
    "तपाइ",
    "तपाई",
    "तपाईको",
    "तब",
    "तर",
    "तर्फ",
    "तल",
    "तसरी",
    "तापनि",
    "तापनी",
    "तिन",
    "तिनि",
    "तिनिहरुलाई",
    "तिनी",
    "तिनीहरु",
    "तिनीहरुको",
    "तिनीहरू",
    "तिनीहरूको",
    "तिनै",
    "तिमी",
    "तिर",
    "तिरको",
    "ती",
    "तीन",
    "तुरन्त",
    "तुरुन्त",
    "तुरुन्तै",
    "तेश्रो",
    "तेस्कारण",
    "तेस्रो",
    "तेह्र",
    "तैपनि",
    "तैपनी",
    "त्यत्तिकै",
    "त्यत्तिकैमा",
    "त्यस",
    "त्यसकारण",
    "त्यसको",
    "त्यसले",
    "त्यसैले",
    "त्यसो",
    "त्यस्तै",
    "त्यस्तो",
    "त्यहाँ",
    "त्यहिँ",
    "त्यही",
    "त्यहीँ",
    "त्यहीं",
    "त्यो",
    "त्सपछि",
    "त्सैले",
    "थप",
    "थरि",
    "थरी",
    "थाहा",
    "थिए",
    "थिएँ",
    "थिएन",
    "थियो",
    "दर्ता",
    "दश",
    "दिए",
    "दिएको",
    "दिन",
    "दिनुभएको",
    "दिनुहुन्छ",
    "दुइ",
    "दुइवटा",
    "दुई",
    "देखि",
    "देखिन्छ",
    "देखियो",
    "देखे",
    "देखेको",
    "देखेर",
    "दोश्री",
    "दोश्रो",
    "दोस्रो",
    "द्वारा",
    "धन्न",
    "धेरै",
    "धौ",
    "न",
    "नगर्नु",
    "नगर्नू",
    "नजिकै",
    "नत्र",
    "नत्रभने",
    "नभई",
    "नभएको",
    "नभनेर",
    "नयाँ",
    "नि",
    "निकै",
    "निम्ति",
    "निम्न",
    "निम्नानुसार",
    "निर्दिष्ट",
    "नै",
    "नौ",
    "पक्का",
    "पक्कै",
    "पछाडि",
    "पछाडी",
    "पछि",
    "पछिल्लो",
    "पछी",
    "पटक",
    "पनि",
    "पन्ध्र",
    "पर्छ",
    "पर्थ्यो",
    "पर्दैन",
    "पर्ने",
    "पर्नेमा",
    "पर्याप्त",
    "पहिले",
    "पहिलो",
    "पहिल्यै",
    "पाँच",
    "पाँचौं",
    "पांच",
    "पाचौँ",
    "पिच्छे",
    "पूर्व",
    "पो",
    "प्रति",
    "प्रतेक",
    "प्रत्यक",
    "प्राय",
    "प्लस",
    "फरक",
    "फेरि",
    "फेरी",
    "बढी",
    "बताए",
    "बने",
    "बरु",
    "बाट",
    "बारे",
    "बाहिर",
    "बाहेक",
    "बाह्र",
    "बिच",
    "बिचमा",
    "बिरुद्ध",
    "बिशेष",
    "बिस",
    "बीच",
    "बीचमा",
    "बीस",
    "भए",
    "भएँ",
    "भएका",
    "भएकालाई",
    "भएको",
    "भएन",
    "भएर",
    "भन",
    "भने",
    "भनेको",
    "भनेर",
    "भन्",
    "भन्छन्",
    "भन्छु",
    "भन्दा",
    "भन्दै",
    "भन्नुभयो",
    "भन्ने",
    "भन्या",
    "भयेन",
    "भयो",
    "भर",
    "भरि",
    "भरी",
    "भा",
    "भित्र",
    "भित्री",
    "भीत्र",
    "म",
    "मध्य",
    "मध्ये",
    "मलाई",
    "मा",
    "मात्र",
    "मात्रै",
    "माथि",
    "माथी",
    "मुख्य",
    "मुनि",
    "मुन्तिर",
    "मेरो",
    "मैले",
    "यति",
    "यथोचित",
    "यदि",
    "यद्ध्यपि",
    "यद्यपि",
    "यस",
    "यसका",
    "यसको",
    "यसपछि",
    "यसबाहेक",
    "यसमा",
    "यसरी",
    "यसले",
    "यसो",
    "यस्तै",
    "यस्तो",
    "यहाँ",
    "यहाँसम्म",
    "यही",
    "या",
    "यी",
    "यो",
    "र",
    "रही",
    "रहेका",
    "रहेको",
    "रहेछ",
    "राखे",
    "राख्छ",
    "राम्रो",
    "रुपमा",
    "रूप",
    "रे",
    "लगभग",
    "लगायत",
    "लाई",
    "लाख",
    "लागि",
    "लागेको",
    "ले",
    "वटा",
    "वरीपरी",
    "वा",
    "वाट",
    "वापत",
    "वास्तवमा",
    "शायद",
    "सँग",
    "सँगको",
    "सँगसँगै",
    "सँगै",
    "संग",
    "संगै",
    "सक्छ",
    "सक्ने",
    "सङ्ग",
    "सङ्गको",
    "सट्टा",
    "सत्र",
    "सधै",
    "सबै",
    "सबैको",
    "सबैलाई",
    "समय",
    "समेत",
    "सम्भव",
    "सम्म",
    "सय",
    "सरह",
    "सहित",
    "सहितै",
    "सही",
    "साँच्चै",
    "सात",
    "साथ",
    "साथै",
    "सायद",
    "सारा",
    "सुनेको",
    "सुनेर",
    "सुरु",
    "सुरुको",
    "सुरुमै",
    "सो",
    "सोचेको",
    "सोचेर",
    "सोही",
    "सोह्र",
    "स्थित",
    "स्पष्ट",
    "हजार",
    "हरे",
    "हरेक",
    "हामी",
    "हामीले",
    "हाम्रा",
    "हाम्रो",
    "हुँदैन",
    "हुन",
    "हुनत",
    "हुनु",
    "हुने",
    "हुनेछ",
    "हुन्",
    "हुन्छ",
    "हुन्थ्यो",
    "हैन",
    "हो",
    "होइन",
    "होकि",
    "होला",
];

/// Sorted Nepali cardinal and ordinal number words (with upstream duplicate `"सोह्र"` deduplicated).
const NE_NUM_WORDS: &[&str] = &[
    "अठार",
    "अर्ब",
    "असी",
    "उन्नाइस",
    "एक",
    "एघार",
    "करोड",
    "खर्ब",
    "चार",
    "चालीस",
    "चौथो",
    "चौध",
    "छ",
    "छैटौं",
    "छैठौं",
    "तीन",
    "तीस",
    "तेश्रो",
    "तेस्रो",
    "तेह्र",
    "दश",
    "दशौं",
    "दुई",
    "दोश्रो",
    "दोस्रो",
    "नब्बे",
    "नवौं",
    "नौ",
    "पचास",
    "पन्ध्र",
    "पहिलो",
    "पाँच",
    "पाँचौं",
    "पांच",
    "पाचौँ",
    "प्रथम",
    "बाह्र",
    "बिस",
    "बीस",
    "लाख",
    "शुन्य",
    "शून्य",
    "सत्तरी",
    "सत्र",
    "सय",
    "सयौं",
    "साठी",
    "सात",
    "सातौं",
    "सोह्र",
    "हजार",
];

const fn is_ne_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0966}'..='\u{096F}')
}

fn is_ne_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_ne_digit)
}

/// Returns `true` if `text` has the lexical form of a Nepali or ASCII numeral, fraction, or ordinal.
#[must_use]
pub fn ne_like_num(text: &str) -> bool {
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
        return is_ne_digit_seq(num) && is_ne_digit_seq(denom);
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_ne_digit_seq(&compact) {
        return true;
    }
    let lowered = stripped.to_lowercase();
    if NE_NUM_WORDS.binary_search(&lowered.as_str()).is_ok() {
        return true;
    }
    for suffix in ["ौँ", "ौं"] {
        if let Some(stem) = lowered.strip_suffix(suffix)
            && !stem.is_empty()
            && (is_ne_digit_seq(stem) || NE_NUM_WORDS.binary_search(&stem).is_ok())
        {
            return true;
        }
    }
    false
}

/// Builds the declarative [`RulePackSpec`] for Nepali (`ne`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("ne");
    spec.prefixes = build_indic_prefixes();
    spec.suffixes = build_indic_suffixes(DEVANAGARI_WORD_CHARS, DEVANAGARI_DIGITS, "");
    spec.infixes = build_indic_infixes(DEVANAGARI_WORD_CHARS, DEVANAGARI_DIGITS);
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = NE_STOP_WORDS;
    spec.like_num = Some(ne_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Nepali (`ne`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn ne_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`ne_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    ne_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nepali_rule_pack_has_488_stop_words_deduplicates_sohra_and_preserves_function_words() {
        assert_eq!(NE_STOP_WORDS.len(), 488);
        for pair in NE_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted NE_STOP_WORDS: {:?}", pair);
        }
        for pair in NE_NUM_WORDS.windows(2) {
            assert!(
                pair[0] < pair[1],
                "unsorted or duplicate NE_NUM_WORDS: {:?}",
                pair
            );
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(
                pair[0].surface < pair[1].surface,
                "unsorted EXCEPTIONS: {} vs {}",
                pair[0].surface,
                pair[1].surface
            );
        }

        assert!(ne_like_num("२०८३"));
        assert!(ne_like_num("सोह्र"));
        assert!(ne_like_num("पाँचौं"));
        assert!(!ne_like_num("काठमाडौँ"));

        let spec = ne_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();
        let doc = tok
            .tokenize("डा. श्रेष्ठ वि.सं. २०८० मा काठमाडौँ-पोखरा १० कि.मि. हिँडे। उनी आए.")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "डा.",
                "श्रेष्ठ",
                "वि.सं.",
                "२०८०",
                "मा",
                "काठमाडौँ",
                "-",
                "पोखरा",
                "१०",
                "कि.मि.",
                "हिँडे",
                "।",
                "उनी",
                "आए",
                "."
            ]
        );
        // Baseline NORM expands abbreviations while preserving postpositions ("मा") unstemmed.
        assert_eq!(doc.get(0).unwrap().norm_().unwrap().as_ref(), "डाक्टर");
        assert_eq!(doc.get(2).unwrap().norm_().unwrap().as_ref(), "विक्रम संवत्");
        assert_eq!(doc.get(4).unwrap().norm_().unwrap().as_ref(), "मा");
    }
}
