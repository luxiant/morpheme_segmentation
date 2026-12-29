//! Kashmiri (`ks`, ISO 639-2/3 alias `kas`) Archetype A dual-script rule-pack language specification.
//!
//! Configures right-to-left (`rtl`) default writing-system metadata while compiling shared
//! Perso-Arabic and Devanagari affix rules that keep Kashmiri phonemic letters and vowel diacritics
//! (`ؠ` `U+0620`, `ٲ` `U+0672`, `ٛ` `U+065B`, `ٟ` `U+065F`, `ۯ` `U+06EF`, and `U+064B..=U+065F`)
//! attached to word stems when trailing punctuation (`۔`, `؟`, `،`, `.`) is split. Binds both
//! vocalized and unvocalized Perso-Arabic alongside Devanagari closed-class stop words
//! ([`KS_STOP_WORDS`]), numerals ([`ks_like_num`]), and re-exports [`ks_normalize_view`] and
//! [`ks_normalize_view_with_options`].

use std::sync::Arc;

use spacy_core::WritingSystem;
use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::{
    build_dual_rtl_devanagari_infixes, build_dual_rtl_devanagari_prefixes,
    build_dual_rtl_devanagari_suffixes,
};
pub use crate::norm::{ks_normalize_view, ks_normalize_view_with_options};

// DD:F-3 — Preserve Kashmiri phonemic vowel marks (U+0620, U+065B, U+065F, U+0672) without mid-word splitting.
// DD:DQ-83 — Keep internal cardinal lookup tables and helper predicates private to this module.
// DD:DQ-88 — Keep Archetype A Kashmiri rule-pack free of bundled .zlib open-class archives.
// DD:DQ-103 — Activate Kashmiri (ks / kas) in LANGUAGE_CATALOG as an implemented scheduled Indic language.
// DD:DQ-104 — Bind Wiktionary-purified vocalized/unvocalized Perso-Arabic and Devanagari closed-class tables.
// DD:DQ-105 — Default Kashmiri WritingSystem to RTL while supporting Perso-Arabic and Devanagari scripts simultaneously.
// DD:O-5 — Fulfill scheduled Indic language pack implementation for Kashmiri (ks).

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new(
        "پروفیسر.",
        &[StaticExceptionToken::with_norm("پروفیسر.", "پروفیسر")],
    ),
    StaticExceptionRule::new(
        "ڈاکٹر.",
        &[StaticExceptionToken::with_norm("ڈاکٹر.", "ڈاکٹر")],
    ),
    StaticExceptionRule::new(
        "کلومیٹر.",
        &[StaticExceptionToken::with_norm("کلومیٹر.", "کلومیٹر")],
    ),
    StaticExceptionRule::new(
        "कि.मी.",
        &[StaticExceptionToken::with_norm("कि.मी.", "किलोमीटर")],
    ),
    StaticExceptionRule::new("डॉ.", &[StaticExceptionToken::with_norm("डॉ.", "डॉक्टर")]),
    StaticExceptionRule::new("डॉ॰", &[StaticExceptionToken::with_norm("डॉ॰", "डॉक्टर")]),
    StaticExceptionRule::new("प्रो.", &[StaticExceptionToken::with_norm("प्रो.", "प्रोफ़ेसर")]),
    StaticExceptionRule::new("श्री.", &[StaticExceptionToken::with_norm("श्री.", "श्रीमान")]),
    StaticExceptionRule::new("श्री॰", &[StaticExceptionToken::with_norm("श्री॰", "श्रीमान")]),
];

/// Sorted Kashmiri closed-class stop-word table (`155` vocalized/unvocalized Perso-Arabic and Devanagari entries).
pub const KS_STOP_WORDS: &[&str] = &[
    "آ",
    "آسہِ",
    "أسؠ",
    "از",
    "اماپۆز",
    "اندر",
    "اوس",
    "اَز",
    "اَماپۆز",
    "اَنٛدَر",
    "باپتھ",
    "باپَتھ",
    "بَہ",
    "بہ",
    "بہٕ",
    "بۄ",
    "تام",
    "تامتھ",
    "تامَتھ",
    "تم",
    "توے",
    "تَوَے",
    "تُہؠ",
    "تِم",
    "تھِے",
    "تھے",
    "تہ",
    "تہٕ",
    "تیلہ",
    "تیٚلہِ",
    "در",
    "دَر",
    "راتھ",
    "زِ",
    "ستؠ",
    "سُہ",
    "سٟتؠ",
    "سہ",
    "سۄ",
    "سیت",
    "منز",
    "منزباگ",
    "مَنٛز",
    "مَنٛزباگ",
    "مَنٛزٕ",
    "مۄکھ",
    "مۄکھٕ",
    "نتہ",
    "نش",
    "نَتہٕ",
    "نَکھٕ",
    "نِش",
    "نکھ",
    "نہ",
    "نہٕ",
    "وۄدنی",
    "وۄدٕنی",
    "ٲدؠ",
    "ٲس",
    "پؠٹھ",
    "پتھر",
    "پرتھ",
    "پرَٛتھ",
    "پنن",
    "پَتھَر",
    "پَنُن",
    "پَگاہ",
    "پُژھؠ",
    "پٮ۪ٹھ",
    "پژھؠ",
    "پگاہ",
    "پیٹھ",
    "چھ",
    "چھَس",
    "چھُ",
    "چھُس",
    "چھِ",
    "چھےٚ",
    "ژٕ",
    "کتھ",
    "کر",
    "کس",
    "کن",
    "کَتھ",
    "کَر",
    "کُس",
    "کِن",
    "کیا",
    "کیاز",
    "کیٛا",
    "کیٛازِ",
    "کیٛاہ",
    "گراہ",
    "گَراہ",
    "ہیۆر",
    "یانؠ",
    "یلہ",
    "یلے",
    "ینہ",
    "یو",
    "یور",
    "یَوٕ",
    "یِلّہِ",
    "یِلّے",
    "یِنہٕ",
    "یہ",
    "یہِ",
    "ییلہ",
    "ییمس",
    "ییٚلہِ",
    "ییٚمِس",
    "अज़",
    "आ",
    "ओत्रॖ",
    "ओस",
    "कथ",
    "कर",
    "कुस",
    "क्या",
    "क्याज़ि",
    "क्वस",
    "ख्वतॖ",
    "च़ॆ",
    "च़ॖ",
    "छस",
    "छि",
    "छु",
    "छॆ",
    "ताम",
    "तामथ",
    "तिम",
    "तुह्य",
    "तॖ",
    "दर",
    "निश",
    "नॖ",
    "पगाह",
    "पतॖ",
    "पनुन",
    "पॆठ",
    "बहार",
    "बापथ",
    "ब्व",
    "बॖ",
    "मंज़",
    "मंज़ॖ",
    "मॆ",
    "यि",
    "यिल्लि",
    "यिल्ले",
    "राथ",
    "सु",
    "स्व",
    "सॗत्य",
    "ॳस्य",
];

const KS_NUM_WORDS: &[&str] = &[
    "آٹھ",
    "ارب",
    "ارترہ",
    "ارتٲجہہ",
    "ارتٲجی",
    "ارداہ",
    "ارستتھ",
    "ارشيتھ",
    "ارنمتھ",
    "ارونزاہ",
    "ارہٲٹھ",
    "اَرَب",
    "اَرٕترٕٛہ",
    "اَرٕتٲجِہہ",
    "اَرٕتٲجی",
    "اَرٕداہ",
    "اَرٕسَتَتھ",
    "اَرٕشيٖتھ",
    "اَرٕنَمَتھ",
    "اَرٕوَنٛزاہ",
    "اَرٕہٲٹھ",
    "اَٹھووُہ",
    "اَکھ",
    "اٹھووہ",
    "اکھ",
    "باہ",
    "بَہہ",
    "بہہ",
    "ترستتھ",
    "ترنمتھ",
    "ترواہ",
    "ترونزاہ",
    "ترُٛسَتَتھ",
    "ترُٛنَمَتھ",
    "ترُٛواہ",
    "ترُٛوَنٛزاہ",
    "ترُٛہٲٹھ",
    "ترٕٛسَتَتھ",
    "ترٕٛنَمَتھ",
    "ترٕٛوَنٛزاہ",
    "ترٕٛہ",
    "ترٕٛہٲٹھ",
    "ترٛۆوُہ",
    "ترٛےٚ",
    "ترہ",
    "ترہٲٹھ",
    "ترۆوہ",
    "ترے",
    "داہ",
    "دستتھ",
    "دنمتھ",
    "دونزاہ",
    "دُسَتَتھ",
    "دُنَمَتھ",
    "دُوَنٛزاہ",
    "دٔہ",
    "دہ",
    "زتووہ",
    "زٕ",
    "زٕتووُہ",
    "زہ",
    "ساس",
    "ستتھ",
    "ستووہ",
    "ستھ",
    "سداہ",
    "سَتووُہ",
    "سَتَتھ",
    "سَتھ",
    "سَداہ",
    "شراہ",
    "شستتھ",
    "شنمتھ",
    "شونزاہ",
    "شيتھ",
    "شيٖتھ",
    "شُراہ",
    "شُسَتَتھ",
    "شُنَمَتھ",
    "شُوَنٛزاہ",
    "شُہٲٹھ",
    "شہٲٹھ",
    "شیٹھ",
    "شے",
    "شےٚ",
    "صفر",
    "صِفَر",
    "لَچھ",
    "لچھ",
    "نمتھ",
    "نو",
    "نَمَتھ",
    "نَو",
    "وُہ",
    "وہ",
    "ٲٹھ",
    "پانٛژھ",
    "پانژھ",
    "پنداہ",
    "پنزاہ",
    "پنژاہ",
    "پنژہ",
    "پَنٛداہ",
    "پَنٛژاہ",
    "پٕنٛژٕہ",
    "پٲنٛژھ",
    "پٲنژھ",
    "ڈۄڈ",
    "ژتجہہ",
    "ژتجی",
    "ژستتھ",
    "ژنمتھ",
    "ژور",
    "ژونزاہ",
    "ژَتجِہہ",
    "ژَتجی",
    "ژُسَتَتھ",
    "ژُنَمَتھ",
    "ژُوَنٛزاہ",
    "ژُہٲٹھ",
    "ژہٲٹھ",
    "ژۄداہ",
    "ژۆوُہ",
    "ژۆوہ",
    "کاہ",
    "کرور",
    "کَرور",
    "کَہہ",
    "کھرب",
    "کھَرَب",
    "کہہ",
    "کۄرور",
    "ہتھ",
    "ہَتھ",
    "अकॖशीथ",
    "अख",
    "अर्दाह",
    "करोर",
    "काह",
    "च़तजी",
    "च़ोर",
    "च़्वदाह",
    "ज़ॖ",
    "त्रुवाह",
    "त्रॆ",
    "त्रॖह",
    "दऺह",
    "दाह",
    "नमथ",
    "नव",
    "पंज़ाह",
    "पंदाह",
    "पऻंछ़",
    "पांछ़",
    "बाह",
    "लछ",
    "वुह",
    "शीठ",
    "शीथ",
    "शुराह",
    "शॆ",
    "सतथ",
    "सथ",
    "सदाह",
    "सास",
    "सिफ़र",
    "हथ",
    "ॴठ",
];

const fn is_ks_digit(ch: char) -> bool {
    ch.is_ascii_digit()
        || matches!(
            ch,
            '\u{0660}'..='\u{0669}' | '\u{06F0}'..='\u{06F9}' | '\u{0966}'..='\u{096F}'
        )
}

fn is_ks_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_ks_digit)
}

const fn is_kashmiri_optional_diacritic(ch: char) -> bool {
    matches!(ch, '\u{064B}'..='\u{065F}' | '\u{0670}' | '\u{0640}')
}

/// Returns `true` if `text` has the lexical form of a Kashmiri numeral in Perso-Arabic
/// (vocalized or unvocalized), Devanagari, or ASCII digits and number words.
#[must_use]
pub fn ks_like_num(text: &str) -> bool {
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
        return is_ks_digit_seq(num) && is_ks_digit_seq(denom);
    }

    let compact: String = stripped
        .chars()
        .filter(|&c| !matches!(c, ',' | '.' | '\u{066B}' | '\u{066C}'))
        .collect();
    if is_ks_digit_seq(&compact) {
        return true;
    }

    if KS_NUM_WORDS.binary_search(&stripped).is_ok() {
        return true;
    }

    let unvocalized: String = stripped
        .chars()
        .filter(|&c| !is_kashmiri_optional_diacritic(c))
        .collect();
    !unvocalized.is_empty() && KS_NUM_WORDS.binary_search(&unvocalized.as_str()).is_ok()
}

/// Builds the declarative [`RulePackSpec`] for Kashmiri (`ks`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("ks");
    spec.writing_system = Some(WritingSystem {
        direction: String::from("rtl"),
        has_case: false,
        has_letters: true,
    });
    spec.prefixes = build_dual_rtl_devanagari_prefixes();
    spec.suffixes = build_dual_rtl_devanagari_suffixes("");
    spec.infixes = build_dual_rtl_devanagari_infixes();
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = KS_STOP_WORDS;
    spec.like_num = Some(ks_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Kashmiri (`ks`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack regular-expression or exception
/// compilation fails.
pub fn ks_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`ks_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    ks_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kashmiri_rule_pack_preserves_vowel_marks_and_supports_vocalized_unvocalized_and_devanagari()
    {
        for pair in KS_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted stop words: {:?}", pair);
        }
        for pair in KS_NUM_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted num words: {:?}", pair);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(pair[0].surface < pair[1].surface);
        }

        // Vocalized, unvocalized, and Devanagari forms are all present, with zero Sharada characters.
        assert!(KS_STOP_WORDS.binary_search(&"مَنٛز").is_ok());
        assert!(KS_STOP_WORDS.binary_search(&"منز").is_ok());
        assert!(KS_STOP_WORDS.binary_search(&"मंज़").is_ok());
        assert!(
            KS_STOP_WORDS
                .iter()
                .chain(KS_NUM_WORDS.iter())
                .all(|w| !w.chars().any(|c| ('\u{11180}'..='\u{111DF}').contains(&c)))
        );

        assert!(ks_like_num("اَکھ"));
        assert!(ks_like_num("اکھ"));
        assert!(ks_like_num("अख"));
        assert!(ks_like_num("پٲنٛژھ"));
        assert!(ks_like_num("۲۰۲۶"));
        assert!(ks_like_num("२०२६"));
        assert!(!ks_like_num("کٲشُر"));

        let spec = ks_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        assert_eq!(vocab.writing_system().direction, "rtl");
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let doc = tok
            .tokenize("ڈاکٹر. کٲشُر چھُ باغَس مَنٛز سٟتؠ۔ डॉ. कॉशुर छु बागस मंज़।")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "ڈاکٹر.",
                "کٲشُر",
                "چھُ",
                "باغَس",
                "مَنٛز",
                "سٟتؠ",
                "۔",
                "डॉ.",
                "कॉशुर",
                "छु",
                "बागस",
                "मंज़",
                "।",
            ]
        );
    }
}
