//! Sindhi (`sd`, ISO 639-2/3 alias `snd`) Archetype A dual-script rule-pack language specification.
//!
//! Configures right-to-left (`rtl`) default writing-system metadata while compiling shared
//! Perso-Arabic and Devanagari affix rules that preserve Sindhi implosive consonants (`ٻ`, `ڄ`,
//! `ڏ`, `ڳ`), Swash Kaf (`ڪ` `U+06AA`) versus Keheh (`ک` `U+06A9`), and standalone Sindhi word
//! signs (`۽` `U+06FD` `"and"`, `۾` `U+06FE` `"in"`). Also binds dual-script abbreviations,
//! sorted closed-class stop words ([`SD_STOP_WORDS`]), numeral detection ([`sd_like_num`]), and
//! re-exports [`sd_normalize_view`] and [`sd_normalize_view_with_options`].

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
pub use crate::norm::{sd_normalize_view, sd_normalize_view_with_options};

// DD:F-3 — Preserve Perso-Arabic and Devanagari codepoint boundaries and Sindhi word signs U+06FD/U+06FE.
// DD:DQ-83 — Keep internal cardinal lookup tables and helper predicates private to this module.
// DD:DQ-88 — Keep Archetype A Sindhi rule-pack free of bundled .zlib open-class archives.
// DD:DQ-103 — Activate Sindhi (sd / snd) in LANGUAGE_CATALOG as an implemented scheduled Indic language.
// DD:DQ-104 — Bind Wiktionary-purified dual-script Sindhi closed-class stop words, abbreviations, and numerals.
// DD:DQ-105 — Default Sindhi WritingSystem to RTL while supporting Perso-Arabic and Devanagari scripts simultaneously.
// DD:O-5 — Fulfill scheduled Indic language pack implementation for Sindhi (sd).

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("ايم.", &[StaticExceptionToken::with_norm("ايم.", "ايم")]),
    StaticExceptionRule::new("بي.", &[StaticExceptionToken::with_norm("بي.", "بي")]),
    StaticExceptionRule::new("مسٽر.", &[StaticExceptionToken::with_norm("مسٽر.", "مسٽر")]),
    StaticExceptionRule::new(
        "پروفيسر.",
        &[StaticExceptionToken::with_norm("پروفيسر.", "پروفيسر")],
    ),
    StaticExceptionRule::new(
        "ڊاڪٽر.",
        &[StaticExceptionToken::with_norm("ڊاڪٽر.", "ڊاڪٽر")],
    ),
    StaticExceptionRule::new("ڊي.", &[StaticExceptionToken::with_norm("ڊي.", "ڊي")]),
    StaticExceptionRule::new(
        "ڪلوميٽر.",
        &[StaticExceptionToken::with_norm("ڪلوميٽر.", "ڪلوميٽر")],
    ),
    StaticExceptionRule::new(
        "ڪلوگرام.",
        &[StaticExceptionToken::with_norm("ڪلوگرام.", "ڪلوگرام")],
    ),
    StaticExceptionRule::new(
        "कि.मी.",
        &[StaticExceptionToken::with_norm("कि.मी.", "किलोमीटर")],
    ),
    StaticExceptionRule::new("डॉ.", &[StaticExceptionToken::with_norm("डॉ.", "डॉक्टर")]),
    StaticExceptionRule::new("डॉ॰", &[StaticExceptionToken::with_norm("डॉ॰", "डॉक्टर")]),
    StaticExceptionRule::new("प्रो.", &[StaticExceptionToken::with_norm("प्रो.", "प्रोफ़ेसर")]),
    StaticExceptionRule::new("रु.", &[StaticExceptionToken::with_norm("रु.", "रुपये")]),
    StaticExceptionRule::new("श्री.", &[StaticExceptionToken::with_norm("श्री.", "श्रीमान")]),
    StaticExceptionRule::new("श्री॰", &[StaticExceptionToken::with_norm("श्री॰", "श्रीमान")]),
];

/// Sorted Sindhi closed-class stop-word table (`166` Perso-Arabic and Devanagari entries).
pub const SD_STOP_WORDS: &[&str] = &[
    "آء",
    "آءٌ",
    "آئون",
    "آئُون",
    "آهن",
    "آهي",
    "آهيان",
    "آهين",
    "آहे",
    "اسان",
    "اسين",
    "اندر",
    "اهو",
    "اَسِين",
    "اُهو",
    "اِهو",
    "اڳي",
    "بدران",
    "به",
    "تائين",
    "تان",
    "تمام",
    "تنهنجو",
    "ته",
    "تو",
    "تون",
    "توهين",
    "توڙي",
    "تي",
    "تَه",
    "تُون",
    "جا",
    "جن",
    "جو",
    "جون",
    "جي",
    "جيڪَڏَهِن",
    "جيڪڏهن",
    "سان",
    "سمورو",
    "سوڌو",
    "سَمُورو",
    "سَڀُ",
    "سڀ",
    "صرف",
    "فقط",
    "لاءِ",
    "مان",
    "متان",
    "منهنجو",
    "مون",
    "مگر",
    "نه",
    "هئا",
    "هئي",
    "هتي",
    "هن",
    "هنن",
    "هو",
    "هوء",
    "هوءَ",
    "هي",
    "هيء",
    "هيو",
    "هُنَ",
    "هُو",
    "هِنَ",
    "هِي",
    "وري",
    "وَٽِ",
    "وٽ",
    "يا",
    "ٻاجهان",
    "ٻاجهنئن",
    "ٻاجهون",
    "ٻاجھان",
    "ٻاجھون",
    "ٻاهر",
    "پاڻ",
    "پاڻَ",
    "پر",
    "پَرَ",
    "پڻ",
    "ٿا",
    "ٿو",
    "ٿي",
    "ڇا",
    "ڏانهين",
    "کان",
    "کون",
    "کي",
    "ڪجھه",
    "ڪري",
    "ڪني",
    "ڪهڙو",
    "ڪو",
    "ڪيئن",
    "ڪيترو",
    "ڪير",
    "ڪيرُ",
    "ڪٿي",
    "گڏ",
    "ھو",
    "۽",
    "۾",
    "असां",
    "असीं",
    "आउं",
    "आहिनि",
    "इहो",
    "उहो",
    "ऐं",
    "कने",
    "करे",
    "किहड़ो",
    "कुझु",
    "केतिरो",
    "केरु",
    "को",
    "खां",
    "खे",
    "खों",
    "छा",
    "जा",
    "जी",
    "जे",
    "जेकॾहिं",
    "जो",
    "डांहीं",
    "त",
    "तमामु",
    "तव्हीं",
    "तां",
    "ताईं",
    "तुंहिंजो",
    "तूं",
    "ते",
    "तो",
    "तोड़े",
    "थियो",
    "पर",
    "पाण",
    "बि",
    "मां",
    "मुंहिजो",
    "मूं",
    "में",
    "या",
    "लाइ",
    "वटि",
    "सभु",
    "समूरो",
    "सां",
    "सिर्फ़ु",
    "सूधो",
    "हिन",
    "हिननि",
    "ही",
    "हीअ",
    "हुई",
    "हुओ",
    "हुन",
    "हुननि",
    "हू",
    "हूअ",
    "ॿाझां",
];

const SD_NUM_WORDS: &[&str] = &[
    "ارب",
    "ارڙهن",
    "اسي",
    "اوڻيهه",
    "اَرڙَهَن",
    "اَسِي",
    "اَٺَ",
    "اُوڻِيهَه",
    "اٺ",
    "تيرنهن",
    "تيرهن",
    "تيرَنهَن",
    "تيرَهَن",
    "ده",
    "سؤ",
    "ست",
    "ستر",
    "سترهن",
    "سهس",
    "سو",
    "سورهن",
    "سورَهَن",
    "سَؤُ",
    "سَترَهَن",
    "سَتَ",
    "سَتَرِ",
    "سَهَسُ",
    "سَٺِ",
    "سٺ",
    "لَکُ",
    "لک",
    "نو",
    "نوي",
    "نَوي",
    "نَوَ",
    "هزار",
    "هَزارُ",
    "هِڪَ",
    "هِڪُ",
    "هڪ",
    "ويهه",
    "وِيهَه",
    "يارنهن",
    "يارهن",
    "يارَنهَن",
    "يارَهَن",
    "ٻارنهن",
    "ٻارهن",
    "ٻارَنهَن",
    "ٻارَهَن",
    "ٻه",
    "ٻيو",
    "ٻَه",
    "ٻُڙِي",
    "ٻڙي",
    "ٻہ",
    "ٽي",
    "ٽيهه",
    "ٽيون",
    "ٽِيهَه",
    "پنج",
    "پنجاه",
    "پنجاهه",
    "پنجون",
    "پندرهن",
    "پهريون",
    "پَنجاه",
    "پَنجاهَه",
    "پَنجَ",
    "پَندرَهَن",
    "چار",
    "چارِ",
    "چاليهه",
    "چالِيهَه",
    "چوٿون",
    "چوڏهن",
    "چوڏَهَن",
    "ڇه",
    "ڇهه",
    "ڇَهَ",
    "ڇَهَه",
    "ڏهه",
    "ڏَهَه",
    "کرب",
    "ڪارهن",
    "ڪارَهَن",
    "ڪروڙ",
    "ڪِروڙُ",
    "अठ",
    "अरबु",
    "अर्ड़हं",
    "असी",
    "ऊणीह",
    "कारहं",
    "किरोड़ु",
    "खरुबु",
    "चारि",
    "चालीह",
    "चोथों",
    "चोॾहं",
    "छह",
    "टियों",
    "टीह",
    "टे",
    "तेरहं",
    "नव",
    "नवे",
    "पंज",
    "पंजाह",
    "पंजों",
    "पंद्रहं",
    "पहिरियों",
    "यारहं",
    "लखु",
    "वीह",
    "सउ",
    "सठि",
    "सत",
    "सतरि",
    "सत्रहं",
    "सहसु",
    "सोरहं",
    "हज़ारु",
    "हिक",
    "हिकु",
    "ॾह",
    "ॿ",
    "ॿारहं",
    "ॿियो",
    "ॿुड़ी",
];

const fn is_sd_digit(ch: char) -> bool {
    ch.is_ascii_digit()
        || matches!(
            ch,
            '\u{0660}'..='\u{0669}' | '\u{06F0}'..='\u{06F9}' | '\u{0966}'..='\u{096F}'
        )
}

fn is_sd_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_sd_digit)
}

const fn is_optional_arabic_harakat(ch: char) -> bool {
    matches!(ch, '\u{064B}'..='\u{0652}' | '\u{0670}' | '\u{0640}')
}

/// Returns `true` if `text` has the lexical form of a Sindhi numeral in Perso-Arabic, Devanagari,
/// or ASCII digits and number words.
#[must_use]
pub fn sd_like_num(text: &str) -> bool {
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
        return is_sd_digit_seq(num) && is_sd_digit_seq(denom);
    }

    let compact: String = stripped
        .chars()
        .filter(|&c| !matches!(c, ',' | '.' | '\u{066B}' | '\u{066C}'))
        .collect();
    if is_sd_digit_seq(&compact) {
        return true;
    }

    if SD_NUM_WORDS.binary_search(&stripped).is_ok() {
        return true;
    }

    let unvocalized: String = stripped
        .chars()
        .filter(|&c| !is_optional_arabic_harakat(c))
        .collect();
    !unvocalized.is_empty() && SD_NUM_WORDS.binary_search(&unvocalized.as_str()).is_ok()
}

/// Builds the declarative [`RulePackSpec`] for Sindhi (`sd`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("sd");
    spec.writing_system = Some(WritingSystem {
        direction: String::from("rtl"),
        has_case: false,
        has_letters: true,
    });
    spec.prefixes = build_dual_rtl_devanagari_prefixes();
    spec.suffixes = build_dual_rtl_devanagari_suffixes("");
    spec.infixes = build_dual_rtl_devanagari_infixes();
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = SD_STOP_WORDS;
    spec.like_num = Some(sd_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Sindhi (`sd`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack regular-expression or exception
/// compilation fails.
pub fn sd_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`sd_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    sd_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sindhi_rule_pack_enforces_rtl_dual_script_and_excludes_dakar_dice_terms() {
        for pair in SD_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted stop words: {:?}", pair);
        }
        for pair in SD_NUM_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted num words: {:?}", pair);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(pair[0].surface < pair[1].surface);
        }

        // Sindhi word signs and oblique 1sg pronoun must be stop words, never dice numerals.
        assert!(SD_STOP_WORDS.binary_search(&"۽").is_ok());
        assert!(SD_STOP_WORDS.binary_search(&"۾").is_ok());
        assert!(SD_STOP_WORDS.binary_search(&"مون").is_ok());
        assert!(SD_STOP_WORDS.binary_search(&"جهاز").is_err());
        assert!(SD_STOP_WORDS.binary_search(&"ڏسڻي").is_err());

        assert!(sd_like_num("٢٠٢٦"));
        assert!(sd_like_num("۲۰۲۶"));
        assert!(sd_like_num("२०२६"));
        assert!(sd_like_num("ٽي"));
        assert!(sd_like_num("هزار"));
        assert!(sd_like_num("हिकु"));
        assert!(!sd_like_num("مون"));
        assert!(!sd_like_num("بڪٽ"));
        assert!(!sd_like_num("لان"));
        assert!(!sd_like_num("نار"));
        assert!(!sd_like_num("آر"));
        assert!(!sd_like_num("ويئي"));

        let spec = sd_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        assert_eq!(vocab.writing_system().direction, "rtl");
        assert!(!vocab.writing_system().has_case);
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let doc = tok
            .tokenize("ڊاڪٽر. سومرو سنڌي ڪتاب ۽ اسڪول ۾ ٣ ڪلوميٽر هليو۔ डॉ. सिन्धी पुस्तक ऐं स्कूल में।")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "ڊاڪٽر.",
                "سومرو",
                "سنڌي",
                "ڪتاب",
                "۽",
                "اسڪول",
                "۾",
                "٣",
                "ڪلوميٽر",
                "هليو",
                "۔",
                "डॉ.",
                "सिन्धी",
                "पुस्तक",
                "ऐं",
                "स्कूल",
                "में",
                "।",
            ]
        );
    }
}
