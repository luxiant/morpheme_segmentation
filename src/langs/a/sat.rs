//! Santali (`sat`) Archetype A Ol Chiki rule-pack language specification.
//!
//! Preserves Ol Chiki alphabetic letters (`U+1C5A..=U+1C77`) and inline phonological/glottal
//! modifier letters (`U+1C78..=U+1C7D`, including Phaarkaa `ᱼ` `U+1C7C` inside verb forms such as
//! `"ᱢᱮᱱᱟᱜᱼᱟ"`) as contiguous word characters, splits native Mucaad (`᱾` `U+1C7E`) and Double
//! Mucaad (`᱿` `U+1C7F`) sentence punctuation, and binds sorted closed-class stop words
//! ([`SAT_STOP_WORDS`]) alongside Ol Chiki decimal digit (`᱐-᱙`) and cardinal detection
//! ([`sat_like_num`]).

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{RulePackLanguageSpec, RulePackSpec};
use crate::langs::a::{build_ol_chiki_infixes, build_ol_chiki_prefixes, build_ol_chiki_suffixes};

// DD:F-3 — Preserve Ol Chiki base letters and modifier marks (U+1C78..=U+1C7D, including Phaarkaa U+1C7C) inside words.
// DD:DQ-83 — Keep internal cardinal lookup tables and helper predicates private to this module.
// DD:DQ-88 — Keep Archetype A Santali rule-pack free of bundled .zlib open-class archives.
// DD:DQ-103 — Activate Santali (sat) in LANGUAGE_CATALOG as an implemented scheduled Indic language.
// DD:DQ-104 — Bind Wiktionary-purified Ol Chiki closed-class stop words and numerals (excluding leading-hyphen affixes).
// DD:DQ-106 — Split Ol Chiki Mucaad (᱾) and Double Mucaad (᱿) punctuation and bind Ol Chiki digits ᱐-᱙ in sat_like_num.
// DD:O-5 — Fulfill scheduled Indic language pack implementation for Santali (sat).

/// Sorted Santali Ol Chiki closed-class stop-word table (`83` entries, preserving standalone `"ᱨᱮ"`
/// while excluding hyphen-prefixed affix headwords).
pub const SAT_STOP_WORDS: &[&str] = &[
    "ᱚᱠᱚᱭ",
    "ᱚᱠᱚᱭᱠᱚ",
    "ᱚᱠᱟᱨᱮ",
    "ᱚᱦᱚ",
    "ᱚᱱᱛᱮ",
    "ᱚᱱᱟ",
    "ᱛᱟᱦᱮᱸᱠᱟᱱᱟ",
    "ᱛᱟᱦᱮᱸᱡ",
    "ᱛᱤᱱᱟᱹᱜ",
    "ᱛᱤᱱᱨᱮ",
    "ᱛᱮ",
    "ᱜᱮ",
    "ᱜᱳᱞᱚ",
    "ᱜᱳᱴᱟ",
    "ᱞᱟᱹᱜᱤᱫ",
    "ᱞᱟᱹᱠᱛᱤ",
    "ᱟᱞᱮ",
    "ᱟᱡ",
    "ᱟᱢ",
    "ᱟᱨ",
    "ᱟᱨᱦᱳᱸ",
    "ᱟᱫᱳ",
    "ᱟᱯᱮ",
    "ᱟᱵᱚ",
    "ᱟᱵᱮᱱ",
    "ᱟᱹᱞᱤᱧ",
    "ᱟᱹᱰᱤ",
    "ᱟᱹᱰᱤᱜᱟᱱ",
    "ᱠᱚ",
    "ᱠᱟᱱ",
    "ᱠᱟᱱᱟ",
    "ᱠᱤᱱ",
    "ᱠᱷᱚᱡ",
    "ᱠᱷᱚᱱ",
    "ᱠᱷᱟᱱ",
    "ᱡᱚᱛᱚ",
    "ᱡᱟᱦᱟᱸ",
    "ᱡᱟᱦᱟᱸᱭ",
    "ᱡᱮ",
    "ᱢᱮ",
    "ᱢᱮᱱᱟᱜ",
    "ᱢᱮᱱᱟᱜᱼᱟ",
    "ᱤᱧ",
    "ᱤᱱᱟᱹ",
    "ᱤᱱᱤ",
    "ᱥᱟᱞᱟᱜ",
    "ᱥᱟᱶ",
    "ᱥᱮ",
    "ᱥᱮᱱ",
    "ᱦᱚᱭᱚᱜ",
    "ᱦᱚᱸ",
    "ᱦᱟᱱᱟ",
    "ᱦᱟᱹᱱᱤ",
    "ᱦᱤᱱᱟᱹ",
    "ᱨᱮ",
    "ᱨᱮᱭᱟᱜ",
    "ᱨᱮᱱ",
    "ᱩᱱᱠᱚ",
    "ᱩᱱᱠᱤᱱ",
    "ᱩᱱᱤ",
    "ᱪᱮᱞᱮ",
    "ᱪᱮᱠᱟᱛᱮ",
    "ᱪᱮᱫ",
    "ᱫᱚ",
    "ᱮ",
    "ᱮᱴᱟᱜᱼᱤᱡ",
    "ᱯᱩᱨᱟᱹ",
    "ᱱᱚᱛᱮ",
    "ᱱᱚᱜᱼᱚᱸᱭ",
    "ᱱᱚᱶᱟ",
    "ᱱᱟ",
    "ᱱᱤᱛᱚᱜ",
    "ᱱᱤᱭᱟᱹ",
    "ᱱᱩᱤ",
    "ᱱᱩᱭ",
    "ᱴᱷᱮᱡ",
    "ᱴᱷᱮᱱ",
    "ᱵᱟ",
    "ᱵᱟᱝ",
    "ᱵᱟᱦᱨᱮ",
    "ᱵᱟᱱᱟᱨ",
    "ᱵᱟᱹᱱᱩ",
    "ᱵᱟᱹᱱᱩᱜᱼᱟ",
];

const SAT_NUM_WORDS: &[&str] = &[
    "ᱛᱩᱨᱩᱭ",
    "ᱜᱮᱞ",
    "ᱞᱟᱠ",
    "ᱞᱟᱠᱷ",
    "ᱟᱨᱮ",
    "ᱠᱚᱨᱚᱲ",
    "ᱢᱚᱬᱮ",
    "ᱢᱚᱬᱮᱸ",
    "ᱢᱤᱫ",
    "ᱤᱥᱤ",
    "ᱤᱨᱟᱹᱞ",
    "ᱥᱟᱭ",
    "ᱥᱩᱱ",
    "ᱥᱳ",
    "ᱦᱟᱡᱟᱨ",
    "ᱮᱠᱚ",
    "ᱮᱭᱟᱭ",
    "ᱯᱩᱱ",
    "ᱯᱮ",
    "ᱯᱳᱱ",
    "ᱵᱟᱨ",
];

const fn is_sat_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{1C50}'..='\u{1C59}')
}

fn is_sat_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_sat_digit)
}

/// Returns `true` if `text` has the lexical form of a Santali Ol Chiki or ASCII numeral or fraction.
#[must_use]
pub fn sat_like_num(text: &str) -> bool {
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
        return is_sat_digit_seq(num) && is_sat_digit_seq(denom);
    }

    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_sat_digit_seq(&compact) {
        return true;
    }

    SAT_NUM_WORDS.binary_search(&stripped).is_ok()
}

/// Builds the declarative [`RulePackSpec`] for Santali (`sat`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("sat");
    spec.prefixes = build_ol_chiki_prefixes();
    spec.suffixes = build_ol_chiki_suffixes("");
    spec.infixes = build_ol_chiki_infixes();
    spec.static_stop_words = SAT_STOP_WORDS;
    spec.like_num = Some(sat_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Santali (`sat`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack regular-expression compilation fails.
pub fn sat_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`sat_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    sat_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn santali_rule_pack_preserves_phaarkaa_and_splits_mucaad_and_ol_chiki_digits() {
        for pair in SAT_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted stop words: {:?}", pair);
        }
        for pair in SAT_NUM_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted num words: {:?}", pair);
        }

        assert!(SAT_STOP_WORDS.binary_search(&"ᱨᱮ").is_ok());
        assert!(SAT_STOP_WORDS.binary_search(&"-ᱨᱮ").is_err());
        assert!(SAT_STOP_WORDS.binary_search(&"ᱢᱮᱱᱟᱜᱼᱟ").is_ok());

        assert!(sat_like_num("᱒᱐᱒᱖"));
        assert!(sat_like_num("ᱢᱤᱫ"));
        assert!(sat_like_num("ᱤᱨᱟᱹᱞ"));
        assert!(sat_like_num("ᱦᱟᱡᱟᱨ"));
        assert!(!sat_like_num("ᱥᱟᱱᱛᱟᱲᱤ"));

        let spec = sat_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let doc = tok.tokenize("ᱤᱧ ᱚᱲᱟᱜ ᱨᱮ ᱢᱮᱱᱟᱜᱼᱟ᱾ ᱑᱐+᱒᱐=᱓᱐᱿").unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "ᱤᱧ",
                "ᱚᱲᱟᱜ",
                "ᱨᱮ",
                "ᱢᱮᱱᱟᱜᱼᱟ",
                "᱾",
                "᱑᱐",
                "+",
                "᱒᱐",
                "=",
                "᱓᱐",
                "᱿",
            ]
        );
    }
}
