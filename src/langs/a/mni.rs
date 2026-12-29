//! Manipuri / Meitei (`mni`) Archetype A Meetei Mayek rule-pack language specification.
//!
//! Preserves Meetei Mayek base letters, Lonsum final consonants, dependent vowel signs, Lum Iyek
//! tone mark (`U+ABEC`), Apun Iyek virama (`U+ABED`), Meetei Mayek Extensions, and co-used
//! Bengali-Assamese characters inside word tokens while splitting Cheikhei (`꯫` `U+ABEB`),
//! extended punctuation (`꫰` `U+AAF0`, `꫱` `U+AAF1`), and dandas (`।`, `॥`). Binds purified
//! closed-class stop words ([`MNI_STOP_WORDS`]) and Meetei Mayek / Bengali numeral detection
//! ([`mni_like_num`]).

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{RulePackLanguageSpec, RulePackSpec};
use crate::langs::a::{
    build_meetei_mayek_infixes, build_meetei_mayek_prefixes, build_meetei_mayek_suffixes,
};

// DD:F-3 — Preserve Meetei Mayek Lum Iyek (U+ABEC), Apun Iyek (U+ABED), dependent vowels, and Lonsum finals.
// DD:DQ-83 — Keep internal cardinal lookup tables and helper predicates private to this module.
// DD:DQ-88 — Keep Archetype A Manipuri rule-pack free of bundled .zlib open-class archives.
// DD:DQ-103 — Activate Manipuri (mni) in LANGUAGE_CATALOG as an implemented scheduled Indic language.
// DD:DQ-104 — Bind purified Manipuri closed-class stop words and supplemented Meetei/Bengali cardinals.
// DD:DQ-106 — Split Cheikhei (꯫, ꫰, ꫱) punctuation and bind Meetei digits ꯰-꯹ and Bengali digits ০-৯ in mni_like_num.
// DD:O-5 — Fulfill scheduled Indic language pack implementation for Manipuri (mni).

/// Sorted Manipuri closed-class stop-word table (`75` Meetei Mayek and co-used Bengali-Assamese entries).
pub const MNI_STOP_WORDS: &[&str] = &[
    "অদু",
    "অদুবু",
    "অদোম",
    "অমসুং",
    "অসি",
    "ঐ",
    "ঐখোই",
    "ওই",
    "কদাই",
    "কনা",
    "করি",
    "গী",
    "দগী",
    "দা",
    "দি",
    "নং",
    "নত্তে",
    "নত্ত্রগ",
    "না",
    "নি",
    "বু",
    "মখোই",
    "মদু",
    "মসি",
    "মহাক",
    "লৈ",
    "সু",
    "ꯀꯅꯥ",
    "ꯀꯅꯥꯒꯨꯝꯕ",
    "ꯀꯔꯝꯅ",
    "ꯀꯔꯤ",
    "ꯀꯔꯤꯒꯤ",
    "ꯀꯗꯥꯏ",
    "ꯀꯗꯧꯉꯩ",
    "ꯁꯨ",
    "ꯂꯩ",
    "ꯃꯁꯤ",
    "ꯃꯁꯤꯒꯤ",
    "ꯃꯈꯣꯏ",
    "ꯃꯍꯥꯛ",
    "ꯃꯔꯝꯅꯥ",
    "ꯃꯗꯨ",
    "ꯃꯥ",
    "ꯄꯨ",
    "ꯅ",
    "ꯅꯠꯇꯦ",
    "ꯅꯠꯇ꯭ꯔꯒ",
    "ꯅꯡ",
    "ꯅꯤ",
    "ꯅꯥ",
    "ꯇꯒꯤ",
    "ꯈ꯭ꯋꯥꯏ",
    "ꯍꯣꯏ",
    "ꯑꯁꯤ",
    "ꯑꯁꯤꯒꯤ",
    "ꯑꯁꯤꯗ",
    "ꯑꯃꯁꯨꯡ",
    "ꯑꯇꯩ",
    "ꯑꯗꯣꯝ",
    "ꯑꯗꯨ",
    "ꯑꯗꯨꯅꯥ",
    "ꯑꯗꯨꯒꯤ",
    "ꯑꯗꯨꯕꯨ",
    "ꯑꯗꯨꯗ",
    "ꯑꯣꯏ",
    "ꯑꯣꯏꯔꯤ",
    "ꯑꯩ",
    "ꯑꯩꯈꯣꯏ",
    "ꯒ",
    "ꯒꯤ",
    "ꯕꯨ",
    "ꯗ",
    "ꯗꯒꯤ",
    "ꯗꯤ",
    "ꯗꯥ",
];

const MNI_NUM_WORDS: &[&str] = &[
    "অনি",
    "অম",
    "অমা",
    "অহুম",
    "কুন",
    "চা",
    "তরা",
    "তরুক",
    "তরেৎ",
    "নিপান",
    "ফুন",
    "মঙা",
    "মরি",
    "মাপন",
    "লিসিং",
    "ꯀꯣꯇꯤ",
    "ꯀꯨꯜ",
    "ꯀꯨꯟ",
    "ꯀꯨꯟꯊ꯭ꯔꯥ",
    "ꯂꯤꯁꯤꯡ",
    "ꯂꯥꯈ",
    "ꯃꯂꯤ",
    "ꯃꯉꯥ",
    "ꯃꯔꯤ",
    "ꯃꯔꯤꯐꯨ",
    "ꯃꯔꯤꯐꯨꯇꯔꯥ",
    "ꯃꯥꯄꯟ",
    "ꯅꯤꯄꯥꯜ",
    "ꯅꯤꯄꯥꯟ",
    "ꯅꯤꯐꯨ",
    "ꯆꯥ",
    "ꯆꯥꯃꯥ",
    "ꯇꯂꯦꯠ",
    "ꯇꯂꯨꯛ",
    "ꯇꯔꯥ",
    "ꯇꯔꯥꯃꯥꯊꯣꯏ",
    "ꯇꯔꯥꯅꯤꯊꯣꯏ",
    "ꯇꯔꯦꯠ",
    "ꯇꯔꯨꯛ",
    "ꯌꯥꯡꯈꯩ",
    "ꯍꯨꯝꯐꯨ",
    "ꯍꯨꯝꯐꯨꯇꯔꯥ",
    "ꯐꯨꯜ",
    "ꯐꯨꯟ",
    "ꯑꯃ",
    "ꯑꯃꯥ",
    "ꯑꯅꯤ",
    "ꯑꯍꯨꯝ",
];

const fn is_mni_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{ABF0}'..='\u{ABF9}' | '\u{09E6}'..='\u{09EF}')
}

fn is_mni_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_mni_digit)
}

/// Returns `true` if `text` has the lexical form of a Manipuri numeral in Meetei Mayek (`꯰-꯹`),
/// co-used Bengali (`০-৯`), or ASCII digits and number words.
#[must_use]
pub fn mni_like_num(text: &str) -> bool {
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
        return is_mni_digit_seq(num) && is_mni_digit_seq(denom);
    }

    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_mni_digit_seq(&compact) {
        return true;
    }

    MNI_NUM_WORDS.binary_search(&stripped).is_ok()
}

/// Builds the declarative [`RulePackSpec`] for Manipuri (`mni`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("mni");
    spec.prefixes = build_meetei_mayek_prefixes();
    spec.suffixes = build_meetei_mayek_suffixes("");
    spec.infixes = build_meetei_mayek_infixes();
    spec.static_stop_words = MNI_STOP_WORDS;
    spec.like_num = Some(mni_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Manipuri (`mni`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack regular-expression compilation fails.
pub fn mni_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`mni_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    mni_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manipuri_rule_pack_preserves_tone_and_virama_splits_cheikhei_and_excludes_contaminated_intj()
    {
        for pair in MNI_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted stop words: {:?}", pair);
        }
        for pair in MNI_NUM_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted num words: {:?}", pair);
        }

        // Verify supplemented closed-class items and exclusion of misclassified anatomical nouns.
        assert!(MNI_STOP_WORDS.binary_search(&"ꯑꯗꯨꯕꯨ").is_ok());
        assert!(MNI_STOP_WORDS.binary_search(&"ꯅꯠꯇ꯭ꯔꯒ").is_ok());
        assert!(MNI_STOP_WORDS.binary_search(&"ꯊꯨꯟ").is_err());
        assert!(MNI_STOP_WORDS.binary_search(&"ꯇꯤ").is_err());
        assert!(MNI_STOP_WORDS.binary_search(&"ꯇꯨꯔꯨꯝ").is_err());

        assert!(mni_like_num("꯹"));
        assert!(mni_like_num("꯲꯰꯲꯶"));
        assert!(mni_like_num("২০২৬"));
        assert!(mni_like_num("ꯃꯥꯄꯟ"));
        assert!(mni_like_num("ꯆꯥ"));
        assert!(mni_like_num("ꯂꯤꯁꯤꯡ"));
        assert!(!mni_like_num("ꯃꯤꯇꯩꯂꯣꯟ"));

        let spec = mni_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let doc = tok
            .tokenize("ꯑꯩꯈꯣꯏ ꯃꯤꯇꯩꯂꯣꯟ ꯑꯃꯁꯨꯡ ꯈ꯭ꯋꯥꯏ ꯹ ꯆꯥ ꯂꯤꯁꯤꯡ꯫ মসি বাংলা।")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "ꯑꯩꯈꯣꯏ",
                "ꯃꯤꯇꯩꯂꯣꯟ",
                "ꯑꯃꯁꯨꯡ",
                "ꯈ꯭ꯋꯥꯏ",
                "꯹",
                "ꯆꯥ",
                "ꯂꯤꯁꯤꯡ",
                "꯫",
                "মসি",
                "বাংলা",
                "।",
            ]
        );
    }
}
