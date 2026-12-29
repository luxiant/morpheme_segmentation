//! Gujarati (`gu`) Archetype A rule-pack language specification.
//!
//! Compiles Gujarati punctuation, dependent-vowel-aware trailing period splitting (`"છે."` ->
//! `["છે", "."]`), single and double dandas (`।`/`॥`), Gujarati abbreviations (`ઈ.સ.`, `તા.`,
//! `ડૉ.`, `કિ.મી.`), stop words ([`GU_STOP_WORDS`], `80` entries), and Gujarati numeral detection
//! ([`gu_like_num`], `૦`–`૯` and Gujarati number words) into a [`RulePackLanguageSpec`].

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::{build_indic_infixes, build_indic_prefixes, build_indic_suffixes};

// DD:F-3 — Detach trailing punctuation after Gujarati dependent vowel marks without fracturing combining clusters.
// DD:DQ-88 — Keep Archetype A Gujarati rule-pack self-contained without bundled .zlib lexicons.
// DD:DQ-93 — Compile spaCy Gujarati stop words (80), abbreviations, dandas, and Gujarati gu_like_num.

const GUJARATI_WORD_CHARS: &str = "\u{0A81}-\u{0AE3}\u{0AF9}-\u{0AFF}";
const GUJARATI_DIGITS: &str = "\u{0AE6}-\u{0AEF}";
const GUJARATI_EXTRA_CURRENCY: &str = "|\u{0AF1}";

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("ઈ.સ.", &[StaticExceptionToken::with_norm("ઈ.સ.", "ઈસવીસન")]),
    StaticExceptionRule::new(
        "ઈ.સ.પૂ.",
        &[StaticExceptionToken::with_norm("ઈ.સ.પૂ.", "ઈસવીસન પૂર્વે")],
    ),
    StaticExceptionRule::new(
        "કિ.ગ્રા.",
        &[StaticExceptionToken::with_norm("કિ.ગ્રા.", "કિલોગ્રામ")],
    ),
    StaticExceptionRule::new(
        "કિ.મી.",
        &[StaticExceptionToken::with_norm("કિ.મી.", "કિલોમીટર")],
    ),
    StaticExceptionRule::new("ડૉ.", &[StaticExceptionToken::with_norm("ડૉ.", "ડૉક્ટર")]),
    StaticExceptionRule::new("ડો.", &[StaticExceptionToken::with_norm("ડો.", "ડૉક્ટર")]),
    StaticExceptionRule::new("તા.", &[StaticExceptionToken::with_norm("તા.", "તારીખ")]),
    StaticExceptionRule::new("પૃ.", &[StaticExceptionToken::with_norm("પૃ.", "પૃષ્ઠ")]),
    StaticExceptionRule::new("પ્રો.", &[StaticExceptionToken::with_norm("પ્રો.", "પ્રોફેસર")]),
    StaticExceptionRule::new(
        "મિ.લી.",
        &[StaticExceptionToken::with_norm("મિ.લી.", "મિલીલીટર")],
    ),
    StaticExceptionRule::new("રૂ.", &[StaticExceptionToken::with_norm("રૂ.", "રૂપિયા")]),
    StaticExceptionRule::new("શ્રી.", &[StaticExceptionToken::with_norm("શ્રી.", "શ્રીમાન")]),
    StaticExceptionRule::new(
        "શ્રીમતી.",
        &[StaticExceptionToken::with_norm("શ્રીમતી.", "શ્રીમતી")],
    ),
    StaticExceptionRule::new(
        "સે.મી.",
        &[StaticExceptionToken::with_norm("સે.મી.", "સેન્ટીમીટર")],
    ),
    StaticExceptionRule::new("સ્વ.", &[StaticExceptionToken::with_norm("સ્વ.", "સ્વર્ગસ્થ")]),
];

/// Sorted Gujarati stop-word table (`80` entries adapted from `spacy/lang/gu/stop_words.py`).
pub const GU_STOP_WORDS: &[&str] = &[
    "અથવા",
    "અને",
    "અહીં",
    "આ",
    "આવી",
    "આવ્યું",
    "એ",
    "એટલો",
    "એમ",
    "એવી",
    "કરી",
    "કરે",
    "કર્યુ",
    "કર્યો",
    "કે",
    "કેટલા",
    "કેમ",
    "કોઈ",
    "છતાં",
    "છે",
    "છો",
    "જાઓ",
    "જાય",
    "જુઓ",
    "જે",
    "જેથી",
    "જેમ",
    "જેવા",
    "જેવું",
    "જ્યારે",
    "તથા",
    "તે",
    "તેઓ",
    "તેના",
    "તેની",
    "તેનું",
    "તેને",
    "તેમણે",
    "તેમના",
    "તેમનું",
    "તેમને",
    "તેમાં",
    "ત્યારબાદ",
    "ત્યારે",
    "થઈ",
    "થતો",
    "થાય",
    "થી",
    "દર",
    "દ્વારા",
    "નથી",
    "ના",
    "ની",
    "નું",
    "ને",
    "નો",
    "પણ",
    "પર",
    "પરંતુ",
    "પરથી",
    "માં",
    "માટે",
    "માત્ર",
    "રહી",
    "રહેલા",
    "રીતે",
    "લાગે",
    "શકે",
    "શકો",
    "શું",
    "સાથે",
    "સુધી",
    "સૌથી",
    "હતા",
    "હતી",
    "હતું",
    "હતો",
    "હવે",
    "હોય",
    "હોવા",
];

/// Sorted Gujarati cardinal and ordinal number words.
const GU_NUM_WORDS: &[&str] = &[
    "અગણોસિત્તેર",
    "અગિયાર",
    "અઠ્ઠાવન",
    "અઠ્ઠાવીસ",
    "અઠ્ઠોતેર",
    "અડતાળીસ",
    "અડસઠ",
    "અઢાર",
    "અઢી",
    "અબજ",
    "આઠ",
    "આઠમું",
    "આઠમો",
    "આડત્રીસ",
    "એંસી",
    "એક",
    "એકતાળીસ",
    "એકત્રીસ",
    "એકવીસ",
    "એકસઠ",
    "એકાવન",
    "એકોતેર",
    "ઓગણચાલીસ",
    "ઓગણચાળીસ",
    "ઓગણત્રીસ",
    "ઓગણપચાસ",
    "ઓગણસાઠ",
    "ઓગણીસ",
    "કરોડ",
    "ચઊદ",
    "ચાર",
    "ચાળીસ",
    "ચુંમાળીસ",
    "ચુંમોતેર",
    "ચોત્રીસ",
    "ચોથું",
    "ચોથો",
    "ચોપન",
    "ચોવીસ",
    "ચોસઠ",
    "ચૌદ",
    "છ",
    "છઠ્ઠું",
    "છઠ્ઠો",
    "છત્રીસ",
    "છપ્પન",
    "છવ્વીસ",
    "છાસઠ",
    "છેંતાળીસ",
    "છોતેર",
    "તેંતાળીસ",
    "તેત્રીસ",
    "તેર",
    "તોંતેર",
    "ત્રણ",
    "ત્રીજું",
    "ત્રીજો",
    "ત્રીસ",
    "ત્રેપન",
    "ત્રેવીસ",
    "ત્રેસઠ",
    "દશ",
    "દસ",
    "દસમું",
    "દસમો",
    "દોઢ",
    "નવ",
    "નવમું",
    "નવમો",
    "નેવુ",
    "નેવું",
    "પંચાવન",
    "પંચોતેર",
    "પંદર",
    "પચાસ",
    "પચીસ",
    "પચ્ચીસ",
    "પહેલી",
    "પહેલું",
    "પહેલો",
    "પાંચ",
    "પાંચમું",
    "પાંચમો",
    "પાંત્રીસ",
    "પાંસઠ",
    "પિસ્તાળીસ",
    "બત્રીસ",
    "બસો",
    "બાર",
    "બાવન",
    "બાવીસ",
    "બાસઠ",
    "બીજી",
    "બીજું",
    "બીજો",
    "બે",
    "બેતાળીસ",
    "બોતેર",
    "લાખ",
    "વીશ",
    "વીસ",
    "શૂન્ય",
    "સડસઠ",
    "સત્તર",
    "સત્તાવન",
    "સત્તાવીસ",
    "સાઠ",
    "સાડત્રીસ",
    "સાત",
    "સાતમું",
    "સાતમો",
    "સિત્તેર",
    "સિત્તોતેર",
    "સુડતાળીસ",
    "સો",
    "સોળ",
    "હજાર",
];

const fn is_gu_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0AE6}'..='\u{0AEF}')
}

fn is_gu_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_gu_digit)
}

/// Returns `true` if `text` has the lexical form of a Gujarati or ASCII numeral, fraction, or ordinal.
#[must_use]
pub fn gu_like_num(text: &str) -> bool {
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
        return is_gu_digit_seq(num) && is_gu_digit_seq(denom);
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_gu_digit_seq(&compact) {
        return true;
    }
    let lowered = stripped.to_lowercase();
    if GU_NUM_WORDS.binary_search(&lowered.as_str()).is_ok() {
        return true;
    }
    for suffix in ["મું", "મો", "મી", "મા"] {
        if let Some(stem) = lowered.strip_suffix(suffix)
            && !stem.is_empty()
            && (is_gu_digit_seq(stem) || GU_NUM_WORDS.binary_search(&stem).is_ok())
        {
            return true;
        }
    }
    false
}

/// Builds the declarative [`RulePackSpec`] for Gujarati (`gu`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("gu");
    spec.prefixes = build_indic_prefixes();
    spec.suffixes = build_indic_suffixes(
        GUJARATI_WORD_CHARS,
        GUJARATI_DIGITS,
        GUJARATI_EXTRA_CURRENCY,
    );
    spec.infixes = build_indic_infixes(GUJARATI_WORD_CHARS, GUJARATI_DIGITS);
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = GU_STOP_WORDS;
    spec.like_num = Some(gu_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Gujarati (`gu`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn gu_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`gu_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    gu_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gujarati_rule_pack_splits_trailing_period_after_matra_and_preserves_abbreviations() {
        assert_eq!(GU_STOP_WORDS.len(), 80);
        for pair in GU_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1]);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(pair[0].surface < pair[1].surface);
        }

        assert!(gu_like_num("૨૦૨૬"));
        assert!(gu_like_num("૧,૨૫૦"));
        assert!(gu_like_num("પચ્ચીસ"));
        assert!(gu_like_num("પહેલો"));
        assert!(!gu_like_num("ગુજરાત"));

        let spec = gu_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();
        let doc = tok
            .tokenize("ડૉ. પટેલ ઈ.સ. ૧૯૪૭ તા. ૧૫ ના રોજ અમદાવાદ-મુંબઈ ગયા છે.")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "ડૉ.",
                "પટેલ",
                "ઈ.સ.",
                "૧૯૪૭",
                "તા.",
                "૧૫",
                "ના",
                "રોજ",
                "અમદાવાદ",
                "-",
                "મુંબઈ",
                "ગયા",
                "છે",
                "."
            ]
        );
    }
}
