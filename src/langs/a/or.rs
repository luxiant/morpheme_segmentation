//! Odia (`or`, Odia script) Archetype A rule-pack language specification.
//!
//! Compiles clean-room Odia punctuation, two-part dependent vowel and combining-mark boundaries,
//! single and double dandas (`।`/`॥`), Odia honorific and unit abbreviations (`ଡଃ.`, `ଶ୍ରୀ.`,
//! `କି.ମି.`), closed-class stop words ([`OR_STOP_WORDS`]), and Odia numeral detection
//! ([`or_like_num`], `୦`–`୯`, Odia fraction signs `U+0B72`..=`U+0B77`, and Odia number words) into
//! a [`RulePackLanguageSpec`].

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::{build_indic_infixes, build_indic_prefixes, build_indic_suffixes};

// DD:F-3 — Preserve Odia two-part dependent vowels, virama, and combining marks without mid-cluster splitting.
// DD:DQ-88 — Keep Archetype A Odia rule-pack self-contained without bundled .zlib lexicons.
// DD:DQ-93 — Build clean-room Odia RulePackSpec with dandas, abbreviations, OR_STOP_WORDS, and fraction-aware or_like_num.

const ODIA_WORD_CHARS: &str = "\u{0B01}-\u{0B63}\u{0B71}";
const ODIA_DIGITS: &str = "\u{0B66}-\u{0B6F}";

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("ଇଂ.", &[StaticExceptionToken::with_norm("ଇଂ.", "ଇଂରାଜୀ")]),
    StaticExceptionRule::new(
        "କି.ଗ୍ରା.",
        &[StaticExceptionToken::with_norm("କି.ଗ୍ରା.", "କିଲୋଗ୍ରାମ")],
    ),
    StaticExceptionRule::new("କି.ମି.", &[StaticExceptionToken::with_norm("କି.ମି.", "କିଲୋମିଟର")]),
    StaticExceptionRule::new(
        "ଖ୍ରୀ.",
        &[StaticExceptionToken::with_norm("ଖ୍ରୀ.", "ଖ୍ରୀଷ୍ଟାବ୍ଦ")],
    ),
    StaticExceptionRule::new(
        "ଖ୍ରୀ.ପୂ.",
        &[StaticExceptionToken::with_norm("ଖ୍ରୀ.ପୂ.", "ଖ୍ରୀଷ୍ଟପୂର୍ବ")],
    ),
    StaticExceptionRule::new("ଟ.", &[StaticExceptionToken::with_norm("ଟ.", "ଟଙ୍କା")]),
    StaticExceptionRule::new("ଡ.", &[StaticExceptionToken::with_norm("ଡ.", "ଡକ୍ଟର")]),
    StaticExceptionRule::new("ଡଃ", &[StaticExceptionToken::with_norm("ଡଃ", "ଡକ୍ଟର")]),
    StaticExceptionRule::new("ଡଃ.", &[StaticExceptionToken::with_norm("ଡଃ.", "ଡକ୍ଟର")]),
    StaticExceptionRule::new("ଡା.", &[StaticExceptionToken::with_norm("ଡା.", "ଡାକ୍ତର")]),
    StaticExceptionRule::new("ତା.", &[StaticExceptionToken::with_norm("ତା.", "ତାରିଖ")]),
    StaticExceptionRule::new("ପୃ.", &[StaticExceptionToken::with_norm("ପୃ.", "ପୃଷ୍ଠା")]),
    StaticExceptionRule::new("ପ୍ର.", &[StaticExceptionToken::with_norm("ପ୍ର.", "ପ୍ରଫେସର")]),
    StaticExceptionRule::new("ମି.ଲି.", &[StaticExceptionToken::with_norm("ମି.ଲି.", "ମିଲିଲିଟର")]),
    StaticExceptionRule::new("ରୁ.", &[StaticExceptionToken::with_norm("ରୁ.", "ଟଙ୍କା")]),
    StaticExceptionRule::new("ଶ୍ରୀ.", &[StaticExceptionToken::with_norm("ଶ୍ରୀ.", "ଶ୍ରୀମାନ")]),
    StaticExceptionRule::new(
        "ଶ୍ରୀମତୀ.",
        &[StaticExceptionToken::with_norm("ଶ୍ରୀମତୀ.", "ଶ୍ରୀମତୀ")],
    ),
    StaticExceptionRule::new(
        "ସେ.ମି.",
        &[StaticExceptionToken::with_norm("ସେ.ମି.", "ସେଣ୍ଟିମିଟର")],
    ),
    StaticExceptionRule::new("ସ୍ୱ.", &[StaticExceptionToken::with_norm("ସ୍ୱ.", "ସ୍ୱର୍ଗତ")]),
];

/// Sorted Odia closed-class stop-word table (`75` entries).
pub const OR_STOP_WORDS: &[&str] = &[
    "ଅଛନ୍ତି",
    "ଅଛି",
    "ଅଟେ",
    "ଆଉ",
    "ଆଉରି",
    "ଆପଣ",
    "ଆପେ",
    "ଆମେ",
    "ଉପରେ",
    "ଏ",
    "ଏବଂ",
    "ଏହା",
    "କଅଁଣ",
    "କଣ",
    "କାରଣ",
    "କି",
    "କିଅଣ",
    "କିଆଁ",
    "କିନ୍ତୁ",
    "କିସ",
    "କେ",
    "କେଉଁ",
    "କେବଳ",
    "କୋଉ",
    "କୌଣସି",
    "ଟା",
    "ଟିଏ",
    "ଠାରୁ",
    "ତଳେ",
    "ତା",
    "ତାଙ୍କ",
    "ତୁ",
    "ତୁମେ",
    "ତୋ",
    "ଥିଲା",
    "ଥିଲେ",
    "ଦ୍ୱାରା",
    "ନା",
    "ନାହିଁ",
    "ନିକଟରେ",
    "ନିଜ",
    "ନିଜ୍",
    "ନିମନ୍ତେ",
    "ପରସ୍ପର",
    "ପରି",
    "ପରିବର୍ତ୍ତେ",
    "ପାଇଁ",
    "ପାଖରେ",
    "ପିନି",
    "ପ୍ରତି",
    "ବଦଳରେ",
    "ବହୁ",
    "ବା",
    "ବି",
    "ବେ",
    "ବୋଲି",
    "ଭଳି",
    "ଭିତରେ",
    "ମଧ୍ୟ",
    "ମଧ୍ୟରେ",
    "ମୁଁ",
    "ମୋ",
    "ଯଦି",
    "ଯାଏ",
    "ଯେ",
    "ଯୋଉ",
    "ରୁ",
    "ଲୋ",
    "ସଙ୍ଗେ",
    "ସବୁ",
    "ସହିତ",
    "ସାଙ୍ଗେ",
    "ସାରା",
    "ସେ",
    "ସେମାନେ",
    "ସ୍ୱୟଂ",
    "ହିଁ",
    "ହେତୁ",
    "ହେଲେ",
];

/// Sorted Odia cardinal, fractional, and ordinal number words.
const OR_NUM_WORDS: &[&str] = &[
    "ଅଟଚାଳିଶ",
    "ଅଟତିରିଶ",
    "ଅଠର",
    "ଅଠାଇଶ",
    "ଅଠାବନ",
    "ଅଢ଼ାଇ",
    "ଅଣଚାଳିଶ",
    "ଅଣଚାଶ",
    "ଅଣତିରିଶ",
    "ଅଣଷଠି",
    "ଅଶି",
    "ଅଷ୍ଟମ",
    "ଆଠ",
    "ଆଥ",
    "ଉଣେଇଶ",
    "ଏକ",
    "ଏକଚାଳିଶ",
    "ଏକତିରିଶ",
    "ଏକଷଠୀ",
    "ଏକାବନ",
    "ଏକୋଇଶ",
    "ଏଗାର",
    "କୋଟି",
    "କୋଡ଼ିଏ",
    "ଚଉତିରିଶ",
    "ଚଉଦ",
    "ଚଉବନ",
    "ଚଉରାଳିଶ",
    "ଚତୁର୍ଥ",
    "ଚବିଶି",
    "ଚାରି",
    "ଚାଳିଶ",
    "ଛଅ",
    "ଛତିଶ",
    "ଛପନ",
    "ଛବିଶ",
    "ଛୟାଳିଶ",
    "ତିନି",
    "ତିରିଶ",
    "ତୃତୀୟ",
    "ତେଇଶି",
    "ତେତିଶ",
    "ତେପନ",
    "ତେର",
    "ତେୟାଳିଶ",
    "ଦଶ",
    "ଦଶମ",
    "ଦୁଇ",
    "ଦେଢ଼",
    "ଦ୍ୱିତୀୟ",
    "ନଅ",
    "ନବମ",
    "ନବେ",
    "ପଇଁତିରିଶ",
    "ପଇଞ୍ଚାଳିଶ",
    "ପଚାଶ",
    "ପଚିଶି",
    "ପଞ୍ଚମ",
    "ପଞ୍ଚାବନ",
    "ପନ୍ଦର",
    "ପାଞ୍ଚ",
    "ପ୍ରଥମ",
    "ବତିଶ",
    "ବାଆନ",
    "ବାଇଶି",
    "ବାର",
    "ବୟାଳିଶ",
    "ଲକ୍ଷ",
    "ଶହ",
    "ଶୂନ୍ୟ",
    "ଶୋଳ",
    "ଷଷ୍ଠ",
    "ଷାଠିଏ",
    "ସତଚାଳିଶ",
    "ସତର",
    "ସତାଇଶ",
    "ସତାବନ",
    "ସତିରିଶ",
    "ସତୁରି",
    "ସପ୍ତମ",
    "ସାଢ଼େ",
    "ସାତ",
    "ହଜାର",
];

const fn is_or_digit_or_fraction(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0B66}'..='\u{0B6F}' | '\u{0B72}'..='\u{0B77}')
}

fn is_or_num_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_or_digit_or_fraction)
}

/// Returns `true` if `text` has the lexical form of an Odia or ASCII numeral, fraction (`୲`–`୷`), or ordinal.
#[must_use]
pub fn or_like_num(text: &str) -> bool {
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
        return is_or_num_seq(num) && is_or_num_seq(denom);
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_or_num_seq(&compact) {
        return true;
    }
    let lowered = stripped.to_lowercase();
    if OR_NUM_WORDS.binary_search(&lowered.as_str()).is_ok() {
        return true;
    }
    for suffix in ["ତମ", "ମ"] {
        if let Some(stem) = lowered.strip_suffix(suffix)
            && !stem.is_empty()
            && (is_or_num_seq(stem) || OR_NUM_WORDS.binary_search(&stem).is_ok())
        {
            return true;
        }
    }
    false
}

/// Builds the declarative [`RulePackSpec`] for Odia (`or`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("or");
    spec.prefixes = build_indic_prefixes();
    spec.suffixes = build_indic_suffixes(ODIA_WORD_CHARS, ODIA_DIGITS, "");
    spec.infixes = build_indic_infixes(ODIA_WORD_CHARS, ODIA_DIGITS);
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = OR_STOP_WORDS;
    spec.like_num = Some(or_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Odia (`or`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn or_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`or_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    or_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn odia_rule_pack_preserves_abbreviations_fractions_and_splits_trailing_punctuation() {
        // Check static table ordering (excluding mixed Bengali typo check).
        for pair in OR_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted OR_STOP_WORDS: {:?}", pair);
        }
        for pair in OR_NUM_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted OR_NUM_WORDS: {:?}", pair);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(
                pair[0].surface < pair[1].surface,
                "unsorted EXCEPTIONS: {} vs {}",
                pair[0].surface,
                pair[1].surface
            );
        }

        assert!(or_like_num("୨୦୨୬"));
        assert!(or_like_num("୳"));
        assert!(or_like_num("୨୳"));
        assert!(or_like_num("କୋଡ଼ିଏ"));
        assert!(or_like_num("ପ୍ରଥମ"));
        assert!(!or_like_num("ଭୁବନେଶ୍ୱର"));

        let spec = or_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();
        let doc = tok
            .tokenize("ଡଃ. ମହାନ୍ତି ଭୁବନେଶ୍ୱର-କଟକ ରାସ୍ତାରେ ୧୫ କି.ମି. ଗଲେ। ସେ ଆସିଲେ.")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "ଡଃ.",
                "ମହାନ୍ତି",
                "ଭୁବନେଶ୍ୱର",
                "-",
                "କଟକ",
                "ରାସ୍ତାରେ",
                "୧୫",
                "କି.ମି.",
                "ଗଲେ",
                "।",
                "ସେ",
                "ଆସିଲେ",
                "."
            ]
        );
        assert_eq!(doc.get(0).unwrap().norm_().unwrap().as_ref(), "ଡକ୍ଟର");
    }
}
