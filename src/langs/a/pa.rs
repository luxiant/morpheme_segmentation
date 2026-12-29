//! Punjabi (`pa`, Gurmukhi script) Archetype A rule-pack language specification.
//!
//! Compiles clean-room Gurmukhi punctuation, dependent-vowel and `tippi`/`addak`/`bindi`
//! combining-mark boundaries, single and double dandas (`।`/`॥`), Punjabi apostrophe postposition
//! contractions (`'ਚ`, `'ਚੋਂ`, `'ਤੇ`) and honorific/unit abbreviations (`ਡਾ.`, `ਪ੍ਰੋ.`, `ਕਿ.ਮੀ.`),
//! closed-class stop words ([`PA_STOP_WORDS`]), and Gurmukhi numeral detection ([`pa_like_num`],
//! `੦`–`੯` and Punjabi cardinal/ordinal words) into a [`RulePackLanguageSpec`].

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::{build_indic_infixes, build_indic_prefixes, build_indic_suffixes};

// DD:F-3 — Preserve Gurmukhi combining vowel signs, tippi, addak, bindi, and halant without mid-cluster splitting.
// DD:DQ-88 — Keep Archetype A Punjabi rule-pack self-contained without bundled .zlib lexicons.
// DD:DQ-93 — Build clean-room Gurmukhi Punjabi RulePackSpec with dandas, contractions, PA_STOP_WORDS, and pa_like_num.

const GURMUKHI_WORD_CHARS: &str = "\u{0A01}-\u{0A63}\u{0A70}-\u{0A75}";
const GURMUKHI_DIGITS: &str = "\u{0A66}-\u{0A6F}";

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("'ਚ", &[StaticExceptionToken::with_norm("'ਚ", "ਵਿੱਚ")]),
    StaticExceptionRule::new("'ਚੋਂ", &[StaticExceptionToken::with_norm("'ਚੋਂ", "ਵਿੱਚੋਂ")]),
    StaticExceptionRule::new("'ਤੇ", &[StaticExceptionToken::with_norm("'ਤੇ", "ਉੱਤੇ")]),
    StaticExceptionRule::new("ਈ.", &[StaticExceptionToken::with_norm("ਈ.", "ਈਸਵੀ")]),
    StaticExceptionRule::new(
        "ਈ.ਪੂ.",
        &[StaticExceptionToken::with_norm("ਈ.ਪੂ.", "ਈਸਾ ਪੂਰਵ")],
    ),
    StaticExceptionRule::new(
        "ਕਿ.ਗ੍ਰਾ.",
        &[StaticExceptionToken::with_norm("ਕਿ.ਗ੍ਰਾ.", "ਕਿਲੋਗ੍ਰਾਮ")],
    ),
    StaticExceptionRule::new(
        "ਕਿ.ਮੀ.",
        &[StaticExceptionToken::with_norm("ਕਿ.ਮੀ.", "ਕਿਲੋਮੀਟਰ")],
    ),
    StaticExceptionRule::new("ਡਾ.", &[StaticExceptionToken::with_norm("ਡਾ.", "ਡਾਕਟਰ")]),
    StaticExceptionRule::new("ਪ੍ਰੋ.", &[StaticExceptionToken::with_norm("ਪ੍ਰੋ.", "ਪ੍ਰੋਫ਼ੈਸਰ")]),
    StaticExceptionRule::new("ਪੰ.", &[StaticExceptionToken::with_norm("ਪੰ.", "ਪੰਡਿਤ")]),
    StaticExceptionRule::new(
        "ਮਿ.ਲੀ.",
        &[StaticExceptionToken::with_norm("ਮਿ.ਲੀ.", "ਮਿਲੀਲੀਟਰ")],
    ),
    StaticExceptionRule::new("ਰੁ.", &[StaticExceptionToken::with_norm("ਰੁ.", "ਰੁਪਏ")]),
    StaticExceptionRule::new("ਸ.", &[StaticExceptionToken::with_norm("ਸ.", "ਸਰਦਾਰ")]),
    StaticExceptionRule::new("ਸ਼੍ਰੀ.", &[StaticExceptionToken::with_norm("ਸ਼੍ਰੀ.", "ਸ਼੍ਰੀਮਾਨ")]),
    StaticExceptionRule::new(
        "ਸੈ.ਮੀ.",
        &[StaticExceptionToken::with_norm("ਸੈ.ਮੀ.", "ਸੈਂਟੀਮੀਟਰ")],
    ),
    StaticExceptionRule::new("ਸ੍ਰੀ.", &[StaticExceptionToken::with_norm("ਸ੍ਰੀ.", "ਸ੍ਰੀਮਾਨ")]),
    StaticExceptionRule::new("ਸ੍ਵ.", &[StaticExceptionToken::with_norm("ਸ੍ਵ.", "ਸਵਰਗੀ")]),
    StaticExceptionRule::new("’ਚ", &[StaticExceptionToken::with_norm("’ਚ", "ਵਿੱਚ")]),
    StaticExceptionRule::new("’ਚੋਂ", &[StaticExceptionToken::with_norm("’ਚੋਂ", "ਵਿੱਚੋਂ")]),
    StaticExceptionRule::new("’ਤੇ", &[StaticExceptionToken::with_norm("’ਤੇ", "ਉੱਤੇ")]),
];

/// Sorted Gurmukhi Punjabi closed-class stop-word table (`184` entries).
pub const PA_STOP_WORDS: &[&str] = &[
    "'ਚ",
    "'ਚੋਂ",
    "'ਤੇ",
    "ਅਗਰ",
    "ਅਤੇ",
    "ਅਨੁਸਾਰ",
    "ਅਸਾਂ",
    "ਅਸਾਡਾ",
    "ਅਸਾਥੋਂ",
    "ਅਸਾਨੂੰ",
    "ਅਸੀਂ",
    "ਆਂ",
    "ਆਪ",
    "ਆਪਣਾ",
    "ਆਪਣਿਆਂ",
    "ਆਪਣੀ",
    "ਆਪਣੀਆਂ",
    "ਆਪਣੇ",
    "ਆਪਾਂ",
    "ਆਵਦਾ",
    "ਆਹ",
    "ਇਸ",
    "ਇਹ",
    "ਇਹਦਾ",
    "ਇਹਨਾਂ",
    "ਇਹਨੂੰ",
    "ਉਨ੍ਹਾਂ",
    "ਉਸ",
    "ਉਹ",
    "ਉਹਦਾ",
    "ਉਹਨਾਂ",
    "ਉਹਨੂੰ",
    "ਉੱਤੇ",
    "ਉੱਪਰ",
    "ਏ",
    "ਏਸ",
    "ਓਸ",
    "ਓਹ",
    "ਕਈ",
    "ਕਦੋਂ",
    "ਕਾ",
    "ਕਾਹ",
    "ਕਿ",
    "ਕਿਉਂਕਿ",
    "ਕਿਤੇ",
    "ਕਿਸ",
    "ਕਿਹੜਾ",
    "ਕਿੰਨਾ",
    "ਕਿੰਨ੍ਹਾਂ",
    "ਕੀ",
    "ਕੁਛ",
    "ਕੁਝ",
    "ਕੇ",
    "ਕੋਈ",
    "ਕੋਲ਼",
    "ਕੌਣ",
    "ਖ਼ੁਦ",
    "ਖਾਂ",
    "ਛੁੱਟ",
    "ਜਾਂ",
    "ਜਿਸ",
    "ਜਿਹਾ",
    "ਜਿਹੜਾ",
    "ਜਿੰਨ੍ਹਾਂ",
    "ਜੇ",
    "ਜੇਕਰ",
    "ਜੋ",
    "ਤਾਂ",
    "ਤਾਈਂ",
    "ਤੁਆਡਾ",
    "ਤੁਧ",
    "ਤੁਸਾਂ",
    "ਤੁਸਾਡਾ",
    "ਤੁਸਾਥੋਂ",
    "ਤੁਸਾਨੂੰ",
    "ਤੁਸੀਂ",
    "ਤੁਹਾਡਾ",
    "ਤੁਹਾਥੋਂ",
    "ਤੁਹਾਨੂੰ",
    "ਤੂੰ",
    "ਤੇ",
    "ਤੇਰਾ",
    "ਤੈਂ",
    "ਤੈਂਡਾ",
    "ਤੈਡਾ",
    "ਤੈਥੋਂ",
    "ਤੈਨੂੰ",
    "ਤੋਂ",
    "ਤੱਕ",
    "ਥੋਂ",
    "ਥੋਡਾ",
    "ਥੋੜਾ",
    "ਥੋੜ੍ਹਾ",
    "ਦਾ",
    "ਦਿਆਂ",
    "ਦੀ",
    "ਦੀਆਂ",
    "ਦੁਆਰਾ",
    "ਦੇ",
    "ਦੋਵੇਂ",
    "ਨਜੀਕ",
    "ਨਹੀਂ",
    "ਨਾ",
    "ਨਾਲ",
    "ਨਾਲ਼",
    "ਨੀ",
    "ਨੂੰ",
    "ਨੇ",
    "ਪਰ",
    "ਬਗ਼ੈਰ",
    "ਬਤੌਰ",
    "ਬਮੂਜਬ",
    "ਬਰਾਏ",
    "ਬਲਕਿ",
    "ਬਸ",
    "ਬਾਅਦ",
    "ਬਾਜੇ",
    "ਬਾਝ",
    "ਬਾਝੋਂ",
    "ਬਾਬਤ",
    "ਬਾਰੇ",
    "ਬਿਨ",
    "ਬਿਨਾਂ",
    "ਬਿੱਚ",
    "ਭਲਾਂ",
    "ਭਾਵੇਂ",
    "ਮਗਰ",
    "ਮਤ",
    "ਮਤਾਂ",
    "ਮੁਹਰੇ",
    "ਮੇਰਾ",
    "ਮੇਰਿਆਂ",
    "ਮੇਰੀ",
    "ਮੇਰੀਆਂ",
    "ਮੇਰੇ",
    "ਮੈਂ",
    "ਮੈਂਡਾ",
    "ਮੈਡਾ",
    "ਮੈਥੋਂ",
    "ਮੈਨੂੰ",
    "ਮੰਝਾਰ",
    "ਲਈ",
    "ਲੇਕਿਨ",
    "ਵਰਗਾ",
    "ਵਾ",
    "ਵਾਂਗ",
    "ਵਾਲ਼ਾ",
    "ਵਾਲ਼ਿਆਂ",
    "ਵਾਲ਼ੀ",
    "ਵਾਲ਼ੇ",
    "ਵਿਚ",
    "ਵਿਚਕਾਰ",
    "ਵਿਹੂਣਾ",
    "ਵਿੱਚ",
    "ਵਿੱਚੋਂ",
    "ਵੀ",
    "ਵੱਲ",
    "ਵੱਲੋਂ",
    "ਸਗੋਂ",
    "ਸਣੇ",
    "ਸਭ",
    "ਸਮ",
    "ਸਹਿਤ",
    "ਸਾਡਾ",
    "ਸਾਡੀ",
    "ਸਾਥੋਂ",
    "ਸਾਨੂੰ",
    "ਸਾਨੇ",
    "ਸਾਮ੍ਹਣੇ",
    "ਸਾਰਾ",
    "ਸੁੱਧਾ",
    "ਸੇਤੀ",
    "ਸੋ",
    "ਹਨ",
    "ਹਰ",
    "ਹਰੇਕ",
    "ਹਸਬ",
    "ਹਾਲਾਂਕਿ",
    "ਹਾਹ",
    "ਹੀ",
    "ਹੇ",
    "ਹੇਠ",
    "ਹੈ",
    "ਹੋਰ",
];

/// Sorted Gurmukhi Punjabi cardinal and ordinal number words.
const PA_NUM_WORDS: &[&str] = &[
    "ਅਠਤਾਲ਼ੀ",
    "ਅਠਵੰਝਾ",
    "ਅਠਾਈ",
    "ਅਠਾਨਵੇਂ",
    "ਅਠਾਰਾਂ",
    "ਅਠਾਸੀ",
    "ਅਠਾਹਠ",
    "ਅਠੱਤਰ",
    "ਅਠੱਤੀ",
    "ਅਰਬ",
    "ਅੱਠ",
    "ਅੱਸੀ",
    "ਇਕ",
    "ਇਕਤਾਲ਼ੀ",
    "ਇਕਵੰਜਾ",
    "ਇਕਾਨਵੇਂ",
    "ਇਕਾਸੀ",
    "ਇਕਾਹਠ",
    "ਇਕ੍ਹੱਤਰ",
    "ਇਕੱਤੀ",
    "ਇੱਕ",
    "ਇੱਕੀ",
    "ਉਣਤਾਲ਼ੀ",
    "ਉਣਾਨਵੇਂ",
    "ਉਣਾਸੀ",
    "ਉਣਾਹਠ",
    "ਉਣ੍ਹੱਤਰ",
    "ਉਣੰਜਾ",
    "ਉਣੱਤੀ",
    "ਉੱਨੀ",
    "ਕਰੋੜ",
    "ਗਿਆਰਾਂ",
    "ਚਾਰ",
    "ਚਾਲ਼ੀ",
    "ਚਾਲ੍ਹੀ",
    "ਚੁਤਾਲ਼ੀ",
    "ਚੁਰਾਸੀ",
    "ਚੁਰ੍ਹਾਨਵੇਂ",
    "ਚੁਰੰਜਾ",
    "ਚੁਹੱਤਰ",
    "ਚੌਤੀ",
    "ਚੌਥਾ",
    "ਚੌਥੀ",
    "ਚੌਥੇ",
    "ਚੌਦਾਂ",
    "ਚੌਵੀ",
    "ਚੌਹਠ",
    "ਛਤਾਲ਼ੀ",
    "ਛਪੰਜਾ",
    "ਛਿਆਸੀ",
    "ਛਿਆਹਠ",
    "ਛਿਹੱਤਰ",
    "ਛਿਾਨ੍ਹਵੇਂ",
    "ਛੀ",
    "ਛੇ",
    "ਛੇਵਾਂ",
    "ਛੱਤੀ",
    "ਛੱਬੀ",
    "ਢਾਈ",
    "ਤਰਤਾਲ਼ੀ",
    "ਤਰਵੰਜਾ",
    "ਤਿਰਾਨਵੇਂ",
    "ਤਿਰਾਸੀ",
    "ਤਿਹੱਤਰ",
    "ਤਿੰਨ",
    "ਤਿੱਨ",
    "ਤੀਜਾ",
    "ਤੀਜੀ",
    "ਤੀਜੇ",
    "ਤੀਹ",
    "ਤੇਈ",
    "ਤੇਤੀ",
    "ਤੇਰਾਂ",
    "ਤ੍ਰੇਹਠ",
    "ਤ੍ਰੈ",
    "ਦਸ",
    "ਦਸਵਾਂ",
    "ਦਹ",
    "ਦਾਹ",
    "ਦੂਜਾ",
    "ਦੂਜੀ",
    "ਦੂਜੇ",
    "ਦੋ",
    "ਨੌਂ",
    "ਨੌਂਵਾਂ",
    "ਨੜ੍ਹਿਨਵੇਂ",
    "ਨੱਬੇ",
    "ਪਚਵੰਜਾ",
    "ਪਚਾਨਵੇਂ",
    "ਪਹਿਲਾ",
    "ਪਹਿਲੀ",
    "ਪਹਿਲੇ",
    "ਪੈਂਤੀ",
    "ਪੈਂਹਠ",
    "ਪੰਜ",
    "ਪੰਜਤਾਲੀ",
    "ਪੰਜਵਾਂ",
    "ਪੰਜਾਸੀ",
    "ਪੰਜਾਹ",
    "ਪੰਝੀ",
    "ਪੰਝੱਤਰ",
    "ਪੰਤਾਲ਼ੀ",
    "ਪੰਦਰਾਂ",
    "ਪੱਚੀ",
    "ਬਤਾਲ਼ੀ",
    "ਬਵੰਜਾ",
    "ਬਹੱਤਰ",
    "ਬਾਈ",
    "ਬਾਨਵੇਂ",
    "ਬਾਰਾਂ",
    "ਬਾਹਠ",
    "ਬਿਆਸੀ",
    "ਬੱਤੀ",
    "ਯਕ",
    "ਲੱਖ",
    "ਵੀਹ",
    "ਸਤਵੰਜਾ",
    "ਸਤਾਈ",
    "ਸਤਾਨਵੇਂ",
    "ਸਤਾਰਾਂ",
    "ਸਤਾਸੀ",
    "ਸਤਾਹਠ",
    "ਸਤੱਤਰ",
    "ਸਿਫਰ",
    "ਸਿਫ਼ਰ",
    "ਸੈਂਤੀ",
    "ਸੋਲ਼ਾਂ",
    "ਸੌ",
    "ਸੰਤਾਲ਼ੀ",
    "ਸੱਠ",
    "ਸੱਤ",
    "ਸੱਤਰ",
    "ਸੱਤਵਾਂ",
    "ਹਜ਼ਾਰ",
    "ਹਜਾਰ",
];

const fn is_pa_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0A66}'..='\u{0A6F}')
}

fn is_pa_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_pa_digit)
}

/// Returns `true` if `text` has the lexical form of a Gurmukhi Punjabi or ASCII numeral, fraction, or ordinal.
#[must_use]
pub fn pa_like_num(text: &str) -> bool {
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
        return is_pa_digit_seq(num) && is_pa_digit_seq(denom);
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_pa_digit_seq(&compact) {
        return true;
    }
    let lowered = stripped.to_lowercase();
    if PA_NUM_WORDS.binary_search(&lowered.as_str()).is_ok() {
        return true;
    }
    for suffix in ["ਵਾਂ", "ਵੀਂ", "ਵੇਂ"] {
        if let Some(stem) = lowered.strip_suffix(suffix)
            && !stem.is_empty()
            && (is_pa_digit_seq(stem) || PA_NUM_WORDS.binary_search(&stem).is_ok())
        {
            return true;
        }
    }
    false
}

/// Builds the declarative [`RulePackSpec`] for Punjabi (`pa`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("pa");
    spec.prefixes = build_indic_prefixes();
    spec.suffixes = build_indic_suffixes(GURMUKHI_WORD_CHARS, GURMUKHI_DIGITS, "");
    spec.infixes = build_indic_infixes(GURMUKHI_WORD_CHARS, GURMUKHI_DIGITS);
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = PA_STOP_WORDS;
    spec.like_num = Some(pa_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Punjabi (`pa`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn pa_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`pa_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    pa_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn punjabi_rule_pack_preserves_contractions_abbreviations_and_checks_gurmukhi_like_num() {
        for pair in PA_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted PA_STOP_WORDS: {:?}", pair);
        }
        for pair in PA_NUM_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted PA_NUM_WORDS: {:?}", pair);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(
                pair[0].surface < pair[1].surface,
                "unsorted EXCEPTIONS: {} vs {}",
                pair[0].surface,
                pair[1].surface
            );
        }

        assert!(pa_like_num("੨੦੨੬"));
        assert!(pa_like_num("੧,੦੦੦"));
        assert!(pa_like_num("ਪੰਝੱਤਰ"));
        assert!(pa_like_num("ਪਹਿਲਾ"));
        assert!(pa_like_num("੧੦ਵਾਂ"));
        assert!(!pa_like_num("ਅੰਮ੍ਰਿਤਸਰ"));

        let spec = pa_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();
        let doc = tok
            .tokenize("ਡਾ. ਸਿੰਘ ਪੰਜਾਬ 'ਚ ੧੦ ਕਿ.ਮੀ. ਤੁਰੇ। ਉਹ ਘਰ 'ਚੋਂ ਆਏ.")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "ਡਾ.",
                "ਸਿੰਘ",
                "ਪੰਜਾਬ",
                "'ਚ",
                "੧੦",
                "ਕਿ.ਮੀ.",
                "ਤੁਰੇ",
                "।",
                "ਉਹ",
                "ਘਰ",
                "'ਚੋਂ",
                "ਆਏ",
                "."
            ]
        );
        assert_eq!(doc.get(3).unwrap().norm_().unwrap().as_ref(), "ਵਿੱਚ");
        assert_eq!(doc.get(10).unwrap().norm_().unwrap().as_ref(), "ਵਿੱਚੋਂ");
    }
}
