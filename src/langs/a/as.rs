//! Assamese (`as`, Eastern Nagari / Bengali-Assamese script) Archetype A rule-pack language specification.
//!
//! Compiles clean-room Assamese punctuation while preserving Assamese-distinct consonants `ৰ`
//! (`U+09F0`) and `ৱ` (`U+09F1`), single and double dandas (`।`/`॥`), Assamese honorific and unit
//! abbreviations (`ড°`, `ড॰`, `ডা.`, `শ্ৰী.`, `কি.মি.`), closed-class stop words
//! ([`AS_STOP_WORDS`]), and Assamese numeral detection ([`as_like_num`], `০`–`৯` and Assamese
//! number words) into a [`RulePackLanguageSpec`].

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::langs::a::{build_indic_infixes, build_indic_prefixes, build_indic_suffixes};

// DD:F-3 — Preserve Assamese distinct letters ৰ (U+09F0) and ৱ (U+09F1) and all combining marks without folding into Bengali.
// DD:DQ-88 — Keep Archetype A Assamese rule-pack self-contained without bundled .zlib lexicons.
// DD:DQ-93 — Build clean-room Assamese RulePackSpec with dandas, ড°/ড॰/ডা. abbreviations, AS_STOP_WORDS, and as_like_num.

const ASSAMESE_WORD_CHARS: &str = "\u{0981}-\u{09E3}\u{09F0}\u{09F1}\u{09FC}";
const ASSAMESE_DIGITS: &str = "\u{09E6}-\u{09EF}";
const ASSAMESE_EXTRA_CURRENCY: &str = "|৳|\u{09F2}";

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new(
        "কি.গ্ৰা.",
        &[StaticExceptionToken::with_norm("কি.গ্ৰা.", "কিলোগ্ৰাম")],
    ),
    StaticExceptionRule::new(
        "কি.মি.",
        &[StaticExceptionToken::with_norm("কি.মি.", "কিলোমিটাৰ")],
    ),
    StaticExceptionRule::new(
        "খ্ৰী.",
        &[StaticExceptionToken::with_norm("খ্ৰী.", "খ্ৰীষ্টাব্দ")],
    ),
    StaticExceptionRule::new(
        "চে.মি.",
        &[StaticExceptionToken::with_norm("চে.মি.", "চেণ্টিমিটাৰ")],
    ),
    StaticExceptionRule::new("ড.", &[StaticExceptionToken::with_norm("ড.", "ডক্টৰ")]),
    StaticExceptionRule::new("ড°", &[StaticExceptionToken::with_norm("ড°", "ডক্টৰ")]),
    StaticExceptionRule::new("ড॰", &[StaticExceptionToken::with_norm("ড॰", "ডক্টৰ")]),
    StaticExceptionRule::new("ডঃ", &[StaticExceptionToken::with_norm("ডঃ", "ডক্টৰ")]),
    StaticExceptionRule::new("ডঃ.", &[StaticExceptionToken::with_norm("ডঃ.", "ডক্টৰ")]),
    StaticExceptionRule::new("ডা.", &[StaticExceptionToken::with_norm("ডা.", "ডাক্তৰ")]),
    StaticExceptionRule::new("ডাঃ", &[StaticExceptionToken::with_norm("ডাঃ", "ডাক্তৰ")]),
    StaticExceptionRule::new("তাং.", &[StaticExceptionToken::with_norm("তাং.", "তাৰিখ")]),
    StaticExceptionRule::new("পৃ.", &[StaticExceptionToken::with_norm("পৃ.", "পৃষ্ঠা")]),
    StaticExceptionRule::new("প্ৰ.", &[StaticExceptionToken::with_norm("প্ৰ.", "প্ৰফেচৰ")]),
    StaticExceptionRule::new(
        "মি.লি.",
        &[StaticExceptionToken::with_norm("মি.লি.", "মিলিলিটাৰ")],
    ),
    StaticExceptionRule::new("মো.", &[StaticExceptionToken::with_norm("মো.", "মহম্মদ")]),
    StaticExceptionRule::new("মোঃ", &[StaticExceptionToken::with_norm("মোঃ", "মহম্মদ")]),
    StaticExceptionRule::new("শ্ৰী.", &[StaticExceptionToken::with_norm("শ্ৰী.", "শ্ৰীমান")]),
    StaticExceptionRule::new("স্ব.", &[StaticExceptionToken::with_norm("স্ব.", "স্বৰ্গীয়")]),
];

/// Sorted Assamese closed-class stop-word table (`106` entries, preserving `ৰ` and `ৱ`).
pub const AS_STOP_WORDS: &[&str] = &[
    "অলপ",
    "আকো",
    "আছিল",
    "আছে",
    "আটাই",
    "আন",
    "আপুনি",
    "আপোন",
    "আপোনাক",
    "আপোনালোক",
    "আপোনালোকে",
    "আপোনাৰ",
    "আমাক",
    "আমাৰ",
    "আমি",
    "আৰু",
    "ই",
    "ইয়াত",
    "ইয়াৰ",
    "এই",
    "এইটো",
    "এওঁ",
    "এওঁলোক",
    "এওঁৰা",
    "একো",
    "এখেত",
    "এনাই",
    "এনে",
    "ও",
    "ওঁ",
    "কম",
    "কাই",
    "কি",
    "কিছুমান",
    "কিন্তু",
    "কিবা",
    "কেও",
    "কেতেক",
    "কোন",
    "কোনোবা",
    "কৰা",
    "কৰি",
    "কৰে",
    "তই",
    "তজু",
    "তথা",
    "তথাপি",
    "তহঁত",
    "তহঁতে",
    "তাই",
    "তাইক",
    "তাইৰ",
    "তাক",
    "তাহঁত",
    "তাহুন",
    "তাৰ",
    "তিল",
    "তুমি",
    "তেওঁ",
    "তেওঁলোক",
    "তেওঁলোকে",
    "তেওঁৰ",
    "তেখেত",
    "তেৰা",
    "তোক",
    "তোমাক",
    "তোমালোক",
    "তোমালোকে",
    "তোমাৰ",
    "তোমোলাক",
    "তোৰ",
    "থাকি",
    "নহয়",
    "নাই",
    "নিজ",
    "নিজা",
    "নিজে",
    "নিজৰ",
    "নে",
    "নেকি",
    "বা",
    "বাজে",
    "বাহিৰত",
    "বাহিৰে",
    "বিনা",
    "বুলি",
    "ভিতৰত",
    "মই",
    "মহক",
    "মাজেদি",
    "মাজেৰে",
    "মোক",
    "মোত",
    "মোৰ",
    "যেতিয়া",
    "যেন",
    "য’ত",
    "লগত",
    "সকলো",
    "সি",
    "সিহঁত",
    "সিহঁতে",
    "সিহঁতৰ",
    "সেঁহাত",
    "সেইটো",
    "সৈতে",
    "হয়",
    "হৈ",
];

/// Sorted Assamese cardinal and ordinal number words.
const AS_NUM_WORDS: &[&str] = &[
    "অযুত",
    "আক",
    "আঠ",
    "আঠচল্লিছ",
    "আঠত্ৰিছ",
    "আঠষষ্ঠি",
    "আঠসত্তৰ",
    "আঠাইছ",
    "আঠান্নব্বৈ",
    "আঠাশী",
    "আঠাৱন",
    "আঢ়ৈ",
    "আশী",
    "ঊনআশী",
    "ঊনচল্লিছ",
    "ঊননব্বৈ",
    "ঊনপঞ্চাছ",
    "ঊনষাঠি",
    "ঊনসত্তৰ",
    "ঊনৈছ",
    "ঊন্ত্ৰিছ",
    "এক",
    "একচল্লিছ",
    "একত্ৰিছ",
    "একান্নব্বৈ",
    "একাশী",
    "একাৱন",
    "একৈছ",
    "এঘাৰ",
    "এঘাৰঃ",
    "এশ",
    "এষষ্ঠি",
    "এসত্তৰ",
    "এহাজাৰ",
    "এহেজাৰ",
    "ওঠৰ",
    "কোটি",
    "চতুৰ্থ",
    "চল্লিছ",
    "চাৰি",
    "চৈধ্য",
    "চৌত্ৰিছ",
    "চৌথা",
    "চৌবিছ",
    "চৌষষ্ঠি",
    "চৌসত্তৰ",
    "চৌৰান্নব্বৈ",
    "চৌৰাল্লিছ",
    "চৌৰাশী",
    "চৌৱন",
    "চ’থা",
    "ছয়",
    "ছয়চল্লিছ",
    "ছয়ত্ৰিছ",
    "ছয়ষষ্ঠি",
    "ছয়সত্তৰ",
    "ছয়ান্নব্বৈ",
    "ছয়াশী",
    "ছাপন",
    "ছাবিছ",
    "তিনি",
    "তিয়াল্লিছ",
    "তিৰান্নব্বৈ",
    "তিৰাশী",
    "তৃতীয়",
    "তেইছ",
    "তেত্ৰিছ",
    "তেষষ্ঠি",
    "তেসত্তৰ",
    "তেৰ",
    "তেৰঃ",
    "তেৱন",
    "ত্ৰিছ",
    "দশম",
    "দহ",
    "দুই",
    "দ্বিতীয়",
    "ন",
    "নউ",
    "নবম",
    "নব্বৈ",
    "নিয়ান্নব্বৈ",
    "নিযুত",
    "পঁচপন",
    "পঁচানব্বৈ",
    "পঁচাশী",
    "পঁচিছ",
    "পঁয়ত্ৰিছ",
    "পঁষষ্ঠি",
    "পঁসত্তৰ",
    "পঞ্চম",
    "পঞ্চল্লিছ",
    "পঞ্চাছ",
    "পনৰ",
    "পাঁচ",
    "পোন্ধৰ",
    "প্ৰথম",
    "বত্ৰিছ",
    "বাইছ",
    "বাষষ্ঠি",
    "বাসত্তৰ",
    "বাৰ",
    "বাৰঃ",
    "বাৱন",
    "বিছ",
    "বিয়ান্নব্বৈ",
    "বিয়াল্লিছ",
    "বিয়াশী",
    "লাখ",
    "শ",
    "শূন্য",
    "ষষ্ঠ",
    "ষাঠি",
    "ষোল্ল",
    "সত্তৰ",
    "সপ্তম",
    "সাত",
    "সাতচল্লিছ",
    "সাতত্ৰিছ",
    "সাতষষ্ঠি",
    "সাতসত্তৰ",
    "সাতাইছ",
    "সাতান্নব্বৈ",
    "সাতাশী",
    "সাতাৱন",
    "সোতৰ",
    "হাজাৰ",
    "হেজাৰ",
];

const fn is_as_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{09E6}'..='\u{09EF}')
}

fn is_as_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_as_digit)
}

/// Returns `true` if `text` has the lexical form of an Assamese or ASCII numeral, fraction, or ordinal.
#[must_use]
pub fn as_like_num(text: &str) -> bool {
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
        return is_as_digit_seq(num) && is_as_digit_seq(denom);
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_as_digit_seq(&compact) {
        return true;
    }
    let lowered = stripped.to_lowercase();
    if AS_NUM_WORDS.binary_search(&lowered.as_str()).is_ok() {
        return true;
    }
    for suffix in ["তম", "ম"] {
        if let Some(stem) = lowered.strip_suffix(suffix)
            && !stem.is_empty()
            && (is_as_digit_seq(stem) || AS_NUM_WORDS.binary_search(&stem).is_ok())
        {
            return true;
        }
    }
    false
}

/// Builds the declarative [`RulePackSpec`] for Assamese (`as`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("as");
    spec.prefixes = build_indic_prefixes();
    spec.suffixes = build_indic_suffixes(
        ASSAMESE_WORD_CHARS,
        ASSAMESE_DIGITS,
        ASSAMESE_EXTRA_CURRENCY,
    );
    spec.infixes = build_indic_infixes(ASSAMESE_WORD_CHARS, ASSAMESE_DIGITS);
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = AS_STOP_WORDS;
    spec.like_num = Some(as_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Assamese (`as`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn as_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`as_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    as_language_spec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assamese_rule_pack_preserves_distinct_ra_wa_and_doctor_abbreviations() {
        for pair in AS_STOP_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted AS_STOP_WORDS: {:?}", pair);
        }
        for pair in AS_NUM_WORDS.windows(2) {
            assert!(pair[0] < pair[1], "unsorted AS_NUM_WORDS: {:?}", pair);
        }
        for pair in EXCEPTIONS.windows(2) {
            assert!(
                pair[0].surface < pair[1].surface,
                "unsorted EXCEPTIONS: {} vs {}",
                pair[0].surface,
                pair[1].surface
            );
        }

        assert!(as_like_num("২০২৬"));
        assert!(as_like_num("এহেজাৰ"));
        assert!(as_like_num("প্ৰথম"));
        assert!(!as_like_num("গুৱাহাটী"));

        let spec = as_language_spec().unwrap();
        let defaults = spec.defaults();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();
        let doc = tok
            .tokenize("ড° শইকীয়া আৰু ড॰ বৰুৱা গুৱাহাটী-শ্বিলং পথেৰে ২০ কি.মি. গৈছিল।")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "ড°",
                "শইকীয়া",
                "আৰু",
                "ড॰",
                "বৰুৱা",
                "গুৱাহাটী",
                "-",
                "শ্বিলং",
                "পথেৰে",
                "২০",
                "কি.মি.",
                "গৈছিল",
                "।"
            ]
        );
        // Distinct Assamese ৰ (\u{09F0}) and ৱ (\u{09F1}) remain intact.
        assert!(words[2].contains('\u{09F0}'));
        assert!(words[5].contains('\u{09F1}'));
        assert_eq!(doc.get(0).unwrap().norm_().unwrap().as_ref(), "ডক্টৰ");
        assert_eq!(doc.get(3).unwrap().norm_().unwrap().as_ref(), "ডক্টৰ");
    }
}
