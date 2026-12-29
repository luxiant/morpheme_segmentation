//! Kannada (`kn`) private lexical tables: `KN_STOP_WORDS` (`82`), clean-room `kn_like_num`
//! (supporting Kannada digits `೦`–`೯` and cardinal/ordinal numerals), 3 Kannada reverse-sandhis
//! (*Lopa*, *Agama*, *Adesha*), postpositional inflection rules, and the phonological ending
//! [`PhonologicalSuffixGuesser`].

use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;

use crate::engines::affix_fst::{
    MorphemeRole, PhonologicalSuffixGuesser, SandhiAffixRule, SandhiBoundaryKind,
    SandhiRewriteRule, StaticExceptionPiece, StaticWordException, SuffixEndingGuesserRule,
};

// DD:DQ-100 — Provide Kannada 3 reverse-sandhi rules, case/plural/verb suffixes, and phonological OOV stem guesser.
// DD:DQ-101 — Keep internal *_lex.rs symbols pub(crate)/private and implement clean-room Kannada kn_like_num.

pub(crate) const CAT_KN_NOUN: u32 = 1 << 0;
pub(crate) const CAT_KN_VERB: u32 = 1 << 1;
pub(crate) const CAT_KN_INDECL: u32 = 1 << 2;
pub(crate) const CAT_KN_PRON: u32 = 1 << 3;
pub(crate) const CAT_KN_NUM: u32 = 1 << 4;
pub(crate) const CAT_KN_ADJ: u32 = 1 << 5;
pub(crate) const CAT_KN_BOUND_OBL: u32 = 1 << 6;
pub(crate) const CAT_KN_COMPLETE: u32 = 1 << 7;

/// Canonical `spaCy` (`MIT`) Kannada stop-word list (`82` sorted unique entries).
pub const KN_STOP_WORDS: &[&str] = &[
    "ಅಂತ",
    "ಅಥವಾ",
    "ಅದಕ್ಕೆ",
    "ಅದನ್ನು",
    "ಅದು",
    "ಅದೇ",
    "ಅಲ್ಲ",
    "ಅಲ್ಲದೆ",
    "ಅವರ",
    "ಅವರನ್ನು",
    "ಅವರಿಗೆ",
    "ಅವರು",
    "ಅಷ್ಟೇ",
    "ಆ",
    "ಆಗ",
    "ಆಗಿ",
    "ಆದರೆ",
    "ಇತ್ತು",
    "ಇದಕ್ಕೆ",
    "ಇದನ್ನು",
    "ಇದರ",
    "ಇದರಿಂದ",
    "ಇದು",
    "ಇದೆ",
    "ಇದೇ",
    "ಇನ್ನು",
    "ಇನ್ನೂ",
    "ಇರುವ",
    "ಇಲ್ಲ",
    "ಇಲ್ಲಿ",
    "ಈ",
    "ಈಗ",
    "ಈಗಾಗಲೇ",
    "ಎಂದರು",
    "ಎಂದರೆ",
    "ಎಂದು",
    "ಎಂಬ",
    "ಎಂಬುದು",
    "ಎಲ್ಲ",
    "ಎಲ್ಲಾ",
    "ಎಷ್ಟು",
    "ಏನು",
    "ಕಳೆದ",
    "ಕೂಡ",
    "ಕೆಲವು",
    "ಕೇವಲ",
    "ಜೊತೆಗೆ",
    "ತನ್ನ",
    "ತಮ್ಮ",
    "ತುಂಬಾ",
    "ನಡೆದ",
    "ನಡೆದಿದೆ",
    "ನನಗೆ",
    "ನನ್ನ",
    "ನನ್ನನ್ನು",
    "ನಮ್ಮ",
    "ನಾನು",
    "ನಾವು",
    "ನಿಮ್ಮ",
    "ನೀಡಿದರು",
    "ನೀಡಿದೆ",
    "ನೀಡಿದ್ದಾರೆ",
    "ನೀವು",
    "ಬಗ್ಗೆ",
    "ಬಳಿಕ",
    "ಬೇರೆ",
    "ಮತ್ತು",
    "ಮತ್ತೆ",
    "ಮಾಡಿ",
    "ಮಾತ್ರ",
    "ಮೂಲಕ",
    "ಮೇಲೆ",
    "ಯಾವ",
    "ಯಾವುದೇ",
    "ಹಲವು",
    "ಹಾಗಾಗಿ",
    "ಹಾಗೂ",
    "ಹೀಗಾಗಿ",
    "ಹೀಗೆ",
    "ಹೆಚ್ಚು",
    "ಹೇಳಿ",
    "ಹೇಳಿದ್ದಾರೆ",
];

// Clean-room sorted Kannada cardinal and ordinal numeral stems (strict UTF-8 codepoint order).
const KN_NUM_WORDS: &[&str] = &[
    "ಅರವತ್ತು",
    "ಆರು",
    "ಆರುನೂರು",
    "ಇನ್ನೂರು",
    "ಇಪ್ಪತ್ತು",
    "ಎಂಟು",
    "ಎಂಟುನೂರು",
    "ಎಂಬತ್ತು",
    "ಎಪ್ಪತ್ತು",
    "ಎರಡು",
    "ಏಳು",
    "ಏಳುನೂರು",
    "ಐದು",
    "ಐನೂರು",
    "ಐವತ್ತು",
    "ಒಂದು",
    "ಒಂಬತ್ತು",
    "ಒಂಬೈನೂರು",
    "ಕೋಟಿ",
    "ತೊಂಬತ್ತು",
    "ನಲವತ್ತು",
    "ನಾನೂರು",
    "ನಾಲ್ಕು",
    "ನೂರು",
    "ಬಿಲಿಯನ್",
    "ಮಿಲಿಯನ್",
    "ಮುನ್ನೂರು",
    "ಮೂರು",
    "ಮೂವತ್ತು",
    "ಮೊದಲ",
    "ಮೊದಲನೇ",
    "ಲಕ್ಷ",
    "ಶತಕೋಟಿ",
    "ಶೂನ್ಯ",
    "ಸಾವಿರ",
    "ಸೊನ್ನೆ",
    "ಹತ್ತು",
    "ಹತ್ತೊಂಬತ್ತು",
    "ಹದಿನಾರು",
    "ಹದಿನಾಲ್ಕು",
    "ಹದಿನೆಂಟು",
    "ಹದಿನೇಳು",
    "ಹದಿನೈದು",
    "ಹದಿಮೂರು",
    "ಹನ್ನೆರಡು",
    "ಹನ್ನೊಂದು",
];

const KN_COMPOUND_TENS_PREFIXES: &[&str] = &[
    "ಇಪ್ಪತ್ತ",
    "ಮೂವತ್ತ",
    "ನಲವತ್ತ",
    "ಐವತ್ತ",
    "ಅರವತ್ತ",
    "ಎಪ್ಪತ್ತ",
    "ಎಂಬತ್ತ",
    "ತೊಂಬತ್ತ",
];

const fn is_kn_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0CE6}'..='\u{0CEF}')
}

fn is_kn_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_kn_digit)
}

fn normalize_kn_two_part_vowels(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match (ch, chars.peek().copied()) {
            ('\u{0CC6}', Some('\u{0CD5}')) => {
                let _ = chars.next();
                out.push('\u{0CC7}');
            }
            ('\u{0CC6}', Some('\u{0CD6}')) => {
                let _ = chars.next();
                out.push('\u{0CC8}');
            }
            ('\u{0CC6}', Some('\u{0CC2}')) => {
                let _ = chars.next();
                out.push('\u{0CCA}');
            }
            ('\u{0CCA}', Some('\u{0CD5}')) => {
                let _ = chars.next();
                out.push('\u{0CCB}');
            }
            _ => out.push(ch),
        }
    }
    out
}

/// Evaluates whether `text` resembles a Kannada numeral (`LIKE_NUM`), supporting ASCII digits,
/// Kannada digits (`೦`–`೯`), fractions, Kannada cardinal numerals, compound tens, and `-ನೇ`
/// ordinal forms.
#[must_use]
pub fn kn_like_num(text: &str) -> bool {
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
        let n_clean: String = num.chars().filter(|&c| c != ',' && c != '.').collect();
        let d_clean: String = denom.chars().filter(|&c| c != ',' && c != '.').collect();
        if is_kn_digit_seq(&n_clean) && is_kn_digit_seq(&d_clean) {
            return true;
        }
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_kn_digit_seq(&compact) {
        return true;
    }

    let nfc = normalize_kn_two_part_vowels(&compact);
    if KN_NUM_WORDS.binary_search(&nfc.as_str()).is_ok() {
        return true;
    }
    if let Some(ord_base) = nfc.strip_suffix("ನೇ").or_else(|| nfc.strip_suffix("ನೆಯ")) {
        let clean_ord = ord_base.trim_end_matches('-');
        if is_kn_digit_seq(clean_ord) || KN_NUM_WORDS.binary_search(&clean_ord).is_ok() {
            return true;
        }
    }
    KN_COMPOUND_TENS_PREFIXES
        .iter()
        .any(|pref| nfc.starts_with(pref) && nfc.chars().count() > pref.chars().count() + 1)
}

pub(crate) fn parse_kn_pos_code(code: &str) -> Option<Pos> {
    match code {
        "N" => Some(Pos::Noun),
        "P" => Some(Pos::Propn),
        "V" => Some(Pos::Verb),
        "A" => Some(Pos::Adj),
        "D" => Some(Pos::Adv),
        "R" => Some(Pos::Pron),
        "U" => Some(Pos::Num),
        "I" => Some(Pos::Part),
        "C" => Some(Pos::Cconj),
        "T" => Some(Pos::Adp),
        "J" => Some(Pos::Intj),
        _ => None,
    }
}

macro_rules! kn_abbrev_exc {
    ($s:literal) => {
        StaticWordException::unit(
            $s,
            &[StaticExceptionPiece::new($s, MorphemeRole::Stem).with_lemma($s)],
            false,
            "KN_ABBREV",
        )
    };
}

const KN_EXCEPTIONS: &[StaticWordException] = &[
    kn_abbrev_exc!("ಯು.ಕೆ."),
    kn_abbrev_exc!("ಯು.ಎಸ್."),
    kn_abbrev_exc!("ಡಾ."),
    kn_abbrev_exc!("ಶ್ರೀ."),
    kn_abbrev_exc!("ರೂ."),
    kn_abbrev_exc!("ಕಿ.ಮೀ."),
    kn_abbrev_exc!("ಸೆಂ.ಮೀ."),
    kn_abbrev_exc!("ಪಿ.ಎಚ್.ಡಿ."),
];

pub(crate) fn build_kn_exceptions() -> Vec<StaticWordException> {
    KN_EXCEPTIONS.to_vec()
}

pub(crate) fn build_kn_affix_rules(split_clitics: bool) -> Vec<SandhiAffixRule> {
    let clitic_role = if split_clitics {
        MorphemeRole::Enclitic
    } else {
        MorphemeRole::Suffix
    };
    let nominal = CAT_KN_NOUN | CAT_KN_PRON | CAT_KN_NUM | CAT_KN_ADJ | CAT_KN_BOUND_OBL;
    let any_host = nominal | CAT_KN_VERB | CAT_KN_INDECL | CAT_KN_COMPLETE;
    let mut rules = Vec::with_capacity(130);

    // 1. Kannada discourse enclitics (`-ಊ`/`-ಯೂ`/`-ವೂ`, `-ಆ`/`-ಯಾ`/`-ವಾ`, `-ಏ`/`-ಯೇ`/`-ವೇ`, `-ಓ`/`-ಯೋ`/`-ವೋ`: Slot 50).
    let clitics: &[(&str, usize, &str, &str, SandhiBoundaryKind, i64)] = &[
        ("ಯೂ", 0, "", "ಊ", SandhiBoundaryKind::Splittable, 920),
        ("ವೂ", 0, "", "ಊ", SandhiBoundaryKind::Splittable, 920),
        ("ಯೇ", 0, "", "ಏ", SandhiBoundaryKind::Splittable, 920),
        ("ವೇ", 0, "", "ಏ", SandhiBoundaryKind::Splittable, 920),
        ("ಯಾ", 0, "", "ಆ", SandhiBoundaryKind::Splittable, 930),
        ("ವಾ", 0, "", "ಆ", SandhiBoundaryKind::Splittable, 930),
        ("ಯೋ", 0, "", "ಓ", SandhiBoundaryKind::Splittable, 930),
        ("ವೋ", 0, "", "ಓ", SandhiBoundaryKind::Splittable, 930),
        // Lopa vowel-elision clitics (`ಅವನು + ಏ -> ಅವನೇ`, `ಮನೆಯಲ್ಲೇ -> ಮನೆಯಲ್ಲಿ + ಏ`)
        ("ೂ", 0, "ು", "ಊ", SandhiBoundaryKind::FusedAtomic, 960),
        ("ೇ", 0, "ು", "ಏ", SandhiBoundaryKind::FusedAtomic, 960),
        ("ೇ", 0, "ಿ", "ಏ", SandhiBoundaryKind::FusedAtomic, 960),
        ("ೇ", 0, "", "ಏ", SandhiBoundaryKind::FusedAtomic, 980),
        ("ೋ", 0, "ು", "ಓ", SandhiBoundaryKind::FusedAtomic, 970),
    ];
    for &(sfx, drop_c, rest, canon, bkind, cost) in clitics {
        rules.push(
            SandhiAffixRule::new(50, sfx, clitic_role, any_host, "KN_CLITIC")
                .with_allow_same_slot(true)
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(bkind)
                .with_canonical_lemma(canon)
                .with_feat("Clitic", canon)
                .with_cost(cost),
        );
    }

    // 2. Kannada nominal cases (`-ಅನ್ನು`, `-ಇಂದ`, `-ಗೆ`/`-ಕ್ಕೆ`, `-ಅಲ್ಲಿ`, `-ಅ`: Slot 30, including Agama glides `-ಯ-`/`-ವ-`,
    //    `-ದ-`/`-ಇನ-`/`-ನ-`/`-ರ-` obliques, and ZWNJ-separated loanword plural cases `\u{200C}ಗಳನ್ನು`).
    let case_table: &[(&str, usize, &str, &str, SandhiBoundaryKind, i64)] = &[
        // Plural + case stacks (with and without ZWNJ)
        (
            "\u{200C}ಗಳನ್ನು",
            0,
            "",
            "Acc",
            SandhiBoundaryKind::FusedAtomic,
            830,
        ),
        (
            "\u{200C}ಗಳಿಗೆ",
            0,
            "",
            "Dat",
            SandhiBoundaryKind::FusedAtomic,
            830,
        ),
        (
            "\u{200C}ಗಳಿಂದ",
            0,
            "",
            "Ins",
            SandhiBoundaryKind::FusedAtomic,
            830,
        ),
        (
            "\u{200C}ಗಳಲ್ಲಿ",
            0,
            "",
            "Loc",
            SandhiBoundaryKind::FusedAtomic,
            830,
        ),
        (
            "\u{200C}ಗಳ",
            0,
            "",
            "Gen",
            SandhiBoundaryKind::FusedAtomic,
            840,
        ),
        ("ಗಳನ್ನು", 0, "", "Acc", SandhiBoundaryKind::Splittable, 830),
        ("ಗಳಿಗೆ", 0, "", "Dat", SandhiBoundaryKind::Splittable, 830),
        ("ಗಳಿಂದ", 0, "", "Ins", SandhiBoundaryKind::Splittable, 830),
        ("ಗಳಲ್ಲಿ", 0, "", "Loc", SandhiBoundaryKind::Splittable, 830),
        ("ಗಳ", 0, "", "Gen", SandhiBoundaryKind::Splittable, 850),
        // Accusative
        ("ಯನ್ನು", 0, "", "Acc", SandhiBoundaryKind::Splittable, 860),
        ("ವನ್ನು", 0, "", "Acc", SandhiBoundaryKind::Splittable, 860),
        ("ನನ್ನು", 0, "", "Acc", SandhiBoundaryKind::Splittable, 860),
        ("ರನ್ನು", 0, "", "Acc", SandhiBoundaryKind::Splittable, 860),
        ("ನ್ನು", 0, "ು", "Acc", SandhiBoundaryKind::Splittable, 865),
        ("ನ್ನು", 0, "", "Acc", SandhiBoundaryKind::Splittable, 875),
        // Instrumental / Ablative
        ("ಯಿಂದ", 0, "", "Ins", SandhiBoundaryKind::Splittable, 860),
        ("ದಿಂದ", 0, "", "Ins", SandhiBoundaryKind::Splittable, 860),
        ("ನಿಂದ", 0, "", "Ins", SandhiBoundaryKind::Splittable, 860),
        ("ರಿಂದ", 0, "", "Ins", SandhiBoundaryKind::Splittable, 860),
        ("ಿನಿಂದ", 0, "ು", "Ins", SandhiBoundaryKind::FusedAtomic, 870),
        ("ಿಂದ", 0, "ು", "Ins", SandhiBoundaryKind::FusedAtomic, 880),
        // Dative
        ("ಕ್ಕೆ", 0, "", "Dat", SandhiBoundaryKind::Splittable, 860),
        ("ಗೆ", 0, "", "Dat", SandhiBoundaryKind::Splittable, 860),
        ("ಯಿಗೆ", 0, "", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("ವಿಗೆ", 0, "", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("ನಿಗೆ", 0, "", "Dat", SandhiBoundaryKind::Splittable, 860),
        ("ರಿಗೆ", 0, "", "Dat", SandhiBoundaryKind::Splittable, 860),
        ("ಿಗೆ", 0, "ು", "Dat", SandhiBoundaryKind::FusedAtomic, 870),
        // Locative
        ("ಯಲ್ಲಿ", 0, "", "Loc", SandhiBoundaryKind::Splittable, 860),
        ("ದಲ್ಲಿ", 0, "", "Loc", SandhiBoundaryKind::Splittable, 860),
        ("ನಲ್ಲಿ", 0, "", "Loc", SandhiBoundaryKind::Splittable, 860),
        ("ರಲ್ಲಿ", 0, "", "Loc", SandhiBoundaryKind::Splittable, 860),
        ("ಿನಲ್ಲಿ", 0, "ು", "Loc", SandhiBoundaryKind::FusedAtomic, 870),
        ("ಲ್ಲಿ", 0, "", "Loc", SandhiBoundaryKind::Splittable, 880),
        // Genitive
        ("ಯ", 0, "", "Gen", SandhiBoundaryKind::Splittable, 890),
        ("ದ", 0, "", "Gen", SandhiBoundaryKind::Splittable, 890),
        ("ಿನ", 0, "ು", "Gen", SandhiBoundaryKind::FusedAtomic, 880),
        ("ನ", 0, "", "Gen", SandhiBoundaryKind::Splittable, 900),
        ("ರ", 0, "", "Gen", SandhiBoundaryKind::Splittable, 900),
        // Nominative emphatic `-ಯು` / `-ವು`
        ("ಯು", 0, "", "Nom", SandhiBoundaryKind::Splittable, 880),
        ("ವು", 0, "", "Nom", SandhiBoundaryKind::Splittable, 880),
    ];
    for &(sfx, drop_c, rest, case_v, bkind, cost) in case_table {
        let min_chars = if sfx == "ನ್ನು" { 3 } else { 2 };
        rules.push(
            SandhiAffixRule::new(30, sfx, MorphemeRole::Suffix, nominal, "KN_CASE")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(min_chars)
                .with_boundary_kind(bkind)
                .with_feat("Case", case_v)
                .with_cost(cost),
        );
    }

    // 3. Kannada nominal plurals (`-ಗಳು`, `-ಅರು`, `-ಅಂದಿರು`, `-ರು`: Slot 20).
    let plurals: &[(&str, usize, &str, SandhiBoundaryKind, i64)] = &[
        ("\u{200C}ಗಳು", 0, "", SandhiBoundaryKind::FusedAtomic, 840),
        ("ಗಳು", 0, "", SandhiBoundaryKind::Splittable, 840),
        ("ಅಂದಿರು", 0, "", SandhiBoundaryKind::Splittable, 850),
        ("ಂದಿರು", 0, "", SandhiBoundaryKind::Splittable, 860),
        ("ಯರು", 0, "", SandhiBoundaryKind::Splittable, 860),
        ("ವರು", 0, "", SandhiBoundaryKind::Splittable, 860),
        ("ರು", 0, "", SandhiBoundaryKind::Splittable, 870),
    ];
    for &(sfx, drop_c, rest, bkind, cost) in plurals {
        rules.push(
            SandhiAffixRule::new(20, sfx, MorphemeRole::Suffix, nominal, "KN_PLURAL")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(bkind)
                .with_feat("Number", "Plur")
                .with_cost(cost),
        );
    }

    // 4. Kannada verbal inflections (Slot 25: citation stems end in `-ಉ` like `ಮಾಡು`, `ಖರೀದಿಸು` or `-ಎ`/`-ಇ` like `ಬರೆ`, `ಕುಡಿ`).
    let verbs: &[(&str, usize, &str, &str, &str, i64)] = &[
        ("ುತ್ತೇನೆ", 0, "ು", "Tense", "Pres", 850),
        ("ುತ್ತೀಯೆ", 0, "ು", "Tense", "Pres", 850),
        ("ುತ್ತಾನೆ", 0, "ು", "Tense", "Pres", 850),
        ("ುತ್ತಾಳೆ", 0, "ು", "Tense", "Pres", 850),
        ("ುತ್ತಾರೆ", 0, "ು", "Tense", "Pres", 850),
        ("ುತ್ತದೆ", 0, "ು", "Tense", "Pres", 850),
        ("ುತ್ತವೆ", 0, "ು", "Tense", "Pres", 850),
        ("ುತ್ತಿದೆ", 0, "ು", "Tense", "Pres", 850),
        ("ುತ್ತಿದ್ದಾರೆ", 0, "ು", "Tense", "Pres", 850),
        ("ಯುತ್ತೇನೆ", 0, "", "Tense", "Pres", 845),
        ("ಯುತ್ತದೆ", 0, "", "Tense", "Pres", 845),
        ("ಯುತ್ತಿದೆ", 0, "", "Tense", "Pres", 845),
        ("ಯುತ್ತಾರೆ", 0, "", "Tense", "Pres", 845),
        ("ಿದೆನು", 0, "ು", "Tense", "Past", 860),
        ("ಿದನು", 0, "ು", "Tense", "Past", 860),
        ("ಿದಳು", 0, "ು", "Tense", "Past", 860),
        ("ಿದರು", 0, "ು", "Tense", "Past", 850),
        ("ಿತು", 0, "ು", "Tense", "Past", 860),
        ("ಿದವು", 0, "ು", "Tense", "Past", 860),
        ("ುವುದನ್ನು", 0, "ು", "VerbForm", "Ger", 840),
        ("ುವುದಕ್ಕೆ", 0, "ು", "VerbForm", "Ger", 840),
        ("ುವುದು", 0, "ು", "VerbForm", "Ger", 850),
        ("ಯುವುದು", 0, "", "VerbForm", "Ger", 850),
        ("ಲು", 0, "ು", "VerbForm", "Inf", 870),
        ("ಯಲು", 0, "", "VerbForm", "Inf", 860),
        ("ವುದಿಲ್ಲ", 0, "", "Polarity", "Neg", 850),
        ("ುವುದಿಲ್ಲ", 0, "ು", "Polarity", "Neg", 850),
        ("ಲಿಲ್ಲ", 0, "ು", "Polarity", "Neg", 850),
    ];
    for &(sfx, drop_c, rest, fk, fv, cost) in verbs {
        let bkind = if sfx
            .chars()
            .next()
            .is_some_and(crate::engines::affix_fst::is_abugida_combining_mark)
        {
            SandhiBoundaryKind::FusedAtomic
        } else {
            SandhiBoundaryKind::Splittable
        };
        rules.push(
            SandhiAffixRule::new(25, sfx, MorphemeRole::Suffix, CAT_KN_VERB, "KN_VERB_INFL")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(bkind)
                .with_feat(fk, fv)
                .with_cost(cost),
        );
    }

    rules
}

pub(crate) fn build_kn_sandhi_rules(_split_clitics: bool) -> Vec<SandhiRewriteRule> {
    let nominal = CAT_KN_NOUN | CAT_KN_ADJ | CAT_KN_PRON;
    let any_lex = nominal | CAT_KN_VERB | CAT_KN_INDECL;
    let mut rules = Vec::with_capacity(28);

    // 1. Adesha Sandhi (`ಆದೇಶ ಸಂಧಿ`): initial `ಕ/ತ/ಪ -> ಗ/ದ/ಬ` voicing across compound junctions
    //    (`ಮಳೆಗಾಲ -> ಮಳೆ + ಕಾಲ`, `ಹೊಸಗನ್ನಡ -> ಹೊಸ + ಕನ್ನಡ`, `ಬೆಟ್ಟದಾವರೆ -> ಬೆಟ್ಟ + ತಾವರೆ`).
    for &(voiced_pat, unvoiced_rest) in &[("ಗ", "ಕ"), ("ದ", "ತ"), ("ಬ", "ಪ")] {
        rules.push(
            SandhiRewriteRule::new(
                voiced_pat,
                0,
                "",
                unvoiced_rest,
                SandhiBoundaryKind::Splittable,
                "KN_ADESHA_VOICING",
            )
            .with_split_in_clitic_mode(false)
            .with_category_masks(nominal, nominal)
            .with_min_chars(2, 2)
            .with_cost(2_750),
        );
    }

    // 2. Agama Sandhi (`ಆಗಮ ಸಂಧಿ`): `-ಯ್-` / `-ವ್-` glide insertion before initial vowels.
    for &(pat, r_vowel) in &[
        ("ಯಾ", "ಆ"),
        ("ಯಿ", "ಇ"),
        ("ಯೀ", "ಈ"),
        ("ಯು", "ಉ"),
        ("ಯೂ", "ಊ"),
        ("ಯೆ", "ಎ"),
        ("ಯೇ", "ಏ"),
        ("ಯೊ", "ಒ"),
        ("ಯೋ", "ಓ"),
        ("ವಾ", "ಆ"),
        ("ವಿ", "ಇ"),
        ("ವೀ", "ಈ"),
        ("ವು", "ಉ"),
        ("ವೂ", "ಊ"),
        ("ವೆ", "ಎ"),
        ("ವೇ", "ಏ"),
    ] {
        rules.push(
            SandhiRewriteRule::new(
                pat,
                0,
                "",
                r_vowel,
                SandhiBoundaryKind::Splittable,
                "KN_AGAMA_GLIDE",
            )
            .with_split_in_clitic_mode(false)
            .with_category_masks(any_lex, any_lex)
            .with_min_chars(2, 2)
            .with_cost(2_900),
        );
    }

    // 3. Lopa Sandhi (`ಲೋಪ ಸಂಧಿ`): stem-final `-ಉ` / `-ಅ` elision before vowel-initial word (`ಮಾತಿಲ್ಲ -> ಮಾತು + ಇಲ್ಲ`).
    for &(matra, r_vowel) in &[("ಿ", "ಇ"), ("ಾ", "ಆ"), ("ೆ", "ಎ")] {
        rules.push(
            SandhiRewriteRule::new(
                matra,
                1,
                "ು",
                r_vowel,
                SandhiBoundaryKind::FusedAtomic,
                "KN_LOPA_ELISION",
            )
            .with_split_in_clitic_mode(false)
            .with_category_masks(any_lex, any_lex)
            .with_min_chars(2, 2)
            .with_cost(3_200),
        );
    }

    rules
}

pub(crate) fn build_kn_oov_guesser() -> Arc<PhonologicalSuffixGuesser> {
    // 4 phonological Kannada stem-ending classes (DQ-100):
    // 1. Front-vowel stems (`-ಇ`, `-ಈ`, `-ಎ`, `-ಏ`, `-ಐ`): e.g. `ಹೊಣೆಗಾರಿಕೆ`, `ಶಾಲೆ`, `ಮನೆ`
    // 2. Back-vowel stems (`-ಉ`, `-ಊ`): e.g. `ಕಾರು`, `ಮಾತು`, `ಖರೀದಿಸು`, `ಪರಿಗಣಿಸು`, `ಜನಿಸು`
    // 3. Inherent `-ಅ` base-consonant stems (`0x0C95..=0x0CB9`): e.g. `ತಯಾರಕ`, `ನಗರ`, `ಪುಸ್ತಕ`
    // 4. Virama / anusvara consonant-final loanword stems (`-್`, `-ಂ`): e.g. `ರೋಬೋಟ್`, `ಡಾಲರ್`, `ಕಿಂಗ್‌ಡಂ`
    let rules = vec![
        SuffixEndingGuesserRule::exact_suffix("ು", 2, CAT_KN_NOUN | CAT_KN_VERB, "KN_GUESS_U")
            .with_cost_penalty(24_000),
        SuffixEndingGuesserRule::exact_suffix("ೆ", 2, CAT_KN_NOUN | CAT_KN_VERB, "KN_GUESS_E")
            .with_upos(Pos::Noun)
            .with_cost_penalty(24_000),
        SuffixEndingGuesserRule::exact_suffix("ಿ", 2, CAT_KN_NOUN | CAT_KN_VERB, "KN_GUESS_I")
            .with_upos(Pos::Noun)
            .with_cost_penalty(24_000),
        SuffixEndingGuesserRule::exact_suffix("ೀ", 2, CAT_KN_NOUN, "KN_GUESS_II")
            .with_upos(Pos::Noun)
            .with_cost_penalty(24_000),
        SuffixEndingGuesserRule::exact_suffix("ೂ", 2, CAT_KN_NOUN, "KN_GUESS_UU")
            .with_upos(Pos::Noun)
            .with_cost_penalty(24_000),
        SuffixEndingGuesserRule::exact_suffix("್", 2, CAT_KN_NOUN, "KN_GUESS_VIRAMA_LOAN")
            .with_upos(Pos::Noun)
            .with_cost_penalty(24_000),
        SuffixEndingGuesserRule::exact_suffix("ಂ", 2, CAT_KN_NOUN, "KN_GUESS_ANUSVARA_LOAN")
            .with_upos(Pos::Noun)
            .with_cost_penalty(24_000),
        SuffixEndingGuesserRule::inherent_consonant_range(
            0x0C95,
            0x0CB9,
            2,
            CAT_KN_NOUN | CAT_KN_ADJ,
            "KN_GUESS_INHERENT_A",
        )
        .with_upos(Pos::Noun)
        .with_cost_penalty(24_000),
    ];
    Arc::new(PhonologicalSuffixGuesser::new(rules))
}
