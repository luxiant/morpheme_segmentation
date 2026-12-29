//! Tamil (`ta`) private lexical tables: `TA_STOP_WORDS` (`125`), `ta_like_num` (supporting both
//! decomposed and NFC vowel signs plus traditional numerals `௰`/`௱`/`௲`), Nannool reverse-punarchi
//! rules, and nominal/verbal agglutinative suffixes.

use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;

use crate::engines::affix_fst::{
    MorphemeRole, PhonologicalSuffixGuesser, SandhiAffixRule, SandhiBoundaryKind,
    SandhiRewriteRule, StaticExceptionPiece, StaticWordException, SuffixEndingGuesserRule,
};

// DD:DQ-98 — Provide Tamil Nannool reverse-punarchi, clitic, 8-case, and verbal morphotactic tables.
// DD:DQ-101 — Isolate internal *_lex.rs symbols as pub(crate)/private and support traditional Tamil numerals.

pub(crate) const CAT_TA_NOUN: u32 = 1 << 0;
pub(crate) const CAT_TA_VERB: u32 = 1 << 1;
pub(crate) const CAT_TA_INDECL: u32 = 1 << 2;
pub(crate) const CAT_TA_PRON: u32 = 1 << 3;
pub(crate) const CAT_TA_NUM: u32 = 1 << 4;
pub(crate) const CAT_TA_ADJ: u32 = 1 << 5;
pub(crate) const CAT_TA_BOUND_OBL: u32 = 1 << 6;
pub(crate) const CAT_TA_COMPLETE: u32 = 1 << 7;

/// Canonical `spaCy` (`MIT`) Tamil stop-word list (`125` sorted unique entries).
pub const TA_STOP_WORDS: &[&str] = &[
    "அங்கு",
    "அங்கே",
    "அடுத்த",
    "அதனால்",
    "அதன்",
    "அதற்கு",
    "அதிக",
    "அதில்",
    "அது",
    "அதே",
    "அதை",
    "அந்த",
    "அந்தக்",
    "அந்தப்",
    "அன்று",
    "அல்லது",
    "அவன்",
    "அவரது",
    "அவர்",
    "அவர்கள்",
    "அவள்",
    "அவை",
    "ஆகிய",
    "ஆகியோர்",
    "ஆகும்",
    "இங்கு",
    "இங்கே",
    "இடத்தில்",
    "இடம்",
    "இதனால்",
    "இதனை",
    "இதன்",
    "இதற்கு",
    "இதில்",
    "இது",
    "இதை",
    "இந்த",
    "இந்தக்",
    "இந்தத்",
    "இந்தப்",
    "இன்னும்",
    "இப்போது",
    "இரு",
    "இருக்கும்",
    "இருந்த",
    "இருந்தது",
    "இருந்து",
    "இவர்",
    "இவை",
    "உன்",
    "உள்ள",
    "உள்ளது",
    "உள்ளன",
    "எந்த",
    "என",
    "எனக்",
    "எனக்கு",
    "எனப்படும்",
    "எனவும்",
    "எனவே",
    "எனினும்",
    "எனும்",
    "என்",
    "என்ன",
    "என்னும்",
    "என்பது",
    "என்பதை",
    "என்ற",
    "என்று",
    "என்றும்",
    "எல்லாம்",
    "ஏன்",
    "ஒரு",
    "ஒரே",
    "ஓர்",
    "கொண்ட",
    "கொண்டு",
    "கொள்ள",
    "சற்று",
    "சிறு",
    "சில",
    "சேர்ந்த",
    "தனது",
    "தன்",
    "தவிர",
    "தான்",
    "நான்",
    "நாம்",
    "நீ",
    "பற்றி",
    "பற்றிய",
    "பல",
    "பலரும்",
    "பல்வேறு",
    "பின்",
    "பின்னர்",
    "பிற",
    "பிறகு",
    "பெரும்",
    "பேர்",
    "போது",
    "போன்ற",
    "போல",
    "போல்",
    "மட்டுமே",
    "மட்டும்",
    "மற்ற",
    "மற்றும்",
    "மிக",
    "மிகவும்",
    "மீது",
    "முதல்",
    "முறை",
    "மேலும்",
    "மேல்",
    "யார்",
    "வந்த",
    "வந்து",
    "வரும்",
    "வரை",
    "வரையில்",
    "விட",
    "விட்டு",
    "வேண்டும்",
    "வேறு",
];

// Canonical NFC Tamil numeral words sorted strictly by UTF-8 codepoint order.
const TA_NFC_NUM_WORDS: &[&str] = &[
    "அறுநூறு",
    "அறுபது",
    "ஆயிரம்",
    "ஆறு",
    "இரண்டு",
    "இருநூறு",
    "இருபது",
    "இலட்சம்",
    "எட்டு",
    "எண்ணூறு",
    "எண்பது",
    "எழுநூறு",
    "எழுபது",
    "ஏழு",
    "ஐநூறு",
    "ஐந்தாவது",
    "ஐந்து",
    "ஐந்நூறு",
    "ஐம்பது",
    "ஒன்பது",
    "ஒன்று",
    "ஒராயிரம்",
    "ஒரு",
    "ஓராயிரம்",
    "கோடி",
    "டிரில்லியன்",
    "தொண்ணூறு",
    "தொள்ளாயிரம்",
    "நாநூறு",
    "நானூறு",
    "நான்கு",
    "நாற்பது",
    "நூறு",
    "பதினான்கு",
    "பதினாறு",
    "பதினெட்டு",
    "பதினேழு",
    "பதினைந்து",
    "பதினொன்று",
    "பதின்மூன்று",
    "பத்து",
    "பத்தொன்பது",
    "பன்னிரண்டு",
    "பில்லியன்",
    "பூச்சியம்",
    "பூஜ்யம்",
    "மில்லியன்",
    "முதலாவது",
    "முதல்",
    "முன்னூறு",
    "முப்பது",
    "மூன்று",
    "லட்சம்",
];

const TA_COMPOUND_TENS_PREFIXES: &[&str] = &[
    "இருபத்த",
    "இருபத்தி",
    "முப்பத்த",
    "முப்பத்தி",
    "நாற்பத்த",
    "நாற்பத்தி",
    "ஐம்பத்த",
    "ஐம்பத்தி",
    "அறுபத்த",
    "அறுபத்தி",
    "எழுபத்த",
    "எழுபத்தி",
    "எண்பத்த",
    "எண்பத்தி",
    "தொண்ணூற்ற",
    "தொண்ணூற்றி",
    "நூற்ற",
    "நூற்றி",
];

const fn is_ta_digit_or_traditional(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0BE6}'..='\u{0BF2}')
}

fn is_ta_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_ta_digit_or_traditional)
}

fn normalize_ta_two_part_vowels(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match (ch, chars.peek().copied()) {
            ('\u{0BC6}', Some('\u{0BBE}')) => {
                let _ = chars.next();
                out.push('\u{0BCA}');
            }
            ('\u{0BC7}', Some('\u{0BBE}')) => {
                let _ = chars.next();
                out.push('\u{0BCB}');
            }
            ('\u{0BC6}', Some('\u{0BD7}')) => {
                let _ = chars.next();
                out.push('\u{0BCC}');
            }
            _ => out.push(ch),
        }
    }
    out
}

fn ta_numeral_suffix_filter(word: &str) -> String {
    for &(sfx, repl) in &[
        ("பத்து", "பது"),
        ("ற்று", "று"),
        ("ரத்து", "ரம்"),
        ("சத்து", "சம்"),
    ] {
        if word.len() >= sfx.len()
            && let Some(stem) = word.strip_suffix(sfx)
        {
            return format!("{stem}{repl}");
        }
    }
    String::from(word)
}

/// Evaluates whether `text` resembles a Tamil numeral (`LIKE_NUM`), supporting ASCII digits,
/// Tamil digits (`௦`–`௯`), traditional Tamil numeral symbols (`௰` `10`, `௱` `100`, `௲` `1000`),
/// decomposed and NFC Tamil two-part vowel spellings (`"பத்தொன்பது"` / `"பத்தொன்பது"`), and
/// ordinal `-ஆவது` forms.
#[must_use]
pub fn ta_like_num(text: &str) -> bool {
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
        if is_ta_digit_seq(&n_clean) && is_ta_digit_seq(&d_clean) {
            return true;
        }
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_ta_digit_seq(&compact) {
        return true;
    }

    let nfc = normalize_ta_two_part_vowels(&compact);
    if TA_NFC_NUM_WORDS.binary_search(&nfc.as_str()).is_ok() {
        return true;
    }
    let filtered = ta_numeral_suffix_filter(&nfc);
    if TA_NFC_NUM_WORDS.binary_search(&filtered.as_str()).is_ok() {
        return true;
    }
    if let Some(ord_base) = nfc.strip_suffix("ஆவது").or_else(|| nfc.strip_suffix("ாவது"))
        && (is_ta_digit_seq(ord_base)
            || TA_NFC_NUM_WORDS.binary_search(&ord_base).is_ok()
            || TA_NFC_NUM_WORDS
                .binary_search(&format!("{ord_base}ு").as_str())
                .is_ok())
    {
        return true;
    }
    TA_COMPOUND_TENS_PREFIXES
        .iter()
        .any(|pref| nfc.starts_with(pref) && nfc.chars().count() > pref.chars().count() + 1)
}

pub(crate) fn parse_ta_pos_code(code: &str) -> Option<Pos> {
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

macro_rules! ta_abbrev_exc {
    ($s:literal) => {
        StaticWordException::unit(
            $s,
            &[StaticExceptionPiece::new($s, MorphemeRole::Stem).with_lemma($s)],
            false,
            "TA_ABBREV",
        )
    };
}

const TA_EXCEPTIONS: &[StaticWordException] = &[
    ta_abbrev_exc!("திரு."),
    ta_abbrev_exc!("திருமதி."),
    ta_abbrev_exc!("செல்வி."),
    ta_abbrev_exc!("டாக்டர்."),
    ta_abbrev_exc!("பேரா."),
    ta_abbrev_exc!("ரூ."),
    ta_abbrev_exc!("ப."),
    ta_abbrev_exc!("எ.கா."),
    ta_abbrev_exc!("மு.க."),
    ta_abbrev_exc!("பி.ப."),
    ta_abbrev_exc!("மு.ப."),
    ta_abbrev_exc!("கி.மு."),
    ta_abbrev_exc!("கி.பி."),
    ta_abbrev_exc!("யு.கே."),
    ta_abbrev_exc!("யு.எஸ்."),
    ta_abbrev_exc!("ஐ.நா."),
    ta_abbrev_exc!("ஜன."),
    ta_abbrev_exc!("பிப்."),
    ta_abbrev_exc!("மார்."),
    ta_abbrev_exc!("ஏப்."),
    ta_abbrev_exc!("ஆக."),
    ta_abbrev_exc!("செப்."),
    ta_abbrev_exc!("அக்."),
    ta_abbrev_exc!("நவ."),
    ta_abbrev_exc!("டிச."),
];

pub(crate) fn build_ta_exceptions() -> Vec<StaticWordException> {
    TA_EXCEPTIONS.to_vec()
}

pub(crate) fn build_ta_affix_rules(split_clitics: bool) -> Vec<SandhiAffixRule> {
    let clitic_role = if split_clitics {
        MorphemeRole::Enclitic
    } else {
        MorphemeRole::Suffix
    };
    let nominal = CAT_TA_NOUN | CAT_TA_PRON | CAT_TA_NUM | CAT_TA_ADJ | CAT_TA_BOUND_OBL;
    let any_host = nominal | CAT_TA_VERB | CAT_TA_INDECL | CAT_TA_COMPLETE;
    let mut rules = Vec::with_capacity(140);

    // 1. Nannool word-final vallinam sandhi doubling before following hard consonant (`க்`, `ச்`, `த்`, `ப்`).
    for vallinam in ["க்", "ச்", "த்", "ப்"] {
        rules.push(
            SandhiAffixRule::new(
                60,
                vallinam,
                MorphemeRole::Suffix,
                any_host,
                "TA_VALLINAM_OTRU",
            )
            .with_min_stem_chars(2)
            .with_boundary_kind(SandhiBoundaryKind::FusedAtomic)
            .with_cost(700),
        );
    }

    // 2. Outer discourse clitics (morph-clitics.toml: மட்டும், கூட, ஆவது, தான், உம், ஏ, ஓ, ஆ, ஆம்).
    let base_clitics: &[(&str, usize, &str, &str, SandhiBoundaryKind, i64)] = &[
        ("மட்டும்", 0, "", "மட்டும்", SandhiBoundaryKind::Splittable, 950),
        ("கூட", 0, "", "கூட", SandhiBoundaryKind::Splittable, 950),
        ("தான்", 0, "", "தான்", SandhiBoundaryKind::Splittable, 950),
        ("ஆவது", 0, "", "ஆவது", SandhiBoundaryKind::Splittable, 980),
        ("யாவது", 0, "", "ஆவது", SandhiBoundaryKind::Splittable, 980),
        ("வாவது", 0, "", "ஆவது", SandhiBoundaryKind::Splittable, 980),
        ("உம்", 0, "", "உம்", SandhiBoundaryKind::Splittable, 950),
        ("யும்", 0, "", "உம்", SandhiBoundaryKind::Splittable, 950),
        ("வும்", 0, "", "உம்", SandhiBoundaryKind::Splittable, 950),
        ("லும்", 0, "ல்", "உம்", SandhiBoundaryKind::FusedAtomic, 960),
        ("ளும்", 0, "ள்", "உம்", SandhiBoundaryKind::FusedAtomic, 960),
        ("னும்", 0, "ன்", "உம்", SandhiBoundaryKind::FusedAtomic, 960),
        ("ரும்", 0, "ர்", "உம்", SandhiBoundaryKind::FusedAtomic, 960),
        ("மும்", 0, "ம்", "உம்", SandhiBoundaryKind::FusedAtomic, 960),
        ("டும்", 0, "டு", "உம்", SandhiBoundaryKind::FusedAtomic, 970),
        ("றும்", 0, "று", "உம்", SandhiBoundaryKind::FusedAtomic, 970),
        ("தும்", 0, "து", "உம்", SandhiBoundaryKind::FusedAtomic, 970),
        ("யே", 0, "", "ஏ", SandhiBoundaryKind::Splittable, 960),
        ("வே", 0, "", "ஏ", SandhiBoundaryKind::Splittable, 960),
        ("யோ", 0, "", "ஓ", SandhiBoundaryKind::Splittable, 960),
        ("வோ", 0, "", "ஓ", SandhiBoundaryKind::Splittable, 960),
        ("யா", 0, "", "ஆ", SandhiBoundaryKind::Splittable, 960),
        ("வா", 0, "", "ஆ", SandhiBoundaryKind::Splittable, 960),
        ("ே", 1, "ு", "ஏ", SandhiBoundaryKind::FusedAtomic, 1_050),
        ("ே", 0, "", "ஏ", SandhiBoundaryKind::FusedAtomic, 1_050),
        ("ோ", 1, "ு", "ஓ", SandhiBoundaryKind::FusedAtomic, 1_050),
        ("ோ", 0, "", "ஓ", SandhiBoundaryKind::FusedAtomic, 1_050),
        ("ா", 1, "ு", "ஆ", SandhiBoundaryKind::FusedAtomic, 1_080),
    ];

    for &(sfx, drop_c, rest, canon, bkind, cost) in base_clitics {
        rules.push(
            SandhiAffixRule::new(50, sfx, clitic_role, any_host, "TA_CLITIC")
                .with_allow_same_slot(true)
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(bkind)
                .with_canonical_lemma(canon)
                .with_feat("Clitic", canon)
                .with_cost(cost),
        );
    }

    // 3. Tamil 8 Vetrumai case suffixes & postpositional allomorphs (Slot 30).
    let case_rules: &[(&str, usize, &str, &str, SandhiBoundaryKind, i64)] = &[
        // Accusative (-ஐ)
        ("யை", 0, "", "Acc", SandhiBoundaryKind::Splittable, 900),
        ("வை", 0, "", "Acc", SandhiBoundaryKind::Splittable, 900),
        ("ை", 0, "்", "Acc", SandhiBoundaryKind::FusedAtomic, 920),
        ("ை", 0, "ு", "Acc", SandhiBoundaryKind::FusedAtomic, 930),
        ("த்தை", 0, "ம்", "Acc", SandhiBoundaryKind::Splittable, 860),
        ("ட்டை", 0, "டு", "Acc", SandhiBoundaryKind::Splittable, 870),
        ("ற்றை", 0, "று", "Acc", SandhiBoundaryKind::Splittable, 870),
        // Instrumental / Sociative (-ஆல், -ஓடு, -உடன்)
        ("யால்", 0, "", "Ins", SandhiBoundaryKind::Splittable, 900),
        ("வால்", 0, "", "Ins", SandhiBoundaryKind::Splittable, 900),
        ("ால்", 0, "்", "Ins", SandhiBoundaryKind::FusedAtomic, 910),
        ("ால்", 0, "ு", "Ins", SandhiBoundaryKind::FusedAtomic, 920),
        ("த்தால்", 0, "ம்", "Ins", SandhiBoundaryKind::Splittable, 860),
        ("ட்டால்", 0, "டு", "Ins", SandhiBoundaryKind::Splittable, 870),
        ("ற்றால்", 0, "று", "Ins", SandhiBoundaryKind::Splittable, 870),
        ("யோடு", 0, "", "Com", SandhiBoundaryKind::Splittable, 900),
        ("வோடு", 0, "", "Com", SandhiBoundaryKind::Splittable, 900),
        ("ோடு", 0, "்", "Com", SandhiBoundaryKind::FusedAtomic, 910),
        ("ோடு", 0, "ு", "Com", SandhiBoundaryKind::FusedAtomic, 920),
        ("த்தோடு", 0, "ம்", "Com", SandhiBoundaryKind::Splittable, 860),
        ("உடன்", 0, "", "Com", SandhiBoundaryKind::Splittable, 900),
        ("யுடன்", 0, "", "Com", SandhiBoundaryKind::Splittable, 900),
        ("வுடன்", 0, "", "Com", SandhiBoundaryKind::Splittable, 900),
        ("ுடன்", 0, "்", "Com", SandhiBoundaryKind::FusedAtomic, 910),
        ("ுடன்", 0, "ு", "Com", SandhiBoundaryKind::FusedAtomic, 920),
        ("த்துடன்", 0, "ம்", "Com", SandhiBoundaryKind::Splittable, 860),
        // Dative (-கு, -க்கு, -உக்கு)
        ("க்கு", 0, "", "Dat", SandhiBoundaryKind::Splittable, 880),
        ("ய்க்கு", 0, "", "Dat", SandhiBoundaryKind::Splittable, 900),
        ("வுக்கு", 0, "", "Dat", SandhiBoundaryKind::Splittable, 900),
        ("ுக்கு", 0, "்", "Dat", SandhiBoundaryKind::FusedAtomic, 900),
        ("ுக்கு", 0, "ு", "Dat", SandhiBoundaryKind::FusedAtomic, 910),
        ("த்துக்கு", 0, "ம்", "Dat", SandhiBoundaryKind::Splittable, 850),
        ("த்திற்கு", 0, "ம்", "Dat", SandhiBoundaryKind::Splittable, 850),
        (
            "ட்டுக்கு",
            0,
            "டு",
            "Dat",
            SandhiBoundaryKind::Splittable,
            860,
        ),
        (
            "ற்றுக்கு",
            0,
            "று",
            "Dat",
            SandhiBoundaryKind::Splittable,
            860,
        ),
        ("கு", 0, "", "Dat", SandhiBoundaryKind::Splittable, 950),
        // Ablative (-இருந்து, -இலிருந்து)
        (
            "யிலிருந்து",
            0,
            "",
            "Abl",
            SandhiBoundaryKind::Splittable,
            880,
        ),
        (
            "விலிருந்து",
            0,
            "",
            "Abl",
            SandhiBoundaryKind::Splittable,
            880,
        ),
        (
            "ிலிருந்து",
            0,
            "்",
            "Abl",
            SandhiBoundaryKind::FusedAtomic,
            880,
        ),
        (
            "ிலிருந்து",
            0,
            "ு",
            "Abl",
            SandhiBoundaryKind::FusedAtomic,
            890,
        ),
        (
            "த்திலிருந்து",
            0,
            "ம்",
            "Abl",
            SandhiBoundaryKind::Splittable,
            840,
        ),
        (
            "ட்டிலிருந்து",
            0,
            "டு",
            "Abl",
            SandhiBoundaryKind::Splittable,
            850,
        ),
        // Genitive (-இன், -உடைய, -அது)
        ("யின்", 0, "", "Gen", SandhiBoundaryKind::Splittable, 900),
        ("வின்", 0, "", "Gen", SandhiBoundaryKind::Splittable, 900),
        ("ின்", 0, "்", "Gen", SandhiBoundaryKind::FusedAtomic, 910),
        ("ின்", 0, "ு", "Gen", SandhiBoundaryKind::FusedAtomic, 920),
        ("த்தின்", 0, "ம்", "Gen", SandhiBoundaryKind::Splittable, 850),
        ("ட்டின்", 0, "டு", "Gen", SandhiBoundaryKind::Splittable, 860),
        ("ற்றின்", 0, "று", "Gen", SandhiBoundaryKind::Splittable, 860),
        ("உடைய", 0, "", "Gen", SandhiBoundaryKind::Splittable, 900),
        ("யுடைய", 0, "", "Gen", SandhiBoundaryKind::Splittable, 900),
        ("வுடைய", 0, "", "Gen", SandhiBoundaryKind::Splittable, 900),
        ("ுடைய", 0, "்", "Gen", SandhiBoundaryKind::FusedAtomic, 900),
        // Locative (-இல், -இடம்)
        ("யில்", 0, "", "Loc", SandhiBoundaryKind::Splittable, 890),
        ("வில்", 0, "", "Loc", SandhiBoundaryKind::Splittable, 890),
        ("ில்", 0, "்", "Loc", SandhiBoundaryKind::FusedAtomic, 900),
        ("ில்", 0, "ு", "Loc", SandhiBoundaryKind::FusedAtomic, 910),
        ("த்தில்", 0, "ம்", "Loc", SandhiBoundaryKind::Splittable, 850),
        ("ட்டில்", 0, "டு", "Loc", SandhiBoundaryKind::Splittable, 860),
        ("ற்றில்", 0, "று", "Loc", SandhiBoundaryKind::Splittable, 860),
        ("யிடம்", 0, "", "Loc", SandhiBoundaryKind::Splittable, 890),
        ("விடம்", 0, "", "Loc", SandhiBoundaryKind::Splittable, 890),
        ("ிடம்", 0, "்", "Loc", SandhiBoundaryKind::FusedAtomic, 900),
        ("ிடம்", 0, "ு", "Loc", SandhiBoundaryKind::FusedAtomic, 910),
        // CVC short-syllable coda doubling (கண்ணில் -> கண், கல்லில் -> கல்)
        ("ண்ணில்", 0, "ண்", "Loc", SandhiBoundaryKind::Splittable, 880),
        ("ல்லில்", 0, "ல்", "Loc", SandhiBoundaryKind::Splittable, 880),
        ("ண்ணை", 0, "ண்", "Acc", SandhiBoundaryKind::Splittable, 880),
    ];

    for &(sfx, drop_c, rest, case_v, bkind, cost) in case_rules {
        rules.push(
            SandhiAffixRule::new(30, sfx, MorphemeRole::Suffix, nominal, "TA_CASE")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(bkind)
                .with_feat("Case", case_v)
                .with_cost(cost),
        );
    }

    // 4. Tamil nominal plural suffixes (Slot 20: -கள், -க்கள், ம்->ங்கள், ல்->ற்கள், ள்->ட்கள்).
    let plural_rules: &[(&str, usize, &str, SandhiBoundaryKind, i64)] = &[
        ("க்கள்", 0, "", SandhiBoundaryKind::Splittable, 880),
        ("கள்", 0, "", SandhiBoundaryKind::Splittable, 880),
        ("ங்கள்", 0, "ம்", SandhiBoundaryKind::Splittable, 860),
        ("ற்கள்", 0, "ல்", SandhiBoundaryKind::Splittable, 870),
        ("ட்கள்", 0, "ள்", SandhiBoundaryKind::Splittable, 870),
    ];
    for &(sfx, drop_c, rest, bkind, cost) in plural_rules {
        rules.push(
            SandhiAffixRule::new(20, sfx, MorphemeRole::Suffix, nominal, "TA_PLURAL")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(1)
                .with_boundary_kind(bkind)
                .with_feat("Number", "Plur")
                .with_cost(cost),
        );
    }

    // 5. Tamil adverbial / adjectival derivation (-ஆக, -ஆன: thamizhi-morph Apache-2.0 rules) & verbal inflection (Slot 25).
    for &(sfx, drop_c, rest, tag, cost) in &[
        ("யாக", 0, "", "TA_ADV_AAKA", 920),
        ("வாக", 0, "", "TA_ADV_AAKA", 920),
        ("ாக", 0, "்", "TA_ADV_AAKA", 930),
        ("மாக", 0, "ம்", "TA_ADV_AAKA", 900),
        ("யான", 0, "", "TA_ADJ_AANA", 920),
        ("வான", 0, "", "TA_ADJ_AANA", 920),
        ("ான", 0, "ு", "TA_ADJ_AANA", 915),
        ("ான", 0, "்", "TA_ADJ_AANA", 930),
        ("மான", 0, "ம்", "TA_ADJ_AANA", 900),
    ] {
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
            SandhiAffixRule::new(25, sfx, MorphemeRole::Suffix, nominal, tag)
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(bkind)
                .with_cost(cost),
        );
    }

    let verb_suffixes: &[(&str, usize, &str, &str, &str, i64)] = &[
        ("கிறேன்", 0, "", "Tense", "Pres", 860),
        ("கிறாய்", 0, "", "Tense", "Pres", 860),
        ("கிறான்", 0, "", "Tense", "Pres", 860),
        ("கிறாள்", 0, "", "Tense", "Pres", 860),
        ("கிறார்", 0, "", "Tense", "Pres", 860),
        ("கிறது", 0, "", "Tense", "Pres", 860),
        ("கிறார்கள்", 0, "", "Tense", "Pres", 850),
        ("கிறீர்கள்", 0, "", "Tense", "Pres", 850),
        ("கின்றன", 0, "", "Tense", "Pres", 860),
        ("கின்றனர்", 0, "", "Tense", "Pres", 860),
        ("க்கிறேன்", 0, "", "Tense", "Pres", 860),
        ("க்கிறாய்", 0, "", "Tense", "Pres", 860),
        ("க்கிறான்", 0, "", "Tense", "Pres", 860),
        ("க்கிறாள்", 0, "", "Tense", "Pres", 860),
        ("க்கிறார்", 0, "", "Tense", "Pres", 860),
        ("க்கிறது", 0, "", "Tense", "Pres", 860),
        ("க்கிறார்கள்", 0, "", "Tense", "Pres", 850),
        ("க்கின்றன", 0, "", "Tense", "Pres", 860),
        ("ந்தேன்", 0, "", "Tense", "Past", 880),
        ("ந்தான்", 0, "", "Tense", "Past", 880),
        ("ந்தாள்", 0, "", "Tense", "Past", 880),
        ("ந்தார்", 0, "", "Tense", "Past", 880),
        ("ந்தது", 0, "", "Tense", "Past", 880),
        ("ந்தன", 0, "", "Tense", "Past", 880),
        ("ந்தார்கள்", 0, "", "Tense", "Past", 870),
        ("தது", 0, "", "Tense", "Past", 890),
        ("தன", 0, "", "Tense", "Past", 890),
        ("த்தேன்", 0, "", "Tense", "Past", 880),
        ("த்தான்", 0, "", "Tense", "Past", 880),
        ("த்தாள்", 0, "", "Tense", "Past", 880),
        ("த்தார்", 0, "", "Tense", "Past", 880),
        ("த்தது", 0, "", "Tense", "Past", 880),
        ("த்தார்கள்", 0, "", "Tense", "Past", 870),
        ("ினேன்", 0, "ு", "Tense", "Past", 890),
        ("ினான்", 0, "ு", "Tense", "Past", 890),
        ("ினாள்", 0, "ு", "Tense", "Past", 890),
        ("ினார்", 0, "ு", "Tense", "Past", 890),
        ("ினார்கள்", 0, "ு", "Tense", "Past", 880),
        ("ியது", 0, "ு", "Tense", "Past", 890),
        ("ன்றான்", 0, "ல்", "Tense", "Past", 880),
        ("ன்றார்", 0, "ல்", "Tense", "Past", 880),
        ("ன்றது", 0, "ல்", "Tense", "Past", 880),
        ("ற்றான்", 0, "று", "Tense", "Past", 880),
        ("ற்றார்", 0, "று", "Tense", "Past", 880),
        ("ற்றது", 0, "று", "Tense", "Past", 880),
        ("வேன்", 0, "", "Tense", "Fut", 890),
        ("வான்", 0, "", "Tense", "Fut", 890),
        ("வார்கள்", 0, "", "Tense", "Fut", 880),
        ("பேன்", 0, "", "Tense", "Fut", 890),
        ("பான்", 0, "", "Tense", "Fut", 890),
        ("பார்கள்", 0, "", "Tense", "Fut", 880),
        ("ப்பேன்", 0, "", "Tense", "Fut", 880),
        ("ப்பார்கள்", 0, "", "Tense", "Fut", 880),
        ("வில்லை", 0, "", "Polarity", "Neg", 870),
        ("க்கவில்லை", 0, "", "Polarity", "Neg", 860),
        ("மாட்டேன்", 0, "", "Polarity", "Neg", 870),
        ("மாட்டார்கள்", 0, "", "Polarity", "Neg", 870),
        ("தல்", 0, "", "VerbForm", "Vnoun", 900),
        ("த்தல்", 0, "", "VerbForm", "Vnoun", 900),
        ("வது", 0, "", "VerbForm", "Vnoun", 900),
        ("ப்பது", 0, "", "VerbForm", "Vnoun", 900),
        // PNG suffixes on pre-indexed bound past/present/future verb stems (`வந்த்` + `ஏன்` -> `வந்தேன்`)
        ("ேன்", 0, "்", "Person", "1", 890),
        ("ாய்", 0, "்", "Person", "2", 890),
        ("ான்", 0, "்", "Person", "3", 890),
        ("ாள்", 0, "்", "Person", "3", 890),
        ("ார்", 0, "்", "Person", "3", 890),
        ("ார்கள்", 0, "்", "Number", "Plur", 880),
        ("ீர்கள்", 0, "்", "Number", "Plur", 880),
        ("ோம்", 0, "்", "Number", "Plur", 880),
    ];

    for &(sfx, drop_c, rest, fk, fv, cost) in verb_suffixes {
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
            SandhiAffixRule::new(25, sfx, MorphemeRole::Suffix, CAT_TA_VERB, "TA_VERB_INFL")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(1)
                .with_boundary_kind(bkind)
                .with_feat(fk, fv)
                .with_cost(cost),
        );
    }

    rules
}

pub(crate) fn build_ta_sandhi_rules(_split_clitics: bool) -> Vec<SandhiRewriteRule> {
    let nominal = CAT_TA_NOUN | CAT_TA_ADJ | CAT_TA_NUM;
    let mut rules = Vec::with_capacity(24);

    // Nannool lexical compound reverse-punarchi (splits in MorphemeSplit, kept single word in CliticSplit):
    // Hard-consonant gemination across compound junctions (`வாழைப்பழம் -> வாழை + பழம்`, `மலர்க்கொத்து -> மலர் + கொத்து`).
    for &(pat, r_init) in &[("க்க", "க"), ("ச்ச", "ச"), ("த்த", "த"), ("ப்ப", "ப")]
    {
        rules.push(
            SandhiRewriteRule::new(
                pat,
                2,
                "",
                r_init,
                SandhiBoundaryKind::Splittable,
                "TA_PUNARCHI_GEMINATE",
            )
            .with_split_in_clitic_mode(false)
            .with_category_masks(nominal, nominal)
            .with_min_chars(2, 2)
            .with_cost(2_800),
        );
    }

    // Nasal assimilation (`ம் -> ங்/ஞ்/ந்` before homorganic stop, e.g. `செந்தமிழ் -> செம் + தமிழ்`).
    for &(pat, r_init) in &[("ங்க", "க"), ("ஞ்ச", "ச"), ("ந்த", "த")] {
        rules.push(
            SandhiRewriteRule::new(
                pat,
                2,
                "ம்",
                r_init,
                SandhiBoundaryKind::Splittable,
                "TA_PUNARCHI_M_ASSIM",
            )
            .with_split_in_clitic_mode(false)
            .with_category_masks(nominal, nominal)
            .with_min_chars(2, 2)
            .with_cost(2_900),
        );
    }

    // Lateral/retroflex mutation (`ல் -> ற்`, `ள் -> ட்` before hard stop, e.g. `பல்கலை` / `கற்பாறை`).
    for &(pat, l_rest, r_init) in &[
        ("ற்க", "ல்", "க"),
        ("ற்ப", "ல்", "ப"),
        ("ட்க", "ள்", "க"),
        ("ட்ப", "ள்", "ப"),
    ] {
        rules.push(
            SandhiRewriteRule::new(
                pat,
                2,
                l_rest,
                r_init,
                SandhiBoundaryKind::Splittable,
                "TA_PUNARCHI_LAT_MUT",
            )
            .with_split_in_clitic_mode(false)
            .with_category_masks(nominal, nominal)
            .with_min_chars(2, 2)
            .with_cost(2_950),
        );
    }

    rules
}

pub(crate) fn build_ta_oov_guesser() -> Arc<PhonologicalSuffixGuesser> {
    let rules = vec![
        SuffixEndingGuesserRule::exact_suffix("ை", 3, CAT_TA_NOUN, "TA_GUESS_AI_NOUN")
            .with_upos(Pos::Noun)
            .with_cost_penalty(26_000),
        SuffixEndingGuesserRule::exact_suffix("ி", 3, CAT_TA_NOUN, "TA_GUESS_I_NOUN")
            .with_upos(Pos::Noun)
            .with_cost_penalty(26_000),
        SuffixEndingGuesserRule::exact_suffix("ு", 3, CAT_TA_NOUN, "TA_GUESS_U_NOUN")
            .with_upos(Pos::Noun)
            .with_cost_penalty(26_000),
        SuffixEndingGuesserRule::exact_suffix("ர்", 3, CAT_TA_NOUN, "TA_GUESS_AR_NOUN")
            .with_upos(Pos::Noun)
            .with_cost_penalty(26_000),
        SuffixEndingGuesserRule::exact_suffix("ன்", 3, CAT_TA_NOUN, "TA_GUESS_AN_NOUN")
            .with_upos(Pos::Noun)
            .with_cost_penalty(26_000),
        SuffixEndingGuesserRule::exact_suffix("ம்", 3, CAT_TA_NOUN, "TA_GUESS_AM_NOUN")
            .with_upos(Pos::Noun)
            .with_cost_penalty(26_000),
        SuffixEndingGuesserRule::exact_suffix("ல்", 3, CAT_TA_NOUN, "TA_GUESS_AL_NOUN")
            .with_upos(Pos::Noun)
            .with_cost_penalty(26_500),
        SuffixEndingGuesserRule::exact_suffix("ஸ்", 3, CAT_TA_NOUN, "TA_GUESS_LOAN_S")
            .with_upos(Pos::Noun)
            .with_cost_penalty(27_000),
        SuffixEndingGuesserRule::inherent_consonant_range(
            0x0B95,
            0x0BB9,
            2,
            CAT_TA_NOUN | CAT_TA_VERB,
            "TA_GUESS_BASE_CONS",
        )
        .with_cost_penalty(27_500),
    ];
    Arc::new(PhonologicalSuffixGuesser::new(rules))
}
