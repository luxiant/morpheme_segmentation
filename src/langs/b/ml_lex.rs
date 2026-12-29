//! Malayalam (`ml`) private lexical tables: `ML_STOP_WORDS` (`9`), `ml_like_num` (cleaning
//! upstream trailing/internal space typos and archaic ZWJ chillus, plus traditional `൰`..`൸` and
//! `num.fst` compound numerals), and `smc/mlmorph` (`MIT`) nominal, verbal, derivational, and
//! morphophonemic transition tables.

#[cfg(feature = "bundled-dicts")]
use spacy_core::parts_of_speech::Pos;

use crate::engines::affix_fst::{
    MorphemeRole, SandhiAffixRule, SandhiBoundaryKind, SandhiRewriteRule,
};

// DD:DQ-99 — Encode smc/mlmorph (MIT) 10-case, plural, 14-mood, verb-negation, chillu, and num.fst rules.
// DD:DQ-101 — Keep internal *_lex.rs symbols pub(crate)/private and support traditional Malayalam numerals ൰..൸.

pub(crate) const CAT_ML_NOUN: u32 = 1 << 0;
pub(crate) const CAT_ML_PROPN: u32 = 1 << 1;
pub(crate) const CAT_ML_VERB: u32 = 1 << 2;
pub(crate) const CAT_ML_ADJ: u32 = 1 << 3;
pub(crate) const CAT_ML_ADV: u32 = 1 << 4;
pub(crate) const CAT_ML_PRON: u32 = 1 << 5;
pub(crate) const CAT_ML_FUNC: u32 = 1 << 6;
pub(crate) const CAT_ML_SANSKRIT: u32 = 1 << 7;
pub(crate) const CAT_ML_ENG: u32 = 1 << 8;

/// Canonical `spaCy` (`MIT`) Malayalam stop-word list (`9` sorted unique entries).
pub const ML_STOP_WORDS: &[&str] = &[
    "അത്",
    "അന്നേരം",
    "അന്ന്",
    "ആകുന്നു",
    "ആണ്",
    "ആയിരുന്നു",
    "ഇത്",
    "ഇന്ന്",
    "വരെ",
];

// Sorted canonical atomic-chillu Malayalam numeral words (strict UTF-8 codepoint order: 0D00..0D7F, so chillus 0D7A..0D7F sort after 0D39).
const ML_CANON_NUM_WORDS: &[&str] = &[
    "അഞ്ച്",
    "അഞ്ഞൂറ്",
    "അമ്പത്",
    "അയ്യായിരം",
    "അര",
    "അറുനൂറ്",
    "അറുപത്",
    "അൻപത്",
    "ആയിരം",
    "ആറ്",
    "ഇരുനൂറ്",
    "ഇരുപത്",
    "ഇരുപത്തിഅഞ്ച്",
    "ഇരുപത്തിആറ്",
    "ഇരുപത്തിഎട്ട്",
    "ഇരുപത്തിഏഴ്",
    "ഇരുപത്തിഒന്ന്",
    "ഇരുപത്തിഒൻപത്",
    "ഇരുപത്തിനാല്",
    "ഇരുപത്തിമൂന്ന്",
    "ഇരുപത്തിരണ്ട്",
    "എട്ട്",
    "എണ്ണായിരം",
    "എണ്ണൂറ്",
    "എഴുനൂറ്",
    "എഴുപത്",
    "എൺപത്",
    "ഏഴ്",
    "ഒന്ന്",
    "ഒമ്പത്",
    "ഒരായിരം",
    "ഒരു",
    "ഒരുലക്ഷം",
    "ഒൻപത്",
    "കോടി",
    "തൊണ്ണൂറ്",
    "തൊള്ളായിരം",
    "നാനൂറ്",
    "നാല്",
    "നാല്പത്",
    "നാൽപത്",
    "നുറ്",
    "നൂറ്",
    "പതിനഞ്ച്",
    "പതിനായിരം",
    "പതിനാറ്",
    "പതിനാല്",
    "പതിനെട്ട്",
    "പതിനേഴ്",
    "പതിനൊന്ന്",
    "പതിമൂന്ന്",
    "പത്തുലക്ഷം",
    "പത്തൊമ്പത്",
    "പത്തൊൻപത്",
    "പത്ത്",
    "പന്ത്രണ്ട്",
    "പൂജ്യം",
    "മില്യൺ",
    "മുന്നൂറ്",
    "മുപ്പത്",
    "മുപ്പത്തിഅഞ്ച്",
    "മുപ്പത്തിആറ്",
    "മുപ്പത്തിഎട്ട്",
    "മുപ്പത്തിഏഴ്",
    "മുപ്പത്തിഒന്ന്",
    "മുപ്പത്തിഒൻപത്",
    "മുപ്പത്തിനാല്",
    "മുപ്പത്തിമൂന്ന്",
    "മുപ്പത്തിരണ്ട്",
    "മുവ്വായിരം",
    "മൂന്ന്",
    "രണ്ടായിരം",
    "രണ്ട്",
    "ലക്ഷം",
];

const ML_NUM_PREFIXES: &[&str] = &[
    "ഇരുപത്ത",
    "ഇരുപത്തി",
    "മുപ്പത്ത",
    "മുപ്പത്തി",
    "നാല്പത്ത",
    "നാല്പത്തി",
    "നാൽപത്ത",
    "നാൽപത്തി",
    "അമ്പത്ത",
    "അമ്പത്തി",
    "അൻപത്ത",
    "അൻപത്തി",
    "അറുപത്ത",
    "അറുപത്തി",
    "എഴുപത്ത",
    "എഴുപത്തി",
    "എൺപത്ത",
    "എൺപത്തി",
    "തൊണ്ണൂറ്റ",
    "തൊണ്ണൂറ്റി",
    "തൊണ്ണൂറായിരത്ത",
    "തൊണ്ണൂറായിരത്തി",
    "നൂറ്റ",
    "നൂറ്റി",
    "ഇരുനൂറ്റ",
    "ഇരുനൂറ്റി",
    "മുന്നൂറ്റ",
    "മുന്നൂറ്റി",
    "നാനൂറ്റ",
    "നാനൂറ്റി",
    "അഞ്ഞൂറ്റ",
    "അഞ്ഞൂറ്റി",
    "അറുനൂറ്റ",
    "അറുനൂറ്റി",
    "എഴുനൂറ്റ",
    "എഴുനൂറ്റി",
    "എണ്ണൂറ്റ",
    "എണ്ണൂറ്റി",
    "തൊള്ളായിരത്ത",
    "തൊള്ളായിരത്തി",
    "ആയിരത്ത",
    "ആയിരത്തി",
    "രണ്ടായിരത്ത",
    "രണ്ടായിരത്തി",
    "മുവ്വായിരത്ത",
    "മുവ്വായിരത്തി",
    "നാലായിരത്ത",
    "നാലായിരത്തി",
    "അയ്യായിരത്ത",
    "അയ്യായിരത്തി",
    "ആറായിരത്ത",
    "ആറായിരത്തി",
    "ഏഴായിരത്ത",
    "ഏഴായിരത്തി",
    "എണ്ണായിരത്ത",
    "എണ്ണായിരത്തി",
    "ഒമ്പതായിരത്ത",
    "ഒമ്പതായിരത്തി",
    "പത്തായിരത്ത",
    "പത്തായിരത്തി",
    "പതിനായിരത്ത",
    "പതിനായിരത്തി",
    "ഒരുലക്ഷത്ത",
    "ഒരുലക്ഷത്തി",
    "രണ്ടുലക്ഷത്ത",
    "രണ്ടുലക്ഷത്തി",
    "പത്തുലക്ഷംകോടി",
    "പത്തുലക്ഷത്ത",
    "പത്തുലക്ഷത്തി",
    "ലക്ഷത്ത",
    "ലക്ഷത്തി",
    "ഒരുകോടി",
];

const fn is_ml_digit_or_traditional(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0D66}'..='\u{0D78}')
}

fn is_ml_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_ml_digit_or_traditional)
}

pub(crate) fn canonicalize_ml_lookup(raw: &str) -> String {
    let mut s = raw
        .trim()
        .replace("\u{0D23}\u{0D4D}\u{200D}", "\u{0D7A}")
        .replace("\u{0D28}\u{0D4D}\u{200D}", "\u{0D7B}")
        .replace("\u{0D30}\u{0D4D}\u{200D}", "\u{0D7C}")
        .replace("\u{0D31}\u{0D4D}\u{200D}", "\u{0D7C}")
        .replace("\u{0D32}\u{0D4D}\u{200D}", "\u{0D7D}")
        .replace("\u{0D33}\u{0D4D}\u{200D}", "\u{0D7E}")
        .replace("\u{0D15}\u{0D4D}\u{200D}", "\u{0D7F}");
    s.retain(|c| !matches!(c, '\u{200B}' | '\u{200C}' | '\u{200D}'));
    if s == "പതി മൂന്നു" || s == "പതി മൂന്ന്" {
        return String::from("പതിമൂന്ന്");
    }
    // Canonicalize trailing samvruthokaram `ു്` or colloquial trailing `-ു` on numeral words (`പത്തൊമ്പതു -> പത്തൊമ്പത്`).
    if let Some(stem) = s.strip_suffix("ു്") {
        let mut norm = String::from(stem);
        norm.push('്');
        return norm;
    }
    s
}

/// Evaluates whether `text` resembles a Malayalam numeral (`LIKE_NUM`), handling ASCII digits,
/// Malayalam digits (`൦`–`൯`), traditional Malayalam numbers and fractions (`൰`–`൸`), archaic ZWJ
/// chillu spellings, upstream trailing-space/typo forms, and `mlmorph` `num.fst` compound numbers.
#[must_use]
pub fn ml_like_num(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let stripped = trimmed
        .strip_prefix(['+', '-', '±', '~'])
        .unwrap_or(trimmed)
        .trim();
    if stripped.is_empty() {
        return false;
    }
    if let Some((num, denom)) = stripped.split_once('/') {
        let n_clean: String = num.chars().filter(|&c| c != ',' && c != '.').collect();
        let d_clean: String = denom.chars().filter(|&c| c != ',' && c != '.').collect();
        if is_ml_digit_seq(&n_clean) && is_ml_digit_seq(&d_clean) {
            return true;
        }
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_ml_digit_seq(&compact) {
        return true;
    }

    let canon = canonicalize_ml_lookup(&compact);
    if ML_CANON_NUM_WORDS.binary_search(&canon.as_str()).is_ok() {
        return true;
    }
    // Colloquial final `-ു` for `-്` (`ഇരുപത്തിഅഞ്ചു -> ഇരുപത്തിഅഞ്ച്`).
    if let Some(base) = canon.strip_suffix('ു') {
        let virama_form = format!("{base}്");
        if ML_CANON_NUM_WORDS
            .binary_search(&virama_form.as_str())
            .is_ok()
        {
            return true;
        }
    }
    // Ordinal `-ആം` / `-ാം` / `-ാമത്` / `-ാമത്തെ` and half `-ര` (`ഒന്നാം`, `നൂറാമതു്`, `പത്താമത്തെ`, `എഴുപതര`).
    if let Some(half_base) = canon.strip_suffix('ര') {
        let virama_form = format!("{half_base}്");
        if ML_CANON_NUM_WORDS
            .binary_search(&virama_form.as_str())
            .is_ok()
        {
            return true;
        }
    }
    if let Some(ord_base) = canon
        .strip_suffix("ാമത്തെ")
        .or_else(|| canon.strip_suffix("ാമത്"))
        .or_else(|| canon.strip_suffix("ാം"))
        .or_else(|| canon.strip_suffix("ആം"))
    {
        let ord_clean = ord_base.trim_end_matches('-');
        if is_ml_digit_seq(ord_clean)
            || ML_CANON_NUM_WORDS.binary_search(&ord_clean).is_ok()
            || ML_CANON_NUM_WORDS
                .binary_search(&format!("{ord_clean}്").as_str())
                .is_ok()
        {
            return true;
        }
    }

    ML_NUM_PREFIXES
        .iter()
        .any(|pref| canon.starts_with(pref) && canon.chars().count() > pref.chars().count() + 1)
}

#[cfg(feature = "bundled-dicts")]
pub(crate) const fn upos_from_ml_mask(mask: u32) -> Option<Pos> {
    if (mask & CAT_ML_NOUN) != 0 {
        Some(Pos::Noun)
    } else if (mask & CAT_ML_PROPN) != 0 {
        Some(Pos::Propn)
    } else if (mask & CAT_ML_VERB) != 0 {
        Some(Pos::Verb)
    } else if (mask & CAT_ML_PRON) != 0 {
        Some(Pos::Pron)
    } else if (mask & CAT_ML_ADJ) != 0 {
        Some(Pos::Adj)
    } else if (mask & CAT_ML_ADV) != 0 {
        Some(Pos::Adv)
    } else if (mask & CAT_ML_FUNC) != 0 {
        Some(Pos::Part)
    } else {
        None
    }
}

#[cfg(feature = "bundled-dicts")]
pub(crate) fn irregular_ml_entries() -> &'static [(&'static str, &'static str, Pos, u32)] {
    &[
        // Personal & reflexive pronouns (`ninfl/cases/*.fst`, `ninfl/plural.fst`)
        ("ഞങ്ങൾ", "ഞാൻ", Pos::Pron, CAT_ML_PRON),
        ("എന്നെ", "ഞാൻ", Pos::Pron, CAT_ML_PRON),
        ("എനിക്ക്", "ഞാൻ", Pos::Pron, CAT_ML_PRON),
        ("എനിക്കു്", "ഞാൻ", Pos::Pron, CAT_ML_PRON),
        ("എന്റെ", "ഞാൻ", Pos::Pron, CAT_ML_PRON),
        ("എന്നുടെ", "ഞാൻ", Pos::Pron, CAT_ML_PRON),
        ("എന്നിൽ", "ഞാൻ", Pos::Pron, CAT_ML_PRON),
        ("എന്നോട്", "ഞാൻ", Pos::Pron, CAT_ML_PRON),
        ("എന്നാൽ", "ഞാൻ", Pos::Pron, CAT_ML_PRON),
        ("നമ്മൾ", "നാം", Pos::Pron, CAT_ML_PRON),
        ("നമ്മെ", "നാം", Pos::Pron, CAT_ML_PRON),
        ("നമുക്ക്", "നാം", Pos::Pron, CAT_ML_PRON),
        ("നമ്മുടെ", "നാം", Pos::Pron, CAT_ML_PRON),
        ("നമ്മളുടെ", "നാം", Pos::Pron, CAT_ML_PRON),
        ("നിങ്ങൾ", "നീ", Pos::Pron, CAT_ML_PRON),
        ("നിന്നെ", "നീ", Pos::Pron, CAT_ML_PRON),
        ("നിനക്ക്", "നീ", Pos::Pron, CAT_ML_PRON),
        ("നിന്റെ", "നീ", Pos::Pron, CAT_ML_PRON),
        ("നിന്നുടെ", "നീ", Pos::Pron, CAT_ML_PRON),
        ("തന്നെ", "താൻ", Pos::Pron, CAT_ML_PRON),
        ("തന്റെ", "താൻ", Pos::Pron, CAT_ML_PRON),
        ("തന്നുടെ", "താൻ", Pos::Pron, CAT_ML_PRON),
        ("തനിക്ക്", "താൻ", Pos::Pron, CAT_ML_PRON),
        ("അവരെ", "അവർ", Pos::Pron, CAT_ML_PRON),
        ("അവരുടെ", "അവർ", Pos::Pron, CAT_ML_PRON),
        ("അവർതൻ", "അവർ", Pos::Pron, CAT_ML_PRON),
        ("അവർക്ക്", "അവർ", Pos::Pron, CAT_ML_PRON),
        ("അവരിന്റെ", "അവർ", Pos::Pron, CAT_ML_PRON),
        ("ഇവനെ", "ഇവൻ", Pos::Pron, CAT_ML_PRON),
        ("അവനെ", "അവൻ", Pos::Pron, CAT_ML_PRON),
        ("അവന്റെ", "അവൻ", Pos::Pron, CAT_ML_PRON),
        ("അവന്", "അവൻ", Pos::Pron, CAT_ML_PRON),
        ("അവളെ", "അവൾ", Pos::Pron, CAT_ML_PRON),
        ("അവളുടെ", "അവൾ", Pos::Pron, CAT_ML_PRON),
        // Irregular nominal plurals (`ninfl/plural.fst`)
        ("മനുഷ്യർ", "മനുഷ്യൻ", Pos::Noun, CAT_ML_NOUN),
        ("നേതാക്കൾ", "നേതാവ്", Pos::Noun, CAT_ML_NOUN),
        ("രാജാക്കന്മാർ", "രാജാവ്", Pos::Noun, CAT_ML_NOUN),
        ("രാജാക്കൻമാർ", "രാജാവ്", Pos::Noun, CAT_ML_NOUN),
        ("അദ്ധ്യാപകർ", "അദ്ധ്യാപകൻ", Pos::Noun, CAT_ML_NOUN),
        ("സഹോദരങ്ങൾ", "സഹോദരൻ", Pos::Noun, CAT_ML_NOUN),
        ("സഹോദരർ", "സഹോദരൻ", Pos::Noun, CAT_ML_NOUN),
        ("കുഞ്ഞുങ്ങൾ", "കുഞ്ഞ്", Pos::Noun, CAT_ML_NOUN),
        // Irregular verb past & causative stems (`vinfl/past-forms.fst`, `vinfl/voices/causative.fst`)
        ("പോയി", "പോകുക", Pos::Verb, CAT_ML_VERB),
        ("പോയ", "പോകുക", Pos::Verb, CAT_ML_VERB),
        ("പോയാൽ", "പോകുക", Pos::Verb, CAT_ML_VERB),
        ("പോയാലും", "പോകുക", Pos::Verb, CAT_ML_VERB),
        ("വന്നു", "വരുക", Pos::Verb, CAT_ML_VERB),
        ("വന്ന", "വരുക", Pos::Verb, CAT_ML_VERB),
        ("വന്ന്", "വരുക", Pos::Verb, CAT_ML_VERB),
        ("തന്നു", "തരുക", Pos::Verb, CAT_ML_VERB),
        ("തന്ന", "തരുക", Pos::Verb, CAT_ML_VERB),
        ("തന്ന്", "തരുക", Pos::Verb, CAT_ML_VERB),
        ("കണ്ടു", "കാണുക", Pos::Verb, CAT_ML_VERB),
        ("കണ്ട", "കാണുക", Pos::Verb, CAT_ML_VERB),
        ("ഉണ്ടു", "ഉണ്ണുക", Pos::Verb, CAT_ML_VERB),
        ("അഴുതു", "അഴുക", Pos::Verb, CAT_ML_VERB),
        ("തൊഴുതു", "തൊഴുക", Pos::Verb, CAT_ML_VERB),
        ("ആഞ്ഞു", "ആയുക", Pos::Verb, CAT_ML_VERB),
        ("ആണ്ടു", "ആഴുക", Pos::Verb, CAT_ML_VERB),
        ("ചെയ്തു", "ചെയ്യുക", Pos::Verb, CAT_ML_VERB),
        ("ചെയ്ത", "ചെയ്യുക", Pos::Verb, CAT_ML_VERB),
        ("ചെയ്ത്", "ചെയ്യുക", Pos::Verb, CAT_ML_VERB),
        ("കേട്ടു", "കേൾക്കുക", Pos::Verb, CAT_ML_VERB),
        ("പെട്ടു", "പെടുക", Pos::Verb, CAT_ML_VERB),
        ("ഇട്ടു", "ഇടുക", Pos::Verb, CAT_ML_VERB),
        ("വിട്ടു", "വിടുക", Pos::Verb, CAT_ML_VERB),
        ("നട്ടു", "നടുക", Pos::Verb, CAT_ML_VERB),
        ("തിന്നു", "തിന്നുക", Pos::Verb, CAT_ML_VERB),
        ("നിന്നു", "നിൽക്കുക", Pos::Verb, CAT_ML_VERB),
        ("കൊന്നു", "കൊല്ലുക", Pos::Verb, CAT_ML_VERB),
        ("നടന്നു", "നടക്കുക", Pos::Verb, CAT_ML_VERB),
        ("ഇരുന്നു", "ഇരിക്കുക", Pos::Verb, CAT_ML_VERB),
        ("വീണു", "വീഴുക", Pos::Verb, CAT_ML_VERB),
        ("വന്നില്ല", "വരുക", Pos::Verb, CAT_ML_VERB),
        ("പിറവി", "പിറക്കുക", Pos::Noun, CAT_ML_NOUN),
        ("മറവി", "മറക്കുക", Pos::Noun, CAT_ML_NOUN),
        ("തോൽവി", "തോൽക്കുക", Pos::Noun, CAT_ML_NOUN),
        ("ചുമട്", "ചുമക്കുക", Pos::Noun, CAT_ML_NOUN),
        ("മികച്ചത്", "മികച്ചത്", Pos::Noun, CAT_ML_NOUN),
    ]
}

pub(crate) fn build_ml_affix_rules(split_clitics: bool) -> Vec<SandhiAffixRule> {
    let clitic_role = if split_clitics {
        MorphemeRole::Enclitic
    } else {
        MorphemeRole::Suffix
    };
    let nominal = CAT_ML_NOUN | CAT_ML_PROPN | CAT_ML_PRON | CAT_ML_SANSKRIT | CAT_ML_ENG;
    let any_host = nominal | CAT_ML_VERB | CAT_ML_ADJ | CAT_ML_ADV | CAT_ML_FUNC;
    let mut rules = Vec::with_capacity(180);

    // 1. Discourse enclitics & copula clitics (`-ഉം`, `-ഓ`, `-ഏ`, `-ആണ്`, `-അല്ല`: Slot 50).
    let clitic_table: &[(&str, usize, &str, &str, SandhiBoundaryKind, i64)] = &[
        ("യും", 0, "", "ഉം", SandhiBoundaryKind::Splittable, 920),
        ("വും", 0, "", "ഉം", SandhiBoundaryKind::Splittable, 920),
        ("വും", 0, "ം", "ഉം", SandhiBoundaryKind::Splittable, 900),
        ("ും", 0, "്", "ഉം", SandhiBoundaryKind::FusedAtomic, 930),
        ("ും", 0, "", "ഉം", SandhiBoundaryKind::FusedAtomic, 940),
        ("ലും", 0, "ൽ", "ഉം", SandhiBoundaryKind::FusedAtomic, 855),
        ("നും", 0, "ൻ", "ഉം", SandhiBoundaryKind::FusedAtomic, 855),
        ("രും", 0, "ർ", "ഉം", SandhiBoundaryKind::FusedAtomic, 855),
        ("ളും", 0, "ൾ", "ഉം", SandhiBoundaryKind::FusedAtomic, 855),
        ("ണും", 0, "ൺ", "ഉം", SandhiBoundaryKind::FusedAtomic, 855),
        ("യോ", 0, "", "ഓ", SandhiBoundaryKind::Splittable, 940),
        ("വോ", 0, "", "ഓ", SandhiBoundaryKind::Splittable, 940),
        ("ോ", 0, "്", "ഓ", SandhiBoundaryKind::FusedAtomic, 950),
        ("ോ", 1, "ു", "ഓ", SandhiBoundaryKind::FusedAtomic, 960),
        ("മോ", 0, "ം", "ഓ", SandhiBoundaryKind::FusedAtomic, 950),
        ("യിലെ", 0, "യിൽ", "എ", SandhiBoundaryKind::FusedAtomic, 910),
        ("ത്തിലെ", 0, "ം", "എ", SandhiBoundaryKind::Splittable, 900),
        ("ിലെ", 0, "", "എ", SandhiBoundaryKind::FusedAtomic, 930),
        ("ിലെ", 0, "്", "എ", SandhiBoundaryKind::FusedAtomic, 930),
        ("യാണ്", 0, "", "ആണ്", SandhiBoundaryKind::Splittable, 920),
        ("യാണ്", 0, "ം", "ആണ്", SandhiBoundaryKind::Splittable, 920),
        ("വാണ്", 0, "", "ആണ്", SandhiBoundaryKind::Splittable, 920),
        ("ാണ്", 0, "്", "ആണ്", SandhiBoundaryKind::FusedAtomic, 930),
        ("ാണ്", 0, "", "ആണ്", SandhiBoundaryKind::FusedAtomic, 940),
        ("മാണു", 0, "ം", "ആണ്", SandhiBoundaryKind::Splittable, 920),
        ("മാണ്", 0, "ം", "ആണ്", SandhiBoundaryKind::Splittable, 910),
        ("യല്ല", 0, "", "അല്ല", SandhiBoundaryKind::Splittable, 930),
        ("മല്ല", 0, "ം", "അല്ല", SandhiBoundaryKind::Splittable, 920),
        ("ല്ല", 0, "്", "അല്ല", SandhiBoundaryKind::FusedAtomic, 940),
        ("യില്ല", 0, "", "ഇല്ല", SandhiBoundaryKind::Splittable, 930),
        ("മില്ല", 0, "ം", "ഇല്ല", SandhiBoundaryKind::Splittable, 920),
        ("വില്ല", 0, "", "ഇല്ല", SandhiBoundaryKind::Splittable, 930),
        ("യരുത്", 0, "", "അരുത്", SandhiBoundaryKind::Splittable, 920),
        ("ലരുത്", 0, "ൽ", "അരുത്", SandhiBoundaryKind::FusedAtomic, 920),
        ("മേ", 0, "ം", "ഏ", SandhiBoundaryKind::FusedAtomic, 950),
        ("യൊ", 0, "", "ഒ", SandhiBoundaryKind::Splittable, 950),
        ("ലോ", 0, "ൽ", "ഓ", SandhiBoundaryKind::FusedAtomic, 940),
        ("പ്പോലെ", 0, "", "പോലെ", SandhiBoundaryKind::Splittable, 910),
        ("ക്കായി", 0, "ക്ക്", "ആയി", SandhiBoundaryKind::FusedAtomic, 910),
        ("ോടായി", 0, "ോട്", "ആയി", SandhiBoundaryKind::FusedAtomic, 910),
        ("മുള്ള", 0, "ം", "ഉള്ള", SandhiBoundaryKind::Splittable, 910),
        ("യുണ്ട്", 0, "", "ഉണ്ട്", SandhiBoundaryKind::Splittable, 910),
        ("ങ്കിൽ", 0, "", "എങ്കിൽ", SandhiBoundaryKind::FusedAtomic, 930),
    ];

    for &(sfx, drop_c, rest, canon, bkind, cost) in clitic_table {
        rules.push(
            SandhiAffixRule::new(50, sfx, clitic_role, any_host, "ML_CLITIC")
                .with_allow_same_slot(true)
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(bkind)
                .with_canonical_lemma(canon)
                .with_feat("Clitic", canon)
                .with_cost(cost),
        );
    }

    // 2. Malayalam 10 nominal cases (`ninfl/cases/*.fst`: Slot 30).
    let case_table: &[(&str, usize, &str, &str, SandhiBoundaryKind, i64)] = &[
        // Accusative (`-എ`, `-യെ`, `-ഇനെ`, `ം -> ത്തെ/ത്തിനെ`)
        ("യെ", 0, "", "Acc", SandhiBoundaryKind::Splittable, 880),
        ("വെ", 0, "", "Acc", SandhiBoundaryKind::Splittable, 890),
        ("ത്തെ", 0, "ം", "Acc", SandhiBoundaryKind::Splittable, 860),
        ("ത്തിനെ", 0, "ം", "Acc", SandhiBoundaryKind::Splittable, 870),
        ("മിനെ", 0, "ം", "Acc", SandhiBoundaryKind::Splittable, 870),
        ("ിനെ", 0, "്", "Acc", SandhiBoundaryKind::FusedAtomic, 880),
        ("ിനെ", 0, "", "Acc", SandhiBoundaryKind::FusedAtomic, 890),
        ("ലിനെ", 0, "ൽ", "Acc", SandhiBoundaryKind::Splittable, 870),
        ("രിനെ", 0, "ർ", "Acc", SandhiBoundaryKind::Splittable, 870),
        ("ളിനെ", 0, "ൾ", "Acc", SandhiBoundaryKind::Splittable, 870),
        ("ണിനെ", 0, "ൺ", "Acc", SandhiBoundaryKind::Splittable, 870),
        ("നെ", 0, "ൻ", "Acc", SandhiBoundaryKind::Splittable, 870),
        ("െ", 0, "്", "Acc", SandhiBoundaryKind::FusedAtomic, 910),
        ("ളെ", 0, "ൾ", "Acc", SandhiBoundaryKind::Splittable, 880),
        // Dative (`-യ്ക്ക്`, `-ക്ക്`, `-ഇന്`, `-ന്`, `ം -> ത്തിന്`)
        ("യ്ക്ക്", 0, "", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("യ്ക്കു്", 0, "", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("യ്ക്കു", 0, "", "Dat", SandhiBoundaryKind::Splittable, 880),
        ("ക്ക്", 0, "", "Dat", SandhiBoundaryKind::Splittable, 880),
        ("ൾക്ക്", 0, "ൾ", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("ർക്ക്", 0, "ർ", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("ത്തിന്", 0, "ം", "Dat", SandhiBoundaryKind::Splittable, 860),
        ("ത്തിനു്", 0, "ം", "Dat", SandhiBoundaryKind::Splittable, 860),
        ("ത്തിനു", 0, "ം", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("മിന്", 0, "ം", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("മിനു്", 0, "ം", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("ിന്", 0, "്", "Dat", SandhiBoundaryKind::FusedAtomic, 880),
        ("ിനു്", 0, "്", "Dat", SandhiBoundaryKind::FusedAtomic, 880),
        ("ിനു", 0, "്", "Dat", SandhiBoundaryKind::FusedAtomic, 890),
        ("ലിന്", 0, "ൽ", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("റിന്", 0, "ർ", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("റിനു്", 0, "ർ", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("രിന്", 0, "ർ", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("ന്", 0, "ൻ", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("നു്", 0, "ൻ", "Dat", SandhiBoundaryKind::Splittable, 870),
        ("വിന്", 0, "", "Dat", SandhiBoundaryKind::Splittable, 880),
        // Genitive (`-യുടെ`, `-ന്റെ`, `-ഇന്റെ`, `ം -> ത്തിന്റെ/ത്തിൻ`, `-തൻ`)
        ("യുടെ", 0, "", "Gen", SandhiBoundaryKind::Splittable, 870),
        ("വുടെ", 0, "", "Gen", SandhiBoundaryKind::Splittable, 880),
        ("ത്തിന്റെ", 0, "ം", "Gen", SandhiBoundaryKind::Splittable, 860),
        ("ത്തിൻ", 0, "ം", "Gen", SandhiBoundaryKind::Splittable, 870),
        ("മിന്റെ", 0, "ം", "Gen", SandhiBoundaryKind::Splittable, 870),
        ("വിന്റെ", 0, "", "Gen", SandhiBoundaryKind::Splittable, 870),
        ("ിന്റെ", 0, "്", "Gen", SandhiBoundaryKind::FusedAtomic, 880),
        ("ിന്റെ", 0, "", "Gen", SandhiBoundaryKind::FusedAtomic, 890),
        ("ലിന്റെ", 0, "ൽ", "Gen", SandhiBoundaryKind::Splittable, 870),
        ("രിന്റെ", 0, "ർ", "Gen", SandhiBoundaryKind::Splittable, 870),
        ("ളിന്റെ", 0, "ൾ", "Gen", SandhiBoundaryKind::Splittable, 870),
        ("ന്റെ", 0, "ൻ", "Gen", SandhiBoundaryKind::Splittable, 870),
        ("ുടെ", 0, "്", "Gen", SandhiBoundaryKind::FusedAtomic, 890),
        ("ളുടെ", 0, "ൾ", "Gen", SandhiBoundaryKind::Splittable, 870),
        ("രുടെ", 0, "ർ", "Gen", SandhiBoundaryKind::Splittable, 870),
        ("തൻ", 0, "", "Gen", SandhiBoundaryKind::Splittable, 890),
        // Locative (`-ഇൽ`, `-യിൽ`, `-വിൽ`, `ം -> ത്തിൽ/ത്തേൽ/ത്തിങ്കൽ`, `ട് -> ട്ടിൽ/ട്ടിങ്കൽ`, `-അത്ത്`)
        ("യിൽ", 0, "", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("വിൽ", 0, "", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("ത്തിൽ", 0, "ം", "Loc", SandhiBoundaryKind::Splittable, 860),
        ("മിൽ", 0, "ം", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("ത്തേൽ", 0, "ം", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("ത്തിങ്കൽ", 0, "ം", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("ട്ടിൽ", 0, "ട്", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("ട്ടിങ്കൽ", 0, "ട്", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("ട്ടിങ്ങൽ", 0, "ട്", "Loc", SandhiBoundaryKind::Splittable, 880),
        ("റ്റിൽ", 0, "റ്", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("ിൽ", 0, "്", "Loc", SandhiBoundaryKind::FusedAtomic, 880),
        ("ലിൽ", 0, "ൽ", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("രിൽ", 0, "ർ", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("ളിൽ", 0, "ൾ", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("ണിൽ", 0, "ൺ", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("നിൽ", 0, "ൻ", "Loc", SandhiBoundaryKind::Splittable, 870),
        ("ത്ത്", 0, "്", "Loc", SandhiBoundaryKind::Splittable, 900),
        ("ളത്ത്", 0, "ൾ", "Loc", SandhiBoundaryKind::Splittable, 890),
        // Instrumental (`-ആൽ`, `-യാൽ`, `-കൊണ്ട്`, `-യെക്കൊണ്ട്`)
        ("യാൽ", 0, "", "Ins", SandhiBoundaryKind::Splittable, 880),
        ("ത്താൽ", 0, "ം", "Ins", SandhiBoundaryKind::Splittable, 870),
        ("ിനാൽ", 0, "്", "Ins", SandhiBoundaryKind::FusedAtomic, 880),
        ("കൊണ്ട്", 0, "", "Ins", SandhiBoundaryKind::Splittable, 880),
        ("യെക്കൊണ്ട്", 0, "", "Ins", SandhiBoundaryKind::Splittable, 870),
        ("ക്കൊണ്ട്", 0, "", "Ins", SandhiBoundaryKind::Splittable, 880),
        // Sociative (`-ഓട്`, `-യോട്`, `ം -> ത്തോട്/ത്തിനോട്`)
        ("യോട്", 0, "", "Com", SandhiBoundaryKind::Splittable, 880),
        ("ത്തോട്", 0, "ം", "Com", SandhiBoundaryKind::Splittable, 870),
        ("ത്തിനോട്", 0, "ം", "Com", SandhiBoundaryKind::Splittable, 870),
        ("മിനോട്", 0, "ം", "Com", SandhiBoundaryKind::Splittable, 870),
        ("ിനോട്", 0, "്", "Com", SandhiBoundaryKind::FusedAtomic, 880),
        ("ോട്", 0, "്", "Com", SandhiBoundaryKind::FusedAtomic, 890),
        // Ablative (`-ഇൽനിന്ന്`, `ം -> ത്തിൽനിന്ന്`)
        ("യിൽനിന്ന്", 0, "", "Abl", SandhiBoundaryKind::Splittable, 860),
        (
            "ത്തിൽനിന്ന്",
            0,
            "ം",
            "Abl",
            SandhiBoundaryKind::Splittable,
            850,
        ),
        (
            "ട്ടിൽനിന്ന്",
            0,
            "ട്",
            "Abl",
            SandhiBoundaryKind::Splittable,
            850,
        ),
        ("ിൽനിന്ന്", 0, "്", "Abl", SandhiBoundaryKind::FusedAtomic, 860),
        // Allative (`-ഇലേക്ക്`, `-ഇലോട്ട്`, `ം -> ത്തിലേക്ക്`, `ട് -> ട്ടിലേക്ക്/ട്ടിലേയ്ക്ക്/ട്ടിലോട്ട്`)
        ("യിലേക്ക്", 0, "", "All", SandhiBoundaryKind::Splittable, 860),
        ("യിലേയ്ക്ക്", 0, "", "All", SandhiBoundaryKind::Splittable, 860),
        (
            "ത്തിലേക്ക്",
            0,
            "ം",
            "All",
            SandhiBoundaryKind::Splittable,
            850,
        ),
        (
            "ത്തിലേയ്ക്ക്",
            0,
            "ം",
            "All",
            SandhiBoundaryKind::Splittable,
            850,
        ),
        (
            "ത്തിലോട്ട്",
            0,
            "ം",
            "All",
            SandhiBoundaryKind::Splittable,
            850,
        ),
        (
            "ട്ടിലേക്ക്",
            0,
            "ട്",
            "All",
            SandhiBoundaryKind::Splittable,
            850,
        ),
        (
            "ട്ടിലേയ്ക്ക്",
            0,
            "ട്",
            "All",
            SandhiBoundaryKind::Splittable,
            850,
        ),
        (
            "ട്ടിലോട്ട്",
            0,
            "ട്",
            "All",
            SandhiBoundaryKind::Splittable,
            860,
        ),
        ("ിലേക്ക്", 0, "്", "All", SandhiBoundaryKind::FusedAtomic, 870),
        ("ിലോട്ട്", 0, "്", "All", SandhiBoundaryKind::FusedAtomic, 870),
        // Perlative (`-ഇലൂടെ`, `-ഇൽക്കൂടെ`, `ം -> ത്തിലൂടെ`, `ട് -> ട്ടിൽക്കൂടെ`)
        ("യിലൂടെ", 0, "", "Per", SandhiBoundaryKind::Splittable, 860),
        ("ത്തിലൂടെ", 0, "ം", "Per", SandhiBoundaryKind::Splittable, 850),
        (
            "ട്ടിൽക്കൂടെ",
            0,
            "ട്",
            "Per",
            SandhiBoundaryKind::Splittable,
            850,
        ),
        ("ിലൂടെ", 0, "്", "Per", SandhiBoundaryKind::FusedAtomic, 870),
        ("ിൽക്കൂടെ", 0, "്", "Per", SandhiBoundaryKind::FusedAtomic, 870),
        // Vocative (`-യേ`, `-വേ`, `-േ`)
        ("യേ", 0, "", "Voc", SandhiBoundaryKind::Splittable, 920),
        ("വേ", 0, "", "Voc", SandhiBoundaryKind::Splittable, 920),
    ];

    for &(sfx, drop_c, rest, case_v, bkind, cost) in case_table {
        rules.push(
            SandhiAffixRule::new(30, sfx, MorphemeRole::Suffix, nominal, "ML_CASE")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(1)
                .with_boundary_kind(bkind)
                .with_feat("Case", case_v)
                .with_cost(cost),
        );
    }

    // 3. Malayalam nominal plurals (`ninfl/plural.fst`: Slot 20) & `-ക്കാരൻ/-ക്കാരി/-ക്കാർ` derivation (Slot 15).
    let plural_table: &[(&str, usize, &str, SandhiBoundaryKind, i64)] = &[
        ("ങ്ങൾ", 0, "ം", SandhiBoundaryKind::Splittable, 850),
        ("മുകൾ", 0, "ം", SandhiBoundaryKind::Splittable, 870),
        ("കൾ", 0, "", SandhiBoundaryKind::Splittable, 860),
        ("ക്കൾ", 0, "", SandhiBoundaryKind::Splittable, 870),
        ("ുകൾ", 0, "്", SandhiBoundaryKind::FusedAtomic, 860),
        ("ലുകൾ", 0, "ൽ", SandhiBoundaryKind::Splittable, 870),
        ("ളുകൾ", 0, "ൾ", SandhiBoundaryKind::Splittable, 870),
        ("ണുകൾ", 0, "ൺ", SandhiBoundaryKind::Splittable, 870),
        ("രുകൾ", 0, "ർ", SandhiBoundaryKind::Splittable, 870),
        ("റുകൾ", 0, "ർ", SandhiBoundaryKind::Splittable, 870),
        ("മാർ", 0, "", SandhiBoundaryKind::Splittable, 870),
        ("ന്മാർ", 0, "", SandhiBoundaryKind::Splittable, 870),
    ];
    for &(sfx, drop_c, rest, bkind, cost) in plural_table {
        rules.push(
            SandhiAffixRule::new(20, sfx, MorphemeRole::Suffix, nominal, "ML_PLURAL")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(1)
                .with_boundary_kind(bkind)
                .with_feat("Number", "Plur")
                .with_cost(cost),
        );
    }

    for &(sfx, drop_c, rest) in &[
        ("ക്കാരൻ", 0, "ം"),
        ("ക്കാരൻ", 0, ""),
        ("ക്കാരി", 0, "ം"),
        ("ക്കാരി", 0, ""),
        ("ക്കാർ", 0, "ം"),
        ("ക്കാർ", 0, ""),
        ("ുകാരൻ", 0, "്"),
        ("ുകാരി", 0, "്"),
        ("ുകാർ", 0, "്"),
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
            SandhiAffixRule::new(15, sfx, MorphemeRole::Suffix, nominal, "ML_DERIV_AGENT")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(bkind)
                .with_cost(900),
        );
    }

    // 4. Malayalam verbal inflections (`vinfl/` tenses, aspects, moods, converbs, negation, verbal nouns: Slot 25).
    // Note: citation verbs in `verbs.lex` end in `-ുക` (e.g. `കരയുക`, `പഠിക്കുക`, `ആടുക`).
    let verb_table: &[(&str, &str, &str, &str, i64)] = &[
        // Present & Future
        ("ുന്നു", "ുക", "Tense", "Pres", 850),
        ("ും", "ുക", "Tense", "Fut", 860),
        ("ുമോ", "ുക", "Mood", "Int", 870),
        // Past (`past-forms.fst` & `past.fst`)
        ("ിച്ചു", "ിക്കുക", "Tense", "Past", 850),
        ("ിച്ചു", "യ്ക്കുക", "Tense", "Past", 850),
        ("ത്തു", "ക്കുക", "Tense", "Past", 860),
        ("ക്കി", "ക്കുക", "Tense", "Past", 860),
        ("ഞ്ഞു", "യുക", "Tense", "Past", 850),
        ("ർന്നു", "രുക", "Tense", "Past", 850),
        ("ന്നു", "ലുക", "Tense", "Past", 860),
        ("ട്ടി", "ട്ടുക", "Tense", "Past", 850),
        ("ിട്ടു", "ിടുക", "Tense", "Past", 850),
        ("ുട്ടു", "ുടുക", "Tense", "Past", 850),
        ("െട്ടു", "െടുക", "Tense", "Past", 850),
        ("യ്തു", "യ്യുക", "Tense", "Past", 850),
        ("ങ്ങി", "ങ്ങുക", "Tense", "Past", 850),
        ("ഞ്ഞി", "ഞ്ഞുക", "Tense", "Past", 850),
        ("ണ്ണി", "ണ്ണുക", "Tense", "Past", 850),
        ("ന്നി", "ന്നുക", "Tense", "Past", 850),
        ("ർത്തു", "ർക്കുക", "Tense", "Past", 850),
        ("ർത്തി", "ർത്തുക", "Tense", "Past", 850),
        ("ട്ടു", "ൾക്കുക", "Tense", "Past", 850),
        ("ി", "ുക", "Tense", "Past", 870),
        // Converbs & Relative participles & Aspects
        ("ാൻ", "ുക", "VerbForm", "Inf", 860),
        ("ുവാൻ", "ുക", "VerbForm", "Inf", 860),
        ("ിച്ച", "ിക്കുക", "VerbForm", "Part", 870),
        ("ിക്കുന്ന", "ിക്കുക", "VerbForm", "Part", 860),
        ("ുന്ന", "ുക", "VerbForm", "Part", 860),
        ("ിയ", "ുക", "VerbForm", "Part", 870),
        ("ിച്ച്", "ിക്കുക", "VerbForm", "Conv", 860),
        ("ഞ്ഞ്", "യുക", "VerbForm", "Conv", 860),
        ("ർന്ന്", "രുക", "VerbForm", "Conv", 860),
        ("ന്ന്", "ലുക", "VerbForm", "Conv", 860),
        ("ിച്ചുകൊണ്ടിരിക്കുന്നു", "ിക്കുക", "Aspect", "Iter", 840),
        ("ിച്ചുകൊണ്ടിരിക്കും", "ിക്കുക", "Aspect", "Iter", 840),
        ("ിച്ചുകൊണ്ടിരുന്നു", "ിക്കുക", "Aspect", "Iter", 840),
        ("ിച്ചുകൊണ്ടിരിക്കുക", "ിക്കുക", "Aspect", "Iter", 840),
        ("ിക്കൊണ്ടിരിക്കുന്നു", "ുക", "Aspect", "Iter", 840),
        ("ിക്കൊണ്ടിരിക്കും", "ുക", "Aspect", "Iter", 840),
        ("ിക്കൊണ്ടിരുന്നു", "ുക", "Aspect", "Iter", 840),
        ("ിക്കൊണ്ടിരിക്കുക", "ുക", "Aspect", "Iter", 840),
        ("ിക്കൊണ്ടേയിരുന്നു", "ുക", "Aspect", "Iter", 840),
        ("ാറുണ്ട്", "ുക", "Aspect", "Hab", 850),
        ("ാറില്ല", "ുക", "Polarity", "Neg", 850),
        ("ിട്ടുണ്ട്", "ുക", "Aspect", "Perf", 850),
        ("ിട്ടില്ല", "ുക", "Polarity", "Neg", 850),
        ("ിച്ചിട്ടുണ്ട്", "ിക്കുക", "Aspect", "Perf", 850),
        ("ിച്ചിട്ടില്ല", "ിക്കുക", "Polarity", "Neg", 850),
        ("ിച്ചിരുന്നു", "ിക്കുക", "Aspect", "Perf", 850),
        ("ിരുന്നു", "ുക", "Aspect", "Perf", 850),
        ("ന്നിരുന്നു", "ക്കുക", "Aspect", "Perf", 850),
        ("ന്നിട്ട്", "രുക", "Aspect", "Perf", 850),
        ("ന്നിട്ടില്ല", "രുക", "Polarity", "Neg", 850),
        ("ന്നിരിക്കുന്നു", "രുക", "Aspect", "Perf", 850),
        // Causative (`vinfl/voices/causative.fst`: `-ിക്കുക -> -ിപ്പിക്കുക/-ിപ്പിച്ചു/-ിപ്പിക്കും`)
        ("ിപ്പിക്കുക", "ിക്കുക", "Voice", "Cau", 835),
        ("ിപ്പിച്ചു", "ിക്കുക", "Voice", "Cau", 835),
        ("ിപ്പിക്കും", "ിക്കുക", "Voice", "Cau", 835),
        ("ിപ്പിക്കാതെ", "ിക്കുക", "Voice", "Cau", 835),
        ("ിപ്പിച്ചുകൊണ്ടിരുന്നു", "ിക്കുക", "Voice", "Cau", 825),
        ("ിപ്പിച്ചുകൊണ്ടിരിക്കുന്നു", "ിക്കുക", "Voice", "Cau", 825),
        ("ിപ്പിച്ചുകൊണ്ടിരിക്കും", "ിക്കുക", "Voice", "Cau", 825),
        // 14 Moods (`vinfl/moods/*.fst`)
        ("ണം", "ുക", "Mood", "Nec", 860),
        ("േണം", "ുക", "Mood", "Nec", 870),
        ("വേണം", "ുക", "Mood", "Nec", 860),
        ("േണ്ടതാണ്", "ുക", "Mood", "Nec", 860),
        ("േണ്ടതായിരുന്നു", "ുക", "Mood", "Des", 850),
        ("ണമായിരുന്നു", "ുക", "Mood", "Des", 850),
        ("േണ്ടായിരുന്നു", "ുക", "Mood", "Des", 850),
        ("ട്ടെ", "ുക", "Mood", "Opt", 860),
        ("ാം", "ുക", "Mood", "Prm", 860),
        ("ൂ", "ുക", "Mood", "Imp", 870),
        ("ുവിൻ", "ുക", "Mood", "Imp", 860),
        ("ുമേ", "ുക", "Mood", "Mon", 860),
        ("ാവുന്നതേ", "ുക", "Mood", "Abil", 850),
        ("ണേ", "ുക", "Mood", "Prec", 870),
        ("േണമേ", "ുക", "Mood", "Prec", 860),
        ("രുതേ", "ുക", "Mood", "Prec", 850),
        ("ിയല്ലോ", "ുക", "Mood", "Sat", 850),
        ("ിയാൽ", "ുക", "Mood", "Cnd", 860),
        ("ിച്ചാൽ", "ിക്കുക", "Mood", "Cnd", 850),
        ("ന്നാൽ", "ക്കുക", "Mood", "Cnd", 850),
        ("ിയാലും", "ുക", "Mood", "Conc", 860),
        ("ിച്ചാലും", "ിക്കുക", "Mood", "Conc", 850),
        ("ന്നാലും", "ക്കുക", "Mood", "Conc", 850),
        ("ിയേനെ", "ുക", "Mood", "Irr", 860),
        ("ിച്ചേനെ", "ിക്കുക", "Mood", "Irr", 850),
        ("ന്നേനെ", "രുക", "Mood", "Irr", 850),
        // Verb Negation (`phon/verb-negation.fst`: `-ുകയില്ല`, `-യില്ല`, `-ില്ല`, `-ിയില്ല`, `-ത്തില്ല`, `-ുകേല`, `-ൂല`, `-ാത്ത`, `-ാതെ`, `-ാഞ്ഞ`)
        ("ുകയില്ല", "ുക", "Polarity", "Neg", 850),
        ("ിയില്ല", "ുക", "Polarity", "Neg", 850),
        ("യില്ല", "ുക", "Polarity", "Neg", 860),
        ("ില്ല", "ുക", "Polarity", "Neg", 860),
        ("ത്തില്ല", "ുക", "Polarity", "Neg", 860),
        ("ുകേല", "ുക", "Polarity", "Neg", 860),
        ("ൂല", "ുക", "Polarity", "Neg", 860),
        ("ാത്ത", "ുക", "Polarity", "Neg", 860),
        ("ാഞ്ഞ", "ുക", "Polarity", "Neg", 860),
        ("ാഞ്ഞിട്ട്", "ുക", "Polarity", "Neg", 850),
        ("ാതെ", "ുക", "Polarity", "Neg", 860),
        ("ാതിരിക്കുക", "ുക", "Polarity", "Neg", 850),
        ("ാതിരുന്നു", "ുക", "Polarity", "Neg", 850),
        ("ാതിരിക്കുന്നു", "ുക", "Polarity", "Neg", 850),
        // Passive (`vinfl/voices/passive.fst`) & Verbal Nouns (`deriv/noun-from-verb.fst`)
        ("പ്പെടുക", "ുക", "Voice", "Pass", 860),
        ("പ്പെട്ടു", "ുക", "Voice", "Pass", 860),
        ("പ്പെടുന്നു", "ുക", "Voice", "Pass", 860),
        ("പ്പെടും", "ുക", "Voice", "Pass", 860),
        ("ുന്നത്", "ുക", "VerbForm", "Vnoun", 860),
        ("ൽ", "ുക", "VerbForm", "Vnoun", 880),
        ("ച്ചിൽ", "യുക", "VerbForm", "Vnoun", 870),
    ];

    for &(sfx, restore_uka, fk, fv, cost) in verb_table {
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
            SandhiAffixRule::new(25, sfx, MorphemeRole::Suffix, CAT_ML_VERB, "ML_VINFL")
                .with_allomorph(0, restore_uka)
                .with_min_stem_chars(1)
                .with_boundary_kind(bkind)
                .with_feat(fk, fv)
                .with_cost(cost),
        );
    }

    rules
}

pub(crate) fn build_ml_sandhi_rules(_split_clitics: bool) -> Vec<SandhiRewriteRule> {
    let nominal_or_adj = CAT_ML_NOUN | CAT_ML_PROPN | CAT_ML_ADJ | CAT_ML_SANSKRIT;
    let mut rules = Vec::with_capacity(28);

    // 1. Malayalam hard-consonant gemination across Noun/Adj + Noun compounds (`phon/consonant-consonant.fst`,
    //    `phon/vowelsign-consonant.fst`, `phon/chillu-consonant.fst`: `നീലത്താമര -> നീല + താമര`,
    //    `ആൽത്തറ -> ആൽ + തറ`, `മലർപ്പൊടി -> മലർ + പൊടി`, `പാൽക്കടൽ -> പാൽ + കടൽ`).
    for &(pat, r_init) in &[
        ("ക്ക", "ക"),
        ("ച്ച", "ച"),
        ("ത്ത", "ത"),
        ("പ്പ", "പ"),
        ("ശ്ശ", "ശ"),
    ] {
        rules.push(
            SandhiRewriteRule::new(
                pat,
                2,
                "",
                r_init,
                SandhiBoundaryKind::Splittable,
                "ML_PHON_GEMINATE_COMPOUND",
            )
            .with_split_in_clitic_mode(false)
            .with_category_masks(nominal_or_adj, nominal_or_adj)
            .with_min_chars(2, 2)
            .with_cost(2_600),
        );
    }

    // 2. Serial converb + finite verb compounds (`ഓടിക്കയറി -> ഓടുക + കയറുക`, `കൂടിച്ചേരും -> കൂടുക + ചേരുക`,
    //    `ഓടിത്തളർന്നു -> ഓടുക + തളരുക`, `പോയിവരും -> പോകുക + വരുക`).
    for &(pat, r_init) in &[("ിക്ക", "ക"), ("ിച്ച", "ച"), ("ിത്ത", "ത"), ("ിപ്പ", "പ")]
    {
        rules.push(
            SandhiRewriteRule::new(
                pat,
                3,
                "ുക",
                r_init,
                SandhiBoundaryKind::Splittable,
                "ML_SERIAL_VERB_CONVERB",
            )
            .with_split_in_clitic_mode(false)
            .with_category_masks(CAT_ML_VERB, CAT_ML_VERB)
            .with_min_chars(2, 2)
            .with_cost(2_700),
        );
    }

    // 3. Sanskritic savarṇa vowel elongation in Malayalam compounds (`നതാംഗി -> നത + അംഗി`).
    rules.push(
        SandhiRewriteRule::new(
            "ാ",
            1,
            "",
            "അ",
            SandhiBoundaryKind::FusedAtomic,
            "ML_SANSKRIT_SAVARNA_AA",
        )
        .with_split_in_clitic_mode(false)
        .with_category_masks(CAT_ML_SANSKRIT | CAT_ML_NOUN, CAT_ML_SANSKRIT | CAT_ML_NOUN)
        .with_min_chars(2, 2)
        .with_cost(3_400),
    );

    rules
}
