//! Telugu (`te`) private lexical tables: `TE_STOP_WORDS` (`46`), `te_like_num` (supporting both
//! decomposed `\u{0C46}\u{0C56}` and NFC `\u{0C48}` Telugu AI spellings), Dravidian reverse-sandhi
//! rules (*atva/itva/utva* vowel elision, *yaḍāgama* glide, *gasaḍadavādēśa / saraḷādēśa* voicing),
//! and postpositional agglutinative suffixes.

use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;

use crate::engines::affix_fst::{
    MorphemeRole, PhonologicalSuffixGuesser, SandhiAffixRule, SandhiBoundaryKind,
    SandhiRewriteRule, StaticExceptionPiece, StaticWordException, SuffixEndingGuesserRule,
};

// DD:DQ-100 — Provide Telugu irregular oblique/plural paradigms, 3 Dravidian sandhi rules, and suffix tables.
// DD:DQ-101 — Keep internal *_lex.rs symbols pub(crate)/private and support decomposed/NFC Telugu numerals.

pub(crate) const CAT_TE_NOUN: u32 = 1 << 0;
pub(crate) const CAT_TE_VERB: u32 = 1 << 1;
pub(crate) const CAT_TE_INDECL: u32 = 1 << 2;
pub(crate) const CAT_TE_PRON: u32 = 1 << 3;
pub(crate) const CAT_TE_NUM: u32 = 1 << 4;
pub(crate) const CAT_TE_ADJ: u32 = 1 << 5;
pub(crate) const CAT_TE_BOUND_OBL: u32 = 1 << 6;
pub(crate) const CAT_TE_COMPLETE: u32 = 1 << 7;

/// Canonical `spaCy` (`MIT`) Telugu stop-word list (`46` sorted unique entries).
pub const TE_STOP_WORDS: &[&str] = &[
    "అందరూ",
    "అందుబాటులో",
    "అడగండి",
    "అడగడం",
    "అడ్డంగా",
    "అనుగుణంగా",
    "అనుమతించు",
    "అనుమతిస్తుంది",
    "అయితే",
    "ఇప్పటికే",
    "ఉన్నారు",
    "ఎక్కడైనా",
    "ఎప్పుడు",
    "ఎవరైనా",
    "ఎవరో",
    "ఏ",
    "ఏదైనా",
    "ఏమైనప్పటికి",
    "ఒక",
    "ఒకరు",
    "కనిపిస్తాయి",
    "కాదు",
    "కూడా",
    "గా",
    "గురించి",
    "చుట్టూ",
    "చేయగలిగింది",
    "తగిన",
    "తర్వాత",
    "దాదాపు",
    "దూరంగా",
    "నిజంగా",
    "పై",
    "ప్రకారం",
    "ప్రక్కన",
    "మధ్య",
    "మరియు",
    "మరొక",
    "మళ్ళీ",
    "మాత్రమే",
    "మెచ్చుకో",
    "వద్ద",
    "వెంట",
    "వేరుగా",
    "వ్యతిరేకంగా",
    "సంబంధం",
];

// Sorted canonical NFC Telugu numeral words (all 34 spaCy entries normalized to NFC + standard numerals).
const TE_NFC_NUM_WORDS: &[&str] = &[
    "అరవై",
    "ఆరు",
    "ఇరవై",
    "ఎనభై",
    "ఎనిమిది",
    "ఏడు",
    "ఐదు",
    "ఒక",
    "ఒకటి",
    "కోటి",
    "డెబ్బై",
    "తొంబై",
    "తొమ్మిది",
    "నలభై",
    "నాలుగు",
    "నూరు",
    "పందొమ్మిది",
    "పదకొండు",
    "పదమూడు",
    "పదహారు",
    "పది",
    "పదిహేడు",
    "పదిహేను",
    "పద్దెనిమిది",
    "పద్నాలుగు",
    "పన్నెండు",
    "బిలియన్",
    "మిలియన్",
    "ముప్పై",
    "మూడు",
    "యాభై",
    "రెండు",
    "లక్ష",
    "వంద",
    "వెయ్యి",
    "శతకోటి",
    "శూన్యం",
    "సున్నా",
];

const fn is_te_digit(ch: char) -> bool {
    ch.is_ascii_digit() || matches!(ch, '\u{0C66}'..='\u{0C6F}')
}

fn is_te_digit_seq(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_te_digit)
}

fn normalize_te_ai_vowel(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\u{0C46}' && chars.peek() == Some(&'\u{0C56}') {
            let _ = chars.next();
            out.push('\u{0C48}');
        } else {
            out.push(ch);
        }
    }
    out
}

/// Evaluates whether `text` resembles a Telugu numeral (`LIKE_NUM`), supporting ASCII digits,
/// Telugu digits (`౦`–`౯`), fractions, and both decomposed (`"ఇరవై"`) and NFC (`"ఇరవై"`)
/// Telugu numeral words.
#[must_use]
pub fn te_like_num(text: &str) -> bool {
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
        if is_te_digit_seq(&n_clean) && is_te_digit_seq(&d_clean) {
            return true;
        }
    }
    let compact: String = stripped.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_te_digit_seq(&compact) {
        return true;
    }
    let nfc = normalize_te_ai_vowel(&compact);
    TE_NFC_NUM_WORDS.binary_search(&nfc.as_str()).is_ok()
}

pub(crate) fn parse_te_pos_code(code: &str) -> Option<Pos> {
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

macro_rules! te_abbrev_exc {
    ($s:literal) => {
        StaticWordException::unit(
            $s,
            &[StaticExceptionPiece::new($s, MorphemeRole::Stem).with_lemma($s)],
            false,
            "TE_ABBREV",
        )
    };
}

const TE_EXCEPTIONS: &[StaticWordException] = &[
    te_abbrev_exc!("యూ.కె."),
    te_abbrev_exc!("యు.కె."),
    te_abbrev_exc!("యు.ఎస్."),
    te_abbrev_exc!("డా."),
    te_abbrev_exc!("శ్రీ."),
    te_abbrev_exc!("రూ."),
    te_abbrev_exc!("కి.మీ."),
    te_abbrev_exc!("సెం.మీ."),
    te_abbrev_exc!("పి.హెచ్.డి."),
];

pub(crate) fn build_te_exceptions() -> Vec<StaticWordException> {
    TE_EXCEPTIONS.to_vec()
}

pub(crate) fn build_te_affix_rules(split_clitics: bool) -> Vec<SandhiAffixRule> {
    let clitic_role = if split_clitics {
        MorphemeRole::Enclitic
    } else {
        MorphemeRole::Suffix
    };
    let nominal = CAT_TE_NOUN | CAT_TE_PRON | CAT_TE_NUM | CAT_TE_ADJ | CAT_TE_BOUND_OBL;
    let any_host = nominal | CAT_TE_VERB | CAT_TE_INDECL | CAT_TE_COMPLETE;
    let mut rules = Vec::with_capacity(110);

    // 1. Discourse clitics (`-కూడా`, `-ఏ` / `-యే` / `-నే`, `-ఆ` / `-యా`, `-ఓ` / `-యో`: Slot 50).
    let clitics: &[(&str, usize, &str, &str, SandhiBoundaryKind, i64)] = &[
        ("కూడా", 0, "", "కూడా", SandhiBoundaryKind::Splittable, 920),
        ("యే", 0, "", "ఏ", SandhiBoundaryKind::Splittable, 930),
        ("నే", 0, "", "ఏ", SandhiBoundaryKind::Splittable, 950),
        ("యా", 0, "", "ఆ", SandhiBoundaryKind::Splittable, 940),
        ("యో", 0, "", "ఓ", SandhiBoundaryKind::Splittable, 940),
        // Vowel-elision clitics (*utva/itva/atva sandhi*: `రాముడు + ఏ -> రాముడే`, `ఇల్లు + ఏ -> ఇల్లే`, `అమ్మ + ఏ -> అమ్మే`)
        ("ే", 0, "ు", "ఏ", SandhiBoundaryKind::FusedAtomic, 980),
        ("ే", 0, "ి", "ఏ", SandhiBoundaryKind::FusedAtomic, 980),
        ("ే", 0, "", "ఏ", SandhiBoundaryKind::FusedAtomic, 990),
        ("ో", 0, "ు", "ఓ", SandhiBoundaryKind::FusedAtomic, 990),
        ("ో", 0, "ి", "ఓ", SandhiBoundaryKind::FusedAtomic, 990),
    ];
    for &(sfx, drop_c, rest, canon, bkind, cost) in clitics {
        rules.push(
            SandhiAffixRule::new(50, sfx, clitic_role, any_host, "TE_CLITIC")
                .with_allow_same_slot(true)
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(bkind)
                .with_canonical_lemma(canon)
                .with_feat("Clitic", canon)
                .with_cost(cost),
        );
    }

    // 2. Postpositional & case suffixes (Slot 30: `-లో`, `-కు`/`-కి`, `-ను`/`-ని`, `-తో`, `-వల్ల`, `-నుండి`, `-యొక్క`, `-పై`, `-పైకి`, `-కోసం`, `-గురించి`).
    let case_table: &[(&str, usize, &str, &str, i64)] = &[
        ("లో", 0, "", "Loc", 860),
        ("లోపల", 0, "", "Loc", 860),
        ("లోకి", 0, "", "All", 860),
        ("కు", 0, "", "Dat", 860),
        ("కి", 0, "", "Dat", 860),
        ("ను", 0, "", "Acc", 870),
        ("ని", 0, "", "Acc", 870),
        ("తో", 0, "", "Com", 860),
        ("వల్ల", 0, "", "Cau", 860),
        ("నుండి", 0, "", "Abl", 850),
        ("నుంచి", 0, "", "Abl", 850),
        ("యొక్క", 0, "", "Gen", 860),
        ("పైకి", 0, "", "All", 860),
        ("పై", 0, "", "Loc", 870),
        ("మీద", 0, "", "Loc", 860),
        ("కోసం", 0, "", "Ben", 860),
        ("గురించి", 0, "", "Top", 860),
        ("వరకు", 0, "", "Ter", 860),
        // Combined plural-oblique `-ల-` + case (`పుస్తకాలను`, `రోబోట్లను`, `తయారీదారులపైకి`, `దేశాలలో`)
        ("లను", 0, "", "Acc", 840),
        ("లను", 0, "ు", "Acc", 850),
        ("లకు", 0, "", "Dat", 840),
        ("లకు", 0, "ు", "Dat", 850),
        ("లలో", 0, "", "Loc", 840),
        ("లలో", 0, "ు", "Loc", 850),
        ("లతో", 0, "", "Com", 840),
        ("లపైకి", 0, "", "All", 840),
        ("లపై", 0, "", "Loc", 850),
    ];
    for &(sfx, drop_c, rest, case_v, cost) in case_table {
        rules.push(
            SandhiAffixRule::new(30, sfx, MorphemeRole::Suffix, nominal, "TE_CASE")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(SandhiBoundaryKind::Splittable)
                .with_feat("Case", case_v)
                .with_cost(cost),
        );
    }

    // 3. Plural & plural-oblique suffixes (Slot 20: `-లు`, `-ాలు -> -ము/-ం`, `-ళ్ళు`, `-ల`).
    let plurals: &[(&str, usize, &str, SandhiBoundaryKind, i64)] = &[
        ("ాలు", 0, "ము", SandhiBoundaryKind::FusedAtomic, 845),
        ("ాలు", 0, "ం", SandhiBoundaryKind::FusedAtomic, 850),
        ("లు", 0, "", SandhiBoundaryKind::Splittable, 850),
        ("లు", 0, "ు", SandhiBoundaryKind::Splittable, 880),
        ("ళ్ళు", 0, "డి", SandhiBoundaryKind::Splittable, 860),
        ("ళ్ళు", 0, "డు", SandhiBoundaryKind::Splittable, 860),
        ("ళ్ళు", 0, "లు", SandhiBoundaryKind::Splittable, 860),
        ("ల", 0, "", SandhiBoundaryKind::Splittable, 890),
    ];
    for &(sfx, drop_c, rest, bkind, cost) in plurals {
        rules.push(
            SandhiAffixRule::new(20, sfx, MorphemeRole::Suffix, nominal, "TE_PLURAL")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(bkind)
                .with_feat("Number", "Plur")
                .with_cost(cost),
        );
    }

    // 4. Telugu verbal inflections (Slot 25: citation verbs in Telugu end in `-చు` / `-యు` / `-డు` / `-గు` / `-ను` / `-వు` / `-లు`).
    let verbs: &[(&str, usize, &str, &str, &str, i64)] = &[
        ("ుతున్నాను", 0, "ు", "Tense", "Pres", 845),
        ("ుతున్నాడు", 0, "ు", "Tense", "Pres", 845),
        ("ుతున్నది", 0, "ు", "Tense", "Pres", 845),
        ("ుతుంది", 0, "ు", "Tense", "Pres", 845),
        ("ుతున్నారు", 0, "ు", "Tense", "Pres", 845),
        ("ుతున్నాయి", 0, "ు", "Tense", "Pres", 845),
        ("తున్నాను", 0, "", "Tense", "Pres", 855),
        ("తున్నాడు", 0, "", "Tense", "Pres", 855),
        ("తున్నది", 0, "", "Tense", "Pres", 855),
        ("తుంది", 0, "", "Tense", "Pres", 855),
        ("తున్నారు", 0, "", "Tense", "Pres", 855),
        ("తున్నాయి", 0, "", "Tense", "Pres", 855),
        ("ిస్తాను", 0, "ించు", "Tense", "Fut", 845),
        ("ిస్తాడు", 0, "ించు", "Tense", "Fut", 845),
        ("ిస్తారు", 0, "ించు", "Tense", "Fut", 845),
        ("ిస్తాయి", 0, "ించు", "Tense", "Fut", 845),
        ("ించారు", 0, "ించు", "Tense", "Past", 845),
        ("ించింది", 0, "ించు", "Tense", "Past", 845),
        ("తాను", 0, "", "Tense", "Fut", 860),
        ("తాడు", 0, "", "Tense", "Fut", 860),
        ("తారు", 0, "", "Tense", "Fut", 860),
        ("తాయి", 0, "", "Tense", "Fut", 860),
        ("ాను", 0, "ు", "Tense", "Past", 870),
        ("ాడు", 0, "ు", "Tense", "Past", 870),
        ("ారు", 0, "ు", "Tense", "Past", 870),
        ("ింది", 0, "ు", "Tense", "Past", 870),
        ("ాయి", 0, "ు", "Tense", "Past", 870),
        ("డానికి", 0, "", "VerbForm", "Inf", 860),
        ("టానికి", 0, "", "VerbForm", "Inf", 860),
        ("డం", 0, "", "VerbForm", "Vnoun", 870),
        ("టం", 0, "", "VerbForm", "Vnoun", 870),
        ("లేదు", 0, "", "Polarity", "Neg", 860),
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
            SandhiAffixRule::new(25, sfx, MorphemeRole::Suffix, CAT_TE_VERB, "TE_VERB_INFL")
                .with_allomorph(drop_c, rest)
                .with_min_stem_chars(2)
                .with_boundary_kind(bkind)
                .with_feat(fk, fv)
                .with_cost(cost),
        );
    }

    rules
}

pub(crate) fn build_te_sandhi_rules(_split_clitics: bool) -> Vec<SandhiRewriteRule> {
    let nominal = CAT_TE_NOUN | CAT_TE_ADJ | CAT_TE_PRON;
    let mut rules = Vec::with_capacity(20);

    // 1. Gasaḍadavādēśa / Saraḷādēśa initial voicing sandhi across compounds (`తల్లిదండ్రులు -> తల్లి + తండ్రులు`, `అక్కచెల్లెళ్ళు`).
    for &(pat, r_unvoiced) in &[("గ", "క"), ("ద", "త"), ("డ", "ట"), ("బ", "ప"), ("వ", "ప")]
    {
        rules.push(
            SandhiRewriteRule::new(
                pat,
                0,
                "",
                r_unvoiced,
                SandhiBoundaryKind::Splittable,
                "TE_GASADADAVADESA",
            )
            .with_split_in_clitic_mode(false)
            .with_category_masks(nominal, nominal)
            .with_min_chars(2, 2)
            .with_cost(2_850),
        );
    }

    // 2. Yaḍāgama glide insertion across vowel hiatus (`మాయూరు -> మా + ఊరు`).
    for &(pat, r_vowel) in &[
        ("యా", "ఆ"),
        ("యి", "ఇ"),
        ("యీ", "ఈ"),
        ("యు", "ఉ"),
        ("యూ", "ఊ"),
        ("యె", "ఎ"),
        ("యే", "ఏ"),
        ("యొ", "ఒ"),
        ("యో", "ఓ"),
    ] {
        rules.push(
            SandhiRewriteRule::new(
                pat,
                0,
                "",
                r_vowel,
                SandhiBoundaryKind::Splittable,
                "TE_YADAGAMA",
            )
            .with_split_in_clitic_mode(false)
            .with_category_masks(nominal, nominal)
            .with_min_chars(2, 2)
            .with_cost(2_900),
        );
    }

    rules
}

pub(crate) fn build_te_oov_guesser() -> Arc<PhonologicalSuffixGuesser> {
    let rules = vec![
        SuffixEndingGuesserRule::exact_suffix("ు", 2, CAT_TE_NOUN | CAT_TE_VERB, "TE_GUESS_U")
            .with_upos(Pos::Noun)
            .with_cost_penalty(26_000),
        SuffixEndingGuesserRule::exact_suffix("ి", 2, CAT_TE_NOUN, "TE_GUESS_I")
            .with_upos(Pos::Noun)
            .with_cost_penalty(26_000),
        SuffixEndingGuesserRule::exact_suffix("ం", 2, CAT_TE_NOUN, "TE_GUESS_M")
            .with_upos(Pos::Noun)
            .with_cost_penalty(26_000),
        SuffixEndingGuesserRule::exact_suffix("్", 3, CAT_TE_NOUN, "TE_GUESS_LOAN_VIRAMA")
            .with_upos(Pos::Noun)
            .with_cost_penalty(26_500),
        SuffixEndingGuesserRule::inherent_consonant_range(
            0x0C15,
            0x0C39,
            2,
            CAT_TE_NOUN,
            "TE_GUESS_A_BASE",
        )
        .with_upos(Pos::Noun)
        .with_cost_penalty(26_500),
    ];
    Arc::new(PhonologicalSuffixGuesser::new(rules))
}
