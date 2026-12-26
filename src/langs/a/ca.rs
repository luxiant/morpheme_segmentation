//! Catalan (`ca`) Archetype A rule-pack language specification.
//!
//! Provides static Catalan elision, enclitic pronoun, and `l·l` geminate-safe punctuation
//! rules, contraction exceptions, stop words, and `LIKE_NUM` predicates aligned with
//! `spacy.lang.ca.Catalan`.

use std::sync::Arc;

use spacy_core::lex_attrs;
use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;
use spacy_language::defaults::char_classes::{
    alpha, alpha_lower, alpha_upper, concat_quotes, currency, list_currency, list_ellipses,
    list_icons, list_punct, list_quotes, list_units, merge_chars, punct,
};

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};

// DD:DQ-20 — Compile offline-extracted Catalan (ca) rules as deterministic static Rust tables.
// DD:DQ-21 — Preserve Catalan enclitic pronoun and filtered-unit regex semantics on fancy-regex.
// DD:DQ-23 — Assemble Catalan LanguageDefaults and LanguageSpec via RulePackSpec::into_defaults.

const ELISION: &str = "'’";

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("'l", &[StaticExceptionToken::orth("'l")]),
    StaticExceptionRule::new("'ls", &[StaticExceptionToken::orth("'ls")]),
    StaticExceptionRule::new("'m", &[StaticExceptionToken::orth("'m")]),
    StaticExceptionRule::new("'n", &[StaticExceptionToken::orth("'n")]),
    StaticExceptionRule::new("'ns", &[StaticExceptionToken::orth("'ns")]),
    StaticExceptionRule::new("'s", &[StaticExceptionToken::orth("'s")]),
    StaticExceptionRule::new("'t", &[StaticExceptionToken::orth("'t")]),
    StaticExceptionRule::new(
        "10a.m.",
        &[
            StaticExceptionToken::orth("10"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "10am",
        &[
            StaticExceptionToken::orth("10"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "10p.m.",
        &[
            StaticExceptionToken::orth("10"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "10pm",
        &[
            StaticExceptionToken::orth("10"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "11a.m.",
        &[
            StaticExceptionToken::orth("11"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "11am",
        &[
            StaticExceptionToken::orth("11"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "11p.m.",
        &[
            StaticExceptionToken::orth("11"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "11pm",
        &[
            StaticExceptionToken::orth("11"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "12a.m.",
        &[
            StaticExceptionToken::orth("12"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "12am",
        &[
            StaticExceptionToken::orth("12"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "12m.",
        &[
            StaticExceptionToken::orth("12"),
            StaticExceptionToken::with_norm("m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "12p.m.",
        &[
            StaticExceptionToken::orth("12"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "12pm",
        &[
            StaticExceptionToken::orth("12"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "1a.m.",
        &[
            StaticExceptionToken::orth("1"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "1am",
        &[
            StaticExceptionToken::orth("1"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "1p.m.",
        &[
            StaticExceptionToken::orth("1"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "1pm",
        &[
            StaticExceptionToken::orth("1"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "2a.m.",
        &[
            StaticExceptionToken::orth("2"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "2am",
        &[
            StaticExceptionToken::orth("2"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "2p.m.",
        &[
            StaticExceptionToken::orth("2"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "2pm",
        &[
            StaticExceptionToken::orth("2"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "3a.m.",
        &[
            StaticExceptionToken::orth("3"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "3am",
        &[
            StaticExceptionToken::orth("3"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "3p.m.",
        &[
            StaticExceptionToken::orth("3"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "3pm",
        &[
            StaticExceptionToken::orth("3"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "4a.m.",
        &[
            StaticExceptionToken::orth("4"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "4am",
        &[
            StaticExceptionToken::orth("4"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "4p.m.",
        &[
            StaticExceptionToken::orth("4"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "4pm",
        &[
            StaticExceptionToken::orth("4"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "5a.m.",
        &[
            StaticExceptionToken::orth("5"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "5am",
        &[
            StaticExceptionToken::orth("5"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "5p.m.",
        &[
            StaticExceptionToken::orth("5"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "5pm",
        &[
            StaticExceptionToken::orth("5"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "6a.m.",
        &[
            StaticExceptionToken::orth("6"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "6am",
        &[
            StaticExceptionToken::orth("6"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "6p.m.",
        &[
            StaticExceptionToken::orth("6"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "6pm",
        &[
            StaticExceptionToken::orth("6"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "7a.m.",
        &[
            StaticExceptionToken::orth("7"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "7am",
        &[
            StaticExceptionToken::orth("7"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "7p.m.",
        &[
            StaticExceptionToken::orth("7"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "7pm",
        &[
            StaticExceptionToken::orth("7"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "8a.m.",
        &[
            StaticExceptionToken::orth("8"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "8am",
        &[
            StaticExceptionToken::orth("8"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "8p.m.",
        &[
            StaticExceptionToken::orth("8"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "8pm",
        &[
            StaticExceptionToken::orth("8"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "9a.m.",
        &[
            StaticExceptionToken::orth("9"),
            StaticExceptionToken::with_norm("a.m.", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "9am",
        &[
            StaticExceptionToken::orth("9"),
            StaticExceptionToken::with_norm("am", "a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "9p.m.",
        &[
            StaticExceptionToken::orth("9"),
            StaticExceptionToken::with_norm("p.m.", "p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "9pm",
        &[
            StaticExceptionToken::orth("9"),
            StaticExceptionToken::with_norm("pm", "p.m."),
        ],
    ),
    StaticExceptionRule::new("Dr.", &[StaticExceptionToken::with_norm("Dr.", "doctor")]),
    StaticExceptionRule::new(
        "Dra.",
        &[StaticExceptionToken::with_norm("Dra.", "doctora")],
    ),
    StaticExceptionRule::new("Sr.", &[StaticExceptionToken::with_norm("Sr.", "senyor")]),
    StaticExceptionRule::new(
        "Sra.",
        &[StaticExceptionToken::with_norm("Sra.", "senyora")],
    ),
    StaticExceptionRule::new(
        "Srta.",
        &[StaticExceptionToken::with_norm("Srta.", "senyoreta")],
    ),
    StaticExceptionRule::new("St.", &[StaticExceptionToken::with_norm("St.", "sant")]),
    StaticExceptionRule::new("Sta.", &[StaticExceptionToken::with_norm("Sta.", "santa")]),
    StaticExceptionRule::new("abr.", &[StaticExceptionToken::with_norm("abr.", "abril")]),
    StaticExceptionRule::new(
        "al",
        &[
            StaticExceptionToken::orth("a"),
            StaticExceptionToken::with_norm("l", "el"),
        ],
    ),
    StaticExceptionRule::new(
        "als",
        &[
            StaticExceptionToken::orth("a"),
            StaticExceptionToken::with_norm("ls", "els"),
        ],
    ),
    StaticExceptionRule::new(
        "aprox.",
        &[StaticExceptionToken::with_norm("aprox.", "aproximadament")],
    ),
    StaticExceptionRule::new(
        "dec.",
        &[StaticExceptionToken::with_norm("dec.", "desembre")],
    ),
    StaticExceptionRule::new(
        "del",
        &[
            StaticExceptionToken::with_norm("d", "de"),
            StaticExceptionToken::orth("el"),
        ],
    ),
    StaticExceptionRule::new(
        "dels",
        &[
            StaticExceptionToken::with_norm("d", "de"),
            StaticExceptionToken::orth("els"),
        ],
    ),
    StaticExceptionRule::new("feb.", &[StaticExceptionToken::with_norm("feb.", "febrer")]),
    StaticExceptionRule::new("gen.", &[StaticExceptionToken::with_norm("gen.", "gener")]),
    StaticExceptionRule::new(
        "holahola",
        &[StaticExceptionToken::with_norm("holahola", "cocacola")],
    ),
    StaticExceptionRule::new("jul.", &[StaticExceptionToken::with_norm("jul.", "juliol")]),
    StaticExceptionRule::new(
        "nov.",
        &[StaticExceptionToken::with_norm("nov.", "novembre")],
    ),
    StaticExceptionRule::new("núm", &[StaticExceptionToken::with_norm("núm", "número")]),
    StaticExceptionRule::new(
        "oct.",
        &[StaticExceptionToken::with_norm("oct.", "octubre")],
    ),
    StaticExceptionRule::new(
        "p.ex.",
        &[StaticExceptionToken::with_norm("p.ex.", "per exemple")],
    ),
    StaticExceptionRule::new(
        "pel",
        &[
            StaticExceptionToken::with_norm("p", "per"),
            StaticExceptionToken::orth("el"),
        ],
    ),
    StaticExceptionRule::new(
        "pels",
        &[
            StaticExceptionToken::with_norm("p", "per"),
            StaticExceptionToken::orth("els"),
        ],
    ),
    StaticExceptionRule::new("pl.", &[StaticExceptionToken::with_norm("pl.", "plaça")]),
    StaticExceptionRule::new("pàg.", &[StaticExceptionToken::with_norm("pàg.", "pàgina")]),
    StaticExceptionRule::new(
        "set.",
        &[StaticExceptionToken::with_norm("set.", "setembre")],
    ),
    StaticExceptionRule::new("à.", &[StaticExceptionToken::orth("à.")]),
    StaticExceptionRule::new("è.", &[StaticExceptionToken::orth("è.")]),
    StaticExceptionRule::new("é.", &[StaticExceptionToken::orth("é.")]),
    StaticExceptionRule::new("í.", &[StaticExceptionToken::orth("í.")]),
    StaticExceptionRule::new("ò.", &[StaticExceptionToken::orth("ò.")]),
    StaticExceptionRule::new("ó.", &[StaticExceptionToken::orth("ó.")]),
    StaticExceptionRule::new("ú.", &[StaticExceptionToken::orth("ú.")]),
];

/// Catalan stop-word table.
const STOP_WORDS: &[&str] = &[
    "a",
    "abans",
    "ací",
    "ah",
    "així",
    "això",
    "al",
    "aleshores",
    "algun",
    "alguna",
    "algunes",
    "alguns",
    "alhora",
    "allà",
    "allí",
    "allò",
    "als",
    "altra",
    "altre",
    "altres",
    "amb",
    "ambdues",
    "ambdós",
    "anar",
    "ans",
    "apa",
    "aquell",
    "aquella",
    "aquelles",
    "aquells",
    "aquest",
    "aquesta",
    "aquestes",
    "aquests",
    "aquí",
    "baix",
    "bastant",
    "bé",
    "cada",
    "cadascuna",
    "cadascunes",
    "cadascuns",
    "cadascú",
    "com",
    "consegueixo",
    "conseguim",
    "conseguir",
    "consigueix",
    "consigueixen",
    "consigueixes",
    "contra",
    "d'un",
    "d'una",
    "d'unes",
    "d'uns",
    "dalt",
    "de",
    "del",
    "dels",
    "des",
    "després",
    "dins",
    "dintre",
    "donat",
    "doncs",
    "durant",
    "e",
    "eh",
    "el",
    "elles",
    "ells",
    "els",
    "em",
    "en",
    "encara",
    "ens",
    "entre",
    "era",
    "erem",
    "eren",
    "eres",
    "es",
    "esta",
    "estan",
    "estat",
    "estava",
    "estaven",
    "estem",
    "esteu",
    "estic",
    "està",
    "estàvem",
    "estàveu",
    "et",
    "etc",
    "ets",
    "fa",
    "faig",
    "fan",
    "fas",
    "fem",
    "fer",
    "feu",
    "fi",
    "fins",
    "fora",
    "gairebé",
    "ha",
    "han",
    "has",
    "haver",
    "havia",
    "he",
    "hem",
    "heu",
    "hi",
    "ho",
    "i",
    "igual",
    "iguals",
    "inclòs",
    "ja",
    "jo",
    "l'hi",
    "la",
    "les",
    "li",
    "li'n",
    "llarg",
    "llavors",
    "m'he",
    "ma",
    "mal",
    "malgrat",
    "mateix",
    "mateixa",
    "mateixes",
    "mateixos",
    "me",
    "mentre",
    "meu",
    "meus",
    "meva",
    "meves",
    "mode",
    "molt",
    "molta",
    "moltes",
    "molts",
    "mon",
    "mons",
    "més",
    "n'he",
    "n'hi",
    "ne",
    "ni",
    "no",
    "nogensmenys",
    "només",
    "nosaltres",
    "nostra",
    "nostre",
    "nostres",
    "o",
    "oh",
    "oi",
    "on",
    "pas",
    "pel",
    "pels",
    "per",
    "perquè",
    "però",
    "poc",
    "poca",
    "pocs",
    "podem",
    "poden",
    "poder",
    "podeu",
    "poques",
    "potser",
    "primer",
    "propi",
    "puc",
    "qual",
    "quals",
    "quan",
    "quant",
    "que",
    "quelcom",
    "qui",
    "quin",
    "quina",
    "quines",
    "quins",
    "què",
    "s'ha",
    "s'han",
    "sa",
    "sabem",
    "saben",
    "saber",
    "sabeu",
    "sap",
    "saps",
    "semblant",
    "semblants",
    "sense",
    "ser",
    "ses",
    "seu",
    "seus",
    "seva",
    "seves",
    "si",
    "sobre",
    "sobretot",
    "soc",
    "solament",
    "sols",
    "som",
    "son",
    "sons",
    "sota",
    "sou",
    "sóc",
    "són",
    "t'ha",
    "t'han",
    "t'he",
    "ta",
    "tal",
    "també",
    "tampoc",
    "tan",
    "tant",
    "tanta",
    "tantes",
    "te",
    "tene",
    "tenim",
    "tenir",
    "teniu",
    "teu",
    "teus",
    "teva",
    "teves",
    "tinc",
    "ton",
    "tons",
    "tot",
    "tota",
    "totes",
    "tots",
    "un",
    "una",
    "unes",
    "uns",
    "us",
    "va",
    "vaig",
    "vam",
    "van",
    "vas",
    "veu",
    "vosaltres",
    "vostra",
    "vostre",
    "vostres",
    "érem",
    "éreu",
    "és",
    "éssent",
    "últim",
    "ús",
];

/// Catalan cardinal number words.
const NUM_WORDS: &[&str] = &[
    "bazilió",
    "bilió",
    "catorze",
    "cent",
    "cinc",
    "cinquanta",
    "deu",
    "dinou",
    "disset",
    "divuit",
    "dos",
    "dotze",
    "gazilió",
    "mil",
    "milió",
    "noranta",
    "nou",
    "onze",
    "quaranta",
    "quatre",
    "quatrilió",
    "quinze",
    "seixanta",
    "set",
    "setanta",
    "setze",
    "sis",
    "trenta",
    "tres",
    "tretze",
    "trilió",
    "un",
    "vint",
    "vuit",
    "vuitanta",
    "zero",
];

fn ca_like_num(text: &str) -> bool {
    let trimmed = text
        .strip_prefix('+')
        .or_else(|| text.strip_prefix('-'))
        .or_else(|| text.strip_prefix('±'))
        .or_else(|| text.strip_prefix('~'))
        .unwrap_or(text);
    let cleaned = trimmed.replace([',', '.'], "");
    if lex_attrs::is_digit(&cleaned) {
        return true;
    }
    if cleaned.matches('/').count() == 1
        && let Some((num, denom)) = cleaned.split_once('/')
        && lex_attrs::is_digit(num)
        && lex_attrs::is_digit(denom)
    {
        return true;
    }
    NUM_WORDS.binary_search(&cleaned.as_str()).is_ok()
}

fn ca_prefixes() -> Vec<String> {
    let mut out = vec![
        String::from("§"),
        String::from("%"),
        String::from("="),
        String::from("—"),
        String::from("–"),
        String::from("-"),
        String::from(r"\+(?![0-9])"),
    ];
    out.extend(list_punct());
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(list_currency());
    out.extend(list_icons());
    out
}

fn ca_suffixes() -> Vec<String> {
    let al = alpha_lower();
    let au = alpha_upper();
    let q = concat_quotes();
    let p = punct();
    let c = currency();
    let filtered_units: Vec<String> = list_units().into_iter().filter(|u| u != "%").collect();
    let u = merge_chars(&filtered_units.join(" "));

    let mut out = Vec::new();
    out.extend(list_punct());
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(list_icons());
    out.extend(["-", "—", "–"].into_iter().map(String::from));
    out.push(String::from(r"(?<=[0-9])\+"));
    out.push(String::from(r"(?<=°[FfCcKk])\."));
    out.push(format!(r"(?<=[0-9])(?:{c})"));
    out.push(format!(r"(?<=[0-9])(?:{u})"));
    out.push(format!(r"(?<=[0-9{al}%²\-\+{p}(?:{q})])\."));
    out.push(format!(r"(?<=[{au}][{au}])\."));
    out
}

fn ca_infixes() -> Vec<String> {
    let a = alpha();
    let al = alpha_lower();
    let au = alpha_upper();
    let q = concat_quotes();

    let mut out = Vec::new();
    out.extend(list_ellipses());
    out.extend(list_icons());
    out.push(String::from(r"(?<=[0-9])[+\-\*^](?=[0-9-])"));
    out.push(format!(r"(?<=[{al}{q}])\.(?=[{au}{q}])"));
    out.push(format!(r"(?<=[{a}]),(?=[{a}])"));
    out.push(format!(r"(?<=[{a}0-9])[:<>=/](?=[{a}])"));
    out.push(format!(r"(?<=[{a}][{ELISION}])(?=[{a}0-9])"));
    out.push(String::from(
        r"('ls|'l|'ns|'t|'m|'n|-les|-la|-lo|-li|-los|-me|-nos|-te|-vos|-se|-hi|-ne|-ho)(?![A-Za-z])|(-l'|-m'|-t'|-n')",
    ));
    out
}

/// Builds the declarative [`RulePackSpec`] for Catalan (`ca`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("ca");
    spec.prefixes = ca_prefixes();
    spec.suffixes = ca_suffixes();
    spec.infixes = ca_infixes();
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = STOP_WORDS;
    spec.like_num = Some(ca_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Catalan (`ca`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalan_rule_pack_splits_enclitics_contractions_and_preserves_ela_geminada() {
        let spec = language_spec().unwrap();
        let defaults = spec.defaults();
        assert_eq!(defaults.prefixes.len(), 121);
        assert_eq!(defaults.suffixes.len(), 80);
        assert_eq!(defaults.infixes.len(), 9);
        assert_eq!(defaults.tokenizer_exceptions.len(), 266);
        assert_eq!(defaults.stop_words.len(), 276);

        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(Arc::clone(&vocab)).unwrap();
        let text = "L'home vol explicar-t'ho al col·legi.";
        let doc = tok.tokenize(text).unwrap();
        assert_eq!(doc.text(), text);
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "L'",
                "home",
                "vol",
                "explicar",
                "-t'",
                "ho",
                "a",
                "l",
                "col·legi",
                "."
            ]
        );
        assert!(vocab.get_str("bilió").unwrap().like_num());
    }
}
