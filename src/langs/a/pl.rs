//! Polish (`pl`) Archetype A rule-pack language specification.
//!
//! Provides Polish compound-prefix rules, unconditional period suffix splitting with
//! period-ending `BASE_EXCEPTIONS` filtered out, stop words, and `LIKE_NUM` lexical
//! attribute matching aligned with `spacy.lang.pl.Polish`.

use std::sync::Arc;

use spacy_core::lex_attrs;
use spacy_infra::error::Result;
use spacy_language::defaults::char_classes::{
    alpha, alpha_lower, alpha_upper, concat_quotes, currency, list_ellipses, list_hyphens,
    list_icons, list_punct, list_quotes, punct, units,
};
use spacy_language::defaults::{LanguageSpec, tokenizer_prefixes};

use crate::engines::rule_pack::{RulePackLanguageSpec, RulePackSpec};

// DD:DQ-20 — Compile offline-extracted Polish (pl) rules as deterministic static Rust tables.
// DD:DQ-23 — Assemble Polish LanguageDefaults and LanguageSpec via RulePackSpec::into_defaults.
// DD:DQ-27 — Filter period-ending BASE_EXCEPTIONS via exclude_base_exception and preserve Polish punctuation/LIKE_NUM rules.

/// Polish stop-word table.
const STOP_WORDS: &[&str] = &[
    "a",
    "aby",
    "ach",
    "acz",
    "aczkolwiek",
    "aj",
    "albo",
    "ale",
    "alez",
    "ależ",
    "ani",
    "az",
    "aż",
    "bardziej",
    "bardzo",
    "beda",
    "bede",
    "bedzie",
    "bez",
    "bo",
    "bowiem",
    "by",
    "byc",
    "byl",
    "byla",
    "byli",
    "bylo",
    "byly",
    "bym",
    "bynajmniej",
    "być",
    "był",
    "była",
    "było",
    "były",
    "będzie",
    "będą",
    "będę",
    "cala",
    "cali",
    "caly",
    "cała",
    "cały",
    "chce",
    "choć",
    "ci",
    "cie",
    "ciebie",
    "cię",
    "co",
    "cokolwiek",
    "coraz",
    "cos",
    "coś",
    "czasami",
    "czasem",
    "czemu",
    "czy",
    "czyli",
    "często",
    "daleko",
    "dla",
    "dlaczego",
    "dlatego",
    "do",
    "dobrze",
    "dokad",
    "dokąd",
    "dosc",
    "dość",
    "duzo",
    "dużo",
    "dwa",
    "dwaj",
    "dwie",
    "dwoje",
    "dzis",
    "dzisiaj",
    "dziś",
    "gdy",
    "gdyby",
    "gdyz",
    "gdyż",
    "gdzie",
    "gdziekolwiek",
    "gdzies",
    "gdzieś",
    "go",
    "godz",
    "i",
    "ich",
    "ile",
    "im",
    "inna",
    "inne",
    "inny",
    "innych",
    "iv",
    "ix",
    "iz",
    "iż",
    "ja",
    "jak",
    "jakas",
    "jakaś",
    "jakby",
    "jaki",
    "jakichs",
    "jakichś",
    "jakie",
    "jakis",
    "jakiz",
    "jakiś",
    "jakiż",
    "jakkolwiek",
    "jako",
    "jakos",
    "jakoś",
    "je",
    "jeden",
    "jedna",
    "jednak",
    "jednakze",
    "jednakże",
    "jedno",
    "jednym",
    "jedynie",
    "jego",
    "jej",
    "jemu",
    "jesli",
    "jest",
    "jestem",
    "jeszcze",
    "jezeli",
    "jeśli",
    "jeżeli",
    "juz",
    "już",
    "ją",
    "kazdy",
    "każdy",
    "kiedy",
    "kierunku",
    "kilka",
    "kilku",
    "kims",
    "kimś",
    "kto",
    "ktokolwiek",
    "ktora",
    "ktore",
    "ktorego",
    "ktorej",
    "ktory",
    "ktorych",
    "ktorym",
    "ktorzy",
    "ktos",
    "ktoś",
    "która",
    "które",
    "którego",
    "której",
    "który",
    "których",
    "którym",
    "którzy",
    "ku",
    "lecz",
    "lub",
    "ma",
    "mają",
    "mam",
    "mamy",
    "mało",
    "mi",
    "miał",
    "miedzy",
    "mimo",
    "między",
    "mna",
    "mnie",
    "mną",
    "moga",
    "mogą",
    "moi",
    "moim",
    "moj",
    "moja",
    "moje",
    "moze",
    "mozliwe",
    "mozna",
    "może",
    "możliwe",
    "można",
    "mu",
    "musi",
    "my",
    "mój",
    "na",
    "nad",
    "nam",
    "nami",
    "nas",
    "nasi",
    "nasz",
    "nasza",
    "nasze",
    "naszego",
    "naszych",
    "natomiast",
    "natychmiast",
    "nawet",
    "nia",
    "nic",
    "nich",
    "nie",
    "niech",
    "niego",
    "niej",
    "niemu",
    "nigdy",
    "nim",
    "nimi",
    "niz",
    "nią",
    "niż",
    "no",
    "o",
    "obok",
    "od",
    "ok",
    "około",
    "on",
    "ona",
    "one",
    "oni",
    "ono",
    "oraz",
    "oto",
    "owszem",
    "pan",
    "pana",
    "pani",
    "po",
    "pod",
    "podczas",
    "pomimo",
    "ponad",
    "poniewaz",
    "ponieważ",
    "powinien",
    "powinna",
    "powinni",
    "powinno",
    "poza",
    "prawie",
    "przeciez",
    "przecież",
    "przed",
    "przede",
    "przedtem",
    "przez",
    "przy",
    "raz",
    "razie",
    "roku",
    "rowniez",
    "również",
    "sam",
    "sama",
    "sie",
    "się",
    "skad",
    "skąd",
    "soba",
    "sobie",
    "sobą",
    "sposob",
    "sposób",
    "swoje",
    "są",
    "ta",
    "tak",
    "taka",
    "taki",
    "takich",
    "takie",
    "takze",
    "także",
    "tam",
    "te",
    "tego",
    "tej",
    "tel",
    "temu",
    "ten",
    "teraz",
    "też",
    "to",
    "toba",
    "tobie",
    "tobą",
    "totez",
    "toteż",
    "totobą",
    "trzeba",
    "tu",
    "tutaj",
    "twoi",
    "twoim",
    "twoj",
    "twoja",
    "twoje",
    "twym",
    "twój",
    "ty",
    "tych",
    "tylko",
    "tym",
    "tys",
    "tzw",
    "tę",
    "u",
    "vi",
    "vii",
    "viii",
    "w",
    "wam",
    "wami",
    "was",
    "wasi",
    "wasz",
    "wasza",
    "wasze",
    "we",
    "według",
    "wie",
    "wiele",
    "wielu",
    "więc",
    "więcej",
    "wlasnie",
    "wszyscy",
    "wszystkich",
    "wszystkie",
    "wszystkim",
    "wszystko",
    "wtedy",
    "wy",
    "właśnie",
    "wśród",
    "xi",
    "xii",
    "xiii",
    "xiv",
    "xv",
    "z",
    "za",
    "zaden",
    "zadna",
    "zadne",
    "zadnych",
    "zapewne",
    "zawsze",
    "zaś",
    "ze",
    "zeby",
    "znow",
    "znowu",
    "znów",
    "zostal",
    "został",
    "żaden",
    "żadna",
    "żadne",
    "żadnych",
    "że",
    "żeby",
];

/// Polish cardinal number words.
const NUM_WORDS: &[&str] = &[
    "biliard",
    "bilion",
    "czterdzieści",
    "czternaście",
    "cztery",
    "czterysta",
    "dwa",
    "dwadzieścia",
    "dwanaście",
    "dwieście",
    "dziesięć",
    "dziewiętnaście",
    "dziewięć",
    "dziewięćdziesiąt",
    "dziewięćset",
    "jeden",
    "jedenaście",
    "kwadrylion",
    "miliard",
    "milion",
    "osiem",
    "osiemdziesiąt",
    "osiemnaście",
    "osiemset",
    "pietnaście",
    "pięć",
    "pięćdziesiąt",
    "pięćset",
    "siedem",
    "siedemdziesiąt",
    "siedemnaście",
    "siedemset",
    "sto",
    "szcześćdziesiąt",
    "szesnaście",
    "sześć",
    "sześćset",
    "tryliard",
    "trylion",
    "trzy",
    "trzydzieści",
    "trzynaście",
    "trzysta",
    "tysiąc",
    "zero",
];

fn pl_exclude_base_exception(key: &str) -> bool {
    key.ends_with('.')
}

fn pl_like_num(text: &str) -> bool {
    let cleaned = text.replace([',', '.'], "");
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
    let lower = cleaned.to_lowercase();
    NUM_WORDS.binary_search(&lower.as_str()).is_ok()
}

fn pl_prefixes() -> Vec<String> {
    let mut out = vec![String::from(r"(długo|krótko|jedno|dwu|trzy|cztero)-")];
    out.extend(tokenizer_prefixes());
    out
}

fn pl_infixes() -> Vec<String> {
    let a = alpha();
    let au = alpha_upper();
    let q = concat_quotes().replace('\'', "");

    let mut out = Vec::new();
    out.extend(list_ellipses());
    out.extend(list_icons());
    out.extend(list_hyphens());
    out.push(format!(r"(?<=[0-9{a}])\.(?=[0-9{au}])"));
    out.push(format!(r"(?<=[{a}])[,!?](?=[{a}])"));
    out.push(format!(r"(?<=[{a}])[:<>=\/](?=[{a}])"));
    out.push(format!(r"(?<=[{a}]),(?=[{a}])"));
    out.push(format!(r"(?<=[{a}])([{q}\)\]\(\[])(?=[\-{a}])"));
    out
}

fn pl_suffixes() -> Vec<String> {
    let al = alpha_lower();
    let au = alpha_upper();
    let q = concat_quotes();
    let p = punct();
    let c = currency();
    let u = units();

    let mut out = vec![
        String::from("''"),
        String::from("’’"),
        String::from(r"\."),
        String::from("…"),
    ];
    out.extend(list_punct());
    out.extend(list_quotes());
    out.extend(list_icons());
    out.push(String::from(r"(?<=[0-9])\+"));
    out.push(String::from(r"(?<=°[FfCcKk])\."));
    out.push(format!(r"(?<=[0-9])(?:{c})"));
    out.push(format!(r"(?<=[0-9])(?:{u})"));
    out.push(format!(r"(?<=[0-9{al}%²\-\+{p}(?:{q})])\."));
    out.push(format!(r"(?<=[{au}])\."));
    out
}

/// Builds the declarative [`RulePackSpec`] for Polish (`pl`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("pl");
    spec.prefixes = pl_prefixes();
    spec.suffixes = pl_suffixes();
    spec.infixes = pl_infixes();
    spec.exclude_base_exception = Some(pl_exclude_base_exception);
    spec.static_stop_words = STOP_WORDS;
    spec.like_num = Some(pl_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Polish (`pl`).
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
    fn polish_rule_pack_splits_period_abbreviations_keeps_hyphen_prefixes_and_checks_like_num() {
        let spec = language_spec().unwrap();
        let defaults = spec.defaults();
        assert_eq!(defaults.prefixes.len(), 121);
        assert_eq!(defaults.suffixes.len(), 79);
        assert_eq!(defaults.infixes.len(), 15);
        assert_eq!(defaults.tokenizer_exceptions.len(), 140);
        assert_eq!(defaults.stop_words.len(), 381);

        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(Arc::clone(&vocab)).unwrap();
        let doc = tok
            .tokenize("tel. cztero- i jedno-osobowy 0 zł 99 gr")
            .unwrap();
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "tel", ".", "cztero-", "i", "jedno-", "osobowy", "0", "zł", "99", "gr"
            ]
        );
        assert!(vocab.get_str("jedenaście").unwrap().like_num());
        assert!(!vocab.get_str("+10").unwrap().like_num());
        assert!(!vocab.get_str("pies").unwrap().like_num());
    }
}
