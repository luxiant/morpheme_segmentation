//! Spanish (`es`) Archetype A rule-pack language specification.
//!
//! Provides static Spanish punctuation rules, contraction and abbreviation exceptions,
//! stop words, and `LIKE_NUM` lexical predicates aligned with `spacy.lang.es.Spanish`.

use std::sync::Arc;

use spacy_core::lex_attrs;
use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;
use spacy_language::defaults::char_classes::{
    alpha, alpha_lower, alpha_upper, concat_quotes, currency, list_ellipses, list_icons,
    list_punct, list_quotes, list_units, merge_chars, punct,
};

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};

// DD:DQ-20 — Compile offline-extracted Spanish (es) rules as deterministic static Rust tables.
// DD:DQ-21 — Preserve Spanish regular-expression suffix and infix semantics on fancy-regex.
// DD:DQ-23 — Assemble Spanish LanguageDefaults and LanguageSpec via RulePackSpec::into_defaults.

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new(
        "10a.m.",
        &[
            StaticExceptionToken::orth("10"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "10am",
        &[
            StaticExceptionToken::orth("10"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "10p.m.",
        &[
            StaticExceptionToken::orth("10"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "10pm",
        &[
            StaticExceptionToken::orth("10"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new(
        "11a.m.",
        &[
            StaticExceptionToken::orth("11"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "11am",
        &[
            StaticExceptionToken::orth("11"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "11p.m.",
        &[
            StaticExceptionToken::orth("11"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "11pm",
        &[
            StaticExceptionToken::orth("11"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new(
        "12a.m.",
        &[
            StaticExceptionToken::orth("12"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "12am",
        &[
            StaticExceptionToken::orth("12"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "12m.",
        &[
            StaticExceptionToken::orth("12"),
            StaticExceptionToken::orth("m."),
        ],
    ),
    StaticExceptionRule::new(
        "12p.m.",
        &[
            StaticExceptionToken::orth("12"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "12pm",
        &[
            StaticExceptionToken::orth("12"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new(
        "1a.m.",
        &[
            StaticExceptionToken::orth("1"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "1am",
        &[
            StaticExceptionToken::orth("1"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "1p.m.",
        &[
            StaticExceptionToken::orth("1"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "1pm",
        &[
            StaticExceptionToken::orth("1"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new(
        "2a.m.",
        &[
            StaticExceptionToken::orth("2"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "2am",
        &[
            StaticExceptionToken::orth("2"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "2p.m.",
        &[
            StaticExceptionToken::orth("2"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "2pm",
        &[
            StaticExceptionToken::orth("2"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new(
        "3a.m.",
        &[
            StaticExceptionToken::orth("3"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "3am",
        &[
            StaticExceptionToken::orth("3"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "3p.m.",
        &[
            StaticExceptionToken::orth("3"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "3pm",
        &[
            StaticExceptionToken::orth("3"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new(
        "4a.m.",
        &[
            StaticExceptionToken::orth("4"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "4am",
        &[
            StaticExceptionToken::orth("4"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "4p.m.",
        &[
            StaticExceptionToken::orth("4"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "4pm",
        &[
            StaticExceptionToken::orth("4"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new(
        "5a.m.",
        &[
            StaticExceptionToken::orth("5"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "5am",
        &[
            StaticExceptionToken::orth("5"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "5p.m.",
        &[
            StaticExceptionToken::orth("5"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "5pm",
        &[
            StaticExceptionToken::orth("5"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new(
        "6a.m.",
        &[
            StaticExceptionToken::orth("6"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "6am",
        &[
            StaticExceptionToken::orth("6"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "6p.m.",
        &[
            StaticExceptionToken::orth("6"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "6pm",
        &[
            StaticExceptionToken::orth("6"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new(
        "7a.m.",
        &[
            StaticExceptionToken::orth("7"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "7am",
        &[
            StaticExceptionToken::orth("7"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "7p.m.",
        &[
            StaticExceptionToken::orth("7"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "7pm",
        &[
            StaticExceptionToken::orth("7"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new(
        "8a.m.",
        &[
            StaticExceptionToken::orth("8"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "8am",
        &[
            StaticExceptionToken::orth("8"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "8p.m.",
        &[
            StaticExceptionToken::orth("8"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "8pm",
        &[
            StaticExceptionToken::orth("8"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new(
        "9a.m.",
        &[
            StaticExceptionToken::orth("9"),
            StaticExceptionToken::orth("a.m."),
        ],
    ),
    StaticExceptionRule::new(
        "9am",
        &[
            StaticExceptionToken::orth("9"),
            StaticExceptionToken::orth("am"),
        ],
    ),
    StaticExceptionRule::new(
        "9p.m.",
        &[
            StaticExceptionToken::orth("9"),
            StaticExceptionToken::orth("p.m."),
        ],
    ),
    StaticExceptionRule::new(
        "9pm",
        &[
            StaticExceptionToken::orth("9"),
            StaticExceptionToken::orth("pm"),
        ],
    ),
    StaticExceptionRule::new("Av.", &[StaticExceptionToken::orth("Av.")]),
    StaticExceptionRule::new("Avda.", &[StaticExceptionToken::orth("Avda.")]),
    StaticExceptionRule::new("Cía.", &[StaticExceptionToken::orth("Cía.")]),
    StaticExceptionRule::new("Dr.", &[StaticExceptionToken::orth("Dr.")]),
    StaticExceptionRule::new("Dra.", &[StaticExceptionToken::orth("Dra.")]),
    StaticExceptionRule::new("EE. UU.", &[StaticExceptionToken::orth("EE. UU.")]),
    StaticExceptionRule::new("EE.UU.", &[StaticExceptionToken::orth("EE.UU.")]),
    StaticExceptionRule::new("Ee. Uu.", &[StaticExceptionToken::orth("Ee. Uu.")]),
    StaticExceptionRule::new("Ee.Uu.", &[StaticExceptionToken::orth("Ee.Uu.")]),
    StaticExceptionRule::new("Gob.", &[StaticExceptionToken::orth("Gob.")]),
    StaticExceptionRule::new("Gral.", &[StaticExceptionToken::orth("Gral.")]),
    StaticExceptionRule::new("Ing.", &[StaticExceptionToken::orth("Ing.")]),
    StaticExceptionRule::new("J.C.", &[StaticExceptionToken::orth("J.C.")]),
    StaticExceptionRule::new("Lic.", &[StaticExceptionToken::orth("Lic.")]),
    StaticExceptionRule::new("P.D.", &[StaticExceptionToken::orth("P.D.")]),
    StaticExceptionRule::new("Prof.", &[StaticExceptionToken::orth("Prof.")]),
    StaticExceptionRule::new("Profa.", &[StaticExceptionToken::orth("Profa.")]),
    StaticExceptionRule::new("Q.E.P.D.", &[StaticExceptionToken::orth("Q.E.P.D.")]),
    StaticExceptionRule::new("S.A.", &[StaticExceptionToken::orth("S.A.")]),
    StaticExceptionRule::new("S.L.", &[StaticExceptionToken::orth("S.L.")]),
    StaticExceptionRule::new("S.R.L.", &[StaticExceptionToken::orth("S.R.L.")]),
    StaticExceptionRule::new("Sr.", &[StaticExceptionToken::orth("Sr.")]),
    StaticExceptionRule::new("Sra.", &[StaticExceptionToken::orth("Sra.")]),
    StaticExceptionRule::new("Srta.", &[StaticExceptionToken::orth("Srta.")]),
    StaticExceptionRule::new("Ud.", &[StaticExceptionToken::with_norm("Ud.", "usted")]),
    StaticExceptionRule::new(
        "Uds.",
        &[StaticExceptionToken::with_norm("Uds.", "ustedes")],
    ),
    StaticExceptionRule::new("Vd.", &[StaticExceptionToken::with_norm("Vd.", "usted")]),
    StaticExceptionRule::new(
        "Vds.",
        &[StaticExceptionToken::with_norm("Vds.", "ustedes")],
    ),
    StaticExceptionRule::new("a.C.", &[StaticExceptionToken::orth("a.C.")]),
    StaticExceptionRule::new("a.J.C.", &[StaticExceptionToken::orth("a.J.C.")]),
    StaticExceptionRule::new("apdo.", &[StaticExceptionToken::orth("apdo.")]),
    StaticExceptionRule::new("aprox.", &[StaticExceptionToken::orth("aprox.")]),
    StaticExceptionRule::new("d.C.", &[StaticExceptionToken::orth("d.C.")]),
    StaticExceptionRule::new("d.J.C.", &[StaticExceptionToken::orth("d.J.C.")]),
    StaticExceptionRule::new("dna.", &[StaticExceptionToken::orth("dna.")]),
    StaticExceptionRule::new("dpto.", &[StaticExceptionToken::orth("dpto.")]),
    StaticExceptionRule::new("ej.", &[StaticExceptionToken::orth("ej.")]),
    StaticExceptionRule::new("esq.", &[StaticExceptionToken::orth("esq.")]),
    StaticExceptionRule::new("etc.", &[StaticExceptionToken::orth("etc.")]),
    StaticExceptionRule::new("fig.", &[StaticExceptionToken::orth("fig.")]),
    StaticExceptionRule::new("km/h", &[StaticExceptionToken::orth("km/h")]),
    StaticExceptionRule::new("m.n.", &[StaticExceptionToken::orth("m.n.")]),
    StaticExceptionRule::new("n°", &[StaticExceptionToken::orth("n°")]),
    StaticExceptionRule::new("núm.", &[StaticExceptionToken::orth("núm.")]),
    StaticExceptionRule::new("p.ej.", &[StaticExceptionToken::orth("p.ej.")]),
    StaticExceptionRule::new(
        "pal",
        &[
            StaticExceptionToken::orth("pa"),
            StaticExceptionToken::with_norm("l", "el"),
        ],
    ),
    StaticExceptionRule::new("pág.", &[StaticExceptionToken::orth("pág.")]),
    StaticExceptionRule::new("q.e.p.d.", &[StaticExceptionToken::orth("q.e.p.d.")]),
    StaticExceptionRule::new("s.s.s.", &[StaticExceptionToken::orth("s.s.s.")]),
    StaticExceptionRule::new(
        "vol.",
        &[StaticExceptionToken::with_norm("vol.", "volúmen")],
    ),
    StaticExceptionRule::new("°C", &[StaticExceptionToken::orth("°C")]),
];

/// Spanish stop-word table.
const STOP_WORDS: &[&str] = &[
    "a",
    "acuerdo",
    "adelante",
    "ademas",
    "además",
    "afirmó",
    "agregó",
    "ahi",
    "ahora",
    "ahí",
    "al",
    "algo",
    "alguna",
    "algunas",
    "alguno",
    "algunos",
    "algún",
    "alli",
    "allí",
    "alrededor",
    "ambos",
    "ante",
    "anterior",
    "antes",
    "apenas",
    "aproximadamente",
    "aquel",
    "aquella",
    "aquellas",
    "aquello",
    "aquellos",
    "aqui",
    "aquél",
    "aquélla",
    "aquéllas",
    "aquéllos",
    "aquí",
    "arriba",
    "aseguró",
    "asi",
    "así",
    "atras",
    "aun",
    "aunque",
    "añadió",
    "aún",
    "bajo",
    "bastante",
    "bien",
    "breve",
    "buen",
    "buena",
    "buenas",
    "bueno",
    "buenos",
    "cada",
    "casi",
    "cierta",
    "ciertas",
    "cierto",
    "ciertos",
    "cinco",
    "claro",
    "comentó",
    "como",
    "con",
    "conmigo",
    "conocer",
    "conseguimos",
    "conseguir",
    "considera",
    "consideró",
    "consigo",
    "consigue",
    "consiguen",
    "consigues",
    "contigo",
    "contra",
    "creo",
    "cual",
    "cuales",
    "cualquier",
    "cuando",
    "cuanta",
    "cuantas",
    "cuanto",
    "cuantos",
    "cuatro",
    "cuenta",
    "cuál",
    "cuáles",
    "cuándo",
    "cuánta",
    "cuántas",
    "cuánto",
    "cuántos",
    "cómo",
    "da",
    "dado",
    "dan",
    "dar",
    "de",
    "debajo",
    "debe",
    "deben",
    "debido",
    "decir",
    "dejó",
    "del",
    "delante",
    "demasiado",
    "demás",
    "dentro",
    "deprisa",
    "desde",
    "despacio",
    "despues",
    "después",
    "detras",
    "detrás",
    "dia",
    "dias",
    "dice",
    "dicen",
    "dicho",
    "dieron",
    "diez",
    "diferente",
    "diferentes",
    "dijeron",
    "dijo",
    "dio",
    "doce",
    "donde",
    "dos",
    "durante",
    "día",
    "días",
    "dónde",
    "e",
    "el",
    "ella",
    "ellas",
    "ello",
    "ellos",
    "embargo",
    "en",
    "encima",
    "encuentra",
    "enfrente",
    "enseguida",
    "entonces",
    "entre",
    "era",
    "eramos",
    "eran",
    "eras",
    "eres",
    "es",
    "esa",
    "esas",
    "ese",
    "eso",
    "esos",
    "esta",
    "estaba",
    "estaban",
    "estado",
    "estados",
    "estais",
    "estamos",
    "estan",
    "estar",
    "estará",
    "estas",
    "este",
    "esto",
    "estos",
    "estoy",
    "estuvo",
    "está",
    "están",
    "excepto",
    "existe",
    "existen",
    "explicó",
    "expresó",
    "fin",
    "final",
    "fue",
    "fuera",
    "fueron",
    "fui",
    "fuimos",
    "gran",
    "grande",
    "grandes",
    "ha",
    "haber",
    "habia",
    "habla",
    "hablan",
    "habrá",
    "había",
    "habían",
    "hace",
    "haceis",
    "hacemos",
    "hacen",
    "hacer",
    "hacerlo",
    "haces",
    "hacia",
    "haciendo",
    "hago",
    "han",
    "hasta",
    "hay",
    "haya",
    "he",
    "hecho",
    "hemos",
    "hicieron",
    "hizo",
    "hoy",
    "hubo",
    "igual",
    "incluso",
    "indicó",
    "informo",
    "informó",
    "ir",
    "junto",
    "la",
    "lado",
    "largo",
    "las",
    "le",
    "les",
    "llegó",
    "lleva",
    "llevar",
    "lo",
    "los",
    "luego",
    "mal",
    "manera",
    "manifestó",
    "mas",
    "mayor",
    "me",
    "mediante",
    "medio",
    "mejor",
    "mencionó",
    "menos",
    "menudo",
    "mi",
    "mia",
    "mias",
    "mientras",
    "mio",
    "mios",
    "mis",
    "misma",
    "mismas",
    "mismo",
    "mismos",
    "modo",
    "mucha",
    "muchas",
    "mucho",
    "muchos",
    "muy",
    "más",
    "mí",
    "mía",
    "mías",
    "mío",
    "míos",
    "nada",
    "nadie",
    "ni",
    "ninguna",
    "ningunas",
    "ninguno",
    "ningunos",
    "ningún",
    "no",
    "nos",
    "nosotras",
    "nosotros",
    "nuestra",
    "nuestras",
    "nuestro",
    "nuestros",
    "nueva",
    "nuevas",
    "nueve",
    "nuevo",
    "nuevos",
    "nunca",
    "o",
    "ocho",
    "once",
    "os",
    "otra",
    "otras",
    "otro",
    "otros",
    "para",
    "parece",
    "parte",
    "partir",
    "pasada",
    "pasado",
    "paìs",
    "peor",
    "pero",
    "pesar",
    "poca",
    "pocas",
    "poco",
    "pocos",
    "podeis",
    "podemos",
    "poder",
    "podria",
    "podriais",
    "podriamos",
    "podrian",
    "podrias",
    "podrá",
    "podrán",
    "podría",
    "podrían",
    "poner",
    "por",
    "porque",
    "posible",
    "primer",
    "primera",
    "primero",
    "primeros",
    "pronto",
    "propia",
    "propias",
    "propio",
    "propios",
    "proximo",
    "próximo",
    "próximos",
    "pudo",
    "pueda",
    "puede",
    "pueden",
    "puedo",
    "pues",
    "qeu",
    "que",
    "quedó",
    "queremos",
    "quien",
    "quienes",
    "quiere",
    "quiza",
    "quizas",
    "quizá",
    "quizás",
    "quién",
    "quiénes",
    "qué",
    "realizado",
    "realizar",
    "realizó",
    "repente",
    "respecto",
    "sabe",
    "sabeis",
    "sabemos",
    "saben",
    "saber",
    "sabes",
    "salvo",
    "se",
    "sea",
    "sean",
    "segun",
    "segunda",
    "segundo",
    "según",
    "seis",
    "ser",
    "sera",
    "será",
    "serán",
    "sería",
    "señaló",
    "si",
    "sido",
    "siempre",
    "siendo",
    "siete",
    "sigue",
    "siguiente",
    "sin",
    "sino",
    "sobre",
    "sois",
    "sola",
    "solamente",
    "solas",
    "solo",
    "solos",
    "somos",
    "son",
    "soy",
    "su",
    "supuesto",
    "sus",
    "suya",
    "suyas",
    "suyo",
    "suyos",
    "sé",
    "sí",
    "sólo",
    "tal",
    "tambien",
    "también",
    "tampoco",
    "tan",
    "tanto",
    "tarde",
    "te",
    "temprano",
    "tendrá",
    "tendrán",
    "teneis",
    "tenemos",
    "tener",
    "tenga",
    "tengo",
    "tenido",
    "tenía",
    "tercera",
    "tercero",
    "ti",
    "tiene",
    "tienen",
    "toda",
    "todas",
    "todavia",
    "todavía",
    "todo",
    "todos",
    "total",
    "tras",
    "trata",
    "través",
    "tres",
    "tu",
    "tus",
    "tuvo",
    "tuya",
    "tuyas",
    "tuyo",
    "tuyos",
    "tú",
    "u",
    "ultimo",
    "un",
    "una",
    "unas",
    "uno",
    "unos",
    "usa",
    "usais",
    "usamos",
    "usan",
    "usar",
    "usas",
    "uso",
    "usted",
    "ustedes",
    "va",
    "vais",
    "vamos",
    "van",
    "varias",
    "varios",
    "vaya",
    "veces",
    "ver",
    "verdad",
    "verdadera",
    "verdadero",
    "vez",
    "vosotras",
    "vosotros",
    "voy",
    "vuestra",
    "vuestras",
    "vuestro",
    "vuestros",
    "y",
    "ya",
    "yo",
    "él",
    "ésa",
    "ésas",
    "ése",
    "ésos",
    "ésta",
    "éstas",
    "éste",
    "éstos",
    "última",
    "últimas",
    "último",
    "últimos",
];

/// Spanish cardinal number words.
const NUM_WORDS: &[&str] = &[
    "billón",
    "catorce",
    "cero",
    "cien",
    "cinco",
    "cincuenta",
    "cuarenta",
    "cuatro",
    "diecinueve",
    "dieciocho",
    "diecisiete",
    "dieciséis",
    "diez",
    "doce",
    "dos",
    "mil",
    "millón",
    "noventa",
    "nueve",
    "ochenta",
    "ocho",
    "once",
    "quince",
    "seis",
    "sesenta",
    "setenta",
    "siete",
    "trece",
    "treinta",
    "tres",
    "trillón",
    "uno",
    "veinte",
    "veinticinco",
    "veinticuatro",
    "veintidós",
    "veintinueve",
    "veintiocho",
    "veintisiete",
    "veintiséis",
    "veintitrés",
    "veintiuno",
];

/// Spanish ordinal number words.
const ORDINAL_WORDS: &[&str] = &[
    "billonésima",
    "centésima",
    "cuadragésimo",
    "cuarto",
    "decimoctavo",
    "decimocuarto",
    "decimonoveno",
    "decimoquinto",
    "decimosexto",
    "decimoséptimo",
    "decimotercero",
    "duodécimo",
    "décimo",
    "millonésima",
    "milésima",
    "nonagésima",
    "noveno",
    "octavo",
    "octogésima",
    "primero",
    "quincuagésimo",
    "quinto",
    "segundo",
    "septuagésimo",
    "sexagésimo",
    "sexto",
    "séptimo",
    "tercero",
    "trigésimo",
    "undécimo",
    "vigésimo",
];

fn es_like_num(text: &str) -> bool {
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
    let lower = cleaned.to_lowercase();
    NUM_WORDS.binary_search(&lower.as_str()).is_ok()
        || ORDINAL_WORDS.binary_search(&lower.as_str()).is_ok()
}

fn es_suffixes() -> Vec<String> {
    let al = alpha_lower();
    let au = alpha_upper();
    let q = format!("{}—–", concat_quotes());
    let p = punct();
    let c = currency();
    let filtered_units: Vec<String> = list_units().into_iter().filter(|u| u != "%").collect();
    let u = merge_chars(&filtered_units.join(" "));

    let mut out = vec![String::from("—"), String::from("–")];
    out.extend(list_punct());
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(list_icons());
    out.push(String::from(r"(?<=[0-9])\+"));
    out.push(String::from(r"(?<=°[FfCcKk])\."));
    out.push(format!(r"(?<=[0-9])(?:{c})"));
    out.push(format!(r"(?<=[0-9])(?:{u})"));
    out.push(format!(r"(?<=[0-9{al}%²\-\+{p}(?:{q})])\."));
    out.push(format!(r"(?<=[{au}][{au}])\."));
    out
}

fn es_infixes() -> Vec<String> {
    let a = alpha();
    let al = alpha_lower();
    let au = alpha_upper();
    let q = format!("{}—–", concat_quotes());

    let mut out = Vec::new();
    out.extend(list_ellipses());
    out.extend(list_icons());
    out.push(String::from(r"(?<=[0-9])[+\*^](?=[0-9-])"));
    out.push(format!(r"(?<=[{al}{q}])\.(?=[{au}{q}])"));
    out.push(format!(r"(?<=[{a}]),(?=[{a}])"));
    out.push(format!(r"(?<=[{a}0-9])[:<>=/](?=[{a}])"));
    out
}

/// Builds the declarative [`RulePackSpec`] for Spanish (`es`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("es");
    spec.suffixes = es_suffixes();
    spec.infixes = es_infixes();
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = STOP_WORDS;
    spec.like_num = Some(es_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Spanish (`es`).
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
    fn spanish_rule_pack_splits_contractions_preserves_abbreviations_and_checks_like_num() {
        let spec = language_spec().unwrap();
        let defaults = spec.defaults();
        assert_eq!(defaults.prefixes.len(), 120);
        assert_eq!(defaults.suffixes.len(), 79);
        assert_eq!(defaults.infixes.len(), 7);
        assert_eq!(defaults.tokenizer_exceptions.len(), 276);
        assert_eq!(defaults.stop_words.len(), 521);

        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(Arc::clone(&vocab)).unwrap();
        let text = "¿Voy pal centro con el Sr. Gómez a las 9a.m.?";
        let doc = tok.tokenize(text).unwrap();
        assert_eq!(doc.text(), text);
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "¿", "Voy", "pa", "l", "centro", "con", "el", "Sr.", "Gómez", "a", "las", "9",
                "a.m.", "?"
            ]
        );
        assert_eq!(doc.get(3).unwrap().norm_().unwrap().as_ref(), "el");
        assert!(vocab.get_str("veintidós").unwrap().like_num());
        assert!(vocab.get_str("vigésimo").unwrap().like_num());
    }
}
