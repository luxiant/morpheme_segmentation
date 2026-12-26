//! Latin (`la`) Archetype A rule-pack language specification and optional Classical Latin
//! enclitic splitting utilities.
//!
//! [`la_language_spec`] maintains 100% baseline tokenization parity with `spacy.lang.la.Latin`
//! (`mecum`/`nobiscum` contractions, `u`/`v` and case-expanded Roman abbreviations, stop words,
//! and pure-Rust Roman numeral `LIKE_NUM` detection). Optional clean-room helpers
//! ([`LatinEncliticOptions`], [`split_latin_enclitic`], and [`segment_latin_enclitic_spans`])
//! split Classical Latin enclitics (`-que`, `-ne`, `-ve`) while protecting lexicalized
//! exceptions (`neque`, `atque`, `ubique`, `sine`, `bene`, `paene`, `ve`, etc.) and preserving
//! original byte offsets via [`NormalizedView`].

use std::collections::BTreeSet;
use std::sync::Arc;

use spacy_core::lex_attrs;
use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-3 — Project optional Classical Latin enclitic splits back to lossless UTF-8 byte spans in original text.
// DD:DQ-20 — Compile offline-extracted Latin (la) rules as deterministic static Rust tables.
// DD:DQ-23 — Assemble Latin LanguageDefaults and LanguageSpec via RulePackSpec::into_defaults.
// DD:DQ-29 — Maintain 100% spaCy Latin baseline parity while exposing clean-room optional -que/-ne/-ve enclitic splitting.

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("A.", &[StaticExceptionToken::orth("A.")]),
    StaticExceptionRule::new("A.D.", &[StaticExceptionToken::orth("A.D.")]),
    StaticExceptionRule::new("A.U.C.", &[StaticExceptionToken::orth("A.U.C.")]),
    StaticExceptionRule::new("AA.", &[StaticExceptionToken::orth("AA.")]),
    StaticExceptionRule::new("AAA.", &[StaticExceptionToken::orth("AAA.")]),
    StaticExceptionRule::new("ACC.", &[StaticExceptionToken::orth("ACC.")]),
    StaticExceptionRule::new("AGR.", &[StaticExceptionToken::orth("AGR.")]),
    StaticExceptionRule::new("AP.", &[StaticExceptionToken::orth("AP.")]),
    StaticExceptionRule::new("APR.", &[StaticExceptionToken::orth("APR.")]),
    StaticExceptionRule::new("APRIL.", &[StaticExceptionToken::orth("APRIL.")]),
    StaticExceptionRule::new("AUG.", &[StaticExceptionToken::orth("AUG.")]),
    StaticExceptionRule::new("Aa.", &[StaticExceptionToken::orth("Aa.")]),
    StaticExceptionRule::new("Aaa.", &[StaticExceptionToken::orth("Aaa.")]),
    StaticExceptionRule::new("Acc.", &[StaticExceptionToken::orth("Acc.")]),
    StaticExceptionRule::new("Agr.", &[StaticExceptionToken::orth("Agr.")]),
    StaticExceptionRule::new("Ap.", &[StaticExceptionToken::orth("Ap.")]),
    StaticExceptionRule::new("Apr.", &[StaticExceptionToken::orth("Apr.")]),
    StaticExceptionRule::new("April.", &[StaticExceptionToken::orth("April.")]),
    StaticExceptionRule::new("Aug.", &[StaticExceptionToken::orth("Aug.")]),
    StaticExceptionRule::new("C.", &[StaticExceptionToken::orth("C.")]),
    StaticExceptionRule::new("CAES.", &[StaticExceptionToken::orth("CAES.")]),
    StaticExceptionRule::new("CAESS.", &[StaticExceptionToken::orth("CAESS.")]),
    StaticExceptionRule::new("CC.", &[StaticExceptionToken::orth("CC.")]),
    StaticExceptionRule::new("CN.", &[StaticExceptionToken::orth("CN.")]),
    StaticExceptionRule::new("COLL.", &[StaticExceptionToken::orth("COLL.")]),
    StaticExceptionRule::new("CONS.", &[StaticExceptionToken::orth("CONS.")]),
    StaticExceptionRule::new("CONSS.", &[StaticExceptionToken::orth("CONSS.")]),
    StaticExceptionRule::new("COS.", &[StaticExceptionToken::orth("COS.")]),
    StaticExceptionRule::new("COSS.", &[StaticExceptionToken::orth("COSS.")]),
    StaticExceptionRule::new("Caes.", &[StaticExceptionToken::orth("Caes.")]),
    StaticExceptionRule::new("Caess.", &[StaticExceptionToken::orth("Caess.")]),
    StaticExceptionRule::new("Cc.", &[StaticExceptionToken::orth("Cc.")]),
    StaticExceptionRule::new("Cn.", &[StaticExceptionToken::orth("Cn.")]),
    StaticExceptionRule::new("Coll.", &[StaticExceptionToken::orth("Coll.")]),
    StaticExceptionRule::new("Cons.", &[StaticExceptionToken::orth("Cons.")]),
    StaticExceptionRule::new("Conss.", &[StaticExceptionToken::orth("Conss.")]),
    StaticExceptionRule::new("Cos.", &[StaticExceptionToken::orth("Cos.")]),
    StaticExceptionRule::new("Coss.", &[StaticExceptionToken::orth("Coss.")]),
    StaticExceptionRule::new("D.", &[StaticExceptionToken::orth("D.")]),
    StaticExceptionRule::new("D.N.", &[StaticExceptionToken::orth("D.N.")]),
    StaticExceptionRule::new("DAT.", &[StaticExceptionToken::orth("DAT.")]),
    StaticExceptionRule::new("DD.", &[StaticExceptionToken::orth("DD.")]),
    StaticExceptionRule::new("DEC.", &[StaticExceptionToken::orth("DEC.")]),
    StaticExceptionRule::new("DECEMB.", &[StaticExceptionToken::orth("DECEMB.")]),
    StaticExceptionRule::new("DECEMBR.", &[StaticExceptionToken::orth("DECEMBR.")]),
    StaticExceptionRule::new("Dat.", &[StaticExceptionToken::orth("Dat.")]),
    StaticExceptionRule::new("Dd.", &[StaticExceptionToken::orth("Dd.")]),
    StaticExceptionRule::new("Dec.", &[StaticExceptionToken::orth("Dec.")]),
    StaticExceptionRule::new("Decemb.", &[StaticExceptionToken::orth("Decemb.")]),
    StaticExceptionRule::new("Decembr.", &[StaticExceptionToken::orth("Decembr.")]),
    StaticExceptionRule::new("F.", &[StaticExceptionToken::orth("F.")]),
    StaticExceptionRule::new("FEB.", &[StaticExceptionToken::orth("FEB.")]),
    StaticExceptionRule::new("FEBR.", &[StaticExceptionToken::orth("FEBR.")]),
    StaticExceptionRule::new("FEBRUAR.", &[StaticExceptionToken::orth("FEBRUAR.")]),
    StaticExceptionRule::new("Feb.", &[StaticExceptionToken::orth("Feb.")]),
    StaticExceptionRule::new("Febr.", &[StaticExceptionToken::orth("Febr.")]),
    StaticExceptionRule::new("Februar.", &[StaticExceptionToken::orth("Februar.")]),
    StaticExceptionRule::new("IAN.", &[StaticExceptionToken::orth("IAN.")]),
    StaticExceptionRule::new("ID.", &[StaticExceptionToken::orth("ID.")]),
    StaticExceptionRule::new("IMP.", &[StaticExceptionToken::orth("IMP.")]),
    StaticExceptionRule::new("IMPP.", &[StaticExceptionToken::orth("IMPP.")]),
    StaticExceptionRule::new("IMPPP.", &[StaticExceptionToken::orth("IMPPP.")]),
    StaticExceptionRule::new("IUL.", &[StaticExceptionToken::orth("IUL.")]),
    StaticExceptionRule::new("IUN.", &[StaticExceptionToken::orth("IUN.")]),
    StaticExceptionRule::new("Ian.", &[StaticExceptionToken::orth("Ian.")]),
    StaticExceptionRule::new("Id.", &[StaticExceptionToken::orth("Id.")]),
    StaticExceptionRule::new("Imp.", &[StaticExceptionToken::orth("Imp.")]),
    StaticExceptionRule::new("Impp.", &[StaticExceptionToken::orth("Impp.")]),
    StaticExceptionRule::new("Imppp.", &[StaticExceptionToken::orth("Imppp.")]),
    StaticExceptionRule::new("Iul.", &[StaticExceptionToken::orth("Iul.")]),
    StaticExceptionRule::new("Iun.", &[StaticExceptionToken::orth("Iun.")]),
    StaticExceptionRule::new("K.", &[StaticExceptionToken::orth("K.")]),
    StaticExceptionRule::new("KAL.", &[StaticExceptionToken::orth("KAL.")]),
    StaticExceptionRule::new("Kal.", &[StaticExceptionToken::orth("Kal.")]),
    StaticExceptionRule::new("L.", &[StaticExceptionToken::orth("L.")]),
    StaticExceptionRule::new("M'.", &[StaticExceptionToken::orth("M'.")]),
    StaticExceptionRule::new("M.", &[StaticExceptionToken::orth("M.")]),
    StaticExceptionRule::new("MAI.", &[StaticExceptionToken::orth("MAI.")]),
    StaticExceptionRule::new("MAM.", &[StaticExceptionToken::orth("MAM.")]),
    StaticExceptionRule::new("MAR.", &[StaticExceptionToken::orth("MAR.")]),
    StaticExceptionRule::new("MART.", &[StaticExceptionToken::orth("MART.")]),
    StaticExceptionRule::new("MED.", &[StaticExceptionToken::orth("MED.")]),
    StaticExceptionRule::new("Mai.", &[StaticExceptionToken::orth("Mai.")]),
    StaticExceptionRule::new("Mam.", &[StaticExceptionToken::orth("Mam.")]),
    StaticExceptionRule::new("Mar.", &[StaticExceptionToken::orth("Mar.")]),
    StaticExceptionRule::new("Mart.", &[StaticExceptionToken::orth("Mart.")]),
    StaticExceptionRule::new("Med.", &[StaticExceptionToken::orth("Med.")]),
    StaticExceptionRule::new("N.", &[StaticExceptionToken::orth("N.")]),
    StaticExceptionRule::new("NN.", &[StaticExceptionToken::orth("NN.")]),
    StaticExceptionRule::new("NOB.", &[StaticExceptionToken::orth("NOB.")]),
    StaticExceptionRule::new("NON.", &[StaticExceptionToken::orth("NON.")]),
    StaticExceptionRule::new("NOU.", &[StaticExceptionToken::orth("NOU.")]),
    StaticExceptionRule::new("NOUEMB.", &[StaticExceptionToken::orth("NOUEMB.")]),
    StaticExceptionRule::new("NOV.", &[StaticExceptionToken::orth("NOV.")]),
    StaticExceptionRule::new("NOVEMB.", &[StaticExceptionToken::orth("NOVEMB.")]),
    StaticExceptionRule::new("Nn.", &[StaticExceptionToken::orth("Nn.")]),
    StaticExceptionRule::new("Nob.", &[StaticExceptionToken::orth("Nob.")]),
    StaticExceptionRule::new("Non.", &[StaticExceptionToken::orth("Non.")]),
    StaticExceptionRule::new("Nou.", &[StaticExceptionToken::orth("Nou.")]),
    StaticExceptionRule::new("Nouemb.", &[StaticExceptionToken::orth("Nouemb.")]),
    StaticExceptionRule::new("Nov.", &[StaticExceptionToken::orth("Nov.")]),
    StaticExceptionRule::new("Novemb.", &[StaticExceptionToken::orth("Novemb.")]),
    StaticExceptionRule::new("OCT.", &[StaticExceptionToken::orth("OCT.")]),
    StaticExceptionRule::new("OCTOB.", &[StaticExceptionToken::orth("OCTOB.")]),
    StaticExceptionRule::new("OPET.", &[StaticExceptionToken::orth("OPET.")]),
    StaticExceptionRule::new("ORD.", &[StaticExceptionToken::orth("ORD.")]),
    StaticExceptionRule::new("Oct.", &[StaticExceptionToken::orth("Oct.")]),
    StaticExceptionRule::new("Octob.", &[StaticExceptionToken::orth("Octob.")]),
    StaticExceptionRule::new("Opet.", &[StaticExceptionToken::orth("Opet.")]),
    StaticExceptionRule::new("Ord.", &[StaticExceptionToken::orth("Ord.")]),
    StaticExceptionRule::new("P.", &[StaticExceptionToken::orth("P.")]),
    StaticExceptionRule::new("PAUL.", &[StaticExceptionToken::orth("PAUL.")]),
    StaticExceptionRule::new("PF.", &[StaticExceptionToken::orth("PF.")]),
    StaticExceptionRule::new("PL.", &[StaticExceptionToken::orth("PL.")]),
    StaticExceptionRule::new("PLUR.", &[StaticExceptionToken::orth("PLUR.")]),
    StaticExceptionRule::new("POST.", &[StaticExceptionToken::orth("POST.")]),
    StaticExceptionRule::new("PP.", &[StaticExceptionToken::orth("PP.")]),
    StaticExceptionRule::new("PRID.", &[StaticExceptionToken::orth("PRID.")]),
    StaticExceptionRule::new("PRO.", &[StaticExceptionToken::orth("PRO.")]),
    StaticExceptionRule::new("PROCOS.", &[StaticExceptionToken::orth("PROCOS.")]),
    StaticExceptionRule::new("Paul.", &[StaticExceptionToken::orth("Paul.")]),
    StaticExceptionRule::new("Pf.", &[StaticExceptionToken::orth("Pf.")]),
    StaticExceptionRule::new("Pl.", &[StaticExceptionToken::orth("Pl.")]),
    StaticExceptionRule::new("Plur.", &[StaticExceptionToken::orth("Plur.")]),
    StaticExceptionRule::new("Post.", &[StaticExceptionToken::orth("Post.")]),
    StaticExceptionRule::new("Pp.", &[StaticExceptionToken::orth("Pp.")]),
    StaticExceptionRule::new("Prid.", &[StaticExceptionToken::orth("Prid.")]),
    StaticExceptionRule::new("Pro.", &[StaticExceptionToken::orth("Pro.")]),
    StaticExceptionRule::new("Procos.", &[StaticExceptionToken::orth("Procos.")]),
    StaticExceptionRule::new("Q.", &[StaticExceptionToken::orth("Q.")]),
    StaticExceptionRule::new("QUINT.", &[StaticExceptionToken::orth("QUINT.")]),
    StaticExceptionRule::new("Quint.", &[StaticExceptionToken::orth("Quint.")]),
    StaticExceptionRule::new("S.", &[StaticExceptionToken::orth("S.")]),
    StaticExceptionRule::new("S.C.", &[StaticExceptionToken::orth("S.C.")]),
    StaticExceptionRule::new("SCR.", &[StaticExceptionToken::orth("SCR.")]),
    StaticExceptionRule::new("SEPT.", &[StaticExceptionToken::orth("SEPT.")]),
    StaticExceptionRule::new("SEPTEMB.", &[StaticExceptionToken::orth("SEPTEMB.")]),
    StaticExceptionRule::new("SER.", &[StaticExceptionToken::orth("SER.")]),
    StaticExceptionRule::new("SERT.", &[StaticExceptionToken::orth("SERT.")]),
    StaticExceptionRule::new("SEX.", &[StaticExceptionToken::orth("SEX.")]),
    StaticExceptionRule::new("SEXT.", &[StaticExceptionToken::orth("SEXT.")]),
    StaticExceptionRule::new("ST.", &[StaticExceptionToken::orth("ST.")]),
    StaticExceptionRule::new("STA.", &[StaticExceptionToken::orth("STA.")]),
    StaticExceptionRule::new("SUFF.", &[StaticExceptionToken::orth("SUFF.")]),
    StaticExceptionRule::new("Scr.", &[StaticExceptionToken::orth("Scr.")]),
    StaticExceptionRule::new("Sept.", &[StaticExceptionToken::orth("Sept.")]),
    StaticExceptionRule::new("Septemb.", &[StaticExceptionToken::orth("Septemb.")]),
    StaticExceptionRule::new("Ser.", &[StaticExceptionToken::orth("Ser.")]),
    StaticExceptionRule::new("Sert.", &[StaticExceptionToken::orth("Sert.")]),
    StaticExceptionRule::new("Sex.", &[StaticExceptionToken::orth("Sex.")]),
    StaticExceptionRule::new("Sext.", &[StaticExceptionToken::orth("Sext.")]),
    StaticExceptionRule::new("St.", &[StaticExceptionToken::orth("St.")]),
    StaticExceptionRule::new("Sta.", &[StaticExceptionToken::orth("Sta.")]),
    StaticExceptionRule::new("Suff.", &[StaticExceptionToken::orth("Suff.")]),
    StaticExceptionRule::new("T.", &[StaticExceptionToken::orth("T.")]),
    StaticExceptionRule::new("TI.", &[StaticExceptionToken::orth("TI.")]),
    StaticExceptionRule::new("TRIB.", &[StaticExceptionToken::orth("TRIB.")]),
    StaticExceptionRule::new("Ti.", &[StaticExceptionToken::orth("Ti.")]),
    StaticExceptionRule::new("Trib.", &[StaticExceptionToken::orth("Trib.")]),
    StaticExceptionRule::new("U.", &[StaticExceptionToken::orth("U.")]),
    StaticExceptionRule::new("UOL.", &[StaticExceptionToken::orth("UOL.")]),
    StaticExceptionRule::new("UOP.", &[StaticExceptionToken::orth("UOP.")]),
    StaticExceptionRule::new("UU.", &[StaticExceptionToken::orth("UU.")]),
    StaticExceptionRule::new("Uol.", &[StaticExceptionToken::orth("Uol.")]),
    StaticExceptionRule::new("Uop.", &[StaticExceptionToken::orth("Uop.")]),
    StaticExceptionRule::new("Uu.", &[StaticExceptionToken::orth("Uu.")]),
    StaticExceptionRule::new("V.", &[StaticExceptionToken::orth("V.")]),
    StaticExceptionRule::new("VOL.", &[StaticExceptionToken::orth("VOL.")]),
    StaticExceptionRule::new("VOP.", &[StaticExceptionToken::orth("VOP.")]),
    StaticExceptionRule::new("VV.", &[StaticExceptionToken::orth("VV.")]),
    StaticExceptionRule::new("Vol.", &[StaticExceptionToken::orth("Vol.")]),
    StaticExceptionRule::new("Vop.", &[StaticExceptionToken::orth("Vop.")]),
    StaticExceptionRule::new("Vv.", &[StaticExceptionToken::orth("Vv.")]),
    StaticExceptionRule::new("a.d.", &[StaticExceptionToken::orth("a.d.")]),
    StaticExceptionRule::new("a.u.c.", &[StaticExceptionToken::orth("a.u.c.")]),
    StaticExceptionRule::new("aa.", &[StaticExceptionToken::orth("aa.")]),
    StaticExceptionRule::new("aaa.", &[StaticExceptionToken::orth("aaa.")]),
    StaticExceptionRule::new("acc.", &[StaticExceptionToken::orth("acc.")]),
    StaticExceptionRule::new("agr.", &[StaticExceptionToken::orth("agr.")]),
    StaticExceptionRule::new("ap.", &[StaticExceptionToken::orth("ap.")]),
    StaticExceptionRule::new("apr.", &[StaticExceptionToken::orth("apr.")]),
    StaticExceptionRule::new("april.", &[StaticExceptionToken::orth("april.")]),
    StaticExceptionRule::new("aug.", &[StaticExceptionToken::orth("aug.")]),
    StaticExceptionRule::new("caes.", &[StaticExceptionToken::orth("caes.")]),
    StaticExceptionRule::new("caess.", &[StaticExceptionToken::orth("caess.")]),
    StaticExceptionRule::new("cc.", &[StaticExceptionToken::orth("cc.")]),
    StaticExceptionRule::new("cn.", &[StaticExceptionToken::orth("cn.")]),
    StaticExceptionRule::new("coll.", &[StaticExceptionToken::orth("coll.")]),
    StaticExceptionRule::new("cons.", &[StaticExceptionToken::orth("cons.")]),
    StaticExceptionRule::new("conss.", &[StaticExceptionToken::orth("conss.")]),
    StaticExceptionRule::new("cos.", &[StaticExceptionToken::orth("cos.")]),
    StaticExceptionRule::new("coss.", &[StaticExceptionToken::orth("coss.")]),
    StaticExceptionRule::new("d.N.", &[StaticExceptionToken::orth("d.N.")]),
    StaticExceptionRule::new("d.n.", &[StaticExceptionToken::orth("d.n.")]),
    StaticExceptionRule::new("dat.", &[StaticExceptionToken::orth("dat.")]),
    StaticExceptionRule::new("dd.", &[StaticExceptionToken::orth("dd.")]),
    StaticExceptionRule::new("dec.", &[StaticExceptionToken::orth("dec.")]),
    StaticExceptionRule::new("decemb.", &[StaticExceptionToken::orth("decemb.")]),
    StaticExceptionRule::new("decembr.", &[StaticExceptionToken::orth("decembr.")]),
    StaticExceptionRule::new("feb.", &[StaticExceptionToken::orth("feb.")]),
    StaticExceptionRule::new("febr.", &[StaticExceptionToken::orth("febr.")]),
    StaticExceptionRule::new("februar.", &[StaticExceptionToken::orth("februar.")]),
    StaticExceptionRule::new("ian.", &[StaticExceptionToken::orth("ian.")]),
    StaticExceptionRule::new("id.", &[StaticExceptionToken::orth("id.")]),
    StaticExceptionRule::new("imp.", &[StaticExceptionToken::orth("imp.")]),
    StaticExceptionRule::new("impp.", &[StaticExceptionToken::orth("impp.")]),
    StaticExceptionRule::new("imppp.", &[StaticExceptionToken::orth("imppp.")]),
    StaticExceptionRule::new("iul.", &[StaticExceptionToken::orth("iul.")]),
    StaticExceptionRule::new("iun.", &[StaticExceptionToken::orth("iun.")]),
    StaticExceptionRule::new("kal.", &[StaticExceptionToken::orth("kal.")]),
    StaticExceptionRule::new("m'.", &[StaticExceptionToken::orth("m'.")]),
    StaticExceptionRule::new("mai.", &[StaticExceptionToken::orth("mai.")]),
    StaticExceptionRule::new("mam.", &[StaticExceptionToken::orth("mam.")]),
    StaticExceptionRule::new("mar.", &[StaticExceptionToken::orth("mar.")]),
    StaticExceptionRule::new("mart.", &[StaticExceptionToken::orth("mart.")]),
    StaticExceptionRule::new(
        "mecum",
        &[
            StaticExceptionToken::orth("me"),
            StaticExceptionToken::orth("cum"),
        ],
    ),
    StaticExceptionRule::new("med.", &[StaticExceptionToken::orth("med.")]),
    StaticExceptionRule::new("nn.", &[StaticExceptionToken::orth("nn.")]),
    StaticExceptionRule::new("nob.", &[StaticExceptionToken::orth("nob.")]),
    StaticExceptionRule::new(
        "nobiscum",
        &[
            StaticExceptionToken::orth("nobis"),
            StaticExceptionToken::orth("cum"),
        ],
    ),
    StaticExceptionRule::new("non.", &[StaticExceptionToken::orth("non.")]),
    StaticExceptionRule::new("nou.", &[StaticExceptionToken::orth("nou.")]),
    StaticExceptionRule::new("nouemb.", &[StaticExceptionToken::orth("nouemb.")]),
    StaticExceptionRule::new("nov.", &[StaticExceptionToken::orth("nov.")]),
    StaticExceptionRule::new("novemb.", &[StaticExceptionToken::orth("novemb.")]),
    StaticExceptionRule::new("oct.", &[StaticExceptionToken::orth("oct.")]),
    StaticExceptionRule::new("octob.", &[StaticExceptionToken::orth("octob.")]),
    StaticExceptionRule::new("opet.", &[StaticExceptionToken::orth("opet.")]),
    StaticExceptionRule::new("ord.", &[StaticExceptionToken::orth("ord.")]),
    StaticExceptionRule::new("paul.", &[StaticExceptionToken::orth("paul.")]),
    StaticExceptionRule::new("pf.", &[StaticExceptionToken::orth("pf.")]),
    StaticExceptionRule::new("pl.", &[StaticExceptionToken::orth("pl.")]),
    StaticExceptionRule::new("plur.", &[StaticExceptionToken::orth("plur.")]),
    StaticExceptionRule::new("post.", &[StaticExceptionToken::orth("post.")]),
    StaticExceptionRule::new("pp.", &[StaticExceptionToken::orth("pp.")]),
    StaticExceptionRule::new("prid.", &[StaticExceptionToken::orth("prid.")]),
    StaticExceptionRule::new("pro.", &[StaticExceptionToken::orth("pro.")]),
    StaticExceptionRule::new("procos.", &[StaticExceptionToken::orth("procos.")]),
    StaticExceptionRule::new("quint.", &[StaticExceptionToken::orth("quint.")]),
    StaticExceptionRule::new("s.c.", &[StaticExceptionToken::orth("s.c.")]),
    StaticExceptionRule::new("scr.", &[StaticExceptionToken::orth("scr.")]),
    StaticExceptionRule::new("sept.", &[StaticExceptionToken::orth("sept.")]),
    StaticExceptionRule::new("septemb.", &[StaticExceptionToken::orth("septemb.")]),
    StaticExceptionRule::new("ser.", &[StaticExceptionToken::orth("ser.")]),
    StaticExceptionRule::new("sert.", &[StaticExceptionToken::orth("sert.")]),
    StaticExceptionRule::new("sex.", &[StaticExceptionToken::orth("sex.")]),
    StaticExceptionRule::new("sext.", &[StaticExceptionToken::orth("sext.")]),
    StaticExceptionRule::new("st.", &[StaticExceptionToken::orth("st.")]),
    StaticExceptionRule::new("sta.", &[StaticExceptionToken::orth("sta.")]),
    StaticExceptionRule::new("suff.", &[StaticExceptionToken::orth("suff.")]),
    StaticExceptionRule::new(
        "tecum",
        &[
            StaticExceptionToken::orth("te"),
            StaticExceptionToken::orth("cum"),
        ],
    ),
    StaticExceptionRule::new("ti.", &[StaticExceptionToken::orth("ti.")]),
    StaticExceptionRule::new("trib.", &[StaticExceptionToken::orth("trib.")]),
    StaticExceptionRule::new(
        "uobiscum",
        &[
            StaticExceptionToken::orth("uobis"),
            StaticExceptionToken::orth("cum"),
        ],
    ),
    StaticExceptionRule::new("uol.", &[StaticExceptionToken::orth("uol.")]),
    StaticExceptionRule::new("uop.", &[StaticExceptionToken::orth("uop.")]),
    StaticExceptionRule::new("uu.", &[StaticExceptionToken::orth("uu.")]),
    StaticExceptionRule::new(
        "vobiscum",
        &[
            StaticExceptionToken::orth("vobis"),
            StaticExceptionToken::orth("cum"),
        ],
    ),
    StaticExceptionRule::new("vol.", &[StaticExceptionToken::orth("vol.")]),
    StaticExceptionRule::new("vop.", &[StaticExceptionToken::orth("vop.")]),
    StaticExceptionRule::new("vv.", &[StaticExceptionToken::orth("vv.")]),
];

/// Latin stop-word table.
const STOP_WORDS: &[&str] = &[
    "ab",
    "ac",
    "ad",
    "adhuc",
    "aliqui",
    "aliquis",
    "an",
    "ante",
    "apud",
    "at",
    "atque",
    "aut",
    "autem",
    "cum",
    "cur",
    "de",
    "deinde",
    "dum",
    "ego",
    "enim",
    "ergo",
    "es",
    "est",
    "et",
    "etiam",
    "etsi",
    "ex",
    "fio",
    "haud",
    "hic",
    "iam",
    "idem",
    "igitur",
    "ille",
    "in",
    "infra",
    "inter",
    "interim",
    "ipse",
    "is",
    "ita",
    "magis",
    "modo",
    "mox",
    "nam",
    "ne",
    "nec",
    "necque",
    "neque",
    "nisi",
    "non",
    "nos",
    "o",
    "ob",
    "per",
    "possum",
    "post",
    "pro",
    "quae",
    "quam",
    "quare",
    "qui",
    "quia",
    "quicumque",
    "quidem",
    "quilibet",
    "quis",
    "quisnam",
    "quisquam",
    "quisque",
    "quisquis",
    "quo",
    "quoniam",
    "sed",
    "si",
    "sic",
    "sive",
    "sub",
    "sui",
    "sum",
    "super",
    "suus",
    "tam",
    "tamen",
    "trans",
    "tu",
    "tum",
    "ubi",
    "uel",
    "uero",
    "vel",
    "vero",
];

/// Latin cardinal number words (including u/v variants).
const NUM_WORDS: &[&str] = &[
    "centum",
    "decem",
    "duae",
    "ducenta",
    "ducentae",
    "ducenti",
    "duo",
    "duodecim",
    "duodeuiginti",
    "duodeviginti",
    "mille",
    "nonaginta",
    "nongenta",
    "nongentae",
    "nongenti",
    "nouem",
    "novem",
    "octingenta",
    "octingentae",
    "octingenti",
    "octo",
    "octoginta",
    "quadraginta",
    "quadringenta",
    "quadringentae",
    "quadringenti",
    "quattuor",
    "quattuordecim",
    "quindecim",
    "quingenta",
    "quingentae",
    "quingenti",
    "quinquaginta",
    "quinque",
    "sedecim",
    "septem",
    "septendecim",
    "septingenta",
    "septingentae",
    "septingenti",
    "septuaginta",
    "sescenta",
    "sescentae",
    "sescenti",
    "sex",
    "sexaginta",
    "trecenta",
    "trecentae",
    "trecenti",
    "tredecim",
    "tres",
    "tria",
    "triginta",
    "uiginti",
    "una",
    "undecim",
    "undeuiginti",
    "undeviginti",
    "unum",
    "unus",
    "viginti",
];

/// Latin ordinal number words (including u/v variants).
const ORDINAL_WORDS: &[&str] = &[
    "centesima",
    "centesimum",
    "centesimus",
    "decima",
    "decimum",
    "decimus",
    "ducentesima",
    "ducentesimum",
    "ducentesimus",
    "duodecima",
    "duodecimum",
    "duodecimus",
    "duodeuicesima",
    "duodeuicesimum",
    "duodeuicesimus",
    "duodevicesima",
    "duodevicesimum",
    "duodevicesimus",
    "millesima",
    "millesimum",
    "millesimus",
    "nona",
    "nonagesima",
    "nonagesimum",
    "nonagesimus",
    "nongentesima",
    "nongentesimum",
    "nongentesimus",
    "nonum",
    "nonus",
    "octaua",
    "octauum",
    "octauus",
    "octava",
    "octavum",
    "octavus",
    "octingentesima",
    "octingentesimum",
    "octingentesimus",
    "octogesima",
    "octogesimum",
    "octogesimus",
    "prima",
    "primum",
    "primus",
    "quadragesima",
    "quadragesimum",
    "quadragesimus",
    "quadringentesima",
    "quadringentesimum",
    "quadringentesimus",
    "quarta",
    "quartum",
    "quartus",
    "quingentesima",
    "quingentesimum",
    "quingentesimus",
    "quinquagesima",
    "quinquagesimum",
    "quinquagesimus",
    "quinta",
    "quintum",
    "quintus",
    "secunda",
    "secundum",
    "secundus",
    "septima",
    "septimum",
    "septimus",
    "septingentesima",
    "septingentesimum",
    "septingentesimus",
    "septuagesima",
    "septuagesimum",
    "septuagesimus",
    "sescentesima",
    "sescentesimum",
    "sescentesimus",
    "sexagesima",
    "sexagesimum",
    "sexagesimus",
    "sexta",
    "sextum",
    "sextus",
    "tertia",
    "tertium",
    "tertius",
    "trecentesima",
    "trecentesimum",
    "trecentesimus",
    "tricesima",
    "tricesimum",
    "tricesimus",
    "uicesima",
    "uicesimum",
    "uicesimus",
    "undecima",
    "undecimum",
    "undecimus",
    "undeuicesima",
    "undeuicesimum",
    "undeuicesimus",
    "undevicesima",
    "undevicesimum",
    "undevicesimus",
    "vicesima",
    "vicesimum",
    "vicesimus",
];

/// Classical Latin non-enclitic lexical forms folded to lowercase with `v -> u`.
const LATIN_ENCLITIC_EXCEPTIONS: &[&str] = &[
    "absque",
    "abusque",
    "actiue",
    "adaeque",
    "aeque",
    "aeterne",
    "agmine",
    "alterne",
    "ambigue",
    "amne",
    "anne",
    "antique",
    "assidue",
    "atque",
    "aue",
    "bene",
    "boue",
    "breue",
    "cane",
    "carmine",
    "caue",
    "certamine",
    "ciue",
    "claue",
    "collinque",
    "commune",
    "concoque",
    "congrue",
    "continue",
    "contorque",
    "coque",
    "crimine",
    "crine",
    "cuique",
    "cuiusque",
    "culmine",
    "delinque",
    "denique",
    "deque",
    "derelinque",
    "detorque",
    "discrimine",
    "distorque",
    "diurne",
    "examine",
    "exigue",
    "externe",
    "extorque",
    "faue",
    "femine",
    "fine",
    "flumine",
    "foramine",
    "foue",
    "fraterne",
    "fulmine",
    "gramine",
    "graue",
    "hestierne",
    "hodierne",
    "homine",
    "humane",
    "igne",
    "immane",
    "immune",
    "importune",
    "impune",
    "inane",
    "inferne",
    "ingenue",
    "inhumane",
    "inique",
    "innocue",
    "interne",
    "intorque",
    "ioue",
    "itaque",
    "legumine",
    "leue",
    "limine",
    "lingue",
    "longinque",
    "lumine",
    "mane",
    "materne",
    "moue",
    "mutue",
    "naue",
    "neque",
    "neue",
    "niue",
    "nocturne",
    "nomine",
    "noue",
    "numine",
    "oblique",
    "obtorque",
    "oliue",
    "omine",
    "omne",
    "opportune",
    "ordine",
    "origine",
    "oue",
    "paene",
    "pane",
    "passiue",
    "paterne",
    "pectine",
    "pene",
    "perpetue",
    "perspicue",
    "pingue",
    "plane",
    "pleraeque",
    "pleraque",
    "plerique",
    "plerumque",
    "pone",
    "praetorque",
    "promiscue",
    "propinque",
    "quaecumque",
    "quaeque",
    "quamque",
    "quaque",
    "quarumque",
    "quasque",
    "quemque",
    "quibusque",
    "quicumque",
    "quidcumque",
    "quidque",
    "quinque",
    "quiscumque",
    "quisque",
    "quodcumque",
    "quodque",
    "quoque",
    "quorumque",
    "quosque",
    "quotusquisque",
    "quousque",
    "relinque",
    "retorque",
    "salue",
    "sane",
    "sanguine",
    "semine",
    "sempiterne",
    "sine",
    "siue",
    "solue",
    "strenue",
    "suaue",
    "superflue",
    "superne",
    "susque",
    "tegmine",
    "tenue",
    "termine",
    "torque",
    "uacue",
    "ubicumque",
    "ubique",
    "ue",
    "uelamine",
    "uirgine",
    "uiue",
    "unaquaeque",
    "undecumque",
    "undique",
    "ungue",
    "unumquodque",
    "unusquisque",
    "uolue",
    "uolumine",
    "uoue",
    "urbane",
    "usque",
    "utercumque",
    "uterque",
    "utique",
    "utraque",
    "utrimque",
    "utrumque",
];

/// Pure-Rust ASCII parser matching `(?i)^(?=[MDCLXVI])M*(C[MD]|D?C{0,4})(X[CL]|L?X{0,4})(I[XV]|V?I{0,4})$`.
fn is_latin_roman_numeral(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].eq_ignore_ascii_case(&b'M') {
        i += 1;
    }
    i = consume_roman_tier(bytes, i, b'C', b'D', b'M');
    i = consume_roman_tier(bytes, i, b'X', b'L', b'C');
    i = consume_roman_tier(bytes, i, b'I', b'V', b'X');
    i == bytes.len()
}

fn consume_roman_tier(bytes: &[u8], start: usize, unit: u8, five: u8, ten: u8) -> usize {
    if start + 1 < bytes.len()
        && bytes[start].eq_ignore_ascii_case(&unit)
        && (bytes[start + 1].eq_ignore_ascii_case(&five)
            || bytes[start + 1].eq_ignore_ascii_case(&ten))
    {
        return start + 2;
    }
    let mut i = start;
    if i < bytes.len() && bytes[i].eq_ignore_ascii_case(&five) {
        i += 1;
    }
    let mut count = 0usize;
    while count < 4 && i < bytes.len() && bytes[i].eq_ignore_ascii_case(&unit) {
        i += 1;
        count += 1;
    }
    i
}

fn la_like_num(text: &str) -> bool {
    if lex_attrs::is_digit(text) {
        return true;
    }
    if is_latin_roman_numeral(text) {
        return true;
    }
    let lower = text.to_lowercase();
    NUM_WORDS.binary_search(&lower.as_str()).is_ok()
        || ORDINAL_WORDS.binary_search(&lower.as_str()).is_ok()
}

/// Builds the declarative [`RulePackSpec`] for Latin (`la`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("la");
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = STOP_WORDS;
    spec.like_num = Some(la_like_num);
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Latin (`la`).
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn la_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    Ok(Arc::new(RulePackLanguageSpec::try_new(rule_pack_spec())?))
}

/// Alias for [`la_language_spec`] used by the uniform Archetype A router.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if rule-pack validation fails.
pub fn language_spec() -> Result<Arc<dyn LanguageSpec>> {
    la_language_spec()
}

/// Configuration options for optional Classical Latin enclitic splitting (`-que`, `-ne`, `-ve`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatinEncliticOptions {
    /// Split conjunctive enclitic `-que` / `-qve` (`"populusque"` -> `("populus", "que")`).
    pub split_que: bool,
    /// Split interrogative enclitic `-ne` (`"videsne"` -> `("vides", "ne")`).
    pub split_ne: bool,
    /// Split disjunctive enclitic `-ve` / `-ue` (`"plusve"` -> `("plus", "ve")`).
    pub split_ve: bool,
    /// Additional caller-supplied unsplit lexical exceptions (matched case- and `u`/`v`-insensitively).
    pub extra_exceptions: BTreeSet<String>,
}

impl Default for LatinEncliticOptions {
    fn default() -> Self {
        Self {
            split_que: true,
            split_ne: true,
            split_ve: true,
            extra_exceptions: BTreeSet::new(),
        }
    }
}

impl LatinEncliticOptions {
    /// Creates default [`LatinEncliticOptions`] with `-que`, `-ne`, and `-ve` splitting enabled.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables or disables `-que` / `-qve` splitting.
    #[must_use]
    pub const fn with_que(mut self, enabled: bool) -> Self {
        self.split_que = enabled;
        self
    }

    /// Enables or disables `-ne` splitting.
    #[must_use]
    pub const fn with_ne(mut self, enabled: bool) -> Self {
        self.split_ne = enabled;
        self
    }

    /// Enables or disables `-ve` splitting.
    #[must_use]
    pub const fn with_ve(mut self, enabled: bool) -> Self {
        self.split_ve = enabled;
        self
    }

    /// Registers an additional unsplit lexical exception word.
    #[must_use]
    pub fn with_extra_exception(mut self, word: impl Into<String>) -> Self {
        let folded = fold_latin_uv_lower(&word.into());
        if !folded.is_empty() {
            self.extra_exceptions.insert(folded);
        }
        self
    }
}

fn fold_latin_uv_lower(word: &str) -> String {
    word.to_lowercase().replace('v', "u")
}

/// Splits an alphabetic Latin `word` into `(stem, enclitic)` slices according to `opts`,
/// returning `None` when `word` belongs to the unsplit Classical Latin exception lexicon or
/// carries no enabled enclitic suffix.
#[must_use]
pub fn split_latin_enclitic<'a>(
    word: &'a str,
    opts: &LatinEncliticOptions,
) -> Option<(&'a str, &'a str)> {
    if word.is_empty() || !word.chars().all(char::is_alphabetic) {
        return None;
    }

    let folded = fold_latin_uv_lower(word);
    if LATIN_ENCLITIC_EXCEPTIONS
        .binary_search(&folded.as_str())
        .is_ok()
        || opts.extra_exceptions.contains(&folded)
    {
        return None;
    }

    let char_indices: Vec<(usize, char)> = word.char_indices().collect();
    let n = char_indices.len();

    if opts.split_que && n >= 5 {
        let split_byte = char_indices[n - 3].0;
        let tail_folded = fold_latin_uv_lower(&word[split_byte..]);
        if tail_folded == "que" {
            return Some((&word[..split_byte], &word[split_byte..]));
        }
    }

    if opts.split_ne && n >= 4 {
        let split_byte = char_indices[n - 2].0;
        let tail_folded = fold_latin_uv_lower(&word[split_byte..]);
        if tail_folded == "ne" {
            return Some((&word[..split_byte], &word[split_byte..]));
        }
    }

    if opts.split_ve && n >= 4 {
        let split_byte = char_indices[n - 2].0;
        let tail = &word[split_byte..];
        let prev_lower = char_indices[n - 3].1.to_ascii_lowercase();
        let is_ve = tail.eq_ignore_ascii_case("ve")
            || (tail.eq_ignore_ascii_case("ue") && matches!(prev_lower, 's' | 'r' | 'm' | 't'));
        if is_ve {
            return Some((&word[..split_byte], &word[split_byte..]));
        }
    }

    None
}

/// Segments a [`NormalizedView`] of Latin text into lossless original-byte [`RawMorphemeSpan`]s,
/// splitting punctuation and enabled Classical Latin enclitics (`-que`, `-ne`, `-ve`) while
/// projecting every span back onto `view.original()`.
///
/// # Errors
///
/// Returns [`spacy_infra::error::SpacyError::InvalidInput`] if `view.original()` exceeds
/// `limits.max_input_bytes` or if reverse byte projection fails.
pub fn segment_latin_enclitic_spans(
    view: &NormalizedView<'_>,
    opts: &LatinEncliticOptions,
    limits: &SegmenterLimits,
) -> Result<Vec<RawMorphemeSpan>> {
    limits.validate_input_len(view.original())?;
    let norm = view.as_str();
    let mut spans = Vec::new();
    let mut cursor = 0usize;
    let bytes = norm.as_bytes();

    while cursor < bytes.len() {
        let Some(ch) = norm[cursor..].chars().next() else {
            break;
        };
        if ch.is_whitespace() {
            cursor += ch.len_utf8();
            continue;
        }

        if ch.is_alphabetic() {
            let start = cursor;
            while cursor < bytes.len() {
                let Some(c) = norm[cursor..].chars().next() else {
                    break;
                };
                if c.is_alphabetic() {
                    cursor += c.len_utf8();
                } else {
                    break;
                }
            }
            let word = &norm[start..cursor];
            if let Some((stem, _enclitic)) = split_latin_enclitic(word, opts) {
                let mid = start + stem.len();
                let stem_orig = view.project_to_original(start..mid)?;
                let enc_orig = view.project_to_original(mid..cursor)?;
                spans.push(RawMorphemeSpan::new(stem_orig, "LA_STEM"));
                spans.push(RawMorphemeSpan::new(enc_orig, "LA_ENCLITIC"));
            } else {
                let word_orig = view.project_to_original(start..cursor)?;
                spans.push(RawMorphemeSpan::new(word_orig, "LA_WORD"));
            }
        } else {
            let start = cursor;
            cursor += ch.len_utf8();
            let punct_orig = view.project_to_original(start..cursor)?;
            spans.push(RawMorphemeSpan::new(punct_orig, "LA_PUNCT"));
        }
    }

    Ok(spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::build_lossless_doc;
    use spacy_core::vocab::Vocab;

    #[test]
    fn latin_baseline_rule_pack_preserves_spacy_parity_and_roman_numerals() {
        let spec = la_language_spec().unwrap();
        let defaults = spec.defaults();
        assert_eq!(defaults.prefixes.len(), 120);
        assert_eq!(defaults.suffixes.len(), 83);
        assert_eq!(defaults.infixes.len(), 8);
        assert_eq!(defaults.tokenizer_exceptions.len(), 437);
        assert_eq!(defaults.stop_words.len(), 92);

        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(Arc::clone(&vocab)).unwrap();
        let text = "Senatus populusque Romanus nobiscum Kal. Ian. A.U.C.";
        let doc = tok.tokenize(text).unwrap();
        assert_eq!(doc.text(), text);
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "Senatus",
                "populusque",
                "Romanus",
                "nobis",
                "cum",
                "Kal.",
                "Ian.",
                "A.U.C."
            ]
        );

        assert!(vocab.get_str("MMXXII").unwrap().like_num());
        assert!(vocab.get_str("IIII").unwrap().like_num());
        assert!(vocab.get_str("ix").unwrap().like_num());
        assert!(vocab.get_str("QUATTUOR").unwrap().like_num());
        assert!(vocab.get_str("tertius").unwrap().like_num());
        assert!(!vocab.get_str("MMXX11").unwrap().like_num());
        assert!(!vocab.get_str("canis").unwrap().like_num());
    }

    #[test]
    fn latin_optional_enclitic_splitter_protects_exceptions_and_reconstructs_losslessly() {
        let opts = LatinEncliticOptions::new();
        assert_eq!(
            split_latin_enclitic("populusque", &opts),
            Some(("populus", "que"))
        );
        assert_eq!(
            split_latin_enclitic("POPVLVSQVE", &opts),
            Some(("POPVLVS", "QVE"))
        );
        assert_eq!(
            split_latin_enclitic("videsne", &opts),
            Some(("vides", "ne"))
        );
        assert_eq!(split_latin_enclitic("plusve", &opts), Some(("plus", "ve")));
        assert_eq!(split_latin_enclitic("plusue", &opts), Some(("plus", "ue")));

        for protected in [
            "neque", "atque", "ATQVE", "ubique", "vbique", "itaque", "plerique", "quisque",
            "quaeque", "quodque", "undique", "utique", "vtiqve", "sine", "bene", "paene", "sane",
            "ve", "VE", "ue",
        ] {
            assert_eq!(
                split_latin_enclitic(protected, &opts),
                None,
                "expected {protected} to remain unsplit"
            );
        }

        let text = "Senatus populusque Romanus, atque ubique videsne plusve?";
        let view = NormalizedView::identity(text);
        let spans =
            segment_latin_enclitic_spans(&view, &opts, &SegmenterLimits::default()).unwrap();
        let doc = build_lossless_doc(Arc::new(Vocab::new()), text, &spans).unwrap();
        assert_eq!(doc.text(), text);
        let tokens: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            tokens,
            vec![
                "Senatus", "populus", "que", "Romanus", ",", "atque", "ubique", "vides", "ne",
                "plus", "ve", "?"
            ]
        );
    }
}
