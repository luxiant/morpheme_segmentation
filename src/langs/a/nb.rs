//! Norwegian Bokmal (`nb`) Archetype A rule-pack language specification.
//!
//! Provides static Norwegian Bokmal ordinal- and possessive-preserving punctuation rules,
//! abbreviation exceptions, and stop words aligned with `spacy.lang.nb.Norwegian`.

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;
use spacy_language::defaults::char_classes::{
    alpha, alpha_lower, alpha_upper, concat_quotes, currency, list_currency, list_ellipses,
    list_icons, list_punct, list_quotes, punct, units,
};

use crate::engines::rule_pack::{
    RulePackLanguageSpec, RulePackSpec, StaticExceptionRule, StaticExceptionToken,
};

// DD:DQ-20 — Compile offline-extracted Norwegian Bokmal (nb) rules as deterministic static Rust tables.
// DD:DQ-21 — Strip literal ° from Norwegian icon classes and exclude 0-9 from period suffixes.
// DD:DQ-23 — Assemble Norwegian Bokmal LanguageDefaults and LanguageSpec via RulePackSpec::into_defaults.

const EXCEPTIONS: &[StaticExceptionRule] = &[
    StaticExceptionRule::new("Ap.", &[StaticExceptionToken::orth("Ap.")]),
    StaticExceptionRule::new("Aq.", &[StaticExceptionToken::orth("Aq.")]),
    StaticExceptionRule::new("Ca.", &[StaticExceptionToken::orth("Ca.")]),
    StaticExceptionRule::new("Chr.", &[StaticExceptionToken::orth("Chr.")]),
    StaticExceptionRule::new("Co.", &[StaticExceptionToken::orth("Co.")]),
    StaticExceptionRule::new("Dr.", &[StaticExceptionToken::orth("Dr.")]),
    StaticExceptionRule::new("F.eks.", &[StaticExceptionToken::orth("F.eks.")]),
    StaticExceptionRule::new("Fr.p.", &[StaticExceptionToken::orth("Fr.p.")]),
    StaticExceptionRule::new("Frp.", &[StaticExceptionToken::orth("Frp.")]),
    StaticExceptionRule::new("Grl.", &[StaticExceptionToken::orth("Grl.")]),
    StaticExceptionRule::new("Kr.", &[StaticExceptionToken::orth("Kr.")]),
    StaticExceptionRule::new("Kr.F.", &[StaticExceptionToken::orth("Kr.F.")]),
    StaticExceptionRule::new("Kr.F.s", &[StaticExceptionToken::orth("Kr.F.s")]),
    StaticExceptionRule::new("Mr.", &[StaticExceptionToken::orth("Mr.")]),
    StaticExceptionRule::new("Mrs.", &[StaticExceptionToken::orth("Mrs.")]),
    StaticExceptionRule::new("Pb.", &[StaticExceptionToken::orth("Pb.")]),
    StaticExceptionRule::new("Pr.", &[StaticExceptionToken::orth("Pr.")]),
    StaticExceptionRule::new("Sp.", &[StaticExceptionToken::orth("Sp.")]),
    StaticExceptionRule::new("St.", &[StaticExceptionToken::orth("St.")]),
    StaticExceptionRule::new("a.m.", &[StaticExceptionToken::orth("a.m.")]),
    StaticExceptionRule::new("ad.", &[StaticExceptionToken::orth("ad.")]),
    StaticExceptionRule::new("adm.dir.", &[StaticExceptionToken::orth("adm.dir.")]),
    StaticExceptionRule::new("andelsnr", &[StaticExceptionToken::orth("andelsnr")]),
    StaticExceptionRule::new("apr.", &[StaticExceptionToken::with_norm("apr.", "april")]),
    StaticExceptionRule::new("aug.", &[StaticExceptionToken::with_norm("aug.", "august")]),
    StaticExceptionRule::new("b.c.", &[StaticExceptionToken::orth("b.c.")]),
    StaticExceptionRule::new("bl.a.", &[StaticExceptionToken::orth("bl.a.")]),
    StaticExceptionRule::new("bla.", &[StaticExceptionToken::orth("bla.")]),
    StaticExceptionRule::new("bm.", &[StaticExceptionToken::orth("bm.")]),
    StaticExceptionRule::new("bnr.", &[StaticExceptionToken::orth("bnr.")]),
    StaticExceptionRule::new("bto.", &[StaticExceptionToken::orth("bto.")]),
    StaticExceptionRule::new("c.c.", &[StaticExceptionToken::orth("c.c.")]),
    StaticExceptionRule::new("ca.", &[StaticExceptionToken::orth("ca.")]),
    StaticExceptionRule::new("cand.mag.", &[StaticExceptionToken::orth("cand.mag.")]),
    StaticExceptionRule::new("co.", &[StaticExceptionToken::orth("co.")]),
    StaticExceptionRule::new("d.d.", &[StaticExceptionToken::orth("d.d.")]),
    StaticExceptionRule::new("d.m.", &[StaticExceptionToken::orth("d.m.")]),
    StaticExceptionRule::new("d.y.", &[StaticExceptionToken::orth("d.y.")]),
    StaticExceptionRule::new("dept.", &[StaticExceptionToken::orth("dept.")]),
    StaticExceptionRule::new(
        "des.",
        &[StaticExceptionToken::with_norm("des.", "desember")],
    ),
    StaticExceptionRule::new("dr.", &[StaticExceptionToken::orth("dr.")]),
    StaticExceptionRule::new("dr.med.", &[StaticExceptionToken::orth("dr.med.")]),
    StaticExceptionRule::new("dr.philos.", &[StaticExceptionToken::orth("dr.philos.")]),
    StaticExceptionRule::new("dr.psychol.", &[StaticExceptionToken::orth("dr.psychol.")]),
    StaticExceptionRule::new("dvs.", &[StaticExceptionToken::orth("dvs.")]),
    StaticExceptionRule::new("e.Kr.", &[StaticExceptionToken::orth("e.Kr.")]),
    StaticExceptionRule::new("e.l.", &[StaticExceptionToken::orth("e.l.")]),
    StaticExceptionRule::new("eg.", &[StaticExceptionToken::orth("eg.")]),
    StaticExceptionRule::new("ekskl.", &[StaticExceptionToken::orth("ekskl.")]),
    StaticExceptionRule::new("el.", &[StaticExceptionToken::orth("el.")]),
    StaticExceptionRule::new("et.", &[StaticExceptionToken::orth("et.")]),
    StaticExceptionRule::new("etc.", &[StaticExceptionToken::orth("etc.")]),
    StaticExceptionRule::new("etg.", &[StaticExceptionToken::orth("etg.")]),
    StaticExceptionRule::new("ev.", &[StaticExceptionToken::orth("ev.")]),
    StaticExceptionRule::new("evt.", &[StaticExceptionToken::orth("evt.")]),
    StaticExceptionRule::new("f.Kr.", &[StaticExceptionToken::orth("f.Kr.")]),
    StaticExceptionRule::new("f.eks.", &[StaticExceptionToken::orth("f.eks.")]),
    StaticExceptionRule::new("f.o.m.", &[StaticExceptionToken::orth("f.o.m.")]),
    StaticExceptionRule::new(
        "feb.",
        &[StaticExceptionToken::with_norm("feb.", "februar")],
    ),
    StaticExceptionRule::new("fhv.", &[StaticExceptionToken::orth("fhv.")]),
    StaticExceptionRule::new("fk.", &[StaticExceptionToken::orth("fk.")]),
    StaticExceptionRule::new("foreg.", &[StaticExceptionToken::orth("foreg.")]),
    StaticExceptionRule::new("fork.", &[StaticExceptionToken::orth("fork.")]),
    StaticExceptionRule::new("fv.", &[StaticExceptionToken::orth("fv.")]),
    StaticExceptionRule::new("fvt.", &[StaticExceptionToken::orth("fvt.")]),
    StaticExceptionRule::new("gl.", &[StaticExceptionToken::orth("gl.")]),
    StaticExceptionRule::new("gno.", &[StaticExceptionToken::orth("gno.")]),
    StaticExceptionRule::new("gnr.", &[StaticExceptionToken::orth("gnr.")]),
    StaticExceptionRule::new("grl.", &[StaticExceptionToken::orth("grl.")]),
    StaticExceptionRule::new("gt.", &[StaticExceptionToken::orth("gt.")]),
    StaticExceptionRule::new("h.r.adv.", &[StaticExceptionToken::orth("h.r.adv.")]),
    StaticExceptionRule::new("hhv.", &[StaticExceptionToken::orth("hhv.")]),
    StaticExceptionRule::new("hoh.", &[StaticExceptionToken::orth("hoh.")]),
    StaticExceptionRule::new("hr.", &[StaticExceptionToken::orth("hr.")]),
    StaticExceptionRule::new("ifb.", &[StaticExceptionToken::orth("ifb.")]),
    StaticExceptionRule::new("ifm.", &[StaticExceptionToken::orth("ifm.")]),
    StaticExceptionRule::new("iht.", &[StaticExceptionToken::orth("iht.")]),
    StaticExceptionRule::new("inkl.", &[StaticExceptionToken::orth("inkl.")]),
    StaticExceptionRule::new("istf.", &[StaticExceptionToken::orth("istf.")]),
    StaticExceptionRule::new("jan.", &[StaticExceptionToken::with_norm("jan.", "januar")]),
    StaticExceptionRule::new("jf.", &[StaticExceptionToken::orth("jf.")]),
    StaticExceptionRule::new("jr.", &[StaticExceptionToken::orth("jr.")]),
    StaticExceptionRule::new("jul.", &[StaticExceptionToken::with_norm("jul.", "juli")]),
    StaticExceptionRule::new("jun.", &[StaticExceptionToken::orth("jun.")]),
    StaticExceptionRule::new("juris.", &[StaticExceptionToken::orth("juris.")]),
    StaticExceptionRule::new("kfr.", &[StaticExceptionToken::orth("kfr.")]),
    StaticExceptionRule::new("kgl.", &[StaticExceptionToken::orth("kgl.")]),
    StaticExceptionRule::new("kgl.res.", &[StaticExceptionToken::orth("kgl.res.")]),
    StaticExceptionRule::new("kl.", &[StaticExceptionToken::orth("kl.")]),
    StaticExceptionRule::new("komm.", &[StaticExceptionToken::orth("komm.")]),
    StaticExceptionRule::new("kr.", &[StaticExceptionToken::orth("kr.")]),
    StaticExceptionRule::new("kst.", &[StaticExceptionToken::orth("kst.")]),
    StaticExceptionRule::new("lat.", &[StaticExceptionToken::orth("lat.")]),
    StaticExceptionRule::new("lø.", &[StaticExceptionToken::orth("lø.")]),
    StaticExceptionRule::new("m.a.o.", &[StaticExceptionToken::orth("m.a.o.")]),
    StaticExceptionRule::new("m.fl.", &[StaticExceptionToken::orth("m.fl.")]),
    StaticExceptionRule::new("m.m.", &[StaticExceptionToken::orth("m.m.")]),
    StaticExceptionRule::new("m.v.", &[StaticExceptionToken::orth("m.v.")]),
    StaticExceptionRule::new("ma.", &[StaticExceptionToken::orth("ma.")]),
    StaticExceptionRule::new("mag.art.", &[StaticExceptionToken::orth("mag.art.")]),
    StaticExceptionRule::new("mar.", &[StaticExceptionToken::with_norm("mar.", "mars")]),
    StaticExceptionRule::new("md.", &[StaticExceptionToken::orth("md.")]),
    StaticExceptionRule::new("mfl.", &[StaticExceptionToken::orth("mfl.")]),
    StaticExceptionRule::new("mht.", &[StaticExceptionToken::orth("mht.")]),
    StaticExceptionRule::new("mill.", &[StaticExceptionToken::orth("mill.")]),
    StaticExceptionRule::new("min.", &[StaticExceptionToken::orth("min.")]),
    StaticExceptionRule::new("mnd.", &[StaticExceptionToken::orth("mnd.")]),
    StaticExceptionRule::new("moh.", &[StaticExceptionToken::orth("moh.")]),
    StaticExceptionRule::new("mrd.", &[StaticExceptionToken::orth("mrd.")]),
    StaticExceptionRule::new("muh.", &[StaticExceptionToken::orth("muh.")]),
    StaticExceptionRule::new("mv.", &[StaticExceptionToken::orth("mv.")]),
    StaticExceptionRule::new("mva.", &[StaticExceptionToken::orth("mva.")]),
    StaticExceptionRule::new("n.å.", &[StaticExceptionToken::orth("n.å.")]),
    StaticExceptionRule::new("ndf.", &[StaticExceptionToken::orth("ndf.")]),
    StaticExceptionRule::new("no.", &[StaticExceptionToken::orth("no.")]),
    StaticExceptionRule::new("nov.", &[StaticExceptionToken::orth("nov.")]),
    StaticExceptionRule::new("nr.", &[StaticExceptionToken::orth("nr.")]),
    StaticExceptionRule::new("nto.", &[StaticExceptionToken::orth("nto.")]),
    StaticExceptionRule::new("nyno.", &[StaticExceptionToken::orth("nyno.")]),
    StaticExceptionRule::new("o.a.", &[StaticExceptionToken::orth("o.a.")]),
    StaticExceptionRule::new("o.l.", &[StaticExceptionToken::orth("o.l.")]),
    StaticExceptionRule::new("off.", &[StaticExceptionToken::orth("off.")]),
    StaticExceptionRule::new("ofl.", &[StaticExceptionToken::orth("ofl.")]),
    StaticExceptionRule::new("okt.", &[StaticExceptionToken::orth("okt.")]),
    StaticExceptionRule::new("on.", &[StaticExceptionToken::orth("on.")]),
    StaticExceptionRule::new("op.", &[StaticExceptionToken::orth("op.")]),
    StaticExceptionRule::new("org.", &[StaticExceptionToken::orth("org.")]),
    StaticExceptionRule::new("osv.", &[StaticExceptionToken::orth("osv.")]),
    StaticExceptionRule::new("ovf.", &[StaticExceptionToken::orth("ovf.")]),
    StaticExceptionRule::new("p.a.", &[StaticExceptionToken::orth("p.a.")]),
    StaticExceptionRule::new("p.g.a.", &[StaticExceptionToken::orth("p.g.a.")]),
    StaticExceptionRule::new("p.m.", &[StaticExceptionToken::orth("p.m.")]),
    StaticExceptionRule::new("p.t.", &[StaticExceptionToken::orth("p.t.")]),
    StaticExceptionRule::new("pga.", &[StaticExceptionToken::orth("pga.")]),
    StaticExceptionRule::new("ph.d.", &[StaticExceptionToken::orth("ph.d.")]),
    StaticExceptionRule::new("pkt.", &[StaticExceptionToken::orth("pkt.")]),
    StaticExceptionRule::new("pr.", &[StaticExceptionToken::orth("pr.")]),
    StaticExceptionRule::new("pst.", &[StaticExceptionToken::orth("pst.")]),
    StaticExceptionRule::new("pt.", &[StaticExceptionToken::orth("pt.")]),
    StaticExceptionRule::new("red.anm.", &[StaticExceptionToken::orth("red.anm.")]),
    StaticExceptionRule::new("ref.", &[StaticExceptionToken::orth("ref.")]),
    StaticExceptionRule::new("res.", &[StaticExceptionToken::orth("res.")]),
    StaticExceptionRule::new("res.kap.", &[StaticExceptionToken::orth("res.kap.")]),
    StaticExceptionRule::new("resp.", &[StaticExceptionToken::orth("resp.")]),
    StaticExceptionRule::new("rv.", &[StaticExceptionToken::orth("rv.")]),
    StaticExceptionRule::new("s.d.", &[StaticExceptionToken::orth("s.d.")]),
    StaticExceptionRule::new("s.k.", &[StaticExceptionToken::orth("s.k.")]),
    StaticExceptionRule::new("s.u.", &[StaticExceptionToken::orth("s.u.")]),
    StaticExceptionRule::new("s.å.", &[StaticExceptionToken::orth("s.å.")]),
    StaticExceptionRule::new("sen.", &[StaticExceptionToken::orth("sen.")]),
    StaticExceptionRule::new("sep.", &[StaticExceptionToken::orth("sep.")]),
    StaticExceptionRule::new("siviling.", &[StaticExceptionToken::orth("siviling.")]),
    StaticExceptionRule::new("sms.", &[StaticExceptionToken::orth("sms.")]),
    StaticExceptionRule::new("snr.", &[StaticExceptionToken::orth("snr.")]),
    StaticExceptionRule::new("spm.", &[StaticExceptionToken::orth("spm.")]),
    StaticExceptionRule::new("sr.", &[StaticExceptionToken::orth("sr.")]),
    StaticExceptionRule::new("sst.", &[StaticExceptionToken::orth("sst.")]),
    StaticExceptionRule::new("st.", &[StaticExceptionToken::orth("st.")]),
    StaticExceptionRule::new("st.meld.", &[StaticExceptionToken::orth("st.meld.")]),
    StaticExceptionRule::new("st.prp.", &[StaticExceptionToken::orth("st.prp.")]),
    StaticExceptionRule::new("stip.", &[StaticExceptionToken::orth("stip.")]),
    StaticExceptionRule::new("stk.", &[StaticExceptionToken::orth("stk.")]),
    StaticExceptionRule::new("stud.", &[StaticExceptionToken::orth("stud.")]),
    StaticExceptionRule::new("sv.", &[StaticExceptionToken::orth("sv.")]),
    StaticExceptionRule::new("såk.", &[StaticExceptionToken::orth("såk.")]),
    StaticExceptionRule::new("sø.", &[StaticExceptionToken::orth("sø.")]),
    StaticExceptionRule::new("t.h.", &[StaticExceptionToken::orth("t.h.")]),
    StaticExceptionRule::new("t.o.m.", &[StaticExceptionToken::orth("t.o.m.")]),
    StaticExceptionRule::new("t.v.", &[StaticExceptionToken::orth("t.v.")]),
    StaticExceptionRule::new("temp.", &[StaticExceptionToken::orth("temp.")]),
    StaticExceptionRule::new("ti.", &[StaticExceptionToken::orth("ti.")]),
    StaticExceptionRule::new("tils.", &[StaticExceptionToken::orth("tils.")]),
    StaticExceptionRule::new("tilsv.", &[StaticExceptionToken::orth("tilsv.")]),
    StaticExceptionRule::new("tl;dr", &[StaticExceptionToken::orth("tl;dr")]),
    StaticExceptionRule::new("tlf.", &[StaticExceptionToken::orth("tlf.")]),
    StaticExceptionRule::new("to.", &[StaticExceptionToken::orth("to.")]),
    StaticExceptionRule::new("ult.", &[StaticExceptionToken::orth("ult.")]),
    StaticExceptionRule::new("utg.", &[StaticExceptionToken::orth("utg.")]),
    StaticExceptionRule::new("vedk.", &[StaticExceptionToken::orth("vedk.")]),
    StaticExceptionRule::new("vedr.", &[StaticExceptionToken::orth("vedr.")]),
    StaticExceptionRule::new("vg.", &[StaticExceptionToken::orth("vg.")]),
    StaticExceptionRule::new("vgs.", &[StaticExceptionToken::orth("vgs.")]),
    StaticExceptionRule::new("vha.", &[StaticExceptionToken::orth("vha.")]),
    StaticExceptionRule::new("vit.ass.", &[StaticExceptionToken::orth("vit.ass.")]),
    StaticExceptionRule::new("vn.", &[StaticExceptionToken::orth("vn.")]),
    StaticExceptionRule::new("vol.", &[StaticExceptionToken::orth("vol.")]),
    StaticExceptionRule::new("vs.", &[StaticExceptionToken::orth("vs.")]),
    StaticExceptionRule::new("vsa.", &[StaticExceptionToken::orth("vsa.")]),
    StaticExceptionRule::new("§§", &[StaticExceptionToken::orth("§§")]),
    StaticExceptionRule::new("©NTB", &[StaticExceptionToken::orth("©NTB")]),
    StaticExceptionRule::new("årg.", &[StaticExceptionToken::orth("årg.")]),
    StaticExceptionRule::new("årh.", &[StaticExceptionToken::orth("årh.")]),
];

/// Norwegian Bokmal stop-word table.
const STOP_WORDS: &[&str] = &[
    "alle",
    "allerede",
    "alt",
    "and",
    "andre",
    "annen",
    "annet",
    "at",
    "av",
    "bak",
    "bare",
    "bedre",
    "beste",
    "blant",
    "ble",
    "bli",
    "blir",
    "blitt",
    "bris",
    "by",
    "både",
    "da",
    "dag",
    "de",
    "del",
    "dem",
    "den",
    "denne",
    "der",
    "dermed",
    "det",
    "dette",
    "disse",
    "du",
    "eller",
    "en",
    "enn",
    "er",
    "et",
    "ett",
    "etter",
    "fem",
    "fikk",
    "fire",
    "fjor",
    "flere",
    "folk",
    "for",
    "fortsatt",
    "fra",
    "fram",
    "funnet",
    "få",
    "får",
    "fått",
    "før",
    "først",
    "første",
    "gang",
    "gi",
    "gikk",
    "gjennom",
    "gjorde",
    "gjort",
    "gjør",
    "gjøre",
    "god",
    "godt",
    "grunn",
    "gå",
    "går",
    "ha",
    "hadde",
    "ham",
    "han",
    "hans",
    "har",
    "hele",
    "helt",
    "henne",
    "hennes",
    "her",
    "hun",
    "i",
    "ifølge",
    "igjen",
    "ikke",
    "ingen",
    "inn",
    "ja",
    "jeg",
    "kamp",
    "kampen",
    "kan",
    "kl",
    "klart",
    "kom",
    "komme",
    "kommer",
    "kontakt",
    "kort",
    "kroner",
    "kunne",
    "kveld",
    "la",
    "laget",
    "land",
    "landet",
    "langt",
    "leder",
    "ligger",
    "like",
    "litt",
    "løpet",
    "man",
    "mange",
    "med",
    "meg",
    "mellom",
    "men",
    "mener",
    "mennesker",
    "mens",
    "mer",
    "mot",
    "mye",
    "må",
    "mål",
    "måtte",
    "ned",
    "neste",
    "noe",
    "noen",
    "nok",
    "ny",
    "nye",
    "nå",
    "når",
    "og",
    "også",
    "om",
    "opp",
    "opplyser",
    "oss",
    "over",
    "personer",
    "plass",
    "poeng",
    "på",
    "runde",
    "rundt",
    "sa",
    "saken",
    "samme",
    "sammen",
    "samtidig",
    "satt",
    "se",
    "seg",
    "seks",
    "selv",
    "senere",
    "ser",
    "sett",
    "siden",
    "sier",
    "sin",
    "sine",
    "siste",
    "sitt",
    "skal",
    "skriver",
    "skulle",
    "slik",
    "som",
    "sted",
    "stedet",
    "stor",
    "store",
    "står",
    "svært",
    "så",
    "ta",
    "tatt",
    "tid",
    "tidligere",
    "til",
    "tilbake",
    "tillegg",
    "tok",
    "tror",
    "under",
    "ut",
    "uten",
    "utenfor",
    "vant",
    "var",
    "ved",
    "veldig",
    "vi",
    "videre",
    "viktig",
    "vil",
    "ville",
    "viser",
    "vår",
    "være",
    "vært",
    "å",
    "år",
    "ønsker",
];

fn nb_filtered_icons() -> Vec<String> {
    list_icons()
        .into_iter()
        .filter(|x| x != "°")
        .map(|x| x.replace(r"\u00B0", ""))
        .collect()
}

fn nb_prefixes() -> Vec<String> {
    let mut out = vec![
        String::from("§"),
        String::from("%"),
        String::from("="),
        String::from("—"),
        String::from("–"),
        String::from(r"\+(?![0-9])"),
    ];
    out.extend(list_punct().into_iter().filter(|x| x != "#"));
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(list_currency());
    out.extend(list_icons());
    out
}

fn nb_suffixes() -> Vec<String> {
    let al = alpha_lower();
    let au = alpha_upper();
    let q_no_apos = concat_quotes().replace('\'', "");
    let p = punct();
    let c = currency();
    let u = units();

    let mut out = Vec::new();
    out.extend(list_punct());
    out.extend(list_ellipses());
    out.extend(list_quotes().into_iter().filter(|x| x != r"\'"));
    out.extend(nb_filtered_icons());
    out.extend(["—", "–"].into_iter().map(String::from));
    out.push(String::from(r"(?<=[0-9])\+"));
    out.push(String::from(r"(?<=°[FfCcKk])\."));
    out.push(format!(r"(?<=[0-9])(?:{c})"));
    out.push(format!(r"(?<=[0-9])(?:{u})"));
    out.push(format!(r"(?<=[{al}%²\-\+{p}(?:{q_no_apos})])\."));
    out.push(format!(r"(?<=[{au}][{au}])\."));
    out.push(String::from(r"(?<=[^sSxXzZ])'"));
    out
}

fn nb_infixes() -> Vec<String> {
    let a = alpha();
    let al = alpha_lower();
    let au = alpha_upper();
    let q_no_apos = concat_quotes().replace('\'', "");

    let mut out = Vec::new();
    out.extend(list_ellipses());
    out.extend(nb_filtered_icons());
    out.push(format!(r"(?<=[{al}])\.(?=[{au}])"));
    out.push(format!(r"(?<=[{a}])[,!?](?=[{a}])"));
    out.push(format!(r"(?<=[{a}])[:<>=/](?=[{a}])"));
    out.push(format!(r"(?<=[{a}]),(?=[{a}])"));
    out.push(format!(r"(?<=[{a}])([{q_no_apos}\)\]\(\[])(?=[{a}])"));
    out.push(format!(r"(?<=[{a}])--(?=[{a}])"));
    out
}

/// Builds the declarative [`RulePackSpec`] for Norwegian Bokmal (`nb`).
#[must_use]
pub fn rule_pack_spec() -> RulePackSpec {
    let mut spec = RulePackSpec::new("nb");
    spec.prefixes = nb_prefixes();
    spec.suffixes = nb_suffixes();
    spec.infixes = nb_infixes();
    spec.static_exceptions = EXCEPTIONS;
    spec.static_stop_words = STOP_WORDS;
    spec
}

/// Constructs the compiled [`LanguageSpec`] for Norwegian Bokmal (`nb`).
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
    fn norwegian_rule_pack_preserves_abbreviations_ordinals_and_possessives() {
        let spec = language_spec().unwrap();
        let defaults = spec.defaults();
        assert_eq!(defaults.prefixes.len(), 119);
        assert_eq!(defaults.suffixes.len(), 79);
        assert_eq!(defaults.infixes.len(), 9);
        assert_eq!(defaults.tokenizer_exceptions.len(), 368);
        assert_eq!(defaults.stop_words.len(), 211);

        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(Arc::clone(&vocab)).unwrap();
        let text = "Jeg kommer først kl. 13. pga. Lukas' forsinkelser.";
        let doc = tok.tokenize(text).unwrap();
        assert_eq!(doc.text(), text);
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "Jeg",
                "kommer",
                "først",
                "kl.",
                "13.",
                "pga.",
                "Lukas'",
                "forsinkelser",
                "."
            ]
        );
    }
}
