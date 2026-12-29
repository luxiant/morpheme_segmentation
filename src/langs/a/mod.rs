//! Archetype A language specifications across all 40 active whitespace, regular-expression,
//! and exception rule-pack languages.
//!
//! Routes every Cargo feature-enabled Archetype A language code (`as`, `bg`, `bn`, `brx`, `ca`,
//! `cs`, `da`, `de`, `doi`, `el`, `en`, `es`, `fr`, `gom`, `gu`, `hi`, `hr`, `it`, `ks`, `la`,
//! `lt`, `mai`, `mk`, `mni`, `mr`, `nb`, `ne`, `nl`, `or`, `pa`, `pl`, `pt`, `ro`, `ru`, `sat`,
//! `sd`, `sk`, `sl`, `sv`, `uk`) to its compiled [`LanguageSpec`] constructor, and re-exports
//! optional Classical Latin enclitic, Bengali/Sindhi/Kashmiri non-destructive normalization,
//! Hindi morphological paradigm, and three-family low-resource Indic paradigm helpers when their
//! corresponding features are active.

use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::LanguageSpec;
#[cfg(feature = "archetype-a")]
use spacy_language::defaults::char_classes::{
    alpha, alpha_lower, alpha_upper, concat_quotes, currency, hyphens, list_currency,
    list_ellipses, list_icons, list_punct, list_quotes, punct, units,
};

// DD:DQ-20 — Organize static Archetype A language packs under src/langs/a/<iso>.rs behind lang-<iso> features.
// DD:DQ-26 — Activate all 25 baseline Archetype A languages and remove O-1 Unimplemented fallback branches.
// DD:DQ-27 — Expose 10 Slavic and Baltic static rule packs compiled through RulePackSpec.
// DD:DQ-29 — Expose Greek, Latin, and Bengali static rule packs alongside optional Latin enclitic and Bengali normalization helpers.
// DD:DQ-89 — Expose Hindi rule-pack alongside optional HindiMorphOptions and HindiMorphAnalyzer helpers.
// DD:DQ-93 — Activate 7 Indo-Aryan rule-pack languages (as, gu, hi, mr, ne, or, pa) with combining-mark-safe punctuation splitting.
// DD:DQ-103 — Activate the remaining 8 scheduled Indic rule-pack languages (brx, doi, gom, ks, mai, mni, sat, sd) so all 40 Archetype A packs are active.
// DD:DQ-104 — Expose IndicMorphFamily, IndicLowResourceMorphOptions, and IndicLowResourceMorphAnalyzer for 8 low-resource Indic languages.
// DD:DQ-105 — Provide dual Perso-Arabic + Devanagari affix builders and re-export sd_normalize_view and ks_normalize_view helpers.
// DD:DQ-106 — Provide Ol Chiki and Meetei Mayek affix builders preserving modifier/tone/virama marks and splitting native punctuation.
// DD:DQ-107 — Provide Devanagari apostrophe-safe suffix rules for Bodo and Dogri alongside Konkani, Maithili, Dogri, and Bodo rule packs.

#[cfg(feature = "lang-as")]
#[path = "as.rs"]
pub mod r#as;
#[cfg(feature = "lang-bg")]
pub mod bg;
#[cfg(feature = "lang-bn")]
pub mod bn;
#[cfg(feature = "lang-brx")]
pub mod brx;
#[cfg(feature = "lang-ca")]
pub mod ca;
#[cfg(feature = "lang-cs")]
pub mod cs;
#[cfg(feature = "lang-da")]
pub mod da;
#[cfg(feature = "lang-de")]
pub mod de;
#[cfg(feature = "lang-doi")]
pub mod doi;
#[cfg(feature = "lang-el")]
pub mod el;
#[cfg(feature = "lang-en")]
pub mod en;
#[cfg(feature = "lang-es")]
pub mod es;
#[cfg(feature = "lang-fr")]
pub mod fr;
#[cfg(feature = "lang-gom")]
pub mod gom;
#[cfg(feature = "lang-gu")]
pub mod gu;
#[cfg(feature = "lang-hi")]
pub mod hi;
#[cfg(feature = "lang-hi")]
pub(crate) mod hi_lex;
#[cfg(feature = "lang-hr")]
pub mod hr;
#[cfg(feature = "lang-it")]
pub mod it;
#[cfg(feature = "lang-ks")]
pub mod ks;
#[cfg(feature = "lang-la")]
pub mod la;
#[cfg(feature = "archetype-a")]
mod low_resource_morph;
#[cfg(feature = "lang-lt")]
pub mod lt;
#[cfg(feature = "lang-mai")]
pub mod mai;
#[cfg(feature = "lang-mk")]
pub mod mk;
#[cfg(feature = "lang-mni")]
pub mod mni;
#[cfg(feature = "lang-mr")]
pub mod mr;
#[cfg(feature = "lang-nb")]
pub mod nb;
#[cfg(feature = "lang-ne")]
pub mod ne;
#[cfg(feature = "lang-nl")]
pub mod nl;
#[cfg(feature = "lang-or")]
pub mod or;
#[cfg(feature = "lang-pa")]
pub mod pa;
#[cfg(feature = "lang-pl")]
pub mod pl;
#[cfg(feature = "lang-pt")]
pub mod pt;
#[cfg(feature = "lang-ro")]
pub mod ro;
#[cfg(feature = "lang-ru")]
pub mod ru;
#[cfg(feature = "lang-sat")]
pub mod sat;
#[cfg(feature = "lang-sd")]
pub mod sd;
#[cfg(feature = "lang-sk")]
pub mod sk;
#[cfg(feature = "lang-sl")]
pub mod sl;
#[cfg(feature = "lang-sv")]
pub mod sv;
#[cfg(feature = "lang-uk")]
pub mod uk;

#[cfg(feature = "lang-ks")]
pub use crate::norm::{ks_normalize_view, ks_normalize_view_with_options};
#[cfg(feature = "lang-sd")]
pub use crate::norm::{sd_normalize_view, sd_normalize_view_with_options};
#[cfg(feature = "lang-bn")]
pub use bn::{BengaliNormalizeOptions, bn_normalize_view, bn_normalize_view_with_options};
#[cfg(feature = "lang-hi")]
pub use hi::{HindiMorphAnalyzer, HindiMorphOptions};
#[cfg(feature = "lang-la")]
pub use la::{LatinEncliticOptions, segment_latin_enclitic_spans, split_latin_enclitic};
#[cfg(feature = "archetype-a")]
pub use low_resource_morph::{
    IndicLowResourceMorphAnalyzer, IndicLowResourceMorphOptions, IndicMorphFamily,
};

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_indic_prefixes() -> Vec<String> {
    let mut out = vec![
        String::from("§"),
        String::from("%"),
        String::from("="),
        String::from("—"),
        String::from("–"),
        String::from(r"\+(?![0-9])"),
    ];
    out.extend(list_punct());
    out.push(String::from("॥"));
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(list_currency());
    out.extend(list_icons());
    out
}

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_indic_suffixes(
    script_word_chars: &str,
    script_digits: &str,
    extra_currency: &str,
) -> Vec<String> {
    let al = alpha_lower();
    let au = alpha_upper();
    let q = concat_quotes();
    let p = punct();
    let c = currency();
    let u = units();

    let mut out = list_punct();
    out.push(String::from("॥"));
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(list_icons());
    out.extend([
        String::from("'s"),
        String::from("'S"),
        String::from("’s"),
        String::from("’S"),
        String::from("—"),
        String::from("–"),
        format!(r"(?<=[0-9{script_digits}])\+"),
        String::from(r"(?<=°[FfCcKk])\."),
        format!(r"(?<=[0-9{script_digits}])(?:{c}{extra_currency})"),
        format!(r"(?<=[0-9{script_digits}])(?:{u})"),
        format!(r"(?<=[0-9{script_digits}{script_word_chars}{al}%²\-\+{p}(?:{q})])\."),
        format!(r"(?<=[{au}][{au}])\."),
    ]);
    out
}

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_indic_infixes(script_word_chars: &str, script_digits: &str) -> Vec<String> {
    let a = alpha();
    let al = alpha_lower();
    let au = alpha_upper();
    let q = concat_quotes();
    let h = hyphens();

    let mut out = Vec::new();
    out.extend(list_ellipses());
    out.extend(list_icons());
    out.extend([
        format!(r"(?<=[0-9{script_digits}])[+\-\*^=](?=[0-9{script_digits}-])"),
        format!(r"(?<=[{al}{q}])\.(?=[{au}{q}])"),
        format!(r"(?<=[{a}{script_word_chars}]),(?=[{a}{script_word_chars}])"),
        format!(r"(?<=[{a}{script_word_chars}])(?:{h})(?=[{a}{script_word_chars}])"),
        format!(
            r"(?<=[{a}{script_word_chars}0-9{script_digits}])[:<>=/](?=[{a}{script_word_chars}0-9{script_digits}])"
        ),
    ]);
    out
}

/// Builds Devanagari suffix patterns that keep phonemic glottal-stop and tone apostrophes (`'`,
/// `’`) attached when immediately preceded by a Devanagari character (`द'`, `न'`, `ल'`).
#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_devanagari_apostrophe_safe_suffixes(extra_currency: &str) -> Vec<String> {
    const DEVA_WORD: &str = "\u{0900}-\u{0963}\u{0971}-\u{097F}";
    const DEVA_DIGITS: &str = "\u{0966}-\u{096F}";
    build_indic_suffixes(DEVA_WORD, DEVA_DIGITS, extra_currency)
        .into_iter()
        .map(|pat| match pat.as_str() {
            "'" | r"\'" => format!(r"(?<![{DEVA_WORD}])'"),
            "’" | r"\’" => format!(r"(?<![{DEVA_WORD}])’"),
            _ => pat,
        })
        .collect()
}

/// Builds Devanagari infix patterns that split hyphens after glottal-stop apostrophe words
/// (`बर'-राव` -> `["बर'", "-", "राव"]`) without splitting the apostrophe itself.
#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_devanagari_apostrophe_safe_infixes() -> Vec<String> {
    const DEVA_WORD: &str = "\u{0900}-\u{0963}\u{0971}-\u{097F}";
    const DEVA_DIGITS: &str = "\u{0966}-\u{096F}";
    let a = alpha();
    let h = hyphens();
    let mut out = build_indic_infixes(DEVA_WORD, DEVA_DIGITS);
    out.push(format!(
        r"(?<=[{DEVA_WORD}]['’])(?:{h})(?=[{a}{DEVA_WORD}])"
    ));
    out
}

/// Perso-Arabic (including Sindhi implosives `ٻ/ڄ/ڏ/ڳ`, Swash Kaf `ڪ`, word signs `۽`/`۾`
/// `U+06FD`..=`U+06FE`, Kashmiri Yeh `ؠ` `U+0620`, Wavy Hamza Below `ٟ` `U+065F`, and vowel marks,
/// while excluding punctuation `،/؛/؟/۔/٪..٭` and digits `٠-٩/۰-۹`) plus Devanagari word characters.
#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const DUAL_RTL_DEVANAGARI_WORD_CHARS: &str = concat!(
    "\u{0610}-\u{061A}\u{0620}-\u{065F}\u{066E}-\u{06D3}\u{06D5}-\u{06EF}\u{06FA}-\u{06FF}",
    "\u{0750}-\u{077F}\u{08A0}-\u{08FF}\u{FB50}-\u{FD3D}\u{FD50}-\u{FDFB}\u{FE70}-\u{FEFC}",
    "\u{0900}-\u{0963}\u{0971}-\u{097F}",
);

/// Arabic-Indic (`٠-٩`), Eastern Arabic-Indic (`۰-۹`), and Devanagari (`०-९`) decimal digits.
#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const DUAL_RTL_DEVANAGARI_DIGITS: &str =
    "\u{0660}-\u{0669}\u{06F0}-\u{06F9}\u{0966}-\u{096F}";

/// Ol Chiki alphabetic letters (`U+1C5A..=U+1C77`) and inline phonological/glottal modifier
/// letters (`U+1C78..=U+1C7D`, including Phaarkaa `ᱼ` `U+1C7C`), excluding digits `᱐-᱙` and
/// Mucaad punctuation `᱾`/`᱿`.
#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OL_CHIKI_WORD_CHARS: &str = "\u{1C5A}-\u{1C7D}";

/// Ol Chiki decimal digits (`᱐-᱙`, `U+1C50..=U+1C59`).
#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OL_CHIKI_DIGITS: &str = "\u{1C50}-\u{1C59}";

/// Meetei Mayek base letters, Lonsum finals, dependent vowels, Lum Iyek tone (`U+ABEC`), Apun
/// Iyek virama (`U+ABED`), Meetei Mayek Extensions (`U+AAE0..=U+AAEF`, `U+AAF2..=U+AAF6`), and
/// co-used Bengali-Assamese word characters, excluding Cheikhei (`꯫`, `꫰`, `꫱`) and digits.
#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const MEETEI_MAYEK_WORD_CHARS: &str = concat!(
    "\u{ABC0}-\u{ABEA}\u{ABEC}-\u{ABED}\u{AAE0}-\u{AAEF}\u{AAF2}-\u{AAF6}",
    "\u{0980}-\u{09E3}\u{09F0}-\u{09FE}",
);

/// Meetei Mayek (`꯰-꯹`, `U+ABF0..=U+ABF9`) and co-used Bengali (`০-৯`, `U+09E6..=U+09EF`) digits.
#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const MEETEI_MAYEK_DIGITS: &str = "\u{ABF0}-\u{ABF9}\u{09E6}-\u{09EF}";

#[cfg(feature = "archetype-a")]
fn icons_preserving_sindhi_word_signs() -> Vec<String> {
    list_icons()
        .into_iter()
        .map(|pat| pat.replace(r"\u06FD\u06FE", ""))
        .filter(|pat| !pat.is_empty())
        .collect()
}

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_dual_rtl_devanagari_prefixes() -> Vec<String> {
    let mut out = vec![
        String::from("§"),
        String::from("%"),
        String::from("="),
        String::from("—"),
        String::from("–"),
        format!(r"\+(?![0-9{DUAL_RTL_DEVANAGARI_DIGITS}])"),
    ];
    out.extend(list_punct());
    out.extend([
        String::from("॥"),
        String::from("\u{066B}"),
        String::from("\u{066C}"),
        String::from("\u{066D}"),
    ]);
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(list_currency());
    out.extend(icons_preserving_sindhi_word_signs());
    out
}

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_dual_rtl_devanagari_suffixes(extra_currency: &str) -> Vec<String> {
    let al = alpha_lower();
    let au = alpha_upper();
    let q = concat_quotes();
    let p = punct();
    let c = currency();
    let u = units();

    let mut out = list_punct();
    out.extend([
        String::from("॥"),
        String::from("\u{066B}"),
        String::from("\u{066C}"),
        String::from("\u{066D}"),
    ]);
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(icons_preserving_sindhi_word_signs());
    out.extend([
        String::from("'s"),
        String::from("'S"),
        String::from("’s"),
        String::from("’S"),
        String::from("—"),
        String::from("–"),
        format!(r"(?<=[0-9{DUAL_RTL_DEVANAGARI_DIGITS}])\+"),
        String::from(r"(?<=°[FfCcKk])\."),
        format!(r"(?<=[0-9{DUAL_RTL_DEVANAGARI_DIGITS}])(?:{c}{extra_currency})"),
        format!(r"(?<=[0-9{DUAL_RTL_DEVANAGARI_DIGITS}])(?:{u})"),
        format!(
            r"(?<=[0-9{DUAL_RTL_DEVANAGARI_DIGITS}{DUAL_RTL_DEVANAGARI_WORD_CHARS}{al}%²\-\+{p}(?:{q})])\."
        ),
        format!(r"(?<=[{au}][{au}])\."),
    ]);
    out
}

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_dual_rtl_devanagari_infixes() -> Vec<String> {
    let a = alpha();
    let al = alpha_lower();
    let au = alpha_upper();
    let q = concat_quotes();
    let h = hyphens();

    let mut out = Vec::new();
    out.extend(list_ellipses());
    out.extend(icons_preserving_sindhi_word_signs());
    out.extend([
        String::from("[\u{06D4}\u{060C}\u{061B}\u{061F}\u{0964}\u{0965}]"),
        format!(
            r"(?<=[0-9{DUAL_RTL_DEVANAGARI_DIGITS}])[+\-\*^=](?=[0-9{DUAL_RTL_DEVANAGARI_DIGITS}-])"
        ),
        format!(r"(?<=[{al}{q}])\.(?=[{au}{q}])"),
        format!(
            r"(?<=[{a}{DUAL_RTL_DEVANAGARI_WORD_CHARS}]),(?=[{a}{DUAL_RTL_DEVANAGARI_WORD_CHARS}])"
        ),
        format!(
            r"(?<=[{a}{DUAL_RTL_DEVANAGARI_WORD_CHARS}])(?:{h})(?=[{a}{DUAL_RTL_DEVANAGARI_WORD_CHARS}])"
        ),
        format!(
            r"(?<=[{a}{DUAL_RTL_DEVANAGARI_WORD_CHARS}0-9{DUAL_RTL_DEVANAGARI_DIGITS}])[:<>=/](?=[{a}{DUAL_RTL_DEVANAGARI_WORD_CHARS}0-9{DUAL_RTL_DEVANAGARI_DIGITS}])"
        ),
    ]);
    out
}

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_ol_chiki_prefixes() -> Vec<String> {
    let mut out = build_indic_prefixes();
    out.push(String::from("\u{1C7E}"));
    out.push(String::from("\u{1C7F}"));
    out
}

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_ol_chiki_suffixes(extra_currency: &str) -> Vec<String> {
    let mut out = build_indic_suffixes(OL_CHIKI_WORD_CHARS, OL_CHIKI_DIGITS, extra_currency);
    out.push(String::from("\u{1C7E}"));
    out.push(String::from("\u{1C7F}"));
    out
}

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_ol_chiki_infixes() -> Vec<String> {
    let mut out = build_indic_infixes(OL_CHIKI_WORD_CHARS, OL_CHIKI_DIGITS);
    out.push(String::from("[\u{1C7E}\u{1C7F}\u{0964}\u{0965}]"));
    out
}

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_meetei_mayek_prefixes() -> Vec<String> {
    let mut out = build_indic_prefixes();
    out.extend([
        String::from("\u{ABEB}"),
        String::from("\u{AAF0}"),
        String::from("\u{AAF1}"),
    ]);
    out
}

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_meetei_mayek_suffixes(extra_currency: &str) -> Vec<String> {
    let mut out =
        build_indic_suffixes(MEETEI_MAYEK_WORD_CHARS, MEETEI_MAYEK_DIGITS, extra_currency);
    out.extend([
        String::from("\u{ABEB}"),
        String::from("\u{AAF0}"),
        String::from("\u{AAF1}"),
    ]);
    out
}

#[cfg(feature = "archetype-a")]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_meetei_mayek_infixes() -> Vec<String> {
    let mut out = build_indic_infixes(MEETEI_MAYEK_WORD_CHARS, MEETEI_MAYEK_DIGITS);
    out.push(String::from("[\u{ABEB}\u{AAF0}\u{AAF1}\u{0964}\u{0965}]"));
    out
}

/// Instantiates the [`LanguageSpec`] for an already feature-enabled Archetype A language code.
///
/// # Errors
///
/// Returns [`SpacyError::Domain`] (`E048`) if `lang_code` is not an enabled Archetype A language.
pub fn create_archetype_a_spec(lang_code: &str) -> Result<Arc<dyn LanguageSpec>> {
    match lang_code {
        #[cfg(feature = "lang-as")]
        "as" => r#as::language_spec(),
        #[cfg(feature = "lang-bg")]
        "bg" => bg::language_spec(),
        #[cfg(feature = "lang-bn")]
        "bn" => bn::language_spec(),
        #[cfg(feature = "lang-brx")]
        "brx" => brx::language_spec(),
        #[cfg(feature = "lang-ca")]
        "ca" => ca::language_spec(),
        #[cfg(feature = "lang-cs")]
        "cs" => cs::language_spec(),
        #[cfg(feature = "lang-da")]
        "da" => da::language_spec(),
        #[cfg(feature = "lang-de")]
        "de" => de::language_spec(),
        #[cfg(feature = "lang-doi")]
        "doi" => doi::language_spec(),
        #[cfg(feature = "lang-el")]
        "el" => el::language_spec(),
        #[cfg(feature = "lang-en")]
        "en" => en::en_language_spec(),
        #[cfg(feature = "lang-es")]
        "es" => es::language_spec(),
        #[cfg(feature = "lang-fr")]
        "fr" => fr::language_spec(),
        #[cfg(feature = "lang-gom")]
        "gom" => gom::language_spec(),
        #[cfg(feature = "lang-gu")]
        "gu" => gu::language_spec(),
        #[cfg(feature = "lang-hi")]
        "hi" => hi::language_spec(),
        #[cfg(feature = "lang-hr")]
        "hr" => hr::language_spec(),
        #[cfg(feature = "lang-it")]
        "it" => it::language_spec(),
        #[cfg(feature = "lang-ks")]
        "ks" => ks::language_spec(),
        #[cfg(feature = "lang-la")]
        "la" => la::language_spec(),
        #[cfg(feature = "lang-lt")]
        "lt" => lt::language_spec(),
        #[cfg(feature = "lang-mai")]
        "mai" => mai::language_spec(),
        #[cfg(feature = "lang-mk")]
        "mk" => mk::language_spec(),
        #[cfg(feature = "lang-mni")]
        "mni" => mni::language_spec(),
        #[cfg(feature = "lang-mr")]
        "mr" => mr::language_spec(),
        #[cfg(feature = "lang-nb")]
        "nb" => nb::language_spec(),
        #[cfg(feature = "lang-ne")]
        "ne" => ne::language_spec(),
        #[cfg(feature = "lang-nl")]
        "nl" => nl::language_spec(),
        #[cfg(feature = "lang-or")]
        "or" => or::language_spec(),
        #[cfg(feature = "lang-pa")]
        "pa" => pa::language_spec(),
        #[cfg(feature = "lang-pl")]
        "pl" => pl::language_spec(),
        #[cfg(feature = "lang-pt")]
        "pt" => pt::language_spec(),
        #[cfg(feature = "lang-ro")]
        "ro" => ro::language_spec(),
        #[cfg(feature = "lang-ru")]
        "ru" => ru::language_spec(),
        #[cfg(feature = "lang-sat")]
        "sat" => sat::language_spec(),
        #[cfg(feature = "lang-sd")]
        "sd" => sd::language_spec(),
        #[cfg(feature = "lang-sk")]
        "sk" => sk::language_spec(),
        #[cfg(feature = "lang-sl")]
        "sl" => sl::language_spec(),
        #[cfg(feature = "lang-sv")]
        "sv" => sv::language_spec(),
        #[cfg(feature = "lang-uk")]
        "uk" => uk::language_spec(),
        _ => Err(SpacyError::domain(
            "E048",
            format!(
                "Can't import Archetype A language '{lang_code}': language is unknown or its Cargo feature is disabled."
            ),
        )),
    }
}

#[cfg(all(test, feature = "archetype-a"))]
mod shared_builder_tests {
    use super::*;
    use crate::engines::rule_pack::RulePackSpec;
    use spacy_core::WritingSystem;

    #[test]
    fn dual_rtl_devanagari_affix_builder_preserves_phonemic_marks_and_sindhi_signs() {
        let mut spec = RulePackSpec::new("sd");
        spec.writing_system = Some(WritingSystem {
            direction: String::from("rtl"),
            has_case: false,
            has_letters: true,
        });
        spec.prefixes = build_dual_rtl_devanagari_prefixes();
        spec.suffixes = build_dual_rtl_devanagari_suffixes("");
        spec.infixes = build_dual_rtl_devanagari_infixes();

        let defaults = spec.into_defaults().unwrap();
        let vocab = defaults.create_vocab().unwrap();
        assert_eq!(vocab.writing_system().direction, "rtl");
        assert!(!vocab.writing_system().has_case);
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let sample = "سنڌي ڪتاب ۽ اسڪول ۾ ١٢+٣٤۔ کٲشُر سٟتؠ مَنٛز. हिन्दी पुस्तक॥";
        let doc = tok.tokenize(sample).unwrap();
        assert_eq!(doc.text(), sample);
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "سنڌي",
                "ڪتاب",
                "۽",
                "اسڪول",
                "۾",
                "١٢",
                "+",
                "٣٤",
                "۔",
                "کٲشُر",
                "سٟتؠ",
                "مَنٛز",
                ".",
                "हिन्दी",
                "पुस्तक",
                "॥",
            ]
        );
    }

    #[test]
    fn ol_chiki_affix_builder_preserves_modifiers_and_splits_mucaad_and_digits() {
        let mut spec = RulePackSpec::new("sat");
        spec.prefixes = build_ol_chiki_prefixes();
        spec.suffixes = build_ol_chiki_suffixes("");
        spec.infixes = build_ol_chiki_infixes();

        let defaults = spec.into_defaults().unwrap();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let sample = "ᱥᱟᱱᱛᱟᱲᱤ ᱢᱮᱱᱟᱜᱼᱟ ᱤᱨᱟᱹᱞ᱾ ᱑᱐+᱒᱐=᱓᱐᱿ ᱚᱞ.";
        let doc = tok.tokenize(sample).unwrap();
        assert_eq!(doc.text(), sample);
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "ᱥᱟᱱᱛᱟᱲᱤ",
                "ᱢᱮᱱᱟᱜᱼᱟ",
                "ᱤᱨᱟᱹᱞ",
                "᱾",
                "᱑᱐",
                "+",
                "᱒᱐",
                "=",
                "᱓᱐",
                "᱿",
                "ᱚᱞ",
                ".",
            ]
        );
    }

    #[test]
    fn meetei_mayek_affix_builder_preserves_lum_and_apun_iyek_and_splits_cheikhei() {
        let mut spec = RulePackSpec::new("mni");
        spec.prefixes = build_meetei_mayek_prefixes();
        spec.suffixes = build_meetei_mayek_suffixes("");
        spec.infixes = build_meetei_mayek_infixes();

        let defaults = spec.into_defaults().unwrap();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let sample = "ꯃꯤꯇꯩꯂꯣꯟ ꯈ꯭ꯋꯥꯏ ꯀ\u{ABEC}ꯂ\u{ABED}ꯃ꯫ ꯱꯰+꯲꯰꫰ বাংলা.";
        let doc = tok.tokenize(sample).unwrap();
        assert_eq!(doc.text(), sample);
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            words,
            vec![
                "ꯃꯤꯇꯩꯂꯣꯟ",
                "ꯈ꯭ꯋꯥꯏ",
                "ꯀ\u{ABEC}ꯂ\u{ABED}ꯃ",
                "꯫",
                "꯱꯰",
                "+",
                "꯲꯰",
                "꫰",
                "বাংলা",
                ".",
            ]
        );
    }

    #[test]
    fn devanagari_apostrophe_safe_affix_builder_protects_glottal_stops_and_splits_compounds() {
        let mut spec = RulePackSpec::new("brx");
        spec.prefixes = build_indic_prefixes();
        spec.suffixes = build_devanagari_apostrophe_safe_suffixes("");
        spec.infixes = build_devanagari_apostrophe_safe_infixes();

        let defaults = spec.into_defaults().unwrap();
        let vocab = defaults.create_vocab().unwrap();
        let tok = defaults.create_tokenizer(vocab).unwrap();

        let sample = "बर'-राव न'आव द', न'।";
        let doc = tok.tokenize(sample).unwrap();
        assert_eq!(doc.text(), sample);
        let words: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(words, vec!["बर'", "-", "राव", "न'आव", "द'", ",", "न'", "।"]);
    }
}
