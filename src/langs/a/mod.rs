//! Archetype A language specifications across all 25 whitespace, regular-expression,
//! and exception rule-pack languages.
//!
//! Routes every Cargo feature-enabled Archetype A language code (`bg`, `bn`, `ca`, `cs`, `da`,
//! `de`, `el`, `en`, `es`, `fr`, `hr`, `it`, `la`, `lt`, `mk`, `nb`, `nl`, `pl`, `pt`, `ro`,
//! `ru`, `sk`, `sl`, `sv`, `uk`) to its compiled [`LanguageSpec`] constructor, and re-exports
//! optional Classical Latin enclitic and Bengali non-destructive normalization helpers when
//! their corresponding language features are active.

use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::LanguageSpec;

// DD:DQ-20 — Organize static Archetype A language packs under src/langs/a/<iso>.rs behind lang-<iso> features.
// DD:DQ-26 — Activate all 25 Archetype A languages and remove O-1 Unimplemented fallback branches.
// DD:DQ-27 — Expose 10 Slavic and Baltic static rule packs compiled through RulePackSpec.
// DD:DQ-29 — Expose Greek, Latin, and Bengali static rule packs alongside optional Latin enclitic and Bengali normalization helpers.

#[cfg(feature = "lang-bg")]
pub mod bg;
#[cfg(feature = "lang-bn")]
pub mod bn;
#[cfg(feature = "lang-ca")]
pub mod ca;
#[cfg(feature = "lang-cs")]
pub mod cs;
#[cfg(feature = "lang-da")]
pub mod da;
#[cfg(feature = "lang-de")]
pub mod de;
#[cfg(feature = "lang-el")]
pub mod el;
#[cfg(feature = "lang-en")]
pub mod en;
#[cfg(feature = "lang-es")]
pub mod es;
#[cfg(feature = "lang-fr")]
pub mod fr;
#[cfg(feature = "lang-hr")]
pub mod hr;
#[cfg(feature = "lang-it")]
pub mod it;
#[cfg(feature = "lang-la")]
pub mod la;
#[cfg(feature = "lang-lt")]
pub mod lt;
#[cfg(feature = "lang-mk")]
pub mod mk;
#[cfg(feature = "lang-nb")]
pub mod nb;
#[cfg(feature = "lang-nl")]
pub mod nl;
#[cfg(feature = "lang-pl")]
pub mod pl;
#[cfg(feature = "lang-pt")]
pub mod pt;
#[cfg(feature = "lang-ro")]
pub mod ro;
#[cfg(feature = "lang-ru")]
pub mod ru;
#[cfg(feature = "lang-sk")]
pub mod sk;
#[cfg(feature = "lang-sl")]
pub mod sl;
#[cfg(feature = "lang-sv")]
pub mod sv;
#[cfg(feature = "lang-uk")]
pub mod uk;

#[cfg(feature = "lang-bn")]
pub use bn::{BengaliNormalizeOptions, bn_normalize_view, bn_normalize_view_with_options};
#[cfg(feature = "lang-la")]
pub use la::{LatinEncliticOptions, segment_latin_enclitic_spans, split_latin_enclitic};

/// Instantiates the [`LanguageSpec`] for an already feature-enabled Archetype A language code.
///
/// # Errors
///
/// Returns [`SpacyError::Domain`] (`E048`) if `lang_code` is not an enabled Archetype A language.
pub fn create_archetype_a_spec(lang_code: &str) -> Result<Arc<dyn LanguageSpec>> {
    match lang_code {
        #[cfg(feature = "lang-bg")]
        "bg" => bg::language_spec(),
        #[cfg(feature = "lang-bn")]
        "bn" => bn::language_spec(),
        #[cfg(feature = "lang-ca")]
        "ca" => ca::language_spec(),
        #[cfg(feature = "lang-cs")]
        "cs" => cs::language_spec(),
        #[cfg(feature = "lang-da")]
        "da" => da::language_spec(),
        #[cfg(feature = "lang-de")]
        "de" => de::language_spec(),
        #[cfg(feature = "lang-el")]
        "el" => el::language_spec(),
        #[cfg(feature = "lang-en")]
        "en" => en::en_language_spec(),
        #[cfg(feature = "lang-es")]
        "es" => es::language_spec(),
        #[cfg(feature = "lang-fr")]
        "fr" => fr::language_spec(),
        #[cfg(feature = "lang-hr")]
        "hr" => hr::language_spec(),
        #[cfg(feature = "lang-it")]
        "it" => it::language_spec(),
        #[cfg(feature = "lang-la")]
        "la" => la::language_spec(),
        #[cfg(feature = "lang-lt")]
        "lt" => lt::language_spec(),
        #[cfg(feature = "lang-mk")]
        "mk" => mk::language_spec(),
        #[cfg(feature = "lang-nb")]
        "nb" => nb::language_spec(),
        #[cfg(feature = "lang-nl")]
        "nl" => nl::language_spec(),
        #[cfg(feature = "lang-pl")]
        "pl" => pl::language_spec(),
        #[cfg(feature = "lang-pt")]
        "pt" => pt::language_spec(),
        #[cfg(feature = "lang-ro")]
        "ro" => ro::language_spec(),
        #[cfg(feature = "lang-ru")]
        "ru" => ru::language_spec(),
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
