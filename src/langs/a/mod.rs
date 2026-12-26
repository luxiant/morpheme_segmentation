//! Archetype A language specifications across the 25 whitespace, regular-expression,
//! and exception rule-pack languages.
//!
//! Routes enabled and implemented Archetype A language packs (`en`, `es`, `fr`, `it`, `pt`,
//! `ca`, `ro`, `de`, `nl`, `da`, `nb`, `sv`) to their corresponding [`LanguageSpec`]
//! constructors while preserving explicit deferred errors for the remaining 13 packs.

use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::LanguageSpec;

// DD:DQ-19 — Activate 12 Archetype A languages in 1-1 while preserving O-1 errors on remaining 13 packs.
// DD:DQ-20 — Organize static Archetype A language packs under src/langs/a/<iso>.rs behind lang-<iso> features.

#[cfg(feature = "lang-ca")]
pub mod ca;
#[cfg(feature = "lang-da")]
pub mod da;
#[cfg(feature = "lang-de")]
pub mod de;
#[cfg(feature = "lang-en")]
pub mod en;
#[cfg(feature = "lang-es")]
pub mod es;
#[cfg(feature = "lang-fr")]
pub mod fr;
#[cfg(feature = "lang-it")]
pub mod it;
#[cfg(feature = "lang-nb")]
pub mod nb;
#[cfg(feature = "lang-nl")]
pub mod nl;
#[cfg(feature = "lang-pt")]
pub mod pt;
#[cfg(feature = "lang-ro")]
pub mod ro;
#[cfg(feature = "lang-sv")]
pub mod sv;

/// Instantiates the [`LanguageSpec`] for an already feature-enabled Archetype A language code.
///
/// # Errors
///
/// Returns [`SpacyError::Unimplemented`] carrying `deferred_id` when `lang_code` has not yet
/// been implemented.
pub fn create_archetype_a_spec(
    lang_code: &str,
    deferred_id: &'static str,
) -> Result<Arc<dyn LanguageSpec>> {
    match lang_code {
        #[cfg(feature = "lang-ca")]
        "ca" => ca::language_spec(),
        #[cfg(feature = "lang-da")]
        "da" => da::language_spec(),
        #[cfg(feature = "lang-de")]
        "de" => de::language_spec(),
        #[cfg(feature = "lang-en")]
        "en" => en::en_language_spec(),
        #[cfg(feature = "lang-es")]
        "es" => es::language_spec(),
        #[cfg(feature = "lang-fr")]
        "fr" => fr::language_spec(),
        #[cfg(feature = "lang-it")]
        "it" => it::language_spec(),
        #[cfg(feature = "lang-nb")]
        "nb" => nb::language_spec(),
        #[cfg(feature = "lang-nl")]
        "nl" => nl::language_spec(),
        #[cfg(feature = "lang-pt")]
        "pt" => pt::language_spec(),
        #[cfg(feature = "lang-ro")]
        "ro" => ro::language_spec(),
        #[cfg(feature = "lang-sv")]
        "sv" => sv::language_spec(),
        _ => Err(SpacyError::Unimplemented { deferred_id }),
    }
}
