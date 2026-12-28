//! Archetype D morphological lattice language packs (`ko` active; `ja` deferred under `O-4`).
//!
//! Routes active Korean (`ko`) `KoreanSegmenter` construction and binds
//! `STOP_WORDS`, `WritingSystem` (`ltr`, `has_case = false`, `has_letters = false`), and
//! `LIKE_NUM` lexical attributes onto [`LanguageDefaults`].

use std::sync::Arc;

#[cfg(feature = "lang-ko")]
use spacy_core::attrs::AttrId;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::LanguageDefaults;

use crate::engines::RawSegmenter;

// DD:DQ-13 — Return domain error E048 when an Archetype D language feature is disabled or unknown, and Unimplemented { deferred_id: "O-4" } for deferred Japanese (ja).
// DD:DQ-68 — Activate Korean (ko) under Archetype D while keeping Japanese (ja) deferred under O-4.
// DD:DQ-70 — Expose KoreanSegmenter and KoreanOptions under Cargo feature lang-ko.
// DD:DQ-73 — Bind Korean STOP_WORDS, WritingSystem, and LIKE_NUM onto LanguageDefaults.

#[cfg(feature = "lang-ko")]
pub mod ko;
#[cfg(feature = "lang-ko")]
mod ko_lex;

/// Instantiates the default [`RawSegmenter`] for an enabled and implemented Archetype D language code.
///
/// # Errors
///
/// - Returns [`SpacyError::Config`] when `bundled-dicts` is disabled for `"ko"`.
/// - Returns [`SpacyError::Unimplemented`] (`deferred_id = "O-4"`) for `"ja"`.
/// - Returns [`SpacyError::Domain`] (`E048`) if `lang_code` is disabled or unknown.
pub fn create_archetype_d_segmenter(lang_code: &str) -> Result<Arc<dyn RawSegmenter>> {
    match lang_code {
        #[cfg(feature = "lang-ko")]
        "ko" => Ok(Arc::new(ko::KoreanSegmenter::new()?)),
        #[cfg(feature = "lang-ja")]
        "ja" => Err(SpacyError::Unimplemented { deferred_id: "O-4" }),
        other => Err(SpacyError::domain(
            "E048",
            format!(
                "Can't import Archetype D language '{other}': feature is not enabled or code is unregistered."
            ),
        )),
    }
}

#[cfg(feature = "lang-ko")]
pub(crate) fn configure_archetype_d_defaults(lang_code: &str, defaults: &mut LanguageDefaults) {
    if lang_code == "ko" {
        defaults.stop_words = ko::KO_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
        defaults.writing_system.direction = String::from("ltr");
        defaults.writing_system.has_case = false;
        defaults.writing_system.has_letters = false;
        // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
        defaults
            .lex_attr_getters
            .set_bool_getter(AttrId::LikeNum, ko::ko_like_num)
            .expect("AttrId::LikeNum is a valid boolean lexical attribute");
    }
}

#[cfg(not(feature = "lang-ko"))]
pub(crate) const fn configure_archetype_d_defaults(
    _lang_code: &str,
    _defaults: &mut LanguageDefaults,
) {
}
