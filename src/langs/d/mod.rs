//! Archetype D morphological lattice language packs (`ko`, `ja`).
//!
//! Routes active Korean (`ko`) `KoreanSegmenter` and Japanese (`ja`) `JapaneseSegmenter`
//! construction and binds `STOP_WORDS`, `WritingSystem` (`ltr`, `has_case = false`,
//! `has_letters = false`), and `LIKE_NUM` lexical attributes onto [`LanguageDefaults`].

use std::sync::Arc;

#[cfg(any(feature = "lang-ko", feature = "lang-ja"))]
use spacy_core::attrs::AttrId;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::LanguageDefaults;

use crate::engines::RawSegmenter;

// DD:DQ-13 — Return domain error E048 when an Archetype D language feature is disabled or unknown.
// DD:DQ-68 — Activate Korean (ko) under Archetype D.
// DD:DQ-70 — Expose KoreanSegmenter and KoreanOptions under Cargo feature lang-ko.
// DD:DQ-73 — Bind Korean STOP_WORDS, WritingSystem, and LIKE_NUM onto LanguageDefaults.
// DD:DQ-75 — Activate Japanese (ja) under Archetype D and eliminate all runtime Unimplemented branches.
// DD:DQ-77 — Expose JapaneseSegmenter and JapaneseOptions under Cargo feature lang-ja.
// DD:DQ-79 — Bind Japanese STOP_WORDS, WritingSystem, and LIKE_NUM onto LanguageDefaults.

#[cfg(feature = "lang-ja")]
pub mod ja;
#[cfg(feature = "lang-ja")]
mod ja_lex;
#[cfg(feature = "lang-ko")]
pub mod ko;
#[cfg(feature = "lang-ko")]
mod ko_lex;

/// Instantiates the default [`RawSegmenter`] for an enabled Archetype D language code (`"ko"`, `"ja"`).
///
/// # Errors
///
/// - Returns [`SpacyError::Config`] when `bundled-dicts` is disabled for `"ko"` or `"ja"`.
/// - Returns [`SpacyError::Domain`] (`E048`) if `lang_code` is disabled or unknown.
pub fn create_archetype_d_segmenter(lang_code: &str) -> Result<Arc<dyn RawSegmenter>> {
    match lang_code {
        #[cfg(feature = "lang-ko")]
        "ko" => Ok(Arc::new(ko::KoreanSegmenter::new()?)),
        #[cfg(feature = "lang-ja")]
        "ja" => Ok(Arc::new(ja::JapaneseSegmenter::new()?)),
        other => Err(SpacyError::domain(
            "E048",
            format!(
                "Can't import Archetype D language '{other}': feature is not enabled or code is unregistered."
            ),
        )),
    }
}

#[cfg(any(feature = "lang-ko", feature = "lang-ja"))]
pub(crate) fn configure_archetype_d_defaults(lang_code: &str, defaults: &mut LanguageDefaults) {
    match lang_code {
        #[cfg(feature = "lang-ko")]
        "ko" => {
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
        #[cfg(feature = "lang-ja")]
        "ja" => {
            defaults.stop_words = ja::JA_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            defaults.writing_system.direction = String::from("ltr");
            defaults.writing_system.has_case = false;
            defaults.writing_system.has_letters = false;
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, ja::ja_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        _ => {}
    }
}

#[cfg(not(any(feature = "lang-ko", feature = "lang-ja")))]
pub(crate) const fn configure_archetype_d_defaults(
    _lang_code: &str,
    _defaults: &mut LanguageDefaults,
) {
}
