//! Archetype B agglutinative, affix/clitic, RTL, and FST language packs (`id`/`ms`, `tl`, `fa`,
//! `ur`, and deferred `ar`, `fi`, `he`, `hu`, `tr`).
//!
//! Routes active Indonesian (`id`), Malay (`ms`), Tagalog (`tl`), Persian (`fa`), and Urdu (`ur`)
//! segmenters, binds `STOP_WORDS`, `LIKE_NUM`, `IS_CURRENCY`, and right-to-left `WritingSystem`
//! metadata onto [`LanguageDefaults`], and preserves explicit deferral errors for the
//! remaining five Archetype B languages (`ar`, `fi`, `he`, `hu`, `tr`).

use std::sync::Arc;

#[cfg(any(
    feature = "lang-id",
    feature = "lang-tl",
    feature = "lang-fa",
    feature = "lang-ur"
))]
use spacy_core::attrs::AttrId;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::LanguageDefaults;

use crate::engines::RawSegmenter;

// DD:DQ-12 — Share MalayIndonesianSegmenter across lang-id and lang-ms via Cargo feature implication.
// DD:DQ-13 — Return SpacyError::Unimplemented { deferred_id: "O-3" } for deferred Archetype B packs and E048 when disabled.
// DD:DQ-46 — Activate id, ms, tl, fa, and ur while keeping ar, fi, he, hu, and tr deferred under O-3.
// DD:DQ-49 — Bind Sastrawi ECS segmenter and separated id/ms STOP_WORDS, LIKE_NUM, and IS_CURRENCY defaults.
// DD:DQ-50 — Bind clean-room Tagalog affix segmenter, STOP_WORDS, and LIKE_NUM defaults.
// DD:DQ-51 — Bind Persian Hazm segmenter, STOP_WORDS, LIKE_NUM, and RTL WritingSystem defaults.
// DD:DQ-52 — Bind Urdu boundary-restoration segmenter, STOP_WORDS, LIKE_NUM, and RTL WritingSystem defaults.
// DD:DQ-53 — Propagate SpacyError::Config when bundled-dicts is disabled without custom lexicon options.
// DD:O-3 — Track remaining Semitic (ar, he) and Uralic/Turkic FST (fi, hu, tr) Archetype B implementations.

#[cfg(feature = "lang-fa")]
pub mod fa;
#[cfg(feature = "lang-fa")]
mod fa_lex;

#[cfg(feature = "lang-id")]
pub mod id;
#[cfg(feature = "lang-id")]
mod id_lex;

#[cfg(feature = "lang-tl")]
pub mod tl;
#[cfg(feature = "lang-tl")]
mod tl_lex;

#[cfg(feature = "lang-ur")]
pub mod ur;
#[cfg(feature = "lang-ur")]
mod ur_lex;

/// Instantiates the default [`RawSegmenter`] for an enabled Archetype B language code.
///
/// # Errors
///
/// - Returns [`SpacyError::Config`] when `bundled-dicts` is disabled for `"id"`, `"ms"`, `"tl"`,
///   `"fa"`, or `"ur"`.
/// - Returns [`SpacyError::Unimplemented`] for enabled but not yet implemented Archetype B
///   languages (`"ar"`, `"fi"`, `"he"`, `"hu"`, `"tr"`).
/// - Returns [`SpacyError::Domain`] (`E048`) if `lang_code` is disabled or unknown.
pub fn create_archetype_b_segmenter(lang_code: &str) -> Result<Arc<dyn RawSegmenter>> {
    match lang_code {
        #[cfg(feature = "lang-fa")]
        "fa" => Ok(Arc::new(fa::PersianHazmSegmenter::new()?)),
        #[cfg(feature = "lang-id")]
        "id" => Ok(Arc::new(id::MalayIndonesianSegmenter::new()?)),
        #[cfg(feature = "lang-ms")]
        "ms" => Ok(Arc::new(id::MalayIndonesianSegmenter::new_malay()?)),
        #[cfg(feature = "lang-tl")]
        "tl" => Ok(Arc::new(tl::TagalogAffixSegmenter::new()?)),
        #[cfg(feature = "lang-ur")]
        "ur" => Ok(Arc::new(ur::UrduSegmenter::new()?)),
        #[cfg(feature = "lang-ar")]
        "ar" => Err(SpacyError::Unimplemented { deferred_id: "O-3" }),
        #[cfg(feature = "lang-fi")]
        "fi" => Err(SpacyError::Unimplemented { deferred_id: "O-3" }),
        #[cfg(feature = "lang-he")]
        "he" => Err(SpacyError::Unimplemented { deferred_id: "O-3" }),
        #[cfg(feature = "lang-hu")]
        "hu" => Err(SpacyError::Unimplemented { deferred_id: "O-3" }),
        #[cfg(feature = "lang-tr")]
        "tr" => Err(SpacyError::Unimplemented { deferred_id: "O-3" }),
        other => Err(SpacyError::domain(
            "E048",
            format!(
                "Can't import Archetype B language '{other}': feature is not enabled or code is unregistered."
            ),
        )),
    }
}

#[cfg(any(
    feature = "lang-id",
    feature = "lang-tl",
    feature = "lang-fa",
    feature = "lang-ur"
))]
pub(crate) fn configure_archetype_b_defaults(lang_code: &str, defaults: &mut LanguageDefaults) {
    match lang_code {
        #[cfg(feature = "lang-fa")]
        "fa" => {
            defaults.stop_words = fa::FA_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            defaults.writing_system.direction = String::from("rtl");
            defaults.writing_system.has_case = false;
            defaults.writing_system.has_letters = true;
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, fa::fa_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        #[cfg(feature = "lang-id")]
        "id" => {
            defaults.stop_words = id::ID_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, id::id_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
            // INVARIANT: `AttrId::IsCurrency` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::IsCurrency, id::id_is_currency)
                .expect("AttrId::IsCurrency is a valid boolean lexical attribute");
        }
        #[cfg(feature = "lang-ms")]
        "ms" => {
            defaults.stop_words = id::MS_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, id::ms_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
            // INVARIANT: `AttrId::IsCurrency` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::IsCurrency, id::ms_is_currency)
                .expect("AttrId::IsCurrency is a valid boolean lexical attribute");
        }
        #[cfg(feature = "lang-tl")]
        "tl" => {
            defaults.stop_words = tl::TL_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, tl::tl_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        #[cfg(feature = "lang-ur")]
        "ur" => {
            defaults.stop_words = ur::UR_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            defaults.writing_system.direction = String::from("rtl");
            defaults.writing_system.has_case = false;
            defaults.writing_system.has_letters = true;
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, ur::ur_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        _ => {}
    }
}

#[cfg(not(any(
    feature = "lang-id",
    feature = "lang-tl",
    feature = "lang-fa",
    feature = "lang-ur"
)))]
pub(crate) const fn configure_archetype_b_defaults(
    _lang_code: &str,
    _defaults: &mut LanguageDefaults,
) {
}
