//! Archetype C unspaced and syllable-combining dictionary-DAG language packs (`th`, `zh`, and
//! deferred `vi`).
//!
//! Routes active Thai (`th`) and Chinese (`zh`) segmenters, binds `STOP_WORDS` and `LIKE_NUM`
//! lexical attributes onto [`LanguageDefaults`], and preserves the explicit
//! [`SpacyError::Unimplemented`] contract for deferred Vietnamese (`vi`).

use std::sync::Arc;

#[cfg(any(feature = "lang-th", feature = "lang-zh"))]
use spacy_core::attrs::AttrId;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::LanguageDefaults;

use crate::engines::RawSegmenter;

// DD:DQ-13 — Return SpacyError::Unimplemented { deferred_id: "O-2" } for deferred Vietnamese (vi) and E048 when disabled.
// DD:DQ-32 — Activate Thai (th) and Chinese (zh) in phase 2-1 while keeping Vietnamese (vi) deferred under O-2 for phase 2-2.
// DD:DQ-35 — Expose ThaiNewmmSegmenter, ThaiNewmmOptions, and Thai lexical attributes under feature lang-th.
// DD:DQ-36 — Expose ChineseJiebaSegmenter, ChineseJiebaOptions, and Chinese lexical attributes under feature lang-zh.
// DD:DQ-38 — Wire Archetype C segmenters and no-dictionary error contracts into Layer 4 and Layer 5.

#[cfg(feature = "lang-th")]
pub mod th;
#[cfg(feature = "lang-th")]
mod th_lex;

#[cfg(feature = "lang-zh")]
pub mod zh;
#[cfg(feature = "lang-zh")]
mod zh_lex;

/// Instantiates the default [`RawSegmenter`] for an enabled Archetype C language code.
///
/// # Errors
///
/// - Returns [`SpacyError::Config`] when `bundled-dicts` is disabled for `"th"` or `"zh"`.
/// - Returns [`SpacyError::Unimplemented`] for deferred `"vi"`.
/// - Returns [`SpacyError::Domain`] (`E048`) if `lang_code` is disabled or unknown.
pub fn create_archetype_c_segmenter(lang_code: &str) -> Result<Arc<dyn RawSegmenter>> {
    match lang_code {
        #[cfg(feature = "lang-th")]
        "th" => Ok(Arc::new(th::ThaiNewmmSegmenter::new()?)),
        #[cfg(feature = "lang-zh")]
        "zh" => Ok(Arc::new(zh::ChineseJiebaSegmenter::new()?)),
        "vi" => Err(SpacyError::Unimplemented { deferred_id: "O-2" }),
        other => Err(SpacyError::domain(
            "E048",
            format!(
                "Can't import Archetype C language '{other}': feature is not enabled or code is unregistered."
            ),
        )),
    }
}

#[cfg(any(feature = "lang-th", feature = "lang-zh"))]
pub(crate) fn configure_archetype_c_defaults(lang_code: &str, defaults: &mut LanguageDefaults) {
    match lang_code {
        #[cfg(feature = "lang-th")]
        "th" => {
            defaults.stop_words = th::TH_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, th::th_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        #[cfg(feature = "lang-zh")]
        "zh" => {
            defaults.stop_words = zh::ZH_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, zh::zh_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        _ => {}
    }
}

#[cfg(not(any(feature = "lang-th", feature = "lang-zh")))]
pub(crate) const fn configure_archetype_c_defaults(
    _lang_code: &str,
    _defaults: &mut LanguageDefaults,
) {
}
