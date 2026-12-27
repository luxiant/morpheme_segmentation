//! Archetype C unspaced and syllable-combining dictionary-DAG language packs (`th`, `zh`, and
//! `vi`).
//!
//! Routes active Thai (`th`), Chinese (`zh`), and Vietnamese (`vi`) segmenters and binds
//! `STOP_WORDS` and `LIKE_NUM` lexical attributes onto [`LanguageDefaults`].

use std::sync::Arc;

#[cfg(any(feature = "lang-th", feature = "lang-zh", feature = "lang-vi"))]
use spacy_core::attrs::AttrId;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::LanguageDefaults;

use crate::engines::RawSegmenter;

// DD:DQ-13 — Return domain error E048 when an Archetype C language feature is disabled or code is unknown.
// DD:DQ-35 — Expose ThaiNewmmSegmenter, ThaiNewmmOptions, and Thai lexical attributes under feature lang-th.
// DD:DQ-36 — Expose ChineseJiebaSegmenter, ChineseJiebaOptions, and Chinese lexical attributes under feature lang-zh.
// DD:DQ-38 — Wire Archetype C segmenters and no-dictionary error contracts into Layer 4 and Layer 5.
// DD:DQ-40 — Activate all 3 Archetype C languages (th, zh, vi) and eliminate O-2 Unimplemented branches.
// DD:DQ-43 — Expose VietnameseSegmenter, VietnameseSegmentMode, and VietnameseOptions under feature lang-vi.
// DD:DQ-44 — Bind Vietnamese STOP_WORDS (including space variants) and LIKE_NUM onto LanguageDefaults.

#[cfg(feature = "lang-th")]
pub mod th;
#[cfg(feature = "lang-th")]
mod th_lex;

#[cfg(feature = "lang-vi")]
pub mod vi;
#[cfg(feature = "lang-vi")]
mod vi_lex;

#[cfg(feature = "lang-zh")]
pub mod zh;
#[cfg(feature = "lang-zh")]
mod zh_lex;

/// Instantiates the default [`RawSegmenter`] for an enabled Archetype C language code.
///
/// # Errors
///
/// - Returns [`SpacyError::Config`] when `bundled-dicts` is disabled for `"th"`, `"zh"`, or `"vi"`.
/// - Returns [`SpacyError::Domain`] (`E048`) if `lang_code` is disabled or unknown.
pub fn create_archetype_c_segmenter(lang_code: &str) -> Result<Arc<dyn RawSegmenter>> {
    match lang_code {
        #[cfg(feature = "lang-th")]
        "th" => Ok(Arc::new(th::ThaiNewmmSegmenter::new()?)),
        #[cfg(feature = "lang-vi")]
        "vi" => Ok(Arc::new(vi::VietnameseSegmenter::new()?)),
        #[cfg(feature = "lang-zh")]
        "zh" => Ok(Arc::new(zh::ChineseJiebaSegmenter::new()?)),
        other => Err(SpacyError::domain(
            "E048",
            format!(
                "Can't import Archetype C language '{other}': feature is not enabled or code is unregistered."
            ),
        )),
    }
}

#[cfg(any(feature = "lang-th", feature = "lang-zh", feature = "lang-vi"))]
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
        #[cfg(feature = "lang-vi")]
        "vi" => {
            defaults.stop_words = vi::VI_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, vi::vi_like_num)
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

#[cfg(not(any(feature = "lang-th", feature = "lang-zh", feature = "lang-vi")))]
pub(crate) const fn configure_archetype_c_defaults(
    _lang_code: &str,
    _defaults: &mut LanguageDefaults,
) {
}
