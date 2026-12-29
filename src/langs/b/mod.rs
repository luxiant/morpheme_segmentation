//! Archetype B agglutinative, affix/clitic, reverse-sandhi, RTL, and FST language packs (`ar`,
//! `fa`, `fi`, `he`, `hu`, `id`/`ms`, `kn`, `ml`, `sa`, `ta`, `te`, `tl`, `tr`, and `ur`).
//!
//! Routes all fifteen active Archetype B ISO language codes across fourteen language groups —
//! Arabic (`ar`), Persian (`fa`), Finnish (`fi`), Hebrew (`he`), Hungarian (`hu`), Indonesian
//! (`id`), Kannada (`kn`), Malayalam (`ml`), Malay (`ms`), Sanskrit (`sa`), Tamil (`ta`), Telugu
//! (`te`), Tagalog (`tl`), Turkish (`tr`), and Urdu (`ur`) — and binds `STOP_WORDS`, `LIKE_NUM`,
//! `IS_CURRENCY`, and right-to-left `WritingSystem` metadata onto [`LanguageDefaults`].

use std::sync::Arc;

#[cfg(any(
    feature = "lang-ar",
    feature = "lang-fa",
    feature = "lang-fi",
    feature = "lang-he",
    feature = "lang-hu",
    feature = "lang-id",
    feature = "lang-kn",
    feature = "lang-ml",
    feature = "lang-sa",
    feature = "lang-ta",
    feature = "lang-te",
    feature = "lang-tl",
    feature = "lang-tr",
    feature = "lang-ur"
))]
use spacy_core::attrs::AttrId;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::LanguageDefaults;

use crate::engines::RawSegmenter;

// DD:DQ-12 — Share MalayIndonesianSegmenter across lang-id and lang-ms via Cargo feature implication.
// DD:DQ-13 — Return domain error E048 when an Archetype B language feature is disabled or unknown.
// DD:DQ-46 — Activate id, ms, tl, fa, and ur under Archetype B.
// DD:DQ-49 — Bind Sastrawi ECS segmenter and separated id/ms STOP_WORDS, LIKE_NUM, and IS_CURRENCY defaults.
// DD:DQ-50 — Bind clean-room Tagalog affix segmenter, STOP_WORDS, and LIKE_NUM defaults.
// DD:DQ-51 — Bind Persian Hazm segmenter, STOP_WORDS, LIKE_NUM, and RTL WritingSystem defaults.
// DD:DQ-52 — Bind Urdu boundary-restoration segmenter, STOP_WORDS, LIKE_NUM, and RTL WritingSystem defaults.
// DD:DQ-53 — Propagate SpacyError::Config when bundled-dicts is disabled without custom lexicon options.
// DD:DQ-55 — Activate Hebrew (he) and Arabic (ar) under Archetype B.
// DD:DQ-57 — Bind Hebrew clean-room segmenter, STOP_WORDS, LIKE_NUM, and RTL WritingSystem defaults.
// DD:DQ-58 — Bind Arabic Camel Morph MSA segmenter, STOP_WORDS, LIKE_NUM, and RTL WritingSystem defaults.
// DD:DQ-59 — Propagate SpacyError::Config for Semitic segmenters without bundled-dicts unless options supply a lexicon.
// DD:DQ-61 — Activate Turkish (tr), Finnish (fi), and Hungarian (hu) across all ten Archetype B ISO codes.
// DD:DQ-63 — Bind Turkish Zemberek morphotactic segmenter, STOP_WORDS, and LIKE_NUM defaults.
// DD:DQ-64 — Bind clean-room Finnish Kotus segmenter, STOP_WORDS, and LIKE_NUM defaults.
// DD:DQ-65 — Bind clean-room Hungarian Wiktionary segmenter, STOP_WORDS, and LIKE_NUM defaults.
// DD:DQ-66 — Propagate SpacyError::Config for Uralic/Turkic segmenters without bundled-dicts and eliminate runtime O-3 branches.
// DD:DQ-95 — Activate Sanskrit (sa) and four Dravidian languages (ta, ml, te, kn) under Archetype B.
// DD:DQ-97 — Bind Sanskrit Devanagari reverse-sandhi segmenter, STOP_WORDS, and LIKE_NUM defaults.
// DD:DQ-98 — Bind Tamil Nannool reverse-punarchi segmenter, STOP_WORDS, and LIKE_NUM defaults.
// DD:DQ-99 — Bind Malayalam mlmorph segmenter, STOP_WORDS, and LIKE_NUM defaults.
// DD:DQ-100 — Bind Telugu and Kannada reverse-sandhi/guesser segmenters, STOP_WORDS, and LIKE_NUM defaults.
// DD:DQ-101 — Isolate *_lex.rs internals and enforce SpacyError::Config without bundled-dicts across all 15 Archetype B ISO codes.
// DD:O-3 — Complete and close all ten baseline Archetype B ISO language packs.
// DD:O-5 — Track scheduled Indic language packs activated in Archetype B.

#[cfg(feature = "lang-ar")]
pub mod ar;
#[cfg(feature = "lang-ar")]
mod ar_lex;

#[cfg(feature = "lang-fa")]
pub mod fa;
#[cfg(feature = "lang-fa")]
mod fa_lex;

#[cfg(feature = "lang-fi")]
pub mod fi;
#[cfg(feature = "lang-fi")]
mod fi_lex;

#[cfg(feature = "lang-he")]
pub mod he;
#[cfg(feature = "lang-he")]
mod he_lex;

#[cfg(feature = "lang-hu")]
pub mod hu;
#[cfg(feature = "lang-hu")]
mod hu_lex;

#[cfg(feature = "lang-id")]
pub mod id;
#[cfg(feature = "lang-id")]
mod id_lex;

#[cfg(feature = "lang-kn")]
pub mod kn;
#[cfg(feature = "lang-kn")]
mod kn_lex;

#[cfg(feature = "lang-ml")]
pub mod ml;
#[cfg(feature = "lang-ml")]
mod ml_lex;

#[cfg(feature = "lang-sa")]
pub mod sa;
#[cfg(feature = "lang-sa")]
mod sa_lex;

#[cfg(feature = "lang-ta")]
pub mod ta;
#[cfg(feature = "lang-ta")]
mod ta_lex;

#[cfg(feature = "lang-te")]
pub mod te;
#[cfg(feature = "lang-te")]
mod te_lex;

#[cfg(feature = "lang-tl")]
pub mod tl;
#[cfg(feature = "lang-tl")]
mod tl_lex;

#[cfg(feature = "lang-tr")]
pub mod tr;
#[cfg(feature = "lang-tr")]
mod tr_lex;

#[cfg(feature = "lang-ur")]
pub mod ur;
#[cfg(feature = "lang-ur")]
mod ur_lex;

/// Instantiates the default [`RawSegmenter`] for an enabled Archetype B language code.
///
/// # Errors
///
/// - Returns [`SpacyError::Config`] when `bundled-dicts` is disabled without an explicit
///   lexicon or external `.hfstol` override.
/// - Returns [`SpacyError::Domain`] (`E048`) if `lang_code` is disabled or unknown.
pub fn create_archetype_b_segmenter(lang_code: &str) -> Result<Arc<dyn RawSegmenter>> {
    match lang_code {
        #[cfg(feature = "lang-ar")]
        "ar" => Ok(Arc::new(ar::ArabicSegmenter::new()?)),
        #[cfg(feature = "lang-fa")]
        "fa" => Ok(Arc::new(fa::PersianHazmSegmenter::new()?)),
        #[cfg(feature = "lang-fi")]
        "fi" => Ok(Arc::new(fi::FinnishSegmenter::new()?)),
        #[cfg(feature = "lang-he")]
        "he" => Ok(Arc::new(he::HebrewSegmenter::new()?)),
        #[cfg(feature = "lang-hu")]
        "hu" => Ok(Arc::new(hu::HungarianSegmenter::new()?)),
        #[cfg(feature = "lang-id")]
        "id" => Ok(Arc::new(id::MalayIndonesianSegmenter::new()?)),
        #[cfg(feature = "lang-kn")]
        "kn" => Ok(Arc::new(kn::KannadaSegmenter::new()?)),
        #[cfg(feature = "lang-ml")]
        "ml" => Ok(Arc::new(ml::MalayalamSegmenter::new()?)),
        #[cfg(feature = "lang-ms")]
        "ms" => Ok(Arc::new(id::MalayIndonesianSegmenter::new_malay()?)),
        #[cfg(feature = "lang-sa")]
        "sa" => Ok(Arc::new(sa::SanskritSegmenter::new()?)),
        #[cfg(feature = "lang-ta")]
        "ta" => Ok(Arc::new(ta::TamilSegmenter::new()?)),
        #[cfg(feature = "lang-te")]
        "te" => Ok(Arc::new(te::TeluguSegmenter::new()?)),
        #[cfg(feature = "lang-tl")]
        "tl" => Ok(Arc::new(tl::TagalogAffixSegmenter::new()?)),
        #[cfg(feature = "lang-tr")]
        "tr" => Ok(Arc::new(tr::TurkishSegmenter::new()?)),
        #[cfg(feature = "lang-ur")]
        "ur" => Ok(Arc::new(ur::UrduSegmenter::new()?)),
        other => Err(SpacyError::domain(
            "E048",
            format!(
                "Can't import Archetype B language '{other}': feature is not enabled or code is unregistered."
            ),
        )),
    }
}

#[cfg(any(
    feature = "lang-ar",
    feature = "lang-fa",
    feature = "lang-fi",
    feature = "lang-he",
    feature = "lang-hu",
    feature = "lang-id",
    feature = "lang-kn",
    feature = "lang-ml",
    feature = "lang-sa",
    feature = "lang-ta",
    feature = "lang-te",
    feature = "lang-tl",
    feature = "lang-tr",
    feature = "lang-ur"
))]
pub(crate) fn configure_archetype_b_defaults(lang_code: &str, defaults: &mut LanguageDefaults) {
    match lang_code {
        #[cfg(feature = "lang-ar")]
        "ar" => {
            defaults.stop_words = ar::AR_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            defaults.writing_system.direction = String::from("rtl");
            defaults.writing_system.has_case = false;
            defaults.writing_system.has_letters = true;
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, ar::ar_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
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
        #[cfg(feature = "lang-fi")]
        "fi" => {
            defaults.stop_words = fi::FI_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, fi::fi_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        #[cfg(feature = "lang-he")]
        "he" => {
            defaults.stop_words = he::HE_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            defaults.writing_system.direction = String::from("rtl");
            defaults.writing_system.has_case = false;
            defaults.writing_system.has_letters = true;
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, he::he_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        #[cfg(feature = "lang-hu")]
        "hu" => {
            defaults.stop_words = hu::HU_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, hu::hu_like_num)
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
        #[cfg(feature = "lang-kn")]
        "kn" => {
            defaults.stop_words = kn::KN_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, kn::kn_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        #[cfg(feature = "lang-ml")]
        "ml" => {
            defaults.stop_words = ml::ML_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, ml::ml_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        #[cfg(feature = "lang-sa")]
        "sa" => {
            defaults.stop_words = sa::SA_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, sa::sa_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        #[cfg(feature = "lang-ta")]
        "ta" => {
            defaults.stop_words = ta::TA_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, ta::ta_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
        }
        #[cfg(feature = "lang-te")]
        "te" => {
            defaults.stop_words = te::TE_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, te::te_like_num)
                .expect("AttrId::LikeNum is a valid boolean lexical attribute");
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
        #[cfg(feature = "lang-tr")]
        "tr" => {
            defaults.stop_words = tr::TR_STOP_WORDS.iter().map(|&w| String::from(w)).collect();
            // INVARIANT: `AttrId::LikeNum` is a compile-time boolean lexical flag (`flag_bit().is_some()`).
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, tr::tr_like_num)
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
    feature = "lang-ar",
    feature = "lang-fa",
    feature = "lang-fi",
    feature = "lang-he",
    feature = "lang-hu",
    feature = "lang-id",
    feature = "lang-kn",
    feature = "lang-ml",
    feature = "lang-sa",
    feature = "lang-ta",
    feature = "lang-te",
    feature = "lang-tl",
    feature = "lang-tr",
    feature = "lang-ur"
)))]
pub(crate) const fn configure_archetype_b_defaults(
    _lang_code: &str,
    _defaults: &mut LanguageDefaults,
) {
}
