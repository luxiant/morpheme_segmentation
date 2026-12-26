//! Layer 4 catalog and router across all 39 supported language groups (40 ISO codes).
//!
//! Maps every target ISO language code (and `spacy_rules::LANG_ALIASES` variant) to its
//! [`EngineArchetype`], Cargo feature gate, and deferred implementation status without
//! silent whitespace fallback.

use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};
use spacy_rules::resolve_lang_alias;

use crate::engines::{EngineArchetype, RawSegmenter};

// DD:DQ-12 — Map 39 language families (40 ISO codes including id/ms sharing) to Cargo lang-* features.
// DD:DQ-13 — Return SpacyError::Unimplemented { deferred_id } for enabled deferred languages and E048 for disabled/unknown codes.

/// Static catalog descriptor for a single target ISO language code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LanguageCatalogEntry {
    /// Canonical spaCy ISO language code (for example `"en"`, `"ko"`, `"id"`, `"ms"`).
    pub lang_code: &'static str,
    /// Human-readable English language name.
    pub language_name: &'static str,
    /// Underlying segmentation engine archetype (`ArchetypeA` .. `ArchetypeD`).
    pub archetype: EngineArchetype,
    /// Ledger deferred identifier tracking implementation of this language pack.
    pub deferred_id: &'static str,
    /// Cargo feature flag enabling this language (`"lang-<iso>"`).
    pub feature_name: &'static str,
    /// Whether [`Self::feature_name`] is enabled in the active Cargo compilation profile.
    pub is_feature_enabled: bool,
}

impl LanguageCatalogEntry {
    /// Instantiates the [`RawSegmenter`] for an already feature-enabled catalog entry.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Unimplemented`] carrying [`Self::deferred_id`] while the language
    /// pack remains deferred, without falling back to whitespace splitting.
    pub fn instantiate_enabled(&self) -> Result<Arc<dyn RawSegmenter>> {
        Err(SpacyError::Unimplemented {
            deferred_id: self.deferred_id,
        })
    }
}

/// Lexicographically sorted catalog of all 40 target ISO codes across 39 language groups.
pub const LANGUAGE_CATALOG: &[LanguageCatalogEntry] = &[
    LanguageCatalogEntry {
        lang_code: "ar",
        language_name: "Arabic",
        archetype: EngineArchetype::ArchetypeB,
        deferred_id: "O-3",
        feature_name: "lang-ar",
        is_feature_enabled: cfg!(feature = "lang-ar"),
    },
    LanguageCatalogEntry {
        lang_code: "bg",
        language_name: "Bulgarian",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-bg",
        is_feature_enabled: cfg!(feature = "lang-bg"),
    },
    LanguageCatalogEntry {
        lang_code: "bn",
        language_name: "Bengali",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-bn",
        is_feature_enabled: cfg!(feature = "lang-bn"),
    },
    LanguageCatalogEntry {
        lang_code: "ca",
        language_name: "Catalan",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-ca",
        is_feature_enabled: cfg!(feature = "lang-ca"),
    },
    LanguageCatalogEntry {
        lang_code: "cs",
        language_name: "Czech",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-cs",
        is_feature_enabled: cfg!(feature = "lang-cs"),
    },
    LanguageCatalogEntry {
        lang_code: "da",
        language_name: "Danish",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-da",
        is_feature_enabled: cfg!(feature = "lang-da"),
    },
    LanguageCatalogEntry {
        lang_code: "de",
        language_name: "German",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-de",
        is_feature_enabled: cfg!(feature = "lang-de"),
    },
    LanguageCatalogEntry {
        lang_code: "el",
        language_name: "Greek",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-el",
        is_feature_enabled: cfg!(feature = "lang-el"),
    },
    LanguageCatalogEntry {
        lang_code: "en",
        language_name: "English",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-en",
        is_feature_enabled: cfg!(feature = "lang-en"),
    },
    LanguageCatalogEntry {
        lang_code: "es",
        language_name: "Spanish",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-es",
        is_feature_enabled: cfg!(feature = "lang-es"),
    },
    LanguageCatalogEntry {
        lang_code: "fa",
        language_name: "Persian",
        archetype: EngineArchetype::ArchetypeB,
        deferred_id: "O-3",
        feature_name: "lang-fa",
        is_feature_enabled: cfg!(feature = "lang-fa"),
    },
    LanguageCatalogEntry {
        lang_code: "fi",
        language_name: "Finnish",
        archetype: EngineArchetype::ArchetypeB,
        deferred_id: "O-3",
        feature_name: "lang-fi",
        is_feature_enabled: cfg!(feature = "lang-fi"),
    },
    LanguageCatalogEntry {
        lang_code: "fr",
        language_name: "French",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-fr",
        is_feature_enabled: cfg!(feature = "lang-fr"),
    },
    LanguageCatalogEntry {
        lang_code: "he",
        language_name: "Hebrew",
        archetype: EngineArchetype::ArchetypeB,
        deferred_id: "O-3",
        feature_name: "lang-he",
        is_feature_enabled: cfg!(feature = "lang-he"),
    },
    LanguageCatalogEntry {
        lang_code: "hr",
        language_name: "Croatian",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-hr",
        is_feature_enabled: cfg!(feature = "lang-hr"),
    },
    LanguageCatalogEntry {
        lang_code: "hu",
        language_name: "Hungarian",
        archetype: EngineArchetype::ArchetypeB,
        deferred_id: "O-3",
        feature_name: "lang-hu",
        is_feature_enabled: cfg!(feature = "lang-hu"),
    },
    LanguageCatalogEntry {
        lang_code: "id",
        language_name: "Indonesian",
        archetype: EngineArchetype::ArchetypeB,
        deferred_id: "O-3",
        feature_name: "lang-id",
        is_feature_enabled: cfg!(feature = "lang-id"),
    },
    LanguageCatalogEntry {
        lang_code: "it",
        language_name: "Italian",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-it",
        is_feature_enabled: cfg!(feature = "lang-it"),
    },
    LanguageCatalogEntry {
        lang_code: "ja",
        language_name: "Japanese",
        archetype: EngineArchetype::ArchetypeD,
        deferred_id: "O-4",
        feature_name: "lang-ja",
        is_feature_enabled: cfg!(feature = "lang-ja"),
    },
    LanguageCatalogEntry {
        lang_code: "ko",
        language_name: "Korean",
        archetype: EngineArchetype::ArchetypeD,
        deferred_id: "O-4",
        feature_name: "lang-ko",
        is_feature_enabled: cfg!(feature = "lang-ko"),
    },
    LanguageCatalogEntry {
        lang_code: "la",
        language_name: "Latin",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-la",
        is_feature_enabled: cfg!(feature = "lang-la"),
    },
    LanguageCatalogEntry {
        lang_code: "lt",
        language_name: "Lithuanian",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-lt",
        is_feature_enabled: cfg!(feature = "lang-lt"),
    },
    LanguageCatalogEntry {
        lang_code: "mk",
        language_name: "Macedonian",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-mk",
        is_feature_enabled: cfg!(feature = "lang-mk"),
    },
    LanguageCatalogEntry {
        lang_code: "ms",
        language_name: "Malay",
        archetype: EngineArchetype::ArchetypeB,
        deferred_id: "O-3",
        feature_name: "lang-ms",
        is_feature_enabled: cfg!(feature = "lang-ms"),
    },
    LanguageCatalogEntry {
        lang_code: "nb",
        language_name: "Norwegian Bokmal",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-nb",
        is_feature_enabled: cfg!(feature = "lang-nb"),
    },
    LanguageCatalogEntry {
        lang_code: "nl",
        language_name: "Dutch",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-nl",
        is_feature_enabled: cfg!(feature = "lang-nl"),
    },
    LanguageCatalogEntry {
        lang_code: "pl",
        language_name: "Polish",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-pl",
        is_feature_enabled: cfg!(feature = "lang-pl"),
    },
    LanguageCatalogEntry {
        lang_code: "pt",
        language_name: "Portuguese",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-pt",
        is_feature_enabled: cfg!(feature = "lang-pt"),
    },
    LanguageCatalogEntry {
        lang_code: "ro",
        language_name: "Romanian",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-ro",
        is_feature_enabled: cfg!(feature = "lang-ro"),
    },
    LanguageCatalogEntry {
        lang_code: "ru",
        language_name: "Russian",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-ru",
        is_feature_enabled: cfg!(feature = "lang-ru"),
    },
    LanguageCatalogEntry {
        lang_code: "sk",
        language_name: "Slovak",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-sk",
        is_feature_enabled: cfg!(feature = "lang-sk"),
    },
    LanguageCatalogEntry {
        lang_code: "sl",
        language_name: "Slovenian",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-sl",
        is_feature_enabled: cfg!(feature = "lang-sl"),
    },
    LanguageCatalogEntry {
        lang_code: "sv",
        language_name: "Swedish",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-sv",
        is_feature_enabled: cfg!(feature = "lang-sv"),
    },
    LanguageCatalogEntry {
        lang_code: "th",
        language_name: "Thai",
        archetype: EngineArchetype::ArchetypeC,
        deferred_id: "O-2",
        feature_name: "lang-th",
        is_feature_enabled: cfg!(feature = "lang-th"),
    },
    LanguageCatalogEntry {
        lang_code: "tl",
        language_name: "Tagalog",
        archetype: EngineArchetype::ArchetypeB,
        deferred_id: "O-3",
        feature_name: "lang-tl",
        is_feature_enabled: cfg!(feature = "lang-tl"),
    },
    LanguageCatalogEntry {
        lang_code: "tr",
        language_name: "Turkish",
        archetype: EngineArchetype::ArchetypeB,
        deferred_id: "O-3",
        feature_name: "lang-tr",
        is_feature_enabled: cfg!(feature = "lang-tr"),
    },
    LanguageCatalogEntry {
        lang_code: "uk",
        language_name: "Ukrainian",
        archetype: EngineArchetype::ArchetypeA,
        deferred_id: "O-1",
        feature_name: "lang-uk",
        is_feature_enabled: cfg!(feature = "lang-uk"),
    },
    LanguageCatalogEntry {
        lang_code: "ur",
        language_name: "Urdu",
        archetype: EngineArchetype::ArchetypeB,
        deferred_id: "O-3",
        feature_name: "lang-ur",
        is_feature_enabled: cfg!(feature = "lang-ur"),
    },
    LanguageCatalogEntry {
        lang_code: "vi",
        language_name: "Vietnamese",
        archetype: EngineArchetype::ArchetypeC,
        deferred_id: "O-2",
        feature_name: "lang-vi",
        is_feature_enabled: cfg!(feature = "lang-vi"),
    },
    LanguageCatalogEntry {
        lang_code: "zh",
        language_name: "Chinese",
        archetype: EngineArchetype::ArchetypeC,
        deferred_id: "O-2",
        feature_name: "lang-zh",
        is_feature_enabled: cfg!(feature = "lang-zh"),
    },
];

/// Looks up a [`LanguageCatalogEntry`] by canonical ISO code or ISO-639-2/3 alias (`LANG_ALIASES`).
#[must_use]
pub fn lookup_catalog_entry(lang: &str) -> Option<&'static LanguageCatalogEntry> {
    if let Ok(idx) = LANGUAGE_CATALOG.binary_search_by_key(&lang, |e| e.lang_code) {
        return Some(&LANGUAGE_CATALOG[idx]);
    }
    let canonical = resolve_lang_alias(lang);
    if canonical != lang
        && let Ok(idx) = LANGUAGE_CATALOG.binary_search_by_key(&canonical, |e| e.lang_code)
    {
        return Some(&LANGUAGE_CATALOG[idx]);
    }
    None
}

/// Resolves and constructs a [`RawSegmenter`] for `lang`.
///
/// # Errors
///
/// - Returns [`SpacyError::Domain`] (`E048`) if `lang` (and its `LANG_ALIASES` resolution) is
///   unregistered or if its `lang-<iso>` Cargo feature flag is disabled in the active build.
/// - Returns [`SpacyError::Unimplemented`] carrying the corresponding `deferred_id` when the
///   language feature is enabled in Cargo but its language pack implementation is deferred.
pub fn create_raw_segmenter(lang: &str) -> Result<Arc<dyn RawSegmenter>> {
    let Some(entry) = lookup_catalog_entry(lang) else {
        return Err(SpacyError::domain(
            "E048",
            format!(
                "Can't import language {lang} or any matching language from spacy_segmenters: language '{lang}' is not registered."
            ),
        ));
    };

    if !entry.is_feature_enabled {
        return Err(SpacyError::domain(
            "E048",
            format!(
                "Can't import language {}: Cargo feature '{}' is not enabled.",
                entry.lang_code, entry.feature_name
            ),
        ));
    }

    entry.instantiate_enabled()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_is_sorted_complete_and_matches_39_language_family_counts() {
        assert_eq!(LANGUAGE_CATALOG.len(), 40);

        for pair in LANGUAGE_CATALOG.windows(2) {
            assert!(
                pair[0].lang_code < pair[1].lang_code,
                "catalog must be strictly sorted: '{}' >= '{}'",
                pair[0].lang_code,
                pair[1].lang_code
            );
        }

        let count_a = LANGUAGE_CATALOG
            .iter()
            .filter(|e| e.archetype == EngineArchetype::ArchetypeA)
            .count();
        let count_b = LANGUAGE_CATALOG
            .iter()
            .filter(|e| e.archetype == EngineArchetype::ArchetypeB)
            .count();
        let count_c = LANGUAGE_CATALOG
            .iter()
            .filter(|e| e.archetype == EngineArchetype::ArchetypeC)
            .count();
        let count_d = LANGUAGE_CATALOG
            .iter()
            .filter(|e| e.archetype == EngineArchetype::ArchetypeD)
            .count();

        assert_eq!(count_a, 25);
        assert_eq!(count_b, 10); // 9 families with id + ms sharing engine
        assert_eq!(count_c, 3);
        assert_eq!(count_d, 2);

        assert_eq!(lookup_catalog_entry("kor").unwrap().lang_code, "ko");
        assert_eq!(lookup_catalog_entry("jpn").unwrap().lang_code, "ja");
        assert_eq!(lookup_catalog_entry("tha").unwrap().lang_code, "th");
        assert_eq!(lookup_catalog_entry("msa").unwrap().lang_code, "ms");
        assert!(lookup_catalog_entry("zz").is_none());

        let unknown_err = match create_raw_segmenter("zz") {
            Ok(_) => panic!("expected E048 for unknown language code"),
            Err(e) => e,
        };
        assert_eq!(unknown_err.code(), Some("E048"));
        assert!(!unknown_err.to_string().contains("DD:"));
    }
}
