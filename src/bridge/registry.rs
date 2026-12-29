//! Dual `LanguageRegistry` and `RegistryHub` integration plus [`blank`] pipeline facades.
//!
//! Registers enabled language specifications into an explicit `spacy_language::LanguageRegistry`
//! and registers `"morpheme_segmentation.SegmenterTokenizer.v1"` under `"tokenizers"` in an explicit
//! `spacy_infra::registry::RegistryHub` without global mutable singletons.

use std::fmt;
use std::sync::Arc;

#[cfg(feature = "archetype-a")]
use spacy_core::tokens::token::Token;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{Config, ConfigSection, ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::{FactoryOutput, RegistryHub};
use spacy_language::defaults::{LanguageDefaults, LanguageSpec};
use spacy_language::lang::LanguageRegistry;
#[cfg(feature = "archetype-a")]
use spacy_language::language::PipePosition;
use spacy_language::language::{DocTokenizerFactory, Language, LanguageMeta};
use spacy_language::pipeline::FactoryRegistry;
#[cfg(feature = "archetype-a")]
use spacy_language::pipeline::{FactoryMeta, FunctionPipe};
use spacy_language::tokenizer::DocTokenizer;
use spacy_rules::builtin_factory_registry;

use crate::bridge::extensions::register_morpheme_extensions;
#[cfg(feature = "archetype-a")]
use crate::bridge::extensions::{
    MORPHEMES_EXTENSION_NAME, annotate_doc_with_paradigm_analyzer,
    annotate_doc_with_paradigm_and_top_morph,
};
use crate::bridge::tokenizer::SegmenterDocTokenizer;
#[cfg(feature = "archetype-a")]
use crate::engines::rule_pack::MorphParadigmAnalyzer;
use crate::engines::{EngineArchetype, RawSegmenter, SegmentationGranularity};
#[cfg(feature = "lang-hi")]
use crate::langs::a::hi::{HindiMorphAnalyzer, HindiMorphOptions};
#[cfg(feature = "archetype-a")]
use crate::langs::a::{
    IndicLowResourceMorphAnalyzer, IndicLowResourceMorphOptions, IndicMorphFamily,
};
#[cfg(feature = "lang-ar")]
use crate::langs::b::ar::{ArabicOptions, ArabicSegmenter};
#[cfg(feature = "lang-fa")]
use crate::langs::b::fa::{PersianHazmOptions, PersianHazmSegmenter};
#[cfg(feature = "lang-fi")]
use crate::langs::b::fi::{FinnishOptions, FinnishSegmenter};
#[cfg(feature = "lang-he")]
use crate::langs::b::he::{HebrewOptions, HebrewSegmenter};
#[cfg(feature = "lang-hu")]
use crate::langs::b::hu::{HungarianOptions, HungarianSegmenter};
#[cfg(feature = "lang-id")]
use crate::langs::b::id::{MalayIndonesianOptions, MalayIndonesianSegmenter};
#[cfg(feature = "lang-kn")]
use crate::langs::b::kn::{KannadaOptions, KannadaSegmenter};
#[cfg(feature = "lang-ml")]
use crate::langs::b::ml::{MalayalamOptions, MalayalamSegmenter};
#[cfg(feature = "lang-sa")]
use crate::langs::b::sa::{SanskritOptions, SanskritSegmenter};
#[cfg(feature = "lang-ta")]
use crate::langs::b::ta::{TamilOptions, TamilSegmenter};
#[cfg(feature = "lang-te")]
use crate::langs::b::te::{TeluguOptions, TeluguSegmenter};
#[cfg(feature = "lang-tl")]
use crate::langs::b::tl::{TagalogAffixOptions, TagalogAffixSegmenter};
#[cfg(feature = "lang-tr")]
use crate::langs::b::tr::{TurkishOptions, TurkishSegmenter};
#[cfg(feature = "lang-ur")]
use crate::langs::b::ur::{UrduOptions, UrduSegmenter};
#[cfg(feature = "lang-th")]
use crate::langs::c::th::{ThaiNewmmOptions, ThaiNewmmSegmenter};
#[cfg(feature = "lang-vi")]
use crate::langs::c::vi::{VietnameseOptions, VietnameseSegmenter};
#[cfg(feature = "lang-zh")]
use crate::langs::c::zh::{ChineseJiebaOptions, ChineseJiebaSegmenter};
#[cfg(feature = "lang-ja")]
use crate::langs::d::ja::{JapaneseOptions, JapaneseSegmenter};
#[cfg(feature = "lang-ko")]
use crate::langs::d::ko::{KoreanOptions, KoreanSegmenter};
use crate::langs::{
    LANGUAGE_CATALOG, create_language_spec, create_raw_segmenter, lookup_catalog_entry,
    resolve_segmenter_lang_alias,
};
use crate::limits::SegmenterLimits;

// DD:DQ-13 — Propagate E048 for disabled/unknown language codes and Unimplemented { deferred_id } for deferred packs.
// DD:DQ-14 — Provide register_segmenter_languages, register_segmenter_registries, blank, and blank_with_options.
// DD:DQ-26 — Register all 25 active Archetype A LanguageSpec implementations directly without O-1 fallback.
// DD:DQ-22 — Delegate enabled lang-en directly to spacy-resf-rules EnLanguage without rule duplication.
// DD:DQ-23 — Register active Archetype A LanguageSpec instances directly for native spacy-resf-language Tokenizer use.
// DD:DQ-28 — Accept optional Arc<dyn MorphParadigmAnalyzer> on BlankOptions and wire post-tokenization annotation.
// DD:DQ-35 — Bind Thai STOP_WORDS, LIKE_NUM, and ThaiNewmmOptions custom lexicon overrides in L5 bridge.
// DD:DQ-36 — Bind Chinese STOP_WORDS, LIKE_NUM, and ChineseJiebaOptions custom lexicon overrides in L5 bridge.
// DD:DQ-38 — Support direct Archetype C custom lexicon injection in blank_with_options even without bundled-dicts.
// DD:DQ-40 — Route all 3 active Archetype C languages (th, zh, vi) through SegmenterLanguageSpec and BlankOptions.
// DD:DQ-43 — Bind VietnameseOptions custom dictionary and .RDR rule-tree overrides directly in blank_with_options.
// DD:DQ-44 — Bind Vietnamese STOP_WORDS and LIKE_NUM on SegmenterLanguageSpec and direct BlankOptions pipelines.
// DD:DQ-46 — Route active Archetype B languages (id, ms, tl, fa, ur) through SegmenterLanguageSpec and BlankOptions.
// DD:DQ-53 — Bind Archetype B defaults (STOP_WORDS, LIKE_NUM, IS_CURRENCY, RTL WritingSystem) and custom BlankOptions overrides.
// DD:DQ-55 — Route active Semitic languages (he, ar) through SegmenterLanguageSpec and BlankOptions.
// DD:DQ-59 — Bind HebrewOptions and ArabicOptions direct injection slots and propagate external resource serializability.
// DD:DQ-61 — Route all 10 active Archetype B languages (including tr, fi, hu) through SegmenterLanguageSpec and BlankOptions.
// DD:DQ-66 — Bind TurkishOptions, FinnishOptions, and HungarianOptions direct injection slots and external .hfstol serializability.
// DD:DQ-68 — Route active Korean (ko) under Archetype D.
// DD:DQ-72 — Propagate is_serializable() == false when KoreanOptions or JapaneseOptions references external dictionary or user lexicon files.
// DD:DQ-73 — Bind Korean STOP_WORDS, WritingSystem, LIKE_NUM, and BlankOptions::korean_options direct injection.
// DD:DQ-75 — Route active Japanese (ja) under Archetype D so all 40 ISO codes across 39 language groups are active.
// DD:DQ-79 — Bind Japanese STOP_WORDS, WritingSystem, LIKE_NUM, and BlankOptions::japanese_options direct injection.
// DD:DQ-81 — Canonicalize the @tokenizers factory identifier to "morpheme_segmentation.SegmenterTokenizer.v1" for v1.0.0.
// DD:DQ-87 — Route deferred O-5 catalog languages through SegmenterLanguageSpec to return SpacyError::Unimplemented { deferred_id: "O-5" }.
// DD:DQ-89 — Attach optional HindiMorphOptions post-tokenization lemma, UD Morphology, and Token._.morphemes annotation in blank_with_options.
// DD:DQ-92 — Resolve ISO 639-2/3 three-letter Indic aliases consistently across blank, LanguageRegistry, and SegmenterTokenizer.v1.
// DD:DQ-93 — Register all 32 active Archetype A LanguageSpec implementations directly including the 7 new Indo-Aryan rule packs.
// DD:DQ-95 — Route active Sanskrit and Dravidian Archetype B languages (sa, ta, ml, te, kn) through SegmenterLanguageSpec and BlankOptions.
// DD:DQ-101 — Bind sanskrit_options, tamil_options, malayalam_options, telugu_options, and kannada_options on BlankOptions with SpacyError::Config on mismatch or missing dicts.
// DD:DQ-103 — Register all 40 active Archetype A LanguageSpec implementations directly so all 60 ISO codes instantiate without deferred Unimplemented branches.
// DD:DQ-104 — Bind low_resource_indic_morph_options on BlankOptions for the 8 low-resource Indic languages with SpacyError::Config on language mismatch.

/// Canonical `@tokenizers` factory identifier registered in [`RegistryHub`].
pub const SEGMENTER_TOKENIZER_FACTORY: &str = "morpheme_segmentation.SegmenterTokenizer.v1";

/// [`LanguageSpec`] binding a target ISO language code to [`SEGMENTER_TOKENIZER_FACTORY`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmenterLanguageSpec {
    lang_code: &'static str,
}

impl SegmenterLanguageSpec {
    /// Creates a [`SegmenterLanguageSpec`] for `lang_code`.
    #[must_use]
    pub const fn new(lang_code: &'static str) -> Self {
        Self { lang_code }
    }
}

impl LanguageSpec for SegmenterLanguageSpec {
    fn lang_code(&self) -> &str {
        self.lang_code
    }

    fn defaults(&self) -> LanguageDefaults {
        let mut defaults = LanguageDefaults::base();
        defaults.lang = String::from(self.lang_code);

        let mut tok_sec = ConfigSection::new();
        tok_sec.insert(
            "@tokenizers",
            ConfigValue::String(String::from(SEGMENTER_TOKENIZER_FACTORY)),
        );
        tok_sec.insert("lang", ConfigValue::String(String::from(self.lang_code)));

        if let Some(ConfigValue::Section(nlp_sec)) = defaults.config.root_mut().get_mut("nlp") {
            nlp_sec.insert("lang", ConfigValue::String(String::from(self.lang_code)));
            nlp_sec.insert("tokenizer", ConfigValue::Section(tok_sec));
        }

        crate::langs::b::configure_archetype_b_defaults(self.lang_code, &mut defaults);
        crate::langs::c::configure_archetype_c_defaults(self.lang_code, &mut defaults);
        crate::langs::d::configure_archetype_d_defaults(self.lang_code, &mut defaults);

        defaults
    }
}

/// Registers [`LanguageSpec`] entries for all Cargo feature-enabled languages into `registry`.
///
/// Archetype A languages register their native rule-pack [`LanguageSpec`] (with `"en"` delegating
/// directly to [`spacy_rules::EnLanguage`]), while Archetype B–D entries bind
/// [`SegmenterLanguageSpec`]. Replaces any pre-existing specification sharing the same canonical
/// ISO code via [`LanguageRegistry::register_or_replace`].
///
/// # Errors
///
/// Propagates [`SpacyError`] if a rule-pack validation fails or `registry` rejects a language code.
pub fn register_segmenter_languages(registry: &mut LanguageRegistry) -> Result<()> {
    for entry in LANGUAGE_CATALOG {
        if entry.is_feature_enabled {
            if entry.archetype == EngineArchetype::ArchetypeA {
                let spec = create_language_spec(entry.lang_code)?;
                registry.register_or_replace(spec)?;
            } else {
                registry
                    .register_or_replace(Arc::new(SegmenterLanguageSpec::new(entry.lang_code)))?;
            }
        }
    }
    Ok(())
}

/// Resolves a registered [`LanguageSpec`] in `registry` by exact language code first and then via
/// [`resolve_segmenter_lang_alias`] (supporting all 20 scheduled Indic three-letter aliases).
///
/// # Errors
///
/// Returns [`SpacyError::Domain`] (`E048`) if neither `lang` nor its canonical alias is registered
/// in `registry`.
pub fn get_segmenter_language_spec(
    registry: &LanguageRegistry,
    lang: &str,
) -> Result<Arc<dyn LanguageSpec>> {
    if registry.contains(lang) {
        return registry.get(lang);
    }
    let resolved = resolve_segmenter_lang_alias(lang);
    if resolved != lang && registry.contains(resolved) {
        return registry.get(resolved);
    }
    Err(SpacyError::domain(
        "E048",
        format!(
            "Can't import language {lang} or any matching language from morpheme_segmentation: language '{lang}' is not registered."
        ),
    ))
}

/// Registers [`SEGMENTER_TOKENIZER_FACTORY`] (`"morpheme_segmentation.SegmenterTokenizer.v1"`)
/// under the `"tokenizers"` namespace in `hub`.
///
/// # Errors
///
/// Returns [`SpacyError::Registry`] if `"morpheme_segmentation.SegmenterTokenizer.v1"` is already
/// registered in `hub`.
pub fn register_segmenter_registries(hub: &mut RegistryHub) -> Result<()> {
    hub.register("tokenizers", SEGMENTER_TOKENIZER_FACTORY, |section| {
        build_segmenter_tokenizer_factory(&section)
    })
}

fn build_segmenter_tokenizer_factory(section: &ResolvedSection) -> Result<FactoryOutput> {
    let explicit_lang = parse_optional_string(section, "lang")?;
    let granularity = match parse_optional_string(section, "granularity")? {
        Some(raw) => Some(
            SegmentationGranularity::parse(&raw)
                .map_err(|e| SpacyError::Config(format!("[nlp.tokenizer] {e}")))?,
        ),
        None => None,
    };

    let mut limits = SegmenterLimits::default();
    if let Some(v) = parse_optional_usize(section, "max_input_bytes")? {
        limits.max_input_bytes = v;
    }
    if let Some(v) = parse_optional_usize(section, "max_resource_bytes")? {
        limits.max_resource_bytes = v;
    }
    if let Some(v) = parse_optional_usize(section, "max_lexicon_entries")? {
        limits.max_lexicon_entries = v;
    }
    if let Some(v) = parse_optional_usize(section, "max_lattice_edges_per_chunk")? {
        limits.max_lattice_edges_per_chunk = v;
    }

    let external_resource = parse_optional_bool(section, "external_resource", false)?;
    let has_resource_path = parse_optional_string(section, "resource_path")?.is_some();
    let serializable = !(external_resource || has_resource_path);

    let factory = DocTokenizerFactory::new(move |defaults, vocab| {
        let raw_code = match &explicit_lang {
            Some(code) if !code.is_empty() => code.as_str(),
            _ => defaults.lang.as_str(),
        };
        let lang_code = resolve_segmenter_lang_alias(raw_code);
        let segmenter = create_raw_segmenter(lang_code)?;
        let effective_granularity = granularity.unwrap_or_else(|| segmenter.default_granularity());
        let tokenizer = SegmenterDocTokenizer::with_options(
            vocab,
            segmenter,
            effective_granularity,
            limits,
            serializable,
        );
        Ok(Box::new(tokenizer))
    });

    Ok(Box::new(factory))
}

/// Options configuring [`blank_with_options`] and [`language_with_segmenter`].
#[derive(Default)]
pub struct BlankOptions<'a> {
    /// Optional pre-existing shared [`Vocab`] (`E150` if language conflicts).
    pub vocab: Option<Arc<Vocab>>,
    /// Optional partial or full [`Config`] merged onto language defaults (`E958` if `[nlp] lang` conflicts).
    pub config: Option<Config>,
    /// Optional [`LanguageMeta`] overrides.
    pub meta: Option<LanguageMeta>,
    /// Optional override for [`SegmentationGranularity`].
    pub granularity: Option<SegmentationGranularity>,
    /// Defensive execution limits applied to the constructed [`SegmenterDocTokenizer`].
    pub limits: SegmenterLimits,
    /// When `true`, automatically registers `Token._.morphemes` on the pipeline's [`Vocab`].
    pub register_extensions: bool,
    /// Optional morphological paradigm analyzer projecting candidates into `Token._.morphemes`.
    #[cfg(feature = "archetype-a")]
    pub paradigm_analyzer: Option<Arc<dyn MorphParadigmAnalyzer>>,
    /// Optional stem-lexicon-backed paradigm lemmatizer and UD morphology configuration for the 8
    /// low-resource Indic languages (`sd`, `ks`, `gom`, `sat`, `mni`, `mai`, `doi`, `brx`).
    #[cfg(feature = "archetype-a")]
    pub low_resource_indic_morph_options: Option<IndicLowResourceMorphOptions>,
    /// Optional Hindi (`hi`) non-splitting paradigm lemmatizer and UD morphology configuration.
    #[cfg(feature = "lang-hi")]
    pub hindi_morph_options: Option<HindiMorphOptions>,
    /// Optional Thai (`th`) `newmm` configuration (`safe_mode` and custom/external lexicons).
    #[cfg(feature = "lang-th")]
    pub thai_options: Option<ThaiNewmmOptions>,
    /// Optional Chinese (`zh`) `Jieba` / `BiMM` configuration and lexicon overrides.
    #[cfg(feature = "lang-zh")]
    pub chinese_options: Option<ChineseJiebaOptions>,
    /// Optional Vietnamese (`vi`) `BiMM` / `SCRDR` configuration, lexicon, and `.RDR` rule overrides.
    #[cfg(feature = "lang-vi")]
    pub vietnamese_options: Option<VietnameseOptions>,
    /// Optional Indonesian (`id`) and Malay (`ms`) `Sastrawi` ECS configuration and lexicon overrides.
    #[cfg(feature = "lang-id")]
    pub malay_indonesian_options: Option<MalayIndonesianOptions>,
    /// Optional Tagalog (`tl`) affix-stripping configuration and root lexicon overrides.
    #[cfg(feature = "lang-tl")]
    pub tagalog_options: Option<TagalogAffixOptions>,
    /// Optional Persian (`fa`) `Hazm` configuration, word lexicon, and verb table overrides.
    #[cfg(feature = "lang-fa")]
    pub persian_options: Option<PersianHazmOptions>,
    /// Optional Urdu (`ur`) configuration and `WORDS_SPACE` / word lexicon overrides.
    #[cfg(feature = "lang-ur")]
    pub urdu_options: Option<UrduOptions>,
    /// Optional Hebrew (`he`) clitic/possessive configuration and custom/external stem lexicons.
    #[cfg(feature = "lang-he")]
    pub hebrew_options: Option<HebrewOptions>,
    /// Optional Arabic (`ar`) Camel Morph / BAMA / ALMORGEANA configuration and lexicon overrides.
    #[cfg(feature = "lang-ar")]
    pub arabic_options: Option<ArabicOptions>,
    /// Optional Turkish (`tr`) `Zemberek` / external `.hfstol` configuration and lexicon overrides.
    #[cfg(feature = "lang-tr")]
    pub turkish_options: Option<TurkishOptions>,
    /// Optional Finnish (`fi`) Kotus / external `.hfstol` configuration and lexicon overrides.
    #[cfg(feature = "lang-fi")]
    pub finnish_options: Option<FinnishOptions>,
    /// Optional Hungarian (`hu`) Wiktionary / external `.hfstol` configuration and lexicon overrides.
    #[cfg(feature = "lang-hu")]
    pub hungarian_options: Option<HungarianOptions>,
    /// Optional Sanskrit (`sa`) Devanagari reverse-sandhi / external `.hfstol` configuration and lexicon overrides.
    #[cfg(feature = "lang-sa")]
    pub sanskrit_options: Option<SanskritOptions>,
    /// Optional Tamil (`ta`) Nannool reverse-punarchi / external `.hfstol` configuration and lexicon overrides.
    #[cfg(feature = "lang-ta")]
    pub tamil_options: Option<TamilOptions>,
    /// Optional Malayalam (`ml`) `mlmorph` / external `.hfstol` configuration and lexicon overrides.
    #[cfg(feature = "lang-ml")]
    pub malayalam_options: Option<MalayalamOptions>,
    /// Optional Telugu (`te`) Dravidian reverse-sandhi / external `.hfstol` configuration and lexicon overrides.
    #[cfg(feature = "lang-te")]
    pub telugu_options: Option<TeluguOptions>,
    /// Optional Kannada (`kn`) Dravidian reverse-sandhi, OOV guesser, and external `.hfstol` configuration.
    #[cfg(feature = "lang-kn")]
    pub kannada_options: Option<KannadaOptions>,
    /// Optional Korean (`ko`) `Open Korean Text` / external `mecab-ko` configuration and lexicon overrides.
    #[cfg(feature = "lang-ko")]
    pub korean_options: Option<KoreanOptions>,
    /// Optional Japanese (`ja`) `JUMAN 7.0` + `Sudachi` / external static dictionary configuration and lexicon overrides.
    #[cfg(feature = "lang-ja")]
    pub japanese_options: Option<JapaneseOptions>,
    /// Optional caller-managed [`LanguageRegistry`].
    pub lang_registry: Option<&'a LanguageRegistry>,
    /// Optional caller-managed [`FactoryRegistry`] (defaults to `spacy-rules` built-in factories).
    pub factory_registry: Option<&'a FactoryRegistry>,
    /// Optional caller-managed [`RegistryHub`].
    pub registry_hub: Option<&'a RegistryHub>,
}

impl fmt::Debug for BlankOptions<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("BlankOptions");
        s.field("vocab", &self.vocab)
            .field("config", &self.config)
            .field("meta", &self.meta)
            .field("granularity", &self.granularity)
            .field("limits", &self.limits)
            .field("register_extensions", &self.register_extensions);
        #[cfg(feature = "archetype-a")]
        {
            let analyzer_lang = self.paradigm_analyzer.as_ref().map(|a| a.lang_code());
            s.field("paradigm_analyzer_lang", &analyzer_lang);
            s.field(
                "low_resource_indic_morph_options",
                &self.low_resource_indic_morph_options,
            );
        }
        #[cfg(feature = "lang-hi")]
        {
            s.field("hindi_morph_options", &self.hindi_morph_options);
        }
        #[cfg(feature = "lang-th")]
        {
            s.field("thai_options", &self.thai_options);
        }
        #[cfg(feature = "lang-zh")]
        {
            s.field("chinese_options", &self.chinese_options);
        }
        #[cfg(feature = "lang-vi")]
        {
            s.field("vietnamese_options", &self.vietnamese_options);
        }
        #[cfg(feature = "lang-id")]
        {
            s.field("malay_indonesian_options", &self.malay_indonesian_options);
        }
        #[cfg(feature = "lang-tl")]
        {
            s.field("tagalog_options", &self.tagalog_options);
        }
        #[cfg(feature = "lang-fa")]
        {
            s.field("persian_options", &self.persian_options);
        }
        #[cfg(feature = "lang-ur")]
        {
            s.field("urdu_options", &self.urdu_options);
        }
        #[cfg(feature = "lang-he")]
        {
            s.field("hebrew_options", &self.hebrew_options);
        }
        #[cfg(feature = "lang-ar")]
        {
            s.field("arabic_options", &self.arabic_options);
        }
        #[cfg(feature = "lang-tr")]
        {
            s.field("turkish_options", &self.turkish_options);
        }
        #[cfg(feature = "lang-fi")]
        {
            s.field("finnish_options", &self.finnish_options);
        }
        #[cfg(feature = "lang-hu")]
        {
            s.field("hungarian_options", &self.hungarian_options);
        }
        #[cfg(feature = "lang-sa")]
        {
            s.field("sanskrit_options", &self.sanskrit_options);
        }
        #[cfg(feature = "lang-ta")]
        {
            s.field("tamil_options", &self.tamil_options);
        }
        #[cfg(feature = "lang-ml")]
        {
            s.field("malayalam_options", &self.malayalam_options);
        }
        #[cfg(feature = "lang-te")]
        {
            s.field("telugu_options", &self.telugu_options);
        }
        #[cfg(feature = "lang-kn")]
        {
            s.field("kannada_options", &self.kannada_options);
        }
        #[cfg(feature = "lang-ko")]
        {
            s.field("korean_options", &self.korean_options);
        }
        #[cfg(feature = "lang-ja")]
        {
            s.field("japanese_options", &self.japanese_options);
        }
        s.field("lang_registry", &self.lang_registry)
            .field("factory_registry", &self.factory_registry)
            .field("registry_hub", &self.registry_hub)
            .finish()
    }
}

impl<'a> BlankOptions<'a> {
    /// Creates default [`BlankOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the output [`SegmentationGranularity`].
    #[must_use]
    pub const fn with_granularity(mut self, granularity: SegmentationGranularity) -> Self {
        self.granularity = Some(granularity);
        self
    }

    /// Overrides the [`SegmenterLimits`].
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Enables or disables automatic `Token._.morphemes` extension registration.
    #[must_use]
    pub const fn with_register_extensions(mut self, register_extensions: bool) -> Self {
        self.register_extensions = register_extensions;
        self
    }

    /// Attaches an optional [`MorphParadigmAnalyzer`] that populates `Token._.morphemes`
    /// during pipeline execution.
    #[cfg(feature = "archetype-a")]
    #[must_use]
    pub fn with_paradigm_analyzer(mut self, analyzer: Arc<dyn MorphParadigmAnalyzer>) -> Self {
        self.paradigm_analyzer = Some(analyzer);
        self
    }

    /// Configures optional stem-verified morphological lemmatization and UD feature annotation
    /// for the 8 low-resource Indic Archetype A languages (`sd`, `ks`, `gom`, `sat`, `mni`,
    /// `mai`, `doi`, `brx`).
    #[cfg(feature = "archetype-a")]
    #[must_use]
    pub fn with_low_resource_indic_morph_options(
        mut self,
        low_resource_indic_morph_options: IndicLowResourceMorphOptions,
    ) -> Self {
        self.low_resource_indic_morph_options = Some(low_resource_indic_morph_options);
        self
    }

    /// Configures optional Hindi (`hi`) non-splitting morphological lemmatization and UD feature annotation.
    #[cfg(feature = "lang-hi")]
    #[must_use]
    pub fn with_hindi_morph_options(mut self, hindi_morph_options: HindiMorphOptions) -> Self {
        self.hindi_morph_options = Some(hindi_morph_options);
        self
    }

    /// Configures Thai (`th`) `newmm` segmentation options (`safe_mode`, custom or external dictionaries).
    #[cfg(feature = "lang-th")]
    #[must_use]
    pub fn with_thai_options(mut self, thai_options: ThaiNewmmOptions) -> Self {
        self.thai_options = Some(thai_options);
        self
    }

    /// Configures Chinese (`zh`) `Jieba` / `BiMM` segmentation options and dictionary overrides.
    #[cfg(feature = "lang-zh")]
    #[must_use]
    pub fn with_chinese_options(mut self, chinese_options: ChineseJiebaOptions) -> Self {
        self.chinese_options = Some(chinese_options);
        self
    }

    /// Configures Vietnamese (`vi`) `BiMM` / `SCRDR` segmentation options, dictionaries, and `.RDR` rules.
    #[cfg(feature = "lang-vi")]
    #[must_use]
    pub fn with_vietnamese_options(mut self, vietnamese_options: VietnameseOptions) -> Self {
        self.vietnamese_options = Some(vietnamese_options);
        self
    }

    /// Configures Indonesian (`id`) or Malay (`ms`) `Sastrawi` ECS segmentation options and root lexicons.
    #[cfg(feature = "lang-id")]
    #[must_use]
    pub fn with_malay_indonesian_options(
        mut self,
        malay_indonesian_options: MalayIndonesianOptions,
    ) -> Self {
        self.malay_indonesian_options = Some(malay_indonesian_options);
        self
    }

    /// Configures Tagalog (`tl`) affix-stripping options and root lexicons.
    #[cfg(feature = "lang-tl")]
    #[must_use]
    pub fn with_tagalog_options(mut self, tagalog_options: TagalogAffixOptions) -> Self {
        self.tagalog_options = Some(tagalog_options);
        self
    }

    /// Configures Persian (`fa`) `Hazm` lemmatizer/clitic options and external/custom lexicons.
    #[cfg(feature = "lang-fa")]
    #[must_use]
    pub fn with_persian_options(mut self, persian_options: PersianHazmOptions) -> Self {
        self.persian_options = Some(persian_options);
        self
    }

    /// Configures Urdu (`ur`) unspaced boundary-restoration options and lexicons.
    #[cfg(feature = "lang-ur")]
    #[must_use]
    pub fn with_urdu_options(mut self, urdu_options: UrduOptions) -> Self {
        self.urdu_options = Some(urdu_options);
        self
    }

    /// Configures Hebrew (`he`) proclitic/possessive options and custom or external stem lexicons.
    #[cfg(feature = "lang-he")]
    #[must_use]
    pub fn with_hebrew_options(mut self, hebrew_options: HebrewOptions) -> Self {
        self.hebrew_options = Some(hebrew_options);
        self
    }

    /// Configures Arabic (`ar`) definite-article and custom/BAMA/ALMORGEANA lexicon options.
    #[cfg(feature = "lang-ar")]
    #[must_use]
    pub fn with_arabic_options(mut self, arabic_options: ArabicOptions) -> Self {
        self.arabic_options = Some(arabic_options);
        self
    }

    /// Configures Turkish (`tr`) apostrophe-case and custom/external `.dict` or `.hfstol` options.
    #[cfg(feature = "lang-tr")]
    #[must_use]
    pub fn with_turkish_options(mut self, turkish_options: TurkishOptions) -> Self {
        self.turkish_options = Some(turkish_options);
        self
    }

    /// Configures Finnish (`fi`) enclitic-particle and custom/external Kotus or `.hfstol` options.
    #[cfg(feature = "lang-fi")]
    #[must_use]
    pub fn with_finnish_options(mut self, finnish_options: FinnishOptions) -> Self {
        self.finnish_options = Some(finnish_options);
        self
    }

    /// Configures Hungarian (`hu`) `-e` clitic and custom/external lexicon or `.hfstol` options.
    #[cfg(feature = "lang-hu")]
    #[must_use]
    pub fn with_hungarian_options(mut self, hungarian_options: HungarianOptions) -> Self {
        self.hungarian_options = Some(hungarian_options);
        self
    }

    /// Configures Sanskrit (`sa`) Devanagari reverse-sandhi and custom/external lexicon or `.hfstol` options.
    #[cfg(feature = "lang-sa")]
    #[must_use]
    pub fn with_sanskrit_options(mut self, sanskrit_options: SanskritOptions) -> Self {
        self.sanskrit_options = Some(sanskrit_options);
        self
    }

    /// Configures Tamil (`ta`) Nannool reverse-punarchi and custom/external lexicon or `.hfstol` options.
    #[cfg(feature = "lang-ta")]
    #[must_use]
    pub fn with_tamil_options(mut self, tamil_options: TamilOptions) -> Self {
        self.tamil_options = Some(tamil_options);
        self
    }

    /// Configures Malayalam (`ml`) `mlmorph` and custom/external lexicon or `.hfstol` options.
    #[cfg(feature = "lang-ml")]
    #[must_use]
    pub fn with_malayalam_options(mut self, malayalam_options: MalayalamOptions) -> Self {
        self.malayalam_options = Some(malayalam_options);
        self
    }

    /// Configures Telugu (`te`) Dravidian reverse-sandhi and custom/external lexicon or `.hfstol` options.
    #[cfg(feature = "lang-te")]
    #[must_use]
    pub fn with_telugu_options(mut self, telugu_options: TeluguOptions) -> Self {
        self.telugu_options = Some(telugu_options);
        self
    }

    /// Configures Kannada (`kn`) Dravidian reverse-sandhi, OOV guesser, and custom/external lexicon or `.hfstol` options.
    #[cfg(feature = "lang-kn")]
    #[must_use]
    pub fn with_kannada_options(mut self, kannada_options: KannadaOptions) -> Self {
        self.kannada_options = Some(kannada_options);
        self
    }

    /// Configures Korean (`ko`) `Open Korean Text` or external `mecab-ko` dictionary options.
    #[cfg(feature = "lang-ko")]
    #[must_use]
    pub fn with_korean_options(mut self, korean_options: KoreanOptions) -> Self {
        self.korean_options = Some(korean_options);
        self
    }

    /// Configures Japanese (`ja`) `JUMAN 7.0` + `Sudachi` or external static dictionary options.
    #[cfg(feature = "lang-ja")]
    #[must_use]
    pub fn with_japanese_options(mut self, japanese_options: JapaneseOptions) -> Self {
        self.japanese_options = Some(japanese_options);
        self
    }
}

/// Creates a blank `spacy-resf` [`Language`] pipeline configured for `lang` with default [`BlankOptions`].
///
/// # Errors
///
/// - Returns [`SpacyError::Domain`] (`E048`) if `lang` is unknown or its Cargo `lang-*` feature is disabled.
/// - Returns [`SpacyError::Config`] if `lang` is a dictionary-backed segmenter compiled without `bundled-dicts`.
pub fn blank(lang: &str) -> Result<Language> {
    blank_with_options(lang, BlankOptions::default())
}

/// Creates a blank `spacy-resf` [`Language`] pipeline configured for `lang` with explicit [`BlankOptions`].
///
/// Injects feature-enabled segmenter languages, [`SEGMENTER_TOKENIZER_FACTORY`], and built-in
/// `spacy-rules` pipeline factories (`sentencizer`, `entity_ruler`, `lemmatizer`, etc.) whenever
/// the corresponding caller registries in `options` are `None`.
///
/// # Errors
///
/// - Returns [`SpacyError::Domain`] (`E048`) if `lang` is unregistered or disabled in Cargo features.
/// - Returns [`SpacyError::Domain`] (`E958` / `E150`) on config or vocabulary language conflicts.
/// - Returns [`SpacyError::Config`] if a dictionary-backed segmenter lacks both `bundled-dicts` and
///   an explicit custom or external lexicon override, or if language-specific options disagree with `lang`.
pub fn blank_with_options(lang: &str, mut options: BlankOptions<'_>) -> Result<Language> {
    let canonical_target = resolve_segmenter_lang_alias(lang);
    #[cfg(feature = "archetype-a")]
    let low_resource_indic_analyzer =
        if let Some(lr_opts) = options.low_resource_indic_morph_options.take() {
            Some(prepare_low_resource_indic_analyzer(
                lang,
                lr_opts,
                options.limits,
            )?)
        } else {
            None
        };
    #[cfg(feature = "lang-hi")]
    let hindi_analyzer = if let Some(mut hi_opts) = options.hindi_morph_options.take() {
        if canonical_target != "hi" {
            return Err(SpacyError::Config(format!(
                "BlankOptions::hindi_morph_options is only valid for Hindi ('hi' / 'hin'), found '{lang}'"
            )));
        }
        if hi_opts.limits == SegmenterLimits::new() && options.limits != SegmenterLimits::new() {
            hi_opts.limits = options.limits;
        }
        Some(Arc::new(HindiMorphAnalyzer::with_options(hi_opts)?))
    } else {
        None
    };
    let owned_lang_reg = match options.lang_registry {
        Some(_) => None,
        None => {
            let mut reg = LanguageRegistry::new();
            if let Some(entry) = lookup_catalog_entry(canonical_target)
                && entry.is_feature_enabled
            {
                if entry.archetype == EngineArchetype::ArchetypeA {
                    let spec = create_language_spec(entry.lang_code)?;
                    reg.register_or_replace(spec)?;
                } else {
                    reg.register_or_replace(Arc::new(SegmenterLanguageSpec::new(entry.lang_code)))?;
                }
            }
            Some(reg)
        }
    };
    let effective_lang_reg = match (&options.lang_registry, &owned_lang_reg) {
        (Some(r), _) => *r,
        (None, Some(r)) => r,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing language registry in blank_with_options",
            )));
        }
    };

    let owned_factory_reg = match options.factory_registry {
        Some(_) => None,
        None => Some(builtin_factory_registry()?),
    };
    let effective_factory_reg = match (&options.factory_registry, &owned_factory_reg) {
        (Some(r), _) => *r,
        (None, Some(r)) => r,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in blank_with_options",
            )));
        }
    };

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => {
            let mut hub = RegistryHub::new();
            register_segmenter_registries(&mut hub)?;
            Some(hub)
        }
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(h), _) => *h,
        (None, Some(h)) => h,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in blank_with_options",
            )));
        }
    };

    let effective_lang = if effective_lang_reg.contains(lang) {
        lang
    } else {
        resolve_segmenter_lang_alias(lang)
    };

    if let Some(ref mut user_cfg) = options.config
        && let Ok(ConfigValue::String(cfg_lang)) = user_cfg.get_value("nlp.lang")
        && !cfg_lang.is_empty()
    {
        let resolved_cfg_lang = if effective_lang_reg.contains(cfg_lang) {
            cfg_lang.as_str()
        } else {
            resolve_segmenter_lang_alias(cfg_lang)
        };
        if resolved_cfg_lang != effective_lang {
            return Err(SpacyError::domain(
                "E958",
                format!(
                    "Language code defined in config ({cfg_lang}) does not match language code of requested blank language '{effective_lang}'."
                ),
            ));
        }
        if cfg_lang != effective_lang {
            let normalized = String::from(effective_lang);
            if let Some(ConfigValue::Section(nlp_sec)) = user_cfg.root_mut().get_mut("nlp") {
                nlp_sec.insert("lang", ConfigValue::String(normalized));
            }
        }
    }

    let custom_direct_segmenter = extract_custom_direct_segmenter(
        lang,
        canonical_target,
        effective_lang,
        effective_lang_reg,
        &mut options,
    )?;

    #[cfg_attr(not(feature = "archetype-a"), allow(unused_mut))]
    let mut nlp =
        if let Some((static_canon, custom_seg, custom_serializable)) = custom_direct_segmenter {
            let mut prebuilt_reg = LanguageRegistry::new();
            prebuilt_reg.register_or_replace(Arc::new(PrebuiltSegmenterLanguageSpec {
                registered_code: String::from(effective_lang),
                canonical_code: static_canon,
            }))?;
            let mut built = spacy_language::blank_with_options(
                effective_lang,
                spacy_language::BlankOptions {
                    vocab: options.vocab,
                    config: options.config,
                    meta: options.meta,
                    lang_registry: Some(&prebuilt_reg),
                    factory_registry: Some(effective_factory_reg),
                    registry_hub: Some(effective_hub),
                },
            )?;
            let desired_gran = options
                .granularity
                .unwrap_or_else(|| custom_seg.default_granularity());
            let tokenizer = SegmenterDocTokenizer::with_options(
                Arc::clone(built.vocab()),
                custom_seg,
                desired_gran,
                options.limits,
                custom_serializable,
            );
            built.set_doc_tokenizer(Box::new(tokenizer));
            let lang_owned = String::from(built.lang());
            sync_segmenter_tokenizer_config(&mut built, &lang_owned, desired_gran)?;
            built
        } else {
            let mut built = spacy_language::blank_with_options(
                effective_lang,
                spacy_language::BlankOptions {
                    vocab: options.vocab,
                    config: options.config,
                    meta: options.meta,
                    lang_registry: Some(effective_lang_reg),
                    factory_registry: Some(effective_factory_reg),
                    registry_hub: Some(effective_hub),
                },
            )?;

            if let Some(tok) = built.tokenizer_as::<SegmenterDocTokenizer>() {
                let desired_gran = options.granularity.unwrap_or_else(|| tok.granularity());
                let desired_limits = options.limits;
                let updated = SegmenterDocTokenizer::with_options(
                    Arc::clone(built.vocab()),
                    Arc::clone(tok.segmenter_arc()),
                    desired_gran,
                    desired_limits,
                    tok.is_serializable(),
                );
                built.set_doc_tokenizer(Box::new(updated));
            }
            built
        };

    if options.register_extensions {
        register_morpheme_extensions(nlp.vocab(), false)?;
    }

    #[cfg(feature = "archetype-a")]
    if let Some(analyzer) = options.paradigm_analyzer {
        attach_paradigm_analyzer_pipe(&mut nlp, analyzer)?;
    }

    #[cfg(feature = "archetype-a")]
    if let Some(analyzer) = low_resource_indic_analyzer {
        attach_low_resource_indic_morph_pipe(&mut nlp, analyzer)?;
    }

    #[cfg(feature = "lang-hi")]
    if let Some(analyzer) = hindi_analyzer {
        attach_hindi_morph_pipe(&mut nlp, analyzer)?;
    }

    Ok(nlp)
}

#[cfg(feature = "archetype-a")]
fn prepare_low_resource_indic_analyzer(
    requested_lang: &str,
    mut lr_opts: IndicLowResourceMorphOptions,
    fallback_limits: SegmenterLimits,
) -> Result<Arc<IndicLowResourceMorphAnalyzer>> {
    let Some(target_canon) = IndicMorphFamily::canonical_lang_code(requested_lang) else {
        return Err(SpacyError::Config(format!(
            "BlankOptions::low_resource_indic_morph_options is only valid for low-resource Indic languages ('sd', 'ks', 'gom', 'sat', 'mni', 'mai', 'doi', 'brx'), found '{requested_lang}'"
        )));
    };
    if let Some(ref explicit_lang) = lr_opts.lang_code {
        let Some(opt_canon) = IndicMorphFamily::canonical_lang_code(explicit_lang) else {
            return Err(SpacyError::Config(format!(
                "IndicLowResourceMorphOptions::lang_code '{explicit_lang}' is not a supported low-resource Indic language"
            )));
        };
        if opt_canon != target_canon {
            return Err(SpacyError::Config(format!(
                "IndicLowResourceMorphOptions::lang_code '{explicit_lang}' ('{opt_canon}') does not match pipeline language '{requested_lang}' ('{target_canon}')"
            )));
        }
    } else {
        lr_opts.lang_code = Some(String::from(target_canon));
    }
    if lr_opts.limits == SegmenterLimits::new() && fallback_limits != SegmenterLimits::new() {
        lr_opts.limits = fallback_limits;
    }
    Ok(Arc::new(IndicLowResourceMorphAnalyzer::with_options(
        lr_opts,
    )?))
}

#[cfg(feature = "archetype-a")]
fn attach_low_resource_indic_morph_pipe(
    nlp: &mut Language,
    analyzer: Arc<IndicLowResourceMorphAnalyzer>,
) -> Result<()> {
    if !Token::has_extension(nlp.vocab(), MORPHEMES_EXTENSION_NAME)? {
        register_morpheme_extensions(nlp.vocab(), false)?;
    }
    let pipe = FunctionPipe::new("indic_low_resource_morph_analyzer", move |doc| {
        annotate_doc_with_paradigm_and_top_morph(doc, analyzer.as_ref())
    });
    let meta = FactoryMeta::new("indic_low_resource_morph_analyzer").with_assigns([
        "token.lemma",
        "token.morph",
        "token._.morphemes",
    ]);
    nlp.add_pipe_instance(
        "indic_low_resource_morph_analyzer",
        Box::new(pipe),
        meta,
        PipePosition::Last,
    )
}

#[cfg(feature = "lang-hi")]
fn attach_hindi_morph_pipe(nlp: &mut Language, analyzer: Arc<HindiMorphAnalyzer>) -> Result<()> {
    if !Token::has_extension(nlp.vocab(), MORPHEMES_EXTENSION_NAME)? {
        register_morpheme_extensions(nlp.vocab(), false)?;
    }
    let pipe = FunctionPipe::new("hindi_morph_analyzer", move |doc| {
        annotate_doc_with_paradigm_and_top_morph(doc, analyzer.as_ref())
    });
    let meta = FactoryMeta::new("hindi_morph_analyzer").with_assigns([
        "token.lemma",
        "token.morph",
        "token._.morphemes",
    ]);
    nlp.add_pipe_instance(
        "hindi_morph_analyzer",
        Box::new(pipe),
        meta,
        PipePosition::Last,
    )
}

#[cfg(feature = "archetype-a")]
fn attach_paradigm_analyzer_pipe(
    nlp: &mut Language,
    analyzer: Arc<dyn MorphParadigmAnalyzer>,
) -> Result<()> {
    let analyzer_lang = analyzer.lang_code();
    if !analyzer_lang.is_empty() && analyzer_lang != nlp.lang() {
        return Err(SpacyError::InvalidInput(format!(
            "paradigm analyzer language '{analyzer_lang}' does not match pipeline language '{}'",
            nlp.lang()
        )));
    }
    if !Token::has_extension(nlp.vocab(), MORPHEMES_EXTENSION_NAME)? {
        register_morpheme_extensions(nlp.vocab(), false)?;
    }
    let pipe = FunctionPipe::new("morph_paradigm_analyzer", move |doc| {
        annotate_doc_with_paradigm_analyzer(doc, analyzer.as_ref())
    });
    let meta = FactoryMeta::new("morph_paradigm_analyzer").with_assigns(["token._.morphemes"]);
    nlp.add_pipe_instance(
        "morph_paradigm_analyzer",
        Box::new(pipe),
        meta,
        PipePosition::Last,
    )
}

type DirectSegmenterTriple = (&'static str, Arc<dyn RawSegmenter>, bool);

#[cfg(any(
    feature = "lang-th",
    feature = "lang-zh",
    feature = "lang-vi",
    feature = "lang-id",
    feature = "lang-tl",
    feature = "lang-fa",
    feature = "lang-ur",
    feature = "lang-he",
    feature = "lang-ar",
    feature = "lang-tr",
    feature = "lang-fi",
    feature = "lang-hu",
    feature = "lang-sa",
    feature = "lang-ta",
    feature = "lang-ml",
    feature = "lang-te",
    feature = "lang-kn",
    feature = "lang-ko",
    feature = "lang-ja"
))]
fn extract_custom_direct_segmenter(
    lang: &str,
    canonical_target: &str,
    effective_lang: &str,
    effective_lang_reg: &LanguageRegistry,
    options: &mut BlankOptions<'_>,
) -> Result<Option<DirectSegmenterTriple>> {
    let mut out: Option<DirectSegmenterTriple> = None;
    #[cfg(feature = "lang-th")]
    if let Some(th_opts) = options.thai_options.take() {
        if canonical_target != "th" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::thai_options is only valid for Thai ('th'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !th_opts.uses_external_resources();
            let seg = ThaiNewmmSegmenter::with_options(th_opts)?;
            out = Some(("th", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-zh")]
    if let Some(zh_opts) = options.chinese_options.take() {
        if canonical_target != "zh" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::chinese_options is only valid for Chinese ('zh'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !zh_opts.uses_external_resources();
            let seg = ChineseJiebaSegmenter::with_options(zh_opts)?;
            out = Some(("zh", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-vi")]
    if let Some(vi_opts) = options.vietnamese_options.take() {
        if canonical_target != "vi" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::vietnamese_options is only valid for Vietnamese ('vi'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !vi_opts.uses_external_resources();
            let seg = VietnameseSegmenter::with_options(vi_opts)?;
            out = Some(("vi", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-id")]
    if let Some(id_opts) = options.malay_indonesian_options.take() {
        let static_canon = match canonical_target {
            "id" => "id",
            "ms" => "ms",
            _ => {
                return Err(SpacyError::InvalidInput(format!(
                    "BlankOptions::malay_indonesian_options is only valid for Indonesian ('id') or Malay ('ms'), found '{lang}'"
                )));
            }
        };
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !id_opts.uses_external_resources();
            let seg = MalayIndonesianSegmenter::with_options_for_lang(static_canon, id_opts)?;
            out = Some((static_canon, Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-tl")]
    if let Some(tl_opts) = options.tagalog_options.take() {
        if canonical_target != "tl" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::tagalog_options is only valid for Tagalog ('tl'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !tl_opts.uses_external_resources();
            let seg = TagalogAffixSegmenter::with_options(tl_opts)?;
            out = Some(("tl", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-fa")]
    if let Some(fa_opts) = options.persian_options.take() {
        if canonical_target != "fa" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::persian_options is only valid for Persian ('fa'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !fa_opts.uses_external_resources();
            let seg = PersianHazmSegmenter::with_options(fa_opts)?;
            out = Some(("fa", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-ur")]
    if let Some(ur_opts) = options.urdu_options.take() {
        if canonical_target != "ur" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::urdu_options is only valid for Urdu ('ur'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !ur_opts.uses_external_resources();
            let seg = UrduSegmenter::with_options(ur_opts)?;
            out = Some(("ur", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-he")]
    if let Some(he_opts) = options.hebrew_options.take() {
        if canonical_target != "he" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::hebrew_options is only valid for Hebrew ('he'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !he_opts.uses_external_resources();
            let seg = HebrewSegmenter::with_options(he_opts)?;
            out = Some(("he", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-ar")]
    if let Some(ar_opts) = options.arabic_options.take() {
        if canonical_target != "ar" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::arabic_options is only valid for Arabic ('ar'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !ar_opts.uses_external_resources();
            let seg = ArabicSegmenter::with_options(ar_opts)?;
            out = Some(("ar", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-tr")]
    if let Some(tr_opts) = options.turkish_options.take() {
        if canonical_target != "tr" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::turkish_options is only valid for Turkish ('tr'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !tr_opts.uses_external_resources();
            let seg = TurkishSegmenter::with_options(tr_opts)?;
            out = Some(("tr", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-fi")]
    if let Some(fi_opts) = options.finnish_options.take() {
        if canonical_target != "fi" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::finnish_options is only valid for Finnish ('fi'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !fi_opts.uses_external_resources();
            let seg = FinnishSegmenter::with_options(fi_opts)?;
            out = Some(("fi", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-hu")]
    if let Some(hu_opts) = options.hungarian_options.take() {
        if canonical_target != "hu" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::hungarian_options is only valid for Hungarian ('hu'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !hu_opts.uses_external_resources();
            let seg = HungarianSegmenter::with_options(hu_opts)?;
            out = Some(("hu", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-sa")]
    if let Some(mut sa_opts) = options.sanskrit_options.take() {
        if canonical_target != "sa" {
            return Err(SpacyError::Config(format!(
                "BlankOptions::sanskrit_options is only valid for Sanskrit ('sa' / 'san'), found '{lang}'"
            )));
        }
        if sa_opts.limits == SegmenterLimits::new() && options.limits != SegmenterLimits::new() {
            sa_opts.limits = options.limits;
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !sa_opts.uses_external_resources();
            let seg = SanskritSegmenter::with_options(sa_opts)?;
            out = Some(("sa", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-ta")]
    if let Some(mut ta_opts) = options.tamil_options.take() {
        if canonical_target != "ta" {
            return Err(SpacyError::Config(format!(
                "BlankOptions::tamil_options is only valid for Tamil ('ta' / 'tam'), found '{lang}'"
            )));
        }
        if ta_opts.limits == SegmenterLimits::new() && options.limits != SegmenterLimits::new() {
            ta_opts.limits = options.limits;
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !ta_opts.uses_external_resources();
            let seg = TamilSegmenter::with_options(ta_opts)?;
            out = Some(("ta", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-ml")]
    if let Some(mut ml_opts) = options.malayalam_options.take() {
        if canonical_target != "ml" {
            return Err(SpacyError::Config(format!(
                "BlankOptions::malayalam_options is only valid for Malayalam ('ml' / 'mal'), found '{lang}'"
            )));
        }
        if ml_opts.limits == SegmenterLimits::new() && options.limits != SegmenterLimits::new() {
            ml_opts.limits = options.limits;
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !ml_opts.uses_external_resources();
            let seg = MalayalamSegmenter::with_options(ml_opts)?;
            out = Some(("ml", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-te")]
    if let Some(mut te_opts) = options.telugu_options.take() {
        if canonical_target != "te" {
            return Err(SpacyError::Config(format!(
                "BlankOptions::telugu_options is only valid for Telugu ('te' / 'tel'), found '{lang}'"
            )));
        }
        if te_opts.limits == SegmenterLimits::new() && options.limits != SegmenterLimits::new() {
            te_opts.limits = options.limits;
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !te_opts.uses_external_resources();
            let seg = TeluguSegmenter::with_options(te_opts)?;
            out = Some(("te", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-kn")]
    if let Some(mut kn_opts) = options.kannada_options.take() {
        if canonical_target != "kn" {
            return Err(SpacyError::Config(format!(
                "BlankOptions::kannada_options is only valid for Kannada ('kn' / 'kan'), found '{lang}'"
            )));
        }
        if kn_opts.limits == SegmenterLimits::new() && options.limits != SegmenterLimits::new() {
            kn_opts.limits = options.limits;
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !kn_opts.uses_external_resources();
            let seg = KannadaSegmenter::with_options(kn_opts)?;
            out = Some(("kn", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-ko")]
    if let Some(ko_opts) = options.korean_options.take() {
        if canonical_target != "ko" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::korean_options is only valid for Korean ('ko'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !ko_opts.uses_external_resources();
            let seg = KoreanSegmenter::with_options(ko_opts)?;
            out = Some(("ko", Arc::new(seg), serializable));
        }
    }
    #[cfg(feature = "lang-ja")]
    if let Some(ja_opts) = options.japanese_options.take() {
        if canonical_target != "ja" {
            return Err(SpacyError::InvalidInput(format!(
                "BlankOptions::japanese_options is only valid for Japanese ('ja'), found '{lang}'"
            )));
        }
        if effective_lang_reg.contains(effective_lang) {
            let serializable = !ja_opts.uses_external_resources();
            let seg = JapaneseSegmenter::with_options(ja_opts)?;
            out = Some(("ja", Arc::new(seg), serializable));
        }
    }
    Ok(out)
}

#[cfg(not(any(
    feature = "lang-th",
    feature = "lang-zh",
    feature = "lang-vi",
    feature = "lang-id",
    feature = "lang-tl",
    feature = "lang-fa",
    feature = "lang-ur",
    feature = "lang-he",
    feature = "lang-ar",
    feature = "lang-tr",
    feature = "lang-fi",
    feature = "lang-hu",
    feature = "lang-sa",
    feature = "lang-ta",
    feature = "lang-ml",
    feature = "lang-te",
    feature = "lang-kn",
    feature = "lang-ko",
    feature = "lang-ja"
)))]
const fn extract_custom_direct_segmenter(
    _lang: &str,
    _canonical_target: &str,
    _effective_lang: &str,
    _effective_lang_reg: &LanguageRegistry,
    _options: &mut BlankOptions<'_>,
) -> Result<Option<DirectSegmenterTriple>> {
    Ok(None)
}

struct PrebuiltSegmenterLanguageSpec {
    registered_code: String,
    canonical_code: &'static str,
}

impl LanguageSpec for PrebuiltSegmenterLanguageSpec {
    fn lang_code(&self) -> &str {
        &self.registered_code
    }

    fn defaults(&self) -> LanguageDefaults {
        let mut d = SegmenterLanguageSpec::new(self.canonical_code).defaults();
        d.lang.clone_from(&self.registered_code);
        d.prefixes.clear();
        d.suffixes.clear();
        d.infixes.clear();
        d.tokenizer_exceptions.clear();
        d.url_match = None;
        if let Some(ConfigValue::Section(nlp_sec)) = d.config.root_mut().get_mut("nlp") {
            nlp_sec.insert("lang", ConfigValue::String(self.registered_code.clone()));
            nlp_sec.remove("tokenizer");
        }
        d
    }
}

struct CustomDirectLanguageSpec {
    code: String,
}

impl LanguageSpec for CustomDirectLanguageSpec {
    fn lang_code(&self) -> &str {
        &self.code
    }

    fn defaults(&self) -> LanguageDefaults {
        let mut d = LanguageDefaults::base();
        d.lang = self.code.clone();
        // Empty affix patterns avoid unnecessary default regex compilation before set_doc_tokenizer.
        d.prefixes.clear();
        d.suffixes.clear();
        d.infixes.clear();
        d.tokenizer_exceptions.clear();
        d.url_match = None;
        d
    }
}

/// Assembles a `spacy-resf` [`Language`] pipeline bound directly to a caller-supplied [`RawSegmenter`].
///
/// Pre-registers all built-in `spacy-rules` pipeline components (`sentencizer`, `entity_ruler`,
/// `lemmatizer`, etc.) and synchronizes `[nlp.tokenizer]` in `Language::config()`.
///
/// # Errors
///
/// Returns [`SpacyError`] if `lang` is empty/whitespace, if `options.vocab` or `options.config`
/// disagrees with `lang` (`E150` / `E958`), or if `options.register_extensions` collides (`E090`).
pub fn language_with_segmenter(
    lang: &str,
    segmenter: Arc<dyn RawSegmenter>,
    options: BlankOptions<'_>,
) -> Result<Language> {
    let mut temp_reg = LanguageRegistry::new();
    temp_reg.register(Arc::new(CustomDirectLanguageSpec {
        code: String::from(lang),
    }))?;

    let owned_factory_reg = match options.factory_registry {
        Some(_) => None,
        None => Some(builtin_factory_registry()?),
    };
    let effective_factory_reg = match (&options.factory_registry, &owned_factory_reg) {
        (Some(r), _) => *r,
        (None, Some(r)) => r,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in language_with_segmenter",
            )));
        }
    };

    let mut nlp = spacy_language::blank_with_options(
        lang,
        spacy_language::BlankOptions {
            vocab: options.vocab,
            config: options.config,
            meta: options.meta,
            lang_registry: Some(&temp_reg),
            factory_registry: Some(effective_factory_reg),
            registry_hub: options.registry_hub,
        },
    )?;

    if options.register_extensions {
        register_morpheme_extensions(nlp.vocab(), false)?;
    }

    let granularity = options
        .granularity
        .unwrap_or_else(|| segmenter.default_granularity());
    let tokenizer = SegmenterDocTokenizer::with_options(
        Arc::clone(nlp.vocab()),
        segmenter,
        granularity,
        options.limits,
        true,
    );
    nlp.set_doc_tokenizer(Box::new(tokenizer));
    sync_segmenter_tokenizer_config(&mut nlp, lang, granularity)?;

    #[cfg(feature = "archetype-a")]
    if let Some(analyzer) = options.paradigm_analyzer {
        attach_paradigm_analyzer_pipe(&mut nlp, analyzer)?;
    }

    #[cfg(feature = "archetype-a")]
    if let Some(lr_opts) = options.low_resource_indic_morph_options {
        let analyzer = prepare_low_resource_indic_analyzer(lang, lr_opts, options.limits)?;
        attach_low_resource_indic_morph_pipe(&mut nlp, analyzer)?;
    }

    #[cfg(feature = "lang-hi")]
    if let Some(mut hi_opts) = options.hindi_morph_options {
        if resolve_segmenter_lang_alias(lang) != "hi" {
            return Err(SpacyError::Config(format!(
                "BlankOptions::hindi_morph_options is only valid for Hindi ('hi' / 'hin'), found '{lang}'"
            )));
        }
        if hi_opts.limits == SegmenterLimits::new() && options.limits != SegmenterLimits::new() {
            hi_opts.limits = options.limits;
        }
        let analyzer = Arc::new(HindiMorphAnalyzer::with_options(hi_opts)?);
        attach_hindi_morph_pipe(&mut nlp, analyzer)?;
    }

    Ok(nlp)
}

fn sync_segmenter_tokenizer_config(
    nlp: &mut Language,
    lang: &str,
    granularity: SegmentationGranularity,
) -> Result<()> {
    let mut tok_sec = ConfigSection::new();
    tok_sec.insert(
        "@tokenizers",
        ConfigValue::String(String::from(SEGMENTER_TOKENIZER_FACTORY)),
    );
    tok_sec.insert("lang", ConfigValue::String(String::from(lang)));
    tok_sec.insert(
        "granularity",
        ConfigValue::String(String::from(granularity.as_str())),
    );

    let Some(ConfigValue::Section(nlp_sec)) = nlp.config_mut().root_mut().get_mut("nlp") else {
        return Err(SpacyError::Config(String::from(
            "expected [nlp] section in Language config",
        )));
    };
    nlp_sec.insert("tokenizer", ConfigValue::Section(tok_sec));
    Ok(())
}

fn parse_optional_string(section: &ResolvedSection, key: &str) -> Result<Option<String>> {
    match section.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::String(s)) => Ok(Some(s.clone())),
        Some(other) => Err(SpacyError::Config(format!(
            "[nlp.tokenizer] expected string or null for '{key}', found {other:?}"
        ))),
    }
}

fn parse_optional_bool(section: &ResolvedSection, key: &str, default: bool) -> Result<bool> {
    match section.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Bool(flag)) => Ok(*flag),
        Some(other) => Err(SpacyError::Config(format!(
            "[nlp.tokenizer] expected boolean for '{key}', found {other:?}"
        ))),
    }
}

fn parse_optional_usize(section: &ResolvedSection, key: &str) -> Result<Option<usize>> {
    match section.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::Int(n)) if *n >= 0 => usize::try_from(*n).map(Some).map_err(|_| {
            SpacyError::Config(format!(
                "[nlp.tokenizer] '{key}' value {n} exceeds platform usize"
            ))
        }),
        Some(other) => Err(SpacyError::Config(format!(
            "[nlp.tokenizer] expected non-negative integer for '{key}', found {other:?}"
        ))),
    }
}

#[cfg(all(test, feature = "lang-en"))]
mod en_bridge_tests {
    use super::*;
    use spacy_language::language::AddPipeOptions;

    #[test]
    fn blank_en_and_eng_alias_use_native_tokenizer_and_match_spacy_rules_en() {
        let mut sat_nlp = blank("en").unwrap();
        let alias_nlp = blank("eng").unwrap();
        let mut upstream_nlp = spacy_rules::blank("en").unwrap();

        assert_eq!(sat_nlp.lang(), "en");
        assert_eq!(alias_nlp.lang(), "en");
        assert!(sat_nlp.default_tokenizer().is_some());
        assert!(sat_nlp.tokenizer_as::<SegmenterDocTokenizer>().is_none());

        sat_nlp
            .add_pipe("sentencizer", AddPipeOptions::default())
            .unwrap();
        upstream_nlp
            .add_pipe("sentencizer", AddPipeOptions::default())
            .unwrap();

        let text = "Dr. Smith couldn't wait! He left the U.S. at 9a.m. for London.";
        let sat_doc = sat_nlp.call(text).unwrap();
        let alias_doc = alias_nlp.call(text).unwrap();
        let up_doc = upstream_nlp.call(text).unwrap();

        assert_eq!(sat_doc.text(), text);
        assert_eq!(alias_doc.text(), text);
        assert_eq!(sat_doc.len(), up_doc.len());
        assert_eq!(alias_doc.len(), up_doc.len());
        assert_eq!(
            sat_doc.sents().unwrap().len(),
            up_doc.sents().unwrap().len()
        );

        let sat_tokens: Vec<&str> = sat_doc.iter().map(|t| t.text()).collect();
        let up_tokens: Vec<&str> = up_doc.iter().map(|t| t.text()).collect();
        assert_eq!(sat_tokens, up_tokens);

        // Matching alias in user config normalizes to "en", whereas conflicting code returns E958.
        let alias_cfg = Config::from_str("[nlp]\nlang = \"eng\"\n").unwrap();
        let cfg_nlp = blank_with_options(
            "en",
            BlankOptions {
                config: Some(alias_cfg),
                ..BlankOptions::default()
            },
        )
        .unwrap();
        assert_eq!(cfg_nlp.lang(), "en");

        let mismatch_cfg = Config::from_str("[nlp]\nlang = \"fr\"\n").unwrap();
        let err = blank_with_options(
            "en",
            BlankOptions {
                config: Some(mismatch_cfg),
                ..BlankOptions::default()
            },
        )
        .unwrap_err();
        assert_eq!(err.code(), Some("E958"));
    }

    struct DummyEnParadigmAnalyzer {
        code: &'static str,
    }

    impl MorphParadigmAnalyzer for DummyEnParadigmAnalyzer {
        fn lang_code(&self) -> &'static str {
            self.code
        }

        fn analyze_token(
            &self,
            surface: &str,
            _left_context: Option<&str>,
            _right_context: Option<&str>,
        ) -> Result<Vec<crate::engines::rule_pack::MorphParadigmCandidate>> {
            if surface == "leaves" {
                Ok(vec![
                    crate::engines::rule_pack::MorphParadigmCandidate::new(
                        "leave",
                        Some(spacy_core::Pos::Verb),
                        900,
                        "dummy:en_verb",
                    ),
                    crate::engines::rule_pack::MorphParadigmCandidate::new(
                        "leaf",
                        Some(spacy_core::Pos::Noun),
                        800,
                        "dummy:en_noun",
                    ),
                ])
            } else {
                Ok(Vec::new())
            }
        }
    }

    #[test]
    fn blank_with_options_runs_attached_paradigm_analyzer_and_rejects_lang_mismatch() {
        let nlp = blank_with_options(
            "en",
            BlankOptions::new()
                .with_register_extensions(true)
                .with_paradigm_analyzer(Arc::new(DummyEnParadigmAnalyzer { code: "en" })),
        )
        .unwrap();
        let doc = nlp.call("She leaves.").unwrap();
        let records = crate::bridge::extensions::get_token_morphemes(doc.get(1).unwrap()).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].lemma.as_deref(), Some("leave"));
        assert_eq!(records[1].lemma.as_deref(), Some("leaf"));

        let bad = blank_with_options(
            "en",
            BlankOptions::new()
                .with_paradigm_analyzer(Arc::new(DummyEnParadigmAnalyzer { code: "ru" })),
        );
        assert!(matches!(bad, Err(SpacyError::InvalidInput(_))));
    }
}

#[cfg(all(test, feature = "archetype-a"))]
mod low_resource_indic_bridge_tests {
    use super::*;
    use crate::bridge::extensions::get_token_morphemes;
    use crate::engines::rule_pack::{RulePackLanguageSpec, RulePackSpec};
    use crate::langs::a::{
        build_ol_chiki_infixes, build_ol_chiki_prefixes, build_ol_chiki_suffixes,
    };

    #[test]
    fn blank_options_wires_low_resource_indic_morph_analyzer_and_rejects_mismatched_lang() {
        // Non-low-resource target language returns SpacyError::Config without DD: marker leakage.
        let bad = match blank_with_options(
            "zz_other",
            BlankOptions::new()
                .with_low_resource_indic_morph_options(IndicLowResourceMorphOptions::new()),
        ) {
            Ok(_) => panic!("expected SpacyError::Config for unsupported target language"),
            Err(e) => e,
        };
        assert!(matches!(bad, SpacyError::Config(_)));
        assert!(!bad.to_string().contains("DD:"));

        // Explicit caller LanguageRegistry mounting an Ol Chiki RulePackLanguageSpec for "sat"
        // verifies full BlankOptions::low_resource_indic_morph_options projection onto Doc tokens.
        let mut sat_spec = RulePackSpec::new("sat");
        sat_spec.prefixes = build_ol_chiki_prefixes();
        sat_spec.suffixes = build_ol_chiki_suffixes("");
        sat_spec.infixes = build_ol_chiki_infixes();
        let compiled_spec = Arc::new(RulePackLanguageSpec::try_new(sat_spec).unwrap());
        let mut custom_reg = LanguageRegistry::new();
        custom_reg.register_or_replace(compiled_spec).unwrap();

        let mismatch_opt = match blank_with_options(
            "sat",
            BlankOptions {
                lang_registry: Some(&custom_reg),
                ..BlankOptions::new().with_low_resource_indic_morph_options(
                    IndicLowResourceMorphOptions::for_lang("gom"),
                )
            },
        ) {
            Ok(_) => panic!("expected SpacyError::Config on options.lang_code mismatch"),
            Err(e) => e,
        };
        assert!(matches!(mismatch_opt, SpacyError::Config(_)));

        let nlp = blank_with_options(
            "sat",
            BlankOptions {
                lang_registry: Some(&custom_reg),
                ..BlankOptions::new().with_low_resource_indic_morph_options(
                    IndicLowResourceMorphOptions::new()
                        .with_extra_stems(["ᱚᱲᱟᱜ\tᱚᱲᱟᱜ\tNOUN", "ᱦᱚᱲ\tᱦᱚᱲ\tNOUN"]),
                )
            },
        )
        .unwrap();

        let input = "ᱚᱲᱟᱜᱠᱚᱨᱮ ᱦᱚᱲᱠᱤᱱ᱾";
        let doc = nlp.call(input).unwrap();
        assert_eq!(doc.text(), input);
        assert_eq!(doc.len(), 3);
        assert_eq!(doc.get(0).unwrap().text(), "ᱚᱲᱟᱜᱠᱚᱨᱮ");
        assert_eq!(doc.get(0).unwrap().lemma_().unwrap().as_ref(), "ᱚᱲᱟᱜ");
        let m0 = doc.get(0).unwrap().morph().unwrap().to_string();
        assert!(m0.contains("Case=Loc") && m0.contains("Number=Plur"));
        let recs = get_token_morphemes(doc.get(0).unwrap()).unwrap();
        assert_eq!(recs[0].lemma.as_deref(), Some("ᱚᱲᱟᱜ"));
        assert_eq!(&doc.text()[recs[0].byte_span.clone()], "ᱚᱲᱟᱜᱠᱚᱨᱮ");

        assert_eq!(doc.get(1).unwrap().text(), "ᱦᱚᱲᱠᱤᱱ");
        assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "ᱦᱚᱲ");
        assert!(
            doc.get(1)
                .unwrap()
                .morph()
                .unwrap()
                .to_string()
                .contains("Number=Dual")
        );
        assert_eq!(doc.get(2).unwrap().text(), "᱾");
    }
}
