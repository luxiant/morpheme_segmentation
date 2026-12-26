//! Dual `LanguageRegistry` and `RegistryHub` integration plus [`blank`] pipeline facades.
//!
//! Registers enabled language specifications into an explicit `spacy_language::LanguageRegistry`
//! and registers `"spacy_segmenters.SegmenterTokenizer.v1"` under `"tokenizers"` in an explicit
//! `spacy_infra::registry::RegistryHub` without global mutable singletons.

use std::sync::Arc;

use spacy_core::vocab::Vocab;
use spacy_infra::config::{Config, ConfigSection, ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::{FactoryOutput, RegistryHub};
use spacy_language::defaults::{LanguageDefaults, LanguageSpec};
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::{DocTokenizerFactory, Language, LanguageMeta};
use spacy_language::pipeline::FactoryRegistry;
use spacy_language::tokenizer::DocTokenizer;
use spacy_rules::{builtin_factory_registry, resolve_lang_alias};

use crate::bridge::extensions::register_morpheme_extensions;
use crate::bridge::tokenizer::SegmenterDocTokenizer;
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::{LANGUAGE_CATALOG, create_raw_segmenter};
use crate::limits::SegmenterLimits;

// DD:DQ-13 — Propagate E048 for disabled/unknown language codes and Unimplemented { deferred_id } for deferred packs.
// DD:DQ-14 — Provide register_segmenter_languages, register_segmenter_registries, blank, and blank_with_options.

/// Canonical `@tokenizers` factory identifier registered in [`RegistryHub`].
pub const SEGMENTER_TOKENIZER_FACTORY: &str = "spacy_segmenters.SegmenterTokenizer.v1";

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

        defaults
    }
}

/// Registers [`SegmenterLanguageSpec`] entries for all Cargo feature-enabled languages into `registry`.
///
/// Replaces any pre-existing specification sharing the same canonical ISO code via
/// [`LanguageRegistry::register_or_replace`].
///
/// # Errors
///
/// Propagates [`SpacyError::Registry`] if `registry` rejects a language code.
pub fn register_segmenter_languages(registry: &mut LanguageRegistry) -> Result<()> {
    for entry in LANGUAGE_CATALOG {
        if entry.is_feature_enabled {
            registry.register_or_replace(Arc::new(SegmenterLanguageSpec::new(entry.lang_code)))?;
        }
    }
    Ok(())
}

/// Registers [`SEGMENTER_TOKENIZER_FACTORY`] (`"spacy_segmenters.SegmenterTokenizer.v1"`)
/// under the `"tokenizers"` namespace in `hub`.
///
/// # Errors
///
/// Returns [`SpacyError::Registry`] if `"spacy_segmenters.SegmenterTokenizer.v1"` is already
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
        let lang_code = match &explicit_lang {
            Some(code) if !code.is_empty() => code.as_str(),
            _ => defaults.lang.as_str(),
        };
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
#[derive(Debug, Default)]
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
    /// Optional caller-managed [`LanguageRegistry`].
    pub lang_registry: Option<&'a LanguageRegistry>,
    /// Optional caller-managed [`FactoryRegistry`] (defaults to `spacy-rules` built-in factories).
    pub factory_registry: Option<&'a FactoryRegistry>,
    /// Optional caller-managed [`RegistryHub`].
    pub registry_hub: Option<&'a RegistryHub>,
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
}

/// Creates a blank `spacy-resf` [`Language`] pipeline configured for `lang` with default [`BlankOptions`].
///
/// # Errors
///
/// - Returns [`SpacyError::Domain`] (`E048`) if `lang` is unknown or its Cargo `lang-*` feature is disabled.
/// - Returns [`SpacyError::Unimplemented`] if `lang`'s Cargo feature is enabled while its language
///   pack remains deferred.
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
/// - Returns [`SpacyError::Unimplemented`] when the target language pack is deferred.
pub fn blank_with_options(lang: &str, options: BlankOptions<'_>) -> Result<Language> {
    let owned_lang_reg = match options.lang_registry {
        Some(_) => None,
        None => {
            let mut reg = LanguageRegistry::new();
            register_segmenter_languages(&mut reg)?;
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
        resolve_lang_alias(lang)
    };

    let mut nlp = spacy_language::blank_with_options(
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

    if let Some(tok) = nlp.tokenizer_as::<SegmenterDocTokenizer>() {
        let desired_gran = options.granularity.unwrap_or_else(|| tok.granularity());
        let desired_limits = options.limits;
        let updated = SegmenterDocTokenizer::with_options(
            Arc::clone(nlp.vocab()),
            Arc::clone(tok.segmenter_arc()),
            desired_gran,
            desired_limits,
            tok.is_serializable(),
        );
        nlp.set_doc_tokenizer(Box::new(updated));
    }

    if options.register_extensions {
        register_morpheme_extensions(nlp.vocab(), false)?;
    }

    Ok(nlp)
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
