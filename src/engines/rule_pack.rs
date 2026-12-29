//! Archetype A whitespace, regular-expression affix, and exception rule-pack compiler
//! ([`RulePackSpec`] and [`RulePackLanguageSpec`]) plus paradigm analyzer hooks
//! ([`MorphParadigmAnalyzer`] and [`MorphParadigmCandidate`]).
//!
//! Compiles static, offline-extracted prefix, suffix, infix, special-case exception,
//! normalization, stop-word, `LIKE_NUM`, and `IS_CURRENCY` tables into validated
//! [`LanguageDefaults`] instances without coupling Layer 3 to `spacy_language::Language`.

use std::collections::{BTreeMap, BTreeSet};

use spacy_core::Pos;
use spacy_core::WritingSystem;
use spacy_core::attrs::AttrId;
use spacy_core::lex_attrs;
use spacy_infra::config::ConfigValue;
use spacy_infra::error::{Result, SpacyError};
use spacy_language::defaults::{
    LanguageDefaults, LanguageSpec, base_exceptions, combining_diacritics_tokenizer_infixes,
    combining_diacritics_tokenizer_suffixes, lookup_base_norm, tokenizer_infixes,
    tokenizer_prefixes, tokenizer_suffixes, url_pattern,
};
use spacy_language::tokenizer::SpecialCaseToken;

// DD:DQ-9 — Keep Layer 3 rule-pack specifications and compilers independent of spacy_language::Language.
// DD:DQ-20 — Represent offline-extracted Archetype A language rules as deterministic compile-time static Rust tables.
// DD:DQ-23 — Compile RulePackSpec into pre-validated LanguageDefaults and expose RulePackLanguageSpec.
// DD:DQ-27 — Support BasePunctuationPreset, conditional BASE_EXCEPTIONS filtering, and lexical attribute bindings on RulePackSpec.
// DD:DQ-28 — Define immutable Send + Sync MorphParadigmAnalyzer trait and MorphParadigmCandidate in Layer 3.
// DD:DQ-105 — Allow RulePackSpec to bind optional WritingSystem metadata (such as RTL direction and has_case = false) onto LanguageDefaults.
// DD:O-1 — Provide shared Archetype A rule compiler infrastructure across the 25 target languages.

/// Function pointer signature for language-specific `LIKE_NUM` lexical attribute predicates.
pub type LikeNumFn = fn(&str) -> bool;

/// Function pointer signature for language-specific `IS_CURRENCY` lexical attribute predicates.
pub type IsCurrencyFn = fn(&str) -> bool;

/// Function pointer signature filtering language-neutral `BASE_EXCEPTIONS` keys (`true` excludes the key).
pub type BaseExceptionFilterFn = fn(&str) -> bool;

/// Base punctuation affix preset used when assembling [`RulePackSpec`] defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum BasePunctuationPreset {
    /// Standard language-neutral `BaseDefaults` suffixes and infixes.
    #[default]
    Standard,
    /// Extended combining-diacritic suffixes and infixes (`U+0300..=U+036F`, used by `ru`, `uk`, `bg`).
    CombiningDiacritics,
}

/// Morphological paradigm candidate emitted by a [`MorphParadigmAnalyzer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MorphParadigmCandidate {
    /// Canonical dictionary base form (`LEMMA`) of the analyzed word.
    pub lemma: Box<str>,
    /// Optional Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Deterministically ordered Universal Dependencies morphological feature key-value pairs.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Deterministic fixed-point integer score in milli-units (`1000 == 1.0`).
    pub score_milli: i64,
    /// Diagnostic identifier naming the paradigm rule or lexicon source.
    pub rule_tag: &'static str,
}

impl MorphParadigmCandidate {
    /// Creates a [`MorphParadigmCandidate`] with empty morphological features.
    #[must_use]
    pub fn new(
        lemma: impl Into<Box<str>>,
        upos: Option<Pos>,
        score_milli: i64,
        rule_tag: &'static str,
    ) -> Self {
        Self {
            lemma: lemma.into(),
            upos,
            feats: BTreeMap::new(),
            score_milli,
            rule_tag,
        }
    }

    /// Inserts a morphological feature key-value pair (`key=value`) onto this candidate.
    #[must_use]
    pub fn with_feat(mut self, key: impl Into<Box<str>>, value: impl Into<Box<str>>) -> Self {
        self.feats.insert(key.into(), value.into());
        self
    }
}

/// Immutable, thread-safe morphological paradigm extension hook for highly inflected
/// Archetype A languages (such as Russian `ru` and Ukrainian `uk`).
///
/// # Thread Safety & Determinism
///
/// Implementations must satisfy `Send + Sync` without hidden mutable state that could alter
/// candidate outputs across threads, and must score readings using fixed-point `i64` milli-units.
pub trait MorphParadigmAnalyzer: Send + Sync {
    /// Returns the canonical ISO language code handled by this analyzer (for example `"ru"` or `"uk"`).
    fn lang_code(&self) -> &'static str;

    /// Analyzes `surface` given optional adjacent non-whitespace token surfaces
    /// (`left_context`, `right_context`) and returns candidate paradigm readings.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError`] if bounded resource constraints or invariant checks fail.
    fn analyze_token(
        &self,
        surface: &str,
        left_context: Option<&str>,
        right_context: Option<&str>,
    ) -> Result<Vec<MorphParadigmCandidate>>;
}

/// Compile-time sub-token descriptor inside a [`StaticExceptionRule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticExceptionToken {
    /// Exact orthographic surface slice (`ORTH`) of the sub-token.
    pub orth: &'static str,
    /// Optional canonical normalized form (`NORM`) override for the sub-token.
    pub norm: Option<&'static str>,
}

impl StaticExceptionToken {
    /// Creates a sub-token descriptor specifying only `ORTH`.
    #[must_use]
    pub const fn orth(orth: &'static str) -> Self {
        Self { orth, norm: None }
    }

    /// Creates a sub-token descriptor specifying `ORTH` and an explicit `NORM` override.
    #[must_use]
    pub const fn with_norm(orth: &'static str, norm: &'static str) -> Self {
        Self {
            orth,
            norm: Some(norm),
        }
    }

    /// Converts this static sub-token descriptor into an owned [`SpecialCaseToken`].
    #[must_use]
    pub fn to_special_case_token(self) -> SpecialCaseToken {
        match self.norm {
            Some(norm) => SpecialCaseToken::with_norm(self.orth, norm),
            None => SpecialCaseToken::orth(self.orth),
        }
    }
}

/// Compile-time tokenizer special-case rule mapping a surface string to split sub-tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticExceptionRule {
    /// Full orthographic surface string matched by the tokenizer exception table.
    pub surface: &'static str,
    /// Ordered sub-tokens whose `orth` slices concatenate back to [`Self::surface`].
    pub tokens: &'static [StaticExceptionToken],
}

impl StaticExceptionRule {
    /// Creates a static tokenizer exception rule for `surface` and `tokens`.
    #[must_use]
    pub const fn new(surface: &'static str, tokens: &'static [StaticExceptionToken]) -> Self {
        Self { surface, tokens }
    }
}

/// Compile-time lexeme normalization entry (`surface -> norm`) layered over `BASE_NORMS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticNormEntry {
    /// Exact token surface string matched during `NORM` resolution.
    pub surface: &'static str,
    /// Replacement normalized string (`NORM`) assigned to [`Self::surface`].
    pub norm: &'static str,
}

impl StaticNormEntry {
    /// Creates a static lexeme normalization entry mapping `surface` to `norm`.
    #[must_use]
    pub const fn new(surface: &'static str, norm: &'static str) -> Self {
        Self { surface, norm }
    }
}

/// Declarative rule specification for an Archetype A language tokenizer pack.
///
/// [`RulePackSpec::new`] pre-populates language-neutral `BaseDefaults` punctuation,
/// `BASE_EXCEPTIONS` inclusion, and `URL_PATTERN` so individual language modules only
/// replace the tables they customize.
#[derive(Debug, Clone)]
pub struct RulePackSpec {
    /// Canonical ISO language code (for example `"es"`, `"fr"`, `"ru"`).
    pub lang_code: &'static str,
    /// Base punctuation affix preset (`Standard` or `CombiningDiacritics`).
    pub punctuation_preset: BasePunctuationPreset,
    /// Prefix regular-expression fragments anchored at token start.
    pub prefixes: Vec<String>,
    /// Suffix regular-expression fragments anchored at token end.
    pub suffixes: Vec<String>,
    /// Infix regular-expression fragments matched inside candidate tokens.
    pub infixes: Vec<String>,
    /// Whether to seed `tokenizer_exceptions` with the 176 language-neutral `BASE_EXCEPTIONS`.
    pub include_base_exceptions: bool,
    /// Optional predicate excluding matching keys from `BASE_EXCEPTIONS` before layering language rules.
    pub exclude_base_exception: Option<BaseExceptionFilterFn>,
    /// Compile-time static tokenizer special-case rules layered over `BASE_EXCEPTIONS`.
    pub static_exceptions: &'static [StaticExceptionRule],
    /// Additional owned tokenizer special-case rules layered over [`Self::static_exceptions`].
    pub exceptions: BTreeMap<String, Vec<SpecialCaseToken>>,
    /// Compile-time static stop-word slice.
    pub static_stop_words: &'static [&'static str],
    /// Additional owned stop-word entries merged with [`Self::static_stop_words`].
    pub stop_words: BTreeSet<String>,
    /// Optional compile-time lexeme normalization table layered over `BASE_NORMS`.
    pub norm_exceptions: &'static [StaticNormEntry],
    /// Optional full-token match regular expression overriding affix splitting.
    pub token_match: Option<String>,
    /// Optional URL match regular expression (defaults to `Some(url_pattern())`).
    pub url_match: Option<String>,
    /// Optional language-specific `LIKE_NUM` predicate bound to [`AttrId::LikeNum`].
    pub like_num: Option<LikeNumFn>,
    /// Optional language-specific `IS_CURRENCY` predicate bound to [`AttrId::IsCurrency`].
    pub is_currency: Option<IsCurrencyFn>,
    /// Optional [`WritingSystem`] override (`direction`, `has_case`, `has_letters`).
    ///
    /// When `None`, preserves [`LanguageDefaults::base`] (`direction = "ltr"`, `has_case = true`,
    /// `has_letters = true`).
    pub writing_system: Option<WritingSystem>,
}

impl RulePackSpec {
    /// Creates a [`RulePackSpec`] initialized with language-neutral `BaseDefaults` punctuation
    /// ([`BasePunctuationPreset::Standard`]), `BASE_EXCEPTIONS` inclusion, and `url_pattern()`.
    #[must_use]
    pub fn new(lang_code: &'static str) -> Self {
        Self::with_preset(lang_code, BasePunctuationPreset::Standard)
    }

    /// Creates a [`RulePackSpec`] initialized with the specified [`BasePunctuationPreset`],
    /// `BASE_EXCEPTIONS` inclusion, and `url_pattern()`.
    #[must_use]
    pub fn with_preset(lang_code: &'static str, preset: BasePunctuationPreset) -> Self {
        let (suffixes, infixes) = match preset {
            BasePunctuationPreset::Standard => (tokenizer_suffixes(), tokenizer_infixes()),
            BasePunctuationPreset::CombiningDiacritics => (
                combining_diacritics_tokenizer_suffixes(),
                combining_diacritics_tokenizer_infixes(),
            ),
        };
        Self {
            lang_code,
            punctuation_preset: preset,
            prefixes: tokenizer_prefixes(),
            suffixes,
            infixes,
            include_base_exceptions: true,
            exclude_base_exception: None,
            static_exceptions: &[],
            exceptions: BTreeMap::new(),
            static_stop_words: &[],
            stop_words: BTreeSet::new(),
            norm_exceptions: &[],
            token_match: None,
            url_match: Some(url_pattern()),
            like_num: None,
            is_currency: None,
            writing_system: None,
        }
    }

    /// Creates a blank [`RulePackSpec`] with empty affix lists, no base exceptions, and no URL pattern.
    #[must_use]
    pub fn empty(lang_code: &'static str) -> Self {
        Self {
            lang_code,
            punctuation_preset: BasePunctuationPreset::Standard,
            prefixes: Vec::new(),
            suffixes: Vec::new(),
            infixes: Vec::new(),
            include_base_exceptions: false,
            exclude_base_exception: None,
            static_exceptions: &[],
            exceptions: BTreeMap::new(),
            static_stop_words: &[],
            stop_words: BTreeSet::new(),
            norm_exceptions: &[],
            token_match: None,
            url_match: None,
            like_num: None,
            is_currency: None,
            writing_system: None,
        }
    }

    /// Compiles and validates this specification into a [`LanguageDefaults`] container.
    ///
    /// Assembles language-neutral [`LanguageDefaults::base`] settings with language-specific
    /// affixes (upgrading untouched standard suffixes/infixes when [`Self::punctuation_preset`]
    /// is [`BasePunctuationPreset::CombiningDiacritics`]), filtered `BASE_EXCEPTIONS`, custom
    /// exceptions, stop words, `NORM` overrides, `LIKE_NUM` / `IS_CURRENCY` predicates, and
    /// `[nlp] lang` configuration, then eagerly builds a [`Vocab`](spacy_core::vocab::Vocab) and
    /// [`Tokenizer`](spacy_language::tokenizer::Tokenizer) to validate every regular expression
    /// and special-case invariant up front.
    ///
    /// # Errors
    ///
    /// - Returns [`SpacyError::InvalidInput`] if [`Self::lang_code`] is empty or contains
    ///   whitespace, if a `norm_exceptions` key is empty, or if any regular expression in
    ///   `prefixes`, `suffixes`, `infixes`, `token_match`, or `url_match` fails to compile.
    /// - Returns [`SpacyError::Domain`] (`E997`, `E031`, or `E1005`) if any tokenizer
    ///   special-case rule violates surface concatenation or attribute constraints.
    pub fn into_defaults(&self) -> Result<LanguageDefaults> {
        if self.lang_code.is_empty() || self.lang_code.chars().any(char::is_whitespace) {
            return Err(SpacyError::InvalidInput(format!(
                "invalid RulePackSpec lang_code '{}': must be non-empty without whitespace",
                self.lang_code
            )));
        }

        let mut defaults = LanguageDefaults::base();
        defaults.lang = String::from(self.lang_code);
        if let Some(ref ws) = self.writing_system {
            defaults.writing_system = ws.clone();
        }

        let mut cfg_overrides = BTreeMap::new();
        cfg_overrides.insert(
            String::from("nlp.lang"),
            ConfigValue::String(String::from(self.lang_code)),
        );
        defaults.config.apply_overrides(&cfg_overrides)?;

        defaults.prefixes.clone_from(&self.prefixes);
        match self.punctuation_preset {
            BasePunctuationPreset::Standard => {
                defaults.suffixes.clone_from(&self.suffixes);
                defaults.infixes.clone_from(&self.infixes);
            }
            BasePunctuationPreset::CombiningDiacritics => {
                if self.suffixes == tokenizer_suffixes() {
                    defaults.suffixes = combining_diacritics_tokenizer_suffixes();
                } else {
                    defaults.suffixes.clone_from(&self.suffixes);
                }
                if self.infixes == tokenizer_infixes() {
                    defaults.infixes = combining_diacritics_tokenizer_infixes();
                } else {
                    defaults.infixes.clone_from(&self.infixes);
                }
            }
        }
        defaults.token_match.clone_from(&self.token_match);
        defaults.url_match.clone_from(&self.url_match);

        let mut combined_exceptions = if self.include_base_exceptions {
            let mut base = base_exceptions();
            if let Some(should_exclude) = self.exclude_base_exception {
                base.retain(|key, _| !should_exclude(key.as_str()));
            }
            base
        } else {
            BTreeMap::new()
        };
        for rule in self.static_exceptions {
            let subtokens = rule
                .tokens
                .iter()
                .copied()
                .map(StaticExceptionToken::to_special_case_token)
                .collect();
            combined_exceptions.insert(String::from(rule.surface), subtokens);
        }
        for (surface, subtokens) in &self.exceptions {
            combined_exceptions.insert(surface.clone(), subtokens.clone());
        }
        defaults.tokenizer_exceptions = combined_exceptions;

        let mut stop_words = BTreeSet::new();
        for &word in self.static_stop_words {
            stop_words.insert(String::from(word));
        }
        for word in &self.stop_words {
            stop_words.insert(word.clone());
        }
        defaults.stop_words = stop_words;

        if let Some(like_num_fn) = self.like_num {
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::LikeNum, like_num_fn)?;
        }

        if let Some(is_currency_fn) = self.is_currency {
            defaults
                .lex_attr_getters
                .set_bool_getter(AttrId::IsCurrency, is_currency_fn)?;
        }

        if !self.norm_exceptions.is_empty() {
            let mut norm_table = BTreeMap::new();
            for entry in self.norm_exceptions {
                if entry.surface.is_empty() {
                    return Err(SpacyError::InvalidInput(format!(
                        "RulePackSpec for '{}' contains an empty norm_exceptions surface key",
                        self.lang_code
                    )));
                }
                norm_table.insert(String::from(entry.surface), String::from(entry.norm));
            }
            defaults
                .lex_attr_getters
                .set_str_getter(AttrId::Norm, move |text| {
                    if let Some(mapped) = norm_table.get(text) {
                        return mapped.clone();
                    }
                    if let Some(base) = lookup_base_norm(text) {
                        return String::from(base);
                    }
                    lex_attrs::norm(text)
                })?;
        }

        // Pre-validate every regex pattern and special-case rule (E997, E031, E1005).
        let vocab = defaults.create_vocab()?;
        let _ = defaults.create_tokenizer(vocab)?;

        Ok(defaults)
    }
}

/// Pre-validated [`LanguageSpec`] wrapper around compiled [`LanguageDefaults`] for Archetype A.
///
/// # Thread Safety & Determinism
///
/// Immutable after construction and `Send + Sync`, allowing safe registration inside a shared
/// [`LanguageRegistry`](spacy_language::lang::LanguageRegistry) without runtime panics during
/// [`LanguageSpec::defaults`].
#[derive(Debug, Clone)]
pub struct RulePackLanguageSpec {
    lang_code: &'static str,
    defaults: LanguageDefaults,
}

impl RulePackLanguageSpec {
    /// Compiles and validates `spec` into a [`RulePackLanguageSpec`].
    ///
    /// # Errors
    ///
    /// Propagates any validation error returned by [`RulePackSpec::into_defaults`].
    pub fn try_new(spec: RulePackSpec) -> Result<Self> {
        Self::from_spec(&spec)
    }

    /// Compiles and validates a borrowed [`RulePackSpec`] into a [`RulePackLanguageSpec`].
    ///
    /// # Errors
    ///
    /// Propagates any validation error returned by [`RulePackSpec::into_defaults`].
    pub fn from_spec(spec: &RulePackSpec) -> Result<Self> {
        let defaults = spec.into_defaults()?;
        Ok(Self {
            lang_code: spec.lang_code,
            defaults,
        })
    }
}

impl LanguageSpec for RulePackLanguageSpec {
    fn lang_code(&self) -> &str {
        self.lang_code
    }

    fn defaults(&self) -> LanguageDefaults {
        self.defaults.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    const SAMPLE_EXCEPTIONS: &[StaticExceptionRule] = &[
        StaticExceptionRule::new(
            "pal",
            &[
                StaticExceptionToken::orth("pa"),
                StaticExceptionToken::with_norm("l", "el"),
            ],
        ),
        // Overrides BASE_EXCEPTIONS["i."] -> two tokens.
        StaticExceptionRule::new(
            "i.",
            &[
                StaticExceptionToken::with_norm("i", "i"),
                StaticExceptionToken::orth("."),
            ],
        ),
    ];

    const SAMPLE_STOP_WORDS: &[&str] = &["de", "el", "la"];
    const SAMPLE_NORMS: &[StaticNormEntry] = &[StaticNormEntry::new("Ud.", "usted")];

    fn sample_like_num(text: &str) -> bool {
        lex_attrs::like_num(text) || text.eq_ignore_ascii_case("uno")
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn rule_pack_spec_compiles_defaults_overrides_base_exceptions_and_binds_lex_attrs() {
        assert_send_sync::<RulePackLanguageSpec>();

        let mut spec = RulePackSpec::new("es");
        spec.static_exceptions = SAMPLE_EXCEPTIONS;
        spec.static_stop_words = SAMPLE_STOP_WORDS;
        spec.norm_exceptions = SAMPLE_NORMS;
        spec.like_num = Some(sample_like_num);

        let lang_spec = RulePackLanguageSpec::try_new(spec).unwrap();
        assert_eq!(lang_spec.lang_code(), "es");

        let defaults = lang_spec.defaults();
        assert_eq!(defaults.lang, "es");
        assert_eq!(
            defaults.config.get_value("nlp.lang").unwrap(),
            &ConfigValue::String(String::from("es"))
        );

        let vocab = defaults.create_vocab().unwrap();
        assert!(vocab.is_stop_word("La").unwrap());
        assert!(!vocab.is_stop_word("hola").unwrap());
        assert!(vocab.get_str("uno").unwrap().like_num());
        assert!(vocab.get_str("42").unwrap().like_num());
        assert!(!vocab.get_str("mesa").unwrap().like_num());
        assert_eq!(
            vocab.get_str("Ud.").unwrap().norm_().unwrap().as_ref(),
            "usted"
        );
        // BASE_NORMS remains active underneath custom norm_exceptions.
        assert_eq!(vocab.get_str("€").unwrap().norm_().unwrap().as_ref(), "$");

        let tokenizer = defaults.create_tokenizer(Arc::clone(&vocab)).unwrap();
        let doc = tokenizer.tokenize("Voy pal centro i.").unwrap();
        assert_eq!(doc.text(), "Voy pal centro i.");
        let texts: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(texts, vec!["Voy", "pa", "l", "centro", "i", "."]);
        assert_eq!(doc.get(2).unwrap().norm_().unwrap().as_ref(), "el");
    }

    #[test]
    fn rule_pack_spec_propagates_regex_and_special_case_validation_errors() {
        let bad_lang = RulePackSpec::empty("bad code");
        assert!(matches!(
            bad_lang.into_defaults(),
            Err(SpacyError::InvalidInput(_))
        ));

        let mut bad_prefix = RulePackSpec::empty("de");
        bad_prefix.prefixes = vec![String::from("[unclosed")];
        assert!(matches!(
            RulePackLanguageSpec::try_new(bad_prefix),
            Err(SpacyError::InvalidInput(_))
        ));

        let mut bad_token_match = RulePackSpec::empty("fr");
        bad_token_match.token_match = Some(String::from("(unclosed"));
        assert!(matches!(
            bad_token_match.into_defaults(),
            Err(SpacyError::InvalidInput(_))
        ));

        // ORTH concatenation mismatch -> E997.
        let mut mismatch_exc = RulePackSpec::empty("de");
        mismatch_exc.exceptions.insert(
            String::from("auf'm"),
            vec![SpecialCaseToken::orth("auf"), SpecialCaseToken::orth("dem")],
        );
        assert_eq!(
            mismatch_exc.into_defaults().unwrap_err().code(),
            Some("E997")
        );

        // Empty sub-token ORTH -> E031.
        let mut empty_sub = RulePackSpec::empty("de");
        empty_sub.exceptions.insert(
            String::from("ab"),
            vec![SpecialCaseToken::orth(""), SpecialCaseToken::orth("ab")],
        );
        assert_eq!(empty_sub.into_defaults().unwrap_err().code(), Some("E031"));

        // Non-NORM attribute in SpecialCaseToken -> E1005.
        let mut disallowed_attr = RulePackSpec::empty("de");
        let mut attrs = BTreeMap::new();
        attrs.insert(AttrId::Tag, String::from("NN"));
        disallowed_attr.exceptions.insert(
            String::from("z.B."),
            vec![SpecialCaseToken::new("z.B.", attrs)],
        );
        assert_eq!(
            disallowed_attr.into_defaults().unwrap_err().code(),
            Some("E1005")
        );
    }

    fn exclude_dot_and_8_paren(key: &str) -> bool {
        key.ends_with('.') || key == "8)"
    }

    fn sample_is_currency(text: &str) -> bool {
        matches!(text, "evro" | "dolar") || lex_attrs::is_currency(text)
    }

    #[test]
    fn preset_combining_diacritics_base_exception_filter_and_is_currency_work() {
        // CombiningDiacritics splits trailing period and infixes after stress-accented Cyrillic letters.
        let mut std_spec = RulePackSpec::new("ru");
        assert_eq!(std_spec.punctuation_preset, BasePunctuationPreset::Standard);
        let std_defaults = std_spec.into_defaults().unwrap();
        assert_eq!(std_defaults.suffixes.len(), 83);
        assert_eq!(std_defaults.infixes.len(), 8);

        std_spec.punctuation_preset = BasePunctuationPreset::CombiningDiacritics;
        let comb_defaults = std_spec.into_defaults().unwrap();
        assert_eq!(comb_defaults.suffixes.len(), 84);
        assert_eq!(comb_defaults.infixes.len(), 12);

        let via_ctor = RulePackSpec::with_preset("uk", BasePunctuationPreset::CombiningDiacritics)
            .into_defaults()
            .unwrap();
        assert_eq!(via_ctor.suffixes, comb_defaults.suffixes);
        assert_eq!(via_ctor.infixes, comb_defaults.infixes);

        let vocab = comb_defaults.create_vocab().unwrap();
        let tok = comb_defaults.create_tokenizer(vocab).unwrap();
        let doc = tok
            .tokenize("Хлібі\u{0301}в не було\u{0301}. жару\u{0301}-самого\u{0301}")
            .unwrap();
        let tokens: Vec<&str> = doc.iter().map(|t| t.text()).collect();
        assert_eq!(
            tokens,
            vec![
                "Хлібі\u{0301}в",
                "не",
                "було\u{0301}",
                ".",
                "жару\u{0301}",
                "-",
                "самого\u{0301}",
            ]
        );

        // Conditional BASE_EXCEPTIONS exclusion + custom static layer + IS_CURRENCY binding.
        const CUSTOM_LT_EXC: &[StaticExceptionRule] = &[StaticExceptionRule::new(
            "n-tosios",
            &[StaticExceptionToken::orth("n-tosios")],
        )];
        let mut lt_spec = RulePackSpec::new("lt");
        lt_spec.exclude_base_exception = Some(exclude_dot_and_8_paren);
        lt_spec.static_exceptions = CUSTOM_LT_EXC;
        lt_spec.is_currency = Some(sample_is_currency);

        let lt_defaults = lt_spec.into_defaults().unwrap();
        // 176 BASE_EXCEPTIONS - 36 period-ending - 1 ("8)") + 1 ("n-tosios") = 140.
        assert_eq!(lt_defaults.tokenizer_exceptions.len(), 140);
        assert!(!lt_defaults.tokenizer_exceptions.contains_key("8)"));
        assert!(!lt_defaults.tokenizer_exceptions.contains_key("km."));
        assert!(lt_defaults.tokenizer_exceptions.contains_key("n-tosios"));

        let lt_vocab = lt_defaults.create_vocab().unwrap();
        assert!(lt_vocab.get_str("evro").unwrap().is_currency());
        assert!(lt_vocab.get_str("€").unwrap().is_currency());
        assert!(!lt_vocab.get_str("knyga").unwrap().is_currency());

        let cand = MorphParadigmCandidate::new("стать", Some(Pos::Verb), 900, "dummy:verb")
            .with_feat("Tense", "Past")
            .with_feat("Number", "Plur");
        assert_eq!(&*cand.lemma, "стать");
        assert_eq!(cand.upos, Some(Pos::Verb));
        assert_eq!(cand.feats.get("Tense").map(AsRef::as_ref), Some("Past"));

        // Optional RTL WritingSystem binding preserves default LTR when None and overrides when Some.
        assert_eq!(lt_vocab.writing_system().direction, "ltr");
        assert!(lt_vocab.writing_system().has_case);
        let mut rtl_spec = RulePackSpec::new("sd");
        rtl_spec.writing_system = Some(WritingSystem {
            direction: String::from("rtl"),
            has_case: false,
            has_letters: true,
        });
        let rtl_defaults = rtl_spec.into_defaults().unwrap();
        let rtl_vocab = rtl_defaults.create_vocab().unwrap();
        assert_eq!(rtl_vocab.writing_system().direction, "rtl");
        assert!(!rtl_vocab.writing_system().has_case);
        assert!(rtl_vocab.writing_system().has_letters);
    }
}
