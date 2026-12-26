//! Archetype A whitespace, regular-expression affix, and exception rule-pack specification (`RulePackSpec`).
//!
//! Captures declarative prefix, suffix, infix, special-case exception, and stop-word
//! tables for the 25 Archetype A languages without coupling Layer 3 to `spacy_language::Language`.

use std::collections::{BTreeMap, BTreeSet};

// DD:DQ-9 — Isolate Archetype A declarative rule specifications in Layer 3.
// DD:O-1 — Prepare RulePackSpec contract for the 25 Archetype A language packs.

/// Declarative rule specification for an Archetype A language tokenizer pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RulePackSpec {
    /// Canonical ISO language code (for example `"en"`, `"de"`, `"fr"`).
    pub lang_code: &'static str,
    /// Prefix regular-expression fragments anchored at token start.
    pub prefixes: Vec<String>,
    /// Suffix regular-expression fragments anchored at token end.
    pub suffixes: Vec<String>,
    /// Infix regular-expression fragments matched inside candidate tokens.
    pub infixes: Vec<String>,
    /// Deterministic map from surface string to split orthographic sub-tokens.
    pub exceptions: BTreeMap<String, Vec<String>>,
    /// Deterministic lowercase stop-word set.
    pub stop_words: BTreeSet<String>,
    /// Optional full-token match regular expression overriding affix splitting.
    pub token_match: Option<String>,
    /// Optional URL match regular expression.
    pub url_match: Option<String>,
}

impl RulePackSpec {
    /// Creates an empty [`RulePackSpec`] for `lang_code`.
    #[must_use]
    pub fn new(lang_code: &'static str) -> Self {
        Self {
            lang_code,
            prefixes: Vec::new(),
            suffixes: Vec::new(),
            infixes: Vec::new(),
            exceptions: BTreeMap::new(),
            stop_words: BTreeSet::new(),
            token_match: None,
            url_match: None,
        }
    }
}
