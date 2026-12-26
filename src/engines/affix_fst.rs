//! Archetype B agglutinative affix-stripping state machine and Semitic clitic compatibility engine.
//!
//! Provides immutable `Send + Sync` structural contracts ([`AffixRuleMachine`] and
//! [`CliticCompatibilityEngine`]) paired with [`FstRuntime`] for
//! the 9 Archetype B language families (`id`/`ms`, `tl`, `fa`, `ur`, `he`, `ar`, `tr`, `fi`, `hu`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::lexicon::FstRuntime;

// DD:DQ-4 — Provide clean-room pure-Rust affix and clitic engines without copyleft code.
// DD:DQ-8 — Support CliticSplit default granularity for Archetype B languages.
// DD:O-3 — Establish AffixRuleMachine and CliticCompatibilityEngine contracts for Archetype B.

/// Direction of an affix stripping rule in [`AffixRuleMachine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AffixKind {
    /// Leading prefix or proclitic rule.
    Prefix,
    /// Trailing suffix or enclitic rule.
    Suffix,
}

/// Single deterministic affix-stripping rule with a minimum remaining stem character guard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AffixStripRule {
    /// Whether this rule matches a prefix or a suffix.
    pub kind: AffixKind,
    /// Surface affix string to strip.
    pub affix: Box<str>,
    /// Optional stem allomorph restoration prefix/suffix applied after stripping.
    pub replacement: Box<str>,
    /// Minimum Unicode scalar count required in the remaining candidate stem.
    pub min_stem_chars: usize,
    /// Static diagnostic identifier emitted when this rule fires.
    pub rule_tag: &'static str,
}

/// Immutable, thread-safe affix-stripping state machine backed by root stem validation.
#[derive(Debug, Clone)]
pub struct AffixRuleMachine {
    lang_code: &'static str,
    rules: Arc<[AffixStripRule]>,
    root_lexicon: Arc<BTreeSet<Box<str>>>,
}

impl AffixRuleMachine {
    /// Creates an [`AffixRuleMachine`] for `lang_code` from immutable rules and root stems.
    #[must_use]
    pub fn new(
        lang_code: &'static str,
        rules: Vec<AffixStripRule>,
        root_lexicon: BTreeSet<Box<str>>,
    ) -> Self {
        Self {
            lang_code,
            rules: Arc::from(rules),
            root_lexicon: Arc::new(root_lexicon),
        }
    }

    /// Returns the canonical ISO language code of this rule machine.
    #[must_use]
    pub const fn lang_code(&self) -> &'static str {
        self.lang_code
    }

    /// Returns the immutable slice of configured [`AffixStripRule`] entries.
    #[must_use]
    pub fn rules(&self) -> &[AffixStripRule] {
        &self.rules
    }

    /// Returns `true` if `candidate` appears in the validated root lexicon.
    #[must_use]
    pub fn contains_root(&self, candidate: &str) -> bool {
        self.root_lexicon.contains(candidate)
    }
}

/// Thread-safe proclitic-stem-enclitic compatibility engine with optional [`FstRuntime`] backing.
#[derive(Debug, Clone)]
pub struct CliticCompatibilityEngine {
    lang_code: &'static str,
    proclitic_to_stem_classes: Arc<BTreeMap<Box<str>, BTreeSet<Box<str>>>>,
    stem_to_enclitic_classes: Arc<BTreeMap<Box<str>, BTreeSet<Box<str>>>>,
    fst: FstRuntime,
}

impl CliticCompatibilityEngine {
    /// Creates a [`CliticCompatibilityEngine`] for `lang_code`.
    #[must_use]
    pub fn new(
        lang_code: &'static str,
        proclitic_to_stem_classes: BTreeMap<Box<str>, BTreeSet<Box<str>>>,
        stem_to_enclitic_classes: BTreeMap<Box<str>, BTreeSet<Box<str>>>,
        fst: FstRuntime,
    ) -> Self {
        Self {
            lang_code,
            proclitic_to_stem_classes: Arc::new(proclitic_to_stem_classes),
            stem_to_enclitic_classes: Arc::new(stem_to_enclitic_classes),
            fst,
        }
    }

    /// Returns the canonical ISO language code of this compatibility engine.
    #[must_use]
    pub const fn lang_code(&self) -> &'static str {
        self.lang_code
    }

    /// Checks whether `proclitic_class` may attach to `stem_class`.
    #[must_use]
    pub fn is_proclitic_compatible(&self, proclitic_class: &str, stem_class: &str) -> bool {
        self.proclitic_to_stem_classes
            .get(proclitic_class)
            .is_some_and(|allowed| allowed.contains(stem_class))
    }

    /// Checks whether `stem_class` may take `enclitic_class`.
    #[must_use]
    pub fn is_enclitic_compatible(&self, stem_class: &str, enclitic_class: &str) -> bool {
        self.stem_to_enclitic_classes
            .get(stem_class)
            .is_some_and(|allowed| allowed.contains(enclitic_class))
    }

    /// Borrows the underlying pure-Rust [`FstRuntime`].
    #[must_use]
    pub const fn fst(&self) -> &FstRuntime {
        &self.fst
    }
}
