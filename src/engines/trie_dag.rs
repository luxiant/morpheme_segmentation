//! Archetype C dictionary-DAG dynamic-programming engine and clean-room SCRDR tree contracts.
//!
//! Provides immutable `Send + Sync` structures ([`TrieDagEngine`] and [`ScrdrTree`]) backed by
//! [`SafeDoubleArrayTrie`] and fixed-point `i64` scores
//! for Thai (`th`), Chinese (`zh`), and Vietnamese (`vi`).

use std::sync::Arc;

use crate::lexicon::SafeDoubleArrayTrie;

// DD:F-2 — Use deterministic integer weights (i64) across DAG dynamic programming without ML models.
// DD:DQ-4 — Provide clean-room SCRDR tree structure for Vietnamese without bundling restricted VLSP data.
// DD:O-2 — Establish TrieDagEngine and ScrdrTree contracts for Archetype C languages.

/// Thread-safe Double-Array Trie + Directed Acyclic Graph engine using fixed-point `i64` costs.
#[derive(Debug, Clone)]
pub struct TrieDagEngine {
    lang_code: &'static str,
    lexicon: SafeDoubleArrayTrie,
    word_costs: Arc<[i64]>,
    unknown_char_penalty: i64,
}

impl TrieDagEngine {
    /// Creates a [`TrieDagEngine`] from an immutable [`SafeDoubleArrayTrie`] and `i64` cost table.
    #[must_use]
    pub fn new(
        lang_code: &'static str,
        lexicon: SafeDoubleArrayTrie,
        word_costs: Vec<i64>,
        unknown_char_penalty: i64,
    ) -> Self {
        Self {
            lang_code,
            lexicon,
            word_costs: Arc::from(word_costs),
            unknown_char_penalty,
        }
    }

    /// Returns the canonical ISO language code handled by this engine.
    #[must_use]
    pub const fn lang_code(&self) -> &'static str {
        self.lang_code
    }

    /// Borrows the backing [`SafeDoubleArrayTrie`].
    #[must_use]
    pub const fn lexicon(&self) -> &SafeDoubleArrayTrie {
        &self.lexicon
    }

    /// Returns the fixed-point `i64` cost for `entry_id`, falling back to [`Self::unknown_char_penalty`].
    #[must_use]
    pub fn cost_of(&self, entry_id: u32) -> i64 {
        self.word_costs
            .get(entry_id as usize)
            .copied()
            .unwrap_or(self.unknown_char_penalty)
    }

    /// Returns the fixed-point `i64` penalty assigned to out-of-vocabulary characters.
    #[must_use]
    pub const fn unknown_char_penalty(&self) -> i64 {
        self.unknown_char_penalty
    }
}

/// Binary boundary action predicted by a Single Classification Ripple Down Rules ([`ScrdrTree`]) node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScrdrAction {
    /// Begin a new word at the current syllable (`B`).
    BeginWord,
    /// Join the current syllable to the preceding word (`I`).
    InsideWord,
}

/// Single immutable rule node inside a clean-room [`ScrdrTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScrdrNode {
    /// Human-readable context predicate expression evaluated at this node.
    pub condition: Box<str>,
    /// Boundary decision applied when `condition` holds and no `except_child` overrides it.
    pub action: ScrdrAction,
    /// Optional index of the exception child node (`if-true` refinement branch).
    pub except_child: Option<u32>,
    /// Optional index of the sibling fallback node (`if-false` branch).
    pub else_child: Option<u32>,
}

/// Immutable, thread-safe Single Classification Ripple Down Rules tree for syllable segmentation.
#[derive(Debug, Clone)]
pub struct ScrdrTree {
    nodes: Arc<[ScrdrNode]>,
    default_action: ScrdrAction,
}

impl Default for ScrdrTree {
    fn default() -> Self {
        Self::empty()
    }
}

impl ScrdrTree {
    /// Creates an empty [`ScrdrTree`] defaulting to [`ScrdrAction::BeginWord`].
    #[must_use]
    pub fn empty() -> Self {
        Self {
            nodes: Arc::from([]),
            default_action: ScrdrAction::BeginWord,
        }
    }

    /// Creates an [`ScrdrTree`] from pre-validated [`ScrdrNode`] records and `default_action`.
    #[must_use]
    pub fn new(nodes: Vec<ScrdrNode>, default_action: ScrdrAction) -> Self {
        Self {
            nodes: Arc::from(nodes),
            default_action,
        }
    }

    /// Returns the number of rule nodes in this tree.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if this tree contains zero rule nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns the fallback [`ScrdrAction`] applied when no rule node matches.
    #[must_use]
    pub const fn default_action(&self) -> ScrdrAction {
        self.default_action
    }
}
