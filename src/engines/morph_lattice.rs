//! Archetype D morphological candidate lattice and deterministic integer path scorers.
//!
//! Separates candidate lattice construction ([`MorphLatticeEngine`]) from pluggable path
//! scoring ([`LatticeScorer`]), pairing a zero-weight [`HeuristicProfileScorer`] default
//! with an optional integer connection-cost [`StaticMatrixScorer`] for Korean (`ko`) and
//! Japanese (`ja`).

use std::ops::Range;
use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::{Result, SpacyError};

use crate::lexicon::SafeDoubleArrayTrie;
use crate::limits::SegmenterLimits;

// DD:F-2 — Score morphological lattice paths solely through deterministic integer addition (i64).
// DD:DQ-6 — Decouple MorphLatticeEngine from LatticeScorer with HeuristicProfileScorer and StaticMatrixScorer.
// DD:DQ-7 — Align lattice node left/right connection IDs and integer cost matrices with Sudachi and mecab-ko.
// DD:rej:neural-and-dynamic-ml — Exclude neural inference and runtime L-BFGS parameter training permanently.
// DD:O-4 — Establish Archetype D lattice and scorer contracts for Korean and Japanese.

/// Candidate morpheme node placed inside a character/byte lattice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatticeNode {
    /// Half-open UTF-8 byte span (`start..end`) within the current chunk.
    pub byte_span: Range<usize>,
    /// Left connection class ID used when looking up `transition_cost(prev.right_id, self.left_id)`.
    pub left_id: u16,
    /// Right connection class ID passed to successor nodes.
    pub right_id: u16,
    /// Fixed-point integer unigram word cost.
    pub word_cost: i64,
    /// Optional coarse Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Optional base lemma string.
    pub lemma: Option<Box<str>>,
    /// Static diagnostic tag identifying dictionary vs. OOV generation rule.
    pub rule_tag: &'static str,
}

/// Deterministic, thread-safe integer path scorer evaluated over [`LatticeNode`] candidates.
pub trait LatticeScorer: Send + Sync {
    /// Computes the fixed-point `i64` emission cost for `node`.
    fn node_cost(&self, node: &LatticeNode) -> i64;

    /// Computes the fixed-point `i64` connection cost between `prev_right_id` and `next_left_id`.
    fn transition_cost(&self, prev_right_id: u16, next_left_id: u16) -> i64;
}

/// Rule-based integer heuristic scorer requiring no external parameter matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeuristicProfileScorer {
    /// Fixed integer transition penalty added across every morpheme boundary.
    pub default_transition_penalty: i64,
}

impl Default for HeuristicProfileScorer {
    fn default() -> Self {
        Self::new(100)
    }
}

impl HeuristicProfileScorer {
    /// Creates a [`HeuristicProfileScorer`] with `default_transition_penalty`.
    #[must_use]
    pub const fn new(default_transition_penalty: i64) -> Self {
        Self {
            default_transition_penalty,
        }
    }
}

impl LatticeScorer for HeuristicProfileScorer {
    fn node_cost(&self, node: &LatticeNode) -> i64 {
        node.word_cost
    }

    fn transition_cost(&self, _prev_right_id: u16, _next_left_id: u16) -> i64 {
        self.default_transition_penalty
    }
}

/// Immutable dense `(right_dim × left_dim)` integer adjacency cost table (`StaticMatrixScorer`).
///
/// Evaluates `matrix[prev_right_id * left_dim + next_left_id]` using pure integer addition
/// without neural layers or floating-point non-determinism.
#[derive(Debug, Clone)]
pub struct StaticMatrixScorer {
    right_dim: u16,
    left_dim: u16,
    costs: Arc<[i64]>,
    fallback_cost: i64,
}

impl StaticMatrixScorer {
    /// Constructs a [`StaticMatrixScorer`] after verifying `costs.len() == right_dim * left_dim`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if either dimension is zero or if `costs.len()`
    /// does not equal `usize::from(right_dim) * usize::from(left_dim)`.
    pub fn new(
        right_dim: u16,
        left_dim: u16,
        costs: Arc<[i64]>,
        fallback_cost: i64,
    ) -> Result<Self> {
        let expected = usize::from(right_dim).saturating_mul(usize::from(left_dim));
        if expected == 0 || costs.len() != expected {
            return Err(SpacyError::InvalidInput(format!(
                "StaticMatrixScorer expected {expected} entries for dimensions ({right_dim} x {left_dim}), found {}",
                costs.len()
            )));
        }
        Ok(Self {
            right_dim,
            left_dim,
            costs,
            fallback_cost,
        })
    }

    /// Returns `(right_dim, left_dim)` dimensions of the connection matrix.
    #[must_use]
    pub const fn dims(&self) -> (u16, u16) {
        (self.right_dim, self.left_dim)
    }
}

impl LatticeScorer for StaticMatrixScorer {
    fn node_cost(&self, node: &LatticeNode) -> i64 {
        node.word_cost
    }

    fn transition_cost(&self, prev_right_id: u16, next_left_id: u16) -> i64 {
        if prev_right_id >= self.right_dim || next_left_id >= self.left_dim {
            return self.fallback_cost;
        }
        let idx =
            usize::from(prev_right_id) * usize::from(self.left_dim) + usize::from(next_left_id);
        self.costs.get(idx).copied().unwrap_or(self.fallback_cost)
    }
}

/// Thread-safe Archetype D morphological lattice engine pairing a [`SafeDoubleArrayTrie`]
/// with an injected [`LatticeScorer`].
pub struct MorphLatticeEngine {
    lang_code: &'static str,
    lexicon: SafeDoubleArrayTrie,
    scorer: Arc<dyn LatticeScorer>,
    limits: SegmenterLimits,
}

impl std::fmt::Debug for MorphLatticeEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MorphLatticeEngine")
            .field("lang_code", &self.lang_code)
            .field("lexicon_entries", &self.lexicon.len())
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl MorphLatticeEngine {
    /// Creates a [`MorphLatticeEngine`] using [`HeuristicProfileScorer::default`].
    #[must_use]
    pub fn with_heuristic(
        lang_code: &'static str,
        lexicon: SafeDoubleArrayTrie,
        limits: SegmenterLimits,
    ) -> Self {
        Self::new(
            lang_code,
            lexicon,
            Arc::new(HeuristicProfileScorer::default()),
            limits,
        )
    }

    /// Creates a [`MorphLatticeEngine`] with an explicit [`LatticeScorer`].
    #[must_use]
    pub fn new(
        lang_code: &'static str,
        lexicon: SafeDoubleArrayTrie,
        scorer: Arc<dyn LatticeScorer>,
        limits: SegmenterLimits,
    ) -> Self {
        Self {
            lang_code,
            lexicon,
            scorer,
            limits,
        }
    }

    /// Returns the canonical ISO language code (`"ko"` or `"ja"`).
    #[must_use]
    pub const fn lang_code(&self) -> &'static str {
        self.lang_code
    }

    /// Borrows the backing [`SafeDoubleArrayTrie`].
    #[must_use]
    pub const fn lexicon(&self) -> &SafeDoubleArrayTrie {
        &self.lexicon
    }

    /// Borrows the configured [`LatticeScorer`].
    #[must_use]
    pub fn scorer(&self) -> &dyn LatticeScorer {
        self.scorer.as_ref()
    }

    /// Returns the active [`SegmenterLimits`].
    #[must_use]
    pub const fn limits(&self) -> &SegmenterLimits {
        &self.limits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn heuristic_and_static_matrix_scorers_are_deterministic_and_send_sync() {
        assert_send_sync::<HeuristicProfileScorer>();
        assert_send_sync::<StaticMatrixScorer>();
        assert_send_sync::<MorphLatticeEngine>();

        let node = LatticeNode {
            byte_span: 0..6,
            left_id: 1,
            right_id: 0,
            word_cost: 250,
            upos: Some(Pos::Noun),
            lemma: None,
            rule_tag: "DICT",
        };
        let h = HeuristicProfileScorer::new(40);
        assert_eq!(h.node_cost(&node), 250);
        assert_eq!(h.transition_cost(0, 1), 40);

        let mat = StaticMatrixScorer::new(2, 2, Arc::from([10_i64, -20, 30, 40]), 999).unwrap();
        assert_eq!(mat.dims(), (2, 2));
        assert_eq!(mat.transition_cost(0, 1), -20);
        assert_eq!(mat.transition_cost(1, 0), 30);
        assert_eq!(mat.transition_cost(9, 0), 999);

        assert!(StaticMatrixScorer::new(2, 2, Arc::from([1_i64, 2, 3]), 0).is_err());
    }
}
