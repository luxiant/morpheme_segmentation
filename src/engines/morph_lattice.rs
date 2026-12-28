//! Archetype D morphological candidate lattice, deterministic integer path scorers,
//! character-category OOV generation, and external MeCab / `mecab-ko` static dictionary loading.
//!
//! Separates bounded candidate lattice construction ([`MorphLattice`], [`MorphLatticeEngine`])
//! from pluggable integer path scoring ([`LatticeScorer`]), pairing a fixed-point `i64`
//! [`HeuristicProfileScorer`] (`10,000` scale) with a weighted connection-matrix
//! [`StaticMatrixScorer`] and safe [`BoundedResourceLoader`] dictionary bundles for Korean (`ko`)
//! and Japanese (`ja`). Layer 3 types remain independent of `spacy_language::Language`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::{Result, SpacyError};

use crate::lexicon::{BoundedResourceLoader, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::{RawMorphemeSpan, RawSubMorpheme, validate_monotonic_spans};

// DD:F-1 — Load external static dictionaries through safe runtime boundaries without bundling copyleft data.
// DD:F-2 — Score morphological lattice paths solely through deterministic integer arithmetic (i64).
// DD:F-3 — Snap sub-codepoint splits atomically to valid non-empty UTF-8 character boundaries.
// DD:F-4 — Enforce #![deny(unsafe_code)], BTreeMap determinism, immutable Arc tables, and SegmenterLimits.
// DD:DQ-6 — Decouple MorphLatticeEngine from LatticeScorer with HeuristicProfileScorer and StaticMatrixScorer.
// DD:DQ-7 — Align character categories, connection matrices, and space penalties with Sudachi and mecab-ko.
// DD:DQ-8 — Carry constituent sub-parts for three-tier SegmentationGranularity projection.
// DD:DQ-9 — Keep Layer 3 lattice and dictionary runtime independent of spacy_language::Language.
// DD:DQ-11 — Enforce SegmenterLimits across lattice edges, resource byte sizes, and lexicon entry counts.
// DD:DQ-68 — Provide shared Archetype D lattice scorer and external dictionary core for Korean and Japanese.
// DD:DQ-69 — Implement bounded space-skipping lattice, atomic projection, and dual i64 scorers with total-order tie-breaking.
// DD:DQ-71 — Support weighted connection scoring ((4, 1) and (1, 1)) and character-category OOV templates.
// DD:DQ-72 — Load MeCab and mecab-ko static dictionary bundles safely via BoundedResourceLoader.
// DD:rej:neural-and-dynamic-ml — Exclude neural inference and runtime CRF/L-BFGS parameter training permanently.
// DD:rej:unsafe-mmap-loader — Load matrix.bin and dictionary tables into Arc buffers without mmap.
// DD:O-4 — Implement Archetype D core lattice engine and dual deterministic integer scorers.

/// Fixed-point integer scale factor (`10,000 == 1.0`) used by [`HeuristicProfileScorer`].
pub const PROFILE_SCORE_SCALE: i64 = 10_000;

/// Standard `(w_conn, w_morph)` Viterbi weight pair (`(1, 1)`) for MeCab, `mecab-ko`, and Sudachi matrices.
pub const MECAB_SCORER_WEIGHTS: (i64, i64) = (1, 1);

/// Weighted `(w_conn, w_morph)` Viterbi weight pair (`(4, 1)`) for JUMAN 7.0 connection tables.
pub const JUMAN_SCORER_WEIGHTS: (i64, i64) = (4, 1);

/// Default maximum character length grouped into a single `GROUP=1` OOV candidate (`MeCab` default `24`).
pub const DEFAULT_MAX_OOV_GROUPING_CHARS: usize = 24;

/// Default byte threshold at which an oversized single line is pre-split at punctuation or whitespace boundaries.
pub const DEFAULT_OVERSIZED_LINE_MAX_BYTES: usize = 4_096;

const MAX_CHAR_CATEGORIES: usize = 32;
const MAX_UNICODE_SCALAR: u32 = 0x10_FFFF;
const HANGUL_SYLLABLE_BASE: u32 = 0xAC00;
const HANGUL_SYLLABLE_LAST: u32 = 0xD7A3;
const HANGUL_CODA_COUNT: u32 = 28;
const HANGUL_RIEUL_CODA_INDEX: u32 = 8;

/// Fine-grained sub-morpheme descriptor parsed from compound or inflected dictionary entries
/// (such as column 11 `expression` in `mecab-ko-dic`, e.g. `알리/VV/*+어/EC/*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatticeSubPart {
    /// Underlying morpheme surface or stem string (for example `"알리"` or `"어"`).
    pub form: Box<str>,
    /// Fine-grained language-specific part-of-speech tag (for example `"VV"` or `"EC"`).
    pub tag: Box<str>,
    /// Optional semantic class when distinct from `"*"`.
    pub semantic_class: Option<Box<str>>,
    /// Optional coarse Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
}

impl LatticeSubPart {
    /// Creates a [`LatticeSubPart`] from `form` and `tag`.
    #[must_use]
    pub fn new(form: impl Into<Box<str>>, tag: impl Into<Box<str>>) -> Self {
        Self {
            form: form.into(),
            tag: tag.into(),
            semantic_class: None,
            upos: None,
        }
    }

    /// Sets the semantic class annotation.
    #[must_use]
    pub fn with_semantic_class(mut self, semantic_class: impl Into<Box<str>>) -> Self {
        self.semantic_class = Some(semantic_class.into());
        self
    }

    /// Sets the coarse Universal Dependencies part-of-speech tag.
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }
}

/// Adjacency metadata describing how a [`LatticeNode`] connects across skipped whitespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatticeEdgeMeta {
    /// End byte offset of predecessor nodes that connect into this node (`== byte_span.start` when unspaced).
    pub connect_from_byte: usize,
    /// Whether one or more skipped whitespace characters immediately preceded this node.
    pub preceded_by_space: bool,
}

/// Candidate morpheme node placed inside a character/byte lattice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatticeNode {
    /// Half-open UTF-8 byte span (`start..end`) within the normalized chunk.
    pub byte_span: Range<usize>,
    /// Left connection class ID (`lcAttr`) used in `transition_cost(prev.right_id, self.left_id)`.
    pub left_id: u16,
    /// Right connection class ID (`rcAttr`) passed to successor nodes.
    pub right_id: u16,
    /// Part-of-speech ID matched against [`LeftSpacePenaltyTable`] and profile tie-breakers.
    pub pos_id: u16,
    /// Canonical lexicon or rule identifier used for deterministic total-order tie-breaking.
    pub canonical_id: u32,
    /// Fixed-point integer unigram word cost (`wcost`).
    pub word_cost: i64,
    /// Whether skipped ASCII or Unicode whitespace immediately preceded this candidate.
    pub preceded_by_space: bool,
    /// Predecessor end-byte offset in the normalized chunk (`byte_span.start` when unspaced).
    pub connect_from_byte: usize,
    /// Optional coarse Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Optional fine-grained language-specific part-of-speech tag (`TAG`).
    pub tag: Option<Box<str>>,
    /// Optional base lemma string.
    pub lemma: Option<Box<str>>,
    /// Whether this candidate was synthesized as an out-of-vocabulary token.
    pub is_unknown: bool,
    /// Constituent sub-morpheme decomposition for compound or inflected entries.
    pub sub_parts: Arc<[LatticeSubPart]>,
    /// Static diagnostic tag identifying dictionary vs. OOV generation rule.
    pub rule_tag: &'static str,
}

impl LatticeNode {
    /// Creates a [`LatticeNode`] covering `byte_span` with connection IDs, `word_cost`, and `rule_tag`.
    #[must_use]
    pub fn new(
        byte_span: Range<usize>,
        left_id: u16,
        right_id: u16,
        word_cost: i64,
        rule_tag: &'static str,
    ) -> Self {
        let connect_from_byte = byte_span.start;
        Self {
            byte_span,
            left_id,
            right_id,
            pos_id: 0,
            canonical_id: 0,
            word_cost,
            preceded_by_space: false,
            connect_from_byte,
            upos: None,
            tag: None,
            lemma: None,
            is_unknown: false,
            sub_parts: Arc::from([]),
            rule_tag,
        }
    }

    /// Returns the half-open normalized UTF-8 byte span of this candidate.
    #[must_use]
    pub fn norm_span(&self) -> Range<usize> {
        self.byte_span.clone()
    }

    /// Returns the predecessor connection metadata for this candidate.
    #[must_use]
    pub const fn edge_meta(&self) -> LatticeEdgeMeta {
        LatticeEdgeMeta {
            connect_from_byte: self.connect_from_byte,
            preceded_by_space: self.preceded_by_space,
        }
    }

    /// Sets the part-of-speech identifier (`pos_id`).
    #[must_use]
    pub const fn with_pos_id(mut self, pos_id: u16) -> Self {
        self.pos_id = pos_id;
        self
    }

    /// Sets the deterministic tie-break identifier (`canonical_id`).
    #[must_use]
    pub const fn with_canonical_id(mut self, canonical_id: u32) -> Self {
        self.canonical_id = canonical_id;
        self
    }

    /// Configures predecessor whitespace-skip linkage (`connect_from_byte` and `preceded_by_space`).
    #[must_use]
    pub const fn with_space_bridge(
        mut self,
        connect_from_byte: usize,
        preceded_by_space: bool,
    ) -> Self {
        self.connect_from_byte = connect_from_byte;
        self.preceded_by_space = preceded_by_space;
        self
    }

    /// Sets whether this node was immediately preceded by skipped whitespace.
    #[must_use]
    pub const fn with_preceded_by_space(mut self, preceded_by_space: bool) -> Self {
        self.preceded_by_space = preceded_by_space;
        self
    }

    /// Sets the coarse Universal Dependencies part-of-speech tag.
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }

    /// Sets the fine-grained language-specific part-of-speech tag.
    #[must_use]
    pub fn with_tag(mut self, tag: impl Into<Box<str>>) -> Self {
        self.tag = Some(tag.into());
        self
    }

    /// Sets the base lemma string.
    #[must_use]
    pub fn with_lemma(mut self, lemma: impl Into<Box<str>>) -> Self {
        self.lemma = Some(lemma.into());
        self
    }

    /// Marks whether this node represents an out-of-vocabulary candidate.
    #[must_use]
    pub const fn with_unknown(mut self, is_unknown: bool) -> Self {
        self.is_unknown = is_unknown;
        self
    }

    /// Attaches constituent [`LatticeSubPart`] decomposition entries.
    #[must_use]
    pub fn with_sub_parts(mut self, sub_parts: Arc<[LatticeSubPart]>) -> Self {
        self.sub_parts = sub_parts;
        self
    }
}

/// Deterministic, thread-safe integer path scorer evaluated over [`LatticeNode`] candidates.
pub trait LatticeScorer: Send + Sync {
    /// Computes the fixed-point `i64` emission cost for `node`.
    fn node_cost(&self, node: &LatticeNode) -> i64;

    /// Computes the fixed-point `i64` connection cost between `prev_right_id` and `next_left_id`.
    fn transition_cost(&self, prev_right_id: u16, next_left_id: u16) -> i64;

    /// Computes the combined step cost of transitioning from `prev_right_id` into `next`.
    fn step_cost(&self, prev_right_id: u16, next: &LatticeNode) -> i64 {
        let total = i128::from(self.transition_cost(prev_right_id, next.left_id))
            + i128::from(self.node_cost(next));
        clamp_i128_to_i64(total)
    }

    /// Computes the final transition cost from `prev_right_id` into the EOS sentinel (`eos_left_id`).
    fn eos_transition_cost(&self, prev_right_id: u16, eos_left_id: u16) -> i64 {
        self.transition_cost(prev_right_id, eos_left_id)
    }
}

// ---------------------------------------------------------------------------
// DenseConnectionMatrix, LeftSpacePenaltyTable, and StaticMatrixScorer
// ---------------------------------------------------------------------------

/// Immutable MeCab / `mecab-ko` connection matrix (`Arc<[i16]>`) indexed as `rcAttr + lsize * lcAttr`.
///
/// In MeCab's `connector.cpp`, `lsize` denotes the cardinality of predecessor `right_id` (`rcAttr`,
/// `0 <= prev_right_id < lsize`) and `rsize` denotes the cardinality of successor `left_id`
/// (`lcAttr`, `0 <= next_left_id < rsize`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseConnectionMatrix {
    lsize: u16,
    rsize: u16,
    costs: Arc<[i16]>,
}

impl DenseConnectionMatrix {
    /// Constructs a [`DenseConnectionMatrix`] after validating `costs.len() == lsize * rsize`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if either dimension is zero or if `costs.len()` does
    /// not match `usize::from(lsize) * usize::from(rsize)`.
    pub fn from_raw(lsize: u16, rsize: u16, costs: Arc<[i16]>) -> Result<Self> {
        let expected = usize::from(lsize).saturating_mul(usize::from(rsize));
        if expected == 0 || costs.len() != expected {
            return Err(SpacyError::InvalidInput(format!(
                "DenseConnectionMatrix expected {expected} i16 entries for dimensions ({lsize} x {rsize}), found {}",
                costs.len()
            )));
        }
        Ok(Self {
            lsize,
            rsize,
            costs,
        })
    }

    /// Parses a MeCab `matrix.def` text table (`<lsize> <rsize>` header followed by `<l> <r> <cost>` lines).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if the header is missing, dimensions are zero, any row
    /// is malformed, indices exceed `(lsize, rsize)`, or a cost falls outside `i16`.
    pub fn from_matrix_def_str(text: &str) -> Result<Self> {
        let mut lines = text
            .lines()
            .enumerate()
            .map(|(i, l)| (i + 1, l.trim()))
            .filter(|(_, l)| !l.is_empty() && !l.starts_with('#'));

        let Some((hdr_line, hdr)) = lines.next() else {
            return Err(SpacyError::InvalidInput(String::from(
                "matrix.def is empty (expected '<lsize> <rsize>' header)",
            )));
        };

        let mut hdr_cols = hdr.split_ascii_whitespace();
        let (Some(l_raw), Some(r_raw), None) = (hdr_cols.next(), hdr_cols.next(), hdr_cols.next())
        else {
            return Err(SpacyError::InvalidInput(format!(
                "matrix.def:{hdr_line}: invalid header '{hdr}' (expected '<lsize> <rsize>')"
            )));
        };

        let lsize: u16 = l_raw.parse().map_err(|_| {
            SpacyError::InvalidInput(format!("matrix.def:{hdr_line}: invalid lsize '{l_raw}'"))
        })?;
        let rsize: u16 = r_raw.parse().map_err(|_| {
            SpacyError::InvalidInput(format!("matrix.def:{hdr_line}: invalid rsize '{r_raw}'"))
        })?;
        let total = usize::from(lsize).saturating_mul(usize::from(rsize));
        if total == 0 {
            return Err(SpacyError::InvalidInput(format!(
                "matrix.def:{hdr_line}: matrix dimensions ({lsize} x {rsize}) must be non-zero"
            )));
        }

        let mut buf = vec![0_i16; total];
        for (line_no, line) in lines {
            let mut cols = line.split_ascii_whitespace();
            let (Some(c0), Some(c1), Some(c2), None) =
                (cols.next(), cols.next(), cols.next(), cols.next())
            else {
                return Err(SpacyError::InvalidInput(format!(
                    "matrix.def:{line_no}: expected '<rcAttr> <lcAttr> <cost>', found '{line}'"
                )));
            };
            let l: u16 = c0.parse().map_err(|_| {
                SpacyError::InvalidInput(format!(
                    "matrix.def:{line_no}: invalid rcAttr index '{c0}'"
                ))
            })?;
            let r: u16 = c1.parse().map_err(|_| {
                SpacyError::InvalidInput(format!(
                    "matrix.def:{line_no}: invalid lcAttr index '{c1}'"
                ))
            })?;
            if l >= lsize || r >= rsize {
                return Err(SpacyError::InvalidInput(format!(
                    "matrix.def:{line_no}: index ({l}, {r}) out of bounds for ({lsize} x {rsize})"
                )));
            }
            let cost: i16 = c2.parse().map_err(|_| {
                SpacyError::InvalidInput(format!(
                    "matrix.def:{line_no}: cost '{c2}' is not a valid i16 integer"
                ))
            })?;
            let idx = usize::from(l) + usize::from(lsize) * usize::from(r);
            buf[idx] = cost;
        }

        Ok(Self {
            lsize,
            rsize,
            costs: Arc::from(buf),
        })
    }

    /// Decodes a MeCab little-endian binary `matrix.bin` payload (`u16 lsize`, `u16 rsize`, then `lsize * rsize` `i16` values).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `bytes` is shorter than 4 bytes, either dimension
    /// is zero, or `bytes.len() != 4 + 2 * usize::from(lsize) * usize::from(rsize)`.
    pub fn from_matrix_bin_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 4 {
            return Err(SpacyError::InvalidInput(format!(
                "matrix.bin payload ({} bytes) is shorter than 4-byte header",
                bytes.len()
            )));
        }
        let lsize = u16::from_le_bytes([bytes[0], bytes[1]]);
        let rsize = u16::from_le_bytes([bytes[2], bytes[3]]);
        let cells = usize::from(lsize).saturating_mul(usize::from(rsize));
        if cells == 0 {
            return Err(SpacyError::InvalidInput(format!(
                "matrix.bin header has zero dimension ({lsize} x {rsize})"
            )));
        }
        let expected_bytes = 4usize.saturating_add(cells.saturating_mul(2));
        if bytes.len() != expected_bytes {
            return Err(SpacyError::InvalidInput(format!(
                "matrix.bin size mismatch for ({lsize} x {rsize}): expected {expected_bytes} bytes, found {}",
                bytes.len()
            )));
        }

        let mut costs = Vec::with_capacity(cells);
        for chunk in bytes[4..].chunks_exact(2) {
            costs.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Ok(Self {
            lsize,
            rsize,
            costs: Arc::from(costs),
        })
    }

    /// Encodes this matrix into MeCab's little-endian `matrix.bin` byte layout.
    #[must_use]
    pub fn to_matrix_bin_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + self.costs.len() * 2);
        out.extend_from_slice(&self.lsize.to_le_bytes());
        out.extend_from_slice(&self.rsize.to_le_bytes());
        for &c in self.costs.iter() {
            out.extend_from_slice(&c.to_le_bytes());
        }
        out
    }

    /// Returns `lsize` (cardinality of predecessor `right_id` / `rcAttr`).
    #[must_use]
    pub const fn lsize(&self) -> u16 {
        self.lsize
    }

    /// Returns `rsize` (cardinality of successor `left_id` / `lcAttr`).
    #[must_use]
    pub const fn rsize(&self) -> u16 {
        self.rsize
    }

    /// Returns `true` if `(next_left_id, prev_right_id)` lies within `(rsize, lsize)`,
    /// matching MeCab `Connector::is_valid(lid, rid)`.
    #[must_use]
    pub const fn is_valid_context(&self, next_left_id: u16, prev_right_id: u16) -> bool {
        next_left_id < self.rsize && prev_right_id < self.lsize
    }

    /// Looks up `matrix[prev_right_id + lsize * next_left_id]`.
    #[must_use]
    pub fn get(&self, prev_right_id: u16, next_left_id: u16) -> Option<i16> {
        if prev_right_id >= self.lsize || next_left_id >= self.rsize {
            return None;
        }
        let idx = usize::from(prev_right_id) + usize::from(self.lsize) * usize::from(next_left_id);
        self.costs.get(idx).copied()
    }
}

/// Part-of-speech left-space penalty table parsed from `mecab-ko` `dicrc` (`left-space-penalty-factor`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LeftSpacePenaltyTable {
    penalties: BTreeMap<u16, i32>,
}

impl LeftSpacePenaltyTable {
    /// Creates an empty [`LeftSpacePenaltyTable`] returning zero penalty for all nodes.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            penalties: BTreeMap::new(),
        }
    }

    /// Parses a comma-separated `left-space-penalty-factor` value (`<pos_id_1>,<cost_1>,<pos_id_2>,<cost_2>,...`).
    ///
    /// Preserves first-match semantics when duplicate `pos_id` entries appear, matching
    /// `Connector::get_space_penalty_cost` in `mecab-ko`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if the list contains an odd number of fields or any
    /// field fails integer parsing.
    pub fn parse_factor_str(factor_str: &str) -> Result<Self> {
        let trimmed = factor_str.trim();
        if trimmed.is_empty() {
            return Ok(Self::empty());
        }

        let cols = parse_csv_fields(trimmed)?;
        if !cols.len().is_multiple_of(2) {
            return Err(SpacyError::InvalidInput(format!(
                "left-space-penalty-factor requires even '<posid>,<cost>' pairs, found {} column(s)",
                cols.len()
            )));
        }

        let mut penalties = BTreeMap::new();
        for pair in cols.chunks_exact(2) {
            let pos_raw = pair[0].trim();
            let cost_raw = pair[1].trim();
            let pos_id = parse_u16_dec_or_hex(pos_raw).map_err(|_| {
                SpacyError::InvalidInput(format!(
                    "invalid posid '{pos_raw}' in left-space-penalty-factor"
                ))
            })?;
            let cost = parse_i32_dec_or_hex(cost_raw).map_err(|_| {
                SpacyError::InvalidInput(format!(
                    "invalid penalty cost '{cost_raw}' in left-space-penalty-factor"
                ))
            })?;
            penalties.entry(pos_id).or_insert(cost);
        }
        Ok(Self { penalties })
    }

    /// Extracts and parses `left-space-penalty-factor` from a MeCab / `mecab-ko` `dicrc` configuration text.
    ///
    /// Ignores blank lines and lines starting with `#` or `;`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any non-comment line lacks `=` or if
    /// `left-space-penalty-factor` is malformed.
    pub fn from_dicrc_str(dicrc: &str) -> Result<Self> {
        let params = parse_dicrc_map(dicrc)?;
        match params.get("left-space-penalty-factor") {
            Some(val) => Self::parse_factor_str(val),
            None => Ok(Self::empty()),
        }
    }

    /// Returns `true` if no penalties are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.penalties.is_empty()
    }

    /// Returns the number of registered `pos_id` penalty entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.penalties.len()
    }

    /// Returns the integer penalty applied when a node with `pos_id` has `preceded_by_space == true`.
    #[must_use]
    pub fn penalty_for(&self, pos_id: u16, preceded_by_space: bool) -> i64 {
        if !preceded_by_space {
            return 0;
        }
        self.penalties.get(&pos_id).copied().map_or(0, i64::from)
    }
}

#[derive(Debug, Clone)]
enum MatrixBacking {
    /// Legacy row-major `Arc<[i64]>` indexed by `prev_right_id * left_dim + next_left_id`.
    RowMajorI64(Arc<[i64]>),
    /// MeCab / `mecab-ko` compact `Arc<[i16]>` indexed by `prev_right_id + lsize * next_left_id`.
    MeCabDense(DenseConnectionMatrix),
}

/// Weighted integer connection-matrix scorer (`StaticMatrixScorer`) supporting MeCab, `mecab-ko`
/// left-space penalties, Sudachi `(1, 1)`, and JUMAN `(4, 1)` Viterbi recurrence weights.
#[derive(Debug, Clone)]
pub struct StaticMatrixScorer {
    right_dim: u16,
    left_dim: u16,
    backing: MatrixBacking,
    fallback_cost: i64,
    w_conn: i64,
    w_morph: i64,
    space_penalties: LeftSpacePenaltyTable,
}

impl StaticMatrixScorer {
    /// Constructs a row-major `i64` [`StaticMatrixScorer`] with unit weights `(1, 1)` after
    /// verifying `costs.len() == right_dim * left_dim`.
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
            backing: MatrixBacking::RowMajorI64(costs),
            fallback_cost,
            w_conn: 1,
            w_morph: 1,
            space_penalties: LeftSpacePenaltyTable::empty(),
        })
    }

    /// Constructs a [`StaticMatrixScorer`] backed by a MeCab / `mecab-ko` [`DenseConnectionMatrix`]
    /// (`lsize == right_dim`, `rsize == left_dim`, unit weights `(1, 1)`).
    #[must_use]
    pub fn from_dense_matrix(matrix: DenseConnectionMatrix) -> Self {
        let right_dim = matrix.lsize();
        let left_dim = matrix.rsize();
        Self {
            right_dim,
            left_dim,
            backing: MatrixBacking::MeCabDense(matrix),
            fallback_cost: i64::from(i16::MAX),
            w_conn: MECAB_SCORER_WEIGHTS.0,
            w_morph: MECAB_SCORER_WEIGHTS.1,
            space_penalties: LeftSpacePenaltyTable::empty(),
        }
    }

    /// Configures `(w_conn, w_morph)` recurrence multipliers (`(1, 1)` for MeCab/Sudachi, `(4, 1)` for JUMAN).
    #[must_use]
    pub const fn with_weights(mut self, w_conn: i64, w_morph: i64) -> Self {
        self.w_conn = w_conn;
        self.w_morph = w_morph;
        self
    }

    /// Attaches a `mecab-ko` [`LeftSpacePenaltyTable`].
    #[must_use]
    pub fn with_left_space_penalties(mut self, space_penalties: LeftSpacePenaltyTable) -> Self {
        self.space_penalties = space_penalties;
        self
    }

    /// Overrides the out-of-bounds connection fallback cost.
    #[must_use]
    pub const fn with_fallback_cost(mut self, fallback_cost: i64) -> Self {
        self.fallback_cost = fallback_cost;
        self
    }

    /// Returns `(right_dim, left_dim)` (`(lsize, rsize)` in MeCab notation) of the connection matrix.
    #[must_use]
    pub const fn dims(&self) -> (u16, u16) {
        (self.right_dim, self.left_dim)
    }

    /// Returns the configured `(w_conn, w_morph)` weight multipliers.
    #[must_use]
    pub const fn weights(&self) -> (i64, i64) {
        (self.w_conn, self.w_morph)
    }

    /// Borrows the active [`LeftSpacePenaltyTable`].
    #[must_use]
    pub const fn left_space_penalties(&self) -> &LeftSpacePenaltyTable {
        &self.space_penalties
    }

    /// Returns the left-space penalty applied to `node` (`0` when `node.preceded_by_space == false`).
    #[must_use]
    pub fn space_penalty_cost(&self, node: &LatticeNode) -> i64 {
        self.space_penalties
            .penalty_for(node.pos_id, node.preceded_by_space)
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
        match &self.backing {
            MatrixBacking::RowMajorI64(costs) => {
                let idx = usize::from(prev_right_id) * usize::from(self.left_dim)
                    + usize::from(next_left_id);
                costs.get(idx).copied().unwrap_or(self.fallback_cost)
            }
            MatrixBacking::MeCabDense(mat) => mat
                .get(prev_right_id, next_left_id)
                .map_or(self.fallback_cost, i64::from),
        }
    }

    fn step_cost(&self, prev_right_id: u16, next: &LatticeNode) -> i64 {
        let c_conn = i128::from(self.transition_cost(prev_right_id, next.left_id));
        let c_word = i128::from(self.node_cost(next));
        let p_space = i128::from(self.space_penalty_cost(next));
        let total = i128::from(self.w_conn) * c_conn + i128::from(self.w_morph) * c_word + p_space;
        clamp_i128_to_i64(total)
    }

    fn eos_transition_cost(&self, prev_right_id: u16, eos_left_id: u16) -> i64 {
        let c_conn = i128::from(self.transition_cost(prev_right_id, eos_left_id));
        clamp_i128_to_i64(i128::from(self.w_conn) * c_conn)
    }
}

// ---------------------------------------------------------------------------
// Bounded MorphLattice DAG and Total-Order Viterbi Solver
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ViterbiRank {
    total_cost: i64,
    token_count: usize,
    prev_start_byte: usize,
    canonical_id: u32,
    tie_order: usize,
}

/// Bounded directed acyclic candidate lattice over a single normalized text chunk.
///
/// Skips whitespace spans rather than inserting whitespace nodes, linking post-whitespace
/// candidates directly to the preceding non-whitespace end offset with `preceded_by_space = true`.
#[derive(Debug, Clone)]
pub struct MorphLattice {
    byte_len: usize,
    bos_right_id: u16,
    eos_left_id: u16,
    trailing_connect_bytes: BTreeSet<usize>,
    nodes: Vec<LatticeNode>,
    starts_at: Vec<Vec<usize>>,
    ends_at: Vec<Vec<usize>>,
    edge_count: usize,
}

impl MorphLattice {
    /// Creates an empty [`MorphLattice`] covering `0..byte_len` with BOS `bos_right_id` and EOS `eos_left_id`.
    #[must_use]
    pub fn new(byte_len: usize, bos_right_id: u16, eos_left_id: u16) -> Self {
        let slots = byte_len.saturating_add(1);
        let mut trailing_connect_bytes = BTreeSet::new();
        trailing_connect_bytes.insert(byte_len);
        Self {
            byte_len,
            bos_right_id,
            eos_left_id,
            trailing_connect_bytes,
            nodes: Vec::new(),
            starts_at: vec![Vec::new(); slots],
            ends_at: vec![Vec::new(); slots],
            edge_count: 0,
        }
    }

    /// Returns the normalized UTF-8 byte length covered by this lattice.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Returns the total number of candidate edges registered in this lattice.
    #[must_use]
    pub const fn edge_count(&self) -> usize {
        self.edge_count
    }

    /// Returns all candidate nodes inserted into this lattice.
    #[must_use]
    pub fn nodes(&self) -> &[LatticeNode] {
        &self.nodes
    }

    /// Returns the indices of nodes ending at `end_byte`.
    #[must_use]
    pub fn nodes_ending_at(&self, end_byte: usize) -> &[usize] {
        self.ends_at.get(end_byte).map_or(&[], Vec::as_slice)
    }

    /// Registers `end_byte` as a valid predecessor offset for EOS when `end_byte..byte_len`
    /// consists solely of skipped whitespace.
    pub fn register_trailing_space_bridge(&mut self, end_byte: usize) {
        if end_byte <= self.byte_len {
            self.trailing_connect_bytes.insert(end_byte);
        }
    }

    /// Inserts `node` into the lattice while enforcing [`SegmenterLimits::max_lattice_edges_per_chunk`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `node.byte_span` is empty, exceeds `byte_len`, has
    /// `connect_from_byte > byte_span.start`, or causes total lattice edges to exceed
    /// `limits.max_lattice_edges_per_chunk`.
    pub fn insert_node(&mut self, node: LatticeNode, limits: &SegmenterLimits) -> Result<usize> {
        if node.byte_span.start >= node.byte_span.end || node.byte_span.end > self.byte_len {
            return Err(SpacyError::InvalidInput(format!(
                "invalid LatticeNode span ({}..{}) for chunk byte length {}",
                node.byte_span.start, node.byte_span.end, self.byte_len
            )));
        }
        if node.connect_from_byte > node.byte_span.start {
            return Err(SpacyError::InvalidInput(format!(
                "LatticeNode connect_from_byte ({}) exceeds span start ({})",
                node.connect_from_byte, node.byte_span.start
            )));
        }

        let pred_degree = if node.connect_from_byte == 0 {
            1usize.saturating_add(self.ends_at[0].len())
        } else {
            self.ends_at[node.connect_from_byte].len()
        };
        let added_edges = pred_degree.max(1);
        let next_edges = self.edge_count.saturating_add(added_edges);
        limits.validate_lattice_edges(next_edges)?;
        self.edge_count = next_edges;

        let idx = self.nodes.len();
        self.starts_at[node.byte_span.start].push(idx);
        self.ends_at[node.byte_span.end].push(idx);
        self.nodes.push(node);
        Ok(idx)
    }

    /// Finds the optimal BOS-to-EOS non-whitespace node sequence using `scorer` and deterministic
    /// total-order tie-breaking:
    /// `(cumulative_cost, token_count, prev_node_start_byte, canonical_id)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if no connected path reaches EOS.
    pub fn solve(&self, scorer: &dyn LatticeScorer) -> Result<Vec<LatticeNode>> {
        if self.byte_len == 0 {
            return Ok(Vec::new());
        }
        if self.nodes.is_empty() && self.trailing_connect_bytes.contains(&0) {
            return Ok(Vec::new());
        }

        let n = self.nodes.len();
        let mut best_rank: Vec<Option<ViterbiRank>> = vec![None; n];
        let mut backptr: Vec<Option<usize>> = vec![None; n];

        for start_byte in 0..self.byte_len {
            for &node_idx in &self.starts_at[start_byte] {
                let node = &self.nodes[node_idx];
                let connect_byte = node.connect_from_byte;
                let mut chosen_rank: Option<ViterbiRank> = None;
                let mut chosen_prev: Option<usize> = None;

                if connect_byte == 0 {
                    let step = scorer.step_cost(self.bos_right_id, node);
                    chosen_rank = Some(ViterbiRank {
                        total_cost: step,
                        token_count: 1,
                        prev_start_byte: 0,
                        canonical_id: node.canonical_id,
                        tie_order: 0,
                    });
                    chosen_prev = None;
                }

                for &pred_idx in &self.ends_at[connect_byte] {
                    let Some(pred_rank) = best_rank[pred_idx] else {
                        continue;
                    };
                    let pred_node = &self.nodes[pred_idx];
                    let step = scorer.step_cost(pred_node.right_id, node);
                    let total_cost =
                        clamp_i128_to_i64(i128::from(pred_rank.total_cost) + i128::from(step));
                    let cand_rank = ViterbiRank {
                        total_cost,
                        token_count: pred_rank.token_count.saturating_add(1),
                        prev_start_byte: pred_node.byte_span.start,
                        canonical_id: node.canonical_id,
                        tie_order: pred_idx.saturating_add(1),
                    };

                    if chosen_rank.is_none_or(|cur| cand_rank < cur) {
                        chosen_rank = Some(cand_rank);
                        chosen_prev = Some(pred_idx);
                    }
                }

                best_rank[node_idx] = chosen_rank;
                backptr[node_idx] = chosen_prev;
            }
        }

        // Connect valid final offsets (including trailing whitespace bridges) into EOS.
        let mut eos_rank: Option<ViterbiRank> = None;
        let mut eos_prev: Option<usize> = None;

        if self.trailing_connect_bytes.contains(&0) {
            let eos_cost = scorer.eos_transition_cost(self.bos_right_id, self.eos_left_id);
            eos_rank = Some(ViterbiRank {
                total_cost: eos_cost,
                token_count: 0,
                prev_start_byte: 0,
                canonical_id: 0,
                tie_order: 0,
            });
        }

        for &end_offset in &self.trailing_connect_bytes {
            for &pred_idx in self.nodes_ending_at(end_offset) {
                let Some(pred_rank) = best_rank[pred_idx] else {
                    continue;
                };
                let pred_node = &self.nodes[pred_idx];
                let eos_step = scorer.eos_transition_cost(pred_node.right_id, self.eos_left_id);
                let total_cost =
                    clamp_i128_to_i64(i128::from(pred_rank.total_cost) + i128::from(eos_step));
                let cand_rank = ViterbiRank {
                    total_cost,
                    token_count: pred_rank.token_count,
                    prev_start_byte: pred_node.byte_span.start,
                    canonical_id: pred_node.canonical_id,
                    tie_order: pred_idx.saturating_add(1),
                };
                if eos_rank.is_none_or(|cur| cand_rank < cur) {
                    eos_rank = Some(cand_rank);
                    eos_prev = Some(pred_idx);
                }
            }
        }

        let Some(_) = eos_rank else {
            return Err(SpacyError::InvalidInput(format!(
                "disconnected MorphLattice: no candidate path reached EOS at byte {}",
                self.byte_len
            )));
        };

        let mut path_indices = Vec::new();
        let mut cur = eos_prev;
        while let Some(idx) = cur {
            path_indices.push(idx);
            cur = backptr[idx];
        }
        path_indices.reverse();

        Ok(path_indices
            .into_iter()
            .map(|idx| self.nodes[idx].clone())
            .collect())
    }
}

/// Deterministically splits an oversized single line into contiguous, non-empty UTF-8 sub-ranges
/// at sentence-ending punctuation, clause punctuation, or whitespace boundaries so each sub-chunk
/// stays safely within [`SegmenterLimits::max_lattice_edges_per_chunk`].
#[must_use]
pub fn split_oversized_line_ranges(line: &str, max_subchunk_bytes: usize) -> Vec<Range<usize>> {
    if line.is_empty() {
        return Vec::new();
    }
    let cap = max_subchunk_bytes.max(4);
    if line.len() <= cap {
        return std::iter::once(0..line.len()).collect();
    }

    let mut ranges = Vec::new();
    let mut cursor = 0usize;
    while cursor < line.len() {
        let remaining = line.len() - cursor;
        if remaining <= cap {
            ranges.push(cursor..line.len());
            break;
        }

        let mut window_end = (cursor + cap).min(line.len());
        while window_end > cursor && !line.is_char_boundary(window_end) {
            window_end -= 1;
        }
        if window_end == cursor {
            // Advance by at least one full UTF-8 scalar value.
            let step = line[cursor..].chars().next().map_or(1, char::len_utf8);
            ranges.push(cursor..(cursor + step));
            cursor += step;
            continue;
        }

        let window = &line[cursor..window_end];
        let min_preferred_rel = window.len() / 2;
        let split_rel = find_preferred_split(window, min_preferred_rel)
            .or_else(|| find_preferred_split(window, 0))
            .unwrap_or(window.len());

        let next_end = cursor + split_rel;
        ranges.push(cursor..next_end);
        cursor = next_end;
    }

    ranges
}

fn find_preferred_split(window: &str, min_rel: usize) -> Option<usize> {
    let mut best_sent = None;
    let mut best_clause = None;
    let mut best_space = None;

    for (idx, ch) in window.char_indices() {
        let after = idx + ch.len_utf8();
        if after <= min_rel {
            continue;
        }
        if matches!(ch, '.' | '!' | '?' | '。' | '！' | '？' | '…') {
            best_sent = Some(after);
        } else if matches!(ch, ',' | ';' | ':' | '、' | '，' | '·') {
            best_clause = Some(after);
        } else if ch.is_whitespace() {
            best_space = Some(after);
        }
    }

    best_sent.or(best_clause).or(best_space)
}

// ---------------------------------------------------------------------------
// Character Category Table (`char.def`) and OOV Provider (`unk.def`)
// ---------------------------------------------------------------------------

/// Character category definition entry parsed from `char.def`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharCategoryDef {
    /// Zero-based category identifier assigned in declaration order.
    pub id: u16,
    /// Category name (for example `"DEFAULT"`, `"SPACE"`, `"HANGUL"`, `"KANJI"`).
    pub name: Box<str>,
    /// When `true`, OOV candidates are generated even when dictionary prefix matches exist (`INVOKE=1`).
    pub invoke: bool,
    /// When `true`, contiguous runs of compatible characters form a grouped OOV candidate (`GROUP=1`).
    pub group: bool,
    /// Maximum fixed-length OOV prefix count (`1..=length` characters, `0` disables fixed lengths).
    pub length: u16,
}

/// Resolved character category assignment for a single Unicode scalar value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CharCategoryInfo {
    /// Primary category ID (`default_type` in MeCab).
    pub primary_id: u16,
    /// Bitmask of all compatible categories (`type` bitfield in MeCab, `1 << cat_id`).
    pub category_mask: u32,
}

impl CharCategoryInfo {
    /// Returns `true` if `self` and `other` share at least one compatible category bit (`isKindOf`).
    #[must_use]
    pub const fn is_compatible_with(self, other: Self) -> bool {
        (self.category_mask & other.category_mask) != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CodepointSpan {
    low: u32,
    high: u32,
    info: CharCategoryInfo,
}

/// Pure-Rust `char.def` table mapping every Unicode scalar (`0x0..=0x10FFFF`) to its [`CharCategoryInfo`].
#[derive(Debug, Clone)]
pub struct CharCategoryTable {
    categories: Arc<[CharCategoryDef]>,
    name_to_id: BTreeMap<Box<str>, u16>,
    default_id: u16,
    space_id: u16,
    ascii_lut: Arc<[CharCategoryInfo; 128]>,
    spans: Arc<[CodepointSpan]>,
}

impl CharCategoryTable {
    /// Parses a MeCab / Sudachi `char.def` specification into an immutable [`CharCategoryTable`].
    ///
    /// Enforces mandatory `DEFAULT` and `SPACE` definitions and applies last-write-wins semantics
    /// across overlapping `0xXXXX..0xYYYY` ranges up to `0x10FFFF`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] on syntax errors, duplicate or undefined categories,
    /// more than 32 categories, inverted or out-of-range codepoints, or missing `DEFAULT`/`SPACE`.
    pub fn from_char_def_str(text: &str) -> Result<Self> {
        let mut categories: Vec<CharCategoryDef> = Vec::new();
        let mut name_to_id: BTreeMap<Box<str>, u16> = BTreeMap::new();
        let mut raw_ranges: Vec<(u32, u32, CharCategoryInfo)> = Vec::new();

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = strip_inline_comment(raw_line).trim();
            if trimmed.is_empty() {
                continue;
            }
            let cols: Vec<&str> = trimmed.split_ascii_whitespace().collect();
            if cols.is_empty() {
                continue;
            }

            if cols[0].starts_with("0x") || cols[0].starts_with("0X") {
                if cols.len() < 2 {
                    return Err(SpacyError::InvalidInput(format!(
                        "char.def:{line_no}: expected codepoint range and at least one category name"
                    )));
                }
                let (low, high) = parse_hex_codepoint_range(cols[0], line_no)?;
                let primary_name = cols[1];
                let Some(&primary_id) = name_to_id.get(primary_name) else {
                    return Err(SpacyError::InvalidInput(format!(
                        "char.def:{line_no}: undefined category '{primary_name}'"
                    )));
                };
                let mut mask = 1_u32 << u32::from(primary_id);
                for &compat_name in &cols[2..] {
                    let Some(&cid) = name_to_id.get(compat_name) else {
                        return Err(SpacyError::InvalidInput(format!(
                            "char.def:{line_no}: undefined compatible category '{compat_name}'"
                        )));
                    };
                    mask |= 1_u32 << u32::from(cid);
                }
                raw_ranges.push((
                    low,
                    high,
                    CharCategoryInfo {
                        primary_id,
                        category_mask: mask,
                    },
                ));
            } else {
                if cols.len() != 4 {
                    return Err(SpacyError::InvalidInput(format!(
                        "char.def:{line_no}: expected '<CATEGORY> <INVOKE> <GROUP> <LENGTH>', found '{trimmed}'"
                    )));
                }
                let cat_name = cols[0];
                if name_to_id.contains_key(cat_name) {
                    return Err(SpacyError::InvalidInput(format!(
                        "char.def:{line_no}: duplicate category '{cat_name}'"
                    )));
                }
                if categories.len() >= MAX_CHAR_CATEGORIES {
                    return Err(SpacyError::InvalidInput(format!(
                        "char.def:{line_no}: category count exceeds maximum supported limit ({MAX_CHAR_CATEGORIES})"
                    )));
                }
                let invoke = parse_zero_one_flag(cols[1], "INVOKE", line_no)?;
                let group = parse_zero_one_flag(cols[2], "GROUP", line_no)?;
                let length: u16 = cols[3].parse().map_err(|_| {
                    SpacyError::InvalidInput(format!(
                        "char.def:{line_no}: invalid LENGTH '{}' for category '{cat_name}'",
                        cols[3]
                    ))
                })?;

                let id = u16::try_from(categories.len()).map_err(|_| {
                    SpacyError::InvalidInput(String::from("category ID overflowed u16"))
                })?;
                name_to_id.insert(cat_name.into(), id);
                categories.push(CharCategoryDef {
                    id,
                    name: cat_name.into(),
                    invoke,
                    group,
                    length,
                });
            }
        }

        let Some(&default_id) = name_to_id.get("DEFAULT") else {
            return Err(SpacyError::InvalidInput(String::from(
                "char.def is missing mandatory 'DEFAULT' category",
            )));
        };
        let Some(&space_id) = name_to_id.get("SPACE") else {
            return Err(SpacyError::InvalidInput(String::from(
                "char.def is missing mandatory 'SPACE' category",
            )));
        };

        let default_info = CharCategoryInfo {
            primary_id: default_id,
            category_mask: 1_u32 << u32::from(default_id),
        };
        let spans = compile_disjoint_codepoint_spans(default_info, &raw_ranges);
        let mut ascii_arr = [default_info; 128];
        for (cp, slot) in ascii_arr.iter_mut().enumerate() {
            let cp_u32 = u32::try_from(cp).unwrap_or(0);
            *slot = lookup_in_spans(&spans, cp_u32, default_info);
        }

        Ok(Self {
            categories: Arc::from(categories),
            name_to_id,
            default_id,
            space_id,
            ascii_lut: Arc::new(ascii_arr),
            spans: Arc::from(spans),
        })
    }

    /// Returns all defined categories in declaration order.
    #[must_use]
    pub fn categories(&self) -> &[CharCategoryDef] {
        &self.categories
    }

    /// Looks up a category ID by name.
    #[must_use]
    pub fn category_id(&self, name: &str) -> Option<u16> {
        self.name_to_id.get(name).copied()
    }

    /// Looks up the [`CharCategoryDef`] for `id`.
    #[must_use]
    pub fn category(&self, id: u16) -> Option<&CharCategoryDef> {
        self.categories.get(usize::from(id))
    }

    /// Returns the mandatory `DEFAULT` category ID.
    #[must_use]
    pub const fn default_category_id(&self) -> u16 {
        self.default_id
    }

    /// Returns the mandatory `SPACE` category ID.
    #[must_use]
    pub const fn space_category_id(&self) -> u16 {
        self.space_id
    }

    /// Classifies `ch` into its [`CharCategoryInfo`].
    #[must_use]
    pub fn classify(&self, ch: char) -> CharCategoryInfo {
        let cp = u32::from(ch);
        if cp < 128 {
            return self.ascii_lut[cp as usize];
        }
        let default_info = CharCategoryInfo {
            primary_id: self.default_id,
            category_mask: 1_u32 << u32::from(self.default_id),
        };
        lookup_in_spans(&self.spans, cp, default_info)
    }

    /// Returns `true` if `ch` is ASCII/Unicode whitespace or belongs to the `SPACE` primary category.
    #[must_use]
    pub fn is_space_char(&self, ch: char) -> bool {
        ch.is_whitespace() || self.classify(ch).primary_id == self.space_id
    }
}

fn compile_disjoint_codepoint_spans(
    default_info: CharCategoryInfo,
    raw_ranges: &[(u32, u32, CharCategoryInfo)],
) -> Vec<CodepointSpan> {
    // Partition 0..=MAX_UNICODE_SCALAR into elementary intervals at all range boundaries.
    let mut bounds: Vec<u32> = Vec::with_capacity(raw_ranges.len() * 2 + 2);
    bounds.push(0);
    for &(low, high, _) in raw_ranges {
        bounds.push(low);
        if let Some(after) = high.checked_add(1)
            && after <= MAX_UNICODE_SCALAR
        {
            bounds.push(after);
        }
    }
    bounds.sort_unstable();
    bounds.dedup();

    let mut elementary: Vec<CodepointSpan> = Vec::with_capacity(bounds.len());
    for (idx, &start) in bounds.iter().enumerate() {
        let end = bounds
            .get(idx + 1)
            .map_or(MAX_UNICODE_SCALAR, |&next| next - 1);
        elementary.push(CodepointSpan {
            low: start,
            high: end,
            info: default_info,
        });
    }

    // Apply overrides in declaration order (last-write-wins, matching MeCab CharProperty::compile).
    for &(low, high, info) in raw_ranges {
        let first_idx = elementary.partition_point(|s| s.high < low);
        for seg in &mut elementary[first_idx..] {
            if seg.low > high {
                break;
            }
            seg.info = info;
        }
    }

    // Coalesce adjacent spans with identical CharCategoryInfo.
    let mut merged: Vec<CodepointSpan> = Vec::with_capacity(elementary.len());
    for span in elementary {
        if let Some(last) = merged.last_mut()
            && last.high + 1 == span.low
            && last.info == span.info
        {
            last.high = span.high;
        } else {
            merged.push(span);
        }
    }
    merged
}

fn lookup_in_spans(
    spans: &[CodepointSpan],
    cp: u32,
    fallback: CharCategoryInfo,
) -> CharCategoryInfo {
    if let Ok(idx) = spans.binary_search_by(|s| {
        if cp < s.low {
            std::cmp::Ordering::Greater
        } else if cp > s.high {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    }) {
        spans[idx].info
    } else {
        fallback
    }
}

/// Template entry parsed from `unk.def` generating OOV [`LatticeNode`] candidates for a category.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnkTemplate {
    /// Owning category ID in [`CharCategoryTable`].
    pub category_id: u16,
    /// Left connection ID (`lcAttr`).
    pub left_id: u16,
    /// Right connection ID (`rcAttr`).
    pub right_id: u16,
    /// Unigram word cost (`wcost`).
    pub word_cost: i32,
    /// Resolved part-of-speech ID (`pos_id`).
    pub pos_id: u16,
    /// Fine-grained part-of-speech tag (`features[0]`).
    pub tag: Box<str>,
    /// Full comma-joined feature string preserved for downstream inspection.
    pub raw_feature: Box<str>,
}

/// Generated out-of-vocabulary candidate span paired with its originating [`UnkTemplate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OovCandidate {
    /// Exclusive UTF-8 end byte offset in the normalized text (`start_byte < end_byte`).
    pub end_byte: usize,
    /// Template index inside [`CharCategoryOovProvider`].
    pub template_index: usize,
}

/// Character-category out-of-vocabulary candidate generator combining `char.def` and `unk.def`.
#[derive(Debug, Clone)]
pub struct CharCategoryOovProvider {
    char_table: CharCategoryTable,
    templates: Arc<[UnkTemplate]>,
    by_category: Arc<[Vec<usize>]>,
    max_grouping_chars: usize,
}

impl CharCategoryOovProvider {
    /// Parses `unk.def` against `char_table` (and optional `pos_id_table`) to construct a [`CharCategoryOovProvider`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any `unk.def` row has fewer than 5 CSV columns,
    /// references an undefined category, or contains invalid integer connection/cost fields.
    pub fn from_unk_def_str(
        char_table: CharCategoryTable,
        unk_def: &str,
        pos_id_table: Option<&PosIdTable>,
    ) -> Result<Self> {
        let mut templates = Vec::new();
        let mut by_category = vec![Vec::new(); char_table.categories().len()];

        for (idx, raw_line) in unk_def.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = raw_line.trim_end_matches(['\r', '\n']);
            if trimmed.trim().is_empty() || trimmed.trim_start().starts_with('#') {
                continue;
            }
            let (cat_name, lid, rid, wcost, raw_feature) =
                split_mecab_five_fields(trimmed, "unk.def", line_no)?;
            let Some(cat_id) = char_table.category_id(&cat_name) else {
                return Err(SpacyError::InvalidInput(format!(
                    "unk.def:{line_no}: category '{cat_name}' is not defined in char.def"
                )));
            };

            let feat_cols = parse_csv_fields(&raw_feature)?;
            let first_tag = feat_cols
                .first()
                .map_or("*", String::as_str)
                .trim()
                .to_string();
            let pos_id = pos_id_table
                .and_then(|t| t.resolve(&feat_cols))
                .unwrap_or(0);

            let tpl_idx = templates.len();
            templates.push(UnkTemplate {
                category_id: cat_id,
                left_id: lid,
                right_id: rid,
                word_cost: wcost,
                pos_id,
                tag: first_tag.into_boxed_str(),
                raw_feature: raw_feature.into_boxed_str(),
            });
            by_category[usize::from(cat_id)].push(tpl_idx);
        }

        Ok(Self {
            char_table,
            templates: Arc::from(templates),
            by_category: Arc::from(by_category),
            max_grouping_chars: DEFAULT_MAX_OOV_GROUPING_CHARS,
        })
    }

    /// Overrides the maximum character length grouped into a single `GROUP=1` OOV candidate.
    #[must_use]
    pub const fn with_max_grouping_chars(mut self, max_grouping_chars: usize) -> Self {
        self.max_grouping_chars = if max_grouping_chars == 0 {
            DEFAULT_MAX_OOV_GROUPING_CHARS
        } else {
            max_grouping_chars
        };
        self
    }

    /// Borrows the underlying [`CharCategoryTable`].
    #[must_use]
    pub const fn char_table(&self) -> &CharCategoryTable {
        &self.char_table
    }

    /// Returns all parsed [`UnkTemplate`] entries.
    #[must_use]
    pub fn templates(&self) -> &[UnkTemplate] {
        &self.templates
    }

    /// Generates OOV candidates starting at `start_byte` inside `text` according to MeCab's
    /// `INVOKE`, `GROUP`, and `LENGTH` rules, guaranteeing a single-scalar fallback when
    /// `!has_dict_match` so the lattice never disconnects.
    pub fn generate_at(
        &self,
        text: &str,
        start_byte: usize,
        has_dict_match: bool,
        out: &mut Vec<OovCandidate>,
    ) {
        if start_byte >= text.len() || !text.is_char_boundary(start_byte) {
            return;
        }
        let tail = &text[start_byte..];
        let mut chars = tail.char_indices();
        let Some((_, first_ch)) = chars.next() else {
            return;
        };

        let first_info = self.char_table.classify(first_ch);
        let Some(cat_def) = self.char_table.category(first_info.primary_id) else {
            return;
        };
        if has_dict_match && !cat_def.invoke {
            return;
        }

        let tpl_indices = self
            .by_category
            .get(usize::from(first_info.primary_id))
            .filter(|v| !v.is_empty())
            .or_else(|| {
                self.by_category
                    .get(usize::from(self.char_table.default_category_id()))
                    .filter(|v| !v.is_empty())
            });

        let mut candidate_ends: Vec<usize> = Vec::new();
        let first_end = start_byte + first_ch.len_utf8();
        let mut group_end: Option<usize> = None;

        if cat_def.group {
            // Mirror MeCab CharProperty::seekToOtherType (`c.isKindOf(*fail)` then `c = *fail`).
            let mut cur_info = first_info;
            let mut end_rel = first_ch.len_utf8();
            let mut char_len = 1usize;
            for (rel_idx, next_ch) in tail[end_rel..].char_indices() {
                if self.char_table.is_space_char(next_ch) {
                    break;
                }
                let next_info = self.char_table.classify(next_ch);
                if !cur_info.is_compatible_with(next_info) {
                    break;
                }
                cur_info = next_info;
                end_rel = first_ch.len_utf8() + rel_idx + next_ch.len_utf8();
                char_len += 1;
            }
            if char_len <= self.max_grouping_chars {
                let abs_end = start_byte + end_rel;
                candidate_ends.push(abs_end);
                group_end = Some(abs_end);
            }
        }

        if cat_def.length > 0 {
            let max_len = usize::from(cat_def.length);
            let mut cur_end = first_end;
            let mut iter_after = tail[first_ch.len_utf8()..].chars();
            for step in 1..=max_len {
                if Some(cur_end) != group_end {
                    candidate_ends.push(cur_end);
                }
                if step == max_len {
                    break;
                }
                let Some(next_ch) = iter_after.next() else {
                    break;
                };
                if self.char_table.is_space_char(next_ch) {
                    break;
                }
                let next_info = self.char_table.classify(next_ch);
                if !first_info.is_compatible_with(next_info) {
                    break;
                }
                cur_end += next_ch.len_utf8();
            }
        }

        if candidate_ends.is_empty() && !has_dict_match {
            candidate_ends.push(first_end);
        }

        if let Some(indices) = tpl_indices {
            for end_byte in candidate_ends {
                for &template_index in indices {
                    out.push(OovCandidate {
                        end_byte,
                        template_index,
                    });
                }
            }
        } else if !has_dict_match {
            // Single-scalar sentinel index (`usize::MAX`) when `unk.def` is completely empty.
            out.push(OovCandidate {
                end_byte: first_end,
                template_index: usize::MAX,
            });
        }
    }
}

// ---------------------------------------------------------------------------
// `pos-id.def` Pattern Matcher and External Static Dictionary Bundle Loader
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum FeatureFieldMatcher {
    Any,
    Exact(Box<str>),
    Alternatives(Arc<[Box<str>]>),
}

impl FeatureFieldMatcher {
    fn parse(pat: &str) -> Self {
        let trimmed = pat.trim();
        if trimmed.starts_with('*') {
            Self::Any
        } else if trimmed.len() >= 3 && trimmed.starts_with('(') && trimmed.ends_with(')') {
            let inner = &trimmed[1..trimmed.len() - 1];
            let alts: Vec<Box<str>> = inner.split('|').map(Into::into).collect();
            Self::Alternatives(Arc::from(alts))
        } else {
            Self::Exact(trimmed.into())
        }
    }

    fn matches(&self, value: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Exact(expected) => value == expected.as_ref(),
            Self::Alternatives(alts) => alts.iter().any(|a| value == a.as_ref()),
        }
    }
}

#[derive(Debug, Clone)]
struct PosIdRule {
    matchers: Arc<[FeatureFieldMatcher]>,
    pos_id: u16,
}

/// Pure-Rust `pos-id.def` evaluator mapping CSV feature columns to a numeric `pos_id`.
#[derive(Debug, Clone, Default)]
pub struct PosIdTable {
    rules: Arc<[PosIdRule]>,
}

impl PosIdTable {
    /// Parses a MeCab `pos-id.def` file (`<csv_pattern> <pos_id>` per line).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any non-empty, non-comment line lacks a pattern
    /// and a valid `u16` ID.
    pub fn from_pos_id_def_str(text: &str) -> Result<Self> {
        let mut rules = Vec::new();
        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut cols = trimmed.split_ascii_whitespace();
            let (Some(pat_raw), Some(id_raw), None) = (cols.next(), cols.next(), cols.next())
            else {
                return Err(SpacyError::InvalidInput(format!(
                    "pos-id.def:{line_no}: expected '<feature_pattern> <pos_id>', found '{trimmed}'"
                )));
            };
            let pos_id: u16 = id_raw.parse().map_err(|_| {
                SpacyError::InvalidInput(format!("pos-id.def:{line_no}: invalid pos_id '{id_raw}'"))
            })?;
            let pat_fields = parse_csv_fields(pat_raw)?;
            let matchers: Vec<FeatureFieldMatcher> = pat_fields
                .iter()
                .map(|f| FeatureFieldMatcher::parse(f))
                .collect();
            rules.push(PosIdRule {
                matchers: Arc::from(matchers),
                pos_id,
            });
        }
        Ok(Self {
            rules: Arc::from(rules),
        })
    }

    /// Evaluates `feature_cols` against the ordered rule list and returns the first matching `pos_id`.
    #[must_use]
    pub fn resolve(&self, feature_cols: &[String]) -> Option<u16> {
        for rule in self.rules.iter() {
            if rule.matchers.len() <= feature_cols.len()
                && rule
                    .matchers
                    .iter()
                    .zip(feature_cols.iter())
                    .all(|(m, val)| m.matches(val))
            {
                return Some(rule.pos_id);
            }
        }
        None
    }
}

/// Single compiled lexicon entry inside a [`StaticLatticeDictionary`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticLexiconEntry {
    /// Verbatim surface string matched in the trie.
    pub surface: Box<str>,
    /// Left connection ID (`lcAttr`).
    pub left_id: u16,
    /// Right connection ID (`rcAttr`).
    pub right_id: u16,
    /// Unigram word cost (`wcost`).
    pub word_cost: i32,
    /// Part-of-speech ID used for left-space penalty lookup.
    pub pos_id: u16,
    /// Deterministic tie-break ID assigned during dictionary compilation.
    pub canonical_id: u32,
    /// Fine-grained part-of-speech tag (`features[0]`, e.g. `"NNG"` or `"VV+EC"`).
    pub pos_tag: Box<str>,
    /// Optional base lemma extracted from `mecab-ko-dic` expression or explicit lemma column.
    pub lemma: Option<Box<str>>,
    /// Optional coarse Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Optional sub-morpheme decomposition parsed from `mecab-ko-dic` column 11 (`expression`).
    pub sub_parts: Arc<[LatticeSubPart]>,
    /// Full comma-joined feature payload.
    pub raw_feature: Box<str>,
}

impl StaticLexiconEntry {
    /// Creates a minimal [`StaticLexiconEntry`].
    #[must_use]
    pub fn new(
        surface: impl Into<Box<str>>,
        left_id: u16,
        right_id: u16,
        word_cost: i32,
        pos_tag: impl Into<Box<str>>,
    ) -> Self {
        let tag_box: Box<str> = pos_tag.into();
        let raw_feature = tag_box.clone();
        Self {
            surface: surface.into(),
            left_id,
            right_id,
            word_cost,
            pos_id: 0,
            canonical_id: 0,
            pos_tag: tag_box,
            lemma: None,
            upos: None,
            sub_parts: Arc::from([]),
            raw_feature,
        }
    }

    /// Sets the numeric `pos_id`.
    #[must_use]
    pub const fn with_pos_id(mut self, pos_id: u16) -> Self {
        self.pos_id = pos_id;
        self
    }

    /// Sets the base `lemma`.
    #[must_use]
    pub fn with_lemma(mut self, lemma: impl Into<Box<str>>) -> Self {
        self.lemma = Some(lemma.into());
        self
    }

    /// Sets the coarse Universal Dependencies part-of-speech tag.
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }

    /// Sets constituent [`LatticeSubPart`] items.
    #[must_use]
    pub fn with_sub_parts(mut self, sub_parts: Arc<[LatticeSubPart]>) -> Self {
        self.sub_parts = sub_parts;
        self
    }
}

/// In-memory text/binary bundle used to assemble a [`StaticLatticeDictionary`] without filesystem I/O.
#[derive(Debug, Clone, Default)]
pub struct StaticDictionaryBundle {
    /// Contents of `char.def`.
    pub char_def: String,
    /// Contents of `unk.def`.
    pub unk_def: String,
    /// Optional contents of `matrix.def` (used when `matrix_bin` is `None`).
    pub matrix_def: Option<String>,
    /// Optional raw bytes of little-endian `matrix.bin` (takes precedence over `matrix_def`).
    pub matrix_bin: Option<Vec<u8>>,
    /// Optional contents of `dicrc` (including `left-space-penalty-factor` and `max-grouping-size`).
    pub dicrc: Option<String>,
    /// Optional contents of `pos-id.def`.
    pub pos_id_def: Option<String>,
    /// One or more MeCab / `mecab-ko-dic` CSV lexicon tables.
    pub lexicon_csvs: Vec<String>,
}

/// Thread-safe external MeCab / `mecab-ko` static dictionary compiled into a [`SafeDoubleArrayTrie`],
/// [`CharCategoryOovProvider`], and [`StaticMatrixScorer`].
#[derive(Debug, Clone)]
pub struct StaticLatticeDictionary {
    trie: SafeDoubleArrayTrie,
    postings: Arc<[(u32, u16)]>,
    entries: Arc<[StaticLexiconEntry]>,
    oov_provider: CharCategoryOovProvider,
    scorer: StaticMatrixScorer,
    pos_id_table: Option<PosIdTable>,
}

impl StaticLatticeDictionary {
    /// Loads a MeCab / `mecab-ko` static dictionary bundle from `dir` while enforcing
    /// cumulative byte and entry caps via [`BoundedResourceLoader`].
    ///
    /// Expects `char.def`, `unk.def`, `matrix.bin` (or `matrix.def`), at least one `*.csv` lexicon
    /// file, and optional `dicrc` and `pos-id.def` files.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] on missing directory/read errors or [`SpacyError::InvalidInput`]
    /// if cumulative file sizes exceed `limits.max_resource_bytes`, entry counts exceed
    /// `limits.max_lexicon_entries`, or any table fails validation.
    pub fn from_dir(dir: impl AsRef<Path>, limits: SegmenterLimits) -> Result<Self> {
        let dir_path = dir.as_ref();
        let loader = BoundedResourceLoader::new(limits);
        let mut cumulative_bytes = 0usize;

        let char_def = read_bounded_utf8(
            &loader,
            &limits,
            &mut cumulative_bytes,
            &dir_path.join("char.def"),
        )?;
        let unk_def = read_bounded_utf8(
            &loader,
            &limits,
            &mut cumulative_bytes,
            &dir_path.join("unk.def"),
        )?;

        let matrix_bin_path = dir_path.join("matrix.bin");
        let matrix_def_path = dir_path.join("matrix.def");
        let (matrix_bin, matrix_def) = if matrix_bin_path.is_file() {
            let bytes = loader.read_file_bytes(&matrix_bin_path)?;
            cumulative_bytes = cumulative_bytes.saturating_add(bytes.len());
            limits.validate_resource_len(cumulative_bytes)?;
            (Some(bytes.to_vec()), None)
        } else if matrix_def_path.is_file() {
            (
                None,
                Some(read_bounded_utf8(
                    &loader,
                    &limits,
                    &mut cumulative_bytes,
                    &matrix_def_path,
                )?),
            )
        } else {
            return Err(SpacyError::InvalidInput(format!(
                "dictionary directory '{}' contains neither matrix.bin nor matrix.def",
                dir_path.display()
            )));
        };

        let dicrc_path = dir_path.join("dicrc");
        let dicrc = if dicrc_path.is_file() {
            Some(read_bounded_utf8(
                &loader,
                &limits,
                &mut cumulative_bytes,
                &dicrc_path,
            )?)
        } else {
            None
        };

        let pos_id_path = dir_path.join("pos-id.def");
        let pos_id_def = if pos_id_path.is_file() {
            Some(read_bounded_utf8(
                &loader,
                &limits,
                &mut cumulative_bytes,
                &pos_id_path,
            )?)
        } else {
            None
        };

        let mut csv_paths = Vec::new();
        for item in fs::read_dir(dir_path)? {
            let path = item?.path();
            if path.is_file()
                && path
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("csv"))
            {
                csv_paths.push(path);
            }
        }
        csv_paths.sort();
        if csv_paths.is_empty() {
            return Err(SpacyError::InvalidInput(format!(
                "dictionary directory '{}' contains no *.csv lexicon files",
                dir_path.display()
            )));
        }

        let mut lexicon_csvs = Vec::with_capacity(csv_paths.len());
        for csv_path in &csv_paths {
            lexicon_csvs.push(read_bounded_utf8(
                &loader,
                &limits,
                &mut cumulative_bytes,
                csv_path,
            )?);
        }

        Self::from_bundle(
            &StaticDictionaryBundle {
                char_def,
                unk_def,
                matrix_def,
                matrix_bin,
                dicrc,
                pos_id_def,
                lexicon_csvs,
            },
            limits,
        )
    }

    /// Compiles an in-memory [`StaticDictionaryBundle`] under `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if total payload bytes or entry counts exceed `limits`,
    /// if neither `matrix_bin` nor `matrix_def` is supplied, or if any file has invalid syntax or
    /// out-of-range context IDs.
    pub fn from_bundle(bundle: &StaticDictionaryBundle, limits: SegmenterLimits) -> Result<Self> {
        let mut total_bytes = bundle
            .char_def
            .len()
            .saturating_add(bundle.unk_def.len())
            .saturating_add(bundle.matrix_def.as_ref().map_or(0, String::len))
            .saturating_add(bundle.matrix_bin.as_ref().map_or(0, Vec::len))
            .saturating_add(bundle.dicrc.as_ref().map_or(0, String::len))
            .saturating_add(bundle.pos_id_def.as_ref().map_or(0, String::len));
        for csv in &bundle.lexicon_csvs {
            total_bytes = total_bytes.saturating_add(csv.len());
        }
        limits.validate_resource_len(total_bytes)?;

        let matrix = if let Some(ref bin) = bundle.matrix_bin {
            DenseConnectionMatrix::from_matrix_bin_bytes(bin)?
        } else if let Some(ref def) = bundle.matrix_def {
            DenseConnectionMatrix::from_matrix_def_str(def)?
        } else {
            return Err(SpacyError::InvalidInput(String::from(
                "StaticDictionaryBundle requires either matrix_bin or matrix_def",
            )));
        };

        let dicrc_params = match bundle.dicrc {
            Some(ref text) => parse_dicrc_map(text)?,
            None => BTreeMap::new(),
        };
        let space_penalties = match dicrc_params.get("left-space-penalty-factor") {
            Some(val) => LeftSpacePenaltyTable::parse_factor_str(val)?,
            None => LeftSpacePenaltyTable::empty(),
        };
        let max_grouping = match dicrc_params.get("max-grouping-size") {
            Some(val) => val.parse::<usize>().map_err(|_| {
                SpacyError::InvalidInput(format!("dicrc: invalid max-grouping-size '{val}'"))
            })?,
            None => DEFAULT_MAX_OOV_GROUPING_CHARS,
        };

        let pos_id_table = match bundle.pos_id_def {
            Some(ref text) => Some(PosIdTable::from_pos_id_def_str(text)?),
            None => None,
        };

        let char_table = CharCategoryTable::from_char_def_str(&bundle.char_def)?;
        let oov_provider = CharCategoryOovProvider::from_unk_def_str(
            char_table,
            &bundle.unk_def,
            pos_id_table.as_ref(),
        )?
        .with_max_grouping_chars(max_grouping);

        for tpl in oov_provider.templates() {
            if !matrix.is_valid_context(tpl.left_id, tpl.right_id) {
                return Err(SpacyError::InvalidInput(format!(
                    "unk.def template '{}' has context IDs (left={}, right={}) outside matrix (rsize={}, lsize={})",
                    tpl.tag,
                    tpl.left_id,
                    tpl.right_id,
                    matrix.rsize(),
                    matrix.lsize()
                )));
            }
        }

        let mut parsed_entries = Vec::new();
        for (csv_idx, csv_text) in bundle.lexicon_csvs.iter().enumerate() {
            parse_mecab_csv_into(
                csv_text,
                &format!("csv[{csv_idx}]"),
                &matrix,
                pos_id_table.as_ref(),
                &limits,
                &mut parsed_entries,
            )?;
        }

        let scorer = StaticMatrixScorer::from_dense_matrix(matrix)
            .with_left_space_penalties(space_penalties);

        Self::compile_from_parts(parsed_entries, oov_provider, scorer, pos_id_table, &limits)
    }

    /// Returns a new [`StaticLatticeDictionary`] with additional in-memory [`StaticLexiconEntry`] items merged in.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any entry has an empty surface, out-of-range
    /// connection IDs, or causes total entries to exceed `limits.max_lexicon_entries`.
    pub fn with_user_entries(
        &self,
        extra: &[StaticLexiconEntry],
        limits: &SegmenterLimits,
    ) -> Result<Self> {
        let mut combined: Vec<StaticLexiconEntry> = self.entries.iter().cloned().collect();
        let (lsize, rsize) = self.scorer.dims();
        for item in extra {
            if item.surface.is_empty() {
                return Err(SpacyError::InvalidInput(String::from(
                    "user lexicon entry surface must not be empty",
                )));
            }
            if item.left_id >= rsize || item.right_id >= lsize {
                return Err(SpacyError::InvalidInput(format!(
                    "user lexicon entry '{}' context IDs (left={}, right={}) exceed matrix (rsize={rsize}, lsize={lsize})",
                    item.surface, item.left_id, item.right_id
                )));
            }
            let next_len = combined.len() + 1;
            limits.validate_entry_count(next_len)?;
            combined.push(item.clone());
        }
        Self::compile_from_parts(
            combined,
            self.oov_provider.clone(),
            self.scorer.clone(),
            self.pos_id_table.clone(),
            limits,
        )
    }

    /// Returns a new [`StaticLatticeDictionary`] with additional MeCab / `mecab-ko` CSV lines merged in.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any CSV row is malformed, has out-of-bounds context
    /// IDs, or exceeds `limits`.
    pub fn with_user_csv_str(&self, csv_text: &str, limits: &SegmenterLimits) -> Result<Self> {
        limits.validate_resource_len(csv_text.len())?;
        let mut combined: Vec<StaticLexiconEntry> = self.entries.iter().cloned().collect();
        let (lsize, rsize) = self.scorer.dims();
        let dummy_matrix = DenseConnectionMatrix {
            lsize,
            rsize,
            costs: Arc::from([]),
        };
        parse_mecab_csv_into(
            csv_text,
            "user_csv",
            &dummy_matrix,
            self.pos_id_table.as_ref(),
            limits,
            &mut combined,
        )?;
        Self::compile_from_parts(
            combined,
            self.oov_provider.clone(),
            self.scorer.clone(),
            self.pos_id_table.clone(),
            limits,
        )
    }

    /// Loads additional user CSV entries from `path` via [`BoundedResourceLoader`] and returns an updated dictionary.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] on file read failure or [`SpacyError::InvalidInput`] on format/limit errors.
    pub fn with_user_csv_file(
        &self,
        path: impl AsRef<Path>,
        limits: SegmenterLimits,
    ) -> Result<Self> {
        let loader = BoundedResourceLoader::new(limits);
        let raw = loader.read_file_bytes(path.as_ref())?;
        let text = std::str::from_utf8(&raw).map_err(|e| {
            SpacyError::InvalidInput(format!(
                "{}: invalid UTF-8 in user CSV ({e})",
                path.as_ref().display()
            ))
        })?;
        self.with_user_csv_str(text, &limits)
    }

    fn compile_from_parts(
        mut entries: Vec<StaticLexiconEntry>,
        oov_provider: CharCategoryOovProvider,
        scorer: StaticMatrixScorer,
        pos_id_table: Option<PosIdTable>,
        limits: &SegmenterLimits,
    ) -> Result<Self> {
        limits.validate_entry_count(entries.len())?;

        // Sort deterministically by (surface, left_id, right_id, word_cost, pos_id, pos_tag, raw_feature).
        entries.sort_by(|a, b| {
            a.surface
                .cmp(&b.surface)
                .then_with(|| a.left_id.cmp(&b.left_id))
                .then_with(|| a.right_id.cmp(&b.right_id))
                .then_with(|| a.word_cost.cmp(&b.word_cost))
                .then_with(|| a.pos_id.cmp(&b.pos_id))
                .then_with(|| a.pos_tag.cmp(&b.pos_tag))
                .then_with(|| a.raw_feature.cmp(&b.raw_feature))
        });

        for (idx, entry) in entries.iter_mut().enumerate() {
            entry.canonical_id = u32::try_from(idx).unwrap_or(u32::MAX);
        }

        let mut postings: Vec<(u32, u16)> = Vec::new();
        let mut trie_keys: Vec<(&str, u32)> = Vec::new();
        let mut idx = 0usize;
        while idx < entries.len() {
            let surf = entries[idx].surface.as_ref();
            let start = idx;
            while idx < entries.len() && entries[idx].surface.as_ref() == surf {
                idx += 1;
            }
            let count = idx - start;
            let start_u32 = u32::try_from(start).map_err(|_| {
                SpacyError::InvalidInput(String::from("dictionary entry offset exceeded u32::MAX"))
            })?;
            let count_u16 = u16::try_from(count).map_err(|_| {
                SpacyError::InvalidInput(format!(
                    "homograph count ({count}) for '{surf}' exceeded u16::MAX"
                ))
            })?;
            let posting_id = u32::try_from(postings.len()).map_err(|_| {
                SpacyError::InvalidInput(String::from("posting table exceeded u32::MAX"))
            })?;
            postings.push((start_u32, count_u16));
            trie_keys.push((surf, posting_id));
        }

        let trie = SafeDoubleArrayTrie::from_sorted_entries(&trie_keys)?;
        Ok(Self {
            trie,
            postings: Arc::from(postings),
            entries: Arc::from(entries),
            oov_provider,
            scorer,
            pos_id_table,
        })
    }

    /// Borrows the compiled [`SafeDoubleArrayTrie`].
    #[must_use]
    pub const fn trie(&self) -> &SafeDoubleArrayTrie {
        &self.trie
    }

    /// Returns all compiled [`StaticLexiconEntry`] records.
    #[must_use]
    pub fn entries(&self) -> &[StaticLexiconEntry] {
        &self.entries
    }

    /// Borrows the [`CharCategoryOovProvider`].
    #[must_use]
    pub const fn oov_provider(&self) -> &CharCategoryOovProvider {
        &self.oov_provider
    }

    /// Borrows the configured [`StaticMatrixScorer`].
    #[must_use]
    pub const fn scorer(&self) -> &StaticMatrixScorer {
        &self.scorer
    }

    /// Overrides the [`StaticMatrixScorer`] (for example to adjust `(w_conn, w_morph)` weights).
    #[must_use]
    pub fn with_scorer(mut self, scorer: StaticMatrixScorer) -> Self {
        self.scorer = scorer;
        self
    }

    /// Looks up all homograph [`StaticLexiconEntry`] records for a trie `posting_id`.
    #[must_use]
    pub fn entries_for_posting(&self, posting_id: u32) -> &[StaticLexiconEntry] {
        let Some(&(start, count)) = self.postings.get(posting_id as usize) else {
            return &[];
        };
        let s = start as usize;
        let e = s.saturating_add(usize::from(count));
        self.entries.get(s..e).unwrap_or(&[])
    }

    /// Constructs a bounded, whitespace-skipping [`MorphLattice`] over `text`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if candidate generation exceeds
    /// `limits.max_lattice_edges_per_chunk`.
    pub fn build_lattice(&self, text: &str, limits: &SegmenterLimits) -> Result<MorphLattice> {
        let mut lattice = MorphLattice::new(text.len(), 0, 0);
        if text.is_empty() {
            return Ok(lattice);
        }

        let char_table = self.oov_provider.char_table();
        let mut visited_targets: BTreeSet<(usize, usize, bool)> = BTreeSet::new();
        let mut oov_buf: Vec<OovCandidate> = Vec::new();
        let oov_base_id = u32::try_from(self.entries.len()).unwrap_or(u32::MAX / 2);

        for pos in 0..text.len() {
            if !text.is_char_boundary(pos) {
                continue;
            }
            if pos > 0 && lattice.nodes_ending_at(pos).is_empty() {
                continue;
            }

            // Skip any run of whitespace characters while recording whether whitespace intervened.
            let mut target_start = pos;
            let mut had_space = false;
            for (rel, ch) in text[pos..].char_indices() {
                if char_table.is_space_char(ch) {
                    had_space = true;
                    target_start = pos + rel + ch.len_utf8();
                } else {
                    target_start = pos + rel;
                    break;
                }
            }

            if target_start >= text.len() {
                lattice.register_trailing_space_bridge(pos);
                continue;
            }

            if !visited_targets.insert((pos, target_start, had_space)) {
                continue;
            }

            let mut has_dict_match = false;
            for m in self.trie.prefix_matches_at(text, target_start) {
                // Reject dictionary entries that happen to contain trailing space chars.
                has_dict_match = true;
                for entry in self.entries_for_posting(m.value) {
                    let mut node = LatticeNode::new(
                        target_start..m.end_byte,
                        entry.left_id,
                        entry.right_id,
                        i64::from(entry.word_cost),
                        "STATIC_DICT",
                    )
                    .with_pos_id(entry.pos_id)
                    .with_canonical_id(entry.canonical_id)
                    .with_space_bridge(pos, had_space)
                    .with_tag(entry.pos_tag.as_ref())
                    .with_sub_parts(Arc::clone(&entry.sub_parts));
                    if let Some(ref lem) = entry.lemma {
                        node = node.with_lemma(lem.as_ref());
                    }
                    if let Some(upos) = entry.upos {
                        node = node.with_upos(upos);
                    }
                    lattice.insert_node(node, limits)?;
                }
            }

            oov_buf.clear();
            self.oov_provider
                .generate_at(text, target_start, has_dict_match, &mut oov_buf);
            for (oov_ord, cand) in oov_buf.iter().enumerate() {
                let node = if let Some(tpl) = self.oov_provider.templates().get(cand.template_index)
                {
                    let cid = oov_base_id
                        .saturating_add(u32::try_from(cand.template_index).unwrap_or(0))
                        .saturating_add(u32::try_from(oov_ord).unwrap_or(0));
                    LatticeNode::new(
                        target_start..cand.end_byte,
                        tpl.left_id,
                        tpl.right_id,
                        i64::from(tpl.word_cost),
                        "CHAR_OOV",
                    )
                    .with_pos_id(tpl.pos_id)
                    .with_canonical_id(cid)
                    .with_space_bridge(pos, had_space)
                    .with_tag(tpl.tag.as_ref())
                    .with_unknown(true)
                } else {
                    LatticeNode::new(target_start..cand.end_byte, 0, 0, 10_000, "FALLBACK_OOV")
                        .with_canonical_id(u32::MAX)
                        .with_space_bridge(pos, had_space)
                        .with_unknown(true)
                };
                lattice.insert_node(node, limits)?;
            }
        }

        Ok(lattice)
    }

    /// Builds and solves the lattice over `text` using [`Self::scorer`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if lattice construction exceeds `limits` or no valid
    /// path reaches EOS.
    pub fn analyze(&self, text: &str, limits: &SegmenterLimits) -> Result<Vec<LatticeNode>> {
        let lattice = self.build_lattice(text, limits)?;
        lattice.solve(&self.scorer)
    }
}

fn read_bounded_utf8(
    loader: &BoundedResourceLoader,
    limits: &SegmenterLimits,
    cumulative_bytes: &mut usize,
    path: &Path,
) -> Result<String> {
    let bytes = loader.read_file_bytes(path)?;
    *cumulative_bytes = cumulative_bytes.saturating_add(bytes.len());
    limits.validate_resource_len(*cumulative_bytes)?;
    std::str::from_utf8(&bytes)
        .map(String::from)
        .map_err(|e| SpacyError::InvalidInput(format!("{}: invalid UTF-8 ({e})", path.display())))
}

fn parse_mecab_csv_into(
    csv_text: &str,
    source_label: &str,
    matrix: &DenseConnectionMatrix,
    pos_id_table: Option<&PosIdTable>,
    limits: &SegmenterLimits,
    out: &mut Vec<StaticLexiconEntry>,
) -> Result<()> {
    for (idx, raw_line) in csv_text.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim_end_matches(['\r', '\n']);
        if trimmed.trim().is_empty() {
            continue;
        }
        let (surface, left_id, right_id, word_cost, raw_feature) =
            split_mecab_five_fields(trimmed, source_label, line_no)?;
        if surface.is_empty() {
            continue;
        }
        if !matrix.is_valid_context(left_id, right_id) {
            return Err(SpacyError::InvalidInput(format!(
                "{source_label}:{line_no}: context IDs (left={left_id}, right={right_id}) out of bounds for matrix (rsize={}, lsize={})",
                matrix.rsize(),
                matrix.lsize()
            )));
        }

        let next_count = out.len() + 1;
        limits.validate_entry_count(next_count)?;

        let feat_cols = parse_csv_fields(&raw_feature)?;
        let pos_tag = feat_cols
            .first()
            .map_or("*", String::as_str)
            .trim()
            .to_string();
        let pos_id = pos_id_table
            .and_then(|t| t.resolve(&feat_cols))
            .unwrap_or(0);

        // Parse mecab-ko-dic 8-feature (12 total CSV column) `expression` field (`feat_cols[7]`),
        // e.g. `알리/VV/*+어/EC/*` or `새롭/VA/*+ㄴ/ETM/*`.
        let (lemma, sub_parts) = if let Some(expr) = feat_cols.get(7) {
            parse_mecab_ko_expression(expr.trim(), &surface)
        } else {
            (None, Arc::from([]))
        };

        out.push(StaticLexiconEntry {
            surface: surface.into_boxed_str(),
            left_id,
            right_id,
            word_cost,
            pos_id,
            canonical_id: 0,
            pos_tag: pos_tag.into_boxed_str(),
            lemma,
            upos: None,
            sub_parts,
            raw_feature: raw_feature.into_boxed_str(),
        });
    }
    Ok(())
}

fn parse_mecab_ko_expression(
    expr: &str,
    surface: &str,
) -> (Option<Box<str>>, Arc<[LatticeSubPart]>) {
    if expr.is_empty() || expr == "*" {
        return (Some(surface.into()), Arc::from([]));
    }
    let mut parts = Vec::new();
    for seg in expr.split('+') {
        let seg = seg.trim();
        if seg.is_empty() {
            continue;
        }
        let mut slash = seg.splitn(3, '/');
        let form = slash.next().unwrap_or("").trim();
        let tag = slash.next().unwrap_or("*").trim();
        let sem = slash
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "*");
        if !form.is_empty() {
            let mut sub = LatticeSubPart::new(form, tag);
            if let Some(sc) = sem {
                sub = sub.with_semantic_class(sc);
            }
            parts.push(sub);
        }
    }
    let lemma = parts
        .first()
        .map(|first| first.form.clone())
        .or_else(|| Some(surface.into()));
    (lemma, Arc::from(parts))
}

// ---------------------------------------------------------------------------
// Fixed-Point `i64` HeuristicProfileScorer (`PROFILE_SCORE_SCALE = 10,000`)
// ---------------------------------------------------------------------------

/// Part-of-speech inventory matching Open Korean Text's `KoreanPos.Enumeration` ordinal IDs (`0..=27`).
///
/// Exact ordinal preservation ensures `posTieBreaker` (`sum(pos.id)`) reproduces `ParsedChunk`
/// tie-breaking deterministically using pure integers.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OktPos {
    /// Lexical noun (`id = 0`).
    Noun = 0,
    /// Inflected or bare verb stem (`id = 1`).
    Verb = 1,
    /// Inflected or bare adjective stem (`id = 2`).
    Adjective = 2,
    /// Adverb (`id = 3`).
    Adverb = 3,
    /// Determiner (`id = 4`).
    Determiner = 4,
    /// Exclamation / interjection (`id = 5`).
    Exclamation = 5,
    /// Postpositional particle (`id = 6`).
    Josa = 6,
    /// Final verbal ending (`id = 7`).
    Eomi = 7,
    /// Pre-final verbal ending (`id = 8`).
    PreEomi = 8,
    /// Conjunction (`id = 9`).
    Conjunction = 9,
    /// Prenominal modifier prefix (`id = 10`).
    Modifier = 10,
    /// Verbal prefix (`id = 11`).
    VerbPrefix = 11,
    /// Nominal derivational suffix (`id = 12`).
    Suffix = 12,
    /// Unclassified unknown token (`id = 13`).
    Unknown = 13,
    /// Coarse Korean chunk (`id = 14`).
    Korean = 14,
    /// Non-Korean foreign script chunk (`id = 15`).
    Foreign = 15,
    /// Numeric / unit chunk (`id = 16`).
    Number = 16,
    /// Standalone Hangul Jamo emotion particle (`id = 17`).
    KoreanParticle = 17,
    /// Latin alphabetic chunk (`id = 18`).
    Alpha = 18,
    /// Punctuation chunk (`id = 19`).
    Punctuation = 19,
    /// `#hashtag` chunk (`id = 20`).
    Hashtag = 20,
    /// `@mention` chunk (`id = 21`).
    ScreenName = 21,
    /// Email address chunk (`id = 22`).
    Email = 22,
    /// URL chunk (`id = 23`).
    Url = 23,
    /// `$cashtag` chunk (`id = 24`).
    CashTag = 24,
    /// Whitespace chunk (`id = 25`).
    Space = 25,
    /// Miscellaneous functional token (`id = 26`).
    Others = 26,
    /// Proper noun (`id = 27`).
    ProperNoun = 27,
}

impl OktPos {
    /// Returns the zero-based `KoreanPos.Enumeration` ordinal (`0..=27`).
    #[must_use]
    pub const fn ordinal(self) -> u16 {
        self as u16
    }

    /// Maps an [`OktPos`] shortcut character (`'N'`, `'V'`, `'J'`, `'j'`, `'e'`, `'r'`, etc.) to its variant.
    #[must_use]
    pub const fn from_shortcut(ch: char) -> Option<Self> {
        match ch {
            'N' => Some(Self::Noun),
            'V' => Some(Self::Verb),
            'J' => Some(Self::Adjective),
            'A' => Some(Self::Adverb),
            'D' => Some(Self::Determiner),
            'E' => Some(Self::Exclamation),
            'C' => Some(Self::Conjunction),
            'j' => Some(Self::Josa),
            'e' => Some(Self::Eomi),
            'r' => Some(Self::PreEomi),
            'm' => Some(Self::Modifier),
            'v' => Some(Self::VerbPrefix),
            's' => Some(Self::Suffix),
            'a' => Some(Self::Alpha),
            'n' => Some(Self::Number),
            'o' => Some(Self::Others),
            _ => None,
        }
    }

    /// Returns `true` if this tag belongs to `ParsedChunk.suffixes` (`{Suffix, Eomi, Josa, PreEomi}`).
    #[must_use]
    pub const fn is_functional_suffix(self) -> bool {
        matches!(self, Self::Suffix | Self::Eomi | Self::Josa | Self::PreEomi)
    }
}

/// Fixed-point `i64` profile weights scaled by [`PROFILE_SCORE_SCALE`] (`10,000 == 1.0`).
///
/// Lower total score indicates a better parse, matching Open Korean Text's `TokenizerProfile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProfileWeights {
    /// Weight per emitted token (`0.18 -> 1,800`).
    pub token_count: i64,
    /// Weight per unknown token (`0.30 -> 3,000`).
    pub unknown: i64,
    /// Weight per completed syntactic phrase (`0.30 -> 3,000`).
    pub word_count: i64,
    /// Weight on linear average `(1 - entity_freq)` (`0.20 -> 2,000`).
    pub freq: i64,
    /// Weight per unknown character (`0.50 -> 5,000`).
    pub unknown_coverage: i64,
    /// Penalty when chunk requires more than 1 token (`0.50 -> 5,000`).
    pub exact_match: i64,
    /// Penalty when parse contains any non-noun token (`0.10 -> 1,000`).
    pub all_noun: i64,
    /// Penalty per `OktPos::Unknown` token (`10.0 -> 100,000`).
    pub unknown_pos_count: i64,
    /// Bonus/penalty per `OktPos::Determiner` token (`-0.01 -> -100`).
    pub determiner_pos_count: i64,
    /// Penalty per `OktPos::Exclamation` token (`0.01 -> 100`).
    pub exclamation_pos_count: i64,
    /// Penalty when chunk starts with a functional suffix (`0.20 -> 2,000`).
    pub initial_post_position: i64,
    /// Penalty when parse is not a `Noun/ProperNoun/VerbPrefix + 하/해-Verb` pattern (`0.30 -> 3,000`).
    pub ha_verb: i64,
    /// Penalty when 2-token parse is not `[Noun|ProperNoun, Josa]` (`0.60 -> 6,000`).
    pub preferred_pattern: i64,
    /// Penalty per non-suffix token violating an explicit space guide (`3.0 -> 30,000`).
    pub space_guide_penalty: i64,
    /// Penalty when an adjacent `(Noun, Josa)` pair violates Hangul coda harmony (`3.0 -> 30,000`).
    pub josa_unmatched_penalty: i64,
}

impl Default for ProfileWeights {
    fn default() -> Self {
        Self::default_okt()
    }
}

impl ProfileWeights {
    /// Returns the canonical Open Korean Text `TokenizerProfile.defaultProfile` scaled by `10,000`.
    #[must_use]
    pub const fn default_okt() -> Self {
        Self {
            token_count: 1_800,
            unknown: 3_000,
            word_count: 3_000,
            freq: 2_000,
            unknown_coverage: 5_000,
            exact_match: 5_000,
            all_noun: 1_000,
            unknown_pos_count: 100_000,
            determiner_pos_count: -100,
            exclamation_pos_count: 100,
            initial_post_position: 2_000,
            ha_verb: 3_000,
            preferred_pattern: 6_000,
            space_guide_penalty: 30_000,
            josa_unmatched_penalty: 30_000,
        }
    }
}

/// Candidate token evaluated by [`HeuristicProfileScorer`] during Korean profile DP search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileCandidateToken {
    /// Token surface slice within the normalized Korean chunk.
    pub surface: Box<str>,
    /// Half-open UTF-8 byte span within the normalized Korean chunk.
    pub byte_span: Range<usize>,
    /// Character (Unicode scalar) start offset used for space-guide checks.
    pub char_offset: usize,
    /// Character (Unicode scalar) length of `surface`.
    pub char_len: usize,
    /// Assigned [`OktPos`] category.
    pub pos: OktPos,
    /// Whether this token is an out-of-vocabulary noun.
    pub is_unknown: bool,
    /// Entity frequency in basis points (`0..=10,000`, corresponding to `0.0000..=1.0000`).
    pub entity_freq_bp: u16,
    /// Canonical deterministic tie-break ID.
    pub canonical_id: u32,
}

impl ProfileCandidateToken {
    /// Creates a [`ProfileCandidateToken`] inferring `char_len` from `surface`.
    #[must_use]
    pub fn new(
        surface: impl Into<Box<str>>,
        byte_span: Range<usize>,
        char_offset: usize,
        pos: OktPos,
    ) -> Self {
        let surf: Box<str> = surface.into();
        let char_len = surf.chars().count();
        Self {
            surface: surf,
            byte_span,
            char_offset,
            char_len,
            pos,
            is_unknown: false,
            entity_freq_bp: 0,
            canonical_id: u32::from(pos.ordinal()),
        }
    }

    /// Marks whether this candidate is an unknown OOV noun.
    #[must_use]
    pub const fn with_unknown(mut self, is_unknown: bool) -> Self {
        self.is_unknown = is_unknown;
        self
    }

    /// Sets the `entity-freq` score in basis points (`0..=10,000`).
    #[must_use]
    pub const fn with_entity_freq_bp(mut self, entity_freq_bp: u16) -> Self {
        self.entity_freq_bp = if entity_freq_bp > 10_000 {
            10_000
        } else {
            entity_freq_bp
        };
        self
    }

    /// Sets the deterministic tie-break identifier.
    #[must_use]
    pub const fn with_canonical_id(mut self, canonical_id: u32) -> Self {
        self.canonical_id = canonical_id;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PosAutomatonState {
    pos: OktPos,
    self_loop: bool,
    next_states: Vec<usize>,
    ending: Option<OktPos>,
}

/// Flat-arena finite-state automaton compiled from Open Korean Text's `KoreanPos.buildTrie` rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PosSequenceAutomaton {
    states: Arc<[PosAutomatonState]>,
    roots: Arc<[usize]>,
}

impl PosSequenceAutomaton {
    /// Compiles the seven canonical Open Korean Text `SequenceDefinition` rules.
    #[must_use]
    pub fn default_okt() -> Self {
        const RULES: &[(&str, OktPos)] = &[
            ("D0m*N1s0j0", OktPos::Noun),
            ("v*V1r*e0", OktPos::Verb),
            ("v*J1r*e0", OktPos::Adjective),
            ("A1", OktPos::Adverb),
            ("C1", OktPos::Conjunction),
            ("E+", OktPos::Exclamation),
            ("j1", OktPos::Josa),
        ];
        // INVARIANT: All seven static Okt rule strings use valid `(shortcut, quantifier)` pairs.
        Self::compile(RULES).expect("canonical Okt SequenceDefinition rules are valid")
    }

    /// Compiles `(pattern, ending_pos)` pairs where `pattern` consists of `(shortcut_char, quantifier_char)`
    /// pairs (`'0'` optional, `'1'` required, `'*'` optional repeatable, `'+'` required repeatable).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any pattern has odd byte/char length, an unknown
    /// POS shortcut, or an unsupported quantifier.
    pub fn compile(rules: &[(&str, OktPos)]) -> Result<Self> {
        let mut states = Vec::new();
        let mut roots = Vec::new();
        for &(pat, ending_pos) in rules {
            let chars: Vec<char> = pat.chars().collect();
            if chars.is_empty() || !chars.len().is_multiple_of(2) {
                return Err(SpacyError::InvalidInput(format!(
                    "POS sequence pattern '{pat}' must contain non-empty (pos, quantifier) pairs"
                )));
            }
            let entry_roots = build_pos_automaton_branch(&chars, ending_pos, &mut states)?;
            roots.extend(entry_roots);
        }
        Ok(Self {
            states: Arc::from(states),
            roots: Arc::from(roots),
        })
    }

    /// Returns the root state indices entering a new syntactic word.
    #[must_use]
    pub fn roots(&self) -> &[usize] {
        &self.roots
    }

    /// Returns the required [`OktPos`] for `state_idx`.
    #[must_use]
    pub fn state_pos(&self, state_idx: usize) -> Option<OktPos> {
        self.states.get(state_idx).map(|s| s.pos)
    }

    /// Returns the ending phrase category if `state_idx` can terminate a syntactic phrase.
    #[must_use]
    pub fn state_ending(&self, state_idx: usize) -> Option<OktPos> {
        self.states.get(state_idx).and_then(|s| s.ending)
    }

    /// Appends successor state indices reachable right after consuming `state_idx`.
    pub fn push_next_states(&self, state_idx: usize, out: &mut Vec<usize>) {
        if let Some(st) = self.states.get(state_idx) {
            if st.self_loop {
                out.push(state_idx);
            }
            out.extend_from_slice(&st.next_states);
        }
    }
}

fn build_pos_automaton_branch(
    chars: &[char],
    ending_pos: OktPos,
    arena: &mut Vec<PosAutomatonState>,
) -> Result<Vec<usize>> {
    if chars.len() < 2 {
        return Ok(Vec::new());
    }
    let Some(pos) = OktPos::from_shortcut(chars[0]) else {
        return Err(SpacyError::InvalidInput(format!(
            "unknown OktPos shortcut '{}'",
            chars[0]
        )));
    };
    let quant = chars[1];
    let rest = &chars[2..];

    let is_rest_all_optional = rest
        .chunks_exact(2)
        .all(|pair| pair[1] != '+' && pair[1] != '1');
    let ending = if rest.is_empty() || is_rest_all_optional {
        Some(ending_pos)
    } else {
        None
    };

    let tail_entries = build_pos_automaton_branch(rest, ending_pos, arena)?;
    match quant {
        '+' => {
            let idx = arena.len();
            arena.push(PosAutomatonState {
                pos,
                self_loop: true,
                next_states: tail_entries,
                ending,
            });
            Ok(vec![idx])
        }
        '*' => {
            let idx = arena.len();
            arena.push(PosAutomatonState {
                pos,
                self_loop: true,
                next_states: tail_entries.clone(),
                ending,
            });
            let mut out = vec![idx];
            out.extend(tail_entries);
            Ok(out)
        }
        '1' => {
            let idx = arena.len();
            arena.push(PosAutomatonState {
                pos,
                self_loop: false,
                next_states: tail_entries,
                ending,
            });
            Ok(vec![idx])
        }
        '0' => {
            let idx = arena.len();
            arena.push(PosAutomatonState {
                pos,
                self_loop: false,
                next_states: tail_entries.clone(),
                ending,
            });
            let mut out = vec![idx];
            out.extend(tail_entries);
            Ok(out)
        }
        other => Err(SpacyError::InvalidInput(format!(
            "unsupported POS sequence quantifier '{other}' (expected '0', '1', '*', or '+')"
        ))),
    }
}

/// Candidate supplier callback interface used by [`HeuristicProfileScorer::solve_chunk`].
pub trait LatticeCandidateProvider {
    /// Returns `true` if `surface` exists in the dictionary for `pos`.
    fn contains_pos(&self, pos: OktPos, surface: &str) -> bool;

    /// Builds a [`ProfileCandidateToken`] for `surface` (`byte_span`, `char_offset`) with `pos`.
    ///
    /// For `OktPos::Noun` substrings absent from the noun dictionary, implementations classify
    /// whether the slice is a valid name/numeral (`is_unknown = false`) or an unknown noun
    /// (`is_unknown = true`) and attach its `entity_freq_bp` (`0..=10,000`).
    fn build_token(
        &self,
        surface: &str,
        byte_span: Range<usize>,
        char_offset: usize,
        pos: OktPos,
    ) -> ProfileCandidateToken;

    /// Populates whole-chunk exact dictionary matches (`KoreanTokenizer.findDirectMatch`), if any.
    fn direct_matches(&self, _chunk: &str, _out: &mut Vec<ProfileCandidateToken>) {}
}

/// Rule-based fixed-point `i64` heuristic scorer (`PROFILE_SCORE_SCALE = 10,000`) requiring no
/// external parameter matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeuristicProfileScorer {
    /// Fixed integer transition penalty added across every morpheme boundary when used via [`LatticeScorer`].
    pub default_transition_penalty: i64,
    /// Fixed-point `10,000`-scaled Open Korean Text 15-feature profile weights.
    pub profile: ProfileWeights,
    /// Maximum character lookback window during chunk dynamic programming (`Okt` default `8`).
    pub max_trace_back: usize,
    /// Maximum candidate parses retained per character end state (`Okt` default `5`).
    pub top_n_per_state: usize,
}

impl Default for HeuristicProfileScorer {
    fn default() -> Self {
        Self::new(100)
    }
}

impl HeuristicProfileScorer {
    /// Creates a [`HeuristicProfileScorer`] with `default_transition_penalty` and default Okt profile weights.
    #[must_use]
    pub const fn new(default_transition_penalty: i64) -> Self {
        Self {
            default_transition_penalty,
            profile: ProfileWeights::default_okt(),
            max_trace_back: 8,
            top_n_per_state: 5,
        }
    }

    /// Creates a [`HeuristicProfileScorer`] configured with explicit [`ProfileWeights`].
    #[must_use]
    pub const fn with_profile(profile: ProfileWeights) -> Self {
        Self {
            default_transition_penalty: 100,
            profile,
            max_trace_back: 8,
            top_n_per_state: 5,
        }
    }

    /// Overrides `max_trace_back` and `top_n_per_state` pruning bounds.
    #[must_use]
    pub const fn with_beam_limits(mut self, max_trace_back: usize, top_n_per_state: usize) -> Self {
        self.max_trace_back = if max_trace_back == 0 {
            1
        } else {
            max_trace_back
        };
        self.top_n_per_state = if top_n_per_state == 0 {
            1
        } else {
            top_n_per_state
        };
        self
    }

    /// Computes the `10,000`-scaled fixed-point `i64` score of `tokens` (`words` completed phrases)
    /// without floating-point operations, reproducing `ParsedChunk.score`.
    #[must_use]
    pub fn score_tokens(
        &self,
        tokens: &[ProfileCandidateToken],
        words: usize,
        space_guide: &[usize],
    ) -> i64 {
        if tokens.is_empty() {
            return (words as i64).saturating_mul(self.profile.word_count);
        }

        let token_count = tokens.len() as i64;
        let unknown_count = tokens.iter().filter(|t| t.is_unknown).count() as i64;
        let unknown_coverage: i64 = tokens
            .iter()
            .filter(|t| t.is_unknown)
            .map(|t| t.char_len as i64)
            .sum();

        // Linear arithmetic mean: `(sum_{t} (Noun/ProperNoun ? (10000 - bp) : 10000)) / tokens.len()`,
        // multiplied by `self.profile.freq` (scaled by 10,000) and divided back by `10,000`.
        let sum_unfreq_bp: i128 = tokens
            .iter()
            .map(|t| {
                if matches!(t.pos, OktPos::Noun | OktPos::ProperNoun) {
                    i128::from(10_000_u16.saturating_sub(t.entity_freq_bp.min(10_000)))
                } else {
                    10_000_i128
                }
            })
            .sum();
        let denom = 10_000_i128 * (tokens.len() as i128);
        let numer = sum_unfreq_bp * i128::from(self.profile.freq);
        let freq_term = div_round_nearest_i128(numer, denom);

        let unknown_pos_count = tokens.iter().filter(|t| t.pos == OktPos::Unknown).count() as i64;
        let is_exact_match: i64 = if tokens.len() == 1 { 0 } else { 1 };
        let is_all_nouns: i64 = if tokens
            .iter()
            .any(|t| !matches!(t.pos, OktPos::Noun | OktPos::ProperNoun))
        {
            1
        } else {
            0
        };
        let is_preferred_pattern: i64 = if tokens.len() == 2
            && matches!(tokens[0].pos, OktPos::Noun | OktPos::ProperNoun)
            && tokens[1].pos == OktPos::Josa
        {
            0
        } else {
            1
        };
        let determiner_count = tokens
            .iter()
            .filter(|t| t.pos == OktPos::Determiner)
            .count() as i64;
        let exclamation_count = tokens
            .iter()
            .filter(|t| t.pos == OktPos::Exclamation)
            .count() as i64;
        let is_initial_post_position: i64 = if tokens[0].pos.is_functional_suffix() {
            1
        } else {
            0
        };
        let is_noun_ha: i64 = if tokens.len() >= 2
            && matches!(
                tokens[0].pos,
                OktPos::Noun | OktPos::ProperNoun | OktPos::VerbPrefix
            )
            && tokens[1].pos == OktPos::Verb
            && (tokens[1].surface.starts_with('하') || tokens[1].surface.starts_with('해'))
        {
            0
        } else {
            1
        };
        let space_out_of_guide: i64 = if space_guide.is_empty() {
            0
        } else {
            tokens
                .iter()
                .filter(|t| !t.pos.is_functional_suffix())
                .filter(|t| !space_guide.contains(&t.char_offset))
                .count() as i64
        };
        let josa_mismatched: i64 = if has_josa_coda_mismatch(tokens) { 1 } else { 0 };

        let mut acc: i128 = 0;
        acc += i128::from(token_count) * i128::from(self.profile.token_count);
        acc += i128::from(unknown_count) * i128::from(self.profile.unknown);
        acc += (words as i128) * i128::from(self.profile.word_count);
        acc += i128::from(unknown_coverage) * i128::from(self.profile.unknown_coverage);
        acc += freq_term;
        acc += i128::from(unknown_pos_count) * i128::from(self.profile.unknown_pos_count);
        acc += i128::from(is_exact_match) * i128::from(self.profile.exact_match);
        acc += i128::from(is_all_nouns) * i128::from(self.profile.all_noun);
        acc += i128::from(is_preferred_pattern) * i128::from(self.profile.preferred_pattern);
        acc += i128::from(determiner_count) * i128::from(self.profile.determiner_pos_count);
        acc += i128::from(exclamation_count) * i128::from(self.profile.exclamation_pos_count);
        acc +=
            i128::from(is_initial_post_position) * i128::from(self.profile.initial_post_position);
        acc += i128::from(is_noun_ha) * i128::from(self.profile.ha_verb);
        acc += i128::from(space_out_of_guide) * i128::from(self.profile.space_guide_penalty);
        acc += i128::from(josa_mismatched) * i128::from(self.profile.josa_unmatched_penalty);

        clamp_i128_to_i64(acc)
    }

    /// Computes Open Korean Text's `ParsedChunk.posTieBreaker` (`sum(token.pos.ordinal())`).
    #[must_use]
    pub fn pos_tie_breaker(tokens: &[ProfileCandidateToken]) -> u32 {
        tokens.iter().map(|t| u32::from(t.pos.ordinal())).sum()
    }

    /// Runs bounded dynamic-programming parse search over a Korean chunk using `automaton`,
    /// `provider`, and `limits`, returning the best token sequence.
    ///
    /// Applies deterministic total-order ranking `(score, pos_tie_breaker, token_count,
    /// last_token_start_byte, last_canonical_id)` at every state and gives `findDirectMatch`
    /// precedence when available, matching `KoreanTokenizer.findTopCandidates`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if candidate transitions exceed
    /// `limits.max_lattice_edges_per_chunk`.
    pub fn solve_chunk(
        &self,
        chunk: &str,
        automaton: &PosSequenceAutomaton,
        provider: &dyn LatticeCandidateProvider,
        space_guide: &[usize],
        limits: &SegmenterLimits,
    ) -> Result<Vec<ProfileCandidateToken>> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }

        let mut direct = Vec::new();
        provider.direct_matches(chunk, &mut direct);
        if let Some(first_direct) = direct.into_iter().next() {
            return Ok(vec![first_direct]);
        }

        let mut char_bounds: Vec<usize> = chunk.char_indices().map(|(i, _)| i).collect();
        char_bounds.push(chunk.len());
        let char_len = char_bounds.len() - 1;

        #[derive(Clone)]
        struct CandidateState {
            tokens: Vec<ProfileCandidateToken>,
            words: usize,
            score: i64,
            pos_tie: u32,
            cur_states: Vec<usize>,
            ending: Option<OktPos>,
        }

        let mut solutions: Vec<Vec<CandidateState>> = vec![Vec::new(); char_len + 1];
        solutions[0].push(CandidateState {
            tokens: Vec::new(),
            words: 1,
            score: 0,
            pos_tie: 0,
            cur_states: automaton.roots().to_vec(),
            ending: None,
        });

        let mut evaluated_edges = 0usize;

        for end in 1..=char_len {
            let min_start = end.saturating_sub(self.max_trace_back);
            let mut end_candidates: Vec<CandidateState> = Vec::new();

            for start in (min_start..end).rev() {
                let slice_bytes = char_bounds[start]..char_bounds[end];
                let word = &chunk[slice_bytes.clone()];

                for sol in &solutions[start] {
                    let mut possible: Vec<(usize, usize)> =
                        Vec::with_capacity(sol.cur_states.len() + automaton.roots().len());
                    for &st in &sol.cur_states {
                        possible.push((st, 0));
                    }
                    if sol.ending.is_some() {
                        for &rt in automaton.roots() {
                            possible.push((rt, 1));
                        }
                    }

                    for (state_idx, add_words) in possible {
                        let Some(req_pos) = automaton.state_pos(state_idx) else {
                            continue;
                        };
                        if req_pos != OktPos::Noun && !provider.contains_pos(req_pos, word) {
                            continue;
                        }

                        evaluated_edges = evaluated_edges.saturating_add(1);
                        limits.validate_lattice_edges(evaluated_edges)?;

                        let tok = provider.build_token(word, slice_bytes.clone(), start, req_pos);
                        let mut next_tokens = Vec::with_capacity(sol.tokens.len() + 1);
                        next_tokens.extend_from_slice(&sol.tokens);
                        next_tokens.push(tok);

                        let next_words = sol.words.saturating_add(add_words);
                        let score = self.score_tokens(&next_tokens, next_words, space_guide);
                        let pos_tie = Self::pos_tie_breaker(&next_tokens);

                        let mut next_states = Vec::new();
                        automaton.push_next_states(state_idx, &mut next_states);

                        end_candidates.push(CandidateState {
                            tokens: next_tokens,
                            words: next_words,
                            score,
                            pos_tie,
                            cur_states: next_states,
                            ending: automaton.state_ending(state_idx),
                        });
                    }
                }
            }

            end_candidates.sort_by(|a, b| {
                let a_last = a.tokens.last();
                let b_last = b.tokens.last();
                a.score
                    .cmp(&b.score)
                    .then_with(|| a.pos_tie.cmp(&b.pos_tie))
                    .then_with(|| a.tokens.len().cmp(&b.tokens.len()))
                    .then_with(|| {
                        a_last
                            .map_or(0, |t| t.byte_span.start)
                            .cmp(&b_last.map_or(0, |t| t.byte_span.start))
                    })
                    .then_with(|| {
                        a_last
                            .map_or(0, |t| t.canonical_id)
                            .cmp(&b_last.map_or(0, |t| t.canonical_id))
                    })
            });
            end_candidates.truncate(self.top_n_per_state);
            solutions[end] = end_candidates;
        }

        if let Some(best) = solutions[char_len].first() {
            Ok(best.tokens.clone())
        } else {
            Ok(vec![
                ProfileCandidateToken::new(chunk, 0..chunk.len(), 0, OktPos::Noun)
                    .with_unknown(true),
            ])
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

/// Checks Open Korean Text's `ParsedChunk.josaMismatched` Hangul coda harmony rule across adjacent `(Noun, Josa)` pairs.
#[must_use]
pub fn has_josa_coda_mismatch(tokens: &[ProfileCandidateToken]) -> bool {
    for pair in tokens.windows(2) {
        if pair[0].pos == OktPos::Noun && pair[1].pos == OktPos::Josa {
            let Some(last_noun_ch) = pair[0].surface.chars().next_back() else {
                continue;
            };
            let Some(first_josa_ch) = pair[1].surface.chars().next() else {
                continue;
            };
            let josa = pair[1].surface.as_ref();
            if let Some(coda_idx) = hangul_coda_index(last_noun_ch) {
                if coda_idx > 0 {
                    if (coda_idx != HANGUL_RIEUL_CODA_INDEX && first_josa_ch == '로')
                        || matches!(josa, "는" | "를" | "다")
                    {
                        return true;
                    }
                } else if first_josa_ch == '으' || matches!(josa, "은" | "을" | "이") {
                    return true;
                }
            }
        }
    }
    false
}

fn hangul_coda_index(ch: char) -> Option<u32> {
    let cp = u32::from(ch);
    if (HANGUL_SYLLABLE_BASE..=HANGUL_SYLLABLE_LAST).contains(&cp) {
        Some((cp - HANGUL_SYLLABLE_BASE) % HANGUL_CODA_COUNT)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Atomic UTF-8 Codepoint Reverse-Projection Helper (`DQ-69`, `F-3`)
// ---------------------------------------------------------------------------

/// Normalized morpheme piece prepared for atomic reverse projection onto [`NormalizedView::original`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectedPiece {
    /// Non-empty half-open UTF-8 byte span inside [`NormalizedView::as_str`].
    pub norm_span: Range<usize>,
    /// Optional base lemma assigned to this piece.
    pub lemma: Option<Box<str>>,
    /// Optional coarse Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Optional fine-grained language-specific part-of-speech tag.
    pub tag: Option<Box<str>>,
    /// Morphological feature key-value pairs.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Diagnostic rule or lexicon source tag.
    pub rule_tag: &'static str,
}

impl ProjectedPiece {
    /// Creates a [`ProjectedPiece`] covering `norm_span` with `rule_tag`.
    #[must_use]
    pub fn new(norm_span: Range<usize>, rule_tag: &'static str) -> Self {
        Self {
            norm_span,
            lemma: None,
            upos: None,
            tag: None,
            feats: BTreeMap::new(),
            rule_tag,
        }
    }

    /// Sets the base lemma.
    #[must_use]
    pub fn with_lemma(mut self, lemma: impl Into<Box<str>>) -> Self {
        self.lemma = Some(lemma.into());
        self
    }

    /// Sets the coarse Universal Dependencies part-of-speech tag.
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }

    /// Sets the fine-grained language-specific part-of-speech tag.
    #[must_use]
    pub fn with_tag(mut self, tag: impl Into<Box<str>>) -> Self {
        self.tag = Some(tag.into());
        self
    }

    /// Inserts a single morphological feature `key=value` pair.
    #[must_use]
    pub fn with_feat(mut self, key: impl Into<Box<str>>, value: impl Into<Box<str>>) -> Self {
        self.feats.insert(key.into(), value.into());
        self
    }
}

/// Projects monotonically ordered normalized [`ProjectedPiece`] slices back onto valid,
/// non-empty, non-overlapping UTF-8 character boundaries in `view.original()`.
///
/// When Stage 1 normalization expands a single original UTF-8 codepoint into multiple normalized
/// characters (for example `"딘"` -> `"디인"` or `"닼"` -> `"다ㅋ"`) and a morpheme boundary falls
/// inside that expanded codepoint:
/// - The preceding emitted span atomically claims the entire original UTF-8 codepoint bytes so no
///   mid-codepoint slice or empty span (`E031`) is ever produced.
/// - Any subsequent piece whose original bytes were wholly claimed is absorbed into the preceding
///   span (recording constituent pieces in `norm_form`, `feats`, and `sub_morphemes`), while a
///   subsequent piece extending beyond that codepoint snaps its start offset forward to the next
///   original UTF-8 character boundary.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if any `norm_span` is empty, inverted, out of bounds,
/// non-monotonic, or misaligned with UTF-8 boundaries in `view.as_str()`.
pub fn project_pieces_atomically(
    view: &NormalizedView<'_>,
    pieces: &[ProjectedPiece],
) -> Result<Vec<RawMorphemeSpan>> {
    let norm_text = view.as_str();
    let orig_text = view.original();
    if pieces.is_empty() {
        return Ok(Vec::new());
    }

    let mut prev_norm_end = 0usize;
    for (idx, p) in pieces.iter().enumerate() {
        if p.norm_span.start >= p.norm_span.end || p.norm_span.end > norm_text.len() {
            return Err(SpacyError::InvalidInput(format!(
                "ProjectedPiece[{idx}] ({}..{}) is empty or exceeds normalized length {}",
                p.norm_span.start,
                p.norm_span.end,
                norm_text.len()
            )));
        }
        if !norm_text.is_char_boundary(p.norm_span.start)
            || !norm_text.is_char_boundary(p.norm_span.end)
        {
            return Err(SpacyError::InvalidInput(format!(
                "ProjectedPiece[{idx}] ({}..{}) does not align with UTF-8 boundaries",
                p.norm_span.start, p.norm_span.end
            )));
        }
        if p.norm_span.start < prev_norm_end {
            return Err(SpacyError::InvalidInput(format!(
                "ProjectedPiece[{idx}] ({}..{}) overlaps previous normalized end ({prev_norm_end})",
                p.norm_span.start, p.norm_span.end
            )));
        }
        prev_norm_end = p.norm_span.end;
    }

    if !view.is_modified() {
        let mut out = Vec::with_capacity(pieces.len());
        for p in pieces {
            let mut span = RawMorphemeSpan::new(p.norm_span.clone(), p.rule_tag);
            span.lemma.clone_from(&p.lemma);
            span.upos = p.upos;
            span.tag.clone_from(&p.tag);
            span.feats.clone_from(&p.feats);
            out.push(span);
        }
        validate_monotonic_spans(orig_text, &out)?;
        return Ok(out);
    }

    struct PendingGroup<'a> {
        orig_span: Range<usize>,
        norm_start: usize,
        norm_end: usize,
        members: Vec<(&'a ProjectedPiece, Range<usize>)>,
    }

    let mut groups: Vec<PendingGroup<'_>> = Vec::with_capacity(pieces.len());
    let mut claimed_orig_end = 0usize;

    for piece in pieces {
        let raw_start = map_norm_offset_floor(view, piece.norm_span.start);
        let raw_end = map_norm_offset_ceil_atomic(view, piece.norm_span.end);

        let snapped_start = raw_start.max(claimed_orig_end);
        if raw_end <= snapped_start {
            // Entire piece lies inside an original UTF-8 codepoint already claimed by the preceding span.
            if let Some(prev_group) = groups.last_mut() {
                prev_group.norm_end = piece.norm_span.end;
                let shared_char_span = last_char_range(orig_text, prev_group.orig_span.clone());
                prev_group.members.push((piece, shared_char_span));
                continue;
            }
            // Edge case at start of chunk where leading deletion collapsed: claim next original char.
            let next_char_end = next_char_boundary(orig_text, snapped_start);
            if next_char_end > snapped_start {
                claimed_orig_end = next_char_end;
                groups.push(PendingGroup {
                    orig_span: snapped_start..next_char_end,
                    norm_start: piece.norm_span.start,
                    norm_end: piece.norm_span.end,
                    members: vec![(piece, snapped_start..next_char_end)],
                });
            }
            continue;
        }

        claimed_orig_end = raw_end;
        groups.push(PendingGroup {
            orig_span: snapped_start..raw_end,
            norm_start: piece.norm_span.start,
            norm_end: piece.norm_span.end,
            members: vec![(piece, snapped_start..raw_end)],
        });
    }

    let mut out = Vec::with_capacity(groups.len());
    for grp in groups {
        let head = grp.members[0].0;
        let orig_slice = &orig_text[grp.orig_span.clone()];
        let norm_slice = &norm_text[grp.norm_start..grp.norm_end];

        let mut span = RawMorphemeSpan::new(grp.orig_span.clone(), head.rule_tag);
        span.lemma.clone_from(&head.lemma);
        span.upos = head.upos;
        span.tag.clone_from(&head.tag);
        span.feats.clone_from(&head.feats);

        let head_norm = &norm_text[head.norm_span.clone()];
        let chosen_norm = if grp.members.len() == 1 {
            head_norm
        } else {
            norm_slice
        };
        if chosen_norm != orig_slice {
            span.norm_form = Some(chosen_norm.into());
        }

        if grp.members.len() > 1 {
            // Coalesce member pieces sharing an identical atomic original codepoint range so
            // `RawMorphemeSpan::sub_morphemes` strictly satisfies non-empty, non-overlapping bounds.
            let mut fused_labels = Vec::with_capacity(grp.members.len());
            let mut subs: Vec<RawSubMorpheme> = Vec::new();
            let mut sub_cursor = grp.orig_span.start;

            for &(mem_piece, ref mem_orig) in &grp.members {
                let mem_norm = &norm_text[mem_piece.norm_span.clone()];
                let label = match &mem_piece.tag {
                    Some(t) => format!("{mem_norm}/{t}"),
                    None => String::from(mem_norm),
                };
                fused_labels.push(label.clone());

                for (k, v) in &mem_piece.feats {
                    span.feats.entry(k.clone()).or_insert_with(|| v.clone());
                }

                let eff_start = mem_orig.start.max(sub_cursor);
                if mem_orig.end > eff_start {
                    let mut sub = RawSubMorpheme::new(eff_start..mem_orig.end, mem_piece.rule_tag)
                        .with_feat("NormPiece", label);
                    if let Some(ref lem) = mem_piece.lemma {
                        sub = sub.with_lemma(lem.as_ref());
                    }
                    if let Some(upos) = mem_piece.upos {
                        sub = sub.with_upos(upos);
                    }
                    sub_cursor = mem_orig.end;
                    subs.push(sub);
                } else if let Some(prev_sub) = subs.last_mut() {
                    let merged_piece = match prev_sub.feats.get("NormPiece") {
                        Some(existing) => format!("{existing}+{label}"),
                        None => label,
                    };
                    prev_sub
                        .feats
                        .insert("NormPiece".into(), merged_piece.into_boxed_str());
                }
            }

            span.feats.insert(
                "FusedMorphemes".into(),
                fused_labels.join("+").into_boxed_str(),
            );
            span.sub_morphemes = subs;
        }

        out.push(span);
    }

    validate_monotonic_spans(orig_text, &out)?;
    Ok(out)
}

fn map_norm_offset_floor(view: &NormalizedView<'_>, norm_pos: usize) -> usize {
    let orig = view.original();
    if norm_pos == 0 {
        return 0;
    }
    if norm_pos >= view.as_str().len() {
        return orig.len();
    }

    let mut last_exact: Option<usize> = None;
    for seg in view.edits() {
        if seg.norm_range.end == norm_pos {
            last_exact = Some(seg.orig_range.end);
        } else if seg.norm_range.start > norm_pos {
            break;
        }
    }
    if let Some(exact) = last_exact {
        return exact;
    }

    for seg in view.edits() {
        if seg.norm_range.start < norm_pos && norm_pos < seg.norm_range.end {
            let rel = norm_pos - seg.norm_range.start;
            let approx = seg.orig_range.start + (rel * seg.orig_range.len()) / seg.norm_range.len();
            let mut down = approx.clamp(seg.orig_range.start, seg.orig_range.end);
            while down > seg.orig_range.start && !orig.is_char_boundary(down) {
                down -= 1;
            }
            return down;
        }
    }
    orig.len()
}

fn map_norm_offset_ceil_atomic(view: &NormalizedView<'_>, norm_pos: usize) -> usize {
    let orig = view.original();
    if norm_pos == 0 {
        return 0;
    }
    if norm_pos >= view.as_str().len() {
        return orig.len();
    }

    let mut last_exact: Option<usize> = None;
    for seg in view.edits() {
        if seg.norm_range.end == norm_pos {
            last_exact = Some(seg.orig_range.end);
        } else if seg.norm_range.start > norm_pos {
            break;
        }
    }
    if let Some(exact) = last_exact {
        return exact;
    }

    for seg in view.edits() {
        if seg.norm_range.start < norm_pos && norm_pos < seg.norm_range.end {
            // `norm_pos` falls strictly inside an edited segment: round UP to the next UTF-8
            // character boundary in `seg.orig_range` so single-codepoint edits remain atomic.
            let rel = norm_pos - seg.norm_range.start;
            let approx =
                seg.orig_range.start + (rel * seg.orig_range.len()).div_ceil(seg.norm_range.len());
            let mut up = approx.clamp(seg.orig_range.start + 1, seg.orig_range.end);
            while up < seg.orig_range.end && !orig.is_char_boundary(up) {
                up += 1;
            }
            return up;
        }
    }
    orig.len()
}

fn next_char_boundary(text: &str, pos: usize) -> usize {
    if pos >= text.len() {
        return text.len();
    }
    let mut cur = pos + 1;
    while cur < text.len() && !text.is_char_boundary(cur) {
        cur += 1;
    }
    cur
}

fn last_char_range(text: &str, span: Range<usize>) -> Range<usize> {
    if span.start >= span.end || span.end > text.len() {
        return span;
    }
    let slice = &text[span.clone()];
    if let Some((rel, _)) = slice.char_indices().next_back() {
        (span.start + rel)..span.end
    } else {
        span
    }
}

// ---------------------------------------------------------------------------
// MorphLatticeEngine Facade
// ---------------------------------------------------------------------------

/// Thread-safe Archetype D morphological lattice engine pairing a [`SafeDoubleArrayTrie`]
/// (or optional [`StaticLatticeDictionary`]) with an injected [`LatticeScorer`].
pub struct MorphLatticeEngine {
    lang_code: &'static str,
    lexicon: SafeDoubleArrayTrie,
    scorer: Arc<dyn LatticeScorer>,
    static_dict: Option<Arc<StaticLatticeDictionary>>,
    limits: SegmenterLimits,
}

impl std::fmt::Debug for MorphLatticeEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MorphLatticeEngine")
            .field("lang_code", &self.lang_code)
            .field("lexicon_entries", &self.lexicon.len())
            .field("has_static_dict", &self.static_dict.is_some())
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
            static_dict: None,
            limits,
        }
    }

    /// Creates a [`MorphLatticeEngine`] backed by a loaded [`StaticLatticeDictionary`].
    #[must_use]
    pub fn from_static_dictionary(
        lang_code: &'static str,
        dictionary: Arc<StaticLatticeDictionary>,
        limits: SegmenterLimits,
    ) -> Self {
        let lexicon = dictionary.trie().clone();
        let scorer: Arc<dyn LatticeScorer> = Arc::new(dictionary.scorer().clone());
        Self {
            lang_code,
            lexicon,
            scorer,
            static_dict: Some(dictionary),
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

    /// Returns the attached [`StaticLatticeDictionary`], if configured.
    #[must_use]
    pub fn static_dictionary(&self) -> Option<&Arc<StaticLatticeDictionary>> {
        self.static_dict.as_ref()
    }

    /// Returns the active [`SegmenterLimits`].
    #[must_use]
    pub const fn limits(&self) -> &SegmenterLimits {
        &self.limits
    }

    /// Solves `lattice` using this engine's configured [`LatticeScorer`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `lattice` has no connected path reaching EOS.
    pub fn solve_lattice(&self, lattice: &MorphLattice) -> Result<Vec<LatticeNode>> {
        lattice.solve(self.scorer.as_ref())
    }
}

// ---------------------------------------------------------------------------
// Internal Parsing & Fixed-Point Arithmetic Helpers
// ---------------------------------------------------------------------------

const fn clamp_i128_to_i64(val: i128) -> i64 {
    if val > i64::MAX as i128 {
        i64::MAX
    } else if val < i64::MIN as i128 {
        i64::MIN
    } else {
        val as i64
    }
}

const fn div_round_nearest_i128(numer: i128, denom: i128) -> i128 {
    if denom <= 0 {
        return 0;
    }
    if numer >= 0 {
        (numer + denom / 2) / denom
    } else {
        (numer - denom / 2) / denom
    }
}

fn strip_inline_comment(line: &str) -> &str {
    match line.find('#') {
        Some(idx) => &line[..idx],
        None => line,
    }
}

fn parse_zero_one_flag(raw: &str, label: &str, line_no: usize) -> Result<bool> {
    match raw {
        "0" => Ok(false),
        "1" => Ok(true),
        other => Err(SpacyError::InvalidInput(format!(
            "char.def:{line_no}: invalid {label} flag '{other}' (expected '0' or '1')"
        ))),
    }
}

fn parse_hex_codepoint_range(raw: &str, line_no: usize) -> Result<(u32, u32)> {
    let (low_str, high_str) = match raw.split_once("..") {
        Some((lo, hi)) => (lo, hi),
        None => (raw, raw),
    };
    let low = parse_hex_codepoint(low_str, line_no)?;
    let high = parse_hex_codepoint(high_str, line_no)?;
    if low > high || high > MAX_UNICODE_SCALAR {
        return Err(SpacyError::InvalidInput(format!(
            "char.def:{line_no}: codepoint range '{raw}' is inverted or exceeds 0x10FFFF"
        )));
    }
    Ok((low, high))
}

fn parse_hex_codepoint(raw: &str, line_no: usize) -> Result<u32> {
    let hex = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "char.def:{line_no}: expected '0x' hex codepoint, found '{raw}'"
            ))
        })?;
    if hex.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "char.def:{line_no}: empty hex codepoint '{raw}'"
        )));
    }
    u32::from_str_radix(hex, 16).map_err(|_| {
        SpacyError::InvalidInput(format!("char.def:{line_no}: invalid hex codepoint '{raw}'"))
    })
}

fn parse_u16_dec_or_hex(raw: &str) -> std::result::Result<u16, std::num::ParseIntError> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16)
    } else {
        raw.parse::<u16>()
    }
}

fn parse_i32_dec_or_hex(raw: &str) -> std::result::Result<i32, std::num::ParseIntError> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        i32::from_str_radix(hex, 16)
    } else {
        raw.parse::<i32>()
    }
}

fn parse_dicrc_map(text: &str) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(SpacyError::InvalidInput(format!(
                "dicrc:{line_no}: missing '=' in configuration line '{line}'"
            )));
        };
        let key = k.trim();
        if key.is_empty() {
            return Err(SpacyError::InvalidInput(format!(
                "dicrc:{line_no}: empty parameter key in '{line}'"
            )));
        }
        map.entry(String::from(key))
            .or_insert_with(|| String::from(v.trim()));
    }
    Ok(map)
}

/// Splits a MeCab dictionary or `unk.def` CSV row into `(col0, left_id, right_id, wcost, remaining_feature_str)`,
/// handling RFC 4180 double-quoted surface forms (such as `",",0,0,100,SC,...`).
fn split_mecab_five_fields(
    line: &str,
    label: &str,
    line_no: usize,
) -> Result<(String, u16, u16, i32, String)> {
    let mut fields: Vec<String> = Vec::with_capacity(4);
    let mut cursor = 0usize;
    let bytes = line.as_bytes();

    for field_idx in 0..4 {
        if cursor > bytes.len() {
            return Err(SpacyError::InvalidInput(format!(
                "{label}:{line_no}: expected at least 5 CSV columns"
            )));
        }
        let (val, next_pos) = read_one_csv_column(line, cursor).map_err(|msg| {
            SpacyError::InvalidInput(format!("{label}:{line_no}: column {field_idx}: {msg}"))
        })?;
        let Some(comma_after) = next_pos else {
            return Err(SpacyError::InvalidInput(format!(
                "{label}:{line_no}: expected at least 5 CSV columns, found {}",
                field_idx + 1
            )));
        };
        fields.push(val);
        cursor = comma_after;
    }

    let rest = &line[cursor..];
    if rest.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "{label}:{line_no}: empty feature column"
        )));
    }

    let lid: u16 = fields[1].trim().parse().map_err(|_| {
        SpacyError::InvalidInput(format!(
            "{label}:{line_no}: invalid left_id '{}'",
            fields[1]
        ))
    })?;
    let rid: u16 = fields[2].trim().parse().map_err(|_| {
        SpacyError::InvalidInput(format!(
            "{label}:{line_no}: invalid right_id '{}'",
            fields[2]
        ))
    })?;
    let wcost: i32 = fields[3].trim().parse().map_err(|_| {
        SpacyError::InvalidInput(format!(
            "{label}:{line_no}: invalid word cost '{}'",
            fields[3]
        ))
    })?;

    Ok((fields.swap_remove(0), lid, rid, wcost, String::from(rest)))
}

fn parse_csv_fields(line: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    loop {
        let (val, next) = read_one_csv_column(line, cursor)
            .map_err(|msg| SpacyError::InvalidInput(format!("CSV parse error: {msg}")))?;
        out.push(val);
        match next {
            Some(pos) => cursor = pos,
            None => break,
        }
    }
    Ok(out)
}

fn read_one_csv_column(
    line: &str,
    start: usize,
) -> std::result::Result<(String, Option<usize>), &'static str> {
    let tail = &line[start..];
    if let Some(after_open) = tail.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = after_open.char_indices().peekable();
        while let Some((idx, ch)) = chars.next() {
            if ch == '"' {
                if let Some(&(_, '"')) = chars.peek() {
                    let _ = chars.next();
                    out.push('"');
                } else {
                    let after_close = &after_open[idx + 1..];
                    if after_close.is_empty() {
                        return Ok((out, None));
                    }
                    if let Some(rest) = after_close.strip_prefix(',') {
                        let next_offset = line.len() - rest.len();
                        return Ok((out, Some(next_offset)));
                    }
                    return Err("unexpected character after closing quote");
                }
            } else {
                out.push(ch);
            }
        }
        Err("unterminated quoted CSV field")
    } else {
        match tail.find(',') {
            Some(rel_comma) => Ok((
                String::from(&tail[..rel_comma]),
                Some(start + rel_comma + 1),
            )),
            None => Ok((String::from(tail), None)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::norm::EditSegment;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn heuristic_and_static_matrix_scorers_are_deterministic_and_send_sync() {
        assert_send_sync::<HeuristicProfileScorer>();
        assert_send_sync::<StaticMatrixScorer>();
        assert_send_sync::<DenseConnectionMatrix>();
        assert_send_sync::<LeftSpacePenaltyTable>();
        assert_send_sync::<CharCategoryTable>();
        assert_send_sync::<CharCategoryOovProvider>();
        assert_send_sync::<StaticLatticeDictionary>();
        assert_send_sync::<MorphLatticeEngine>();

        let node = LatticeNode::new(0..6, 1, 0, 250, "DICT").with_upos(Pos::Noun);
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

    #[test]
    fn dense_connection_matrix_respects_mecab_indexing_and_rejects_corrupt_inputs() {
        // Non-square lsize=3 (rcAttr 0..3) x rsize=2 (lcAttr 0..2) verifies `rcAttr + lsize * lcAttr`.
        let def = "\
3 2
0 0 10
1 0 20
2 0 30
0 1 -100
1 1 -200
2 1 32767
";
        let mat = DenseConnectionMatrix::from_matrix_def_str(def).unwrap();
        assert_eq!(mat.lsize(), 3);
        assert_eq!(mat.rsize(), 2);
        assert_eq!(mat.get(1, 0), Some(20));
        assert_eq!(mat.get(0, 1), Some(-100));
        assert_eq!(mat.get(2, 1), Some(32767));
        assert_eq!(mat.get(3, 0), None);
        assert_eq!(mat.get(0, 2), None);

        let bin = mat.to_matrix_bin_bytes();
        assert_eq!(bin.len(), 4 + 3 * 2 * 2);
        let roundtrip = DenseConnectionMatrix::from_matrix_bin_bytes(&bin).unwrap();
        assert_eq!(roundtrip, mat);

        // Truncated or oversized binary payloads and zero headers must fail cleanly.
        assert!(DenseConnectionMatrix::from_matrix_bin_bytes(&bin[..3]).is_err());
        assert!(DenseConnectionMatrix::from_matrix_bin_bytes(&bin[..bin.len() - 1]).is_err());
        let mut zero_hdr = vec![0_u8; 6];
        zero_hdr[2] = 1;
        assert!(DenseConnectionMatrix::from_matrix_bin_bytes(&zero_hdr).is_err());
        assert!(DenseConnectionMatrix::from_matrix_def_str("2 2\n2 0 5\n").is_err());
    }

    #[test]
    fn weighted_viterbi_switches_paths_between_juman_4_1_and_mecab_1_1_and_breaks_ties() {
        // Text: "abcd" (4 bytes).
        // Path A: single token "abcd" (0..4), conn=200, word=100:
        //   (1,1) -> 200 + 100 + 0(eos) = 300 (wins under (1,1))
        //   (4,1) -> 800 + 100 + 0(eos) = 900
        // Path B: two tokens "ab"(0..2) + "cd"(2..4), each conn=40, word=250:
        //   (1,1) -> (40+250) + (40+250) + 0 = 580
        //   (4,1) -> (160+250) + (160+250) + 0 = 820 (wins under (4,1)!)
        let def = "\
3 3
0 1 200
1 0 0
0 2 40
2 2 40
2 0 0
";
        let dense = DenseConnectionMatrix::from_matrix_def_str(def).unwrap();
        let limits = SegmenterLimits::default();
        let mut lat = MorphLattice::new(4, 0, 0);
        lat.insert_node(
            LatticeNode::new(0..4, 1, 1, 100, "SINGLE").with_canonical_id(10),
            &limits,
        )
        .unwrap();
        lat.insert_node(
            LatticeNode::new(0..2, 2, 2, 250, "LEFT").with_canonical_id(20),
            &limits,
        )
        .unwrap();
        lat.insert_node(
            LatticeNode::new(2..4, 2, 2, 250, "RIGHT").with_canonical_id(21),
            &limits,
        )
        .unwrap();

        let mecab_scorer = StaticMatrixScorer::from_dense_matrix(dense.clone()).with_weights(1, 1);
        let mecab_path = lat.solve(&mecab_scorer).unwrap();
        assert_eq!(mecab_path.len(), 1);
        assert_eq!(mecab_path[0].byte_span, 0..4);

        let juman_scorer = StaticMatrixScorer::from_dense_matrix(dense).with_weights(4, 1);
        let juman_path = lat.solve(&juman_scorer).unwrap();
        assert_eq!(juman_path.len(), 2);
        assert_eq!(juman_path[0].byte_span, 0..2);
        assert_eq!(juman_path[1].byte_span, 2..4);

        // Total-order tie-breaking: identical cost + token count + prev_start -> lower canonical_id wins.
        let mut tie_lat = MorphLattice::new(2, 0, 0);
        tie_lat
            .insert_node(
                LatticeNode::new(0..2, 0, 0, 50, "B").with_canonical_id(99),
                &limits,
            )
            .unwrap();
        tie_lat
            .insert_node(
                LatticeNode::new(0..2, 0, 0, 50, "A").with_canonical_id(7),
                &limits,
            )
            .unwrap();
        let winner = tie_lat.solve(&HeuristicProfileScorer::new(0)).unwrap();
        assert_eq!(winner.len(), 1);
        assert_eq!(winner[0].canonical_id, 7);
        assert_eq!(winner[0].rule_tag, "A");
    }

    #[test]
    fn bounded_lattice_enforces_edge_cap_and_oversized_line_helper_splits_cleanly() {
        let tight = SegmenterLimits::new().with_max_lattice_edges_per_chunk(2);
        let mut lat = MorphLattice::new(6, 0, 0);
        lat.insert_node(LatticeNode::new(0..3, 0, 0, 10, "N1"), &tight)
            .unwrap();
        lat.insert_node(LatticeNode::new(3..6, 0, 0, 10, "N2"), &tight)
            .unwrap();
        let err = lat
            .insert_node(LatticeNode::new(0..6, 0, 0, 10, "N3"), &tight)
            .unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));

        let long_line =
            "첫번째 문장입니다. 두번째 문장입니다! 세번째가 아주 길게 이어집니다 1234567890";
        let ranges = split_oversized_line_ranges(long_line, 32);
        assert!(ranges.len() >= 3);
        let rejoined: String = ranges.iter().map(|r| &long_line[r.clone()]).collect();
        assert_eq!(rejoined, long_line);
        for r in &ranges {
            assert!(r.start < r.end);
            assert!(long_line.is_char_boundary(r.start));
            assert!(long_line.is_char_boundary(r.end));
        }
    }

    fn sample_mecab_ko_bundle() -> StaticDictionaryBundle {
        let char_def = "\
DEFAULT 0 1 0
SPACE   0 1 0
HANGUL  0 1 2
SYMBOL  1 1 0
EMOJI   0 0 0
0x0020 SPACE
0x0009 SPACE
0x0021..0x002F SYMBOL
0xAC00..0xD7A3 HANGUL
0x1F600..0x1F64F EMOJI
";
        let unk_def = "\
DEFAULT,0,0,5000,UNK,*,*,*,*,*,*,*
SPACE,0,0,0,SP,*,*,*,*,*,*,*
HANGUL,1,1,4000,NNG,*,*,*,*,*,*,*
SYMBOL,2,2,2000,SY,*,*,*,*,*,*,*
EMOJI,2,2,3000,SY,*,*,*,*,*,*,*
";
        let pos_id_def = "\
JKS,* 120
JKG,* 121
NNG,* 180
NNB,* 181
VV+EC,* 200
SC,* 300
";
        let dicrc = "\
# mecab-ko left space penalty test
cost-factor = 800
bos-feature = BOS/EOS,*,*,*,*,*,*,*
left-space-penalty-factor = 120,6000,121,6000
";
        let matrix_def = "\
4 4
0 1 100
0 2 200
0 3 500
1 1 300
1 2 200
1 3 -500
3 1 100
3 3 200
1 0 50
2 0 50
3 0 50
0 0 0
";
        // Notice: without space penalty, "화학"(1) -> "이"(JKS, left=3, conn=-500, wcost=200) -> "외"(1, conn=100, wcost=300)
        // costs 100(화학) + (-500+200)(이) + (100+300)(외) = 200, beating "화학"(100) + "이외"(conn=300, wcost=400 => 700)!
        // WITH space before "이외" ("화학 이외의 것"), "이"(pos_id=120) incurs +6000 left-space penalty -> 6200,
        // so "이외"(NNG, pos_id=180, no space penalty) wins cleanly!
        let csv = "\
화학,1,1,0,NNG,*,T,화학,*,*,*,*
이,3,3,200,JKS,*,F,이,*,*,*,*
외,1,1,300,NNG,*,F,외,*,*,*,*
이외,1,1,400,NNG,*,F,이외,*,*,*,*
의,3,3,100,JKG,*,F,의,*,*,*,*
것,1,1,100,NNB,*,T,것,*,*,*,*
알려,1,1,150,VV+EC,*,F,알려,Inflect,VV,EC,알리/VV/*+어/EC/*
\",\",2,2,100,SC,*,*,*,*,*,*,*
";
        StaticDictionaryBundle {
            char_def: String::from(char_def),
            unk_def: String::from(unk_def),
            matrix_def: Some(String::from(matrix_def)),
            matrix_bin: None,
            dicrc: Some(String::from(dicrc)),
            pos_id_def: Some(String::from(pos_id_def)),
            lexicon_csvs: vec![String::from(csv)],
        }
    }

    #[test]
    fn synthetic_mecab_ko_bundle_applies_left_space_penalty_and_runs_concurrently() {
        let bundle = sample_mecab_ko_bundle();
        let limits = SegmenterLimits::default();
        let dict = Arc::new(StaticLatticeDictionary::from_bundle(&bundle, limits).unwrap());

        // Unspaced "화학이외의것": JKS "이" has no preceding space, so "화학" + "이"(JKS) + "외" + "의" + "것" wins.
        let unspaced = dict.analyze("화학이외의것", &limits).unwrap();
        let unspaced_surfaces: Vec<&str> = unspaced
            .iter()
            .map(|n| &"화학이외의것"[n.byte_span.clone()])
            .collect();
        assert_eq!(unspaced_surfaces, vec!["화학", "이", "외", "의", "것"]);

        // Spaced "화학 이외의 것": space before "이외" triggers +6000 penalty on JKS (pos_id=120),
        // switching winner to "화학" + "이외"(NNG) + "의"(JKG) + "것"(NNB) with zero space tokens emitted.
        let spaced_text = "화학 이외의 것";
        let spaced = dict.analyze(spaced_text, &limits).unwrap();
        let spaced_surfaces: Vec<&str> = spaced
            .iter()
            .map(|n| &spaced_text[n.byte_span.clone()])
            .collect();
        assert_eq!(spaced_surfaces, vec!["화학", "이외", "의", "것"]);
        assert!(!spaced[0].preceded_by_space);
        assert!(spaced[1].preceded_by_space);
        assert!(!spaced[2].preceded_by_space);
        assert!(spaced[3].preceded_by_space);

        // Verify 12-column expression decomposition (`알리/VV/*+어/EC/*`), quoted comma, and supplementary-plane emoji OOV fallback.
        let mixed = "알려,😀";
        let mixed_nodes = dict.analyze(mixed, &limits).unwrap();
        assert_eq!(mixed_nodes.len(), 3);
        assert_eq!(&mixed[mixed_nodes[0].byte_span.clone()], "알려");
        assert_eq!(mixed_nodes[0].lemma.as_deref(), Some("알리"));
        assert_eq!(mixed_nodes[0].sub_parts.len(), 2);
        assert_eq!(mixed_nodes[0].sub_parts[0].form.as_ref(), "알리");
        assert_eq!(mixed_nodes[0].sub_parts[0].tag.as_ref(), "VV");
        assert_eq!(mixed_nodes[0].sub_parts[1].form.as_ref(), "어");
        assert_eq!(mixed_nodes[0].sub_parts[1].tag.as_ref(), "EC");
        assert_eq!(&mixed[mixed_nodes[1].byte_span.clone()], ",");
        assert_eq!(&mixed[mixed_nodes[2].byte_span.clone()], "😀");
        assert!(mixed_nodes[2].is_unknown);

        // User CSV extension and resource limit enforcement.
        let extended = dict
            .with_user_csv_str("은전한닢,1,1,-200,NNG,*,T,은전한닢,*,*,*,*\n", &limits)
            .unwrap();
        let ext_nodes = extended.analyze("은전한닢,화학", &limits).unwrap();
        assert_eq!(&"은전한닢,화학"[ext_nodes[0].byte_span.clone()], "은전한닢");

        let tiny_limits = SegmenterLimits::new().with_max_lexicon_entries(3);
        assert!(StaticLatticeDictionary::from_bundle(&bundle, tiny_limits).is_err());

        // Verify disk-backed StaticLatticeDictionary::from_dir with binary matrix.bin + user CSV file.
        let tmp_dir = std::env::temp_dir().join(format!(
            "spacy_segmenters_mecab_ko_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();
        let mat = DenseConnectionMatrix::from_matrix_def_str(bundle.matrix_def.as_deref().unwrap())
            .unwrap();
        fs::write(tmp_dir.join("char.def"), &bundle.char_def).unwrap();
        fs::write(tmp_dir.join("unk.def"), &bundle.unk_def).unwrap();
        fs::write(tmp_dir.join("matrix.bin"), mat.to_matrix_bin_bytes()).unwrap();
        fs::write(tmp_dir.join("dicrc"), bundle.dicrc.as_deref().unwrap()).unwrap();
        fs::write(
            tmp_dir.join("pos-id.def"),
            bundle.pos_id_def.as_deref().unwrap(),
        )
        .unwrap();
        fs::write(tmp_dir.join("00_sys.csv"), &bundle.lexicon_csvs[0]).unwrap();
        let user_csv_path = tmp_dir.join("extra_user.txt");
        fs::write(&user_csv_path, "형태소,1,1,-100,NNG,*,F,형태소,*,*,*,*\n").unwrap();

        let dir_dict = StaticLatticeDictionary::from_dir(&tmp_dir, limits)
            .unwrap()
            .with_user_csv_file(&user_csv_path, limits)
            .unwrap();
        let dir_res = dir_dict.analyze("형태소 이외의 것", &limits).unwrap();
        let dir_surfaces: Vec<&str> = dir_res
            .iter()
            .map(|n| &"형태소 이외의 것"[n.byte_span.clone()])
            .collect();
        assert_eq!(dir_surfaces, vec!["형태소", "이외", "의", "것"]);

        let engine = MorphLatticeEngine::from_static_dictionary("ko", Arc::new(dir_dict), limits);
        assert_eq!(engine.lang_code(), "ko");
        assert!(engine.static_dictionary().is_some());
        let _ = fs::remove_dir_all(&tmp_dir);

        // Lock-free concurrent multi-threaded execution determinism.
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..8 {
                let shared = Arc::clone(&dict);
                handles.push(s.spawn(move || {
                    let res = shared.analyze(spaced_text, &limits).unwrap();
                    res.into_iter().map(|n| n.byte_span).collect::<Vec<_>>()
                }));
            }
            let expected: Vec<Range<usize>> = spaced.iter().map(|n| n.byte_span.clone()).collect();
            for h in handles {
                assert_eq!(h.join().unwrap(), expected);
            }
        });
    }

    #[test]
    fn atomic_projection_preserves_utf8_codepoint_integrity_on_fused_syllables() {
        // Original: "오노딘가" ("오"=0..3, "노"=3..6, "딘"=6..9, "가"=9..12)
        // Normalized: "오노디인가" ("오"=0..3, "노"=3..6, "디인"=6..12, "가"=12..15)
        let orig = "오노딘가";
        let view = NormalizedView::from_edits(
            orig,
            String::from("오노디인가"),
            vec![
                EditSegment::new(0..6, 0..6),
                EditSegment::new(6..9, 6..12),
                EditSegment::new(9..12, 12..15),
            ],
        )
        .unwrap();

        // Morphemes on normalized view: "오노디"(0..9, Noun) + "인"(9..12, Josa) + "가"(12..15, Josa).
        let pieces = vec![
            ProjectedPiece::new(0..9, "OKT_NOUN")
                .with_tag("Noun")
                .with_upos(Pos::Noun)
                .with_lemma("오노디"),
            ProjectedPiece::new(9..12, "OKT_JOSA")
                .with_tag("Josa")
                .with_upos(Pos::Adp)
                .with_lemma("이다"),
            ProjectedPiece::new(12..15, "OKT_JOSA")
                .with_tag("Josa")
                .with_upos(Pos::Adp),
        ];

        let spans = project_pieces_atomically(&view, &pieces).unwrap();
        assert_eq!(spans.len(), 2);
        assert_eq!(&orig[spans[0].orig_span.clone()], "오노딘");
        assert_eq!(spans[0].norm_form.as_deref(), Some("오노디인"));
        assert_eq!(
            spans[0].feats.get("FusedMorphemes").map(AsRef::as_ref),
            Some("오노디/Noun+인/Josa")
        );
        assert_eq!(spans[0].sub_morphemes.len(), 1);
        assert_eq!(spans[0].sub_morphemes[0].orig_span, 0..9);
        assert_eq!(&orig[spans[1].orig_span.clone()], "가");

        // Also test partial overlap where second piece extends past the expanded syllable:
        // Original: "입니닼ㅋ" ("입니"=0..6, "닼"=6..9, "ㅋ"=9..12) -> Normalized: "입니다ㅋㅋ" ("입니"=0..6, "다ㅋ"=6..12, "ㅋ"=12..15)
        let orig2 = "입니닼ㅋ";
        let view2 = NormalizedView::from_edits(
            orig2,
            String::from("입니다ㅋㅋ"),
            vec![
                EditSegment::new(0..6, 0..6),
                EditSegment::new(6..9, 6..12),
                EditSegment::new(9..12, 12..15),
            ],
        )
        .unwrap();
        let pieces2 = vec![
            ProjectedPiece::new(0..9, "PRED").with_lemma("이다"),
            ProjectedPiece::new(9..15, "EMO"),
        ];
        let spans2 = project_pieces_atomically(&view2, &pieces2).unwrap();
        assert_eq!(spans2.len(), 2);
        assert_eq!(&orig2[spans2[0].orig_span.clone()], "입니닼");
        assert_eq!(spans2[0].norm_form.as_deref(), Some("입니다"));
        assert_eq!(&orig2[spans2[1].orig_span.clone()], "ㅋ");
        assert_eq!(spans2[1].norm_form.as_deref(), Some("ㅋㅋ"));
    }

    #[test]
    fn heuristic_profile_fixed_point_scorer_matches_okt_formulas_and_automaton() {
        let scorer = HeuristicProfileScorer::new(100);

        // Verify linear entity-freq formula against Okt KoreanTokenizerTest:
        // "사람" (0.6567 -> 6567 bp) + "강아지" (0.4345 -> 4345 bp):
        // unfreq = (3433 + 5655) / 2 = 4544 (0.4544); * 0.2 = 0.09088 -> 909 in 10,000 scale!
        let t1 =
            ProfileCandidateToken::new("사람", 0..6, 0, OktPos::Noun).with_entity_freq_bp(6567);
        let t2 =
            ProfileCandidateToken::new("강아지", 6..15, 2, OktPos::Noun).with_entity_freq_bp(4345);
        // Expected breakdown for [Noun, Noun], words=1:
        // token_count: 2 * 1800 = 3600
        // word_count: 1 * 3000 = 3000
        // freq: 909
        // exact_match: 1 * 5000 = 5000
        // all_noun: 0
        // preferred_pattern: 1 * 6000 = 6000
        // ha_verb: 1 * 3000 = 3000
        // Total = 21,509
        assert_eq!(scorer.score_tokens(&[t1, t2], 1, &[]), 21_509);

        // Verify coda-josa mismatch penalty (+30,000): "사랑"(has coda ㅇ) + "로"(not ㄹ coda!) vs "고화질"(ㄹ coda) + "로".
        let bad_pair = [
            ProfileCandidateToken::new("사랑", 0..6, 0, OktPos::Noun),
            ProfileCandidateToken::new("로", 6..9, 2, OktPos::Josa),
        ];
        let good_pair = [
            ProfileCandidateToken::new("고화질", 0..9, 0, OktPos::Noun),
            ProfileCandidateToken::new("로", 9..12, 3, OktPos::Josa),
        ];
        assert!(has_josa_coda_mismatch(&bad_pair));
        assert!(!has_josa_coda_mismatch(&good_pair));
        assert_eq!(
            scorer.score_tokens(&bad_pair, 1, &[]) - scorer.score_tokens(&good_pair, 1, &[]),
            30_000
        );

        // Verify PosSequenceAutomaton DP chunk solving (`이사람의` -> Determiner `이` + Noun `사람` + Josa `의`).
        struct MiniKoProvider;
        impl LatticeCandidateProvider for MiniKoProvider {
            fn contains_pos(&self, pos: OktPos, surface: &str) -> bool {
                matches!(
                    (pos, surface),
                    (OktPos::Determiner, "이")
                        | (OktPos::Noun, "사람" | "이")
                        | (OktPos::Josa, "의" | "이")
                )
            }

            fn build_token(
                &self,
                surface: &str,
                byte_span: Range<usize>,
                char_offset: usize,
                pos: OktPos,
            ) -> ProfileCandidateToken {
                let unknown = pos == OktPos::Noun && !self.contains_pos(OktPos::Noun, surface);
                let freq = if surface == "사람" { 6567 } else { 0 };
                ProfileCandidateToken::new(surface, byte_span, char_offset, pos)
                    .with_unknown(unknown)
                    .with_entity_freq_bp(freq)
            }
        }

        let auto = PosSequenceAutomaton::default_okt();
        let solved = scorer
            .solve_chunk(
                "이사람의",
                &auto,
                &MiniKoProvider,
                &[],
                &SegmenterLimits::default(),
            )
            .unwrap();
        let pairs: Vec<(&str, OktPos)> =
            solved.iter().map(|t| (t.surface.as_ref(), t.pos)).collect();
        assert_eq!(
            pairs,
            vec![
                ("이", OktPos::Determiner),
                ("사람", OktPos::Noun),
                ("의", OktPos::Josa),
            ]
        );
    }
}
