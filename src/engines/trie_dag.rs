//! Archetype C line-boundary chunking, deterministic Trie-DAG graph solvers, and clean-room
//! SCRDR rule-tree contracts.
//!
//! Provides newline-only paragraph slicing ([`iter_nonempty_lines`] and [`line_chunk_ranges`]),
//! three language-independent deterministic solvers ([`DagShortestPathSolver`],
//! [`DagWeightedDpSolver`] using pure-integer `Q40` natural logarithms, and single-trie
//! [`BiMmSolver`]), plus immutable [`TrieDagEngine`] and [`ScrdrTree`] structures for Thai (`th`),
//! Chinese (`zh`), and Vietnamese (`vi`). Layer 3 solvers never depend on
//! `spacy_language::Language`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};

use crate::lexicon::{BoundedResourceLoader, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;

// DD:F-2 — Use deterministic pure-integer fixed-point i64 weights across DAG solvers without ML models.
// DD:F-4 — Enforce #![deny(unsafe_code)], Send + Sync Arc buffers, and SegmenterLimits lattice caps.
// DD:DQ-4 — Provide clean-room ScrdrTree structures for Vietnamese without bundling restricted VLSP data.
// DD:DQ-9 — Keep Layer 3 Trie-DAG solvers and data structures isolated from spacy_language::Language.
// DD:DQ-32 — Implement shared TrieDagEngine solvers in 2-1 while keeping ScrdrTree contracts for 2-2.
// DD:DQ-33 — Split Archetype C inputs strictly at \r\n and \n line breaks so inline mixed scripts stay intact.
// DD:DQ-34 — Provide DagShortestPathSolver, DagWeightedDpSolver, and single-trie BiMmSolver.
// DD:DQ-36 — Compute Q40 pure-integer natural-log frequency differences with longest-end tie breaking.
// DD:O-2 — Establish shared Archetype C Trie-DAG and SCRDR engine infrastructure.

/// Fixed-point fractional bit shift (`Q40`, scale `1 << 40`) used by [`fixed_ln_diff`].
pub const FIXED_LN_SCALE_SHIFT: u32 = 40;

/// Unit fixed-point scale value (`1_i64 << 40`) representing `1.0` in `Q40` log-weight space.
pub const FIXED_LN_ONE: i64 = 1_i64 << FIXED_LN_SCALE_SHIFT;

const INTERNAL_LN_SHIFT: u32 = 56;
const LN2_Q56: u128 = atanh_series_two_q56(1, 3);

/// Iterator yielding non-empty line slices `(line_start_byte, line_slice)` split strictly at
/// `\r\n` and `\n` boundaries.
#[derive(Debug, Clone)]
pub struct NonEmptyLines<'a> {
    text: &'a str,
    cursor: usize,
}

impl<'a> Iterator for NonEmptyLines<'a> {
    type Item = (usize, &'a str);

    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.text.as_bytes();
        let len = bytes.len();

        while self.cursor < len {
            let start = self.cursor;
            let mut nl_offset = None;
            for (idx, &b) in bytes[start..].iter().enumerate() {
                if b == b'\n' {
                    nl_offset = Some(start + idx);
                    break;
                }
            }

            let line_end = match nl_offset {
                Some(nl_pos) => {
                    self.cursor = nl_pos + 1;
                    if nl_pos > start && bytes[nl_pos - 1] == b'\r' {
                        nl_pos - 1
                    } else {
                        nl_pos
                    }
                }
                None => {
                    self.cursor = len;
                    len
                }
            };

            if start < line_end {
                return Some((start, &self.text[start..line_end]));
            }
        }

        None
    }
}

impl std::iter::FusedIterator for NonEmptyLines<'_> {}

/// Splits `text` strictly on `\r\n` and `\n` delimiters, yielding `(line_start_byte, line_slice)`
/// pairs for every non-empty line in ascending byte order.
///
/// Inline script transitions, spaces, tabs, and standalone `\r` characters not followed by `\n`
/// remain inside the yielded line slice.
///
/// # Examples
///
/// ```rust
/// use spacy_segmenters::engines::trie_dag::iter_nonempty_lines;
///
/// let lines: Vec<(usize, &str)> = iter_nonempty_lines("\nB超 100%\r\n\nHelloๆ\n").collect();
/// assert_eq!(lines, vec![(1, "B超 100%"), (13, "Helloๆ")]);
/// ```
#[must_use]
pub const fn iter_nonempty_lines(text: &str) -> NonEmptyLines<'_> {
    NonEmptyLines { text, cursor: 0 }
}

/// Collects [`iter_nonempty_lines`] into document-relative UTF-8 byte ranges suitable for
/// overriding [`RawSegmenter::chunk_ranges`](crate::engines::RawSegmenter::chunk_ranges).
#[must_use]
pub fn line_chunk_ranges(text: &str) -> Vec<Range<usize>> {
    iter_nonempty_lines(text)
        .map(|(start, line)| start..(start + line.len()))
        .collect()
}

/// Computes the `Q40` (`1_i64 << 40`) fixed-point natural logarithm difference
/// `round((ln(max(freq, 1)) - ln(max(total, 1))) * 2^40)` using pure integer arithmetic.
///
/// Normalizes each positive integer `x = m * 2^k` (`1 <= m < 2`) via bit length and evaluates
/// `ln(m) = 2 * atanh((m - 1) / (m + 1))` in `Q56` integer precision without floating-point
/// instructions at compile time or run time.
///
/// # Examples
///
/// ```rust
/// use spacy_segmenters::engines::trie_dag::{FIXED_LN_ONE, fixed_ln_diff};
///
/// assert_eq!(fixed_ln_diff(100, 100), 0);
/// assert_eq!(fixed_ln_diff(0, 1), 0);
/// assert!(fixed_ln_diff(10, 1000) < -4 * FIXED_LN_ONE);
/// ```
#[must_use]
pub const fn fixed_ln_diff(freq: u64, total: u64) -> i64 {
    let f = if freq == 0 { 1 } else { freq };
    let t = if total == 0 { 1 } else { total };

    let ln_f = pure_int_ln_q56(f) as i128;
    let ln_t = pure_int_ln_q56(t) as i128;
    let diff_q56 = ln_f - ln_t;

    let shift = INTERNAL_LN_SHIFT - FIXED_LN_SCALE_SHIFT;
    let half = 1_i128 << (shift - 1);
    let rounded = (diff_q56 + half) >> shift;

    if rounded > (i64::MAX as i128) {
        i64::MAX
    } else if rounded < (i64::MIN as i128) {
        i64::MIN
    } else {
        rounded as i64
    }
}

const fn pure_int_ln_q56(x: u64) -> u128 {
    if x <= 1 {
        return 0;
    }
    let k = 63 - x.leading_zeros();
    let base = 1_u128 << k;
    let x_u128 = x as u128;
    let num = x_u128 - base;
    let den = x_u128 + base;
    let ln_m = atanh_series_two_q56(num, den);
    (k as u128) * LN2_Q56 + ln_m
}

const fn atanh_series_two_q56(num: u128, den: u128) -> u128 {
    if num == 0 {
        return 0;
    }
    let z_q56 = (num << INTERNAL_LN_SHIFT) / den;
    let z2_q56 = (z_q56 * z_q56) >> INTERNAL_LN_SHIFT;

    let mut power = z_q56;
    let mut acc = 0_u128;
    let mut j = 0_u128;
    while j < 24 {
        let term = power / (2 * j + 1);
        if term == 0 {
            break;
        }
        acc += term;
        power = (power * z2_q56) >> INTERNAL_LN_SHIFT;
        j += 1;
    }
    2 * acc
}

const fn saturating_checked_add(lhs: i64, rhs: i64) -> i64 {
    match lhs.checked_add(rhs) {
        Some(sum) => sum,
        None => {
            if lhs < 0 {
                i64::MIN
            } else {
                i64::MAX
            }
        }
    }
}

/// Unweighted minimum-hop shortest-path solver with boundary masks and `visited` BFS pruning.
///
/// Runs in `O(V + E)` time and resolves equal-hop ties deterministically according to the
/// insertion order of outgoing edges (such as ascending prefix lengths).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DagShortestPathSolver;

impl DagShortestPathSolver {
    /// Creates a new [`DagShortestPathSolver`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Finds the deterministic minimum-hop vertex sequence `[start, ..., goal]` over `adjacency`
    /// using a `visited` vertex set and FIFO breadth-first search.
    ///
    /// When multiple minimum-hop paths exist, returns the first path discovered in the outgoing
    /// neighbor order stored inside `adjacency`. Returns `Ok(None)` when `goal` is unreachable.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if the number of inspected outgoing edges exceeds
    /// [`SegmenterLimits::max_lattice_edges_per_chunk`].
    pub fn shortest_hop_path(
        adjacency: &BTreeMap<usize, Vec<usize>>,
        start: usize,
        goal: usize,
        limits: &SegmenterLimits,
    ) -> Result<Option<Vec<usize>>> {
        if start == goal {
            return Ok(Some(vec![start]));
        }

        let mut visited: BTreeSet<usize> = BTreeSet::new();
        let mut parent: BTreeMap<usize, usize> = BTreeMap::new();
        let mut queue: VecDeque<usize> = VecDeque::new();
        let mut explored_edges = 0usize;

        visited.insert(start);
        queue.push_back(start);

        while let Some(vertex) = queue.pop_front() {
            let Some(neighbors) = adjacency.get(&vertex) else {
                continue;
            };
            for &next in neighbors {
                explored_edges = explored_edges.saturating_add(1);
                limits.validate_lattice_edges(explored_edges)?;

                if next == goal {
                    let mut rev_path = vec![goal, vertex];
                    let mut cur = vertex;
                    while cur != start {
                        let Some(&prev) = parent.get(&cur) else {
                            return Err(SpacyError::InvalidInput(String::from(
                                "broken parent chain during BFS shortest-hop reconstruction",
                            )));
                        };
                        rev_path.push(prev);
                        cur = prev;
                    }
                    rev_path.reverse();
                    return Ok(Some(rev_path));
                }

                if visited.insert(next) {
                    parent.insert(next, vertex);
                    queue.push_back(next);
                }
            }
        }

        Ok(None)
    }

    /// Segments `text` into minimum-hop byte ranges constrained by `valid_boundaries` and `trie`.
    ///
    /// `valid_boundaries` must have length `text.len() + 1`, where `valid_boundaries[i] == true`
    /// marks `i` as a permitted cluster end offset (`valid_boundaries[text.len()]` must be `true`
    /// for non-empty `text`). Positions with no dictionary edge fall back to the shortest valid
    /// forward cluster step.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `valid_boundaries.len() != text.len() + 1`, if
    /// `valid_boundaries[text.len()]` is `false` for non-empty `text`, or if generated edges
    /// exceed [`SegmenterLimits::max_lattice_edges_per_chunk`].
    pub fn solve_trie_with_boundaries(
        trie: &SafeDoubleArrayTrie,
        text: &str,
        valid_boundaries: &[bool],
        limits: &SegmenterLimits,
    ) -> Result<Vec<Range<usize>>> {
        if valid_boundaries.len() != text.len() + 1 {
            return Err(SpacyError::InvalidInput(format!(
                "valid_boundaries length ({}) must equal text.len() + 1 ({})",
                valid_boundaries.len(),
                text.len() + 1
            )));
        }
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if !valid_boundaries[text.len()] {
            return Err(SpacyError::InvalidInput(String::from(
                "valid_boundaries[text.len()] must be true to reach end of text",
            )));
        }

        let len = text.len();
        let mut visited = vec![false; len + 1];
        let mut parent: Vec<Option<usize>> = vec![None; len + 1];
        let mut queue: VecDeque<usize> = VecDeque::new();
        let mut edge_count = 0usize;

        visited[0] = true;
        queue.push_back(0);

        while let Some(pos) = queue.pop_front() {
            if pos >= len || !text.is_char_boundary(pos) {
                continue;
            }

            let mut had_dict_edge = false;
            for hit in trie.prefix_matches_at(text, pos) {
                if valid_boundaries.get(hit.end_byte).copied() == Some(true) {
                    had_dict_edge = true;
                    edge_count = edge_count.saturating_add(1);
                    limits.validate_lattice_edges(edge_count)?;

                    if hit.end_byte == len {
                        parent[len] = Some(pos);
                        return reconstruct_ranges_from_parents(&parent, len);
                    }
                    if !visited[hit.end_byte] {
                        visited[hit.end_byte] = true;
                        parent[hit.end_byte] = Some(pos);
                        queue.push_back(hit.end_byte);
                    }
                }
            }

            if !had_dict_edge {
                let fallback_end = next_valid_boundary(text, pos, valid_boundaries);
                edge_count = edge_count.saturating_add(1);
                limits.validate_lattice_edges(edge_count)?;

                if fallback_end == len {
                    parent[len] = Some(pos);
                    return reconstruct_ranges_from_parents(&parent, len);
                }
                if !visited[fallback_end] {
                    visited[fallback_end] = true;
                    parent[fallback_end] = Some(pos);
                    queue.push_back(fallback_end);
                }
            }
        }

        Err(SpacyError::InvalidInput(String::from(
            "failed to reach end of text under supplied boundary mask",
        )))
    }
}

fn next_valid_boundary(text: &str, pos: usize, valid_boundaries: &[bool]) -> usize {
    for (rel, ch) in text[pos..].char_indices() {
        let cand = pos + rel + ch.len_utf8();
        if valid_boundaries.get(cand).copied() == Some(true) {
            return cand;
        }
    }
    text.len()
}

fn reconstruct_ranges_from_parents(
    parent: &[Option<usize>],
    goal: usize,
) -> Result<Vec<Range<usize>>> {
    let mut rev = Vec::new();
    let mut cur = goal;
    while cur > 0 {
        let Some(prev) = parent.get(cur).copied().flatten() else {
            return Err(SpacyError::InvalidInput(String::from(
                "incomplete parent chain during shortest-path span reconstruction",
            )));
        };
        rev.push(prev..cur);
        cur = prev;
    }
    rev.reverse();
    Ok(rev)
}

/// Directed weighted edge originating at a known start unit index in [`DagWeightedDpSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightedDagEdge {
    /// Exclusive end unit index (`start_index < end_index <= unit_count`).
    pub end_index: usize,
    /// Fixed-point `i64` additive edge score (for example from [`fixed_ln_diff`]).
    pub weight: i64,
}

impl WeightedDagEdge {
    /// Creates a [`WeightedDagEdge`] pointing to `end_index` with `weight`.
    #[must_use]
    pub const fn new(end_index: usize, weight: i64) -> Self {
        Self { end_index, weight }
    }
}

/// Pure-integer backward dynamic-programming DAG solver maximizing additive `i64` path weights.
///
/// Ties between equal-scoring outgoing transitions are broken deterministically in favor of the
/// larger `end_index` (longest forward span), matching upstream Jieba `max((score, end_idx))`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DagWeightedDpSolver;

impl DagWeightedDpSolver {
    /// Creates a new [`DagWeightedDpSolver`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Solves the maximum-weight path over `0..unit_count` from `edges_by_start`, returning
    /// contiguous unit index ranges `start_unit..end_unit`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `edges_by_start.len() != unit_count`, if any vertex
    /// has zero outgoing edges, if any edge violates `start < end_index <= unit_count`, or if total
    /// edges exceed [`SegmenterLimits::max_lattice_edges_per_chunk`].
    pub fn solve_edges(
        unit_count: usize,
        edges_by_start: &[Vec<WeightedDagEdge>],
        limits: &SegmenterLimits,
    ) -> Result<Vec<Range<usize>>> {
        if edges_by_start.len() != unit_count {
            return Err(SpacyError::InvalidInput(format!(
                "edges_by_start length ({}) does not match unit_count ({unit_count})",
                edges_by_start.len()
            )));
        }
        if unit_count == 0 {
            return Ok(Vec::new());
        }

        let mut total_edges = 0usize;
        for (idx, edges) in edges_by_start.iter().enumerate() {
            if edges.is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "DAG vertex {idx} has no outgoing edges"
                )));
            }
            total_edges = total_edges.saturating_add(edges.len());
            limits.validate_lattice_edges(total_edges)?;
        }

        let mut route_score = vec![0_i64; unit_count + 1];
        let mut route_next = vec![unit_count; unit_count + 1];

        for idx in (0..unit_count).rev() {
            let mut best_score = i64::MIN;
            let mut best_end = 0usize;
            let mut initialized = false;

            for edge in &edges_by_start[idx] {
                if edge.end_index <= idx || edge.end_index > unit_count {
                    return Err(SpacyError::InvalidInput(format!(
                        "DAG edge {}..{} out of bounds for unit_count {unit_count}",
                        idx, edge.end_index
                    )));
                }
                let cand_score = saturating_checked_add(edge.weight, route_score[edge.end_index]);
                if !initialized
                    || cand_score > best_score
                    || (cand_score == best_score && edge.end_index > best_end)
                {
                    best_score = cand_score;
                    best_end = edge.end_index;
                    initialized = true;
                }
            }

            route_score[idx] = best_score;
            route_next[idx] = best_end;
        }

        let mut ranges = Vec::new();
        let mut cur = 0usize;
        while cur < unit_count {
            let next = route_next[cur];
            if next <= cur || next > unit_count {
                return Err(SpacyError::InvalidInput(format!(
                    "invalid reconstructed DP transition {cur}..{next}"
                )));
            }
            ranges.push(cur..next);
            cur = next;
        }

        Ok(ranges)
    }

    /// Builds a character-indexed prefix DAG from `trie` (treating payload `value` as word
    /// frequency and ignoring zero-frequency entries) and solves it with `Q40` [`fixed_ln_diff`]
    /// weights, returning UTF-8 byte ranges in `text`.
    ///
    /// Characters without any positive-frequency dictionary match receive a single-character
    /// fallback edge weighted with frequency `1`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if total DAG edges exceed
    /// [`SegmenterLimits::max_lattice_edges_per_chunk`].
    pub fn solve_trie_frequencies(
        trie: &SafeDoubleArrayTrie,
        text: &str,
        total_freq: u64,
        limits: &SegmenterLimits,
    ) -> Result<Vec<Range<usize>>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let char_starts: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        let n = char_starts.len();
        let char_end = |char_idx: usize| -> usize {
            if char_idx + 1 < n {
                char_starts[char_idx + 1]
            } else {
                text.len()
            }
        };

        let fallback_weight = fixed_ln_diff(1, total_freq);
        let mut edges_by_start: Vec<Vec<WeightedDagEdge>> = Vec::with_capacity(n);
        let mut total_edges = 0usize;

        for (start_idx, &start_byte) in char_starts.iter().enumerate() {
            let mut edges = Vec::new();
            let mut scan_idx = start_idx;

            for hit in trie.prefix_matches_at(text, start_byte) {
                if hit.value == 0 {
                    continue;
                }
                while scan_idx < n && char_end(scan_idx) < hit.end_byte {
                    scan_idx += 1;
                }
                if scan_idx < n && char_end(scan_idx) == hit.end_byte {
                    total_edges = total_edges.saturating_add(1);
                    limits.validate_lattice_edges(total_edges)?;
                    edges.push(WeightedDagEdge::new(
                        scan_idx + 1,
                        fixed_ln_diff(u64::from(hit.value), total_freq),
                    ));
                }
            }

            if edges.is_empty() {
                total_edges = total_edges.saturating_add(1);
                limits.validate_lattice_edges(total_edges)?;
                edges.push(WeightedDagEdge::new(start_idx + 1, fallback_weight));
            }
            edges_by_start.push(edges);
        }

        let unit_ranges = Self::solve_edges(n, &edges_by_start, limits)?;
        Ok(unit_ranges
            .into_iter()
            .map(|r| char_starts[r.start]..char_end(r.end - 1))
            .collect())
    }
}

/// Final tie-breaking preference used by [`BiMmSolver`] when forward and backward maximum
/// matching yield distinct segmentations with identical total token count and identical
/// single-unit token count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum BiMmTieBreak {
    /// Select Backward Maximum Matching (`BMM`) on residual ties (canonical default).
    #[default]
    PreferBmm,
    /// Select Forward Maximum Matching (`FMM`) on residual ties.
    PreferFmm,
}

/// Single-trie Bidirectional Maximum Matching (`BiMM`) solver.
///
/// Populates both forward `max_end` and backward `min_start` boundary tables in a single forward
/// scan over [`SafeDoubleArrayTrie`] without storing a reversed duplicate trie, extracts `FMM`
/// and `BMM` in `O(M)` time, and resolves disagreements via:
/// 1. Fewest total tokens,
/// 2. Fewest single-unit tokens,
/// 3. Configured [`BiMmTieBreak`] (defaulting to [`BiMmTieBreak::PreferBmm`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BiMmSolver {
    tie_break: BiMmTieBreak,
}

impl BiMmSolver {
    /// Creates a [`BiMmSolver`] with the default [`BiMmTieBreak::PreferBmm`] rule.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tie_break: BiMmTieBreak::PreferBmm,
        }
    }

    /// Creates a [`BiMmSolver`] with an explicit [`BiMmTieBreak`] policy.
    #[must_use]
    pub const fn with_tie_break(tie_break: BiMmTieBreak) -> Self {
        Self { tie_break }
    }

    /// Returns the configured residual [`BiMmTieBreak`] rule.
    #[must_use]
    pub const fn tie_break(&self) -> BiMmTieBreak {
        self.tie_break
    }

    /// Runs single-trie `BiMM` over atomic UTF-8 byte `units` (characters or syllables), accepting
    /// all dictionary entries present in `trie`, and returns original-byte token spans.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `units` contains empty, overlapping, out-of-bounds,
    /// or non-UTF-8-aligned ranges, or if matched dictionary transitions exceed
    /// [`SegmenterLimits::max_lattice_edges_per_chunk`].
    pub fn solve_units(
        &self,
        trie: &SafeDoubleArrayTrie,
        text: &str,
        units: &[Range<usize>],
        limits: &SegmenterLimits,
    ) -> Result<Vec<Range<usize>>> {
        self.solve_units_filtered(trie, text, units, limits, |_| true)
    }

    /// Runs single-trie `BiMM` over atomic UTF-8 byte `units`, considering only dictionary matches
    /// whose payload `value` satisfies `accept(value)`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `units` violates monotonic UTF-8 boundary rules or
    /// if accepted transitions exceed [`SegmenterLimits::max_lattice_edges_per_chunk`].
    pub fn solve_units_filtered<F>(
        &self,
        trie: &SafeDoubleArrayTrie,
        text: &str,
        units: &[Range<usize>],
        limits: &SegmenterLimits,
        mut accept: F,
    ) -> Result<Vec<Range<usize>>>
    where
        F: FnMut(u32) -> bool,
    {
        let m = units.len();
        if m == 0 {
            return Ok(Vec::new());
        }

        let mut prev_end = 0usize;
        for (idx, u) in units.iter().enumerate() {
            if u.start >= u.end
                || u.end > text.len()
                || u.start < prev_end
                || !text.is_char_boundary(u.start)
                || !text.is_char_boundary(u.end)
            {
                return Err(SpacyError::InvalidInput(format!(
                    "invalid BiMM atomic unit[{idx}] ({}..{}) for text length {}",
                    u.start,
                    u.end,
                    text.len()
                )));
            }
            prev_end = u.end;
        }

        // Default every unit to a 1-unit step: u..(u + 1) forward and (e - 1)..e backward.
        let mut max_end: Vec<usize> = (1..=m).collect();
        let mut min_start: Vec<usize> = (0..=m).map(|e| e.saturating_sub(1)).collect();
        let mut edge_count = 0usize;

        for (start_u, start_unit) in units.iter().enumerate() {
            let start_byte = start_unit.start;
            let mut end_cursor = start_u;

            for hit in trie.prefix_matches_at(text, start_byte) {
                if !accept(hit.value) {
                    continue;
                }
                while end_cursor < m && units[end_cursor].end < hit.end_byte {
                    end_cursor += 1;
                }
                if end_cursor >= m {
                    break;
                }
                if units[end_cursor].end == hit.end_byte {
                    edge_count = edge_count.saturating_add(1);
                    limits.validate_lattice_edges(edge_count)?;

                    let end_u = end_cursor + 1;
                    if end_u > max_end[start_u] {
                        max_end[start_u] = end_u;
                    }
                    if start_u < min_start[end_u] {
                        min_start[end_u] = start_u;
                    }
                }
            }
        }

        let mut fmm_units: Vec<Range<usize>> = Vec::new();
        let mut fmm_singles = 0usize;
        let mut u = 0usize;
        while u < m {
            let next = max_end[u];
            if next - u == 1 {
                fmm_singles += 1;
            }
            fmm_units.push(u..next);
            u = next;
        }

        let mut bmm_units: Vec<Range<usize>> = Vec::new();
        let mut bmm_singles = 0usize;
        let mut e = m;
        while e > 0 {
            let prev = min_start[e];
            if e - prev == 1 {
                bmm_singles += 1;
            }
            bmm_units.push(prev..e);
            e = prev;
        }
        bmm_units.reverse();

        let chosen = if fmm_units == bmm_units {
            fmm_units
        } else if fmm_units.len() != bmm_units.len() {
            if fmm_units.len() < bmm_units.len() {
                fmm_units
            } else {
                bmm_units
            }
        } else if fmm_singles != bmm_singles {
            if fmm_singles < bmm_singles {
                fmm_units
            } else {
                bmm_units
            }
        } else {
            match self.tie_break {
                BiMmTieBreak::PreferBmm => bmm_units,
                BiMmTieBreak::PreferFmm => fmm_units,
            }
        };

        Ok(chosen
            .into_iter()
            .map(|r| units[r.start].start..units[r.end - 1].end)
            .collect())
    }

    /// Convenience wrapper segmenting contiguous character units of `text` via [`Self::solve_units_filtered`]
    /// while accepting only positive-payload (`value > 0`) dictionary entries.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if accepted dictionary transitions exceed
    /// [`SegmenterLimits::max_lattice_edges_per_chunk`].
    pub fn solve_chars(
        &self,
        trie: &SafeDoubleArrayTrie,
        text: &str,
        limits: &SegmenterLimits,
    ) -> Result<Vec<Range<usize>>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let units: Vec<Range<usize>> = text
            .char_indices()
            .map(|(i, ch)| i..(i + ch.len_utf8()))
            .collect();
        self.solve_units_filtered(trie, text, &units, limits, |val| val > 0)
    }
}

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

// DD:DQ-40 — Complete Layer 3 flat-arena ScrdrTree rule evaluation to close deferred item O-2.
// DD:DQ-41 — Implement non-recursive flat-arena ScrdrTree parser and 5-syllable window evaluator under depth and visit caps.

/// Maximum tab-indentation exception depth permitted in a `.RDR` rule tree (`64`).
pub const MAX_SCRDR_DEPTH: usize = 64;

/// Out-of-bounds syllable sentinel (`"<W>"`) placed in word context slots beyond sentence edges.
pub const SCRDR_WORD_SENTINEL: &str = "<W>";

/// Out-of-bounds boundary-tag sentinel (`"<T>"`) placed in tag context slots beyond sentence edges.
pub const SCRDR_TAG_SENTINEL: &str = "<T>";

/// Binary boundary action predicted by a Single Classification Ripple Down Rules ([`ScrdrTree`]) node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScrdrAction {
    /// Begin a new word at the current syllable (`B`).
    BeginWord,
    /// Join the current syllable to the preceding word (`I`).
    InsideWord,
}

impl ScrdrAction {
    /// Returns the canonical single-letter `.RDR` tag representation (`"B"` or `"I"`).
    #[must_use]
    pub const fn as_tag_str(self) -> &'static str {
        match self {
            Self::BeginWord => "B",
            Self::InsideWord => "I",
        }
    }

    /// Parses a single-letter `.RDR` boundary tag (`"B"` or `"I"`).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `raw` is neither `"B"` nor `"I"`.
    pub fn parse_tag(raw: &str) -> Result<Self> {
        match raw {
            "B" => Ok(Self::BeginWord),
            "I" => Ok(Self::InsideWord),
            other => Err(SpacyError::InvalidInput(format!(
                "unknown SCRDR boundary conclusion '{other}' (expected 'B' or 'I')"
            ))),
        }
    }
}

/// Ten context attributes inspected across the 5-syllable sliding window `[i - 2 ..= i + 2]`.
///
/// Corresponds to the 10-element `FWObject.context` array in upstream `RDRsegmenter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScrdrSlot {
    /// Initial boundary tag (`"B"` or `"I"`) at current syllable `i` (`object.tag`, `FWObject[0]`).
    Tag,
    /// Lowercased syllable surface at current syllable `i` (`object.word`, `FWObject[1]`).
    Word,
    /// Lowercased syllable at `i - 1`, or [`SCRDR_WORD_SENTINEL`] (`object.prevWord1`, `FWObject[2]`).
    PrevWord1,
    /// Initial boundary tag at `i - 1`, or [`SCRDR_TAG_SENTINEL`] (`object.prevTag1`, `FWObject[3]`).
    PrevTag1,
    /// Lowercased syllable at `i - 2`, or [`SCRDR_WORD_SENTINEL`] (`object.prevWord2`, `FWObject[4]`).
    PrevWord2,
    /// Initial boundary tag at `i - 2`, or [`SCRDR_TAG_SENTINEL`] (`object.prevTag2`, `FWObject[5]`).
    PrevTag2,
    /// Lowercased syllable at `i + 1`, or [`SCRDR_WORD_SENTINEL`] (`object.nextWord1`, `FWObject[6]`).
    NextWord1,
    /// Initial boundary tag at `i + 1`, or [`SCRDR_TAG_SENTINEL`] (`object.nextTag1`, `FWObject[7]`).
    NextTag1,
    /// Lowercased syllable at `i + 2`, or [`SCRDR_WORD_SENTINEL`] (`object.nextWord2`, `FWObject[8]`).
    NextWord2,
    /// Initial boundary tag at `i + 2`, or [`SCRDR_TAG_SENTINEL`] (`object.nextTag2`, `FWObject[9]`).
    NextTag2,
}

impl ScrdrSlot {
    /// Parses an `object.<attr>` field name into a typed [`ScrdrSlot`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `attr` is not one of the 10 supported window attributes.
    pub fn parse_attr(attr: &str) -> Result<Self> {
        match attr {
            "tag" => Ok(Self::Tag),
            "word" => Ok(Self::Word),
            "prevWord1" => Ok(Self::PrevWord1),
            "prevTag1" => Ok(Self::PrevTag1),
            "prevWord2" => Ok(Self::PrevWord2),
            "prevTag2" => Ok(Self::PrevTag2),
            "nextWord1" => Ok(Self::NextWord1),
            "nextTag1" => Ok(Self::NextTag1),
            "nextWord2" => Ok(Self::NextWord2),
            "nextTag2" => Ok(Self::NextTag2),
            other => Err(SpacyError::InvalidInput(format!(
                "unknown SCRDR context slot 'object.{other}'"
            ))),
        }
    }

    /// Returns the canonical `.RDR` attribute identifier (without the `"object."` prefix).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::Tag => "tag",
            Self::Word => "word",
            Self::PrevWord1 => "prevWord1",
            Self::PrevTag1 => "prevTag1",
            Self::PrevWord2 => "prevWord2",
            Self::PrevTag2 => "prevTag2",
            Self::NextWord1 => "nextWord1",
            Self::NextTag1 => "nextTag1",
            Self::NextWord2 => "nextWord2",
            Self::NextTag2 => "nextTag2",
        }
    }

    /// Returns `true` when this slot compares lowercased syllable strings rather than `B`/`I` tags.
    #[must_use]
    pub const fn is_word_slot(self) -> bool {
        matches!(
            self,
            Self::Word | Self::PrevWord1 | Self::PrevWord2 | Self::NextWord1 | Self::NextWord2
        )
    }

    /// Returns the boundary sentinel mapped from `""` literals for this slot (`"<W>"` or `"<T>"`).
    #[must_use]
    pub const fn boundary_sentinel(self) -> &'static str {
        if self.is_word_slot() {
            SCRDR_WORD_SENTINEL
        } else {
            SCRDR_TAG_SENTINEL
        }
    }
}

/// Comparison operator inside an atomic [`ScrdrPredicate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScrdrOperator {
    /// Exact string equality (`==`).
    Eq,
    /// Exact string inequality (`!=`).
    Ne,
}

impl ScrdrOperator {
    /// Returns the `.RDR` operator token (`"=="` or `"!="`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
        }
    }
}

/// Precompiled atomic comparison clause referencing an interned slice in [`ScrdrTree`]'s symbol pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScrdrPredicate {
    /// Context window attribute tested by this clause.
    pub slot: ScrdrSlot,
    /// Equality or inequality comparison operator.
    pub operator: ScrdrOperator,
    symbol_offset: u32,
    symbol_len: u32,
}

impl ScrdrPredicate {
    /// Returns the context slot inspected by this predicate.
    #[must_use]
    pub const fn slot(&self) -> ScrdrSlot {
        self.slot
    }

    /// Returns the comparison operator applied by this predicate.
    #[must_use]
    pub const fn operator(&self) -> ScrdrOperator {
        self.operator
    }
}

/// Zero-allocation 5-syllable sliding window (`[i - 2, i - 1, i, i + 1, i + 2]`) evaluated by [`ScrdrTree`].
///
/// All word fields borrow lowercased syllable strings (matching `WordTag.word` in upstream
/// `RDRsegmenter`), while out-of-bounds positions borrow [`SCRDR_WORD_SENTINEL`] (`"<W>"`) and
/// [`SCRDR_TAG_SENTINEL`] (`"<T>"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScrdrContext<'a> {
    /// Lowercased syllable at `i - 2`, or [`SCRDR_WORD_SENTINEL`] when `i < 2`.
    pub prev_word2: &'a str,
    /// Initial tag at `i - 2` (`"B"` / `"I"`), or [`SCRDR_TAG_SENTINEL`] when `i < 2`.
    pub prev_tag2: &'a str,
    /// Lowercased syllable at `i - 1`, or [`SCRDR_WORD_SENTINEL`] when `i < 1`.
    pub prev_word1: &'a str,
    /// Initial tag at `i - 1` (`"B"` / `"I"`), or [`SCRDR_TAG_SENTINEL`] when `i < 1`.
    pub prev_tag1: &'a str,
    /// Lowercased syllable at the current index `i`.
    pub word: &'a str,
    /// Initial boundary action assigned to the current syllable `i`.
    pub initial_action: ScrdrAction,
    /// Lowercased syllable at `i + 1`, or [`SCRDR_WORD_SENTINEL`] when `i + 1 >= len`.
    pub next_word1: &'a str,
    /// Initial tag at `i + 1` (`"B"` / `"I"`), or [`SCRDR_TAG_SENTINEL`] when `i + 1 >= len`.
    pub next_tag1: &'a str,
    /// Lowercased syllable at `i + 2`, or [`SCRDR_WORD_SENTINEL`] when `i + 2 >= len`.
    pub next_word2: &'a str,
    /// Initial tag at `i + 2` (`"B"` / `"I"`), or [`SCRDR_TAG_SENTINEL`] when `i + 2 >= len`.
    pub next_tag2: &'a str,
}

impl<'a> ScrdrContext<'a> {
    /// Builds a single-syllable [`ScrdrContext`] surrounded by sentence-boundary sentinels.
    #[must_use]
    pub const fn single(word: &'a str, initial_action: ScrdrAction) -> Self {
        Self {
            prev_word2: SCRDR_WORD_SENTINEL,
            prev_tag2: SCRDR_TAG_SENTINEL,
            prev_word1: SCRDR_WORD_SENTINEL,
            prev_tag1: SCRDR_TAG_SENTINEL,
            word,
            initial_action,
            next_word1: SCRDR_WORD_SENTINEL,
            next_tag1: SCRDR_TAG_SENTINEL,
            next_word2: SCRDR_WORD_SENTINEL,
            next_tag2: SCRDR_TAG_SENTINEL,
        }
    }

    /// Borrows the 5-syllable sliding window centered at `index` from `lower_words` and `initial_tags`
    /// without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `lower_words.len() != initial_tags.len()` or if
    /// `index >= lower_words.len()`.
    pub fn from_window<S: AsRef<str>>(
        lower_words: &'a [S],
        initial_tags: &[ScrdrAction],
        index: usize,
    ) -> Result<Self> {
        let len = lower_words.len();
        if len != initial_tags.len() {
            return Err(SpacyError::InvalidInput(format!(
                "SCRDR lower_words length ({len}) does not match initial_tags length ({})",
                initial_tags.len()
            )));
        }
        if index >= len {
            return Err(SpacyError::InvalidInput(format!(
                "SCRDR window index {index} out of bounds for sequence length {len}"
            )));
        }

        let (prev_word2, prev_tag2) = if index >= 2 {
            (
                lower_words[index - 2].as_ref(),
                initial_tags[index - 2].as_tag_str(),
            )
        } else {
            (SCRDR_WORD_SENTINEL, SCRDR_TAG_SENTINEL)
        };

        let (prev_word1, prev_tag1) = if index >= 1 {
            (
                lower_words[index - 1].as_ref(),
                initial_tags[index - 1].as_tag_str(),
            )
        } else {
            (SCRDR_WORD_SENTINEL, SCRDR_TAG_SENTINEL)
        };

        let (next_word1, next_tag1) = if index + 1 < len {
            (
                lower_words[index + 1].as_ref(),
                initial_tags[index + 1].as_tag_str(),
            )
        } else {
            (SCRDR_WORD_SENTINEL, SCRDR_TAG_SENTINEL)
        };

        let (next_word2, next_tag2) = if index + 2 < len {
            (
                lower_words[index + 2].as_ref(),
                initial_tags[index + 2].as_tag_str(),
            )
        } else {
            (SCRDR_WORD_SENTINEL, SCRDR_TAG_SENTINEL)
        };

        Ok(Self {
            prev_word2,
            prev_tag2,
            prev_word1,
            prev_tag1,
            word: lower_words[index].as_ref(),
            initial_action: initial_tags[index],
            next_word1,
            next_tag1,
            next_word2,
            next_tag2,
        })
    }

    /// Returns the borrowed string slice for `slot` within this window.
    #[must_use]
    pub const fn slot_value(&self, slot: ScrdrSlot) -> &'a str {
        match slot {
            ScrdrSlot::Tag => self.initial_action.as_tag_str(),
            ScrdrSlot::Word => self.word,
            ScrdrSlot::PrevWord1 => self.prev_word1,
            ScrdrSlot::PrevTag1 => self.prev_tag1,
            ScrdrSlot::PrevWord2 => self.prev_word2,
            ScrdrSlot::PrevTag2 => self.prev_tag2,
            ScrdrSlot::NextWord1 => self.next_word1,
            ScrdrSlot::NextTag1 => self.next_tag1,
            ScrdrSlot::NextWord2 => self.next_word2,
            ScrdrSlot::NextTag2 => self.next_tag2,
        }
    }
}

/// Single immutable rule node inside a flat-arena [`ScrdrTree`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScrdrNode {
    /// Human-readable context predicate expression evaluated at this node.
    pub condition: Box<str>,
    /// Boundary decision applied when `condition` holds and no `except_child` overrides it.
    pub action: ScrdrAction,
    /// Optional arena index of the exception child node (`if-true` refinement branch).
    pub except_child: Option<u32>,
    /// Optional arena index of the sibling fallback node (`if-false` branch).
    pub else_sibling: Option<u32>,
}

impl ScrdrNode {
    /// Creates an [`ScrdrNode`] with explicit flat-arena branch indices.
    #[must_use]
    pub fn new(
        condition: impl Into<Box<str>>,
        action: ScrdrAction,
        except_child: Option<u32>,
        else_sibling: Option<u32>,
    ) -> Self {
        Self {
            condition: condition.into(),
            action,
            except_child,
            else_sibling,
        }
    }

    /// Returns [`Self::else_sibling`] under upstream SCRDR `elseChild` naming.
    #[must_use]
    pub const fn else_child(&self) -> Option<u32> {
        self.else_sibling
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ScrdrTree>();
};

/// Immutable, thread-safe flat-arena Single Classification Ripple Down Rules tree.
///
/// # Thread Safety & Determinism
///
/// Stores all nodes, precompiled conjunction predicates, and deduplicated symbol literals in
/// immutable `Arc` slices without recursive heap pointers or interior mutability, enabling
/// lock-free `Send + Sync` evaluation and deterministic drop without stack overflow.
#[derive(Debug, Clone)]
pub struct ScrdrTree {
    nodes: Arc<[ScrdrNode]>,
    predicate_ranges: Arc<[Range<usize>]>,
    predicates: Arc<[ScrdrPredicate]>,
    symbol_pool: Arc<str>,
    root_conclusion: Option<ScrdrAction>,
    default_action: ScrdrAction,
}

impl Default for ScrdrTree {
    fn default() -> Self {
        Self::empty()
    }
}

impl ScrdrTree {
    /// Creates an empty passthrough [`ScrdrTree`] (`default_action` = [`ScrdrAction::BeginWord`]).
    ///
    /// When evaluated, an empty passthrough tree preserves `ctx.initial_action` unchanged.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            nodes: Arc::from([]),
            predicate_ranges: Arc::from([]),
            predicates: Arc::from([]),
            symbol_pool: Arc::from(""),
            root_conclusion: None,
            default_action: ScrdrAction::BeginWord,
        }
    }

    /// Creates an [`ScrdrTree`] from pre-built [`ScrdrNode`] records and `default_action`.
    ///
    /// Compiles each node's `condition` expression (`"True"` or `.RDR` conjunction clauses) into
    /// the internal flat predicate arena. Unparseable condition strings are marked non-matching;
    /// prefer [`Self::try_from_nodes`] or [`Self::parse_rdr_str`] when strict syntax validation is
    /// required.
    #[must_use]
    pub fn new(nodes: Vec<ScrdrNode>, default_action: ScrdrAction) -> Self {
        let mut pool = SymbolPoolBuilder::new();
        let mut predicates = Vec::new();
        let mut predicate_ranges = Vec::with_capacity(nodes.len());
        let mut unmatchable_mask = Vec::with_capacity(nodes.len());

        for node in &nodes {
            let trimmed = node.condition.trim();
            let start = predicates.len();
            if trimmed == "True" {
                predicate_ranges.push(start..start);
                unmatchable_mask.push(false);
            } else if parse_condition_conjunction(trimmed, 0, &mut pool, &mut predicates).is_ok() {
                let end = predicates.len();
                predicate_ranges.push(start..end);
                unmatchable_mask.push(false);
            } else {
                predicates.truncate(start);
                if let Ok((off, len)) = pool.intern("\u{0}__UNMATCHABLE__") {
                    predicates.push(ScrdrPredicate {
                        slot: ScrdrSlot::Tag,
                        operator: ScrdrOperator::Eq,
                        symbol_offset: off,
                        symbol_len: len,
                    });
                    predicate_ranges.push(start..(start + 1));
                } else {
                    predicate_ranges.push(start..start);
                }
                unmatchable_mask.push(true);
            }
        }
        let _ = unmatchable_mask;

        Self {
            nodes: Arc::from(nodes),
            predicate_ranges: Arc::from(predicate_ranges),
            predicates: Arc::from(predicates),
            symbol_pool: pool.finish(),
            root_conclusion: Some(default_action),
            default_action,
        }
    }

    /// Validates and compiles pre-built [`ScrdrNode`] records into a flat-arena [`ScrdrTree`].
    ///
    /// Pass `root_conclusion = None` to model the standard `.RDR` `"NN"` passthrough root (keeping
    /// `ctx.initial_action` when no rule node fires), or `Some(action)` to force a fallback action.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any `node.condition` fails `.RDR` clause syntax
    /// parsing or if any `except_child` / `else_sibling` index exceeds `nodes.len()`.
    pub fn try_from_nodes(
        nodes: Vec<ScrdrNode>,
        root_conclusion: Option<ScrdrAction>,
    ) -> Result<Self> {
        let node_count = nodes.len();
        let mut pool = SymbolPoolBuilder::new();
        let mut predicates = Vec::new();
        let mut predicate_ranges = Vec::with_capacity(node_count);

        for (idx, node) in nodes.iter().enumerate() {
            if let Some(ex) = node.except_child
                && (ex as usize) >= node_count
            {
                return Err(SpacyError::InvalidInput(format!(
                    "SCRDR node[{idx}] except_child index {ex} out of bounds for {node_count} nodes"
                )));
            }
            if let Some(el) = node.else_sibling
                && (el as usize) >= node_count
            {
                return Err(SpacyError::InvalidInput(format!(
                    "SCRDR node[{idx}] else_sibling index {el} out of bounds for {node_count} nodes"
                )));
            }

            let trimmed = node.condition.trim();
            let start = predicates.len();
            if trimmed != "True" {
                parse_condition_conjunction(trimmed, idx + 1, &mut pool, &mut predicates)?;
            }
            let end = predicates.len();
            predicate_ranges.push(start..end);
        }

        let default_action = root_conclusion.unwrap_or(ScrdrAction::BeginWord);
        Ok(Self {
            nodes: Arc::from(nodes),
            predicate_ranges: Arc::from(predicate_ranges),
            predicates: Arc::from(predicates),
            symbol_pool: pool.finish(),
            root_conclusion,
            default_action,
        })
    }

    /// Parses an `RDRsegmenter`-compatible `.RDR` text ruleset into an immutable [`ScrdrTree`].
    ///
    /// Enforces [`SegmenterLimits::max_resource_bytes`], [`SegmenterLimits::max_lexicon_entries`],
    /// and [`MAX_SCRDR_DEPTH`] (`64`), skips blank lines and `"cc:"` cornerstone comments, maps
    /// `""` literals to [`SCRDR_WORD_SENTINEL`] / [`SCRDR_TAG_SENTINEL`], and rejects malformed
    /// indentation jumps, unknown slots, or broken quotes without silent fallback.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `content` exceeds size/entry/depth limits, lacks a
    /// valid depth-0 root line, jumps more than one tab level forward, or contains invalid rule syntax.
    pub fn parse_rdr_str(content: &str, limits: &SegmenterLimits) -> Result<Self> {
        limits.validate_resource_len(content.len())?;

        let stripped = content.strip_prefix('\u{FEFF}').unwrap_or(content);
        let mut nodes: Vec<ScrdrNode> = Vec::new();
        let mut predicate_ranges: Vec<Range<usize>> = Vec::new();
        let mut predicates: Vec<ScrdrPredicate> = Vec::new();
        let mut pool = SymbolPoolBuilder::new();

        // Active ancestor node index at each 1-based depth (`ancestors[d - 1]` sits at `depth == d`).
        let mut ancestors: Vec<usize> = Vec::new();
        let mut saw_root = false;
        let mut root_conclusion: Option<ScrdrAction> = None;

        for (zero_idx, raw_line) in stripped.lines().enumerate() {
            let line_no = zero_idx + 1;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with("cc:") {
                continue;
            }

            let depth = raw_line.bytes().take_while(|&b| b == b'\t').count();
            let after_tabs = &raw_line[depth..];
            if after_tabs.starts_with(' ') || after_tabs.starts_with('\t') {
                return Err(SpacyError::InvalidInput(format!(
                    "mixed space and tab indentation in .RDR rule at line {line_no}"
                )));
            }

            if !saw_root {
                if depth != 0 {
                    return Err(SpacyError::InvalidInput(format!(
                        "expected depth-0 root rule at line {line_no}, found tab depth {depth}"
                    )));
                }
                let (lhs, rhs) = split_rule_colon(after_tabs.trim(), line_no)?;
                if lhs != "True" {
                    return Err(SpacyError::InvalidInput(format!(
                        "expected root condition 'True' at line {line_no}, found '{lhs}'"
                    )));
                }
                let root_tag = parse_conclusion_rhs(rhs, line_no)?;
                root_conclusion = match root_tag.as_str() {
                    "NN" => None,
                    "B" => Some(ScrdrAction::BeginWord),
                    "I" => Some(ScrdrAction::InsideWord),
                    other => {
                        return Err(SpacyError::InvalidInput(format!(
                            "invalid root conclusion '{other}' at line {line_no} (expected 'NN', 'B', or 'I')"
                        )));
                    }
                };
                saw_root = true;
                continue;
            }

            if depth == 0 {
                return Err(SpacyError::InvalidInput(format!(
                    "unexpected additional depth-0 rule at line {line_no}"
                )));
            }
            if depth > MAX_SCRDR_DEPTH {
                return Err(SpacyError::InvalidInput(format!(
                    "SCRDR rule depth {depth} at line {line_no} exceeds MAX_SCRDR_DEPTH ({MAX_SCRDR_DEPTH})"
                )));
            }
            if depth > ancestors.len() + 1 {
                return Err(SpacyError::InvalidInput(format!(
                    "invalid SCRDR indentation jump from depth {} to {depth} at line {line_no}",
                    ancestors.len()
                )));
            }

            let next_count = nodes.len().saturating_add(1);
            limits.validate_entry_count(next_count)?;
            let new_idx = nodes.len();
            let new_idx_u32 = u32::try_from(new_idx).map_err(|_| {
                SpacyError::InvalidInput(String::from("SCRDR node count exceeds u32::MAX"))
            })?;

            let rule_body = after_tabs.trim();
            let (lhs, rhs) = split_rule_colon(rule_body, line_no)?;
            let concl_raw = parse_conclusion_rhs(rhs, line_no)?;
            let action = ScrdrAction::parse_tag(&concl_raw).map_err(|_| {
                SpacyError::InvalidInput(format!(
                    "invalid SCRDR rule conclusion '{concl_raw}' at line {line_no} (expected 'B' or 'I')"
                ))
            })?;

            let pred_start = predicates.len();
            parse_condition_conjunction(lhs, line_no, &mut pool, &mut predicates)?;
            let pred_end = predicates.len();

            nodes.push(ScrdrNode {
                condition: lhs.into(),
                action,
                except_child: None,
                else_sibling: None,
            });
            predicate_ranges.push(pred_start..pred_end);

            if depth == ancestors.len() + 1 {
                if depth >= 2 {
                    let parent_idx = ancestors[depth - 2];
                    nodes[parent_idx].except_child = Some(new_idx_u32);
                }
                ancestors.push(new_idx);
            } else {
                let prev_at_depth = ancestors[depth - 1];
                nodes[prev_at_depth].else_sibling = Some(new_idx_u32);
                ancestors[depth - 1] = new_idx;
                ancestors.truncate(depth);
            }
        }

        if !saw_root {
            return Err(SpacyError::InvalidInput(String::from(
                "empty .RDR rule input: missing depth-0 root rule",
            )));
        }

        let default_action = root_conclusion.unwrap_or(ScrdrAction::BeginWord);
        Ok(Self {
            nodes: Arc::from(nodes),
            predicate_ranges: Arc::from(predicate_ranges),
            predicates: Arc::from(predicates),
            symbol_pool: pool.finish(),
            root_conclusion,
            default_action,
        })
    }

    /// Loads and parses an external `.RDR` rule file from `path` via [`BoundedResourceLoader::read_file_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] on file open/read errors, or [`SpacyError::InvalidInput`] if
    /// byte/entry/depth limits are exceeded, UTF-8 decoding fails, or `.RDR` syntax is invalid.
    pub fn from_rdr_file(path: impl AsRef<Path>, limits: &SegmenterLimits) -> Result<Self> {
        let raw = BoundedResourceLoader::new(*limits).read_file_bytes(path)?;
        let content = std::str::from_utf8(&raw).map_err(|e| {
            SpacyError::InvalidInput(format!("invalid UTF-8 in .RDR rule file: {e}"))
        })?;
        Self::parse_rdr_str(content, limits)
    }

    /// Returns the number of depth `>= 1` rule nodes in this tree.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if this tree contains zero depth `>= 1` rule nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns the fallback [`ScrdrAction`] configured on this tree.
    #[must_use]
    pub const fn default_action(&self) -> ScrdrAction {
        self.default_action
    }

    /// Returns `true` when the depth-0 root preserves `ctx.initial_action` (`"NN"` root) upon no match.
    #[must_use]
    pub const fn is_passthrough_root(&self) -> bool {
        self.root_conclusion.is_none()
    }

    /// Borrows the flat arena of [`ScrdrNode`] records.
    #[must_use]
    pub fn nodes(&self) -> &[ScrdrNode] {
        &self.nodes
    }

    /// Borrows the precompiled conjunction predicates for `node_index`.
    #[must_use]
    pub fn node_predicates(&self, node_index: usize) -> Option<&[ScrdrPredicate]> {
        let range = self.predicate_ranges.get(node_index)?.clone();
        self.predicates.get(range)
    }

    /// Resolves the interned expected string literal referenced by `predicate`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `predicate` does not point to a valid UTF-8 slice
    /// inside this tree's symbol pool.
    pub fn predicate_expected(&self, predicate: &ScrdrPredicate) -> Result<&str> {
        let start = predicate.symbol_offset as usize;
        let end = start.saturating_add(predicate.symbol_len as usize);
        self.symbol_pool.get(start..end).ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "SCRDR symbol slice ({start}..{end}) out of bounds for pool length {}",
                self.symbol_pool.len()
            ))
        })
    }

    /// Evaluates this [`ScrdrTree`] non-recursively against a 5-syllable [`ScrdrContext`] without
    /// heap allocation.
    ///
    /// Traverses `except_child` on satisfied conditions (recording `last_fired_action`) and
    /// `else_sibling` on unsatisfied conditions. When no rule node fires and the root is a
    /// passthrough `"NN"` rule, returns `ctx.initial_action` unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if the number of visited nodes exceeds
    /// [`SegmenterLimits::max_lattice_edges_per_chunk`] or if an arena index is out of bounds.
    pub fn evaluate(
        &self,
        ctx: &ScrdrContext<'_>,
        limits: &SegmenterLimits,
    ) -> Result<ScrdrAction> {
        let mut last_fired_action: Option<ScrdrAction> = self.root_conclusion;
        let mut current: Option<u32> = if self.nodes.is_empty() { None } else { Some(0) };
        let mut visited_nodes = 0usize;

        while let Some(idx_u32) = current {
            visited_nodes = visited_nodes.saturating_add(1);
            limits.validate_lattice_edges(visited_nodes)?;

            let idx = idx_u32 as usize;
            let Some(node) = self.nodes.get(idx) else {
                return Err(SpacyError::InvalidInput(format!(
                    "SCRDR node index {idx} out of bounds for arena length {}",
                    self.nodes.len()
                )));
            };

            if self.is_node_satisfied(idx, ctx)? {
                last_fired_action = Some(node.action);
                current = node.except_child;
            } else {
                current = node.else_sibling;
            }
        }

        Ok(last_fired_action.unwrap_or(ctx.initial_action))
    }

    /// Evaluates a sentence of lowercased syllables left-to-right without mutating `initial_tags`
    /// in place, matching upstream `RDRsegmenter.segmentTokenizedString`.
    ///
    /// Subsequent syllables always inspect the unmodified `initial_tags` in `prevTag1` and
    /// `prevTag2` slots regardless of rule overrides fired at earlier positions.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `lower_words.len() != initial_tags.len()` or if
    /// node evaluation exceeds [`SegmenterLimits::max_lattice_edges_per_chunk`].
    pub fn evaluate_sequence<S: AsRef<str>>(
        &self,
        lower_words: &[S],
        initial_tags: &[ScrdrAction],
        limits: &SegmenterLimits,
    ) -> Result<Vec<ScrdrAction>> {
        if lower_words.len() != initial_tags.len() {
            return Err(SpacyError::InvalidInput(format!(
                "SCRDR lower_words length ({}) does not match initial_tags length ({})",
                lower_words.len(),
                initial_tags.len()
            )));
        }
        let mut out = Vec::with_capacity(lower_words.len());
        for idx in 0..lower_words.len() {
            let ctx = ScrdrContext::from_window(lower_words, initial_tags, idx)?;
            out.push(self.evaluate(&ctx, limits)?);
        }
        Ok(out)
    }

    fn is_node_satisfied(&self, node_idx: usize, ctx: &ScrdrContext<'_>) -> Result<bool> {
        let Some(range) = self.predicate_ranges.get(node_idx) else {
            return Err(SpacyError::InvalidInput(format!(
                "missing predicate range for SCRDR node {node_idx}"
            )));
        };
        let Some(clauses) = self.predicates.get(range.clone()) else {
            return Err(SpacyError::InvalidInput(format!(
                "predicate range ({}..{}) out of bounds for SCRDR node {node_idx}",
                range.start, range.end
            )));
        };

        for clause in clauses {
            let expected = self.predicate_expected(clause)?;
            let actual = ctx.slot_value(clause.slot);
            let matched = match clause.operator {
                ScrdrOperator::Eq => actual == expected,
                ScrdrOperator::Ne => actual != expected,
            };
            if !matched {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

struct SymbolPoolBuilder {
    buf: String,
    interned: BTreeMap<String, (u32, u32)>,
}

impl SymbolPoolBuilder {
    fn new() -> Self {
        Self {
            buf: String::new(),
            interned: BTreeMap::new(),
        }
    }

    fn intern(&mut self, symbol: &str) -> Result<(u32, u32)> {
        if let Some(&span) = self.interned.get(symbol) {
            return Ok(span);
        }
        let offset = u32::try_from(self.buf.len()).map_err(|_| {
            SpacyError::InvalidInput(String::from("SCRDR symbol pool offset exceeds u32::MAX"))
        })?;
        let len = u32::try_from(symbol.len()).map_err(|_| {
            SpacyError::InvalidInput(String::from("SCRDR symbol length exceeds u32::MAX"))
        })?;
        self.buf.push_str(symbol);
        self.buf.len().checked_add(0).ok_or_else(|| {
            SpacyError::InvalidInput(String::from("SCRDR symbol pool size overflow"))
        })?;
        self.interned.insert(String::from(symbol), (offset, len));
        Ok((offset, len))
    }

    fn finish(self) -> Arc<str> {
        Arc::from(self.buf)
    }
}

fn split_rule_colon(line: &str, line_no: usize) -> Result<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut split_at: Option<usize> = None;

    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
            i += 1;
            continue;
        }

        if b == b'"' {
            in_quotes = true;
            i += 1;
            continue;
        }

        if line[i..].starts_with(" : ") {
            if split_at.is_some() {
                return Err(SpacyError::InvalidInput(format!(
                    "multiple ' : ' delimiters in .RDR rule at line {line_no}"
                )));
            }
            split_at = Some(i);
            i += 3;
            continue;
        }
        i += 1;
    }

    if in_quotes {
        return Err(SpacyError::InvalidInput(format!(
            "unclosed double quote in .RDR rule at line {line_no}"
        )));
    }

    let Some(pos) = split_at else {
        return Err(SpacyError::InvalidInput(format!(
            "missing ' : ' delimiter in .RDR rule at line {line_no}"
        )));
    };
    let lhs = line[..pos].trim();
    let rhs = line[(pos + 3)..].trim();
    if lhs.is_empty() || rhs.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "empty condition or conclusion in .RDR rule at line {line_no}"
        )));
    }
    Ok((lhs, rhs))
}

fn parse_conclusion_rhs(rhs: &str, line_no: usize) -> Result<String> {
    let after_key = rhs
        .trim()
        .strip_prefix("object.conclusion")
        .ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "expected 'object.conclusion = \"...\"' at line {line_no}, found '{rhs}'"
            ))
        })?
        .trim_start();
    let after_eq = after_key
        .strip_prefix('=')
        .ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "missing '=' in SCRDR conclusion at line {line_no}: '{rhs}'"
            ))
        })?
        .trim();
    if after_eq.starts_with('=') {
        return Err(SpacyError::InvalidInput(format!(
            "expected '=' rather than '==' in SCRDR conclusion at line {line_no}"
        )));
    }
    parse_quoted_literal(after_eq, line_no)
}

fn parse_condition_conjunction(
    lhs: &str,
    line_no: usize,
    pool: &mut SymbolPoolBuilder,
    out_predicates: &mut Vec<ScrdrPredicate>,
) -> Result<()> {
    let clauses = split_conjunction_clauses(lhs, line_no)?;
    if clauses.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "empty SCRDR condition at line {line_no}"
        )));
    }

    for raw_clause in clauses {
        let clause = raw_clause.trim();
        let after_obj = clause.strip_prefix("object.").ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "SCRDR condition clause '{clause}' at line {line_no} must start with 'object.'"
            ))
        })?;

        let attr_len = after_obj
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        if attr_len == 0 {
            return Err(SpacyError::InvalidInput(format!(
                "missing slot name after 'object.' in clause '{clause}' at line {line_no}"
            )));
        }
        let attr_name = &after_obj[..attr_len];
        let slot = ScrdrSlot::parse_attr(attr_name)
            .map_err(|e| SpacyError::InvalidInput(format!("{e} at line {line_no}")))?;

        let after_attr = after_obj[attr_len..].trim_start();
        let (operator, after_op) = if let Some(rest) = after_attr.strip_prefix("==") {
            (ScrdrOperator::Eq, rest.trim())
        } else if let Some(rest) = after_attr.strip_prefix("!=") {
            (ScrdrOperator::Ne, rest.trim())
        } else {
            return Err(SpacyError::InvalidInput(format!(
                "expected '==' or '!=' operator in SCRDR clause '{clause}' at line {line_no}"
            )));
        };

        let raw_val = parse_quoted_literal(after_op, line_no)?;
        let effective_val = if raw_val.is_empty() {
            slot.boundary_sentinel()
        } else {
            raw_val.as_str()
        };
        let (symbol_offset, symbol_len) = pool.intern(effective_val)?;
        out_predicates.push(ScrdrPredicate {
            slot,
            operator,
            symbol_offset,
            symbol_len,
        });
    }

    Ok(())
}

fn split_conjunction_clauses(lhs: &str, line_no: usize) -> Result<Vec<&str>> {
    let bytes = lhs.as_bytes();
    let mut clauses = Vec::new();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut seg_start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
            i += 1;
            continue;
        }

        if b == b'"' {
            in_quotes = true;
            i += 1;
            continue;
        }

        if lhs[i..].starts_with(" and ") {
            let part = lhs[seg_start..i].trim();
            if part.is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "empty conjunction operand in SCRDR condition at line {line_no}"
                )));
            }
            clauses.push(part);
            i += 5;
            seg_start = i;
            continue;
        }
        i += 1;
    }

    if in_quotes {
        return Err(SpacyError::InvalidInput(format!(
            "unclosed double quote in SCRDR condition at line {line_no}"
        )));
    }

    let tail = lhs[seg_start..].trim();
    if tail.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "trailing 'and' without operand in SCRDR condition at line {line_no}"
        )));
    }
    clauses.push(tail);
    Ok(clauses)
}

fn parse_quoted_literal(raw: &str, line_no: usize) -> Result<String> {
    let Some(inner) = raw.strip_prefix('"') else {
        return Err(SpacyError::InvalidInput(format!(
            "expected quoted string literal at line {line_no}, found '{raw}'"
        )));
    };

    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.char_indices();
    let mut closed_end: Option<usize> = None;

    while let Some((idx, ch)) = chars.next() {
        if ch == '\\' {
            let Some((_, esc)) = chars.next() else {
                return Err(SpacyError::InvalidInput(format!(
                    "dangling backslash escape in string literal at line {line_no}"
                )));
            };
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                't' => out.push('\t'),
                'n' => out.push('\n'),
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
        } else if ch == '"' {
            closed_end = Some(idx + 1);
            break;
        } else {
            out.push(ch);
        }
    }

    let Some(after_quote) = closed_end else {
        return Err(SpacyError::InvalidInput(format!(
            "unclosed string literal at line {line_no}: '{raw}'"
        )));
    };
    if !inner[after_quote..].trim().is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "unexpected trailing characters after string literal at line {line_no}: '{}'",
            &inner[after_quote..]
        )));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice_tokens<'a>(text: &'a str, ranges: &[Range<usize>]) -> Vec<&'a str> {
        ranges.iter().map(|r| &text[r.clone()]).collect()
    }

    #[test]
    fn iter_nonempty_lines_splits_only_lf_and_crlf_preserving_mixed_scripts() {
        assert!(iter_nonempty_lines("").next().is_none());
        assert!(iter_nonempty_lines("\n\r\n\n").next().is_none());

        let text = "\r\nB超 100%\r\n\nHelloๆ\t1,234.5\nstandalone\rcr\n";
        let lines: Vec<(usize, &str)> = iter_nonempty_lines(text).collect();
        assert_eq!(
            lines,
            vec![
                (2, "B超 100%"),
                (14, "Helloๆ\t1,234.5"),
                (31, "standalone\rcr"),
            ]
        );

        let ranges = line_chunk_ranges(text);
        assert_eq!(
            slice_tokens(text, &ranges),
            vec!["B超 100%", "Helloๆ\t1,234.5", "standalone\rcr"]
        );
    }

    #[test]
    fn shortest_path_solver_respects_boundaries_tie_order_oov_fallback_and_edge_limits() {
        // Explicit adjacency BFS tie-break: first inserted neighbor wins on equal hop count.
        let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        adj.insert(0, vec![1, 2]);
        adj.insert(1, vec![3]);
        adj.insert(2, vec![3]);

        let limits = SegmenterLimits::default();
        let path = DagShortestPathSolver::shortest_hop_path(&adj, 0, 3, &limits)
            .unwrap()
            .unwrap();
        assert_eq!(path, vec![0, 1, 3]);
        assert_eq!(
            DagShortestPathSolver::shortest_hop_path(&adj, 3, 0, &limits).unwrap(),
            None
        );

        let tight = SegmenterLimits::new().with_max_lattice_edges_per_chunk(2);
        assert!(matches!(
            DagShortestPathSolver::shortest_hop_path(&adj, 0, 3, &tight),
            Err(SpacyError::InvalidInput(_))
        ));

        // Boundary-constrained trie shortest path + OOV fallback.
        let trie =
            SafeDoubleArrayTrie::build(&[("ปวด", 1), ("เฉียบ", 1), ("พลัน", 1), ("เฉียบพลัน", 1)])
                .unwrap();
        let text = "ปวด!เฉียบพลัน";
        let mut boundaries = vec![false; text.len() + 1];
        for (idx, _) in text.char_indices() {
            boundaries[idx] = true;
        }
        boundaries[text.len()] = true;
        // Forbid splitting right after 'ป' so "ปวด" or full cluster must be respected.
        let p_end = 'ป'.len_utf8();
        boundaries[p_end] = false;

        let spans =
            DagShortestPathSolver::solve_trie_with_boundaries(&trie, text, &boundaries, &limits)
                .unwrap();
        // "เฉียบพลัน" (1 hop) beats "เฉียบ" + "พลัน" (2 hops); "!" takes single-char fallback.
        assert_eq!(slice_tokens(text, &spans), vec!["ปวด", "!", "เฉียบพลัน"]);

        let tight_trie = SegmenterLimits::new().with_max_lattice_edges_per_chunk(2);
        assert!(matches!(
            DagShortestPathSolver::solve_trie_with_boundaries(
                &trie,
                text,
                &boundaries,
                &tight_trie
            ),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    #[test]
    fn fixed_ln_diff_q40_is_monotonic_accurate_and_dp_breaks_ties_to_longest_end() {
        // Exact compile-time/runtime identity checks without float usage in solver.
        const ZERO_DIFF: i64 = fixed_ln_diff(12_345, 12_345);
        assert_eq!(ZERO_DIFF, 0);
        assert_eq!(fixed_ln_diff(0, 100), fixed_ln_diff(1, 100));
        assert!(fixed_ln_diff(10, 1000) < fixed_ln_diff(20, 1000));

        // ln(2) * 2^40 ~= 762_123_384_785.49 -> rounds to 762_123_384_785.
        let ln2_q40 = fixed_ln_diff(2, 1);
        assert!((ln2_q40 - 762_123_384_785).abs() <= 1);

        // Exact equal-score tie-break:
        // Single edge 0..2 with weight -100 vs 0..1 (-50) + 1..2 (-50) = -100.
        // Larger end_index (2 > 1) must win at vertex 0.
        let edges = vec![
            vec![WeightedDagEdge::new(1, -50), WeightedDagEdge::new(2, -100)],
            vec![WeightedDagEdge::new(2, -50)],
        ];
        let limits = SegmenterLimits::default();
        let chosen = DagWeightedDpSolver::solve_edges(2, &edges, &limits).unwrap();
        assert_eq!(chosen.len(), 1);
        assert_eq!(chosen[0], 0..2);

        // Saturation defense against extreme negative weights without overflow panic.
        let extreme = vec![
            vec![WeightedDagEdge::new(1, i64::MIN / 2 - 10)],
            vec![WeightedDagEdge::new(2, i64::MIN / 2 - 10)],
        ];
        assert_eq!(
            DagWeightedDpSolver::solve_edges(2, &extreme, &limits).unwrap(),
            vec![0..1, 1..2]
        );

        // Frequency-weighted Chinese trie segmentation + OOV single-char fallback + edge cap.
        let trie = SafeDoubleArrayTrie::build(&[
            ("北京", 5000),
            ("清华", 3000),
            ("清华大学", 4500),
            ("大学", 6000),
            ("来到", 4000),
        ])
        .unwrap();
        let zh_text = "我来到北京清华大学";
        let spans =
            DagWeightedDpSolver::solve_trie_frequencies(&trie, zh_text, 100_000, &limits).unwrap();
        assert_eq!(
            slice_tokens(zh_text, &spans),
            vec!["我", "来到", "北京", "清华大学"]
        );

        let tight = SegmenterLimits::new().with_max_lattice_edges_per_chunk(3);
        assert!(matches!(
            DagWeightedDpSolver::solve_trie_frequencies(&trie, zh_text, 100_000, &tight),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    #[test]
    fn bimm_solver_resolves_token_count_single_count_and_bmm_tie_breaks_from_single_trie() {
        let limits = SegmenterLimits::default();
        let bimm = BiMmSolver::new();

        // 1) Fewest total tokens wins:
        // Dict: {"研究", "研究生", "生命"} on "研究生命":
        // FMM -> ["研究生", "命"] (2 tokens, 1 single)
        // BMM -> ["研究", "生命"] (2 tokens, 0 singles) -> BMM wins by single-unit rule (#2)!
        let trie_singles =
            SafeDoubleArrayTrie::build(&[("研究", 1), ("研究生", 1), ("生命", 1)]).unwrap();
        let s1 = "研究生命";
        assert_eq!(
            slice_tokens(s1, &bimm.solve_chars(&trie_singles, s1, &limits).unwrap()),
            vec!["研究", "生命"]
        );

        // 2) Fewest total tokens rule (#1):
        // Text "ABCD", Dict: {"ABC", "BC", "CD"}:
        // FMM -> ["ABC", "D"] (2 tokens)
        // BMM -> ["A", "BC"]? Wait: at end 4, min_start is "CD" (2..4), then at end 2 no match -> ["A", "B", "CD"] (3 tokens).
        // FMM has 2 tokens < 3 tokens, so FMM must win even when PreferBmm is active!
        let trie_count = SafeDoubleArrayTrie::build(&[("ABC", 1), ("CD", 1)]).unwrap();
        assert_eq!(
            slice_tokens(
                "ABCD",
                &bimm.solve_chars(&trie_count, "ABCD", &limits).unwrap()
            ),
            vec!["ABC", "D"]
        );

        // 3) Residual tie-break (#3): equal total tokens (2) AND equal single-unit count (1):
        // Text "乒乓球", Dict: {"乒乓", "乓球"}:
        // FMM -> ["乒乓", "球"] (2 tokens, 1 single)
        // BMM -> ["乒", "乓球"] (2 tokens, 1 single)
        let trie_tie = SafeDoubleArrayTrie::build(&[("乒乓", 1), ("乓球", 1)]).unwrap();
        let s3 = "乒乓球";
        assert_eq!(
            slice_tokens(s3, &bimm.solve_chars(&trie_tie, s3, &limits).unwrap()),
            vec!["乒", "乓球"]
        );
        let fmm_pref = BiMmSolver::with_tie_break(BiMmTieBreak::PreferFmm);
        assert_eq!(
            slice_tokens(s3, &fmm_pref.solve_chars(&trie_tie, s3, &limits).unwrap()),
            vec!["乒乓", "球"]
        );

        // 4) Space-separated syllable units (Vietnamese compound style) + UTF-8 check + edge cap:
        let vi_trie =
            SafeDoubleArrayTrie::build(&[("học sinh", 1), ("sinh giỏi", 1), ("học", 1)]).unwrap();
        let vi_text = "học sinh giỏi";
        let vi_units = vec![0..5, 6..10, 11..17];
        assert_eq!(
            slice_tokens(
                vi_text,
                &bimm
                    .solve_units(&vi_trie, vi_text, &vi_units, &limits)
                    .unwrap()
            ),
            vec!["học", "sinh giỏi"]
        );

        let misaligned_units = vec![0..4, 5..9, 10..15];
        assert!(matches!(
            bimm.solve_units(&vi_trie, vi_text, &misaligned_units, &limits),
            Err(SpacyError::InvalidInput(_))
        ));

        let tight = SegmenterLimits::new().with_max_lattice_edges_per_chunk(1);
        assert!(matches!(
            bimm.solve_units(&vi_trie, vi_text, &vi_units, &tight),
            Err(SpacyError::InvalidInput(_))
        ));
    }

    #[test]
    fn scrdr_tree_parses_multilevel_except_else_sentinels_and_evaluates_non_in_place() {
        let rdr = concat!(
            "\u{FEFF}True : object.conclusion = \"NN\"\r\n",
            "\r\n",
            " \tcc: cornerstone comment skipped before depth-1 rule\n",
            "\tobject.tag == \"I\" : object.conclusion = \"I\"\n",
            "\t\tobject.prevWord1 == \"nhà\" and object.word == \"trường\" : object.conclusion = \"B\"\n",
            "\t\t\tobject.nextWord1 == \"mới\" and object.nextTag2 == \"\" : object.conclusion = \"I\"\n",
            "\t\tobject.word == \"học\" and object.prevWord2 == \"\" and object.nextWord1 != \"tập\" : object.conclusion = \"B\"\n",
            "\tobject.tag == \"B\" : object.conclusion = \"B\"\n",
            " \t\tcc: another cornerstone comment\n",
            "\t\tobject.prevWord1 == \"sinh\" and object.prevTag1 == \"I\" and object.word == \"giỏi\" : object.conclusion = \"I\"\n",
            "\t\tobject.prevWord1 == \"\" and object.prevTag1 == \"\" and object.word == \"đầu\" : object.conclusion = \"B\"\n",
        );

        let limits = SegmenterLimits::default();
        let tree = ScrdrTree::parse_rdr_str(rdr, &limits).unwrap();
        assert!(tree.is_passthrough_root());
        assert_eq!(tree.len(), 7);
        assert_eq!(tree.nodes()[0].except_child, Some(1));
        assert_eq!(tree.nodes()[0].else_sibling, Some(4));
        assert_eq!(tree.nodes()[0].else_child(), Some(4));
        assert_eq!(tree.nodes()[1].except_child, Some(2));
        assert_eq!(tree.nodes()[1].else_sibling, Some(3));
        assert_eq!(tree.nodes()[4].except_child, Some(5));
        assert_eq!(tree.nodes()[5].else_sibling, Some(6));

        // Verify empty-string literal "" was mapped to "<T>" and "<W>" sentinels in symbol pool.
        let n2_preds = tree.node_predicates(2).unwrap();
        assert_eq!(n2_preds[1].slot(), ScrdrSlot::NextTag2);
        assert_eq!(tree.predicate_expected(&n2_preds[1]).unwrap(), "<T>");
        let n3_preds = tree.node_predicates(3).unwrap();
        assert_eq!(n3_preds[1].slot(), ScrdrSlot::PrevWord2);
        assert_eq!(n3_preds[2].operator(), ScrdrOperator::Ne);
        assert_eq!(tree.predicate_expected(&n3_preds[1]).unwrap(), "<W>");

        // Depth-2 fires ("B"), then depth-3 exception overrides back to ("I") when nextWord1 == "mới" at sentence end.
        let words_a = ["nhà", "trường", "mới"];
        let init_a = [
            ScrdrAction::BeginWord,
            ScrdrAction::InsideWord,
            ScrdrAction::BeginWord,
        ];
        let out_a = tree.evaluate_sequence(&words_a, &init_a, &limits).unwrap();
        assert_eq!(
            out_a,
            vec![
                ScrdrAction::BeginWord,
                ScrdrAction::InsideWord,
                ScrdrAction::BeginWord,
            ]
        );

        // Without "mới", depth-3 fails so depth-2 decision ("B") wins.
        let words_b = ["nhà", "trường", "cũ"];
        let out_b = tree.evaluate_sequence(&words_b, &init_a, &limits).unwrap();
        assert_eq!(
            out_b,
            vec![
                ScrdrAction::BeginWord,
                ScrdrAction::BeginWord,
                ScrdrAction::BeginWord,
            ]
        );

        // Non-in-place sequence proof:
        // Syllable 1 ("sinh") initially has tag "I", and node 3 (prevWord2 == "" and word == "học")?
        // Let's test ["đại", "sinh", "giỏi"] with initial tags [B, I, B] and a rule flipping index 1 from I -> B,
        // while index 2 ("giỏi") requires prevTag1 == "I". Because evaluation is non-in-place,
        // index 2 MUST still see prevTag1 == "I" from initial_tags!
        let non_inplace_rdr = concat!(
            "True : object.conclusion = \"NN\"\n",
            "\tobject.tag == \"I\" : object.conclusion = \"I\"\n",
            "\t\tobject.word == \"sinh\" : object.conclusion = \"B\"\n",
            "\tobject.tag == \"B\" : object.conclusion = \"B\"\n",
            "\t\tobject.prevWord1 == \"sinh\" and object.prevTag1 == \"I\" and object.word == \"giỏi\" : object.conclusion = \"I\"\n",
        );
        let nip_tree = ScrdrTree::parse_rdr_str(non_inplace_rdr, &limits).unwrap();
        let nip_words = ["đại", "sinh", "giỏi"];
        let nip_init = [
            ScrdrAction::BeginWord,
            ScrdrAction::InsideWord,
            ScrdrAction::BeginWord,
        ];
        let nip_out = nip_tree
            .evaluate_sequence(&nip_words, &nip_init, &limits)
            .unwrap();
        assert_eq!(
            nip_out,
            vec![
                ScrdrAction::BeginWord,
                ScrdrAction::BeginWord,  // flipped from I -> B at index 1
                ScrdrAction::InsideWord, // still saw initial prevTag1 == "I" at index 2!
            ]
        );

        // Empty passthrough tree preserves initial tags unchanged (both B and I).
        let empty = ScrdrTree::empty();
        assert_eq!(
            empty
                .evaluate(
                    &ScrdrContext::single("việt", ScrdrAction::InsideWord),
                    &limits
                )
                .unwrap(),
            ScrdrAction::InsideWord
        );
    }

    #[test]
    fn scrdr_tree_enforces_depth_64_cap_visit_cap_and_bounded_file_loading() {
        let limits = SegmenterLimits::default();

        // Build an exact 64-level exception chain (depths 1..=64) -> must succeed without recursion.
        let mut rdr_64 = String::from("True : object.conclusion = \"NN\"\n");
        for depth in 1..=MAX_SCRDR_DEPTH {
            let tabs = "\t".repeat(depth);
            let concl = if depth % 2 == 1 { "I" } else { "B" };
            rdr_64.push_str(&format!(
                "{tabs}object.word == \"w\" : object.conclusion = \"{concl}\"\n"
            ));
        }
        let tree_64 = ScrdrTree::parse_rdr_str(&rdr_64, &limits).unwrap();
        assert_eq!(tree_64.len(), MAX_SCRDR_DEPTH);
        let ctx = ScrdrContext::single("w", ScrdrAction::BeginWord);
        assert_eq!(
            tree_64.evaluate(&ctx, &limits).unwrap(),
            ScrdrAction::BeginWord // depth 64 is even -> "B"
        );

        // Visit cap: evaluating all 64 nodes succeeds at cap=64 and fails at cap=63.
        let cap_64 = SegmenterLimits::new().with_max_lattice_edges_per_chunk(64);
        assert!(tree_64.evaluate(&ctx, &cap_64).is_ok());
        let cap_63 = SegmenterLimits::new().with_max_lattice_edges_per_chunk(63);
        assert!(matches!(
            tree_64.evaluate(&ctx, &cap_63),
            Err(SpacyError::InvalidInput(_))
        ));

        // Adding depth 65 (> MAX_SCRDR_DEPTH) must fail during parsing.
        let mut rdr_65 = rdr_64.clone();
        rdr_65.push_str(&format!(
            "{}object.word == \"w\" : object.conclusion = \"I\"\n",
            "\t".repeat(MAX_SCRDR_DEPTH + 1)
        ));
        assert!(matches!(
            ScrdrTree::parse_rdr_str(&rdr_65, &limits),
            Err(SpacyError::InvalidInput(_))
        ));

        // Cyclic arena built via ScrdrTree::new terminates at visit cap instead of looping forever.
        let cyclic = ScrdrTree::new(
            vec![ScrdrNode::new(
                "object.word == \"never\"",
                ScrdrAction::InsideWord,
                None,
                Some(0),
            )],
            ScrdrAction::BeginWord,
        );
        let cap_5 = SegmenterLimits::new().with_max_lattice_edges_per_chunk(5);
        assert!(matches!(
            cyclic.evaluate(&ctx, &cap_5),
            Err(SpacyError::InvalidInput(_))
        ));

        // Entry cap and bounded file loader check.
        let tight_entries = SegmenterLimits::new().with_max_lexicon_entries(10);
        assert!(matches!(
            ScrdrTree::parse_rdr_str(&rdr_64, &tight_entries),
            Err(SpacyError::InvalidInput(_))
        ));

        let tmp_path = std::env::temp_dir().join(format!(
            "spacy_segmenters_scrdr_test_{}.RDR",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &rdr_64).unwrap();
        let loaded = ScrdrTree::from_rdr_file(&tmp_path, &limits);
        let tight_bytes = SegmenterLimits::new().with_max_resource_bytes(16);
        let too_large = ScrdrTree::from_rdr_file(&tmp_path, &tight_bytes);
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(loaded.unwrap().len(), MAX_SCRDR_DEPTH);
        assert!(matches!(too_large, Err(SpacyError::InvalidInput(_))));
    }

    #[test]
    fn scrdr_tree_rejects_malformed_syntax_indentation_jumps_and_unknown_slots() {
        let limits = SegmenterLimits::default();
        let bad_cases = [
            "",
            "   \n \tcc: comment only\n",
            "\tobject.tag == \"B\" : object.conclusion = \"B\"\n",
            "False : object.conclusion = \"NN\"\n",
            "True : object.conclusion = \"INVALID\"\n",
            "True : object.conclusion = \"NN\"\nobject.tag == \"B\" : object.conclusion = \"B\"\n",
            "True : object.conclusion = \"NN\"\n  object.tag == \"B\" : object.conclusion = \"B\"\n",
            "True : object.conclusion = \"NN\"\n\t object.tag == \"B\" : object.conclusion = \"B\"\n",
            "True : object.conclusion = \"NN\"\n\t\tobject.tag == \"B\" : object.conclusion = \"B\"\n",
            "True : object.conclusion = \"NN\"\n\tobject.tag == \"B\" : object.conclusion = \"B\"\n\t\t\tobject.word == \"a\" : object.conclusion = \"I\"\n",
            "True : object.conclusion = \"NN\"\n\tobject.unknownSlot == \"a\" : object.conclusion = \"B\"\n",
            "True : object.conclusion = \"NN\"\n\tobject.suffixL2 == \"ng\" : object.conclusion = \"B\"\n",
            "True : object.conclusion = \"NN\"\n\tobject.word = \"a\" : object.conclusion = \"B\"\n",
            "True : object.conclusion = \"NN\"\n\tobject.word == \"unclosed : object.conclusion = \"B\"\n",
            "True : object.conclusion = \"NN\"\n\tobject.word == \"a\" : object.conclusion = \"NN\"\n",
            "True : object.conclusion = \"NN\"\n\tobject.word == \"a\" and  : object.conclusion = \"B\"\n",
            "True : object.conclusion = \"NN\"\n\tobject.word == \"a\" trailing : object.conclusion = \"B\"\n",
            "True : object.conclusion == \"NN\"\n",
        ];

        for (idx, bad) in bad_cases.iter().enumerate() {
            let err = match ScrdrTree::parse_rdr_str(bad, &limits) {
                Ok(_) => panic!("expected malformed .RDR case[{idx}] to fail: {bad:?}"),
                Err(e) => e,
            };
            assert!(
                matches!(err, SpacyError::InvalidInput(_)),
                "case[{idx}] unexpected error variant: {err:?}"
            );
            assert!(!err.to_string().contains("DD:"));
        }

        // Out-of-bounds branch index rejected by try_from_nodes.
        let bad_nodes = vec![ScrdrNode::new(
            "object.tag == \"B\"",
            ScrdrAction::BeginWord,
            Some(9),
            None,
        )];
        assert!(matches!(
            ScrdrTree::try_from_nodes(bad_nodes, None),
            Err(SpacyError::InvalidInput(_))
        ));

        // Mismatched lower_words vs initial_tags length rejected.
        let tree = ScrdrTree::empty();
        assert!(matches!(
            tree.evaluate_sequence(&["a", "b"], &[ScrdrAction::BeginWord], &limits),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
