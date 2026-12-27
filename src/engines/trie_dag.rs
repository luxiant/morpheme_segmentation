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
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};

use crate::lexicon::SafeDoubleArrayTrie;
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

// DD:O-2 — Keep ScrdrTree public contracts stable until Vietnamese rule evaluation lands in phase 2-2.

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
}
