//! Lock-free, safe Rust Double-Array Trie (`SafeDoubleArrayTrie`) backed by immutable `Arc` slices.
//!
//! Supports exact lookup and forward [`SafeDoubleArrayTrie::common_prefix_search`] over UTF-8
//! strings without raw pointers or `unsafe` indexing.

use std::collections::BTreeMap;
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};

// DD:F-4 — Share immutable lexicon buffers via Arc<[i32]>/Arc<[u32]> for lock-free Send + Sync lookup.
// DD:DQ-9 — Provide Layer 2 SafeDoubleArrayTrie isolated from spacy_language::Language.
// DD:DQ-34 — Expose zero-allocation forward PrefixMatchIter over SafeDoubleArrayTrie.

const ALPHABET_SIZE: usize = 256;
const ROOT_STATE: usize = 1;

/// Prefix match returned by [`SafeDoubleArrayTrie::common_prefix_search`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrieMatch {
    /// Exclusive UTF-8 byte end offset in the searched text (`start_byte < end_byte`).
    pub end_byte: usize,
    /// Associated dictionary payload identifier.
    pub value: u32,
}

/// Zero-allocation forward prefix match iterator over a [`SafeDoubleArrayTrie`].
///
/// Yields [`TrieMatch`] records in strictly ascending UTF-8 byte-length order without allocating
/// an intermediate heap vector.
#[derive(Debug, Clone)]
pub struct PrefixMatchIter<'a> {
    trie: &'a SafeDoubleArrayTrie,
    text: &'a str,
    start_byte: usize,
    cursor_offset: usize,
    state: usize,
    done: bool,
}

impl Iterator for PrefixMatchIter<'_> {
    type Item = TrieMatch;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }

        let slice = &self.text.as_bytes()[self.start_byte..];
        while self.cursor_offset < slice.len() {
            let byte = slice[self.cursor_offset];
            self.cursor_offset += 1;

            let Some(next_state) = self.trie.step(self.state, byte) else {
                self.done = true;
                return None;
            };
            self.state = next_state;

            let end_byte = self.start_byte + self.cursor_offset;
            if self.text.is_char_boundary(end_byte)
                && self.trie.terminal.get(self.state).copied() == Some(true)
                && let Some(&value) = self.trie.values.get(self.state)
            {
                return Some(TrieMatch { end_byte, value });
            }
        }

        self.done = true;
        None
    }
}

impl std::iter::FusedIterator for PrefixMatchIter<'_> {}

/// Immutable, thread-safe Double-Array Trie over UTF-8 dictionary keys.
///
/// # Thread Safety & Determinism
///
/// Backing arrays are stored as immutable `Arc` slices (`Send + Sync`), making cloning `O(1)`
/// and concurrent multi-threaded prefix queries completely lock-free.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::lexicon::SafeDoubleArrayTrie;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let trie = SafeDoubleArrayTrie::build(&[("태국", 10), ("태국어", 20), ("형태소", 30)])?;
/// assert_eq!(trie.exact_match("태국어"), Some(20));
/// let hits = trie.common_prefix_search("태국어를", 0);
/// assert_eq!(hits.len(), 2);
/// assert_eq!(hits[0].value, 10);
/// assert_eq!(hits[1].value, 20);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct SafeDoubleArrayTrie {
    base: Arc<[i32]>,
    check: Arc<[i32]>,
    values: Arc<[u32]>,
    terminal: Arc<[bool]>,
    entry_count: usize,
}

#[derive(Default)]
struct BuilderNode {
    value: Option<u32>,
    children: BTreeMap<u8, BuilderNode>,
}

impl SafeDoubleArrayTrie {
    /// Creates an empty [`SafeDoubleArrayTrie`] containing zero entries.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            base: Arc::from([0_i32, 1_i32]),
            check: Arc::from([0_i32, 0_i32]),
            values: Arc::from([0_u32, 0_u32]),
            terminal: Arc::from([false, false]),
            entry_count: 0,
        }
    }

    /// Builds a [`SafeDoubleArrayTrie`] from `(key, value)` pairs, deduplicating and sorting
    /// deterministically via [`BTreeMap`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any key is empty or if duplicate keys carry
    /// conflicting values.
    pub fn build<S: AsRef<str>>(entries: &[(S, u32)]) -> Result<Self> {
        let mut sorted: BTreeMap<&str, u32> = BTreeMap::new();
        for (raw_key, val) in entries {
            let key = raw_key.as_ref();
            if key.is_empty() {
                return Err(SpacyError::InvalidInput(String::from(
                    "SafeDoubleArrayTrie keys must not be empty",
                )));
            }
            if let Some(&existing) = sorted.get(key)
                && existing != *val
            {
                return Err(SpacyError::InvalidInput(format!(
                    "conflicting values ({existing} vs {val}) for duplicate trie key '{key}'"
                )));
            }
            sorted.insert(key, *val);
        }

        let pairs: Vec<(&str, u32)> = sorted.into_iter().collect();
        Self::from_sorted_entries(&pairs)
    }

    /// Builds a [`SafeDoubleArrayTrie`] from a strictly ascending slice of `(key, value)` pairs.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any key is empty, keys are not strictly ascending,
    /// or the resulting state space exceeds `i32::MAX`.
    pub fn from_sorted_entries(entries: &[(&str, u32)]) -> Result<Self> {
        if entries.is_empty() {
            return Ok(Self::empty());
        }

        let mut root = BuilderNode::default();
        let mut prev_key: Option<&str> = None;
        for &(key, val) in entries {
            if key.is_empty() {
                return Err(SpacyError::InvalidInput(String::from(
                    "SafeDoubleArrayTrie keys must not be empty",
                )));
            }
            if let Some(prev) = prev_key
                && key <= prev
            {
                return Err(SpacyError::InvalidInput(format!(
                    "SafeDoubleArrayTrie::from_sorted_entries requires strictly ascending keys ('{prev}' >= '{key}')"
                )));
            }
            prev_key = Some(key);

            let mut cur = &mut root;
            for &b in key.as_bytes() {
                cur = cur.children.entry(b).or_default();
            }
            cur.value = Some(val);
        }

        let mut da = DoubleArrayBuilder::new();
        da.assign_children(&root, ROOT_STATE)?;
        Ok(da.finish(entries.len()))
    }

    /// Returns the number of keys stored in this trie.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entry_count
    }

    /// Returns `true` if this trie stores zero keys.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entry_count == 0
    }

    /// Looks up the exact payload value associated with `key`.
    #[must_use]
    pub fn exact_match(&self, key: &str) -> Option<u32> {
        if key.is_empty() || self.entry_count == 0 {
            return None;
        }
        let mut state = ROOT_STATE;
        for &byte in key.as_bytes() {
            state = self.step(state, byte)?;
        }
        if *self.terminal.get(state)? {
            self.values.get(state).copied()
        } else {
            None
        }
    }

    /// Returns a zero-allocation iterator over all dictionary entries matching prefixes from the
    /// start (`byte 0`) of `text` in strictly ascending byte-length order.
    ///
    /// Each yielded [`TrieMatch::end_byte`] equals the matched prefix byte length inside `text`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use morpheme_segmentation::lexicon::{SafeDoubleArrayTrie, TrieMatch};
    ///
    /// # fn main() -> spacy_infra::error::Result<()> {
    /// let trie = SafeDoubleArrayTrie::build(&[("ประเทศ", 1), ("ประเทศไทย", 2)])?;
    /// let matches: Vec<TrieMatch> = trie.prefix_matches("ประเทศไทยครับ").collect();
    /// assert_eq!(
    ///     matches,
    ///     vec![
    ///         TrieMatch { end_byte: "ประเทศ".len(), value: 1 },
    ///         TrieMatch { end_byte: "ประเทศไทย".len(), value: 2 },
    ///     ]
    /// );
    /// # Ok(())
    /// # }
    /// ```
    #[must_use]
    pub fn prefix_matches<'a>(&'a self, text: &'a str) -> PrefixMatchIter<'a> {
        self.prefix_matches_at(text, 0)
    }

    /// Returns a zero-allocation iterator over all dictionary entries matching prefixes of
    /// `text[start_byte..]` in strictly ascending byte-length order.
    ///
    /// Yields zero items if the trie is empty, `start_byte >= text.len()`, or `start_byte` is not
    /// a valid UTF-8 character boundary.
    #[must_use]
    pub fn prefix_matches_at<'a>(
        &'a self,
        text: &'a str,
        start_byte: usize,
    ) -> PrefixMatchIter<'a> {
        let inactive =
            self.entry_count == 0 || start_byte >= text.len() || !text.is_char_boundary(start_byte);
        PrefixMatchIter {
            trie: self,
            text,
            start_byte: if inactive { 0 } else { start_byte },
            cursor_offset: 0,
            state: ROOT_STATE,
            done: inactive,
        }
    }

    /// Finds all dictionary entries matching prefixes of `text[start_byte..]` in ascending length order.
    ///
    /// Returns an empty vector if `start_byte >= text.len()` or `start_byte` is not a valid UTF-8
    /// character boundary.
    #[must_use]
    pub fn common_prefix_search(&self, text: &str, start_byte: usize) -> Vec<TrieMatch> {
        self.prefix_matches_at(text, start_byte).collect()
    }

    fn step(&self, state: usize, byte: u8) -> Option<usize> {
        let base_val = *self.base.get(state)?;
        if base_val <= 0 {
            return None;
        }
        let code = usize::from(byte) + 1;
        let next = usize::try_from(base_val).ok()?.checked_add(code)?;
        let expected_parent = i32::try_from(state).ok()?;
        if *self.check.get(next)? == expected_parent {
            Some(next)
        } else {
            None
        }
    }
}

const BLOCK_SHIFT: usize = 8;
const BLOCK_MAX_OCCUPIED: u16 = 244; // Retire free-list scan slots in blocks >= 95.3% full (244 / 256).

struct DoubleArrayBuilder {
    base: Vec<i32>,
    check: Vec<i32>,
    values: Vec<u32>,
    terminal: Vec<bool>,
    used_bases: Vec<bool>,
    in_free_list: Vec<bool>,
    prev_free: Vec<usize>,
    next_free: Vec<usize>,
    free_head: usize,
    free_tail: usize,
    block_used: Vec<u16>,
}

impl DoubleArrayBuilder {
    fn new() -> Self {
        let init_cap = 512;
        let mut check = vec![0_i32; init_cap];
        // Mark root slot 1 as occupied (`check[1] = -1`) so no transition lands on ROOT_STATE.
        check[ROOT_STATE] = -1;

        let mut in_free_list = vec![false; init_cap];
        let mut prev_free = vec![0usize; init_cap];
        let mut next_free = vec![0usize; init_cap];
        for slot in 2..init_cap {
            in_free_list[slot] = true;
            prev_free[slot] = if slot == 2 { 0 } else { slot - 1 };
            next_free[slot] = if slot + 1 < init_cap { slot + 1 } else { 0 };
        }

        let mut block_used = vec![0_u16; init_cap >> BLOCK_SHIFT];
        // Slot 0 (reserved null) and slot 1 (ROOT_STATE) are permanently occupied in block 0.
        block_used[0] = 2;

        Self {
            base: vec![0_i32; init_cap],
            check,
            values: vec![0_u32; init_cap],
            terminal: vec![false; init_cap],
            used_bases: vec![false; init_cap],
            in_free_list,
            prev_free,
            next_free,
            free_head: 2,
            free_tail: init_cap - 1,
            block_used,
        }
    }

    fn ensure_index(&mut self, idx: usize) {
        if idx >= self.check.len() {
            let old_len = self.check.len();
            let new_len = (idx + 1).next_power_of_two().max(512);
            self.base.resize(new_len, 0);
            self.check.resize(new_len, 0);
            self.values.resize(new_len, 0);
            self.terminal.resize(new_len, false);
            self.used_bases.resize(new_len, false);
            self.in_free_list.resize(new_len, false);
            self.prev_free.resize(new_len, 0);
            self.next_free.resize(new_len, 0);
            self.block_used
                .resize((new_len + 255) >> BLOCK_SHIFT, 0_u16);

            for slot in old_len..new_len {
                self.in_free_list[slot] = true;
                self.prev_free[slot] = if slot == old_len {
                    self.free_tail
                } else {
                    slot - 1
                };
                self.next_free[slot] = if slot + 1 < new_len { slot + 1 } else { 0 };
            }
            if self.free_tail != 0 {
                self.next_free[self.free_tail] = old_len;
            } else {
                self.free_head = old_len;
            }
            self.free_tail = new_len - 1;
        }
    }

    fn unlink_free_slot(&mut self, slot: usize) {
        if !self.in_free_list[slot] {
            return;
        }
        let prev = self.prev_free[slot];
        let next = self.next_free[slot];
        if prev != 0 {
            self.next_free[prev] = next;
        } else {
            self.free_head = next;
        }
        if next != 0 {
            self.prev_free[next] = prev;
        } else {
            self.free_tail = prev;
        }
        self.in_free_list[slot] = false;
        self.prev_free[slot] = 0;
        self.next_free[slot] = 0;
    }

    fn occupy_slot(&mut self, slot: usize, parent_i32: i32) {
        self.ensure_index(slot);
        self.check[slot] = parent_i32;
        self.unlink_free_slot(slot);
        let blk = slot >> BLOCK_SHIFT;
        self.block_used[blk] = self.block_used[blk].saturating_add(1);
    }

    fn prune_dense_head_blocks(&mut self) {
        while self.free_head != 0
            && self.block_used[self.free_head >> BLOCK_SHIFT] >= BLOCK_MAX_OCCUPIED
        {
            let dense_slot = self.free_head;
            self.unlink_free_slot(dense_slot);
        }
    }

    fn find_free_base(&mut self, codes: &[usize]) -> Result<usize> {
        let first_code = codes.first().copied().unwrap_or(1);
        self.prune_dense_head_blocks();

        let mut cand_pos = self.free_head;
        loop {
            if cand_pos == 0 {
                let grow_to = self.check.len() + ALPHABET_SIZE + 2;
                self.ensure_index(grow_to);
                cand_pos = self.free_head;
            }

            if cand_pos <= first_code {
                cand_pos = self.next_free[cand_pos];
                continue;
            }

            self.ensure_index(cand_pos + ALPHABET_SIZE + 2);
            let base_offset = cand_pos - first_code;
            if base_offset == 0 || self.used_bases[base_offset] {
                cand_pos = self.next_free[cand_pos];
                continue;
            }

            let all_free = codes.iter().all(|&c| self.check[base_offset + c] == 0);
            if all_free {
                self.used_bases[base_offset] = true;
                i32::try_from(base_offset).map_err(|_| {
                    SpacyError::InvalidInput(String::from(
                        "Double-Array Trie state space exceeded i32::MAX",
                    ))
                })?;
                return Ok(base_offset);
            }
            cand_pos = self.next_free[cand_pos];
        }
    }

    fn assign_children(&mut self, node: &BuilderNode, state: usize) -> Result<()> {
        if let Some(val) = node.value {
            self.terminal[state] = true;
            self.values[state] = val;
        }
        if node.children.is_empty() {
            return Ok(());
        }

        let codes: Vec<usize> = node.children.keys().map(|&b| usize::from(b) + 1).collect();
        let base_offset = self.find_free_base(&codes)?;
        let parent_i32 = i32::try_from(state).map_err(|_| {
            SpacyError::InvalidInput(String::from(
                "Double-Array Trie parent index exceeded i32::MAX",
            ))
        })?;
        let base_i32 = i32::try_from(base_offset).map_err(|_| {
            SpacyError::InvalidInput(String::from(
                "Double-Array Trie base offset exceeded i32::MAX",
            ))
        })?;

        self.base[state] = base_i32;
        let mut child_states = Vec::with_capacity(codes.len());
        for &code in &codes {
            let target = base_offset + code;
            self.occupy_slot(target, parent_i32);
            child_states.push(target);
        }

        for ((_, child_node), child_state) in node.children.iter().zip(child_states) {
            self.assign_children(child_node, child_state)?;
        }

        Ok(())
    }

    fn finish(mut self, entry_count: usize) -> SafeDoubleArrayTrie {
        // Restore check[ROOT_STATE] = 0 so no non-zero transition ever matches ROOT_STATE as child.
        self.check[ROOT_STATE] = 0;
        SafeDoubleArrayTrie {
            base: Arc::from(self.base),
            check: Arc::from(self.check),
            values: Arc::from(self.values),
            terminal: Arc::from(self.terminal),
            entry_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn trie_supports_multilingual_exact_and_prefix_queries_safely() {
        assert_send_sync::<SafeDoubleArrayTrie>();

        let empty = SafeDoubleArrayTrie::empty();
        assert!(empty.is_empty());
        assert_eq!(empty.exact_match("a"), None);

        let entries = [
            ("東京都", 100),
            ("東京", 10),
            ("東", 1),
            ("한국", 20),
            ("한국어", 200),
            ("ประเทศไทย", 300),
            ("ประเทศ", 30),
        ];
        let trie = SafeDoubleArrayTrie::build(&entries).unwrap();
        assert_eq!(trie.len(), 7);
        assert_eq!(trie.exact_match("東京"), Some(10));
        assert_eq!(trie.exact_match("東京都"), Some(100));
        assert_eq!(trie.exact_match("京都"), None);

        let text = "東京都民";
        let prefixes = trie.common_prefix_search(text, 0);
        let expected = vec![
            TrieMatch {
                end_byte: "東".len(),
                value: 1,
            },
            TrieMatch {
                end_byte: "東京".len(),
                value: 10,
            },
            TrieMatch {
                end_byte: "東京都".len(),
                value: 100,
            },
        ];
        assert_eq!(prefixes, expected);
        assert_eq!(trie.prefix_matches(text).collect::<Vec<_>>(), expected);
    }

    #[test]
    fn prefix_match_iter_matches_common_prefix_search_and_handles_utf8_boundaries() {
        let empty = SafeDoubleArrayTrie::empty();
        assert_eq!(empty.prefix_matches("ประเทศไทย").next(), None);
        assert_eq!(empty.prefix_matches("").next(), None);

        let entries = [
            ("B", 1),
            ("B超", 2),
            ("ประเทศ", 30),
            ("ประเทศไทย", 300),
            ("🦀", 40),
            ("🦀Rust", 400),
        ];
        let trie = SafeDoubleArrayTrie::build(&entries).unwrap();

        assert_eq!(trie.prefix_matches("").next(), None);
        // Non-char boundary inside multibyte character must return empty safely without panicking.
        assert_eq!(trie.prefix_matches_at("B超", 2).next(), None);
        // Out-of-bounds start offset must return empty safely.
        assert_eq!(trie.prefix_matches_at("B超", 99).next(), None);

        let mixed = "xxประเทศไทยyy🦀Rust!";
        for idx in 0..=mixed.len() {
            let iter_hits: Vec<TrieMatch> = trie.prefix_matches_at(mixed, idx).collect();
            let vec_hits = trie.common_prefix_search(mixed, idx);
            assert_eq!(iter_hits, vec_hits, "mismatch at byte offset {idx}");

            if mixed.is_char_boundary(idx) && idx < mixed.len() {
                let slice_hits: Vec<TrieMatch> = trie
                    .prefix_matches(&mixed[idx..])
                    .map(|m| TrieMatch {
                        end_byte: idx + m.end_byte,
                        value: m.value,
                    })
                    .collect();
                assert_eq!(slice_hits, vec_hits);
            }
        }

        let mut iter = trie.prefix_matches("🦀Rust!");
        assert_eq!(
            iter.next(),
            Some(TrieMatch {
                end_byte: "🦀".len(),
                value: 40,
            })
        );
        assert_eq!(
            iter.next(),
            Some(TrieMatch {
                end_byte: "🦀Rust".len(),
                value: 400,
            })
        );
        assert_eq!(iter.next(), None);
        // FusedIterator guarantee: subsequent next() calls remain None.
        assert_eq!(iter.next(), None);
    }
}
