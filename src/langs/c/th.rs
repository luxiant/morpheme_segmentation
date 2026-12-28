//! Thai (`th`) `PyThaiNLP` 5.x `newmm` + `tcc_p` dictionary-DAG segmenter.
//!
//! Implements the 29 improved Thai Character Cluster (`tcc_p`) rules as a backtracking-free
//! pure-Rust `char` slice matcher, `visited`-pruned linear breadth-first cut-point resolution
//! (`_MAX_GRAPH_SIZE = 50`, two-consonant OOV recovery), Unicode scalar (`char`) window
//! `safe_mode` (`100..140`), `CC0-1.0` `words_th.txt` bundled dictionary decompression, and
//! [`BoundedResourceLoader`] custom dictionary ingestion.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "bundled-dicts")]
use std::sync::OnceLock;

use spacy_infra::error::{Result, SpacyError};

use crate::engines::trie_dag::{DagShortestPathSolver, line_chunk_ranges};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::c::th_lex;
use crate::lexicon::{BoundedResourceLoader, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-3 — Project non-whitespace Thai spans to original UTF-8 byte bounds while build_lossless_doc restores spaces.
// DD:F-4 — Share immutable Thai Double-Array Trie buffers via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Load CC0-1.0 words_th.txt (1.45 MiB uncompressed, <= 2 MiB cap) from zlib-compressed bundled bytes.
// DD:DQ-33 — Override Stage 0 chunk_ranges with line_chunk_ranges and suppress pure-whitespace span emission.
// DD:DQ-35 — Implement PyThaiNLP 5.x tcc_p 29-rule char matcher, visited-BFS newmm, and char-indexed safe_mode.
// DD:DQ-38 — Reject empty fallback when bundled-dicts is disabled and no custom Thai vocabulary is supplied.

pub use th_lex::{TH_STOP_WORDS, th_like_num};

/// Maximum outgoing graph edge count before `_extend_graph` stops expanding (`> 50` breaks at `51`).
pub const THAI_NEWMM_MAX_GRAPH_SIZE: usize = 50;

/// Exclusive lower Unicode `char` index of the `safe_mode` scan window (`120 - 20`).
pub const THAI_SAFE_SCAN_BEGIN_CHARS: usize = 100;

/// Exclusive upper Unicode `char` index of the `safe_mode` scan window (`120 + 20`).
pub const THAI_SAFE_SCAN_END_CHARS: usize = 140;

#[cfg(feature = "bundled-dicts")]
static BUNDLED_TH_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/th_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_TH_TRIE: OnceLock<Arc<SafeDoubleArrayTrie>> = OnceLock::new();

#[cfg(feature = "bundled-dicts")]
fn bundled_thai_trie() -> Result<Arc<SafeDoubleArrayTrie>> {
    if let Some(existing) = BUNDLED_TH_TRIE.get() {
        return Ok(Arc::clone(existing));
    }

    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_TH_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;

    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Thai dictionary is not valid UTF-8: {e}"),
    })?;

    let mut entries: Vec<(&str, u32)> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            entries.push((trimmed, 1));
        }
    }

    let trie = Arc::new(SafeDoubleArrayTrie::from_sorted_entries(&entries)?);
    if BUNDLED_TH_TRIE.set(Arc::clone(&trie)).is_err()
        && let Some(raced) = BUNDLED_TH_TRIE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(trie)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_thai_word_set() -> Result<BTreeSet<String>> {
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_TH_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Thai dictionary is not valid UTF-8: {e}"),
    })?;
    let mut set = BTreeSet::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            set.insert(String::from(trimmed));
        }
    }
    Ok(set)
}

/// Configuration options for [`ThaiNewmmSegmenter`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ThaiNewmmOptions {
    /// Enables `PyThaiNLP` `newmm-safe` window splitting (`100..140` Unicode `char` indices)
    /// to bound memory and ambiguity on long continuous inputs.
    pub safe_mode: bool,
    /// Additional in-memory words merged onto the active base dictionary (`serializable = true`).
    pub extra_words: Vec<String>,
    /// Complete in-memory replacement dictionary (`serializable = true`).
    pub replace_words: Option<Vec<String>>,
    /// External dictionary files whose lines are merged onto the base dictionary via
    /// [`BoundedResourceLoader`] (`serializable = false`).
    pub extra_dict_paths: Vec<PathBuf>,
    /// External dictionary file replacing the base dictionary via [`BoundedResourceLoader`]
    /// (`serializable = false`).
    pub replace_dict_path: Option<PathBuf>,
    /// Resource loading bounds enforced when reading external dictionary files.
    pub limits: SegmenterLimits,
}

impl ThaiNewmmOptions {
    /// Creates default [`ThaiNewmmOptions`] (`safe_mode = false`, bundled dictionary).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables or disables `safe_mode` window chunking.
    #[must_use]
    pub const fn with_safe_mode(mut self, safe_mode: bool) -> Self {
        self.safe_mode = safe_mode;
        self
    }

    /// Appends additional in-memory vocabulary entries onto the active base dictionary.
    #[must_use]
    pub fn with_extra_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extra_words.extend(words.into_iter().map(Into::into));
        self
    }

    /// Replaces the base dictionary with an explicit in-memory word collection.
    #[must_use]
    pub fn with_replace_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.replace_words = Some(words.into_iter().map(Into::into).collect());
        self
    }

    /// Appends an external UTF-8 word-list file path loaded via [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_extra_dict_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.extra_dict_paths.push(path.into());
        self
    }

    /// Replaces the base dictionary with an external UTF-8 word-list file path loaded via
    /// [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_replace_dict_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.replace_dict_path = Some(path.into());
        self
    }

    /// Overrides [`SegmenterLimits`] applied during external dictionary loading.
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns `true` when external filesystem dictionary paths are configured, making any
    /// wrapping [`SegmenterDocTokenizer`](crate::bridge::SegmenterDocTokenizer) non-serializable.
    #[must_use]
    pub fn uses_external_resources(&self) -> bool {
        self.replace_dict_path.is_some() || !self.extra_dict_paths.is_empty()
    }
}

fn load_external_word_file(path: &Path, loader: &BoundedResourceLoader) -> Result<Vec<String>> {
    let raw = loader.read_file_bytes(path)?;
    let text = std::str::from_utf8(&raw).map_err(|e| {
        SpacyError::InvalidInput(format!(
            "Thai dictionary file '{}' is not valid UTF-8: {e}",
            path.display()
        ))
    })?;
    let body = text.strip_prefix('\u{FEFF}').unwrap_or(text);
    let mut words = Vec::new();
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let next_count = words.len() + 1;
        loader.limits().validate_entry_count(next_count)?;
        words.push(String::from(trimmed));
    }
    Ok(words)
}

// ---------------------------------------------------------------------------
// Pure-Rust `tcc_p` 29-rule Thai Character Cluster scanner
// ---------------------------------------------------------------------------

#[inline]
const fn is_thai_consonant(ch: char) -> bool {
    matches!(ch, '\u{0E01}'..='\u{0E2E}')
}

#[inline]
const fn is_thai_tone(ch: char) -> bool {
    matches!(ch, '\u{0E48}'..='\u{0E4B}')
}

#[inline]
const fn is_thai_lower_vowel_or_sara_i(ch: char) -> bool {
    matches!(ch, '\u{0E38}' | '\u{0E39}' | '\u{0E34}')
}

#[inline]
const fn is_thai_leading_vowel_e_to_ai(ch: char) -> bool {
    matches!(ch, '\u{0E40}'..='\u{0E44}')
}

#[inline]
fn at_char(chars: &[char], idx: usize) -> Option<char> {
    chars.get(idx).copied()
}

#[inline]
fn step_tone(chars: &[char], idx: usize) -> usize {
    if at_char(chars, idx).is_some_and(is_thai_tone) {
        idx + 1
    } else {
        idx
    }
}

/// Greedily matches `k = (cc?[ูุิ]?์)?` at `idx` with local backtracking when the second
/// optional consonant is not followed by `[ูุิ]?์`.
fn step_k(chars: &[char], idx: usize) -> usize {
    if !at_char(chars, idx).is_some_and(is_thai_consonant) {
        return idx;
    }

    // Greedy 2-consonant attempt: `c c [ูุิ]? ์`
    if at_char(chars, idx + 1).is_some_and(is_thai_consonant) {
        if at_char(chars, idx + 2).is_some_and(is_thai_lower_vowel_or_sara_i)
            && at_char(chars, idx + 3) == Some('\u{0E4C}')
        {
            return idx + 4;
        }
        if at_char(chars, idx + 2) == Some('\u{0E4C}') {
            return idx + 3;
        }
    }

    // Backtrack to 1-consonant attempt: `c [ูุิ]? ์`
    if at_char(chars, idx + 1).is_some_and(is_thai_lower_vowel_or_sara_i)
        && at_char(chars, idx + 2) == Some('\u{0E4C}')
    {
        return idx + 3;
    }
    if at_char(chars, idx + 1) == Some('\u{0E4C}') {
        return idx + 2;
    }

    // Outer `?`: match zero characters.
    idx
}

#[inline]
fn lookahead_yo_yak_boundary(chars: &[char], idx: usize) -> bool {
    match at_char(chars, idx) {
        None => true,
        Some(ch) => is_thai_leading_vowel_e_to_ai(ch) || is_thai_consonant(ch),
    }
}

/// Evaluates the 29 ordered `tcc_p.py` patterns starting at `p`, returning the matched cluster
/// length in Unicode scalar (`char`) units (falling back to `1` when no rule matches).
fn match_tcc_cluster_len(chars: &[char], p: usize) -> usize {
    let Some(first) = at_char(chars, p) else {
        return 0;
    };

    // Rules 1..=11 all begin with Sara E ('เ', U+0E40).
    if first == 'เ' {
        // 1. เc็ck
        if at_char(chars, p + 1).is_some_and(is_thai_consonant)
            && at_char(chars, p + 2) == Some('็')
            && at_char(chars, p + 3).is_some_and(is_thai_consonant)
        {
            return step_k(chars, p + 4) - p;
        }

        // 2..=5 begin with `เ c c ...`
        if at_char(chars, p + 1).is_some_and(is_thai_consonant)
            && at_char(chars, p + 2).is_some_and(is_thai_consonant)
        {
            // 2. เcctาะk
            let after_t2 = step_tone(chars, p + 3);
            if at_char(chars, after_t2) == Some('า') && at_char(chars, after_t2 + 1) == Some('ะ')
            {
                return step_k(chars, after_t2 + 2) - p;
            }

            // 3. เccีtยะk  and  4. เccีtย(?=[เ-ไก-ฮ]|$)k
            if at_char(chars, p + 3) == Some('ี') {
                let after_t = step_tone(chars, p + 4);
                if at_char(chars, after_t) == Some('ย') {
                    if at_char(chars, after_t + 1) == Some('ะ') {
                        return step_k(chars, after_t + 2) - p;
                    }
                    if lookahead_yo_yak_boundary(chars, after_t + 1) {
                        return step_k(chars, after_t + 1) - p;
                    }
                }
            }

            // 5. เcc็ck
            if at_char(chars, p + 3) == Some('็')
                && at_char(chars, p + 4).is_some_and(is_thai_consonant)
            {
                return step_k(chars, p + 5) - p;
            }
        }

        // 6..=11 begin with `เ c ...`
        if at_char(chars, p + 1).is_some_and(is_thai_consonant) {
            // 6. เcิc์ck
            if at_char(chars, p + 2) == Some('ิ')
                && at_char(chars, p + 3).is_some_and(is_thai_consonant)
                && at_char(chars, p + 4) == Some('์')
                && at_char(chars, p + 5).is_some_and(is_thai_consonant)
            {
                return step_k(chars, p + 6) - p;
            }

            // 7. เcิtck
            if at_char(chars, p + 2) == Some('ิ') {
                let after_t = step_tone(chars, p + 3);
                if at_char(chars, after_t).is_some_and(is_thai_consonant) {
                    return step_k(chars, after_t + 1) - p;
                }
            }

            // 8. เcีtยะ?k
            if at_char(chars, p + 2) == Some('ี') {
                let after_t = step_tone(chars, p + 3);
                if at_char(chars, after_t) == Some('ย') {
                    let after_opt_a = if at_char(chars, after_t + 1) == Some('ะ') {
                        after_t + 2
                    } else {
                        after_t + 1
                    };
                    return step_k(chars, after_opt_a) - p;
                }
            }

            // 9. เcืtอะ?k
            if at_char(chars, p + 2) == Some('ื') {
                let after_t = step_tone(chars, p + 3);
                if at_char(chars, after_t) == Some('อ') {
                    let after_opt_a = if at_char(chars, after_t + 1) == Some('ะ') {
                        after_t + 2
                    } else {
                        after_t + 1
                    };
                    return step_k(chars, after_opt_a) - p;
                }
            }

            // 10. เc[ิีุู]tย(?=[เ-ไก-ฮ]|$)k
            if matches!(at_char(chars, p + 2), Some('ิ' | 'ี' | 'ุ' | 'ู')) {
                let after_t = step_tone(chars, p + 3);
                if at_char(chars, after_t) == Some('ย')
                    && lookahead_yo_yak_boundary(chars, after_t + 1)
                {
                    return step_k(chars, after_t + 1) - p;
                }
            }

            // 11. เctา?ะ?k
            let after_t11 = step_tone(chars, p + 2);
            let after_aa = if at_char(chars, after_t11) == Some('า') {
                after_t11 + 1
            } else {
                after_t11
            };
            let after_a = if at_char(chars, after_aa) == Some('ะ') {
                after_aa + 1
            } else {
                after_aa
            };
            return step_k(chars, after_a) - p;
        }

        return 1;
    }

    // Rules 12..=19 (and 27..=29 which are subsumed subsets) begin with a Thai consonant `c`.
    if is_thai_consonant(first) {
        // 12. cัtวะk
        if at_char(chars, p + 1) == Some('ั') {
            let after_t = step_tone(chars, p + 2);
            if at_char(chars, after_t) == Some('ว') && at_char(chars, after_t + 1) == Some('ะ')
            {
                return step_k(chars, after_t + 2) - p;
            }
        }

        // 13. c[ัื]tc[ุิะ]?k
        if matches!(at_char(chars, p + 1), Some('ั' | 'ื')) {
            let after_t = step_tone(chars, p + 2);
            if at_char(chars, after_t).is_some_and(is_thai_consonant) {
                let after_opt = if matches!(at_char(chars, after_t + 1), Some('ุ' | 'ิ' | 'ะ'))
                {
                    after_t + 2
                } else {
                    after_t + 1
                };
                return step_k(chars, after_opt) - p;
            }
        }

        // 14. c[ิุู]์
        if matches!(at_char(chars, p + 1), Some('ิ' | 'ุ' | 'ู')) && at_char(chars, p + 2) == Some('์')
        {
            return 3;
        }

        // 15. c[ะ-ู]tk  ([ะ-ู] is U+0E30..=U+0E39)
        if matches!(at_char(chars, p + 1), Some('\u{0E30}'..='\u{0E39}')) {
            let after_t = step_tone(chars, p + 2);
            return step_k(chars, after_t) - p;
        }

        // 16. cรรc์
        if at_char(chars, p + 1) == Some('ร')
            && at_char(chars, p + 2) == Some('ร')
            && at_char(chars, p + 3).is_some_and(is_thai_consonant)
            && at_char(chars, p + 4) == Some('์')
        {
            return 5;
        }

        // 17. c็
        if at_char(chars, p + 1) == Some('็') {
            return 2;
        }

        // 18. ct[ะาำ]?k
        let after_t18 = step_tone(chars, p + 1);
        let after_opt18 = if matches!(at_char(chars, after_t18), Some('ะ' | 'า' | 'ำ')) {
            after_t18 + 1
        } else {
            after_t18
        };
        if after_opt18 > p + 1 {
            return step_k(chars, after_opt18) - p;
        }

        // 19. ck (also covers 18 when `t` and `[ะาำ]` are both absent, and 27..=29)
        return step_k(chars, p + 1) - p;
    }

    // Rules 20..=24 begin with Sara Ae ('แ', U+0E41) before Rule 26 `[เ-ไ]ct`.
    if first == 'แ' && at_char(chars, p + 1).is_some_and(is_thai_consonant) {
        // 20. แc็c
        if at_char(chars, p + 2) == Some('็') && at_char(chars, p + 3).is_some_and(is_thai_consonant)
        {
            return 4;
        }

        // 21. แcc์
        if at_char(chars, p + 2).is_some_and(is_thai_consonant) && at_char(chars, p + 3) == Some('์')
        {
            return 4;
        }

        // 22. แctะ
        let after_t22 = step_tone(chars, p + 2);
        if at_char(chars, after_t22) == Some('ะ') {
            return (after_t22 + 1) - p;
        }

        // 23. แcc็c
        if at_char(chars, p + 2).is_some_and(is_thai_consonant)
            && at_char(chars, p + 3) == Some('็')
            && at_char(chars, p + 4).is_some_and(is_thai_consonant)
        {
            return 5;
        }

        // 24. แccc์
        if at_char(chars, p + 2).is_some_and(is_thai_consonant)
            && at_char(chars, p + 3).is_some_and(is_thai_consonant)
            && at_char(chars, p + 4) == Some('์')
        {
            return 5;
        }
    }

    // Rule 25: โctะ
    if first == 'โ' && at_char(chars, p + 1).is_some_and(is_thai_consonant) {
        let after_t25 = step_tone(chars, p + 2);
        if at_char(chars, after_t25) == Some('ะ') {
            return (after_t25 + 1) - p;
        }
    }

    // Rule 26: [เ-ไ]ct
    if is_thai_leading_vowel_e_to_ai(first) && at_char(chars, p + 1).is_some_and(is_thai_consonant)
    {
        return step_tone(chars, p + 2) - p;
    }

    // Rules 27 (`ก็`), 28 (`อึ`), 29 (`หึ`) begin with Thai consonants and are already matched
    // above by Rules 17 and 15 respectively; any non-matching character advances by 1 scalar.
    1
}

/// Computes the `PyThaiNLP` `tcc_p.tcc_pos_array` boundary mask indexed by Unicode scalar (`char`)
/// positions (`len == chars.len() + 1`, index `0` is always `false`).
#[must_use]
pub fn valid_tcc_char_boundaries(chars: &[char]) -> Vec<bool> {
    let mut mask = vec![false; chars.len() + 1];
    let mut p = 0usize;
    while p < chars.len() {
        let step = match_tcc_cluster_len(chars, p).max(1);
        p += step;
        mask[p] = true;
    }
    mask
}

/// Computes the `tcc_p` cluster end-boundary mask indexed by UTF-8 byte offsets
/// (`len == text.len() + 1`, index `0` is always `false`).
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::langs::c::th::valid_tcc_boundaries;
///
/// let mask = valid_tcc_boundaries("ประเทศ");
/// assert_eq!(mask.len(), "ประเทศ".len() + 1);
/// assert!(!mask[0]);
/// assert!(mask["ป".len()]);
/// assert!(mask["ประ".len()]);
/// assert!(mask["ประเทศ".len()]);
/// ```
#[must_use]
pub fn valid_tcc_boundaries(text: &str) -> Vec<bool> {
    let mut mask = vec![false; text.len() + 1];
    if text.is_empty() {
        return mask;
    }

    let mut chars = Vec::new();
    let mut char_to_byte = Vec::new();
    for (byte_idx, ch) in text.char_indices() {
        chars.push(ch);
        char_to_byte.push(byte_idx);
    }
    char_to_byte.push(text.len());

    let char_mask = valid_tcc_char_boundaries(&chars);
    for (char_idx, &is_valid) in char_mask.iter().enumerate() {
        if is_valid {
            mask[char_to_byte[char_idx]] = true;
        }
    }
    mask
}

// ---------------------------------------------------------------------------
// `_PAT_NONTHAI` and `_PAT_THAI_TWOCHARS` pure-Rust scanners
// ---------------------------------------------------------------------------

/// Matches Unicode `General_Category = Decimal_Number` (`Nd`) corresponding to Python `re` `\d`.
const fn is_unicode_decimal_digit(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x0030..=0x0039 // ASCII 0-9
            | 0x0660..=0x0669 // Arabic-Indic
            | 0x06F0..=0x06F9 // Extended Arabic-Indic
            | 0x07C0..=0x07C9 // NKo
            | 0x0966..=0x096F // Devanagari
            | 0x09E6..=0x09EF // Bengali
            | 0x0A66..=0x0A6F // Gurmukhi
            | 0x0AE6..=0x0AEF // Gujarati
            | 0x0B66..=0x0B6F // Oriya
            | 0x0BE6..=0x0BEF // Tamil
            | 0x0C66..=0x0C6F // Telugu
            | 0x0CE6..=0x0CEF // Kannada
            | 0x0D66..=0x0D6F // Malayalam
            | 0x0DE6..=0x0DEF // Sinhala Lith
            | 0x0E50..=0x0E59 // Thai ๐-๙
            | 0x0ED0..=0x0ED9 // Lao
            | 0x0F20..=0x0F29 // Tibetan
            | 0x1040..=0x1049 // Myanmar
            | 0x1090..=0x1099 // Myanmar Shan
            | 0x17E0..=0x17E9 // Khmer
            | 0x1810..=0x1819 // Mongolian
            | 0x1946..=0x194F // Limbu
            | 0x19D0..=0x19D9 // New Tai Lue
            | 0x1A80..=0x1A89 // Tai Tham Hora
            | 0x1A90..=0x1A99 // Tai Tham Tham
            | 0x1B50..=0x1B59 // Balinese
            | 0x1BB0..=0x1BB9 // Sundanese
            | 0x1C40..=0x1C49 // Lepcha
            | 0x1C50..=0x1C59 // Ol Chiki
            | 0xA620..=0xA629 // Vai
            | 0xA8D0..=0xA8D9 // Saurashtra
            | 0xA900..=0xA909 // Kayah Li
            | 0xA9D0..=0xA9D9 // Javanese
            | 0xA9F0..=0xA9F9 // Myanmar Tai Laing
            | 0xAA50..=0xAA59 // Cham
            | 0xABF0..=0xABF9 // Meetei Mayek
            | 0xFF10..=0xFF19 // Fullwidth ０-９
            | 0x1D7CE..=0x1D7FF // Mathematical styled digits
    )
}

/// Evaluates `newmm._PAT_NONTHAI.match(chars, start)`, returning the exclusive end `char` index.
fn match_pat_nonthai(chars: &[char], start: usize) -> Option<usize> {
    let first = *chars.get(start)?;

    // Branch 1: `[-a-zA-Z]+`
    if first.is_ascii_alphabetic() || first == '-' {
        let mut end = start + 1;
        while end < chars.len() && (chars[end].is_ascii_alphabetic() || chars[end] == '-') {
            end += 1;
        }
        return Some(end);
    }

    // Branch 2: `\d+([,\.]\d+)*`
    if is_unicode_decimal_digit(first) {
        let mut end = start + 1;
        while end < chars.len() && is_unicode_decimal_digit(chars[end]) {
            end += 1;
        }
        loop {
            if end + 1 < chars.len()
                && matches!(chars[end], ',' | '.')
                && is_unicode_decimal_digit(chars[end + 1])
            {
                end += 2;
                while end < chars.len() && is_unicode_decimal_digit(chars[end]) {
                    end += 1;
                }
            } else {
                break;
            }
        }
        return Some(end);
    }

    // Branch 3: `[ \t]+`
    if matches!(first, ' ' | '\t') {
        let mut end = start + 1;
        while end < chars.len() && matches!(chars[end], ' ' | '\t') {
            end += 1;
        }
        return Some(end);
    }

    // Branch 4: `\r?\n`
    if first == '\n' {
        return Some(start + 1);
    }
    if first == '\r' && at_char(chars, start + 1) == Some('\n') {
        return Some(start + 2);
    }

    // Branch 5: `[^\u0E00-\u0E7F \t\r\n]+`
    let is_other_nonthai = |ch: char| -> bool {
        !('\u{0E00}'..='\u{0E7F}').contains(&ch) && !matches!(ch, ' ' | '\t' | '\r' | '\n')
    };
    if is_other_nonthai(first) {
        let mut end = start + 1;
        while end < chars.len() && is_other_nonthai(chars[end]) {
            end += 1;
        }
        return Some(end);
    }

    None
}

#[inline]
fn is_thai_twochars(word_chars: &[char]) -> bool {
    word_chars.len() <= 2 && word_chars.iter().copied().all(is_thai_consonant)
}

// ---------------------------------------------------------------------------
// `ThaiNewmmSegmenter`
// ---------------------------------------------------------------------------

struct CharIndexMap {
    chars: Vec<char>,
    char_to_byte: Vec<usize>,
    byte_to_char: Vec<usize>,
}

impl CharIndexMap {
    fn build(text: &str) -> Self {
        let mut chars = Vec::new();
        let mut char_to_byte = Vec::new();
        let mut byte_to_char = vec![0usize; text.len() + 1];

        for (byte_idx, ch) in text.char_indices() {
            let char_idx = chars.len();
            byte_to_char[byte_idx] = char_idx;
            chars.push(ch);
            char_to_byte.push(byte_idx);
        }
        let total_chars = chars.len();
        char_to_byte.push(text.len());
        byte_to_char[text.len()] = total_chars;

        Self {
            chars,
            char_to_byte,
            byte_to_char,
        }
    }
}

/// Thread-safe `PyThaiNLP` 5.x `newmm` Thai word segmenter.
#[derive(Debug, Clone)]
pub struct ThaiNewmmSegmenter {
    trie: Arc<SafeDoubleArrayTrie>,
    safe_mode: bool,
    external_resources: bool,
}

impl ThaiNewmmSegmenter {
    /// Creates a [`ThaiNewmmSegmenter`] backed by the bundled `CC0-1.0` `words_th.txt` lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when the `bundled-dicts` Cargo feature is disabled, or
    /// propagates decompression / trie validation errors.
    pub fn new() -> Result<Self> {
        Self::with_options(ThaiNewmmOptions::default())
    }

    /// Creates a [`ThaiNewmmSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// - Returns [`SpacyError::Config`] if `bundled-dicts` is disabled and no replacement or
    ///   supplementary vocabulary is provided, or if the resulting dictionary contains zero words.
    /// - Returns [`SpacyError::Io`] or [`SpacyError::InvalidInput`] if external dictionary files
    ///   cannot be read or violate [`SegmenterLimits`].
    pub fn with_options(options: ThaiNewmmOptions) -> Result<Self> {
        let external = options.uses_external_resources();

        // Fast path: pure bundled dictionary without extra or replacement words/files.
        #[cfg(feature = "bundled-dicts")]
        if options.replace_words.is_none()
            && options.replace_dict_path.is_none()
            && options.extra_words.is_empty()
            && options.extra_dict_paths.is_empty()
        {
            let trie = bundled_thai_trie()?;
            return Ok(Self {
                trie,
                safe_mode: options.safe_mode,
                external_resources: false,
            });
        }

        let loader = BoundedResourceLoader::new(options.limits);
        let mut word_set: BTreeSet<String> = if let Some(ref rep_path) = options.replace_dict_path {
            load_external_word_file(rep_path, &loader)?
                .into_iter()
                .collect()
        } else if let Some(ref rep_words) = options.replace_words {
            let mut set = BTreeSet::new();
            for raw in rep_words {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    set.insert(String::from(trimmed));
                }
            }
            set
        } else {
            #[cfg(feature = "bundled-dicts")]
            {
                bundled_thai_word_set()?
            }
            #[cfg(not(feature = "bundled-dicts"))]
            {
                if options.extra_words.is_empty() && options.extra_dict_paths.is_empty() {
                    return Err(SpacyError::Config(String::from(
                        "Thai segmenter requires a custom dictionary (ThaiNewmmOptions) when Cargo feature 'bundled-dicts' is disabled",
                    )));
                }
                BTreeSet::new()
            }
        };

        for extra_path in &options.extra_dict_paths {
            for w in load_external_word_file(extra_path, &loader)? {
                word_set.insert(w);
            }
        }
        for raw in &options.extra_words {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                word_set.insert(String::from(trimmed));
            }
        }

        if word_set.is_empty() {
            return Err(SpacyError::Config(String::from(
                "Thai segmenter dictionary must contain at least one non-whitespace entry",
            )));
        }
        options.limits.validate_entry_count(word_set.len())?;

        let sorted_pairs: Vec<(&str, u32)> = word_set.iter().map(|s| (s.as_str(), 1_u32)).collect();
        let trie = Arc::new(SafeDoubleArrayTrie::from_sorted_entries(&sorted_pairs)?);

        Ok(Self {
            trie,
            safe_mode: options.safe_mode,
            external_resources: external,
        })
    }

    /// Returns `true` if `safe_mode` window chunking is enabled.
    #[must_use]
    pub const fn is_safe_mode(&self) -> bool {
        self.safe_mode
    }

    /// Returns `true` if this segmenter was initialized from external dictionary files on disk.
    #[must_use]
    pub const fn uses_external_resources(&self) -> bool {
        self.external_resources
    }

    /// Borrows the backing [`SafeDoubleArrayTrie`].
    #[must_use]
    pub fn lexicon(&self) -> &SafeDoubleArrayTrie {
        &self.trie
    }

    /// Segments `text` using `PyThaiNLP` `newmm.segment` rules (including whitespace segments),
    /// returning contiguous UTF-8 byte ranges covering `0..text.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if BFS path resolution exceeds `limits`.
    pub fn segment_raw_ranges(
        &self,
        text: &str,
        limits: &SegmenterLimits,
    ) -> Result<Vec<Range<usize>>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let imap = CharIndexMap::build(text);
        let char_ranges = if !self.safe_mode || imap.chars.len() < THAI_SAFE_SCAN_END_CHARS {
            self.onecut_slice(text, &imap, 0, imap.chars.len(), limits)?
        } else {
            self.safe_split_and_cut(text, &imap, limits)?
        };

        Ok(char_ranges
            .into_iter()
            .map(|r| imap.char_to_byte[r.start]..imap.char_to_byte[r.end])
            .collect())
    }

    fn safe_split_and_cut(
        &self,
        text: &str,
        imap: &CharIndexMap,
        limits: &SegmenterLimits,
    ) -> Result<Vec<Range<usize>>> {
        let total_chars = imap.chars.len();
        let mut cursor = 0usize;
        let mut all_ranges = Vec::new();

        while total_chars - cursor >= THAI_SAFE_SCAN_END_CHARS {
            let cut_rel = self.find_safe_cut_pos(text, imap, cursor, limits)?;
            let part_end = cursor + cut_rel;
            let part_ranges = self.onecut_slice(text, imap, cursor, part_end, limits)?;
            all_ranges.extend(part_ranges);
            cursor = part_end;
        }

        if cursor < total_chars {
            let tail_ranges = self.onecut_slice(text, imap, cursor, total_chars, limits)?;
            all_ranges.extend(tail_ranges);
        }

        Ok(all_ranges)
    }

    fn find_safe_cut_pos(
        &self,
        text: &str,
        imap: &CharIndexMap,
        base_char: usize,
        limits: &SegmenterLimits,
    ) -> Result<usize> {
        let win_start = base_char + THAI_SAFE_SCAN_BEGIN_CHARS;
        let win_end = base_char + THAI_SAFE_SCAN_END_CHARS;
        let sample_chars = &imap.chars[win_start..win_end];

        if let Some(space_rel) = sample_chars.iter().rposition(|&c| c == ' ') {
            return Ok(THAI_SAFE_SCAN_BEGIN_CHARS + space_rel + 1);
        }

        let sample_tokens = self.onecut_slice(text, imap, win_start, win_end, limits)?;
        let mut token_max_idx = 0usize;
        let mut token_max_len = 0usize;
        for (idx, r) in sample_tokens.iter().enumerate() {
            let tok_len = r.end - r.start;
            if tok_len >= token_max_len {
                token_max_len = tok_len;
                token_max_idx = idx;
            }
        }

        let cut_abs = sample_tokens
            .get(token_max_idx)
            .map_or(win_start, |r| r.start);
        Ok(cut_abs - base_char)
    }

    fn onecut_slice(
        &self,
        full_text: &str,
        full_imap: &CharIndexMap,
        slice_start_char: usize,
        slice_end_char: usize,
        limits: &SegmenterLimits,
    ) -> Result<Vec<Range<usize>>> {
        let sub_chars = &full_imap.chars[slice_start_char..slice_end_char];
        let len_text = sub_chars.len();
        if len_text == 0 {
            return Ok(Vec::new());
        }

        let sub_byte_start = full_imap.char_to_byte[slice_start_char];
        let sub_byte_end = full_imap.char_to_byte[slice_end_char];
        let sub_text = &full_text[sub_byte_start..sub_byte_end];

        let valid_poss = valid_tcc_char_boundaries(sub_chars);
        let mut graph: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        let mut graph_size = 0usize;
        let mut pos_list: BTreeSet<usize> = BTreeSet::new();
        pos_list.insert(0);
        let mut end_pos = 0usize;
        let mut emitted: Vec<Range<usize>> = Vec::new();

        while let Some(&peek_pos) = pos_list.first() {
            if peek_pos >= len_text {
                break;
            }
            let Some(begin_pos) = pos_list.pop_first() else {
                break;
            };

            let begin_byte_in_sub =
                full_imap.char_to_byte[slice_start_char + begin_pos] - sub_byte_start;
            for hit in self.trie.prefix_matches_at(sub_text, begin_byte_in_sub) {
                let abs_end_byte = sub_byte_start + hit.end_byte;
                let end_pos_cand = full_imap.byte_to_char[abs_end_byte] - slice_start_char;
                if valid_poss[end_pos_cand] {
                    graph.entry(begin_pos).or_default().push(end_pos_cand);
                    graph_size += 1;
                    pos_list.insert(end_pos_cand);

                    if graph_size > THAI_NEWMM_MAX_GRAPH_SIZE {
                        break;
                    }
                }
            }

            if pos_list.len() == 1 {
                let Some(&goal) = pos_list.first() else {
                    break;
                };
                let Some(path) =
                    DagShortestPathSolver::shortest_hop_path(&graph, end_pos, goal, limits)?
                else {
                    return Err(SpacyError::InvalidInput(String::from(
                        "Thai newmm cut-point goal unreachable in local DAG",
                    )));
                };
                graph_size = 0;
                graph.clear();
                for &pos in path.iter().skip(1) {
                    emitted.push((slice_start_char + end_pos)..(slice_start_char + pos));
                    end_pos = pos;
                }
            } else if pos_list.is_empty() {
                let skip_end = self.find_skip_end(
                    full_imap,
                    slice_start_char,
                    sub_chars,
                    sub_text,
                    sub_byte_start,
                    begin_pos,
                    &valid_poss,
                );
                graph_size = 0;
                graph.clear();
                emitted.push((slice_start_char + begin_pos)..(slice_start_char + skip_end));
                end_pos = skip_end;
                pos_list.insert(end_pos);
            }
        }

        Ok(emitted)
    }

    #[allow(clippy::too_many_arguments)]
    fn find_skip_end(
        &self,
        full_imap: &CharIndexMap,
        slice_start_char: usize,
        sub_chars: &[char],
        sub_text: &str,
        sub_byte_start: usize,
        begin_pos: usize,
        valid_poss: &[bool],
    ) -> usize {
        if let Some(nonthai_end) = match_pat_nonthai(sub_chars, begin_pos) {
            return nonthai_end;
        }

        let len_text = sub_chars.len();
        for pos in (begin_pos + 1)..len_text {
            if valid_poss[pos] {
                let pos_byte_in_sub =
                    full_imap.char_to_byte[slice_start_char + pos] - sub_byte_start;
                let has_longer_thai_word = self
                    .trie
                    .prefix_matches_at(sub_text, pos_byte_in_sub)
                    .any(|hit| {
                        let abs_end_byte = sub_byte_start + hit.end_byte;
                        let end_char = full_imap.byte_to_char[abs_end_byte] - slice_start_char;
                        valid_poss[end_char] && !is_thai_twochars(&sub_chars[pos..end_char])
                    });
                if has_longer_thai_word {
                    return pos;
                }
                if match_pat_nonthai(sub_chars, pos).is_some() {
                    return pos;
                }
            }
        }

        len_text
    }
}

impl RawSegmenter for ThaiNewmmSegmenter {
    fn lang_code(&self) -> &str {
        "th"
    }

    fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
        line_chunk_ranges(text)
    }

    fn segment_normalized(
        &self,
        view: &NormalizedView<'_>,
        _granularity: SegmentationGranularity,
        limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>> {
        let text = view.as_str();
        let raw_ranges = self.segment_raw_ranges(text, limits)?;
        let mut spans = Vec::with_capacity(raw_ranges.len());

        for range in raw_ranges {
            let slice = &text[range.clone()];
            if slice.chars().all(char::is_whitespace) {
                continue;
            }
            spans.push(RawMorphemeSpan::new(
                view.project_to_original(range)?,
                "TH_NEWMM",
            ));
        }

        Ok(spans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut_raw_tokens<'a>(seg: &ThaiNewmmSegmenter, text: &'a str) -> Vec<&'a str> {
        let ranges = seg
            .segment_raw_ranges(text, &SegmenterLimits::default())
            .unwrap();
        ranges.into_iter().map(|r| &text[r]).collect()
    }

    #[test]
    fn tcc_p_scanner_matches_upstream_cluster_examples_and_lookaheads() {
        let tcc_slices = |s: &str| -> Vec<String> {
            let mask = valid_tcc_boundaries(s);
            let mut out = Vec::new();
            let mut prev = 0usize;
            for (i, &flag) in mask.iter().enumerate() {
                if flag {
                    out.push(String::from(&s[prev..i]));
                    prev = i;
                }
            }
            out
        };

        assert!(tcc_slices("").is_empty());
        assert_eq!(
            tcc_slices("ประเทศไทย"),
            vec!["ป", "ระ", "เท", "ศ", "ไท", "ย"]
        );
        assert_eq!(tcc_slices("พิสูจน์ได้ค่ะ"), vec!["พิ", "สูจน์", "ได้", "ค่ะ"]);
        assert_eq!(
            tcc_slices("หอมรดกไทย"),
            vec!["ห", "อ", "ม", "ร", "ด", "ก", "ไท", "ย"]
        );
        // Lookahead rule 9 (`เcืtอะ?k`) on "เรือน้อยลอยอยู่" -> "เรือ" stays together in tcc_p!
        assert_eq!(
            tcc_slices("เรือน้อยลอยอยู่"),
            vec!["เรือ", "น้", "อ", "ย", "ล", "อ", "ย", "อ", "ยู่"]
        );
        // Lookahead rules 4 & 10 (`ย(?=[เ-ไก-ฮ]|$)k`) plus greedy `k` backtracking:
        assert_eq!(tcc_slices("เกียก"), vec!["เกีย", "ก"]);
        assert_eq!(tcc_slices("เกียก์"), vec!["เกียก์"]);
    }

    #[test]
    fn custom_dict_newmm_matches_upstream_characterization_cases_and_safe_mode() {
        let dict_a = [
            "ผม",
            "กิน",
            "ข้าว",
            "เธอ",
            "เล่น",
            "เกม",
            "แมว",
            "บ้าน",
            "โรงเรียน",
            "ไป",
            "กลับ",
            "มาก",
            "ดี",
            "รถ",
            "ถนน",
            "น้ำ",
            "ใหญ่",
            "ประเทศ",
            "ไทย",
            "ประ",
            "เทศ",
            "ภาษา",
            "เฉียบ",
            "พลัน",
            "เฉียบพลัน",
            "ปวด",
            "ก",
            "กก",
            "กา",
            "การ",
            "ทำ",
            "งาน",
            "ๆ",
            "ฯ",
            "ใ",
            "เ",
            "ั",
        ];
        let seg_a =
            ThaiNewmmSegmenter::with_options(ThaiNewmmOptions::new().with_replace_words(dict_a))
                .unwrap();
        let seg_a_safe = ThaiNewmmSegmenter::with_options(
            ThaiNewmmOptions::new()
                .with_replace_words(dict_a)
                .with_safe_mode(true),
        )
        .unwrap();

        assert_eq!(
            cut_raw_tokens(&seg_a, "Helloๆโรงเรียนกากบ้านเกม"),
            vec!["Hello", "ๆ", "โรงเรียน", "กา", "ก", "บ้าน", "เกม"]
        );
        assert_eq!(
            cut_raw_tokens(&seg_a, "ฯ1,234.5แมวๆประกิน1,234.5ปวดบ้านทำข์"),
            vec![
                "ฯ",
                "1,234.5",
                "แมว",
                "ๆ",
                "ประ",
                "กิน",
                "1,234.5",
                "ปวด",
                "บ้าน",
                "ทำข์"
            ]
        );
        assert_eq!(
            cut_raw_tokens(&seg_a_safe, "!!日本ญเทศไทย   1,234.5เฉียบฤๅ"),
            vec!["!!日本", "ญ", "เทศ", "ไทย", "   ", "1,234.5", "เฉียบ", "ฤๅ"]
        );

        // Graph cutoff (> 50 edges) + safe_mode char window (100..140) exact match with _DICT_G:
        let mut dict_g: Vec<String> = (1..60).map(|n| "ก".repeat(n)).collect();
        dict_g.push(String::from("กา"));
        dict_g.push(String::from("ข"));
        let seg_g_safe = ThaiNewmmSegmenter::with_options(
            ThaiNewmmOptions::new()
                .with_replace_words(dict_g.clone())
                .with_safe_mode(true),
        )
        .unwrap();
        let long_g = format!("{} ", "ก".repeat(139));
        assert_eq!(
            cut_raw_tokens(&seg_g_safe, &long_g),
            vec![
                "ก".repeat(51),
                "ก".repeat(51),
                "ก".repeat(37),
                String::from(" ")
            ]
        );
    }

    #[test]
    fn thai_lexical_attributes_match_spacy_stop_words_and_like_num() {
        assert_eq!(TH_STOP_WORDS.len(), 1006);
        assert!(th_like_num("1,234.56"));
        assert!(th_like_num("-1/2"));
        assert!(th_like_num("๐๐๓"));
        assert!(th_like_num("ยี่สิบเอ็ด"));
        assert!(th_like_num("ล้านล้าน"));
        assert!(!th_like_num("หกสิบ")); // Absent from upstream spacy/lang/th/lex_attrs.py _num_words.
        assert!(!th_like_num("ภาษาไทย"));
    }
}
