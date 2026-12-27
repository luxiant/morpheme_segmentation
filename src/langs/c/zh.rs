//! Chinese (`zh`) `Jieba` non-statistical DAG dynamic-programming and `BiMM` word segmenter.
//!
//! Implements `Jieba` (`cut(..., cut_all=False, HMM=False)`) mixed-block scanning
//! (`re_han_default`), prefix DAG construction, `Q40` pure-integer natural-logarithm backward
//! dynamic programming with longest-forward-end tie breaking, `re_eng` single-ASCII-alphanumeric
//! re-buffering, single-trie [`BiMmSolver`] mode, `MIT` `extra_dict/dict.txt.small` bundled
//! dictionary loading, [`BoundedResourceLoader`] external dictionary ingestion, and in-memory
//! `add_word` / `del_word` / `suggest_freq` tuning.

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "bundled-dicts")]
use std::sync::OnceLock;

use spacy_infra::error::{Result, SpacyError};

use crate::engines::trie_dag::{
    BiMmSolver, BiMmTieBreak, DagWeightedDpSolver, WeightedDagEdge, fixed_ln_diff,
    line_chunk_ranges,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::c::zh_lex;
use crate::lexicon::{BoundedResourceLoader, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-2 — Score Chinese prefix DAG paths with deterministic Q40 pure-integer natural-log DP without HMM/ML.
// DD:F-3 — Emit original UTF-8 byte spans across Han, ASCII, and punctuation while build_lossless_doc restores spaces.
// DD:F-4 — Share immutable ChineseLexicon via OnceLock<Arc<_>> under #![deny(unsafe_code)] and SegmenterLimits.
// DD:DQ-5 — Load MIT extra_dict/dict.txt.small (1.23 MiB 2-column uncompressed, <= 2 MiB) from zlib bundled bytes.
// DD:DQ-33 — Override Stage 0 chunk_ranges with line_chunk_ranges so inline Han-ASCII compounds ("B超", "100%") stay intact.
// DD:DQ-36 — Implement Jieba non-HMM DagDp (re_han_default, Q40 fixed_ln_diff, longest-end tie-break, re_eng) and BiMm.
// DD:DQ-38 — Return an explicit SpacyError when bundled-dicts is disabled and no external or in-memory lexicon is provided.

pub use zh_lex::{ZH_STOP_WORDS, zh_like_num};

#[cfg(feature = "bundled-dicts")]
static BUNDLED_ZH_DICT_SMALL_ZLIB: &[u8] = include_bytes!("../../../resources/zh_dict_small.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_ZH_LEXICON: OnceLock<Arc<ChineseLexicon>> = OnceLock::new();

#[derive(Debug, Clone)]
struct ChineseLexicon {
    trie: SafeDoubleArrayTrie,
    freqs: Arc<[u64]>,
    weights_q40: Arc<[i64]>,
    fallback_weight_q40: i64,
    total_freq: u64,
}

impl ChineseLexicon {
    fn from_sorted_pairs(sorted: Vec<(String, u64)>, total_freq: u64) -> Result<Self> {
        let mut trie_entries: Vec<(&str, u32)> = Vec::with_capacity(sorted.len());
        let mut freqs: Vec<u64> = Vec::with_capacity(sorted.len());
        let mut weights_q40: Vec<i64> = Vec::with_capacity(sorted.len());

        for (idx, (word, freq)) in sorted.iter().enumerate() {
            let entry_id = u32::try_from(idx).map_err(|_| {
                SpacyError::InvalidInput(String::from(
                    "Chinese lexicon entry count exceeded u32::MAX",
                ))
            })?;
            trie_entries.push((word.as_str(), entry_id));
            freqs.push(*freq);
            let weight = if *freq > 0 {
                fixed_ln_diff(*freq, total_freq)
            } else {
                fixed_ln_diff(1, total_freq)
            };
            weights_q40.push(weight);
        }

        let trie = SafeDoubleArrayTrie::from_sorted_entries(&trie_entries)?;
        let fallback_weight_q40 = fixed_ln_diff(1, total_freq);

        Ok(Self {
            trie,
            freqs: Arc::from(freqs),
            weights_q40: Arc::from(weights_q40),
            fallback_weight_q40,
            total_freq,
        })
    }

    fn from_mutable_dict(dict: &MutableChineseDict) -> Result<Self> {
        if dict.entries.is_empty() {
            return Err(SpacyError::Config(String::from(
                "Chinese segmenter dictionary must contain at least one entry",
            )));
        }
        let sorted: Vec<(String, u64)> =
            dict.entries.iter().map(|(w, &f)| (w.clone(), f)).collect();
        Self::from_sorted_pairs(sorted, dict.total_freq)
    }

    fn freq_of_id(&self, entry_id: u32) -> u64 {
        self.freqs.get(entry_id as usize).copied().unwrap_or(0)
    }

    fn weight_of_id(&self, entry_id: u32) -> i64 {
        self.weights_q40
            .get(entry_id as usize)
            .copied()
            .unwrap_or(self.fallback_weight_q40)
    }

    fn lookup_freq(&self, word: &str) -> Option<u64> {
        let id = self.trie.exact_match(word)?;
        Some(self.freq_of_id(id))
    }

    fn export_mutable(
        &self,
        keys_source: Option<&BTreeMap<String, u64>>,
    ) -> Result<MutableChineseDict> {
        if let Some(existing) = keys_source {
            return Ok(MutableChineseDict {
                entries: existing.clone(),
                total_freq: self.total_freq,
            });
        }
        Err(SpacyError::Internal(String::from(
            "unexpected missing key map during mutable Chinese dictionary export",
        )))
    }
}

#[cfg(feature = "bundled-dicts")]
fn decode_bundled_zh_lines() -> Result<Arc<[u8]>> {
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_ZH_DICT_SMALL_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    Ok(raw_bytes)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_chinese_lexicon() -> Result<Arc<ChineseLexicon>> {
    if let Some(existing) = BUNDLED_ZH_LEXICON.get() {
        return Ok(Arc::clone(existing));
    }

    let raw_bytes = decode_bundled_zh_lines()?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Chinese dictionary is not valid UTF-8: {e}"),
    })?;

    let mut sorted: Vec<(String, u64)> = Vec::new();
    let mut total_freq = 0_u64;
    for (lineno, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((word, freq_str)) = trimmed.split_once(' ') else {
            return Err(SpacyError::Serialization {
                format: "zh_dict",
                message: format!("malformed bundled Chinese entry at line {}", lineno + 1),
            });
        };
        let freq = freq_str
            .parse::<u64>()
            .map_err(|e| SpacyError::Serialization {
                format: "zh_dict",
                message: format!(
                    "invalid bundled Chinese frequency '{}' at line {}: {e}",
                    freq_str,
                    lineno + 1
                ),
            })?;
        total_freq = total_freq.saturating_add(freq);
        sorted.push((String::from(word), freq));
    }

    let lex = Arc::new(ChineseLexicon::from_sorted_pairs(sorted, total_freq)?);
    if BUNDLED_ZH_LEXICON.set(Arc::clone(&lex)).is_err()
        && let Some(raced) = BUNDLED_ZH_LEXICON.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(lex)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_mutable_chinese_dict() -> Result<MutableChineseDict> {
    let raw_bytes = decode_bundled_zh_lines()?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Chinese dictionary is not valid UTF-8: {e}"),
    })?;

    let mut entries = BTreeMap::new();
    let mut total_freq = 0_u64;
    for (lineno, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((word, freq_str)) = trimmed.split_once(' ') else {
            return Err(SpacyError::Serialization {
                format: "zh_dict",
                message: format!("malformed bundled Chinese entry at line {}", lineno + 1),
            });
        };
        let freq = freq_str
            .parse::<u64>()
            .map_err(|e| SpacyError::Serialization {
                format: "zh_dict",
                message: format!(
                    "invalid bundled Chinese frequency '{}' at line {}: {e}",
                    freq_str,
                    lineno + 1
                ),
            })?;
        total_freq = total_freq.saturating_add(freq);
        entries.insert(String::from(word), freq);
    }

    Ok(MutableChineseDict {
        entries,
        total_freq,
    })
}

/// Segmentation algorithm mode used by [`ChineseJiebaSegmenter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ChineseSegmentMode {
    /// `Jieba` non-statistical prefix-DAG backward dynamic programming (`cut_all=False, HMM=False`).
    #[default]
    DagDp,
    /// Single-trie Bidirectional Maximum Matching ([`BiMmSolver`]).
    BiMm,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ChineseLexiconEdit {
    AddWord { word: String, freq: Option<u64> },
    DelWord { word: String },
    TuneJoin { word: String },
    TuneSplit { segments: Vec<String> },
}

/// Configuration options for [`ChineseJiebaSegmenter`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ChineseJiebaOptions {
    /// Active Chinese word segmentation algorithm (`DagDp` by default).
    pub mode: ChineseSegmentMode,
    /// Residual tie-break rule applied when [`Self::mode`] is [`ChineseSegmentMode::BiMm`].
    pub bimm_tie_break: BiMmTieBreak,
    /// Optional external primary dictionary path (`dict.txt` or `dict.txt.big` format,
    /// loaded via [`BoundedResourceLoader`], `serializable = false`).
    pub dict_path: Option<PathBuf>,
    /// Optional external user dictionary paths (`word [freq [tag]]` format, loaded via
    /// [`BoundedResourceLoader`], `serializable = false`).
    pub user_dict_paths: Vec<PathBuf>,
    /// Optional in-memory `(word, freq)` replacement base dictionary (`serializable = true`).
    pub replace_entries: Option<Vec<(String, u64)>>,
    /// Ordered in-memory `add_word`, `del_word`, and `suggest_freq` adjustments (`serializable = true`).
    edits: Vec<ChineseLexiconEdit>,
    /// Resource bounds enforced during external dictionary loading.
    pub limits: SegmenterLimits,
}

impl ChineseJiebaOptions {
    /// Creates default [`ChineseJiebaOptions`] ([`ChineseSegmentMode::DagDp`], bundled `dict.txt.small`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Selects [`ChineseSegmentMode::DagDp`] or [`ChineseSegmentMode::BiMm`].
    #[must_use]
    pub const fn with_mode(mut self, mode: ChineseSegmentMode) -> Self {
        self.mode = mode;
        self
    }

    /// Overrides the residual [`BiMmTieBreak`] rule for [`ChineseSegmentMode::BiMm`].
    #[must_use]
    pub const fn with_bimm_tie_break(mut self, tie_break: BiMmTieBreak) -> Self {
        self.bimm_tie_break = tie_break;
        self
    }

    /// Replaces the primary dictionary with an external UTF-8 dictionary file (`word freq [tag]`).
    #[must_use]
    pub fn with_dict_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.dict_path = Some(path.into());
        self
    }

    /// Appends an external UTF-8 user dictionary file (`word [freq [tag]]`).
    #[must_use]
    pub fn with_user_dict_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.user_dict_paths.push(path.into());
        self
    }

    /// Replaces the primary dictionary with an in-memory sequence of `(word, freq)` entries.
    #[must_use]
    pub fn with_replace_entries<I, S>(mut self, entries: I) -> Self
    where
        I: IntoIterator<Item = (S, u64)>,
        S: Into<String>,
    {
        self.replace_entries = Some(entries.into_iter().map(|(w, f)| (w.into(), f)).collect());
        self
    }

    /// Appends an in-memory `Jieba` `add_word(word, freq)` operation (`None` auto-computes `suggest_freq`).
    pub fn add_word(&mut self, word: impl Into<String>, freq: Option<u64>) -> &mut Self {
        self.edits.push(ChineseLexiconEdit::AddWord {
            word: word.into(),
            freq,
        });
        self
    }

    /// Builder variant of [`Self::add_word`].
    #[must_use]
    pub fn with_added_word(mut self, word: impl Into<String>, freq: Option<u64>) -> Self {
        self.add_word(word, freq);
        self
    }

    /// Appends an in-memory `Jieba` `del_word(word)` operation (`add_word(word, 0)`).
    pub fn del_word(&mut self, word: impl Into<String>) -> &mut Self {
        self.edits
            .push(ChineseLexiconEdit::DelWord { word: word.into() });
        self
    }

    /// Builder variant of [`Self::del_word`].
    #[must_use]
    pub fn with_deleted_word(mut self, word: impl Into<String>) -> Self {
        self.del_word(word);
        self
    }

    /// Appends an in-memory `Jieba` `suggest_freq(word, tune=True)` operation forcing `word` to join.
    pub fn tune_word(&mut self, word: impl Into<String>) -> &mut Self {
        self.edits
            .push(ChineseLexiconEdit::TuneJoin { word: word.into() });
        self
    }

    /// Builder variant of [`Self::tune_word`].
    #[must_use]
    pub fn with_tuned_word(mut self, word: impl Into<String>) -> Self {
        self.tune_word(word);
        self
    }

    /// Appends an in-memory `Jieba` `suggest_freq((s1, s2, ...), tune=True)` operation forcing a split.
    pub fn tune_split<I, S>(&mut self, segments: I) -> &mut Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.edits.push(ChineseLexiconEdit::TuneSplit {
            segments: segments.into_iter().map(Into::into).collect(),
        });
        self
    }

    /// Builder variant of [`Self::tune_split`].
    #[must_use]
    pub fn with_tuned_split<I, S>(mut self, segments: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.tune_split(segments);
        self
    }

    /// Overrides [`SegmenterLimits`] enforced during external dictionary loading.
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns `true` when external filesystem dictionary paths are configured, making any
    /// wrapping [`SegmenterDocTokenizer`](crate::bridge::SegmenterDocTokenizer) non-serializable.
    #[must_use]
    pub fn uses_external_resources(&self) -> bool {
        self.dict_path.is_some() || !self.user_dict_paths.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Mutable lexicon assembly & pure-integer `Jieba` `suggest_freq`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct MutableChineseDict {
    entries: BTreeMap<String, u64>,
    total_freq: u64,
}

impl MutableChineseDict {
    fn from_primary_entries<I>(entries: I, limits: &SegmenterLimits) -> Result<Self>
    where
        I: IntoIterator<Item = (String, u64)>,
    {
        let mut dict = Self::default();
        let mut count = 0usize;
        for (raw_word, freq) in entries {
            let word = raw_word.trim();
            if word.is_empty() {
                return Err(SpacyError::InvalidInput(String::from(
                    "Chinese dictionary entry word must not be empty",
                )));
            }
            count += 1;
            limits.validate_entry_count(count)?;
            dict.entries.insert(String::from(word), freq);
            dict.total_freq = dict.total_freq.saturating_add(freq);
        }
        Ok(dict)
    }

    fn apply_add_word(
        &mut self,
        raw_word: &str,
        explicit_freq: Option<u64>,
        limits: &SegmenterLimits,
    ) -> Result<u64> {
        let word = raw_word.trim();
        if word.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "Chinese add_word target must not be empty",
            )));
        }
        let freq = match explicit_freq {
            Some(f) => f,
            None => self.suggest_join_freq(word, limits)?,
        };
        if !self.entries.contains_key(word) {
            limits.validate_entry_count(self.entries.len() + 1)?;
        }
        // Matches upstream Jieba `add_word`: overwrites `FREQ[word] = freq` and increments `total += freq`.
        self.entries.insert(String::from(word), freq);
        self.total_freq = self.total_freq.saturating_add(freq);
        Ok(freq)
    }

    fn apply_del_word(&mut self, raw_word: &str, limits: &SegmenterLimits) -> Result<()> {
        self.apply_add_word(raw_word, Some(0), limits)?;
        Ok(())
    }

    fn suggest_join_freq(&self, word: &str, limits: &SegmenterLimits) -> Result<u64> {
        if word.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "Chinese suggest_freq word must not be empty",
            )));
        }
        let segments = self.cut_word_no_hmm(word, limits)?;
        let freqs: Vec<u64> = segments
            .iter()
            .map(|seg| self.entries.get(*seg).copied().unwrap_or(1))
            .collect();
        let scaled = product_times_total_pure_int(&freqs, self.total_freq);
        let existing_or_1 = self.entries.get(word).copied().unwrap_or(1);
        Ok(scaled.saturating_add(1).max(existing_or_1))
    }

    fn suggest_split_freq<S: AsRef<str>>(&self, segments: &[S]) -> Result<u64> {
        if segments.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "Chinese suggest_split_freq requires at least one segment",
            )));
        }
        let mut joined = String::new();
        let mut freqs = Vec::with_capacity(segments.len());
        for seg_ref in segments {
            let seg = seg_ref.as_ref();
            if seg.is_empty() {
                return Err(SpacyError::InvalidInput(String::from(
                    "Chinese suggest_split_freq segment must not be empty",
                )));
            }
            joined.push_str(seg);
            freqs.push(self.entries.get(seg).copied().unwrap_or(1));
        }
        let scaled = product_times_total_pure_int(&freqs, self.total_freq);
        let existing_or_0 = self.entries.get(&joined).copied().unwrap_or(0);
        Ok(scaled.min(existing_or_0))
    }

    fn cut_word_no_hmm<'a>(&self, text: &'a str, limits: &SegmenterLimits) -> Result<Vec<&'a str>> {
        let mut pieces = Vec::new();
        for (is_han_blk, range) in iter_jieba_outer_blocks(text) {
            let sub = &text[range];
            if is_han_blk {
                let blk_ranges = self.solve_block_dag_dp(sub, limits)?;
                for r in blk_ranges {
                    pieces.push(&sub[r]);
                }
            } else {
                for ch_range in iter_non_block_tokens_including_ws(sub) {
                    pieces.push(&sub[ch_range]);
                }
            }
        }
        Ok(pieces)
    }

    fn solve_block_dag_dp(&self, blk: &str, limits: &SegmenterLimits) -> Result<Vec<Range<usize>>> {
        let char_starts: Vec<usize> = blk.char_indices().map(|(i, _)| i).collect();
        let n = char_starts.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let char_end = |idx: usize| -> usize {
            if idx + 1 < n {
                char_starts[idx + 1]
            } else {
                blk.len()
            }
        };

        let fallback_w = fixed_ln_diff(1, self.total_freq);
        let mut edges_by_start: Vec<Vec<WeightedDagEdge>> = Vec::with_capacity(n);
        for (start_idx, &start_byte) in char_starts.iter().enumerate() {
            let mut edges = Vec::new();
            for end_idx in start_idx..n {
                let end_byte = char_end(end_idx);
                let cand = &blk[start_byte..end_byte];
                if let Some(&freq) = self.entries.get(cand)
                    && freq > 0
                {
                    edges.push(WeightedDagEdge::new(
                        end_idx + 1,
                        fixed_ln_diff(freq, self.total_freq),
                    ));
                }
            }
            if edges.is_empty() {
                edges.push(WeightedDagEdge::new(start_idx + 1, fallback_w));
            }
            edges_by_start.push(edges);
        }

        let unit_ranges = DagWeightedDpSolver::solve_edges(n, &edges_by_start, limits)?;
        let raw_byte_ranges: Vec<Range<usize>> = unit_ranges
            .into_iter()
            .map(|r| char_starts[r.start]..char_end(r.end - 1))
            .collect();
        Ok(merge_single_ascii_alnum_runs(blk, raw_byte_ranges))
    }
}

/// Evaluates `int((f_1 / total) * ... * (f_k / total) * total)` using pure `u128` integer
/// arithmetic without floating-point operations.
fn product_times_total_pure_int(freqs: &[u64], total: u64) -> u64 {
    if freqs.is_empty() {
        return total;
    }
    if total == 0 {
        return 0;
    }
    if freqs.len() == 1 {
        return freqs[0];
    }
    if freqs.contains(&0) {
        return 0;
    }

    let total_u128 = u128::from(total);
    // Keep 32 fractional bits when `total < 2^42` so multi-segment chained divisions do not
    // accumulate premature floor truncation (`(2^74 * 2^42) < 2^128`).
    if total < (1_u64 << 42) {
        let mut acc_q32 = u128::from(freqs[0]) << 32;
        for &f in &freqs[1..] {
            let f_clamped = u128::from(f.min(u64::MAX));
            acc_q32 = match acc_q32.checked_mul(f_clamped) {
                Some(prod) => prod / total_u128,
                None => ((acc_q32 >> 16) * f_clamped / total_u128) << 16,
            };
        }
        let unshifted = acc_q32 >> 32;
        u64::try_from(unshifted).unwrap_or(u64::MAX)
    } else {
        let mut acc = u128::from(freqs[0]);
        for &f in &freqs[1..] {
            acc = (acc.saturating_mul(u128::from(f))) / total_u128;
        }
        u64::try_from(acc).unwrap_or(u64::MAX)
    }
}

fn load_external_primary_dict(
    path: &Path,
    loader: &BoundedResourceLoader,
) -> Result<MutableChineseDict> {
    let raw = loader.read_file_bytes(path)?;
    let text = std::str::from_utf8(&raw).map_err(|e| {
        SpacyError::InvalidInput(format!(
            "Chinese dictionary file '{}' is not valid UTF-8: {e}",
            path.display()
        ))
    })?;
    let body = text.strip_prefix('\u{FEFF}').unwrap_or(text);

    let mut dict = MutableChineseDict::default();
    let mut count = 0usize;
    for (idx, raw_line) in body.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (word, freq_opt) = parse_jieba_dict_line(trimmed, path, idx + 1, true)?;
        let freq = freq_opt.unwrap_or(1);
        count += 1;
        loader.limits().validate_entry_count(count)?;
        dict.entries.insert(word, freq);
        dict.total_freq = dict.total_freq.saturating_add(freq);
    }

    if dict.entries.is_empty() {
        return Err(SpacyError::InvalidInput(format!(
            "Chinese primary dictionary file '{}' contains zero valid entries",
            path.display()
        )));
    }
    Ok(dict)
}

fn apply_external_user_dict(
    dict: &mut MutableChineseDict,
    path: &Path,
    loader: &BoundedResourceLoader,
) -> Result<()> {
    let raw = loader.read_file_bytes(path)?;
    let text = std::str::from_utf8(&raw).map_err(|e| {
        SpacyError::InvalidInput(format!(
            "Chinese user dictionary file '{}' is not valid UTF-8: {e}",
            path.display()
        ))
    })?;
    let body = text.strip_prefix('\u{FEFF}').unwrap_or(text);

    for (idx, raw_line) in body.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (word, freq_opt) = parse_jieba_dict_line(trimmed, path, idx + 1, false)?;
        dict.apply_add_word(&word, freq_opt, loader.limits())?;
    }
    Ok(())
}

/// Parses a `1..=3` column `Jieba` dictionary line (`word [freq [tag]]` or `word [tag]`),
/// preserving words that start with `'#'` (such as `"#"`, `"#号"`, `"C#"`).
fn parse_jieba_dict_line(
    line: &str,
    path: &Path,
    lineno: usize,
    require_freq: bool,
) -> Result<(String, Option<u64>)> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.is_empty() || parts.len() > 3 {
        return Err(SpacyError::InvalidInput(format!(
            "invalid Chinese dictionary entry in '{}' at line {lineno}: '{line}'",
            path.display()
        )));
    }

    let word = parts[0];
    if parts.len() == 1 {
        if require_freq {
            return Err(SpacyError::InvalidInput(format!(
                "missing frequency column in Chinese primary dictionary '{}' at line {lineno}: '{line}'",
                path.display()
            )));
        }
        return Ok((String::from(word), None));
    }

    if let Ok(freq) = parts[1].parse::<u64>() {
        return Ok((String::from(word), Some(freq)));
    }

    // User-dict 2-column `word pos_tag` form (`re_userdict`: `^(.+?)( [0-9]+)?( [a-z]+)?$`)
    if !require_freq && parts.len() == 2 && parts[1].chars().all(|c| c.is_ascii_alphabetic()) {
        return Ok((String::from(word), None));
    }

    Err(SpacyError::InvalidInput(format!(
        "invalid frequency '{}' in Chinese dictionary '{}' at line {lineno}",
        parts[1],
        path.display()
    )))
}

// ---------------------------------------------------------------------------
// `re_han_default` and `re_eng` pure-Rust scanners
// ---------------------------------------------------------------------------

#[inline]
const fn is_jieba_han_block_char(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FD5}')
        || ch.is_ascii_alphanumeric()
        || matches!(ch, '+' | '#' | '&' | '.' | '_' | '%' | '-')
}

#[inline]
fn is_single_ascii_alnum(slice: &str) -> bool {
    slice.len() == 1 && slice.as_bytes()[0].is_ascii_alphanumeric()
}

fn iter_jieba_outer_blocks(text: &str) -> Vec<(bool, Range<usize>)> {
    let mut blocks = Vec::new();
    let mut cur_start = 0usize;
    let mut cur_kind: Option<bool> = None;

    for (byte_idx, ch) in text.char_indices() {
        let kind = is_jieba_han_block_char(ch);
        match cur_kind {
            None => {
                cur_start = byte_idx;
                cur_kind = Some(kind);
            }
            Some(prev_kind) if prev_kind != kind => {
                blocks.push((prev_kind, cur_start..byte_idx));
                cur_start = byte_idx;
                cur_kind = Some(kind);
            }
            Some(_) => {}
        }
    }

    if let Some(kind) = cur_kind
        && cur_start < text.len()
    {
        blocks.push((kind, cur_start..text.len()));
    }

    blocks
}

fn iter_non_block_tokens_including_ws(sub: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let bytes = sub.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
            out.push(i..(i + 2));
            i += 2;
            continue;
        }
        let Some(ch) = sub[i..].chars().next() else {
            break;
        };
        let end = i + ch.len_utf8();
        out.push(i..end);
        i = end;
    }
    out
}

fn merge_single_ascii_alnum_runs(blk: &str, ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    let mut eng_buf: Option<Range<usize>> = None;

    for r in ranges {
        let piece = &blk[r.clone()];
        if is_single_ascii_alnum(piece) {
            match eng_buf {
                Some(ref mut buf) => buf.end = r.end,
                None => eng_buf = Some(r),
            }
        } else {
            if let Some(buf) = eng_buf.take() {
                merged.push(buf);
            }
            merged.push(r);
        }
    }
    if let Some(buf) = eng_buf {
        merged.push(buf);
    }

    merged
}

// ---------------------------------------------------------------------------
// `ChineseJiebaSegmenter`
// ---------------------------------------------------------------------------

/// Thread-safe `Jieba` non-statistical DAG dynamic-programming and single-trie `BiMM` segmenter.
#[derive(Debug, Clone)]
pub struct ChineseJiebaSegmenter {
    lexicon: Arc<ChineseLexicon>,
    key_snapshot: Option<Arc<BTreeMap<String, u64>>>,
    mode: ChineseSegmentMode,
    bimm_tie_break: BiMmTieBreak,
    external_resources: bool,
    limits: SegmenterLimits,
}

impl ChineseJiebaSegmenter {
    /// Creates a [`ChineseJiebaSegmenter`] in [`ChineseSegmentMode::DagDp`] mode backed by the
    /// bundled `MIT` `extra_dict/dict.txt.small` dictionary.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when the `bundled-dicts` Cargo feature is disabled, or
    /// propagates decompression / validation errors.
    pub fn new() -> Result<Self> {
        Self::with_options(ChineseJiebaOptions::default())
    }

    /// Creates a [`ChineseJiebaSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// - Returns [`SpacyError::Config`] if `bundled-dicts` is disabled and neither
    ///   `dict_path` nor `replace_entries` is supplied.
    /// - Returns [`SpacyError::Io`] or [`SpacyError::InvalidInput`] if any external dictionary
    ///   file fails UTF-8 decoding, syntax parsing, or [`SegmenterLimits`] checks.
    pub fn with_options(options: ChineseJiebaOptions) -> Result<Self> {
        let external = options.uses_external_resources();

        // Zero-copy shared OnceLock fast path when using the untouched bundled dictionary.
        #[cfg(feature = "bundled-dicts")]
        if options.dict_path.is_none()
            && options.replace_entries.is_none()
            && options.user_dict_paths.is_empty()
            && options.edits.is_empty()
        {
            let lexicon = bundled_chinese_lexicon()?;
            return Ok(Self {
                lexicon,
                key_snapshot: None,
                mode: options.mode,
                bimm_tie_break: options.bimm_tie_break,
                external_resources: false,
                limits: options.limits,
            });
        }

        let loader = BoundedResourceLoader::new(options.limits);
        let mut dict: MutableChineseDict = if let Some(ref primary_path) = options.dict_path {
            load_external_primary_dict(primary_path, &loader)?
        } else if let Some(ref rep_entries) = options.replace_entries {
            MutableChineseDict::from_primary_entries(rep_entries.iter().cloned(), &options.limits)?
        } else {
            #[cfg(feature = "bundled-dicts")]
            {
                bundled_mutable_chinese_dict()?
            }
            #[cfg(not(feature = "bundled-dicts"))]
            {
                return Err(SpacyError::Config(String::from(
                    "Chinese segmenter requires an external or in-memory primary dictionary (ChineseJiebaOptions) when Cargo feature 'bundled-dicts' is disabled",
                )));
            }
        };

        for user_path in &options.user_dict_paths {
            apply_external_user_dict(&mut dict, user_path, &loader)?;
        }

        for edit in &options.edits {
            match edit {
                ChineseLexiconEdit::AddWord { word, freq } => {
                    dict.apply_add_word(word, *freq, &options.limits)?;
                }
                ChineseLexiconEdit::DelWord { word } => {
                    dict.apply_del_word(word, &options.limits)?;
                }
                ChineseLexiconEdit::TuneJoin { word } => {
                    let suggested = dict.suggest_join_freq(word, &options.limits)?;
                    dict.apply_add_word(word, Some(suggested), &options.limits)?;
                }
                ChineseLexiconEdit::TuneSplit { segments } => {
                    let suggested = dict.suggest_split_freq(segments)?;
                    let joined: String = segments.iter().map(String::as_str).collect();
                    dict.apply_add_word(&joined, Some(suggested), &options.limits)?;
                }
            }
        }

        let lexicon = Arc::new(ChineseLexicon::from_mutable_dict(&dict)?);
        Ok(Self {
            lexicon,
            key_snapshot: Some(Arc::new(dict.entries)),
            mode: options.mode,
            bimm_tie_break: options.bimm_tie_break,
            external_resources: external,
            limits: options.limits,
        })
    }

    /// Returns the active [`ChineseSegmentMode`].
    #[must_use]
    pub const fn mode(&self) -> ChineseSegmentMode {
        self.mode
    }

    /// Returns `true` if external filesystem dictionary files were used to build this segmenter.
    #[must_use]
    pub const fn uses_external_resources(&self) -> bool {
        self.external_resources
    }

    /// Returns the active cumulative word-frequency sum (`total`).
    #[must_use]
    pub fn total_freq(&self) -> u64 {
        self.lexicon.total_freq
    }

    /// Looks up the active frequency of `word` (`Some(0)` if deleted via `del_word`).
    #[must_use]
    pub fn word_freq(&self, word: &str) -> Option<u64> {
        self.lexicon.lookup_freq(word)
    }

    /// Computes the `Jieba` `suggest_freq(word, tune=False)` frequency required to join `word`
    /// under `DagDp` without mutating this segmenter.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `word` is empty or exceeds lattice edge limits.
    pub fn suggest_freq(&self, word: &str) -> Result<u64> {
        if word.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "Chinese suggest_freq word must not be empty",
            )));
        }
        let ranges = self.segment_non_whitespace_ranges(word, &self.limits)?;
        let mut freqs = Vec::with_capacity(ranges.len());
        for r in ranges {
            let seg = &word[r];
            freqs.push(self.lexicon.lookup_freq(seg).unwrap_or(1));
        }
        let scaled = product_times_total_pure_int(&freqs, self.lexicon.total_freq);
        let existing_or_1 = self.lexicon.lookup_freq(word).unwrap_or(1);
        Ok(scaled.saturating_add(1).max(existing_or_1))
    }

    /// Computes the `Jieba` `suggest_freq((s1, s2, ...), tune=False)` frequency ceiling required
    /// to split the concatenated segments under `DagDp` without mutating this segmenter.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `segments` is empty or contains an empty slice.
    pub fn suggest_split_freq<S: AsRef<str>>(&self, segments: &[S]) -> Result<u64> {
        if segments.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "Chinese suggest_split_freq requires at least one segment",
            )));
        }
        let mut joined = String::new();
        let mut freqs = Vec::with_capacity(segments.len());
        for seg_ref in segments {
            let seg = seg_ref.as_ref();
            if seg.is_empty() {
                return Err(SpacyError::InvalidInput(String::from(
                    "Chinese suggest_split_freq segment must not be empty",
                )));
            }
            joined.push_str(seg);
            freqs.push(self.lexicon.lookup_freq(seg).unwrap_or(1));
        }
        let scaled = product_times_total_pure_int(&freqs, self.lexicon.total_freq);
        let existing_or_0 = self.lexicon.lookup_freq(&joined).unwrap_or(0);
        Ok(scaled.min(existing_or_0))
    }

    fn clone_mutable_dict(&self) -> Result<MutableChineseDict> {
        if let Some(ref snap) = self.key_snapshot {
            return self.lexicon.export_mutable(Some(snap.as_ref()));
        }
        #[cfg(feature = "bundled-dicts")]
        {
            bundled_mutable_chinese_dict()
        }
        #[cfg(not(feature = "bundled-dicts"))]
        {
            Err(SpacyError::Internal(String::from(
                "missing dictionary snapshot in non-bundled ChineseJiebaSegmenter",
            )))
        }
    }

    /// Returns a new immutable [`ChineseJiebaSegmenter`] with `add_word(word, freq)` applied.
    ///
    /// # Errors
    ///
    /// Propagates validation or entry-limit errors.
    pub fn with_added_word(&self, word: &str, freq: Option<u64>) -> Result<Self> {
        let mut dict = self.clone_mutable_dict()?;
        dict.apply_add_word(word, freq, &self.limits)?;
        let lexicon = Arc::new(ChineseLexicon::from_mutable_dict(&dict)?);
        Ok(Self {
            lexicon,
            key_snapshot: Some(Arc::new(dict.entries)),
            mode: self.mode,
            bimm_tie_break: self.bimm_tie_break,
            external_resources: self.external_resources,
            limits: self.limits,
        })
    }

    /// Returns a new immutable [`ChineseJiebaSegmenter`] with `del_word(word)` applied.
    ///
    /// # Errors
    ///
    /// Propagates validation errors if `word` is empty.
    pub fn with_deleted_word(&self, word: &str) -> Result<Self> {
        self.with_added_word(word, Some(0))
    }

    /// Returns a new immutable [`ChineseJiebaSegmenter`] with `suggest_freq(word, tune=True)` applied.
    ///
    /// # Errors
    ///
    /// Propagates validation or lattice errors.
    pub fn with_tuned_word(&self, word: &str) -> Result<Self> {
        let freq = self.suggest_freq(word)?;
        self.with_added_word(word, Some(freq))
    }

    /// Returns a new immutable [`ChineseJiebaSegmenter`] with `suggest_freq(segments, tune=True)` applied.
    ///
    /// # Errors
    ///
    /// Propagates validation errors.
    pub fn with_tuned_split<S: AsRef<str>>(&self, segments: &[S]) -> Result<Self> {
        let freq = self.suggest_split_freq(segments)?;
        let joined: String = segments.iter().map(AsRef::as_ref).collect();
        self.with_added_word(&joined, Some(freq))
    }

    fn segment_non_whitespace_ranges(
        &self,
        text: &str,
        limits: &SegmenterLimits,
    ) -> Result<Vec<Range<usize>>> {
        let mut out = Vec::new();
        for (is_han_blk, blk_range) in iter_jieba_outer_blocks(text) {
            let sub = &text[blk_range.clone()];
            if is_han_blk {
                let rel_ranges = match self.mode {
                    ChineseSegmentMode::DagDp => self.cut_han_block_dag_dp(sub, limits)?,
                    ChineseSegmentMode::BiMm => self.cut_han_block_bimm(sub, limits)?,
                };
                for r in rel_ranges {
                    out.push((blk_range.start + r.start)..(blk_range.start + r.end));
                }
            } else {
                for (rel_byte, ch) in sub.char_indices() {
                    if ch.is_whitespace() {
                        continue;
                    }
                    let start = blk_range.start + rel_byte;
                    out.push(start..(start + ch.len_utf8()));
                }
            }
        }
        Ok(out)
    }

    fn cut_han_block_dag_dp(
        &self,
        blk: &str,
        limits: &SegmenterLimits,
    ) -> Result<Vec<Range<usize>>> {
        let char_starts: Vec<usize> = blk.char_indices().map(|(i, _)| i).collect();
        let n = char_starts.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let char_end = |idx: usize| -> usize {
            if idx + 1 < n {
                char_starts[idx + 1]
            } else {
                blk.len()
            }
        };

        let mut edges_by_start: Vec<Vec<WeightedDagEdge>> = Vec::with_capacity(n);
        let mut total_edges = 0usize;

        for (start_idx, &start_byte) in char_starts.iter().enumerate() {
            let mut edges = Vec::new();
            let mut scan_idx = start_idx;

            for hit in self.lexicon.trie.prefix_matches_at(blk, start_byte) {
                if self.lexicon.freq_of_id(hit.value) == 0 {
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
                        self.lexicon.weight_of_id(hit.value),
                    ));
                }
            }

            if edges.is_empty() {
                total_edges = total_edges.saturating_add(1);
                limits.validate_lattice_edges(total_edges)?;
                edges.push(WeightedDagEdge::new(
                    start_idx + 1,
                    self.lexicon.fallback_weight_q40,
                ));
            }
            edges_by_start.push(edges);
        }

        let unit_ranges = DagWeightedDpSolver::solve_edges(n, &edges_by_start, limits)?;
        let byte_ranges: Vec<Range<usize>> = unit_ranges
            .into_iter()
            .map(|r| char_starts[r.start]..char_end(r.end - 1))
            .collect();
        Ok(merge_single_ascii_alnum_runs(blk, byte_ranges))
    }

    fn cut_han_block_bimm(&self, blk: &str, limits: &SegmenterLimits) -> Result<Vec<Range<usize>>> {
        let units: Vec<Range<usize>> = blk
            .char_indices()
            .map(|(i, ch)| i..(i + ch.len_utf8()))
            .collect();
        let solver = BiMmSolver::with_tie_break(self.bimm_tie_break);
        let byte_ranges =
            solver.solve_units_filtered(&self.lexicon.trie, blk, &units, limits, |id| {
                self.lexicon.freq_of_id(id) > 0
            })?;
        Ok(merge_single_ascii_alnum_runs(blk, byte_ranges))
    }
}

impl RawSegmenter for ChineseJiebaSegmenter {
    fn lang_code(&self) -> &str {
        "zh"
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
        let tag = match self.mode {
            ChineseSegmentMode::DagDp => "ZH_JIEBA_DP",
            ChineseSegmentMode::BiMm => "ZH_BIMM",
        };
        let ranges = self.segment_non_whitespace_ranges(text, limits)?;
        let mut spans = Vec::with_capacity(ranges.len());
        for range in ranges {
            spans.push(RawMorphemeSpan::new(view.project_to_original(range)?, tag));
        }
        Ok(spans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg_tokens<'a>(seg: &ChineseJiebaSegmenter, text: &'a str) -> Vec<&'a str> {
        let view = NormalizedView::identity(text);
        let spans = seg
            .segment_normalized(
                &view,
                SegmentationGranularity::WordWithMorph,
                &SegmenterLimits::default(),
            )
            .unwrap();
        spans.into_iter().map(|s| &text[s.orig_span]).collect()
    }

    #[test]
    fn custom_chinese_dag_dp_bimm_re_eng_and_suggest_freq_work_deterministically() {
        let base_entries = [
            ("的", 50_000),
            ("B超", 300),
            ("检查", 1200),
            ("今天", 2000),
            ("天气", 1800),
            ("台中", 5),
            ("中", 1500),
            ("将", 1400),
            ("中将", 900),
            ("研究", 1500),
            ("研究生", 1000),
            ("生命", 1600),
        ];

        let seg = ChineseJiebaSegmenter::with_options(
            ChineseJiebaOptions::new().with_replace_entries(base_entries),
        )
        .unwrap();

        // Mixed Han-ASCII compound ("B超"), node.js, 100%, post, and Chinese punctuation:
        assert_eq!(
            seg_tokens(&seg, "B超检查node.js 100%完成，post！"),
            vec![
                "B超", "检查", "node", ".", "js", "100", "%", "完", "成", "，", "post", "！"
            ]
        );

        // `with_tuned_split(&["中", "将"])` forces "中将" to split into ["中", "将"]:
        assert_eq!(seg_tokens(&seg, "今天中将"), vec!["今天", "中将"]);
        let split_tuned = seg.with_tuned_split(&["中", "将"]).unwrap();
        assert_eq!(
            seg_tokens(&split_tuned, "今天中将"),
            vec!["今天", "中", "将"]
        );

        // `with_tuned_word("天气好")` forces unknown compound "天气好" to join:
        assert_eq!(seg_tokens(&seg, "今天天气好"), vec!["今天", "天气", "好"]);
        let join_tuned = seg.with_tuned_word("天气好").unwrap();
        assert_eq!(
            seg_tokens(&join_tuned, "今天天气好"),
            vec!["今天", "天气好"]
        );

        // `BiMm` mode resolves "研究生命" -> ["研究", "生命"] (0 singles vs FMM's 1 single):
        let bimm_seg = ChineseJiebaSegmenter::with_options(
            ChineseJiebaOptions::new()
                .with_replace_entries(base_entries)
                .with_mode(ChineseSegmentMode::BiMm),
        )
        .unwrap();
        assert_eq!(seg_tokens(&bimm_seg, "研究生命"), vec!["研究", "生命"]);
    }

    #[test]
    fn chinese_lexical_attributes_match_spacy_stop_words_and_like_num() {
        assert_eq!(ZH_STOP_WORDS.len(), 1892);
        assert!(zh_like_num("1,234.56"));
        assert!(zh_like_num("１，２３４。５６"));
        assert!(zh_like_num("+3/4"));
        assert!(zh_like_num("拾玖"));
        assert!(zh_like_num("三百五十一"));
        assert!(!zh_like_num("两亿")); // '两' is not in spacy/lang/zh/lex_attrs.py _count_num_words.
        assert!(!zh_like_num("二亿三千万")); // Consecutive base chars ('千万') do not match spacy's (count+base)+ pattern.
        assert!(zh_like_num("二亿三千"));
        assert!(!zh_like_num("清华大学"));
    }
}
