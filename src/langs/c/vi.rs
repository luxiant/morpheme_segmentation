//! Vietnamese (`vi`) backtracking-free syllable preprocessor and non-destructive two-mode
//! (`BiMM` and `SCRDR`) compound word segmenter.
//!
//! Implements clean-room URL, email, date, time, numeric, currency, abbreviation, unit, and
//! Unicode punctuation tokenization alongside single-trie [`BiMmSolver`] compound joining and
//! optional [`ScrdrTree`] context-rule refinement while preserving verbatim original spaces inside
//! [`RawMorphemeSpan::orig_span`], recording underscore-joined forms on `norm_form`, and
//! populating constituent syllables on [`RawMorphemeSpan::sub_morphemes`].

use std::collections::BTreeSet;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "bundled-dicts")]
use std::sync::OnceLock;

use spacy_infra::error::{Result, SpacyError};

use crate::engines::trie_dag::{
    BiMmSolver, BiMmTieBreak, ScrdrAction, ScrdrTree, line_chunk_ranges,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::c::vi_lex;
use crate::lexicon::{BoundedResourceLoader, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::{RawMorphemeSpan, RawSubMorpheme};

// DD:F-3 — Preserve original single ASCII spaces inside multi-syllable Vietnamese spans so Doc::text() == input.
// DD:F-4 — Share immutable Vietnamese Double-Array Trie and ScrdrTree buffers via Arc under #![deny(unsafe_code)].
// DD:DQ-5 — Load Wiktionary CC BY-SA 4.0 Vietnamese compound lexicon (<= 2 MiB uncompressed) from zlib bytes.
// DD:DQ-33 — Override Stage 0 chunk_ranges with line_chunk_ranges and suppress pure-whitespace span emission.
// DD:DQ-37 — Bundle only attributed CC BY-SA 4.0 Wiktionary headwords while keeping VLSP/GPL assets external.
// DD:DQ-38 — Reject empty fallback when bundled-dicts is disabled and no custom Vietnamese lexicon is supplied.
// DD:DQ-40 — Complete Vietnamese (vi) segmentation to activate all 3 Archetype C languages and close O-2.
// DD:DQ-41 — Drive non-in-place ScrdrTree::evaluate_sequence over 5-syllable windows in Rdr mode.
// DD:DQ-42 — Canonicalize 16-pair Vietnamese tone placement non-destructively on dictionary and lookup keys.
// DD:DQ-43 — Implement pure-Rust syllable scanner, single-space join guard, BiMm/Rdr modes, norm_form, and sub_morphemes.
// DD:DQ-44 — Expose spaCy v3.8.21 Vietnamese STOP_WORDS (with space variants) and LIKE_NUM predicate.

pub use vi_lex::{VI_STOP_WORDS, vi_like_num};

#[cfg(feature = "bundled-dicts")]
static BUNDLED_VI_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/vi_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_VI_TRIE: OnceLock<Arc<SafeDoubleArrayTrie>> = OnceLock::new();

#[cfg(feature = "bundled-dicts")]
fn bundled_vietnamese_trie() -> Result<Arc<SafeDoubleArrayTrie>> {
    if let Some(existing) = BUNDLED_VI_TRIE.get() {
        return Ok(Arc::clone(existing));
    }

    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_VI_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;

    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Vietnamese dictionary is not valid UTF-8: {e}"),
    })?;

    let mut entries: Vec<(&str, u32)> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            entries.push((trimmed, 1));
        }
    }

    let trie = Arc::new(SafeDoubleArrayTrie::from_sorted_entries(&entries)?);
    if BUNDLED_VI_TRIE.set(Arc::clone(&trie)).is_err()
        && let Some(raced) = BUNDLED_VI_TRIE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(trie)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_vietnamese_word_set() -> Result<BTreeSet<String>> {
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_VI_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Vietnamese dictionary is not valid UTF-8: {e}"),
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

/// Sixteen Vietnamese tone-placement pairs (`Utils.NORMALIZER`) mapping old-style (`òa`, `óa`,
/// `ủy`) vowel clusters to canonical new-style (`oà`, `oá`, `uỷ`) keys for non-destructive lookup.
const VI_TONE_NORMALIZER_PAIRS: &[(&str, &str)] = &[
    ("òa", "oà"),
    ("óa", "oá"),
    ("ỏa", "oả"),
    ("õa", "oã"),
    ("ọa", "oạ"),
    ("òe", "oè"),
    ("óe", "oé"),
    ("ỏe", "oẻ"),
    ("õe", "oẽ"),
    ("ọe", "oẹ"),
    ("ùy", "uỳ"),
    ("úy", "uý"),
    ("ủy", "uỷ"),
    ("ũy", "uỹ"),
    ("ụy", "uỵ"),
];

/// Converts `text` to lowercase and applies the 16-pair Vietnamese `oa`/`oe`/`uy` tone-placement
/// canonicalization (`òa` -> `oà`, `óa` -> `oá`, `ủy` -> `uỷ`, etc.) on a temporary key string
/// without mutating original document bytes.
#[must_use]
pub fn canonicalize_vi_tone_lower(text: &str) -> String {
    let mut out = if text.contains("Ủy") {
        text.replace("Ủy", "Uỷ").to_lowercase()
    } else {
        text.to_lowercase()
    };
    for &(src, dst) in VI_TONE_NORMALIZER_PAIRS {
        if out.contains(src) {
            out = out.replace(src, dst);
        }
    }
    out
}

/// Normalizes a user or external Vietnamese dictionary entry (`"Đại_học"` or `"Đại  học"`) into a
/// single-space-separated, tone-canonicalized lowercase lookup key (`"đại học"`).
#[must_use]
pub fn normalize_vi_compound_key(raw: &str) -> String {
    let mut joined = String::new();
    for piece in raw.split(|ch: char| ch.is_whitespace() || ch == '_') {
        if piece.is_empty() {
            continue;
        }
        if !joined.is_empty() {
            joined.push(' ');
        }
        joined.push_str(piece);
    }
    canonicalize_vi_tone_lower(&joined)
}

/// Compound segmentation algorithm selected for [`VietnameseSegmenter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VietnameseSegmentMode {
    /// Single-trie Bidirectional Maximum Matching (`BiMM`) over single-space-adjacent syllables (default).
    #[default]
    BiMm,
    /// `RDRsegmenter`-compatible 4-syllable `FMM` + proper-noun initialization refined by an
    /// injected [`ScrdrTree`].
    Rdr,
}

/// Configuration options for [`VietnameseSegmenter`].
#[derive(Debug, Clone, Default)]
pub struct VietnameseOptions {
    /// Active compound segmentation mode (`BiMm` by default).
    pub mode: VietnameseSegmentMode,
    /// Residual tie-break preference used when `mode` is [`VietnameseSegmentMode::BiMm`].
    pub bimm_tie_break: BiMmTieBreak,
    /// Additional in-memory words (space- or underscore-separated) merged onto the base dictionary
    /// (`serializable = true`).
    pub extra_words: Vec<String>,
    /// Complete in-memory replacement dictionary (`serializable = true`).
    pub replace_words: Option<Vec<String>>,
    /// External UTF-8 dictionary files merged onto the base dictionary via [`BoundedResourceLoader`]
    /// (`serializable = false`).
    pub extra_dict_paths: Vec<PathBuf>,
    /// External UTF-8 dictionary file replacing the base dictionary via [`BoundedResourceLoader`]
    /// (`serializable = false`).
    pub replace_dict_path: Option<PathBuf>,
    /// Pre-parsed in-memory [`ScrdrTree`] used in [`VietnameseSegmentMode::Rdr`] (`serializable = true`).
    pub rdr_tree: Option<ScrdrTree>,
    /// In-memory `.RDR` rule text parsed via [`ScrdrTree::parse_rdr_str`] (`serializable = true`).
    pub rdr_rules_str: Option<String>,
    /// External `.RDR` rule file loaded via [`ScrdrTree::from_rdr_file`] (`serializable = false`).
    pub rdr_rules_path: Option<PathBuf>,
    /// Defensive bounds enforced when loading external dictionary and `.RDR` files.
    pub limits: SegmenterLimits,
}

impl VietnameseOptions {
    /// Creates default [`VietnameseOptions`] ([`VietnameseSegmentMode::BiMm`], bundled dictionary).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Selects [`VietnameseSegmentMode::BiMm`] or [`VietnameseSegmentMode::Rdr`].
    #[must_use]
    pub const fn with_mode(mut self, mode: VietnameseSegmentMode) -> Self {
        self.mode = mode;
        self
    }

    /// Overrides the residual [`BiMmTieBreak`] preference used in [`VietnameseSegmentMode::BiMm`].
    #[must_use]
    pub const fn with_bimm_tie_break(mut self, tie_break: BiMmTieBreak) -> Self {
        self.bimm_tie_break = tie_break;
        self
    }

    /// Appends additional in-memory compound entries (accepting both `"đại_học"` and `"đại học"`).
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

    /// Supplies a pre-parsed in-memory [`ScrdrTree`] (`serializable = true`).
    #[must_use]
    pub fn with_rdr_tree(mut self, tree: ScrdrTree) -> Self {
        self.rdr_tree = Some(tree);
        self
    }

    /// Supplies in-memory `.RDR` rule text parsed during construction (`serializable = true`).
    #[must_use]
    pub fn with_rdr_rules_str(mut self, rdr_content: impl Into<String>) -> Self {
        self.rdr_rules_str = Some(rdr_content.into());
        self
    }

    /// Supplies an external `.RDR` rule file path loaded via [`BoundedResourceLoader`]
    /// (`serializable = false`).
    #[must_use]
    pub fn with_rdr_rules_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.rdr_rules_path = Some(path.into());
        self
    }

    /// Overrides [`SegmenterLimits`] applied during external dictionary and `.RDR` loading.
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns `true` when external filesystem dictionary or `.RDR` paths are configured, making
    /// any wrapping [`SegmenterDocTokenizer`](crate::bridge::SegmenterDocTokenizer) non-serializable.
    #[must_use]
    pub fn uses_external_resources(&self) -> bool {
        self.replace_dict_path.is_some()
            || !self.extra_dict_paths.is_empty()
            || self.rdr_rules_path.is_some()
    }
}

fn load_external_vi_word_file(path: &Path, loader: &BoundedResourceLoader) -> Result<Vec<String>> {
    let raw = loader.read_file_bytes(path)?;
    let text = std::str::from_utf8(&raw).map_err(|e| {
        SpacyError::InvalidInput(format!(
            "Vietnamese dictionary file '{}' is not valid UTF-8: {e}",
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
        // Preserve entries starting with '#' rather than stripping comment prefixes.
        let key = normalize_vi_compound_key(trimmed);
        if key.is_empty() {
            continue;
        }
        let next_count = words.len() + 1;
        loader.limits().validate_entry_count(next_count)?;
        words.push(key);
    }
    Ok(words)
}

// ---------------------------------------------------------------------------
// Backtracking-free pure-Rust Vietnamese atomic token preprocessor
// ---------------------------------------------------------------------------

/// Eighty Vietnamese abbreviations from `Tokenizer.java` (with the upstream `"\u{FEFF}BT."`
/// BOM typo corrected to `"BT."`), sorted by descending byte length then ascending UTF-8 order
/// for deterministic longest-first matching.
const VN_ABBREVIATIONS: &[&str] = &[
    "Man.United",
    "Gs.TSKH",
    "GS.TSKH",
    "Gs.Tskh",
    "Man.City",
    "R.Madrid",
    "ĐH.QGHN",
    "Man.Utd",
    "N.O.V.A",
    "PGS.KTS",
    "PGs.Kts",
    "TMN.CSG",
    "GS.KTS",
    "Gs.Kts",
    "HN.ACB",
    "HN.T&T",
    "KTS.TS",
    "Kts.Ts",
    "M.City",
    "PGS-TS",
    "PGS.BS",
    "PGS.TS",
    "PGS.Ts",
    "PGs.Bs",
    "PGs.Ts",
    "SHB.ĐN",
    "T&T.HN",
    "ThS.BS",
    "Ths.Bs",
    "Yahoo!",
    "Corp.",
    "GD-ĐT",
    "GD.ĐT",
    "GS.BS",
    "GS.TS",
    "GS.Ts",
    "GS.VS",
    "Gs.Bs",
    "Gs.Ts",
    "Gs.Vs",
    "HA.GL",
    "MISS.",
    "Miss.",
    "O.T.C",
    "Prof.",
    "S.H.E",
    "SG.XT",
    "SL.NA",
    "T.O.P",
    "T.T.P",
    "TS.BS",
    "Ts.Bs",
    "U.S.A",
    "V.I.P",
    "ĐT.LA",
    "Inc.",
    "Ltd.",
    "MRS.",
    "Mrs.",
    "TBT.",
    "Th.S",
    "BT.",
    "Co.",
    "D.C",
    "Dr.",
    "M.U",
    "MR.",
    "MS.",
    "Mr.",
    "Ms.",
    "Ng.",
    "St.",
    "T&T",
    "T.W",
    "T.Ư",
    "TP.",
    "TT.",
    "Th.",
    "Tp.",
    "U.S",
];

/// Forty-eight special tokens / units from `Tokenizer.java`, sorted by descending byte length
/// then ascending UTF-8 order.
const VN_EXCEPTIONS: &[&str] = &[
    "Geun-hye", "V-League", "Jong-un", "WI-FI", "Wi-Fi", "Wi-fi", "km/h", "km/s", "wi-fi", "16+",
    "17+", "18+", "21+", "U19", "U21", "U23", "Z3+", "km2", "km3", "m/s", "u19", "u21", "u23",
    "3G", "3g", "4G", "4K", "4g", "4s", "5G", "5g", "5s", "6+", "6s", "8K", "E9", "G3", "G4", "M7",
    "M8", "M9", "Z1", "Z2", "Z3", "Z4", "Z5", "m2", "m3",
];

#[derive(Debug, Clone, PartialEq, Eq)]
struct ViAtom {
    orig_range: Range<usize>,
    is_letter_word: bool,
    starts_lowercase: bool,
    starts_uppercase: bool,
    is_all_uppercase: bool,
    is_punct_like: bool,
    rule_tag: &'static str,
}

impl ViAtom {
    fn from_slice(line: &str, range: Range<usize>, rule_tag: &'static str) -> Self {
        let s = &line[range.clone()];
        let mut chars = s.chars();
        let first = chars.next();
        let starts_lowercase = first.is_some_and(char::is_lowercase);
        let starts_uppercase = first.is_some_and(char::is_uppercase);

        let mut all_letters = first.is_some();
        let mut all_upper = first.is_some();
        let mut any_alnum = false;
        for ch in s.chars() {
            if ch.is_alphanumeric() {
                any_alnum = true;
            }
            if !ch.is_alphabetic() {
                all_letters = false;
                all_upper = false;
            } else if !ch.is_uppercase() {
                all_upper = false;
            }
        }

        Self {
            orig_range: range,
            is_letter_word: all_letters,
            starts_lowercase,
            starts_uppercase,
            is_all_uppercase: all_letters && all_upper,
            is_punct_like: !any_alnum,
            rule_tag,
        }
    }
}

#[derive(Debug, Clone)]
struct StackItem {
    range: Range<usize>,
    finalized: Option<&'static str>,
}

fn scan_vietnamese_line_atoms(line: &str) -> Vec<ViAtom> {
    let mut atoms = Vec::new();
    let mut ws_start: Option<usize> = None;

    for (idx, ch) in line.char_indices() {
        if ch.is_whitespace() {
            if let Some(st) = ws_start.take() {
                tokenize_whitespace_free_chunk(line, st..idx, &mut atoms);
            }
        } else if ws_start.is_none() {
            ws_start = Some(idx);
        }
    }
    if let Some(st) = ws_start {
        tokenize_whitespace_free_chunk(line, st..line.len(), &mut atoms);
    }

    atoms
}

fn tokenize_whitespace_free_chunk(line: &str, chunk_range: Range<usize>, out: &mut Vec<ViAtom>) {
    let mut stack: Vec<StackItem> = vec![StackItem {
        range: chunk_range,
        finalized: None,
    }];

    while let Some(item) = stack.pop() {
        if item.range.start >= item.range.end {
            continue;
        }
        if let Some(tag) = item.finalized {
            out.push(ViAtom::from_slice(line, item.range, tag));
            continue;
        }

        let s = &line[item.range.clone()];
        let char_count = s.chars().count();
        if char_count == 1 {
            let tag = if s.chars().all(char::is_alphanumeric) {
                "VI_ATOM"
            } else {
                "VI_PUNCT"
            };
            out.push(ViAtom::from_slice(line, item.range, tag));
            continue;
        }

        if s.chars().all(char::is_alphanumeric) {
            out.push(ViAtom::from_slice(line, item.range, "VI_ATOM"));
            continue;
        }

        // Trailing comma stripped iteratively before further analysis.
        if s.ends_with(',') {
            let split_pos = item.range.end - 1;
            stack.push(StackItem {
                range: split_pos..item.range.end,
                finalized: Some("VI_PUNCT"),
            });
            if item.range.start < split_pos {
                stack.push(StackItem {
                    range: item.range.start..split_pos,
                    finalized: None,
                });
            }
            continue;
        }

        if VN_ABBREVIATIONS.contains(&s) {
            out.push(ViAtom::from_slice(line, item.range, "VI_ABBR"));
            continue;
        }

        // Preserve full-token email or URL before stripping trailing period or inner abbreviations.
        if match_email_at(s, 0) == Some(s.len()) {
            out.push(ViAtom::from_slice(line, item.range, "VI_EMAIL"));
            continue;
        }
        if match_url_at(s, 0, s) == Some(s.len()) {
            out.push(ViAtom::from_slice(line, item.range, "VI_URL"));
            continue;
        }

        // Trailing period after an alphabetic scalar: keep 2-char uppercase initials ("A.") and
        // tokens containing a SHORT_NAME ("U.S."), otherwise split the period.
        if let Some(without_dot) = s.strip_suffix('.')
            && without_dot.chars().last().is_some_and(char::is_alphabetic)
        {
            let is_two_char_upper =
                char_count == 2 && without_dot.chars().next().is_some_and(char::is_uppercase);
            if is_two_char_upper || match_short_name_at(without_dot, 0) == Some(without_dot.len()) {
                out.push(ViAtom::from_slice(line, item.range, "VI_ABBR"));
                continue;
            }
            let split_pos = item.range.end - 1;
            stack.push(StackItem {
                range: split_pos..item.range.end,
                finalized: Some("VI_PUNCT"),
            });
            if item.range.start < split_pos {
                stack.push(StackItem {
                    range: item.range.start..split_pos,
                    finalized: None,
                });
            }
            continue;
        }

        if VN_EXCEPTIONS.contains(&s) {
            out.push(ViAtom::from_slice(line, item.range, "VI_EXCEPT"));
            continue;
        }

        // Substring abbreviation / exception extraction (only when token is not a URL/email host).
        let is_url_or_email_context = find_email(s).is_some() || find_url(s).is_some();
        if !is_url_or_email_context {
            if let Some((m_range, tag)) = find_embedded_dict_token(s, VN_ABBREVIATIONS, "VI_ABBR") {
                push_split_on_stack(&mut stack, &item.range, m_range, tag);
                continue;
            }
            if let Some((m_range, tag)) = find_embedded_dict_token(s, VN_EXCEPTIONS, "VI_EXCEPT") {
                push_split_on_stack(&mut stack, &item.range, m_range, tag);
                continue;
            }
        }

        // Check full-token matches across the 15 ordered pattern classes.
        if let Some(full_tag) = match_full_special_pattern(s) {
            out.push(ViAtom::from_slice(line, item.range, full_tag));
            continue;
        }

        // Find first partial match across the ordered pattern classes and split non-recursively.
        if let Some((sub_range, sub_tag, month_keep_whole)) = find_first_special_pattern(s) {
            if month_keep_whole {
                out.push(ViAtom::from_slice(line, item.range, sub_tag));
            } else {
                push_split_on_stack(&mut stack, &item.range, sub_range, sub_tag);
            }
            continue;
        }

        out.push(ViAtom::from_slice(line, item.range, "VI_ATOM"));
    }
}

fn push_split_on_stack(
    stack: &mut Vec<StackItem>,
    parent: &Range<usize>,
    rel_match: Range<usize>,
    tag: &'static str,
) {
    let abs_start = parent.start + rel_match.start;
    let abs_end = parent.start + rel_match.end;
    if abs_end < parent.end {
        stack.push(StackItem {
            range: abs_end..parent.end,
            finalized: None,
        });
    }
    stack.push(StackItem {
        range: abs_start..abs_end,
        finalized: Some(tag),
    });
    if parent.start < abs_start {
        stack.push(StackItem {
            range: parent.start..abs_start,
            finalized: None,
        });
    }
}

fn find_embedded_dict_token(
    s: &str,
    entries: &[&str],
    tag: &'static str,
) -> Option<(Range<usize>, &'static str)> {
    for &entry in entries {
        if let Some(pos) = s.find(entry) {
            let end = pos + entry.len();
            // Do not split inside the middle of a continuous alphabetic sequence (e.g. "Th." inside a word).
            let prev_is_alpha = s[..pos].chars().last().is_some_and(char::is_alphabetic);
            let entry_starts_alpha = entry.chars().next().is_some_and(char::is_alphabetic);
            if prev_is_alpha && entry_starts_alpha {
                continue;
            }
            return Some((pos..end, tag));
        }
    }
    None
}

fn match_full_special_pattern(s: &str) -> Option<&'static str> {
    let len = s.len();
    if match_ellipsis_at(s, 0) == Some(len) {
        return Some("VI_PUNCT");
    }
    if match_email_at(s, 0) == Some(len) {
        return Some("VI_EMAIL");
    }
    if match_url_at(s, 0, s) == Some(len) {
        return Some("VI_URL");
    }
    if match_full_date_at(s, 0) == Some(len) {
        return Some("VI_DATE");
    }
    if match_month_at(s, 0) == Some(len) {
        return Some("VI_DATE");
    }
    if match_short_date_at(s, 0) == Some(len) {
        return Some("VI_DATE");
    }
    if match_time_at(s, 0) == Some(len) {
        return Some("VI_TIME");
    }
    if match_money_at(s, 0) == Some(len) {
        return Some("VI_MONEY");
    }
    if match_phone_at(s, 0) == Some(len) {
        return Some("VI_NUMBER");
    }
    if match_short_name_at(s, 0) == Some(len) {
        return Some("VI_SHORT_NAME");
    }
    if match_number_expr_at(s, 0) == Some(len) {
        return Some("VI_NUMBER");
    }
    if match_number_at(s, 0) == Some(len) {
        return Some("VI_NUMBER");
    }
    if match_punct_or_special_at(s, 0) == Some(len) {
        return Some("VI_PUNCT");
    }
    if match_allcap_dot_at(s, 0) == Some(len) {
        return Some("VI_ABBR");
    }
    None
}

fn find_first_special_pattern(s: &str) -> Option<(Range<usize>, &'static str, bool)> {
    if let Some(r) = scan_for_matcher(s, match_ellipsis_at) {
        return Some((r, "VI_PUNCT", false));
    }
    if let Some(r) = find_email(s) {
        return Some((r, "VI_EMAIL", false));
    }
    if let Some(r) = find_url(s) {
        return Some((r, "VI_URL", false));
    }
    if let Some(r) = scan_for_matcher(s, match_full_date_at) {
        return Some((r, "VI_DATE", false));
    }
    if let Some(r) = scan_for_matcher(s, match_month_at) {
        let has_preceding_letter = s[..r.start].chars().any(char::is_alphabetic);
        return Some((r, "VI_DATE", !has_preceding_letter));
    }
    if let Some(r) = scan_for_matcher(s, match_short_date_at) {
        return Some((r, "VI_DATE", false));
    }
    if let Some(r) = scan_for_matcher(s, match_time_at) {
        return Some((r, "VI_TIME", false));
    }
    if let Some(r) = scan_for_matcher(s, match_money_at) {
        return Some((r, "VI_MONEY", false));
    }
    if let Some(r) = scan_for_matcher(s, match_phone_at) {
        return Some((r, "VI_NUMBER", false));
    }
    if let Some(r) = find_short_name(s) {
        return Some((r, "VI_SHORT_NAME", false));
    }
    if let Some(r) = scan_for_matcher(s, match_number_expr_at) {
        return Some((r, "VI_NUMBER", false));
    }
    if let Some(r) = scan_for_matcher(s, match_number_at) {
        return Some((r, "VI_NUMBER", false));
    }
    if let Some(r) = scan_for_matcher(s, match_punct_or_special_at) {
        return Some((r, "VI_PUNCT", false));
    }
    if let Some(r) = scan_for_matcher(s, match_allcap_dot_at) {
        return Some((r, "VI_ABBR", false));
    }
    None
}

fn scan_for_matcher(s: &str, matcher: fn(&str, usize) -> Option<usize>) -> Option<Range<usize>> {
    for (idx, _) in s.char_indices() {
        if let Some(end) = matcher(s, idx)
            && end > idx
        {
            return Some(idx..end);
        }
    }
    None
}

fn find_email(s: &str) -> Option<Range<usize>> {
    scan_for_matcher(s, match_email_at)
}

fn find_url(s: &str) -> Option<Range<usize>> {
    for (idx, _) in s.char_indices() {
        if let Some(end) = match_url_at(s, idx, s)
            && end > idx
        {
            return Some(idx..end);
        }
    }
    None
}

fn find_short_name(s: &str) -> Option<Range<usize>> {
    scan_for_matcher(s, match_short_name_at)
}

fn match_ellipsis_at(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = start;
    while i < bytes.len() && bytes[i] == b'.' {
        i += 1;
    }
    if i - start >= 2 { Some(i) } else { None }
}

const fn is_email_local_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'+')
}

const fn is_email_domain_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'-'
}

fn match_email_at(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if start > 0 && is_email_local_byte(bytes[start - 1]) {
        return None;
    }
    let mut i = start;
    while i < bytes.len() && is_email_local_byte(bytes[i]) {
        i += 1;
    }
    if i == start || i >= bytes.len() || bytes[i] != b'@' {
        return None;
    }
    i += 1; // '@'
    let dom_start = i;
    let mut seg_count = 0usize;
    loop {
        let seg_s = i;
        while i < bytes.len() && is_email_domain_byte(bytes[i]) {
            i += 1;
        }
        if i == seg_s {
            return None;
        }
        seg_count += 1;
        if i < bytes.len() && bytes[i] == b'.' {
            // Only consume '.' if followed by another valid domain segment character.
            if i + 1 < bytes.len() && is_email_domain_byte(bytes[i + 1]) {
                i += 1;
                continue;
            }
        }
        break;
    }
    if i > dom_start && seg_count >= 2 {
        Some(i)
    } else {
        None
    }
}

const fn is_url_host_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'-' | b'@' | b':' | b'%' | b'.' | b'_' | b'+' | b'~' | b'#' | b'='
        )
}

const fn is_url_path_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'-' | b'@'
                | b':'
                | b'%'
                | b'_'
                | b'+'
                | b'.'
                | b'~'
                | b'#'
                | b'?'
                | b'&'
                | b'/'
                | b'='
        )
}

fn match_url_at(s: &str, start: usize, whole_token: &str) -> Option<usize> {
    // Replicate Tokenizer.java URL guard: reject tokens containing non-ASCII characters or 1-char uppercase dot segments.
    if !whole_token.is_ascii() {
        return None;
    }
    for seg in whole_token.split('.') {
        if seg.len() == 1 && seg.as_bytes()[0].is_ascii_uppercase() {
            return None;
        }
    }

    let tail = &s[start..];
    // Branch 1: explicit scheme or www. prefix (`https?://`, `ftp://`, `www.`)
    let scheme_len = if tail.starts_with("https://") {
        Some(8)
    } else if tail.starts_with("http://") {
        Some(7)
    } else if tail.starts_with("ftp://") {
        Some(6)
    } else if tail.starts_with("www.") {
        Some(4)
    } else {
        None
    };

    if let Some(p_len) = scheme_len {
        let mut end = start + p_len;
        let bytes = s.as_bytes();
        if end >= bytes.len() || matches!(bytes[end], b'/' | b'$' | b'.' | b'?' | b'#') {
            return None;
        }
        while end < bytes.len() && is_url_path_byte(bytes[end]) {
            end += 1;
        }
        // Trim trailing sentence punctuation '.', ',', ';', ':' if not part of path
        while end > start + p_len && matches!(bytes[end - 1], b'.' | b',' | b';' | b':') {
            end -= 1;
        }
        if end > start + p_len {
            return Some(end);
        }
    }

    // Branch 2: bare domain `host.tld(/path)?` where host has 2..=256 chars and tld is 2..=6 lowercase ASCII letters.
    let bytes = s.as_bytes();
    if start > 0 && is_url_host_byte(bytes[start - 1]) {
        return None;
    }
    let mut i = start;
    while i < bytes.len() && is_url_host_byte(bytes[i]) {
        i += 1;
    }
    let candidate = &s[start..i];
    let dot_pos = candidate.rfind('.')?;
    let host_part = &candidate[..dot_pos];
    let tld_part = &candidate[(dot_pos + 1)..];
    if !(2..=256).contains(&host_part.len()) || !(2..=6).contains(&tld_part.len()) {
        return None;
    }
    if !tld_part.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    while i < bytes.len() && is_url_path_byte(bytes[i]) {
        i += 1;
    }
    while i > start && matches!(bytes[i - 1], b'.' | b',') {
        i -= 1;
    }
    Some(i)
}

fn parse_day_1_31(s: &[u8]) -> Option<(usize, u8)> {
    if s.is_empty() || !s[0].is_ascii_digit() {
        return None;
    }
    if s.len() >= 2 && s[1].is_ascii_digit() {
        let val = (s[0] - b'0') * 10 + (s[1] - b'0');
        if (1..=31).contains(&val) {
            return Some((2, val));
        }
    }
    let val1 = s[0] - b'0';
    if (1..=9).contains(&val1) {
        Some((1, val1))
    } else {
        None
    }
}

fn parse_month_1_12(s: &[u8]) -> Option<(usize, u8)> {
    if s.is_empty() || !s[0].is_ascii_digit() {
        return None;
    }
    if s.len() >= 2 && s[1].is_ascii_digit() {
        let val = (s[0] - b'0') * 10 + (s[1] - b'0');
        if (1..=12).contains(&val) {
            return Some((2, val));
        }
    }
    let val1 = s[0] - b'0';
    if (1..=9).contains(&val1) {
        Some((1, val1))
    } else {
        None
    }
}

fn parse_four_digits(s: &[u8]) -> bool {
    s.len() >= 4
        && s[0..4].iter().all(u8::is_ascii_digit)
        && (s.len() == 4 || !s[4].is_ascii_digit())
}

fn match_full_date_at(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if start > 0 && bytes[start - 1].is_ascii_digit() {
        return None;
    }
    let (d_len, _) = parse_day_1_31(&bytes[start..])?;
    let sep1_idx = start + d_len;
    let sep1 = *bytes.get(sep1_idx)?;
    if !matches!(sep1, b'/' | b'-' | b'.') {
        return None;
    }
    let (m_len, _) = parse_month_1_12(&bytes[(sep1_idx + 1)..])?;
    let sep2_idx = sep1_idx + 1 + m_len;
    let sep2 = *bytes.get(sep2_idx)?;
    if !matches!(sep2, b'/' | b'-' | b'.') {
        return None;
    }
    let y_idx = sep2_idx + 1;
    if parse_four_digits(&bytes[y_idx..]) {
        Some(y_idx + 4)
    } else {
        None
    }
}

fn match_month_at(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if start > 0 && bytes[start - 1].is_ascii_digit() {
        return None;
    }
    let (m_len, _) = parse_month_1_12(&bytes[start..])?;
    let sep_idx = start + m_len;
    if bytes.get(sep_idx).copied() != Some(b'/') {
        return None;
    }
    let y_idx = sep_idx + 1;
    if parse_four_digits(&bytes[y_idx..]) {
        Some(y_idx + 4)
    } else {
        None
    }
}

fn match_short_date_at(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if start > 0 && bytes[start - 1].is_ascii_digit() {
        return None;
    }
    let (d_len, _) = parse_day_1_31(&bytes[start..])?;
    let sep_idx = start + d_len;
    if bytes.get(sep_idx).copied() != Some(b'/') {
        return None;
    }
    let (m_len, _) = parse_month_1_12(&bytes[(sep_idx + 1)..])?;
    let end = sep_idx + 1 + m_len;
    if end < bytes.len() && (bytes[end].is_ascii_digit() || bytes[end] == b'/') {
        return None;
    }
    Some(end)
}

fn match_time_at(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if start > 0 && bytes[start - 1].is_ascii_digit() {
        return None;
    }
    // Branch 1: `\d\d:\d\d:\d\d`
    if start + 8 <= bytes.len()
        && bytes[start].is_ascii_digit()
        && bytes[start + 1].is_ascii_digit()
        && bytes[start + 2] == b':'
        && bytes[start + 3].is_ascii_digit()
        && bytes[start + 4].is_ascii_digit()
        && bytes[start + 5] == b':'
        && bytes[start + 6].is_ascii_digit()
        && bytes[start + 7].is_ascii_digit()
        && (start + 8 == bytes.len() || !bytes[start + 8].is_ascii_digit())
    {
        return Some(start + 8);
    }

    // Branch 2: `(0?\d|1\d|2[0-3])(:|h)(0?\d|[1-5]\d)(’|'|p|ph)?`
    let rem = &bytes[start..];
    if rem.is_empty() || !rem[0].is_ascii_digit() {
        return None;
    }
    let h_len = if rem.len() >= 2 && rem[1].is_ascii_digit() {
        let h_val = (rem[0] - b'0') * 10 + (rem[1] - b'0');
        if h_val <= 23 { 2 } else { 1 }
    } else {
        1
    };
    let sep = *rem.get(h_len)?;
    if !matches!(sep, b':' | b'h') {
        return None;
    }
    let min_slice = &rem[(h_len + 1)..];
    if min_slice.is_empty() || !min_slice[0].is_ascii_digit() {
        return None;
    }
    let min_len = if min_slice.len() >= 2 && min_slice[1].is_ascii_digit() {
        if min_slice[0] <= b'5' {
            2
        } else {
            return None;
        }
    } else {
        1
    };
    let mut end = start + h_len + 1 + min_len;
    let suffix = &s[end..];
    if suffix.starts_with("ph") {
        end += 2;
    } else if suffix.starts_with('p') || suffix.starts_with('\'') {
        end += 1;
    } else if suffix.starts_with('’') {
        end += '’'.len_utf8();
    }
    Some(end)
}

const fn is_currency_char(ch: char) -> bool {
    matches!(
        ch,
        '$' | '¢'
            | '£'
            | '¤'
            | '¥'
            | '֏'
            | '؋'
            | '߾'
            | '߿'
            | '৲'
            | '৳'
            | '৻'
            | '૱'
            | '௹'
            | '฿'
            | '៛'
            | '₠'..='₿' | '꠸' | '﷼' | '﹩' | '＄' | '￠' | '￡' | '￥' | '￦'
    )
}

fn match_unsigned_grouped_digits_at(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = start;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == start {
        return None;
    }
    while i + 1 < bytes.len() && matches!(bytes[i], b'.' | b',') && bytes[i + 1].is_ascii_digit() {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
    }
    Some(i)
}

fn match_money_at(s: &str, start: usize) -> Option<usize> {
    let tail = &s[start..];
    let first = tail.chars().next()?;
    if is_currency_char(first) {
        let after_sym = start + first.len_utf8();
        return match_unsigned_grouped_digits_at(s, after_sym);
    }
    let after_num = match_unsigned_grouped_digits_at(s, start)?;
    let next_ch = s[after_num..].chars().next()?;
    if is_currency_char(next_ch) {
        Some(after_num + next_ch.len_utf8())
    } else {
        None
    }
}

fn match_phone_at(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if start > 0 && bytes[start - 1].is_ascii_digit() {
        return None;
    }
    let mut i = start;
    // Optional `(\+?\d{1,2}[.\-])?`
    if i < bytes.len() && bytes[i] == b'+' {
        i += 1;
        let cc_s = i;
        while i < bytes.len() && i - cc_s < 2 && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == cc_s {
            return None;
        }
        if i < bytes.len() && matches!(bytes[i], b'.' | b'-') {
            i += 1;
        }
    }
    // Require 3 digit groups (`\d{2,}[.\-]\d{3,}[.\-]\d{3,}`) with explicit separators so plain integers stay NUMBER.
    let g1 = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i - g1 < 2 || i >= bytes.len() || !matches!(bytes[i], b'.' | b'-') {
        return None;
    }
    i += 1;
    let g2 = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i - g2 < 3 || i >= bytes.len() || !matches!(bytes[i], b'.' | b'-') {
        return None;
    }
    i += 1;
    let g3 = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i - g3 < 3 {
        return None;
    }
    Some(i)
}

fn match_short_name_at(s: &str, start: usize) -> Option<usize> {
    // Branch 1: `\p{L}+([.\-]\p{L}+)+`  Branch 2: `\p{L}+-\d+`
    if start > 0 && s[..start].chars().last().is_some_and(char::is_alphabetic) {
        return None;
    }
    let mut i = start;
    while let Some(ch) = s[i..].chars().next() {
        if ch.is_alphabetic() {
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    if i == start {
        return None;
    }

    // Check `\p{L}+-\d+`
    if s[i..].starts_with('-') {
        let d_start = i + 1;
        let mut d_end = d_start;
        while d_end < s.len() && s.as_bytes()[d_end].is_ascii_digit() {
            d_end += 1;
        }
        if d_end > d_start && !s[d_end..].chars().next().is_some_and(char::is_alphabetic) {
            return Some(d_end);
        }
    }

    // Check `\p{L}+([.\-]\p{L}+)+`
    let mut end = i;
    let mut groups = 0usize;
    while end < s.len() {
        let sep = s.as_bytes()[end];
        if !matches!(sep, b'.' | b'-') {
            break;
        }
        let seg_start = end + 1;
        let mut seg_end = seg_start;
        while let Some(ch) = s[seg_end..].chars().next() {
            if ch.is_alphabetic() {
                seg_end += ch.len_utf8();
            } else {
                break;
            }
        }
        if seg_end == seg_start {
            break;
        }
        groups += 1;
        end = seg_end;
    }

    if groups >= 1 { Some(end) } else { None }
}

fn match_number_at(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = start;
    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
        // Only treat leading +/- as number sign when at start of token or after non-alphanumeric.
        if start > 0 && s[..start].chars().last().is_some_and(char::is_alphanumeric) {
            return None;
        }
        i += 1;
    } else if start > 0 && bytes[start - 1].is_ascii_digit() {
        return None;
    }

    let mut end = match_unsigned_grouped_digits_at(s, i)?;
    if end < bytes.len() && bytes[end] == b'%' {
        end += 1;
    }
    if let Some(ch) = s[end..].chars().next()
        && is_currency_char(ch)
    {
        end += ch.len_utf8();
    }
    Some(end)
}

fn match_number_expr_at(s: &str, start: usize) -> Option<usize> {
    let mut end = match_number_at(s, start)?;
    let bytes = s.as_bytes();
    let mut ops = 0usize;
    while end < bytes.len() && matches!(bytes[end], b'+' | b'-' | b'*' | b'/') {
        let next_start = end + 1;
        let Some(next_end) = match_unsigned_grouped_digits_at(s, next_start) else {
            break;
        };
        let mut adj_end = next_end;
        if adj_end < bytes.len() && bytes[adj_end] == b'%' {
            adj_end += 1;
        }
        if let Some(ch) = s[adj_end..].chars().next()
            && is_currency_char(ch)
        {
            adj_end += ch.len_utf8();
        }
        end = adj_end;
        ops += 1;
    }
    if ops >= 1 { Some(end) } else { None }
}

const fn is_vi_punct_or_special_char(ch: char) -> bool {
    ch.is_ascii_punctuation()
        || matches!(
            ch,
            '«' | '»'
                | '‘'
                | '’'
                | '‚'
                | '“'
                | '”'
                | '„'
                | '‹'
                | '›'
                | '…'
                | '–'
                | '—'
                | '―'
                | '‐'
                | '‑'
                | '·'
                | '•'
                | '⟨'
                | '⟩'
                | '「'
                | '」'
                | '『'
                | '』'
                | '【'
                | '】'
                | '《'
                | '》'
                | '〈'
                | '〉'
                | '°'
                | '±'
                | '×'
                | '÷'
        )
}

fn match_punct_or_special_at(s: &str, start: usize) -> Option<usize> {
    let ch = s[start..].chars().next()?;
    if is_vi_punct_or_special_char(ch) {
        Some(start + ch.len_utf8())
    } else {
        None
    }
}

fn match_allcap_dot_at(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if start > 0 && bytes[start - 1].is_ascii_alphabetic() {
        return None;
    }
    let mut i = start;
    while i < bytes.len() && bytes[i].is_ascii_uppercase() {
        i += 1;
    }
    if i == start || i >= bytes.len() || bytes[i] != b'.' {
        return None;
    }
    i += 1;
    let second_s = i;
    while i < bytes.len() && bytes[i].is_ascii_uppercase() {
        i += 1;
    }
    if i > second_s { Some(i) } else { None }
}

// ---------------------------------------------------------------------------
// VietnameseSegmenter (`BiMm` and `Rdr` modes)
// ---------------------------------------------------------------------------

/// Thread-safe Vietnamese (`vi`) non-destructive syllable and compound segmenter.
#[derive(Debug, Clone)]
pub struct VietnameseSegmenter {
    trie: Arc<SafeDoubleArrayTrie>,
    mode: VietnameseSegmentMode,
    bimm_tie_break: BiMmTieBreak,
    rdr_tree: Option<ScrdrTree>,
    external_resources: bool,
}

impl VietnameseSegmenter {
    /// Creates a [`VietnameseSegmenter`] in [`VietnameseSegmentMode::BiMm`] backed by the bundled
    /// `CC BY-SA 4.0` Wiktionary compound lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when the `bundled-dicts` Cargo feature is disabled, or
    /// propagates decompression / trie validation errors.
    pub fn new() -> Result<Self> {
        Self::with_options(VietnameseOptions::default())
    }

    /// Creates a [`VietnameseSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// - Returns [`SpacyError::Config`] if `bundled-dicts` is disabled without a custom or
    ///   replacement dictionary, if the resulting dictionary is empty, or if
    ///   [`VietnameseSegmentMode::Rdr`] is selected without providing an `.RDR` rule tree.
    /// - Returns [`SpacyError::Io`] or [`SpacyError::InvalidInput`] if external dictionary or
    ///   `.RDR` files fail I/O, UTF-8, or [`SegmenterLimits`] / syntax checks.
    pub fn with_options(options: VietnameseOptions) -> Result<Self> {
        let external = options.uses_external_resources();

        let resolved_rdr_tree = if let Some(ref rdr_path) = options.rdr_rules_path {
            Some(ScrdrTree::from_rdr_file(rdr_path, &options.limits)?)
        } else if let Some(ref rdr_text) = options.rdr_rules_str {
            Some(ScrdrTree::parse_rdr_str(rdr_text, &options.limits)?)
        } else {
            options.rdr_tree.clone()
        };

        if options.mode == VietnameseSegmentMode::Rdr && resolved_rdr_tree.is_none() {
            return Err(SpacyError::Config(String::from(
                "VietnameseSegmentMode::Rdr requires an .RDR rule tree via with_rdr_tree, with_rdr_rules_str, or with_rdr_rules_path",
            )));
        }

        // Fast path: pure bundled dictionary without extra or replacement words/files.
        #[cfg(feature = "bundled-dicts")]
        if options.replace_words.is_none()
            && options.replace_dict_path.is_none()
            && options.extra_words.is_empty()
            && options.extra_dict_paths.is_empty()
        {
            let trie = bundled_vietnamese_trie()?;
            return Ok(Self {
                trie,
                mode: options.mode,
                bimm_tie_break: options.bimm_tie_break,
                rdr_tree: resolved_rdr_tree,
                external_resources: external,
            });
        }

        let loader = BoundedResourceLoader::new(options.limits);
        let mut word_set: BTreeSet<String> = if let Some(ref rep_path) = options.replace_dict_path {
            load_external_vi_word_file(rep_path, &loader)?
                .into_iter()
                .collect()
        } else if let Some(ref rep_words) = options.replace_words {
            let mut set = BTreeSet::new();
            for raw in rep_words {
                let key = normalize_vi_compound_key(raw);
                if !key.is_empty() {
                    set.insert(key);
                }
            }
            set
        } else {
            #[cfg(feature = "bundled-dicts")]
            {
                bundled_vietnamese_word_set()?
            }
            #[cfg(not(feature = "bundled-dicts"))]
            {
                if options.extra_words.is_empty() && options.extra_dict_paths.is_empty() {
                    return Err(SpacyError::Config(String::from(
                        "Vietnamese segmenter requires a custom dictionary (VietnameseOptions) when Cargo feature 'bundled-dicts' is disabled",
                    )));
                }
                BTreeSet::new()
            }
        };

        for extra in &options.extra_words {
            let key = normalize_vi_compound_key(extra);
            if !key.is_empty() {
                word_set.insert(key);
            }
        }
        for extra_path in &options.extra_dict_paths {
            for w in load_external_vi_word_file(extra_path, &loader)? {
                word_set.insert(w);
            }
        }

        if word_set.is_empty() {
            return Err(SpacyError::Config(String::from(
                "Vietnamese segmenter dictionary cannot be empty",
            )));
        }
        options.limits.validate_entry_count(word_set.len())?;

        let sorted_entries: Vec<(&str, u32)> = word_set.iter().map(|w| (w.as_str(), 1)).collect();
        let trie = Arc::new(SafeDoubleArrayTrie::from_sorted_entries(&sorted_entries)?);

        Ok(Self {
            trie,
            mode: options.mode,
            bimm_tie_break: options.bimm_tie_break,
            rdr_tree: resolved_rdr_tree,
            external_resources: external,
        })
    }

    /// Returns the active [`VietnameseSegmentMode`].
    #[must_use]
    pub const fn mode(&self) -> VietnameseSegmentMode {
        self.mode
    }

    /// Returns `true` if this segmenter was constructed from external filesystem dictionary or
    /// `.RDR` rule files.
    #[must_use]
    pub const fn uses_external_resources(&self) -> bool {
        self.external_resources
    }

    fn segment_line_bimm(
        &self,
        line: &str,
        atoms: &[ViAtom],
        view: &NormalizedView<'_>,
        limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>> {
        let solver = BiMmSolver::with_tie_break(self.bimm_tie_break);
        let mut out = Vec::with_capacity(atoms.len());
        let n = atoms.len();
        let mut i = 0usize;

        while i < n {
            if !atoms[i].is_letter_word {
                let proj = view.project_to_original(atoms[i].orig_range.clone())?;
                out.push(RawMorphemeSpan::new(proj, atoms[i].rule_tag));
                i += 1;
                continue;
            }

            // Collect maximal contiguous run of pure-letter syllables separated strictly by single ASCII ' '.
            let mut run_end = i + 1;
            while run_end < n
                && atoms[run_end].is_letter_word
                && is_single_ascii_space_gap(
                    line,
                    atoms[run_end - 1].orig_range.end,
                    atoms[run_end].orig_range.start,
                )
            {
                run_end += 1;
            }

            let run = &atoms[i..run_end];
            if run.len() == 1 {
                let proj = view.project_to_original(run[0].orig_range.clone())?;
                out.push(RawMorphemeSpan::new(proj, "VI_BIMM_SYLLABLE"));
                i = run_end;
                continue;
            }

            let mut lookup_buf = String::new();
            let mut unit_ranges: Vec<Range<usize>> = Vec::with_capacity(run.len());
            for (u_idx, atom) in run.iter().enumerate() {
                if u_idx > 0 {
                    lookup_buf.push(' ');
                }
                let u_start = lookup_buf.len();
                let canon = canonicalize_vi_tone_lower(&line[atom.orig_range.clone()]);
                lookup_buf.push_str(&canon);
                unit_ranges.push(u_start..lookup_buf.len());
            }

            let solved_ranges =
                solver.solve_units(&self.trie, &lookup_buf, &unit_ranges, limits)?;

            let mut cursor_u = 0usize;
            for chosen in solved_ranges {
                while cursor_u < unit_ranges.len() && unit_ranges[cursor_u].start < chosen.start {
                    cursor_u += 1;
                }
                let start_u = cursor_u;
                while cursor_u < unit_ranges.len() && unit_ranges[cursor_u].end < chosen.end {
                    cursor_u += 1;
                }
                if cursor_u >= unit_ranges.len() || unit_ranges[cursor_u].end != chosen.end {
                    return Err(SpacyError::InvalidInput(String::from(
                        "BiMmSolver returned non-aligned syllable unit range",
                    )));
                }
                let end_u = cursor_u + 1;
                cursor_u = end_u;

                emit_compound_or_syllable(
                    line,
                    &run[start_u..end_u],
                    view,
                    "VI_BIMM_SYLLABLE",
                    "VI_BIMM_COMPOUND",
                    &mut out,
                )?;
            }

            i = run_end;
        }

        Ok(out)
    }

    fn segment_line_rdr(
        &self,
        line: &str,
        atoms: &[ViAtom],
        view: &NormalizedView<'_>,
        limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>> {
        let Some(ref tree) = self.rdr_tree else {
            return Err(SpacyError::Config(String::from(
                "VietnameseSegmentMode::Rdr active without an initialized ScrdrTree",
            )));
        };

        let n = atoms.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        let mut can_join_prev = vec![false; n];
        let mut canon_lower: Vec<String> = Vec::with_capacity(n);
        let mut raw_lower: Vec<String> = Vec::with_capacity(n);

        for (idx, atom) in atoms.iter().enumerate() {
            let surf = &line[atom.orig_range.clone()];
            canon_lower.push(canonicalize_vi_tone_lower(surf));
            raw_lower.push(surf.to_lowercase());
            if idx > 0
                && atoms[idx - 1].is_letter_word
                && atom.is_letter_word
                && is_single_ascii_space_gap(
                    line,
                    atoms[idx - 1].orig_range.end,
                    atom.orig_range.start,
                )
            {
                can_join_prev[idx] = true;
            }
        }

        let initial_tags =
            self.compute_rdr_initial_tags(atoms, &canon_lower, &raw_lower, &can_join_prev);
        let final_tags = tree.evaluate_sequence(&canon_lower, &initial_tags, limits)?;

        let mut out = Vec::with_capacity(n);
        let mut group_start = 0usize;
        for idx in 1..n {
            if final_tags[idx] == ScrdrAction::InsideWord && can_join_prev[idx] {
                continue;
            }
            emit_rdr_group(line, &atoms[group_start..idx], view, &mut out)?;
            group_start = idx;
        }
        emit_rdr_group(line, &atoms[group_start..n], view, &mut out)?;

        Ok(out)
    }

    fn compute_rdr_initial_tags(
        &self,
        atoms: &[ViAtom],
        canon_lower: &[String],
        raw_lower: &[String],
        can_join_prev: &[bool],
    ) -> Vec<ScrdrAction> {
        let n = atoms.len();
        let mut tags = vec![ScrdrAction::BeginWord; n];
        let mut i = 0usize;

        while i < n {
            if !atoms[i].is_letter_word {
                tags[i] = ScrdrAction::BeginWord;
                i += 1;
                continue;
            }

            // Lowercase syllable immediately preceding an uppercase syllable stays standalone ("B").
            if atoms[i].starts_lowercase
                && i + 1 < n
                && can_join_prev[i + 1]
                && atoms[i + 1].starts_uppercase
            {
                tags[i] = ScrdrAction::BeginWord;
                i += 1;
                continue;
            }

            // Maximum single-space-connected pure-letter span up to 4 syllables (`i .. max_end`).
            let mut max_end = i + 1;
            while max_end < n && max_end < i + 4 && can_join_prev[max_end] {
                max_end += 1;
            }

            // Longest forward match (4 down to 2 syllables) against the compound dictionary.
            let mut matched_end: Option<usize> = None;
            let mut cand_end = max_end;
            while cand_end > i + 1 {
                let joined = canon_lower[i..cand_end].join(" ");
                if self.trie.exact_match(&joined).is_some() {
                    matched_end = Some(cand_end);
                    break;
                }
                cand_end -= 1;
            }

            if let Some(end_j) = matched_end {
                tags[i] = ScrdrAction::BeginWord;
                for tag_slot in &mut tags[(i + 1)..end_j] {
                    *tag_slot = ScrdrAction::InsideWord;
                }
                i = end_j;
                continue;
            }

            // Single-syllable fallback and capitalized proper-noun heuristic.
            if atoms[i].starts_lowercase || atoms[i].is_all_uppercase {
                tags[i] = ScrdrAction::BeginWord;
                i += 1;
                continue;
            }

            // Sentence-initial or post-punctuation MIT STOP_WORDS guard preventing over-merging
            // common sentence-opening words ("Ông", "Bà", "Các", "Những", "Đây", "Tại") into
            // a following capitalized proper name.
            let after_boundary_or_punct = i == 0 || atoms[i - 1].is_punct_like || !can_join_prev[i];
            if after_boundary_or_punct
                && (is_vi_stop_word(&raw_lower[i]) || is_vi_stop_word(&canon_lower[i]))
            {
                tags[i] = ScrdrAction::BeginWord;
                i += 1;
                continue;
            }

            let mut ilower = i + 1;
            while ilower < max_end {
                if atoms[ilower].starts_lowercase || !atoms[ilower].is_letter_word {
                    break;
                }
                ilower += 1;
            }

            if ilower > i + 1 {
                tags[i] = ScrdrAction::BeginWord;
                for tag_slot in &mut tags[(i + 1)..ilower] {
                    *tag_slot = ScrdrAction::InsideWord;
                }
                i = ilower;
            } else {
                tags[i] = ScrdrAction::BeginWord;
                i += 1;
            }
        }

        tags
    }
}

#[inline]
fn is_single_ascii_space_gap(line: &str, prev_end: usize, next_start: usize) -> bool {
    next_start == prev_end + 1 && line.as_bytes().get(prev_end) == Some(&b' ')
}

#[inline]
fn is_vi_stop_word(lower_word: &str) -> bool {
    VI_STOP_WORDS.binary_search(&lower_word).is_ok()
}

fn emit_rdr_group(
    line: &str,
    group: &[ViAtom],
    view: &NormalizedView<'_>,
    out: &mut Vec<RawMorphemeSpan>,
) -> Result<()> {
    if group.is_empty() {
        return Ok(());
    }
    if group.len() == 1 && !group[0].is_letter_word {
        let proj = view.project_to_original(group[0].orig_range.clone())?;
        out.push(RawMorphemeSpan::new(proj, group[0].rule_tag));
        return Ok(());
    }
    emit_compound_or_syllable(line, group, view, "VI_RDR_SYLLABLE", "VI_RDR_COMPOUND", out)
}

fn emit_compound_or_syllable(
    line: &str,
    group: &[ViAtom],
    view: &NormalizedView<'_>,
    single_tag: &'static str,
    compound_tag: &'static str,
    out: &mut Vec<RawMorphemeSpan>,
) -> Result<()> {
    if group.is_empty() {
        return Ok(());
    }
    if group.len() == 1 {
        let proj = view.project_to_original(group[0].orig_range.clone())?;
        out.push(RawMorphemeSpan::new(proj, single_tag));
        return Ok(());
    }

    let first_start = group[0].orig_range.start;
    let last_end = group[group.len() - 1].orig_range.end;
    let compound_orig = view.project_to_original(first_start..last_end)?;

    let mut norm_underscore = String::with_capacity(last_end - first_start);
    let mut sub_morphemes = Vec::with_capacity(group.len());

    for (idx, atom) in group.iter().enumerate() {
        if idx > 0 {
            norm_underscore.push('_');
        }
        norm_underscore.push_str(&line[atom.orig_range.clone()]);
        let sub_orig = view.project_to_original(atom.orig_range.clone())?;
        sub_morphemes.push(RawSubMorpheme::new(sub_orig, "VI_SYLLABLE"));
    }

    out.push(
        RawMorphemeSpan::new(compound_orig, compound_tag)
            .with_norm_form(norm_underscore)
            .with_sub_morphemes(sub_morphemes),
    );
    Ok(())
}

impl RawSegmenter for VietnameseSegmenter {
    fn lang_code(&self) -> &str {
        "vi"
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
        let line = view.as_str();
        if line.is_empty() {
            return Ok(Vec::new());
        }
        let atoms = scan_vietnamese_line_atoms(line);
        if atoms.is_empty() {
            return Ok(Vec::new());
        }
        match self.mode {
            VietnameseSegmentMode::BiMm => self.segment_line_bimm(line, &atoms, view, limits),
            VietnameseSegmentMode::Rdr => self.segment_line_rdr(line, &atoms, view, limits),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::run_segmentation_pipeline;

    #[test]
    fn preprocessor_handles_urls_emails_dates_numbers_abbreviations_and_clean_unicode_punct() {
        let line = "Tp. Hồ Chí Minh, BT. ngày 27/12/2026 lúc 14h30p: giá 1.234,56₫ (tăng 12,5%) tại Wi-fi 5G, COVID-19 — info@vnu.edu.vn https://vnu.edu.vn/vi.";
        let atoms = scan_vietnamese_line_atoms(line);
        let surfaces: Vec<&str> = atoms.iter().map(|a| &line[a.orig_range.clone()]).collect();
        assert_eq!(
            surfaces,
            vec![
                "Tp.",
                "Hồ",
                "Chí",
                "Minh",
                ",",
                "BT.",
                "ngày",
                "27/12/2026",
                "lúc",
                "14h30p",
                ":",
                "giá",
                "1.234,56₫",
                "(",
                "tăng",
                "12,5%",
                ")",
                "tại",
                "Wi-fi",
                "5G",
                ",",
                "COVID-19",
                "—",
                "info@vnu.edu.vn",
                "https://vnu.edu.vn/vi",
                ".",
            ]
        );
    }

    #[test]
    fn bimm_and_rdr_modes_preserve_single_space_compounds_tones_double_spaces_and_sub_morphemes() {
        let custom_words = [
            "đại_học",
            "quốc gia",
            "văn hoá",
            "văn bản",
            "học sinh",
            "sinh giỏi",
        ];
        let seg = VietnameseSegmenter::with_options(
            VietnameseOptions::new().with_replace_words(custom_words),
        )
        .unwrap();
        assert!(!seg.uses_external_resources());

        // Old-style tone ("Văn hóa") matches canonicalized ("văn hoá") while keeping verbatim surface & norm_form,
        // and double space ("văn  bản") prevents merging across multiple spaces!
        let text = "Đại học Quốc gia nghiên cứu Văn hóa và văn  bản\nhọc sinh giỏi.";
        let spans = run_segmentation_pipeline(
            &seg,
            text,
            SegmentationGranularity::WordWithMorph,
            &SegmenterLimits::default(),
        )
        .unwrap();
        let surfaces: Vec<&str> = spans.iter().map(|s| &text[s.orig_span.clone()]).collect();
        assert_eq!(
            surfaces,
            vec![
                "Đại học",
                "Quốc gia",
                "nghiên",
                "cứu",
                "Văn hóa",
                "và",
                "văn",
                "bản",
                "học",
                "sinh giỏi",
                ".",
            ]
        );

        // Check norm_form and sub_morphemes global byte offsets (including on line 2 after '\n').
        assert_eq!(spans[0].norm_form.as_deref(), Some("Đại_học"));
        assert_eq!(spans[0].sub_morphemes.len(), 2);
        assert_eq!(&text[spans[0].sub_morphemes[0].orig_span.clone()], "Đại");
        assert_eq!(&text[spans[0].sub_morphemes[1].orig_span.clone()], "học");

        assert_eq!(spans[4].norm_form.as_deref(), Some("Văn_hóa"));
        assert_eq!(spans[2].norm_form, None);
        assert!(spans[2].sub_morphemes.is_empty());

        // Line 2 compound "sinh giỏi" has global byte offsets in `text`:
        assert_eq!(spans[9].norm_form.as_deref(), Some("sinh_giỏi"));
        assert_eq!(spans[9].sub_morphemes.len(), 2);
        assert_eq!(&text[spans[9].sub_morphemes[0].orig_span.clone()], "sinh");
        assert_eq!(&text[spans[9].sub_morphemes[1].orig_span.clone()], "giỏi");

        // Rdr mode without rule tree returns explicit SpacyError::Config:
        let missing_rdr = VietnameseSegmenter::with_options(
            VietnameseOptions::new()
                .with_replace_words(custom_words)
                .with_mode(VietnameseSegmentMode::Rdr),
        );
        assert!(matches!(missing_rdr, Err(SpacyError::Config(_))));

        // Rdr mode with sentence-initial MIT STOP_WORDS guard ("Ông") + proper-noun merging ("Nguyễn Văn An")
        // + synthetic SCRDR rule splitting "học sinh" before "giỏi" and joining "sinh giỏi":
        let synthetic_rdr = concat!(
            "True : object.conclusion = \"NN\"\n",
            "\tobject.tag == \"I\" : object.conclusion = \"I\"\n",
            "\t\tobject.prevWord1 == \"học\" and object.word == \"sinh\" and object.nextWord1 == \"giỏi\" : object.conclusion = \"B\"\n",
            "\tobject.tag == \"B\" : object.conclusion = \"B\"\n",
            "\t\tobject.prevWord1 == \"sinh\" and object.prevTag1 == \"I\" and object.word == \"giỏi\" : object.conclusion = \"I\"\n",
        );
        let rdr_seg = VietnameseSegmenter::with_options(
            VietnameseOptions::new()
                .with_replace_words(["học sinh"])
                .with_mode(VietnameseSegmentMode::Rdr)
                .with_rdr_rules_str(synthetic_rdr),
        )
        .unwrap();
        let rdr_text = "Ông Nguyễn Văn An khen học sinh giỏi.";
        let rdr_spans = run_segmentation_pipeline(
            &rdr_seg,
            rdr_text,
            SegmentationGranularity::WordWithMorph,
            &SegmenterLimits::default(),
        )
        .unwrap();
        let rdr_surfaces: Vec<&str> = rdr_spans
            .iter()
            .map(|s| &rdr_text[s.orig_span.clone()])
            .collect();
        assert_eq!(
            rdr_surfaces,
            vec!["Ông", "Nguyễn Văn An", "khen", "học", "sinh giỏi", "."]
        );
        assert_eq!(rdr_spans[1].norm_form.as_deref(), Some("Nguyễn_Văn_An"));
        assert_eq!(rdr_spans[1].sub_morphemes.len(), 3);
    }

    #[test]
    fn vietnamese_lexical_attributes_match_spacy_stop_words_and_like_num() {
        assert_eq!(VI_STOP_WORDS.len(), 3513);
        assert!(VI_STOP_WORDS.binary_search(&"chúng_tôi").is_ok());
        assert!(VI_STOP_WORDS.binary_search(&"chúng tôi").is_ok());
        assert!(VI_STOP_WORDS.binary_search(&"không").is_ok());
        assert!(VI_STOP_WORDS.binary_search(&"").is_err());

        for pos in [
            "0", "1.234,56", "+42", "-10", "±5", "~100", "3/4", "không", "Một", "MƯỜI", "lăm",
            "mốt", "triệu", "tỷ", "tỉ",
        ] {
            assert!(vi_like_num(pos), "expected vi_like_num({pos:?}) == true");
        }
        for neg in ["", "trường", "1/2/3", "abc", "mười_hai"] {
            assert!(!vi_like_num(neg), "expected vi_like_num({neg:?}) == false");
        }
    }
}
