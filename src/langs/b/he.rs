//! Hebrew (`he`) clean-room proclitic, fused definite-article, and possessive-suffix segmenter.
//!
//! Isolates Hebrew segmentation from AGPL-3.0 code and lexicons (`HebMorph` and `hspell`) by
//! combining monotonic Stage 1 `Niqqud`/cantillation stripping and presentation-form folding,
//! `WordPunctScanner` `Gershayim`/`Geresh` acronym preservation, a clean-room `מש״ה וכל״ב`
//! sequential proclitic slot analyzer, a two-tier Wiktionary (`CC BY-SA 4.0`) `SafeDoubleArrayTrie`
//! (`#STEMS` and `#POSSESSED`), and `spaCy` v3.8.21 (`MIT`) lexical defaults.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use spacy_infra::error::{Result, SpacyError};

use crate::chunk::line_chunk_ranges;
use crate::engines::affix_fst::{
    AnalyzedMorpheme, AnalyzedWord, MorphemeRole, RtlCharNormalizer, ScannedTokenKind,
    WordPunctScanner, WordPunctScannerConfig, project_analyzed_words,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::b::he_lex;
use crate::lexicon::{BoundedResourceLoader, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-1 — Isolate Hebrew segmentation completely from AGPL-3.0 HebMorph and hspell assets.
// DD:F-2 — Execute deterministic slot-ordered proclitic and trie checks without neural or statistical models.
// DD:F-3 — Emit non-empty contiguous original UTF-8 byte spans on fused definite articles without empty tokens.
// DD:F-4 — Share immutable Double-Array Trie lexicons via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Validate that bundled Wiktionary Hebrew lexicon stays under the 2 MiB uncompressed ceiling.
// DD:DQ-10 — Preserve Cow::Borrowed fast path on unvocalized Hebrew text and project Niqqud deletions losslessly.
// DD:DQ-37 — Attribute CC BY-SA 4.0 Wiktionary Hebrew vocabulary separately from Apache-2.0 Rust code.
// DD:DQ-47 — Scan newline chunks with WordPunctScanner and project AnalyzedWord across 3 granularities.
// DD:DQ-48 — Replace AGPL Hebrew dictionaries with clean-room rules and <= 2 MiB CC BY-SA 4.0 Wiktionary stems.
// DD:DQ-55 — Activate Hebrew ("he") in Archetype B while maintaining O-3 on tr, fi, and hu.
// DD:DQ-57 — Implement clean-room מש״ה וכל״ב proclitic slots, fused definite articles, Gershayim preservation, and options.
// DD:DQ-59 — Reject dictionary-less initialization without bundled-dicts via SpacyError::Config and track serializability.

pub use he_lex::{HE_STOP_WORDS, he_like_num};

const TRIE_TAG_STEM: u32 = 1;
const TRIE_TAG_POSSESSED: u32 = 2;

#[cfg(feature = "bundled-dicts")]
static BUNDLED_HE_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/he_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_HE_TRIE: OnceLock<Arc<SafeDoubleArrayTrie>> = OnceLock::new();

static HE_CHAR_NORMALIZER: OnceLock<RtlCharNormalizer> = OnceLock::new();
static HE_SCANNER: OnceLock<WordPunctScanner> = OnceLock::new();

fn cached_he_normalizer() -> Result<RtlCharNormalizer> {
    if let Some(existing) = HE_CHAR_NORMALIZER.get() {
        return Ok(existing.clone());
    }
    let built = RtlCharNormalizer::new(
        he_lex::HE_CHAR_DELETIONS.iter().copied(),
        he_lex::HE_CHAR_REPLACEMENTS.iter().copied(),
        Vec::<((char, char), &str)>::new(),
        true,
    )?;
    if HE_CHAR_NORMALIZER.set(built.clone()).is_err()
        && let Some(raced) = HE_CHAR_NORMALIZER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

fn cached_he_scanner() -> WordPunctScanner {
    HE_SCANNER
        .get_or_init(|| {
            WordPunctScanner::with_config(
                WordPunctScannerConfig::new().with_preserve_hebrew_gershayim_geresh(true),
            )
        })
        .clone()
}

#[cfg(feature = "bundled-dicts")]
fn bundled_hebrew_trie() -> Result<Arc<SafeDoubleArrayTrie>> {
    if let Some(existing) = BUNDLED_HE_TRIE.get() {
        return Ok(Arc::clone(existing));
    }
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_HE_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Hebrew dictionary is not valid UTF-8: {e}"),
    })?;
    let mut map: BTreeMap<Box<str>, u32> = BTreeMap::new();
    parse_hebrew_lexicon_text(text, &mut map, None)?;
    let trie = Arc::new(build_hebrew_trie_from_map(&map)?);
    if BUNDLED_HE_TRIE.set(Arc::clone(&trie)).is_err()
        && let Some(raced) = BUNDLED_HE_TRIE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(trie)
}

fn parse_hebrew_lexicon_text(
    text: &str,
    into_map: &mut BTreeMap<Box<str>, u32>,
    limits_opt: Option<&SegmenterLimits>,
) -> Result<()> {
    let mut current_tag = TRIE_TAG_STEM;
    let mut count = 0usize;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "#STEMS" {
            current_tag = TRIE_TAG_STEM;
            continue;
        }
        if trimmed == "#POSSESSED" {
            current_tag = TRIE_TAG_POSSESSED;
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }
        if let Some(lim) = limits_opt {
            count += 1;
            lim.validate_entry_count(count)?;
        }
        let canon = canonicalize_hebrew_lookup(trimmed);
        if canon.is_empty() || canon.chars().any(char::is_whitespace) {
            continue;
        }
        let entry = into_map
            .entry(canon.into_boxed_str())
            .or_insert(current_tag);
        if current_tag == TRIE_TAG_STEM {
            *entry = TRIE_TAG_STEM;
        }
    }
    Ok(())
}

fn build_hebrew_trie_from_map(map: &BTreeMap<Box<str>, u32>) -> Result<SafeDoubleArrayTrie> {
    if map.is_empty() {
        return Err(SpacyError::Config(String::from(
            "HebrewSegmenter lexicon must contain at least one non-empty stem entry",
        )));
    }
    let pairs: Vec<(&str, u32)> = map.iter().map(|(k, &v)| (k.as_ref(), v)).collect();
    SafeDoubleArrayTrie::from_sorted_entries(&pairs)
}

fn canonicalize_hebrew_lookup(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if he_lex::HE_CHAR_DELETIONS.binary_search(&ch).is_ok() {
            continue;
        }
        if let Ok(idx) = he_lex::HE_CHAR_REPLACEMENTS.binary_search_by_key(&ch, |&(src, _)| src) {
            out.push_str(he_lex::HE_CHAR_REPLACEMENTS[idx].1);
            continue;
        }
        match ch {
            '\u{05F4}' => out.push('"'),
            '\u{05F3}' | '\u{2019}' => out.push('\''),
            other => out.push(other),
        }
    }
    out
}

fn is_hebrew_base_letter(ch: char) -> bool {
    matches!(u32::from(ch), 0x05D0..=0x05EA)
}

/// Returns `true` when `canon` follows the standard Modern Hebrew Gershayim acronym pattern
/// (`>= 2` Hebrew letters, `"` immediately preceding the final Hebrew letter, e.g., `צה"ל`, `רה"מ`).
fn is_valid_gershayim_acronym(canon: &str) -> bool {
    let chars: Vec<char> = canon.chars().collect();
    if chars.len() < 4 {
        return false;
    }
    let quote_pos = chars.len() - 2;
    if chars[quote_pos] != '"' || !is_hebrew_base_letter(chars[chars.len() - 1]) {
        return false;
    }
    chars[..quote_pos]
        .iter()
        .copied()
        .all(is_hebrew_base_letter)
}

/// Configuration options for [`HebrewSegmenter`].
#[derive(Debug, Clone)]
pub struct HebrewOptions {
    /// Detach overt definite-article proclitic `ה-` in `CliticSplit` (default `true`).
    pub split_definite_article: bool,
    /// Detach lexicon-verified pronominal possessive suffixes in `CliticSplit` (default `false`).
    pub split_possessive_suffixes: bool,
    replace_stems: Option<BTreeSet<Box<str>>>,
    extra_stems: BTreeSet<Box<str>>,
    extra_possessed: BTreeSet<Box<str>>,
    replace_dict_path: Option<PathBuf>,
    extra_dict_path: Option<PathBuf>,
    /// Defensive execution and resource loading bounds.
    pub limits: SegmenterLimits,
}

impl Default for HebrewOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl HebrewOptions {
    /// Creates default [`HebrewOptions`] (`split_definite_article: true`,
    /// `split_possessive_suffixes: false`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            split_definite_article: true,
            split_possessive_suffixes: false,
            replace_stems: None,
            extra_stems: BTreeSet::new(),
            extra_possessed: BTreeSet::new(),
            replace_dict_path: None,
            extra_dict_path: None,
            limits: SegmenterLimits::default(),
        }
    }

    /// Configures whether overt definite articles (`ה-`) detach in `CliticSplit`.
    #[must_use]
    pub const fn with_split_definite_article(mut self, flag: bool) -> Self {
        self.split_definite_article = flag;
        self
    }

    /// Configures whether pronominal possessive suffixes detach in `CliticSplit`.
    #[must_use]
    pub const fn with_split_possessive_suffixes(mut self, flag: bool) -> Self {
        self.split_possessive_suffixes = flag;
        self
    }

    /// Replaces the bundled stem lexicon with an in-memory collection of Hebrew words.
    #[must_use]
    pub fn with_replace_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let set: BTreeSet<Box<str>> = words
            .into_iter()
            .map(|w| canonicalize_hebrew_lookup(w.as_ref()).into_boxed_str())
            .filter(|w| !w.is_empty())
            .collect();
        self.replace_stems = Some(set);
        self
    }

    /// Appends additional unpossessed stem entries to the active Hebrew lexicon.
    #[must_use]
    pub fn with_extra_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for w in words {
            let canon = canonicalize_hebrew_lookup(w.as_ref());
            if !canon.is_empty() {
                self.extra_stems.insert(canon.into_boxed_str());
            }
        }
        self
    }

    /// Appends additional possessed inflected forms (`#POSSESSED`) to the active Hebrew lexicon.
    #[must_use]
    pub fn with_extra_possessed<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for w in words {
            let canon = canonicalize_hebrew_lookup(w.as_ref());
            if !canon.is_empty() {
                self.extra_possessed.insert(canon.into_boxed_str());
            }
        }
        self
    }

    /// Replaces the bundled lexicon with an external UTF-8 word list or `#STEMS`/`#POSSESSED` file.
    #[must_use]
    pub fn with_replace_dict_path(mut self, path: impl AsRef<Path>) -> Self {
        self.replace_dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Appends entries from an external UTF-8 word list or `#STEMS`/`#POSSESSED` file.
    #[must_use]
    pub fn with_extra_dict_path(mut self, path: impl AsRef<Path>) -> Self {
        self.extra_dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Overrides [`SegmenterLimits`] enforced during external dictionary loading.
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns `true` when this configuration loads external filesystem resources.
    #[must_use]
    pub const fn uses_external_resources(&self) -> bool {
        self.replace_dict_path.is_some() || self.extra_dict_path.is_some()
    }
}

const SLOT1_OPTS: &[&str] = &["", "ו"];
const SLOT2_OPTS: &[&str] = &["", "ש", "כש", "מש"];
const SLOT3_OPTS: &[&str] = &["", "ב", "כ", "ל", "מ"];
const SLOT4_OPTS: &[&str] = &["", "ה"];

///Ordered Hebrew pronominal possessive suffixes (`(suffix, lemma)`), longest first.
const HE_POSSESSIVE_SUFFIXES: &[(&str, &str)] = &[
    ("יהם", "הם"),
    ("יהן", "הן"),
    ("יכם", "כם"),
    ("יכן", "כן"),
    ("ינו", "נו"),
    ("יו", "הוא"),
    ("יה", "היא"),
    ("יך", "אתה"),
    ("נו", "נו"),
    ("כם", "כם"),
    ("כן", "כן"),
    ("י", "אני"),
    ("ך", "אתה"),
    ("ו", "הוא"),
    ("ה", "היא"),
    ("ם", "הם"),
    ("ן", "הן"),
];

/// Ranked proclitic + stem + optional possessive candidate during Hebrew slot analysis.
struct HebrewProcliticChoice {
    proc_count: usize,
    rem_chars_neg: isize,
    tier: u8,
    stem_lemma: Box<str>,
    pieces: Vec<(&'static str, MorphemeRole, bool)>,
    fused_def: bool,
    poss_info: Option<(usize, Box<str>, &'static str)>,
}

/// Thread-safe, pure-Rust Modern Hebrew (`he`) clitic and morpheme segmenter.
#[derive(Debug, Clone)]
pub struct HebrewSegmenter {
    normalizer: RtlCharNormalizer,
    scanner: WordPunctScanner,
    trie: Arc<SafeDoubleArrayTrie>,
    split_definite_article: bool,
    split_possessive_suffixes: bool,
}

impl HebrewSegmenter {
    /// Creates a [`HebrewSegmenter`] with default [`HebrewOptions`] and bundled Wiktionary lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled.
    pub fn new() -> Result<Self> {
        Self::with_options(HebrewOptions::new())
    }

    /// Creates a [`HebrewSegmenter`] from explicit [`HebrewOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled without a custom or
    /// external lexicon, [`SpacyError::Io`] on file read errors, or [`SpacyError::InvalidInput`]
    /// if [`SegmenterLimits`] bounds are exceeded.
    pub fn with_options(options: HebrewOptions) -> Result<Self> {
        let normalizer = cached_he_normalizer()?;
        let scanner = cached_he_scanner();

        #[cfg(feature = "bundled-dicts")]
        {
            let has_custom_overrides = options.replace_stems.is_some()
                || options.replace_dict_path.is_some()
                || !options.extra_stems.is_empty()
                || !options.extra_possessed.is_empty()
                || options.extra_dict_path.is_some();
            if !has_custom_overrides {
                let trie = bundled_hebrew_trie()?;
                return Ok(Self {
                    normalizer,
                    scanner,
                    trie,
                    split_definite_article: options.split_definite_article,
                    split_possessive_suffixes: options.split_possessive_suffixes,
                });
            }
        }

        let loader = BoundedResourceLoader::new(options.limits);
        let mut map: BTreeMap<Box<str>, u32> = BTreeMap::new();

        if let Some(ref rep_path) = options.replace_dict_path {
            let raw = loader.read_file_bytes(rep_path)?;
            let text = std::str::from_utf8(&raw).map_err(|e| {
                SpacyError::InvalidInput(format!(
                    "Hebrew external dictionary is not valid UTF-8: {e}"
                ))
            })?;
            parse_hebrew_lexicon_text(text, &mut map, Some(&options.limits))?;
        } else if let Some(ref rep_set) = options.replace_stems {
            for w in rep_set {
                map.insert(w.clone(), TRIE_TAG_STEM);
            }
        } else {
            #[cfg(feature = "bundled-dicts")]
            {
                let raw_bytes = BoundedResourceLoader::default()
                    .decompress_zlib_bytes(BUNDLED_HE_WORDS_ZLIB)?;
                BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
                let text =
                    std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                        format: "utf8",
                        message: format!("bundled Hebrew dictionary is not valid UTF-8: {e}"),
                    })?;
                parse_hebrew_lexicon_text(text, &mut map, None)?;
            }
            #[cfg(not(feature = "bundled-dicts"))]
            {
                return Err(SpacyError::Config(String::from(
                    "HebrewSegmenter requires 'bundled-dicts' or a custom/external dictionary via HebrewOptions",
                )));
            }
        }

        if let Some(ref ext_path) = options.extra_dict_path {
            let raw = loader.read_file_bytes(ext_path)?;
            let text = std::str::from_utf8(&raw).map_err(|e| {
                SpacyError::InvalidInput(format!("Hebrew extra dictionary is not valid UTF-8: {e}"))
            })?;
            parse_hebrew_lexicon_text(text, &mut map, Some(&options.limits))?;
        }

        for w in options.extra_possessed {
            map.entry(w).or_insert(TRIE_TAG_POSSESSED);
        }
        for w in options.extra_stems {
            map.insert(w, TRIE_TAG_STEM);
        }

        let trie = Arc::new(build_hebrew_trie_from_map(&map)?);
        Ok(Self {
            normalizer,
            scanner,
            trie,
            split_definite_article: options.split_definite_article,
            split_possessive_suffixes: options.split_possessive_suffixes,
        })
    }

    /// Returns `true` when overt definite-article proclitics (`ה-`) detach in `CliticSplit`.
    #[must_use]
    pub const fn split_definite_article(&self) -> bool {
        self.split_definite_article
    }

    /// Returns `true` when pronominal possessive suffixes detach in `CliticSplit`.
    #[must_use]
    pub const fn split_possessive_suffixes(&self) -> bool {
        self.split_possessive_suffixes
    }

    fn try_split_possessive(&self, canon_stem: &str) -> Option<(usize, Box<str>, &'static str)> {
        let total_chars = canon_stem.chars().count();
        if total_chars < 3 {
            return None;
        }
        for &(suff, suff_lemma) in HE_POSSESSIVE_SUFFIXES {
            let Some(base) = canon_stem.strip_suffix(suff) else {
                continue;
            };
            let base_chars = base.chars().count();
            if base_chars < 2 {
                continue;
            }
            if self.trie.exact_match(base) == Some(TRIE_TAG_STEM) {
                return Some((base_chars, Box::from(base), suff_lemma));
            }
            // Construct feminine `-ת` -> `-ה` restoration (for example `מדינתו` -> `מדינה` + `ו`).
            if let Some(without_tav) = base.strip_suffix('ת') {
                let mut fem = String::with_capacity(without_tav.len() + 'ה'.len_utf8());
                fem.push_str(without_tav);
                fem.push('ה');
                if self.trie.exact_match(&fem) == Some(TRIE_TAG_STEM) {
                    return Some((base_chars, fem.into_boxed_str(), suff_lemma));
                }
            }
            // Final letter restoration (`כ -> ך`, `מ -> ם`, `נ -> ן`, `פ -> ף`, `צ -> ץ`).
            if let Some(restored) = restore_hebrew_final_letter(base)
                && self.trie.exact_match(&restored) == Some(TRIE_TAG_STEM)
            {
                return Some((base_chars, restored.into_boxed_str(), suff_lemma));
            }
        }
        None
    }

    fn analyze_hebrew_word(
        &self,
        view: &NormalizedView<'_>,
        norm_span: Range<usize>,
        granularity: SegmentationGranularity,
    ) -> Result<AnalyzedWord> {
        let norm_text = view.as_str();
        let word_slice = &norm_text[norm_span.clone()];
        let orig_word_span = view.project_to_original(norm_span.clone())?;

        if !word_slice.chars().any(is_hebrew_base_letter) {
            let mut w = AnalyzedWord::new(orig_word_span, "HE_NON_HEBREW").with_lemma(word_slice);
            if view.is_modified() {
                w = w.with_norm_form(word_slice);
            }
            return Ok(w);
        }

        let canon = canonicalize_hebrew_lookup(word_slice);
        let mut word_char_offsets: Vec<usize> = word_slice
            .char_indices()
            .map(|(off, _)| norm_span.start + off)
            .collect();
        word_char_offsets.push(norm_span.end);
        let total_chars = word_char_offsets.len() - 1;
        if canon.chars().count() != total_chars {
            let mut w = AnalyzedWord::new(orig_word_span, "HE_RAW").with_lemma(canon);
            if view.is_modified() {
                w = w.with_norm_form(word_slice);
            }
            return Ok(w);
        }

        let want_poss_split =
            self.split_possessive_suffixes || granularity == SegmentationGranularity::MorphemeSplit;
        let poss_role = if self.split_possessive_suffixes {
            MorphemeRole::Enclitic
        } else {
            MorphemeRole::Suffix
        };

        // 1. Direct lexicon match (or 3-letter Gershayim acronym such as `רה"מ`) takes priority
        //    over proclitic stripping (`DQ-57`).
        let direct_tag = self.trie.exact_match(&canon);
        let is_three_letter_acronym = is_valid_gershayim_acronym(&canon) && total_chars == 4;

        if direct_tag == Some(TRIE_TAG_STEM) || is_three_letter_acronym {
            let mut w = AnalyzedWord::new(orig_word_span.clone(), "HE_DIRECT_STEM")
                .with_lemma(canon.clone());
            if view.is_modified() {
                w = w.with_norm_form(word_slice);
            }
            return Ok(w);
        }

        if direct_tag == Some(TRIE_TAG_POSSESSED) {
            if want_poss_split
                && let Some((base_chars, base_lemma, suff_lemma)) =
                    self.try_split_possessive(&canon)
            {
                return build_hebrew_analyzed_word(
                    view,
                    &word_char_offsets,
                    orig_word_span,
                    &[],
                    false,
                    0..base_chars,
                    base_lemma,
                    Some((base_chars..total_chars, poss_role, suff_lemma)),
                    "HE_DIRECT_POSSESSED",
                );
            }
            let mut w = AnalyzedWord::new(orig_word_span, "HE_DIRECT_POSSESSED").with_lemma(canon);
            if view.is_modified() {
                w = w.with_norm_form(word_slice);
            }
            return Ok(w);
        }

        // 2. Sequential `מש״ה וכל״ב` proclitic slot search (`ו -> ש/כש/מש -> ב/כ/ל/מ -> ה`).
        let mut best: Option<HebrewProcliticChoice> = None;

        for &s1 in SLOT1_OPTS {
            for &s2 in SLOT2_OPTS {
                for &s3 in SLOT3_OPTS {
                    for &s4 in SLOT4_OPTS {
                        if s1.is_empty() && s2.is_empty() && s3.is_empty() && s4.is_empty() {
                            continue;
                        }
                        // Standard Hebrew fuses `ב/כ/ל + ה` into `ב/כ/ל`.
                        if matches!(s3, "ב" | "כ" | "ל") && s4 == "ה" {
                            continue;
                        }

                        let pref_chars = s1.chars().count()
                            + s2.chars().count()
                            + s3.chars().count()
                            + s4.chars().count();
                        if pref_chars + 2 > total_chars {
                            continue;
                        }

                        let mut prefix_buf = String::with_capacity(8);
                        prefix_buf.push_str(s1);
                        prefix_buf.push_str(s2);
                        prefix_buf.push_str(s3);
                        prefix_buf.push_str(s4);

                        let Some(rem) = canon.strip_prefix(&prefix_buf) else {
                            continue;
                        };

                        let (tier, stem_lemma, poss_info) =
                            if self.trie.exact_match(rem) == Some(TRIE_TAG_STEM) {
                                (0_u8, Box::from(rem), None)
                            } else if self.trie.exact_match(rem) == Some(TRIE_TAG_POSSESSED) {
                                let p_split = self.try_split_possessive(rem);
                                let lem = if want_poss_split {
                                    p_split
                                        .as_ref()
                                        .map_or_else(|| Box::from(rem), |(_, bl, _)| bl.clone())
                                } else {
                                    Box::from(rem)
                                };
                                (1_u8, lem, p_split)
                            } else if is_valid_gershayim_acronym(rem) {
                                (2_u8, Box::from(rem), None)
                            } else if let Some(p_split) = self.try_split_possessive(rem) {
                                let lem = if want_poss_split {
                                    p_split.1.clone()
                                } else {
                                    Box::from(rem)
                                };
                                (3_u8, lem, Some(p_split))
                            } else {
                                continue;
                            };

                        let mut pieces: Vec<(&'static str, MorphemeRole, bool)> =
                            Vec::with_capacity(4);
                        if !s1.is_empty() {
                            pieces.push((s1, MorphemeRole::Proclitic, false));
                        }
                        if !s2.is_empty() {
                            pieces.push((s2, MorphemeRole::Proclitic, false));
                        }
                        if !s3.is_empty() {
                            pieces.push((s3, MorphemeRole::Proclitic, false));
                        }
                        if !s4.is_empty() {
                            let def_role = if self.split_definite_article {
                                MorphemeRole::Proclitic
                            } else {
                                MorphemeRole::Prefix
                            };
                            pieces.push((s4, def_role, true));
                        }

                        let fused_def = matches!(s3, "ב" | "כ" | "ל") && s4.is_empty();
                        let proc_count = pieces.len();
                        let rem_chars_neg =
                            -(isize::try_from(total_chars - pref_chars).unwrap_or(0));

                        let replace = match &best {
                            None => true,
                            Some(prev) => {
                                let cur_unverified = tier >= 3;
                                let prev_unverified = prev.tier >= 3;
                                (cur_unverified, proc_count, rem_chars_neg, tier, &stem_lemma)
                                    < (
                                        prev_unverified,
                                        prev.proc_count,
                                        prev.rem_chars_neg,
                                        prev.tier,
                                        &prev.stem_lemma,
                                    )
                            }
                        };
                        if replace {
                            best = Some(HebrewProcliticChoice {
                                proc_count,
                                rem_chars_neg,
                                tier,
                                stem_lemma,
                                pieces,
                                fused_def,
                                poss_info,
                            });
                        }
                    }
                }
            }
        }

        if let Some(choice) = best {
            let pref_total_chars: usize =
                choice.pieces.iter().map(|(s, ..)| s.chars().count()).sum();
            if want_poss_split && let Some((base_chars, base_lemma, suff_lemma)) = choice.poss_info
            {
                let stem_end = pref_total_chars + base_chars;
                return build_hebrew_analyzed_word(
                    view,
                    &word_char_offsets,
                    orig_word_span,
                    &choice.pieces,
                    choice.fused_def,
                    pref_total_chars..stem_end,
                    base_lemma,
                    Some((stem_end..total_chars, poss_role, suff_lemma)),
                    "HE_PROCLITIC_POSSESSED",
                );
            }
            return build_hebrew_analyzed_word(
                view,
                &word_char_offsets,
                orig_word_span,
                &choice.pieces,
                choice.fused_def,
                pref_total_chars..total_chars,
                choice.stem_lemma,
                None,
                "HE_PROCLITIC_SPLIT",
            );
        }

        // 3. Unprocliticized OOV word with verifiable `#STEMS` base + possessive suffix when requested.
        if want_poss_split
            && let Some((base_chars, base_lemma, suff_lemma)) = self.try_split_possessive(&canon)
        {
            return build_hebrew_analyzed_word(
                view,
                &word_char_offsets,
                orig_word_span,
                &[],
                false,
                0..base_chars,
                base_lemma,
                Some((base_chars..total_chars, poss_role, suff_lemma)),
                "HE_POSSESSIVE_SPLIT",
            );
        }

        let mut fallback = AnalyzedWord::new(orig_word_span, "HE_OOV").with_lemma(canon);
        if view.is_modified() {
            fallback = fallback.with_norm_form(word_slice);
        }
        Ok(fallback)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_hebrew_analyzed_word(
    view: &NormalizedView<'_>,
    word_char_offsets: &[usize],
    orig_word_span: Range<usize>,
    prefix_pieces: &[(&'static str, MorphemeRole, bool)],
    fused_definite_article: bool,
    stem_char_range: Range<usize>,
    stem_lemma: Box<str>,
    poss_suffix: Option<(Range<usize>, MorphemeRole, &'static str)>,
    rule_tag: &'static str,
) -> Result<AnalyzedWord> {
    let norm_text = view.as_str();
    let mut word =
        AnalyzedWord::new(orig_word_span.clone(), rule_tag).with_lemma(stem_lemma.clone());
    if view.is_modified() {
        let full_norm = word_char_offsets[0]..word_char_offsets[word_char_offsets.len() - 1];
        word = word.with_norm_form(&norm_text[full_norm]);
    }

    let mut morphs: Vec<AnalyzedMorpheme> = Vec::new();
    let mut char_cursor = 0usize;

    for &(piece_str, role, is_def) in prefix_pieces {
        let p_chars = piece_str.chars().count();
        let next_cursor = char_cursor + p_chars;
        let p_norm = word_char_offsets[char_cursor]..word_char_offsets[next_cursor];
        let p_orig = view.project_to_original(p_norm.clone())?;
        char_cursor = next_cursor;

        let mut m = AnalyzedMorpheme::new(role, p_orig, rule_tag).with_lemma(piece_str);
        if view.is_modified() {
            m = m.with_norm_form(&norm_text[p_norm]);
        }
        if is_def {
            m = m.with_feat("Definite", "Def");
        }
        morphs.push(m);
    }

    let stem_norm =
        word_char_offsets[stem_char_range.start]..word_char_offsets[stem_char_range.end];
    let stem_orig = view.project_to_original(stem_norm.clone())?;

    if fused_definite_article {
        // Record zero-length fused definite article (`ב + [ה] + בית`) so `Definite=Def` merges
        // without creating an empty token slice (`E031`).
        morphs.push(
            AnalyzedMorpheme::new(
                MorphemeRole::Stem,
                stem_orig.start..stem_orig.start,
                "HE_FUSED_DEF_ART",
            )
            .with_lemma("ה")
            .with_feat("Definite", "Def"),
        );
    }

    let mut stem_m =
        AnalyzedMorpheme::new(MorphemeRole::Stem, stem_orig, rule_tag).with_lemma(stem_lemma);
    if view.is_modified() {
        stem_m = stem_m.with_norm_form(&norm_text[stem_norm]);
    }
    if fused_definite_article {
        stem_m = stem_m.with_feat("Definite", "Def");
    }
    morphs.push(stem_m);

    if let Some((suff_chars, suff_role, suff_lemma)) = poss_suffix {
        let suff_norm = word_char_offsets[suff_chars.start]..word_char_offsets[suff_chars.end];
        let suff_orig = view.project_to_original(suff_norm.clone())?;
        let mut sm = AnalyzedMorpheme::new(suff_role, suff_orig, "HE_POSSESSIVE_SUFFIX")
            .with_lemma(suff_lemma);
        if view.is_modified() {
            sm = sm.with_norm_form(&norm_text[suff_norm]);
        }
        morphs.push(sm);
    }

    let contiguous = {
        let mut prev_end = orig_word_span.start;
        let mut ok = true;
        for m in &morphs {
            if m.orig_span.is_empty() {
                if m.orig_span.start != prev_end {
                    ok = false;
                    break;
                }
                continue;
            }
            if m.orig_span.start != prev_end {
                ok = false;
                break;
            }
            prev_end = m.orig_span.end;
        }
        ok && prev_end == orig_word_span.end
    };

    if contiguous {
        word = word.with_morphemes(morphs);
    }
    Ok(word)
}

fn restore_hebrew_final_letter(base: &str) -> Option<String> {
    let last = base.chars().next_back()?;
    let final_ch = match last {
        'כ' => 'ך',
        'מ' => 'ם',
        'נ' => 'ן',
        'פ' => 'ף',
        'צ' => 'ץ',
        _ => return None,
    };
    let head = &base[..(base.len() - last.len_utf8())];
    let mut out = String::with_capacity(head.len() + final_ch.len_utf8());
    out.push_str(head);
    out.push(final_ch);
    Some(out)
}

impl RawSegmenter for HebrewSegmenter {
    fn lang_code(&self) -> &str {
        "he"
    }

    fn default_granularity(&self) -> SegmentationGranularity {
        SegmentationGranularity::CliticSplit
    }

    fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
        line_chunk_ranges(text)
    }

    fn normalize<'a>(&self, chunk: &'a str) -> Result<NormalizedView<'a>> {
        self.normalizer.normalize(chunk)
    }

    fn segment_normalized(
        &self,
        view: &NormalizedView<'_>,
        granularity: SegmentationGranularity,
        limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>> {
        let norm_text = view.as_str();
        limits.validate_input_len(norm_text)?;
        if norm_text.is_empty() {
            return Ok(Vec::new());
        }

        let scanned = self.scanner.scan_line(norm_text);
        let mut analyzed_words = Vec::with_capacity(scanned.len());

        for tok in scanned {
            let slice = &norm_text[tok.span.clone()];
            match tok.kind {
                ScannedTokenKind::Word => {
                    analyzed_words.push(self.analyze_hebrew_word(view, tok.span, granularity)?);
                }
                ScannedTokenKind::Exception(exc_idx) => {
                    let expanded = self
                        .scanner
                        .expand_exception(norm_text, tok.span, exc_idx)?;
                    analyzed_words.push(project_scanner_word(view, expanded)?);
                }
                ScannedTokenKind::Numeric | ScannedTokenKind::UrlOrEmail => {
                    let orig = view.project_to_original(tok.span)?;
                    analyzed_words.push(AnalyzedWord::new(orig, "HE_ATOMIC").with_lemma(slice));
                }
                ScannedTokenKind::Punct => {
                    let orig = view.project_to_original(tok.span)?;
                    analyzed_words.push(AnalyzedWord::new(orig, "HE_PUNCT").with_lemma(slice));
                }
                ScannedTokenKind::Symbol => {
                    let orig = view.project_to_original(tok.span)?;
                    analyzed_words.push(AnalyzedWord::new(orig, "HE_SYMBOL").with_lemma(slice));
                }
            }
        }

        project_analyzed_words(view.original(), &analyzed_words, granularity)
    }
}

fn project_scanner_word(view: &NormalizedView<'_>, mut word: AnalyzedWord) -> Result<AnalyzedWord> {
    if !view.is_modified() {
        return Ok(word);
    }
    word.orig_span = view.project_to_original(word.orig_span)?;
    for m in &mut word.morphemes {
        if !m.orig_span.is_empty() {
            m.orig_span = view.project_to_original(m.orig_span.clone())?;
        }
    }
    Ok(word)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::run_segmentation_pipeline;

    #[test]
    fn hebrew_segmenter_handles_proclitics_fused_articles_gershayim_niqqud_and_possessives() {
        let opts = HebrewOptions::new()
            .with_replace_words([
                "בית",
                "ספר",
                "ישראל",
                "מדינה",
                "מפתחות",
                "שלום",
                "בפנים",
                "חסות",
                "ילד",
                "צה\"ל",
                "צ'ופצ'יק",
                "קומקום",
                "עולה",
                "יורד",
            ])
            .with_extra_possessed(["ביתו", "חסותו"]);

        let seg = HebrewSegmenter::with_options(opts.clone()).unwrap();
        let limits = SegmenterLimits::default();

        // 1. Clean unvocalized Hebrew takes Cow::Borrowed zero-allocation fast path.
        let clean = "רה\"מ ביקר בצה\"ל ובבית הספר בישראל.";
        assert!(!seg.normalize(clean).unwrap().is_modified());

        // 2. Default CliticSplit (`split_definite_article = true`, `split_possessive_suffixes = false`).
        let line = "רה\"מ הודיע בצה\"ל ובבית בחסותו של הילד לצ'ופצ'יק \"שלום\"!";
        let spans =
            run_segmentation_pipeline(&seg, line, SegmentationGranularity::CliticSplit, &limits)
                .unwrap();
        let tokens: Vec<&str> = spans.iter().map(|s| &line[s.orig_span.clone()]).collect();
        assert_eq!(
            tokens,
            vec![
                "רה\"מ",
                "הודיע",
                "ב",
                "צה\"ל",
                "ו",
                "ב",
                "בית",
                "ב",
                "חסותו",
                "של",
                "ה",
                "ילד",
                "ל",
                "צ'ופצ'יק",
                "\"",
                "שלום",
                "\"",
                "!",
            ]
        );
        // Fused definite article `בבית` (`ו` + `ב` + `בית`) records `Definite=Def` on `"בית"` without empty tokens!
        let bayit_span = spans
            .iter()
            .find(|s| &line[s.orig_span.clone()] == "בית")
            .unwrap();
        assert_eq!(bayit_span.lemma.as_deref(), Some("בית"));
        assert_eq!(
            bayit_span.feats.get("Definite").map(Box::as_ref),
            Some("Def")
        );

        // 3. `split_definite_article = false` keeps overt `ה` attached (`הילד`) while still splitting `ב/ל/ו`.
        let keep_def_seg =
            HebrewSegmenter::with_options(opts.clone().with_split_definite_article(false)).unwrap();
        let keep_spans = run_segmentation_pipeline(
            &keep_def_seg,
            "הילד בבית",
            SegmentationGranularity::CliticSplit,
            &limits,
        )
        .unwrap();
        let keep_toks: Vec<&str> = keep_spans
            .iter()
            .map(|s| &"הילד בבית"[s.orig_span.clone()])
            .collect();
        assert_eq!(keep_toks, vec!["הילד", "ב", "בית"]);

        // 4. `MorphemeSplit` and `split_possessive_suffixes = true` detach possessive `-ו` (`בחסותו` -> `ב` + `חסות` + `ו`).
        let morph_spans = run_segmentation_pipeline(
            &seg,
            "בחסותו ובביתו",
            SegmentationGranularity::MorphemeSplit,
            &limits,
        )
        .unwrap();
        let morph_toks: Vec<&str> = morph_spans
            .iter()
            .map(|s| &"בחסותו ובביתו"[s.orig_span.clone()])
            .collect();
        assert_eq!(morph_toks, vec!["ב", "חסות", "ו", "ו", "ב", "בית", "ו"]);
        assert_eq!(morph_spans[1].lemma.as_deref(), Some("חסות"));
        assert_eq!(morph_spans[5].lemma.as_deref(), Some("בית"));

        // 5. Vocalized Hebrew with Niqqud and presentation ligature `ﭏ` reverse-projects losslessly.
        let vocalized = "בַּבַּיִת וּבְיִשְׂרָאֵל ﭏ";
        let voc_spans = run_segmentation_pipeline(
            &seg,
            vocalized,
            SegmentationGranularity::CliticSplit,
            &limits,
        )
        .unwrap();
        let voc_toks: Vec<&str> = voc_spans
            .iter()
            .map(|s| &vocalized[s.orig_span.clone()])
            .collect();
        assert_eq!(voc_toks, vec!["בַּ", "בַּיִת", "וּ", "בְ", "יִשְׂרָאֵל", "ﭏ"]);

        // 6. Lexical attributes match spaCy Hebrew (`197` stop words and `he_like_num`).
        assert_eq!(HE_STOP_WORDS.len(), 197);
        assert!(HE_STOP_WORDS.binary_search(&"של").is_ok());
        assert!(HE_STOP_WORDS.binary_search(&"ש").is_ok());
        assert!(he_like_num("10,000"));
        assert!(he_like_num("1/2"));
        assert!(he_like_num("שתיים"));
        assert!(he_like_num("שלישי"));
        assert!(he_like_num("אחד עשר"));
        assert!(!he_like_num("כלב"));
    }
}
