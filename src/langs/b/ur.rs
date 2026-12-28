//! Urdu (`ur`) monotonic RTL character normalizer and unspaced boundary-restoration segmenter.
//!
//! Excludes `UrduHack`'s neural `SentencePiece` tokenizer (`wtk.py`) in favor of deterministic
//! `UrduHack` (`MIT`) monotonic character/diacritic folding, `WORDS_SPACE` multi-word compound
//! splitting, unspaced digit/Latin/RTL boundary detection (`20فیصد` -> `20` + `فیصد`,
//! `Aliyaنے` -> `Aliya` + `نے`), and lexicon-verified post-non-joiner function-word splitting,
//! combined with `spaCy` v3.8.21 Urdu stop words, `like_num`, and right-to-left `WritingSystem`.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "bundled-dicts")]
use std::sync::OnceLock;

use spacy_infra::error::{Result, SpacyError};

use crate::chunk::line_chunk_ranges;
use crate::engines::affix_fst::{
    AnalyzedMorpheme, AnalyzedWord, MorphemeRole, RtlCharNormalizer, ScannedTokenKind,
    WordPunctScanner, WordPunctScannerConfig, project_analyzed_words,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::b::ur_lex;
use crate::lexicon::{BoundedResourceLoader, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-2 — Exclude UrduHack SentencePiece model (wtk.py) permanently; enforce deterministic rule execution.
// DD:F-3 — Forbid Stage 1 space insertion and emit contiguous non-whitespace original UTF-8 byte spans in Stage 2.
// DD:F-4 — Share immutable Urdu WORDS_SPACE map and Double-Array Trie via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Decompress attributed MIT + CC BY-SA 4.0 Urdu lexicon (198,657 B <= 2 MiB) from bundled zlib bytes.
// DD:DQ-10 — Preserve Cow::Borrowed fast path on clean Urdu text and project monotonic edits accurately.
// DD:DQ-37 — Attribute CC BY-SA 4.0 Wiktionary Urdu headwords alongside MIT UrduHack and spaCy vocabulary.
// DD:DQ-47 — Scan newline chunks with WordPunctScanner and project AnalyzedWord across 3 granularities.
// DD:DQ-52 — Restore unspaced digit/Latin transitions, WORDS_SPACE joins, and post-non-joiner function words.
// DD:DQ-53 — Support external Urdu lexicon loading via BoundedResourceLoader and reject dictionary-less init.

pub use ur_lex::{UR_STOP_WORDS, ur_like_num};

#[cfg(feature = "bundled-dicts")]
static BUNDLED_UR_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/ur_words.zlib");

#[derive(Debug)]
struct UrduLexiconData {
    words_trie: SafeDoubleArrayTrie,
    words_space: BTreeMap<Box<str>, Box<[Box<str>]>>,
}

#[cfg(feature = "bundled-dicts")]
static BUNDLED_UR_LEXICON: OnceLock<Arc<UrduLexiconData>> = OnceLock::new();

static UR_CHAR_NORMALIZER: std::sync::OnceLock<RtlCharNormalizer> = std::sync::OnceLock::new();

fn cached_ur_normalizer() -> Result<RtlCharNormalizer> {
    if let Some(existing) = UR_CHAR_NORMALIZER.get() {
        return Ok(existing.clone());
    }
    let built = RtlCharNormalizer::new(
        ur_lex::UR_CHAR_DELETIONS.iter().copied(),
        ur_lex::UR_CHAR_REPLACEMENTS.iter().copied(),
        ur_lex::UR_PAIR_REPLACEMENTS.iter().copied(),
        true,
    )?;
    if UR_CHAR_NORMALIZER.set(built.clone()).is_err()
        && let Some(raced) = UR_CHAR_NORMALIZER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_urdu_lexicon() -> Result<Arc<UrduLexiconData>> {
    if let Some(existing) = BUNDLED_UR_LEXICON.get() {
        return Ok(Arc::clone(existing));
    }

    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_UR_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;

    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Urdu dictionary is not valid UTF-8: {e}"),
    })?;

    let parsed = Arc::new(parse_bundled_ur_sections(text)?);
    if BUNDLED_UR_LEXICON.set(Arc::clone(&parsed)).is_err()
        && let Some(raced) = BUNDLED_UR_LEXICON.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(parsed)
}

#[cfg(feature = "bundled-dicts")]
fn parse_bundled_ur_sections(text: &str) -> Result<UrduLexiconData> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        WordsSpace,
        Words,
    }

    let mut sec = Section::None;
    let mut words_space: BTreeMap<Box<str>, Box<[Box<str>]>> = BTreeMap::new();
    let mut word_set: BTreeSet<&str> = BTreeSet::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "#WORDS_SPACE" => {
                sec = Section::WordsSpace;
                continue;
            }
            "#WORDS" => {
                sec = Section::Words;
                continue;
            }
            _ => {}
        }

        match sec {
            Section::None => {
                return Err(SpacyError::Config(String::from(
                    "malformed bundled Urdu lexicon: entry encountered before section header",
                )));
            }
            Section::WordsSpace => {
                if let Some((key, rhs)) = trimmed.split_once('\t') {
                    let parts: Vec<Box<str>> = rhs
                        .split(' ')
                        .filter(|p| !p.is_empty())
                        .map(Box::from)
                        .collect();
                    let concat: String = parts.iter().map(Box::as_ref).collect();
                    if parts.len() >= 2 && concat == key {
                        words_space.insert(Box::from(key), parts.into_boxed_slice());
                    }
                }
            }
            Section::Words => {
                word_set.insert(trimmed);
            }
        }
    }

    let entries: Vec<(&str, u32)> = word_set.into_iter().map(|w| (w, 1_u32)).collect();
    let words_trie = SafeDoubleArrayTrie::from_sorted_entries(&entries)?;

    Ok(UrduLexiconData {
        words_trie,
        words_space,
    })
}

/// Configuration options for [`UrduSegmenter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UrduOptions {
    /// When `true` (default), detaches `WORDS_SPACE` multi-word joins and stem-verified
    /// post-non-joiner unspaced function words in [`SegmentationGranularity::CliticSplit`] and
    /// [`SegmentationGranularity::MorphemeSplit`].
    pub split_unspaced_compounds: bool,
    /// Additional in-memory Urdu single words merged onto the active lexicon (`serializable = true`).
    pub extra_words: Vec<String>,
    /// Complete in-memory replacement Urdu single-word lexicon (`serializable = true`).
    pub replace_words: Option<Vec<String>>,
    /// Additional unspaced multi-word split mappings (`joined_key -> [part1, part2, ...]`,
    /// where `concat(parts) == joined_key`; `serializable = true`).
    pub extra_words_space: BTreeMap<String, Vec<String>>,
    /// External UTF-8 lexicon files (plain words or `key\tpart1 part2` lines) merged via
    /// [`BoundedResourceLoader`] (`serializable = false`).
    pub extra_dict_paths: Vec<PathBuf>,
    /// External UTF-8 lexicon file replacing the base lexicon via [`BoundedResourceLoader`]
    /// (`serializable = false`).
    pub replace_dict_path: Option<PathBuf>,
    /// Resource bounds enforced when loading external lexicon files.
    pub limits: SegmenterLimits,
}

impl Default for UrduOptions {
    fn default() -> Self {
        Self {
            split_unspaced_compounds: true,
            extra_words: Vec::new(),
            replace_words: None,
            extra_words_space: BTreeMap::new(),
            extra_dict_paths: Vec::new(),
            replace_dict_path: None,
            limits: SegmenterLimits::default(),
        }
    }
}

impl UrduOptions {
    /// Creates default [`UrduOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables or disables unspaced `WORDS_SPACE` and post-non-joiner function-word splitting.
    #[must_use]
    pub const fn with_split_unspaced_compounds(mut self, flag: bool) -> Self {
        self.split_unspaced_compounds = flag;
        self
    }

    /// Appends additional in-memory Urdu words onto the active lexicon.
    #[must_use]
    pub fn with_extra_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extra_words.extend(words.into_iter().map(Into::into));
        self
    }

    /// Replaces the base Urdu word lexicon with an explicit in-memory word collection.
    #[must_use]
    pub fn with_replace_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.replace_words = Some(words.into_iter().map(Into::into).collect());
        self
    }

    /// Inserts an explicit multi-word unspaced split rule (`key -> parts`).
    #[must_use]
    pub fn with_words_space_entry<K, I, S>(mut self, key: K, parts: I) -> Self
    where
        K: Into<String>,
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extra_words_space
            .insert(key.into(), parts.into_iter().map(Into::into).collect());
        self
    }

    /// Appends an external UTF-8 Urdu lexicon file path loaded via [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_extra_dict_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.extra_dict_paths.push(path.into());
        self
    }

    /// Replaces the base Urdu lexicon with an external UTF-8 file path loaded via
    /// [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_replace_dict_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.replace_dict_path = Some(path.into());
        self
    }

    /// Overrides [`SegmenterLimits`] applied during external file loading.
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns `true` when external filesystem lexicon paths are configured, making any wrapping
    /// [`SegmenterDocTokenizer`](crate::bridge::SegmenterDocTokenizer) non-serializable.
    #[must_use]
    pub fn uses_external_resources(&self) -> bool {
        !self.extra_dict_paths.is_empty() || self.replace_dict_path.is_some()
    }
}

/// Pure-Rust Urdu (`ur`) monotonic RTL normalizer and unspaced boundary-restoration segmenter.
#[derive(Debug, Clone)]
pub struct UrduSegmenter {
    split_unspaced_compounds: bool,
    normalizer: RtlCharNormalizer,
    scanner: WordPunctScanner,
    lexicon: Arc<UrduLexiconData>,
}

// 11 Urdu non-joining letters after which Nastaliq writers frequently omit ASCII spaces (`DQ-52`).
const fn is_urdu_non_joiner(ch: char) -> bool {
    matches!(
        ch,
        'ا' | 'آ' | 'د' | 'ڈ' | 'ذ' | 'ر' | 'ڑ' | 'ز' | 'ژ' | 'و' | 'ے'
    )
}

// 18 postpositions, auxiliaries, and conjunctions checked after Urdu non-joiners (`DQ-52`),
// ordered longest-first so `میں`/`ہیں`/`تھا`/`تھے`/`تھی`/`اور` match before shorter suffixes.
const URDU_UNSPACED_FUNCTION_WORDS: &[&str] = &[
    "میں", "ہیں", "تھا", "تھے", "تھی", "اور", "نے", "کو", "سے", "پر", "کا", "کے", "کی", "ہے", "گا",
    "گے", "گی", "کہ",
];

impl UrduSegmenter {
    /// Constructs an [`UrduSegmenter`] with default options and the bundled Urdu lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled.
    pub fn new() -> Result<Self> {
        Self::with_options(UrduOptions::new())
    }

    /// Constructs an [`UrduSegmenter`] from explicit [`UrduOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled and no custom or external
    /// Urdu lexicon is supplied, or [`SpacyError::InvalidInput`] if a `WORDS_SPACE` override does
    /// not concatenate back to its unspaced key.
    pub fn with_options(options: UrduOptions) -> Result<Self> {
        let normalizer = cached_ur_normalizer()?;
        let lexicon = resolve_urdu_lexicon(&options, &normalizer)?;
        let scanner = WordPunctScanner::with_config(WordPunctScannerConfig::new());
        Ok(Self {
            split_unspaced_compounds: options.split_unspaced_compounds,
            normalizer,
            scanner,
            lexicon,
        })
    }

    /// Returns `true` if `word` (already normalized) exists in the Urdu single-word lexicon.
    #[must_use]
    pub fn contains_word(&self, word: &str) -> bool {
        self.lexicon.words_trie.exact_match(word).is_some()
    }

    fn analyze_norm_word(&self, norm_line: &str, norm_span: Range<usize>) -> AnalyzedWord {
        let word = &norm_line[norm_span.clone()];

        if !self.split_unspaced_compounds {
            return AnalyzedWord::new(norm_span, "UR_WORD").with_lemma(word);
        }

        // 1. Registered `WORDS_SPACE` multi-word join (`کردیا` -> `کر` + `دیا`, `جارہاہے` -> `جا` + `رہا` + `ہے`).
        if let Some(parts) = self.lexicon.words_space.get(word)
            && parts.len() >= 2
        {
            let mut morphs = Vec::with_capacity(parts.len());
            let mut byte_cursor = norm_span.start;
            for (idx, part) in parts.iter().enumerate() {
                let p_end = byte_cursor + part.len();
                let role = if idx == 0 {
                    MorphemeRole::Stem
                } else {
                    MorphemeRole::Enclitic
                };
                morphs.push(
                    AnalyzedMorpheme::new(role, byte_cursor..p_end, "UR_WORDS_SPACE")
                        .with_lemma(part.as_ref()),
                );
                byte_cursor = p_end;
            }
            if byte_cursor == norm_span.end {
                return AnalyzedWord::new(norm_span, "UR_WORDS_SPACE")
                    .with_lemma(parts[0].as_ref())
                    .with_morphemes(morphs);
            }
        }

        // 2. Indivisible lexicon words (including oblique infinitives `ہونے`, `جانے`, `آنے` and pronouns `ہمیں`)
        if self.contains_word(word) {
            return AnalyzedWord::new(norm_span, "UR_LEX_WORD").with_lemma(word);
        }

        // 3. Stem-verified post-non-joiner unspaced postpositions, auxiliaries, and conjunctions
        //    (`لاہورمیں` -> `لاہور` + `میں`, `خدانے` -> `خدا` + `نے`, `اردوکا` -> `اردو` + `کا`).
        if let Some(part_slices) = self.try_split_post_non_joiner(word) {
            let mut morphs = Vec::with_capacity(part_slices.len());
            let mut byte_cursor = norm_span.start;
            for (idx, part) in part_slices.iter().enumerate() {
                let p_end = byte_cursor + part.len();
                let role = if idx == 0 {
                    MorphemeRole::Stem
                } else {
                    MorphemeRole::Enclitic
                };
                morphs.push(
                    AnalyzedMorpheme::new(role, byte_cursor..p_end, "UR_NONJOIN_SPLIT")
                        .with_lemma(*part),
                );
                byte_cursor = p_end;
            }
            if byte_cursor == norm_span.end {
                return AnalyzedWord::new(norm_span, "UR_NONJOIN_SPLIT")
                    .with_lemma(part_slices[0])
                    .with_morphemes(morphs);
            }
        }

        AnalyzedWord::new(norm_span, "UR_WORD").with_lemma(word)
    }

    fn try_split_post_non_joiner<'a>(&self, word: &'a str) -> Option<Vec<&'a str>> {
        // Support 1 or 2 chained trailing function words after non-joiners (e.g. `لاہورمیں` or `امریکاکاہے`).
        for &fw_last in URDU_UNSPACED_FUNCTION_WORDS {
            let Some(head1) = word.strip_suffix(fw_last) else {
                continue;
            };
            let Some(prev_ch1) = head1.chars().next_back() else {
                continue;
            };
            if !is_urdu_non_joiner(prev_ch1) {
                continue;
            }

            if head1.chars().count() >= 2
                && self.contains_word(head1)
                && !(fw_last == "نے" && self.is_verb_infinitive_stem(head1))
            {
                return Some(vec![head1, fw_last]);
            }

            // Try 2-level chain: `stem` + `fw_mid` + `fw_last` (e.g. `امریکا` + `کا` + `ہے`)
            for &fw_mid in URDU_UNSPACED_FUNCTION_WORDS {
                let Some(stem) = head1.strip_suffix(fw_mid) else {
                    continue;
                };
                let Some(prev_ch0) = stem.chars().next_back() else {
                    continue;
                };
                if is_urdu_non_joiner(prev_ch0)
                    && stem.chars().count() >= 2
                    && self.contains_word(stem)
                    && !(fw_mid == "نے" && self.is_verb_infinitive_stem(stem))
                {
                    return Some(vec![stem, fw_mid, fw_last]);
                }
            }
        }
        None
    }

    fn is_verb_infinitive_stem(&self, stem: &str) -> bool {
        let inf = format!("{stem}نا");
        self.contains_word(&inf)
    }
}

impl RawSegmenter for UrduSegmenter {
    fn lang_code(&self) -> &str {
        "ur"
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
        let orig_text = view.original();
        let norm_line = view.as_str();
        limits.validate_input_len(orig_text)?;
        if norm_line.is_empty() {
            return Ok(Vec::new());
        }

        let scanned = self.scanner.scan_line(norm_line);
        let mut orig_words: Vec<AnalyzedWord> = Vec::with_capacity(scanned.len());

        for tok in scanned {
            let norm_analyzed = match tok.kind {
                ScannedTokenKind::Exception(exc_idx) => self
                    .scanner
                    .expand_exception(norm_line, tok.span, exc_idx)?,
                ScannedTokenKind::Word => self.analyze_norm_word(norm_line, tok.span),
                ScannedTokenKind::Numeric => {
                    let slice = &norm_line[tok.span.clone()];
                    AnalyzedWord::new(tok.span, "UR_NUM").with_lemma(slice)
                }
                ScannedTokenKind::UrlOrEmail => {
                    let slice = &norm_line[tok.span.clone()];
                    AnalyzedWord::new(tok.span, "UR_URL").with_lemma(slice)
                }
                ScannedTokenKind::Punct | ScannedTokenKind::Symbol => {
                    let slice = &norm_line[tok.span.clone()];
                    AnalyzedWord::new(tok.span, "UR_PUNCT").with_lemma(slice)
                }
            };

            if let Some(projected) = project_ur_word_to_original(view, norm_analyzed)? {
                orig_words.push(projected);
            }
        }

        project_analyzed_words(orig_text, &orig_words, granularity)
    }
}

fn project_ur_word_to_original(
    view: &NormalizedView<'_>,
    mut word: AnalyzedWord,
) -> Result<Option<AnalyzedWord>> {
    if !view.is_modified() {
        return Ok(Some(word));
    }

    let orig_word_span = view.project_to_original(word.orig_span.clone())?;
    if orig_word_span.is_empty() {
        return Ok(None);
    }

    if word.morphemes.is_empty() {
        word.orig_span = orig_word_span;
        return Ok(Some(word));
    }

    let orig_text = view.original();
    let old_morphemes = std::mem::take(&mut word.morphemes);
    let mut projected_morphs = Vec::with_capacity(old_morphemes.len());
    let mut cursor = orig_word_span.start;
    let mut valid_partition = true;

    for mut m in old_morphemes {
        if m.orig_span.is_empty() {
            m.orig_span = cursor..cursor;
            projected_morphs.push(m);
            continue;
        }
        let proj = view.project_to_original(m.orig_span)?;
        if proj.is_empty()
            || proj.start != cursor
            || proj.end > orig_word_span.end
            || orig_text[proj.clone()].chars().any(char::is_whitespace)
        {
            valid_partition = false;
            break;
        }
        cursor = proj.end;
        m.orig_span = proj;
        projected_morphs.push(m);
    }

    word.orig_span = orig_word_span.clone();
    if valid_partition && cursor == orig_word_span.end {
        word.morphemes = projected_morphs;
    }
    Ok(Some(word))
}

fn resolve_urdu_lexicon(
    options: &UrduOptions,
    normalizer: &RtlCharNormalizer,
) -> Result<Arc<UrduLexiconData>> {
    #[cfg(feature = "bundled-dicts")]
    {
        let has_overrides = options.replace_words.is_some()
            || options.replace_dict_path.is_some()
            || !options.extra_words.is_empty()
            || !options.extra_words_space.is_empty()
            || !options.extra_dict_paths.is_empty();
        if !has_overrides {
            return bundled_urdu_lexicon();
        }
    }

    let loader = BoundedResourceLoader::new(options.limits);
    let mut word_set: BTreeSet<String> = BTreeSet::new();
    let mut words_space: BTreeMap<Box<str>, Box<[Box<str>]>> = BTreeMap::new();

    if let Some(ref rep_path) = options.replace_dict_path {
        load_urdu_dict_file(
            &loader,
            rep_path,
            normalizer,
            &mut word_set,
            &mut words_space,
        )?;
    } else if let Some(ref rep_words) = options.replace_words {
        for raw in rep_words {
            insert_normalized_ur_word(raw, normalizer, &mut word_set)?;
        }
    } else {
        #[cfg(feature = "bundled-dicts")]
        {
            let bundled = bundled_urdu_lexicon()?;
            words_space.clone_from(&bundled.words_space);
            let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_UR_WORDS_ZLIB)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                format: "utf8",
                message: format!("bundled Urdu dictionary is not valid UTF-8: {e}"),
            })?;
            let mut in_words = false;
            for line in text.lines() {
                let t = line.trim();
                match t {
                    "#WORDS" => in_words = true,
                    "#WORDS_SPACE" => in_words = false,
                    _ if in_words && !t.is_empty() => {
                        word_set.insert(String::from(t));
                    }
                    _ => {}
                }
            }
        }
        #[cfg(not(feature = "bundled-dicts"))]
        {
            if options.extra_words.is_empty()
                && options.extra_words_space.is_empty()
                && options.extra_dict_paths.is_empty()
            {
                return Err(SpacyError::Config(String::from(
                    "Urdu segmenter requires feature 'bundled-dicts' or explicit custom/external lexicon entries in UrduOptions",
                )));
            }
        }
    }

    for extra_path in &options.extra_dict_paths {
        load_urdu_dict_file(
            &loader,
            extra_path,
            normalizer,
            &mut word_set,
            &mut words_space,
        )?;
    }
    for w in &options.extra_words {
        insert_normalized_ur_word(w, normalizer, &mut word_set)?;
    }
    for (raw_key, raw_parts) in &options.extra_words_space {
        let norm_key = normalizer.normalize(raw_key.trim())?;
        let key_str = norm_key.as_str();
        let mut norm_parts = Vec::with_capacity(raw_parts.len());
        for p in raw_parts {
            let np = normalizer.normalize(p.trim())?;
            if !np.as_str().is_empty() {
                insert_normalized_ur_word(np.as_str(), normalizer, &mut word_set)?;
                norm_parts.push(Box::from(np.as_str()));
            }
        }
        let joined: String = norm_parts.iter().map(Box::as_ref).collect();
        if norm_parts.len() < 2 || joined != key_str {
            return Err(SpacyError::InvalidInput(format!(
                "UrduOptions::extra_words_space entry '{raw_key}' parts do not concatenate to normalized key '{key_str}'"
            )));
        }
        words_space.insert(Box::from(key_str), norm_parts.into_boxed_slice());
    }

    if word_set.is_empty() && words_space.is_empty() {
        return Err(SpacyError::Config(String::from(
            "Urdu lexicon must contain at least one non-empty entry",
        )));
    }

    if word_set.is_empty() {
        for parts in words_space.values() {
            for p in parts.iter() {
                word_set.insert(String::from(p.as_ref()));
            }
        }
    }

    let entries: Vec<(&str, u32)> = word_set.iter().map(|s| (s.as_str(), 1_u32)).collect();
    let words_trie = SafeDoubleArrayTrie::from_sorted_entries(&entries)?;

    Ok(Arc::new(UrduLexiconData {
        words_trie,
        words_space,
    }))
}

fn load_urdu_dict_file(
    loader: &BoundedResourceLoader,
    path: &Path,
    normalizer: &RtlCharNormalizer,
    word_set: &mut BTreeSet<String>,
    words_space: &mut BTreeMap<Box<str>, Box<[Box<str>]>>,
) -> Result<()> {
    let lines = loader.read_lines_from_file(path)?;
    for line in lines.iter() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, rhs)) = trimmed.split_once('\t') {
            let nk = normalizer.normalize(k.trim())?;
            let mut nparts = Vec::new();
            for p in rhs.split(' ') {
                let pt = p.trim();
                if !pt.is_empty() {
                    let np = normalizer.normalize(pt)?;
                    insert_normalized_ur_word(np.as_str(), normalizer, word_set)?;
                    nparts.push(Box::from(np.as_str()));
                }
            }
            let concat: String = nparts.iter().map(Box::as_ref).collect();
            if nparts.len() >= 2 && concat == nk.as_str() {
                words_space.insert(Box::from(nk.as_str()), nparts.into_boxed_slice());
            }
        } else {
            insert_normalized_ur_word(trimmed, normalizer, word_set)?;
        }
    }
    Ok(())
}

fn insert_normalized_ur_word(
    raw: &str,
    normalizer: &RtlCharNormalizer,
    word_set: &mut BTreeSet<String>,
) -> Result<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let norm = normalizer.normalize(trimmed)?;
    let s = norm.as_str().trim();
    if !s.is_empty() && !s.chars().any(char::is_whitespace) {
        word_set.insert(String::from(s));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urdu_segmenter_splits_digit_latin_words_space_and_non_joiners_without_space_injection() {
        let seg = UrduSegmenter::with_options(
            UrduOptions::new()
                .with_replace_words([
                    "فیصد",
                    "لاہور",
                    "خدا",
                    "اردو",
                    "آزاد",
                    "ہونے",
                    "ہونا",
                    "کھانا",
                ])
                .with_words_space_entry("کردیا", ["کر", "دیا"])
                .with_words_space_entry("جارہاہے", ["جا", "رہا", "ہے"]),
        )
        .unwrap();

        // Arabic Kaf (`ك`) & Yeh (`ي`) + diacritics in input test monotonic Stage 1 reverse projection.
        let raw = "20فیصد Aliyaنے كِرديا جارہاہے لاہورمیں خدانے اردوکا ہونے کھانے۔";
        let view = seg.normalize(raw).unwrap();
        assert!(view.is_modified());
        assert!(!view.as_str().contains('\u{0643}'));

        let spans = seg
            .segment_normalized(
                &view,
                SegmentationGranularity::CliticSplit,
                &SegmenterLimits::default(),
            )
            .unwrap();
        let tokens: Vec<&str> = spans.iter().map(|s| &raw[s.orig_span.clone()]).collect();
        let lemmas: Vec<&str> = spans
            .iter()
            .map(|s| s.lemma.as_deref().unwrap_or(""))
            .collect();

        assert_eq!(
            tokens,
            vec![
                "20",
                "فیصد",
                "Aliya",
                "نے",
                "كِر",
                "ديا",
                "جا",
                "رہا",
                "ہے",
                "لاہور",
                "میں",
                "خدا",
                "نے",
                "اردو",
                "کا",
                "ہونے",
                "کھانے",
                "۔",
            ]
        );
        assert_eq!(lemmas[4], "کر");
        assert_eq!(lemmas[5], "دیا");
        assert_eq!(lemmas[9], "لاہور");
        assert_eq!(lemmas[10], "میں");
        assert_eq!(lemmas[15], "ہونے");
        assert_eq!(lemmas[16], "کھانے");

        // In WordWithMorph, `كِرديا` and `لاہورمیں` stay whole surface words while recording sub_morphemes.
        let wwm = seg
            .segment_normalized(
                &view,
                SegmentationGranularity::WordWithMorph,
                &SegmenterLimits::default(),
            )
            .unwrap();
        let wwm_tokens: Vec<&str> = wwm.iter().map(|s| &raw[s.orig_span.clone()]).collect();
        assert!(wwm_tokens.contains(&"كِرديا"));
        assert!(wwm_tokens.contains(&"لاہورمیں"));
    }
}
