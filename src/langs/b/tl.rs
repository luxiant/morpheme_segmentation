//! Tagalog (`tl`) clean-room focus/aspect affix, infix, reduplication, and contraction segmenter.
//!
//! Combines a Wiktionary (`CC BY-SA 4.0`) unaffixed Tagalog root lexicon (`resources/tl_words.zlib`)
//! with deterministic clean-room Austronesian morphological stripping (focus/aspect prefixes,
//! `maN-`/`naN-`/`paN-` nasal assimilation, CV and hyphenated reduplication, discontinuous
//! `-um-`/`-in-` infixes, and `-han`/`-an`/`-hin`/`-in` suffixes with `d/r` and `u/o` restoration)
//! and `spaCy` v3.8.21 Tagalog contraction exceptions, stop words, and `like_num`.

use std::cmp::Ordering;
use std::collections::{BTreeSet, VecDeque};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "bundled-dicts")]
use std::sync::OnceLock;

use spacy_infra::error::{Result, SpacyError};

use crate::chunk::line_chunk_ranges;
use crate::engines::affix_fst::{
    AffixRuleMachine, AnalyzedMorpheme, AnalyzedWord, DEFAULT_MAX_AFFIX_BRANCH_CANDIDATES,
    DEFAULT_MAX_AFFIX_STRIP_DEPTH, MorphemeRole, ScannedTokenKind, StaticExceptionPiece,
    StaticWordException, WordPunctScanner, WordPunctScannerConfig, project_analyzed_words,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::b::tl_lex;
use crate::lexicon::{BoundedResourceLoader, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-3 — Preserve discontinuous Tagalog -um-/-in- infixes inside contiguous stem spans across all 3 granularities.
// DD:F-4 — Share immutable Tagalog root Double-Array Trie via OnceLock<Arc<_>> with bounded BFS search caps.
// DD:DQ-5 — Decompress CC BY-SA 4.0 Tagalog root lexicon (21,284 roots, <= 2 MiB) from bundled zlib bytes.
// DD:DQ-37 — Attribute CC BY-SA 4.0 Wiktionary Tagalog root vocabulary separately from Apache-2.0 Rust code.
// DD:DQ-47 — Scan newline chunks with WordPunctScanner and project AnalyzedWord across 3 granularities.
// DD:DQ-50 — Implement clean-room Tagalog focus/aspect prefixes, nasal assimilation, CV reduplication, infixes, and suffixes.
// DD:DQ-53 — Reject empty dictionary initialization without bundled-dicts via SpacyError::Config.

pub use tl_lex::{TL_STOP_WORDS, tl_like_num};

#[cfg(feature = "bundled-dicts")]
static BUNDLED_TL_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/tl_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_TL_TRIE: OnceLock<Arc<SafeDoubleArrayTrie>> = OnceLock::new();

#[cfg(feature = "bundled-dicts")]
fn bundled_tagalog_trie() -> Result<Arc<SafeDoubleArrayTrie>> {
    if let Some(existing) = BUNDLED_TL_TRIE.get() {
        return Ok(Arc::clone(existing));
    }

    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_TL_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;

    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Tagalog dictionary is not valid UTF-8: {e}"),
    })?;

    let mut entries: Vec<(&str, u32)> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            entries.push((trimmed, 1));
        }
    }

    let trie = Arc::new(SafeDoubleArrayTrie::from_sorted_entries(&entries)?);
    if BUNDLED_TL_TRIE.set(Arc::clone(&trie)).is_err()
        && let Some(raced) = BUNDLED_TL_TRIE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(trie)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_tagalog_root_set() -> Result<BTreeSet<String>> {
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_TL_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Tagalog dictionary is not valid UTF-8: {e}"),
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

/// Configuration options for [`TagalogAffixSegmenter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagalogAffixOptions {
    /// Additional root stems merged onto the active base lexicon (`serializable = true`).
    pub extra_roots: Vec<String>,
    /// Root stems removed from the active base lexicon (`serializable = true`).
    pub exclude_roots: Vec<String>,
    /// Complete in-memory replacement root lexicon (`serializable = true`).
    pub replace_roots: Option<Vec<String>>,
    /// External UTF-8 root dictionary files merged via [`BoundedResourceLoader`] (`serializable = false`).
    pub extra_dict_paths: Vec<PathBuf>,
    /// External UTF-8 root dictionary file replacing the base lexicon via [`BoundedResourceLoader`]
    /// (`serializable = false`).
    pub replace_dict_path: Option<PathBuf>,
    /// Maximum sequential affix-stripping depth per word (default `6`).
    pub max_strip_depth: usize,
    /// Maximum candidate branches explored per word (default `64`).
    pub max_branch_candidates: usize,
    /// Resource bounds enforced when loading external dictionary files.
    pub limits: SegmenterLimits,
}

impl Default for TagalogAffixOptions {
    fn default() -> Self {
        Self {
            extra_roots: Vec::new(),
            exclude_roots: Vec::new(),
            replace_roots: None,
            extra_dict_paths: Vec::new(),
            replace_dict_path: None,
            max_strip_depth: DEFAULT_MAX_AFFIX_STRIP_DEPTH,
            max_branch_candidates: DEFAULT_MAX_AFFIX_BRANCH_CANDIDATES,
            limits: SegmenterLimits::default(),
        }
    }
}

impl TagalogAffixOptions {
    /// Creates default [`TagalogAffixOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends additional in-memory root stems onto the active lexicon.
    #[must_use]
    pub fn with_extra_roots<I, S>(mut self, roots: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extra_roots.extend(roots.into_iter().map(Into::into));
        self
    }

    /// Excludes specific root stems from the active lexicon.
    #[must_use]
    pub fn with_exclude_roots<I, S>(mut self, roots: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.exclude_roots.extend(roots.into_iter().map(Into::into));
        self
    }

    /// Replaces the base root lexicon with an explicit in-memory collection.
    #[must_use]
    pub fn with_replace_roots<I, S>(mut self, roots: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.replace_roots = Some(roots.into_iter().map(Into::into).collect());
        self
    }

    /// Appends an external UTF-8 root dictionary file path loaded via [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_extra_dict_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.extra_dict_paths.push(path.into());
        self
    }

    /// Replaces the base root lexicon with an external UTF-8 dictionary file path.
    #[must_use]
    pub fn with_replace_dict_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.replace_dict_path = Some(path.into());
        self
    }

    /// Overrides the maximum sequential affix-stripping depth.
    #[must_use]
    pub const fn with_max_strip_depth(mut self, max_strip_depth: usize) -> Self {
        self.max_strip_depth = max_strip_depth;
        self
    }

    /// Overrides the maximum candidate branches explored per word.
    #[must_use]
    pub const fn with_max_branch_candidates(mut self, max_branch_candidates: usize) -> Self {
        self.max_branch_candidates = max_branch_candidates;
        self
    }

    /// Overrides [`SegmenterLimits`] applied when loading external dictionary files.
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns `true` when external filesystem dictionary paths are configured, making any
    /// wrapping [`SegmenterDocTokenizer`](crate::bridge::SegmenterDocTokenizer) non-serializable.
    #[must_use]
    pub fn uses_external_resources(&self) -> bool {
        !self.extra_dict_paths.is_empty() || self.replace_dict_path.is_some()
    }
}

// 9 spaCy Tagalog contraction exceptions (`spacy/lang/tl/tokenizer_exceptions.py`)
const TL_EXC_TAYOY: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("tayo", MorphemeRole::Stem).with_lemma("tayo"),
    StaticExceptionPiece::new("'y", MorphemeRole::Enclitic)
        .with_norm("ay")
        .with_lemma("ay"),
];
const TL_EXC_ISAY: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("isa", MorphemeRole::Stem).with_lemma("isa"),
    StaticExceptionPiece::new("'y", MorphemeRole::Enclitic)
        .with_norm("ay")
        .with_lemma("ay"),
];
const TL_EXC_BAYAY: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("baya", MorphemeRole::Stem).with_lemma("baya"),
    StaticExceptionPiece::new("'y", MorphemeRole::Enclitic)
        .with_norm("ay")
        .with_lemma("ay"),
];
const TL_EXC_SAYO: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("sa", MorphemeRole::Stem).with_lemma("sa"),
    StaticExceptionPiece::new("'yo", MorphemeRole::Enclitic)
        .with_norm("iyo")
        .with_lemma("iyo"),
];
const TL_EXC_ANONG: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("ano", MorphemeRole::Stem).with_lemma("ano"),
    StaticExceptionPiece::new("'ng", MorphemeRole::Enclitic)
        .with_norm("ang")
        .with_lemma("ang"),
];
const TL_EXC_SIYAY: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("siya", MorphemeRole::Stem).with_lemma("siya"),
    StaticExceptionPiece::new("'y", MorphemeRole::Enclitic)
        .with_norm("ay")
        .with_lemma("ay"),
];
const TL_EXC_NAWAY: &[StaticExceptionPiece] = &[
    StaticExceptionPiece::new("nawa", MorphemeRole::Stem).with_lemma("nawa"),
    StaticExceptionPiece::new("'y", MorphemeRole::Enclitic)
        .with_norm("ay")
        .with_lemma("ay"),
];
const TL_EXC_PAPANO: &[StaticExceptionPiece] =
    &[StaticExceptionPiece::new("papa'no", MorphemeRole::Stem)
        .with_norm("papaano")
        .with_lemma("papaano")];
const TL_EXC_DI: &[StaticExceptionPiece] = &[StaticExceptionPiece::new("'di", MorphemeRole::Stem)
    .with_norm("hindi")
    .with_lemma("hindi")];

const TL_STATIC_EXCEPTIONS: &[StaticWordException] = &[
    StaticWordException::unit("tayo'y", TL_EXC_TAYOY, true, "TL_CONTRACTION"),
    StaticWordException::unit("isa'y", TL_EXC_ISAY, true, "TL_CONTRACTION"),
    StaticWordException::unit("baya'y", TL_EXC_BAYAY, true, "TL_CONTRACTION"),
    StaticWordException::unit("sa'yo", TL_EXC_SAYO, true, "TL_CONTRACTION"),
    StaticWordException::unit("ano'ng", TL_EXC_ANONG, true, "TL_CONTRACTION"),
    StaticWordException::unit("siya'y", TL_EXC_SIYAY, true, "TL_CONTRACTION"),
    StaticWordException::unit("nawa'y", TL_EXC_NAWAY, true, "TL_CONTRACTION"),
    StaticWordException::unit("papa'no", TL_EXC_PAPANO, true, "TL_CONTRACTION"),
    StaticWordException::unit("'di", TL_EXC_DI, true, "TL_CONTRACTION"),
];

static TL_SCANNER: std::sync::OnceLock<WordPunctScanner> = std::sync::OnceLock::new();

fn cached_tagalog_scanner() -> Result<WordPunctScanner> {
    if let Some(existing) = TL_SCANNER.get() {
        return Ok(existing.clone());
    }
    let built = WordPunctScanner::with_exceptions(
        WordPunctScannerConfig::new(),
        TL_STATIC_EXCEPTIONS.to_vec(),
    )?;
    if TL_SCANNER.set(built.clone()).is_err()
        && let Some(raced) = TL_SCANNER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

/// Clean-room Tagalog (`tl`) affix, infix, reduplication, and clitic-contraction segmenter.
#[derive(Debug, Clone)]
pub struct TagalogAffixSegmenter {
    scanner: WordPunctScanner,
    rule_machine: AffixRuleMachine,
}

impl TagalogAffixSegmenter {
    /// Constructs a [`TagalogAffixSegmenter`] with default options and the bundled root lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled.
    pub fn new() -> Result<Self> {
        Self::with_options(TagalogAffixOptions::new())
    }

    /// Constructs a [`TagalogAffixSegmenter`] from explicit [`TagalogAffixOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled and no custom or external
    /// root lexicon is supplied.
    pub fn with_options(options: TagalogAffixOptions) -> Result<Self> {
        let trie = resolve_tagalog_trie(&options)?;
        let rule_machine = AffixRuleMachine::from_trie("tl", Vec::new(), (*trie).clone())
            .with_max_strip_depth(options.max_strip_depth)
            .with_max_branch_candidates(options.max_branch_candidates);
        let scanner = cached_tagalog_scanner()?;
        Ok(Self {
            scanner,
            rule_machine,
        })
    }

    /// Borrows the underlying [`AffixRuleMachine`] holding the Tagalog root trie and search bounds.
    #[must_use]
    pub const fn rule_machine(&self) -> &AffixRuleMachine {
        &self.rule_machine
    }

    /// Returns `true` if `candidate` (already lowercased) exists in the Tagalog root lexicon.
    #[must_use]
    pub fn contains_root(&self, candidate: &str) -> bool {
        self.rule_machine.contains_root(candidate)
    }

    /// Extracts the dictionary-verified Tagalog root (`lemma`) of `word`, returning the lowercased
    /// surface form when no valid derivation reaches a known root within bounded search limits.
    #[must_use]
    pub fn analyze_root(&self, word: &str) -> String {
        let lower = word.to_lowercase();
        self.search_best_derivation(&lower)
            .map_or(lower, |d| d.root)
    }

    fn search_best_derivation(&self, lower: &str) -> Option<TagalogDerivation> {
        if lower.is_empty() {
            return None;
        }
        if self.contains_root(lower) {
            return Some(TagalogDerivation {
                root: String::from(lower),
                steps: Vec::new(),
            });
        }
        if lower.len() <= 3
            || self.rule_machine.max_strip_depth() == 0
            || self.rule_machine.max_branch_candidates() == 0
            || !lower.bytes().all(|b| b.is_ascii_lowercase() || b == b'-')
        {
            return None;
        }

        let max_depth = self.rule_machine.max_strip_depth();
        let max_branches = self.rule_machine.max_branch_candidates();

        let mut queue: VecDeque<(String, Vec<TagalogStep>)> = VecDeque::new();
        let mut visited: BTreeSet<(usize, String)> = BTreeSet::new();
        visited.insert((0, String::from(lower)));
        queue.push_back((String::from(lower), Vec::new()));

        let mut found: Vec<(usize, TagalogDerivation)> = Vec::new();
        let mut disc = 0usize;
        let mut branches = 0usize;

        'bfs: while let Some((curr, steps)) = queue.pop_front() {
            if steps.len() >= max_depth {
                continue;
            }
            let next_depth = steps.len() + 1;
            let mut next_candidates: Vec<(String, TagalogStep)> = Vec::new();
            expand_tagalog_steps(&curr, &mut next_candidates);

            for (cand_form, step) in next_candidates {
                if cand_form.chars().count() < 3 || cand_form == curr {
                    continue;
                }
                if !visited.insert((next_depth, cand_form.clone())) {
                    continue;
                }
                branches += 1;
                let mut next_steps = Vec::with_capacity(next_depth);
                next_steps.extend_from_slice(&steps);
                next_steps.push(step);

                if self.contains_root(&cand_form) {
                    found.push((
                        disc,
                        TagalogDerivation {
                            root: cand_form.clone(),
                            steps: next_steps.clone(),
                        },
                    ));
                    disc += 1;
                }
                if next_depth < max_depth {
                    queue.push_back((cand_form, next_steps));
                }
                if branches >= max_branches {
                    break 'bfs;
                }
            }
        }

        found.sort_by(|(ia, a), (ib, b)| compare_tl_derivations(a, b).then_with(|| ia.cmp(ib)));
        found.into_iter().next().map(|(_, d)| d)
    }

    fn analyze_word_token(&self, line: &str, span: Range<usize>, out: &mut Vec<AnalyzedWord>) {
        let raw = &line[span.clone()];
        let lower = raw.to_lowercase();

        if raw.len() != lower.len() || !raw.is_ascii() {
            out.push(AnalyzedWord::new(span, "TL_WORD").with_lemma(lower));
            return;
        }

        if let Some(deriv) = self.search_best_derivation(&lower) {
            out.push(project_tl_derivation_to_word(span, deriv));
            return;
        }

        // If hyphenated and neither a recognized prefix-hyphen nor a reduplication ("Quezon-Manila"),
        // split around '-' into sub-words.
        if raw.contains('-') {
            let mut cursor = 0usize;
            for (idx, ch) in raw.char_indices() {
                if ch == '-' {
                    if cursor < idx {
                        let sub_span = (span.start + cursor)..(span.start + idx);
                        let sub_raw = &raw[cursor..idx];
                        let sub_lem = self.analyze_root(sub_raw);
                        out.push(AnalyzedWord::new(sub_span, "TL_SUBWORD").with_lemma(sub_lem));
                    }
                    let h_span = (span.start + idx)..(span.start + idx + 1);
                    out.push(AnalyzedWord::new(h_span, "TL_HYPHEN").with_lemma("-"));
                    cursor = idx + 1;
                }
            }
            if cursor < raw.len() {
                let sub_span = (span.start + cursor)..span.end;
                let sub_raw = &raw[cursor..];
                let sub_lem = self.analyze_root(sub_raw);
                out.push(AnalyzedWord::new(sub_span, "TL_SUBWORD").with_lemma(sub_lem));
            }
            return;
        }

        out.push(AnalyzedWord::new(span, "TL_OOV").with_lemma(lower));
    }
}

impl RawSegmenter for TagalogAffixSegmenter {
    fn lang_code(&self) -> &str {
        "tl"
    }

    fn default_granularity(&self) -> SegmentationGranularity {
        SegmentationGranularity::CliticSplit
    }

    fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
        line_chunk_ranges(text)
    }

    fn segment_normalized(
        &self,
        view: &NormalizedView<'_>,
        granularity: SegmentationGranularity,
        limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>> {
        let line = view.as_str();
        limits.validate_input_len(line)?;
        if line.is_empty() {
            return Ok(Vec::new());
        }

        let scanned = self.scanner.scan_line(line);
        let mut words: Vec<AnalyzedWord> = Vec::with_capacity(scanned.len());

        for tok in scanned {
            match tok.kind {
                ScannedTokenKind::Exception(exc_idx) => {
                    let mut exc_word =
                        self.scanner
                            .expand_exception(line, tok.span.clone(), exc_idx)?;
                    if exc_word.lemma.is_none() {
                        let fallback = exc_word
                            .norm_form
                            .clone()
                            .unwrap_or_else(|| Box::from(line[tok.span].to_lowercase()));
                        exc_word.lemma = Some(fallback);
                    }
                    words.push(exc_word);
                }
                ScannedTokenKind::Word => {
                    self.analyze_word_token(line, tok.span, &mut words);
                }
                ScannedTokenKind::Numeric => {
                    let slice = &line[tok.span.clone()];
                    words.push(AnalyzedWord::new(tok.span, "TL_NUM").with_lemma(slice));
                }
                ScannedTokenKind::UrlOrEmail => {
                    let slice = &line[tok.span.clone()];
                    words.push(AnalyzedWord::new(tok.span, "TL_URL").with_lemma(slice));
                }
                ScannedTokenKind::Punct | ScannedTokenKind::Symbol => {
                    let slice = &line[tok.span.clone()];
                    words.push(AnalyzedWord::new(tok.span, "TL_PUNCT").with_lemma(slice));
                }
            }
        }

        project_analyzed_words(line, &words, granularity)
    }
}

fn resolve_tagalog_trie(options: &TagalogAffixOptions) -> Result<Arc<SafeDoubleArrayTrie>> {
    #[cfg(feature = "bundled-dicts")]
    {
        let has_overrides = options.replace_roots.is_some()
            || options.replace_dict_path.is_some()
            || !options.extra_roots.is_empty()
            || !options.exclude_roots.is_empty()
            || !options.extra_dict_paths.is_empty();
        if !has_overrides {
            return bundled_tagalog_trie();
        }
    }

    let loader = BoundedResourceLoader::new(options.limits);
    let mut root_set: BTreeSet<String> = if let Some(ref rep_path) = options.replace_dict_path {
        let lines = loader.read_lines_from_file(rep_path)?;
        collect_clean_tl_roots(lines.iter().map(Box::as_ref))
    } else if let Some(ref rep_words) = options.replace_roots {
        collect_clean_tl_roots(rep_words.iter().map(String::as_str))
    } else {
        #[cfg(feature = "bundled-dicts")]
        {
            bundled_tagalog_root_set()?
        }
        #[cfg(not(feature = "bundled-dicts"))]
        {
            if options.extra_roots.is_empty() && options.extra_dict_paths.is_empty() {
                return Err(SpacyError::Config(String::from(
                    "Tagalog segmenter requires feature 'bundled-dicts' or explicit custom/external roots in TagalogAffixOptions",
                )));
            }
            BTreeSet::new()
        }
    };

    for extra_path in &options.extra_dict_paths {
        let lines = loader.read_lines_from_file(extra_path)?;
        root_set.extend(collect_clean_tl_roots(lines.iter().map(Box::as_ref)));
    }
    for w in &options.extra_roots {
        let cleaned = w.trim().to_lowercase();
        if !cleaned.is_empty() {
            root_set.insert(cleaned);
        }
    }
    for ex in &options.exclude_roots {
        let cleaned = ex.trim().to_lowercase();
        root_set.remove(&cleaned);
    }

    if root_set.is_empty() {
        return Err(SpacyError::Config(String::from(
            "Tagalog root dictionary must contain at least one non-empty entry",
        )));
    }

    let entries: Vec<(&str, u32)> = root_set.iter().map(|s| (s.as_str(), 1_u32)).collect();
    Ok(Arc::new(SafeDoubleArrayTrie::from_sorted_entries(
        &entries,
    )?))
}

fn collect_clean_tl_roots<'a>(iter: impl IntoIterator<Item = &'a str>) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for item in iter {
        let cleaned = item.trim().to_lowercase();
        if !cleaned.is_empty() && !cleaned.chars().any(char::is_whitespace) {
            set.insert(cleaned);
        }
    }
    set
}

// ---------------------------------------------------------------------------
// Clean-Room Tagalog Morphological Rules & Byte-Span Projector
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TagalogStepKind {
    Prefix {
        surface_len: usize,
        has_synthetic_lead: bool,
    },
    Suffix {
        surface_len: usize,
    },
    Infix {
        onset_len: usize,
        infix_len: usize,
        infix_str: &'static str,
    },
    RedupPrefix {
        surface_len: usize,
    },
    HyphenRedup {
        lhs_plus_hyphen_len: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TagalogStep {
    kind: TagalogStepKind,
    rule_tag: &'static str,
}

#[derive(Debug, Clone)]
struct TagalogDerivation {
    root: String,
    steps: Vec<TagalogStep>,
}

fn compare_tl_derivations(a: &TagalogDerivation, b: &TagalogDerivation) -> Ordering {
    a.steps
        .len()
        .cmp(&b.steps.len())
        .then_with(|| b.root.len().cmp(&a.root.len()))
        .then_with(|| a.root.cmp(&b.root))
}

const fn is_tl_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

const fn is_tl_consonant(b: u8) -> bool {
    b.is_ascii_lowercase() && !is_tl_vowel(b)
}

const TL_PLAIN_PREFIXES: &[(&str, &'static str)] = &[
    ("pinag-", "TL_PRE_PINAG"),
    ("pinaka", "TL_PRE_PINAKA"),
    ("pinag", "TL_PRE_PINAG"),
    ("pina-", "TL_PRE_PINA"),
    ("pina", "TL_PRE_PINA"),
    ("ipag-", "TL_PRE_IPAG"),
    ("ipag", "TL_PRE_IPAG"),
    ("ipa-", "TL_PRE_IPA"),
    ("ipa", "TL_PRE_IPA"),
    ("ika-", "TL_PRE_IKA"),
    ("ika", "TL_PRE_IKA"),
    ("pag-", "TL_PRE_PAG"),
    ("pag", "TL_PRE_PAG"),
    ("mag-", "TL_PRE_MAG"),
    ("mag", "TL_PRE_MAG"),
    ("nag-", "TL_PRE_NAG"),
    ("nag", "TL_PRE_NAG"),
    ("maka-", "TL_PRE_MAKA"),
    ("maka", "TL_PRE_MAKA"),
    ("naka-", "TL_PRE_NAKA"),
    ("naka", "TL_PRE_NAKA"),
    ("paka-", "TL_PRE_PAKA"),
    ("paka", "TL_PRE_PAKA"),
    ("ma-", "TL_PRE_MA"),
    ("ma", "TL_PRE_MA"),
    ("na-", "TL_PRE_NA"),
    ("na", "TL_PRE_NA"),
    ("pa-", "TL_PRE_PA"),
    ("pa", "TL_PRE_PA"),
    ("ka-", "TL_PRE_KA"),
    ("ka", "TL_PRE_KA"),
    ("i-", "TL_PRE_I"),
    ("i", "TL_PRE_I"),
    ("um-", "TL_PRE_UM"),
    ("um", "TL_PRE_UM"),
    ("in-", "TL_PRE_IN"),
    ("in", "TL_PRE_IN"),
];

const TL_NASAL_PREFIXES: &[(&str, &[char], &'static str)] = &[
    ("mang-", &[], "TL_NASAL_MANG"),
    ("nang-", &[], "TL_NASAL_NANG"),
    ("pang-", &[], "TL_NASAL_PANG"),
    ("mang", &['k'], "TL_NASAL_MANG"),
    ("nang", &['k'], "TL_NASAL_NANG"),
    ("pang", &['k'], "TL_NASAL_PANG"),
    ("mam", &['p', 'b'], "TL_NASAL_MAM"),
    ("nam", &['p', 'b'], "TL_NASAL_NAM"),
    ("pam", &['p', 'b'], "TL_NASAL_PAM"),
    ("man", &['t', 's', 'd'], "TL_NASAL_MAN"),
    ("nan", &['t', 's', 'd'], "TL_NASAL_NAN"),
    ("pan", &['t', 's', 'd'], "TL_NASAL_PAN"),
];

fn expand_tagalog_steps(curr: &str, out: &mut Vec<(String, TagalogStep)>) {
    // 1. Hyphenated full or linker reduplication: "araw-araw", "iba-iba"
    if let Some((lhs, rhs)) = curr.split_once('-')
        && !lhs.is_empty()
        && !rhs.is_empty()
        && !rhs.contains('-')
    {
        let lhs_base = lhs.strip_suffix("ng").unwrap_or(lhs);
        if lhs == rhs || lhs_base == rhs {
            out.push((
                String::from(rhs),
                TagalogStep {
                    kind: TagalogStepKind::HyphenRedup {
                        lhs_plus_hyphen_len: lhs.len() + 1,
                    },
                    rule_tag: "TL_HYPHEN_REDUP",
                },
            ));
        }
    }

    // 2. Nasal assimilation prefixes (`maN-`, `naN-`, `paN-`, including assimilated CV reduplication
    //    such as `mamimili` -> `mam` + `i` + `mili` -> `pili`/`bili`, `manunulat` -> `sulat`, `mangunguha` -> `kuha`)
    for &(pre, restores, tag) in TL_NASAL_PREFIXES {
        if let Some(rest) = curr.strip_prefix(pre)
            && rest.len() >= 3
        {
            out.push((
                String::from(rest),
                TagalogStep {
                    kind: TagalogStepKind::Prefix {
                        surface_len: pre.len(),
                        has_synthetic_lead: false,
                    },
                    rule_tag: tag,
                },
            ));
            for &ch in restores {
                let mut restored = String::with_capacity(1 + rest.len());
                restored.push(ch);
                restored.push_str(rest);
                out.push((
                    restored,
                    TagalogStep {
                        kind: TagalogStepKind::Prefix {
                            surface_len: pre.len(),
                            has_synthetic_lead: true,
                        },
                        rule_tag: tag,
                    },
                ));
            }

            // Assimilated nasal + V + nasal reduplication: e.g. `mam` + `i` + `m` + `ili` -> `pili`/`bili`
            // or `man` + `u` + `n` + `ulat` -> `sulat`, `mang` + `u` + `ng` + `uha` -> `kuha`.
            let rb = rest.as_bytes();
            if pre.ends_with("ng")
                && rb.len() >= 6
                && is_tl_vowel(rb[0])
                && &rb[1..3] == b"ng"
                && rb[3] == rb[0]
            {
                let stem_tail = &rest[3..];
                for &ch in restores {
                    out.push((
                        format!("{ch}{stem_tail}"),
                        TagalogStep {
                            kind: TagalogStepKind::Prefix {
                                surface_len: pre.len() + 3,
                                has_synthetic_lead: true,
                            },
                            rule_tag: tag,
                        },
                    ));
                }
            } else if (pre.ends_with('m') || pre.ends_with('n'))
                && rb.len() >= 5
                && is_tl_vowel(rb[0])
                && rb[1] == pre.as_bytes()[pre.len() - 1]
                && rb[2] == rb[0]
            {
                let stem_tail = &rest[2..];
                for &ch in restores {
                    out.push((
                        format!("{ch}{stem_tail}"),
                        TagalogStep {
                            kind: TagalogStepKind::Prefix {
                                surface_len: pre.len() + 2,
                                has_synthetic_lead: true,
                            },
                            rule_tag: tag,
                        },
                    ));
                }
            }
        }
    }

    // 3. Focus and aspect prefixes (`pinag-`, `pina-`, `ipag-`, `ipa-`, `ika-`, `pag-`, `mag-`, `nag-`, `ma-`, `na-`, `pa-`, `ka-`, `i-`, `um-`, `in-`)
    for &(pre, tag) in TL_PLAIN_PREFIXES {
        if let Some(rest) = curr.strip_prefix(pre)
            && rest.len() >= 3
        {
            out.push((
                String::from(rest),
                TagalogStep {
                    kind: TagalogStepKind::Prefix {
                        surface_len: pre.len(),
                        has_synthetic_lead: false,
                    },
                    rule_tag: tag,
                },
            ));
        }
    }

    // 4. Discontinuous infixes `-um-` and `-in-` after 1-consonant or 2-consonant (`ng`, `ts`, `tr`, `pr`, `pl`, `kr`, `kl`, `br`, `bl`, `gr`, `dr`) onset
    let b = curr.as_bytes();
    for onset_len in [2usize, 1usize] {
        if b.len() >= onset_len + 4 {
            let valid_onset = if onset_len == 1 {
                is_tl_consonant(b[0])
            } else {
                matches!(
                    &b[0..2],
                    b"ng"
                        | b"ts"
                        | b"tr"
                        | b"pr"
                        | b"pl"
                        | b"kr"
                        | b"kl"
                        | b"br"
                        | b"bl"
                        | b"gr"
                        | b"gl"
                        | b"dr"
                        | b"sw"
                        | b"kw"
                )
            };
            if valid_onset {
                for &(inf_bytes, inf_str, tag) in
                    &[(b"um", "um", "TL_INFIX_UM"), (b"in", "in", "TL_INFIX_IN")]
                {
                    if &b[onset_len..(onset_len + 2)] == inf_bytes && is_tl_vowel(b[onset_len + 2])
                    {
                        let mut stem = String::with_capacity(curr.len() - 2);
                        stem.push_str(&curr[..onset_len]);
                        stem.push_str(&curr[(onset_len + 2)..]);
                        out.push((
                            stem,
                            TagalogStep {
                                kind: TagalogStepKind::Infix {
                                    onset_len,
                                    infix_len: 2,
                                    infix_str: inf_str,
                                },
                                rule_tag: tag,
                            },
                        ));
                    }
                }
            }
        }
    }

    // 5. First-syllable V / CV / C1C2V partial reduplication (`aalis` -> `alis`, `bibili` -> `bili`, `ngingiti` -> `ngiti`)
    if b.len() >= 4 && is_tl_vowel(b[0]) && b[0] == b[1] {
        out.push((
            String::from(&curr[1..]),
            TagalogStep {
                kind: TagalogStepKind::RedupPrefix { surface_len: 1 },
                rule_tag: "TL_V_REDUP",
            },
        ));
    }
    if b.len() >= 5 && is_tl_consonant(b[0]) && is_tl_vowel(b[1]) && b[2] == b[0] && b[3] == b[1] {
        out.push((
            String::from(&curr[2..]),
            TagalogStep {
                kind: TagalogStepKind::RedupPrefix { surface_len: 2 },
                rule_tag: "TL_CV_REDUP",
            },
        ));
    }
    if b.len() >= 7 && &b[0..2] == b"ng" && is_tl_vowel(b[2]) && &b[3..5] == b"ng" && b[5] == b[2] {
        out.push((
            String::from(&curr[3..]),
            TagalogStep {
                kind: TagalogStepKind::RedupPrefix { surface_len: 3 },
                rule_tag: "TL_CCV_REDUP",
            },
        ));
    }

    // 6. Focus suffixes (`-han`, `-an`, `-hin`, `-in`) with `u -> o` and `r -> d` phonological restoration
    for &(suf, tag) in &[
        ("han", "TL_SUF_HAN"),
        ("hin", "TL_SUF_HIN"),
        ("an", "TL_SUF_AN"),
        ("in", "TL_SUF_IN"),
    ] {
        if let Some(base) = curr.strip_suffix(suf)
            && base.len() >= 3
        {
            let step = TagalogStep {
                kind: TagalogStepKind::Suffix {
                    surface_len: suf.len(),
                },
                rule_tag: tag,
            };
            out.push((String::from(base), step));

            if let Some(u_to_o) = restore_last_syllable_u_to_o(base) {
                out.push((u_to_o.clone(), step));
                if let Some(rd_both) = restore_stem_final_r_to_d(&u_to_o) {
                    out.push((rd_both, step));
                }
            }
            if let Some(r_to_d) = restore_stem_final_r_to_d(base) {
                out.push((r_to_d, step));
            }
        }
    }
}

fn restore_last_syllable_u_to_o(stem: &str) -> Option<String> {
    let bytes = stem.as_bytes();
    let u_pos = bytes.iter().rposition(|&b| b == b'u')?;
    // Only restore `u -> o` when `u` sits in the final syllable (at most 2 trailing consonants, no later vowel).
    if bytes[(u_pos + 1)..].iter().all(|&b| is_tl_consonant(b)) && bytes.len() - u_pos - 1 <= 2 {
        let mut out = String::from(stem);
        out.replace_range(u_pos..(u_pos + 1), "o");
        Some(out)
    } else {
        None
    }
}

fn restore_stem_final_r_to_d(stem: &str) -> Option<String> {
    if let Some(head) = stem.strip_suffix('r') {
        return Some(format!("{head}d"));
    }
    None
}

fn project_tl_derivation_to_word(span: Range<usize>, deriv: TagalogDerivation) -> AnalyzedWord {
    if deriv.steps.is_empty() {
        return AnalyzedWord::new(span, "TL_ROOT").with_lemma(deriv.root);
    }

    let mut left = span.start;
    let mut right = span.end;
    let mut left_morphs: Vec<AnalyzedMorpheme> = Vec::new();
    let mut right_morphs_rev: Vec<AnalyzedMorpheme> = Vec::new();
    let mut active_infix: Option<(Range<usize>, Range<usize>, &'static str, &'static str)> = None;
    let mut synthetic_head = false;

    for step in &deriv.steps {
        match step.kind {
            TagalogStepKind::Suffix { surface_len } => {
                if right.saturating_sub(surface_len) <= left {
                    return AnalyzedWord::new(span, "TL_DERIVED").with_lemma(deriv.root);
                }
                let s_start = right - surface_len;
                right_morphs_rev.push(AnalyzedMorpheme::new(
                    MorphemeRole::Suffix,
                    s_start..right,
                    step.rule_tag,
                ));
                right = s_start;
            }
            TagalogStepKind::Prefix {
                surface_len,
                has_synthetic_lead,
            } => {
                if synthetic_head || active_infix.is_some() || left + surface_len >= right {
                    break;
                }
                let p_end = left + surface_len;
                left_morphs.push(AnalyzedMorpheme::new(
                    MorphemeRole::Prefix,
                    left..p_end,
                    step.rule_tag,
                ));
                left = p_end;
                if has_synthetic_lead {
                    synthetic_head = true;
                }
            }
            TagalogStepKind::RedupPrefix { surface_len } => {
                if synthetic_head || active_infix.is_some() || left + surface_len >= right {
                    break;
                }
                let r_end = left + surface_len;
                left_morphs.push(AnalyzedMorpheme::new(
                    MorphemeRole::Redup,
                    left..r_end,
                    step.rule_tag,
                ));
                left = r_end;
            }
            TagalogStepKind::HyphenRedup {
                lhs_plus_hyphen_len,
            } => {
                if synthetic_head || active_infix.is_some() || left + lhs_plus_hyphen_len >= right {
                    break;
                }
                let r_end = left + lhs_plus_hyphen_len;
                left_morphs.push(AnalyzedMorpheme::new(
                    MorphemeRole::Redup,
                    left..r_end,
                    step.rule_tag,
                ));
                left = r_end;
            }
            TagalogStepKind::Infix {
                onset_len,
                infix_len,
                infix_str,
            } => {
                if synthetic_head || active_infix.is_some() || left + onset_len + infix_len >= right
                {
                    break;
                }
                let c_range = left..(left + onset_len);
                let inf_range = (left + onset_len)..(left + onset_len + infix_len);
                left += onset_len + infix_len;
                active_infix = Some((c_range, inf_range, infix_str, step.rule_tag));
            }
        }
    }

    if left >= right {
        return AnalyzedWord::new(span, "TL_DERIVED").with_lemma(deriv.root);
    }

    let mut morphs = left_morphs;
    if let Some((c_range, inf_range, inf_lem, inf_tag)) = active_infix {
        morphs.push(AnalyzedMorpheme::new(
            MorphemeRole::Stem,
            c_range,
            "TL_STEM_HEAD",
        ));
        morphs.push(
            AnalyzedMorpheme::new(MorphemeRole::Infix, inf_range, inf_tag).with_lemma(inf_lem),
        );
        morphs.push(
            AnalyzedMorpheme::new(MorphemeRole::Stem, left..right, "TL_STEM_TAIL")
                .with_lemma(deriv.root.clone()),
        );
    } else {
        morphs.push(
            AnalyzedMorpheme::new(MorphemeRole::Stem, left..right, "TL_STEM")
                .with_lemma(deriv.root.clone()),
        );
    }
    right_morphs_rev.reverse();
    morphs.extend(right_morphs_rev);

    AnalyzedWord::new(span, "TL_ANALYZED")
        .with_lemma(deriv.root)
        .with_morphemes(morphs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tagalog_clean_room_analyzer_restores_prefixes_nasals_reduplications_infixes_and_suffixes() {
        let seg =
            TagalogAffixSegmenter::with_options(TagalogAffixOptions::new().with_replace_roots([
                "bili", "sulat", "basa", "kain", "aral", "linis", "ngiti", "tanong", "bayad",
                "bakod", "tulong", "kahoy", "pili", "puno", "araw", "ibig", "usap", "nood",
            ]))
            .unwrap();

        let cases = [
            ("bumili", "bili"),
            ("bibili", "bili"),
            ("bumibili", "bili"),
            ("sinulat", "sulat"),
            ("sinulatan", "sulat"),
            ("manulat", "sulat"),
            ("manunulat", "sulat"),
            ("binabasa", "basa"),
            ("basahin", "basa"),
            ("kumakain", "kain"),
            ("mag-aral", "aral"),
            ("mag-aaral", "aral"),
            ("pinag-aralan", "aral"),
            ("maglilinis", "linis"),
            ("ngumiti", "ngiti"),
            ("ngingiti", "ngiti"),
            ("tanungin", "tanong"),
            ("bayaran", "bayad"),
            ("bakuran", "bakod"),
            ("tulungan", "tulong"),
            ("mangahoy", "kahoy"),
            ("mamili", "bili"),
            ("mamimili", "bili"),
            ("mamuno", "puno"),
            ("mamumuno", "puno"),
            ("araw-araw", "araw"),
            ("pag-ibig", "ibig"),
            ("nag-usap", "usap"),
            ("panoorin", "nood"),
            ("napanood", "nood"),
        ];

        for (surface, expected_root) in cases {
            assert_eq!(
                seg.analyze_root(surface),
                expected_root,
                "Tagalog root mismatch on '{surface}'"
            );
        }

        // Verify contractions split in CliticSplit while infixes stay contiguous even in MorphemeSplit.
        let sample = "Tayo'y bumili sa'yo ng araw-araw at papa'no 'di sinulatan.";
        let view = NormalizedView::identity(sample);

        let clitic_spans = seg
            .segment_normalized(
                &view,
                SegmentationGranularity::CliticSplit,
                &SegmenterLimits::default(),
            )
            .unwrap();
        let clitic_tokens: Vec<&str> = clitic_spans
            .iter()
            .map(|s| &sample[s.orig_span.clone()])
            .collect();
        assert_eq!(
            clitic_tokens,
            vec![
                "Tayo",
                "'y",
                "bumili",
                "sa",
                "'yo",
                "ng",
                "araw-araw",
                "at",
                "papa'no",
                "'di",
                "sinulatan",
                ".",
            ]
        );
        assert_eq!(clitic_spans[1].norm_form.as_deref(), Some("ay"));
        assert_eq!(clitic_spans[4].norm_form.as_deref(), Some("iyo"));
        assert_eq!(clitic_spans[8].norm_form.as_deref(), Some("papaano"));
        assert_eq!(clitic_spans[9].norm_form.as_deref(), Some("hindi"));
        assert_eq!(clitic_spans[2].lemma.as_deref(), Some("bili"));
        assert_eq!(clitic_spans[10].lemma.as_deref(), Some("sulat"));

        // In MorphemeSplit, "bumili" stays 1 span ("bumili", 3 sub_morphemes) and "sinulatan" splits
        // into "sinulat" (preserving discontinuous -in- inside stem!) + "an".
        let morph_spans = seg
            .segment_normalized(
                &view,
                SegmentationGranularity::MorphemeSplit,
                &SegmenterLimits::default(),
            )
            .unwrap();
        let morph_tokens: Vec<&str> = morph_spans
            .iter()
            .map(|s| &sample[s.orig_span.clone()])
            .collect();
        assert!(morph_tokens.contains(&"bumili"));
        assert!(morph_tokens.contains(&"sinulat"));
        assert!(morph_tokens.contains(&"an"));
    }
}
