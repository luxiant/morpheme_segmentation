//! Indonesian (`id`) and Malay (`ms`) `Sastrawi` Enhanced Confix Stripping (`ECS`) segmenter.
//!
//! Shares a single pure-Rust [`MalayIndonesianSegmenter`] and `kata-dasar.txt` root dictionary
//! across `lang-id` and `lang-ms` while binding language-specific `spaCy` v3.8.21 abbreviations,
//! month normalizations, hyphenated lexicalized compounds, stop words, numerals, and currencies.

use std::collections::BTreeSet;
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
use crate::langs::b::id_lex;
use crate::lexicon::{BoundedResourceLoader, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-3 — Project contiguous UTF-8 byte spans across clitic, compound, and hyphen boundaries without losing text.
// DD:F-4 — Share immutable Double-Array Trie buffers via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Decompress MIT Sastrawi kata-dasar.txt (29,931 pure roots, <= 2 MiB) from bundled zlib bytes.
// DD:DQ-47 — Scan newline-delimited chunks with WordPunctScanner and project AnalyzedWord across 3 granularities.
// DD:DQ-49 — Port Sastrawi ECS 58 prefix disambiguators, loopPengembalianAkhiran, reduplication, and id/ms lexicons.
// DD:DQ-53 — Reject empty dictionary initialization without bundled-dicts via SpacyError::Config.

pub use id_lex::{
    ID_STOP_WORDS, MS_STOP_WORDS, id_is_currency, id_like_num, ms_is_currency, ms_like_num,
};

#[cfg(feature = "bundled-dicts")]
static BUNDLED_ID_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/id_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_ID_TRIE: OnceLock<Arc<SafeDoubleArrayTrie>> = OnceLock::new();

#[cfg(feature = "bundled-dicts")]
fn bundled_malay_indonesian_trie() -> Result<Arc<SafeDoubleArrayTrie>> {
    if let Some(existing) = BUNDLED_ID_TRIE.get() {
        return Ok(Arc::clone(existing));
    }

    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_ID_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;

    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Indonesian/Malay dictionary is not valid UTF-8: {e}"),
    })?;

    let mut entries: Vec<(&str, u32)> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            entries.push((trimmed, 1));
        }
    }

    let trie = Arc::new(SafeDoubleArrayTrie::from_sorted_entries(&entries)?);
    if BUNDLED_ID_TRIE.set(Arc::clone(&trie)).is_err()
        && let Some(raced) = BUNDLED_ID_TRIE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(trie)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_malay_indonesian_root_set() -> Result<BTreeSet<String>> {
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_ID_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Indonesian/Malay dictionary is not valid UTF-8: {e}"),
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

/// Configuration options for [`MalayIndonesianSegmenter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MalayIndonesianOptions {
    /// Target canonical ISO language code (`"id"` or `"ms"`).
    pub lang_code: String,
    /// When `true` (default), root-verified proclitics (`ku-`, `kau-`), possessive enclitics
    /// (`-ku`, `-mu`, `-nya`), and particles (`-lah`, `-kah`, `-tah`, `-pun`) detach in
    /// [`SegmentationGranularity::CliticSplit`].
    pub split_clitics: bool,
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
    /// Maximum sequential affix-stripping depth configured on [`AffixRuleMachine`] (default `6`).
    pub max_strip_depth: usize,
    /// Maximum candidate branches configured on [`AffixRuleMachine`] (default `64`).
    pub max_branch_candidates: usize,
    /// Resource bounds enforced when loading external dictionary files.
    pub limits: SegmenterLimits,
}

impl Default for MalayIndonesianOptions {
    fn default() -> Self {
        Self {
            lang_code: String::from("id"),
            split_clitics: true,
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

impl MalayIndonesianOptions {
    /// Creates default [`MalayIndonesianOptions`] targeting Indonesian (`"id"`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates default [`MalayIndonesianOptions`] targeting Malay (`"ms"`).
    #[must_use]
    pub fn new_malay() -> Self {
        Self {
            lang_code: String::from("ms"),
            ..Self::default()
        }
    }

    /// Sets the canonical ISO language code (`"id"` or `"ms"`).
    #[must_use]
    pub fn with_lang_code(mut self, lang_code: impl Into<String>) -> Self {
        self.lang_code = lang_code.into();
        self
    }

    /// Enables or disables syntactic clitic splitting in [`SegmentationGranularity::CliticSplit`].
    #[must_use]
    pub const fn with_split_clitics(mut self, split_clitics: bool) -> Self {
        self.split_clitics = split_clitics;
        self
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

/// Evaluates `Sastrawi` `PrecedenceAdjustmentSpecification` (`be-..-lah`, `be-..-an`, `me-..-i`,
/// `di-..-i`, `pe-..-i`, `ter-..-i`).
#[must_use]
pub fn is_precedence_adjusted(word: &str) -> bool {
    (word.starts_with("be") && (word.ends_with("lah") || word.ends_with("an")))
        || (word.ends_with('i')
            && (word.starts_with("me")
                || word.starts_with("di")
                || word.starts_with("pe")
                || word.starts_with("ter")))
}

/// Evaluates `Sastrawi` `InvalidAffixPairSpecification` forbidden prefix-suffix pairs.
#[must_use]
pub fn is_invalid_affix_pair(word: &str) -> bool {
    if word.starts_with("me") && word.ends_with("kan") {
        return false;
    }
    if word == "ketahui" {
        return false;
    }
    (word.starts_with("ber") && word.ends_with('i'))
        || (word.starts_with("di") && word.ends_with("an"))
        || (word.starts_with("ke") && (word.ends_with('i') || word.ends_with("an")))
        || (word.starts_with("me") && word.ends_with("an"))
        || (word.starts_with("ter") && word.ends_with("an"))
        || (word.starts_with("per") && word.ends_with("an"))
}

/// Pure-Rust Indonesian (`id`) and Malay (`ms`) segmenter and `Sastrawi` ECS morphological analyzer.
#[derive(Debug, Clone)]
pub struct MalayIndonesianSegmenter {
    static_lang: &'static str,
    split_clitics: bool,
    scanner: WordPunctScanner,
    rule_machine: AffixRuleMachine,
    hyphen_exceptions: &'static [&'static str],
}

static ID_SCANNER: std::sync::OnceLock<WordPunctScanner> = std::sync::OnceLock::new();
static MS_SCANNER: std::sync::OnceLock<WordPunctScanner> = std::sync::OnceLock::new();

fn build_lang_scanner(static_lang: &'static str) -> Result<WordPunctScanner> {
    let (months, abbrs) = if static_lang == "ms" {
        (id_lex::MS_MONTH_NORMS, id_lex::MS_ABBREVIATIONS)
    } else {
        (id_lex::ID_MONTH_NORMS, id_lex::ID_ABBREVIATIONS)
    };

    let mut exceptions: Vec<StaticWordException> =
        Vec::with_capacity(months.len() + id_lex::ID_MS_APOS_NORMS.len() + abbrs.len());
    let mut seen: BTreeSet<&'static str> = BTreeSet::new();

    for &(surface, norm) in months {
        if seen.insert(surface) {
            let piece = leak_single_piece(surface, Some(norm), Some(norm));
            exceptions.push(StaticWordException::unit(surface, piece, false, "ID_MONTH"));
        }
    }

    for &(surface, norm) in id_lex::ID_MS_APOS_NORMS {
        if seen.insert(surface) {
            let piece = leak_single_piece(surface, Some(norm), Some(norm));
            exceptions.push(StaticWordException::unit(surface, piece, false, "ID_APOS"));
        }
    }

    for &abbr in abbrs {
        if seen.insert(abbr) {
            let piece = leak_single_piece(abbr, None, Some(abbr));
            exceptions.push(StaticWordException::unit(abbr, piece, false, "ID_ABBR"));
        }
    }

    WordPunctScanner::with_exceptions(WordPunctScannerConfig::new(), exceptions)
}

fn leak_single_piece(
    orth: &'static str,
    norm: Option<&'static str>,
    lemma: Option<&'static str>,
) -> &'static [StaticExceptionPiece] {
    let mut piece = StaticExceptionPiece::new(orth, MorphemeRole::Stem);
    if let Some(n) = norm {
        piece = piece.with_norm(n);
    }
    if let Some(l) = lemma {
        piece = piece.with_lemma(l);
    }
    Box::leak(Box::new([piece]))
}

fn cached_scanner_for(static_lang: &'static str) -> Result<WordPunctScanner> {
    let cell = if static_lang == "ms" {
        &MS_SCANNER
    } else {
        &ID_SCANNER
    };
    if let Some(existing) = cell.get() {
        return Ok(existing.clone());
    }
    let built = build_lang_scanner(static_lang)?;
    if cell.set(built.clone()).is_err()
        && let Some(raced) = cell.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

impl MalayIndonesianSegmenter {
    /// Constructs an Indonesian (`"id"`) [`MalayIndonesianSegmenter`] with default options.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled.
    pub fn new() -> Result<Self> {
        Self::with_options(MalayIndonesianOptions::new())
    }

    /// Constructs a Malay (`"ms"`) [`MalayIndonesianSegmenter`] with default options.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled.
    pub fn new_malay() -> Result<Self> {
        Self::with_options(MalayIndonesianOptions::new_malay())
    }

    /// Constructs a [`MalayIndonesianSegmenter`] from explicit [`MalayIndonesianOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `options.lang_code` is neither `"id"` nor `"ms"`,
    /// or [`SpacyError::Config`] when no root dictionary source is available.
    pub fn with_options(options: MalayIndonesianOptions) -> Result<Self> {
        let code = options.lang_code.clone();
        Self::with_options_for_lang(&code, options)
    }

    /// Constructs a [`MalayIndonesianSegmenter`] explicitly bound to `lang_code` (`"id"` or `"ms"`).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `lang_code` is neither `"id"` nor `"ms"`, or
    /// [`SpacyError::Config`] when `bundled-dicts` is disabled and no custom roots are supplied.
    pub fn with_options_for_lang(lang_code: &str, options: MalayIndonesianOptions) -> Result<Self> {
        let static_lang = match lang_code {
            "id" => "id",
            "ms" => "ms",
            other => {
                return Err(SpacyError::InvalidInput(format!(
                    "MalayIndonesianSegmenter expects lang_code 'id' or 'ms', found '{other}'"
                )));
            }
        };

        let trie = resolve_root_trie(&options)?;
        let rule_machine = AffixRuleMachine::from_trie(static_lang, Vec::new(), (*trie).clone())
            .with_max_strip_depth(options.max_strip_depth)
            .with_max_branch_candidates(options.max_branch_candidates);
        let scanner = cached_scanner_for(static_lang)?;
        let hyphen_exceptions = if static_lang == "ms" {
            id_lex::MS_HYPHEN_EXCEPTIONS
        } else {
            id_lex::ID_HYPHEN_EXCEPTIONS
        };

        Ok(Self {
            static_lang,
            split_clitics: options.split_clitics,
            scanner,
            rule_machine,
            hyphen_exceptions,
        })
    }

    /// Borrows the underlying [`AffixRuleMachine`] holding the root lexicon trie and bounds.
    #[must_use]
    pub const fn rule_machine(&self) -> &AffixRuleMachine {
        &self.rule_machine
    }

    /// Returns `true` if `candidate` (already lowercased) exists in the root lexicon.
    #[must_use]
    pub fn contains_root(&self, candidate: &str) -> bool {
        self.rule_machine.contains_root(candidate)
    }

    /// Runs `Sastrawi` singular and plural root stemming on `word`, returning the resolved
    /// lowercase stem (`lemma`).
    #[must_use]
    pub fn stem_word(&self, word: &str) -> String {
        let lower = word.to_lowercase();
        if is_sastrawi_plural(&lower) {
            self.stem_plural_word(&lower)
        } else {
            self.stem_singular_word(&lower).stem
        }
    }

    fn stem_plural_word(&self, plural: &str) -> String {
        let Some((mut left, right)) = plural.rsplit_once('-') else {
            return String::from(plural);
        };
        if left.is_empty() || right.is_empty() {
            return String::from(plural);
        }

        let trailing_clitic = is_clitic_or_particle(right);
        let saved_clitic = if trailing_clitic { Some(right) } else { None };
        if let Some(clitic) = saved_clitic
            && let Some((inner_left, inner_right)) = left.rsplit_once('-')
        {
            left = inner_left;
            let combined = format!("{inner_right}-{clitic}");
            return self.finish_plural_pair(plural, left, &combined);
        }

        self.finish_plural_pair(plural, left, right)
    }

    fn finish_plural_pair(&self, plural: &str, word1: &str, word2: &str) -> String {
        let root1 = self.stem_singular_word(word1).stem;
        let mut root2 = self.stem_singular_word(word2).stem;
        if !self.contains_root(word2) && root2 == word2 {
            let me_form = format!("me{word2}");
            root2 = self.stem_singular_word(&me_form).stem;
        }
        if root1 == root2 {
            root1
        } else {
            String::from(plural)
        }
    }

    fn stem_singular_word(&self, lower_word: &str) -> SingularAnalysis {
        if self.rule_machine.max_strip_depth() == 0
            || self.rule_machine.max_branch_candidates() == 0
        {
            return SingularAnalysis::unchanged(lower_word, self.contains_root(lower_word));
        }

        if self.contains_root(lower_word) {
            return SingularAnalysis::unchanged(lower_word, true);
        }

        // DontStemShortWord: strlen <= 3
        if lower_word.len() <= 3 {
            return SingularAnalysis::unchanged(lower_word, false);
        }

        if !lower_word
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b == b'-')
        {
            return SingularAnalysis::unchanged(lower_word, false);
        }

        let max_prefix_rounds = self.rule_machine.max_strip_depth().min(3);
        let mut branch_budget = self.rule_machine.max_branch_candidates();

        // Confix Stripping PrecedenceAdjustmentSpecification
        if is_precedence_adjusted(lower_word) {
            let mut ctx = SastrawiContext::new(lower_word);
            self.remove_prefixes(&mut ctx, max_prefix_rounds, &mut branch_budget);
            if self.contains_root(&ctx.current) {
                return ctx.into_verified_analysis();
            }
            self.remove_suffixes(&mut ctx, &mut branch_budget);
            if self.contains_root(&ctx.current) {
                return ctx.into_verified_analysis();
            }
        }

        // Standard Nazief & Adriani / ECS precedence: suffixes first, then prefixes
        let mut ctx = SastrawiContext::new(lower_word);
        self.remove_suffixes(&mut ctx, &mut branch_budget);
        if self.contains_root(&ctx.current) {
            return ctx.into_verified_analysis();
        }

        self.remove_prefixes(&mut ctx, max_prefix_rounds, &mut branch_budget);
        if self.contains_root(&ctx.current) {
            return ctx.into_verified_analysis();
        }

        // ECS LoopPengembalianAkhiran
        self.loop_pengembalian_akhiran(&mut ctx, max_prefix_rounds, &mut branch_budget);
        if self.contains_root(&ctx.current) {
            return ctx.into_verified_analysis();
        }

        SingularAnalysis::unchanged(lower_word, false)
    }

    fn remove_suffixes(&self, ctx: &mut SastrawiContext, budget: &mut usize) {
        if *budget == 0 {
            return;
        }
        // 1. RemoveInflectionalParticle: -*(lah|kah|tah|pun)$
        if let Some((stem_owned, surf_len, bare_clitic)) =
            strip_hyphen_optional_suffix(&ctx.current, &["lah", "kah", "tah", "pun"])
                .map(|(s, l, b)| (String::from(s), l, b))
        {
            *budget = budget.saturating_sub(1);
            let subject = std::mem::replace(&mut ctx.current, stem_owned);
            ctx.suffix_removals.push(SuffixRemoval {
                kind: SuffixKind::Particle,
                subject,
                result: ctx.current.clone(),
                removed_surface_len: surf_len,
                bare_affix: String::from(bare_clitic),
                rule_tag: "ID_PARTICLE",
            });
            if self.contains_root(&ctx.current) || *budget == 0 {
                return;
            }
        }

        // 2. RemoveInflectionalPossessivePronoun: -*(ku|mu|nya)$
        if let Some((stem_owned, surf_len, bare_clitic)) =
            strip_hyphen_optional_suffix(&ctx.current, &["nya", "ku", "mu"])
                .map(|(s, l, b)| (String::from(s), l, b))
        {
            *budget = budget.saturating_sub(1);
            let subject = std::mem::replace(&mut ctx.current, stem_owned);
            ctx.suffix_removals.push(SuffixRemoval {
                kind: SuffixKind::Possessive,
                subject,
                result: ctx.current.clone(),
                removed_surface_len: surf_len,
                bare_affix: String::from(bare_clitic),
                rule_tag: "ID_POSSESSIVE",
            });
            if self.contains_root(&ctx.current) || *budget == 0 {
                return;
            }
        }

        // 3. RemoveDerivationalSuffix: (is|isme|isasi|i|kan|an)$ (PCRE leftmost-match = longest suffix)
        for &ds in &["isasi", "isme", "kan", "is", "an", "i"] {
            if let Some(stem_owned) = ctx.current.strip_suffix(ds).map(String::from) {
                *budget = budget.saturating_sub(1);
                let subject = std::mem::replace(&mut ctx.current, stem_owned);
                ctx.suffix_removals.push(SuffixRemoval {
                    kind: SuffixKind::Derivational,
                    subject,
                    result: ctx.current.clone(),
                    removed_surface_len: ds.len(),
                    bare_affix: String::from(ds),
                    rule_tag: "ID_DERIV_SUFFIX",
                });
                break;
            }
        }
    }

    fn remove_prefixes(&self, ctx: &mut SastrawiContext, max_rounds: usize, budget: &mut usize) {
        if ctx.word_before_prefixes.is_none() {
            ctx.word_before_prefixes = Some(ctx.current.clone());
        }
        for _ in 0..max_rounds {
            if *budget == 0 {
                return;
            }
            let prev_count = ctx.prefix_removals.len();
            self.accept_prefix_visitors(ctx, budget);
            if self.contains_root(&ctx.current) || ctx.prefix_removals.len() == prev_count {
                return;
            }
        }
    }

    fn accept_prefix_visitors(&self, ctx: &mut SastrawiContext, budget: &mut usize) {
        // Group 0: RemovePlainPrefix ^(di|ke|se)
        for &plain in &["di", "ke", "se"] {
            if let Some(rest) = ctx.current.strip_prefix(plain) {
                *budget = budget.saturating_sub(1);
                ctx.current = String::from(rest);
                ctx.prefix_removals.push(PrefixRemoval {
                    kind: PrefixKind::Derivational,
                    surface_len: plain.len(),
                    has_synthetic_lead: false,
                    rule_tag: "ID_PLAIN_PREFIX",
                });
                return;
            }
        }

        // Groups 1..=37: 37 PrefixDisambiguator visitor groups covering all 58 rules (1a..42)
        for &group in PREFIX_VISITOR_GROUPS {
            if *budget == 0 {
                return;
            }
            let mut chosen: Option<PrefixCandidate> = None;
            for &rule_fn in group {
                if let Some(cand) = rule_fn(&ctx.current) {
                    *budget = budget.saturating_sub(1);
                    let is_known_root = self.contains_root(&cand.next_word);
                    chosen = Some(cand);
                    if is_known_root || *budget == 0 {
                        break;
                    }
                } else {
                    chosen = None;
                }
            }
            if let Some(cand) = chosen {
                ctx.current = cand.next_word;
                ctx.prefix_removals.push(PrefixRemoval {
                    kind: cand.kind,
                    surface_len: cand.surface_len,
                    has_synthetic_lead: cand.has_synthetic_lead,
                    rule_tag: cand.rule_tag,
                });
                return;
            }
        }
    }

    fn loop_pengembalian_akhiran(
        &self,
        ctx: &mut SastrawiContext,
        max_rounds: usize,
        budget: &mut usize,
    ) {
        // Restore word before first prefix removal
        if let Some(pre_prefix) = ctx.word_before_prefixes.clone() {
            ctx.current = pre_prefix;
        }
        ctx.prefix_removals.clear();

        let saved_suffixes = ctx.suffix_removals.clone();
        let saved_word = ctx.current.clone();

        for rev_idx in (0..saved_suffixes.len()).rev() {
            if *budget == 0 {
                break;
            }
            let rem = &saved_suffixes[rev_idx];

            if rem.bare_affix == "kan" {
                // Step A: restore 'k' onto stem (meaning only 'an' was stripped on surface)
                ctx.current = format!("{}k", rem.result);
                ctx.word_before_prefixes = Some(ctx.current.clone());
                ctx.prefix_removals.clear();
                self.remove_prefixes(ctx, max_rounds, budget);
                if self.contains_root(&ctx.current) {
                    ctx.suffix_removals.truncate(rev_idx + 1);
                    if let Some(last) = ctx.suffix_removals.last_mut() {
                        last.removed_surface_len = 2;
                        last.bare_affix = String::from("an");
                    }
                    return;
                }

                // Step B: restore full 'kan' (undoing this suffix removal)
                ctx.current = format!("{}kan", rem.result);
                ctx.word_before_prefixes = Some(ctx.current.clone());
                ctx.prefix_removals.clear();
                self.remove_prefixes(ctx, max_rounds, budget);
                if self.contains_root(&ctx.current) {
                    ctx.suffix_removals.truncate(rev_idx);
                    return;
                }
            } else {
                ctx.current.clone_from(&rem.subject);
                ctx.word_before_prefixes = Some(ctx.current.clone());
                ctx.prefix_removals.clear();
                self.remove_prefixes(ctx, max_rounds, budget);
                if self.contains_root(&ctx.current) {
                    ctx.suffix_removals.truncate(rev_idx);
                    return;
                }
            }

            ctx.suffix_removals.clone_from(&saved_suffixes);
            ctx.current.clone_from(&saved_word);
            ctx.word_before_prefixes = Some(saved_word.clone());
            ctx.prefix_removals.clear();
        }
    }

    fn analyze_word_slice(&self, line: &str, span: Range<usize>, out: &mut Vec<AnalyzedWord>) {
        let raw = &line[span.clone()];
        if !raw.contains('-') {
            out.push(self.analyze_unhyphenated_word(raw, span));
            return;
        }

        let lower = raw.to_lowercase();

        // 1. Hyphen-attached clitic or particle (e.g. "kuasa-Mu", "nikmat-Ku", "allah-lah", "malaikat-malaikat-Nya")
        if let Some((head_raw, clitic_raw)) = raw.rsplit_once('-')
            && !head_raw.is_empty()
            && is_clitic_or_particle_ci(clitic_raw)
        {
            let head_lower = head_raw.to_lowercase();
            let head_verified_stem = if head_lower.contains('-') {
                let pl = self.stem_plural_word(&head_lower);
                (pl != head_lower || self.contains_root(&pl)).then_some(pl)
            } else {
                let sg = self.stem_singular_word(&head_lower);
                sg.verified.then_some(sg.stem)
            };

            if let Some(root_lemma) = head_verified_stem {
                let head_end = span.start + head_raw.len();
                let hyphen_end = head_end + 1;
                let clitic_lower = clitic_raw.to_ascii_lowercase();
                if self.split_clitics {
                    let word = AnalyzedWord::new(span.clone(), "ID_HYPHEN_CLITIC")
                        .with_lemma(root_lemma.clone())
                        .with_morphemes(vec![
                            AnalyzedMorpheme::new(
                                MorphemeRole::Stem,
                                span.start..head_end,
                                "ID_STEM",
                            )
                            .with_lemma(root_lemma),
                            AnalyzedMorpheme::new(
                                MorphemeRole::Punct,
                                head_end..hyphen_end,
                                "ID_HYPHEN",
                            )
                            .with_lemma("-"),
                            AnalyzedMorpheme::new(
                                MorphemeRole::Enclitic,
                                hyphen_end..span.end,
                                "ID_CLITIC",
                            )
                            .with_lemma(clitic_lower),
                        ]);
                    out.push(word);
                } else {
                    out.push(AnalyzedWord::new(span, "ID_HYPHEN_CLITIC").with_lemma(root_lemma));
                }
                return;
            }
        }

        // 2. Unhyphenated trailing clitic attached to a valid hyphenated reduplication ("buku-bukunya", "anak-anakmu")
        if let Some((base_len, clitic_lower, clitic_tag)) = match_trailing_unhyphenated_clitic(raw)
        {
            let base_raw = &raw[..base_len];
            if base_raw.contains('-') {
                let base_lower = base_raw.to_lowercase();
                let is_lex_hyphen = self
                    .hyphen_exceptions
                    .binary_search(&base_lower.as_str())
                    .is_ok()
                    || self.contains_root(&base_lower);
                let pl_stem = self.stem_plural_word(&base_lower);
                if is_lex_hyphen || pl_stem != base_lower {
                    let cut = span.start + base_len;
                    let role = if self.split_clitics {
                        MorphemeRole::Enclitic
                    } else {
                        MorphemeRole::Suffix
                    };
                    let word = AnalyzedWord::new(span.clone(), "ID_REDUP_CLITIC")
                        .with_lemma(pl_stem.clone())
                        .with_morphemes(vec![
                            AnalyzedMorpheme::new(
                                MorphemeRole::Stem,
                                span.start..cut,
                                "ID_REDUP_STEM",
                            )
                            .with_lemma(pl_stem),
                            AnalyzedMorpheme::new(role, cut..span.end, clitic_tag)
                                .with_lemma(clitic_lower),
                        ]);
                    out.push(word);
                    return;
                }
            }
        }

        // 3. Lexicalized hyphenated exception ("gara-gara", "bolak-balik", "undang-undang") or Sastrawi plural reduplication ("buku-buku", "berbalas-balasan", "meniru-nirukan")
        let is_hyphen_exc = self
            .hyphen_exceptions
            .binary_search(&lower.as_str())
            .is_ok()
            || self.contains_root(&lower);
        let plural_stem = self.stem_plural_word(&lower);
        if is_hyphen_exc || plural_stem != lower {
            let mut word =
                AnalyzedWord::new(span.clone(), "ID_REDUPLICATION").with_lemma(plural_stem.clone());
            if let Some(hyph_idx) = raw.find('-')
                && hyph_idx > 0
                && hyph_idx + 1 < raw.len()
            {
                let h_start = span.start + hyph_idx;
                word = word.with_morphemes(vec![
                    AnalyzedMorpheme::new(MorphemeRole::Redup, span.start..h_start, "ID_REDUP_LHS"),
                    AnalyzedMorpheme::new(MorphemeRole::Stem, h_start..span.end, "ID_REDUP_RHS")
                        .with_lemma(plural_stem),
                ]);
            }
            out.push(word);
            return;
        }

        // 4. Non-reduplicated proper/compound hyphenation ("Jokowi-Ahok", "Mahathir-Anwar", "Ismail-Abdul") -> split around '-'
        let mut cursor = 0usize;
        for (idx, ch) in raw.char_indices() {
            if ch == '-' {
                if cursor < idx {
                    let sub_span = (span.start + cursor)..(span.start + idx);
                    out.push(self.analyze_unhyphenated_word(&raw[cursor..idx], sub_span));
                }
                let h_span = (span.start + idx)..(span.start + idx + 1);
                out.push(AnalyzedWord::new(h_span, "ID_INFIX_HYPHEN").with_lemma("-"));
                cursor = idx + 1;
            }
        }
        if cursor < raw.len() {
            let sub_span = (span.start + cursor)..span.end;
            out.push(self.analyze_unhyphenated_word(&raw[cursor..], sub_span));
        }
    }

    fn analyze_unhyphenated_word(&self, raw: &str, span: Range<usize>) -> AnalyzedWord {
        let lower = raw.to_lowercase();
        if raw.len() != lower.len() || !raw.is_ascii() {
            return AnalyzedWord::new(span, "ID_WORD").with_lemma(lower);
        }

        let sg = self.stem_singular_word(&lower);
        if !sg.verified || (sg.prefixes.is_empty() && sg.suffixes.is_empty()) {
            return AnalyzedWord::new(span, "ID_ROOT").with_lemma(sg.stem);
        }

        // Map verified prefix and suffix removals onto exact original byte bounds in `span`.
        let mut left_cursor = span.start;
        let mut right_cursor = span.end;

        let mut right_morphs_rev: Vec<AnalyzedMorpheme> = Vec::with_capacity(sg.suffixes.len());
        for suf in &sg.suffixes {
            if right_cursor.saturating_sub(suf.removed_surface_len) <= left_cursor {
                return AnalyzedWord::new(span, "ID_STEMMED").with_lemma(sg.stem);
            }
            let s_start = right_cursor - suf.removed_surface_len;
            let role = match suf.kind {
                SuffixKind::Particle | SuffixKind::Possessive if self.split_clitics => {
                    MorphemeRole::Enclitic
                }
                SuffixKind::Particle | SuffixKind::Possessive | SuffixKind::Derivational => {
                    MorphemeRole::Suffix
                }
            };
            let mut m = AnalyzedMorpheme::new(role, s_start..right_cursor, suf.rule_tag);
            if matches!(suf.kind, SuffixKind::Particle | SuffixKind::Possessive) {
                m = m.with_lemma(suf.bare_affix.clone());
            }
            right_morphs_rev.push(m);
            right_cursor = s_start;
        }

        type InfixSplitSpan = (Range<usize>, Range<usize>, Range<usize>, &'static str);
        let mut morphs: Vec<AnalyzedMorpheme> =
            Vec::with_capacity(sg.prefixes.len() + 1 + right_morphs_rev.len());
        let mut infix_split: Option<InfixSplitSpan> = None;
        let mut has_synthetic_head = false;

        for (p_idx, pre) in sg.prefixes.iter().enumerate() {
            if has_synthetic_head {
                // Previous nasal assimilation altered logical head char; keep remaining core fused.
                break;
            }
            match pre.kind {
                PrefixKind::Infix => {
                    // C (1 byte) + infix (2 bytes: er/el/em/in) + tail (>= 1 byte)
                    if left_cursor + 3 < right_cursor {
                        let c_range = left_cursor..(left_cursor + 1);
                        let inf_range = (left_cursor + 1)..(left_cursor + 3);
                        let tail_range = (left_cursor + 3)..right_cursor;
                        infix_split = Some((c_range, inf_range, tail_range, pre.rule_tag));
                        left_cursor = right_cursor;
                    }
                    break;
                }
                PrefixKind::Proclitic | PrefixKind::Derivational => {
                    if left_cursor + pre.surface_len >= right_cursor {
                        return AnalyzedWord::new(span, "ID_STEMMED").with_lemma(sg.stem);
                    }
                    let p_end = left_cursor + pre.surface_len;
                    let role =
                        if pre.kind == PrefixKind::Proclitic && p_idx == 0 && self.split_clitics {
                            MorphemeRole::Proclitic
                        } else {
                            MorphemeRole::Prefix
                        };
                    let mut m = AnalyzedMorpheme::new(role, left_cursor..p_end, pre.rule_tag);
                    if pre.kind == PrefixKind::Proclitic {
                        m = m.with_lemma(
                            lower[(left_cursor - span.start)..(p_end - span.start)].to_string(),
                        );
                    }
                    morphs.push(m);
                    left_cursor = p_end;
                    if pre.has_synthetic_lead {
                        has_synthetic_head = true;
                    }
                }
            }
        }

        if let Some((c_range, inf_range, tail_range, inf_tag)) = infix_split {
            morphs.push(AnalyzedMorpheme::new(
                MorphemeRole::Stem,
                c_range,
                "ID_STEM_HEAD",
            ));
            morphs.push(AnalyzedMorpheme::new(
                MorphemeRole::Infix,
                inf_range,
                inf_tag,
            ));
            morphs.push(
                AnalyzedMorpheme::new(MorphemeRole::Stem, tail_range, "ID_STEM_TAIL")
                    .with_lemma(sg.stem.clone()),
            );
        } else if left_cursor < right_cursor {
            morphs.push(
                AnalyzedMorpheme::new(MorphemeRole::Stem, left_cursor..right_cursor, "ID_STEM")
                    .with_lemma(sg.stem.clone()),
            );
        } else {
            return AnalyzedWord::new(span, "ID_STEMMED").with_lemma(sg.stem);
        }

        right_morphs_rev.reverse();
        morphs.extend(right_morphs_rev);

        AnalyzedWord::new(span, "ID_ECS_ANALYZED")
            .with_lemma(sg.stem)
            .with_morphemes(morphs)
    }
}

impl RawSegmenter for MalayIndonesianSegmenter {
    fn lang_code(&self) -> &str {
        self.static_lang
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
        let mut analyzed_words: Vec<AnalyzedWord> = Vec::with_capacity(scanned.len());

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
                            .unwrap_or_else(|| Box::from(&line[tok.span]));
                        exc_word.lemma = Some(fallback);
                    }
                    analyzed_words.push(exc_word);
                }
                ScannedTokenKind::Word => {
                    self.analyze_word_slice(line, tok.span, &mut analyzed_words);
                }
                ScannedTokenKind::Numeric => {
                    let slice = &line[tok.span.clone()];
                    analyzed_words.push(AnalyzedWord::new(tok.span, "ID_NUM").with_lemma(slice));
                }
                ScannedTokenKind::UrlOrEmail => {
                    let slice = &line[tok.span.clone()];
                    analyzed_words.push(AnalyzedWord::new(tok.span, "ID_URL").with_lemma(slice));
                }
                ScannedTokenKind::Punct | ScannedTokenKind::Symbol => {
                    let slice = &line[tok.span.clone()];
                    analyzed_words.push(AnalyzedWord::new(tok.span, "ID_PUNCT").with_lemma(slice));
                }
            }
        }

        project_analyzed_words(line, &analyzed_words, granularity)
    }
}

fn resolve_root_trie(options: &MalayIndonesianOptions) -> Result<Arc<SafeDoubleArrayTrie>> {
    #[cfg(feature = "bundled-dicts")]
    {
        let has_overrides = options.replace_roots.is_some()
            || options.replace_dict_path.is_some()
            || !options.extra_roots.is_empty()
            || !options.exclude_roots.is_empty()
            || !options.extra_dict_paths.is_empty();
        if !has_overrides {
            return bundled_malay_indonesian_trie();
        }
    }

    let loader = BoundedResourceLoader::new(options.limits);
    let mut root_set: BTreeSet<String> = if let Some(ref rep_path) = options.replace_dict_path {
        load_roots_from_file(&loader, rep_path)?
    } else if let Some(ref rep_words) = options.replace_roots {
        collect_clean_roots(rep_words.iter().map(String::as_str))
    } else {
        #[cfg(feature = "bundled-dicts")]
        {
            bundled_malay_indonesian_root_set()?
        }
        #[cfg(not(feature = "bundled-dicts"))]
        {
            if options.extra_roots.is_empty() && options.extra_dict_paths.is_empty() {
                return Err(SpacyError::Config(String::from(
                    "Indonesian/Malay segmenter requires feature 'bundled-dicts' or explicit custom/external roots in MalayIndonesianOptions",
                )));
            }
            BTreeSet::new()
        }
    };

    for extra_path in &options.extra_dict_paths {
        root_set.extend(load_roots_from_file(&loader, extra_path)?);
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
            "Indonesian/Malay root dictionary must contain at least one non-empty entry",
        )));
    }

    let entries: Vec<(&str, u32)> = root_set.iter().map(|s| (s.as_str(), 1_u32)).collect();
    Ok(Arc::new(SafeDoubleArrayTrie::from_sorted_entries(
        &entries,
    )?))
}

fn load_roots_from_file(
    loader: &BoundedResourceLoader,
    path: &std::path::Path,
) -> Result<BTreeSet<String>> {
    let lines = loader.read_lines_from_file(path)?;
    Ok(collect_clean_roots(lines.iter().map(Box::as_ref)))
}

fn collect_clean_roots<'a>(iter: impl IntoIterator<Item = &'a str>) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for item in iter {
        let cleaned = item.trim().to_lowercase();
        if !cleaned.is_empty() && !cleaned.chars().any(char::is_whitespace) {
            set.insert(cleaned);
        }
    }
    set
}

fn is_clitic_or_particle(s: &str) -> bool {
    matches!(s, "ku" | "mu" | "nya" | "lah" | "kah" | "tah" | "pun")
}

fn is_clitic_or_particle_ci(s: &str) -> bool {
    s.eq_ignore_ascii_case("ku")
        || s.eq_ignore_ascii_case("mu")
        || s.eq_ignore_ascii_case("nya")
        || s.eq_ignore_ascii_case("lah")
        || s.eq_ignore_ascii_case("kah")
        || s.eq_ignore_ascii_case("tah")
        || s.eq_ignore_ascii_case("pun")
}

fn match_trailing_unhyphenated_clitic(raw: &str) -> Option<(usize, &'static str, &'static str)> {
    for &(suf, tag) in &[
        ("lah", "ID_PARTICLE"),
        ("kah", "ID_PARTICLE"),
        ("tah", "ID_PARTICLE"),
        ("pun", "ID_PARTICLE"),
        ("nya", "ID_POSSESSIVE"),
        ("ku", "ID_POSSESSIVE"),
        ("mu", "ID_POSSESSIVE"),
    ] {
        if raw.len() > suf.len() + 2
            && raw.is_char_boundary(raw.len() - suf.len())
            && raw[(raw.len() - suf.len())..].eq_ignore_ascii_case(suf)
        {
            return Some((raw.len() - suf.len(), suf, tag));
        }
    }
    None
}

fn is_sastrawi_plural(word: &str) -> bool {
    if let Some((head, tail)) = word.rsplit_once('-')
        && is_clitic_or_particle(tail)
    {
        return head.contains('-');
    }
    word.contains('-')
}

fn strip_hyphen_optional_suffix<'a>(
    word: &'a str,
    suffixes: &[&'static str],
) -> Option<(&'a str, usize, &'static str)> {
    for &suf in suffixes {
        if let Some(mut rest) = word.strip_suffix(suf) {
            let mut removed_len = suf.len();
            while let Some(without_hyph) = rest.strip_suffix('-') {
                rest = without_hyph;
                removed_len += 1;
            }
            if !rest.is_empty() {
                return Some((rest, removed_len, suf));
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Sastrawi Context & All 58 DisambiguatorPrefixRule (1a..42, 22 & 33 absent)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SuffixKind {
    Particle,
    Possessive,
    Derivational,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SuffixRemoval {
    kind: SuffixKind,
    subject: String,
    result: String,
    removed_surface_len: usize,
    bare_affix: String,
    rule_tag: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefixKind {
    Proclitic,
    Derivational,
    Infix,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PrefixRemoval {
    kind: PrefixKind,
    surface_len: usize,
    has_synthetic_lead: bool,
    rule_tag: &'static str,
}

#[derive(Debug, Clone)]
struct SastrawiContext {
    current: String,
    word_before_prefixes: Option<String>,
    suffix_removals: Vec<SuffixRemoval>,
    prefix_removals: Vec<PrefixRemoval>,
}

impl SastrawiContext {
    fn new(word: &str) -> Self {
        Self {
            current: String::from(word),
            word_before_prefixes: None,
            suffix_removals: Vec::new(),
            prefix_removals: Vec::new(),
        }
    }

    fn into_verified_analysis(self) -> SingularAnalysis {
        SingularAnalysis {
            stem: self.current,
            verified: true,
            prefixes: self.prefix_removals,
            suffixes: self.suffix_removals,
        }
    }
}

#[derive(Debug, Clone)]
struct SingularAnalysis {
    stem: String,
    verified: bool,
    prefixes: Vec<PrefixRemoval>,
    suffixes: Vec<SuffixRemoval>,
}

impl SingularAnalysis {
    fn unchanged(word: &str, verified: bool) -> Self {
        Self {
            stem: String::from(word),
            verified,
            prefixes: Vec::new(),
            suffixes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
struct PrefixCandidate {
    next_word: String,
    kind: PrefixKind,
    surface_len: usize,
    has_synthetic_lead: bool,
    rule_tag: &'static str,
}

impl PrefixCandidate {
    fn deriv(
        next_word: impl Into<String>,
        surface_len: usize,
        has_synthetic_lead: bool,
        rule_tag: &'static str,
    ) -> Self {
        Self {
            next_word: next_word.into(),
            kind: PrefixKind::Derivational,
            surface_len,
            has_synthetic_lead,
            rule_tag,
        }
    }
}

type PrefixRuleFn = fn(&str) -> Option<PrefixCandidate>;

const fn is_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'i' | b'u' | b'e' | b'o')
}

const fn is_consonant(b: u8) -> bool {
    b.is_ascii_lowercase() && !is_vowel(b)
}

const fn is_ascii_lower(b: u8) -> bool {
    b.is_ascii_lowercase()
}

// Rule 1a: ^ber([aiueo].*)$ -> $1
fn rule_1a(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("ber")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(rest, 3, false, "ID_R1A"))
}

// Rule 1b: ^ber([aiueo].*)$ -> r$1
fn rule_1b(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("ber")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(&w[2..], 2, false, "ID_R1B"))
}

// Rule 2: ^ber([C])([a-z])(?!er)(.*)$ -> $1$2$3
fn rule_2(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("ber")?;
    let b = rest.as_bytes();
    if b.len() >= 2 && is_consonant(b[0]) && is_ascii_lower(b[1]) && !rest[2..].starts_with("er") {
        Some(PrefixCandidate::deriv(rest, 3, false, "ID_R2"))
    } else {
        None
    }
}

// Rule 3: ^ber([C != r])([a-z])er([V])(.*)$ -> $1$2er$3$4
fn rule_3(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("ber")?;
    let b = rest.as_bytes();
    if b.len() >= 5
        && is_consonant(b[0])
        && b[0] != b'r'
        && is_ascii_lower(b[1])
        && &b[2..4] == b"er"
        && is_vowel(b[4])
    {
        Some(PrefixCandidate::deriv(rest, 3, false, "ID_R3"))
    } else {
        None
    }
}

// Rule 4: belajar -> ajar
fn rule_4(w: &str) -> Option<PrefixCandidate> {
    (w == "belajar").then(|| PrefixCandidate::deriv("ajar", 3, false, "ID_R4"))
}

// Rule 5: ^be([C != r, l])(er[C])(.*)$ -> $1$2$3
fn rule_5(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("be")?;
    let b = rest.as_bytes();
    if b.len() >= 4
        && is_consonant(b[0])
        && b[0] != b'r'
        && b[0] != b'l'
        && &b[1..3] == b"er"
        && is_consonant(b[3])
    {
        Some(PrefixCandidate::deriv(rest, 2, false, "ID_R5"))
    } else {
        None
    }
}

// Rule 6a: ^ter([V].*)$ -> $1
fn rule_6a(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("ter")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(rest, 3, false, "ID_R6A"))
}

// Rule 6b: ^ter([V].*)$ -> r$1
fn rule_6b(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("ter")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(&w[2..], 2, false, "ID_R6B"))
}

// Rule 7: ^ter([C != r])er([V].*)$ -> $1er$2
fn rule_7(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("ter")?;
    let b = rest.as_bytes();
    if b.len() >= 4 && is_consonant(b[0]) && b[0] != b'r' && &b[1..3] == b"er" && is_vowel(b[3]) {
        Some(PrefixCandidate::deriv(rest, 3, false, "ID_R7"))
    } else {
        None
    }
}

// Rule 8: ^ter([C != r])(?!er)(.*)$ -> $1$2
fn rule_8(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("ter")?;
    let b = rest.as_bytes();
    if !b.is_empty() && is_consonant(b[0]) && b[0] != b'r' && !rest[1..].starts_with("er") {
        Some(PrefixCandidate::deriv(rest, 3, false, "ID_R8"))
    } else {
        None
    }
}

// Rule 9: ^te([C != r])er([C])(.*)$ -> $1er$2$3
fn rule_9(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("te")?;
    let b = rest.as_bytes();
    if b.len() >= 4 && is_consonant(b[0]) && b[0] != b'r' && &b[1..3] == b"er" && is_consonant(b[3])
    {
        Some(PrefixCandidate::deriv(rest, 2, false, "ID_R9"))
    } else {
        None
    }
}

// Rule 10: ^me([lrwy])([V])(.*)$ -> $1$2$3
fn rule_10(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("me")?;
    let b = rest.as_bytes();
    if b.len() >= 2 && matches!(b[0], b'l' | b'r' | b'w' | b'y') && is_vowel(b[1]) {
        Some(PrefixCandidate::deriv(rest, 2, false, "ID_R10"))
    } else {
        None
    }
}

// Rule 11: ^mem([bfv])(.*)$ -> $1$2
fn rule_11(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("mem")?;
    (rest
        .as_bytes()
        .first()
        .copied()
        .is_some_and(|c| matches!(c, b'b' | b'f' | b'v')))
    .then(|| PrefixCandidate::deriv(rest, 3, false, "ID_R11"))
}

// Rule 12: ^mempe(.*)$ -> pe$1
fn rule_12(w: &str) -> Option<PrefixCandidate> {
    w.strip_prefix("mempe")
        .map(|_| PrefixCandidate::deriv(&w[3..], 3, false, "ID_R12"))
}

// Rule 13a: ^mem([V])(.*)$ -> m$1$2
fn rule_13a(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("mem")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(&w[2..], 2, false, "ID_R13A"))
}

// Rule 13b: ^mem([V])(.*)$ -> p$1$2
fn rule_13b(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("mem")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(format!("p{rest}"), 3, true, "ID_R13B"))
}

// Rule 14: ^men([cdjstz])(.*)$ -> $1$2
fn rule_14(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("men")?;
    (rest
        .as_bytes()
        .first()
        .copied()
        .is_some_and(|c| matches!(c, b'c' | b'd' | b'j' | b's' | b't' | b'z')))
    .then(|| PrefixCandidate::deriv(rest, 3, false, "ID_R14"))
}

// Rule 15a: ^men([V])(.*)$ -> n$1$2
fn rule_15a(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("men")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(&w[2..], 2, false, "ID_R15A"))
}

// Rule 15b: ^men([V])(.*)$ -> t$1$2
fn rule_15b(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("men")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(format!("t{rest}"), 3, true, "ID_R15B"))
}

// Rule 16: ^meng([ghqk])(.*)$ -> $1$2
fn rule_16(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("meng")?;
    (rest
        .as_bytes()
        .first()
        .copied()
        .is_some_and(|c| matches!(c, b'g' | b'h' | b'q' | b'k')))
    .then(|| PrefixCandidate::deriv(rest, 4, false, "ID_R16"))
}

// Rule 17a: ^meng([V])(.*)$ -> $1$2
fn rule_17a(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("meng")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(rest, 4, false, "ID_R17A"))
}

// Rule 17b: ^meng([V])(.*)$ -> k$1$2
fn rule_17b(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("meng")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(format!("k{rest}"), 4, true, "ID_R17B"))
}

// Rule 17c: ^menge(.*)$ -> $1
fn rule_17c(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("menge")?;
    (!rest.is_empty()).then(|| PrefixCandidate::deriv(rest, 5, false, "ID_R17C"))
}

// Rule 17d: ^meng([V])(.*)$ -> ng$1$2
fn rule_17d(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("meng")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(&w[2..], 2, false, "ID_R17D"))
}

// Rule 18a: ^meny([V])(.*)$ -> ny$1$2
fn rule_18a(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("meny")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(&w[2..], 2, false, "ID_R18A"))
}

// Rule 18b: ^meny([V])(.*)$ -> s$1$2
fn rule_18b(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("meny")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(format!("s{rest}"), 4, true, "ID_R18B"))
}

// Rule 19: ^memp([a-z != e])(.*)$ -> p$1$2
fn rule_19(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("memp")?;
    (rest
        .as_bytes()
        .first()
        .copied()
        .is_some_and(|c| is_ascii_lower(c) && c != b'e'))
    .then(|| PrefixCandidate::deriv(&w[3..], 3, false, "ID_R19"))
}

// Rule 20: ^pe([wy])([V])(.*)$ -> $1$2$3
fn rule_20(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("pe")?;
    let b = rest.as_bytes();
    if b.len() >= 2 && matches!(b[0], b'w' | b'y') && is_vowel(b[1]) {
        Some(PrefixCandidate::deriv(rest, 2, false, "ID_R20"))
    } else {
        None
    }
}

// Rule 21a: ^per([V])(.*)$ -> $1$2
fn rule_21a(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("per")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(rest, 3, false, "ID_R21A"))
}

// Rule 21b: ^pe(r[V])(.*)$ -> $1$2
fn rule_21b(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("per")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(&w[2..], 2, false, "ID_R21B"))
}

// Rule 23: ^per([C])([a-z])(?!er)(.*)$ -> $1$2$3
fn rule_23(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("per")?;
    let b = rest.as_bytes();
    if b.len() >= 2 && is_consonant(b[0]) && is_ascii_lower(b[1]) && !rest[2..].starts_with("er") {
        Some(PrefixCandidate::deriv(rest, 3, false, "ID_R23"))
    } else {
        None
    }
}

// Rule 24: ^per([C != r])([a-z])er([V])(.*)$ -> $1$2er$3$4
fn rule_24(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("per")?;
    let b = rest.as_bytes();
    if b.len() >= 5
        && is_consonant(b[0])
        && b[0] != b'r'
        && is_ascii_lower(b[1])
        && &b[2..4] == b"er"
        && is_vowel(b[4])
    {
        Some(PrefixCandidate::deriv(rest, 3, false, "ID_R24"))
    } else {
        None
    }
}

// Rule 25: ^pem([bfv])(.*)$ -> $1$2
fn rule_25(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("pem")?;
    (rest
        .as_bytes()
        .first()
        .copied()
        .is_some_and(|c| matches!(c, b'b' | b'f' | b'v')))
    .then(|| PrefixCandidate::deriv(rest, 3, false, "ID_R25"))
}

// Rule 26a: ^pem([V])(.*)$ -> m$1$2
fn rule_26a(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("pem")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(&w[2..], 2, false, "ID_R26A"))
}

// Rule 26b: ^pem([V])(.*)$ -> p$1$2
fn rule_26b(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("pem")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(format!("p{rest}"), 3, true, "ID_R26B"))
}

// Rule 27: ^pen([cdjstz])(.*)$ -> $1$2
fn rule_27(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("pen")?;
    (rest
        .as_bytes()
        .first()
        .copied()
        .is_some_and(|c| matches!(c, b'c' | b'd' | b'j' | b's' | b't' | b'z')))
    .then(|| PrefixCandidate::deriv(rest, 3, false, "ID_R27"))
}

// Rule 28a: ^pen([V])(.*)$ -> n$1$2
fn rule_28a(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("pen")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(&w[2..], 2, false, "ID_R28A"))
}

// Rule 28b: ^pen([V])(.*)$ -> t$1$2
fn rule_28b(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("pen")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(format!("t{rest}"), 3, true, "ID_R28B"))
}

// Rule 29: ^peng([C])(.*)$ -> $1$2
fn rule_29(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("peng")?;
    (rest.as_bytes().first().copied().is_some_and(is_consonant))
        .then(|| PrefixCandidate::deriv(rest, 4, false, "ID_R29"))
}

// Rule 30a: ^peng([V])(.*)$ -> $1$2
fn rule_30a(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("peng")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(rest, 4, false, "ID_R30A"))
}

// Rule 30b: ^peng([V])(.*)$ -> k$1$2
fn rule_30b(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("peng")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(format!("k{rest}"), 4, true, "ID_R30B"))
}

// Rule 30c: ^penge(.*)$ -> $1
fn rule_30c(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("penge")?;
    (!rest.is_empty()).then(|| PrefixCandidate::deriv(rest, 5, false, "ID_R30C"))
}

// Rule 31a: ^peny([V])(.*)$ -> ny$1$2
fn rule_31a(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("peny")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(&w[2..], 2, false, "ID_R31A"))
}

// Rule 31b: ^peny([V])(.*)$ -> s$1$2
fn rule_31b(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("peny")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(format!("s{rest}"), 4, true, "ID_R31B"))
}

// Rule 32: pelajar -> ajar | ^pe(l[V])(.*)$ -> $1$2
fn rule_32(w: &str) -> Option<PrefixCandidate> {
    if w == "pelajar" {
        return Some(PrefixCandidate::deriv("ajar", 3, false, "ID_R32"));
    }
    let rest = w.strip_prefix("pel")?;
    (rest.as_bytes().first().copied().is_some_and(is_vowel))
        .then(|| PrefixCandidate::deriv(&w[2..], 2, false, "ID_R32"))
}

// Rule 34: ^pe([C])(?!er)(.*)$ -> $1$2
fn rule_34(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("pe")?;
    let b = rest.as_bytes();
    if !b.is_empty() && is_consonant(b[0]) && !rest[1..].starts_with("er") {
        Some(PrefixCandidate::deriv(rest, 2, false, "ID_R34"))
    } else {
        None
    }
}

// Rule 35: ^ter([bcdfghjkpqstvxz])(er[C])(.*)$ -> $1$2$3
fn rule_35(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("ter")?;
    let b = rest.as_bytes();
    if b.len() >= 4
        && is_consonant(b[0])
        && !matches!(b[0], b'l' | b'm' | b'n' | b'r' | b'w' | b'y')
        && &b[1..3] == b"er"
        && is_consonant(b[3])
    {
        Some(PrefixCandidate::deriv(rest, 3, false, "ID_R35"))
    } else {
        None
    }
}

// Rule 36: ^pe([bcdfghjkpqstvxz])(er[C])(.*)$ -> $1$2$3
fn rule_36(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("pe")?;
    let b = rest.as_bytes();
    if b.len() >= 4
        && is_consonant(b[0])
        && !matches!(b[0], b'l' | b'm' | b'n' | b'r' | b'w' | b'y')
        && &b[1..3] == b"er"
        && is_consonant(b[3])
    {
        Some(PrefixCandidate::deriv(rest, 2, false, "ID_R36"))
    } else {
        None
    }
}

fn rule_infix_identity(w: &str, inf: &[u8; 2], tag: &'static str) -> Option<PrefixCandidate> {
    let b = w.as_bytes();
    if b.len() >= 4 && is_consonant(b[0]) && &b[1..3] == inf && is_vowel(b[3]) {
        Some(PrefixCandidate::deriv(w, 0, false, tag))
    } else {
        None
    }
}

fn rule_infix_strip(w: &str, inf: &[u8; 2], tag: &'static str) -> Option<PrefixCandidate> {
    let b = w.as_bytes();
    if b.len() >= 4 && is_consonant(b[0]) && &b[1..3] == inf && is_vowel(b[3]) {
        let mut next = String::with_capacity(w.len() - 2);
        next.push(char::from(b[0]));
        next.push_str(&w[3..]);
        Some(PrefixCandidate {
            next_word: next,
            kind: PrefixKind::Infix,
            surface_len: 2,
            has_synthetic_lead: false,
            rule_tag: tag,
        })
    } else {
        None
    }
}

fn rule_37a(w: &str) -> Option<PrefixCandidate> {
    rule_infix_identity(w, b"er", "ID_R37A")
}
fn rule_37b(w: &str) -> Option<PrefixCandidate> {
    rule_infix_strip(w, b"er", "ID_R37B")
}
fn rule_38a(w: &str) -> Option<PrefixCandidate> {
    rule_infix_identity(w, b"el", "ID_R38A")
}
fn rule_38b(w: &str) -> Option<PrefixCandidate> {
    rule_infix_strip(w, b"el", "ID_R38B")
}
fn rule_39a(w: &str) -> Option<PrefixCandidate> {
    rule_infix_identity(w, b"em", "ID_R39A")
}
fn rule_39b(w: &str) -> Option<PrefixCandidate> {
    rule_infix_strip(w, b"em", "ID_R39B")
}
fn rule_40a(w: &str) -> Option<PrefixCandidate> {
    rule_infix_identity(w, b"in", "ID_R40A")
}
fn rule_40b(w: &str) -> Option<PrefixCandidate> {
    rule_infix_strip(w, b"in", "ID_R40B")
}

// Rule 41: ^ku(.*)$ -> $1
fn rule_41(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("ku")?;
    (!rest.is_empty()).then(|| PrefixCandidate {
        next_word: String::from(rest),
        kind: PrefixKind::Proclitic,
        surface_len: 2,
        has_synthetic_lead: false,
        rule_tag: "ID_R41_KU",
    })
}

// Rule 42: ^kau(.*)$ -> $1
fn rule_42(w: &str) -> Option<PrefixCandidate> {
    let rest = w.strip_prefix("kau")?;
    (!rest.is_empty()).then(|| PrefixCandidate {
        next_word: String::from(rest),
        kind: PrefixKind::Proclitic,
        surface_len: 3,
        has_synthetic_lead: false,
        rule_tag: "ID_R42_KAU",
    })
}

// Exact VisitorProvider order (37 PrefixDisambiguator groups after RemovePlainPrefix = 38 groups total)
const PREFIX_VISITOR_GROUPS: &[&[PrefixRuleFn]] = &[
    &[rule_1a, rule_1b],
    &[rule_2],
    &[rule_3],
    &[rule_4],
    &[rule_5],
    &[rule_6a, rule_6b],
    &[rule_7],
    &[rule_8],
    &[rule_9],
    &[rule_10],
    &[rule_11],
    &[rule_12],
    &[rule_13a, rule_13b],
    &[rule_14],
    &[rule_15a, rule_15b],
    &[rule_16],
    &[rule_17a, rule_17b, rule_17c, rule_17d],
    &[rule_18a, rule_18b],
    &[rule_19],
    &[rule_20],
    &[rule_21a, rule_21b],
    &[rule_23],
    &[rule_24],
    &[rule_25],
    &[rule_26a, rule_26b],
    &[rule_27],
    &[rule_28a, rule_28b],
    &[rule_29],
    &[rule_30a, rule_30b, rule_30c],
    &[rule_31a, rule_31b],
    &[rule_32],
    &[rule_34],
    &[rule_35],
    &[rule_36],
    &[rule_37a, rule_37b],
    &[rule_38a, rule_38b],
    &[rule_39a, rule_39b],
    &[rule_40a, rule_40b],
    &[rule_41],
    &[rule_42],
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sastrawi_functional_stemmer_suite_matches_upstream_cases() {
        let custom_dict = [
            "hancur",
            "benar",
            "apa",
            "siapa",
            "jubah",
            "baju",
            "beli",
            "celana",
            "hantu",
            "jual",
            "buku",
            "milik",
            "kulit",
            "sakit",
            "kasih",
            "buang",
            "suap",
            "nilai",
            "beri",
            "rambut",
            "adu",
            "suara",
            "daerah",
            "ajar",
            "kerja",
            "ternak",
            "asing",
            "raup",
            "gerak",
            "puruk",
            "terbang",
            "lipat",
            "ringkas",
            "warna",
            "yakin",
            "bangun",
            "fitnah",
            "vonis",
            "baru",
            "tangkap",
            "kupas",
            "minum",
            "pukul",
            "cinta",
            "dua",
            "dahulu",
            "jauh",
            "jarah",
            "ziarah",
            "nuklir",
            "nasihat",
            "gila",
            "hajar",
            "qasar",
            "udara",
            "populer",
            "yoga",
            "adil",
            "rumah",
            "muka",
            "labuh",
            "tarung",
            "tebar",
            "indah",
            "daya",
            "untung",
            "sepuluh",
            "ekonomi",
            "makmur",
            "telah",
            "serta",
            "percaya",
            "pengaruh",
            "kritik",
            "seko",
            "sekolah",
            "tahan",
            "capa",
            "capai",
            "mula",
            "mulai",
            "petan",
            "tani",
            "aba",
            "abai",
            "balas",
            "balik",
            "peran",
            "medan",
            "syukur",
            "syarat",
            "bom",
            "promosi",
            "proteksi",
            "prediksi",
            "kaji",
            "sembunyi",
            "langgan",
            "laku",
            "baik",
            "terang",
            "iman",
            "bisik",
            "taat",
            "puas",
            "makan",
            "nyala",
            "nyanyi",
            "nyata",
            "nyawa",
            "rata",
            "lembut",
            "ligas",
            "budaya",
            "karya",
            "ideal",
            "final",
            "tiru",
            "sepak",
            "kuasa",
            "malaikat",
            "nikmat",
            "stabil",
            "transkripsi",
            "lewat",
            "nganga",
            "allah",
        ];

        let seg = MalayIndonesianSegmenter::with_options(
            MalayIndonesianOptions::new().with_replace_roots(custom_dict),
        )
        .unwrap();

        let pairs = [
            ("mei", "mei"),
            ("bui", "bui"),
            ("nilai", "nilai"),
            ("hancurlah", "hancur"),
            ("benarkah", "benar"),
            ("apatah", "apa"),
            ("siapapun", "siapa"),
            ("jubahku", "jubah"),
            ("bajumu", "baju"),
            ("celananya", "celana"),
            ("hantui", "hantu"),
            ("belikan", "beli"),
            ("jualan", "jual"),
            ("bukumukah", "buku"),
            ("miliknyalah", "milik"),
            ("kulitkupun", "kulit"),
            ("berikanku", "beri"),
            ("sakitimu", "sakit"),
            ("beriannya", "beri"),
            ("kasihilah", "kasih"),
            ("dibuang", "buang"),
            ("kesakitan", "sakit"),
            ("sesuap", "suap"),
            ("beradu", "adu"),
            ("berambut", "rambut"),
            ("bersuara", "suara"),
            ("berdaerah", "daerah"),
            ("belajar", "ajar"),
            ("bekerja", "kerja"),
            ("beternak", "ternak"),
            ("terasing", "asing"),
            ("teraup", "raup"),
            ("tergerak", "gerak"),
            ("terpuruk", "puruk"),
            ("teterbang", "terbang"),
            ("melipat", "lipat"),
            ("meringkas", "ringkas"),
            ("mewarnai", "warna"),
            ("meyakinkan", "yakin"),
            ("membangun", "bangun"),
            ("memfitnah", "fitnah"),
            ("memvonis", "vonis"),
            ("memperbarui", "baru"),
            ("mempelajari", "ajar"),
            ("meminum", "minum"),
            ("memukul", "pukul"),
            ("mencinta", "cinta"),
            ("mendua", "dua"),
            ("menjauh", "jauh"),
            ("menziarah", "ziarah"),
            ("menuklir", "nuklir"),
            ("menangkap", "tangkap"),
            ("menggila", "gila"),
            ("menghajar", "hajar"),
            ("mengqasar", "qasar"),
            ("mengudara", "udara"),
            ("mengupas", "kupas"),
            ("menyuarakan", "suara"),
            ("mempopulerkan", "populer"),
            ("pewarna", "warna"),
            ("peyoga", "yoga"),
            ("peradilan", "adil"),
            ("perumahan", "rumah"),
            ("permuka", "muka"),
            ("perdaerah", "daerah"),
            ("pembangun", "bangun"),
            ("pemfitnah", "fitnah"),
            ("pemvonis", "vonis"),
            ("peminum", "minum"),
            ("pemukul", "pukul"),
            ("pencinta", "cinta"),
            ("pendahulu", "dahulu"),
            ("penjarah", "jarah"),
            ("penziarah", "ziarah"),
            ("penasihat", "nasihat"),
            ("penangkap", "tangkap"),
            ("penggila", "gila"),
            ("penghajar", "hajar"),
            ("pengqasar", "qasar"),
            ("pengudara", "udara"),
            ("pengupas", "kupas"),
            ("penyuara", "suara"),
            ("pelajar", "ajar"),
            ("pelabuhan", "labuh"),
            ("petarung", "tarung"),
            ("terpercaya", "percaya"),
            ("pekerja", "kerja"),
            ("peserta", "serta"),
            ("mempengaruhi", "pengaruh"),
            ("mengkritik", "kritik"),
            ("bersekolah", "sekolah"),
            ("bertahan", "tahan"),
            ("mencapai", "capai"),
            ("dimulai", "mulai"),
            ("petani", "tani"),
            ("terabai", "abai"),
            ("mensyaratkan", "syarat"),
            ("mensyukuri", "syukur"),
            ("mengebom", "bom"),
            ("mempromosikan", "promosi"),
            ("memproteksi", "proteksi"),
            ("memprediksi", "prediksi"),
            ("pengkajian", "kaji"),
            ("pengebom", "bom"),
            ("bersembunyi", "sembunyi"),
            ("bersembunyilah", "sembunyi"),
            ("pelanggan", "langgan"),
            ("pelaku", "laku"),
            ("pelangganmukah", "langgan"),
            ("pelakunyalah", "laku"),
            ("perbaikan", "baik"),
            ("kebaikannya", "baik"),
            ("bisikan", "bisik"),
            ("menerangi", "terang"),
            ("berimanlah", "iman"),
            ("memuaskan", "puas"),
            ("berpelanggan", "langgan"),
            ("bermakanan", "makan"),
            ("menyala", "nyala"),
            ("menyanyikan", "nyanyi"),
            ("menyatakannya", "nyata"),
            ("penyanyi", "nyanyi"),
            ("penyawaan", "nyawa"),
            ("rerata", "rata"),
            ("lelembut", "lembut"),
            ("lemigas", "ligas"),
            ("kinerja", "kerja"),
            ("buku-buku", "buku"),
            ("berbalas-balasan", "balas"),
            ("bolak-balik", "bolak-balik"),
            ("memberdayakan", "daya"),
            ("persemakmuran", "makmur"),
            ("keberuntunganmu", "untung"),
            ("kesepersepuluhnya", "sepuluh"),
            ("Perekonomian", "ekonomi"),
            ("menahan", "tahan"),
            ("peranan", "peran"),
            ("memberikan", "beri"),
            ("medannya", "medan"),
            ("idealis", "ideal"),
            ("idealisme", "ideal"),
            ("finalisasi", "final"),
            ("penstabilan", "stabil"),
            ("pentranskripsi", "transkripsi"),
            ("mentaati", "taat"),
            ("meniru-nirukan", "tiru"),
            ("menyepak-nyepak", "sepak"),
            ("melewati", "lewat"),
            ("menganga", "nganga"),
            ("kupukul", "pukul"),
            ("kauhajar", "hajar"),
            ("kuasa-Mu", "kuasa"),
            ("malaikat-malaikat-Nya", "malaikat"),
            ("nikmat-Ku", "nikmat"),
            ("allah-lah", "allah"),
            ("marwan", "marwan"),
            ("subarkah", "subarkah"),
        ];

        for (word, expected) in pairs {
            assert_eq!(
                seg.stem_word(word),
                expected,
                "Sastrawi stem mismatch on '{word}'"
            );
        }

        // Verify helper specifications.
        assert!(is_precedence_adjusted("bersekolah"));
        assert!(is_precedence_adjusted("mencapai"));
        assert!(!is_invalid_affix_pair("melakukan"));
        assert!(!is_invalid_affix_pair("ketahui"));
        assert!(is_invalid_affix_pair("kebaikan"));
    }

    #[test]
    fn clitic_split_detaches_only_verified_clitics_and_protects_pelaku_and_oov() {
        let seg = MalayIndonesianSegmenter::with_options(
            MalayIndonesianOptions::new()
                .with_replace_roots(["buku", "pukul", "laku", "langgan", "untung", "baik"]),
        )
        .unwrap();

        let text = "kupukul bukumukah pelaku pelangganmukah Subarkah Jokowi-Ahok buku-buku";
        let view = NormalizedView::identity(text);
        let spans = seg
            .segment_normalized(
                &view,
                SegmentationGranularity::CliticSplit,
                &SegmenterLimits::default(),
            )
            .unwrap();
        let tokens: Vec<&str> = spans.iter().map(|s| &text[s.orig_span.clone()]).collect();
        let lemmas: Vec<&str> = spans
            .iter()
            .map(|s| s.lemma.as_deref().unwrap_or(""))
            .collect();

        assert_eq!(
            tokens,
            vec![
                "ku",
                "pukul",
                "buku",
                "mu",
                "kah",
                "pelaku",
                "pelanggan",
                "mu",
                "kah",
                "Subarkah",
                "Jokowi",
                "-",
                "Ahok",
                "buku-buku",
            ]
        );
        assert_eq!(
            lemmas,
            vec![
                "ku", "pukul", "buku", "mu", "kah", "laku", "langgan", "mu", "kah", "subarkah",
                "jokowi", "-", "ahok", "buku",
            ]
        );
    }
}
