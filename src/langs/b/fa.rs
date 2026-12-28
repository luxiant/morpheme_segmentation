//! Persian (`fa`) `Hazm`-compatible monotonic RTL normalizer, verb/noun lemmatizer, and clitic segmenter.
//!
//! Combines `Hazm` (`MIT`) rule-based character normalization (excluding multi-word `"﷽"` expansion
//! and destructive whitespace edits), `Conjugation` verb inflection reverse-mapping, suffix
//! stemming, and root-verified pronominal/copula enclitic splitting with `spaCy` v3.8.21 Persian
//! abbreviations, clitic exceptions, stop words, `like_num`, and right-to-left `WritingSystem`.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(feature = "bundled-dicts")]
use std::sync::OnceLock;

use spacy_infra::error::{Result, SpacyError};

use crate::chunk::line_chunk_ranges;
use crate::engines::affix_fst::{
    AnalyzedMorpheme, AnalyzedWord, MonotonicEditBuilder, MorphemeRole, RtlCharNormalizer,
    ScannedTokenKind, StaticExceptionPiece, StaticWordException, WordPunctScanner,
    WordPunctScannerConfig, project_analyzed_words,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::b::fa_lex;
use crate::lexicon::{BoundedResourceLoader, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-2 — Exclude Hazm statistical and neural POS/dependency taggers; retain pure deterministic rules.
// DD:F-3 — Forbid space insertion/deletion and multi-word Basmala expansion in Stage 1 RTL normalization.
// DD:F-4 — Share immutable Persian verb, abbreviation, and Double-Array Trie buffers via OnceLock<Arc<_>>.
// DD:DQ-5 — Decompress MIT Hazm core lexicon (<= 1.8 MB uncompressed, <= 2 MiB cap) from bundled zlib bytes.
// DD:DQ-10 — Preserve Cow::Borrowed fast path on normalized Persian text and project edits monotonically.
// DD:DQ-47 — Scan newline chunks with WordPunctScanner and project AnalyzedWord across 3 granularities.
// DD:DQ-51 — Implement Hazm Conjugation verb lemmatizer, noun suffix stemmer, ZWNJ preservation, and clitic split.
// DD:DQ-53 — Support external full words.dat loading via BoundedResourceLoader and reject dictionary-less init.

pub use fa_lex::{FA_STOP_WORDS, fa_like_num};

#[cfg(feature = "bundled-dicts")]
static BUNDLED_FA_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/fa_words.zlib");

#[derive(Debug)]
struct PersianLexiconData {
    words_trie: SafeDoubleArrayTrie,
    verb_lemmas: BTreeMap<Box<str>, Box<str>>,
    abbreviations: Box<[Box<str>]>,
}

#[cfg(feature = "bundled-dicts")]
static BUNDLED_FA_LEXICON: OnceLock<Arc<PersianLexiconData>> = OnceLock::new();

static FA_BASE_NORMALIZER: std::sync::OnceLock<RtlCharNormalizer> = std::sync::OnceLock::new();

fn cached_fa_char_normalizer() -> Result<RtlCharNormalizer> {
    if let Some(existing) = FA_BASE_NORMALIZER.get() {
        return Ok(existing.clone());
    }
    let built = RtlCharNormalizer::new(
        fa_lex::FA_CHAR_DELETIONS.iter().copied(),
        fa_lex::FA_CHAR_REPLACEMENTS.iter().copied(),
        Vec::<((char, char), &str)>::new(),
        true,
    )?;
    if FA_BASE_NORMALIZER.set(built.clone()).is_err()
        && let Some(raced) = FA_BASE_NORMALIZER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_persian_lexicon() -> Result<Arc<PersianLexiconData>> {
    if let Some(existing) = BUNDLED_FA_LEXICON.get() {
        return Ok(Arc::clone(existing));
    }

    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_FA_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;

    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Persian dictionary is not valid UTF-8: {e}"),
    })?;

    let parsed = Arc::new(parse_bundled_fa_sections(text)?);
    if BUNDLED_FA_LEXICON.set(Arc::clone(&parsed)).is_err()
        && let Some(raced) = BUNDLED_FA_LEXICON.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(parsed)
}

#[cfg(feature = "bundled-dicts")]
fn parse_bundled_fa_sections(text: &str) -> Result<PersianLexiconData> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        Verbs,
        Abbrs,
        PosWords,
        ZeroWords,
    }

    let mut sec = Section::None;
    let mut verbs: Vec<String> = Vec::new();
    let mut abbrs: Vec<Box<str>> = Vec::new();
    let mut word_map: BTreeMap<&str, u32> = BTreeMap::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "#VERBS" => {
                sec = Section::Verbs;
                continue;
            }
            "#ABBRS" => {
                sec = Section::Abbrs;
                continue;
            }
            "#POS_WORDS" => {
                sec = Section::PosWords;
                continue;
            }
            "#ZERO_WORDS" => {
                sec = Section::ZeroWords;
                continue;
            }
            _ => {}
        }

        match sec {
            Section::None => {
                return Err(SpacyError::Config(String::from(
                    "malformed bundled Persian lexicon: entry encountered before section header",
                )));
            }
            Section::Verbs => verbs.push(String::from(trimmed)),
            Section::Abbrs => {
                if !trimmed.chars().any(char::is_whitespace) {
                    abbrs.push(Box::from(trimmed));
                }
            }
            Section::PosWords => {
                word_map.insert(trimmed, 2);
            }
            Section::ZeroWords => {
                word_map.entry(trimmed).or_insert(1);
            }
        }
    }

    let sorted_entries: Vec<(&str, u32)> = word_map.into_iter().collect();
    let words_trie = SafeDoubleArrayTrie::from_sorted_entries(&sorted_entries)?;
    let verb_lemmas = build_hazm_verb_map(&verbs);

    Ok(PersianLexiconData {
        words_trie,
        verb_lemmas,
        abbreviations: abbrs.into_boxed_slice(),
    })
}

/// Configuration options for [`PersianHazmSegmenter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersianHazmOptions {
    /// When `true` (default), root-verified attached pronominal enclitics (`-م`, `-ت`, `-ش`,
    /// `-مان`, `-تان`, `-شان`, `-ام`, `-ات`, `-اش`) and copula enclitics (`-ست`, `-یم`, `-ید`,
    /// `-ند`, `-اند`) detach in [`SegmentationGranularity::CliticSplit`].
    pub split_clitics: bool,
    /// Additional in-memory lexical words merged onto the active word dictionary (`serializable = true`).
    pub extra_words: Vec<String>,
    /// Complete in-memory replacement word dictionary (`serializable = true`).
    pub replace_words: Option<Vec<String>>,
    /// Additional in-memory `past#present` verb entries merged onto the verb conjugator (`serializable = true`).
    pub extra_verbs: Vec<String>,
    /// Complete in-memory replacement `past#present` verb list (`serializable = true`).
    pub replace_verbs: Option<Vec<String>>,
    /// External `words.dat` (TSV `word\tfreq\tpos` or plain UTF-8 lines) merged via
    /// [`BoundedResourceLoader`] (`serializable = false`).
    pub extra_words_paths: Vec<PathBuf>,
    /// External `words.dat` file replacing the base word lexicon via [`BoundedResourceLoader`]
    /// (`serializable = false`).
    pub replace_words_path: Option<PathBuf>,
    /// External `verbs.dat` file replacing the base verb table via [`BoundedResourceLoader`]
    /// (`serializable = false`).
    pub replace_verbs_path: Option<PathBuf>,
    /// Resource bounds enforced when loading external `words.dat` or `verbs.dat` files.
    pub limits: SegmenterLimits,
}

impl Default for PersianHazmOptions {
    fn default() -> Self {
        Self {
            split_clitics: true,
            extra_words: Vec::new(),
            replace_words: None,
            extra_verbs: Vec::new(),
            replace_verbs: None,
            extra_words_paths: Vec::new(),
            replace_words_path: None,
            replace_verbs_path: None,
            limits: SegmenterLimits::default(),
        }
    }
}

impl PersianHazmOptions {
    /// Creates default [`PersianHazmOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables or disables pronominal and copula enclitic splitting in
    /// [`SegmentationGranularity::CliticSplit`].
    #[must_use]
    pub const fn with_split_clitics(mut self, split_clitics: bool) -> Self {
        self.split_clitics = split_clitics;
        self
    }

    /// Appends additional in-memory Persian words onto the active word lexicon.
    #[must_use]
    pub fn with_extra_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extra_words.extend(words.into_iter().map(Into::into));
        self
    }

    /// Replaces the base Persian word lexicon with an explicit in-memory word collection.
    #[must_use]
    pub fn with_replace_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.replace_words = Some(words.into_iter().map(Into::into).collect());
        self
    }

    /// Appends additional in-memory `past#present` verb entries onto the active verb conjugator.
    #[must_use]
    pub fn with_extra_verbs<I, S>(mut self, verbs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extra_verbs.extend(verbs.into_iter().map(Into::into));
        self
    }

    /// Replaces the base `past#present` verb list with an explicit in-memory collection.
    #[must_use]
    pub fn with_replace_verbs<I, S>(mut self, verbs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.replace_verbs = Some(verbs.into_iter().map(Into::into).collect());
        self
    }

    /// Appends an external `words.dat` or UTF-8 word-list file path loaded via
    /// [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_extra_words_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.extra_words_paths.push(path.into());
        self
    }

    /// Replaces the base word lexicon with an external full `words.dat` file path loaded via
    /// [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_replace_words_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.replace_words_path = Some(path.into());
        self
    }

    /// Replaces the base verb list with an external `verbs.dat` file path loaded via
    /// [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_replace_verbs_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.replace_verbs_path = Some(path.into());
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
        !self.extra_words_paths.is_empty()
            || self.replace_words_path.is_some()
            || self.replace_verbs_path.is_some()
    }
}

/// Pure-Rust Persian (`fa`) monotonic RTL normalizer, `Hazm` verb/noun lemmatizer, and clitic segmenter.
#[derive(Debug, Clone)]
pub struct PersianHazmSegmenter {
    split_clitics: bool,
    char_normalizer: RtlCharNormalizer,
    scanner: WordPunctScanner,
    lexicon: Arc<PersianLexiconData>,
}

impl PersianHazmSegmenter {
    /// Constructs a [`PersianHazmSegmenter`] with default options and the bundled `Hazm` lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled.
    pub fn new() -> Result<Self> {
        Self::with_options(PersianHazmOptions::new())
    }

    /// Constructs a [`PersianHazmSegmenter`] from explicit [`PersianHazmOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled and no custom or external
    /// Persian lexicon is supplied.
    pub fn with_options(options: PersianHazmOptions) -> Result<Self> {
        let char_normalizer = cached_fa_char_normalizer()?;
        let lexicon = resolve_persian_lexicon(&options, &char_normalizer)?;
        let scanner = build_persian_scanner(&lexicon.abbreviations)?;
        Ok(Self {
            split_clitics: options.split_clitics,
            char_normalizer,
            scanner,
            lexicon,
        })
    }

    /// Returns `true` if `word` (already normalized) exists in the Persian word lexicon.
    #[must_use]
    pub fn contains_word(&self, word: &str) -> bool {
        self.lexicon.words_trie.exact_match(word).is_some()
    }

    /// Returns `true` if `word` carries positive corpus frequency (`freq > 0`) in the lexicon.
    #[must_use]
    pub fn is_positive_freq_word(&self, word: &str) -> bool {
        self.lexicon.words_trie.exact_match(word) == Some(2)
    }

    /// Resolves the `Hazm`-compatible lemma (`past#present` for conjugated verbs, singular stem
    /// for suffixed nouns/adjectives) of an already normalized Persian `word`.
    #[must_use]
    pub fn lemmatize_normalized(&self, word: &str) -> String {
        if self.contains_word(word) {
            return String::from(word);
        }
        if let Some(verb_lem) = self.lexicon.verb_lemmas.get(word) {
            return String::from(verb_lem.as_ref());
        }
        let stemmed = hazm_stem_word(word);
        if !stemmed.is_empty() && self.contains_word(&stemmed) {
            return stemmed;
        }
        String::from(word)
    }

    fn analyze_norm_word(&self, norm_line: &str, norm_span: Range<usize>) -> AnalyzedWord {
        let word = &norm_line[norm_span.clone()];

        // 1. Conjugated verb forms (including ZWNJ imperfective `می‌روم` -> `رفت#رو`, `دیده‌ام` -> `دید#بین`)
        //    Note: check `contains_word` before `verb_lemmas` in exact Hazm `Lemmatizer.lemmatize` order,
        //    except for ZWNJ-prefixed `می‌` / `نمی‌` forms which are unambiguously verbal.
        let is_mi_verb = (word.starts_with("می\u{200C}") || word.starts_with("نمی\u{200C}"))
            && self.lexicon.verb_lemmas.contains_key(word);
        if is_mi_verb || (!self.contains_word(word) && self.lexicon.verb_lemmas.contains_key(word))
        {
            let verb_lemma = self
                .lexicon
                .verb_lemmas
                .get(word)
                .map_or_else(|| String::from(word), |v| String::from(v.as_ref()));

            for &(mi_pre, tag) in &[("نمی\u{200C}", "FA_PRE_NEMI"), ("می\u{200C}", "FA_PRE_MI")]
            {
                if word.starts_with(mi_pre) && word.len() > mi_pre.len() {
                    let cut = norm_span.start + mi_pre.len();
                    return AnalyzedWord::new(norm_span.clone(), "FA_VERB")
                        .with_lemma(verb_lemma.clone())
                        .with_morphemes(vec![
                            AnalyzedMorpheme::new(MorphemeRole::Prefix, norm_span.start..cut, tag),
                            AnalyzedMorpheme::new(
                                MorphemeRole::Stem,
                                cut..norm_span.end,
                                "FA_VERB_STEM",
                            )
                            .with_lemma(verb_lemma),
                        ]);
                }
            }

            return AnalyzedWord::new(norm_span, "FA_VERB").with_lemma(verb_lemma);
        }

        // 2. Direct uninflected dictionary hit (`کتاب`, `نیست`, `آتشفشان`, etc.)
        if self.contains_word(word) {
            return AnalyzedWord::new(norm_span, "FA_LEX_WORD").with_lemma(word);
        }

        // 3. ZWNJ or unspaced plural/comparative/superlative/indefinite suffixes (`کتاب‌ها`, `کتاب‌هایی`,
        //    `بزرگ‌تر`, `بزرگ‌ترین`, `خانۀ`) without trailing pronominal/copula enclitic:
        //    stay a single token in `CliticSplit` with restored stem `lemma`, detach only in `MorphemeSplit`.
        if let Some((stem_byte_len, stem_lemma, suf_tag)) = self.try_match_non_clitic_suffix(word) {
            let cut = norm_span.start + stem_byte_len;
            if cut > norm_span.start && cut < norm_span.end {
                return AnalyzedWord::new(norm_span.clone(), "FA_SUFFIXED_NOUN")
                    .with_lemma(stem_lemma.clone())
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(
                            MorphemeRole::Stem,
                            norm_span.start..cut,
                            "FA_NOUN_STEM",
                        )
                        .with_lemma(stem_lemma),
                        AnalyzedMorpheme::new(MorphemeRole::Suffix, cut..norm_span.end, suf_tag),
                    ]);
            }
            return AnalyzedWord::new(norm_span, "FA_SUFFIXED_NOUN").with_lemma(stem_lemma);
        }

        // 4. Root-verified attached pronominal enclitics (`پدرم`, `مادرت`, `کتاب‌هایش`, `خانه‌ام`, `دوستمان`)
        //    and copula enclitics (`زیباست`, `معلمند`, `خوشحالم`).
        if let Some((stem_byte_len, stem_lemma, enclitic_lemma, enc_tag)) =
            self.try_match_verified_enclitic(word)
        {
            let cut = norm_span.start + stem_byte_len;
            let role = if self.split_clitics {
                MorphemeRole::Enclitic
            } else {
                MorphemeRole::Suffix
            };
            return AnalyzedWord::new(norm_span.clone(), "FA_CLITIC_WORD")
                .with_lemma(stem_lemma.clone())
                .with_morphemes(vec![
                    AnalyzedMorpheme::new(MorphemeRole::Stem, norm_span.start..cut, "FA_STEM")
                        .with_lemma(stem_lemma),
                    AnalyzedMorpheme::new(role, cut..norm_span.end, enc_tag)
                        .with_lemma(enclitic_lemma),
                ]);
        }

        // 5. Fallback Hazm stemmer or identity lemma
        let fallback_lemma = self.lemmatize_normalized(word);
        AnalyzedWord::new(norm_span, "FA_OOV").with_lemma(fallback_lemma)
    }

    fn try_match_non_clitic_suffix(&self, word: &str) -> Option<(usize, String, &'static str)> {
        // Handle `ۀ` (`\u{06C0}`, Heh with Yeh above -> `ه` + ezafe/indefinite)
        if let Some(head) = word.strip_suffix('\u{06C0}') {
            let restored = format!("{head}ه");
            if self.contains_word(&restored) {
                return Some((word.len(), restored, "FA_HEH_YEH"));
            }
        }

        const NON_CLITIC_SUFFIXES: &[(&str, &'static str)] = &[
            ("\u{200C}هایی", "FA_SUF_HAYI"),
            ("\u{200C}های", "FA_SUF_HAY"),
            ("\u{200C}ها", "FA_SUF_HA"),
            ("\u{200C}ترین", "FA_SUF_TARIN"),
            ("\u{200C}تری", "FA_SUF_TARI"),
            ("\u{200C}تر", "FA_SUF_TAR"),
            ("\u{200C}گری", "FA_SUF_GARI"),
            ("\u{200C}گر", "FA_SUF_GAR"),
            ("\u{200C}ای", "FA_SUF_EY"),
            ("هایی", "FA_SUF_HAYI"),
            ("های", "FA_SUF_HAY"),
            ("ها", "FA_SUF_HA"),
            ("ترین", "FA_SUF_TARIN"),
            ("تری", "FA_SUF_TARI"),
            ("تر", "FA_SUF_TAR"),
            ("گری", "FA_SUF_GARI"),
            ("گر", "FA_SUF_GAR"),
            ("ان", "FA_SUF_AN"),
            ("ین", "FA_SUF_IN"),
            ("ی", "FA_SUF_Y"),
        ];

        for &(suf, tag) in NON_CLITIC_SUFFIXES {
            if suf == "ان"
                && (word.ends_with("مان") || word.ends_with("تان") || word.ends_with("شان"))
                && self.try_match_verified_enclitic(word).is_some()
            {
                continue;
            }
            if let Some(raw_stem) = word.strip_suffix(suf) {
                let clean_stem = raw_stem.trim_end_matches('\u{200C}');
                let min_chars = if suf == "ی" { 3 } else { 2 };
                if clean_stem.chars().count() >= min_chars && self.contains_word(clean_stem) {
                    return Some((raw_stem.len(), String::from(clean_stem), tag));
                }
            }
        }
        None
    }

    fn try_match_verified_enclitic(
        &self,
        word: &str,
    ) -> Option<(usize, String, &'static str, &'static str)> {
        const ENCLITICS: &[(&str, &'static str, &'static str)] = &[
            ("\u{200C}مان", "مان", "FA_ENC_MAN"),
            ("\u{200C}تان", "تان", "FA_ENC_TAN"),
            ("\u{200C}شان", "شان", "FA_ENC_SHAN"),
            ("مان", "مان", "FA_ENC_MAN"),
            ("تان", "تان", "FA_ENC_TAN"),
            ("شان", "شان", "FA_ENC_SHAN"),
            ("\u{200C}است", "است", "FA_COP_AST"),
            ("\u{200C}اند", "اند", "FA_COP_AND"),
            ("\u{200C}ام", "ام", "FA_ENC_AM"),
            ("\u{200C}ات", "ات", "FA_ENC_AT"),
            ("\u{200C}اش", "اش", "FA_ENC_ASH"),
            ("\u{200C}ست", "ست", "FA_COP_AST"),
            ("ست", "ست", "FA_COP_AST"),
            ("یم", "یم", "FA_ENC_IM"),
            ("یت", "یت", "FA_ENC_IT"),
            ("یش", "یش", "FA_ENC_ISH"),
            ("ید", "ید", "FA_COP_ID"),
            ("ند", "ند", "FA_COP_ND"),
            ("م", "م", "FA_ENC_M"),
            ("ت", "ت", "FA_ENC_T"),
            ("ش", "ش", "FA_ENC_SH"),
        ];

        for &(enc, enc_lemma, tag) in ENCLITICS {
            let Some(raw_stem) = word.strip_suffix(enc) else {
                continue;
            };
            if raw_stem.is_empty() {
                continue;
            }
            let clean_stem = raw_stem.trim_end_matches('\u{200C}');
            if clean_stem.chars().count() < 2 {
                continue;
            }

            // Single-consonant enclitics (`م`, `ت`, `ش`) require either a positive-frequency
            // dictionary stem or a plural `-ها` / `-های` base whose singular root is in the lexicon.
            let single_char_enc = matches!(enc, "م" | "ت" | "ش");
            if (!single_char_enc && self.contains_word(clean_stem))
                || (single_char_enc && self.is_positive_freq_word(clean_stem))
            {
                return Some((raw_stem.len(), String::from(clean_stem), enc_lemma, tag));
            }

            // Check plural stem + enclitic (`کتاب‌هایم`, `کتابهایشان` -> stem `کتاب‌های`, lemma `کتاب`)
            for plural_suf in ["\u{200C}های", "های", "\u{200C}ها", "ها"] {
                if let Some(pl_base) = clean_stem.strip_suffix(plural_suf) {
                    let pl_clean = pl_base.trim_end_matches('\u{200C}');
                    if pl_clean.chars().count() >= 2 && self.contains_word(pl_clean) {
                        return Some((raw_stem.len(), String::from(pl_clean), enc_lemma, tag));
                    }
                }
            }

            // Check vowel-final stem + linker `ی` + enclitic (`خانه` / `پدرعمو` -> `پسرعمویش` -> `پسرعمو` + `یش` or `پسرعموی` + `ش`)
            if single_char_enc
                && let Some(without_yeh) = clean_stem.strip_suffix('ی')
                && without_yeh.ends_with(['ا', 'و'])
                && without_yeh.chars().count() >= 2
                && self.contains_word(without_yeh)
            {
                return Some((raw_stem.len(), String::from(without_yeh), enc_lemma, tag));
            }
        }
        None
    }
}

impl RawSegmenter for PersianHazmSegmenter {
    fn lang_code(&self) -> &str {
        "fa"
    }

    fn default_granularity(&self) -> SegmentationGranularity {
        SegmentationGranularity::CliticSplit
    }

    fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
        line_chunk_ranges(text)
    }

    fn normalize<'a>(&self, chunk: &'a str) -> Result<NormalizedView<'a>> {
        if chunk.is_empty() {
            return Ok(NormalizedView::identity(chunk));
        }

        // Pass 1: Character-level monotonic folding (`ك/ي -> ک/ی`, diacritic/Tatweel deletion,
        // repeated ZWNJ collapse, whitespace-free Unicode ligatures excluding `"﷽"`).
        let base_view = self.char_normalizer.normalize(chunk)?;

        // Pass 2: Monotonic intra-word ZWNJ insertion on unspaced `هها` (`جمعهها` -> `جمعه‌ها`)
        // and unspaced `می`/`نمی` verbal prefixes (`میروم` -> `می‌روم`) without inserting or
        // deleting any whitespace characters.
        apply_persian_zwnj_fixes(chunk, base_view, &self.lexicon.verb_lemmas)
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
                ScannedTokenKind::Exception(exc_idx) => {
                    let mut exc_word =
                        self.scanner
                            .expand_exception(norm_line, tok.span.clone(), exc_idx)?;
                    if !self.split_clitics {
                        for m in &mut exc_word.morphemes {
                            if m.role == MorphemeRole::Enclitic {
                                m.role = MorphemeRole::Suffix;
                            } else if m.role == MorphemeRole::Proclitic {
                                m.role = MorphemeRole::Prefix;
                            }
                        }
                    }
                    // Populate missing lemmas on exception pieces using Hazm stemmer/lemmatizer.
                    for m in &mut exc_word.morphemes {
                        if m.lemma.is_none() {
                            let piece_str = &norm_line[m.orig_span.clone()];
                            let cleaned = piece_str.trim_matches('\u{200C}');
                            let lem = if m.role == MorphemeRole::Stem {
                                self.lemmatize_normalized(cleaned)
                            } else {
                                m.norm_form
                                    .as_deref()
                                    .map_or_else(|| String::from(cleaned), String::from)
                            };
                            m.lemma = Some(lem.into_boxed_str());
                        }
                    }
                    if exc_word.lemma.is_none() {
                        let stem_lem = exc_word
                            .morphemes
                            .iter()
                            .find(|m| m.role == MorphemeRole::Stem)
                            .and_then(|m| m.lemma.clone())
                            .or_else(|| exc_word.norm_form.clone())
                            .unwrap_or_else(|| {
                                self.lemmatize_normalized(&norm_line[tok.span])
                                    .into_boxed_str()
                            });
                        exc_word.lemma = Some(stem_lem);
                    }
                    exc_word
                }
                ScannedTokenKind::Word => self.analyze_norm_word(norm_line, tok.span),
                ScannedTokenKind::Numeric => {
                    let slice = &norm_line[tok.span.clone()];
                    AnalyzedWord::new(tok.span, "FA_NUM").with_lemma(slice)
                }
                ScannedTokenKind::UrlOrEmail => {
                    let slice = &norm_line[tok.span.clone()];
                    AnalyzedWord::new(tok.span, "FA_URL").with_lemma(slice)
                }
                ScannedTokenKind::Punct | ScannedTokenKind::Symbol => {
                    let slice = &norm_line[tok.span.clone()];
                    AnalyzedWord::new(tok.span, "FA_PUNCT").with_lemma(slice)
                }
            };

            if let Some(projected) = project_word_coords_to_original(view, norm_analyzed)? {
                orig_words.push(projected);
            }
        }

        project_analyzed_words(orig_text, &orig_words, granularity)
    }
}

fn project_word_coords_to_original(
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

fn apply_persian_zwnj_fixes<'a>(
    original: &'a str,
    base_view: NormalizedView<'a>,
    verb_lemmas: &BTreeMap<Box<str>, Box<str>>,
) -> Result<NormalizedView<'a>> {
    let base_str = base_view.as_str();
    // Fast check: only scan further if `هها`, `می`, or boundary ZWNJ actually occurs.
    let needs_check = base_str.contains("هها")
        || base_str.contains("می")
        || base_str.starts_with('\u{200C}')
        || base_str.ends_with('\u{200C}')
        || base_str.contains(" \u{200C}")
        || base_str.contains("\u{200C} ");

    if !needs_check {
        return Ok(base_view);
    }

    // Build character-by-character view directly from `original` when ZWNJ fixes fire,
    // first checking on `base_str` whether any ZWNJ fix is actually triggered.
    let zwnj_insert_positions = find_zwnj_fix_positions(base_str, verb_lemmas);
    let boundary_zwnj_deletes = find_boundary_zwnj_deletes(base_str);

    if zwnj_insert_positions.is_empty() && boundary_zwnj_deletes.is_empty() {
        return Ok(base_view);
    }

    // Reconstruct a single combined monotonic edit pass from `original` so `NormalizedView`
    // maps directly from final normalized coordinates back to `original` in O(log E).
    if !base_view.is_modified() {
        let mut builder = MonotonicEditBuilder::new(original);
        let mut cursor = 0usize;
        while cursor < original.len() {
            let Some(ch) = original[cursor..].chars().next() else {
                break;
            };
            let ch_len = ch.len_utf8();
            if boundary_zwnj_deletes.binary_search(&cursor).is_ok() {
                builder.push_delete(ch_len)?;
            } else if zwnj_insert_positions
                .binary_search(&(cursor + ch_len))
                .is_ok()
            {
                let mut repl = String::with_capacity(ch_len + 3);
                repl.push(ch);
                repl.push('\u{200C}');
                builder.push_replace(ch_len, &repl)?;
            } else {
                builder.push_unchanged(ch_len)?;
            }
            cursor += ch_len;
        }
        return builder.finish();
    }

    // Compose `base_view` edits with Pass 2 ZWNJ edits via `project_to_original` per character of `base_str`.
    let mut builder = MonotonicEditBuilder::new(original);
    let mut norm_cursor = 0usize;
    let mut last_orig_end = 0usize;

    while norm_cursor < base_str.len() {
        let Some(ch) = base_str[norm_cursor..].chars().next() else {
            break;
        };
        let ch_len = ch.len_utf8();
        let next_norm = norm_cursor + ch_len;
        let orig_range = base_view.project_to_original(norm_cursor..next_norm)?;

        if orig_range.start > last_orig_end {
            builder.push_delete(orig_range.start - last_orig_end)?;
            last_orig_end = orig_range.start;
        }

        if orig_range.end > last_orig_end {
            // Normal 1->1 or 2->1 segment owning `last_orig_end..orig_range.end`
            let span_len = orig_range.end - last_orig_end;
            // Check if a multi-char ligature expansion spans further in `base_str`
            let mut group_norm_end = next_norm;
            while group_norm_end < base_str.len() {
                let Some(nch) = base_str[group_norm_end..].chars().next() else {
                    break;
                };
                let probe = base_view
                    .project_to_original(group_norm_end..(group_norm_end + nch.len_utf8()))?;
                if probe == orig_range {
                    group_norm_end += nch.len_utf8();
                } else {
                    break;
                }
            }

            let mut out_piece = String::new();
            let mut sub_cur = norm_cursor;
            while sub_cur < group_norm_end {
                let Some(sch) = base_str[sub_cur..].chars().next() else {
                    break;
                };
                let slen = sch.len_utf8();
                if boundary_zwnj_deletes.binary_search(&sub_cur).is_err() {
                    out_piece.push(sch);
                    if zwnj_insert_positions
                        .binary_search(&(sub_cur + slen))
                        .is_ok()
                    {
                        out_piece.push('\u{200C}');
                    }
                }
                sub_cur += slen;
            }

            if out_piece.is_empty() {
                builder.push_delete(span_len)?;
            } else {
                builder.push_replace(span_len, &out_piece)?;
            }
            last_orig_end = orig_range.end;
            norm_cursor = group_norm_end;
            continue;
        }

        norm_cursor = next_norm;
    }

    if last_orig_end < original.len() {
        builder.push_delete(original.len() - last_orig_end)?;
    }

    builder.finish()
}

fn find_boundary_zwnj_deletes(text: &str) -> Vec<usize> {
    let mut deletes = Vec::new();
    let mut prev_ws = true;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for (i, &(byte_idx, ch)) in chars.iter().enumerate() {
        let next_ws = chars
            .get(i + 1)
            .map_or(true, |&(_, nch)| nch.is_whitespace());
        if ch == '\u{200C}' && (prev_ws || next_ws) {
            deletes.push(byte_idx);
        }
        if ch != '\u{200C}' {
            prev_ws = ch.is_whitespace();
        }
    }
    deletes
}

fn find_zwnj_fix_positions(text: &str, verb_lemmas: &BTreeMap<Box<str>, Box<str>>) -> Vec<usize> {
    let mut positions: BTreeSet<usize> = BTreeSet::new();
    let mut word_start: Option<usize> = None;

    for (idx, ch) in text.char_indices() {
        let is_word = !ch.is_whitespace() && !is_fa_boundary_punct(ch);
        if is_word {
            if word_start.is_none() {
                word_start = Some(idx);
            }
        } else if let Some(ws) = word_start.take() {
            inspect_word_for_zwnj_insert(text, ws..idx, verb_lemmas, &mut positions);
        }
    }
    if let Some(ws) = word_start {
        inspect_word_for_zwnj_insert(text, ws..text.len(), verb_lemmas, &mut positions);
    }

    positions.into_iter().collect()
}

fn inspect_word_for_zwnj_insert(
    text: &str,
    span: Range<usize>,
    verb_lemmas: &BTreeMap<Box<str>, Box<str>>,
    positions: &mut BTreeSet<usize>,
) {
    let w = &text[span.clone()];
    // 1. Unspaced `نمی` / `می` verb prefix (`میروم` -> `می‌روم`, `نمیروم` -> `نمی‌روم`)
    for pre in ["نمی", "می"] {
        if let Some(rest) = w.strip_prefix(pre)
            && !rest.is_empty()
            && !rest.starts_with('\u{200C}')
        {
            let candidate = format!("{pre}\u{200C}{rest}");
            if verb_lemmas.contains_key(candidate.as_str()) {
                positions.insert(span.start + pre.len());
                break;
            }
        }
    }

    // 2. Unspaced `هها` plural (`جمعهها` -> `جمعه‌ها`, `نامههای` -> `نامه‌های`)
    for suf in ["ههایی", "ههای", "هها"] {
        if w.ends_with(suf) && w.chars().count() > suf.chars().count() {
            let heh_end = span.end - suf.len() + 'ه'.len_utf8();
            positions.insert(heh_end);
            break;
        }
    }
}

fn is_fa_boundary_punct(ch: char) -> bool {
    ch.is_ascii_punctuation()
        || matches!(
            ch,
            '،' | '؛' | '؟' | '«' | '»' | '۔' | '\u{2018}'..='\u{201F}' | '…'
        )
}

#[cfg(feature = "bundled-dicts")]
static FA_DEFAULT_SCANNER: std::sync::OnceLock<WordPunctScanner> = std::sync::OnceLock::new();

fn build_persian_scanner(abbrs: &[Box<str>]) -> Result<WordPunctScanner> {
    #[cfg(feature = "bundled-dicts")]
    if let Some(bundled) = BUNDLED_FA_LEXICON.get()
        && std::ptr::eq(abbrs, bundled.abbreviations.as_ref())
    {
        if let Some(cached) = FA_DEFAULT_SCANNER.get() {
            return Ok(cached.clone());
        }
        let built = compile_persian_scanner(abbrs)?;
        if FA_DEFAULT_SCANNER.set(built.clone()).is_err()
            && let Some(raced) = FA_DEFAULT_SCANNER.get()
        {
            return Ok(raced.clone());
        }
        return Ok(built);
    }
    compile_persian_scanner(abbrs)
}

fn compile_persian_scanner(abbrs: &[Box<str>]) -> Result<WordPunctScanner> {
    let mut exceptions: Vec<StaticWordException> =
        Vec::with_capacity(fa_lex::FA_TOKENIZER_EXCEPTIONS.len() + abbrs.len());
    let mut seen: BTreeSet<&str> = BTreeSet::new();

    for exc in fa_lex::FA_TOKENIZER_EXCEPTIONS {
        seen.insert(exc.surface);
        exceptions.push(*exc);
    }

    for abbr in abbrs {
        let s = abbr.as_ref();
        if !s.is_empty() && !s.chars().any(char::is_whitespace) && !seen.contains(s) {
            let leaked_str: &'static str = Box::leak(String::from(s).into_boxed_str());
            let piece: &'static [StaticExceptionPiece] =
                Box::leak(Box::new([StaticExceptionPiece::new(
                    leaked_str,
                    MorphemeRole::Stem,
                )
                .with_lemma(leaked_str)]));
            seen.insert(leaked_str);
            exceptions.push(StaticWordException::unit(
                leaked_str,
                piece,
                false,
                "FA_HAZM_ABBR",
            ));
        }
    }

    // Hazm groups consecutive `؟`, `!`, `?` into one punctuation token (`!!!`).
    let cfg = WordPunctScannerConfig::new().with_group_repeated_end_punct(true);
    WordPunctScanner::with_exceptions(cfg, exceptions)
}

fn resolve_persian_lexicon(
    options: &PersianHazmOptions,
    normalizer: &RtlCharNormalizer,
) -> Result<Arc<PersianLexiconData>> {
    #[cfg(feature = "bundled-dicts")]
    {
        let has_overrides = options.replace_words.is_some()
            || options.replace_words_path.is_some()
            || options.replace_verbs.is_some()
            || options.replace_verbs_path.is_some()
            || !options.extra_words.is_empty()
            || !options.extra_verbs.is_empty()
            || !options.extra_words_paths.is_empty();
        if !has_overrides {
            return bundled_persian_lexicon();
        }
    }

    let loader = BoundedResourceLoader::new(options.limits);

    #[cfg(feature = "bundled-dicts")]
    let bundled_opt = if options.replace_words.is_none() && options.replace_words_path.is_none()
        || (options.replace_verbs.is_none() && options.replace_verbs_path.is_none())
    {
        Some(bundled_persian_lexicon()?)
    } else {
        None
    };

    #[cfg(not(feature = "bundled-dicts"))]
    if options.replace_words.is_none()
        && options.replace_words_path.is_none()
        && options.extra_words.is_empty()
        && options.extra_words_paths.is_empty()
    {
        return Err(SpacyError::Config(String::from(
            "Persian segmenter requires feature 'bundled-dicts' or explicit custom/external words in PersianHazmOptions",
        )));
    }

    let mut word_map: BTreeMap<String, u32> = BTreeMap::new();
    if let Some(ref rep_path) = options.replace_words_path {
        load_hazm_words_file(&loader, rep_path, normalizer, &mut word_map)?;
    } else if let Some(ref rep_words) = options.replace_words {
        for raw in rep_words {
            insert_normalized_fa_word(raw, 2, normalizer, &mut word_map)?;
        }
    } else {
        #[cfg(feature = "bundled-dicts")]
        if bundled_opt.is_some() {
            let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_FA_WORDS_ZLIB)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                format: "utf8",
                message: format!("bundled Persian dictionary is not valid UTF-8: {e}"),
            })?;
            let mut in_pos = false;
            let mut in_zero = false;
            for line in text.lines() {
                let t = line.trim();
                match t {
                    "#POS_WORDS" => {
                        in_pos = true;
                        in_zero = false;
                    }
                    "#ZERO_WORDS" => {
                        in_pos = false;
                        in_zero = true;
                    }
                    "#VERBS" | "#ABBRS" => {
                        in_pos = false;
                        in_zero = false;
                    }
                    _ if !t.is_empty() => {
                        if in_pos {
                            word_map.insert(String::from(t), 2);
                        } else if in_zero {
                            word_map.entry(String::from(t)).or_insert(1);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    for extra_path in &options.extra_words_paths {
        load_hazm_words_file(&loader, extra_path, normalizer, &mut word_map)?;
    }
    for extra_w in &options.extra_words {
        insert_normalized_fa_word(extra_w, 2, normalizer, &mut word_map)?;
    }

    if word_map.is_empty() {
        return Err(SpacyError::Config(String::from(
            "Persian word lexicon must contain at least one non-empty entry",
        )));
    }

    let mut verb_list: Vec<String> = if let Some(ref vpath) = options.replace_verbs_path {
        load_hazm_verbs_file(&loader, vpath, normalizer)?
    } else if let Some(ref vlist) = options.replace_verbs {
        normalize_verb_list(vlist.iter().map(String::as_str), normalizer)?
    } else {
        #[cfg(feature = "bundled-dicts")]
        {
            let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_FA_WORDS_ZLIB)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                format: "utf8",
                message: format!("bundled Persian dictionary is not valid UTF-8: {e}"),
            })?;
            let mut vs = Vec::new();
            let mut in_v = false;
            for line in text.lines() {
                let t = line.trim();
                match t {
                    "#VERBS" => in_v = true,
                    "#ABBRS" | "#POS_WORDS" | "#ZERO_WORDS" => in_v = false,
                    _ if in_v && !t.is_empty() => vs.push(String::from(t)),
                    _ => {}
                }
            }
            vs
        }
        #[cfg(not(feature = "bundled-dicts"))]
        {
            Vec::new()
        }
    };

    if !options.extra_verbs.is_empty() {
        let extras =
            normalize_verb_list(options.extra_verbs.iter().map(String::as_str), normalizer)?;
        verb_list.extend(extras);
    }

    #[cfg(feature = "bundled-dicts")]
    let abbreviations = if let Some(ref b) = bundled_opt {
        b.abbreviations.clone()
    } else {
        Vec::new().into_boxed_slice()
    };
    #[cfg(not(feature = "bundled-dicts"))]
    let abbreviations: Box<[Box<str>]> = Vec::new().into_boxed_slice();

    let sorted_entries: Vec<(&str, u32)> = word_map.iter().map(|(k, &v)| (k.as_str(), v)).collect();
    let words_trie = SafeDoubleArrayTrie::from_sorted_entries(&sorted_entries)?;
    let verb_lemmas = build_hazm_verb_map(&verb_list);

    Ok(Arc::new(PersianLexiconData {
        words_trie,
        verb_lemmas,
        abbreviations,
    }))
}

fn load_hazm_words_file(
    loader: &BoundedResourceLoader,
    path: &Path,
    normalizer: &RtlCharNormalizer,
    out: &mut BTreeMap<String, u32>,
) -> Result<()> {
    let lines = loader.read_lines_from_file(path)?;
    for line in lines.iter() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Hazm `words.dat` format: `word\tfreq\tPOS1,POS2` or plain `word`
        let mut parts = trimmed.split('\t');
        let Some(raw_word) = parts.next() else {
            continue;
        };
        let freq_val: u32 = match parts.next() {
            Some(freq_str) => match freq_str.trim().parse::<u64>() {
                Ok(n) if n > 0 => 2,
                _ => 1,
            },
            None => 2,
        };
        insert_normalized_fa_word(raw_word, freq_val, normalizer, out)?;
    }
    Ok(())
}

fn insert_normalized_fa_word(
    raw: &str,
    val: u32,
    normalizer: &RtlCharNormalizer,
    out: &mut BTreeMap<String, u32>,
) -> Result<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let norm = normalizer.normalize(trimmed)?;
    let s = norm.as_str().trim();
    if !s.is_empty() && !s.chars().any(char::is_whitespace) {
        let entry = out.entry(String::from(s)).or_insert(val);
        if val > *entry {
            *entry = val;
        }
    }
    Ok(())
}

fn load_hazm_verbs_file(
    loader: &BoundedResourceLoader,
    path: &Path,
    normalizer: &RtlCharNormalizer,
) -> Result<Vec<String>> {
    // Read raw UTF-8 bytes so `#هست` (empty past stem + `#` + present stem) is preserved rather
    // than skipped as a `#` comment line.
    let raw_bytes = loader.read_file_bytes(path)?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("external Persian verbs file is not valid UTF-8: {e}"),
    })?;
    let mut raw_lines = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == "#VERBS" {
            continue;
        }
        if trimmed.contains('#') {
            loader.limits().validate_entry_count(raw_lines.len() + 1)?;
            raw_lines.push(trimmed);
        }
    }
    normalize_verb_list(raw_lines, normalizer)
}

fn normalize_verb_list<'a>(
    iter: impl IntoIterator<Item = &'a str>,
    normalizer: &RtlCharNormalizer,
) -> Result<Vec<String>> {
    let mut set = BTreeSet::new();
    for item in iter {
        let trimmed = item.trim();
        if trimmed.contains('#') {
            let norm = normalizer.normalize(trimmed)?;
            set.insert(String::from(norm.as_str()));
        }
    }
    Ok(set.into_iter().collect())
}

// ---------------------------------------------------------------------------
// Hazm Stemmer & Single-Word Verb Conjugation Reverse-Mapper
// ---------------------------------------------------------------------------

const HAZM_STEM_SUFFIXES: &[&str] = &[
    "هایمان",
    "هایتان",
    "هایشان",
    "هایی",
    "ترین",
    "های",
    "تری",
    "گری",
    "مان",
    "تان",
    "شان",
    "\u{200C}ا",
    "ها",
    "تر",
    "گر",
    "ام",
    "ات",
    "اش",
    "ای",
    "یم",
    "ید",
    "ند",
    "ان",
    "ین",
    "\u{0654}",
    "\u{200C}",
    "ی",
    "م",
    "ت",
    "ش",
];

fn hazm_stem_word(word: &str) -> String {
    let mut current = word;
    let word_chars = current.chars().count();

    for &end in HAZM_STEM_SUFFIXES {
        if let Some(rest) = current.strip_suffix(end) {
            let end_chars = end.chars().count();
            if end_chars == 1 && word_chars.saturating_sub(end_chars) < 3 {
                continue;
            }
            current = rest;
            break;
        }
    }

    let mut owned = if let Some(head) = current.strip_suffix('\u{06C0}') {
        format!("{head}ه")
    } else {
        String::from(current)
    };
    while owned.ends_with('\u{200C}') {
        owned.pop();
    }
    owned
}

fn build_hazm_verb_map(sorted_verbs: &[String]) -> BTreeMap<Box<str>, Box<str>> {
    let mut map: BTreeMap<Box<str>, Box<str>> = BTreeMap::new();
    map.insert(Box::from("است"), Box::from("#است"));
    map.insert(Box::from("هست"), Box::from("#هست"));
    map.insert(Box::from("نیست"), Box::from("#هست"));
    for neg_hast in ["نیستم", "نیستی", "نیستیم", "نیستید", "نیستند"] {
        map.insert(Box::from(neg_hast), Box::from("#هست"));
    }

    // Forward iteration with `or_insert_with` matches Hazm's `reversed(verbs)` overwrite rule
    // (`رفت#رو` takes precedence over `رفت#روب`, `گفت#گو` over `گفت#گوی`).
    for verb in sorted_verbs {
        let Some((ri, rii_raw)) = verb.split_once('#') else {
            continue;
        };
        let lemma_box: Box<str> = Box::from(verb.as_str());

        if !ri.is_empty() {
            // Infinitive: ri + "ن"
            insert_verb_form(&mut map, format!("{ri}ن"), &lemma_box);

            // Simple past, negative past, imperfective past (`می‌`), negative imperfective past (`نمی‌`)
            for end in ["م", "ی", "", "یم", "ید", "ند"] {
                let past_base = format!("{ri}{end}");
                insert_verb_form(&mut map, past_base.clone(), &lemma_box);
                insert_verb_form(&mut map, format!("ن{past_base}"), &lemma_box);
                insert_verb_form(&mut map, format!("می\u{200C}{past_base}"), &lemma_box);
                insert_verb_form(&mut map, format!("نمی\u{200C}{past_base}"), &lemma_box);
            }

            // Single-word present perfect / participle (`دیده‌ام`, `دیده`, `می‌دیده‌ام`, `ندیده‌اند`, ...)
            for end in [
                "ه\u{200C}ام",
                "ه\u{200C}ای",
                "ه",
                "ه\u{200C}ایم",
                "ه\u{200C}اید",
                "ه\u{200C}اند",
            ] {
                let pp = format!("{ri}{end}");
                insert_verb_form(&mut map, pp.clone(), &lemma_box);
                insert_verb_form(&mut map, format!("ن{pp}"), &lemma_box);
                insert_verb_form(&mut map, format!("می\u{200C}{pp}"), &lemma_box);
                insert_verb_form(&mut map, format!("نمی\u{200C}{pp}"), &lemma_box);
            }
        }

        for rii in rii_raw.split(" یا ") {
            let rii = rii.trim();
            if rii.is_empty() || rii.chars().any(char::is_whitespace) {
                continue;
            }

            // Imperative singular (`ب` + rii, `ن` + rii; e.g. `برو`, `ببین`, `نرو`)
            if verb != "#هست" {
                insert_verb_form(&mut map, format!("ب{rii}"), &lemma_box);
                insert_verb_form(&mut map, format!("ن{rii}"), &lemma_box);
                if let Some(after_alef) = rii.strip_prefix('آ') {
                    insert_verb_form(&mut map, format!("بیا{after_alef}"), &lemma_box);
                    insert_verb_form(&mut map, format!("نیا{after_alef}"), &lemma_box);
                }
            }

            for end in ["م", "ی", "د", "یم", "ید", "ند"] {
                let pres = format!("{rii}{end}");
                insert_verb_form(&mut map, pres.clone(), &lemma_box);
                insert_verb_form(&mut map, format!("ن{pres}"), &lemma_box);
                if verb != "#هست" {
                    insert_verb_form(&mut map, format!("ب{pres}"), &lemma_box);
                    insert_verb_form(&mut map, format!("می\u{200C}{pres}"), &lemma_box);
                    insert_verb_form(&mut map, format!("نمی\u{200C}{pres}"), &lemma_box);
                    if let Some(after_alef) = pres.strip_prefix('آ') {
                        insert_verb_form(&mut map, format!("بیا{after_alef}"), &lemma_box);
                        insert_verb_form(&mut map, format!("نیا{after_alef}"), &lemma_box);
                    }
                }
            }
        }
    }

    map
}

fn insert_verb_form(map: &mut BTreeMap<Box<str>, Box<str>>, form: String, lemma: &Box<str>) {
    if !form.is_empty() {
        map.entry(form.into_boxed_str())
            .or_insert_with(|| lemma.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persian_hazm_segmenter_normalizes_monotonically_lemmatizes_verbs_and_splits_clitics() {
        let seg = PersianHazmSegmenter::with_options(
            PersianHazmOptions::new()
                .with_replace_words(["کتاب", "پدر", "مادر", "خانه", "بزرگ", "جمعه", "زیبا"])
                .with_replace_verbs(["#هست", "دید#بین", "رفت#رو", "گفت#گو"]),
        )
        .unwrap();

        // 1. Stage 1 normalization: Arabic Kaf/Yeh folding, diacritic/Tatweel deletion,
        //    unspaced `جمعهها` -> `جمعه‌ها` and `میروم` -> `می‌روم`, zero space injection.
        let raw = "حَذفِ کِتـاب‌ها و جمعهها! پدرم و مادرم بگو میروم دیده‌ام زیباست.";
        let view = seg.normalize(raw).unwrap();
        assert!(view.is_modified());
        assert!(!view.as_str().contains('\u{0640}'));
        assert!(view.as_str().contains("جمعه\u{200C}ها"));
        assert!(view.as_str().contains("می\u{200C}روم"));

        let clitic_spans = seg
            .segment_normalized(
                &view,
                SegmentationGranularity::CliticSplit,
                &SegmenterLimits::default(),
            )
            .unwrap();
        let tokens: Vec<&str> = clitic_spans
            .iter()
            .map(|s| &raw[s.orig_span.clone()])
            .collect();
        let lemmas: Vec<&str> = clitic_spans
            .iter()
            .map(|s| s.lemma.as_deref().unwrap_or(""))
            .collect();

        // Notice original UTF-8 text slices (including diacritics/Tatweel on `کِتـاب‌ها`) are preserved verbatim!
        assert_eq!(
            tokens,
            vec![
                "حَذفِ",
                "کِتـاب‌ها",
                "و",
                "جمعهها",
                "!",
                "پدر",
                "م",
                "و",
                "مادر",
                "م",
                "بگو",
                "میروم",
                "دیده‌ام",
                "زیبا",
                "ست",
                ".",
            ]
        );
        assert_eq!(lemmas[1], "کتاب");
        assert_eq!(lemmas[3], "جمعه");
        assert_eq!(lemmas[5], "پدر");
        assert_eq!(lemmas[6], "م");
        assert_eq!(lemmas[8], "مادر");
        assert_eq!(lemmas[9], "م");
        assert_eq!(lemmas[10], "گفت#گو");
        assert_eq!(lemmas[11], "رفت#رو");
        assert_eq!(lemmas[12], "دید#بین");
        assert_eq!(lemmas[13], "زیبا");
        assert_eq!(lemmas[14], "ست");
    }
}
