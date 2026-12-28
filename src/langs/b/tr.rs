//! Turkish (`tr`) `Zemberek-NLP` (`Apache-2.0`) root-attribute and morphotactic suffix-slot
//! segmenter with optional external `.dict` and `.hfstol` transducer loading.
//!
//! Excludes `Zemberek-NLP` statistical disambiguation models (`model_15k_v25.bin`), perceptron
//! normalizers, and neural components in favor of deterministic Turkish locale case-folding
//! (`'İ' <-> 'i'`, `'I' <-> 'ı'`), `RootAttribute` morphophonemic stem expansion (`Voicing`,
//! `NoVoicing`, `InverseHarmony`, `Doubling`, `LastVowelDrop`, `ProgressiveVowelDrop`,
//! `CompoundP3sgRoot`), vowel-harmony-checked nominal and verbal suffix-slot stripping over
//! [`MorphotacticFstEngine`], apostrophe inflection preservation (`İstanbul'dan`, `1914'teki`,
//! `A.B.D.'de`), and `spaCy` v3.8.21 (`MIT`) lexical defaults.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::{Result, SpacyError};

use crate::chunk::line_chunk_ranges;
use crate::engines::affix_fst::{
    AnalyzedMorpheme, AnalyzedWord, FstAnalysisFormat, MorphemeRole, MorphotacticFstEngine,
    MorphotacticRootEntry, MorphotacticSuffixRule, ScannedToken, ScannedTokenKind,
    WordPunctScanner, WordPunctScannerConfig, project_analyzed_words,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::b::tr_lex::{self, tr_char_to_uppercase, tr_fold_circumflex, tr_to_lowercase};
use crate::lexicon::{BoundedResourceLoader, FstRuntime};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-1 — Use Apache-2.0 Zemberek-NLP lexicons and MIT spaCy/TRmorph rules without copyleft assets.
// DD:F-2 — Exclude Zemberek statistical model_15k_v25.bin and neural modules; rank derivations with i64 weights.
// DD:F-3 — Preserve exact contiguous UTF-8 byte offsets across Turkish 'İ'/'ı' case-folding and apostrophe inflections.
// DD:F-4 — Cache immutable root-expanded MorphotacticFstEngine via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Validate that bundled Zemberek Turkish lexicon stays under the 2 MiB uncompressed ceiling.
// DD:DQ-11 — Enforce SegmenterLimits byte, entry, and visit bounds on external .dict and .hfstol files.
// DD:DQ-37 — Attribute Apache-2.0 Zemberek-NLP dictionary resources separately in NOTICE and README.md.
// DD:DQ-47 — Scan newline chunks with WordPunctScanner and project AnalyzedWord across 3 granularities.
// DD:DQ-61 — Activate Turkish ("tr") in Archetype B and eliminate remaining O-3 unimplemented branches.
// DD:DQ-62 — Delegate external .hfstol lookup and root+suffix-slot stripping to MorphotacticFstEngine.
// DD:DQ-63 — Implement Zemberek RootAttribute stem expansion, vowel-harmony slots, and apostrophe boundary toggles.
// DD:DQ-66 — Reject dictionary-less initialization without bundled-dicts via SpacyError::Config and track serializability.

pub use tr_lex::{TR_STOP_WORDS, tr_like_num};

#[cfg(feature = "bundled-dicts")]
static BUNDLED_TR_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/tr_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_TR_CORE: OnceLock<Arc<TurkishCoreData>> = OnceLock::new();

static TR_SCANNER: OnceLock<WordPunctScanner> = OnceLock::new();

// Zemberek RootAttribute bit positions (0..31) matching `RootAttribute.java` ordinal layout,
// with runtime-unused bits 19 and 31 encoding `special-dictionary-item-root-suffix-data` items.
const ATTR_AORIST_I: u32 = 1 << 0;
const ATTR_AORIST_A: u32 = 1 << 1;
const ATTR_PROGRESSIVE_VOWEL_DROP: u32 = 1 << 2;
const ATTR_PASSIVE_IN: u32 = 1 << 3;
const ATTR_CAUSATIVE_T: u32 = 1 << 4;
const ATTR_VOICING: u32 = 1 << 5;
const ATTR_NO_VOICING: u32 = 1 << 6;
const ATTR_INVERSE_HARMONY: u32 = 1 << 7;
const ATTR_DOUBLING: u32 = 1 << 8;
const ATTR_LAST_VOWEL_DROP: u32 = 1 << 9;
const ATTR_COMPOUND_P3SG: u32 = 1 << 10;
const ATTR_NO_SUFFIX: u32 = 1 << 11;
const ATTR_NOUN_CONS_INSERT_N: u32 = 1 << 12;
const ATTR_NO_QUOTE: u32 = 1 << 13;
const ATTR_COMPOUND_P3SG_ROOT: u32 = 1 << 14;
const ATTR_REFLEXIVE: u32 = 1 << 15;
const ATTR_RECIPROCAL: u32 = 1 << 16;
const ATTR_NON_RECIPROCAL: u32 = 1 << 17;
const ATTR_EXT: u32 = 1 << 18;
const ATTR_SPECIAL_SU_ROOT: u32 = 1 << 19;
const ATTR_DUMMY: u32 = 1 << 20;
const ATTR_IMPLICIT_DATIVE: u32 = 1 << 21;
const ATTR_IMPLICIT_PLURAL: u32 = 1 << 22;
const ATTR_IMPLICIT_P1SG: u32 = 1 << 23;
const ATTR_IMPLICIT_P2SG: u32 = 1 << 24;
const ATTR_FAMILY_MEMBER: u32 = 1 << 25;
const ATTR_PRONUNCIATION_GUESSED: u32 = 1 << 26;
const ATTR_INFORMAL: u32 = 1 << 27;
const ATTR_LOCALE_EN: u32 = 1 << 28;
const ATTR_VULGAR: u32 = 1 << 29;
const ATTR_P3SG_WITHOUT_S: u32 = 1 << 30;
const ATTR_SPECIAL_PERS_BIZ_SIZ: u32 = 1 << 31;

// Morphotactic category masks on `MorphotacticRootEntry::category_mask`.
const CAT_NOMINAL: u32 = 1 << 0;
const CAT_VERBAL: u32 = 1 << 1;
const CAT_PRONOUN: u32 = 1 << 2;
const CAT_INVARIANT: u32 = 1 << 3;

// Phonological harmony and stem-state flags on `MorphotacticRootEntry::phon_flags`.
const PHON_FRONT: u32 = 1 << 0;
const PHON_BACK: u32 = 1 << 1;
const PHON_ROUNDED: u32 = 1 << 2;
const PHON_UNROUNDED: u32 = 1 << 3;
const PHON_ENDS_VOWEL: u32 = 1 << 4;
const PHON_ENDS_CONSONANT: u32 = 1 << 5;
const PHON_ENDS_VOICELESS: u32 = 1 << 6;
const PHON_ENDS_VOICED: u32 = 1 << 7;
// Marks allomorph stems (`kitab`, `burn`, `hakk`, `atkuyruk`) that cannot stand alone without a suffix.
const PHON_BOUND_PREVOWEL: u32 = 1 << 8;
const PHON_BOUND_PROG_DROP: u32 = 1 << 9;
const PHON_BOUND_COMPOUND_ROOT: u32 = 1 << 10;

#[derive(Debug, Clone)]
struct TurkishCoreData {
    engine: MorphotacticFstEngine,
    suppletive_forms: BTreeMap<Box<str>, (Box<str>, Pos)>,
    abbr_norms: BTreeMap<Box<str>, Box<str>>,
}

fn cached_tr_scanner() -> Result<WordPunctScanner> {
    if let Some(existing) = TR_SCANNER.get() {
        return Ok(existing.clone());
    }
    let config = WordPunctScannerConfig::new()
        .with_preserve_internal_hyphen(false)
        .with_preserve_internal_apostrophe(true)
        .with_split_digit_letter_transitions(false)
        .with_group_repeated_end_punct(false);
    let built = WordPunctScanner::with_exceptions(config, tr_lex::build_tr_exceptions())?;
    if TR_SCANNER.set(built.clone()).is_err()
        && let Some(raced) = TR_SCANNER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_tr_core() -> Result<Arc<TurkishCoreData>> {
    if let Some(existing) = BUNDLED_TR_CORE.get() {
        return Ok(Arc::clone(existing));
    }
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_TR_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Turkish dictionary is not valid UTF-8: {e}"),
    })?;
    let mut roots = Vec::new();
    parse_compact_tr_tsv(text, &mut roots, None)?;
    let built = Arc::new(compile_turkish_core(roots, None)?);
    if BUNDLED_TR_CORE.set(Arc::clone(&built)).is_err()
        && let Some(raced) = BUNDLED_TR_CORE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(built)
}

/// Configuration options for [`TurkishSegmenter`].
#[derive(Debug, Clone)]
pub struct TurkishOptions {
    /// Detach apostrophe-separated case and inflection suffixes (`İstanbul'dan` -> `İstanbul` + `'dan`)
    /// under `CliticSplit` (`false` by default, matching `UD_Turkish-BOUN` and `spaCy` `tr`).
    pub split_apostrophe_case: bool,
    /// When `true`, ignores the embedded `bundled-dicts` lexicon and uses only caller-supplied roots.
    pub replace_bundled_lexicon: bool,
    /// Additional plain root words (`(root, lemma, pos)` inferred as common nouns or `-mek/-mak` verbs).
    pub additional_roots: BTreeSet<Box<str>>,
    /// Additional Zemberek `.dict` lines (`"kitap"`, `"gelmek"`, `"Ankara [P:Noun,Prop]"`).
    pub additional_dict_lines: Vec<Box<str>>,
    /// Optional path to an external UTF-8 Zemberek `.dict` file loaded via [`BoundedResourceLoader`].
    pub external_dict_path: Option<PathBuf>,
    /// Optional path to an external `.hfstol` transducer file loaded via [`FstRuntime::from_hfstol_file`].
    pub external_hfstol_path: Option<PathBuf>,
    /// Output tag format expected from [`Self::external_hfstol_path`] (`TrMorphTagged` by default).
    pub fst_format: FstAnalysisFormat,
    /// Resource and visit limits applied when loading external `.dict` or `.hfstol` files.
    pub limits: SegmenterLimits,
}

impl Default for TurkishOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl TurkishOptions {
    /// Creates default [`TurkishOptions`] (`split_apostrophe_case = false`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            split_apostrophe_case: false,
            replace_bundled_lexicon: false,
            additional_roots: BTreeSet::new(),
            additional_dict_lines: Vec::new(),
            external_dict_path: None,
            external_hfstol_path: None,
            fst_format: FstAnalysisFormat::TrMorphTagged,
            limits: SegmenterLimits::default(),
        }
    }

    /// Enables or disables apostrophe suffix splitting under `CliticSplit`.
    #[must_use]
    pub const fn with_split_apostrophe_case(mut self, split: bool) -> Self {
        self.split_apostrophe_case = split;
        self
    }

    /// Adds custom root or dictionary words on top of the active lexicon.
    #[must_use]
    pub fn with_additional_roots<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for w in words {
            let trimmed = w.as_ref().trim();
            if !trimmed.is_empty() {
                self.additional_roots.insert(Box::from(trimmed));
            }
        }
        self
    }

    /// Replaces the bundled lexicon with `words`.
    #[must_use]
    pub fn with_replace_roots<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.replace_bundled_lexicon = true;
        self.additional_roots.clear();
        self.with_additional_roots(words)
    }

    /// Appends raw Zemberek `.dict`-formatted entry lines (`"merhaba [P:Interj]"`).
    #[must_use]
    pub fn with_additional_dict_lines<I, S>(mut self, lines: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for line in lines {
            let trimmed = line.as_ref().trim();
            if !trimmed.is_empty() && !trimmed.starts_with("##") {
                self.additional_dict_lines.push(Box::from(trimmed));
            }
        }
        self
    }

    /// Replaces the bundled lexicon exclusively with raw Zemberek `.dict`-formatted lines.
    #[must_use]
    pub fn with_replace_dict_lines<I, S>(mut self, lines: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.replace_bundled_lexicon = true;
        self.additional_roots.clear();
        self.additional_dict_lines.clear();
        self.with_additional_dict_lines(lines)
    }

    /// Loads an external Zemberek `.dict` file at `path` under [`BoundedResourceLoader`] limits.
    #[must_use]
    pub fn with_external_dict_path(mut self, path: impl AsRef<Path>) -> Self {
        self.external_dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Replaces the bundled lexicon exclusively with the external Zemberek `.dict` file at `path`.
    #[must_use]
    pub fn with_replace_dict_path(mut self, path: impl AsRef<Path>) -> Self {
        self.replace_bundled_lexicon = true;
        self.external_dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Attaches an external `.hfstol` morphological transducer file at `path`.
    #[must_use]
    pub fn with_external_hfstol_path(mut self, path: impl AsRef<Path>) -> Self {
        self.external_hfstol_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Sets the [`FstAnalysisFormat`] used to decode analyses from [`Self::external_hfstol_path`].
    #[must_use]
    pub const fn with_fst_format(mut self, fst_format: FstAnalysisFormat) -> Self {
        self.fst_format = fst_format;
        self
    }

    /// Overrides [`SegmenterLimits`] applied during external file loading.
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns `true` when external filesystem paths are referenced (`is_serializable() == false`).
    #[must_use]
    pub const fn uses_external_resources(&self) -> bool {
        self.external_dict_path.is_some() || self.external_hfstol_path.is_some()
    }
}

/// Pure-Rust Turkish (`tr`) rule and root-attribute morphological segmenter.
#[derive(Debug, Clone)]
pub struct TurkishSegmenter {
    core: Arc<TurkishCoreData>,
    scanner: WordPunctScanner,
    split_apostrophe_case: bool,
}

impl TurkishSegmenter {
    /// Constructs a [`TurkishSegmenter`] with default [`TurkishOptions`] and the bundled Zemberek lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when compiled without `bundled-dicts`.
    pub fn new() -> Result<Self> {
        Self::with_options(TurkishOptions::new())
    }

    /// Constructs a [`TurkishSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] if no lexicon or `.hfstol` transducer is available, or
    /// propagates [`BoundedResourceLoader`] / [`FstRuntime`] errors on malformed external files.
    pub fn with_options(options: TurkishOptions) -> Result<Self> {
        let scanner = cached_tr_scanner()?;
        let has_custom = !options.additional_roots.is_empty()
            || !options.additional_dict_lines.is_empty()
            || options.external_dict_path.is_some()
            || options.external_hfstol_path.is_some();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon && !has_custom {
            let core = bundled_tr_core()?;
            return Ok(Self {
                core,
                scanner,
                split_apostrophe_case: options.split_apostrophe_case,
            });
        }

        let mut raw_items: Vec<RawTrLexItem> = Vec::new();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon {
            let loader = BoundedResourceLoader::new(options.limits);
            let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_TR_WORDS_ZLIB)?;
            BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                format: "utf8",
                message: format!("bundled Turkish dictionary is not valid UTF-8: {e}"),
            })?;
            parse_compact_tr_tsv(text, &mut raw_items, None)?;
        }

        #[cfg(not(feature = "bundled-dicts"))]
        if !has_custom {
            return Err(SpacyError::Config(String::from(
                "TurkishSegmenter requires `bundled-dicts` or explicit roots / external `.dict` / `.hfstol` via TurkishOptions",
            )));
        }

        for word in &options.additional_roots {
            parse_zemberek_dict_line(word, &mut raw_items)?;
        }
        for line in &options.additional_dict_lines {
            parse_zemberek_dict_line(line, &mut raw_items)?;
        }
        if let Some(ref dict_path) = options.external_dict_path {
            let loader = BoundedResourceLoader::new(options.limits);
            let lines = loader.read_lines_from_file(dict_path)?;
            for line in lines.iter() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with("##") {
                    continue;
                }
                if trimmed.contains('\t') {
                    parse_compact_tr_tsv_line(trimmed, &mut raw_items)?;
                } else {
                    parse_zemberek_dict_line(trimmed, &mut raw_items)?;
                }
            }
        }

        let external_fst = if let Some(ref fst_path) = options.external_hfstol_path {
            let fst = FstRuntime::from_hfstol_file(fst_path, &options.limits)?;
            Some((fst, options.fst_format))
        } else {
            None
        };

        if raw_items.is_empty() && external_fst.is_none() {
            return Err(SpacyError::Config(String::from(
                "TurkishSegmenter initialized with an empty lexicon and no external .hfstol transducer",
            )));
        }

        let core = Arc::new(compile_turkish_core(raw_items, external_fst)?);
        Ok(Self {
            core,
            scanner,
            split_apostrophe_case: options.split_apostrophe_case,
        })
    }

    /// Streams a [`TurkishSegmenter`] directly from a Zemberek `.dict` reader under `limits`.
    ///
    /// # Errors
    ///
    /// Propagates [`BoundedResourceLoader`] I/O, size, entry, or syntax errors.
    pub fn from_zemberek_dict_reader<R: Read>(reader: R, limits: SegmenterLimits) -> Result<Self> {
        let loader = BoundedResourceLoader::new(limits);
        let lines = loader.read_lines_from_reader(reader)?;
        let mut raw_items = Vec::new();
        for line in lines.iter() {
            let trimmed = line.trim();
            if !trimmed.is_empty() && !trimmed.starts_with("##") {
                parse_zemberek_dict_line(trimmed, &mut raw_items)?;
            }
        }
        if raw_items.is_empty() {
            return Err(SpacyError::InvalidInput(String::from(
                "Zemberek .dict stream contained zero valid entries",
            )));
        }
        let scanner = cached_tr_scanner()?;
        let core = Arc::new(compile_turkish_core(raw_items, None)?);
        Ok(Self {
            core,
            scanner,
            split_apostrophe_case: false,
        })
    }
}

impl RawSegmenter for TurkishSegmenter {
    fn lang_code(&self) -> &str {
        "tr"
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
        let text = view.as_str();
        limits.validate_input_len(text)?;
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let raw_tokens = self.scanner.scan_line(text);
        let tokens = coalesce_turkish_tokens(text, raw_tokens, &self.core.abbr_norms);

        let mut analyzed_words = Vec::with_capacity(tokens.len());
        let mut after_sentence_boundary = true;
        for tok in tokens {
            let orig_span = view.project_to_original(tok.span.clone())?;
            let surface = &text[tok.span.clone()];
            let is_mid_sentence = !after_sentence_boundary;
            let word = match tok.kind {
                ScannedTokenKind::Exception(exc_idx) => {
                    let mut w = self.scanner.expand_exception(text, orig_span, exc_idx)?;
                    if w.lemma.is_none() {
                        w = w.with_lemma(surface);
                    }
                    w
                }
                ScannedTokenKind::Punct => AnalyzedWord::new(orig_span.clone(), "TR_PUNCT")
                    .with_lemma(surface)
                    .with_upos(Pos::Punct)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(MorphemeRole::Punct, orig_span, "TR_PUNCT")
                            .with_lemma(surface)
                            .with_upos(Pos::Punct),
                    ]),
                ScannedTokenKind::Symbol => AnalyzedWord::new(orig_span.clone(), "TR_SYM")
                    .with_lemma(surface)
                    .with_upos(Pos::Sym)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(MorphemeRole::Symbol, orig_span, "TR_SYM")
                            .with_lemma(surface)
                            .with_upos(Pos::Sym),
                    ]),
                ScannedTokenKind::UrlOrEmail => self.analyze_url_or_number_with_suffix(
                    view.original(),
                    orig_span,
                    Pos::X,
                    "TR_URL",
                ),
                ScannedTokenKind::Numeric => self.analyze_url_or_number_with_suffix(
                    view.original(),
                    orig_span,
                    Pos::Num,
                    "TR_NUM",
                ),
                ScannedTokenKind::Word => {
                    self.analyze_turkish_word(view.original(), orig_span, is_mid_sentence)?
                }
            };
            if tok.kind == ScannedTokenKind::Punct
                && matches!(surface, "." | "!" | "?" | "..." | ":")
            {
                after_sentence_boundary = true;
            } else if !(tok.kind == ScannedTokenKind::Punct
                && matches!(surface, "\"" | "'" | "\u{201C}" | "\u{2018}" | "(" | "["))
            {
                after_sentence_boundary = false;
            }
            analyzed_words.push(word);
        }

        project_analyzed_words(view.original(), &analyzed_words, granularity)
    }
}

impl TurkishSegmenter {
    fn analyze_url_or_number_with_suffix(
        &self,
        orig_text: &str,
        orig_span: Range<usize>,
        base_pos: Pos,
        tag: &'static str,
    ) -> AnalyzedWord {
        let surface = &orig_text[orig_span.clone()];
        if let Some((apos_rel, apos_ch)) = find_internal_apostrophe(surface) {
            let stem_end = orig_span.start + apos_rel;
            let suf_start = stem_end;
            let base_str = &orig_text[orig_span.start..stem_end];
            let suf_role = if self.split_apostrophe_case {
                MorphemeRole::Enclitic
            } else {
                MorphemeRole::Suffix
            };
            let _ = apos_ch;
            return AnalyzedWord::new(orig_span.clone(), tag)
                .with_lemma(base_str)
                .with_upos(base_pos)
                .with_morphemes(vec![
                    AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span.start..stem_end, tag)
                        .with_lemma(base_str)
                        .with_upos(base_pos),
                    AnalyzedMorpheme::new(suf_role, suf_start..orig_span.end, "TR_APOS_CASE"),
                ]);
        }

        // Unapostrophized numeric suffix (e.g. `-4ten`, `6dan`, `2nci`, `15.30da`, `6.dan`).
        if base_pos == Pos::Num
            && let Some(split_rel) = find_numeric_alpha_tail(surface)
            && split_rel > 0
            && split_rel < surface.len()
        {
            let base_str = &surface[..split_rel];
            let suf_str = &surface[split_rel..];
            // Keep ordinal `2nci` lemma as `2.` or `2nci`? Keep clean numeric stem `base_str` when case-inflected,
            // and keep full ordinal `2nci` if `tr_like_num(surface)` is true!
            let lem = if tr_like_num(surface) {
                surface
            } else {
                base_str
            };
            let _ = suf_str;
            return AnalyzedWord::new(orig_span.clone(), tag)
                .with_lemma(lem)
                .with_upos(Pos::Num)
                .with_morphemes(vec![
                    AnalyzedMorpheme::new(
                        MorphemeRole::Stem,
                        orig_span.start..orig_span.start + split_rel,
                        tag,
                    )
                    .with_lemma(lem)
                    .with_upos(Pos::Num),
                    AnalyzedMorpheme::new(
                        MorphemeRole::Suffix,
                        orig_span.start + split_rel..orig_span.end,
                        "TR_NUM_SUFFIX",
                    ),
                ]);
        }

        AnalyzedWord::new(orig_span.clone(), tag)
            .with_lemma(surface)
            .with_upos(base_pos)
            .with_morphemes(vec![
                AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, tag)
                    .with_lemma(surface)
                    .with_upos(base_pos),
            ])
    }

    fn analyze_turkish_word(
        &self,
        orig_text: &str,
        orig_span: Range<usize>,
        is_mid_sentence: bool,
    ) -> Result<AnalyzedWord> {
        let surface = &orig_text[orig_span.clone()];

        // 1. Apostrophe-inflected proper nouns, abbreviations, and Roman numerals
        //    (`İstanbul'dan`, `Ank.'da`, `A.B.D.'de`, `TBMM'de`, `VI'da`, `Vali'nin`).
        if let Some((apos_rel, _apos_ch)) = find_internal_apostrophe(surface) {
            let stem_slice = &surface[..apos_rel];
            let tail_slice = &surface[apos_rel..];
            if !stem_slice.is_empty() && !tail_slice.is_empty() {
                let stem_end = orig_span.start + apos_rel;
                let base_lemma = self.resolve_apostrophe_stem_lemma(stem_slice);
                let suf_role = if self.split_apostrophe_case {
                    MorphemeRole::Enclitic
                } else {
                    MorphemeRole::Suffix
                };
                let mut stem_m = AnalyzedMorpheme::new(
                    MorphemeRole::Stem,
                    orig_span.start..stem_end,
                    "TR_PROPN_STEM",
                )
                .with_lemma(base_lemma.clone())
                .with_upos(Pos::Propn);
                let mut word = AnalyzedWord::new(orig_span.clone(), "TR_APOS_INFLECTED")
                    .with_lemma(base_lemma)
                    .with_upos(Pos::Propn);
                if let Some(norm_exp) = self.core.abbr_norms.get(stem_slice) {
                    stem_m = stem_m.with_norm_form(norm_exp.clone());
                }
                let suf_m =
                    AnalyzedMorpheme::new(suf_role, stem_end..orig_span.end, "TR_APOS_SUFFIX");
                word = word.with_morphemes(vec![stem_m, suf_m]);
                return Ok(word);
            }
        }

        // 2. Unapostrophized period-abbreviation inflection (`Dr.la` -> lemma `"Dr."`).
        if let Some(dot_pos) = surface.rfind('.')
            && dot_pos + 1 < surface.len()
        {
            let abbr_head = &surface[..=dot_pos];
            if self.core.abbr_norms.contains_key(abbr_head) {
                let split_at = orig_span.start + dot_pos + 1;
                return Ok(AnalyzedWord::new(orig_span.clone(), "TR_ABBR_INFLECTED")
                    .with_lemma(abbr_head)
                    .with_upos(Pos::Noun)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(
                            MorphemeRole::Stem,
                            orig_span.start..split_at,
                            "TR_ABBR_STEM",
                        )
                        .with_lemma(abbr_head),
                        AnalyzedMorpheme::new(
                            MorphemeRole::Suffix,
                            split_at..orig_span.end,
                            "TR_ABBR_SUFFIX",
                        ),
                    ]));
            }
        }

        // 3. 1-to-1 Turkish lowercase + circumflex folding for MorphotacticFstEngine lookup.
        let folded_lookup: String = surface
            .chars()
            .map(|ch| tr_fold_circumflex(tr_lex::tr_char_to_lowercase(ch)))
            .collect();

        // Check suppletive pronoun / copula forms (`bana -> ben`, `sana -> sen`, `onların -> o`)
        // unless an external `.hfstol` is attached.
        if !self.core.engine.has_external_fst()
            && let Some((sup_lemma, sup_pos)) =
                self.core.suppletive_forms.get(folded_lookup.as_str())
        {
            return Ok(AnalyzedWord::new(orig_span.clone(), "TR_SUPPLETIVE")
                .with_lemma(sup_lemma.clone())
                .with_upos(*sup_pos)
                .with_morphemes(vec![
                    AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, "TR_SUPPLETIVE")
                        .with_lemma(sup_lemma.clone())
                        .with_upos(*sup_pos),
                ]));
        }

        if self.core.engine.has_external_fst() {
            if let Some(analyzed) = self.core.engine.analyze_word_with_lookup(
                orig_text,
                orig_span.clone(),
                &folded_lookup,
            )? {
                return Ok(analyzed);
            }
        } else {
            let starts_upper = surface.chars().next().is_some_and(char::is_uppercase);
            let mut cands = self.core.engine.search_builtin_candidates(
                orig_text,
                orig_span.clone(),
                &folded_lookup,
            )?;
            let propn_delta: i64 = if !starts_upper {
                4_000
            } else if is_mid_sentence {
                -400
            } else {
                0
            };
            if propn_delta != 0 {
                cands.sort_by(|a, b| {
                    let wa = a.total_weight
                        + if a.upos == Some(Pos::Propn) {
                            propn_delta
                        } else {
                            0
                        };
                    let wb = b.total_weight
                        + if b.upos == Some(Pos::Propn) {
                            propn_delta
                        } else {
                            0
                        };
                    wa.cmp(&wb)
                        .then_with(|| a.strip_depth.cmp(&b.strip_depth))
                        .then_with(|| b.stem_orig_span.len().cmp(&a.stem_orig_span.len()))
                        .then_with(|| a.lemma.cmp(&b.lemma))
                });
            }
            if let Some(best) = cands.into_iter().next() {
                let mut word =
                    AnalyzedWord::new(orig_span, best.rule_tag).with_lemma(best.lemma.clone());
                if let Some(pos) = best.upos {
                    word = word.with_upos(pos);
                }
                word.feats.clone_from(&best.feats);
                let mut morphs = Vec::with_capacity(1 + best.suffix_morphemes.len());
                let mut stem_m =
                    AnalyzedMorpheme::new(MorphemeRole::Stem, best.stem_orig_span, best.rule_tag)
                        .with_lemma(best.lemma);
                if let Some(pos) = best.upos {
                    stem_m = stem_m.with_upos(pos);
                }
                morphs.push(stem_m);
                morphs.extend(best.suffix_morphemes);
                return Ok(word.with_morphemes(morphs));
            }
        }

        // OOV fallback: preserve original span and Turkish-lowercased lemma (or cased if capitalized).
        let fallback_lemma = if surface.chars().next().is_some_and(char::is_uppercase) {
            String::from(surface)
        } else {
            tr_to_lowercase(surface)
        };
        Ok(AnalyzedWord::new(orig_span.clone(), "TR_OOV")
            .with_lemma(fallback_lemma.clone())
            .with_morphemes(vec![
                AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, "TR_OOV")
                    .with_lemma(fallback_lemma),
            ]))
    }

    fn resolve_apostrophe_stem_lemma(&self, stem_slice: &str) -> Box<str> {
        let lookup_key: String = stem_slice
            .chars()
            .filter(|&c| c != '.' && c != '\'')
            .map(|ch| tr_fold_circumflex(tr_lex::tr_char_to_lowercase(ch)))
            .collect();
        let roots = self.core.engine.lookup_roots(&lookup_key);
        if let Some(prop) = roots.iter().find(|r| r.upos == Some(Pos::Propn)) {
            return prop.lemma.clone();
        }
        Box::from(stem_slice)
    }
}

fn find_internal_apostrophe(s: &str) -> Option<(usize, char)> {
    for (idx, ch) in s.char_indices() {
        if matches!(ch, '\'' | '\u{2019}' | '\u{2018}') && idx > 0 && idx + ch.len_utf8() < s.len()
        {
            return Some((idx, ch));
        }
    }
    None
}

fn find_numeric_alpha_tail(s: &str) -> Option<usize> {
    let mut prev_ch: Option<char> = None;
    for (idx, ch) in s.char_indices() {
        if ch.is_alphabetic() {
            if prev_ch.is_some_and(|p| p.is_numeric() || p == '.') && is_tr_lower_suffix(&s[idx..])
            {
                return Some(idx);
            }
            return None;
        }
        prev_ch = Some(ch);
    }
    None
}

fn is_tr_lower_suffix(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_alphabetic() && c.is_lowercase())
}

fn is_all_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

/// Coalesces Turkish boundary sequences (`Ank.'da`, `1914'teki`, `9’daki`, `www.duygu.com.tr'dan`,
/// `6.'dan`, `6.dan`, `VI.'dan`, `-4ten`, `+6'ya`, `2-3-1987`, `3-B`) without backtracking regexes.
fn coalesce_turkish_tokens(
    line: &str,
    raw: Vec<ScannedToken>,
    abbr_norms: &BTreeMap<Box<str>, Box<str>>,
) -> Vec<ScannedToken> {
    let mut out: Vec<ScannedToken> = Vec::with_capacity(raw.len());
    let mut i = 0usize;

    while i < raw.len() {
        // 0. Unapostrophized period-abbreviation inflection (`Dr.la`, `Prof.un`):
        if i + 2 < raw.len()
            && raw[i].kind == ScannedTokenKind::Word
            && raw[i + 1].kind == ScannedTokenKind::Punct
            && &line[raw[i + 1].span.clone()] == "."
            && raw[i + 2].kind == ScannedTokenKind::Word
            && raw[i].span.end == raw[i + 1].span.start
            && raw[i + 1].span.end == raw[i + 2].span.start
            && abbr_norms.contains_key(&line[raw[i].span.start..raw[i + 1].span.end])
            && is_tr_lower_suffix(&line[raw[i + 2].span.clone()])
        {
            out.push(ScannedToken {
                span: raw[i].span.start..raw[i + 2].span.end,
                kind: ScannedTokenKind::Word,
            });
            i += 3;
            continue;
        }

        // 1. Signed numbers at start of line or after whitespace/opening punct: `-4`, `+6'ya`, `-4ten`.
        if i + 1 < raw.len()
            && matches!(
                raw[i].kind,
                ScannedTokenKind::Punct | ScannedTokenKind::Symbol
            )
            && matches!(&line[raw[i].span.clone()], "+" | "-")
            && raw[i].span.end == raw[i + 1].span.start
            && line[raw[i + 1].span.clone()]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit())
        {
            let prev_adjacent = out
                .last()
                .is_some_and(|prev| prev.span.end == raw[i].span.start);
            if !prev_adjacent {
                let mut merged = ScannedToken {
                    span: raw[i].span.start..raw[i + 1].span.end,
                    kind: ScannedTokenKind::Numeric,
                };
                i += 2;
                extend_apostrophe_or_ordinal_tail(line, &raw, &mut i, &mut merged);
                out.push(merged);
                continue;
            }
        }

        // 2. Date `dd-mm-yyyy` (`2-3-1987`, `2-3-2025`): 5 adjacent tokens `D - D - DDDD` where last has 4 digits.
        if i + 4 < raw.len()
            && raw[i].kind == ScannedTokenKind::Numeric
            && raw[i + 1].kind == ScannedTokenKind::Punct
            && &line[raw[i + 1].span.clone()] == "-"
            && raw[i + 2].kind == ScannedTokenKind::Numeric
            && raw[i + 3].kind == ScannedTokenKind::Punct
            && &line[raw[i + 3].span.clone()] == "-"
            && raw[i + 4].kind == ScannedTokenKind::Numeric
            && raw[i].span.end == raw[i + 1].span.start
            && raw[i + 1].span.end == raw[i + 2].span.start
            && raw[i + 2].span.end == raw[i + 3].span.start
            && raw[i + 3].span.end == raw[i + 4].span.start
            && (1..=2).contains(&raw[i].span.len())
            && (1..=2).contains(&raw[i + 2].span.len())
            && raw[i + 4].span.len() == 4
            && is_all_digits(&line[raw[i + 4].span.clone()])
        {
            let mut merged = ScannedToken {
                span: raw[i].span.start..raw[i + 4].span.end,
                kind: ScannedTokenKind::Numeric,
            };
            i += 5;
            extend_apostrophe_or_ordinal_tail(line, &raw, &mut i, &mut merged);
            out.push(merged);
            continue;
        }

        // 3. Number + `-` + single letter (`3-B`).
        if i + 2 < raw.len()
            && raw[i].kind == ScannedTokenKind::Numeric
            && raw[i + 1].kind == ScannedTokenKind::Punct
            && &line[raw[i + 1].span.clone()] == "-"
            && raw[i + 2].kind == ScannedTokenKind::Word
            && raw[i].span.end == raw[i + 1].span.start
            && raw[i + 1].span.end == raw[i + 2].span.start
            && line[raw[i + 2].span.clone()].chars().count() == 1
        {
            out.push(ScannedToken {
                span: raw[i].span.start..raw[i + 2].span.end,
                kind: ScannedTokenKind::Numeric,
            });
            i += 3;
            continue;
        }

        let mut cur = raw[i].clone();
        i += 1;

        if matches!(
            cur.kind,
            ScannedTokenKind::Exception(_)
                | ScannedTokenKind::UrlOrEmail
                | ScannedTokenKind::Numeric
                | ScannedTokenKind::Word
        ) {
            extend_apostrophe_or_ordinal_tail(line, &raw, &mut i, &mut cur);
        }

        out.push(cur);
    }

    out
}

fn extend_apostrophe_or_ordinal_tail(
    line: &str,
    raw: &[ScannedToken],
    i: &mut usize,
    cur: &mut ScannedToken,
) {
    // Allow ordinal dot after Numeric or Roman numeral (`6.`, `20.`, `IV.`, `2.3.`) when NOT at
    // end-of-sentence before lowercase/inflection, or when standalone / before capitalized noun in spaCy `tr`!
    // Look at spaCy `tr` `TOKEN_MATCH`: `_ord_num = (\d+\.)` and `_roman_ord = ({rn})\.` ALWAYS match `6.`, `20.`, `IV.`!
    let cur_str = &line[cur.span.clone()];
    let is_roman = is_roman_numeral(cur_str);
    if (cur.kind == ScannedTokenKind::Numeric || is_roman)
        && *i < raw.len()
        && raw[*i].kind == ScannedTokenKind::Punct
        && &line[raw[*i].span.clone()] == "."
        && cur.span.end == raw[*i].span.start
    {
        // Attach ordinal `.` when followed by `'suffix`, `lowercase_suffix`, or whitespace + non-end
        // (matching spaCy `TOKEN_MATCH` where `6.`, `72.`, `20.`, `5.`, `IV.`, `VI.`, `2.3.` are single tokens!).
        let attach_dot = if *i + 1 >= raw.len() {
            // Standalone `"5."`, `"72."`, `"VI."` (single token in input).
            cur.span.start == 0
        } else {
            true
        };
        if attach_dot {
            cur.span.end = raw[*i].span.end;
            if is_roman {
                cur.kind = ScannedTokenKind::Numeric;
            }
            *i += 1;
        }
    }

    // Unapostrophized lowercase suffix directly after `6.` / `VI.` / `Dr.` (`6.dan`, `VI.dan`, `Dr.la`).
    if *i < raw.len()
        && raw[*i].kind == ScannedTokenKind::Word
        && cur.span.end == raw[*i].span.start
        && is_tr_lower_suffix(&line[raw[*i].span.clone()])
    {
        cur.span.end = raw[*i].span.end;
        if matches!(cur.kind, ScannedTokenKind::Exception(_)) {
            cur.kind = ScannedTokenKind::Word;
        }
        *i += 1;
        return;
    }

    // Apostrophe (`'` or `’`) + lowercase Turkish suffix (`Ank.'da`, `1914'teki`, `9’daki`, `6.'dan`, `www.duygu.com.tr'dan`).
    if *i + 1 < raw.len()
        && raw[*i].kind == ScannedTokenKind::Punct
        && matches!(&line[raw[*i].span.clone()], "'" | "\u{2019}" | "\u{2018}")
        && raw[*i + 1].kind == ScannedTokenKind::Word
        && cur.span.end == raw[*i].span.start
        && raw[*i].span.end == raw[*i + 1].span.start
        && is_tr_lower_suffix(&line[raw[*i + 1].span.clone()])
    {
        cur.span.end = raw[*i + 1].span.end;
        if matches!(cur.kind, ScannedTokenKind::Exception(_)) {
            cur.kind = ScannedTokenKind::Word;
        }
        *i += 2;
    }
}

fn is_roman_numeral(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 8
        && s.chars()
            .all(|c| matches!(c, 'I' | 'V' | 'X' | 'L' | 'C' | 'D' | 'M'))
}

// ---------------------------------------------------------------------------
// Compact Zemberek TSV & Raw `.dict` Parsing + Morphophonemic Stem Expansion
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RawTrLexItem {
    root: Box<str>,
    lemma: Box<str>,
    upos: Pos,
    is_proper: bool,
    is_abbr: bool,
    flags: u32,
    pron: Box<str>,
}

#[cfg(feature = "bundled-dicts")]
fn parse_compact_tr_tsv(
    text: &str,
    out: &mut Vec<RawTrLexItem>,
    limits_opt: Option<&SegmenterLimits>,
) -> Result<()> {
    for (idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(lim) = limits_opt {
            lim.validate_entry_count(idx + 1)?;
        }
        parse_compact_tr_tsv_line(line, out)?;
    }
    Ok(())
}

fn parse_compact_tr_tsv_line(line: &str, out: &mut Vec<RawTrLexItem>) -> Result<()> {
    let mut cols = line.split('\t');
    let Some(root_str) = cols.next() else {
        return Ok(());
    };
    if root_str.is_empty() {
        return Ok(());
    }
    let lem_col = cols.next().unwrap_or("");
    let pos_col = cols.next().unwrap_or("N");
    let flag_col = cols.next().unwrap_or("");
    let pron_col = cols.next().unwrap_or("");

    let flags = if flag_col.is_empty() {
        0_u32
    } else {
        u32::from_str_radix(flag_col, 16).map_err(|e| {
            SpacyError::InvalidInput(format!(
                "invalid hex flags '{flag_col}' in Turkish TSV: {e}"
            ))
        })?
    };

    let (p_char, s_rest) = {
        let mut chs = pos_col.chars();
        let first = chs.next().unwrap_or('N');
        (first, chs.as_str())
    };
    let is_proper = s_rest == "P" || s_rest == ":Prop";
    let is_abbr = s_rest == "B" || s_rest == ":Abbrv" || s_rest == ":RegAbbrv";
    let upos = match p_char {
        'N' if is_proper => Pos::Propn,
        'N' => Pos::Noun,
        'V' => Pos::Verb,
        'J' => Pos::Adj,
        'D' => Pos::Adv,
        'C' => Pos::Cconj,
        'I' => Pos::Intj,
        'R' => Pos::Pron,
        'M' => Pos::Num,
        'T' => Pos::Det,
        'O' => Pos::Adp,
        'Q' => Pos::Part,
        'U' => Pos::Noun,
        'X' => Pos::Punct,
        _ => Pos::X,
    };

    let raw_dict_lemma = if lem_col.is_empty() {
        String::from(root_str)
    } else if lem_col == "^" {
        let mut c_iter = root_str.chars();
        let mut s = String::with_capacity(root_str.len() + 2);
        if let Some(first) = c_iter.next() {
            s.push(tr_char_to_uppercase(first));
            s.push_str(c_iter.as_str());
        }
        s
    } else {
        String::from(lem_col)
    };

    // Follow UD_Turkish-BOUN / Zemberek `normalizedLemma()` convention: strip infinitive `-mek/-mak`
    // on verbs while keeping full dictionary lemmas for nouns, compounds, and proper nouns.
    let canonical_lemma = if upos == Pos::Verb
        && raw_dict_lemma.chars().count() > 3
        && (raw_dict_lemma.ends_with("mek") || raw_dict_lemma.ends_with("mak"))
        && raw_dict_lemma
            .chars()
            .next()
            .is_some_and(char::is_lowercase)
    {
        String::from(&raw_dict_lemma[..raw_dict_lemma.len() - 3])
    } else {
        raw_dict_lemma
    };

    out.push(RawTrLexItem {
        root: Box::from(root_str),
        lemma: canonical_lemma.into_boxed_str(),
        upos,
        is_proper,
        is_abbr,
        flags,
        pron: Box::from(pron_col),
    });
    Ok(())
}

fn parse_zemberek_dict_line(line: &str, out: &mut Vec<RawTrLexItem>) -> Result<()> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with("##") {
        return Ok(());
    }

    let (word, meta_raw) = match trimmed.find(' ') {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
        None => (trimmed, ""),
    };
    if word.is_empty() {
        return Ok(());
    }

    let mut pos_meta: Option<&str> = None;
    let mut attr_meta: Option<&str> = None;
    let mut pron_meta: Option<&str> = None;
    let mut roots_meta: Option<&str> = None;

    if !meta_raw.is_empty() {
        if !meta_raw.starts_with('[') || !meta_raw.ends_with(']') {
            return Err(SpacyError::InvalidInput(format!(
                "malformed Zemberek metadata brackets in '{trimmed}'"
            )));
        }
        let inner = &meta_raw[1..meta_raw.len() - 1];
        for chunk in inner.split(';') {
            let chunk = chunk.trim();
            if chunk.is_empty() {
                continue;
            }
            let Some((k, v)) = chunk.split_once(':') else {
                return Err(SpacyError::InvalidInput(format!(
                    "malformed Zemberek metadata key:value '{chunk}' in '{trimmed}'"
                )));
            };
            match k.trim() {
                "P" => pos_meta = Some(v.trim()),
                "A" => attr_meta = Some(v.trim()),
                "Pr" | "pr" => pron_meta = Some(v.trim()),
                "Roots" => roots_meta = Some(v.trim()),
                _ => {}
            }
        }
    }

    let is_inf_verb = word.chars().count() > 3
        && word.chars().next().is_some_and(char::is_lowercase)
        && (word.ends_with("mek") || word.ends_with("mak"));
    let first_upper = word.chars().next().is_some_and(char::is_uppercase);

    let mut upos = if is_inf_verb {
        Pos::Verb
    } else if first_upper {
        Pos::Propn
    } else {
        Pos::Noun
    };
    let mut is_proper = first_upper && !is_inf_verb;
    let mut is_abbr = false;

    if let Some(p_str) = pos_meta {
        for tok in p_str.split(',').map(str::trim) {
            match tok {
                "Noun" => upos = Pos::Noun,
                "Verb" => upos = Pos::Verb,
                "Adj" => upos = Pos::Adj,
                "Adv" => upos = Pos::Adv,
                "Conj" => upos = Pos::Cconj,
                "Interj" => upos = Pos::Intj,
                "Pron" => upos = Pos::Pron,
                "Num" => upos = Pos::Num,
                "Det" => upos = Pos::Det,
                "Postp" => upos = Pos::Adp,
                "Ques" if upos == Pos::Noun => upos = Pos::Part,
                "Punc" => upos = Pos::Punct,
                "Prop" => is_proper = true,
                "Abbrv" | "RegAbbrv" => is_abbr = true,
                _ => {}
            }
        }
        if is_proper && upos == Pos::Noun {
            upos = Pos::Propn;
        }
    }

    let mut flags = 0_u32;
    if let Some(a_str) = attr_meta {
        for tok in a_str.split(',').map(str::trim) {
            flags |= match tok {
                "Aorist_I" => ATTR_AORIST_I,
                "Aorist_A" => ATTR_AORIST_A,
                "ProgressiveVowelDrop" => ATTR_PROGRESSIVE_VOWEL_DROP,
                "Passive_In" => ATTR_PASSIVE_IN,
                "Causative_t" => ATTR_CAUSATIVE_T,
                "Voicing" => ATTR_VOICING,
                "NoVoicing" => ATTR_NO_VOICING,
                "InverseHarmony" => ATTR_INVERSE_HARMONY,
                "Doubling" => ATTR_DOUBLING,
                "LastVowelDrop" => ATTR_LAST_VOWEL_DROP,
                "CompoundP3sg" => ATTR_COMPOUND_P3SG,
                "NoSuffix" => ATTR_NO_SUFFIX,
                "NounConsInsert_n" => ATTR_NOUN_CONS_INSERT_N,
                "NoQuote" => ATTR_NO_QUOTE,
                "CompoundP3sgRoot" => ATTR_COMPOUND_P3SG_ROOT,
                "Reflexive" => ATTR_REFLEXIVE,
                "Reciprocal" => ATTR_RECIPROCAL,
                "NonReciprocal" => ATTR_NON_RECIPROCAL,
                "Ext" => ATTR_EXT,
                "Dummy" => ATTR_DUMMY,
                "ImplicitDative" => ATTR_IMPLICIT_DATIVE,
                "ImplicitPlural" => ATTR_IMPLICIT_PLURAL,
                "ImplicitP1sg" => ATTR_IMPLICIT_P1SG,
                "ImplicitP2sg" => ATTR_IMPLICIT_P2SG,
                "FamilyMember" => ATTR_FAMILY_MEMBER,
                "PronunciationGuessed" => ATTR_PRONUNCIATION_GUESSED,
                "Informal" => ATTR_INFORMAL,
                "LocaleEn" => ATTR_LOCALE_EN,
                "Vulgar" => ATTR_VULGAR,
                "P3sgWithoutS" => ATTR_P3SG_WITHOUT_S,
                _ => 0,
            };
        }
    }

    let stem_src = if upos == Pos::Verb && is_inf_verb {
        &word[..word.len() - 3]
    } else {
        word
    };
    let locale_en = (flags & ATTR_LOCALE_EN) != 0;
    let root: String = if upos == Pos::Punct {
        String::from(word)
    } else {
        let low = if locale_en {
            stem_src.to_lowercase()
        } else {
            tr_to_lowercase(stem_src)
        };
        low.chars()
            .filter(|&c| c != '\'' && c != '.')
            .map(tr_fold_circumflex)
            .collect()
    };

    let pron_str = pron_meta.unwrap_or("");
    let pron_eval = if pron_str.is_empty() {
        root.replace('-', "")
    } else {
        tr_to_lowercase(pron_str.split(',').next().unwrap_or(pron_str))
    };

    // Infer automatic Zemberek attributes on `pron_eval`.
    let vcount = pron_eval.chars().filter(|&c| is_tr_vowel(c)).count();
    let last_ch = pron_eval.chars().last().unwrap_or('a');
    if upos == Pos::Verb {
        if is_tr_vowel(last_ch) {
            flags |= ATTR_PROGRESSIVE_VOWEL_DROP | ATTR_PASSIVE_IN | ATTR_CAUSATIVE_T;
        }
        if vcount > 1 && (flags & ATTR_AORIST_A) == 0 {
            flags |= ATTR_AORIST_I;
        }
        if vcount == 1 && (flags & ATTR_AORIST_I) == 0 {
            flags |= ATTR_AORIST_A;
        }
    } else if matches!(upos, Pos::Noun | Pos::Adj | Pos::Num)
        && !is_proper
        && !is_abbr
        && (flags & (ATTR_NO_VOICING | ATTR_INVERSE_HARMONY)) == 0
        && ((vcount > 1 && matches!(last_ch, 'ç' | 'k' | 'p' | 't'))
            || pron_eval.ends_with("nk")
            || (vcount > 1 && pron_eval.ends_with("og")))
    {
        flags |= ATTR_VOICING;
    }

    let canonical_lemma = if upos == Pos::Verb && is_inf_verb {
        String::from(&word[..word.len() - 3])
    } else {
        String::from(word)
    };

    out.push(RawTrLexItem {
        root: root.clone().into_boxed_str(),
        lemma: canonical_lemma.clone().into_boxed_str(),
        upos,
        is_proper,
        is_abbr,
        flags,
        pron: Box::from(pron_str),
    });

    if let Some(r_raw) = roots_meta {
        let fake_root: String = r_raw
            .chars()
            .filter(|&c| c != '-')
            .map(tr_fold_circumflex)
            .collect();
        if !fake_root.is_empty() {
            out.push(RawTrLexItem {
                root: fake_root.into_boxed_str(),
                lemma: canonical_lemma.into_boxed_str(),
                upos,
                is_proper,
                is_abbr,
                flags: (flags & !ATTR_VOICING) | ATTR_COMPOUND_P3SG_ROOT | ATTR_DUMMY,
                pron: Box::from(""),
            });
        }
    }

    Ok(())
}

fn is_tr_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e' | 'ı' | 'i' | 'o' | 'ö' | 'u' | 'ü' | 'â' | 'î' | 'û'
    )
}

fn is_tr_front_vowel(ch: char) -> bool {
    matches!(ch, 'e' | 'i' | 'ö' | 'ü' | 'î' | 'û')
}

fn is_tr_rounded_vowel(ch: char) -> bool {
    matches!(ch, 'o' | 'ö' | 'u' | 'ü' | 'û')
}

fn is_tr_voiceless_consonant(ch: char) -> bool {
    matches!(ch, 'ç' | 'f' | 'h' | 'k' | 'p' | 's' | 'ş' | 't')
}

fn compute_phon_flags(harmony_basis: &str, surface_stem: &str, inverse_harmony: bool) -> u32 {
    let mut flags = 0_u32;
    let last_vowel = harmony_basis
        .chars()
        .rev()
        .find(|&c| is_tr_vowel(c))
        .unwrap_or('e');
    let mut is_front = is_tr_front_vowel(last_vowel);
    if inverse_harmony {
        is_front = !is_front;
    }
    if is_front {
        flags |= PHON_FRONT;
    } else {
        flags |= PHON_BACK;
    }
    if is_tr_rounded_vowel(last_vowel) {
        flags |= PHON_ROUNDED;
    } else {
        flags |= PHON_UNROUNDED;
    }

    if let Some(last_ch) = surface_stem.chars().last() {
        if is_tr_vowel(last_ch) {
            flags |= PHON_ENDS_VOWEL | PHON_ENDS_VOICED;
        } else {
            flags |= PHON_ENDS_CONSONANT;
            if is_tr_voiceless_consonant(last_ch) {
                flags |= PHON_ENDS_VOICELESS;
            } else {
                flags |= PHON_ENDS_VOICED;
            }
        }
    }
    flags
}

fn voice_final_consonant(stem: &str) -> Option<String> {
    if let Some(head) = stem.strip_suffix("nk") {
        let mut s = String::with_capacity(stem.len());
        s.push_str(head);
        s.push_str("ng");
        return Some(s);
    }
    let last = stem.chars().last()?;
    let voiced = match last {
        'p' => 'b',
        'ç' => 'c',
        't' => 'd',
        'k' | 'g' => 'ğ',
        _ => return None,
    };
    let head = &stem[..stem.len() - last.len_utf8()];
    let mut out = String::with_capacity(head.len() + voiced.len_utf8());
    out.push_str(head);
    out.push(voiced);
    Some(out)
}

fn drop_penultimate_vowel(stem: &str, apply_voicing: bool) -> Option<String> {
    let chars: Vec<char> = stem.chars().collect();
    if chars.len() < 3 {
        return None;
    }
    let penult = chars[chars.len() - 2];
    let last = chars[chars.len() - 1];
    if !is_tr_vowel(penult) || is_tr_vowel(last) {
        return None;
    }
    let mut out: String = chars[..chars.len() - 2].iter().collect();
    let final_c = if apply_voicing {
        match last {
            'p' => 'b',
            'ç' => 'c',
            't' => 'd',
            'k' | 'g' => 'ğ',
            other => other,
        }
    } else {
        last
    };
    out.push(final_c);
    Some(out)
}

fn compile_turkish_core(
    items: Vec<RawTrLexItem>,
    external_fst: Option<(FstRuntime, FstAnalysisFormat)>,
) -> Result<TurkishCoreData> {
    let mut expanded_roots: Vec<MorphotacticRootEntry> = Vec::with_capacity(items.len() + 8192);

    for item in items {
        if item.root.is_empty() || item.upos == Pos::Punct {
            continue;
        }

        let mut cat_mask = match item.upos {
            Pos::Verb => CAT_VERBAL,
            Pos::Pron => CAT_PRONOUN | CAT_NOMINAL,
            Pos::Noun | Pos::Propn | Pos::Adj | Pos::Num => CAT_NOMINAL,
            _ => CAT_INVARIANT,
        };
        if (item.flags & ATTR_SPECIAL_PERS_BIZ_SIZ) != 0 {
            cat_mask |= CAT_PRONOUN | CAT_NOMINAL;
        }
        let basis = if item.pron.is_empty() {
            item.root.as_ref()
        } else {
            item.pron.split(',').next().unwrap_or(item.root.as_ref())
        };
        let inv = (item.flags & ATTR_INVERSE_HARMONY) != 0;
        let is_compound_fake = (item.flags & ATTR_COMPOUND_P3SG_ROOT) != 0;
        let base_weight = if item.is_proper {
            350_i64
        } else if item.is_abbr {
            500_i64
        } else if item.lemma.ends_with('î') {
            1_150_i64
        } else if (item.flags & ATTR_EXT) != 0 {
            150_i64
        } else {
            0_i64
        };

        let mut base_phon = compute_phon_flags(basis, &item.root, inv);
        if is_compound_fake {
            base_phon |= PHON_BOUND_COMPOUND_ROOT;
        }

        // Bound `CompoundP3sgRoot` stems (`zeytinyağ` -> `zeytinyağı`) require at least one suffix.
        expanded_roots.push(
            MorphotacticRootEntry::new(item.root.clone(), item.lemma.clone(), "TR_ROOT")
                .with_upos(item.upos)
                .with_category_mask(cat_mask)
                .with_phon_flags(base_phon)
                .with_base_weight(base_weight)
                .with_bound(is_compound_fake),
        );

        // 1. Pre-vocalic consonant voicing (`kitap -> kitab`, `et -> ed`, `git -> gid`).
        let should_voice = (item.flags & ATTR_VOICING) != 0
            || (item.upos == Pos::Verb
                && matches!(
                    item.root.as_ref(),
                    "et" | "git"
                        | "tat"
                        | "güt"
                        | "dit"
                        | "seyret"
                        | "affet"
                        | "hisset"
                        | "kaybet"
                        | "keşfet"
                        | "devret"
                ));
        if should_voice && let Some(voiced) = voice_final_consonant(&item.root) {
            let v_phon = compute_phon_flags(basis, &voiced, inv) | PHON_BOUND_PREVOWEL;
            expanded_roots.push(
                MorphotacticRootEntry::new(voiced, item.lemma.clone(), "TR_ROOT_VOICED")
                    .with_upos(item.upos)
                    .with_category_mask(cat_mask)
                    .with_phon_flags(v_phon)
                    .with_base_weight(base_weight + 10)
                    .with_bound(true),
            );
        }

        // 2. Gemination (`Doubling`: `hak -> hakk`, `ret -> redd`, `hat -> hatt`).
        if (item.flags & ATTR_DOUBLING) != 0
            && let Some(last_c) = item.root.chars().last()
        {
            let gem_stem = if should_voice {
                if let Some(v) = voice_final_consonant(&item.root) {
                    let vc = v.chars().last().unwrap_or(last_c);
                    format!("{v}{vc}")
                } else {
                    format!("{}{last_c}", item.root)
                }
            } else {
                format!("{}{last_c}", item.root)
            };
            let g_phon = compute_phon_flags(basis, &gem_stem, inv) | PHON_BOUND_PREVOWEL;
            expanded_roots.push(
                MorphotacticRootEntry::new(gem_stem, item.lemma.clone(), "TR_ROOT_DOUBLED")
                    .with_upos(item.upos)
                    .with_category_mask(cat_mask)
                    .with_phon_flags(g_phon)
                    .with_base_weight(base_weight + 20)
                    .with_bound(true),
            );
        }

        // 3. Penultimate vowel drop (`LastVowelDrop`: `burun -> burn`, `şehir -> şehr`, `nakit -> nakd`).
        if (item.flags & ATTR_LAST_VOWEL_DROP) != 0
            && let Some(dropped) = drop_penultimate_vowel(&item.root, should_voice)
        {
            // Keep original `basis` so `nakit -> nakd` retains front vowel harmony (`nakde`).
            let d_phon = compute_phon_flags(basis, &dropped, inv) | PHON_BOUND_PREVOWEL;
            expanded_roots.push(
                MorphotacticRootEntry::new(dropped, item.lemma.clone(), "TR_ROOT_VDROP")
                    .with_upos(item.upos)
                    .with_category_mask(cat_mask)
                    .with_phon_flags(d_phon)
                    .with_base_weight(base_weight + 20)
                    .with_bound(true),
            );
        }

        // 4. Progressive vowel drop on vowel-final verbs (`ara -> ar`, `başla -> başl`, `de -> d`, `ye -> y`).
        if item.upos == Pos::Verb
            && (item.flags & ATTR_PROGRESSIVE_VOWEL_DROP) != 0
            && item.root.chars().count() >= 2
            && let Some(last_v) = item.root.chars().last()
            && is_tr_vowel(last_v)
        {
            let truncated = &item.root[..item.root.len() - last_v.len_utf8()];
            if !truncated.is_empty() {
                let p_phon = compute_phon_flags(basis, truncated, inv) | PHON_BOUND_PROG_DROP;
                expanded_roots.push(
                    MorphotacticRootEntry::new(truncated, item.lemma.clone(), "TR_VERB_PROGDROP")
                        .with_upos(Pos::Verb)
                        .with_category_mask(CAT_VERBAL)
                        .with_phon_flags(p_phon)
                        .with_base_weight(base_weight + 30)
                        .with_bound(true),
                );
            }
        }

        // 5. Special `su` / `akarsu` / `aksu` `-y-` stem (`suy-`) and `de`/`ye` raising (`di-`, `yi-`).
        if (item.flags & ATTR_SPECIAL_SU_ROOT) != 0 {
            let suy = format!("{}y", item.root);
            let s_phon = compute_phon_flags(basis, &suy, inv) | PHON_BOUND_PREVOWEL;
            expanded_roots.push(
                MorphotacticRootEntry::new(suy, item.lemma.clone(), "TR_ROOT_SU")
                    .with_upos(Pos::Noun)
                    .with_category_mask(CAT_NOMINAL)
                    .with_phon_flags(s_phon)
                    .with_base_weight(base_weight + 10)
                    .with_bound(true),
            );
        }
        if item.upos == Pos::Verb && (item.root.as_ref() == "de" || item.root.as_ref() == "ye") {
            let raised = if item.root.as_ref() == "de" {
                "di"
            } else {
                "yi"
            };
            let r_phon = compute_phon_flags(raised, raised, false) | PHON_BOUND_PREVOWEL;
            expanded_roots.push(
                MorphotacticRootEntry::new(raised, item.lemma.clone(), "TR_VERB_DEYE")
                    .with_upos(Pos::Verb)
                    .with_category_mask(CAT_VERBAL)
                    .with_phon_flags(r_phon)
                    .with_base_weight(base_weight + 10)
                    .with_bound(true),
            );
        }
    }

    let rules = build_turkish_suffix_rules();
    let mut engine =
        MorphotacticFstEngine::new("tr", expanded_roots, rules)?.with_max_strip_depth(7);
    if let Some((fst, fmt)) = external_fst {
        engine = engine.with_external_fst(fst, fmt);
    }

    let mut suppletive_forms: BTreeMap<Box<str>, (Box<str>, Pos)> = BTreeMap::new();
    for (surf, lem, pos) in [
        ("bana", "ben", Pos::Pron),
        ("beni", "ben", Pos::Pron),
        ("benim", "ben", Pos::Pron),
        ("satın", "satın", Pos::Adv),
        ("bende", "ben", Pos::Pron),
        ("benden", "ben", Pos::Pron),
        ("benimle", "ben", Pos::Pron),
        ("sana", "sen", Pos::Pron),
        ("seni", "sen", Pos::Pron),
        ("senin", "sen", Pos::Pron),
        ("sende", "sen", Pos::Pron),
        ("senden", "sen", Pos::Pron),
        ("seninle", "sen", Pos::Pron),
        ("onu", "o", Pos::Pron),
        ("ona", "o", Pos::Pron),
        ("onun", "o", Pos::Pron),
        ("onda", "o", Pos::Pron),
        ("ondan", "o", Pos::Pron),
        ("onlar", "o", Pos::Pron),
        ("onları", "o", Pos::Pron),
        ("onlara", "o", Pos::Pron),
        ("onların", "o", Pos::Pron),
        ("onlarda", "o", Pos::Pron),
        ("onlardan", "o", Pos::Pron),
        ("bunu", "bu", Pos::Pron),
        ("buna", "bu", Pos::Pron),
        ("bunun", "bu", Pos::Pron),
        ("bunda", "bu", Pos::Pron),
        ("bundan", "bu", Pos::Pron),
        ("bunlar", "bu", Pos::Pron),
        ("bunları", "bu", Pos::Pron),
        ("bunlara", "bu", Pos::Pron),
        ("bunların", "bu", Pos::Pron),
        ("şunu", "şu", Pos::Pron),
        ("şuna", "şu", Pos::Pron),
        ("şunun", "şu", Pos::Pron),
        ("şunda", "şu", Pos::Pron),
        ("şundan", "şu", Pos::Pron),
        ("şunlar", "şu", Pos::Pron),
        ("şunları", "şu", Pos::Pron),
        ("şunların", "şu", Pos::Pron),
        ("bizi", "biz", Pos::Pron),
        ("bize", "biz", Pos::Pron),
        ("bizim", "biz", Pos::Pron),
        ("bizde", "biz", Pos::Pron),
        ("bizden", "biz", Pos::Pron),
        ("bizler", "biz", Pos::Pron),
        ("sizi", "siz", Pos::Pron),
        ("size", "siz", Pos::Pron),
        ("sizin", "siz", Pos::Pron),
        ("sizde", "siz", Pos::Pron),
        ("sizden", "siz", Pos::Pron),
        ("sizler", "siz", Pos::Pron),
    ] {
        suppletive_forms.insert(Box::from(surf), (Box::from(lem), pos));
    }

    let mut abbr_norms: BTreeMap<Box<str>, Box<str>> = BTreeMap::new();
    for exc in tr_lex::build_tr_exceptions() {
        let norm_val = exc
            .pieces
            .first()
            .and_then(|p| p.norm)
            .unwrap_or(exc.surface);
        abbr_norms.insert(Box::from(exc.surface), Box::from(norm_val));
    }

    Ok(TurkishCoreData {
        engine,
        suppletive_forms,
        abbr_norms,
    })
}

#[allow(clippy::too_many_lines)]
fn build_turkish_suffix_rules() -> Vec<MorphotacticSuffixRule> {
    let mut rules = Vec::new();
    let forbid_prog_only = PHON_BOUND_PROG_DROP;
    let forbid_prevowel_on_cons = PHON_BOUND_PREVOWEL | PHON_BOUND_PROG_DROP;

    // Helper closures for clean vowel-harmony rule registration.
    let mut add = |slot: u16,
                   suf: &str,
                   cat: u32,
                   req_phon: u32,
                   forb_phon: u32,
                   fk: Option<(&str, &str)>,
                   tag: &'static str| {
        let mut r = MorphotacticSuffixRule::new(slot, suf, MorphemeRole::Suffix, cat, tag)
            .with_min_stem_chars(1)
            .with_phon_constraints(req_phon, forb_phon);
        if let Some((k, v)) = fk {
            r = r.with_feat(k, v);
        }
        rules.push(r);
    };

    // Slot 60: Copula `-DIr` (on nominals & finite verbs)
    for (suf, req) in [
        ("dir", PHON_FRONT),
        ("dır", PHON_BACK),
        ("dur", PHON_BACK),
        ("dür", PHON_FRONT),
        ("tir", PHON_FRONT),
        ("tır", PHON_BACK),
        ("tur", PHON_BACK),
        ("tür", PHON_FRONT),
    ] {
        add(
            60,
            suf,
            CAT_NOMINAL | CAT_VERBAL,
            req,
            forbid_prevowel_on_cons,
            None,
            "TR_COP",
        );
    }

    // Slot 55: Predicative / cliticized past & evidential (`-ydI`, `-ymIş`, `-dI` on nominals/verbs)
    for (suf, req) in [
        ("ydı", PHON_BACK),
        ("ydi", PHON_FRONT),
        ("ydu", PHON_BACK),
        ("ydü", PHON_FRONT),
        ("ymış", PHON_BACK),
        ("ymiş", PHON_FRONT),
        ("ymuş", PHON_BACK),
        ("ymüş", PHON_FRONT),
    ] {
        add(
            55,
            suf,
            CAT_NOMINAL | CAT_VERBAL,
            req,
            forbid_prevowel_on_cons,
            Some(("Tense", "Past")),
            "TR_COP_PAST",
        );
    }

    // Slot 48: Nominal relativizer `-ki` (after locative/genitive, harmony-exempt `-ki`)
    add(
        48,
        "ki",
        CAT_NOMINAL | CAT_VERBAL,
        0,
        forbid_prevowel_on_cons,
        None,
        "TR_REL_KI",
    );

    // Slot 40: Nominal Case + Comitative (`-lA` / `-ylA`)
    // Locative `-dA` / `-tA` (buffer `-ndA` pushed with +100 penalty below)
    for (suf, req, forb) in [
        ("da", PHON_BACK, forbid_prevowel_on_cons),
        ("de", PHON_FRONT, forbid_prevowel_on_cons),
        ("ta", PHON_BACK, forbid_prevowel_on_cons),
        ("te", PHON_FRONT, forbid_prevowel_on_cons),
    ] {
        add(
            40,
            suf,
            CAT_NOMINAL | CAT_VERBAL,
            req,
            forb,
            Some(("Case", "Loc")),
            "TR_LOC",
        );
    }
    // Ablative `-dAn` / `-tAn`
    for (suf, req) in [
        ("dan", PHON_BACK),
        ("den", PHON_FRONT),
        ("tan", PHON_BACK),
        ("ten", PHON_FRONT),
    ] {
        add(
            40,
            suf,
            CAT_NOMINAL | CAT_VERBAL,
            req,
            forbid_prevowel_on_cons,
            Some(("Case", "Abl")),
            "TR_ABL",
        );
    }
    // Dative `-A` (prevowel-allowing!) / `-yA`
    add(
        40,
        "a",
        CAT_NOMINAL | CAT_VERBAL,
        PHON_BACK,
        forbid_prog_only,
        Some(("Case", "Dat")),
        "TR_DAT",
    );
    add(
        40,
        "e",
        CAT_NOMINAL | CAT_VERBAL,
        PHON_FRONT,
        forbid_prog_only,
        Some(("Case", "Dat")),
        "TR_DAT",
    );
    add(
        40,
        "ya",
        CAT_NOMINAL | CAT_VERBAL,
        PHON_BACK,
        forbid_prevowel_on_cons,
        Some(("Case", "Dat")),
        "TR_DAT",
    );
    add(
        40,
        "ye",
        CAT_NOMINAL | CAT_VERBAL,
        PHON_FRONT,
        forbid_prevowel_on_cons,
        Some(("Case", "Dat")),
        "TR_DAT",
    );

    // Accusative `-I` (prevowel-allowing!) / `-yI`
    for (suf, req, forb) in [
        ("ı", PHON_BACK, forbid_prog_only),
        ("i", PHON_FRONT, forbid_prog_only),
        ("u", PHON_BACK, forbid_prog_only),
        ("ü", PHON_FRONT, forbid_prog_only),
        ("yı", PHON_BACK, forbid_prevowel_on_cons),
        ("yi", PHON_FRONT, forbid_prevowel_on_cons),
        ("yu", PHON_BACK, forbid_prevowel_on_cons),
        ("yü", PHON_FRONT, forbid_prevowel_on_cons),
    ] {
        add(
            40,
            suf,
            CAT_NOMINAL | CAT_VERBAL,
            req,
            forb,
            Some(("Case", "Acc")),
            "TR_ACC",
        );
    }

    // Genitive `-In` (prevowel-allowing!) / `-nIn`
    for (suf, req, forb) in [
        ("ın", PHON_BACK, forbid_prog_only),
        ("in", PHON_FRONT, forbid_prog_only),
        ("un", PHON_BACK, forbid_prog_only),
        ("ün", PHON_FRONT, forbid_prog_only),
        ("nın", PHON_BACK, forbid_prevowel_on_cons),
        ("nin", PHON_FRONT, forbid_prevowel_on_cons),
        ("nun", PHON_BACK, forbid_prevowel_on_cons),
        ("nün", PHON_FRONT, forbid_prevowel_on_cons),
    ] {
        add(
            40,
            suf,
            CAT_NOMINAL | CAT_VERBAL,
            req,
            forb,
            Some(("Case", "Gen")),
            "TR_GEN",
        );
    }

    // Instrumental / Comitative `-lA` / `-ylA`
    for (suf, req) in [
        ("la", PHON_BACK),
        ("le", PHON_FRONT),
        ("yla", PHON_BACK),
        ("yle", PHON_FRONT),
    ] {
        add(
            40,
            suf,
            CAT_NOMINAL | CAT_VERBAL,
            req,
            forbid_prevowel_on_cons,
            Some(("Case", "Ins")),
            "TR_INS",
        );
    }

    // Slot 30: Possessive (`-Im`, `-In`, `-I/-sI`, `-ImIz`, `-InIz`, `-lArI`)
    for (suf, req, forb) in [
        ("ım", PHON_BACK, forbid_prog_only),
        ("im", PHON_FRONT, forbid_prog_only),
        ("um", PHON_BACK, forbid_prog_only),
        ("üm", PHON_FRONT, forbid_prog_only),
        ("m", 0, forbid_prevowel_on_cons),
        ("ımız", PHON_BACK, forbid_prog_only),
        ("imiz", PHON_FRONT, forbid_prog_only),
        ("umuz", PHON_BACK, forbid_prog_only),
        ("ümüz", PHON_FRONT, forbid_prog_only),
        ("mız", PHON_BACK, forbid_prevowel_on_cons),
        ("miz", PHON_FRONT, forbid_prevowel_on_cons),
        ("muz", PHON_BACK, forbid_prevowel_on_cons),
        ("müz", PHON_FRONT, forbid_prevowel_on_cons),
        ("ınız", PHON_BACK, forbid_prog_only),
        ("iniz", PHON_FRONT, forbid_prog_only),
        ("unuz", PHON_BACK, forbid_prog_only),
        ("ünüz", PHON_FRONT, forbid_prog_only),
        ("nız", PHON_BACK, forbid_prevowel_on_cons),
        ("niz", PHON_FRONT, forbid_prevowel_on_cons),
        ("nuz", PHON_BACK, forbid_prevowel_on_cons),
        ("nüz", PHON_FRONT, forbid_prevowel_on_cons),
        ("ı", PHON_BACK, forbid_prog_only),
        ("i", PHON_FRONT, forbid_prog_only),
        ("u", PHON_BACK, forbid_prog_only),
        ("ü", PHON_FRONT, forbid_prog_only),
        ("sı", PHON_BACK, forbid_prevowel_on_cons),
        ("si", PHON_FRONT, forbid_prevowel_on_cons),
        ("su", PHON_BACK, forbid_prevowel_on_cons),
        ("sü", PHON_FRONT, forbid_prevowel_on_cons),
        ("ları", PHON_BACK, forbid_prevowel_on_cons),
        ("leri", PHON_FRONT, forbid_prevowel_on_cons),
    ] {
        add(
            30,
            suf,
            CAT_NOMINAL | CAT_VERBAL,
            req,
            forb,
            Some(("Poss", "Yes")),
            "TR_POSS",
        );
    }

    // Slot 20: Plural `-lAr`
    add(
        20,
        "lar",
        CAT_NOMINAL | CAT_VERBAL,
        PHON_BACK,
        forbid_prevowel_on_cons,
        Some(("Number", "Plur")),
        "TR_PL",
    );
    add(
        20,
        "ler",
        CAT_NOMINAL | CAT_VERBAL,
        PHON_FRONT,
        forbid_prevowel_on_cons,
        Some(("Number", "Plur")),
        "TR_PL",
    );

    // Slot 16: Participial & Verbal-Noun Nominalizations (allowing nominal Poss + Case above!)
    for (suf, req, forb) in [
        ("dık", PHON_BACK, forbid_prevowel_on_cons),
        ("dik", PHON_FRONT, forbid_prevowel_on_cons),
        ("duk", PHON_BACK, forbid_prevowel_on_cons),
        ("dük", PHON_FRONT, forbid_prevowel_on_cons),
        ("tık", PHON_BACK, forbid_prevowel_on_cons),
        ("tik", PHON_FRONT, forbid_prevowel_on_cons),
        ("tuk", PHON_BACK, forbid_prevowel_on_cons),
        ("tük", PHON_FRONT, forbid_prevowel_on_cons),
        ("dığ", PHON_BACK, forbid_prevowel_on_cons),
        ("diğ", PHON_FRONT, forbid_prevowel_on_cons),
        ("duğ", PHON_BACK, forbid_prevowel_on_cons),
        ("düğ", PHON_FRONT, forbid_prevowel_on_cons),
        ("tığ", PHON_BACK, forbid_prevowel_on_cons),
        ("tiğ", PHON_FRONT, forbid_prevowel_on_cons),
        ("tuğ", PHON_BACK, forbid_prevowel_on_cons),
        ("tüğ", PHON_FRONT, forbid_prevowel_on_cons),
        ("an", PHON_BACK, forbid_prog_only),
        ("en", PHON_FRONT, forbid_prog_only),
        ("yan", PHON_BACK, forbid_prevowel_on_cons),
        ("yen", PHON_FRONT, forbid_prevowel_on_cons),
        ("acak", PHON_BACK, forbid_prog_only),
        ("ecek", PHON_FRONT, forbid_prog_only),
        ("acağ", PHON_BACK, forbid_prog_only),
        ("eceğ", PHON_FRONT, forbid_prog_only),
        ("yacak", PHON_BACK, forbid_prevowel_on_cons),
        ("yecek", PHON_FRONT, forbid_prevowel_on_cons),
        ("yacağ", PHON_BACK, forbid_prevowel_on_cons),
        ("yeceğ", PHON_FRONT, forbid_prevowel_on_cons),
        ("ma", PHON_BACK, forbid_prevowel_on_cons),
        ("me", PHON_FRONT, forbid_prevowel_on_cons),
        ("mak", PHON_BACK, forbid_prevowel_on_cons),
        ("mek", PHON_FRONT, forbid_prevowel_on_cons),
    ] {
        add(16, suf, CAT_VERBAL, req, forb, None, "TR_VNOM");
    }

    // Slot 15: Productive Nominal Derivational (`-lIk` / `-lIğ`, `-lI`, `-sIz`)
    for (suf, req) in [
        ("lık", PHON_BACK),
        ("lik", PHON_FRONT),
        ("luk", PHON_BACK),
        ("lük", PHON_FRONT),
        ("lığ", PHON_BACK),
        ("liğ", PHON_FRONT),
        ("luğ", PHON_BACK),
        ("lüğ", PHON_FRONT),
        ("lı", PHON_BACK),
        ("li", PHON_FRONT),
        ("lu", PHON_BACK),
        ("lü", PHON_FRONT),
        ("sız", PHON_BACK),
        ("siz", PHON_FRONT),
        ("suz", PHON_BACK),
        ("süz", PHON_FRONT),
    ] {
        add(
            15,
            suf,
            CAT_NOMINAL,
            req,
            forbid_prevowel_on_cons,
            None,
            "TR_NDERIV",
        );
    }

    // Slot 52: Finite Verbal Person (`-Im`, `-sIn`, `-k`, `-Iz`, `-sInIz`, `-lAr`)
    for (suf, req, forb) in [
        ("ım", PHON_BACK, forbid_prog_only),
        ("im", PHON_FRONT, forbid_prog_only),
        ("um", 0, forbid_prog_only), // `-iyor` always takes `-um` regardless of root harmony!
        ("üm", PHON_FRONT, forbid_prog_only),
        ("m", 0, forbid_prevowel_on_cons),
        ("n", 0, forbid_prevowel_on_cons),
        ("k", 0, forbid_prevowel_on_cons),
        ("ız", PHON_BACK, forbid_prog_only),
        ("iz", PHON_FRONT, forbid_prog_only),
        ("uz", 0, forbid_prog_only), // `-iyor-uz`!
        ("üz", PHON_FRONT, forbid_prog_only),
        ("sın", PHON_BACK, forbid_prevowel_on_cons),
        ("sin", PHON_FRONT, forbid_prevowel_on_cons),
        ("sun", 0, forbid_prevowel_on_cons),
        ("sün", PHON_FRONT, forbid_prevowel_on_cons),
        ("sınız", PHON_BACK, forbid_prevowel_on_cons),
        ("siniz", PHON_FRONT, forbid_prevowel_on_cons),
        ("sunuz", 0, forbid_prevowel_on_cons),
        ("sünüz", PHON_FRONT, forbid_prevowel_on_cons),
        ("lar", 0, forbid_prevowel_on_cons),
        ("ler", PHON_FRONT, forbid_prevowel_on_cons),
    ] {
        add(52, suf, CAT_VERBAL, req, forb, None, "TR_VPERS");
    }

    // Slot 44: Verbal & Predicative Nominal Past / Evidential / Conditional (`-dI/-tI`, `-mIş`, `-sA`)
    for (suf, req) in [
        ("dı", 0), // `iyor-du` can follow front root (`çalış-ıyor-du`)!
        ("di", PHON_FRONT),
        ("du", 0),
        ("dü", PHON_FRONT),
        ("tı", PHON_BACK),
        ("ti", PHON_FRONT),
        ("tu", PHON_BACK),
        ("tü", PHON_FRONT),
        ("mış", PHON_BACK),
        ("miş", PHON_FRONT),
        ("muş", 0), // `iyor-muş` (`çalış-ıyor-muş`)!
        ("müş", PHON_FRONT),
        ("sa", PHON_BACK),
        ("se", PHON_FRONT),
    ] {
        add(
            44,
            suf,
            CAT_NOMINAL | CAT_VERBAL,
            req,
            forbid_prevowel_on_cons,
            Some(("Tense", "Past")),
            "TR_VTAM_OUTER",
        );
    }

    // Slot 36: Primary Verbal Tense / Aspect / Mood (`-Iyor`, `-AcAk`, `-Ir/-Ar/-r`, `-mAz`, `-AlIm`, `-mAlI`)
    // Progressive `-Iyor` permits `PHON_BOUND_PROG_DROP` (`başl-ıyor`, `ar-ıyor`)!
    for (suf, req) in [
        ("ıyor", PHON_BACK),
        ("iyor", PHON_FRONT),
        ("uyor", PHON_BACK),
        ("üyor", PHON_FRONT),
    ] {
        add(
            36,
            suf,
            CAT_VERBAL,
            req,
            0,
            Some(("Aspect", "Prog")),
            "TR_VPROG",
        );
    }
    add(
        36,
        "yor",
        CAT_VERBAL,
        0,
        forbid_prog_only,
        Some(("Aspect", "Prog")),
        "TR_VPROG",
    );

    for (suf, req, forb) in [
        ("acak", PHON_BACK, forbid_prog_only),
        ("ecek", PHON_FRONT, forbid_prog_only),
        ("acağ", PHON_BACK, forbid_prog_only),
        ("eceğ", PHON_FRONT, forbid_prog_only),
        ("yacak", PHON_BACK, forbid_prevowel_on_cons),
        ("yecek", PHON_FRONT, forbid_prevowel_on_cons),
        ("yacağ", PHON_BACK, forbid_prevowel_on_cons),
        ("yeceğ", PHON_FRONT, forbid_prevowel_on_cons),
        ("ır", PHON_BACK, forbid_prog_only),
        ("ir", PHON_FRONT, forbid_prog_only),
        ("ur", PHON_BACK, forbid_prog_only),
        ("ür", PHON_FRONT, forbid_prog_only),
        ("ar", PHON_BACK, forbid_prog_only),
        ("er", PHON_FRONT, forbid_prog_only),
        ("maz", PHON_BACK, forbid_prevowel_on_cons),
        ("mez", PHON_FRONT, forbid_prevowel_on_cons),
        ("alım", PHON_BACK, forbid_prog_only),
        ("elim", PHON_FRONT, forbid_prog_only),
        ("yalım", PHON_BACK, forbid_prevowel_on_cons),
        ("yelim", PHON_FRONT, forbid_prevowel_on_cons),
        ("malı", PHON_BACK, forbid_prevowel_on_cons),
        ("meli", PHON_FRONT, forbid_prevowel_on_cons),
    ] {
        add(36, suf, CAT_VERBAL, req, forb, None, "TR_VTAM");
    }

    // Slot 14: Verbal Negation (`-mA`, `-m` before `-Iyor`; fused impotential `-AmA` pushed below)
    add(
        14,
        "ma",
        CAT_VERBAL,
        PHON_BACK,
        forbid_prevowel_on_cons,
        Some(("Polarity", "Neg")),
        "TR_VNEG",
    );
    add(
        14,
        "me",
        CAT_VERBAL,
        PHON_FRONT,
        forbid_prevowel_on_cons,
        Some(("Polarity", "Neg")),
        "TR_VNEG",
    );
    add(
        14,
        "m",
        CAT_VERBAL,
        0,
        forbid_prevowel_on_cons,
        Some(("Polarity", "Neg")),
        "TR_VNEG_PROG",
    );

    // Slot 13: Verbal Ability / Impotential (`-Abil` / `-yAbil`, impotential `-A` / `-yA`)
    for (suf, req, forb) in [
        ("abil", PHON_BACK, forbid_prog_only),
        ("ebil", PHON_FRONT, forbid_prog_only),
        ("yabil", PHON_BACK, forbid_prevowel_on_cons),
        ("yebil", PHON_FRONT, forbid_prevowel_on_cons),
        ("a", PHON_BACK, forbid_prog_only),
        ("e", PHON_FRONT, forbid_prog_only),
        ("ya", PHON_BACK, forbid_prevowel_on_cons),
        ("ye", PHON_FRONT, forbid_prevowel_on_cons),
    ] {
        add(13, suf, CAT_VERBAL, req, forb, None, "TR_VABIL");
    }

    // Slot 12: Verbal Passive / Reflexive (`-Il`, `-In`, `-n`)
    for (suf, req, forb) in [
        ("ıl", PHON_BACK, forbid_prog_only),
        ("il", PHON_FRONT, forbid_prog_only),
        ("ul", PHON_BACK, forbid_prog_only),
        ("ül", PHON_FRONT, forbid_prog_only),
        ("ın", PHON_BACK, forbid_prog_only),
        ("in", PHON_FRONT, forbid_prog_only),
        ("un", PHON_BACK, forbid_prog_only),
        ("ün", PHON_FRONT, forbid_prog_only),
        ("n", PHON_ENDS_VOWEL, forbid_prevowel_on_cons),
    ] {
        add(
            12,
            suf,
            CAT_VERBAL,
            req,
            forb,
            Some(("Voice", "Pass")),
            "TR_VPASS",
        );
    }

    // Buffer-`n` nominal case markers (`-ndA`, `-ndAn`, `-nA`, `-nI`, Slot 40) carry +100 weight
    // so genuine vowel-dropped stems (`burn-u` -> `burun`) outrank spurious bare-root `C + nV` splits.
    for (suf, req, case_val, tag) in [
        ("nda", PHON_BACK, "Loc", "TR_LOC"),
        ("nde", PHON_FRONT, "Loc", "TR_LOC"),
        ("ndan", PHON_BACK, "Abl", "TR_ABL"),
        ("nden", PHON_FRONT, "Abl", "TR_ABL"),
        ("na", PHON_BACK, "Dat", "TR_DAT"),
        ("ne", PHON_FRONT, "Dat", "TR_DAT"),
        ("nı", PHON_BACK, "Acc", "TR_ACC"),
        ("ni", PHON_FRONT, "Acc", "TR_ACC"),
        ("nu", PHON_BACK, "Acc", "TR_ACC"),
        ("nü", PHON_FRONT, "Acc", "TR_ACC"),
    ] {
        rules.push(
            MorphotacticSuffixRule::new(
                40,
                suf,
                MorphemeRole::Suffix,
                CAT_NOMINAL | CAT_VERBAL,
                tag,
            )
            .with_min_stem_chars(1)
            .with_phon_constraints(req, forbid_prevowel_on_cons)
            .with_feat("Case", case_val)
            .with_penalty_weight(1_100),
        );
    }

    // Single-consonant aorist `-r` carries +50 penalty so noun plurals (`ağaç-lar` -> `ağaç`)
    // outrank denominal `-la-r` (`ağaçla-r`) derivations.
    rules.push(
        MorphotacticSuffixRule::new(36, "r", MorphemeRole::Suffix, CAT_VERBAL, "TR_VTAM")
            .with_min_stem_chars(1)
            .with_phon_constraints(0, forbid_prevowel_on_cons)
            .with_penalty_weight(1_050),
    );

    // Fused impotential `-AmA` / `-yAmA` (Slot 14, slightly preferred over denominal `-A` + `-mA`).
    for (suf, req, forb) in [
        ("ama", PHON_BACK, forbid_prog_only),
        ("eme", PHON_FRONT, forbid_prog_only),
        ("yama", PHON_BACK, forbid_prevowel_on_cons),
        ("yeme", PHON_FRONT, forbid_prevowel_on_cons),
        ("am", PHON_BACK, forbid_prog_only),
        ("em", PHON_FRONT, forbid_prog_only),
        ("yam", PHON_BACK, forbid_prevowel_on_cons),
        ("yem", PHON_FRONT, forbid_prevowel_on_cons),
    ] {
        rules.push(
            MorphotacticSuffixRule::new(14, suf, MorphemeRole::Suffix, CAT_VERBAL, "TR_VIMPOT")
                .with_min_stem_chars(1)
                .with_phon_constraints(req, forb)
                .with_feat("Polarity", "Neg")
                .with_penalty_weight(950),
        );
    }

    // Slot 11: Verbal Causative (`-DIr`, `-t`) — stackable!
    for (suf, req) in [
        ("dır", PHON_BACK),
        ("dir", PHON_FRONT),
        ("dur", PHON_BACK),
        ("dür", PHON_FRONT),
        ("tır", PHON_BACK),
        ("tir", PHON_FRONT),
        ("tur", PHON_BACK),
        ("tür", PHON_FRONT),
        ("t", 0),
    ] {
        let r = MorphotacticSuffixRule::new(11, suf, MorphemeRole::Suffix, CAT_VERBAL, "TR_VCAUS")
            .with_allow_same_slot(true)
            .with_min_stem_chars(1)
            .with_phon_constraints(req, forbid_prevowel_on_cons)
            .with_feat("Voice", "Cau");
        rules.push(r);
    }

    rules
}

#[cfg(all(test, feature = "bundled-dicts"))]
mod tests {
    use super::*;
    use crate::engines::run_segmentation_pipeline;

    #[test]
    fn turkish_segmenter_handles_voicing_vdrop_doubling_apostrophes_verbs_and_like_num() {
        let seg = TurkishSegmenter::new().unwrap();
        let lim = SegmenterLimits::default();

        // 1. Apostrophe proper nouns, abbreviations, numbers, and multi-word NORM exceptions.
        let s1 = "A.B.D.'de ve İstanbul'dan 1914'teki AB kararını Dr. Murat inceledi.";
        let cs = run_segmentation_pipeline(&seg, s1, SegmentationGranularity::CliticSplit, &lim)
            .unwrap();
        let toks: Vec<&str> = cs.iter().map(|t| &s1[t.orig_span.clone()]).collect();
        assert_eq!(
            toks,
            vec![
                "A.B.D.'de",
                "ve",
                "İstanbul'dan",
                "1914'teki",
                "AB",
                "kararını",
                "Dr.",
                "Murat",
                "inceledi",
                "."
            ]
        );
        assert_eq!(cs[2].lemma.as_deref(), Some("İstanbul"));
        assert_eq!(cs[3].lemma.as_deref(), Some("1914"));
        assert_eq!(cs[4].norm_form.as_deref(), Some("Avrupa Birliği"));
        assert_eq!(cs[5].lemma.as_deref(), Some("karar"));
        assert_eq!(cs[8].lemma.as_deref(), Some("incele"));

        // 2. Voicing (`kitabımız` -> `kitap`), vowel drop (`burnu` -> `burun`, `şehrin` -> `şehir`),
        //    doubling (`hakkı` -> `hak`), compound P3sg (`zeytinyağları` -> `zeytinyağı`), and verbs.
        let s2 = "Kitabımız burnu şehrin hakkı zeytinyağları kullanılmıyordu bulamadım.";
        let cs2 = run_segmentation_pipeline(&seg, s2, SegmentationGranularity::CliticSplit, &lim)
            .unwrap();
        let lems2: Vec<Option<&str>> = cs2.iter().map(|t| t.lemma.as_deref()).collect();
        assert_eq!(
            lems2,
            vec![
                Some("kitap"),
                Some("burun"),
                Some("şehir"),
                Some("hak"),
                Some("zeytinyağı"),
                Some("kullan"),
                Some("bul"),
                Some("."),
            ]
        );

        // 3. `split_apostrophe_case: true` splits `"İstanbul'dan"` into `["İstanbul", "'dan"]`.
        let split_seg =
            TurkishSegmenter::with_options(TurkishOptions::new().with_split_apostrophe_case(true))
                .unwrap();
        let cs3 = run_segmentation_pipeline(
            &split_seg,
            "İstanbul'dan",
            SegmentationGranularity::CliticSplit,
            &lim,
        )
        .unwrap();
        let toks3: Vec<&str> = cs3
            .iter()
            .map(|t| &"İstanbul'dan"[t.orig_span.clone()])
            .collect();
        assert_eq!(toks3, vec!["İstanbul", "'dan"]);

        // 4. `tr_like_num` checks cardinals, ordinals, suffixes, and uppercase forms.
        assert!(tr_like_num("bir"));
        assert!(tr_like_num("milyonuncu"));
        assert!(tr_like_num("BİRİNCİ"));
        assert!(tr_like_num("BIRINCI"));
        assert!(tr_like_num("100üncü"));
        assert!(tr_like_num("2nci"));
        assert!(!tr_like_num("kitap"));
    }
}
