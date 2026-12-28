//! Hungarian (`hu`) clean-room Wiktionary (`CC BY-SA 4.0`) vowel-harmony, vowel-lengthening,
//! digraph-assimilation, 18-case, and `-e` interrogative-clitic segmenter.
//!
//! Isolates Hungarian morphological analysis completely from `emMorph` (`GPL-3.0` code and
//! `CC BY-NC-SA 4.0` non-commercial lexicon) by combining a three-section Wiktionary
//! (`kaikki.org`, `CC BY-SA 4.0`) lexicon (`#LEMMAS` `35,845`, `#OBLIQUE` `783` irregular bound
//! stems, and `#FORMS` `33,068` direct inflection mappings) with clean-room three-way vowel
//! harmony, stem-final vowel-lengthening restoration (`almával -> alma`, `zenében -> zene`),
//! digraph-aware `-val/-vel` and `-vá/-vé` total consonant assimilation restoration
//! (`kézzel -> kéz`, `busszal -> busz`, `királlyal -> király`), 18 nominal cases, possessive and
//! verbal suffixes, optional external `.hfstol` support, `spaCy` v3.8.21 (`MIT`) exceptions
//! (`°C`, `°C.`, `99°`, `2026-ban`), `-e` interrogative enclitic detachment (`tudod-e -> tudod + -e`),
//! and clean-room `hu_like_num`.

use std::collections::{BTreeMap, BTreeSet};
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
use crate::langs::b::hu_lex;
use crate::lexicon::{BoundedResourceLoader, FstRuntime};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-1 — Isolate Hungarian segmentation completely from GPL-3.0 / CC BY-NC-SA 4.0 emMorph assets.
// DD:F-2 — Execute deterministic vowel-harmony, assimilation, and suffix-slot lookups with i64 weights.
// DD:F-3 — Preserve exact contiguous UTF-8 byte spans across -e clitic detachment, 99°, and 2026-ban forms.
// DD:F-4 — Share immutable Wiktionary lexicons and MorphotacticFstEngine via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Validate that bundled Wiktionary Hungarian lexicon stays under the 2 MiB uncompressed ceiling.
// DD:DQ-11 — Enforce SegmenterLimits byte, entry, and visit caps on external dictionaries and .hfstol files.
// DD:DQ-37 — Attribute CC BY-SA 4.0 Wiktionary Hungarian vocabulary separately in NOTICE and README.md.
// DD:DQ-47 — Scan newline chunks with WordPunctScanner and project AnalyzedWord across 3 granularities.
// DD:DQ-48 — Replace GPL/CC BY-NC-SA emMorph assets with CC BY-SA 4.0 Wiktionary stems and runtime .hfstol support.
// DD:DQ-61 — Activate Hungarian ("hu") in Archetype B and eliminate O-3 unimplemented branches.
// DD:DQ-62 — Integrate external .hfstol FstRuntime (EmMorphBracketed / PlusSeparated) via MorphotacticFstEngine.
// DD:DQ-65 — Implement 3-way vowel harmony, á/é lengthening, digraph -val/-vel assimilation, -e clitic split, and hu_like_num.
// DD:DQ-66 — Reject dictionary-less initialization without bundled-dicts via SpacyError::Config and track serializability.

pub use hu_lex::{HU_STOP_WORDS, hu_like_num};

#[cfg(feature = "bundled-dicts")]
static BUNDLED_HU_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/hu_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_HU_CORE: OnceLock<Arc<HungarianCoreData>> = OnceLock::new();

static HU_SCANNER: OnceLock<WordPunctScanner> = OnceLock::new();

const CAT_ALL: u32 = 1;
const PHON_BACK: u32 = 1 << 0;
const PHON_FRONT: u32 = 1 << 1;
const PHON_FRONT_ROUND: u32 = 1 << 2;
const PHON_BOUND_OBLIQUE: u32 = 1 << 3;

#[derive(Debug, Clone)]
struct HungarianCoreData {
    engine: MorphotacticFstEngine,
    direct_forms: BTreeMap<Box<str>, Box<str>>,
}

fn cached_hu_scanner() -> Result<WordPunctScanner> {
    if let Some(existing) = HU_SCANNER.get() {
        return Ok(existing.clone());
    }
    let config = WordPunctScannerConfig::new()
        .with_preserve_internal_hyphen(true)
        .with_preserve_internal_apostrophe(true)
        .with_split_digit_letter_transitions(false)
        .with_group_repeated_end_punct(false);
    let built = WordPunctScanner::with_exceptions(config, hu_lex::build_hu_exceptions())?;
    if HU_SCANNER.set(built.clone()).is_err()
        && let Some(raced) = HU_SCANNER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_hu_core() -> Result<Arc<HungarianCoreData>> {
    if let Some(existing) = BUNDLED_HU_CORE.get() {
        return Ok(Arc::clone(existing));
    }
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_HU_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Hungarian dictionary is not valid UTF-8: {e}"),
    })?;
    let mut parsed = RawHuLexData::default();
    parse_hu_lexicon_text(text, &mut parsed, None)?;
    let built = Arc::new(compile_hungarian_core(parsed, None)?);
    if BUNDLED_HU_CORE.set(Arc::clone(&built)).is_err()
        && let Some(raced) = BUNDLED_HU_CORE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(built)
}

/// Configuration options for [`HungarianSegmenter`].
#[derive(Debug, Clone)]
pub struct HungarianOptions {
    /// Detach the hyphenated interrogative enclitic `-e` (`tudod-e` -> `tudod` + `-e`) under
    /// `CliticSplit` (`true` by default, matching `spaCy` `hu`).
    pub split_interrogative_clitic: bool,
    /// When `true`, ignores the embedded Wiktionary lexicon and uses only caller-supplied words.
    pub replace_bundled_lexicon: bool,
    /// Additional Hungarian base lemmas (`#LEMMAS`).
    pub additional_words: BTreeSet<Box<str>>,
    /// Additional bound oblique stems (`(stem, lemma)` pairs for `#OBLIQUE`).
    pub additional_oblique_stems: Vec<(Box<str>, Box<str>)>,
    /// Additional direct inflected-form to lemma mappings (`#FORMS`).
    pub additional_direct_forms: BTreeMap<Box<str>, Box<str>>,
    /// Optional path to an external Hungarian dictionary file loaded via [`BoundedResourceLoader`].
    pub external_dict_path: Option<PathBuf>,
    /// Optional path to an external `.hfstol` transducer file loaded via [`FstRuntime::from_hfstol_file`].
    pub external_hfstol_path: Option<PathBuf>,
    /// Output tag format expected from [`Self::external_hfstol_path`] (`EmMorphBracketed` by default).
    pub fst_format: FstAnalysisFormat,
    /// Resource, entry, and visit limits applied when loading external files.
    pub limits: SegmenterLimits,
}

impl Default for HungarianOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl HungarianOptions {
    /// Creates default [`HungarianOptions`] (`split_interrogative_clitic = true`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            split_interrogative_clitic: true,
            replace_bundled_lexicon: false,
            additional_words: BTreeSet::new(),
            additional_oblique_stems: Vec::new(),
            additional_direct_forms: BTreeMap::new(),
            external_dict_path: None,
            external_hfstol_path: None,
            fst_format: FstAnalysisFormat::EmMorphBracketed,
            limits: SegmenterLimits::default(),
        }
    }

    /// Enables or disables `-e` interrogative enclitic splitting under `CliticSplit`.
    #[must_use]
    pub const fn with_split_interrogative_clitic(mut self, split: bool) -> Self {
        self.split_interrogative_clitic = split;
        self
    }

    /// Adds custom Hungarian base lemmas on top of the active lexicon.
    #[must_use]
    pub fn with_additional_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for w in words {
            let trimmed = w.as_ref().trim();
            if !trimmed.is_empty() {
                self.additional_words.insert(Box::from(trimmed));
            }
        }
        self
    }

    /// Replaces the bundled lexicon exclusively with `words`.
    #[must_use]
    pub fn with_replace_words<I, S>(mut self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.replace_bundled_lexicon = true;
        self.additional_words.clear();
        self.with_additional_words(words)
    }

    /// Registers an irregular bound oblique stem `(stem, lemma)` (such as `("lov", "ló")`).
    #[must_use]
    pub fn with_oblique_stem(mut self, stem: impl AsRef<str>, lemma: impl AsRef<str>) -> Self {
        let s = stem.as_ref().trim();
        let l = lemma.as_ref().trim();
        if !s.is_empty() && !l.is_empty() {
            self.additional_oblique_stems
                .push((Box::from(s.to_lowercase()), Box::from(l)));
        }
        self
    }

    /// Registers a direct inflected-form to lemma mapping (such as `("tudod", "tud")`).
    #[must_use]
    pub fn with_direct_form(mut self, form: impl AsRef<str>, lemma: impl AsRef<str>) -> Self {
        let f = form.as_ref().trim();
        let l = lemma.as_ref().trim();
        if !f.is_empty() && !l.is_empty() {
            self.additional_direct_forms
                .insert(Box::from(f.to_lowercase()), Box::from(l));
        }
        self
    }

    /// Loads an external Hungarian word list or 3-section (`#LEMMAS` / `#OBLIQUE` / `#FORMS`) file from `path`.
    #[must_use]
    pub fn with_external_dict_path(mut self, path: impl AsRef<Path>) -> Self {
        self.external_dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Replaces the bundled lexicon exclusively with the external dictionary file at `path`.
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

    /// Sets the [`FstAnalysisFormat`] used to decode external `.hfstol` output strings.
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

/// Pure-Rust clean-room Hungarian (`hu`) morphological segmenter.
#[derive(Debug, Clone)]
pub struct HungarianSegmenter {
    core: Arc<HungarianCoreData>,
    scanner: WordPunctScanner,
    split_interrogative_clitic: bool,
}

impl HungarianSegmenter {
    /// Constructs a [`HungarianSegmenter`] with default [`HungarianOptions`] and the bundled Wiktionary lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when compiled without `bundled-dicts`.
    pub fn new() -> Result<Self> {
        Self::with_options(HungarianOptions::new())
    }

    /// Constructs a [`HungarianSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] if no dictionary or `.hfstol` transducer is supplied when
    /// `bundled-dicts` is disabled, or propagates loader errors on malformed external files.
    pub fn with_options(options: HungarianOptions) -> Result<Self> {
        let scanner = cached_hu_scanner()?;
        let has_custom = !options.additional_words.is_empty()
            || !options.additional_oblique_stems.is_empty()
            || !options.additional_direct_forms.is_empty()
            || options.external_dict_path.is_some()
            || options.external_hfstol_path.is_some();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon && !has_custom {
            let core = bundled_hu_core()?;
            return Ok(Self {
                core,
                scanner,
                split_interrogative_clitic: options.split_interrogative_clitic,
            });
        }

        let mut raw_data = RawHuLexData::default();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon {
            let loader = BoundedResourceLoader::new(options.limits);
            let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_HU_WORDS_ZLIB)?;
            BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                format: "utf8",
                message: format!("bundled Hungarian dictionary is not valid UTF-8: {e}"),
            })?;
            parse_hu_lexicon_text(text, &mut raw_data, None)?;
        }

        #[cfg(not(feature = "bundled-dicts"))]
        if !has_custom {
            return Err(SpacyError::Config(String::from(
                "HungarianSegmenter requires `bundled-dicts` or explicit words / external dictionary / `.hfstol` via HungarianOptions",
            )));
        }

        for w in &options.additional_words {
            raw_data.lemmas.insert(Box::from(w.to_lowercase()));
        }
        for (stem, lem) in &options.additional_oblique_stems {
            raw_data.oblique.push((stem.clone(), lem.clone()));
        }
        for (form, lem) in &options.additional_direct_forms {
            raw_data.forms.insert(form.clone(), lem.clone());
        }
        if let Some(ref path) = options.external_dict_path {
            let loader = BoundedResourceLoader::new(options.limits);
            let raw_bytes = loader.read_file_bytes(path)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| {
                SpacyError::InvalidInput(format!(
                    "external Hungarian dictionary is not valid UTF-8: {e}"
                ))
            })?;
            parse_hu_lexicon_text(text, &mut raw_data, Some(&options.limits))?;
        }

        let external_fst = if let Some(ref fst_path) = options.external_hfstol_path {
            let fst = FstRuntime::from_hfstol_file(fst_path, &options.limits)?;
            Some((fst, options.fst_format))
        } else {
            None
        };

        if raw_data.lemmas.is_empty() && external_fst.is_none() {
            return Err(SpacyError::Config(String::from(
                "HungarianSegmenter initialized with an empty lexicon and no external .hfstol transducer",
            )));
        }

        let core = Arc::new(compile_hungarian_core(raw_data, external_fst)?);
        Ok(Self {
            core,
            scanner,
            split_interrogative_clitic: options.split_interrogative_clitic,
        })
    }
}

impl RawSegmenter for HungarianSegmenter {
    fn lang_code(&self) -> &str {
        "hu"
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
        let tokens = coalesce_hungarian_tokens(text, raw_tokens);

        let mut analyzed_words = Vec::with_capacity(tokens.len());
        for tok in tokens {
            let orig_span = view.project_to_original(tok.span.clone())?;
            let surface = &text[tok.span.clone()];
            let word = match tok.kind {
                ScannedTokenKind::Exception(exc_idx) => {
                    self.scanner.expand_exception(text, orig_span, exc_idx)?
                }
                ScannedTokenKind::Punct => AnalyzedWord::new(orig_span.clone(), "HU_PUNCT")
                    .with_lemma(surface)
                    .with_upos(Pos::Punct)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(MorphemeRole::Punct, orig_span, "HU_PUNCT")
                            .with_lemma(surface)
                            .with_upos(Pos::Punct),
                    ]),
                ScannedTokenKind::Symbol => AnalyzedWord::new(orig_span.clone(), "HU_SYM")
                    .with_lemma(surface)
                    .with_upos(Pos::Sym)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(MorphemeRole::Symbol, orig_span, "HU_SYM")
                            .with_lemma(surface)
                            .with_upos(Pos::Sym),
                    ]),
                ScannedTokenKind::UrlOrEmail => AnalyzedWord::new(orig_span.clone(), "HU_URL")
                    .with_lemma(surface)
                    .with_upos(Pos::X)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, "HU_URL")
                            .with_lemma(surface)
                            .with_upos(Pos::X),
                    ]),
                ScannedTokenKind::Numeric => {
                    self.analyze_hungarian_number_or_unit(view.original(), orig_span)
                }
                ScannedTokenKind::Word => {
                    self.analyze_hungarian_word(view.original(), orig_span)?
                }
            };
            analyzed_words.push(word);
        }

        project_analyzed_words(view.original(), &analyzed_words, granularity)
    }
}

impl HungarianSegmenter {
    fn analyze_hungarian_number_or_unit(
        &self,
        orig_text: &str,
        orig_span: Range<usize>,
    ) -> AnalyzedWord {
        let surface = &orig_text[orig_span.clone()];
        if let Some(hyph_rel) = surface.rfind('-')
            && hyph_rel > 0
            && hyph_rel + 1 < surface.len()
            && surface[hyph_rel + 1..]
                .chars()
                .all(|c| c.is_alphabetic() && c.is_lowercase())
        {
            let head = &surface[..hyph_rel];
            let split_at = orig_span.start + hyph_rel;
            return AnalyzedWord::new(orig_span.clone(), "HU_NUM_HYPHEN_CASE")
                .with_lemma(head)
                .with_upos(Pos::Num)
                .with_morphemes(vec![
                    AnalyzedMorpheme::new(
                        MorphemeRole::Stem,
                        orig_span.start..split_at,
                        "HU_NUM_STEM",
                    )
                    .with_lemma(head)
                    .with_upos(Pos::Num),
                    AnalyzedMorpheme::new(
                        MorphemeRole::Suffix,
                        split_at..orig_span.end,
                        "HU_HYPHEN_CASE",
                    ),
                ]);
        }

        AnalyzedWord::new(orig_span.clone(), "HU_NUM")
            .with_lemma(surface)
            .with_upos(Pos::Num)
            .with_morphemes(vec![
                AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, "HU_NUM")
                    .with_lemma(surface)
                    .with_upos(Pos::Num),
            ])
    }

    fn analyze_hungarian_word(
        &self,
        orig_text: &str,
        orig_span: Range<usize>,
    ) -> Result<AnalyzedWord> {
        let surface = &orig_text[orig_span.clone()];

        // 1. Hyphenated interrogative enclitic `-e` (`tudod-e`, `Lakik-e`):
        //    only when preceded by a lowercase alphabetic character!
        if let Some(host_str) = surface.strip_suffix("-e")
            && host_str
                .chars()
                .last()
                .is_some_and(|c| c.is_alphabetic() && c.is_lowercase())
        {
            let host_end = orig_span.end - 2;
            let host_analyzed =
                self.analyze_hungarian_simplex(orig_text, orig_span.start..host_end)?;
            let host_lem = host_analyzed
                .lemma
                .clone()
                .unwrap_or_else(|| Box::from(host_str.to_lowercase()));
            let clit_role = if self.split_interrogative_clitic {
                MorphemeRole::Enclitic
            } else {
                MorphemeRole::Suffix
            };

            let mut morphs = if host_analyzed.morphemes.is_empty() {
                vec![
                    AnalyzedMorpheme::new(
                        MorphemeRole::Stem,
                        orig_span.start..host_end,
                        "HU_QST_HOST",
                    )
                    .with_lemma(host_lem.clone()),
                ]
            } else {
                host_analyzed.morphemes
            };
            morphs.push(
                AnalyzedMorpheme::new(clit_role, host_end..orig_span.end, "HU_CLITIC_E")
                    .with_lemma("-e")
                    .with_feat("Clitic", "E"),
            );

            return Ok(AnalyzedWord::new(orig_span, "HU_INTERROGATIVE_E")
                .with_lemma(host_lem)
                .with_feat("Clitic", "E")
                .with_morphemes(morphs));
        }

        // 2. Standalone hyphenated suffix/prefix tokens (`-ban`, `-nak`, `bel-`) or hyphenated
        //    proper/acronym case forms (`CD-ROM-okrol`, `Szabolcs-Szatmár-Bereg`).
        if surface.starts_with('-') || surface.ends_with('-') {
            return Ok(AnalyzedWord::new(orig_span.clone(), "HU_HYPHEN_PART")
                .with_lemma(surface)
                .with_morphemes(vec![
                    AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, "HU_HYPHEN_PART")
                        .with_lemma(surface),
                ]));
        }
        if let Some(hyph_rel) = surface.rfind('-')
            && hyph_rel > 0
            && hyph_rel + 1 < surface.len()
        {
            let head = &surface[..hyph_rel];
            let tail = &surface[hyph_rel + 1..];
            // Acronym/number + hyphenated case suffix (`CD-ROM-okrol`) vs hyphenated compound (`Lakik-elem`).
            if head.chars().any(|c| c.is_uppercase() || c.is_numeric())
                && tail.chars().all(|c| c.is_alphabetic() && c.is_lowercase())
                && is_known_hu_case_tail(tail)
            {
                let split_at = orig_span.start + hyph_rel;
                return Ok(AnalyzedWord::new(orig_span.clone(), "HU_ACRONYM_CASE")
                    .with_lemma(head)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(
                            MorphemeRole::Stem,
                            orig_span.start..split_at,
                            "HU_ACRONYM_STEM",
                        )
                        .with_lemma(head),
                        AnalyzedMorpheme::new(
                            MorphemeRole::Suffix,
                            split_at..orig_span.end,
                            "HU_HYPHEN_CASE",
                        ),
                    ]));
            }
        }

        self.analyze_hungarian_simplex(orig_text, orig_span)
    }

    fn analyze_hungarian_simplex(
        &self,
        orig_text: &str,
        orig_span: Range<usize>,
    ) -> Result<AnalyzedWord> {
        let surface = &orig_text[orig_span.clone()];
        let low = surface.to_lowercase();
        let same_char_count = low.chars().count() == surface.chars().count();

        // 1. If external `.hfstol` is attached, delegate directly through MorphotacticFstEngine.
        if self.core.engine.has_external_fst()
            && same_char_count
            && let Some(ext_word) =
                self.core
                    .engine
                    .analyze_word_with_lookup(orig_text, orig_span.clone(), &low)?
        {
            return Ok(ext_word);
        }

        // 2. Direct `#LEMMAS` match (`strip_depth == 0`) wins immediately unless `low` is recorded
        //    in `#FORMS` with a distinct base lemma or is a regular geminated `-val/-vel`
        //    instrumental (`kézzel -> kéz`, `jéggel -> jég`) of an unbound `#LEMMAS` noun.
        let direct_form_lemma = self.core.direct_forms.get(low.as_str()).cloned();
        let geminate_ins_base = self.find_geminate_instrumental_base(&low);
        let effective_target = direct_form_lemma.or(geminate_ins_base);
        if effective_target.is_none()
            && self
                .core
                .engine
                .lookup_roots(&low)
                .iter()
                .any(|r| !r.is_bound)
            && same_char_count
            && let Some(direct) =
                self.core
                    .engine
                    .analyze_word_with_lookup(orig_text, orig_span.clone(), &low)?
        {
            return Ok(direct);
        }

        // 3. Morphophonemic suffix-slot analyzer + cross-check with Wiktionary `#FORMS` table.
        if same_char_count {
            let candidates =
                self.core
                    .engine
                    .search_builtin_candidates(orig_text, orig_span.clone(), &low)?;
            let chosen = if let Some(ref target_lem) = effective_target {
                candidates
                    .iter()
                    .find(|c| c.strip_depth > 0 && &c.lemma == target_lem)
                    .or_else(|| candidates.iter().find(|c| &c.lemma == target_lem))
                    .or_else(|| candidates.first())
            } else {
                candidates.first()
            };

            if let Some(best) = chosen {
                let effective_lemma = effective_target.unwrap_or_else(|| best.lemma.clone());
                let mut word =
                    AnalyzedWord::new(orig_span, best.rule_tag).with_lemma(effective_lemma.clone());
                word.feats.clone_from(&best.feats);
                let mut morphs = Vec::with_capacity(1 + best.suffix_morphemes.len());
                morphs.push(
                    AnalyzedMorpheme::new(
                        MorphemeRole::Stem,
                        best.stem_orig_span.clone(),
                        best.rule_tag,
                    )
                    .with_lemma(effective_lemma),
                );
                morphs.extend(best.suffix_morphemes.iter().cloned());
                word = word.with_morphemes(morphs);
                return Ok(word);
            }
        }

        if let Some(f_lem) = effective_target {
            return Ok(AnalyzedWord::new(orig_span.clone(), "HU_WIKT_FORM")
                .with_lemma(f_lem.clone())
                .with_morphemes(vec![
                    AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, "HU_WIKT_FORM")
                        .with_lemma(f_lem),
                ]));
        }

        let fallback = if surface.chars().next().is_some_and(char::is_uppercase) {
            String::from(surface)
        } else {
            low
        };
        Ok(AnalyzedWord::new(orig_span.clone(), "HU_OOV")
            .with_lemma(fallback.clone())
            .with_morphemes(vec![
                AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, "HU_OOV").with_lemma(fallback),
            ]))
    }

    fn find_geminate_instrumental_base(&self, low: &str) -> Option<Box<str>> {
        if matches!(low, "azonnal" | "reggel" | "nappal" | "éjjel") {
            return None;
        }
        let stem = low.strip_suffix("al").or_else(|| low.strip_suffix("el"))?;
        let chars: Vec<char> = stem.chars().collect();
        if chars.len() < 3 {
            return None;
        }
        let c_last = chars[chars.len() - 1];
        let c_prev = chars[chars.len() - 2];
        if c_last != c_prev || is_hu_vowel(c_last) {
            return None;
        }
        let base: String = chars[..chars.len() - 1].iter().collect();
        self.core
            .engine
            .lookup_roots(&base)
            .iter()
            .find(|r| !r.is_bound)
            .map(|r| r.lemma.clone())
    }
}

fn is_known_hu_case_tail(s: &str) -> bool {
    matches!(
        s,
        "ban"
            | "ben"
            | "ba"
            | "be"
            | "ból"
            | "ből"
            | "on"
            | "en"
            | "ön"
            | "n"
            | "ra"
            | "re"
            | "ról"
            | "ről"
            | "nál"
            | "nél"
            | "hoz"
            | "hez"
            | "höz"
            | "tól"
            | "től"
            | "nak"
            | "nek"
            | "val"
            | "vel"
            | "ig"
            | "ért"
            | "ként"
            | "kor"
            | "okrol"
            | "okról"
            | "ekről"
    )
}

/// Coalesces Hungarian degree/temperature/section/percent/currency expressions, ordinal dates, and
/// hyphenated numeric/symbol case suffixes (`99°`, `99°-ben`, `100°C`, `100°C-ben`, `2026-ban`,
/// `15.`, `15.-ben`, `-0,99%-ben`, `5$-ban`, `C++-ben`, `%-sal`, `$-sal`, `-nak`, `bel-`) matching
/// `spaCy` `hu` tokenization rules without backtracking regexes.
fn coalesce_hungarian_tokens(line: &str, raw: Vec<ScannedToken>) -> Vec<ScannedToken> {
    let mut out: Vec<ScannedToken> = Vec::with_capacity(raw.len());
    let mut i = 0usize;

    while i < raw.len() {
        // 1. Standalone leading hyphen + word (`-nak`, `-ben`, `-lel`, `-sorozat`):
        if i + 1 < raw.len()
            && raw[i].kind == ScannedTokenKind::Punct
            && &line[raw[i].span.clone()] == "-"
            && raw[i].span.end == raw[i + 1].span.start
        {
            let next_str = &line[raw[i + 1].span.clone()];
            if raw[i + 1].kind == ScannedTokenKind::Word {
                out.push(ScannedToken {
                    span: raw[i].span.start..raw[i + 1].span.end,
                    kind: ScannedTokenKind::Word,
                });
                i += 2;
                continue;
            }
            // Signed number (`-23,12`, `-0,99%-ben`) when `-` is not attached to a preceding token.
            let prev_adj = out.last().is_some_and(|p| p.span.end == raw[i].span.start);
            if !prev_adj
                && raw[i + 1].kind == ScannedTokenKind::Numeric
                && next_str.chars().next().is_some_and(|c| c.is_ascii_digit())
            {
                let mut merged = ScannedToken {
                    span: raw[i].span.start..raw[i + 1].span.end,
                    kind: ScannedTokenKind::Numeric,
                };
                i += 2;
                let trailing = extend_hungarian_numeric_expression(line, &raw, &mut i, &mut merged);
                out.push(merged);
                if let Some(dot) = trailing {
                    out.push(dot);
                }
                continue;
            }
        }

        // 2. Leading `+` or `$` immediately before a Numeric token (`+0,99%`, `+3`, `$5`):
        if i + 1 < raw.len()
            && matches!(&line[raw[i].span.clone()], "+" | "$")
            && raw[i].span.end == raw[i + 1].span.start
            && raw[i + 1].kind == ScannedTokenKind::Numeric
            && out.last().is_none_or(|p| p.span.end != raw[i].span.start)
        {
            let mut merged = ScannedToken {
                span: raw[i].span.start..raw[i + 1].span.end,
                kind: ScannedTokenKind::Numeric,
            };
            i += 2;
            let trailing = extend_hungarian_numeric_expression(line, &raw, &mut i, &mut merged);
            out.push(merged);
            if let Some(dot) = trailing {
                out.push(dot);
            }
            continue;
        }

        // 3. Degree symbol `°` immediately before `C-<lowercase>` / `F-<lowercase>` / `K-<lowercase>`
        //    (`°C-ben`), or symbol/percent/currency/exception followed by `-<lowercase_suffix>`
        //    (`%-sal`, `$-sal`, `C++-ben`):
        if i + 1 < raw.len()
            && &line[raw[i].span.clone()] == "°"
            && raw[i + 1].kind == ScannedTokenKind::Word
            && raw[i].span.end == raw[i + 1].span.start
            && is_hu_temp_unit_or_case(&line[raw[i + 1].span.clone()])
        {
            out.push(ScannedToken {
                span: raw[i].span.start..raw[i + 1].span.end,
                kind: ScannedTokenKind::Numeric,
            });
            i += 2;
            continue;
        }
        if i + 2 < raw.len()
            && matches!(
                raw[i].kind,
                ScannedTokenKind::Symbol | ScannedTokenKind::Punct | ScannedTokenKind::Exception(_)
            )
            && matches!(
                &line[raw[i].span.clone()],
                "%" | "$" | "€" | "£" | "C++" | "°C" | "°F" | "°K" | "°c" | "°f" | "°k"
            )
            && raw[i + 1].kind == ScannedTokenKind::Punct
            && &line[raw[i + 1].span.clone()] == "-"
            && raw[i + 2].kind == ScannedTokenKind::Word
            && raw[i].span.end == raw[i + 1].span.start
            && raw[i + 1].span.end == raw[i + 2].span.start
            && line[raw[i + 2].span.clone()]
                .chars()
                .all(|c| c.is_alphabetic() && c.is_lowercase())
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

        if cur.kind == ScannedTokenKind::Numeric || is_hu_roman(&line[cur.span.clone()]) {
            cur.kind = ScannedTokenKind::Numeric;
            let trailing = extend_hungarian_numeric_expression(line, &raw, &mut i, &mut cur);
            out.push(cur);
            if let Some(dot) = trailing {
                out.push(dot);
            }
            continue;
        }

        // Trailing dotted acronym or internal-dot word (`S.M.A.R.T.`, `egy.ketto` in spaCy `hu`):
        let cur_is_single_initial_exc = matches!(cur.kind, ScannedTokenKind::Exception(_))
            && is_hu_single_letter_dot(&line[cur.span.clone()]);
        if cur.kind == ScannedTokenKind::Word || cur_is_single_initial_exc {
            let mut all_single_char = if cur_is_single_initial_exc {
                true
            } else {
                line[cur.span.clone()].chars().count() == 1
            };
            let mut ended_with_dot = cur_is_single_initial_exc;
            let mut dotted_segments = 1usize;

            loop {
                if !ended_with_dot {
                    if i + 1 < raw.len()
                        && raw[i].kind == ScannedTokenKind::Punct
                        && &line[raw[i].span.clone()] == "."
                        && cur.span.end == raw[i].span.start
                        && raw[i].span.end == raw[i + 1].span.start
                    {
                        if raw[i + 1].kind == ScannedTokenKind::Word {
                            if line[raw[i + 1].span.clone()].chars().count() != 1 {
                                all_single_char = false;
                            }
                            cur.span.end = raw[i + 1].span.end;
                            cur.kind = ScannedTokenKind::Word;
                            dotted_segments += 1;
                            ended_with_dot = false;
                            i += 2;
                            continue;
                        } else if matches!(raw[i + 1].kind, ScannedTokenKind::Exception(_))
                            && is_hu_single_letter_dot(&line[raw[i + 1].span.clone()])
                        {
                            cur.span.end = raw[i + 1].span.end;
                            cur.kind = ScannedTokenKind::Word;
                            dotted_segments += 1;
                            ended_with_dot = true;
                            i += 2;
                            continue;
                        }
                    }
                } else if i < raw.len() && cur.span.end == raw[i].span.start {
                    if matches!(raw[i].kind, ScannedTokenKind::Exception(_))
                        && is_hu_single_letter_dot(&line[raw[i].span.clone()])
                    {
                        cur.span.end = raw[i].span.end;
                        cur.kind = ScannedTokenKind::Word;
                        dotted_segments += 1;
                        ended_with_dot = true;
                        i += 1;
                        continue;
                    } else if raw[i].kind == ScannedTokenKind::Word
                        && line[raw[i].span.clone()].chars().count() == 1
                    {
                        cur.span.end = raw[i].span.end;
                        cur.kind = ScannedTokenKind::Word;
                        dotted_segments += 1;
                        ended_with_dot = false;
                        i += 1;
                        continue;
                    }
                }
                break;
            }

            if dotted_segments >= 2
                && all_single_char
                && !ended_with_dot
                && i < raw.len()
                && raw[i].kind == ScannedTokenKind::Punct
                && &line[raw[i].span.clone()] == "."
                && cur.span.end == raw[i].span.start
            {
                cur.span.end = raw[i].span.end;
                i += 1;
            }
        }

        // Trailing hyphen attached to word (`bel-`, `Dinnye-domb-`, `életbiztosításáról-`):
        if cur.kind == ScannedTokenKind::Word
            && i < raw.len()
            && raw[i].kind == ScannedTokenKind::Punct
            && &line[raw[i].span.clone()] == "-"
            && cur.span.end == raw[i].span.start
            && (i + 1 >= raw.len()
                || raw[i].span.end < raw[i + 1].span.start
                || raw[i + 1].kind == ScannedTokenKind::Punct)
        {
            cur.span.end = raw[i].span.end;
            i += 1;
        }

        out.push(cur);
    }

    out
}

fn is_hu_roman(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 8
        && s.chars()
            .all(|c| matches!(c, 'I' | 'V' | 'X' | 'L' | 'C' | 'D' | 'M'))
}

fn is_hu_single_letter_dot(s: &str) -> bool {
    let mut it = s.chars();
    matches!((it.next(), it.next(), it.next()), (Some(c), Some('.'), None) if c.is_alphabetic())
}

fn is_hu_temp_unit_or_case(s: &str) -> bool {
    if matches!(s, "C" | "F" | "K" | "c" | "f" | "k") {
        return true;
    }
    if let Some((unit, tail)) = s.split_once('-') {
        return matches!(unit, "C" | "F" | "K" | "c" | "f" | "k")
            && !tail.is_empty()
            && tail.chars().all(|c| c.is_alphabetic() && c.is_lowercase());
    }
    false
}

fn extend_hungarian_numeric_expression(
    line: &str,
    raw: &[ScannedToken],
    i: &mut usize,
    cur: &mut ScannedToken,
) -> Option<ScannedToken> {
    loop {
        let progressed = *i;

        // Attach adjacent `°`, `°C`/`°F`/`°K`, `%`, `§` (`99°`, `100°C`, `99§`, `+0,99%`),
        // or `$` ONLY when immediately followed by `-<suffix>` (`5$-ban`, while `5$` splits!).
        if *i < raw.len() && cur.span.end == raw[*i].span.start {
            let s = &line[raw[*i].span.clone()];
            if matches!(s, "°" | "°C" | "°F" | "°K" | "°c" | "°f" | "°k" | "%" | "§") {
                cur.span.end = raw[*i].span.end;
                *i += 1;
                if s == "°"
                    && *i < raw.len()
                    && cur.span.end == raw[*i].span.start
                    && raw[*i].kind == ScannedTokenKind::Word
                    && is_hu_temp_unit_or_case(&line[raw[*i].span.clone()])
                {
                    cur.span.end = raw[*i].span.end;
                    *i += 1;
                }
            } else if matches!(s, "°C." | "°F." | "°K." | "°c." | "°f." | "°k.") {
                let dot_start = raw[*i].span.end - 1;
                let dot_end = raw[*i].span.end;
                cur.span.end = dot_start;
                *i += 1;
                return Some(ScannedToken {
                    span: dot_start..dot_end,
                    kind: ScannedTokenKind::Punct,
                });
            } else if matches!(s, "$" | "\"")
                && *i + 2 < raw.len()
                && raw[*i + 1].kind == ScannedTokenKind::Punct
                && &line[raw[*i + 1].span.clone()] == "-"
                && raw[*i + 2].kind == ScannedTokenKind::Word
                && raw[*i].span.end == raw[*i + 1].span.start
                && raw[*i + 1].span.end == raw[*i + 2].span.start
            {
                cur.span.end = raw[*i + 2].span.end;
                *i += 3;
                break;
            }
        }

        // Ordinal dot `.` after digits/date/Roman numeral (`2003.`, `15.`, `15.-ben`, `2003.01.06.`, `IV.`):
        if *i < raw.len()
            && raw[*i].kind == ScannedTokenKind::Punct
            && &line[raw[*i].span.clone()] == "."
            && cur.span.end == raw[*i].span.start
        {
            let cur_s = &line[cur.span.clone()];
            let ends_digit_or_roman = cur_s.chars().last().is_some_and(|c| {
                c.is_ascii_digit() || matches!(c, 'I' | 'V' | 'X' | 'L' | 'C' | 'D' | 'M')
            });
            if ends_digit_or_roman {
                cur.span.end = raw[*i].span.end;
                *i += 1;
                // Continue dotted date/section (`2003.01.06.`, `1.1.2.`, `3.b`, `IV.12.`):
                if *i < raw.len()
                    && cur.span.end == raw[*i].span.start
                    && matches!(
                        raw[*i].kind,
                        ScannedTokenKind::Numeric | ScannedTokenKind::Word
                    )
                {
                    cur.span.end = raw[*i].span.end;
                    *i += 1;
                    continue;
                }
            }
        }

        // Range dashes `--` or `–` or `—` between adjacent numeric blocks (`10--12`, `10–12-ben`, `2002--2003.`):
        if *i + 1 < raw.len()
            && matches!(
                raw[*i].kind,
                ScannedTokenKind::Punct | ScannedTokenKind::Symbol
            )
            && matches!(
                &line[raw[*i].span.clone()],
                "--" | "-"
                    | "\u{2010}"
                    | "\u{2011}"
                    | "\u{2012}"
                    | "\u{2013}"
                    | "\u{2014}"
                    | "\u{2015}"
                    | "/"
            )
            && raw[*i + 1].kind == ScannedTokenKind::Numeric
            && cur.span.end == raw[*i].span.start
            && raw[*i].span.end == raw[*i + 1].span.start
        {
            cur.span.end = raw[*i + 1].span.end;
            *i += 2;
            continue;
        }

        // Hyphenated lowercase case suffix (`2026-ban`, `15-ben`, `15.-ben`, `99°-ben`, `100°C-ben`, `-0,99%-ben`):
        if *i + 1 < raw.len()
            && raw[*i].kind == ScannedTokenKind::Punct
            && &line[raw[*i].span.clone()] == "-"
            && raw[*i + 1].kind == ScannedTokenKind::Word
            && cur.span.end == raw[*i].span.start
            && raw[*i].span.end == raw[*i + 1].span.start
            && line[raw[*i + 1].span.clone()]
                .chars()
                .all(|c| c.is_alphabetic() && c.is_lowercase())
        {
            cur.span.end = raw[*i + 1].span.end;
            *i += 2;
            break;
        }

        if *i == progressed {
            break;
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Hungarian 3-Section Wiktionary Lexicon Parser & Morphophonemic Suffix Rules
// ---------------------------------------------------------------------------

#[derive(Default)]
struct RawHuLexData {
    lemmas: BTreeSet<Box<str>>,
    oblique: Vec<(Box<str>, Box<str>)>,
    forms: BTreeMap<Box<str>, Box<str>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HuLexSection {
    Lemmas,
    Oblique,
    Forms,
}

fn parse_hu_lexicon_text(
    text: &str,
    out: &mut RawHuLexData,
    limits_opt: Option<&SegmenterLimits>,
) -> Result<()> {
    let mut section = HuLexSection::Lemmas;
    let mut count = 0usize;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "#LEMMAS" => {
                section = HuLexSection::Lemmas;
                continue;
            }
            "#OBLIQUE" => {
                section = HuLexSection::Oblique;
                continue;
            }
            "#FORMS" => {
                section = HuLexSection::Forms;
                continue;
            }
            _ if trimmed.starts_with('#') => continue,
            _ => {}
        }
        count += 1;
        if let Some(lim) = limits_opt {
            lim.validate_entry_count(count)?;
        }

        match section {
            HuLexSection::Lemmas => {
                out.lemmas.insert(Box::from(trimmed.to_lowercase()));
            }
            HuLexSection::Oblique => {
                if let Some((stem, lem)) = trimmed.split_once('\t')
                    && !stem.is_empty()
                    && !lem.is_empty()
                {
                    out.oblique
                        .push((Box::from(stem.trim()), Box::from(lem.trim())));
                }
            }
            HuLexSection::Forms => {
                if let Some((inf, lem)) = trimmed.split_once('\t')
                    && !inf.is_empty()
                    && !lem.is_empty()
                {
                    out.forms
                        .entry(Box::from(inf.trim()))
                        .or_insert_with(|| Box::from(lem.trim()));
                }
            }
        }
    }
    Ok(())
}

fn compute_hu_harmony(word: &str) -> u32 {
    let mut saw_back = false;
    let mut last_front_round = None;

    for ch in word.chars() {
        if matches!(ch, 'a' | 'á' | 'o' | 'ó' | 'u' | 'ú') {
            saw_back = true;
        } else if matches!(ch, 'ö' | 'ő' | 'ü' | 'ű') {
            last_front_round = Some(true);
        } else if matches!(ch, 'e' | 'é' | 'i' | 'í') {
            last_front_round = Some(false);
        }
    }

    // In Hungarian, any back vowel (`a, á, o, ó, u, ú`) makes neutral front (`e, é, i, í`) words
    // govern back harmony (`kávéban`, `papírok`), while monosyllabic `i/í` words (`híd`, `víz`) can
    // take back or front; allow both on pure `i/í` stems!
    let only_i = !saw_back
        && word
            .chars()
            .filter(|c| is_hu_vowel(*c))
            .all(|c| matches!(c, 'i' | 'í'));
    if only_i {
        return PHON_BACK | PHON_FRONT;
    }
    if saw_back {
        return PHON_BACK;
    }
    match last_front_round {
        Some(true) => PHON_FRONT | PHON_FRONT_ROUND,
        _ => PHON_FRONT,
    }
}

fn is_hu_vowel(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'á' | 'e' | 'é' | 'i' | 'í' | 'o' | 'ó' | 'ö' | 'ő' | 'u' | 'ú' | 'ü' | 'ű'
    )
}

fn compile_hungarian_core(
    data: RawHuLexData,
    external_fst: Option<(FstRuntime, FstAnalysisFormat)>,
) -> Result<HungarianCoreData> {
    let mut roots = Vec::with_capacity(data.lemmas.len() + data.oblique.len() + 4096);

    for lem in &data.lemmas {
        if lem.is_empty() {
            continue;
        }
        let harm = compute_hu_harmony(lem);
        roots.push(
            MorphotacticRootEntry::new(lem.clone(), lem.clone(), "HU_LEMMA")
                .with_category_mask(CAT_ALL)
                .with_phon_flags(harm)
                .with_base_weight(0),
        );

        // Pre-index lengthened final vowel stem (`alma -> almá`, `zene -> zené`, `iskola -> iskolá`).
        if let Some(head) = lem.strip_suffix('a') {
            let lengthened = format!("{head}á");
            roots.push(
                MorphotacticRootEntry::new(lengthened, lem.clone(), "HU_LEMMA_LEN_A")
                    .with_category_mask(CAT_ALL)
                    .with_phon_flags(harm | PHON_BOUND_OBLIQUE)
                    .with_base_weight(0)
                    .with_bound(true),
            );
        } else if let Some(head) = lem.strip_suffix('e') {
            let lengthened = format!("{head}é");
            roots.push(
                MorphotacticRootEntry::new(lengthened, lem.clone(), "HU_LEMMA_LEN_E")
                    .with_category_mask(CAT_ALL)
                    .with_phon_flags(harm | PHON_BOUND_OBLIQUE)
                    .with_base_weight(0)
                    .with_bound(true),
            );
        } else if let Some(head) = lem.strip_suffix("ik")
            && head.chars().count() >= 2
        {
            // Hungarian `-ik` verbs (`lakik -> lak-`, `dolgozik -> dolgoz-`, `utazik -> utaz-`).
            roots.push(
                MorphotacticRootEntry::new(head, lem.clone(), "HU_IK_VERB_STEM")
                    .with_upos(Pos::Verb)
                    .with_category_mask(CAT_ALL)
                    .with_phon_flags(harm | PHON_BOUND_OBLIQUE)
                    .with_base_weight(40)
                    .with_bound(true),
            );
        }
    }

    for (obl_stem, lem) in data.oblique {
        let harm = compute_hu_harmony(&lem);
        roots.push(
            MorphotacticRootEntry::new(obl_stem, lem, "HU_OBLIQUE_STEM")
                .with_category_mask(CAT_ALL)
                .with_phon_flags(harm | PHON_BOUND_OBLIQUE)
                .with_base_weight(10)
                .with_bound(true),
        );
    }

    let rules = build_hungarian_suffix_rules();
    let mut engine = MorphotacticFstEngine::new("hu", roots, rules)?.with_max_strip_depth(5);
    if let Some((fst, fmt)) = external_fst {
        engine = engine.with_external_fst(fst, fmt);
    }

    Ok(HungarianCoreData {
        engine,
        direct_forms: data.forms,
    })
}

#[allow(clippy::too_many_lines)]
fn build_hungarian_suffix_rules() -> Vec<MorphotacticSuffixRule> {
    let mut rules = Vec::new();

    // Slot 40: Hungarian 18 Nominal Cases
    let case_pairs: &[(&str, u32, &str)] = &[
        ("ban", PHON_BACK, "Ine"),
        ("ben", PHON_FRONT, "Ine"),
        ("ba", PHON_BACK, "Ill"),
        ("be", PHON_FRONT, "Ill"),
        ("ból", PHON_BACK, "Ela"),
        ("ből", PHON_FRONT, "Ela"),
        ("on", PHON_BACK, "Sup"),
        ("en", PHON_FRONT, "Sup"),
        ("ön", PHON_FRONT_ROUND, "Sup"),
        ("n", 0, "Sup"),
        ("ra", PHON_BACK, "Sub"),
        ("re", PHON_FRONT, "Sub"),
        ("ról", PHON_BACK, "Del"),
        ("ről", PHON_FRONT, "Del"),
        ("nál", PHON_BACK, "Ade"),
        ("nél", PHON_FRONT, "Ade"),
        ("hoz", PHON_BACK, "All"),
        ("hez", PHON_FRONT, "All"),
        ("höz", PHON_FRONT_ROUND, "All"),
        ("tól", PHON_BACK, "Abl"),
        ("től", PHON_FRONT, "Abl"),
        ("nak", PHON_BACK, "Dat"),
        ("nek", PHON_FRONT, "Dat"),
        ("val", PHON_BACK, "Ins"),
        ("vel", PHON_FRONT, "Ins"),
        ("vá", PHON_BACK, "Tra"),
        ("vé", PHON_FRONT, "Tra"),
        ("ig", 0, "Ter"),
        ("ként", 0, "Ess"),
        ("ért", 0, "Cau"),
        ("ul", PHON_BACK, "Ess"),
        ("ül", PHON_FRONT, "Ess"),
        ("kor", 0, "Tem"),
        ("stul", PHON_BACK, "Com"),
        ("stül", PHON_FRONT, "Com"),
        ("ot", PHON_BACK, "Acc"),
        ("et", PHON_FRONT, "Acc"),
        ("öt", PHON_FRONT_ROUND, "Acc"),
        ("at", PHON_BACK, "Acc"),
        ("t", 0, "Acc"),
    ];
    for &(suf, req, case_name) in case_pairs {
        rules.push(
            MorphotacticSuffixRule::new(40, suf, MorphemeRole::Suffix, CAT_ALL, "HU_CASE")
                .with_min_stem_chars(2)
                .with_phon_constraints(req, 0)
                .with_feat("Case", case_name),
        );
    }

    // Digraph-aware `-val/-vel` (Ins) and `-vá/-vé` (Tra) total consonant assimilation rules:
    // 1) Doubled digraphs (`sz -> ssz`, `zs -> zzs`, `cs -> ccs`, `gy -> ggy`, `ly -> lly`,
    //    `ny -> nny`, `ty -> tty`, `dz -> ddz`): stripping `"szal"` from `"busszal"` leaves `"bus"`
    //    and restores `"z"` -> `"busz"`, while stripping `"lyal"` from `"királlyal"` leaves
    //    `"királ"` and restores `"y"` -> `"király"`!
    for (digraph_suf_head, restore_tail) in [
        ("sz", "z"),
        ("zs", "s"),
        ("cs", "s"),
        ("gy", "y"),
        ("ly", "y"),
        ("ny", "y"),
        ("ty", "y"),
        ("dz", "z"),
    ] {
        for (end_v, req, case_name) in [
            ("al", PHON_BACK, "Ins"),
            ("el", PHON_FRONT, "Ins"),
            ("á", PHON_BACK, "Tra"),
            ("é", PHON_FRONT, "Tra"),
        ] {
            let full_suf = format!("{digraph_suf_head}{end_v}");
            rules.push(
                MorphotacticSuffixRule::new(
                    40,
                    full_suf,
                    MorphemeRole::Suffix,
                    CAT_ALL,
                    "HU_CASE_ASSIM_DIGRAPH",
                )
                .with_allomorph(0, restore_tail)
                .with_min_stem_chars(2)
                .with_phon_constraints(req, 0)
                .with_feat("Case", case_name),
            );
        }
    }

    // 2) Single-consonant gemination (`kéz + vel -> kézzel`, `ház + val -> házzal`, `nap + val -> nappal`):
    //    and already-long stem consonant (`hossz + val -> hosszal` -> strip `al`/`el`!).
    for cons in [
        "b", "c", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z",
    ] {
        for (end_v, req, case_name) in [
            ("al", PHON_BACK, "Ins"),
            ("el", PHON_FRONT, "Ins"),
            ("á", PHON_BACK, "Tra"),
            ("é", PHON_FRONT, "Tra"),
        ] {
            let full_suf = format!("{cons}{end_v}");
            rules.push(
                MorphotacticSuffixRule::new(
                    40,
                    full_suf,
                    MorphemeRole::Suffix,
                    CAT_ALL,
                    "HU_CASE_ASSIM_CONS",
                )
                .with_min_stem_chars(2)
                .with_phon_constraints(req, 0)
                .with_feat("Case", case_name)
                .with_penalty_weight(1_050),
            );
        }
    }
    rules.push(
        MorphotacticSuffixRule::new(
            40,
            "al",
            MorphemeRole::Suffix,
            CAT_ALL,
            "HU_CASE_ASSIM_LONG",
        )
        .with_min_stem_chars(3)
        .with_phon_constraints(PHON_BACK, 0)
        .with_feat("Case", "Ins")
        .with_penalty_weight(1_150),
    );
    rules.push(
        MorphotacticSuffixRule::new(
            40,
            "el",
            MorphemeRole::Suffix,
            CAT_ALL,
            "HU_CASE_ASSIM_LONG",
        )
        .with_min_stem_chars(3)
        .with_phon_constraints(PHON_FRONT, 0)
        .with_feat("Case", "Ins")
        .with_penalty_weight(1_150),
    );

    // Slot 30: Nominal Plural (`-k`, `-ok`, `-ek`, `-ök`, `-ak`) & Possessive Suffixes
    for (suf, req) in [
        ("ok", PHON_BACK),
        ("ek", PHON_FRONT),
        ("ök", PHON_FRONT_ROUND),
        ("ak", PHON_BACK),
        ("k", 0),
    ] {
        rules.push(
            MorphotacticSuffixRule::new(30, suf, MorphemeRole::Suffix, CAT_ALL, "HU_PL")
                .with_min_stem_chars(2)
                .with_phon_constraints(req, 0)
                .with_feat("Number", "Plur"),
        );
    }

    for (suf, req) in [
        ("om", PHON_BACK),
        ("em", PHON_FRONT),
        ("öm", PHON_FRONT_ROUND),
        ("am", PHON_BACK),
        ("m", 0),
        ("od", PHON_BACK),
        ("ed", PHON_FRONT),
        ("öd", PHON_FRONT_ROUND),
        ("ad", PHON_BACK),
        ("d", 0),
        ("ja", PHON_BACK),
        ("je", PHON_FRONT),
        ("a", PHON_BACK),
        ("e", PHON_FRONT),
        ("unk", PHON_BACK),
        ("ünk", PHON_FRONT),
        ("nk", 0),
        ("otok", PHON_BACK),
        ("etek", PHON_FRONT),
        ("ötök", PHON_FRONT_ROUND),
        ("tok", PHON_BACK),
        ("tek", PHON_FRONT),
        ("tök", PHON_FRONT_ROUND),
        ("juk", PHON_BACK),
        ("jük", PHON_FRONT),
        ("uk", PHON_BACK),
        ("ük", PHON_FRONT),
        ("aim", PHON_BACK),
        ("eim", PHON_FRONT),
        ("jaim", PHON_BACK),
        ("jeim", PHON_FRONT),
        ("jai", PHON_BACK),
        ("jei", PHON_FRONT),
        ("aink", PHON_BACK),
        ("eink", PHON_FRONT),
        ("jaik", PHON_BACK),
        ("jeik", PHON_FRONT),
    ] {
        rules.push(
            MorphotacticSuffixRule::new(25, suf, MorphemeRole::Suffix, CAT_ALL, "HU_POSS")
                .with_min_stem_chars(2)
                .with_phon_constraints(req, 0)
                .with_feat("Poss", "Yes")
                .with_penalty_weight(1_100),
        );
    }

    // Slot 35: Verbal Finite (Definite & Indefinite) and Non-Finite Inflections
    for (suf, req) in [
        ("ni", 0),
        ("ok", PHON_BACK),
        ("ek", PHON_FRONT),
        ("ök", PHON_FRONT_ROUND),
        ("sz", 0),
        ("ol", PHON_BACK),
        ("el", PHON_FRONT),
        ("öl", PHON_FRONT_ROUND),
        ("om", PHON_BACK),
        ("em", PHON_FRONT),
        ("öm", PHON_FRONT_ROUND),
        ("od", PHON_BACK),
        ("ed", PHON_FRONT),
        ("öd", PHON_FRONT_ROUND),
        ("ja", PHON_BACK),
        ("i", PHON_FRONT),
        ("unk", PHON_BACK),
        ("ünk", PHON_FRONT),
        ("juk", PHON_BACK),
        ("jük", PHON_FRONT),
        ("nak", PHON_BACK),
        ("nek", PHON_FRONT),
        ("ják", PHON_BACK),
        ("ik", PHON_FRONT),
        ("ott", PHON_BACK),
        ("ett", PHON_FRONT),
        ("ött", PHON_FRONT_ROUND),
        ("ottam", PHON_BACK),
        ("ettem", PHON_FRONT),
        ("öttem", PHON_FRONT_ROUND),
        ("ottad", PHON_BACK),
        ("etted", PHON_FRONT),
        ("ötted", PHON_FRONT_ROUND),
        ("otta", PHON_BACK),
        ("ette", PHON_FRONT),
        ("ötte", PHON_FRONT_ROUND),
        ("ottuk", PHON_BACK),
        ("ettük", PHON_FRONT),
        ("öttük", PHON_FRONT_ROUND),
        ("ottunk", PHON_BACK),
        ("ettünk", PHON_FRONT),
        ("öttünk", PHON_FRONT_ROUND),
        ("ottak", PHON_BACK),
        ("ettek", PHON_FRONT),
        ("öttek", PHON_FRONT_ROUND),
        ("ották", PHON_BACK),
        ("ették", PHON_FRONT),
        ("ötték", PHON_FRONT_ROUND),
        ("tam", PHON_BACK),
        ("tem", PHON_FRONT),
        ("tad", PHON_BACK),
        ("ted", PHON_FRONT),
        ("ta", PHON_BACK),
        ("te", PHON_FRONT),
        ("tuk", PHON_BACK),
        ("tük", PHON_FRONT),
        ("tunk", PHON_BACK),
        ("tünk", PHON_FRONT),
        ("tak", PHON_BACK),
        ("tek", PHON_FRONT),
        ("ták", PHON_BACK),
        ("ték", PHON_FRONT),
        ("na", PHON_BACK),
        ("ne", PHON_FRONT),
        ("ná", PHON_BACK),
        ("né", PHON_FRONT),
    ] {
        rules.push(
            MorphotacticSuffixRule::new(35, suf, MorphemeRole::Suffix, CAT_ALL, "HU_VERB_INFL")
                .with_min_stem_chars(2)
                .with_phon_constraints(req, 0)
                .with_penalty_weight(990),
        );
    }

    rules
}

#[cfg(all(test, feature = "bundled-dicts"))]
mod tests {
    use super::*;
    use crate::engines::run_segmentation_pipeline;

    #[test]
    fn hungarian_segmenter_handles_lengthening_digraph_assimilation_oblique_e_clitic_and_degrees() {
        let seg = HungarianSegmenter::new().unwrap();
        let lim = SegmenterLimits::default();

        // 1. Lengthening (`almával -> alma`, `zenében -> zene`), digraph assimilation
        //    (`kézzel -> kéz`, `busszal -> busz`, `királlyal -> király`), oblique (`bokrok -> bokor`, `lovak -> ló`),
        //    and `-e` interrogative clitic (`tudod-e -> tudod + -e`).
        let s1 =
            "Tudod-e, hogy almával, kézzel, busszal és királlyal jöttek a lovak a bokrok mögül?";
        let cs = run_segmentation_pipeline(&seg, s1, SegmentationGranularity::CliticSplit, &lim)
            .unwrap();
        let toks: Vec<&str> = cs.iter().map(|t| &s1[t.orig_span.clone()]).collect();
        assert_eq!(
            toks,
            vec![
                "Tudod",
                "-e",
                ",",
                "hogy",
                "almával",
                ",",
                "kézzel",
                ",",
                "busszal",
                "és",
                "királlyal",
                "jöttek",
                "a",
                "lovak",
                "a",
                "bokrok",
                "mögül",
                "?"
            ]
        );
        assert_eq!(cs[0].lemma.as_deref(), Some("tud"));
        assert_eq!(cs[1].lemma.as_deref(), Some("-e"));
        assert_eq!(cs[4].lemma.as_deref(), Some("alma"));
        assert_eq!(cs[6].lemma.as_deref(), Some("kéz"));
        assert_eq!(cs[8].lemma.as_deref(), Some("busz"));
        assert_eq!(cs[10].lemma.as_deref(), Some("király"));
        assert_eq!(cs[13].lemma.as_deref(), Some("ló"));
        assert_eq!(cs[15].lemma.as_deref(), Some("bokor"));

        // 2. Degrees, temperatures, dates, and hyphenated numeric/symbol cases vs `-e`:
        let s2 = "2026-ban a 99°-ben és 100°C-ben Lakik-elem van, (lakik)-e 20 °C.";
        let cs2 = run_segmentation_pipeline(&seg, s2, SegmentationGranularity::CliticSplit, &lim)
            .unwrap();
        let toks2: Vec<&str> = cs2.iter().map(|t| &s2[t.orig_span.clone()]).collect();
        assert_eq!(
            toks2,
            vec![
                "2026-ban",
                "a",
                "99°-ben",
                "és",
                "100°C-ben",
                "Lakik-elem",
                "van",
                ",",
                "(",
                "lakik",
                ")",
                "-e",
                "20",
                "°C",
                "."
            ]
        );

        // 3. Clean-room `hu_like_num`
        assert!(hu_like_num("harmincöt"));
        assert!(hu_like_num("második"));
        assert!(hu_like_num("15."));
        assert!(hu_like_num("5-dik"));
        assert!(!hu_like_num("alma"));
    }
}
