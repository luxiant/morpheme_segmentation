//! Finnish (`fi`) clean-room Kotus 2024 (`CC BY 4.0`) consonant-gradation, 15-case, compound,
//! and enclitic-particle segmenter with optional external `.hfstol` transducer loading.
//!
//! Isolates Finnish morphological analysis completely from `Omorfi` (`GPL-3.0`) by pairing the
//! official Institute for the Languages of Finland (`Kotus`) *Nykysuomen sanalista 2024*
//! (`CC BY 4.0`) headword and inflection-class lexicon (`104,263` headwords across classes
//! `1`..`78`/`99` and gradation codes `*`, `*A`..`*M`) with clean-room vowel harmony, quantitative
//! and qualitative consonant gradation, 15 nominal cases, possessive suffixes, verbal inflections,
//! bounded two-part compound decomposition, `spaCy` v3.8.21 (`MIT`) conjunction-negation
//! contractions (`ettei` -> `ett` with `NORM="että"` + `ei`), and stem-verified enclitic particle
//! splitting (`-kin`, `-kaan/-kään`, `-ko/-kö`, `-han/-hän`, `-pa/-pä`, `-s`).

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
use crate::langs::b::fi_lex;
use crate::lexicon::{BoundedResourceLoader, FstRuntime, SafeDoubleArrayTrie};
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-1 — Isolate Finnish segmentation completely from GPL-3.0 Omorfi code and lexicons.
// DD:F-2 — Execute deterministic Kotus gradation, suffix-slot, and compound lookups with i64 weights.
// DD:F-3 — Preserve exact contiguous UTF-8 byte spans across enclitic splits and contraction projections.
// DD:F-4 — Share immutable Kotus tries and MorphotacticFstEngine via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Validate that bundled Kotus 2024 Finnish lexicon stays under the 2 MiB uncompressed ceiling.
// DD:DQ-11 — Enforce SegmenterLimits byte, entry, and visit caps on external dictionaries and .hfstol files.
// DD:DQ-37 — Attribute CC BY 4.0 Kotus Nykysuomen sanalista 2024 separately in NOTICE and README.md.
// DD:DQ-47 — Scan newline chunks with WordPunctScanner and project AnalyzedWord across 3 granularities.
// DD:DQ-48 — Replace GPL Omorfi lexicons with CC BY 4.0 Kotus 2024 data and runtime .hfstol support.
// DD:DQ-61 — Activate Finnish ("fi") in Archetype B and eliminate O-3 unimplemented branches.
// DD:DQ-62 — Integrate external .hfstol FstRuntime (OmorfiBracketed / PlusSeparated) via MorphotacticFstEngine.
// DD:DQ-64 — Implement Kotus consonant gradation, 15 cases, 2-part compounds, contractions, and enclitic splitting.
// DD:DQ-66 — Reject dictionary-less initialization without bundled-dicts via SpacyError::Config and track serializability.

pub use fi_lex::{FI_STOP_WORDS, fi_like_num};

#[cfg(feature = "bundled-dicts")]
static BUNDLED_FI_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/fi_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_FI_CORE: OnceLock<Arc<FinnishCoreData>> = OnceLock::new();

static FI_SCANNER: OnceLock<WordPunctScanner> = OnceLock::new();

const CAT_NOMINAL: u32 = 1 << 0;
const CAT_VERBAL: u32 = 1 << 1;
const CAT_PARTICLE: u32 = 1 << 2;

const PHON_BACK: u32 = 1 << 0;
const PHON_FRONT: u32 = 1 << 1;
const PHON_BOUND_STEM: u32 = 1 << 2;
const PHON_NOM_ONLY_HEAD: u32 = 1 << 3;

#[derive(Debug, Clone)]
struct FinnishCoreData {
    engine: MorphotacticFstEngine,
    exact_headwords: SafeDoubleArrayTrie,
    nominal_compound_prefixes: SafeDoubleArrayTrie,
    suppletive_forms: BTreeMap<Box<str>, (Box<str>, Pos)>,
}

fn cached_fi_scanner() -> Result<WordPunctScanner> {
    if let Some(existing) = FI_SCANNER.get() {
        return Ok(existing.clone());
    }
    let config = WordPunctScannerConfig::new()
        .with_preserve_internal_hyphen(true)
        .with_preserve_internal_apostrophe(true)
        .with_split_digit_letter_transitions(false)
        .with_group_repeated_end_punct(false);
    let mut exceptions = fi_lex::build_fi_exceptions();
    for exc in &mut exceptions {
        if (exc.surface.ends_with('.') || exc.surface.contains(':'))
            && exc
                .surface
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_lowercase())
        {
            exc.case_insensitive_ascii = true;
        }
    }
    let built = WordPunctScanner::with_exceptions(config, exceptions)?;
    if FI_SCANNER.set(built.clone()).is_err()
        && let Some(raced) = FI_SCANNER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_fi_core() -> Result<Arc<FinnishCoreData>> {
    if let Some(existing) = BUNDLED_FI_CORE.get() {
        return Ok(Arc::clone(existing));
    }
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_FI_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Finnish dictionary is not valid UTF-8: {e}"),
    })?;
    let mut items = Vec::new();
    parse_kotus_lexicon_text(text, &mut items, None)?;
    let built = Arc::new(compile_finnish_core(items, true, None)?);
    if BUNDLED_FI_CORE.set(Arc::clone(&built)).is_err()
        && let Some(raced) = BUNDLED_FI_CORE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(built)
}

/// Configuration options for [`FinnishSegmenter`].
#[derive(Debug, Clone)]
pub struct FinnishOptions {
    /// Split stem-verified enclitic particles (`-kin`, `-kaan/-kään`, `-ko/-kö`, `-han/-hän`,
    /// `-pa/-pä`, `-s`) into independent tokens under `CliticSplit` (`true` by default).
    pub split_enclitic_particles: bool,
    /// When `true`, ignores the embedded Kotus 2024 dictionary and uses only caller-supplied words.
    pub replace_bundled_lexicon: bool,
    /// Additional plain Finnish headwords or `<word>\t<pos>:<kotus_class>` entries.
    pub additional_words: BTreeSet<Box<str>>,
    /// Optional path to an external Kotus TSV or plain headword file loaded via [`BoundedResourceLoader`].
    pub external_dict_path: Option<PathBuf>,
    /// Optional path to an external `.hfstol` transducer file loaded via [`FstRuntime::from_hfstol_file`].
    pub external_hfstol_path: Option<PathBuf>,
    /// Output tag format expected from [`Self::external_hfstol_path`] (`OmorfiBracketed` by default).
    pub fst_format: FstAnalysisFormat,
    /// Resource, entry, and visit limits applied when loading external files.
    pub limits: SegmenterLimits,
}

impl Default for FinnishOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl FinnishOptions {
    /// Creates default [`FinnishOptions`] (`split_enclitic_particles = true`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            split_enclitic_particles: true,
            replace_bundled_lexicon: false,
            additional_words: BTreeSet::new(),
            external_dict_path: None,
            external_hfstol_path: None,
            fst_format: FstAnalysisFormat::OmorfiBracketed,
            limits: SegmenterLimits::default(),
        }
    }

    /// Enables or disables enclitic particle splitting under `CliticSplit`.
    #[must_use]
    pub const fn with_split_enclitic_particles(mut self, split: bool) -> Self {
        self.split_enclitic_particles = split;
        self
    }

    /// Adds custom Finnish headwords (or `<word>\t<pos>:<class>` lines) to the active lexicon.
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

    /// Replaces the bundled Kotus lexicon exclusively with `words`.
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

    /// Replaces the bundled Kotus lexicon exclusively with Kotus TSV or compact C1 entry lines.
    #[must_use]
    pub fn with_replace_dict_lines<I, S>(self, lines: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.with_replace_words(lines)
    }

    /// Loads an external Kotus 4-column TSV, compact C1 TSV, or plain word list from `path`.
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

/// Pure-Rust clean-room Finnish (`fi`) morphological segmenter.
#[derive(Debug, Clone)]
pub struct FinnishSegmenter {
    core: Arc<FinnishCoreData>,
    scanner: WordPunctScanner,
    split_enclitic_particles: bool,
}

impl FinnishSegmenter {
    /// Constructs a [`FinnishSegmenter`] with default [`FinnishOptions`] and the bundled Kotus 2024 lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when compiled without `bundled-dicts`.
    pub fn new() -> Result<Self> {
        Self::with_options(FinnishOptions::new())
    }

    /// Constructs a [`FinnishSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] if no dictionary or `.hfstol` transducer is supplied when
    /// `bundled-dicts` is disabled, or propagates loader errors on malformed external files.
    pub fn with_options(options: FinnishOptions) -> Result<Self> {
        let scanner = cached_fi_scanner()?;
        let has_custom = !options.additional_words.is_empty()
            || options.external_dict_path.is_some()
            || options.external_hfstol_path.is_some();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon && !has_custom && options.split_enclitic_particles {
            let core = bundled_fi_core()?;
            return Ok(Self {
                core,
                scanner,
                split_enclitic_particles: true,
            });
        }

        let mut items: Vec<RawFiLexItem> = Vec::new();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon {
            let loader = BoundedResourceLoader::new(options.limits);
            let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_FI_WORDS_ZLIB)?;
            BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                format: "utf8",
                message: format!("bundled Finnish dictionary is not valid UTF-8: {e}"),
            })?;
            parse_kotus_lexicon_text(text, &mut items, None)?;
        }

        #[cfg(not(feature = "bundled-dicts"))]
        if !has_custom {
            return Err(SpacyError::Config(String::from(
                "FinnishSegmenter requires `bundled-dicts` or explicit words / external dictionary / `.hfstol` via FinnishOptions",
            )));
        }

        for raw in &options.additional_words {
            parse_kotus_lexicon_line(raw, &mut items);
        }
        if let Some(ref path) = options.external_dict_path {
            let loader = BoundedResourceLoader::new(options.limits);
            let lines = loader.read_lines_from_file(path)?;
            for line in lines.iter() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with("Hakusana\t") {
                    continue;
                }
                parse_kotus_lexicon_line(trimmed, &mut items);
            }
        }

        let external_fst = if let Some(ref fst_path) = options.external_hfstol_path {
            let fst = FstRuntime::from_hfstol_file(fst_path, &options.limits)?;
            Some((fst, options.fst_format))
        } else {
            None
        };

        if items.is_empty() && external_fst.is_none() {
            return Err(SpacyError::Config(String::from(
                "FinnishSegmenter initialized with an empty lexicon and no external .hfstol transducer",
            )));
        }

        let core = Arc::new(compile_finnish_core(
            items,
            options.split_enclitic_particles,
            external_fst,
        )?);
        Ok(Self {
            core,
            scanner,
            split_enclitic_particles: options.split_enclitic_particles,
        })
    }
}

impl RawSegmenter for FinnishSegmenter {
    fn lang_code(&self) -> &str {
        "fi"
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
        let tokens = coalesce_finnish_tokens(text, raw_tokens);

        let mut analyzed_words = Vec::with_capacity(tokens.len());
        for tok in tokens {
            let orig_span = view.project_to_original(tok.span.clone())?;
            let surface = &text[tok.span.clone()];
            let word = match tok.kind {
                ScannedTokenKind::Exception(exc_idx) => {
                    self.scanner.expand_exception(text, orig_span, exc_idx)?
                }
                ScannedTokenKind::Punct => AnalyzedWord::new(orig_span.clone(), "FI_PUNCT")
                    .with_lemma(surface)
                    .with_upos(Pos::Punct)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(MorphemeRole::Punct, orig_span, "FI_PUNCT")
                            .with_lemma(surface)
                            .with_upos(Pos::Punct),
                    ]),
                ScannedTokenKind::Symbol => AnalyzedWord::new(orig_span.clone(), "FI_SYM")
                    .with_lemma(surface)
                    .with_upos(Pos::Sym)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(MorphemeRole::Symbol, orig_span, "FI_SYM")
                            .with_lemma(surface)
                            .with_upos(Pos::Sym),
                    ]),
                ScannedTokenKind::UrlOrEmail => AnalyzedWord::new(orig_span.clone(), "FI_URL")
                    .with_lemma(surface)
                    .with_upos(Pos::X)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, "FI_URL")
                            .with_lemma(surface)
                            .with_upos(Pos::X),
                    ]),
                ScannedTokenKind::Numeric => AnalyzedWord::new(orig_span.clone(), "FI_NUM")
                    .with_lemma(surface)
                    .with_upos(Pos::Num)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, "FI_NUM")
                            .with_lemma(surface)
                            .with_upos(Pos::Num),
                    ]),
                ScannedTokenKind::Word => self.analyze_finnish_word(view.original(), orig_span)?,
            };
            analyzed_words.push(word);
        }

        project_analyzed_words(view.original(), &analyzed_words, granularity)
    }
}

impl FinnishSegmenter {
    fn analyze_finnish_word(
        &self,
        orig_text: &str,
        orig_span: Range<usize>,
    ) -> Result<AnalyzedWord> {
        let surface = &orig_text[orig_span.clone()];

        // 1. Colon-inflected abbreviations and numerals (`VTT:ssa`, `EU:n`, `14:s`, `v:ta`).
        if let Some(colon_rel) = surface.find(':')
            && colon_rel > 0
            && colon_rel + 1 < surface.len()
        {
            let head = &surface[..colon_rel];
            let split_at = orig_span.start + colon_rel;
            return Ok(AnalyzedWord::new(orig_span.clone(), "FI_COLON_CASE")
                .with_lemma(head)
                .with_morphemes(vec![
                    AnalyzedMorpheme::new(
                        MorphemeRole::Stem,
                        orig_span.start..split_at,
                        "FI_COLON_STEM",
                    )
                    .with_lemma(head),
                    AnalyzedMorpheme::new(
                        MorphemeRole::Suffix,
                        split_at..orig_span.end,
                        "FI_COLON_SUFFIX",
                    ),
                ]));
        }

        // 2. Hyphenated compounds (`taide-elokuva`, `1700-luvulle`, `Wikimedia-säätiön`):
        //    keep as a single token in `CliticSplit` while lemmatizing the final head constituent!
        if let Some(hyph_rel) = surface.rfind('-')
            && hyph_rel > 0
            && hyph_rel + 1 < surface.len()
        {
            let prefix_part = &surface[..=hyph_rel];
            let tail_span = (orig_span.start + hyph_rel + 1)..orig_span.end;
            let tail_surface = &orig_text[tail_span.clone()];
            let tail_low = tail_surface.to_lowercase();
            let tail_analyzed = if tail_low.chars().count() == tail_surface.chars().count() {
                self.core.engine.analyze_word_with_lookup(
                    orig_text,
                    tail_span.clone(),
                    &tail_low,
                )?
            } else {
                None
            };

            if let Some(ta) = tail_analyzed
                && let Some(ref tail_lem) = ta.lemma
            {
                let has_enclitic = ta
                    .morphemes
                    .iter()
                    .any(|m| m.role == MorphemeRole::Enclitic);
                let compound_lemma = format!("{prefix_part}{tail_lem}");
                if !has_enclitic {
                    return Ok(AnalyzedWord::new(orig_span.clone(), "FI_HYPHEN_COMPOUND")
                        .with_lemma(compound_lemma.clone())
                        .with_morphemes(vec![
                            AnalyzedMorpheme::new(
                                MorphemeRole::Stem,
                                orig_span,
                                "FI_HYPHEN_COMPOUND",
                            )
                            .with_lemma(compound_lemma),
                        ]));
                }
            }
        }

        let low = surface.to_lowercase();

        // 3. External `.hfstol` priority or suppletive irregular verb/pronoun forms (`onko`, `on`, `ovat`, `hänellä`).
        if !self.core.engine.has_external_fst() {
            if let Some((sup_lem, sup_pos)) = self.core.suppletive_forms.get(low.as_str()) {
                return Ok(AnalyzedWord::new(orig_span.clone(), "FI_SUPPLETIVE")
                    .with_lemma(sup_lem.clone())
                    .with_upos(*sup_pos)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, "FI_SUPPLETIVE")
                            .with_lemma(sup_lem.clone())
                            .with_upos(*sup_pos),
                    ]));
            }

            // Suppletive verb/pronoun + enclitic particle (`onko -> olla + ko`, `ovatko -> olla + ko`, `mitäs -> mikä + s`).
            if let Some(split_word) = self.try_suppletive_with_enclitic(orig_text, &orig_span, &low)
            {
                return Ok(split_word);
            }
        }

        // 4. Guard against mis-splitting illative `-aan/-ään` of `-ka/-kä` nouns (`jalkaan` -> `jalka`, NOT `jal` + `kaan`!).
        let is_illative_ka = (low.ends_with("kaan") || low.ends_with("kään"))
            && self.core.exact_headwords.exact_match(&low).is_none()
            && {
                let cand_ka = &low[..low.len() - 2]; // `jalkaan` -> `jalka`, `selkään` -> `selkä`
                self.core.exact_headwords.exact_match(cand_ka).is_some()
            };
        if is_illative_ka {
            let lem = &low[..low.len() - 2];
            let split_at = orig_span.end - 2;
            return Ok(AnalyzedWord::new(orig_span.clone(), "FI_ILLATIVE_VN")
                .with_lemma(lem)
                .with_upos(Pos::Noun)
                .with_feat("Case", "Ill")
                .with_morphemes(vec![
                    AnalyzedMorpheme::new(
                        MorphemeRole::Stem,
                        orig_span.start..split_at,
                        "FI_NOUN_STEM",
                    )
                    .with_lemma(lem)
                    .with_upos(Pos::Noun),
                    AnalyzedMorpheme::new(
                        MorphemeRole::Suffix,
                        split_at..orig_span.end,
                        "FI_CASE_ILL",
                    )
                    .with_feat("Case", "Ill"),
                ]));
        }

        // 4b. Vowel-doubling singular illative `-Vn` (`kouluun -> koulu`, `puistoon -> puisto`,
        //     `koulutukseen -> koulutus`) when `low` ends in `V + V + n` (`aa/ää/oo/öö/uu/yy/ee/ii`).
        if !self.core.engine.has_external_fst()
            && self.core.exact_headwords.exact_match(&low).is_none()
            && low.chars().count() == surface.chars().count()
            && let Some(ill_word) = self.try_vowel_doubling_illative(orig_text, &orig_span, &low)
        {
            return Ok(ill_word);
        }

        // 5. Primary MorphotacticFstEngine analysis (handles external `.hfstol` or Kotus stems + 15 cases + enclitics).
        if low.chars().count() == surface.chars().count()
            && let Some(analyzed) =
                self.core
                    .engine
                    .analyze_word_with_lookup(orig_text, orig_span.clone(), &low)?
        {
            return Ok(analyzed);
        }

        // 6. Bounded 2-part unhyphenated compound decomposition (`kirjakaupassa` -> `kirja` + `kauppa` = `kirjakauppa`).
        if low.chars().count() >= 6
            && low.chars().count() == surface.chars().count()
            && let Some(compound_word) =
                self.try_analyze_two_part_compound(orig_text, orig_span.clone(), &low)?
        {
            return Ok(compound_word);
        }

        let fallback = if surface.chars().next().is_some_and(char::is_uppercase) {
            String::from(surface)
        } else {
            low
        };
        Ok(AnalyzedWord::new(orig_span.clone(), "FI_OOV")
            .with_lemma(fallback.clone())
            .with_morphemes(vec![
                AnalyzedMorpheme::new(MorphemeRole::Stem, orig_span, "FI_OOV").with_lemma(fallback),
            ]))
    }

    fn try_vowel_doubling_illative(
        &self,
        orig_text: &str,
        orig_span: &Range<usize>,
        low: &str,
    ) -> Option<AnalyzedWord> {
        let low_chars: Vec<char> = low.chars().collect();
        if low_chars.len() < 4 || low_chars[low_chars.len() - 1] != 'n' {
            return None;
        }
        let v1 = low_chars[low_chars.len() - 3];
        let v2 = low_chars[low_chars.len() - 2];
        if v1 != v2 || !matches!(v1, 'a' | 'ä' | 'e' | 'i' | 'o' | 'ö' | 'u' | 'y') {
            return None;
        }
        // Strip the trailing 2 chars (`Vn`), leaving stem ending in `v1` (`koulu`, `koulutukse`).
        let stem_low: String = low_chars[..low_chars.len() - 2].iter().collect();
        // Do not hijack 3rd-infinitive verbal illative `-maan/-mään` (`katsomaan` -> `katsoa`).
        if matches!(
            low.get(low.len().saturating_sub(4)..),
            Some("maan" | "mään")
        ) && let Some(v_stem) = stem_low
            .strip_suffix("ma")
            .or_else(|| stem_low.strip_suffix("mä"))
            && self
                .core
                .engine
                .lookup_roots(v_stem)
                .iter()
                .any(|r| (r.category_mask & CAT_VERBAL) != 0)
        {
            return None;
        }
        let root = self
            .core
            .engine
            .lookup_roots(&stem_low)
            .iter()
            .find(|r| (r.category_mask & CAT_NOMINAL) != 0)?;

        let orig_surface = &orig_text[orig_span.clone()];
        let orig_chars: Vec<(usize, char)> = orig_surface.char_indices().collect();
        let split_byte = orig_span.start + orig_chars[orig_chars.len() - 2].0;
        let lem = root.lemma.clone();
        Some(
            AnalyzedWord::new(orig_span.clone(), "FI_ILLATIVE_VVN")
                .with_lemma(lem.clone())
                .with_upos(Pos::Noun)
                .with_feat("Case", "Ill")
                .with_morphemes(vec![
                    AnalyzedMorpheme::new(
                        MorphemeRole::Stem,
                        orig_span.start..split_byte,
                        root.rule_tag,
                    )
                    .with_lemma(lem)
                    .with_upos(Pos::Noun),
                    AnalyzedMorpheme::new(
                        MorphemeRole::Suffix,
                        split_byte..orig_span.end,
                        "FI_CASE_ILL",
                    )
                    .with_feat("Case", "Ill"),
                ]),
        )
    }

    fn try_suppletive_with_enclitic(
        &self,
        orig_text: &str,
        orig_span: &Range<usize>,
        low: &str,
    ) -> Option<AnalyzedWord> {
        const CLITICS: &[(&str, &str)] = &[
            ("kohan", "Kohan"),
            ("köhän", "Kohan"),
            ("kaan", "Kaan"),
            ("kään", "Kaan"),
            ("kin", "Kin"),
            ("han", "Han"),
            ("hän", "Han"),
            ("kos", "Kos"),
            ("kös", "Kos"),
            ("pas", "Pas"),
            ("päs", "Pas"),
            ("ko", "Ko"),
            ("kö", "Ko"),
            ("pa", "Pa"),
            ("pä", "Pa"),
            ("s", "S"),
        ];

        for &(clit, clit_feat) in CLITICS {
            let Some(head_low) = low.strip_suffix(clit) else {
                continue;
            };
            if clit == "s"
                && !matches!(
                    head_low,
                    "mitä" | "mikä" | "kuka" | "missä" | "mistä" | "mihin" | "minne" | "kuinka"
                )
            {
                continue;
            }
            let Some((sup_lem, sup_pos)) = self.core.suppletive_forms.get(head_low) else {
                continue;
            };

            let orig_surface = &orig_text[orig_span.clone()];
            let head_chars = head_low.chars().count();
            let orig_chars: Vec<(usize, char)> = orig_surface.char_indices().collect();
            if orig_chars.len() <= head_chars {
                continue;
            }
            let split_byte = orig_span.start + orig_chars[head_chars].0;
            let role = if self.split_enclitic_particles {
                MorphemeRole::Enclitic
            } else {
                MorphemeRole::Suffix
            };

            return Some(
                AnalyzedWord::new(orig_span.clone(), "FI_SUPPLETIVE_CLITIC")
                    .with_lemma(sup_lem.clone())
                    .with_upos(*sup_pos)
                    .with_feat("Clitic", clit_feat)
                    .with_morphemes(vec![
                        AnalyzedMorpheme::new(
                            MorphemeRole::Stem,
                            orig_span.start..split_byte,
                            "FI_SUPPLETIVE",
                        )
                        .with_lemma(sup_lem.clone())
                        .with_upos(*sup_pos),
                        AnalyzedMorpheme::new(role, split_byte..orig_span.end, "FI_CLITIC")
                            .with_lemma(clit)
                            .with_feat("Clitic", clit_feat),
                    ]),
            );
        }
        None
    }

    fn try_analyze_two_part_compound(
        &self,
        orig_text: &str,
        orig_span: Range<usize>,
        low: &str,
    ) -> Result<Option<AnalyzedWord>> {
        let orig_surface = &orig_text[orig_span.clone()];
        let orig_char_offsets: Vec<usize> = orig_surface
            .char_indices()
            .map(|(i, _)| orig_span.start + i)
            .collect();

        // Find verified Kotus nominal prefixes (`>= 3` chars) in `O(L)` via `PrefixMatchIter`,
        // testing longest left constituents first so `tietokone` beats `tie`.
        let mut prefix_hits: Vec<usize> = self
            .core
            .nominal_compound_prefixes
            .prefix_matches(low)
            .map(|m| m.end_byte)
            .filter(|&end_b| {
                let left = &low[..end_b];
                let right = &low[end_b..];
                left.chars().count() >= 3 && right.chars().count() >= 3
            })
            .collect();
        prefix_hits.reverse();

        for end_b in prefix_hits.into_iter().take(6) {
            let left_low = &low[..end_b];
            let right_low = &low[end_b..];
            let left_char_count = left_low.chars().count();
            let Some(&right_orig_start) = orig_char_offsets.get(left_char_count) else {
                continue;
            };
            let right_orig_span = right_orig_start..orig_span.end;

            if let Some(right_analyzed) =
                self.core
                    .engine
                    .analyze_word_with_lookup(orig_text, right_orig_span, right_low)?
                && let Some(ref right_lem) = right_analyzed.lemma
            {
                let compound_lemma = format!("{left_low}{right_lem}");
                let mut morphs = Vec::with_capacity(right_analyzed.morphemes.len());
                for (idx, mut m) in right_analyzed.morphemes.into_iter().enumerate() {
                    if idx == 0 && m.role == MorphemeRole::Stem {
                        m.orig_span = orig_span.start..m.orig_span.end;
                        m.lemma = Some(compound_lemma.clone().into_boxed_str());
                    }
                    morphs.push(m);
                }
                let mut out =
                    AnalyzedWord::new(orig_span, "FI_COMPOUND_2PART").with_lemma(compound_lemma);
                if let Some(pos) = right_analyzed.upos {
                    out = out.with_upos(pos);
                }
                out.feats = right_analyzed.feats;
                out = out.with_morphemes(morphs);
                return Ok(Some(out));
            }
        }
        Ok(None)
    }
}

/// Coalesces Finnish hyphenated numerals (`1700-luvulle`) and colon-inflected abbreviations or
/// ordinals (`VTT:ssa`, `EU:n`, `14:s`, `v:ta`, `ALV:n`) into contiguous tokens matching `spaCy` `fi`.
fn coalesce_finnish_tokens(line: &str, raw: Vec<ScannedToken>) -> Vec<ScannedToken> {
    let mut out: Vec<ScannedToken> = Vec::with_capacity(raw.len());
    let mut i = 0usize;

    while i < raw.len() {
        // 1. `<Numeric>` + `"-"` + `<Word>` (`1700-luvulle`, `3D-tulostin`).
        if i + 2 < raw.len()
            && raw[i].kind == ScannedTokenKind::Numeric
            && raw[i + 1].kind == ScannedTokenKind::Punct
            && &line[raw[i + 1].span.clone()] == "-"
            && raw[i + 2].kind == ScannedTokenKind::Word
            && raw[i].span.end == raw[i + 1].span.start
            && raw[i + 1].span.end == raw[i + 2].span.start
        {
            out.push(ScannedToken {
                span: raw[i].span.start..raw[i + 2].span.end,
                kind: ScannedTokenKind::Word,
            });
            i += 3;
            continue;
        }

        // 2. `<Word | Numeric | Exception(without trailing dot)>` + `":"` + `<lowercase Finnish case suffix>`
        //    (`VTT:ssa`, `EU:n`, `ALV:n`, `14:s`, `14:s.`, `v:ta`).
        if i + 2 < raw.len()
            && matches!(
                raw[i].kind,
                ScannedTokenKind::Word | ScannedTokenKind::Numeric | ScannedTokenKind::Exception(_)
            )
            && raw[i + 1].kind == ScannedTokenKind::Punct
            && &line[raw[i + 1].span.clone()] == ":"
            && raw[i].span.end == raw[i + 1].span.start
            && raw[i + 1].span.end == raw[i + 2].span.start
            && !line[raw[i].span.clone()].ends_with('.')
        {
            let tail_s = &line[raw[i + 2].span.clone()];
            if raw[i + 2].kind == ScannedTokenKind::Word
                && tail_s
                    .chars()
                    .all(|c| c.is_alphabetic() && c.is_lowercase())
            {
                out.push(ScannedToken {
                    span: raw[i].span.start..raw[i + 2].span.end,
                    kind: ScannedTokenKind::Word,
                });
                i += 3;
                continue;
            }
            if matches!(raw[i + 2].kind, ScannedTokenKind::Exception(_))
                && let Some(no_dot) = tail_s.strip_suffix('.')
                && !no_dot.is_empty()
                && no_dot
                    .chars()
                    .all(|c| c.is_alphabetic() && c.is_lowercase())
            {
                let dot_pos = raw[i + 2].span.end - 1;
                out.push(ScannedToken {
                    span: raw[i].span.start..dot_pos,
                    kind: ScannedTokenKind::Word,
                });
                out.push(ScannedToken {
                    span: dot_pos..raw[i + 2].span.end,
                    kind: ScannedTokenKind::Punct,
                });
                i += 3;
                continue;
            }
        }

        out.push(raw[i].clone());
        i += 1;
    }

    out
}

// ---------------------------------------------------------------------------
// Kotus 2024 Compact TSV Parser & Consonant-Gradation Stem Expansion
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RawFiLexItem {
    headword: Box<str>,
    upos: Pos,
    cat_mask: u32,
    kotus_class: u16,
    grad_code: Option<char>, // `'*'` for unmarked `*`, or `'A'..='M'`
}

#[cfg(feature = "bundled-dicts")]
fn parse_kotus_lexicon_text(
    text: &str,
    out: &mut Vec<RawFiLexItem>,
    limits_opt: Option<&SegmenterLimits>,
) -> Result<()> {
    for (idx, raw_line) in text.lines().enumerate() {
        let trimmed = raw_line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("Hakusana\t") {
            continue;
        }
        if let Some(lim) = limits_opt {
            lim.validate_entry_count(idx + 1)?;
        }
        parse_kotus_lexicon_line(trimmed, out);
    }
    Ok(())
}

fn parse_kotus_lexicon_line(line: &str, out: &mut Vec<RawFiLexItem>) {
    let cols: Vec<&str> = line.split('\t').collect();
    if cols.is_empty() || cols[0].is_empty() {
        return;
    }
    let word = cols[0];

    if cols.len() >= 4 {
        // Raw 4-column Kotus TSV (`Hakusana \t Homonymia \t Sanaluokka \t Taivutustiedot`)
        let (upos, cat_mask) = decode_raw_kotus_pos(cols[2]);
        let (kclass, gcode) = parse_first_taiv(cols[3]);
        out.push(RawFiLexItem {
            headword: Box::from(word),
            upos,
            cat_mask,
            kotus_class: kclass,
            grad_code: gcode,
        });
        return;
    }

    if cols.len() == 2 {
        // Compact C1 format (`word \t spec1|spec2`)
        for spec in cols[1].split('|') {
            let (pos_part, taiv_part) = match spec.split_once(':') {
                Some((p, t)) => (p, t),
                None => (spec, ""),
            };
            let (upos, cat_mask) = decode_compact_fi_pos(pos_part);
            let (kclass, gcode) = parse_first_taiv(taiv_part);
            out.push(RawFiLexItem {
                headword: Box::from(word),
                upos,
                cat_mask,
                kotus_class: kclass,
                grad_code: gcode,
            });
        }
        return;
    }

    out.push(RawFiLexItem {
        headword: Box::from(word),
        upos: Pos::Noun,
        cat_mask: CAT_NOMINAL,
        kotus_class: 0,
        grad_code: None,
    });
}

fn decode_compact_fi_pos(code: &str) -> (Pos, u32) {
    let first = code.split(['/', '+']).next().unwrap_or("N");
    let mut mask = 0_u32;
    for part in code.split(['/', '+']) {
        match part {
            "N" | "A" | "M" | "Mo" | "Pr" => mask |= CAT_NOMINAL,
            "V" | "Kv" => mask |= CAT_VERBAL,
            _ => mask |= CAT_PARTICLE,
        }
    }
    if mask == 0 {
        mask = CAT_NOMINAL;
    }
    let upos = match first {
        "N" => Pos::Noun,
        "A" => Pos::Adj,
        "V" => Pos::Verb,
        "Kv" => Pos::Aux,
        "D" => Pos::Adv,
        "I" => Pos::Intj,
        "M" | "Mo" => Pos::Num,
        "Po" | "Pe" => Pos::Adp,
        "Pr" => Pos::Pron,
        "C" | "Cc" => Pos::Cconj,
        "Cs" => Pos::Sconj,
        _ => Pos::Noun,
    };
    (upos, mask)
}

fn decode_raw_kotus_pos(raw: &str) -> (Pos, u32) {
    let s = raw.trim();
    if s.starts_with("verbi") {
        (Pos::Verb, CAT_VERBAL)
    } else if s.starts_with("adjektiivi") {
        (Pos::Adj, CAT_NOMINAL)
    } else if s.starts_with("adverbi") {
        (Pos::Adv, CAT_PARTICLE)
    } else if s.starts_with("numeraali") {
        (Pos::Num, CAT_NOMINAL)
    } else if s.starts_with("pronomini") {
        (Pos::Pron, CAT_NOMINAL)
    } else if s.starts_with("postpositio") || s.starts_with("prepositio") {
        (Pos::Adp, CAT_PARTICLE)
    } else if s.contains("konjunktio") {
        (Pos::Cconj, CAT_PARTICLE)
    } else if s.starts_with("interjektio") {
        (Pos::Intj, CAT_PARTICLE)
    } else {
        (Pos::Noun, CAT_NOMINAL)
    }
}

fn parse_first_taiv(taiv: &str) -> (u16, Option<char>) {
    let cleaned = taiv.trim().trim_start_matches('(');
    let mut digits = String::new();
    let mut rest_idx = 0usize;
    for (i, ch) in cleaned.char_indices() {
        if ch.is_ascii_digit() {
            digits.push(ch);
            rest_idx = i + 1;
        } else {
            rest_idx = i;
            break;
        }
    }
    let Ok(num) = digits.parse::<u16>() else {
        return (0, None);
    };
    let after = &cleaned[rest_idx..];
    if let Some(after_star) = after.strip_prefix('*') {
        let letter = after_star
            .trim_start_matches('(')
            .chars()
            .next()
            .filter(|c| c.is_ascii_uppercase());
        (num, Some(letter.unwrap_or('*')))
    } else {
        (num, None)
    }
}

fn compute_fi_harmony(word: &str) -> u32 {
    for ch in word.chars().rev() {
        if matches!(ch, 'a' | 'o' | 'u') {
            return PHON_BACK;
        }
        if matches!(ch, 'ä' | 'ö' | 'y') {
            return PHON_FRONT;
        }
    }
    // Neutral-vowel-only words (`e`, `i`, e.g. `tie`, `meri`, `kieli`, `käsi`) take front harmony!
    PHON_FRONT
}

/// Applies Kotus quantitative and qualitative consonant gradation (`*A`..`*M`) in the direct
/// (`strong_to_weak = true`, classes `1`..`31`, `52`..`61`) or inverse (`strong_to_weak = false`,
/// classes `32`..`49`, `66`..`75`) direction near the final syllable boundary of `stem`.
fn apply_kotus_gradation(stem: &str, code: char, strong_to_weak: bool) -> Option<String> {
    let pairs: &[(&str, &str)] = match code {
        'A' => &[("kk", "k")],
        'B' => &[("pp", "p")],
        'C' => &[("tt", "t")],
        'D' => &[("k", "")],
        'E' => &[("p", "v")],
        'F' => &[("t", "d")],
        'G' => &[("nk", "ng")],
        'H' => &[("mp", "mm")],
        'I' => &[("lt", "ll")],
        'J' => &[("nt", "nn")],
        'K' => &[("rt", "rr")],
        'L' => &[("lki", "lje"), ("rki", "rje"), ("lk", "lj"), ("rk", "rj")],
        'M' => &[("uku", "uvu"), ("yky", "yvy"), ("k", "v")],
        '*' => &[
            ("kk", "k"),
            ("pp", "p"),
            ("tt", "t"),
            ("nt", "nn"),
            ("nk", "ng"),
            ("lt", "ll"),
            ("rt", "rr"),
            ("mp", "mm"),
            ("t", "d"),
        ],
        _ => return None,
    };

    for &(strong, weak) in pairs {
        let (from, to) = if strong_to_weak {
            (strong, weak)
        } else {
            (weak, strong)
        };
        if from.is_empty() {
            continue;
        }
        if let Some(pos) = stem.rfind(from) {
            // Only gradate inside the final 5 characters of the stem (onset of last syllable).
            if stem[pos..].chars().count() <= 4 && pos > 0 {
                let mut out = String::with_capacity(stem.len() + 2);
                out.push_str(&stem[..pos]);
                out.push_str(to);
                out.push_str(&stem[pos + from.len()..]);
                return Some(out);
            }
        }
    }
    None
}

fn generate_kotus_stems(item: &RawFiLexItem, low_head: &str) -> Vec<String> {
    let mut stems = Vec::new();
    let cls = item.kotus_class;

    // Nominal classes 1..49
    if (item.cat_mask & CAT_NOMINAL) != 0 {
        match cls {
            // Class 38: `-nen` -> `-se-` / `-s-` (`suomalainen -> suomalaise-`)
            38 => {
                if let Some(base) = low_head.strip_suffix("nen") {
                    stems.push(format!("{base}se"));
                    stems.push(format!("{base}si"));
                    stems.push(format!("{base}s"));
                }
            }
            // Class 39: `-os/-ös/-us/-ys/-es` -> `-kse-` / `-ksi-` (`vastaus -> vastaukse-`)
            39 => {
                if let Some(base) = low_head.strip_suffix('s') {
                    stems.push(format!("{base}kse"));
                    stems.push(format!("{base}ksi"));
                }
            }
            // Class 40: `-uus/-yys/-aus/-eus` -> `-te-` / `-de-` / `-si-` (`oikeus -> oikeude-`)
            40 => {
                if let Some(base) = low_head.strip_suffix('s') {
                    stems.push(format!("{base}te"));
                    stems.push(format!("{base}de"));
                    stems.push(format!("{base}si"));
                }
            }
            // Class 41: `-as/-äs/-is` -> inverse gradation + doubled vowel (`rikas -> rikkaa-`, `kuningas -> kuninkaa-`)
            41 => {
                if let Some(without_s) = low_head.strip_suffix('s') {
                    let strong = item
                        .grad_code
                        .and_then(|g| apply_kotus_gradation(without_s, g, false))
                        .unwrap_or_else(|| String::from(without_s));
                    if let Some(last_v) = strong.chars().last() {
                        stems.push(format!("{strong}{last_v}"));
                        stems.push(format!("{strong}i"));
                    }
                }
            }
            42 if low_head.ends_with("mies") => {
                if let Some(pref) = low_head.strip_suffix("mies") {
                    stems.push(format!("{pref}miehe"));
                    stems.push(format!("{pref}miehi"));
                }
            }
            // Class 44: `-t` -> doubled vowel (`kevät -> kevää-`)
            44 => {
                if let Some(base) = low_head.strip_suffix('t')
                    && let Some(last_v) = base.chars().last()
                {
                    stems.push(format!("{base}{last_v}"));
                    stems.push(format!("{base}i"));
                }
            }
            // Class 48: `-e` -> inverse gradation + `-ee-` (`huone -> huonee-`, `liike -> liikkee-`, `taide -> taitee-`)
            48 => {
                let strong = item
                    .grad_code
                    .and_then(|g| apply_kotus_gradation(low_head, g, false))
                    .unwrap_or_else(|| String::from(low_head));
                if strong.ends_with('e') {
                    stems.push(format!("{strong}e"));
                    stems.push(format!("{}i", &strong[..strong.len() - 1]));
                }
            }
            // Class 18: monosyllabic long vowel / diphthong (`maa -> mai-`, `puu -> pui-`, `tie -> tei-`)
            18 => {
                let chars: Vec<char> = low_head.chars().collect();
                if chars.len() >= 2 && chars[chars.len() - 1] == chars[chars.len() - 2] {
                    let shortened: String = chars[..chars.len() - 1].iter().collect();
                    stems.push(shortened);
                }
            }
            // Class 27/28: `-si` -> `-te-` / `-de-` / `-t-` / `-s-` (`käsi -> käte-/käde-/kät-`, `vuosi -> vuot-/vuon-`)
            27 | 28 => {
                if let Some(base) = low_head.strip_suffix("si") {
                    stems.push(format!("{base}te"));
                    stems.push(format!("{base}de"));
                    stems.push(format!("{base}t"));
                    stems.push(format!("{base}n"));
                    stems.push(format!("{base}si"));
                    stems.push(format!("{base}s"));
                }
            }
            // Class 5..7, 23..26, 29..30: `-i` -> `-e-` (`ovi -> ove-`, `suuri -> suure-`, `lapsi -> lapse-`)
            5 | 7 | 23..=26 | 29 | 30 => {
                if let Some(base) = low_head.strip_suffix('i') {
                    let e_stem = format!("{base}e");
                    if let Some(g) = item.grad_code
                        && let Some(weak) = apply_kotus_gradation(&e_stem, g, true)
                    {
                        stems.push(weak);
                    }
                    stems.push(e_stem);
                    stems.push(String::from(base));
                }
            }
            // Class 32..35: `-in` -> `-ime-` (`puhelin -> puhelime-`), `-ton/-tön` -> `-ttoma-/-ttömä-`
            33 => {
                if let Some(base) = low_head.strip_suffix("in") {
                    let strong = item
                        .grad_code
                        .and_then(|g| apply_kotus_gradation(base, g, false))
                        .unwrap_or_else(|| String::from(base));
                    stems.push(format!("{strong}ime"));
                    stems.push(format!("{strong}imi"));
                }
            }
            34 => {
                for (suf, exp) in [("ton", "ttoma"), ("tön", "ttömä")] {
                    if let Some(base) = low_head.strip_suffix(suf) {
                        stems.push(format!("{base}{exp}"));
                    }
                }
            }
            _ => {}
        }

        // Direct strong-to-weak gradation for vowel-final nominals (`1`..`22`: `katu -> kadu`, `pankki -> panki`, `kauppa -> kaupa`)
        if (1..=22).contains(&cls) || cls == 0 {
            if let Some(g) = item.grad_code
                && let Some(weak) = apply_kotus_gradation(low_head, g, true)
            {
                stems.push(weak.clone());
                if let Some(no_a) = weak.strip_suffix(['a', 'ä']) {
                    stems.push(format!("{no_a}i"));
                    stems.push(format!("{no_a}o"));
                    stems.push(format!("{no_a}oi"));
                    stems.push(format!("{no_a}ö"));
                }
            }
            if let Some(no_a) = low_head.strip_suffix(['a', 'ä'])
                && no_a.chars().count() >= 2
            {
                stems.push(format!("{no_a}i"));
                stems.push(format!("{no_a}o"));
                stems.push(format!("{no_a}oi"));
                stems.push(format!("{no_a}ö"));
            }
        }
    }

    // Verbal classes 52..78 (1st infinitive `-a/-ä`, `-da/-dä`, `-la/-lä/-na/-nä/-ra/-rä`, `-ta/-tä`)
    if (item.cat_mask & CAT_VERBAL) != 0 {
        if (62..=65).contains(&cls) {
            if let Some(base) = low_head
                .strip_suffix("da")
                .or_else(|| low_head.strip_suffix("dä"))
            {
                stems.push(String::from(base));
                if let Some(vy) = base.strip_suffix('y') {
                    stems.push(format!("{vy}vi"));
                }
            }
        } else if cls == 66 || cls == 70 {
            for inf in ["sta", "stä"] {
                if let Some(base) = low_head.strip_suffix(inf) {
                    stems.push(format!("{base}se"));
                    stems.push(format!("{base}si"));
                    stems.push(format!("{base}s"));
                    stems.push(format!("{base}kse"));
                    stems.push(format!("{base}ksi"));
                }
            }
        } else if cls == 67 {
            for (inf, st, weak_c) in [
                ("lla", "le", "l"),
                ("llä", "le", "l"),
                ("nna", "ne", "n"),
                ("nnä", "ne", "n"),
                ("rra", "re", "r"),
                ("rrä", "re", "r"),
                ("sta", "se", "s"),
                ("stä", "se", "s"),
            ] {
                if let Some(base) = low_head.strip_suffix(inf) {
                    stems.push(format!("{base}{weak_c}"));
                    let full = format!("{base}{st}");
                    let strong = item
                        .grad_code
                        .and_then(|g| apply_kotus_gradation(&full, g, false))
                        .unwrap_or(full);
                    if let Some(cons_stem) = strong.strip_suffix('e') {
                        stems.push(String::from(cons_stem));
                        stems.push(format!("{cons_stem}i"));
                    }
                    stems.push(strong);
                }
            }
        } else if cls == 69 {
            if let Some(base) = low_head
                .strip_suffix("ta")
                .or_else(|| low_head.strip_suffix("tä"))
            {
                stems.push(format!("{base}se"));
                stems.push(format!("{base}si"));
            }
        } else if (72..=75).contains(&cls) {
            if let Some(base) = low_head
                .strip_suffix("ta")
                .or_else(|| low_head.strip_suffix("tä"))
            {
                let strong = item
                    .grad_code
                    .and_then(|g| apply_kotus_gradation(base, g, false))
                    .unwrap_or_else(|| String::from(base));
                let harm_v = if compute_fi_harmony(low_head) == PHON_BACK {
                    'a'
                } else {
                    'ä'
                };
                stems.push(String::from(&strong));
                stems.push(format!("{strong}{harm_v}"));
                stems.push(format!("{strong}s"));
                stems.push(format!("{strong}si"));
            }
        } else if let Some(v_stem) = low_head
            .strip_suffix('a')
            .or_else(|| low_head.strip_suffix('ä'))
            && v_stem.chars().count() >= 2
        {
            stems.push(String::from(v_stem));
            if let Some(g) = item.grad_code
                && let Some(weak) = apply_kotus_gradation(v_stem, g, true)
            {
                stems.push(weak.clone());
                if let Some(past_no_e) = weak.strip_suffix(['e', 'a', 'ä'])
                    && !past_no_e.is_empty()
                {
                    stems.push(format!("{past_no_e}i"));
                    stems.push(format!("{past_no_e}oi"));
                    stems.push(format!("{past_no_e}e"));
                }
            }
            if let Some(past_no_e) = v_stem.strip_suffix(['e', 'a', 'ä'])
                && !past_no_e.is_empty()
            {
                stems.push(format!("{past_no_e}i"));
                stems.push(format!("{past_no_e}oi"));
                stems.push(format!("{past_no_e}e"));
            }
        }
    }

    stems
}

fn compile_finnish_core(
    items: Vec<RawFiLexItem>,
    split_enclitics: bool,
    external_fst: Option<(FstRuntime, FstAnalysisFormat)>,
) -> Result<FinnishCoreData> {
    let mut roots: Vec<MorphotacticRootEntry> = Vec::with_capacity(items.len() * 2);
    let mut headword_set: BTreeSet<String> = BTreeSet::new();
    let mut nominal_prefix_set: BTreeSet<String> = BTreeSet::new();

    for item in items {
        let low = item.headword.to_lowercase();
        if low.is_empty() {
            continue;
        }
        headword_set.insert(low.clone());
        if (item.cat_mask & CAT_NOMINAL) != 0
            && !low.contains('-')
            && low.chars().count() >= 3
            && low.chars().all(char::is_alphabetic)
        {
            nominal_prefix_set.insert(low.clone());
        }

        let harm = compute_fi_harmony(&low);
        let is_nominal_only = (item.cat_mask & CAT_VERBAL) == 0;
        let head_phon = if is_nominal_only && (23..=49).contains(&item.kotus_class) {
            harm | PHON_NOM_ONLY_HEAD
        } else {
            harm
        };
        roots.push(
            MorphotacticRootEntry::new(low.clone(), item.headword.clone(), "FI_KOTUS_HEAD")
                .with_upos(item.upos)
                .with_category_mask(item.cat_mask)
                .with_phon_flags(head_phon)
                .with_base_weight(0),
        );

        let obl_weight = if is_nominal_only { 0 } else { 1_050 };
        let obl_phon = if is_nominal_only {
            harm | PHON_BOUND_STEM
        } else {
            harm
        };
        for obl in generate_kotus_stems(&item, &low) {
            if !obl.is_empty() && obl != low {
                roots.push(
                    MorphotacticRootEntry::new(obl, item.headword.clone(), "FI_KOTUS_STEM")
                        .with_upos(item.upos)
                        .with_category_mask(item.cat_mask)
                        .with_phon_flags(obl_phon)
                        .with_base_weight(obl_weight)
                        .with_bound(is_nominal_only),
                );
            }
        }
    }

    let headword_pairs: Vec<(&str, u32)> = headword_set
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), u32::try_from(i).unwrap_or(0)))
        .collect();
    let exact_headwords = if headword_pairs.is_empty() {
        SafeDoubleArrayTrie::empty()
    } else {
        SafeDoubleArrayTrie::from_sorted_entries(&headword_pairs)?
    };

    let prefix_pairs: Vec<(&str, u32)> = nominal_prefix_set
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), u32::try_from(i).unwrap_or(0)))
        .collect();
    let nominal_compound_prefixes = if prefix_pairs.is_empty() {
        SafeDoubleArrayTrie::empty()
    } else {
        SafeDoubleArrayTrie::from_sorted_entries(&prefix_pairs)?
    };

    let rules = build_finnish_suffix_rules(split_enclitics);
    let mut engine = MorphotacticFstEngine::new("fi", roots, rules)?.with_max_strip_depth(6);
    if let Some((fst, fmt)) = external_fst {
        engine = engine.with_external_fst(fst, fmt);
    }

    let mut suppletive_forms: BTreeMap<Box<str>, (Box<str>, Pos)> = BTreeMap::new();
    for (surf, lem, pos) in [
        ("olen", "olla", Pos::Aux),
        ("olet", "olla", Pos::Aux),
        ("on", "olla", Pos::Aux),
        ("olemme", "olla", Pos::Aux),
        ("olette", "olla", Pos::Aux),
        ("ovat", "olla", Pos::Aux),
        ("olin", "olla", Pos::Aux),
        ("olit", "olla", Pos::Aux),
        ("oli", "olla", Pos::Aux),
        ("olimme", "olla", Pos::Aux),
        ("olitte", "olla", Pos::Aux),
        ("olivat", "olla", Pos::Aux),
        ("olisi", "olla", Pos::Aux),
        ("ollut", "olla", Pos::Aux),
        ("olleet", "olla", Pos::Aux),
        ("en", "ei", Pos::Aux),
        ("et", "ei", Pos::Aux),
        ("ei", "ei", Pos::Aux),
        ("emme", "ei", Pos::Aux),
        ("ette", "ei", Pos::Aux),
        ("eivät", "ei", Pos::Aux),
        ("teen", "tehdä", Pos::Verb),
        ("teet", "tehdä", Pos::Verb),
        ("tekee", "tehdä", Pos::Verb),
        ("tehtiin", "tehdä", Pos::Verb),
        ("tehty", "tehdä", Pos::Verb),
        ("teki", "tehdä", Pos::Verb),
        ("näen", "nähdä", Pos::Verb),
        ("näkee", "nähdä", Pos::Verb),
        ("näki", "nähdä", Pos::Verb),
        ("nähnyt", "nähdä", Pos::Verb),
        ("nähneet", "nähdä", Pos::Verb),
        ("minun", "minä", Pos::Pron),
        ("minua", "minä", Pos::Pron),
        ("minulla", "minä", Pos::Pron),
        ("minulle", "minä", Pos::Pron),
        ("sinun", "sinä", Pos::Pron),
        ("sinua", "sinä", Pos::Pron),
        ("sinulla", "sinä", Pos::Pron),
        ("hänen", "hän", Pos::Pron),
        ("häntä", "hän", Pos::Pron),
        ("hänellä", "hän", Pos::Pron),
        ("hänelle", "hän", Pos::Pron),
        ("meidän", "me", Pos::Pron),
        ("teidän", "te", Pos::Pron),
        ("heidän", "he", Pos::Pron),
        ("heitä", "he", Pos::Pron),
        ("ketä", "kuka", Pos::Pron),
        ("ketään", "kukaan", Pos::Pron),
        ("kenen", "kuka", Pos::Pron),
        ("tätä", "tämä", Pos::Pron),
        ("tämän", "tämä", Pos::Pron),
        ("tässä", "tämä", Pos::Pron),
        ("tästä", "tämä", Pos::Pron),
        ("tähän", "tämä", Pos::Pron),
        ("vuonna", "vuosi", Pos::Noun),
    ] {
        suppletive_forms.insert(Box::from(surf), (Box::from(lem), pos));
    }

    Ok(FinnishCoreData {
        engine,
        exact_headwords,
        nominal_compound_prefixes,
        suppletive_forms,
    })
}

#[allow(clippy::too_many_lines)]
fn build_finnish_suffix_rules(split_enclitics: bool) -> Vec<MorphotacticSuffixRule> {
    let mut rules = Vec::new();
    let clit_role = if split_enclitics {
        MorphemeRole::Enclitic
    } else {
        MorphemeRole::Suffix
    };
    let all_cats = CAT_NOMINAL | CAT_VERBAL | CAT_PARTICLE;

    // Slot 50: Enclitic particles (`-kin`, `-kaan/-kään`, `-ko/-kö`, `-han/-hän`, `-pa/-pä`, `-kos/-kös`, `-pas/-päs`)
    for (suf, req, feat_val) in [
        ("kin", 0, "Kin"),
        ("kaan", PHON_BACK, "Kaan"),
        ("kään", PHON_FRONT, "Kaan"),
        ("ko", PHON_BACK, "Ko"),
        ("kö", PHON_FRONT, "Ko"),
        ("han", PHON_BACK, "Han"),
        ("hän", PHON_FRONT, "Han"),
        ("pa", PHON_BACK, "Pa"),
        ("pä", PHON_FRONT, "Pa"),
        ("kos", PHON_BACK, "Kos"),
        ("kös", PHON_FRONT, "Kos"),
        ("pas", PHON_BACK, "Pas"),
        ("päs", PHON_FRONT, "Pas"),
    ] {
        rules.push(
            MorphotacticSuffixRule::new(50, suf, clit_role, all_cats, "FI_ENCLITIC")
                .with_allow_same_slot(true)
                .with_min_stem_chars(2)
                .with_phon_constraints(req, PHON_BOUND_STEM)
                .with_feat("Clitic", feat_val)
                .with_penalty_weight(1_200),
        );
    }

    // Slot 40: Nominal Possessive Suffixes (`-ni`, `-si`, `-nsa/-nsä`, 3rd-person `-Vn`, `-mme`, `-nne`)
    for (suf, req) in [
        ("ni", 0),
        ("si", 0),
        ("mme", 0),
        ("nne", 0),
        ("nsa", PHON_BACK),
        ("nsä", PHON_FRONT),
        ("an", PHON_BACK),
        ("än", PHON_FRONT),
        ("en", 0),
        ("on", PHON_BACK),
        ("ön", PHON_FRONT),
        ("un", PHON_BACK),
        ("yn", PHON_FRONT),
    ] {
        rules.push(
            MorphotacticSuffixRule::new(40, suf, MorphemeRole::Suffix, CAT_NOMINAL, "FI_POSS")
                .with_min_stem_chars(2)
                .with_phon_constraints(req, PHON_NOM_ONLY_HEAD)
                .with_feat("Poss", "Yes"),
        );
    }

    // Slot 30: Finnish 15 Nominal Cases + Plural Nominative `-t`
    let cases: &[(&str, u32, &str)] = &[
        ("ssa", PHON_BACK, "Ine"),
        ("ssä", PHON_FRONT, "Ine"),
        ("sta", PHON_BACK, "Ela"),
        ("stä", PHON_FRONT, "Ela"),
        ("lla", PHON_BACK, "Ade"),
        ("llä", PHON_FRONT, "Ade"),
        ("lta", PHON_BACK, "Abl"),
        ("ltä", PHON_FRONT, "Abl"),
        ("lle", 0, "All"),
        ("na", PHON_BACK, "Ess"),
        ("nä", PHON_FRONT, "Ess"),
        ("ksi", 0, "Tra"),
        ("tta", PHON_BACK, "Abe"),
        ("ttä", PHON_FRONT, "Abe"),
        ("ine", 0, "Com"),
        ("ihin", 0, "Ill"),
        ("isiin", 0, "Ill"),
        ("seen", 0, "Ill"),
        ("han", PHON_BACK, "Ill"),
        ("hän", PHON_FRONT, "Ill"),
        ("hon", PHON_BACK, "Ill"),
        ("hön", PHON_FRONT, "Ill"),
        ("hun", PHON_BACK, "Ill"),
        ("hyn", PHON_FRONT, "Ill"),
        ("hen", PHON_FRONT, "Ill"),
        ("hin", 0, "Ill"),
        ("aan", PHON_BACK, "Ill"),
        ("ään", PHON_FRONT, "Ill"),
        ("oon", PHON_BACK, "Ill"),
        ("öön", PHON_FRONT, "Ill"),
        ("uun", PHON_BACK, "Ill"),
        ("yyn", PHON_FRONT, "Ill"),
        ("een", 0, "Ill"),
        ("iden", 0, "Gen"),
        ("itten", 0, "Gen"),
        ("jen", 0, "Gen"),
        ("ten", 0, "Gen"),
        ("n", 0, "Gen"),
        ("ita", PHON_BACK, "Par"),
        ("itä", PHON_FRONT, "Par"),
        ("ja", PHON_BACK, "Par"),
        ("jä", PHON_FRONT, "Par"),
        ("ta", PHON_BACK, "Par"),
        ("tä", PHON_FRONT, "Par"),
        ("a", PHON_BACK, "Par"),
        ("ä", PHON_FRONT, "Par"),
    ];
    for &(suf, req, case_name) in cases {
        let forb = if matches!(suf, "ta" | "tä") {
            0
        } else {
            PHON_NOM_ONLY_HEAD
        };
        rules.push(
            MorphotacticSuffixRule::new(30, suf, MorphemeRole::Suffix, CAT_NOMINAL, "FI_CASE")
                .with_min_stem_chars(2)
                .with_phon_constraints(req, forb)
                .with_feat("Case", case_name),
        );
    }
    rules.push(
        MorphotacticSuffixRule::new(30, "t", MorphemeRole::Suffix, CAT_NOMINAL, "FI_PL_NOM")
            .with_min_stem_chars(2)
            .with_phon_constraints(0, PHON_NOM_ONLY_HEAD)
            .with_feat("Number", "Plur")
            .with_feat("Case", "Nom"),
    );

    // Slot 20: Oblique Plural `-i-` (carries 1,100 penalty so word-final 3sg past `-i` verbs win)
    rules.push(
        MorphotacticSuffixRule::new(20, "i", MorphemeRole::Suffix, CAT_NOMINAL, "FI_PL_OBL")
            .with_min_stem_chars(2)
            .with_feat("Number", "Plur")
            .with_penalty_weight(1_100),
    );

    // Slot 35: Verbal Person, Tense, Conditional, Passive, and Participles
    for (suf, req, fk) in [
        ("n", 0, Some(("Person", "1"))),
        ("t", 0, Some(("Person", "2"))),
        ("mme", 0, Some(("Person", "1"))),
        ("tte", 0, Some(("Person", "2"))),
        ("vat", PHON_BACK, Some(("Person", "3"))),
        ("vät", PHON_FRONT, Some(("Person", "3"))),
        ("ivat", PHON_BACK, Some(("Tense", "Past"))),
        ("ivät", PHON_FRONT, Some(("Tense", "Past"))),
        ("tiin", 0, Some(("Voice", "Pass"))),
        ("ttiin", 0, Some(("Voice", "Pass"))),
        ("taan", PHON_BACK, Some(("Voice", "Pass"))),
        ("tään", PHON_FRONT, Some(("Voice", "Pass"))),
        ("daan", PHON_BACK, Some(("Voice", "Pass"))),
        ("dään", PHON_FRONT, Some(("Voice", "Pass"))),
        ("tu", PHON_BACK, Some(("Voice", "Pass"))),
        ("ty", PHON_FRONT, Some(("Voice", "Pass"))),
        ("ttu", PHON_BACK, Some(("Voice", "Pass"))),
        ("tty", PHON_FRONT, Some(("Voice", "Pass"))),
        ("tut", PHON_BACK, Some(("Voice", "Pass"))),
        ("tyt", PHON_FRONT, Some(("Voice", "Pass"))),
        ("isi", 0, Some(("Mood", "Cnd"))),
        ("nut", PHON_BACK, Some(("Tense", "Past"))),
        ("nyt", PHON_FRONT, Some(("Tense", "Past"))),
        ("sut", PHON_BACK, Some(("Tense", "Past"))),
        ("syt", PHON_FRONT, Some(("Tense", "Past"))),
        ("lut", PHON_BACK, Some(("Tense", "Past"))),
        ("lyt", PHON_FRONT, Some(("Tense", "Past"))),
        ("rut", PHON_BACK, Some(("Tense", "Past"))),
        ("ryt", PHON_FRONT, Some(("Tense", "Past"))),
        ("nnut", PHON_BACK, Some(("Tense", "Past"))),
        ("nnyt", PHON_FRONT, Some(("Tense", "Past"))),
        ("nneet", 0, Some(("Tense", "Past"))),
        ("sseet", 0, Some(("Tense", "Past"))),
        ("lleet", 0, Some(("Tense", "Past"))),
        ("rreet", 0, Some(("Tense", "Past"))),
        ("neet", 0, Some(("Tense", "Past"))),
        ("maan", PHON_BACK, Some(("Case", "Ill"))),
        ("mään", PHON_FRONT, Some(("Case", "Ill"))),
        ("massa", PHON_BACK, Some(("Case", "Ine"))),
        ("mässä", PHON_FRONT, Some(("Case", "Ine"))),
        ("masta", PHON_BACK, Some(("Case", "Ela"))),
        ("mästä", PHON_FRONT, Some(("Case", "Ela"))),
        ("va", PHON_BACK, None),
        ("vä", PHON_FRONT, None),
        ("ma", PHON_BACK, None),
        ("mä", PHON_FRONT, None),
        ("matta", PHON_BACK, Some(("Case", "Abe"))),
        ("mättä", PHON_FRONT, Some(("Case", "Abe"))),
    ] {
        let pen = if matches!(suf, "maan" | "mään" | "massa" | "mässä" | "masta" | "mästä") {
            -100
        } else {
            1_000
        };
        let mut r =
            MorphotacticSuffixRule::new(35, suf, MorphemeRole::Suffix, CAT_VERBAL, "FI_VERB_INFL")
                .with_min_stem_chars(2)
                .with_phon_constraints(req, 0)
                .with_penalty_weight(pen);
        if let Some((k, v)) = fk {
            r = r.with_feat(k, v);
        }
        rules.push(r);
    }
    // 3sg present vowel lengthening (`tulee -> tule -> tulla`, `haluaa -> halua -> haluta`, `sanoo -> sano -> sanoa`)
    for v_ch in ["a", "ä", "e", "o", "ö", "u", "y", "i"] {
        rules.push(
            MorphotacticSuffixRule::new(35, v_ch, MorphemeRole::Suffix, CAT_VERBAL, "FI_VERB_3SG")
                .with_min_stem_chars(2)
                .with_feat("Person", "3"),
        );
    }

    rules
}

#[cfg(all(test, feature = "bundled-dicts"))]
mod tests {
    use super::*;
    use crate::engines::run_segmentation_pipeline;

    #[test]
    fn finnish_segmenter_handles_gradation_cases_enclitics_contractions_colons_and_compounds() {
        let seg = FinnishSegmenter::new().unwrap();
        let lim = SegmenterLimits::default();

        // 1. Contractions (`ettemme` -> `ett`[NORM="että"] + `emme`), enclitics (`talossakin` -> `talossa` + `kin`),
        //    possessive + case (`talossani` kept intact -> lemma `talo`), gradation (`käsissä` -> `käsi`, `kadulla` -> `katu`).
        let s1 = "Päätimme ettemme tule, mutta talossakin ja talossani sekä kadulla on kirjoja.";
        let cs = run_segmentation_pipeline(&seg, s1, SegmentationGranularity::CliticSplit, &lim)
            .unwrap();
        let toks: Vec<&str> = cs.iter().map(|t| &s1[t.orig_span.clone()]).collect();
        assert_eq!(
            toks,
            vec![
                "Päätimme",
                "ett",
                "emme",
                "tule",
                ",",
                "mutta",
                "talossa",
                "kin",
                "ja",
                "talossani",
                "sekä",
                "kadulla",
                "on",
                "kirjoja",
                "."
            ]
        );
        assert_eq!(cs[1].norm_form.as_deref(), Some("että"));
        assert_eq!(cs[6].lemma.as_deref(), Some("talo"));
        assert_eq!(cs[9].lemma.as_deref(), Some("talo"));
        assert_eq!(cs[11].lemma.as_deref(), Some("katu"));
        assert_eq!(cs[12].lemma.as_deref(), Some("olla"));
        assert_eq!(cs[13].lemma.as_deref(), Some("kirja"));

        // 2. Colon abbreviations/inflections (`n:o`, `VTT:ssa`, `EU:n`, `14:s`) and hyphen compounds.
        let s2 = "VTT:ssa ja EU:n 1700-luvulle sijoittuva taide-elokuva n:o 14:s onko valmis?";
        let cs2 = run_segmentation_pipeline(&seg, s2, SegmentationGranularity::CliticSplit, &lim)
            .unwrap();
        let toks2: Vec<&str> = cs2.iter().map(|t| &s2[t.orig_span.clone()]).collect();
        assert_eq!(
            toks2,
            vec![
                "VTT:ssa",
                "ja",
                "EU:n",
                "1700-luvulle",
                "sijoittuva",
                "taide-elokuva",
                "n:o",
                "14:s",
                "on",
                "ko",
                "valmis",
                "?"
            ]
        );
        assert_eq!(cs2[8].lemma.as_deref(), Some("olla"));

        // 3. `fi_like_num`
        assert!(fi_like_num("kolmetoista"));
        assert!(fi_like_num("viisikymmentä"));
        assert!(fi_like_num("-999,0"));
        assert!(!fi_like_num("hevonen"));
    }
}
