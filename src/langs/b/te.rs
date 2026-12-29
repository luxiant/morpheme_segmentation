//! Telugu (`te`) Dravidian reverse-sandhi and postpositional agglutinative segmenter.
//!
//! Combines Wiktionary (`CC BY-SA 4.0`) non-derived Telugu stems and clean inflection mappings
//! (excluding space-contaminated `forms` rows) with supplemented irregular oblique stems
//! (`ఇల్లు -> ఇంటి-`, `కన్ను -> కంటి-`, `చేయి -> చేతి-`, `ఊరు -> ఊరి-`, `నీరు -> నీటి-`,
//! `నోరు -> నోటి-`, `పన్ను -> పంటి-`, `కాలు -> కాలి-`, `రాయి -> రాతి-`), *atva/itva/utva* vowel
//! elision, *yaḍāgama* glide insertion, *gasaḍadavādēśa / saraḷādēśa* voicing sandhi, discourse
//! clitics (`-కూడా`, `-ఏ`, `-ఆ`, `-ఓ`), plurals (`-లు`/`-ళ్ళు`), and postpositional cases.

use std::collections::BTreeSet;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::{Result, SpacyError};

use crate::chunk::line_chunk_ranges;
use crate::engines::affix_fst::{
    FstAnalysisFormat, SandhiAgglutinativeEngine, SandhiStemEntry, ScannedTokenKind,
    WordPunctScanner, WordPunctScannerConfig, project_analyzed_words,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::b::te_lex;
#[cfg(feature = "bundled-dicts")]
use crate::lexicon::BoundedResourceLoader;
use crate::limits::SegmenterLimits;
use crate::norm::{IndicNormOptions, IndicScript, NormalizedView, indic_normalize_view};
use crate::span::{RawMorphemeSpan, validate_monotonic_spans};

// DD:F-1 — Attribute CC BY-SA 4.0 Wiktionary Telugu lexicon data cleanly under Apache-2.0 Rust code.
// DD:F-2 — Execute deterministic Telugu sandhi and suffix-slot lookups with i64 integer costs.
// DD:F-3 — Preserve lossless Telugu UTF-8 byte spans across vowel-elided clitics and oblique stems.
// DD:F-4 — Share immutable Telugu tries and rules via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Validate that uncompressed te_words.zlib stays within the 1,800,000 B bundled ceiling.
// DD:DQ-11 — Enforce SegmenterLimits byte, entry, and FST visit bounds on external Telugu resources.
// DD:DQ-47 — Scan newline chunks with WordPunctScannerConfig::indic_abugida and project 3 granularities.
// DD:DQ-62 — Support optional external .hfstol FstRuntime overrides on TeluguSegmenter.
// DD:DQ-90 — Apply monotonic Telugu script normalization via indic_normalize_view when enabled.
// DD:DQ-95 — Activate Telugu ("te") under Archetype B while preserving deferred O-5 tracking.
// DD:DQ-96 — Use SandhiAgglutinativeEngine bounded search and atomic projection on fused vowel sandhi.
// DD:DQ-100 — Implement Telugu irregular obliques, atva/itva/utva, yadagama, gasadadavadesa, and suffixes.
// DD:DQ-101 — Enforce SpacyError::Config when bundled-dicts is disabled without explicit lexicon overrides.

pub use te_lex::{TE_STOP_WORDS, te_like_num};

#[cfg(feature = "bundled-dicts")]
const MAX_BUNDLED_TE_RAW_BYTES: usize = 1_800_000;

#[cfg(feature = "bundled-dicts")]
static BUNDLED_TE_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/te_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_TE_CORE: OnceLock<Arc<TeluguCoreData>> = OnceLock::new();

static TE_SCANNER: OnceLock<WordPunctScanner> = OnceLock::new();

#[derive(Debug, Clone)]
struct TeluguCoreData {
    engine: SandhiAgglutinativeEngine,
}

fn cached_te_scanner() -> Result<WordPunctScanner> {
    if let Some(existing) = TE_SCANNER.get() {
        return Ok(existing.clone());
    }
    let config = WordPunctScannerConfig::indic_abugida()
        .with_preserve_internal_hyphen(true)
        .with_preserve_internal_apostrophe(true)
        .with_split_digit_letter_transitions(false)
        .with_group_repeated_end_punct(false);
    let built = WordPunctScanner::with_exceptions(config, te_lex::build_te_exceptions())?;
    if TE_SCANNER.set(built.clone()).is_err()
        && let Some(raced) = TE_SCANNER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

#[cfg(feature = "bundled-dicts")]
fn parse_te_bundled_lexicon(text: &str) -> Result<Vec<SandhiStemEntry>> {
    let mut lines = text.lines();
    let Some(header) = lines.next() else {
        return Err(SpacyError::Serialization {
            format: "te_words",
            message: String::from("bundled Telugu lexicon is empty"),
        });
    };
    if header.trim() != "#TE_LEX_V1" {
        return Err(SpacyError::Serialization {
            format: "te_words",
            message: format!("unexpected Telugu lexicon header '{header}'"),
        });
    }

    let mut section = "";
    let mut stems = Vec::with_capacity(24_000);

    for raw_line in lines {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('@') {
            section = line.trim();
            continue;
        }
        match section {
            "@STEMS" => {
                let mut cols = line.split('\t');
                let (Some(surf), Some(lem), Some(pcode), Some(mask_hex)) =
                    (cols.next(), cols.next(), cols.next(), cols.next())
                else {
                    continue;
                };
                if surf.is_empty() || lem.is_empty() {
                    continue;
                }
                let mask = u32::from_str_radix(mask_hex, 16).unwrap_or(1);
                let is_bound = (mask & te_lex::CAT_TE_BOUND_OBL) != 0
                    && (mask & te_lex::CAT_TE_COMPLETE) == 0
                    && surf != lem;
                // Bound irregular oblique stems (ఇంటి -> ఇల్లు, కంటి -> కన్ను, చేతి -> చేయి) outrank
                // rare homograph nouns when followed by an inflectional suffix.
                let base_cost = if is_bound {
                    -40
                } else if surf == lem {
                    0
                } else {
                    80
                };
                let mut entry = SandhiStemEntry::new(surf, lem, "TE_LEX")
                    .with_category_mask(mask)
                    .with_base_cost(base_cost)
                    .with_bound(is_bound);
                if let Some(upos) = te_lex::parse_te_pos_code(pcode) {
                    entry = entry.with_upos(upos);
                }
                stems.push(entry);
            }
            "@FORMS" => {
                let mut cols = line.split('\t');
                let (Some(fw), Some(lem), Some(pcode), Some(ftag)) =
                    (cols.next(), cols.next(), cols.next(), cols.next())
                else {
                    continue;
                };
                if fw.is_empty() || lem.is_empty() {
                    continue;
                }
                // Cost 1,150 lets 1-affix regular splits (`~860`) decompose cleanly in MorphemeSplit
                // while outranking OOV guessing (`26,000`) on irregular Wiktionary inflections.
                let mut entry = SandhiStemEntry::new(fw, lem, "TE_FORM")
                    .with_category_mask(te_lex::CAT_TE_NOUN | te_lex::CAT_TE_COMPLETE)
                    .with_base_cost(1_150);
                if let Some(upos) = te_lex::parse_te_pos_code(pcode) {
                    entry = entry.with_upos(upos);
                }
                match ftag {
                    "PL" => entry = entry.with_feat("Number", "Plur"),
                    "PST" => entry = entry.with_feat("Tense", "Past"),
                    "FUT" => entry = entry.with_feat("Tense", "Fut"),
                    _ => {}
                }
                stems.push(entry);
            }
            _ => {}
        }
    }

    Ok(stems)
}

fn parse_inline_te_stem(raw: &str) -> Option<SandhiStemEntry> {
    let trimmed = raw.trim().trim_start_matches('\u{FEFF}');
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let cols: Vec<&str> = trimmed.split('\t').collect();
    let surf = cols[0].trim();
    if surf.is_empty() {
        return None;
    }
    let lem = cols
        .get(1)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or(surf);
    let mut entry = SandhiStemEntry::new(surf, lem, "TE_USER_STEM").with_category_mask(u32::MAX);
    if let Some(p) = cols
        .get(2)
        .and_then(|c| te_lex::parse_te_pos_code(c.trim()))
    {
        entry = entry.with_upos(p);
    }
    Some(entry)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_te_core() -> Result<Arc<TeluguCoreData>> {
    if let Some(existing) = BUNDLED_TE_CORE.get() {
        return Ok(Arc::clone(existing));
    }
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_TE_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    if raw_bytes.len() > MAX_BUNDLED_TE_RAW_BYTES {
        return Err(SpacyError::Config(format!(
            "bundled Telugu dictionary uncompressed size ({}) exceeds 1,800,000 B cap",
            raw_bytes.len()
        )));
    }
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Telugu dictionary is not valid UTF-8: {e}"),
    })?;
    let stems = parse_te_bundled_lexicon(text)?;
    let engine = SandhiAgglutinativeEngine::new(
        "te",
        stems,
        te_lex::build_te_affix_rules(true),
        te_lex::build_te_sandhi_rules(true),
    )?
    .with_oov_guesser(te_lex::build_te_oov_guesser());
    let built = Arc::new(TeluguCoreData { engine });
    if BUNDLED_TE_CORE.set(Arc::clone(&built)).is_err()
        && let Some(raced) = BUNDLED_TE_CORE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(built)
}

/// Configuration options for [`TeluguSegmenter`].
#[derive(Debug, Clone)]
pub struct TeluguOptions {
    /// Detach base-aligned discourse clitics (`-కూడా`, `-యే`, `-యా`, `-యో`) in
    /// [`SegmentationGranularity::CliticSplit`] (`true` by default).
    pub split_clitics: bool,
    /// Apply Stage 1 monotonic Telugu script normalization (`true` by default).
    pub normalize_indic_script: bool,
    /// Enable phonological ending OOV stem inference (`true` by default).
    pub enable_oov_stem_guesser: bool,
    /// When `true`, ignores the embedded Telugu dictionary and uses only caller-supplied resources.
    pub replace_bundled_lexicon: bool,
    /// Additional Telugu stems (`<surface>` or `<surface>\t<lemma>[\t<pos>]`).
    pub additional_stems: BTreeSet<Box<str>>,
    /// Optional path to an external UTF-8 TSV user stem lexicon loaded via [`BoundedResourceLoader`].
    pub external_dict_path: Option<PathBuf>,
    /// Optional path to an external `.hfstol` transducer loaded via [`crate::lexicon::FstRuntime`].
    pub external_hfstol_path: Option<PathBuf>,
    /// Tag format expected when decoding [`Self::external_hfstol_path`] (`PlusSeparated` by default).
    pub fst_format: FstAnalysisFormat,
    /// Resource, entry, and FST traversal limits enforced during loading and segmentation.
    pub limits: SegmenterLimits,
}

impl Default for TeluguOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl TeluguOptions {
    /// Creates default [`TeluguOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            split_clitics: true,
            normalize_indic_script: true,
            enable_oov_stem_guesser: true,
            replace_bundled_lexicon: false,
            additional_stems: BTreeSet::new(),
            external_dict_path: None,
            external_hfstol_path: None,
            fst_format: FstAnalysisFormat::PlusSeparated,
            limits: SegmenterLimits::default(),
        }
    }

    /// Configures whether discourse clitics detach in `CliticSplit`.
    #[must_use]
    pub const fn with_split_clitics(mut self, split: bool) -> Self {
        self.split_clitics = split;
        self
    }

    /// Enables or disables Stage 1 monotonic Telugu script normalization.
    #[must_use]
    pub const fn with_normalize_indic_script(mut self, normalize: bool) -> Self {
        self.normalize_indic_script = normalize;
        self
    }

    /// Enables or disables phonological OOV stem inference.
    #[must_use]
    pub const fn with_enable_oov_stem_guesser(mut self, enable: bool) -> Self {
        self.enable_oov_stem_guesser = enable;
        self
    }

    /// Appends custom Telugu stems (`<surface>` or `<surface>\t<lemma>`) to the active lexicon.
    #[must_use]
    pub fn with_additional_stems<I, S>(mut self, stems: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for item in stems {
            let trimmed = item.as_ref().trim();
            if !trimmed.is_empty() {
                self.additional_stems.insert(Box::from(trimmed));
            }
        }
        self
    }

    /// Replaces the bundled Telugu lexicon exclusively with `stems`.
    #[must_use]
    pub fn with_replace_stems<I, S>(mut self, stems: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.replace_bundled_lexicon = true;
        self.additional_stems.clear();
        self.with_additional_stems(stems)
    }

    /// Attaches an external UTF-8 TSV stem lexicon at `path`.
    #[must_use]
    pub fn with_external_dict_path(mut self, path: impl AsRef<Path>) -> Self {
        self.external_dict_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Replaces the bundled lexicon exclusively with the external TSV dictionary at `path`.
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

    /// Overrides the [`FstAnalysisFormat`] used for [`Self::external_hfstol_path`].
    #[must_use]
    pub const fn with_fst_format(mut self, fst_format: FstAnalysisFormat) -> Self {
        self.fst_format = fst_format;
        self
    }

    /// Overrides [`SegmenterLimits`] enforced during external resource loading.
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns `true` when filesystem dictionary or `.hfstol` paths are configured (`is_serializable() == false`).
    #[must_use]
    pub const fn uses_external_resources(&self) -> bool {
        self.external_dict_path.is_some() || self.external_hfstol_path.is_some()
    }
}

/// Pure-Rust Telugu (`te`) Dravidian reverse-sandhi and agglutinative segmenter.
#[derive(Debug, Clone)]
pub struct TeluguSegmenter {
    core: Arc<TeluguCoreData>,
    scanner: WordPunctScanner,
    normalize_indic_script: bool,
}

impl TeluguSegmenter {
    /// Constructs a [`TeluguSegmenter`] with default [`TeluguOptions`] and the bundled lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when compiled without `bundled-dicts`.
    pub fn new() -> Result<Self> {
        Self::with_options(TeluguOptions::new())
    }

    /// Constructs a [`TeluguSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] if `bundled-dicts` is disabled without custom stems, an
    /// external dictionary, or an external `.hfstol` file, or propagates bounded I/O errors.
    pub fn with_options(options: TeluguOptions) -> Result<Self> {
        let scanner = cached_te_scanner()?;
        let has_custom = !options.additional_stems.is_empty()
            || options.external_dict_path.is_some()
            || options.external_hfstol_path.is_some();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon
            && !has_custom
            && options.split_clitics
            && options.enable_oov_stem_guesser
        {
            let core = bundled_te_core()?;
            return Ok(Self {
                core,
                scanner,
                normalize_indic_script: options.normalize_indic_script,
            });
        }

        #[cfg(not(feature = "bundled-dicts"))]
        if !has_custom {
            return Err(SpacyError::Config(String::from(
                "TeluguSegmenter requires `bundled-dicts` or explicit stems / external dictionary / `.hfstol` via TeluguOptions",
            )));
        }

        let mut stems = Vec::new();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon {
            let loader = BoundedResourceLoader::new(options.limits);
            let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_TE_WORDS_ZLIB)?;
            BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                format: "utf8",
                message: format!("bundled Telugu dictionary is not valid UTF-8: {e}"),
            })?;
            stems = parse_te_bundled_lexicon(text)?;
        }

        let mut inline_user_stems = Vec::new();
        for raw in &options.additional_stems {
            if let Some(entry) = parse_inline_te_stem(raw) {
                if options.replace_bundled_lexicon && stems.is_empty() {
                    stems.push(entry.clone());
                }
                inline_user_stems.push(entry);
            }
        }

        let mut engine = SandhiAgglutinativeEngine::new(
            "te",
            stems,
            te_lex::build_te_affix_rules(options.split_clitics),
            te_lex::build_te_sandhi_rules(options.split_clitics),
        )?;
        if options.enable_oov_stem_guesser {
            engine = engine.with_oov_guesser(te_lex::build_te_oov_guesser());
        }
        if !inline_user_stems.is_empty() {
            engine = engine.with_user_stems(inline_user_stems)?;
        }
        if let Some(ref dict_path) = options.external_dict_path {
            engine = engine.with_user_stems_file(dict_path, &options.limits)?;
        }
        if let Some(ref fst_path) = options.external_hfstol_path {
            engine =
                engine.with_external_hfstol_file(fst_path, options.fst_format, &options.limits)?;
        }

        Ok(Self {
            core: Arc::new(TeluguCoreData { engine }),
            scanner,
            normalize_indic_script: options.normalize_indic_script,
        })
    }
}

impl RawSegmenter for TeluguSegmenter {
    fn lang_code(&self) -> &str {
        "te"
    }

    fn default_granularity(&self) -> SegmentationGranularity {
        SegmentationGranularity::CliticSplit
    }

    fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
        line_chunk_ranges(text)
    }

    fn normalize<'a>(&self, chunk: &'a str) -> Result<NormalizedView<'a>> {
        if self.normalize_indic_script {
            Ok(indic_normalize_view(
                chunk,
                IndicScript::Telugu,
                &IndicNormOptions::new(),
            ))
        } else {
            Ok(NormalizedView::identity(chunk))
        }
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

        let tokens = self.scanner.scan_line(norm_text);
        let mut out_spans = Vec::with_capacity(tokens.len());

        for tok in tokens {
            let orig_span = view.project_to_original(tok.span.clone())?;
            let orig_surface = &view.original()[orig_span.clone()];
            match tok.kind {
                ScannedTokenKind::Exception(exc_idx) => {
                    let mut word = self
                        .scanner
                        .expand_exception(norm_text, tok.span, exc_idx)?;
                    if view.is_modified() {
                        word.orig_span = orig_span;
                        for m in &mut word.morphemes {
                            if !m.orig_span.is_empty() {
                                m.orig_span = view.project_to_original(m.orig_span.clone())?;
                            }
                        }
                    }
                    out_spans.extend(project_analyzed_words(
                        view.original(),
                        &[word],
                        granularity,
                    )?);
                }
                ScannedTokenKind::Punct => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "TE_PUNCT")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Punct),
                    );
                }
                ScannedTokenKind::Symbol => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "TE_SYM")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Sym),
                    );
                }
                ScannedTokenKind::UrlOrEmail => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "TE_URL")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::X),
                    );
                }
                ScannedTokenKind::Numeric => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "TE_NUM")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Num),
                    );
                }
                ScannedTokenKind::Word => {
                    let word_spans =
                        self.core
                            .engine
                            .analyze_and_project(view, tok.span, granularity)?;
                    out_spans.extend(word_spans);
                }
            }
        }

        validate_monotonic_spans(view.original(), &out_spans)?;
        Ok(out_spans)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "bundled-dicts")]
    use crate::engines::run_segmentation_pipeline;

    #[test]
    fn te_lexical_attributes_support_decomposed_and_nfc_ai_numerals() {
        assert_eq!(TE_STOP_WORDS.len(), 46);
        assert!(TE_STOP_WORDS.windows(2).all(|w| w[0] < w[1]));
        assert!(te_like_num("ఇరవ\u{0C46}\u{0C56}"));
        assert!(te_like_num("ఇరవై"));
        assert!(te_like_num("౨౦౨౬"));
        assert!(!te_like_num("పుస్తకం"));
    }

    #[cfg(feature = "bundled-dicts")]
    #[test]
    fn telugu_segmenter_restores_irregular_obliques_clitics_and_abbreviations() {
        let seg = TeluguSegmenter::new().unwrap();
        let limits = SegmenterLimits::default();

        // Irregular oblique stems: ఇంటిలో -> ఇల్లు, కంటికి -> కన్ను, చేతితో -> చేయి, నీటిలో -> నీరు.
        for (surface, expected_lemma) in [
            ("ఇంటిలో", "ఇల్లు"),
            ("కంటికి", "కన్ను"),
            ("చేతితో", "చేయి"),
            ("ఊరిలో", "ఊరు"),
            ("నీటిలో", "నీరు"),
            ("నోటితో", "నోరు"),
            ("పంటికి", "పన్ను"),
            ("కాలికి", "కాలు"),
        ] {
            let spans = run_segmentation_pipeline(
                &seg,
                surface,
                SegmentationGranularity::CliticSplit,
                &limits,
            )
            .unwrap();
            assert_eq!(
                spans[0].lemma.as_deref(),
                Some(expected_lemma),
                "surface={surface}"
            );
        }

        // Clitic -కూడా detaches in CliticSplit, while యూ.కె. stays protected.
        let sent = "యూ.కె. ఇంటిలోకూడా ఉంది.";
        let spans =
            run_segmentation_pipeline(&seg, sent, SegmentationGranularity::CliticSplit, &limits)
                .unwrap();
        let toks: Vec<&str> = spans.iter().map(|s| &sent[s.orig_span.clone()]).collect();
        assert_eq!(toks, vec!["యూ.కె.", "ఇంటిలో", "కూడా", "ఉంది", "."]);
    }
}
