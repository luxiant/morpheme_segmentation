//! Kannada (`kn`) Dravidian reverse-sandhi, postpositional agglutinative, and phonological OOV
//! stem-guessing segmenter.
//!
//! Combines Wiktionary (`CC BY-SA 4.0`) non-derived Kannada stems and inflected mappings with
//! Kannada's three classical sandhi processes (*Lopa* vowel elision, *Agama* `-ಯ್-`/`-ವ್-` glide
//! insertion, *Adesha* `ಕ/ತ/ಪ -> ಗ/ದ/ಬ` voicing), discourse clitics (`-ಊ`, `-ಆ`, `-ಏ`, `-ಓ`),
//! plurals (`-ಗಳು`/`-ಅರು`/`-ಅಂದಿರು`), oblique case stacks, and an enabled-by-default
//! [`crate::engines::affix_fst::PhonologicalSuffixGuesser`].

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
use crate::langs::b::kn_lex;
#[cfg(feature = "bundled-dicts")]
use crate::lexicon::BoundedResourceLoader;
use crate::limits::SegmenterLimits;
use crate::norm::{IndicNormOptions, IndicScript, NormalizedView, indic_normalize_view};
use crate::span::{RawMorphemeSpan, validate_monotonic_spans};

// DD:F-1 — Attribute CC BY-SA 4.0 Wiktionary Kannada lexicon data cleanly under Apache-2.0 Rust code.
// DD:F-2 — Execute deterministic Kannada sandhi, suffix-slot, and OOV guesser scoring in i64 integers.
// DD:F-3 — Preserve lossless Kannada UTF-8 byte spans across ZWNJ plural cases and Lopa vowel-elision clitics.
// DD:F-4 — Share immutable Kannada tries and rules via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Validate that uncompressed kn_words.zlib stays within the 1,800,000 B bundled ceiling.
// DD:DQ-11 — Enforce SegmenterLimits byte, entry, and FST visit bounds on external Kannada resources.
// DD:DQ-47 — Scan newline chunks with WordPunctScannerConfig::indic_abugida and project 3 granularities.
// DD:DQ-62 — Support optional external .hfstol FstRuntime overrides on KannadaSegmenter.
// DD:DQ-90 — Apply monotonic Kannada script normalization via indic_normalize_view when enabled.
// DD:DQ-95 — Activate Kannada ("kn") under Archetype B while preserving deferred O-5 tracking.
// DD:DQ-96 — Use SandhiAgglutinativeEngine bounded search and atomic projection on fused vowel sandhi.
// DD:DQ-100 — Implement Kannada Lopa/Agama/Adesha sandhi, postpositional suffixes, and default OOV guesser.
// DD:DQ-101 — Enforce SpacyError::Config when bundled-dicts is disabled without explicit lexicon overrides.

pub use kn_lex::{KN_STOP_WORDS, kn_like_num};

#[cfg(feature = "bundled-dicts")]
const MAX_BUNDLED_KN_RAW_BYTES: usize = 1_800_000;

#[cfg(feature = "bundled-dicts")]
static BUNDLED_KN_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/kn_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_KN_CORE: OnceLock<Arc<KannadaCoreData>> = OnceLock::new();

static KN_SCANNER: OnceLock<WordPunctScanner> = OnceLock::new();

#[derive(Debug, Clone)]
struct KannadaCoreData {
    engine: SandhiAgglutinativeEngine,
}

fn cached_kn_scanner() -> Result<WordPunctScanner> {
    if let Some(existing) = KN_SCANNER.get() {
        return Ok(existing.clone());
    }
    let config = WordPunctScannerConfig::indic_abugida()
        .with_preserve_internal_hyphen(true)
        .with_preserve_internal_apostrophe(true)
        .with_split_digit_letter_transitions(false)
        .with_group_repeated_end_punct(false);
    let built = WordPunctScanner::with_exceptions(config, kn_lex::build_kn_exceptions())?;
    if KN_SCANNER.set(built.clone()).is_err()
        && let Some(raced) = KN_SCANNER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

#[cfg(feature = "bundled-dicts")]
fn parse_kn_bundled_lexicon(text: &str) -> Result<Vec<SandhiStemEntry>> {
    let mut lines = text.lines();
    let Some(header) = lines.next() else {
        return Err(SpacyError::Serialization {
            format: "kn_words",
            message: String::from("bundled Kannada lexicon is empty"),
        });
    };
    if header.trim() != "#KN_LEX_V1" {
        return Err(SpacyError::Serialization {
            format: "kn_words",
            message: format!("unexpected Kannada lexicon header '{header}'"),
        });
    }

    let mut section = "";
    let mut stems = Vec::with_capacity(23_000);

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
                let is_bound = (mask & kn_lex::CAT_KN_BOUND_OBL) != 0
                    && (mask & kn_lex::CAT_KN_COMPLETE) == 0
                    && surf != lem;
                let base_cost = if surf == lem { 0 } else { 100 };
                let mut entry = SandhiStemEntry::new(surf, lem, "KN_LEX")
                    .with_category_mask(mask)
                    .with_base_cost(base_cost)
                    .with_bound(is_bound);
                if let Some(upos) = kn_lex::parse_kn_pos_code(pcode) {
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
                let mut entry = SandhiStemEntry::new(fw, lem, "KN_FORM")
                    .with_category_mask(kn_lex::CAT_KN_NOUN | kn_lex::CAT_KN_COMPLETE)
                    .with_base_cost(1_150);
                if let Some(upos) = kn_lex::parse_kn_pos_code(pcode) {
                    entry = entry.with_upos(upos);
                }
                let (primary, num_opt) = ftag.split_once(':').unwrap_or((ftag, ""));
                match primary {
                    "ACC" => entry = entry.with_feat("Case", "Acc"),
                    "DAT" => entry = entry.with_feat("Case", "Dat"),
                    "INS" => entry = entry.with_feat("Case", "Ins"),
                    "GEN" => entry = entry.with_feat("Case", "Gen"),
                    "LOC" => entry = entry.with_feat("Case", "Loc"),
                    "NOM" => entry = entry.with_feat("Case", "Nom"),
                    "VOC" => entry = entry.with_feat("Case", "Voc"),
                    "PST" => entry = entry.with_feat("Tense", "Past"),
                    "PRS" => entry = entry.with_feat("Tense", "Pres"),
                    "FUT" => entry = entry.with_feat("Tense", "Fut"),
                    _ => {}
                }
                match num_opt {
                    "PL" => entry = entry.with_feat("Number", "Plur"),
                    "SG" => entry = entry.with_feat("Number", "Sing"),
                    _ => {}
                }
                stems.push(entry);
            }
            _ => {}
        }
    }

    Ok(stems)
}

fn parse_inline_kn_stem(raw: &str) -> Option<SandhiStemEntry> {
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
    let mut entry = SandhiStemEntry::new(surf, lem, "KN_USER_STEM").with_category_mask(u32::MAX);
    if let Some(p) = cols
        .get(2)
        .and_then(|c| kn_lex::parse_kn_pos_code(c.trim()))
    {
        entry = entry.with_upos(p);
    }
    Some(entry)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_kn_core() -> Result<Arc<KannadaCoreData>> {
    if let Some(existing) = BUNDLED_KN_CORE.get() {
        return Ok(Arc::clone(existing));
    }
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_KN_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    if raw_bytes.len() > MAX_BUNDLED_KN_RAW_BYTES {
        return Err(SpacyError::Config(format!(
            "bundled Kannada dictionary uncompressed size ({}) exceeds 1,800,000 B cap",
            raw_bytes.len()
        )));
    }
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Kannada dictionary is not valid UTF-8: {e}"),
    })?;
    let stems = parse_kn_bundled_lexicon(text)?;
    let engine = SandhiAgglutinativeEngine::new(
        "kn",
        stems,
        kn_lex::build_kn_affix_rules(true),
        kn_lex::build_kn_sandhi_rules(true),
    )?
    .with_oov_guesser(kn_lex::build_kn_oov_guesser());
    let built = Arc::new(KannadaCoreData { engine });
    if BUNDLED_KN_CORE.set(Arc::clone(&built)).is_err()
        && let Some(raced) = BUNDLED_KN_CORE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(built)
}

/// Configuration options for [`KannadaSegmenter`].
#[derive(Debug, Clone)]
pub struct KannadaOptions {
    /// Detach glide-separated discourse clitics (`-ಯೂ`/`-ವೂ`, `-ಯಾ`/`-ವಾ`, `-ಯೇ`/`-ವೇ`, `-ಯೋ`/`-ವೋ`)
    /// in [`SegmentationGranularity::CliticSplit`] (`true` by default).
    pub split_clitics: bool,
    /// Enable phonological ending OOV stem inference (`true` by default).
    pub enable_oov_stem_guesser: bool,
    /// Apply Stage 1 monotonic Kannada script normalization (`true` by default).
    pub normalize_indic_script: bool,
    /// When `true`, ignores the embedded Kannada dictionary and uses only caller-supplied resources.
    pub replace_bundled_lexicon: bool,
    /// Additional Kannada stems (`<surface>` or `<surface>\t<lemma>[\t<pos>]`).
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

impl Default for KannadaOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl KannadaOptions {
    /// Creates default [`KannadaOptions`] (`enable_oov_stem_guesser = true`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            split_clitics: true,
            enable_oov_stem_guesser: true,
            normalize_indic_script: true,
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

    /// Enables or disables phonological ending OOV stem inference.
    #[must_use]
    pub const fn with_enable_oov_stem_guesser(mut self, enable: bool) -> Self {
        self.enable_oov_stem_guesser = enable;
        self
    }

    /// Enables or disables Stage 1 monotonic Kannada script normalization.
    #[must_use]
    pub const fn with_normalize_indic_script(mut self, normalize: bool) -> Self {
        self.normalize_indic_script = normalize;
        self
    }

    /// Appends custom Kannada stems (`<surface>` or `<surface>\t<lemma>`) to the active lexicon.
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

    /// Replaces the bundled Kannada lexicon exclusively with `stems`.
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

/// Pure-Rust Kannada (`kn`) Dravidian reverse-sandhi, agglutinative, and OOV-guessing segmenter.
#[derive(Debug, Clone)]
pub struct KannadaSegmenter {
    core: Arc<KannadaCoreData>,
    scanner: WordPunctScanner,
    normalize_indic_script: bool,
}

impl KannadaSegmenter {
    /// Constructs a [`KannadaSegmenter`] with default [`KannadaOptions`] and the bundled lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when compiled without `bundled-dicts`.
    pub fn new() -> Result<Self> {
        Self::with_options(KannadaOptions::new())
    }

    /// Constructs a [`KannadaSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] if `bundled-dicts` is disabled without custom stems, an
    /// external dictionary, or an external `.hfstol` file, or propagates bounded I/O errors.
    pub fn with_options(options: KannadaOptions) -> Result<Self> {
        let scanner = cached_kn_scanner()?;
        let has_custom = !options.additional_stems.is_empty()
            || options.external_dict_path.is_some()
            || options.external_hfstol_path.is_some();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon
            && !has_custom
            && options.split_clitics
            && options.enable_oov_stem_guesser
        {
            let core = bundled_kn_core()?;
            return Ok(Self {
                core,
                scanner,
                normalize_indic_script: options.normalize_indic_script,
            });
        }

        #[cfg(not(feature = "bundled-dicts"))]
        if !has_custom {
            return Err(SpacyError::Config(String::from(
                "KannadaSegmenter requires `bundled-dicts` or explicit stems / external dictionary / `.hfstol` via KannadaOptions",
            )));
        }

        let mut stems = Vec::new();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon {
            let loader = BoundedResourceLoader::new(options.limits);
            let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_KN_WORDS_ZLIB)?;
            BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                format: "utf8",
                message: format!("bundled Kannada dictionary is not valid UTF-8: {e}"),
            })?;
            stems = parse_kn_bundled_lexicon(text)?;
        }

        let mut inline_user_stems = Vec::new();
        for raw in &options.additional_stems {
            if let Some(entry) = parse_inline_kn_stem(raw) {
                if options.replace_bundled_lexicon && stems.is_empty() {
                    stems.push(entry.clone());
                }
                inline_user_stems.push(entry);
            }
        }

        let mut engine = SandhiAgglutinativeEngine::new(
            "kn",
            stems,
            kn_lex::build_kn_affix_rules(options.split_clitics),
            kn_lex::build_kn_sandhi_rules(options.split_clitics),
        )?
        .with_oov_guesser(kn_lex::build_kn_oov_guesser())
        .with_enable_oov_guesser(options.enable_oov_stem_guesser);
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
            core: Arc::new(KannadaCoreData { engine }),
            scanner,
            normalize_indic_script: options.normalize_indic_script,
        })
    }
}

impl RawSegmenter for KannadaSegmenter {
    fn lang_code(&self) -> &str {
        "kn"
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
                IndicScript::Kannada,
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
                        RawMorphemeSpan::new(orig_span, "KN_PUNCT")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Punct),
                    );
                }
                ScannedTokenKind::Symbol => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "KN_SYM")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Sym),
                    );
                }
                ScannedTokenKind::UrlOrEmail => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "KN_URL")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::X),
                    );
                }
                ScannedTokenKind::Numeric => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "KN_NUM")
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
    fn kn_lexical_attributes_support_kannada_digits_and_cardinals() {
        assert_eq!(KN_STOP_WORDS.len(), 82);
        assert!(KN_STOP_WORDS.windows(2).all(|w| w[0] < w[1]));
        assert!(kn_like_num("೧"));
        assert!(kn_like_num("೨೦೨೬"));
        assert!(kn_like_num("ಶತಕೋಟಿ"));
        assert!(kn_like_num("ಇಪ್ಪತ್ತೊಂದು"));
        assert!(kn_like_num("ಮೊದಲನೇ"));
        assert!(!kn_like_num("ನಗರ"));
    }

    #[cfg(feature = "bundled-dicts")]
    #[test]
    fn kannada_segmenter_handles_cases_adesha_sandhi_clitics_and_oov_guesser() {
        let seg = KannadaSegmenter::new().unwrap();
        let limits = SegmenterLimits::default();

        // Known dictionary noun (`ನುಡಿಯನ್ನು -> ನುಡಿ`), Adesha sandhi (`ಮಳೆಗಾಲ -> ಮಳೆ + ಕಾಲ` in MorphemeSplit),
        // and OOV stem guesser (`ಹೊಣೆಗಾರಿಕೆಯನ್ನು -> ಹೊಣೆಗಾರಿಕೆ`, `ರೋಬೋಟ್‌ಗಳನ್ನು -> ರೋಬೋಟ್`).
        for (surface, expected_lemma) in [
            ("ನುಡಿಯನ್ನು", "ನುಡಿ"),
            ("ಮನೆಯಲ್ಲಿ", "ಮನೆ"),
            ("ಹೊಣೆಗಾರಿಕೆಯನ್ನು", "ಹೊಣೆಗಾರಿಕೆ"),
            ("ರೋಬೋಟ್‌ಗಳನ್ನು", "ರೋಬೋಟ್"),
            ("ಡಾಲರ್ಗಳಿಗೆ", "ಡಾಲರ್"),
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

        // Adesha voicing sandhi decomposes productive compounds in MorphemeSplit (`ಹೊಸಗನ್ನಡ` -> `ಹೊಸ` + `ಗನ್ನಡ` [lemma `ಕನ್ನಡ`]).
        let adesha = run_segmentation_pipeline(
            &seg,
            "ಹೊಸಗನ್ನಡ",
            SegmentationGranularity::MorphemeSplit,
            &limits,
        )
        .unwrap();
        assert_eq!(adesha.len(), 2);
        assert_eq!(adesha[0].lemma.as_deref(), Some("ಹೊಸ"));
        assert_eq!(adesha[1].lemma.as_deref(), Some("ಕನ್ನಡ"));

        // Glide-separated clitic `-ಯೇ` detaches in CliticSplit (`ಶಾಲೆಯೇ -> ಶಾಲೆ + ಯೇ`).
        let clit = run_segmentation_pipeline(
            &seg,
            "ಯು.ಕೆ. ಶಾಲೆಯೇ ಇದೆ.",
            SegmentationGranularity::CliticSplit,
            &limits,
        )
        .unwrap();
        let toks: Vec<&str> = clit
            .iter()
            .map(|s| &"ಯು.ಕೆ. ಶಾಲೆಯೇ ಇದೆ."[s.orig_span.clone()])
            .collect();
        assert_eq!(toks, vec!["ಯು.ಕೆ.", "ಶಾಲೆ", "ಯೇ", "ಇದೆ", "."]);
    }
}
