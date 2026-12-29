//! Malayalam (`ml`) `smc/mlmorph` (`MIT`) agglutinative and morphophonemic segmenter.
//!
//! Pairs the front-coded `#ML_FC_V1` stem lexicon (`22` pure `MIT` `mlmorph/lexicon/*.lex` tables
//! plus Wiktionary `CC BY-SA 4.0` non-derived Malayalam headwords, completely excluding GPL-2.0
//! `sfst` C++ wrappers and newspaper/wiki coverage dumps) with Malayalam 10-case nominal
//! inflection, pluralization, 14 verbal moods, aspects, verb-negation `-ഇല്ല` fusion, chillu
//! normalization (`9 B -> 3 B` monotonic reverse projection), and `num.fst` compound numerals.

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
use crate::langs::b::ml_lex;
#[cfg(feature = "bundled-dicts")]
use crate::lexicon::BoundedResourceLoader;
use crate::limits::SegmenterLimits;
use crate::norm::{IndicNormOptions, IndicScript, NormalizedView, indic_normalize_view};
use crate::span::{RawMorphemeSpan, validate_monotonic_spans};

// DD:F-1 — Isolate Malayalam segmentation from mlmorph/rust (GPL-2.0 sfst) and mlmorph/tests/coverage dumps.
// DD:F-2 — Execute deterministic Malayalam suffix-slot, chillu, and sandhi lookups with i64 integer costs.
// DD:F-3 — Project archaic 3-codepoint ZWJ chillu contractions (9 B -> 3 B) losslessly back to original bytes.
// DD:F-4 — Share immutable Malayalam tries and rules via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Keep front-coded uncompressed ml_words.zlib under the 1,800,000 B bundled ceiling without truncation.
// DD:DQ-11 — Enforce SegmenterLimits byte, entry, and FST visit bounds on external Malayalam resources.
// DD:DQ-47 — Scan newline chunks with WordPunctScannerConfig::indic_abugida and project 3 granularities.
// DD:DQ-62 — Support optional external .hfstol FstRuntime overrides on MalayalamSegmenter.
// DD:DQ-90 — Apply monotonic Malayalam chillu normalization via indic_normalize_view before trie lookup.
// DD:DQ-95 — Activate Malayalam ("ml") under Archetype B while preserving deferred O-5 tracking.
// DD:DQ-96 — Use SandhiAgglutinativeEngine bounded search and atomic projection on fused vowel/chillu junctions.
// DD:DQ-99 — Implement smc/mlmorph 22-lexicon front-coded dictionary, 10 cases, 14 moods, negation, and num.fst.
// DD:DQ-101 — Enforce SpacyError::Config when bundled-dicts is disabled without explicit lexicon overrides.

pub use ml_lex::{ML_STOP_WORDS, ml_like_num};

#[cfg(feature = "bundled-dicts")]
const MAX_BUNDLED_ML_RAW_BYTES: usize = 1_800_000;

#[cfg(feature = "bundled-dicts")]
static BUNDLED_ML_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/ml_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_ML_CORE: OnceLock<Arc<MalayalamCoreData>> = OnceLock::new();

static ML_SCANNER: OnceLock<WordPunctScanner> = OnceLock::new();

#[derive(Debug, Clone)]
struct MalayalamCoreData {
    engine: SandhiAgglutinativeEngine,
}

fn cached_ml_scanner() -> Result<WordPunctScanner> {
    if let Some(existing) = ML_SCANNER.get() {
        return Ok(existing.clone());
    }
    let config = WordPunctScannerConfig::indic_abugida()
        .with_preserve_internal_hyphen(true)
        .with_preserve_internal_apostrophe(true)
        .with_split_digit_letter_transitions(false)
        .with_group_repeated_end_punct(false);
    let built = WordPunctScanner::with_exceptions(config, Vec::new())?;
    if ML_SCANNER.set(built.clone()).is_err()
        && let Some(raced) = ML_SCANNER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

#[cfg(feature = "bundled-dicts")]
fn parse_ml_front_coded_lexicon(text: &str) -> Result<Vec<SandhiStemEntry>> {
    let mut lines = text.lines();
    let Some(header) = lines.next() else {
        return Err(SpacyError::Serialization {
            format: "ml_words",
            message: String::from("bundled Malayalam lexicon is empty"),
        });
    };
    if header.trim() != "#ML_FC_V1" {
        return Err(SpacyError::Serialization {
            format: "ml_words",
            message: format!("unexpected Malayalam lexicon header '{header}'"),
        });
    }

    let mut stems = Vec::with_capacity(80_000);
    let mut in_fc = false;
    let mut prev_chars: Vec<char> = Vec::with_capacity(64);

    for raw_line in lines {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('@') {
            in_fc = line.trim() == "@STEMS_FC";
            continue;
        }
        if !in_fc {
            continue;
        }

        let mut cols = line.split('\t');
        let (Some(shared_str), Some(suffix), Some(mask_hex)) =
            (cols.next(), cols.next(), cols.next())
        else {
            return Err(SpacyError::Serialization {
                format: "ml_words",
                message: format!("malformed front-coded Malayalam row '{line}'"),
            });
        };
        let shared_len = shared_str
            .parse::<usize>()
            .map_err(|e| SpacyError::Serialization {
                format: "ml_words",
                message: format!("invalid front-coding prefix length '{shared_str}': {e}"),
            })?;
        if shared_len > prev_chars.len() {
            return Err(SpacyError::Serialization {
                format: "ml_words",
                message: format!(
                    "front-coding prefix length {shared_len} exceeds previous stem length {}",
                    prev_chars.len()
                ),
            });
        }

        prev_chars.truncate(shared_len);
        prev_chars.extend(suffix.chars());
        if prev_chars.is_empty() {
            continue;
        }

        let stem: String = prev_chars.iter().collect();
        let mask = u32::from_str_radix(mask_hex, 16).unwrap_or(1);
        let mut entry =
            SandhiStemEntry::new(stem.as_str(), stem.as_str(), "ML_LEX").with_category_mask(mask);
        if let Some(upos) = ml_lex::upos_from_ml_mask(mask) {
            entry = entry.with_upos(upos);
        }
        stems.push(entry);
    }

    for &(surf, lem, upos, mask) in ml_lex::irregular_ml_entries() {
        stems.push(
            SandhiStemEntry::new(surf, lem, "ML_IRREG")
                .with_upos(upos)
                .with_category_mask(mask)
                .with_base_cost(-40),
        );
    }

    Ok(stems)
}

fn parse_inline_ml_stem(raw: &str) -> Option<SandhiStemEntry> {
    let trimmed = raw.trim().trim_start_matches('\u{FEFF}');
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let cols: Vec<&str> = trimmed.split('\t').collect();
    let surf = ml_lex::canonicalize_ml_lookup(cols[0]);
    if surf.is_empty() {
        return None;
    }
    let lem = cols
        .get(1)
        .map(|s| ml_lex::canonicalize_ml_lookup(s))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| surf.clone());
    Some(SandhiStemEntry::new(surf, lem, "ML_USER_STEM").with_category_mask(u32::MAX))
}

#[cfg(feature = "bundled-dicts")]
fn bundled_ml_core() -> Result<Arc<MalayalamCoreData>> {
    if let Some(existing) = BUNDLED_ML_CORE.get() {
        return Ok(Arc::clone(existing));
    }
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_ML_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    if raw_bytes.len() > MAX_BUNDLED_ML_RAW_BYTES {
        return Err(SpacyError::Config(format!(
            "bundled Malayalam dictionary uncompressed size ({}) exceeds 1,800,000 B cap",
            raw_bytes.len()
        )));
    }
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Malayalam dictionary is not valid UTF-8: {e}"),
    })?;
    let stems = parse_ml_front_coded_lexicon(text)?;
    let engine = SandhiAgglutinativeEngine::new(
        "ml",
        stems,
        ml_lex::build_ml_affix_rules(true),
        ml_lex::build_ml_sandhi_rules(true),
    )?;
    let built = Arc::new(MalayalamCoreData { engine });
    if BUNDLED_ML_CORE.set(Arc::clone(&built)).is_err()
        && let Some(raced) = BUNDLED_ML_CORE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(built)
}

/// Configuration options for [`MalayalamSegmenter`].
#[derive(Debug, Clone)]
pub struct MalayalamOptions {
    /// Detach glide-separated discourse enclitics and copula clitics (`-യും`/`-വും`, `-യോ`/`-വോ`,
    /// `-യാണ്`/`-മാണ്`) in [`SegmentationGranularity::CliticSplit`] (`true` by default).
    pub split_clitics: bool,
    /// Apply Stage 1 monotonic Malayalam script and archaic chillu (`9 B -> 3 B`) normalization
    /// (`true` by default).
    pub normalize_indic_script: bool,
    /// When `true`, ignores the embedded Malayalam dictionary and uses only caller-supplied resources.
    pub replace_bundled_lexicon: bool,
    /// Additional Malayalam stems (`<surface>` or `<surface>\t<lemma>`).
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

impl Default for MalayalamOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl MalayalamOptions {
    /// Creates default [`MalayalamOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            split_clitics: true,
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

    /// Enables or disables Stage 1 monotonic Malayalam chillu normalization.
    #[must_use]
    pub const fn with_normalize_indic_script(mut self, normalize: bool) -> Self {
        self.normalize_indic_script = normalize;
        self
    }

    /// Appends custom Malayalam stems (`<surface>` or `<surface>\t<lemma>`) to the active lexicon.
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

    /// Replaces the bundled Malayalam lexicon exclusively with `stems`.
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

/// Pure-Rust Malayalam (`ml`) `smc/mlmorph`-compatible agglutinative segmenter.
#[derive(Debug, Clone)]
pub struct MalayalamSegmenter {
    core: Arc<MalayalamCoreData>,
    scanner: WordPunctScanner,
    normalize_indic_script: bool,
}

impl MalayalamSegmenter {
    /// Constructs a [`MalayalamSegmenter`] with default [`MalayalamOptions`] and the bundled lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when compiled without `bundled-dicts`.
    pub fn new() -> Result<Self> {
        Self::with_options(MalayalamOptions::new())
    }

    /// Constructs a [`MalayalamSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] if `bundled-dicts` is disabled without custom stems, an
    /// external dictionary, or an external `.hfstol` file, or propagates bounded I/O errors.
    pub fn with_options(options: MalayalamOptions) -> Result<Self> {
        let scanner = cached_ml_scanner()?;
        let has_custom = !options.additional_stems.is_empty()
            || options.external_dict_path.is_some()
            || options.external_hfstol_path.is_some();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon && !has_custom && options.split_clitics {
            let core = bundled_ml_core()?;
            return Ok(Self {
                core,
                scanner,
                normalize_indic_script: options.normalize_indic_script,
            });
        }

        #[cfg(not(feature = "bundled-dicts"))]
        if !has_custom {
            return Err(SpacyError::Config(String::from(
                "MalayalamSegmenter requires `bundled-dicts` or explicit stems / external dictionary / `.hfstol` via MalayalamOptions",
            )));
        }

        let mut stems = Vec::new();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon {
            let loader = BoundedResourceLoader::new(options.limits);
            let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_ML_WORDS_ZLIB)?;
            BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                format: "utf8",
                message: format!("bundled Malayalam dictionary is not valid UTF-8: {e}"),
            })?;
            stems = parse_ml_front_coded_lexicon(text)?;
        }

        let mut inline_user_stems = Vec::new();
        for raw in &options.additional_stems {
            if let Some(entry) = parse_inline_ml_stem(raw) {
                if options.replace_bundled_lexicon && stems.is_empty() {
                    stems.push(entry.clone());
                }
                inline_user_stems.push(entry);
            }
        }

        let mut engine = SandhiAgglutinativeEngine::new(
            "ml",
            stems,
            ml_lex::build_ml_affix_rules(options.split_clitics),
            ml_lex::build_ml_sandhi_rules(options.split_clitics),
        )?;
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
            core: Arc::new(MalayalamCoreData { engine }),
            scanner,
            normalize_indic_script: options.normalize_indic_script,
        })
    }
}

impl RawSegmenter for MalayalamSegmenter {
    fn lang_code(&self) -> &str {
        "ml"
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
                IndicScript::Malayalam,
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
                        RawMorphemeSpan::new(orig_span, "ML_PUNCT")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Punct),
                    );
                }
                ScannedTokenKind::Symbol => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "ML_SYM")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Sym),
                    );
                }
                ScannedTokenKind::UrlOrEmail => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "ML_URL")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::X),
                    );
                }
                ScannedTokenKind::Numeric => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "ML_NUM")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Num),
                    );
                }
                ScannedTokenKind::Word => {
                    let norm_slice = &norm_text[tok.span.clone()];
                    if ml_like_num(norm_slice)
                        && self.core.engine.lookup_stems(norm_slice).is_empty()
                    {
                        let mut num_span = RawMorphemeSpan::new(orig_span, "ML_COMPOUND_NUM")
                            .with_lemma(norm_slice)
                            .with_upos(Pos::Num);
                        if norm_slice != orig_surface {
                            num_span = num_span.with_norm_form(norm_slice);
                        }
                        out_spans.push(num_span);
                    } else {
                        let word_spans =
                            self.core
                                .engine
                                .analyze_and_project(view, tok.span, granularity)?;
                        out_spans.extend(word_spans);
                    }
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
    fn ml_lexical_attributes_clean_typos_archaic_chillus_and_traditional_numerals() {
        assert_eq!(ML_STOP_WORDS.len(), 9);
        assert!(ML_STOP_WORDS.windows(2).all(|w| w[0] < w[1]));
        // Cleaned trailing-space, internal-space, archaic ZWJ chillu, and traditional ൰..൸ numerals:
        assert!(ml_like_num("പൂജ്യം"));
        assert!(ml_like_num("പതിമൂന്ന്"));
        assert!(ml_like_num("ഒ\u{0D28}\u{0D4D}\u{200D}പത്"));
        assert!(ml_like_num("ഒൻപത്"));
        assert!(ml_like_num("൰"));
        assert!(ml_like_num("൱"));
        assert!(ml_like_num("൲"));
        assert!(ml_like_num("൳"));
        assert!(ml_like_num("ഇരുപത്തിയൊന്ന്"));
        assert!(ml_like_num("എഴുപതര"));
        assert!(ml_like_num("നൂറാമതു്"));
        assert!(ml_like_num("പത്താമത്തെ"));
        assert!(ml_like_num(
            "പത്തുലക്ഷംകോടിപ്പത്തുലക്ഷത്തിയഞ്ചായിരത്തിയിരുനൂറ്റിയെൺപത്തിരണ്ടര"
        ));
        assert!(!ml_like_num("മലയാളം"));
    }

    #[cfg(feature = "bundled-dicts")]
    #[test]
    fn malayalam_segmenter_matches_mlmorph_cases_verbs_chillus_and_compounds() {
        let seg = MalayalamSegmenter::new().unwrap();
        let limits = SegmenterLimits::default();

        let mlmorph_pairs = [
            ("ആനകൾ", "ആന"),
            ("ആനയെ", "ആന"),
            ("ആനയാൽ", "ആന"),
            ("ഇലയിൽ", "ഇല"),
            ("മരത്തേൽ", "മരം"),
            ("പൂച്ചയുടെ", "പൂച്ച"),
            ("മഴയ്ക്ക്", "മഴ"),
            ("മരങ്ങൾ", "മരം"),
            ("കേരളത്തിൽ", "കേരളം"),
            ("കേരളത്തിനു്", "കേരളം"),
            ("തോട്ടിലേയ്ക്ക്", "തോട്"),
            ("തോട്ടിൽനിന്ന്", "തോട്"),
            ("തോട്ടിൽക്കൂടെ", "തോട്"),
            ("കുട്ടികൾക്ക്", "കുട്ടി"),
            ("കാറിന്", "കാർ"),
            ("പ്രോഗ്രാമിന്റെ", "പ്രോഗ്രാം"),
            ("കരഞ്ഞു", "കരയുക"),
            ("അറിയിച്ചു", "അറിയിക്കുക"),
            ("ആടിക്കൊണ്ടിരിക്കുന്നു", "ആടുക"),
            ("പഠിച്ചുകൊണ്ടിരുന്നു", "പഠിക്കുക"),
            ("ചിരിപ്പിച്ചു", "ചിരിക്കുക"),
            ("എഴുതപ്പെടും", "എഴുതുക"),
            ("ഓടില്ല", "ഓടുക"),
            ("ഓടിയില്ല", "ഓടുക"),
            ("വരാറില്ല", "വരുക"),
            ("കിടന്നാലും", "കിടക്കുക"),
            ("എന്റെ", "ഞാൻ"),
            ("നിങ്ങൾക്ക്", "നീ"),
        ];
        for (word, expected_lemma) in mlmorph_pairs {
            let spans = run_segmentation_pipeline(
                &seg,
                word,
                SegmentationGranularity::CliticSplit,
                &limits,
            )
            .unwrap();
            assert_eq!(
                spans[0].lemma.as_deref(),
                Some(expected_lemma),
                "word='{word}' got={:?}",
                spans[0]
            );
        }

        // Compound gemination (`നീലത്താമര -> നീല + താമര`) decomposes in MorphemeSplit while preserving whole word in CliticSplit.
        let comp_clit = run_segmentation_pipeline(
            &seg,
            "നീലത്താമര",
            SegmentationGranularity::CliticSplit,
            &limits,
        )
        .unwrap();
        assert_eq!(comp_clit.len(), 1);
        let comp_morph = run_segmentation_pipeline(
            &seg,
            "നീലത്താമര",
            SegmentationGranularity::MorphemeSplit,
            &limits,
        )
        .unwrap();
        assert_eq!(comp_morph.len(), 2);
        assert_eq!(comp_morph[0].lemma.as_deref(), Some("നീല"));
        assert_eq!(comp_morph[1].lemma.as_deref(), Some("താമര"));

        // Archaic 3-codepoint ZWJ chillu ("കേരളത്തി\u{0D7D}" written with ൽ = ല+്+ZWJ) projects losslessly!
        let archaic = "കേരളത്തി\u{0D32}\u{0D4D}\u{200D} ആനയും";
        let spans =
            run_segmentation_pipeline(&seg, archaic, SegmentationGranularity::CliticSplit, &limits)
                .unwrap();
        let surfaces: Vec<&str> = spans
            .iter()
            .map(|s| &archaic[s.orig_span.clone()])
            .collect();
        assert_eq!(
            surfaces,
            vec!["കേരളത്തി\u{0D32}\u{0D4D}\u{200D}", "ആന", "യും"]
        );
        assert_eq!(spans[0].lemma.as_deref(), Some("കേരളം"));
    }
}
