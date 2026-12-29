//! Sanskrit (`sa`) Devanagari reverse-sandhi and *sup*/*tiṅ* morphological segmenter.
//!
//! Operates directly over Devanagari UTF-8 byte offsets without runtime Roman/SLP1 roundtripping
//! or floating-point scoring. Combines `vidyut-prakriya` (`MIT`) verbal roots (*dhātu*) and
//! nominal stems (*prātipadika*), `vidyut-sandhi` (`MIT`) `1,466` reverse-sandhi transitions, and
//! Wiktionary (`CC BY-SA 4.0`) non-derived Sanskrit lemmas inside [`SandhiAgglutinativeEngine`].
//! Single-akshara vowel coalescences (such as `"चेति"` = `"च"` + `"इति"`) remain atomic surface
//! tokens under [`SegmentationGranularity::CliticSplit`] while recording decomposed constituents
//! in `Token._.morphemes`, whereas consonant/visarga conjunct sandhi and avagraha (`ऽ`) prodelision
//! split cleanly at UTF-8 character boundaries.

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
#[cfg(feature = "bundled-dicts")]
use crate::engines::affix_fst::{SandhiBoundaryKind, SandhiRewriteRule};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::b::sa_lex;
#[cfg(feature = "bundled-dicts")]
use crate::lexicon::BoundedResourceLoader;
use crate::limits::SegmenterLimits;
use crate::norm::{IndicNormOptions, IndicScript, NormalizedView, indic_normalize_view};
use crate::span::{RawMorphemeSpan, validate_monotonic_spans};

// DD:F-1 — Keep Rust source Apache-2.0 and attribute MIT vidyut + CC BY-SA 4.0 Wiktionary lexicon data.
// DD:F-2 — Score reverse-sandhi and sup/tin decompositions deterministically with i64 integer costs.
// DD:F-3 — Preserve lossless Devanagari UTF-8 byte offsets across fused vowel sandhi and avagraha splits.
// DD:F-4 — Share immutable compiled Sanskrit tries and rules via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-5 — Validate that uncompressed sa_words.zlib stays within bundled lexicon byte ceilings.
// DD:DQ-11 — Enforce SegmenterLimits byte, entry, and FST visit bounds on external Sanskrit resources.
// DD:DQ-47 — Scan newline chunks with WordPunctScannerConfig::indic_abugida and project 3 granularities.
// DD:DQ-62 — Support optional external .hfstol FstRuntime overrides on SanskritSegmenter.
// DD:DQ-90 — Apply monotonic Devanagari script normalization via indic_normalize_view when enabled.
// DD:DQ-95 — Activate Sanskrit ("sa") under Archetype B while preserving deferred O-5 tracking.
// DD:DQ-96 — Use SandhiAgglutinativeEngine bounded search and atomic projection on fused vowel sandhi.
// DD:DQ-97 — Implement Devanagari direct SanskritSegmenter and sa_words.zlib without vidyut-* crates or f32 weights.
// DD:DQ-101 — Enforce SpacyError::Config when bundled-dicts is disabled without explicit lexicon overrides.

pub use sa_lex::{SA_STOP_WORDS, sa_like_num};

#[cfg(feature = "bundled-dicts")]
const MAX_BUNDLED_SA_RAW_BYTES: usize = 1_800_000;

#[cfg(feature = "bundled-dicts")]
static BUNDLED_SA_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/sa_words.zlib");

#[cfg(feature = "bundled-dicts")]
static BUNDLED_SA_CORE: OnceLock<Arc<SanskritCoreData>> = OnceLock::new();

static SA_SCANNER: OnceLock<WordPunctScanner> = OnceLock::new();

#[derive(Debug, Clone)]
struct SanskritCoreData {
    engine: SandhiAgglutinativeEngine,
}

fn cached_sa_scanner() -> Result<WordPunctScanner> {
    if let Some(existing) = SA_SCANNER.get() {
        return Ok(existing.clone());
    }
    let config = WordPunctScannerConfig::indic_abugida()
        .with_preserve_internal_hyphen(true)
        .with_preserve_internal_apostrophe(true)
        .with_split_digit_letter_transitions(false)
        .with_group_repeated_end_punct(false);
    let built = WordPunctScanner::with_exceptions(config, Vec::new())?;
    if SA_SCANNER.set(built.clone()).is_err()
        && let Some(raced) = SA_SCANNER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

#[cfg(feature = "bundled-dicts")]
fn parse_sa_bundled_lexicon(
    text: &str,
    split_clitics: bool,
) -> Result<(Vec<SandhiStemEntry>, Vec<SandhiRewriteRule>)> {
    let mut lines = text.lines();
    let Some(header) = lines.next() else {
        return Err(SpacyError::Serialization {
            format: "sa_words",
            message: String::from("bundled Sanskrit lexicon is empty"),
        });
    };
    if header.trim() != "#SA_LEX_V1" {
        return Err(SpacyError::Serialization {
            format: "sa_words",
            message: format!("unexpected Sanskrit lexicon header '{header}'"),
        });
    }

    let mut section = "";
    let mut stems = Vec::with_capacity(15_000);
    let mut sandhi_rules = Vec::with_capacity(1_500);
    let mut seen_sandhi = BTreeSet::new();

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
                let is_single_char_bound = surf.chars().count() == 1 && !matches!(surf, "च" | "न");
                let base_cost = if surf == lem { 0 } else { 150 };
                let mut entry = SandhiStemEntry::new(surf, lem, "SA_LEX")
                    .with_category_mask(mask)
                    .with_base_cost(base_cost)
                    .with_bound(is_single_char_bound);
                if let Some(upos) = sa_lex::parse_sa_pos_code(pcode) {
                    entry = entry.with_upos(upos);
                }
                stems.push(entry);
            }
            "@SANDHI" => {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() < 9 {
                    continue;
                }
                let grp = cols[0];
                let slp_result = cols[3];
                let surf = cols[4];
                let Ok(left_chars) = cols[5].parse::<usize>() else {
                    continue;
                };
                let l_rest = cols[6];
                let r_rest = cols[7];
                let b_flag = cols[8];

                if surf.is_empty() {
                    continue;
                }
                // Skip degenerate 0-left-anchor single-consonant hiatus transitions (`a + C -> a C`)
                // which occur across whitespace in Devanagari rather than inside a single word token.
                if left_chars == 0 && b_flag == "F" && slp_result.contains(' ') {
                    continue;
                }

                let dedup_key = (
                    String::from(surf),
                    left_chars,
                    String::from(l_rest),
                    String::from(r_rest),
                    String::from(b_flag),
                );
                if !seen_sandhi.insert(dedup_key) {
                    continue;
                }

                let left_part = surf.chars().take(left_chars).collect::<String>();
                // Note: `ac` (vowel/yaṇ) sandhi fuses word-1 semivowel/vowel with word-2's initial
                // vowel inside a single Devanagari akshara (`चेति`, `इत्यपि`) and must remain atomic;
                // only avagraha (`ऽ`) and `visarga`/`hal` consonant conjuncts split at word boundaries.
                let is_splittable_junction =
                    surf.contains('ऽ') || (grp != "ac" && b_flag == "S" && left_part.ends_with('्'));
                let bkind = if is_splittable_junction {
                    SandhiBoundaryKind::Splittable
                } else {
                    SandhiBoundaryKind::FusedAtomic
                };
                let split_in_clitic = split_clitics && is_splittable_junction;

                let (cost, min_l, min_r) = if surf.contains('ऽ') {
                    (2_100, 1, 1)
                } else if is_splittable_junction {
                    (2_300, 2, 1)
                } else if grp == "ac" {
                    (2_600, 1, 2)
                } else if grp == "hal" {
                    (2_800, 2, 2)
                } else {
                    (3_600, 2, 2)
                };

                let tag = match grp {
                    "ac" => "SA_SANDHI_AC",
                    "visarga" => "SA_SANDHI_VISARGA",
                    _ => "SA_SANDHI_HAL",
                };

                sandhi_rules.push(
                    SandhiRewriteRule::new(surf, left_chars, l_rest, r_rest, bkind, tag)
                        .with_split_in_clitic_mode(split_in_clitic)
                        .with_min_chars(min_l, min_r)
                        .with_cost(cost),
                );
            }
            _ => {}
        }
    }

    Ok((stems, sandhi_rules))
}

fn parse_inline_sa_stem(raw: &str) -> Option<SandhiStemEntry> {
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
    let mut entry = SandhiStemEntry::new(surf, lem, "SA_USER_STEM").with_category_mask(u32::MAX);
    if let Some(p) = cols
        .get(2)
        .and_then(|c| sa_lex::parse_sa_pos_code(c.trim()))
    {
        entry = entry.with_upos(p);
    }
    Some(entry)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_sa_core() -> Result<Arc<SanskritCoreData>> {
    if let Some(existing) = BUNDLED_SA_CORE.get() {
        return Ok(Arc::clone(existing));
    }
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_SA_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    if raw_bytes.len() > MAX_BUNDLED_SA_RAW_BYTES {
        return Err(SpacyError::Config(format!(
            "bundled Sanskrit dictionary uncompressed size ({}) exceeds 1,800,000 B cap",
            raw_bytes.len()
        )));
    }
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Sanskrit dictionary is not valid UTF-8: {e}"),
    })?;
    let (stems, sandhi_rules) = parse_sa_bundled_lexicon(text, true)?;
    let affix_rules = sa_lex::build_sa_affix_rules();
    let engine = SandhiAgglutinativeEngine::new("sa", stems, affix_rules, sandhi_rules)?;
    let built = Arc::new(SanskritCoreData { engine });
    if BUNDLED_SA_CORE.set(Arc::clone(&built)).is_err()
        && let Some(raced) = BUNDLED_SA_CORE.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(built)
}

/// Configuration options for [`SanskritSegmenter`].
#[derive(Debug, Clone)]
pub struct SanskritOptions {
    /// Detach splittable consonant/visarga conjunct sandhi and avagraha (`ऽ`) boundaries in
    /// [`SegmentationGranularity::CliticSplit`] (`true` by default).
    pub split_sandhi_clitics: bool,
    /// Apply Stage 1 monotonic Devanagari normalization via [`indic_normalize_view`] (`true` by default).
    pub normalize_indic_script: bool,
    /// When `true`, ignores the embedded Sanskrit dictionary and uses only caller-supplied resources.
    pub replace_bundled_lexicon: bool,
    /// Additional Devanagari stems (`<surface>` or `<surface>\t<lemma>[\t<pos>]`).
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

impl Default for SanskritOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl SanskritOptions {
    /// Creates default [`SanskritOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            split_sandhi_clitics: true,
            normalize_indic_script: true,
            replace_bundled_lexicon: false,
            additional_stems: BTreeSet::new(),
            external_dict_path: None,
            external_hfstol_path: None,
            fst_format: FstAnalysisFormat::PlusSeparated,
            limits: SegmenterLimits::default(),
        }
    }

    /// Configures whether splittable sandhi junctions detach in `CliticSplit`.
    #[must_use]
    pub const fn with_split_sandhi_clitics(mut self, split: bool) -> Self {
        self.split_sandhi_clitics = split;
        self
    }

    /// Enables or disables Stage 1 monotonic Devanagari script normalization.
    #[must_use]
    pub const fn with_normalize_indic_script(mut self, normalize: bool) -> Self {
        self.normalize_indic_script = normalize;
        self
    }

    /// Appends custom Devanagari stems (`<surface>` or `<surface>\t<lemma>`) to the active lexicon.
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

    /// Replaces the bundled Sanskrit lexicon exclusively with `stems`.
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

/// Pure-Rust Devanagari Sanskrit (`sa`) reverse-sandhi and morphological segmenter.
#[derive(Debug, Clone)]
pub struct SanskritSegmenter {
    core: Arc<SanskritCoreData>,
    scanner: WordPunctScanner,
    normalize_indic_script: bool,
}

impl SanskritSegmenter {
    /// Constructs a [`SanskritSegmenter`] with default [`SanskritOptions`] and the bundled lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when compiled without `bundled-dicts`.
    pub fn new() -> Result<Self> {
        Self::with_options(SanskritOptions::new())
    }

    /// Constructs a [`SanskritSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] if `bundled-dicts` is disabled without custom stems, an
    /// external dictionary, or an external `.hfstol` file, or propagates bounded I/O errors.
    pub fn with_options(options: SanskritOptions) -> Result<Self> {
        let scanner = cached_sa_scanner()?;
        let has_custom = !options.additional_stems.is_empty()
            || options.external_dict_path.is_some()
            || options.external_hfstol_path.is_some();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon && !has_custom && options.split_sandhi_clitics {
            let core = bundled_sa_core()?;
            return Ok(Self {
                core,
                scanner,
                normalize_indic_script: options.normalize_indic_script,
            });
        }

        #[cfg(not(feature = "bundled-dicts"))]
        if !has_custom {
            return Err(SpacyError::Config(String::from(
                "SanskritSegmenter requires `bundled-dicts` or explicit stems / external dictionary / `.hfstol` via SanskritOptions",
            )));
        }

        let mut stems = Vec::new();
        #[cfg(feature = "bundled-dicts")]
        let mut sandhi_rules = Vec::new();
        #[cfg(not(feature = "bundled-dicts"))]
        let sandhi_rules = Vec::new();

        #[cfg(feature = "bundled-dicts")]
        if !options.replace_bundled_lexicon {
            let loader = BoundedResourceLoader::new(options.limits);
            let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_SA_WORDS_ZLIB)?;
            BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
            let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
                format: "utf8",
                message: format!("bundled Sanskrit dictionary is not valid UTF-8: {e}"),
            })?;
            let (b_stems, b_sandhi) = parse_sa_bundled_lexicon(text, options.split_sandhi_clitics)?;
            stems = b_stems;
            sandhi_rules = b_sandhi;
        }

        let mut inline_user_stems = Vec::new();
        for raw in &options.additional_stems {
            if let Some(entry) = parse_inline_sa_stem(raw) {
                if options.replace_bundled_lexicon && stems.is_empty() {
                    stems.push(entry.clone());
                }
                inline_user_stems.push(entry);
            }
        }

        let affix_rules = sa_lex::build_sa_affix_rules();
        let mut engine = SandhiAgglutinativeEngine::new("sa", stems, affix_rules, sandhi_rules)?;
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
            core: Arc::new(SanskritCoreData { engine }),
            scanner,
            normalize_indic_script: options.normalize_indic_script,
        })
    }
}

impl RawSegmenter for SanskritSegmenter {
    fn lang_code(&self) -> &str {
        "sa"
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
                IndicScript::Devanagari,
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
                        RawMorphemeSpan::new(orig_span, "SA_PUNCT")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Punct),
                    );
                }
                ScannedTokenKind::Symbol => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "SA_SYM")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::Sym),
                    );
                }
                ScannedTokenKind::UrlOrEmail => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "SA_URL")
                            .with_lemma(orig_surface)
                            .with_upos(Pos::X),
                    );
                }
                ScannedTokenKind::Numeric => {
                    out_spans.push(
                        RawMorphemeSpan::new(orig_span, "SA_NUM")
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
    fn sa_lexical_attributes_match_spacy_counts_and_numerals() {
        assert_eq!(SA_STOP_WORDS.len(), 329);
        assert!(SA_STOP_WORDS.windows(2).all(|w| w[0] < w[1]));
        assert!(sa_like_num("१०८"));
        assert!(sa_like_num("पञ्चविंशति"));
        assert!(sa_like_num("शतम्"));
        assert!(!sa_like_num("धर्मः"));
    }

    #[cfg(feature = "bundled-dicts")]
    #[test]
    fn sanskrit_segmenter_handles_fused_ac_sandhi_avagraha_visarga_and_dandas() {
        let seg = SanskritSegmenter::new().unwrap();
        let limits = SegmenterLimits::default();

        // Fused vowel coalescence ("चेति" = "च" + "इति") stays atomic in CliticSplit without E031.
        let fused =
            run_segmentation_pipeline(&seg, "चेति", SegmentationGranularity::CliticSplit, &limits)
                .unwrap();
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].orig_span, 0.."चेति".len());
        assert_eq!(fused[0].sub_morphemes.len(), 2);
        assert_eq!(fused[0].sub_morphemes[0].lemma.as_deref(), Some("च"));
        assert_eq!(fused[0].sub_morphemes[1].lemma.as_deref(), Some("इति"));

        // Avagraha sandhi ("कोऽहम्" = "किम्" + "अस्मद्") splits cleanly in CliticSplit.
        let avag = run_segmentation_pipeline(
            &seg,
            "कोऽहम् ।",
            SegmentationGranularity::CliticSplit,
            &limits,
        )
        .unwrap();
        let surfaces: Vec<&str> = avag
            .iter()
            .map(|s| &"कोऽहम् ।"[s.orig_span.clone()])
            .collect();
        assert_eq!(surfaces, vec!["को", "ऽहम्", "।"]);

        // Visarga conjunct sandhi from spaCy sa/examples.py ("बुद्धिर्बलं", "निर्बुद्धेस्तु").
        let sent = "यस्य बुद्धिर्बलं तस्य निर्बुद्धेस्तु कुतो बलम्?";
        let spans =
            run_segmentation_pipeline(&seg, sent, SegmentationGranularity::CliticSplit, &limits)
                .unwrap();
        let toks: Vec<&str> = spans.iter().map(|s| &sent[s.orig_span.clone()]).collect();
        assert!(toks.contains(&"बुद्धिर्"));
        assert!(toks.contains(&"बलं"));
        assert!(toks.contains(&"निर्बुद्धेस्"));
        assert!(toks.contains(&"तु"));
    }
}
