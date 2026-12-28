//! Japanese (`ja`) hybrid `JUMAN 7.0` (`BSD-3-Clause`) + `Sudachi` (`Apache-2.0`) morphological
//! segmenter (`JapaneseSegmenter`, `JapaneseOptions`).
//!
//! Combines three-stage monotonic `Sudachi` normalization (preserving original whitespace and
//! blocking whitespace-expanding NFKC decompositions), `JUMAN 7.0` `(4, 1)`-weighted matrix
//! Viterbi search with runtime `JUMAN.katuyou` inflection matching, [`JoinNumericPass`],
//! [`JoinKatakanaOovPass`], three-tier [`JapaneseSplitMode`] (`A`/`B`/`C`) projection, atomic
//! UTF-8 reverse projection, and an optional external [`StaticLatticeDictionary`] backend.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};

use crate::chunk::line_chunk_ranges;
use crate::engines::morph_lattice::{
    CharCategoryTable, DEFAULT_MIN_KATAKANA_OOV_CHARS, DEFAULT_OVERSIZED_LINE_MAX_BYTES,
    JapaneseSplitMode, JoinKatakanaOovPass, JoinNumericPass, StaticLatticeDictionary,
    project_japanese_split_mode, project_pieces_atomically, split_oversized_line_ranges,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::d::ja_lex::{
    JapaneseLexicon, JapaneseRewriteTable, nfkc_single_char_guarded,
    resolve_japanese_upos_sequence, simple_lowercase_char,
};
use crate::lexicon::BoundedResourceLoader;
use crate::limits::SegmenterLimits;
use crate::norm::{EditSegment, NormalizedView};
use crate::span::RawMorphemeSpan;

// DD:DQ-83 — Keep JapaneseLexicon and JapaneseRewriteTable crate-private while exporting public Japanese segmenter symbols.
pub use crate::langs::d::ja_lex::{
    JA_STOP_WORDS, JA_TAG_MAP, JapaneseUserEntry, ja_like_num, ja_tag_to_pos, resolve_japanese_pos,
};

// DD:F-2 — Guarantee lock-free Send + Sync concurrency across shared Japanese tries and connection matrices.
// DD:F-3 — Preserve original whitespace and UTF-8 scalar boundaries across NFKC ligatures and yomigana masking.
// DD:F-4 — Use deterministic BTreeMap/BTreeSet structures and integer-only i64 matrix/numeral arithmetic.
// DD:DQ-8 — Default Japanese segmentation granularity to MorphemeSplit (SplitMode::A) while supporting B and C.
// DD:DQ-10 — Maintain Cow::Borrowed NormalizedView fast path when Japanese normalization leaves text unchanged.
// DD:DQ-11 — Enforce SegmenterLimits across oversized line splitting, user lexicons, and external static bundles.
// DD:DQ-69 — Override chunk_ranges with line_chunk_ranges + oversized line splitting and atomic reverse projection.
// DD:DQ-75 — Activate Japanese (ja) in Archetype D, completing all 39 language groups and closing O-4.
// DD:DQ-76 — Implement 3-stage Sudachi monotonic normalization with 50-codepoint NFKC whitespace guard and yomigana masking.
// DD:DQ-77 — Run JUMAN 7.0 + Sudachi hybrid lattice search with runtime katuyou matching and (4, 1) matrix weights.
// DD:DQ-78 — Apply JoinNumericPass, JoinKatakanaOovPass, JapaneseSplitMode::{A, B, C}, and StaticLatticeDictionary support.
// DD:DQ-79 — Populate UniDic fine-grained tag, context-resolved UD Pos, lemma, norm_form, and Token._.morphemes.

const MAX_YOMIGANA_KANA_CHARS: usize = 4;

/// Configuration options for [`JapaneseSegmenter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JapaneseOptions {
    /// Optional override for [`SegmentationGranularity`] (defaults to [`SegmentationGranularity::MorphemeSplit`] = `SplitMode::A`).
    pub granularity: Option<SegmentationGranularity>,
    /// Optional explicit [`JapaneseSplitMode`] (`A`, `B`, or `C`; takes precedence over `granularity` when set).
    pub split_mode: Option<JapaneseSplitMode>,
    /// Enables `Sudachi` Stage 1 character rewriting, NFKC folding, and prolonged sound mark collapsing (`true` by default).
    pub normalize: bool,
    /// Masks `1..=4` Hiragana/Katakana characters inside `(`/`（`...`)`/`）` immediately following a Kanji (`true` by default).
    pub ignore_yomigana: bool,
    /// Enables [`JoinNumericPass`] post-Viterbi numeral concatenation (`true` by default).
    pub join_numeric: bool,
    /// Normalizes merged Arabic/Kanji numerals to canonical decimal strings in `norm_form` and `lemma` (`true` by default).
    pub enable_numeric_normalize: bool,
    /// Enables [`JoinKatakanaOovPass`] post-Viterbi katakana OOV concatenation (`true` by default).
    pub join_katakana_oov: bool,
    /// Minimum combined character length required by [`JoinKatakanaOovPass`] (`3` by default).
    pub min_katakana_oov_chars: usize,
    /// Additional in-memory [`JapaneseUserEntry`] items merged into the lexicon.
    pub extra_entries: Vec<JapaneseUserEntry>,
    /// Optional plain-text or MeCab/Sudachi CSV user lexicon file path (`is_serializable() == false`).
    pub user_lexicon_path: Option<PathBuf>,
    /// Optional external MeCab / UniDic / Sudachi static dictionary bundle directory (`is_serializable() == false`).
    pub external_mecab_dic_dir: Option<PathBuf>,
    /// Defensive execution and resource bounds.
    pub limits: SegmenterLimits,
}

impl Default for JapaneseOptions {
    fn default() -> Self {
        Self {
            granularity: None,
            split_mode: None,
            normalize: true,
            ignore_yomigana: true,
            join_numeric: true,
            enable_numeric_normalize: true,
            join_katakana_oov: true,
            min_katakana_oov_chars: DEFAULT_MIN_KATAKANA_OOV_CHARS,
            extra_entries: Vec::new(),
            user_lexicon_path: None,
            external_mecab_dic_dir: None,
            limits: SegmenterLimits::default(),
        }
    }
}

impl JapaneseOptions {
    /// Creates default [`JapaneseOptions`] (`SplitMode::A`, `normalize = true`, `ignore_yomigana = true`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the preferred [`SegmentationGranularity`].
    #[must_use]
    pub const fn with_granularity(mut self, granularity: SegmentationGranularity) -> Self {
        self.granularity = Some(granularity);
        self
    }

    /// Overrides the preferred [`JapaneseSplitMode`] (`A`, `B`, or `C`).
    #[must_use]
    pub const fn with_split_mode(mut self, split_mode: JapaneseSplitMode) -> Self {
        self.split_mode = Some(split_mode);
        self
    }

    /// Enables or disables Stage 1 character normalization.
    #[must_use]
    pub const fn with_normalize(mut self, normalize: bool) -> Self {
        self.normalize = normalize;
        self
    }

    /// Enables or disables bracketed yomigana masking after Kanji (`徳島(とくしま)` -> `徳島`).
    #[must_use]
    pub const fn with_ignore_yomigana(mut self, ignore_yomigana: bool) -> Self {
        self.ignore_yomigana = ignore_yomigana;
        self
    }

    /// Enables or disables [`JoinNumericPass`].
    #[must_use]
    pub const fn with_join_numeric(mut self, join_numeric: bool) -> Self {
        self.join_numeric = join_numeric;
        self
    }

    /// Enables or disables decimal normalization inside [`JoinNumericPass`].
    #[must_use]
    pub const fn with_enable_numeric_normalize(mut self, enable: bool) -> Self {
        self.enable_numeric_normalize = enable;
        self
    }

    /// Enables or disables [`JoinKatakanaOovPass`].
    #[must_use]
    pub const fn with_join_katakana_oov(mut self, join_katakana_oov: bool) -> Self {
        self.join_katakana_oov = join_katakana_oov;
        self
    }

    /// Overrides `min_katakana_oov_chars` on [`JoinKatakanaOovPass`].
    #[must_use]
    pub const fn with_min_katakana_oov_chars(mut self, min_chars: usize) -> Self {
        self.min_katakana_oov_chars = min_chars;
        self
    }

    /// Appends in-memory [`JapaneseUserEntry`] items.
    #[must_use]
    pub fn with_extra_entries<I, E>(mut self, entries: I) -> Self
    where
        I: IntoIterator<Item = E>,
        E: Into<JapaneseUserEntry>,
    {
        self.extra_entries
            .extend(entries.into_iter().map(Into::into));
        self
    }

    /// Attaches an external plain-text or CSV user lexicon file path.
    #[must_use]
    pub fn with_user_lexicon_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.user_lexicon_path = Some(path.into());
        self
    }

    /// Switches the backend to an external MeCab / UniDic / Sudachi static dictionary bundle directory.
    #[must_use]
    pub fn with_external_mecab_dic_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.external_mecab_dic_dir = Some(dir.into());
        self
    }

    /// Overrides [`SegmenterLimits`].
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Resolves the configured default [`SegmentationGranularity`].
    #[must_use]
    pub fn effective_granularity(&self) -> SegmentationGranularity {
        if let Some(mode) = self.split_mode {
            SegmentationGranularity::from(mode)
        } else {
            self.granularity
                .unwrap_or(SegmentationGranularity::MorphemeSplit)
        }
    }

    /// Returns `true` when external filesystem resources (`external_mecab_dic_dir` or `user_lexicon_path`) are configured.
    #[must_use]
    pub const fn uses_external_resources(&self) -> bool {
        self.external_mecab_dic_dir.is_some() || self.user_lexicon_path.is_some()
    }
}

enum JapaneseBackend {
    HybridJumanSudachi {
        lexicon: Arc<JapaneseLexicon>,
    },
    ExternalStatic {
        dictionary: Arc<StaticLatticeDictionary>,
        rewrite_table: Arc<JapaneseRewriteTable>,
    },
}

/// Thread-safe Japanese (`ja`) morphological segmenter supporting both the embedded
/// `JUMAN 7.0` + `Sudachi` hybrid lattice backend and external MeCab / UniDic / Sudachi
/// [`StaticLatticeDictionary`] bundles.
pub struct JapaneseSegmenter {
    backend: JapaneseBackend,
    default_granularity: SegmentationGranularity,
    normalize_enabled: bool,
    ignore_yomigana: bool,
    join_numeric: Option<JoinNumericPass>,
    join_katakana_oov: Option<JoinKatakanaOovPass>,
}

impl std::fmt::Debug for JapaneseSegmenter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let backend_name = match &self.backend {
            JapaneseBackend::HybridJumanSudachi { .. } => "HybridJumanSudachi",
            JapaneseBackend::ExternalStatic { .. } => "ExternalStatic",
        };
        f.debug_struct("JapaneseSegmenter")
            .field("backend", &backend_name)
            .field("default_granularity", &self.default_granularity)
            .field("normalize_enabled", &self.normalize_enabled)
            .field("ignore_yomigana", &self.ignore_yomigana)
            .field("join_numeric", &self.join_numeric.is_some())
            .field("join_katakana_oov", &self.join_katakana_oov.is_some())
            .finish()
    }
}

impl JapaneseSegmenter {
    /// Constructs a [`JapaneseSegmenter`] with default [`JapaneseOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled.
    pub fn new() -> Result<Self> {
        Self::with_options(JapaneseOptions::default())
    }

    /// Constructs a [`JapaneseSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// - Returns [`SpacyError::Config`] if `bundled-dicts` is disabled and neither
    ///   `external_mecab_dic_dir`, `user_lexicon_path`, nor `extra_entries` provides a lexicon.
    /// - Returns [`SpacyError`] if loading external user entries or dictionary bundles fails or
    ///   exceeds `options.limits`.
    pub fn with_options(options: JapaneseOptions) -> Result<Self> {
        let default_granularity = options.effective_granularity();
        let join_numeric = options
            .join_numeric
            .then(|| JoinNumericPass::new(options.enable_numeric_normalize));
        let join_katakana_oov = options
            .join_katakana_oov
            .then(|| JoinKatakanaOovPass::new(options.min_katakana_oov_chars));

        if let Some(ref dic_dir) = options.external_mecab_dic_dir {
            let mut dict = StaticLatticeDictionary::from_dir(dic_dir, options.limits)?;
            let mut extra_csv_lines = Vec::new();
            for entry in &options.extra_entries {
                let trimmed = entry.surface.trim();
                if !trimmed.is_empty() && !trimmed.contains(',') {
                    let lem = entry.lemma.as_deref().unwrap_or(trimmed);
                    extra_csv_lines.push(format!(
                        "{trimmed},0,0,{},{},*,*,*,*,*,{lem},*,*",
                        entry.word_cost, entry.pos_tag
                    ));
                }
            }
            if let Some(ref user_path) = options.user_lexicon_path {
                let raw_lines = load_bounded_user_lines(user_path, &options.limits)?;
                for line in raw_lines {
                    if line.contains(',') {
                        extra_csv_lines.push(line);
                    } else {
                        let parsed = parse_user_entry_line(&line)?;
                        let lem = parsed.lemma.as_deref().unwrap_or(&parsed.surface);
                        extra_csv_lines.push(format!(
                            "{},0,0,{},{},*,*,*,*,*,{lem},*,*",
                            parsed.surface, parsed.word_cost, parsed.pos_tag
                        ));
                    }
                }
            }
            if !extra_csv_lines.is_empty() {
                dict = dict.with_user_csv_str(&extra_csv_lines.join("\n"), &options.limits)?;
            }
            let rewrite_table = JapaneseLexicon::bundled(&options.limits).map_or_else(
                |_| JapaneseRewriteTable::default_sudachi(),
                |l| Arc::clone(l.rewrite_table()),
            );
            return Ok(Self {
                backend: JapaneseBackend::ExternalStatic {
                    dictionary: Arc::new(dict),
                    rewrite_table,
                },
                default_granularity,
                normalize_enabled: options.normalize,
                ignore_yomigana: options.ignore_yomigana,
                join_numeric,
                join_katakana_oov,
            });
        }

        let mut all_user_entries = options.extra_entries;
        if let Some(ref user_path) = options.user_lexicon_path {
            let lines = load_bounded_user_lines(user_path, &options.limits)?;
            for line in lines {
                all_user_entries.push(parse_user_entry_line(&line)?);
            }
        }

        let base_lexicon = match JapaneseLexicon::bundled(&options.limits) {
            Ok(bundled) => bundled,
            Err(err) => {
                if all_user_entries.is_empty() {
                    return Err(err);
                }
                Arc::new(JapaneseLexicon::empty_with_sudachi_defaults(
                    &options.limits,
                )?)
            }
        };

        let lexicon = if all_user_entries.is_empty() {
            base_lexicon
        } else {
            Arc::new(base_lexicon.with_user_entries(&all_user_entries, &options.limits)?)
        };

        Ok(Self {
            backend: JapaneseBackend::HybridJumanSudachi { lexicon },
            default_granularity,
            normalize_enabled: options.normalize,
            ignore_yomigana: options.ignore_yomigana,
            join_numeric,
            join_katakana_oov,
        })
    }

    fn rewrite_table(&self) -> &JapaneseRewriteTable {
        match &self.backend {
            JapaneseBackend::HybridJumanSudachi { lexicon } => lexicon.rewrite_table(),
            JapaneseBackend::ExternalStatic { rewrite_table, .. } => rewrite_table,
        }
    }

    fn char_table(&self) -> &CharCategoryTable {
        match &self.backend {
            JapaneseBackend::HybridJumanSudachi { lexicon } => lexicon.char_table(),
            JapaneseBackend::ExternalStatic { dictionary, .. } => {
                dictionary.oov_provider().char_table()
            }
        }
    }

    fn analyze_subchunk(
        &self,
        view: &NormalizedView<'_>,
        sub_range: Range<usize>,
        mode: JapaneseSplitMode,
        limits: &SegmenterLimits,
        out: &mut Vec<RawMorphemeSpan>,
    ) -> Result<()> {
        let sub_text = &view.as_str()[sub_range.clone()];
        if sub_text.is_empty() || sub_text.chars().all(char::is_whitespace) {
            return Ok(());
        }

        let char_table = self.char_table();
        let (lattice, mut path, enable_bottom_up) = match &self.backend {
            JapaneseBackend::HybridJumanSudachi { lexicon } => {
                let (lat, solved) = lexicon.build_and_solve_chunk(sub_text, limits)?;
                (lat, solved, true)
            }
            JapaneseBackend::ExternalStatic { dictionary, .. } => {
                let lat = dictionary.build_lattice(sub_text, limits)?;
                let solved = lat.solve(dictionary.scorer())?;
                // Enable bottom-up B/C compounding whenever the external CSV lacks explicit Split_A/Split_B columns.
                let has_explicit_splits = solved
                    .iter()
                    .any(|n| !n.split_a.is_empty() || !n.split_b.is_empty());
                (lat, solved, !has_explicit_splits)
            }
        };

        if let Some(ref num_pass) = self.join_numeric {
            path = num_pass.rewrite(sub_text, &path, Some(char_table));
        }
        if let Some(ref kata_pass) = self.join_katakana_oov {
            path =
                kata_pass.rewrite_with_lattice(sub_text, &path, Some(char_table), Some(&lattice));
        }

        let mut pieces = project_japanese_split_mode(sub_text, &path, mode, enable_bottom_up);
        for piece in &mut pieces {
            let piece_surf = sub_text.get(piece.norm_span.clone()).unwrap_or("");
            if piece.lemma.is_none() {
                piece.lemma = Some(piece_surf.into());
            }
            piece.norm_span =
                (sub_range.start + piece.norm_span.start)..(sub_range.start + piece.norm_span.end);
        }

        let projected = project_pieces_atomically(view, &pieces)?;
        out.extend(projected);
        Ok(())
    }
}

impl RawSegmenter for JapaneseSegmenter {
    fn lang_code(&self) -> &str {
        "ja"
    }

    fn default_granularity(&self) -> SegmentationGranularity {
        self.default_granularity
    }

    fn normalize<'a>(&self, input: &'a str) -> Result<NormalizedView<'a>> {
        if !self.normalize_enabled {
            return Ok(NormalizedView::identity(input));
        }
        ja_normalize_view_with_tables(
            input,
            self.ignore_yomigana,
            self.rewrite_table(),
            Some(self.char_table()),
        )
    }

    fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        for line_range in line_chunk_ranges(text) {
            let line_slice = &text[line_range.clone()];
            for rel in split_oversized_line_ranges(line_slice, DEFAULT_OVERSIZED_LINE_MAX_BYTES) {
                out.push((line_range.start + rel.start)..(line_range.start + rel.end));
            }
        }
        out
    }

    fn segment_normalized(
        &self,
        view: &NormalizedView<'_>,
        granularity: SegmentationGranularity,
        limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>> {
        let text = view.as_str();
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let mode = JapaneseSplitMode::from(granularity);
        let max_subchunk_bytes =
            (limits.max_lattice_edges_per_chunk / 16).clamp(24, DEFAULT_OVERSIZED_LINE_MAX_BYTES);

        let mut spans = Vec::new();
        for line_range in line_chunk_ranges(text) {
            let line_slice = &text[line_range.clone()];
            for rel in split_oversized_line_ranges(line_slice, max_subchunk_bytes) {
                let abs_range = (line_range.start + rel.start)..(line_range.start + rel.end);
                self.analyze_subchunk(view, abs_range, mode, limits, &mut spans)?;
            }
        }

        resolve_japanese_upos_sequence(view.original(), &mut spans);
        Ok(spans)
    }
}

// ---------------------------------------------------------------------------
// Stage 1 Monotonic Japanese Normalizer (`ja_normalize_view`)
// ---------------------------------------------------------------------------

/// Normalizes Japanese `input` using `Sudachi`'s three-stage input pipeline (`rewrite.def` 2-column
/// longest-match replacement + protected lowercase/NFKC with 50-codepoint whitespace guard,
/// prolonged sound mark collapsing, and bracketed yomigana masking after Kanji), returning a
/// zero-allocation `Cow::Borrowed` [`NormalizedView`] when `input` requires no modification.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] only if internal monotonic edit assembly fails validation.
pub fn ja_normalize_view(input: &str) -> Result<NormalizedView<'_>> {
    let rewrite = JapaneseRewriteTable::default_sudachi();
    ja_normalize_view_with_tables(input, true, &rewrite, None)
}

pub(crate) fn ja_normalize_view_with_tables<'a>(
    input: &'a str,
    ignore_yomigana: bool,
    rewrite: &JapaneseRewriteTable,
    char_table: Option<&CharCategoryTable>,
) -> Result<NormalizedView<'a>> {
    if input.is_empty()
        || !needs_japanese_normalization(input, ignore_yomigana, rewrite, char_table)
    {
        return Ok(NormalizedView::identity(input));
    }

    // Pass 1: `DefaultInputTextPlugin` (preserving `ch.is_whitespace()` verbatim, applying
    // 2-column `rewrite.def` longest match, then lowercase + `ignoreNormalizeSet` + whitespace-guarded NFKC).
    let mut atoms1: Vec<(Range<usize>, String)> = Vec::new();
    let mut cursor = 0usize;
    while cursor < input.len() {
        let Some(ch) = input[cursor..].chars().next() else {
            break;
        };
        if ch.is_whitespace() {
            let end = cursor + ch.len_utf8();
            atoms1.push((cursor..end, String::from(&input[cursor..end])));
            cursor = end;
            continue;
        }
        if let Some((step, repl)) = rewrite.longest_replace_at(input, cursor) {
            let end = cursor + step;
            atoms1.push((cursor..end, String::from(repl)));
            cursor = end;
            continue;
        }

        let end = cursor + ch.len_utf8();
        let lower = simple_lowercase_char(ch);
        let mapped = if rewrite.is_ignored_normalize(lower) {
            String::from(lower)
        } else if let Some(nfkc) = nfkc_single_char_guarded(lower) {
            String::from(nfkc)
        } else {
            String::from(lower)
        };
        atoms1.push((cursor..end, mapped));
        cursor = end;
    }

    // Pass 2: `ProlongedSoundMarkInputTextPlugin` (collapse >= 2 consecutive prolonged sound marks to `"ー"`).
    let mut atoms2: Vec<(Range<usize>, String)> = Vec::with_capacity(atoms1.len());
    let mut idx = 0usize;
    while idx < atoms1.len() {
        if is_prolonged_mark_atom(&atoms1[idx].1) {
            let start_orig = atoms1[idx].0.start;
            let mut run_end = idx + 1;
            while run_end < atoms1.len() && is_prolonged_mark_atom(&atoms1[run_end].1) {
                run_end += 1;
            }
            if run_end - idx >= 2 {
                let end_orig = atoms1[run_end - 1].0.end;
                atoms2.push((start_orig..end_orig, String::from("ー")));
            } else {
                atoms2.push(atoms1[idx].clone());
            }
            idx = run_end;
        } else {
            atoms2.push(atoms1[idx].clone());
            idx += 1;
        }
    }

    // Pass 3: `IgnoreYomiganaPlugin` (mask `(1..=4 Hiragana/Katakana)` immediately following a `KANJI`).
    let atoms3 = if ignore_yomigana {
        apply_yomigana_masking(atoms2, char_table)
    } else {
        atoms2
    };

    let mut normalized = String::with_capacity(input.len());
    let mut edits = Vec::with_capacity(atoms3.len());
    for (orig_range, piece) in atoms3 {
        let norm_start = normalized.len();
        normalized.push_str(&piece);
        let norm_end = normalized.len();
        edits.push(EditSegment::new(orig_range, norm_start..norm_end));
    }

    NormalizedView::from_edits(input, normalized, edits)
}

fn needs_japanese_normalization(
    input: &str,
    ignore_yomigana: bool,
    rewrite: &JapaneseRewriteTable,
    char_table: Option<&CharCategoryTable>,
) -> bool {
    let mut prev_was_prolonged = false;
    let mut prev_was_kanji = false;

    for (byte_idx, ch) in input.char_indices() {
        if ch.is_whitespace() {
            prev_was_prolonged = false;
            prev_was_kanji = false;
            continue;
        }
        if rewrite.longest_replace_at(input, byte_idx).is_some() {
            return true;
        }
        let lower = simple_lowercase_char(ch);
        if lower != ch {
            return true;
        }
        if !rewrite.is_ignored_normalize(lower) && nfkc_single_char_guarded(lower).is_some() {
            return true;
        }

        let cur_prolonged = is_prolonged_sound_char(ch);
        if prev_was_prolonged && cur_prolonged {
            return true;
        }
        if ignore_yomigana
            && prev_was_kanji
            && is_yomigana_open_bracket(ch)
            && has_valid_yomigana_tail(&input[byte_idx + ch.len_utf8()..], char_table)
        {
            return true;
        }

        prev_was_prolonged = cur_prolonged;
        prev_was_kanji = is_kanji_for_yomigana(ch, char_table);
    }
    false
}

fn apply_yomigana_masking(
    atoms: Vec<(Range<usize>, String)>,
    char_table: Option<&CharCategoryTable>,
) -> Vec<(Range<usize>, String)> {
    let mut out: Vec<(Range<usize>, String)> = Vec::with_capacity(atoms.len());
    let mut i = 0usize;
    while i < atoms.len() {
        let ends_with_kanji = atoms[i]
            .1
            .chars()
            .next_back()
            .is_some_and(|ch| is_kanji_for_yomigana(ch, char_table));
        if ends_with_kanji && i + 3 <= atoms.len() && is_open_bracket_atom(&atoms[i + 1].1) {
            let mut kana_chars = 0usize;
            let mut scan = i + 2;
            let mut matched_close: Option<usize> = None;
            while scan < atoms.len() {
                if kana_chars >= 1 && is_close_bracket_atom(&atoms[scan].1) {
                    matched_close = Some(scan);
                    break;
                }
                let atom_str = &atoms[scan].1;
                let atom_len = atom_str.chars().count();
                if atom_len > 0
                    && kana_chars + atom_len <= MAX_YOMIGANA_KANA_CHARS
                    && atom_str
                        .chars()
                        .all(|c| is_kana_for_yomigana(c, char_table))
                {
                    kana_chars += atom_len;
                    scan += 1;
                } else {
                    break;
                }
            }
            if let Some(close_idx) = matched_close {
                let merged_orig = atoms[i].0.start..atoms[close_idx].0.end;
                out.push((merged_orig, atoms[i].1.clone()));
                i = close_idx + 1;
                continue;
            }
        }
        out.push(atoms[i].clone());
        i += 1;
    }
    out
}

fn has_valid_yomigana_tail(after_open: &str, char_table: Option<&CharCategoryTable>) -> bool {
    let mut kana_count = 0usize;
    for ch in after_open.chars() {
        if kana_count >= 1 && is_yomigana_close_bracket(ch) {
            return true;
        }
        if kana_count < MAX_YOMIGANA_KANA_CHARS && is_kana_for_yomigana(ch, char_table) {
            kana_count += 1;
        } else {
            return false;
        }
    }
    false
}

const fn is_prolonged_sound_char(ch: char) -> bool {
    matches!(ch, 'ー' | '-' | '⁓' | '〜' | '〰')
}

fn is_prolonged_mark_atom(s: &str) -> bool {
    let mut it = s.chars();
    matches!((it.next(), it.next()), (Some(c), None) if is_prolonged_sound_char(c))
}

const fn is_yomigana_open_bracket(ch: char) -> bool {
    matches!(ch, '(' | '（')
}

const fn is_yomigana_close_bracket(ch: char) -> bool {
    matches!(ch, ')' | '）')
}

fn is_open_bracket_atom(s: &str) -> bool {
    matches!(s, "(" | "（")
}

fn is_close_bracket_atom(s: &str) -> bool {
    matches!(s, ")" | "）")
}

fn is_kanji_for_yomigana(ch: char, char_table: Option<&CharCategoryTable>) -> bool {
    if let Some(table) = char_table
        && let Some(kanji_id) = table.category_id("KANJI")
    {
        return table.classify(ch).has_category(kanji_id);
    }
    matches!(
        ch,
        '\u{3005}'
            | '\u{3007}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2CEAF}'
    )
}

fn is_kana_for_yomigana(ch: char, char_table: Option<&CharCategoryTable>) -> bool {
    if let Some(table) = char_table {
        let hira = table.category_id("HIRAGANA");
        let kata = table.category_id("KATAKANA");
        let info = table.classify(ch);
        if hira.is_some_and(|id| info.has_category(id))
            || kata.is_some_and(|id| info.has_category(id))
        {
            return true;
        }
    }
    matches!(
        ch,
        '\u{3041}'..='\u{309F}'
            | '\u{30A1}'..='\u{30FA}'
            | '\u{30FC}'..='\u{30FF}'
            | '\u{FF66}'..='\u{FF9F}'
    )
}

fn load_bounded_user_lines(path: &Path, limits: &SegmenterLimits) -> Result<Vec<String>> {
    let loader = BoundedResourceLoader::new(*limits);
    let raw = loader.read_file_bytes(path)?;
    let text = std::str::from_utf8(&raw).map_err(|e| {
        SpacyError::InvalidInput(format!(
            "{}: invalid UTF-8 in Japanese user lexicon ({e})",
            path.display()
        ))
    })?;
    let mut lines = Vec::new();
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let next_count = lines.len() + 1;
        limits.validate_entry_count(next_count)?;
        lines.push(String::from(trimmed));
    }
    Ok(lines)
}

fn parse_user_entry_line(line: &str) -> Result<JapaneseUserEntry> {
    let cols: Vec<&str> = line.split('\t').map(str::trim).collect();
    let surface = cols.first().copied().unwrap_or("");
    if surface.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "Japanese user lexicon line has empty surface",
        )));
    }
    let mut entry = JapaneseUserEntry::noun(surface);
    if let Some(&tag) = cols.get(1)
        && !tag.is_empty()
    {
        entry = entry.with_pos_tag(tag);
    }
    if let Some(&lem) = cols.get(2)
        && !lem.is_empty()
    {
        entry = entry.with_lemma(lem);
    }
    if let Some(&cost_raw) = cols.get(3)
        && !cost_raw.is_empty()
    {
        let cost: i32 = cost_raw.parse().map_err(|_| {
            SpacyError::InvalidInput(format!(
                "invalid integer cost '{cost_raw}' in Japanese user lexicon line '{line}'"
            ))
        })?;
        entry = entry.with_word_cost(cost);
    }
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use spacy_core::parts_of_speech::Pos;

    use super::*;
    #[cfg(feature = "bundled-dicts")]
    use crate::engines::run_segmentation_pipeline;

    #[test]
    fn ja_stop_words_and_tag_map_match_spacy_counts_and_sort_order() {
        assert_eq!(JA_STOP_WORDS.len(), 154);
        for pair in JA_STOP_WORDS.windows(2) {
            assert!(
                pair[0] < pair[1],
                "JA_STOP_WORDS must be strictly sorted: '{}' >= '{}'",
                pair[0],
                pair[1]
            );
        }
        assert!(JA_STOP_WORDS.binary_search(&"一").is_ok());
        assert!(JA_STOP_WORDS.binary_search(&"です").is_ok());

        assert_eq!(JA_TAG_MAP.len(), 54);
        for pair in JA_TAG_MAP.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "JA_TAG_MAP must be strictly sorted: '{}' >= '{}'",
                pair[0].0,
                pair[1].0
            );
        }

        // Orth + bigram resolution checks (`Pos::Space` invariant preserved on `\u{3000}`).
        assert_eq!(resolve_japanese_pos("　", "空白", None), (Pos::Space, None));
        assert_eq!(
            resolve_japanese_pos("この", "連体詞", None),
            (Pos::Det, None)
        );
        assert_eq!(
            resolve_japanese_pos("こんな", "連体詞", None),
            (Pos::Pron, None)
        );
        assert_eq!(
            resolve_japanese_pos("勉強", "名詞-普通名詞-サ変可能", Some("動詞-非自立可能")),
            (Pos::Verb, Some(Pos::Aux))
        );
    }

    #[test]
    fn ja_normalize_view_preserves_identity_fast_path_and_blocks_whitespace_expansions() {
        let unmodified = "東京タワー\u{3000}の近くに住んでいます。";
        let view = ja_normalize_view(unmodified).unwrap();
        assert!(!view.is_modified());
        assert_eq!(view.as_str(), unmodified);

        // NFKC whitespace-expanding characters (`U+00A8`, `U+FFE3`, `U+FDFA`) must never inject spaces.
        let guarded = ja_normalize_view("A¨B￣CﷺD").unwrap();
        assert!(!guarded.as_str().chars().any(char::is_whitespace));
        assert_eq!(guarded.as_str(), "a¨b￣cﷺd");

        // Prolonged sound marks and bracketed yomigana after Kanji.
        let prolonged = ja_normalize_view("エーービ〜〜〜シ〰〰").unwrap();
        assert_eq!(prolonged.as_str(), "エービーシー");

        let yomigana = ja_normalize_view("徳島（とくしま）に行(い)く").unwrap();
        assert_eq!(yomigana.as_str(), "徳島に行く");
        assert_eq!(yomigana.project_to_original(0..6).unwrap(), 0..24);
        assert_eq!(yomigana.project_to_original(9..15).unwrap(), 27..38);
    }

    #[test]
    fn ja_like_num_recognizes_arabic_fullwidth_and_kanji_numerals_without_false_positives() {
        for valid in [
            "0",
            "42",
            "1,000",
            "１，２３４．５",
            "-3.14",
            "1/2",
            "３／４",
            "零",
            "〇",
            "一",
            "二千二十六",
            "百二十三万四千五百六十七",
            "100万",
            "一億五千万",
            "壱萬",
        ] {
            assert!(
                ja_like_num(valid),
                "expected ja_like_num({valid:?}) == true"
            );
        }
        for invalid in ["", ".", ",", "+", "100円", "二千二十六年", "東京", "一つ"] {
            assert!(
                !ja_like_num(invalid),
                "expected ja_like_num({invalid:?}) == false"
            );
        }
    }

    #[cfg(feature = "bundled-dicts")]
    #[test]
    fn bundled_japanese_segmenter_matches_spacy_ja_tokens_tags_upos_and_split_modes() {
        let seg = JapaneseSegmenter::new().unwrap();
        let limits = SegmenterLimits::default();

        type JaParityCase = (
            &'static str,
            &'static [&'static str],
            &'static [&'static str],
            &'static [Pos],
        );
        let cases: &[JaParityCase] = &[
            (
                "日本語だよ",
                &["日本", "語", "だ", "よ"],
                &[
                    "名詞-固有名詞-地名-国",
                    "名詞-普通名詞-一般",
                    "助動詞",
                    "助詞-終助詞",
                ],
                &[Pos::Propn, Pos::Noun, Pos::Aux, Pos::Part],
            ),
            (
                "東京タワーの近くに住んでいます。",
                &[
                    "東京",
                    "タワー",
                    "の",
                    "近く",
                    "に",
                    "住ん",
                    "で",
                    "い",
                    "ます",
                    "。",
                ],
                &[
                    "名詞-固有名詞-地名-一般",
                    "名詞-普通名詞-一般",
                    "助詞-格助詞",
                    "名詞-普通名詞-副詞可能",
                    "助詞-格助詞",
                    "動詞-一般",
                    "助詞-接続助詞",
                    "動詞-非自立可能",
                    "助動詞",
                    "補助記号-句点",
                ],
                &[
                    Pos::Propn,
                    Pos::Noun,
                    Pos::Adp,
                    Pos::Noun,
                    Pos::Adp,
                    Pos::Verb,
                    Pos::Sconj,
                    Pos::Aux,
                    Pos::Aux,
                    Pos::Punct,
                ],
            ),
            (
                "吾輩は猫である。",
                &["吾輩", "は", "猫", "で", "ある", "。"],
                &[
                    "代名詞",
                    "助詞-係助詞",
                    "名詞-普通名詞-一般",
                    "助動詞",
                    "動詞-非自立可能",
                    "補助記号-句点",
                ],
                &[
                    Pos::Pron,
                    Pos::Adp,
                    Pos::Noun,
                    Pos::Aux,
                    Pos::Aux,
                    Pos::Punct,
                ],
            ),
            (
                "月に代わって、お仕置きよ!",
                &["月", "に", "代わっ", "て", "、", "お", "仕置き", "よ", "!"],
                &[
                    "名詞-普通名詞-助数詞可能",
                    "助詞-格助詞",
                    "動詞-一般",
                    "助詞-接続助詞",
                    "補助記号-読点",
                    "接頭辞",
                    "名詞-普通名詞-サ変可能",
                    "助詞-終助詞",
                    "補助記号-句点",
                ],
                &[
                    Pos::Noun,
                    Pos::Adp,
                    Pos::Verb,
                    Pos::Sconj,
                    Pos::Punct,
                    Pos::Noun,
                    Pos::Noun,
                    Pos::Part,
                    Pos::Punct,
                ],
            ),
            (
                "すもももももももものうち",
                &["すもも", "も", "もも", "も", "もも", "の", "うち"],
                &[
                    "名詞-普通名詞-一般",
                    "助詞-係助詞",
                    "名詞-普通名詞-一般",
                    "助詞-係助詞",
                    "名詞-普通名詞-一般",
                    "助詞-格助詞",
                    "名詞-普通名詞-副詞可能",
                ],
                &[
                    Pos::Noun,
                    Pos::Adp,
                    Pos::Noun,
                    Pos::Adp,
                    Pos::Noun,
                    Pos::Adp,
                    Pos::Noun,
                ],
            ),
        ];

        for &(text, exp_toks, exp_tags, exp_pos) in cases {
            let spans = run_segmentation_pipeline(
                &seg,
                text,
                SegmentationGranularity::MorphemeSplit,
                &limits,
            )
            .unwrap();
            let got_toks: Vec<&str> = spans.iter().map(|s| &text[s.orig_span.clone()]).collect();
            let got_tags: Vec<&str> = spans
                .iter()
                .map(|s| s.tag.as_deref().unwrap_or(""))
                .collect();
            let got_pos: Vec<Pos> = spans.iter().map(|s| s.upos.unwrap_or(Pos::X)).collect();
            assert_eq!(got_toks, exp_toks, "tokens mismatch for {text}");
            assert_eq!(got_tags, exp_tags, "tags mismatch for {text}");
            assert_eq!(got_pos, exp_pos, "UPOS mismatch for {text}");
        }

        // SplitMode A / B / C lengths matching `test_ja_tokenizer_split_modes`.
        for (compound, len_a, len_b, len_c) in [
            ("選挙管理委員会", 4, 3, 1),
            ("客室乗務員", 3, 2, 1),
            ("労働者協同組合", 4, 3, 1),
            ("機能性食品", 3, 2, 1),
        ] {
            let sa = run_segmentation_pipeline(
                &seg,
                compound,
                SegmentationGranularity::MorphemeSplit,
                &limits,
            )
            .unwrap();
            let sb = run_segmentation_pipeline(
                &seg,
                compound,
                SegmentationGranularity::CliticSplit,
                &limits,
            )
            .unwrap();
            let sc = run_segmentation_pipeline(
                &seg,
                compound,
                SegmentationGranularity::WordWithMorph,
                &limits,
            )
            .unwrap();
            assert_eq!(sa.len(), len_a, "SplitMode::A mismatch on {compound}");
            assert_eq!(sb.len(), len_b, "SplitMode::B mismatch on {compound}");
            assert_eq!(sc.len(), len_c, "SplitMode::C mismatch on {compound}");
            assert_eq!(sc[0].sub_morphemes.len(), len_a);
        }
    }
}
