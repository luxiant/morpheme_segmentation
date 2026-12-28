//! Korean (`ko`) dual-backend morphological segmenter (`KoreanSegmenter`, `KoreanOptions`).
//!
//! Combines `Open Korean Text` (`Apache-2.0`) monotonic colloquial normalization, priority
//! script/entity chunking, fixed-point `i64` [`HeuristicProfileScorer`] dynamic programming,
//! and three-tier [`SegmentationGranularity`] projection with an optional external `mecab-ko`
//! [`StaticLatticeDictionary`] + [`StaticMatrixScorer`](crate::engines::morph_lattice::StaticMatrixScorer) backend.

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::{Result, SpacyError};

use crate::chunk::line_chunk_ranges;
use crate::engines::morph_lattice::{
    DEFAULT_OVERSIZED_LINE_MAX_BYTES, HeuristicProfileScorer, LatticeCandidateProvider,
    LatticeNode, OktPos, PosSequenceAutomaton, ProfileCandidateToken, ProjectedPiece,
    StaticLatticeDictionary, project_pieces_atomically, split_oversized_line_ranges,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::d::ko_lex::{
    KoreanLexicon, compose_hangul, decompose_hangul, is_extended_korean, is_hangul_compat_jamo,
    is_hangul_syllable, is_valid_coda_entry, okt_pos_tag_str,
};
use crate::lexicon::BoundedResourceLoader;
use crate::limits::SegmenterLimits;
use crate::norm::{EditSegment, NormalizedView};
use crate::span::{RawMorphemeSpan, RawSubMorpheme};

// DD:DQ-83 — Keep KoreanLexicon, KoreanTypoMap, and predicate conjugation expansion internal while exporting Hangul Jamo and Korean segmenter symbols.
pub use crate::langs::d::ko_lex::{
    DOUBLE_CODAS, HANGUL_CODAS, HANGUL_ONSETS, HANGUL_VOWELS, HangulChar, KO_STOP_WORDS,
    KO_TAG_MAP, has_coda, ko_like_num, ko_tag_to_pos, split_double_coda,
};

// DD:F-2 — Guarantee lock-free Send + Sync concurrency across shared Korean lexicons and automata.
// DD:F-3 — Preserve original whitespace and UTF-8 character boundaries across colloquial normalization and contractions.
// DD:F-4 — Use deterministic BTreeMap tables and fixed-point i64 DP scoring without floating-point drift.
// DD:DQ-8 — Default Korean segmentation granularity to MorphemeSplit while supporting CliticSplit and WordWithMorph.
// DD:DQ-10 — Use Cow::Borrowed NormalizedView fast path when colloquial normalization leaves text unchanged.
// DD:DQ-11 — Enforce SegmenterLimits across oversized line splitting, user lexicons, and external mecab-ko bundles.
// DD:DQ-68 — Activate Korean (ko) under Archetype D while keeping Japanese (ja) deferred under O-4.
// DD:DQ-69 — Override chunk_ranges with line_chunk_ranges + oversized line splitting and atomic UTF-8 reverse projection.
// DD:DQ-70 — Implement Okt monotonic normalizer, priority chunker, conjugation/stemmer, and Option 3-A 3-tier granularity.
// DD:DQ-72 — Support external mecab-ko static dictionary bundles via BoundedResourceLoader with left-space-penalty-factor.
// DD:DQ-73 — Populate fine-grained tag, Universal POS, lemma, and Token._.morphemes sub-spans across all Korean tokens.

const CODA_N_EXCEPTIONS: &[char] = &[
    '은', '는', '운', '인', '텐', '근', '른', '픈', '닌', '든', '던',
];

const KNOWN_BARE_URL_TLDS: &[&str] = &[
    "ai", "app", "co", "com", "de", "dev", "edu", "gov", "io", "jp", "kr", "me", "net", "org",
    "tv", "uk",
];

const NUMBER_SCALE_CHARS: &[char] = &['천', '만', '억', '조'];

const NUMBER_UNIT_SUFFIXES: &[&str] = &[
    "시간", "달러", "위안", "유로", "%", "원", "옌", "엔", "등", "년", "월", "일", "회", "시",
    "분", "초",
];

/// Configuration options for [`KoreanSegmenter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KoreanOptions {
    /// Optional override for output [`SegmentationGranularity`] (defaults to [`SegmentationGranularity::MorphemeSplit`]).
    pub granularity: Option<SegmentationGranularity>,
    /// Enables `Open Korean Text` colloquial/typo/coda-`ㄴ` Stage 1 normalization (`true` by default).
    pub normalize: bool,
    /// Additional in-memory user noun headwords merged into the Korean noun lexicon.
    pub extra_nouns: Vec<String>,
    /// Optional plain-text file containing one user noun per line (`is_serializable() == false`).
    pub user_lexicon_path: Option<PathBuf>,
    /// Optional external `mecab-ko` static dictionary directory (`char.def`, `unk.def`, `matrix.def`/`matrix.bin`, `dicrc`, `*.csv`).
    pub external_mecab_dic_dir: Option<PathBuf>,
    /// Defensive execution and resource bounds.
    pub limits: SegmenterLimits,
}

impl Default for KoreanOptions {
    fn default() -> Self {
        Self {
            granularity: None,
            normalize: true,
            extra_nouns: Vec::new(),
            user_lexicon_path: None,
            external_mecab_dic_dir: None,
            limits: SegmenterLimits::default(),
        }
    }
}

impl KoreanOptions {
    /// Creates default [`KoreanOptions`] (`MorphemeSplit`, `normalize = true`).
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

    /// Enables or disables colloquial Stage 1 Korean normalization.
    #[must_use]
    pub const fn with_normalize(mut self, normalize: bool) -> Self {
        self.normalize = normalize;
        self
    }

    /// Appends in-memory user nouns to the Korean noun lexicon.
    #[must_use]
    pub fn with_extra_nouns<I, S>(mut self, nouns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.extra_nouns.extend(nouns.into_iter().map(Into::into));
        self
    }

    /// Attaches an external plain-text user noun lexicon file path.
    #[must_use]
    pub fn with_user_lexicon_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.user_lexicon_path = Some(path.into());
        self
    }

    /// Switches the backend to an external `mecab-ko` static dictionary bundle directory.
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

    /// Returns `true` when external filesystem resources (`external_mecab_dic_dir` or `user_lexicon_path`) are configured.
    #[must_use]
    pub const fn uses_external_resources(&self) -> bool {
        self.external_mecab_dic_dir.is_some() || self.user_lexicon_path.is_some()
    }
}

enum KoreanBackend {
    Okt {
        lexicon: Arc<KoreanLexicon>,
        automaton: PosSequenceAutomaton,
        scorer: HeuristicProfileScorer,
    },
    MecabKo {
        dictionary: Arc<StaticLatticeDictionary>,
        norm_lexicon: Option<Arc<KoreanLexicon>>,
    },
}

/// Thread-safe Korean (`ko`) morphological segmenter supporting both the embedded
/// `Open Korean Text` (`Apache-2.0`) profile-DP backend and external `mecab-ko` static
/// dictionary bundles.
pub struct KoreanSegmenter {
    backend: KoreanBackend,
    default_granularity: SegmentationGranularity,
    normalize_enabled: bool,
}

impl std::fmt::Debug for KoreanSegmenter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let backend_name = match &self.backend {
            KoreanBackend::Okt { .. } => "Okt",
            KoreanBackend::MecabKo { .. } => "MecabKo",
        };
        f.debug_struct("KoreanSegmenter")
            .field("backend", &backend_name)
            .field("default_granularity", &self.default_granularity)
            .field("normalize_enabled", &self.normalize_enabled)
            .finish()
    }
}

impl KoreanSegmenter {
    /// Constructs a [`KoreanSegmenter`] with default [`KoreanOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled.
    pub fn new() -> Result<Self> {
        Self::with_options(KoreanOptions::default())
    }

    /// Constructs a [`KoreanSegmenter`] configured by `options`.
    ///
    /// # Errors
    ///
    /// - Returns [`SpacyError::Config`] if `bundled-dicts` is disabled and neither
    ///   `external_mecab_dic_dir`, `user_lexicon_path`, nor `extra_nouns` provides a lexicon.
    /// - Returns [`SpacyError`] if loading an external user lexicon or `mecab-ko` directory fails
    ///   or exceeds `options.limits`.
    pub fn with_options(options: KoreanOptions) -> Result<Self> {
        let default_granularity = options
            .granularity
            .unwrap_or(SegmentationGranularity::MorphemeSplit);

        if let Some(ref dic_dir) = options.external_mecab_dic_dir {
            let mut dict = StaticLatticeDictionary::from_dir(dic_dir, options.limits)?;
            let mut extra_csv_lines = Vec::new();
            for noun in &options.extra_nouns {
                let trimmed = noun.trim();
                if !trimmed.is_empty() && !trimmed.contains(',') {
                    extra_csv_lines.push(format!("{trimmed},0,0,0,NNG,*,*,*,*,*,*,*"));
                }
            }
            if let Some(ref user_path) = options.user_lexicon_path {
                let words = load_plain_word_lines(user_path, &options.limits)?;
                for w in words.iter() {
                    if !w.contains(',') {
                        extra_csv_lines.push(format!("{w},0,0,0,NNG,*,*,*,*,*,*,*"));
                    } else {
                        extra_csv_lines.push(w.to_string());
                    }
                }
            }
            if !extra_csv_lines.is_empty() {
                dict = dict.with_user_csv_str(&extra_csv_lines.join("\n"), &options.limits)?;
            }
            let norm_lexicon = KoreanLexicon::bundled(&options.limits).ok();
            return Ok(Self {
                backend: KoreanBackend::MecabKo {
                    dictionary: Arc::new(dict),
                    norm_lexicon,
                },
                default_granularity,
                normalize_enabled: options.normalize,
            });
        }

        let has_custom_nouns =
            !options.extra_nouns.is_empty() || options.user_lexicon_path.is_some();

        let lexicon = match KoreanLexicon::bundled(&options.limits) {
            Ok(base_arc) => {
                if !has_custom_nouns {
                    base_arc
                } else {
                    let mut cloned = (*base_arc).clone();
                    cloned.extend_nouns(&options.extra_nouns, &options.limits)?;
                    if let Some(ref user_path) = options.user_lexicon_path {
                        let file_words = load_plain_word_lines(user_path, &options.limits)?;
                        cloned.extend_nouns(file_words.iter(), &options.limits)?;
                    }
                    Arc::new(cloned)
                }
            }
            Err(err) => {
                if !has_custom_nouns {
                    return Err(err);
                }
                let mut custom = if let Some(ref user_path) = options.user_lexicon_path {
                    let raw =
                        BoundedResourceLoader::new(options.limits).read_file_bytes(user_path)?;
                    let text = std::str::from_utf8(&raw).map_err(|e| {
                        SpacyError::InvalidInput(format!(
                            "{}: invalid UTF-8 in Korean user lexicon ({e})",
                            user_path.display()
                        ))
                    })?;
                    KoreanLexicon::from_serialized_sections(text, &options.limits)?
                } else {
                    KoreanLexicon::empty()
                };
                custom.extend_nouns(&options.extra_nouns, &options.limits)?;
                Arc::new(custom)
            }
        };

        Ok(Self {
            backend: KoreanBackend::Okt {
                lexicon,
                automaton: PosSequenceAutomaton::default_okt(),
                scorer: HeuristicProfileScorer::default(),
            },
            default_granularity,
            normalize_enabled: options.normalize,
        })
    }
}

fn load_plain_word_lines(path: &Path, limits: &SegmenterLimits) -> Result<Arc<[Box<str>]>> {
    let loader = BoundedResourceLoader::new(*limits);
    loader.read_lines_from_file(path)
}

impl RawSegmenter for KoreanSegmenter {
    fn lang_code(&self) -> &str {
        "ko"
    }

    fn default_granularity(&self) -> SegmentationGranularity {
        self.default_granularity
    }

    fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
        let lines = line_chunk_ranges(text);
        let mut out = Vec::with_capacity(lines.len());
        for range in lines {
            let slice = &text[range.clone()];
            if slice.len() > DEFAULT_OVERSIZED_LINE_MAX_BYTES {
                for sub in split_oversized_line_ranges(slice, DEFAULT_OVERSIZED_LINE_MAX_BYTES) {
                    out.push((range.start + sub.start)..(range.start + sub.end));
                }
            } else {
                out.push(range);
            }
        }
        out
    }

    fn normalize<'a>(&self, chunk: &'a str) -> Result<NormalizedView<'a>> {
        if !self.normalize_enabled {
            return Ok(NormalizedView::identity(chunk));
        }
        match &self.backend {
            KoreanBackend::Okt {
                lexicon,
                automaton,
                scorer,
            } => ko_normalize_view_with_context(chunk, lexicon, automaton, scorer),
            KoreanBackend::MecabKo {
                norm_lexicon: Some(lexicon),
                ..
            } => {
                let automaton = PosSequenceAutomaton::default_okt();
                let scorer = HeuristicProfileScorer::default();
                ko_normalize_view_with_context(chunk, lexicon, &automaton, &scorer)
            }
            KoreanBackend::MecabKo {
                norm_lexicon: None, ..
            } => Ok(NormalizedView::identity(chunk)),
        }
    }

    fn segment_normalized(
        &self,
        view: &NormalizedView<'_>,
        granularity: SegmentationGranularity,
        limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>> {
        match &self.backend {
            KoreanBackend::Okt {
                lexicon,
                automaton,
                scorer,
            } => segment_okt_view(view, lexicon, automaton, scorer, granularity, limits),
            KoreanBackend::MecabKo { dictionary, .. } => {
                segment_mecab_ko_view(view, dictionary, granularity, limits)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Monotonic Korean Normalizer (`KoreanNormalizer.scala` + `NormalizedView`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct TrackedChar {
    ch: char,
    orig_start: usize,
    orig_end: usize,
}

/// Applies `Open Korean Text` colloquial normalization over `text` without altering whitespace,
/// returning a `Cow::Borrowed` [`NormalizedView::identity`] when `text` is unchanged.
///
/// # Errors
///
/// Returns [`SpacyError`] if loading the bundled Korean lexicon fails or edit alignment fails.
pub fn ko_normalize_view<'a>(
    text: &'a str,
    limits: &SegmenterLimits,
) -> Result<NormalizedView<'a>> {
    let lexicon = KoreanLexicon::bundled(limits)?;
    let automaton = PosSequenceAutomaton::default_okt();
    let scorer = HeuristicProfileScorer::default();
    ko_normalize_view_with_context(text, &lexicon, &automaton, &scorer)
}

fn ko_normalize_view_with_context<'a>(
    text: &'a str,
    lexicon: &KoreanLexicon,
    automaton: &PosSequenceAutomaton,
    scorer: &HeuristicProfileScorer,
) -> Result<NormalizedView<'a>> {
    if !text.chars().any(is_extended_korean) {
        return Ok(NormalizedView::identity(text));
    }

    let mut any_modified = false;
    let mut normalized = String::with_capacity(text.len());
    let mut edits: Vec<EditSegment> = Vec::new();
    let mut cursor = 0usize;

    let bytes = text.as_bytes();
    while cursor < bytes.len() {
        let Some(ch) = text[cursor..].chars().next() else {
            break;
        };
        if !is_extended_korean(ch) {
            let non_start = cursor;
            cursor += ch.len_utf8();
            while cursor < bytes.len() {
                let Some(nc) = text[cursor..].chars().next() else {
                    break;
                };
                if is_extended_korean(nc) {
                    break;
                }
                cursor += nc.len_utf8();
            }
            let slice = &text[non_start..cursor];
            let norm_start = normalized.len();
            normalized.push_str(slice);
            edits.push(EditSegment::new(
                non_start..cursor,
                norm_start..normalized.len(),
            ));
            continue;
        }

        let run_start = cursor;
        cursor += ch.len_utf8();
        while cursor < bytes.len() {
            let Some(nc) = text[cursor..].chars().next() else {
                break;
            };
            if !is_extended_korean(nc) {
                break;
            }
            cursor += nc.len_utf8();
        }
        let run_slice = &text[run_start..cursor];
        let mut tracked: Vec<TrackedChar> = run_slice
            .char_indices()
            .map(|(rel, c)| TrackedChar {
                ch: c,
                orig_start: run_start + rel,
                orig_end: run_start + rel + c.len_utf8(),
            })
            .collect();

        normalize_korean_run(&mut tracked, lexicon, automaton, scorer);

        let norm_run: String = tracked.iter().map(|t| t.ch).collect();
        if norm_run != run_slice {
            any_modified = true;
        }
        append_tracked_edits(&tracked, &mut normalized, &mut edits);
    }

    if !any_modified {
        return Ok(NormalizedView::identity(text));
    }

    NormalizedView::from_edits(text, normalized, edits)
}

fn append_tracked_edits(
    tracked: &[TrackedChar],
    normalized: &mut String,
    edits: &mut Vec<EditSegment>,
) {
    let mut i = 0usize;
    while i < tracked.len() {
        let orig_s = tracked[i].orig_start;
        let orig_e = tracked[i].orig_end;
        let norm_s = normalized.len();
        normalized.push(tracked[i].ch);
        i += 1;
        while i < tracked.len() && tracked[i].orig_start == orig_s && tracked[i].orig_end == orig_e
        {
            normalized.push(tracked[i].ch);
            i += 1;
        }
        let norm_e = normalized.len();
        edits.push(EditSegment::new(orig_s..orig_e, norm_s..norm_e));
    }
}

fn normalize_korean_run(
    items: &mut Vec<TrackedChar>,
    lexicon: &KoreanLexicon,
    automaton: &PosSequenceAutomaton,
    scorer: &HeuristicProfileScorer,
) {
    // 1. Emotion-attached ending restoration: `([가-힣]+)(ㅋ+|ㅎ+|[ㅠㅜ]+)`
    normalize_emotion_endings(items, lexicon);
    // 2. 4+ single-char or `[ㅠㅜ]` repetition truncation (`.take(3)` -> 3 chars)
    truncate_single_and_crying_repeats(items);
    // 3. 2-char 3+ repetition truncation (`.take(4)` -> 4 chars)
    truncate_two_char_repeats(items);
    // 4. Noun + `ㄴ` coda copula restoration (`오노딘가 -> 오노디인가`)
    normalize_coda_n(items, lexicon, automaton, scorer);
    // 5. Sliding typo dictionary replacement (`typos.txt`, 307 pairs, longest keys first)
    apply_typo_corrections(items, lexicon);
}

const fn is_crying_vowel(ch: char) -> bool {
    matches!(ch, 'ㅠ' | 'ㅜ')
}

fn match_emotion_run(items: &[TrackedChar], start: usize) -> usize {
    if start >= items.len() {
        return start;
    }
    let first = items[start].ch;
    if first == 'ㅋ' || first == 'ㅎ' {
        let mut end = start + 1;
        while end < items.len() && items[end].ch == first {
            end += 1;
        }
        end
    } else if is_crying_vowel(first) {
        let mut end = start + 1;
        while end < items.len() && is_crying_vowel(items[end].ch) {
            end += 1;
        }
        end
    } else {
        start
    }
}

fn normalize_emotion_endings(items: &mut Vec<TrackedChar>, lexicon: &KoreanLexicon) {
    let mut idx = 0usize;
    while idx < items.len() {
        if !is_hangul_syllable(items[idx].ch) {
            idx += 1;
            continue;
        }
        let syl_start = idx;
        let mut syl_end = idx + 1;
        while syl_end < items.len() && is_hangul_syllable(items[syl_end].ch) {
            syl_end += 1;
        }
        let emo_end = match_emotion_run(items, syl_end);
        if emo_end == syl_end {
            idx = syl_end;
            continue;
        }

        let chunk_str: String = items[syl_start..syl_end].iter().map(|t| t.ch).collect();
        let last1: String = items[syl_end - 1..syl_end].iter().map(|t| t.ch).collect();
        let has_last2_eomi = if syl_end - syl_start >= 2 {
            let last2: String = items[syl_end - 2..syl_end].iter().map(|t| t.ch).collect();
            lexicon.contains_pos(OktPos::Eomi, &last2)
        } else {
            false
        };

        if lexicon.contains_pos(OktPos::Noun, &chunk_str)
            || lexicon.contains_pos(OktPos::Eomi, &last1)
            || has_last2_eomi
        {
            idx = emo_end;
            continue;
        }

        let first_emo = items[syl_end].ch;
        let last_item = items[syl_end - 1];
        if let Some(hc) = decompose_hangul(last_item.ch) {
            if matches!(hc.coda, 'ㅋ' | 'ㅎ') {
                if let Some(recomposed) = compose_hangul(hc.onset, hc.vowel, ' ') {
                    items[syl_end - 1].ch = recomposed;
                }
                idx = emo_end;
                continue;
            } else if hc.coda == ' '
                && syl_end - syl_start >= 2
                && hc.vowel == first_emo
                && is_valid_coda_entry(hc.onset)
                && let Some(prev_hc) = decompose_hangul(items[syl_end - 2].ch)
                && prev_hc.coda == ' '
                && let Some(fused) = compose_hangul(prev_hc.onset, prev_hc.vowel, hc.onset)
            {
                let merged = TrackedChar {
                    ch: fused,
                    orig_start: items[syl_end - 2].orig_start,
                    orig_end: items[syl_end - 1].orig_end,
                };
                items.splice((syl_end - 2)..syl_end, std::iter::once(merged));
                idx = emo_end - 1;
                continue;
            }
        }
        idx = emo_end;
    }
}

fn truncate_single_and_crying_repeats(items: &mut Vec<TrackedChar>) {
    let mut i = 0usize;
    while i < items.len() {
        let ch = items[i].ch;
        let mut end = i + 1;
        if is_crying_vowel(ch) {
            while end < items.len() && is_crying_vowel(items[end].ch) {
                end += 1;
            }
        } else {
            while end < items.len() && items[end].ch == ch {
                end += 1;
            }
        }
        if end - i >= 4 {
            items[i + 2].orig_end = items[end - 1].orig_end;
            items.drain((i + 3)..end);
            i += 3;
        } else {
            i = end;
        }
    }
}

fn truncate_two_char_repeats(items: &mut Vec<TrackedChar>) {
    let mut i = 0usize;
    while i + 5 < items.len() {
        let c0 = items[i].ch;
        let c1 = items[i + 1].ch;
        let mut end = i + 2;
        while end + 1 < items.len() && items[end].ch == c0 && items[end + 1].ch == c1 {
            end += 2;
        }
        if end - i >= 6 {
            items[i + 3].orig_end = items[end - 1].orig_end;
            items.drain((i + 4)..end);
            i += 4;
        } else {
            i += 1;
        }
    }
}

fn normalize_coda_n(
    items: &mut Vec<TrackedChar>,
    lexicon: &KoreanLexicon,
    automaton: &PosSequenceAutomaton,
    scorer: &HeuristicProfileScorer,
) {
    if items.len() < 2 {
        return;
    }
    let last_two_head = items[items.len() - 2].ch;
    let last = items[items.len() - 1].ch;
    if !is_hangul_syllable(last_two_head)
        || CODA_N_EXCEPTIONS.contains(&last_two_head)
        || !matches!(last, '데' | '가' | '지')
    {
        return;
    }
    let Some(hc) = decompose_hangul(last_two_head) else {
        return;
    };
    if hc.coda != 'ㄴ' {
        return;
    }
    let Some(open_head) = compose_hangul(hc.onset, hc.vowel, ' ') else {
        return;
    };

    let chunk_str: String = items.iter().map(|t| t.ch).collect();
    let last_two_str: String = items[items.len() - 2..].iter().map(|t| t.ch).collect();
    if lexicon.contains_pos(OktPos::Noun, &chunk_str)
        || lexicon.contains_pos(OktPos::Conjunction, &chunk_str)
        || lexicon.contains_pos(OktPos::Adverb, &chunk_str)
        || lexicon.contains_pos(OktPos::Noun, &last_two_str)
    {
        return;
    }

    let mut new_head: String = items[..items.len() - 2].iter().map(|t| t.ch).collect();
    new_head.push(open_head);
    if !lexicon.contains_pos(OktPos::Noun, &new_head) {
        return;
    }

    // Predicate-head guard matching `KoreanPos.Predicates.contains(KoreanTokenizer.tokenize(chunk).head.pos)`.
    if is_chunk_headed_by_predicate(&chunk_str, lexicon, automaton, scorer) {
        return;
    }

    let target = items[items.len() - 2];
    let replacement = [
        TrackedChar {
            ch: open_head,
            orig_start: target.orig_start,
            orig_end: target.orig_end,
        },
        TrackedChar {
            ch: '인',
            orig_start: target.orig_start,
            orig_end: target.orig_end,
        },
    ];
    let pos = items.len() - 2;
    items.splice(pos..=pos, replacement);
}

fn is_chunk_headed_by_predicate(
    chunk: &str,
    lexicon: &KoreanLexicon,
    automaton: &PosSequenceAutomaton,
    scorer: &HeuristicProfileScorer,
) -> bool {
    // Only precomposed Hangul syllable chunks are parsed by `KoreanTokenizer`.
    let first_syl_end = chunk
        .char_indices()
        .find(|&(_, c)| !is_hangul_syllable(c))
        .map_or(chunk.len(), |(idx, _)| idx);
    if first_syl_end == 0 {
        return false;
    }
    let syl_chunk = &chunk[..first_syl_end];
    let limits = SegmenterLimits::default();
    if let Ok(tokens) = scorer.solve_chunk(syl_chunk, automaton, lexicon, &[], &limits)
        && let Some(first) = tokens.first()
    {
        return matches!(first.pos, OktPos::Verb | OktPos::Adjective);
    }
    false
}

fn apply_typo_corrections(items: &mut Vec<TrackedChar>, lexicon: &KoreanLexicon) {
    for (word_len, typo_map) in lexicon.typos_by_char_len_desc() {
        let klen = *word_len;
        if klen == 0 || items.len() < klen {
            continue;
        }
        let mut i = 0usize;
        while i + klen <= items.len() {
            let candidate: String = items[i..i + klen].iter().map(|t| t.ch).collect();
            if let Some(replacement) = typo_map.get(candidate.as_str()) {
                let rep_chars: Vec<char> = replacement.chars().collect();
                let span_start = items[i].orig_start;
                let span_end = items[i + klen - 1].orig_end;
                let new_items: Vec<TrackedChar> = if rep_chars.len() == klen {
                    rep_chars
                        .into_iter()
                        .enumerate()
                        .map(|(offset, ch)| TrackedChar {
                            ch,
                            orig_start: items[i + offset].orig_start,
                            orig_end: items[i + offset].orig_end,
                        })
                        .collect()
                } else {
                    rep_chars
                        .into_iter()
                        .map(|ch| TrackedChar {
                            ch,
                            orig_start: span_start,
                            orig_end: span_end,
                        })
                        .collect()
                };
                let advance = new_items.len().max(1);
                items.splice(i..(i + klen), new_items);
                i += advance;
            } else {
                i += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Priority `KoreanChunker` (`URL -> Email -> ScreenName -> Hashtag -> CashTag -> Number -> Korean -> KoreanParticle -> Alpha -> Punctuation -> Foreign`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct ChunkMatch {
    range: Range<usize>,
    pos: OktPos,
}

const CHUNKING_ORDER: &[OktPos] = &[
    OktPos::Url,
    OktPos::Email,
    OktPos::ScreenName,
    OktPos::Hashtag,
    OktPos::CashTag,
    OktPos::Number,
    OktPos::Korean,
    OktPos::KoreanParticle,
    OktPos::Alpha,
    OktPos::Punctuation,
];

fn split_non_space_eojeol(eojeol: &str, base_offset: usize) -> Vec<ChunkMatch> {
    let mut accepted: Vec<ChunkMatch> = Vec::new();
    let mut matched_bytes = 0usize;

    for &pos in CHUNKING_ORDER {
        if matched_bytes >= eojeol.len() {
            break;
        }
        for rel_range in find_pattern_matches(eojeol, pos) {
            let abs_range = (base_offset + rel_range.start)..(base_offset + rel_range.end);
            if accepted
                .iter()
                .all(|m| abs_range.end <= m.range.start || abs_range.start >= m.range.end)
            {
                matched_bytes += rel_range.len();
                accepted.push(ChunkMatch {
                    range: abs_range,
                    pos,
                });
            }
        }
    }

    accepted.sort_by_key(|m| m.range.start);

    let mut filled = Vec::with_capacity(accepted.len() + 2);
    let mut prev_end = base_offset;
    let eojeol_end = base_offset + eojeol.len();
    for m in accepted {
        if prev_end < m.range.start {
            filled.push(ChunkMatch {
                range: prev_end..m.range.start,
                pos: OktPos::Foreign,
            });
        }
        prev_end = m.range.end;
        filled.push(m);
    }
    if prev_end < eojeol_end {
        filled.push(ChunkMatch {
            range: prev_end..eojeol_end,
            pos: OktPos::Foreign,
        });
    }
    filled
}

fn find_pattern_matches(text: &str, pos: OktPos) -> Vec<Range<usize>> {
    match pos {
        OktPos::Url => scan_urls(text),
        OktPos::Email => scan_emails(text),
        OktPos::ScreenName => scan_prefixed_handles(text, '@', false),
        OktPos::Hashtag => scan_prefixed_handles(text, '#', true),
        OktPos::CashTag => scan_cashtags(text),
        OktPos::Number => scan_numbers(text),
        OktPos::Korean => scan_char_class(text, is_hangul_syllable),
        OktPos::KoreanParticle => scan_char_class(text, is_hangul_compat_jamo),
        OktPos::Alpha => scan_char_class(text, |c| c.is_ascii_alphabetic()),
        OktPos::Punctuation => scan_korean_punctuation(text),
        _ => Vec::new(),
    }
}

fn scan_char_class(text: &str, pred: fn(char) -> bool) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if pred(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            out.push(s..idx);
        }
    }
    if let Some(s) = start {
        out.push(s..text.len());
    }
    out
}

const fn is_cjk_bracket_punct(ch: char) -> bool {
    matches!(
        ch,
        '『' | '』' | '「' | '」' | '《' | '》' | '〈' | '〉' | '【' | '】' | '〔' | '〕'
    )
}

const fn is_korean_punctuation(ch: char) -> bool {
    ch.is_ascii_punctuation()
        || is_cjk_bracket_punct(ch)
        || matches!(
            ch,
            '·' | '…' | '’' | '‘' | '“' | '”' | '—' | '–' | '〜' | '‥'
        )
}

fn scan_korean_punctuation(text: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut run_start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if is_cjk_bracket_punct(ch) {
            if let Some(s) = run_start.take() {
                out.push(s..idx);
            }
            out.push(idx..(idx + ch.len_utf8()));
        } else if is_korean_punctuation(ch) {
            if run_start.is_none() {
                run_start = Some(idx);
            }
        } else if let Some(s) = run_start.take() {
            out.push(s..idx);
        }
    }
    if let Some(s) = run_start {
        out.push(s..text.len());
    }
    out
}

const fn is_url_body_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric()
        || matches!(
            ch,
            '-' | '.'
                | '_'
                | '~'
                | ':'
                | '/'
                | '?'
                | '#'
                | '['
                | ']'
                | '@'
                | '!'
                | '$'
                | '&'
                | '\''
                | '('
                | ')'
                | '*'
                | '+'
                | ','
                | ';'
                | '='
                | '%'
        )
}

fn trim_url_end(text: &str, start: usize, mut end: usize) -> usize {
    while end > start {
        let b = text.as_bytes()[end - 1];
        if matches!(
            b,
            b'.' | b',' | b'!' | b'?' | b';' | b':' | b'\'' | b'"' | b']'
        ) {
            end -= 1;
        } else if b == b')' {
            let slice = &text[start..end];
            let opens = slice.bytes().filter(|&c| c == b'(').count();
            let closes = slice.bytes().filter(|&c| c == b')').count();
            if closes > opens {
                end -= 1;
            } else {
                break;
            }
        } else {
            break;
        }
    }
    end
}

fn scan_urls(text: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let rem = &text[i..];
        let scheme_len = if rem.starts_with("http://") {
            Some(7usize)
        } else if rem.starts_with("https://") {
            Some(8usize)
        } else {
            None
        };
        if let Some(slen) = scheme_len {
            let mut end = i + slen;
            for (rel, ch) in text[end..].char_indices() {
                if is_url_body_char(ch) {
                    end = i + slen + rel + ch.len_utf8();
                } else {
                    break;
                }
            }
            let trimmed_end = trim_url_end(text, i, end);
            if trimmed_end > i + slen {
                out.push(i..trimmed_end);
                i = trimmed_end;
                continue;
            }
        }

        // Bare domain URL (e.g. `openkoreantext.org`, `pic.twitter.com`), skipped if preceded by `@`/alnum.
        let prev_ok = i == 0 || {
            let prev = bytes[i - 1];
            !prev.is_ascii_alphanumeric() && prev != b'@' && prev != b'.'
        };
        if prev_ok && bytes[i].is_ascii_alphanumeric() {
            let mut host_end = i;
            let mut dot_count = 0usize;
            while host_end < bytes.len() {
                let b = bytes[host_end];
                if b.is_ascii_alphanumeric() || b == b'-' {
                    host_end += 1;
                } else if b == b'.'
                    && host_end + 1 < bytes.len()
                    && bytes[host_end + 1].is_ascii_alphanumeric()
                {
                    dot_count += 1;
                    host_end += 1;
                } else {
                    break;
                }
            }
            if dot_count >= 1 && (host_end >= bytes.len() || bytes[host_end] != b'@') {
                let host = &text[i..host_end];
                let last_label = host.rsplit('.').next().unwrap_or("");
                let tld_lower = last_label.to_ascii_lowercase();
                if host
                    .split('.')
                    .all(|lbl| !lbl.is_empty() && !lbl.starts_with('-') && !lbl.ends_with('-'))
                    && KNOWN_BARE_URL_TLDS
                        .binary_search(&tld_lower.as_str())
                        .is_ok()
                {
                    let mut end = host_end;
                    if end < bytes.len() && bytes[end] == b'/' {
                        for (rel, ch) in text[end..].char_indices() {
                            if is_url_body_char(ch) {
                                end = host_end + rel + ch.len_utf8();
                            } else {
                                break;
                            }
                        }
                    }
                    let trimmed_end = trim_url_end(text, i, end);
                    out.push(i..trimmed_end);
                    i = trimmed_end;
                    continue;
                }
            }
        }

        i += text[i..].chars().next().map_or(1, char::len_utf8);
    }
    out
}

fn scan_emails(text: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'@' && i > 0 {
            let mut local_start = i;
            while local_start > 0 {
                let b = bytes[local_start - 1];
                if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_') {
                    local_start -= 1;
                } else {
                    break;
                }
            }
            let mut dom_end = i + 1;
            let mut saw_dot = false;
            while dom_end < bytes.len() {
                let b = bytes[dom_end];
                if b.is_ascii_alphanumeric() || b == b'-' {
                    dom_end += 1;
                } else if b == b'.'
                    && dom_end + 1 < bytes.len()
                    && bytes[dom_end + 1].is_ascii_alphanumeric()
                {
                    saw_dot = true;
                    dom_end += 1;
                } else {
                    break;
                }
            }
            if local_start < i && dom_end > i + 1 && saw_dot {
                let tld = text[i + 1..dom_end].rsplit('.').next().unwrap_or("");
                if tld.len() >= 2 && tld.bytes().all(|b| b.is_ascii_alphabetic()) {
                    out.push(local_start..dom_end);
                    i = dom_end;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

fn scan_prefixed_handles(text: &str, prefix: char, allow_korean: bool) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    let mut prev_ch: Option<char> = None;
    while idx < text.len() {
        let Some(ch) = text[idx..].chars().next() else {
            break;
        };
        let prev_boundary_ok = prev_ch.is_none_or(|p| {
            !p.is_ascii_alphanumeric() && p != '_' && p != '&' && !is_extended_korean(p)
        });
        if ch == prefix && prev_boundary_ok {
            let mut end = idx + ch.len_utf8();
            let mut body_chars = 0usize;
            for (rel, bc) in text[end..].char_indices() {
                let ok = bc.is_ascii_alphanumeric()
                    || bc == '_'
                    || (allow_korean && is_extended_korean(bc));
                if ok {
                    body_chars += 1;
                    end = idx + ch.len_utf8() + rel + bc.len_utf8();
                } else {
                    break;
                }
            }
            if body_chars > 0 {
                // ScreenName (`@user`) does not consume trailing Korean (`@nlpenguin님께`),
                // whereas Hashtag (`#이쁜자전거`) includes Korean characters.
                out.push(idx..end);
                prev_ch = text[..end].chars().next_back();
                idx = end;
                continue;
            }
        }
        prev_ch = Some(ch);
        idx += ch.len_utf8();
    }
    out
}

fn scan_cashtags(text: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if bytes[i] == b'$' && prev_ok && i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic()
        {
            let mut end = i + 1;
            while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                end += 1;
            }
            let alpha_len = end - (i + 1);
            let next_ok =
                end >= bytes.len() || (!bytes[end].is_ascii_alphanumeric() && bytes[end] != b'_');
            if (1..=6).contains(&alpha_len) && next_ok {
                out.push(i..end);
                i = end;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn scan_numbers(text: &str) -> Vec<Range<usize>> {
    // Matches `\$?[0-9]+(,[0-9]{3})*([/~:\.-][0-9]+)?(천|만|억|조)*(%|원|달러|위안|옌|엔|유로|등|년|월|일|회|시간|시|분|초)?`
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let start = i;
        let mut cur = i;
        if bytes[cur] == b'$' {
            if cur + 1 < bytes.len() && bytes[cur + 1].is_ascii_digit() {
                cur += 1;
            } else {
                i += 1;
                continue;
            }
        } else if !bytes[cur].is_ascii_digit() {
            i += text[i..].chars().next().map_or(1, char::len_utf8);
            continue;
        }

        while cur < bytes.len() && bytes[cur].is_ascii_digit() {
            cur += 1;
        }
        // `(,[0-9]{3})*`
        while cur + 3 < bytes.len()
            && bytes[cur] == b','
            && bytes[cur + 1].is_ascii_digit()
            && bytes[cur + 2].is_ascii_digit()
            && bytes[cur + 3].is_ascii_digit()
        {
            // Ensure exactly 3 digits before next non-digit.
            if cur + 4 < bytes.len() && bytes[cur + 4].is_ascii_digit() {
                break;
            }
            cur += 4;
        }
        // `([/~:\.-][0-9]+)?`
        if cur + 1 < bytes.len()
            && matches!(bytes[cur], b'/' | b'~' | b':' | b'.' | b'-')
            && bytes[cur + 1].is_ascii_digit()
        {
            cur += 1;
            while cur < bytes.len() && bytes[cur].is_ascii_digit() {
                cur += 1;
            }
        }
        // `(천|만|억|조)*`
        while let Some(ch) = text[cur..].chars().next() {
            if NUMBER_SCALE_CHARS.contains(&ch) {
                cur += ch.len_utf8();
            } else {
                break;
            }
        }
        // `(%|원|달러|위안|옌|엔|유로|등|년|월|일|회|시간|시|분|초)?`
        let rem = &text[cur..];
        for &unit in NUMBER_UNIT_SUFFIXES {
            if rem.starts_with(unit) {
                cur += unit.len();
                break;
            }
        }

        out.push(start..cur);
        i = cur;
    }
    out
}

// ---------------------------------------------------------------------------
// Okt Stage 2 & Stage 3 Projection (`MorphemeSplit`, `CliticSplit`, `WordWithMorph`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PieceRole {
    PredicateHead(u32),
    PredicateEnding(u32),
    Punctuation,
    Other,
}

#[derive(Debug, Clone)]
struct AnnotatedPiece {
    piece: ProjectedPiece,
    role: PieceRole,
    eojeol_id: u32,
    fused_pair: Option<(Box<str>, &'static str)>,
}

fn collapse_one_char_nouns(tokens: Vec<ProfileCandidateToken>) -> Vec<ProfileCandidateToken> {
    let mut out: Vec<ProfileCandidateToken> = Vec::with_capacity(tokens.len());
    let mut collapsing = false;
    for tok in tokens {
        if tok.pos == OktPos::Noun && tok.char_len == 1 {
            if collapsing && let Some(prev) = out.last_mut() {
                let mut merged_surf = String::with_capacity(prev.surface.len() + tok.surface.len());
                merged_surf.push_str(&prev.surface);
                merged_surf.push_str(&tok.surface);
                prev.surface = merged_surf.into_boxed_str();
                prev.byte_span = prev.byte_span.start..tok.byte_span.end;
                prev.char_len += 1;
                prev.is_unknown = true;
                continue;
            }
            collapsing = true;
            out.push(tok);
        } else {
            collapsing = false;
            out.push(tok);
        }
    }
    out
}

fn segment_okt_view(
    view: &NormalizedView<'_>,
    lexicon: &KoreanLexicon,
    automaton: &PosSequenceAutomaton,
    scorer: &HeuristicProfileScorer,
    granularity: SegmentationGranularity,
    limits: &SegmenterLimits,
) -> Result<Vec<RawMorphemeSpan>> {
    let norm_text = view.as_str();
    let mut annotated: Vec<AnnotatedPiece> = Vec::new();
    let mut next_pred_chain: u32 = 1;
    let mut eojeol_id: u32 = 0;

    // Scan non-whitespace eojeols in `norm_text`.
    let mut cursor = 0usize;
    while cursor < norm_text.len() {
        let Some(ch) = norm_text[cursor..].chars().next() else {
            break;
        };
        if ch.is_whitespace() {
            cursor += ch.len_utf8();
            continue;
        }
        let eojeol_start = cursor;
        cursor += ch.len_utf8();
        while cursor < norm_text.len() {
            let Some(nc) = norm_text[cursor..].chars().next() else {
                break;
            };
            if nc.is_whitespace() {
                break;
            }
            cursor += nc.len_utf8();
        }
        let eojeol_slice = &norm_text[eojeol_start..cursor];
        eojeol_id = eojeol_id.saturating_add(1);

        for cm in split_non_space_eojeol(eojeol_slice, eojeol_start) {
            if cm.pos != OktPos::Korean {
                let surf = &norm_text[cm.range.clone()];
                let tag_str = okt_pos_tag_str(cm.pos);
                let upos = ko_tag_to_pos(tag_str);
                let piece = ProjectedPiece::new(cm.range, "KO_CHUNK")
                    .with_lemma(surf)
                    .with_tag(tag_str)
                    .with_upos(upos);
                let role = if cm.pos == OktPos::Punctuation {
                    PieceRole::Punctuation
                } else {
                    PieceRole::Other
                };
                annotated.push(AnnotatedPiece {
                    piece,
                    role,
                    eojeol_id,
                    fused_pair: None,
                });
                continue;
            }

            let ko_slice = &norm_text[cm.range.clone()];
            let solved = scorer.solve_chunk(ko_slice, automaton, lexicon, &[], limits)?;
            let collapsed = collapse_one_char_nouns(solved);

            let mut active_chain: Option<u32> = None;
            for tok in collapsed {
                let abs_start = cm.range.start + tok.byte_span.start;
                let abs_end = cm.range.start + tok.byte_span.end;
                let tok_surf = &norm_text[abs_start..abs_end];

                if matches!(tok.pos, OktPos::Verb | OktPos::Adjective) {
                    let chain_id = next_pred_chain;
                    next_pred_chain = next_pred_chain.saturating_add(1);
                    active_chain = Some(chain_id);

                    let tag_str = okt_pos_tag_str(tok.pos);
                    let upos = ko_tag_to_pos(tag_str);

                    if let Some(info) = lexicon.predicate_info(tok.pos, tok_surf) {
                        if let Some(split_chars) = info.split_char_idx
                            && let Some((byte_rel, _)) =
                                tok_surf.char_indices().nth(usize::from(split_chars))
                            && byte_rel > 0
                            && byte_rel < tok_surf.len()
                        {
                            let stem_range = abs_start..(abs_start + byte_rel);
                            let end_range = (abs_start + byte_rel)..abs_end;
                            let end_surf = &norm_text[end_range.clone()];

                            let mut head_piece = ProjectedPiece::new(stem_range, "KO_PRED_STEM")
                                .with_lemma(info.lemma.as_ref())
                                .with_tag(tag_str)
                                .with_upos(upos);
                            if let Some(fe) = info.fused_ending {
                                head_piece = head_piece
                                    .with_feat("FusedMorphemes", format!("{}+{fe}", info.stem));
                            }
                            annotated.push(AnnotatedPiece {
                                piece: head_piece,
                                role: PieceRole::PredicateHead(chain_id),
                                eojeol_id,
                                fused_pair: info.fused_ending.map(|fe| (info.stem.clone(), fe)),
                            });

                            let end_tag = if lexicon.contains_pos(OktPos::PreEomi, end_surf) {
                                "PreEomi"
                            } else {
                                "Eomi"
                            };
                            let end_piece = ProjectedPiece::new(end_range, "KO_PRED_ENDING")
                                .with_lemma(end_surf)
                                .with_tag(end_tag)
                                .with_upos(Pos::X);
                            annotated.push(AnnotatedPiece {
                                piece: end_piece,
                                role: PieceRole::PredicateEnding(chain_id),
                                eojeol_id,
                                fused_pair: None,
                            });
                            continue;
                        }

                        let mut head_piece =
                            ProjectedPiece::new(abs_start..abs_end, "KO_PRED_FUSED")
                                .with_lemma(info.lemma.as_ref())
                                .with_tag(tag_str)
                                .with_upos(upos);
                        if let Some(fe) = info.fused_ending {
                            head_piece = head_piece
                                .with_feat("FusedMorphemes", format!("{}+{fe}", info.stem));
                        }
                        annotated.push(AnnotatedPiece {
                            piece: head_piece,
                            role: PieceRole::PredicateHead(chain_id),
                            eojeol_id,
                            fused_pair: info.fused_ending.map(|fe| (info.stem.clone(), fe)),
                        });
                    } else {
                        let head_piece = ProjectedPiece::new(abs_start..abs_end, "KO_PRED")
                            .with_lemma(tok_surf)
                            .with_tag(tag_str)
                            .with_upos(upos);
                        annotated.push(AnnotatedPiece {
                            piece: head_piece,
                            role: PieceRole::PredicateHead(chain_id),
                            eojeol_id,
                            fused_pair: None,
                        });
                    }
                } else if matches!(tok.pos, OktPos::PreEomi | OktPos::Eomi) {
                    let tag_str = okt_pos_tag_str(tok.pos);
                    let piece = ProjectedPiece::new(abs_start..abs_end, "KO_ENDING")
                        .with_lemma(tok_surf)
                        .with_tag(tag_str)
                        .with_upos(Pos::X);
                    let role = match active_chain {
                        Some(cid) => PieceRole::PredicateEnding(cid),
                        None => PieceRole::Other,
                    };
                    annotated.push(AnnotatedPiece {
                        piece,
                        role,
                        eojeol_id,
                        fused_pair: None,
                    });
                } else {
                    active_chain = None;
                    let tag_str = okt_pos_tag_str(tok.pos);
                    let upos = ko_tag_to_pos(tag_str);
                    let piece = ProjectedPiece::new(abs_start..abs_end, "KO_MORPHEME")
                        .with_lemma(tok_surf)
                        .with_tag(tag_str)
                        .with_upos(upos);
                    annotated.push(AnnotatedPiece {
                        piece,
                        role: PieceRole::Other,
                        eojeol_id,
                        fused_pair: None,
                    });
                }
            }
        }
    }

    project_annotated_by_granularity(view, &annotated, granularity)
}

// ---------------------------------------------------------------------------
// External `mecab-ko` Stage 2 & Stage 3 Projection
// ---------------------------------------------------------------------------

fn is_mecab_predicate_head_tag(first_tag: &str) -> bool {
    matches!(first_tag, "VV" | "VA" | "VX" | "VCP" | "VCN")
}

fn is_mecab_ending_tag(first_tag: &str) -> bool {
    matches!(first_tag, "EP" | "EF" | "EC" | "ETN" | "ETM")
}

fn segment_mecab_ko_view(
    view: &NormalizedView<'_>,
    dictionary: &StaticLatticeDictionary,
    granularity: SegmentationGranularity,
    limits: &SegmenterLimits,
) -> Result<Vec<RawMorphemeSpan>> {
    let norm_text = view.as_str();
    if norm_text.trim().is_empty() {
        return Ok(Vec::new());
    }
    let nodes: Vec<LatticeNode> = dictionary.analyze(norm_text, limits)?;
    let mut annotated: Vec<AnnotatedPiece> = Vec::new();
    let mut next_pred_chain: u32 = 1;
    let mut active_chain: Option<u32> = None;
    let mut eojeol_id: u32 = 1;

    for (idx, node) in nodes.iter().enumerate() {
        let surf = &norm_text[node.norm_span().clone()];
        if surf.is_empty() || surf.chars().all(char::is_whitespace) {
            active_chain = None;
            continue;
        }
        if idx > 0 && node.preceded_by_space {
            eojeol_id = eojeol_id.saturating_add(1);
            active_chain = None;
        }

        let raw_tag = node.tag.as_deref().unwrap_or("X");
        let first_tag = raw_tag.split('+').next().unwrap_or(raw_tag).trim();
        let upos = ko_tag_to_pos(first_tag);

        // When `expression` decomposes cleanly along exact surface syllable boundaries, emit sub-pieces.
        if node.sub_parts.len() >= 2 {
            let concat: String = node.sub_parts.iter().map(|p| p.form.as_ref()).collect();
            if concat == surf {
                let mut sub_offset = node.norm_span().start;
                for sub in node.sub_parts.iter() {
                    let sub_end = sub_offset + sub.form.len();
                    let sub_first = sub.tag.split('+').next().unwrap_or(&sub.tag).trim();
                    let sub_upos = ko_tag_to_pos(sub_first);
                    let role = if is_mecab_predicate_head_tag(sub_first) {
                        let cid = next_pred_chain;
                        next_pred_chain = next_pred_chain.saturating_add(1);
                        active_chain = Some(cid);
                        PieceRole::PredicateHead(cid)
                    } else if is_mecab_ending_tag(sub_first) {
                        match active_chain {
                            Some(cid) => PieceRole::PredicateEnding(cid),
                            None => PieceRole::Other,
                        }
                    } else if sub_upos == Pos::Punct {
                        active_chain = None;
                        PieceRole::Punctuation
                    } else {
                        active_chain = None;
                        PieceRole::Other
                    };
                    let piece = ProjectedPiece::new(sub_offset..sub_end, "MECAB_KO_SUB")
                        .with_lemma(sub.form.as_ref())
                        .with_tag(sub_first)
                        .with_upos(sub_upos);
                    annotated.push(AnnotatedPiece {
                        piece,
                        role,
                        eojeol_id,
                        fused_pair: None,
                    });
                    sub_offset = sub_end;
                }
                continue;
            }
        }

        let role = if is_mecab_predicate_head_tag(first_tag) {
            let cid = next_pred_chain;
            next_pred_chain = next_pred_chain.saturating_add(1);
            active_chain = Some(cid);
            PieceRole::PredicateHead(cid)
        } else if is_mecab_ending_tag(first_tag) {
            match active_chain {
                Some(cid) => PieceRole::PredicateEnding(cid),
                None => PieceRole::Other,
            }
        } else if upos == Pos::Punct {
            active_chain = None;
            PieceRole::Punctuation
        } else {
            active_chain = None;
            PieceRole::Other
        };

        let lem = node.lemma.as_deref().unwrap_or(surf);
        let mut piece = ProjectedPiece::new(node.norm_span().clone(), "MECAB_KO")
            .with_lemma(lem)
            .with_tag(first_tag)
            .with_upos(upos);
        if raw_tag.contains('+') {
            piece = piece.with_feat("FullTag", raw_tag);
        }
        if node.sub_parts.len() >= 2 {
            let expr_str: Vec<String> = node
                .sub_parts
                .iter()
                .map(|p| format!("{}/{}", p.form, p.tag))
                .collect();
            piece = piece.with_feat("FusedMorphemes", expr_str.join("+"));
        }
        annotated.push(AnnotatedPiece {
            piece,
            role,
            eojeol_id,
            fused_pair: None,
        });
    }

    project_annotated_by_granularity(view, &annotated, granularity)
}

// ---------------------------------------------------------------------------
// Shared Granularity Grouping over Atomically Projected `MorphemeSplit` Spans
// ---------------------------------------------------------------------------

fn project_annotated_by_granularity(
    view: &NormalizedView<'_>,
    annotated: &[AnnotatedPiece],
    granularity: SegmentationGranularity,
) -> Result<Vec<RawMorphemeSpan>> {
    if annotated.is_empty() {
        return Ok(Vec::new());
    }

    let raw_pieces: Vec<ProjectedPiece> = annotated.iter().map(|a| a.piece.clone()).collect();
    let orig_text = view.original();

    // First, project fine-grained pieces atomically onto `view.original()`.
    let mut base_spans = project_pieces_atomically(view, &raw_pieces)?;

    // When `base_spans.len() == annotated.len()` (no cross-piece codepoint collapse),
    // populate `sub_morphemes` on any fused predicate stem (such as `"했"` = `하+였` or `"불러"` = `부르+어`).
    let aligned_1_to_1 = base_spans.len() == annotated.len();
    if aligned_1_to_1 {
        for (span, ann) in base_spans.iter_mut().zip(annotated.iter()) {
            if span.sub_morphemes.is_empty()
                && let Some((ref stem_form, fused_end)) = ann.fused_pair
            {
                attach_fused_predicate_sub_morphemes(orig_text, span, stem_form, fused_end);
            } else if span.sub_morphemes.is_empty()
                && let Some(fused_expr) = span.feats.get("FusedMorphemes").cloned()
            {
                let mut sub = RawSubMorpheme::new(span.orig_span.clone(), span.rule_tag)
                    .with_feat("FusedMorphemes", fused_expr);
                if let Some(ref lem) = span.lemma {
                    sub = sub.with_lemma(lem.as_ref());
                }
                if let Some(upos) = span.upos {
                    sub = sub.with_upos(upos);
                }
                span.sub_morphemes.push(sub);
            }
        }
    }

    if granularity == SegmentationGranularity::MorphemeSplit {
        return Ok(base_spans);
    }

    // Re-associate each emitted atomic `base_spans[k]` with its lead `AnnotatedPiece` index.
    let mut span_roles: Vec<(PieceRole, u32)> = Vec::with_capacity(base_spans.len());
    if aligned_1_to_1 {
        for ann in annotated {
            span_roles.push((ann.role, ann.eojeol_id));
        }
    } else {
        let mut ann_idx = 0usize;
        for span in &base_spans {
            while ann_idx + 1 < annotated.len() {
                let mapped_end = view
                    .project_to_original(annotated[ann_idx].piece.norm_span.clone())
                    .map_or(span.orig_span.end, |r| r.start);
                if mapped_end < span.orig_span.start {
                    ann_idx += 1;
                } else {
                    break;
                }
            }
            let a = &annotated[ann_idx];
            span_roles.push((a.role, a.eojeol_id));
            if ann_idx + 1 < annotated.len() {
                ann_idx += 1;
            }
        }
    }

    match granularity {
        SegmentationGranularity::MorphemeSplit => Ok(base_spans),
        SegmentationGranularity::CliticSplit => {
            Ok(group_spans_clitic_split(orig_text, base_spans, &span_roles))
        }
        SegmentationGranularity::WordWithMorph => Ok(group_spans_word_with_morph(
            orig_text,
            base_spans,
            &span_roles,
        )),
    }
}

fn attach_fused_predicate_sub_morphemes(
    orig_text: &str,
    span: &mut RawMorphemeSpan,
    stem_form: &str,
    fused_ending: &'static str,
) {
    let slice = &orig_text[span.orig_span.clone()];
    let mut char_iter = slice.char_indices();
    let _first = char_iter.next();
    if let Some((second_rel, _)) = char_iter.next()
        && char_iter.next().is_none()
    {
        // Two-syllable fused `-르` irregular form (`"불러"`, `"불렀"`): assign first syllable to stem
        // and second syllable to fused ending with strictly non-overlapping original byte spans.
        let mid = span.orig_span.start + second_rel;
        let mut sub_stem = RawSubMorpheme::new(span.orig_span.start..mid, "KO_FUSED_STEM")
            .with_lemma(format!("{stem_form}다"))
            .with_feat("UnderlyingForm", stem_form);
        if let Some(upos) = span.upos {
            sub_stem = sub_stem.with_upos(upos);
        }
        let sub_end = RawSubMorpheme::new(mid..span.orig_span.end, "KO_FUSED_ENDING")
            .with_lemma(fused_ending)
            .with_upos(Pos::X)
            .with_feat("UnderlyingForm", fused_ending);
        span.sub_morphemes.push(sub_stem);
        span.sub_morphemes.push(sub_end);
    } else {
        // Single-syllable contraction/coda fusion (`"했"`, `"해"`, `"왔"`, `"만듦"`): single atomic span.
        let mut sub = RawSubMorpheme::new(span.orig_span.clone(), "KO_FUSED_SYLLABLE")
            .with_lemma(format!("{stem_form}다"))
            .with_feat("FusedMorphemes", format!("{stem_form}+{fused_ending}"));
        if let Some(upos) = span.upos {
            sub = sub.with_upos(upos);
        }
        span.sub_morphemes.push(sub);
    }
}

fn group_spans_clitic_split(
    orig_text: &str,
    spans: Vec<RawMorphemeSpan>,
    roles: &[(PieceRole, u32)],
) -> Vec<RawMorphemeSpan> {
    let mut out = Vec::with_capacity(spans.len());
    let mut i = 0usize;
    while i < spans.len() {
        if let (PieceRole::PredicateHead(cid), eoj) = roles[i] {
            let mut end_i = i + 1;
            while end_i < spans.len()
                && roles[end_i] == (PieceRole::PredicateEnding(cid), eoj)
                && spans[end_i - 1].orig_span.end == spans[end_i].orig_span.start
            {
                end_i += 1;
            }
            if end_i > i + 1 {
                out.push(merge_span_group(
                    orig_text,
                    &spans[i..end_i],
                    true,
                    "KO_CLITIC_PREDICATE",
                ));
                i = end_i;
                continue;
            }
        }
        out.push(spans[i].clone());
        i += 1;
    }
    out
}

fn group_spans_word_with_morph(
    orig_text: &str,
    spans: Vec<RawMorphemeSpan>,
    roles: &[(PieceRole, u32)],
) -> Vec<RawMorphemeSpan> {
    let mut out = Vec::with_capacity(spans.len());
    let mut i = 0usize;
    while i < spans.len() {
        let (role, eoj) = roles[i];
        if role == PieceRole::Punctuation {
            out.push(spans[i].clone());
            i += 1;
            continue;
        }
        let mut end_i = i + 1;
        while end_i < spans.len()
            && roles[end_i].1 == eoj
            && roles[end_i].0 != PieceRole::Punctuation
            && spans[end_i - 1].orig_span.end == spans[end_i].orig_span.start
        {
            end_i += 1;
        }
        if end_i > i + 1 {
            out.push(merge_span_group(
                orig_text,
                &spans[i..end_i],
                false,
                "KO_EOJEOL_WORD",
            ));
            i = end_i;
        } else {
            out.push(spans[i].clone());
            i += 1;
        }
    }
    out
}

fn merge_span_group(
    orig_text: &str,
    group: &[RawMorphemeSpan],
    keep_head_lemma: bool,
    rule_tag: &'static str,
) -> RawMorphemeSpan {
    let first = &group[0];
    let last = &group[group.len() - 1];
    let full_range = first.orig_span.start..last.orig_span.end;
    let orig_slice = &orig_text[full_range.clone()];

    let mut norm_buf = String::with_capacity(orig_slice.len());
    let mut any_norm = false;
    for sp in group {
        if let Some(ref nf) = sp.norm_form {
            any_norm = true;
            norm_buf.push_str(nf);
        } else {
            norm_buf.push_str(&orig_text[sp.orig_span.clone()]);
        }
    }

    let mut subs = Vec::with_capacity(group.len());
    let mut merged_feats: BTreeMap<Box<str>, Box<str>> = BTreeMap::new();
    for sp in group {
        for (k, v) in &sp.feats {
            merged_feats.entry(k.clone()).or_insert_with(|| v.clone());
        }
        if sp.sub_morphemes.is_empty() {
            let mut sub = RawSubMorpheme::new(sp.orig_span.clone(), sp.rule_tag);
            if let Some(ref lem) = sp.lemma {
                sub = sub.with_lemma(lem.as_ref());
            }
            if let Some(upos) = sp.upos {
                sub = sub.with_upos(upos);
            }
            sub.tag.clone_from(&sp.tag);
            sub.feats.clone_from(&sp.feats);
            subs.push(sub);
        } else {
            subs.extend(sp.sub_morphemes.iter().cloned());
        }
    }

    let mut merged = RawMorphemeSpan::new(full_range, rule_tag).with_sub_morphemes(subs);
    merged.upos = first.upos;
    merged.tag.clone_from(&first.tag);
    merged.feats = merged_feats;
    if keep_head_lemma {
        merged.lemma.clone_from(&first.lemma);
    } else {
        merged.lemma = first.lemma.clone().or_else(|| Some(orig_slice.into()));
    }
    if any_norm && norm_buf != orig_slice {
        merged.norm_form = Some(norm_buf.into_boxed_str());
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "bundled-dicts")]
    use crate::engines::run_segmentation_pipeline;

    #[test]
    fn hangul_codec_decomposes_composes_and_splits_double_codas() {
        let hc = decompose_hangul('닭').unwrap();
        assert_eq!(
            hc,
            HangulChar {
                onset: 'ㄷ',
                vowel: 'ㅏ',
                coda: 'ㄺ'
            }
        );
        assert!(has_coda('닭'));
        assert!(!has_coda('가'));
        assert_eq!(split_double_coda('ㄺ'), Some(('ㄹ', 'ㄱ')));
        assert_eq!(compose_hangul('ㄷ', 'ㅏ', 'ㄺ'), Some('닭'));
        assert_eq!(compose_hangul('ㄱ', 'ㅏ', ' '), Some('가'));
        assert!(decompose_hangul('A').is_none());
    }

    #[test]
    fn ko_like_num_and_tag_map_handle_korean_hanja_and_reject_substring_false_positives() {
        assert_eq!(KO_STOP_WORDS.len(), 58);
        assert_eq!(KO_TAG_MAP.len(), 43);

        assert!(ko_like_num("10"));
        assert!(ko_like_num("-1,234.5"));
        assert!(ko_like_num("1/2"));
        assert!(ko_like_num("하나"));
        assert!(ko_like_num("스물다섯"));
        assert!(ko_like_num("삼백오십만"));
        assert!(ko_like_num("3억"));
        assert!(ko_like_num("百"));
        assert!(ko_like_num("二十三"));

        assert!(!ko_like_num("이유"));
        assert!(!ko_like_num("일요일"));
        assert!(!ko_like_num("백화점"));
        assert!(!ko_like_num("사과"));

        assert_eq!(ko_tag_to_pos("NNP"), Pos::Propn);
        assert_eq!(ko_tag_to_pos("VV+EC"), Pos::Verb);
        assert_eq!(ko_tag_to_pos("EP+EF"), Pos::X);
        assert_eq!(ko_tag_to_pos("JKB"), Pos::Adp);
        assert_eq!(ko_tag_to_pos("JC"), Pos::Conj);
        assert_eq!(ko_tag_to_pos("UNKNOWN_TAG"), Pos::X);
    }

    #[cfg(feature = "bundled-dicts")]
    #[test]
    fn ko_normalizer_matches_okt_colloquial_rules_and_preserves_identity_fast_path() {
        let limits = SegmenterLimits::default();

        let plain = "서울 타워 근처에 살고 있습니다.";
        let id_view = ko_normalize_view(plain, &limits).unwrap();
        assert!(!id_view.is_modified());

        assert_eq!(
            ko_normalize_view(
                "안됔ㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋ내 심장을 가격했엌ㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋ",
                &limits
            )
            .unwrap()
            .as_str(),
            "안돼ㅋㅋㅋ내 심장을 가격했어ㅋㅋㅋ"
        );
        assert_eq!(
            ko_normalize_view("근데비싸서못머구뮤ㅠㅠ", &limits)
                .unwrap()
                .as_str(),
            "근데비싸서못먹음ㅠㅠ"
        );
        assert_eq!(
            ko_normalize_view("미친 존잘니뮤ㅠㅠㅠㅠ", &limits)
                .unwrap()
                .as_str(),
            "미친 존잘님ㅠㅠㅠ"
        );
        assert_eq!(
            ko_normalize_view("유성우ㅠㅠㅠ", &limits).unwrap().as_str(),
            "유성우ㅠㅠㅠ"
        );
        assert_eq!(
            ko_normalize_view("땡큐우우우우우우", &limits)
                .unwrap()
                .as_str(),
            "땡큐우우우"
        );
        assert_eq!(
            ko_normalize_view("훌쩍훌쩍훌쩍훌쩍훌쩍훌쩍", &limits)
                .unwrap()
                .as_str(),
            "훌쩍훌쩍"
        );
        assert_eq!(
            ko_normalize_view("오노딘가", &limits).unwrap().as_str(),
            "오노디인가"
        );
        assert_eq!(
            ko_normalize_view("졸린데", &limits).unwrap().as_str(),
            "졸린데"
        );
        assert_eq!(
            ko_normalize_view("가쟝 용기있는 사람이 머굼 되는거즤", &limits)
                .unwrap()
                .as_str(),
            "가장 용기있는 사람이 먹음 되는거지"
        );
    }

    #[cfg(feature = "bundled-dicts")]
    #[test]
    fn korean_segmenter_projects_three_granularities_and_irregular_lemmas() {
        let seg = KoreanSegmenter::new().unwrap();
        let limits = SegmenterLimits::default();
        let text = "한국어를 먹었다.";

        let morph =
            run_segmentation_pipeline(&seg, text, SegmentationGranularity::MorphemeSplit, &limits)
                .unwrap();
        let morph_surfaces: Vec<&str> = morph.iter().map(|s| &text[s.orig_span.clone()]).collect();
        assert_eq!(morph_surfaces, vec!["한국어", "를", "먹", "었", "다", "."]);
        assert_eq!(morph[2].lemma.as_deref(), Some("먹다"));
        assert_eq!(morph[2].upos, Some(Pos::Verb));

        let clitic =
            run_segmentation_pipeline(&seg, text, SegmentationGranularity::CliticSplit, &limits)
                .unwrap();
        let clitic_surfaces: Vec<&str> =
            clitic.iter().map(|s| &text[s.orig_span.clone()]).collect();
        assert_eq!(clitic_surfaces, vec!["한국어", "를", "먹었다", "."]);
        assert_eq!(clitic[2].lemma.as_deref(), Some("먹다"));
        assert_eq!(clitic[2].sub_morphemes.len(), 3);

        let word =
            run_segmentation_pipeline(&seg, text, SegmentationGranularity::WordWithMorph, &limits)
                .unwrap();
        let word_surfaces: Vec<&str> = word.iter().map(|s| &text[s.orig_span.clone()]).collect();
        assert_eq!(word_surfaces, vec!["한국어를", "먹었다", "."]);
        assert_eq!(word[0].sub_morphemes.len(), 2);
        assert_eq!(word[1].sub_morphemes.len(), 3);
    }
}
