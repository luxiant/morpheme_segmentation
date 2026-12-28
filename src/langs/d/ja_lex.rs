//! Japanese `JUMAN 7.0` (`BSD-3-Clause`) + `Sudachi` (`Apache-2.0`) hybrid lexicon loader,
//! runtime `JUMAN.katuyou` inflection expander, Unicode NFKC / `rewrite.def` tables, and `spaCy`
//! Japanese (`MIT`) lexical tables (`STOP_WORDS`, `TAG_MAP`, `TAG_ORTH_MAP`, `TAG_BIGRAM_MAP`,
//! and `ja_like_num`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::{Result, SpacyError};

use crate::engines::morph_lattice::{
    CharCategoryOovProvider, CharCategoryTable, DenseConnectionMatrix, JUMAN_SCORER_WEIGHTS,
    LatticeNode, LatticeSubPart, MorphLattice, NumericParser, OovCandidate, StaticMatrixScorer,
};
#[cfg(feature = "bundled-dicts")]
use crate::lexicon::BoundedResourceLoader;
use crate::lexicon::SafeDoubleArrayTrie;
use crate::limits::SegmenterLimits;
use crate::span::RawMorphemeSpan;

// DD:F-1 — Combine BSD-3-Clause JUMAN 7.0 grammar/lexicons, Apache-2.0 Sudachi tables, and MIT spaCy ja mappings.
// DD:F-2 — Share immutable Arc-backed Japanese tries, matrices, and rewrite tables safely across threads.
// DD:F-4 — Use deterministic BTreeMap/BTreeSet ordering and pure integer i64 matrix scoring.
// DD:DQ-5 — Keep bundled uncompressed Japanese lexicon resources strictly below 1,800,000 B (excluding Wikipedia.dic).
// DD:DQ-11 — Enforce SegmenterLimits bounds when decompressing and compiling Japanese lexicon data.
// DD:DQ-76 — Implement Sudachi rewrite.def and whitespace-guarded single-scalar Unicode NFKC lookup.
// DD:DQ-77 — Decode SPJA0001 J1-Full grammar, katuyou paradigms, 250x213 matrix, stems, Rendaku, Rengo, and onomatopoeia.
// DD:DQ-79 — Bind spaCy ja STOP_WORDS (154), TAG_MAP (54) + TAG_ORTH_MAP + TAG_BIGRAM_MAP, and ja_like_num.

#[cfg(feature = "bundled-dicts")]
static BUNDLED_JA_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/ja_words.zlib");

#[cfg(feature = "bundled-dicts")]
static DEFAULT_JA_LEXICON: OnceLock<Arc<JapaneseLexicon>> = OnceLock::new();

static DEFAULT_REWRITE_TABLE: OnceLock<Arc<JapaneseRewriteTable>> = OnceLock::new();

#[cfg(feature = "bundled-dicts")]
const SPJA_MAGIC: &[u8; 8] = b"SPJA0001";

const FLAG_RENDAKU: u8 = 0x01;
const FLAG_SUB_VERB: u8 = 0x02;
const FLAG_SUB_ADJ: u8 = 0x04;
const FLAG_PLACE_COUNTRY: u8 = 0x08;
const FLAG_PERSON_SEI: u8 = 0x10;
const FLAG_PERSON_MEI: u8 = 0x20;
const FLAG_COUNTER_NOUN: u8 = 0x40;
const FLAG_PRONOUN: u8 = 0x80;

const HINSI_TOKUSHU: u8 = 1;
const HINSI_DOUSHI: u8 = 2;
const HINSI_KEIYOUSHI: u8 = 3;
const HINSI_HANTEISHI: u8 = 4;
const HINSI_JODOUSHI: u8 = 5;
const HINSI_MEISHI: u8 = 6;
const HINSI_SHIJISHI: u8 = 7;
const HINSI_FUKUSHI: u8 = 8;
const HINSI_JOSHI: u8 = 9;
const HINSI_SETSUZOKUSHI: u8 = 10;
const HINSI_RENTAISHI: u8 = 11;
const HINSI_KANDOUSHI: u8 = 12;
const HINSI_SETTOUJI: u8 = 13;
const HINSI_SETSUBIJI: u8 = 14;
const HINSI_MITEIGIGO: u8 = 15;
#[cfg(feature = "bundled-dicts")]
const HINSI_RENGO_ID: u8 = 127;

const DEFAULT_JUMAN_CONN_COST_10X: i64 = 100;
const CLAUSAL_RENGO_BASE_ID: u32 = 0x4000_0000;
const OOV_CANONICAL_BASE_ID: u32 = 0x8000_0000;
const DEFAULT_USER_ENTRY_COST: i32 = 800;

const HIRAGANA_VOWEL_ROWS: &[[char; 5]] = &[
    ['あ', 'い', 'う', 'え', 'お'],
    ['か', 'き', 'く', 'け', 'こ'],
    ['が', 'ぎ', 'ぐ', 'げ', 'ご'],
    ['さ', 'し', 'す', 'せ', 'そ'],
    ['ざ', 'じ', 'ず', 'ぜ', 'ぞ'],
    ['た', 'ち', 'つ', 'て', 'と'],
    ['だ', 'ぢ', 'づ', 'で', 'ど'],
    ['な', 'に', 'ぬ', 'ね', 'の'],
    ['は', 'ひ', 'ふ', 'へ', 'ほ'],
    ['ば', 'び', 'ぶ', 'べ', 'ぼ'],
    ['ぱ', 'ぴ', 'ぷ', 'ぺ', 'ぽ'],
    ['ま', 'み', 'む', 'め', 'も'],
    ['ら', 'り', 'る', 'れ', 'ろ'],
    ['わ', 'ゐ', 'う', 'ゑ', 'を'],
];

const DEFAULT_MINIMAL_CHAR_DEF: &str = "\
DEFAULT 0 1 0
SPACE   0 1 0
KANJI   0 0 2
SYMBOL  1 1 0
NUMERIC 1 1 0
ALPHA   1 1 0
HIRAGANA 0 1 2
KATAKANA 1 1 2
KANJINUMERIC 1 1 0
0x0020 SPACE
0x0009..0x000D SPACE
0x3000 SPACE
0x0030..0x0039 NUMERIC
0xFF10..0xFF19 NUMERIC
0x0041..0x005A ALPHA
0x0061..0x007A ALPHA
0x3041..0x309F HIRAGANA
0x30A1..0x30FF KATAKANA
0x4E00..0x9FFF KANJI
0x3005 KANJI
0x4E00 KANJINUMERIC KANJI
0x4E8C KANJINUMERIC KANJI
0x4E09 KANJINUMERIC KANJI
0x56DB KANJINUMERIC KANJI
0x4E94 KANJINUMERIC KANJI
0x516D KANJINUMERIC KANJI
0x4E03 KANJINUMERIC KANJI
0x516B KANJINUMERIC KANJI
0x4E5D KANJINUMERIC KANJI
0x5341 KANJINUMERIC KANJI
0x767E KANJINUMERIC KANJI
0x5343 KANJINUMERIC KANJI
0x4E07 KANJINUMERIC KANJI
0x5104 KANJINUMERIC KANJI
0x5146 KANJINUMERIC KANJI
0x3007 KANJINUMERIC KANJI
0x96F6 KANJINUMERIC KANJI
";

const DEFAULT_MINIMAL_UNK_DEF: &str = "\
DEFAULT,0,0,3857,補助記号,一般,*,*,*,*
SPACE,0,0,6056,空白,*,*,*,*,*
KANJI,0,0,10000,名詞,普通名詞,一般,*,*,*
SYMBOL,0,0,10000,補助記号,一般,*,*,*,*
NUMERIC,0,0,400,名詞,数詞,*,*,*,*
ALPHA,0,0,1000,名詞,普通名詞,一般,*,*,*
HIRAGANA,0,0,10000,名詞,普通名詞,一般,*,*,*
KATAKANA,0,0,10000,名詞,普通名詞,一般,*,*,*
KANJINUMERIC,0,0,400,名詞,数詞,*,*,*,*
";

/// Custom user lexicon entry supplied to [`JapaneseSegmenter`](crate::langs::d::ja::JapaneseSegmenter) via [`JapaneseOptions`](crate::langs::d::ja::JapaneseOptions).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JapaneseUserEntry {
    /// Verbatim surface string to match.
    pub surface: String,
    /// Fine-grained UniDic hierarchical POS tag (for example `"名詞-固有名詞-一般"` or `"名詞-普通名詞-一般"`).
    pub pos_tag: String,
    /// Optional base lemma (defaults to `surface` when `None`).
    pub lemma: Option<String>,
    /// Unigram word cost in JUMAN `10x` scale (defaults to `800`, slightly below standard noun `1,000`).
    pub word_cost: i32,
}

impl JapaneseUserEntry {
    /// Creates a [`JapaneseUserEntry`] with `surface` and `pos_tag`.
    #[must_use]
    pub fn new(surface: impl Into<String>, pos_tag: impl Into<String>) -> Self {
        Self {
            surface: surface.into(),
            pos_tag: pos_tag.into(),
            lemma: None,
            word_cost: DEFAULT_USER_ENTRY_COST,
        }
    }

    /// Creates a common-noun (`"名詞-普通名詞-一般"`) user entry.
    #[must_use]
    pub fn noun(surface: impl Into<String>) -> Self {
        Self::new(surface, "名詞-普通名詞-一般")
    }

    /// Creates a proper-noun (`"名詞-固有名詞-一般"`) user entry.
    #[must_use]
    pub fn proper_noun(surface: impl Into<String>) -> Self {
        Self::new(surface, "名詞-固有名詞-一般")
    }

    /// Overrides the fine-grained UniDic POS tag.
    #[must_use]
    pub fn with_pos_tag(mut self, pos_tag: impl Into<String>) -> Self {
        self.pos_tag = pos_tag.into();
        self
    }

    /// Sets an explicit base `lemma`.
    #[must_use]
    pub fn with_lemma(mut self, lemma: impl Into<String>) -> Self {
        self.lemma = Some(lemma.into());
        self
    }

    /// Overrides the unigram word cost.
    #[must_use]
    pub const fn with_word_cost(mut self, word_cost: i32) -> Self {
        self.word_cost = word_cost;
        self
    }
}

impl From<&str> for JapaneseUserEntry {
    fn from(value: &str) -> Self {
        Self::noun(value)
    }
}

impl From<String> for JapaneseUserEntry {
    fn from(value: String) -> Self {
        Self::noun(value)
    }
}

// DD:DQ-83 — Isolate internal SPJA0001 JapaneseLexicon, JapaneseRewriteTable, and UPOS sequence helpers as pub(crate).

/// Compiled `Sudachi` `rewrite.def` character protection set and 2-column longest-match rewrite map.
#[derive(Debug, Clone)]
pub(crate) struct JapaneseRewriteTable {
    ignore_normalize: BTreeSet<char>,
    replacements: BTreeMap<Box<str>, Box<str>>,
    max_key_chars_by_first: BTreeMap<char, usize>,
}

impl JapaneseRewriteTable {
    /// Parses a `Sudachi` `rewrite.def` specification.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if a 1-column protection entry is not a single scalar
    /// value, a 2-column key is duplicated, or any line has more than 2 whitespace-separated columns.
    pub(crate) fn from_rewrite_def_str(text: &str) -> Result<Self> {
        let mut ignore_normalize = BTreeSet::new();
        let mut replacements: BTreeMap<Box<str>, Box<str>> = BTreeMap::new();
        let mut max_key_chars_by_first: BTreeMap<char, usize> = BTreeMap::new();

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split_whitespace().collect();
            match cols.as_slice() {
                [single] => {
                    let mut chars = single.chars();
                    let (Some(ch), None) = (chars.next(), chars.next()) else {
                        return Err(SpacyError::InvalidInput(format!(
                            "rewrite.def:{line_no}: expected single scalar in 1-column rule, found '{single}'"
                        )));
                    };
                    ignore_normalize.insert(ch);
                }
                [src, dst] => {
                    if replacements.contains_key(*src) {
                        return Err(SpacyError::InvalidInput(format!(
                            "rewrite.def:{line_no}: duplicate rewrite source '{src}'"
                        )));
                    }
                    let Some(first_ch) = src.chars().next() else {
                        continue;
                    };
                    let char_len = src.chars().count();
                    let slot = max_key_chars_by_first.entry(first_ch).or_insert(0);
                    if char_len > *slot {
                        *slot = char_len;
                    }
                    replacements.insert((*src).into(), (*dst).into());
                }
                _ => {
                    return Err(SpacyError::InvalidInput(format!(
                        "rewrite.def:{line_no}: invalid column count in '{trimmed}'"
                    )));
                }
            }
        }

        Ok(Self {
            ignore_normalize,
            replacements,
            max_key_chars_by_first,
        })
    }

    /// Returns the lazily initialized default `Sudachi` `rewrite.def` table.
    #[must_use]
    pub(crate) fn default_sudachi() -> Arc<Self> {
        if let Some(cached) = DEFAULT_REWRITE_TABLE.get() {
            return Arc::clone(cached);
        }
        // INVARIANT: `DEFAULT_SUDACHI_REWRITE_DEF` is a compile-time validated Sudachi rewrite.def string.
        let parsed = Self::from_rewrite_def_str(DEFAULT_SUDACHI_REWRITE_DEF)
            .expect("embedded Sudachi rewrite.def is valid");
        let built = Arc::new(parsed);
        match DEFAULT_REWRITE_TABLE.set(Arc::clone(&built)) {
            Ok(()) => built,
            Err(_) => DEFAULT_REWRITE_TABLE.get().map_or(built, Arc::clone),
        }
    }

    /// Returns `true` if `ch` is protected from NFKC normalization (`ignoreNormalizeSet`).
    #[must_use]
    pub(crate) fn is_ignored_normalize(&self, ch: char) -> bool {
        self.ignore_normalize.contains(&ch)
    }

    /// Finds the longest 2-column rewrite rule starting at `byte_offset` in `text` that neither
    /// consumes original whitespace nor introduces whitespace into its replacement.
    #[must_use]
    pub(crate) fn longest_replace_at(
        &self,
        text: &str,
        byte_offset: usize,
    ) -> Option<(usize, &str)> {
        let tail = text.get(byte_offset..)?;
        let first_ch = tail.chars().next()?;
        let &max_chars = self.max_key_chars_by_first.get(&first_ch)?;
        if max_chars == 0 {
            return None;
        }

        let mut candidate_ends: Vec<usize> = Vec::with_capacity(max_chars);
        for (steps, (rel, ch)) in tail.char_indices().enumerate() {
            if steps >= max_chars || ch.is_whitespace() {
                break;
            }
            candidate_ends.push(rel + ch.len_utf8());
        }

        for &end_rel in candidate_ends.iter().rev() {
            let key = &tail[..end_rel];
            if let Some(repl) = self.replacements.get(key)
                && !repl.is_empty()
                && !repl.chars().any(char::is_whitespace)
            {
                return Some((end_rel, repl.as_ref()));
            }
        }
        None
    }
}

/// Applies Unicode `Simple_Lowercase_Mapping` (`Character.toLowerCase(int)` in Java).
#[must_use]
pub(crate) fn simple_lowercase_char(ch: char) -> char {
    if ch == '\u{0130}' {
        return 'i';
    }
    let mut it = ch.to_lowercase();
    match (it.next(), it.next()) {
        (Some(lower), None) => lower,
        _ => ch,
    }
}

/// Looks up the single-codepoint Unicode NFKC decomposition/compatibility mapping for `ch`,
/// returning `None` when `NFKC(ch) == ch`, `ch.is_whitespace()`, or `NFKC(ch)` contains any
/// `char::is_whitespace` (blocking all 50+ whitespace-creating compatibility decompositions).
#[must_use]
pub(crate) fn nfkc_single_char_guarded(ch: char) -> Option<&'static str> {
    let cp = u32::from(ch);
    if cp < 0x00A0 {
        return None;
    }
    let idx = NFKC_KEYS.binary_search(&cp).ok()?;
    let start = usize::from(NFKC_OFFSETS[idx]);
    let end = usize::from(NFKC_OFFSETS[idx + 1]);
    NFKC_STRS.get(start..end)
}

/// Normalizes a JUMAN stem using `rewrite.def` + lowercase + whitespace-guarded NFKC so fullwidth
/// ASCII/punctuation stems in JUMAN (`（`, `）`, `［`, `］`, `ＰＣ`, etc.) are also indexed under
/// their Stage 1 normalized forms.
#[must_use]
pub(crate) fn normalize_stem_for_index(raw: &str, rewrite: &JapaneseRewriteTable) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut cursor = 0usize;
    while cursor < raw.len() {
        if let Some((step, repl)) = rewrite.longest_replace_at(raw, cursor) {
            out.push_str(repl);
            cursor += step;
            continue;
        }
        let Some(ch) = raw[cursor..].chars().next() else {
            break;
        };
        cursor += ch.len_utf8();
        if ch.is_whitespace() {
            out.push(ch);
            continue;
        }
        let lower = simple_lowercase_char(ch);
        if rewrite.is_ignored_normalize(lower) {
            out.push(lower);
        } else if let Some(nfkc) = nfkc_single_char_guarded(lower) {
            out.push_str(nfkc);
        } else {
            out.push(lower);
        }
    }
    out
}

fn shift_hiragana_to_e_row(ch: char) -> Option<char> {
    for row in HIRAGANA_VOWEL_ROWS {
        if row.contains(&ch) {
            return Some(row[3]);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// JUMAN 7.0 Grammar, Katuyou, Connection Table, Postings, and Rengo Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct KatuyouForm {
    name: Box<str>,
    gobi: Box<str>,
}

#[derive(Debug, Clone)]
struct KatuyouType {
    kihon_id: u8,
    forms: Arc<[KatuyouForm]>, // 0-indexed (`form_id - 1`)
}

impl KatuyouType {
    fn kihon_gobi(&self) -> &str {
        let idx = usize::from(self.kihon_id.saturating_sub(1));
        self.forms.get(idx).map_or("", |f| f.gobi.as_ref())
    }
}

#[derive(Debug, Clone, Copy)]
struct PaletteRow {
    hinsi: u8,
    bunrui: u8,
    ktype: u8,
    #[cfg(feature = "bundled-dicts")]
    generic_base_con_tbl: u16,
}

#[derive(Debug, Clone, Copy)]
struct RensetuContext {
    right_id: u16, // JUMAN `i_pos`
    left_id: u16,  // JUMAN `j_pos`
}

#[derive(Debug, Clone)]
struct StemPosting {
    palette_id: u8,
    fixed_kform: u8, // `0` = expand `ktype` at runtime; `> 0` = pre-expanded form (`-eえ` or user entry)
    flags: u8,
    base_con_tbl: u16,
    word_cost: i32,
    explicit_tag: Option<Box<str>>,
    explicit_lemma: Option<Box<str>>,
}

#[derive(Debug, Clone)]
struct RengoPart {
    surf_byte_len: u8,
    palette_id: u8,
    kform: u8,
    weight: u8,
    con_tbl: u16,
    flags: u8,
    explicit_lemma: Option<Box<str>>,
}

#[derive(Debug, Clone)]
struct RengoCombo {
    rengo_weight: u8,
    rengo_base_con_tbl: Option<u16>,
    parts: Arc<[RengoPart]>,
}

#[cfg(feature = "bundled-dicts")]
#[derive(Debug, Clone)]
struct SpjaCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

#[cfg(feature = "bundled-dicts")]
impl<'a> SpjaCursor<'a> {
    const fn new(buf: &'a [u8], pos: usize) -> Self {
        Self { buf, pos }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| SpacyError::InvalidInput(String::from("SPJA0001 offset overflow")))?;
        let slice = self.buf.get(self.pos..end).ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "SPJA0001 unexpected EOF at offset {} (needed {len} bytes, total {})",
                self.pos,
                self.buf.len()
            ))
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16_le(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32_le(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_str_u8(&mut self) -> Result<&'a str> {
        let len = usize::from(self.read_u8()?);
        let raw = self.read_bytes(len)?;
        std::str::from_utf8(raw).map_err(|e| {
            SpacyError::InvalidInput(format!("SPJA0001 invalid UTF-8 string (u8 len): {e}"))
        })
    }

    fn read_str_u32(&mut self) -> Result<&'a str> {
        let len = usize::try_from(self.read_u32_le()?).map_err(|_| {
            SpacyError::InvalidInput(String::from("SPJA0001 string length overflow"))
        })?;
        let raw = self.read_bytes(len)?;
        std::str::from_utf8(raw).map_err(|e| {
            SpacyError::InvalidInput(format!("SPJA0001 invalid UTF-8 string (u32 len): {e}"))
        })
    }
}

/// Thread-safe hybrid `JUMAN 7.0` + `Sudachi` Japanese lexicon, inflection table, OOV provider,
/// and `(4, 1)`-weighted `250 × 213` [`StaticMatrixScorer`].
#[derive(Debug, Clone)]
pub(crate) struct JapaneseLexicon {
    rewrite_table: Arc<JapaneseRewriteTable>,
    oov_provider: CharCategoryOovProvider,
    matrix: DenseConnectionMatrix,
    scorer: StaticMatrixScorer,
    class_costs: Arc<[Vec<u16>]>,      // 1-based `[hinsi][bunrui]`
    katuyou_types: Arc<[KatuyouType]>, // 1-based `katuyou_types[ktype - 1]`
    palettes: Arc<[PaletteRow]>,
    rensetu: Arc<[RensetuContext]>,
    zero_stems: Arc<[StemPosting]>,
    stem_trie: SafeDoubleArrayTrie,
    stem_postings: Arc<[Vec<StemPosting>]>,
    user_trie: Option<(SafeDoubleArrayTrie, Arc<[Vec<StemPosting>]>)>,
    rengo_trie: SafeDoubleArrayTrie,
    rengo_groups: Arc<[Vec<RengoCombo>]>,
    fukushi_con_tbl: u16,
    noun_generic_con_tbl: u16,
    propn_generic_con_tbl: u16,
}

impl JapaneseLexicon {
    /// Returns a shared reference to the lazily initialized built-in [`JapaneseLexicon`]
    /// loaded from `resources/ja_words.zlib`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled, or [`SpacyError`] if
    /// bounded decompression or validation fails under `limits`.
    pub(crate) fn bundled(limits: &SegmenterLimits) -> Result<Arc<Self>> {
        #[cfg(feature = "bundled-dicts")]
        {
            if *limits == SegmenterLimits::default() {
                if let Some(cached) = DEFAULT_JA_LEXICON.get() {
                    return Ok(Arc::clone(cached));
                }
                let built = Arc::new(Self::load_bundled_raw(limits)?);
                return match DEFAULT_JA_LEXICON.set(Arc::clone(&built)) {
                    Ok(()) => Ok(built),
                    Err(_) => Ok(DEFAULT_JA_LEXICON.get().map_or(built, Arc::clone)),
                };
            }
            Ok(Arc::new(Self::load_bundled_raw(limits)?))
        }
        #[cfg(not(feature = "bundled-dicts"))]
        {
            let _ = limits;
            Err(SpacyError::Config(String::from(
                "Japanese ('ja') default lexicon requires Cargo feature 'bundled-dicts', custom user entries, or an external static dictionary directory",
            )))
        }
    }

    #[cfg(feature = "bundled-dicts")]
    fn load_bundled_raw(limits: &SegmenterLimits) -> Result<Self> {
        let loader = BoundedResourceLoader::new(*limits);
        let raw = loader.decompress_zlib_bytes(BUNDLED_JA_WORDS_ZLIB)?;
        Self::from_spja_bytes(&raw, limits)
    }

    /// Decodes a `SPJA0001` binary payload (`J1-Full`) into an immutable [`JapaneseLexicon`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] on magic mismatch, truncated sections, invalid UTF-8,
    /// out-of-bounds table indices, or exceeded `limits`.
    #[cfg(feature = "bundled-dicts")]
    pub(crate) fn from_spja_bytes(raw: &[u8], limits: &SegmenterLimits) -> Result<Self> {
        limits.validate_resource_len(raw.len())?;
        if raw.len() < SPJA_MAGIC.len() || &raw[..SPJA_MAGIC.len()] != SPJA_MAGIC {
            return Err(SpacyError::InvalidInput(String::from(
                "ja_words.zlib: invalid SPJA0001 header magic",
            )));
        }

        let mut cur = SpjaCursor::new(raw, SPJA_MAGIC.len());

        // Section 1: Sudachi `char.def`, `unk.def`, `rewrite.def`
        let char_def_str = cur.read_str_u32()?;
        let unk_def_str = cur.read_str_u32()?;
        let rewrite_def_str = cur.read_str_u32()?;
        let rewrite_table = Arc::new(JapaneseRewriteTable::from_rewrite_def_str(rewrite_def_str)?);
        let char_table = CharCategoryTable::from_char_def_str(char_def_str)?;

        // Section 2: JUMAN Grammar & Class Costs (`1..=hinsi_count`)
        let hinsi_count = usize::from(cur.read_u8()?);
        let mut class_costs: Vec<Vec<u16>> = Vec::with_capacity(hinsi_count + 1);
        class_costs.push(vec![0]);
        for _ in 0..hinsi_count {
            let _hname = cur.read_str_u8()?;
            let _hkt = cur.read_u8()?;
            let hcost = cur.read_u16_le()?;
            let bcount = usize::from(cur.read_u8()?);
            let mut bcosts = Vec::with_capacity(bcount + 1);
            bcosts.push(hcost);
            for _ in 0..bcount {
                let _bname = cur.read_str_u8()?;
                let _bkt = cur.read_u8()?;
                let bcost = cur.read_u16_le()?;
                bcosts.push(bcost);
            }
            class_costs.push(bcosts);
        }

        // Section 3: `JUMAN.katuyou` (`1..=type_count`)
        let type_count = usize::from(cur.read_u8()?);
        let mut katuyou_types: Vec<KatuyouType> = Vec::with_capacity(type_count);
        for _ in 0..type_count {
            let _tname = cur.read_str_u8()?;
            let kihon_id = cur.read_u8()?;
            let form_count = usize::from(cur.read_u8()?);
            let mut forms = Vec::with_capacity(form_count);
            for _ in 0..form_count {
                let fname = cur.read_str_u8()?;
                let gobi = cur.read_str_u8()?;
                let _gyomi = cur.read_str_u8()?;
                forms.push(KatuyouForm {
                    name: fname.into(),
                    gobi: gobi.into(),
                });
            }
            katuyou_types.push(KatuyouType {
                kihon_id,
                forms: Arc::from(forms),
            });
        }

        // Section 4: Palette, `rensetu_tbl`, and `250 x 213` Matrix
        let palette_count = usize::from(cur.read_u8()?);
        let mut palettes = Vec::with_capacity(palette_count);
        for _ in 0..palette_count {
            let hinsi = cur.read_u8()?;
            let bunrui = cur.read_u8()?;
            let ktype = cur.read_u8()?;
            let generic_base_con_tbl = cur.read_u16_le()?;
            palettes.push(PaletteRow {
                hinsi,
                bunrui,
                ktype,
                generic_base_con_tbl,
            });
        }

        let rensetu_count = usize::from(cur.read_u16_le()?);
        let mut rensetu = Vec::with_capacity(rensetu_count);
        let mut generic_con_by_hb: BTreeMap<(u8, u8), u16> = BTreeMap::new();
        let mut rengo_con_by_type_goi: BTreeMap<(u8, String), u16> = BTreeMap::new();
        for idx in 0..rensetu_count {
            let i_pos = cur.read_u16_le()?;
            let j_pos = cur.read_u16_le()?;
            let rh = cur.read_u8()?;
            let rb = cur.read_u8()?;
            let rkt = cur.read_u8()?;
            let rkf = cur.read_u8()?;
            let goi = cur.read_str_u8()?;
            let idx_u16 = u16::try_from(idx).unwrap_or(0);
            if rh == HINSI_RENGO_ID && !goi.is_empty() && rkf <= 1 {
                rengo_con_by_type_goi
                    .entry((rkt, String::from(goi)))
                    .or_insert(idx_u16);
            } else if goi.is_empty() && rkf <= 1 {
                generic_con_by_hb.entry((rh, rb)).or_insert(idx_u16);
            }
            rensetu.push(RensetuContext {
                right_id: i_pos,
                left_id: j_pos,
            });
        }

        let lsize = cur.read_u16_le()?;
        let rsize = cur.read_u16_le()?;
        let cell_count = usize::from(lsize).saturating_mul(usize::from(rsize));
        let matrix_u8 = cur.read_bytes(cell_count)?;
        let matrix = DenseConnectionMatrix::from_juman_u8_costs(lsize, rsize, matrix_u8)?;
        let scorer = StaticMatrixScorer::from_dense_matrix(matrix.clone())
            .with_weights(JUMAN_SCORER_WEIGHTS.0, JUMAN_SCORER_WEIGHTS.1);

        let oov_provider = build_remapped_sudachi_oov_provider(
            char_table,
            unk_def_str,
            &rensetu,
            &generic_con_by_hb,
        )?;

        let lookup_class_cost = |h: u8, b: u8| -> i32 {
            i32::from(
                class_costs
                    .get(usize::from(h))
                    .and_then(|bl| bl.get(usize::from(b)).or_else(|| bl.first()))
                    .copied()
                    .unwrap_or(100),
            )
        };

        // Section 5: Zero-stem postings, front-coded non-empty stems, and `goi` overrides
        let zero_count = usize::from(cur.read_u16_le()?);
        let mut zero_stems = Vec::with_capacity(zero_count);
        for _ in 0..zero_count {
            let pid = cur.read_u8()?;
            let wt = cur.read_u8()?;
            let fl = cur.read_u8()?;
            let bcon = cur.read_u16_le()?;
            let pal = palettes.get(usize::from(pid)).copied().ok_or_else(|| {
                SpacyError::InvalidInput(format!("SPJA0001 invalid zero-stem palette_id {pid}"))
            })?;
            let ccost = lookup_class_cost(pal.hinsi, pal.bunrui);
            zero_stems.push(StemPosting {
                palette_id: pid,
                fixed_kform: 0,
                flags: fl,
                base_con_tbl: bcon,
                word_cost: ccost.saturating_mul(i32::from(wt)),
                explicit_tag: None,
                explicit_lemma: None,
            });
        }

        let stem_group_count = usize::try_from(cur.read_u32_le()?).unwrap_or(0);
        struct RawPostingRec {
            stem: String,
            palette_id: u8,
            weight: u8,
            flags: u8,
            base_con_tbl: u16,
        }
        let mut raw_postings: Vec<RawPostingRec> = Vec::with_capacity(stem_group_count + 8_192);
        let mut prev_stem_bytes: Vec<u8> = Vec::new();
        for _ in 0..stem_group_count {
            let common = usize::from(cur.read_u8()?);
            let suf_len = usize::from(cur.read_u8()?);
            let suf = cur.read_bytes(suf_len)?;
            if common > prev_stem_bytes.len() {
                return Err(SpacyError::InvalidInput(String::from(
                    "SPJA0001 front-coding prefix exceeds previous stem length",
                )));
            }
            prev_stem_bytes.truncate(common);
            prev_stem_bytes.extend_from_slice(suf);
            let stem_str = std::str::from_utf8(&prev_stem_bytes).map_err(|e| {
                SpacyError::InvalidInput(format!("SPJA0001 invalid UTF-8 stem: {e}"))
            })?;
            let stem_owned = String::from(stem_str);
            loop {
                let b0 = cur.read_u8()?;
                let wt = cur.read_u8()?;
                let fl = cur.read_u8()?;
                let pid = b0 & 0x7F;
                let has_more = (b0 & 0x80) != 0;
                let pal = palettes.get(usize::from(pid)).copied().ok_or_else(|| {
                    SpacyError::InvalidInput(format!("SPJA0001 invalid stem palette_id {pid}"))
                })?;
                raw_postings.push(RawPostingRec {
                    stem: stem_owned.clone(),
                    palette_id: pid,
                    weight: wt,
                    flags: fl,
                    base_con_tbl: pal.generic_base_con_tbl,
                });
                if !has_more {
                    break;
                }
            }
        }
        limits.validate_entry_count(zero_stems.len().saturating_add(raw_postings.len()))?;

        let goi_override_count = usize::from(cur.read_u16_le()?);
        for _ in 0..goi_override_count {
            let pidx = usize::try_from(cur.read_u32_le()?).unwrap_or(usize::MAX);
            let bcon = cur.read_u16_le()?;
            let rec = raw_postings.get_mut(pidx).ok_or_else(|| {
                SpacyError::InvalidInput(format!(
                    "SPJA0001 goi override index {pidx} out of bounds"
                ))
            })?;
            rec.base_con_tbl = bcon;
        }

        // Section 6: Front-coded `Rengo` stem-prefix groups
        let rengo_group_count = usize::from(cur.read_u16_le()?);
        let mut rengo_map: BTreeMap<String, Vec<RengoCombo>> = BTreeMap::new();
        let mut prev_rengo_bytes: Vec<u8> = Vec::new();
        let mut total_rengo_combos = 0usize;
        for _ in 0..rengo_group_count {
            let common = usize::from(cur.read_u8()?);
            let suf_len = usize::from(cur.read_u8()?);
            let suf = cur.read_bytes(suf_len)?;
            if common > prev_rengo_bytes.len() {
                return Err(SpacyError::InvalidInput(String::from(
                    "SPJA0001 Rengo front-coding prefix exceeds previous prefix length",
                )));
            }
            prev_rengo_bytes.truncate(common);
            prev_rengo_bytes.extend_from_slice(suf);
            let pref_str = std::str::from_utf8(&prev_rengo_bytes).map_err(|e| {
                SpacyError::InvalidInput(format!("SPJA0001 invalid UTF-8 Rengo prefix: {e}"))
            })?;
            let combo_count = usize::from(cur.read_u8()?);
            let mut combos = Vec::with_capacity(combo_count);
            for _ in 0..combo_count {
                total_rengo_combos += 1;
                let rwt = cur.read_u8()?;
                let pcount = usize::from(cur.read_u8()?);
                let mut parts = Vec::with_capacity(pcount);
                for _ in 0..pcount {
                    let sbl = cur.read_u8()?;
                    let pid = cur.read_u8()?;
                    let kf = cur.read_u8()?;
                    let wt = cur.read_u8()?;
                    let ctbl = cur.read_u16_le()?;
                    let fl = cur.read_u8()?;
                    let lem = cur.read_str_u8()?;
                    parts.push(RengoPart {
                        surf_byte_len: sbl,
                        palette_id: pid,
                        kform: kf,
                        weight: wt,
                        con_tbl: ctbl,
                        flags: fl,
                        explicit_lemma: (!lem.is_empty()).then(|| lem.into()),
                    });
                }
                let rengo_base_con_tbl = parts.last().and_then(|last_p| {
                    let lpal = palettes.get(usize::from(last_p.palette_id)).copied()?;
                    let (rktype, citation) = if lpal.ktype > 0 && last_p.kform == 0 {
                        let kt = katuyou_types.get(usize::from(lpal.ktype - 1))?;
                        (lpal.ktype, format!("{pref_str}{}", kt.kihon_gobi()))
                    } else {
                        (lpal.ktype, String::from(pref_str))
                    };
                    rengo_con_by_type_goi
                        .get(&(rktype, citation.clone()))
                        .or_else(|| rengo_con_by_type_goi.get(&(0, citation)))
                        .copied()
                });
                combos.push(RengoCombo {
                    rengo_weight: rwt,
                    rengo_base_con_tbl,
                    parts: Arc::from(parts),
                });
            }
            if !pref_str.is_empty() {
                rengo_map
                    .entry(String::from(pref_str))
                    .or_default()
                    .extend(combos);
            }
        }
        limits.validate_entry_count(
            zero_stems
                .len()
                .saturating_add(raw_postings.len())
                .saturating_add(total_rengo_combos),
        )?;

        // Build `stem_map` including Stage-1 normalized stem aliases and pre-expanded `-eえ` forms.
        let mut stem_map: BTreeMap<String, Vec<StemPosting>> = BTreeMap::new();
        for rec in &raw_postings {
            let pal = palettes[usize::from(rec.palette_id)];
            let ccost = lookup_class_cost(pal.hinsi, pal.bunrui);
            let word_cost = ccost.saturating_mul(i32::from(rec.weight));
            let base_posting = StemPosting {
                palette_id: rec.palette_id,
                fixed_kform: 0,
                flags: rec.flags,
                base_con_tbl: rec.base_con_tbl,
                word_cost,
                explicit_tag: None,
                explicit_lemma: None,
            };
            push_unique_stem_posting(
                stem_map.entry(rec.stem.clone()).or_default(),
                base_posting.clone(),
            );

            // Stage-1 normalized surface alias (e.g. fullwidth `（` -> `(`, `ＰＣ` -> `pc`).
            let norm_stem = normalize_stem_for_index(&rec.stem, &rewrite_table);
            if norm_stem != rec.stem
                && !norm_stem.is_empty()
                && !norm_stem.chars().any(char::is_whitespace)
            {
                push_unique_stem_posting(stem_map.entry(norm_stem).or_default(), base_posting);
            }

            // Pre-expand i-adjective `-eえ` (`エ基本形`: `すご -> すげえ`, `な -> ねえ`, `高 -> 高え`).
            if pal.ktype > 0
                && let Some(kt) = katuyou_types.get(usize::from(pal.ktype - 1))
            {
                let kihon_gobi = kt.kihon_gobi();
                for (f_zero, form) in kt.forms.iter().enumerate() {
                    if let Some(rest) = form.gobi.strip_prefix("-e")
                        && let Some(last_ch) = rec.stem.chars().next_back()
                    {
                        let prefix = &rec.stem[..rec.stem.len() - last_ch.len_utf8()];
                        let replaced_last = shift_hiragana_to_e_row(last_ch).unwrap_or(last_ch);
                        let mut e_surf = String::with_capacity(
                            prefix.len() + replaced_last.len_utf8() + rest.len(),
                        );
                        e_surf.push_str(prefix);
                        e_surf.push(replaced_last);
                        e_surf.push_str(rest);
                        let base_lemma = format!("{}{kihon_gobi}", rec.stem);
                        let f_id = u8::try_from(f_zero + 1).unwrap_or(1);
                        let e_posting = StemPosting {
                            palette_id: rec.palette_id,
                            fixed_kform: f_id,
                            flags: rec.flags,
                            base_con_tbl: rec.base_con_tbl,
                            word_cost,
                            explicit_tag: None,
                            explicit_lemma: Some(base_lemma.into_boxed_str()),
                        };
                        push_unique_stem_posting(stem_map.entry(e_surf).or_default(), e_posting);
                    }
                }
            }
        }

        let (stem_trie, stem_postings) = compile_posting_trie(stem_map)?;
        let (rengo_trie, rengo_groups) = compile_rengo_trie(rengo_map)?;

        let fukushi_con_tbl = generic_con_by_hb
            .get(&(HINSI_FUKUSHI, 0))
            .copied()
            .unwrap_or(0);
        let noun_generic_con_tbl = generic_con_by_hb
            .get(&(HINSI_MEISHI, 1))
            .copied()
            .unwrap_or(0);
        let propn_generic_con_tbl = generic_con_by_hb
            .get(&(HINSI_MEISHI, 3))
            .copied()
            .unwrap_or(noun_generic_con_tbl);

        Ok(Self {
            rewrite_table,
            oov_provider,
            matrix,
            scorer,
            class_costs: Arc::from(class_costs),
            katuyou_types: Arc::from(katuyou_types),
            palettes: Arc::from(palettes),
            rensetu: Arc::from(rensetu),
            zero_stems: Arc::from(zero_stems),
            stem_trie,
            stem_postings,
            user_trie: None,
            rengo_trie,
            rengo_groups,
            fukushi_con_tbl,
            noun_generic_con_tbl,
            propn_generic_con_tbl,
        })
    }

    /// Creates a minimal [`JapaneseLexicon`] equipped with default `Sudachi` normalization and OOV
    /// tables so custom [`JapaneseUserEntry`] items can run even when `bundled-dicts` is disabled.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if embedded minimal category definitions fail to compile.
    pub(crate) fn empty_with_sudachi_defaults(limits: &SegmenterLimits) -> Result<Self> {
        let _ = limits;
        let rewrite_table = JapaneseRewriteTable::default_sudachi();
        let char_table = CharCategoryTable::from_char_def_str(DEFAULT_MINIMAL_CHAR_DEF)?;
        let oov_provider =
            CharCategoryOovProvider::from_unk_def_str(char_table, DEFAULT_MINIMAL_UNK_DEF, None)?;
        let matrix = DenseConnectionMatrix::from_raw(1, 1, Arc::from([100_i16]))?;
        let scorer = StaticMatrixScorer::from_dense_matrix(matrix.clone())
            .with_weights(JUMAN_SCORER_WEIGHTS.0, JUMAN_SCORER_WEIGHTS.1);
        let palettes = vec![
            PaletteRow {
                hinsi: HINSI_MEISHI,
                bunrui: 1,
                ktype: 0,
                #[cfg(feature = "bundled-dicts")]
                generic_base_con_tbl: 0,
            },
            PaletteRow {
                hinsi: HINSI_MEISHI,
                bunrui: 3,
                ktype: 0,
                #[cfg(feature = "bundled-dicts")]
                generic_base_con_tbl: 0,
            },
        ];
        let rensetu = vec![RensetuContext {
            right_id: 0,
            left_id: 0,
        }];
        let empty_trie = SafeDoubleArrayTrie::empty();
        Ok(Self {
            rewrite_table,
            oov_provider,
            matrix,
            scorer,
            class_costs: Arc::from(vec![vec![0]]),
            katuyou_types: Arc::from([]),
            palettes: Arc::from(palettes),
            rensetu: Arc::from(rensetu),
            zero_stems: Arc::from([]),
            stem_trie: empty_trie.clone(),
            stem_postings: Arc::from([]),
            user_trie: None,
            rengo_trie: empty_trie,
            rengo_groups: Arc::from([]),
            fukushi_con_tbl: 0,
            noun_generic_con_tbl: 0,
            propn_generic_con_tbl: 0,
        })
    }

    /// Returns a cloned [`JapaneseLexicon`] augmented with `extra` user entries.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if any entry surface is empty or total entries exceed
    /// `limits.max_lexicon_entries`.
    pub(crate) fn with_user_entries(
        &self,
        extra: &[JapaneseUserEntry],
        limits: &SegmenterLimits,
    ) -> Result<Self> {
        if extra.is_empty() {
            return Ok(self.clone());
        }
        let mut user_map: BTreeMap<String, Vec<StemPosting>> = BTreeMap::new();

        let propn_pid = self
            .palettes
            .iter()
            .position(|p| p.hinsi == HINSI_MEISHI && (3..=6).contains(&p.bunrui))
            .unwrap_or(0);
        let noun_pid = self
            .palettes
            .iter()
            .position(|p| p.hinsi == HINSI_MEISHI && p.bunrui == 1)
            .unwrap_or(0);

        let base_count: usize = self.stem_postings.iter().map(Vec::len).sum();
        let mut total_count = base_count;
        for item in extra {
            let trimmed = item.surface.trim();
            if trimmed.is_empty() {
                return Err(SpacyError::InvalidInput(String::from(
                    "JapaneseUserEntry surface must not be empty",
                )));
            }
            total_count = total_count.saturating_add(1);
            limits.validate_entry_count(total_count)?;

            let is_propn = item.pos_tag.contains("固有名詞");
            let (pid, con_tbl) = if is_propn {
                (
                    u8::try_from(propn_pid).unwrap_or(0),
                    self.propn_generic_con_tbl,
                )
            } else {
                (
                    u8::try_from(noun_pid).unwrap_or(0),
                    self.noun_generic_con_tbl,
                )
            };
            let lem = item
                .lemma
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(trimmed);
            let posting = StemPosting {
                palette_id: pid,
                fixed_kform: 1,
                flags: 0,
                base_con_tbl: con_tbl,
                word_cost: item.word_cost,
                explicit_tag: Some(item.pos_tag.trim().into()),
                explicit_lemma: Some(lem.into()),
            };
            user_map
                .entry(String::from(trimmed))
                .or_default()
                .push(posting.clone());
            let norm_key = normalize_stem_for_index(trimmed, &self.rewrite_table);
            if norm_key != trimmed
                && !norm_key.is_empty()
                && !norm_key.chars().any(char::is_whitespace)
            {
                user_map.entry(norm_key).or_default().push(posting);
            }
        }

        let (utrie, upostings) = compile_posting_trie(user_map)?;
        let mut out = self.clone();
        out.user_trie = Some((utrie, upostings));
        Ok(out)
    }

    /// Borrows the compiled [`JapaneseRewriteTable`].
    #[must_use]
    pub(crate) const fn rewrite_table(&self) -> &Arc<JapaneseRewriteTable> {
        &self.rewrite_table
    }

    /// Borrows the [`CharCategoryTable`].
    #[must_use]
    pub(crate) const fn char_table(&self) -> &CharCategoryTable {
        self.oov_provider.char_table()
    }

    fn class_cost(&self, hinsi: u8, bunrui: u8) -> i64 {
        i64::from(
            self.class_costs
                .get(usize::from(hinsi))
                .and_then(|bl| bl.get(usize::from(bunrui)).or_else(|| bl.first()))
                .copied()
                .unwrap_or(100),
        )
    }

    fn rensetu_ctx(&self, con_tbl: u16) -> RensetuContext {
        self.rensetu
            .get(usize::from(con_tbl))
            .copied()
            .unwrap_or(RensetuContext {
                right_id: 0,
                left_id: 0,
            })
    }

    fn has_any_active_left_conn(&self, next_left_id: u16) -> bool {
        let lsize = self.matrix.lsize();
        (0..lsize).any(|prev_r| !self.matrix.is_prohibited(prev_r, next_left_id))
    }

    fn has_any_active_right_conn(&self, prev_right_id: u16) -> bool {
        let rsize = self.matrix.rsize();
        (0..rsize).any(|next_l| !self.matrix.is_prohibited(prev_right_id, next_l))
    }

    /// Builds the hybrid Japanese [`MorphLattice`] over normalized `text`, solves the optimal
    /// `(4, 1)`-weighted Viterbi path, and expands any clausal disambiguation `Rengo` idioms into
    /// their constituent morpheme nodes while keeping nominal compound `Rengo` nodes intact for
    /// downstream [`JapaneseSplitMode`](crate::engines::morph_lattice::JapaneseSplitMode) projection.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if candidate edges exceed
    /// `limits.max_lattice_edges_per_chunk` or the lattice is disconnected.
    pub(crate) fn build_and_solve_chunk(
        &self,
        text: &str,
        limits: &SegmenterLimits,
    ) -> Result<(MorphLattice, Vec<LatticeNode>)> {
        let mut lattice = MorphLattice::new(text.len(), 0, 0);
        if text.is_empty() {
            return Ok((lattice, Vec::new()));
        }

        let char_table = self.char_table();
        let mut visited_targets: BTreeSet<(usize, usize, bool)> = BTreeSet::new();
        let mut pred_allows_rendaku: Vec<bool> = Vec::new();
        let mut clausal_expansions: Vec<Arc<[LatticeNode]>> = Vec::new();
        let mut oov_buf: Vec<OovCandidate> = Vec::new();
        let mut next_lex_cid: u32 = 1;

        for pos in 0..text.len() {
            if !text.is_char_boundary(pos) {
                continue;
            }
            if pos > 0 && lattice.nodes_ending_at(pos).is_empty() {
                continue;
            }

            let mut target_start = pos;
            let mut had_space = false;
            for (rel, ch) in text[pos..].char_indices() {
                if char_table.is_space_char(ch) {
                    had_space = true;
                    target_start = pos + rel + ch.len_utf8();
                } else {
                    target_start = pos + rel;
                    break;
                }
            }

            if target_start >= text.len() {
                lattice.register_trailing_space_bridge(pos);
                continue;
            }

            if !visited_targets.insert((pos, target_start, had_space)) {
                continue;
            }

            let allow_rendaku = !had_space
                && target_start > 0
                && !is_katakana_rendaku_blocked(text, target_start)
                && lattice
                    .nodes_ending_at(pos)
                    .iter()
                    .any(|&pidx| pred_allows_rendaku.get(pidx).copied().unwrap_or(false));

            let mut has_dict_match = false;
            let tail = &text[target_start..];

            // 1. Zero-stem closed-class inflectional entries (`する`, `くる`, `来る`, `だ`, `ぬ`, `ます`, etc.)
            for zp in self.zero_stems.iter() {
                let Some(pal) = self.palettes.get(usize::from(zp.palette_id)).copied() else {
                    continue;
                };
                if pal.ktype == 0 {
                    continue;
                }
                let Some(kt) = self.katuyou_types.get(usize::from(pal.ktype - 1)) else {
                    continue;
                };
                let kihon_gobi = kt.kihon_gobi();
                for (f_zero, form) in kt.forms.iter().enumerate() {
                    if form.gobi.is_empty() || form.gobi.starts_with('-') {
                        continue;
                    }
                    if !tail.starts_with(form.gobi.as_ref()) {
                        continue;
                    }
                    has_dict_match = true;
                    let end_byte = target_start + form.gobi.len();
                    let f_id = u8::try_from(f_zero + 1).unwrap_or(1);
                    let con_tbl = zp
                        .base_con_tbl
                        .saturating_add(u16::try_from(f_zero).unwrap_or(0));
                    let ctx = self.rensetu_ctx(con_tbl);
                    let cid = alloc_cid(&mut next_lex_cid);
                    let node = build_single_morpheme_node(
                        text,
                        target_start..end_byte,
                        pos,
                        had_space,
                        ctx,
                        i64::from(zp.word_cost),
                        cid,
                        pal,
                        f_id,
                        &form.name,
                        "",
                        &form.gobi,
                        kihon_gobi,
                        zp.flags,
                        zp.explicit_tag.as_deref(),
                        zp.explicit_lemma.as_deref(),
                        "JUMAN_ZERO_STEM",
                    );
                    pred_allows_rendaku.push(node_allows_following_rendaku(
                        &text[target_start..end_byte],
                        pal.hinsi,
                        pal.bunrui,
                        f_id,
                    ));
                    lattice.insert_node(node, limits)?;
                }
            }

            // 2. Non-empty stem trie prefix matches
            for m in self.stem_trie.prefix_matches_at(text, target_start) {
                let stem_end = m.end_byte;
                let stem_slice = &text[target_start..stem_end];
                let rem = &text[stem_end..];
                let Some(group) = self.stem_postings.get(m.value as usize) else {
                    continue;
                };

                for sp in group {
                    if (sp.flags & FLAG_RENDAKU) != 0 && !allow_rendaku {
                        continue;
                    }
                    let Some(pal) = self.palettes.get(usize::from(sp.palette_id)).copied() else {
                        continue;
                    };

                    if pal.ktype == 0 || sp.fixed_kform != 0 {
                        has_dict_match = true;
                        let f_offset = u16::from(sp.fixed_kform.saturating_sub(1));
                        let con_tbl = sp.base_con_tbl.saturating_add(f_offset);
                        let ctx = self.rensetu_ctx(con_tbl);
                        let cid = alloc_cid(&mut next_lex_cid);
                        let node = build_single_morpheme_node(
                            text,
                            target_start..stem_end,
                            pos,
                            had_space,
                            ctx,
                            i64::from(sp.word_cost),
                            cid,
                            pal,
                            sp.fixed_kform,
                            "",
                            stem_slice,
                            "",
                            "",
                            sp.flags,
                            sp.explicit_tag.as_deref(),
                            sp.explicit_lemma.as_deref(),
                            "JUMAN_STEM",
                        );
                        pred_allows_rendaku.push(node_allows_following_rendaku(
                            stem_slice,
                            pal.hinsi,
                            pal.bunrui,
                            sp.fixed_kform,
                        ));
                        lattice.insert_node(node, limits)?;
                        continue;
                    }

                    let Some(kt) = self.katuyou_types.get(usize::from(pal.ktype - 1)) else {
                        continue;
                    };
                    let kihon_gobi = kt.kihon_gobi();
                    for (f_zero, form) in kt.forms.iter().enumerate() {
                        let matched_gobi = if let Some(rest) = form.gobi.strip_prefix("-e") {
                            // Hiragana-ending stems are pre-expanded into `stem_trie`; non-Hiragana
                            // stems (such as Kanji-stem `高` in `高い -> 高え`) match `rest` directly.
                            let last_is_hira = stem_slice
                                .chars()
                                .next_back()
                                .and_then(shift_hiragana_to_e_row)
                                .is_some();
                            if last_is_hira || !rem.starts_with(rest) {
                                continue;
                            }
                            rest
                        } else {
                            if !rem.starts_with(form.gobi.as_ref()) {
                                continue;
                            }
                            form.gobi.as_ref()
                        };

                        has_dict_match = true;
                        let end_byte = stem_end + matched_gobi.len();
                        let f_id = u8::try_from(f_zero + 1).unwrap_or(1);
                        let con_tbl = sp
                            .base_con_tbl
                            .saturating_add(u16::try_from(f_zero).unwrap_or(0));
                        let ctx = self.rensetu_ctx(con_tbl);
                        let cid = alloc_cid(&mut next_lex_cid);
                        let node = build_single_morpheme_node(
                            text,
                            target_start..end_byte,
                            pos,
                            had_space,
                            ctx,
                            i64::from(sp.word_cost),
                            cid,
                            pal,
                            f_id,
                            &form.name,
                            stem_slice,
                            matched_gobi,
                            kihon_gobi,
                            sp.flags,
                            sp.explicit_tag.as_deref(),
                            sp.explicit_lemma.as_deref(),
                            "JUMAN_KATUYOU",
                        );
                        pred_allows_rendaku.push(node_allows_following_rendaku(
                            &text[target_start..end_byte],
                            pal.hinsi,
                            pal.bunrui,
                            f_id,
                        ));
                        lattice.insert_node(node, limits)?;
                    }
                }
            }

            // 2b. Custom user-entry trie prefix matches (when configured)
            if let Some((ref utrie, ref upostings)) = self.user_trie {
                for m in utrie.prefix_matches_at(text, target_start) {
                    let user_end = m.end_byte;
                    let user_slice = &text[target_start..user_end];
                    let Some(group) = upostings.get(m.value as usize) else {
                        continue;
                    };
                    for up in group {
                        let Some(pal) = self.palettes.get(usize::from(up.palette_id)).copied()
                        else {
                            continue;
                        };
                        has_dict_match = true;
                        let ctx = self.rensetu_ctx(up.base_con_tbl);
                        let cid = alloc_cid(&mut next_lex_cid);
                        let node = build_single_morpheme_node(
                            text,
                            target_start..user_end,
                            pos,
                            had_space,
                            ctx,
                            i64::from(up.word_cost),
                            cid,
                            pal,
                            1,
                            "",
                            user_slice,
                            "",
                            "",
                            up.flags,
                            up.explicit_tag.as_deref(),
                            up.explicit_lemma.as_deref(),
                            "JA_USER_LEXICON",
                        );
                        pred_allows_rendaku.push(true);
                        lattice.insert_node(node, limits)?;
                    }
                }
            }

            // 3. `Rengo` multi-morpheme idioms & proper-noun compounds
            for m in self.rengo_trie.prefix_matches_at(text, target_start) {
                let prefix_end = m.end_byte;
                let Some(combos) = self.rengo_groups.get(m.value as usize) else {
                    continue;
                };
                for combo in combos {
                    if combo.parts.len() < 2 {
                        continue;
                    }
                    let last_part = &combo.parts[combo.parts.len() - 1];
                    let Some(last_pal) = self
                        .palettes
                        .get(usize::from(last_part.palette_id))
                        .copied()
                    else {
                        continue;
                    };

                    if last_pal.ktype > 0 && last_part.kform == 0 {
                        let Some(kt) = self.katuyou_types.get(usize::from(last_pal.ktype - 1))
                        else {
                            continue;
                        };
                        let kihon_gobi = kt.kihon_gobi();
                        let rem = &text[prefix_end..];
                        for (f_zero, form) in kt.forms.iter().enumerate() {
                            if form.gobi.starts_with('-')
                                || (last_part.surf_byte_len == 0 && form.gobi.is_empty())
                                || !rem.starts_with(form.gobi.as_ref())
                            {
                                continue;
                            }
                            let end_byte = prefix_end + form.gobi.len();
                            let f_id = u8::try_from(f_zero + 1).unwrap_or(1);
                            let last_con = last_part
                                .con_tbl
                                .saturating_add(u16::try_from(f_zero).unwrap_or(0));
                            has_dict_match = true;
                            self.insert_rengo_candidate(
                                text,
                                target_start..end_byte,
                                pos,
                                had_space,
                                combo,
                                Some((f_id, &form.name, &form.gobi, kihon_gobi, last_con)),
                                &mut next_lex_cid,
                                &mut clausal_expansions,
                                &mut pred_allows_rendaku,
                                &mut lattice,
                                limits,
                            )?;
                        }
                    } else {
                        has_dict_match = true;
                        self.insert_rengo_candidate(
                            text,
                            target_start..prefix_end,
                            pos,
                            had_space,
                            combo,
                            None,
                            &mut next_lex_cid,
                            &mut clausal_expansions,
                            &mut pred_allows_rendaku,
                            &mut lattice,
                            limits,
                        )?;
                    }
                }
            }

            // 4. JUMAN 7 runtime onomatopoeia mora patterns (`lib/const.h`)
            if let Some((ono_end, ono_weight)) = match_onomatopoeia_at(text, target_start) {
                has_dict_match = true;
                let ono_slice = &text[target_start..ono_end];
                let ctx = self.rensetu_ctx(self.fukushi_con_tbl);
                let word_cost = self.class_cost(HINSI_FUKUSHI, 0) * i64::from(ono_weight);
                let cid = alloc_cid(&mut next_lex_cid);
                let node = LatticeNode::new(
                    target_start..ono_end,
                    ctx.left_id,
                    ctx.right_id,
                    word_cost,
                    "JUMAN_ONOMATOPOEIA",
                )
                .with_canonical_id(cid)
                .with_space_bridge(pos, had_space)
                .with_tag("副詞")
                .with_lemma(ono_slice);
                pred_allows_rendaku.push(false);
                lattice.insert_node(node, limits)?;
            }

            // 5. Sudachi `CharCategoryOovProvider`
            oov_buf.clear();
            self.oov_provider
                .generate_at(text, target_start, has_dict_match, &mut oov_buf);
            for (oov_ord, cand) in oov_buf.iter().enumerate() {
                let oov_slice = &text[target_start..cand.end_byte];
                let node = if let Some(tpl) = self.oov_provider.templates().get(cand.template_index)
                {
                    let cid = OOV_CANONICAL_BASE_ID
                        .saturating_add(u32::try_from(cand.template_index).unwrap_or(0) * 16)
                        .saturating_add(u32::try_from(oov_ord).unwrap_or(0));
                    LatticeNode::new(
                        target_start..cand.end_byte,
                        tpl.left_id,
                        tpl.right_id,
                        i64::from(tpl.word_cost),
                        "SUDACHI_OOV",
                    )
                    .with_pos_id(tpl.pos_id)
                    .with_canonical_id(cid)
                    .with_space_bridge(pos, had_space)
                    .with_tag(tpl.tag.as_ref())
                    .with_lemma(oov_slice)
                    .with_unknown(true)
                } else {
                    LatticeNode::new(target_start..cand.end_byte, 0, 0, 10_000, "FALLBACK_OOV")
                        .with_canonical_id(u32::MAX)
                        .with_space_bridge(pos, had_space)
                        .with_tag("補助記号-一般")
                        .with_lemma(oov_slice)
                        .with_unknown(true)
                };
                pred_allows_rendaku.push(false);
                lattice.insert_node(node, limits)?;
            }
        }

        let raw_path = lattice.solve(&self.scorer)?;
        let mut expanded_path: Vec<LatticeNode> = Vec::with_capacity(raw_path.len() + 4);
        for node in raw_path {
            if (CLAUSAL_RENGO_BASE_ID..OOV_CANONICAL_BASE_ID).contains(&node.canonical_id) {
                let exp_idx = (node.canonical_id - CLAUSAL_RENGO_BASE_ID) as usize;
                if let Some(children) = clausal_expansions.get(exp_idx) {
                    for (c_idx, child) in children.iter().enumerate() {
                        let mut cnode = child.clone();
                        if c_idx == 0 {
                            cnode = cnode
                                .with_space_bridge(node.connect_from_byte, node.preceded_by_space);
                        }
                        expanded_path.push(cnode);
                    }
                    continue;
                }
            }
            expanded_path.push(node);
        }

        Ok((lattice, expanded_path))
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_rengo_candidate(
        &self,
        text: &str,
        full_span: std::ops::Range<usize>,
        connect_pos: usize,
        had_space: bool,
        combo: &RengoCombo,
        free_last: Option<(u8, &str, &str, &str, u16)>,
        next_lex_cid: &mut u32,
        clausal_expansions: &mut Vec<Arc<[LatticeNode]>>,
        pred_allows_rendaku: &mut Vec<bool>,
        lattice: &mut MorphLattice,
        limits: &SegmenterLimits,
    ) -> Result<()> {
        let rwt = i64::from(combo.rengo_weight);
        let mut cursor = full_span.start;
        let mut total_internal_score: i64 = 0;
        let mut prev_right_id: u16 = 0;
        let mut first_left_id: u16 = 0;
        let mut last_right_id: u16 = 0;
        let mut is_all_nominal = true;

        let mut child_nodes: Vec<LatticeNode> = Vec::with_capacity(combo.parts.len());
        let mut nominal_a_parts: Vec<LatticeSubPart> = Vec::with_capacity(combo.parts.len());

        for (idx, part) in combo.parts.iter().enumerate() {
            let is_last = idx + 1 == combo.parts.len();
            let Some(pal) = self.palettes.get(usize::from(part.palette_id)).copied() else {
                return Ok(());
            };
            if !is_nominal_rengo_part(pal.hinsi, pal.bunrui) {
                is_all_nominal = false;
            }

            let part_end = if is_last {
                full_span.end
            } else {
                cursor.saturating_add(usize::from(part.surf_byte_len))
            };
            if part_end <= cursor || part_end > full_span.end || !text.is_char_boundary(part_end) {
                return Ok(());
            }
            let part_span = cursor..part_end;
            let part_surf = &text[part_span.clone()];

            let (eff_kform, eff_fname, stem_s, gobi_s, kihon_s, eff_con_tbl) =
                if is_last && let Some((fid, fname, gobi, kihon, lcon)) = free_last {
                    let stem_end = cursor.saturating_add(usize::from(part.surf_byte_len));
                    if stem_end > part_end || !text.is_char_boundary(stem_end) {
                        return Ok(());
                    }
                    (fid, fname, &text[cursor..stem_end], gobi, kihon, lcon)
                } else {
                    let fname = if pal.ktype > 0 && part.kform > 0 {
                        self.katuyou_types
                            .get(usize::from(pal.ktype - 1))
                            .and_then(|kt| kt.forms.get(usize::from(part.kform - 1)))
                            .map_or("", |f| f.name.as_ref())
                    } else {
                        ""
                    };
                    (part.kform, fname, part_surf, "", "", part.con_tbl)
                };

            let ctx = self.rensetu_ctx(eff_con_tbl);
            let m_cost = self.class_cost(pal.hinsi, pal.bunrui) * i64::from(part.weight);
            if idx == 0 {
                first_left_id = ctx.left_id;
                total_internal_score = total_internal_score.saturating_add((m_cost * rwt) / 10);
            } else {
                let raw_conn = self
                    .matrix
                    .get(prev_right_id, ctx.left_id)
                    .unwrap_or(i16::MAX);
                let c_10x = if self.matrix.is_prohibited(prev_right_id, ctx.left_id)
                    || i64::from(raw_conn) > DEFAULT_JUMAN_CONN_COST_10X
                {
                    DEFAULT_JUMAN_CONN_COST_10X
                } else {
                    i64::from(raw_conn)
                };
                total_internal_score = total_internal_score
                    .saturating_add(((m_cost + c_10x * JUMAN_SCORER_WEIGHTS.0) * rwt) / 10);
            }
            prev_right_id = ctx.right_id;
            last_right_id = ctx.right_id;

            let child_cid = alloc_cid(next_lex_cid);
            let child = build_single_morpheme_node(
                text,
                part_span.clone(),
                cursor,
                false,
                ctx,
                m_cost,
                child_cid,
                pal,
                eff_kform,
                eff_fname,
                stem_s,
                gobi_s,
                kihon_s,
                part.flags,
                None,
                part.explicit_lemma.as_deref(),
                "JUMAN_RENGO_PART",
            );

            if is_all_nominal {
                let ctag = child.tag.as_deref().unwrap_or("名詞-普通名詞-一般");
                let clem = child.lemma.as_deref().unwrap_or(part_surf);
                nominal_a_parts.push(
                    LatticeSubPart::new(part_surf, ctag)
                        .with_lemma(clem)
                        .with_byte_len(part_span.len()),
                );
            }
            child_nodes.push(child);
            cursor = part_end;
        }

        if cursor != full_span.end {
            return Ok(());
        }

        // Apply JUMAN `check_matrix_left` / `check_matrix_right` Rengo-specific boundary rules (`juman_lib.c:1030,1072`).
        if let Some(base_rcon) = combo.rengo_base_con_tbl {
            let f_off =
                free_last.map_or(0_u16, |(fid, _, _, _, _)| u16::from(fid.saturating_sub(1)));
            let rcon_ctx = self.rensetu_ctx(base_rcon.saturating_add(f_off));
            if self.has_any_active_left_conn(rcon_ctx.left_id) {
                first_left_id = rcon_ctx.left_id;
            }
            if self.has_any_active_right_conn(rcon_ctx.right_id) {
                last_right_id = rcon_ctx.right_id;
            }
        }

        if is_all_nominal {
            let full_surf = &text[full_span.clone()];
            let last_tag = child_nodes
                .last()
                .and_then(|n| n.tag.as_deref())
                .unwrap_or("名詞-固有名詞-一般");
            let compound_tag = if last_tag.starts_with("接尾辞-名詞的") {
                "名詞-普通名詞-一般"
            } else {
                last_tag
            };
            let split_arc: Arc<[LatticeSubPart]> = Arc::from(nominal_a_parts);
            let cid = alloc_cid(next_lex_cid);
            let node = LatticeNode::new(
                full_span,
                first_left_id,
                last_right_id,
                total_internal_score,
                "JUMAN_NOMINAL_RENGO",
            )
            .with_canonical_id(cid)
            .with_space_bridge(connect_pos, had_space)
            .with_tag(compound_tag)
            .with_lemma(full_surf)
            .with_sub_parts(Arc::clone(&split_arc))
            .with_split_a(Arc::clone(&split_arc))
            .with_split_b(split_arc);
            pred_allows_rendaku.push(true);
            lattice.insert_node(node, limits)?;
        } else {
            let exp_idx = u32::try_from(clausal_expansions.len()).unwrap_or(0);
            let cid =
                (CLAUSAL_RENGO_BASE_ID.saturating_add(exp_idx)).min(OOV_CANONICAL_BASE_ID - 1);
            clausal_expansions.push(Arc::from(child_nodes));
            let node = LatticeNode::new(
                full_span,
                first_left_id,
                last_right_id,
                total_internal_score,
                "JUMAN_CLAUSAL_RENGO",
            )
            .with_canonical_id(cid)
            .with_space_bridge(connect_pos, had_space);
            pred_allows_rendaku.push(false);
            lattice.insert_node(node, limits)?;
        }

        Ok(())
    }
}

fn alloc_cid(counter: &mut u32) -> u32 {
    let cur = *counter;
    *counter = counter.saturating_add(1).min(CLAUSAL_RENGO_BASE_ID - 1);
    cur
}

#[cfg(feature = "bundled-dicts")]
fn push_unique_stem_posting(vec: &mut Vec<StemPosting>, cand: StemPosting) {
    let exists = vec.iter().any(|p| {
        p.palette_id == cand.palette_id
            && p.fixed_kform == cand.fixed_kform
            && p.flags == cand.flags
            && p.base_con_tbl == cand.base_con_tbl
            && p.word_cost == cand.word_cost
            && p.explicit_lemma == cand.explicit_lemma
    });
    if !exists {
        vec.push(cand);
    }
}

fn compile_posting_trie(
    stem_map: BTreeMap<String, Vec<StemPosting>>,
) -> Result<(SafeDoubleArrayTrie, Arc<[Vec<StemPosting>]>)> {
    let mut keys_storage: Vec<String> = Vec::with_capacity(stem_map.len());
    let mut groups: Vec<Vec<StemPosting>> = Vec::with_capacity(stem_map.len());
    for (k, v) in stem_map {
        if !k.is_empty() && !v.is_empty() {
            keys_storage.push(k);
            groups.push(v);
        }
    }
    let mut refs: Vec<(&str, u32)> = Vec::with_capacity(keys_storage.len());
    for (i, k) in keys_storage.iter().enumerate() {
        let id = u32::try_from(i).map_err(|_| {
            SpacyError::InvalidInput(String::from("Japanese stem group count exceeded u32::MAX"))
        })?;
        refs.push((k.as_str(), id));
    }
    let trie = SafeDoubleArrayTrie::from_sorted_entries(&refs)?;
    Ok((trie, Arc::from(groups)))
}

#[cfg(feature = "bundled-dicts")]
fn compile_rengo_trie(
    rengo_map: BTreeMap<String, Vec<RengoCombo>>,
) -> Result<(SafeDoubleArrayTrie, Arc<[Vec<RengoCombo>]>)> {
    let mut keys_storage: Vec<String> = Vec::with_capacity(rengo_map.len());
    let mut groups: Vec<Vec<RengoCombo>> = Vec::with_capacity(rengo_map.len());
    for (k, v) in rengo_map {
        if !k.is_empty() && !v.is_empty() {
            keys_storage.push(k);
            groups.push(v);
        }
    }
    let mut refs: Vec<(&str, u32)> = Vec::with_capacity(keys_storage.len());
    for (i, k) in keys_storage.iter().enumerate() {
        let id = u32::try_from(i).map_err(|_| {
            SpacyError::InvalidInput(String::from("Japanese Rengo group count exceeded u32::MAX"))
        })?;
        refs.push((k.as_str(), id));
    }
    let trie = SafeDoubleArrayTrie::from_sorted_entries(&refs)?;
    Ok((trie, Arc::from(groups)))
}

#[cfg(feature = "bundled-dicts")]
fn build_remapped_sudachi_oov_provider(
    char_table: CharCategoryTable,
    unk_def_str: &str,
    rensetu: &[RensetuContext],
    generic_con_by_hb: &BTreeMap<(u8, u8), u16>,
) -> Result<CharCategoryOovProvider> {
    let ctx_for = |h: u8, b: u8| -> RensetuContext {
        generic_con_by_hb
            .get(&(h, b))
            .or_else(|| generic_con_by_hb.get(&(h, 0)))
            .and_then(|&idx| rensetu.get(usize::from(idx)))
            .copied()
            .unwrap_or(RensetuContext {
                right_id: 0,
                left_id: 0,
            })
    };

    let suusi_ctx = ctx_for(HINSI_MEISHI, 7);
    let alpha_ctx = ctx_for(HINSI_MITEIGIGO, 3);
    let kata_ctx = ctx_for(HINSI_MITEIGIGO, 2);
    let etc_ctx = ctx_for(HINSI_MITEIGIGO, 1);

    let mut remapped_lines = String::with_capacity(unk_def_str.len());
    let mut rank_by_cat: BTreeMap<String, i32> = BTreeMap::new();

    for raw_line in unk_def_str.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.splitn(5, ',');
        let (Some(cat), Some(_lid), Some(_rid), Some(_wcost), Some(feat)) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            continue;
        };
        let cat = cat.trim();
        let rank = rank_by_cat.entry(String::from(cat)).or_insert(0);
        let cur_rank = *rank;
        *rank += 1;

        let (ctx, base_cost) = match cat {
            "NUMERIC" | "KANJINUMERIC" => (suusi_ctx, 400),
            "ALPHA" | "GREEK" | "CYRILLIC" => (alpha_ctx, 1_000),
            "KATAKANA" => (kata_ctx, 10_000),
            _ => (etc_ctx, 10_000),
        };
        let cost = base_cost + cur_rank * 200;
        remapped_lines.push_str(&format!(
            "{cat},{},{},{cost},{feat}\n",
            ctx.left_id, ctx.right_id
        ));
    }

    CharCategoryOovProvider::from_unk_def_str(char_table, &remapped_lines, None)
}

const fn is_nominal_rengo_part(hinsi: u8, bunrui: u8) -> bool {
    matches!(
        (hinsi, bunrui),
        (HINSI_MEISHI, 1..=7 | 9..=10)
            | (HINSI_SETTOUJI, 1)
            | (HINSI_SETSUBIJI, 1..=4)
    )
}

fn node_allows_following_rendaku(surface: &str, hinsi: u8, bunrui: u8, kform: u8) -> bool {
    match hinsi {
        HINSI_DOUSHI => kform == 8,
        HINSI_MEISHI => {
            if bunrui == 8 {
                return false;
            }
            // Reject single-Hiragana nouns to prevent false Rendaku after homophonous case particles.
            let mut chars = surface.chars();
            if let (Some(ch), None) = (chars.next(), chars.next())
                && ('\u{3041}'..='\u{309F}').contains(&ch)
            {
                return false;
            }
            true
        }
        HINSI_KEIYOUSHI => kform == 1,
        HINSI_SETSUBIJI => (1..=4).contains(&bunrui),
        _ => false,
    }
}

fn is_katakana_rendaku_blocked(text: &str, target_start: usize) -> bool {
    let Some(cur_ch) = text[target_start..].chars().next() else {
        return false;
    };
    let Some(prev_ch) = text[..target_start].chars().next_back() else {
        return false;
    };
    let is_kata = |c: char| ('\u{30A1}'..='\u{30FA}').contains(&c);
    is_kata(cur_ch) && (is_kata(prev_ch) || prev_ch == 'ー')
}

fn match_onomatopoeia_at(text: &str, start_byte: usize) -> Option<(usize, u8)> {
    let tail = text.get(start_byte..)?;
    let mut chars: [(usize, char); 6] = [(0, '\0'); 6];
    let mut count = 0usize;
    for item in tail.char_indices().take(6) {
        chars[count] = item;
        count += 1;
    }
    if count < 4 {
        return None;
    }
    let end_after = |char_count: usize| -> usize {
        if char_count < count {
            start_byte + chars[char_count].0
        } else {
            start_byte + tail.len()
        }
    };

    let c0 = chars[0].1;
    let c1 = chars[1].1;
    let c2 = chars[2].1;
    let c3 = chars[3].1;

    // 1. `ＨっＨり` (30) & 2. `ＨっＨＹり` (30)
    if is_onomatopoeia_h(c0) && c1 == 'っ' && is_onomatopoeia_h(c2) {
        if c3 == 'り' {
            return Some((end_after(4), 30));
        }
        if count >= 5 && is_hira_youon(c3) && chars[4].1 == 'り' {
            return Some((end_after(5), 30));
        }
    }
    // 3. `ＫッＫリ` (30) & 4. `ＫッＫＹリ` (30)
    if is_onomatopoeia_k(c0) && c1 == 'ッ' && is_onomatopoeia_k(c2) {
        if c3 == 'リ' {
            return Some((end_after(4), 30));
        }
        if count >= 5 && is_kata_youon(c3) && chars[4].1 == 'リ' {
            return Some((end_after(5), 30));
        }
    }
    // 5. `ＨＨっと` (24)
    if is_onomatopoeia_h(c0) && is_onomatopoeia_h(c1) && c2 == 'っ' && c3 == 'と' {
        return Some((end_after(4), 24));
    }
    // 6. `ＫＫっと` (20) & 7. `ＫＫッと` (20)
    if is_onomatopoeia_k(c0) && is_onomatopoeia_k(c1) && matches!(c2, 'っ' | 'ッ') && c3 == 'と'
    {
        return Some((end_after(4), 20));
    }
    None
}

const fn is_onomatopoeia_h(ch: char) -> bool {
    if ch < 'あ' || ch > 'わ' {
        return false;
    }
    !matches!(
        ch,
        'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'っ' | 'ゃ' | 'ゅ' | 'ょ' | 'ゎ'
    )
}

const fn is_onomatopoeia_k(ch: char) -> bool {
    if ch < 'ア' || ch > 'ヴ' {
        return false;
    }
    !matches!(
        ch,
        'ァ' | 'ィ'
            | 'ゥ'
            | 'ェ'
            | 'ォ'
            | 'ッ'
            | 'ャ'
            | 'ュ'
            | 'ョ'
            | 'ヮ'
            | 'ヰ'
            | 'ヱ'
            | 'ヲ'
            | 'ン'
    )
}

const fn is_hira_youon(ch: char) -> bool {
    matches!(ch, 'ゃ' | 'ゅ' | 'ょ')
}

const fn is_kata_youon(ch: char) -> bool {
    matches!(ch, 'ャ' | 'ュ' | 'ョ')
}

// ---------------------------------------------------------------------------
// JUMAN -> UniDic Tag Resolution & Compound Inflection `SplitMode::A` Splitter
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_single_morpheme_node(
    text: &str,
    span: std::ops::Range<usize>,
    connect_pos: usize,
    had_space: bool,
    ctx: RensetuContext,
    word_cost: i64,
    canonical_id: u32,
    pal: PaletteRow,
    kform: u8,
    form_name: &str,
    stem: &str,
    gobi: &str,
    kihon_gobi: &str,
    flags: u8,
    explicit_tag: Option<&str>,
    explicit_lemma: Option<&str>,
    rule_tag: &'static str,
) -> LatticeNode {
    let surface = &text[span.clone()];
    let primary_tag = explicit_tag.unwrap_or_else(|| {
        resolve_juman_unidic_tag(surface, stem, pal.hinsi, pal.bunrui, pal.ktype, flags)
    });

    let default_lemma = if let Some(lem) = explicit_lemma {
        String::from(lem)
    } else if matches!(pal.ktype, 25 | 28) && stem.is_empty() {
        match gobi {
            "です" | "っす" => String::from("です"),
            "でしょう" | "でしょ" | "っしょう" | "っしょ" => String::from("でしょう"),
            "だろう" | "だろ" | "やろう" | "やろ" => String::from("だろう"),
            "の" => String::from("の"),
            _ => format!("{stem}{kihon_gobi}"),
        }
    } else if (21..=24).contains(&pal.ktype) || pal.ktype == 29 {
        if stem.is_empty() {
            String::from(surface)
        } else {
            String::from(stem)
        }
    } else if pal.ktype > 0 && kform > 0 {
        format!("{stem}{kihon_gobi}")
    } else {
        String::from(surface)
    };

    let split_a = if explicit_tag.is_some() {
        Arc::from([])
    } else {
        build_compound_inflection_split_a(
            surface,
            stem,
            gobi,
            &default_lemma,
            primary_tag,
            pal.hinsi,
            pal.ktype,
            form_name,
        )
    };

    let mut node = LatticeNode::new(span, ctx.left_id, ctx.right_id, word_cost, rule_tag)
        .with_canonical_id(canonical_id)
        .with_space_bridge(connect_pos, had_space)
        .with_tag(primary_tag)
        .with_lemma(default_lemma);
    if !split_a.is_empty() {
        node = node
            .with_sub_parts(Arc::clone(&split_a))
            .with_split_a(split_a);
    }
    node
}

fn resolve_juman_unidic_tag(
    surface: &str,
    stem: &str,
    hinsi: u8,
    bunrui: u8,
    ktype: u8,
    flags: u8,
) -> &'static str {
    match hinsi {
        HINSI_TOKUSHU => match bunrui {
            1 => "補助記号-句点",
            2 => "補助記号-読点",
            3 => "補助記号-括弧開",
            4 => "補助記号-括弧閉",
            6 => "空白",
            _ => {
                if matches!(surface, "？" | "?" | "！" | "!") {
                    "補助記号-句点"
                } else {
                    "補助記号-一般"
                }
            }
        },
        HINSI_DOUSHI => {
            if (flags & FLAG_SUB_VERB) != 0 {
                "動詞-非自立可能"
            } else {
                "動詞-一般"
            }
        }
        HINSI_KEIYOUSHI => match ktype {
            18..=20 => {
                if (flags & FLAG_SUB_ADJ) != 0 {
                    "形容詞-非自立可能"
                } else {
                    "形容詞-一般"
                }
            }
            24 => "形状詞-タリ",
            _ => "形状詞-一般",
        },
        HINSI_HANTEISHI => "助動詞",
        HINSI_JODOUSHI => "助動詞",
        HINSI_MEISHI => {
            if (flags & FLAG_PRONOUN) != 0 {
                return "代名詞";
            }
            if (flags & FLAG_COUNTER_NOUN) != 0 {
                return "名詞-普通名詞-助数詞可能";
            }
            match bunrui {
                1 => {
                    if matches!(surface, "近く" | "遠く" | "多く") {
                        "名詞-普通名詞-副詞可能"
                    } else {
                        "名詞-普通名詞-一般"
                    }
                }
                2 => "名詞-普通名詞-サ変可能",
                3 | 6 => "名詞-固有名詞-一般",
                4 => {
                    if (flags & FLAG_PLACE_COUNTRY) != 0 {
                        "名詞-固有名詞-地名-国"
                    } else {
                        "名詞-固有名詞-地名-一般"
                    }
                }
                5 => {
                    if (flags & FLAG_PERSON_SEI) != 0 {
                        "名詞-固有名詞-人名-姓"
                    } else if (flags & FLAG_PERSON_MEI) != 0 {
                        "名詞-固有名詞-人名-名"
                    } else {
                        "名詞-固有名詞-人名-一般"
                    }
                }
                7 => "名詞-数詞",
                8 => {
                    if matches!(surface, "よう" | "様" | "そう") {
                        "形状詞-助動詞語幹"
                    } else {
                        "名詞-普通名詞-一般"
                    }
                }
                9 | 10 => "名詞-普通名詞-副詞可能",
                _ => "名詞-普通名詞-一般",
            }
        }
        HINSI_SHIJISHI => match bunrui {
            1 => "代名詞",
            2 => "連体詞",
            _ => "副詞",
        },
        HINSI_FUKUSHI => "副詞",
        HINSI_JOSHI => {
            match bunrui {
                1 => "助詞-格助詞",
                2 => {
                    if matches!(
                        surface,
                        "は" | "も" | "こそ" | "さえ" | "でも" | "しか" | "すら"
                    ) {
                        "助詞-係助詞"
                    } else if surface == "の" {
                        "助詞-準体助詞"
                    } else {
                        "助詞-副助詞"
                    }
                }
                3 => match surface {
                    "の" | "と" | "や" | "に" => "助詞-格助詞",
                    "も" => "助詞-係助詞",
                    "か" | "かも" | "やら" | "だの" | "なり" | "まで" | "より" | "きり"
                    | "っきり" => "助詞-副助詞",
                    "および" | "及び" | "ならびに" | "並びに" | "または" | "又は" | "また"
                    | "又" | "かつ" | "かつまた" | "もしくは" | "若しくは" | "あるいは"
                    | "或いは" | "ないしは" | "乃至は" | "ないし" | "乃至" | "そして"
                    | "それとも" => "接続詞",
                    "まま" => "名詞-普通名詞-副詞可能",
                    "なら" => "助動詞",
                    _ => "助詞-接続助詞",
                },
                4 => "助詞-終助詞",
                _ => "助詞-格助詞",
            }
        }
        HINSI_SETSUZOKUSHI => "接続詞",
        HINSI_RENTAISHI => "連体詞",
        HINSI_KANDOUSHI => "感動詞-一般",
        HINSI_SETTOUJI => "接頭辞",
        HINSI_SETSUBIJI => match bunrui {
            1 => {
                if matches!(
                    surface,
                    "さ" | "み" | "味" | "方" | "かた" | "手" | "ぶり" | "振り" | "っぷり" | "たて"
                ) {
                    "接尾辞-名詞的-一般"
                } else {
                    "接尾辞-名詞的-サ変可能"
                }
            }
            2 => "接尾辞-名詞的-一般",
            3 => "接尾辞-名詞的-助数詞",
            4 => "接尾辞-名詞的-副詞可能",
            5 => {
                if matches!(stem, "無い" | "ない" | "たい") {
                    "助動詞"
                } else if stem == "そう" {
                    "形状詞-助動詞語幹"
                } else if ktype >= 21 {
                    "接尾辞-形状詞的"
                } else {
                    "接尾辞-形容詞的"
                }
            }
            6 => {
                if ktype >= 21 {
                    "接尾辞-形状詞的"
                } else {
                    "接尾辞-形容詞的"
                }
            }
            7 => {
                if ktype == 31 || matches!(stem, "" | "れ" | "られ" | "せ" | "させ" | "しめ")
                {
                    "助動詞"
                } else if matches!(
                    stem,
                    "い" | "いけ"
                        | "お"
                        | "おけ"
                        | "居"
                        | "く"
                        | "来"
                        | "す"
                        | "な"
                        | "なれ"
                        | "み"
                        | "くれ"
                        | "しま"
                        | "しまえ"
                        | "もら"
                        | "もらえ"
                        | "くださ"
                        | "下さ"
                        | "なさ"
                        | "いらっしゃ"
                        | "え"
                        | "得"
                        | "う"
                        | "すぎ"
                        | "過ぎ"
                ) {
                    "動詞-非自立可能"
                } else {
                    "接尾辞-動詞的"
                }
            }
            _ => "接尾辞-名詞的-一般",
        },
        HINSI_MITEIGIGO if bunrui == 4 => "補助記号-一般",
        _ => "名詞-普通名詞-一般",
    }
}

#[allow(clippy::too_many_arguments)]
fn build_compound_inflection_split_a(
    surface: &str,
    stem: &str,
    gobi: &str,
    base_lemma: &str,
    primary_tag: &str,
    hinsi: u8,
    ktype: u8,
    form_name: &str,
) -> Arc<[LatticeSubPart]> {
    if surface == "ことだ" && hinsi == HINSI_JODOUSHI {
        return Arc::from([
            LatticeSubPart::new("こと", "名詞-普通名詞-一般")
                .with_lemma("こと")
                .with_byte_len("こと".len()),
            LatticeSubPart::new("だ", "助動詞")
                .with_lemma("だ")
                .with_byte_len("だ".len()),
        ]);
    }
    if ktype == 0 || (form_name.is_empty() && gobi.is_empty()) {
        return Arc::from([]);
    }

    let mut pieces: Vec<LatticeSubPart> = Vec::new();
    let push_part = |out: &mut Vec<LatticeSubPart>, form: &str, tag: &str, lem: &str| {
        if !form.is_empty() {
            out.push(
                LatticeSubPart::new(form, tag)
                    .with_lemma(lem)
                    .with_byte_len(form.len()),
            );
        }
    };

    match ktype {
        // Verbs (`KType 1..=17`)
        1..=17 => match form_name {
            "意志形" => {
                if matches!(ktype, 1 | 14..=17) {
                    if let Some(vpart) = surface.strip_suffix("よう")
                        && !vpart.is_empty()
                    {
                        push_part(&mut pieces, vpart, primary_tag, base_lemma);
                        push_part(&mut pieces, "よう", "助動詞", "よう");
                    }
                } else if let Some(vpart) = surface.strip_suffix('う')
                    && !vpart.is_empty()
                {
                    push_part(&mut pieces, vpart, primary_tag, base_lemma);
                    push_part(&mut pieces, "う", "助動詞", "う");
                }
            }
            "基本条件形" => {
                if let Some(vpart) = surface.strip_suffix('ば')
                    && !vpart.is_empty()
                {
                    push_part(&mut pieces, vpart, primary_tag, base_lemma);
                    push_part(&mut pieces, "ば", "助詞-接続助詞", "ば");
                }
            }
            "タ形" => {
                for suf in ["た", "だ"] {
                    if let Some(vpart) = surface.strip_suffix(suf)
                        && !vpart.is_empty()
                    {
                        push_part(&mut pieces, vpart, primary_tag, base_lemma);
                        push_part(&mut pieces, suf, "助動詞", "た");
                        break;
                    }
                }
            }
            "タ系推量形" => {
                for suf in ["たろう", "だろう"] {
                    if let Some(vpart) = surface.strip_suffix(suf)
                        && !vpart.is_empty()
                    {
                        push_part(&mut pieces, vpart, primary_tag, base_lemma);
                        push_part(&mut pieces, suf, "助動詞", suf);
                        break;
                    }
                }
            }
            "タ系省略推量形" => {
                for (suf, slem) in [("たろ", "たろう"), ("だろ", "だろう")] {
                    if let Some(vpart) = surface.strip_suffix(suf)
                        && !vpart.is_empty()
                    {
                        push_part(&mut pieces, vpart, primary_tag, base_lemma);
                        push_part(&mut pieces, suf, "助動詞", slem);
                        break;
                    }
                }
            }
            "タ系条件形" => {
                for suf in ["たら", "だら"] {
                    if let Some(vpart) = surface.strip_suffix(suf)
                        && !vpart.is_empty()
                    {
                        push_part(&mut pieces, vpart, primary_tag, base_lemma);
                        push_part(&mut pieces, suf, "助動詞", "た");
                        break;
                    }
                }
            }
            "タ系連用テ形" => {
                for suf in ["て", "で"] {
                    if let Some(vpart) = surface.strip_suffix(suf)
                        && !vpart.is_empty()
                    {
                        push_part(&mut pieces, vpart, primary_tag, base_lemma);
                        push_part(&mut pieces, suf, "助詞-接続助詞", "て");
                        break;
                    }
                }
            }
            "タ系連用タリ形" => {
                for suf in ["たり", "だり"] {
                    if let Some(vpart) = surface.strip_suffix(suf)
                        && !vpart.is_empty()
                    {
                        push_part(&mut pieces, vpart, primary_tag, base_lemma);
                        push_part(&mut pieces, suf, "助詞-副助詞", "たり");
                        break;
                    }
                }
            }
            _ => {}
        },
        // I-Adjectives (`KType 18..=20`)
        18..=20 => match form_name {
            "基本推量形" => {
                if let Some(apart) = surface.strip_suffix('う')
                    && !apart.is_empty()
                {
                    push_part(&mut pieces, apart, primary_tag, base_lemma);
                    push_part(&mut pieces, "う", "助動詞", "う");
                }
            }
            "基本条件形" => {
                if let Some(apart) = surface.strip_suffix('ば')
                    && !apart.is_empty()
                {
                    push_part(&mut pieces, apart, primary_tag, base_lemma);
                    push_part(&mut pieces, "ば", "助詞-接続助詞", "ば");
                }
            }
            "タ形" => {
                if let Some(apart) = surface.strip_suffix('た')
                    && !apart.is_empty()
                {
                    push_part(&mut pieces, apart, primary_tag, base_lemma);
                    push_part(&mut pieces, "た", "助動詞", "た");
                }
            }
            "タ系推量形" => {
                if let Some(apart) = surface.strip_suffix("たろう")
                    && !apart.is_empty()
                {
                    push_part(&mut pieces, apart, primary_tag, base_lemma);
                    push_part(&mut pieces, "たろう", "助動詞", "たろう");
                }
            }
            "タ系条件形" => {
                if let Some(apart) = surface.strip_suffix("たら")
                    && !apart.is_empty()
                {
                    push_part(&mut pieces, apart, primary_tag, base_lemma);
                    push_part(&mut pieces, "たら", "助動詞", "た");
                }
            }
            "タ系連用テ形" => {
                if let Some(apart) = surface.strip_suffix('て')
                    && !apart.is_empty()
                {
                    push_part(&mut pieces, apart, primary_tag, base_lemma);
                    push_part(&mut pieces, "て", "助詞-接続助詞", "て");
                }
            }
            "タ系連用タリ形" => {
                if let Some(apart) = surface.strip_suffix("たり")
                    && !apart.is_empty()
                {
                    push_part(&mut pieces, apart, primary_tag, base_lemma);
                    push_part(&mut pieces, "たり", "助詞-副助詞", "たり");
                }
            }
            _ => {}
        },
        // Na-Adjectives (`21..=23`), Copula (`25`), `助動詞だろう型` (`28`), `助動詞そうだ型` (`29`)
        21..=23 | 25 | 28 | 29 => {
            if !stem.is_empty() {
                let (stem_tag, stem_lem) = resolve_na_stem_tag_and_lemma(stem, hinsi, primary_tag);
                push_part(&mut pieces, stem, stem_tag, stem_lem);
            }
            append_copula_gobi_parts(gobi, &mut pieces);
        }
        // `タル形容詞` (`24`)
        24 if !stem.is_empty() && !gobi.is_empty() => {
            push_part(&mut pieces, stem, "形状詞-タリ", stem);
            push_part(&mut pieces, gobi, "助動詞", "たり");
        }
        // `助動詞ぬ型` (`27`)
        27 => match gobi {
            "ねば" => {
                push_part(&mut pieces, "ね", "助動詞", "ぬ");
                push_part(&mut pieces, "ば", "助詞-接続助詞", "ば");
            }
            "ざれば" => {
                push_part(&mut pieces, "ざれ", "助動詞", "ぬ");
                push_part(&mut pieces, "ば", "助詞-接続助詞", "ば");
            }
            "ないで" => {
                push_part(&mut pieces, "ない", "助動詞", "ない");
                push_part(&mut pieces, "で", "助詞-接続助詞", "で");
            }
            "ぬだろう" | "んだろう" => {
                if let Some(p) = gobi.strip_suffix("だろう") {
                    push_part(&mut pieces, p, "助動詞", "ぬ");
                    push_part(&mut pieces, "だろう", "助動詞", "だろう");
                }
            }
            "ぬだろ" | "んだろ" => {
                if let Some(p) = gobi.strip_suffix("だろ") {
                    push_part(&mut pieces, p, "助動詞", "ぬ");
                    push_part(&mut pieces, "だろ", "助動詞", "だろう");
                }
            }
            _ => {}
        },
        // `動詞性接尾辞ます型` (`31`: `ます`, `ございます`, `存じます`)
        31 => {
            if !stem.is_empty() {
                let slem = match stem {
                    "ござい" => "ござる",
                    "御座い" => "御座る",
                    "存じ" => "存ずる",
                    "ぞんじ" => "ぞんずる",
                    other => other,
                };
                push_part(&mut pieces, stem, "動詞-非自立可能", slem);
            }
            match gobi {
                "ましょう" => {
                    push_part(&mut pieces, "ましょ", "助動詞", "ます");
                    push_part(&mut pieces, "う", "助動詞", "う");
                }
                "ました" => {
                    push_part(&mut pieces, "まし", "助動詞", "ます");
                    push_part(&mut pieces, "た", "助動詞", "た");
                }
                "ましたら" => {
                    push_part(&mut pieces, "まし", "助動詞", "ます");
                    push_part(&mut pieces, "たら", "助動詞", "た");
                }
                "まして" => {
                    push_part(&mut pieces, "まし", "助動詞", "ます");
                    push_part(&mut pieces, "て", "助詞-接続助詞", "て");
                }
                "ましたり" => {
                    push_part(&mut pieces, "まし", "助動詞", "ます");
                    push_part(&mut pieces, "たり", "助詞-副助詞", "たり");
                }
                other if !other.is_empty() && !stem.is_empty() => {
                    push_part(&mut pieces, other, "助動詞", "ます");
                }
                _ => {}
            }
        }
        // `動詞性接尾辞うる型` (`32`: `うる`, `うれば`)
        32 if gobi == "うれば" => {
            if !stem.is_empty() {
                push_part(&mut pieces, stem, primary_tag, base_lemma);
            }
            push_part(&mut pieces, "うれ", "動詞-非自立可能", "うる");
            push_part(&mut pieces, "ば", "助詞-接続助詞", "ば");
        }
        _ => {}
    }

    if pieces.len() <= 1 {
        Arc::from([])
    } else {
        Arc::from(pieces)
    }
}

fn resolve_na_stem_tag_and_lemma<'a>(
    stem: &'a str,
    hinsi: u8,
    primary_tag: &'a str,
) -> (&'a str, &'a str) {
    if hinsi == HINSI_JODOUSHI {
        match stem {
            "よう" | "様" | "そう" | "みたい" | "ふう" => ("形状詞-助動詞語幹", stem),
            "の" | "ん" => ("助詞-準体助詞", stem),
            "ばかり" | "ばっかり" | "ばっか" => ("助詞-副助詞", stem),
            "べき" => ("助動詞", "べし"),
            "わけ" | "はず" | "つもり" => ("名詞-普通名詞-一般", stem),
            _ => ("助動詞", stem),
        }
    } else {
        (primary_tag, stem)
    }
}

fn append_copula_gobi_parts(gobi: &str, out: &mut Vec<LatticeSubPart>) {
    if gobi.is_empty() {
        return;
    }
    let push = |vec: &mut Vec<LatticeSubPart>, form: &str, tag: &str, lem: &str| {
        vec.push(
            LatticeSubPart::new(form, tag)
                .with_lemma(lem)
                .with_byte_len(form.len()),
        );
    };
    match gobi {
        "だ" | "な" | "に" | "で" | "なり" | "なる" | "じゃ" | "や" | "く" => {
            push(out, gobi, "助動詞", "だ");
        }
        "の" => push(out, "の", "助詞-格助詞", "の"),
        "だろう" | "だろ" | "やろう" | "やろ" => push(out, gobi, "助動詞", "だろう"),
        "ならば" | "なれば" => {
            if let Some(p) = gobi.strip_suffix('ば') {
                push(out, p, "助動詞", "だ");
                push(out, "ば", "助詞-接続助詞", "ば");
            }
        }
        "だった" | "やった" => {
            if let Some(p) = gobi.strip_suffix('た') {
                push(out, p, "助動詞", "だ");
                push(out, "た", "助動詞", "た");
            }
        }
        "だったら" | "やったら" => {
            if let Some(p) = gobi.strip_suffix("たら") {
                push(out, p, "助動詞", "だ");
                push(out, "たら", "助動詞", "た");
            }
        }
        "だったり" | "やったり" => {
            if let Some(p) = gobi.strip_suffix("たり") {
                push(out, p, "助動詞", "だ");
                push(out, "たり", "助詞-副助詞", "たり");
            }
        }
        "だったろう" | "だったろ" | "やったろう" | "やったろ" => {
            for suf in ["たろう", "たろ"] {
                if let Some(p) = gobi.strip_suffix(suf) {
                    push(out, p, "助動詞", "だ");
                    push(out, suf, "助動詞", "たろう");
                    break;
                }
            }
        }
        "である" | "であれ" | "であり" => {
            if let Some(rest) = gobi.strip_prefix('で') {
                push(out, "で", "助動詞", "だ");
                push(out, rest, "動詞-非自立可能", "ある");
            }
        }
        "であれば" => {
            push(out, "で", "助動詞", "だ");
            push(out, "あれ", "動詞-非自立可能", "ある");
            push(out, "ば", "助詞-接続助詞", "ば");
        }
        "であろう" => {
            push(out, "で", "助動詞", "だ");
            push(out, "あろ", "動詞-非自立可能", "ある");
            push(out, "う", "助動詞", "う");
        }
        "であろ" => {
            push(out, "で", "助動詞", "だ");
            push(out, "あろ", "動詞-非自立可能", "ある");
        }
        "であった" => {
            push(out, "で", "助動詞", "だ");
            push(out, "あっ", "動詞-非自立可能", "ある");
            push(out, "た", "助動詞", "た");
        }
        "であったら" => {
            push(out, "で", "助動詞", "だ");
            push(out, "あっ", "動詞-非自立可能", "ある");
            push(out, "たら", "助動詞", "た");
        }
        "であって" => {
            push(out, "で", "助動詞", "だ");
            push(out, "あっ", "動詞-非自立可能", "ある");
            push(out, "て", "助詞-接続助詞", "て");
        }
        "であったり" => {
            push(out, "で", "助動詞", "だ");
            push(out, "あっ", "動詞-非自立可能", "ある");
            push(out, "たり", "助詞-副助詞", "たり");
        }
        "であったろう" | "であったろ" => {
            if let Some(rest) = gobi.strip_prefix("であっ") {
                push(out, "で", "助動詞", "だ");
                push(out, "あっ", "動詞-非自立可能", "ある");
                push(out, rest, "助動詞", "たろう");
            }
        }
        "です" | "っす" => push(out, gobi, "助動詞", "です"),
        "でしょう" | "でしょ" | "っしょう" | "っしょ" => {
            push(out, gobi, "助動詞", "でしょう");
        }
        "でした" => {
            push(out, "でし", "助動詞", "です");
            push(out, "た", "助動詞", "た");
        }
        "でしたら" => {
            push(out, "でし", "助動詞", "です");
            push(out, "たら", "助動詞", "た");
        }
        "でして" => {
            push(out, "でし", "助動詞", "です");
            push(out, "て", "助詞-接続助詞", "て");
        }
        "でしたり" => {
            push(out, "でし", "助動詞", "です");
            push(out, "たり", "助詞-副助詞", "たり");
        }
        "でしたろう" | "でしたろ" => {
            if let Some(rest) = gobi.strip_prefix("でし") {
                push(out, "でし", "助動詞", "です");
                push(out, rest, "助動詞", "たろう");
            }
        }
        other => push(out, other, "助動詞", "だ"),
    }
}

// ---------------------------------------------------------------------------
// `spaCy` Japanese (`MIT`) `STOP_WORDS` (154), `TAG_MAP` (54), `TAG_ORTH_MAP`,
// `TAG_BIGRAM_MAP` (18), and `ja_like_num`
// ---------------------------------------------------------------------------

/// Canonical 154 Japanese stop words from `spacy/lang/ja/stop_words.py` (`MIT`), sorted lexicographically.
pub const JA_STOP_WORDS: &[&str] = &[
    "あ",
    "あっ",
    "あまり",
    "あり",
    "ある",
    "あるいは",
    "あれ",
    "い",
    "いい",
    "いう",
    "いく",
    "いずれ",
    "いっ",
    "いつ",
    "いる",
    "いわ",
    "うち",
    "え",
    "お",
    "おい",
    "おけ",
    "および",
    "おら",
    "おり",
    "か",
    "かけ",
    "かつ",
    "かつて",
    "かなり",
    "から",
    "が",
    "き",
    "きっかけ",
    "くる",
    "くん",
    "こ",
    "こう",
    "ここ",
    "こと",
    "この",
    "これ",
    "ご",
    "ごと",
    "さ",
    "さらに",
    "さん",
    "し",
    "しか",
    "しかし",
    "しまう",
    "しまっ",
    "しよう",
    "す",
    "すぐ",
    "すべて",
    "する",
    "ず",
    "せ",
    "せい",
    "せる",
    "そう",
    "そこ",
    "そして",
    "その",
    "それ",
    "それぞれ",
    "た",
    "たい",
    "ただし",
    "たち",
    "ため",
    "たら",
    "たり",
    "だ",
    "だけ",
    "だっ",
    "ち",
    "ちゃん",
    "つ",
    "つい",
    "つけ",
    "つつ",
    "て",
    "で",
    "でき",
    "できる",
    "です",
    "と",
    "とき",
    "ところ",
    "とっ",
    "とも",
    "どう",
    "な",
    "ない",
    "なお",
    "なかっ",
    "ながら",
    "なく",
    "なけれ",
    "なし",
    "なっ",
    "など",
    "なら",
    "なり",
    "なる",
    "に",
    "にて",
    "ぬ",
    "ね",
    "の",
    "のち",
    "のみ",
    "は",
    "はじめ",
    "ば",
    "ひと",
    "ぶり",
    "へ",
    "べき",
    "ほか",
    "ほとんど",
    "ほど",
    "ほぼ",
    "ま",
    "ます",
    "また",
    "まで",
    "まま",
    "み",
    "も",
    "もう",
    "もっ",
    "もと",
    "もの",
    "や",
    "やっ",
    "よ",
    "よう",
    "よく",
    "よっ",
    "より",
    "よる",
    "よれ",
    "ら",
    "らしい",
    "られ",
    "られる",
    "る",
    "れ",
    "れる",
    "を",
    "ん",
    "一",
];

/// Canonical 54 UniDic / UD Japanese POS tag mappings from `spacy/lang/ja/tag_map.py` (`MIT`), sorted by UTF-8 key.
pub const JA_TAG_MAP: &[(&str, Pos)] = &[
    ("代名詞", Pos::Pron),
    ("副詞", Pos::Adv),
    ("助動詞", Pos::Aux),
    ("助詞-係助詞", Pos::Adp),
    ("助詞-副助詞", Pos::Adp),
    ("助詞-接続助詞", Pos::Sconj),
    ("助詞-格助詞", Pos::Adp),
    ("助詞-準体助詞", Pos::Sconj),
    ("助詞-終助詞", Pos::Part),
    ("動詞-一般", Pos::Verb),
    ("動詞-非自立可能", Pos::Aux),
    ("名詞-助動詞語幹", Pos::Aux),
    ("名詞-固有名詞-一般", Pos::Propn),
    ("名詞-固有名詞-人名-一般", Pos::Propn),
    ("名詞-固有名詞-人名-名", Pos::Propn),
    ("名詞-固有名詞-人名-姓", Pos::Propn),
    ("名詞-固有名詞-地名-一般", Pos::Propn),
    ("名詞-固有名詞-地名-国", Pos::Propn),
    ("名詞-数詞", Pos::Num),
    ("名詞-普通名詞-サ変可能", Pos::Noun),
    ("名詞-普通名詞-サ変形状詞可能", Pos::Noun),
    ("名詞-普通名詞-一般", Pos::Noun),
    ("名詞-普通名詞-副詞可能", Pos::Noun),
    ("名詞-普通名詞-助数詞可能", Pos::Noun),
    ("名詞-普通名詞-形状詞可能", Pos::Noun),
    ("外国語", Pos::Propn),
    ("形容詞-一般", Pos::Adj),
    ("形容詞-非自立可能", Pos::Adj),
    ("形状詞-タリ", Pos::Adj),
    ("形状詞-一般", Pos::Adj),
    ("形状詞-助動詞語幹", Pos::Aux),
    ("感動詞-フィラー", Pos::Intj),
    ("感動詞-一般", Pos::Intj),
    ("接尾辞-動詞的", Pos::Part),
    ("接尾辞-名詞的-サ変可能", Pos::Noun),
    ("接尾辞-名詞的-一般", Pos::Noun),
    ("接尾辞-名詞的-副詞可能", Pos::Noun),
    ("接尾辞-名詞的-助数詞", Pos::Noun),
    ("接尾辞-形容詞的", Pos::Aux),
    ("接尾辞-形状詞的", Pos::Part),
    ("接続詞", Pos::Cconj),
    ("接頭辞", Pos::Noun),
    ("空白", Pos::Space),
    ("絵文字・記号等", Pos::Sym),
    ("補助記号-一般", Pos::Sym),
    ("補助記号-句点", Pos::Punct),
    ("補助記号-括弧閉", Pos::Punct),
    ("補助記号-括弧開", Pos::Punct),
    ("補助記号-読点", Pos::Punct),
    ("補助記号-ＡＡ-一般", Pos::Sym),
    ("補助記号-ＡＡ-顔文字", Pos::Punct),
    ("記号-一般", Pos::Noun),
    ("記号-文字", Pos::Noun),
    ("連体詞", Pos::Det),
];

/// Maps a UniDic hierarchical Japanese POS tag (or prefix hierarchy) to its Universal
/// Dependencies [`Pos`], defaulting to [`Pos::X`] for unknown tags.
#[must_use]
pub fn ja_tag_to_pos(tag: &str) -> Pos {
    let trimmed = tag.trim();
    if let Ok(idx) = JA_TAG_MAP.binary_search_by_key(&trimmed, |&(k, _)| k) {
        return JA_TAG_MAP[idx].1;
    }
    // Prefix fallback for external UniDic/IPADIC dictionaries carrying deeper sub-classifications.
    let mut candidate = trimmed;
    while let Some((parent, _)) = candidate.rsplit_once('-') {
        if let Ok(idx) = JA_TAG_MAP.binary_search_by_key(&parent, |&(k, _)| k) {
            return JA_TAG_MAP[idx].1;
        }
        candidate = parent;
    }
    match candidate {
        "名詞" => Pos::Noun,
        "動詞" => Pos::Verb,
        "形容詞" | "形状詞" => Pos::Adj,
        "副詞" => Pos::Adv,
        "助詞" => Pos::Adp,
        "助動詞" | "判定詞" => Pos::Aux,
        "接続詞" => Pos::Cconj,
        "連体詞" => Pos::Det,
        "感動詞" => Pos::Intj,
        "代名詞" => Pos::Pron,
        "接頭辞" | "接尾辞" => Pos::Noun,
        "記号" | "補助記号" | "特殊" => Pos::Punct,
        "空白" => Pos::Space,
        _ => Pos::X,
    }
}

fn lookup_tag_orth_override(tag: &str, orth: &str) -> Option<Pos> {
    match tag {
        // Preserve `Pos::Space` invariant across all whitespace tokens (`" "`, `"\u{3000}"`, etc.).
        "空白" if orth.chars().all(char::is_whitespace) => Some(Pos::Space),
        "助詞-副助詞" if orth == "たり" => Some(Pos::Part),
        "連体詞" => match orth {
            "あの" | "かの" | "この" | "その" | "どの" | "彼の" | "此の" | "其の" => {
                Some(Pos::Det)
            }
            "ある" | "こんな" | "そんな" | "どんな" | "あらゆる" => Some(Pos::Pron),
            _ => None,
        },
        _ => None,
    }
}

fn lookup_tag_bigram_override(tag: &str, next_tag: &str) -> Option<(Option<Pos>, Option<Pos>)> {
    match (tag, next_tag) {
        ("形容詞-非自立可能", "助詞-終助詞") => Some((Some(Pos::Aux), None)),
        ("名詞-普通名詞-形状詞可能", "助動詞") => Some((Some(Pos::Adj), None)),
        ("名詞-普通名詞-サ変可能", "動詞-非自立可能") => {
            Some((Some(Pos::Verb), Some(Pos::Aux)))
        }
        ("名詞-普通名詞-サ変形状詞可能", "動詞-非自立可能") => {
            Some((Some(Pos::Verb), Some(Pos::Aux)))
        }
        ("名詞-普通名詞-副詞可能", "動詞-非自立可能")
        | ("副詞", "動詞-非自立可能")
        | ("形容詞-一般", "動詞-非自立可能")
        | ("形容詞-非自立可能", "動詞-非自立可能")
        | ("接頭辞", "動詞-非自立可能")
        | ("助詞-係助詞", "動詞-非自立可能")
        | ("助詞-副助詞", "動詞-非自立可能")
        | ("助詞-格助詞", "動詞-非自立可能")
        | ("補助記号-読点", "動詞-非自立可能") => Some((None, Some(Pos::Verb))),
        ("形容詞-一般", "接尾辞-名詞的-一般") => Some((None, Some(Pos::Part))),
        ("助詞-格助詞", "形状詞-助動詞語幹") | ("連体詞", "形状詞-助動詞語幹") => {
            Some((None, Some(Pos::Noun)))
        }
        ("動詞-一般", "助詞-副助詞")
        | ("動詞-非自立可能", "助詞-副助詞")
        | ("助動詞", "助詞-副助詞") => Some((None, Some(Pos::Part))),
        _ => None,
    }
}

/// Resolves `(current_pos, next_pos_override)` for a Japanese token using `spaCy` `ja`'s
/// `TAG_ORTH_MAP` (preserving `Pos::Space` on whitespace tokens), 18-rule `TAG_BIGRAM_MAP`, and
/// 54-entry `TAG_MAP`.
#[must_use]
pub fn resolve_japanese_pos(orth: &str, tag: &str, next_tag: Option<&str>) -> (Pos, Option<Pos>) {
    if let Some(orth_pos) = lookup_tag_orth_override(tag, orth) {
        return (orth_pos, None);
    }
    if let Some(nt) = next_tag
        && let Some((cur_opt, next_opt)) = lookup_tag_bigram_override(tag, nt)
    {
        let cur = cur_opt.unwrap_or_else(|| ja_tag_to_pos(tag));
        return (cur, next_opt);
    }
    (ja_tag_to_pos(tag), None)
}

/// Applies context-sensitive Japanese Universal Dependencies [`Pos`] resolution across a sequence
/// of emitted [`RawMorphemeSpan`] items over `original_text`.
pub(crate) fn resolve_japanese_upos_sequence(original_text: &str, spans: &mut [RawMorphemeSpan]) {
    let mut pending_next: Option<Pos> = None;
    for idx in 0..spans.len() {
        if spans[idx].orig_span.end < spans.get(idx + 1).map_or(0, |s| s.orig_span.start) {
            // Intervening whitespace boundary resets cross-token bigram override propagation.
        }
        if let Some(forced) = pending_next.take() {
            spans[idx].upos = Some(forced);
            continue;
        }
        let orth = original_text
            .get(spans[idx].orig_span.clone())
            .unwrap_or("");
        let Some(cur_tag) = spans[idx].tag.as_deref() else {
            continue;
        };
        let next_adjacent_tag = spans.get(idx + 1).and_then(|next| {
            (spans[idx].orig_span.end == next.orig_span.start)
                .then_some(next.tag.as_deref())
                .flatten()
        });
        let (resolved, carry) = resolve_japanese_pos(orth, cur_tag, next_adjacent_tag);
        spans[idx].upos = Some(resolved);
        pending_next = carry;
    }
}

/// Precision Japanese `LIKE_NUM` predicate supporting half/fullwidth signed decimals, 3-digit
/// grouped numerals, fractions (`1/2`, `３／４`), standard Kanji positional numerals (`零, 〇,
/// 一..九, 十, 百, 千, 万, 億, 兆, 京, 垓`), and Japanese financial Kanji numerals (`壱, 弐, 参, 拾`).
#[must_use]
pub fn ja_like_num(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let body = trimmed
        .strip_prefix(['+', '-', '＋', '－', '±'])
        .unwrap_or(trimmed);
    if body.is_empty() {
        return false;
    }
    for sep in ['/', '／'] {
        if let Some((lhs, rhs)) = body.split_once(sep) {
            return !lhs.is_empty()
                && !rhs.is_empty()
                && is_unsigned_japanese_numeral(lhs)
                && is_unsigned_japanese_numeral(rhs);
        }
    }
    is_unsigned_japanese_numeral(body)
}

fn is_unsigned_japanese_numeral(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    if NumericParser::parse_str(s).is_some() {
        return true;
    }
    s.chars().all(is_extended_japanese_kanji_numeral)
}

const fn is_extended_japanese_kanji_numeral(ch: char) -> bool {
    matches!(
        ch,
        '零' | '〇'
            | '一'
            | '二'
            | '三'
            | '四'
            | '五'
            | '六'
            | '七'
            | '八'
            | '九'
            | '十'
            | '百'
            | '千'
            | '万'
            | '億'
            | '兆'
            | '京'
            | '垓'
            | '壱'
            | '弐'
            | '参'
            | '肆'
            | '伍'
            | '陸'
            | '漆'
            | '捌'
            | '玖'
            | '拾'
            | '陌'
            | '阡'
            | '萬'
            | '廿'
            | '卅'
    )
}

static NFKC_KEYS: [u32; 4861] = [
    0x00AA, 0x00B2, 0x00B3, 0x00B5, 0x00B9, 0x00BA, 0x00BC, 0x00BD, 0x00BE, 0x0132, 0x0133, 0x013F,
    0x0140, 0x0149, 0x017F, 0x01C4, 0x01C5, 0x01C6, 0x01C7, 0x01C8, 0x01C9, 0x01CA, 0x01CB, 0x01CC,
    0x01F1, 0x01F2, 0x01F3, 0x02B0, 0x02B1, 0x02B2, 0x02B3, 0x02B4, 0x02B5, 0x02B6, 0x02B7, 0x02B8,
    0x02E0, 0x02E1, 0x02E2, 0x02E3, 0x02E4, 0x0340, 0x0341, 0x0343, 0x0344, 0x0374, 0x037E, 0x0387,
    0x03D0, 0x03D1, 0x03D2, 0x03D3, 0x03D4, 0x03D5, 0x03D6, 0x03F0, 0x03F1, 0x03F2, 0x03F4, 0x03F5,
    0x03F9, 0x0587, 0x0675, 0x0676, 0x0677, 0x0678, 0x0958, 0x0959, 0x095A, 0x095B, 0x095C, 0x095D,
    0x095E, 0x095F, 0x09DC, 0x09DD, 0x09DF, 0x0A33, 0x0A36, 0x0A59, 0x0A5A, 0x0A5B, 0x0A5E, 0x0B5C,
    0x0B5D, 0x0E33, 0x0EB3, 0x0EDC, 0x0EDD, 0x0F0C, 0x0F43, 0x0F4D, 0x0F52, 0x0F57, 0x0F5C, 0x0F69,
    0x0F73, 0x0F75, 0x0F76, 0x0F77, 0x0F78, 0x0F79, 0x0F81, 0x0F93, 0x0F9D, 0x0FA2, 0x0FA7, 0x0FAC,
    0x0FB9, 0x10FC, 0x1D2C, 0x1D2D, 0x1D2E, 0x1D30, 0x1D31, 0x1D32, 0x1D33, 0x1D34, 0x1D35, 0x1D36,
    0x1D37, 0x1D38, 0x1D39, 0x1D3A, 0x1D3C, 0x1D3D, 0x1D3E, 0x1D3F, 0x1D40, 0x1D41, 0x1D42, 0x1D43,
    0x1D44, 0x1D45, 0x1D46, 0x1D47, 0x1D48, 0x1D49, 0x1D4A, 0x1D4B, 0x1D4C, 0x1D4D, 0x1D4F, 0x1D50,
    0x1D51, 0x1D52, 0x1D53, 0x1D54, 0x1D55, 0x1D56, 0x1D57, 0x1D58, 0x1D59, 0x1D5A, 0x1D5B, 0x1D5C,
    0x1D5D, 0x1D5E, 0x1D5F, 0x1D60, 0x1D61, 0x1D62, 0x1D63, 0x1D64, 0x1D65, 0x1D66, 0x1D67, 0x1D68,
    0x1D69, 0x1D6A, 0x1D78, 0x1D9B, 0x1D9C, 0x1D9D, 0x1D9E, 0x1D9F, 0x1DA0, 0x1DA1, 0x1DA2, 0x1DA3,
    0x1DA4, 0x1DA5, 0x1DA6, 0x1DA7, 0x1DA8, 0x1DA9, 0x1DAA, 0x1DAB, 0x1DAC, 0x1DAD, 0x1DAE, 0x1DAF,
    0x1DB0, 0x1DB1, 0x1DB2, 0x1DB3, 0x1DB4, 0x1DB5, 0x1DB6, 0x1DB7, 0x1DB8, 0x1DB9, 0x1DBA, 0x1DBB,
    0x1DBC, 0x1DBD, 0x1DBE, 0x1DBF, 0x1E9A, 0x1E9B, 0x1F71, 0x1F73, 0x1F75, 0x1F77, 0x1F79, 0x1F7B,
    0x1F7D, 0x1FBB, 0x1FBE, 0x1FC9, 0x1FCB, 0x1FD3, 0x1FDB, 0x1FE3, 0x1FEB, 0x1FEF, 0x1FF9, 0x1FFB,
    0x2011, 0x2024, 0x2025, 0x2026, 0x2033, 0x2034, 0x2036, 0x2037, 0x203C, 0x2047, 0x2048, 0x2049,
    0x2057, 0x2070, 0x2071, 0x2074, 0x2075, 0x2076, 0x2077, 0x2078, 0x2079, 0x207A, 0x207B, 0x207C,
    0x207D, 0x207E, 0x207F, 0x2080, 0x2081, 0x2082, 0x2083, 0x2084, 0x2085, 0x2086, 0x2087, 0x2088,
    0x2089, 0x208A, 0x208B, 0x208C, 0x208D, 0x208E, 0x2090, 0x2091, 0x2092, 0x2093, 0x2094, 0x2095,
    0x2096, 0x2097, 0x2098, 0x2099, 0x209A, 0x209B, 0x209C, 0x20A8, 0x2100, 0x2101, 0x2102, 0x2103,
    0x2105, 0x2106, 0x2107, 0x2109, 0x210A, 0x210B, 0x210C, 0x210D, 0x210E, 0x210F, 0x2110, 0x2111,
    0x2112, 0x2113, 0x2115, 0x2116, 0x2119, 0x211A, 0x211B, 0x211C, 0x211D, 0x2120, 0x2121, 0x2122,
    0x2124, 0x2126, 0x2128, 0x212A, 0x212B, 0x212C, 0x212D, 0x212F, 0x2130, 0x2131, 0x2133, 0x2134,
    0x2135, 0x2136, 0x2137, 0x2138, 0x2139, 0x213B, 0x213C, 0x213D, 0x213E, 0x213F, 0x2140, 0x2145,
    0x2146, 0x2147, 0x2148, 0x2149, 0x2150, 0x2151, 0x2152, 0x2153, 0x2154, 0x2155, 0x2156, 0x2157,
    0x2158, 0x2159, 0x215A, 0x215B, 0x215C, 0x215D, 0x215E, 0x215F, 0x2160, 0x2161, 0x2162, 0x2163,
    0x2164, 0x2165, 0x2166, 0x2167, 0x2168, 0x2169, 0x216A, 0x216B, 0x216C, 0x216D, 0x216E, 0x216F,
    0x2170, 0x2171, 0x2172, 0x2173, 0x2174, 0x2175, 0x2176, 0x2177, 0x2178, 0x2179, 0x217A, 0x217B,
    0x217C, 0x217D, 0x217E, 0x217F, 0x2189, 0x222C, 0x222D, 0x222F, 0x2230, 0x2329, 0x232A, 0x2460,
    0x2461, 0x2462, 0x2463, 0x2464, 0x2465, 0x2466, 0x2467, 0x2468, 0x2469, 0x246A, 0x246B, 0x246C,
    0x246D, 0x246E, 0x246F, 0x2470, 0x2471, 0x2472, 0x2473, 0x2474, 0x2475, 0x2476, 0x2477, 0x2478,
    0x2479, 0x247A, 0x247B, 0x247C, 0x247D, 0x247E, 0x247F, 0x2480, 0x2481, 0x2482, 0x2483, 0x2484,
    0x2485, 0x2486, 0x2487, 0x2488, 0x2489, 0x248A, 0x248B, 0x248C, 0x248D, 0x248E, 0x248F, 0x2490,
    0x2491, 0x2492, 0x2493, 0x2494, 0x2495, 0x2496, 0x2497, 0x2498, 0x2499, 0x249A, 0x249B, 0x249C,
    0x249D, 0x249E, 0x249F, 0x24A0, 0x24A1, 0x24A2, 0x24A3, 0x24A4, 0x24A5, 0x24A6, 0x24A7, 0x24A8,
    0x24A9, 0x24AA, 0x24AB, 0x24AC, 0x24AD, 0x24AE, 0x24AF, 0x24B0, 0x24B1, 0x24B2, 0x24B3, 0x24B4,
    0x24B5, 0x24B6, 0x24B7, 0x24B8, 0x24B9, 0x24BA, 0x24BB, 0x24BC, 0x24BD, 0x24BE, 0x24BF, 0x24C0,
    0x24C1, 0x24C2, 0x24C3, 0x24C4, 0x24C5, 0x24C6, 0x24C7, 0x24C8, 0x24C9, 0x24CA, 0x24CB, 0x24CC,
    0x24CD, 0x24CE, 0x24CF, 0x24D0, 0x24D1, 0x24D2, 0x24D3, 0x24D4, 0x24D5, 0x24D6, 0x24D7, 0x24D8,
    0x24D9, 0x24DA, 0x24DB, 0x24DC, 0x24DD, 0x24DE, 0x24DF, 0x24E0, 0x24E1, 0x24E2, 0x24E3, 0x24E4,
    0x24E5, 0x24E6, 0x24E7, 0x24E8, 0x24E9, 0x24EA, 0x2A0C, 0x2A74, 0x2A75, 0x2A76, 0x2ADC, 0x2C7C,
    0x2C7D, 0x2D6F, 0x2E9F, 0x2EF3, 0x2F00, 0x2F01, 0x2F02, 0x2F03, 0x2F04, 0x2F05, 0x2F06, 0x2F07,
    0x2F08, 0x2F09, 0x2F0A, 0x2F0B, 0x2F0C, 0x2F0D, 0x2F0E, 0x2F0F, 0x2F10, 0x2F11, 0x2F12, 0x2F13,
    0x2F14, 0x2F15, 0x2F16, 0x2F17, 0x2F18, 0x2F19, 0x2F1A, 0x2F1B, 0x2F1C, 0x2F1D, 0x2F1E, 0x2F1F,
    0x2F20, 0x2F21, 0x2F22, 0x2F23, 0x2F24, 0x2F25, 0x2F26, 0x2F27, 0x2F28, 0x2F29, 0x2F2A, 0x2F2B,
    0x2F2C, 0x2F2D, 0x2F2E, 0x2F2F, 0x2F30, 0x2F31, 0x2F32, 0x2F33, 0x2F34, 0x2F35, 0x2F36, 0x2F37,
    0x2F38, 0x2F39, 0x2F3A, 0x2F3B, 0x2F3C, 0x2F3D, 0x2F3E, 0x2F3F, 0x2F40, 0x2F41, 0x2F42, 0x2F43,
    0x2F44, 0x2F45, 0x2F46, 0x2F47, 0x2F48, 0x2F49, 0x2F4A, 0x2F4B, 0x2F4C, 0x2F4D, 0x2F4E, 0x2F4F,
    0x2F50, 0x2F51, 0x2F52, 0x2F53, 0x2F54, 0x2F55, 0x2F56, 0x2F57, 0x2F58, 0x2F59, 0x2F5A, 0x2F5B,
    0x2F5C, 0x2F5D, 0x2F5E, 0x2F5F, 0x2F60, 0x2F61, 0x2F62, 0x2F63, 0x2F64, 0x2F65, 0x2F66, 0x2F67,
    0x2F68, 0x2F69, 0x2F6A, 0x2F6B, 0x2F6C, 0x2F6D, 0x2F6E, 0x2F6F, 0x2F70, 0x2F71, 0x2F72, 0x2F73,
    0x2F74, 0x2F75, 0x2F76, 0x2F77, 0x2F78, 0x2F79, 0x2F7A, 0x2F7B, 0x2F7C, 0x2F7D, 0x2F7E, 0x2F7F,
    0x2F80, 0x2F81, 0x2F82, 0x2F83, 0x2F84, 0x2F85, 0x2F86, 0x2F87, 0x2F88, 0x2F89, 0x2F8A, 0x2F8B,
    0x2F8C, 0x2F8D, 0x2F8E, 0x2F8F, 0x2F90, 0x2F91, 0x2F92, 0x2F93, 0x2F94, 0x2F95, 0x2F96, 0x2F97,
    0x2F98, 0x2F99, 0x2F9A, 0x2F9B, 0x2F9C, 0x2F9D, 0x2F9E, 0x2F9F, 0x2FA0, 0x2FA1, 0x2FA2, 0x2FA3,
    0x2FA4, 0x2FA5, 0x2FA6, 0x2FA7, 0x2FA8, 0x2FA9, 0x2FAA, 0x2FAB, 0x2FAC, 0x2FAD, 0x2FAE, 0x2FAF,
    0x2FB0, 0x2FB1, 0x2FB2, 0x2FB3, 0x2FB4, 0x2FB5, 0x2FB6, 0x2FB7, 0x2FB8, 0x2FB9, 0x2FBA, 0x2FBB,
    0x2FBC, 0x2FBD, 0x2FBE, 0x2FBF, 0x2FC0, 0x2FC1, 0x2FC2, 0x2FC3, 0x2FC4, 0x2FC5, 0x2FC6, 0x2FC7,
    0x2FC8, 0x2FC9, 0x2FCA, 0x2FCB, 0x2FCC, 0x2FCD, 0x2FCE, 0x2FCF, 0x2FD0, 0x2FD1, 0x2FD2, 0x2FD3,
    0x2FD4, 0x2FD5, 0x3036, 0x3038, 0x3039, 0x303A, 0x309F, 0x30FF, 0x3131, 0x3132, 0x3133, 0x3134,
    0x3135, 0x3136, 0x3137, 0x3138, 0x3139, 0x313A, 0x313B, 0x313C, 0x313D, 0x313E, 0x313F, 0x3140,
    0x3141, 0x3142, 0x3143, 0x3144, 0x3145, 0x3146, 0x3147, 0x3148, 0x3149, 0x314A, 0x314B, 0x314C,
    0x314D, 0x314E, 0x314F, 0x3150, 0x3151, 0x3152, 0x3153, 0x3154, 0x3155, 0x3156, 0x3157, 0x3158,
    0x3159, 0x315A, 0x315B, 0x315C, 0x315D, 0x315E, 0x315F, 0x3160, 0x3161, 0x3162, 0x3163, 0x3164,
    0x3165, 0x3166, 0x3167, 0x3168, 0x3169, 0x316A, 0x316B, 0x316C, 0x316D, 0x316E, 0x316F, 0x3170,
    0x3171, 0x3172, 0x3173, 0x3174, 0x3175, 0x3176, 0x3177, 0x3178, 0x3179, 0x317A, 0x317B, 0x317C,
    0x317D, 0x317E, 0x317F, 0x3180, 0x3181, 0x3182, 0x3183, 0x3184, 0x3185, 0x3186, 0x3187, 0x3188,
    0x3189, 0x318A, 0x318B, 0x318C, 0x318D, 0x318E, 0x3192, 0x3193, 0x3194, 0x3195, 0x3196, 0x3197,
    0x3198, 0x3199, 0x319A, 0x319B, 0x319C, 0x319D, 0x319E, 0x319F, 0x3200, 0x3201, 0x3202, 0x3203,
    0x3204, 0x3205, 0x3206, 0x3207, 0x3208, 0x3209, 0x320A, 0x320B, 0x320C, 0x320D, 0x320E, 0x320F,
    0x3210, 0x3211, 0x3212, 0x3213, 0x3214, 0x3215, 0x3216, 0x3217, 0x3218, 0x3219, 0x321A, 0x321B,
    0x321C, 0x321D, 0x321E, 0x3220, 0x3221, 0x3222, 0x3223, 0x3224, 0x3225, 0x3226, 0x3227, 0x3228,
    0x3229, 0x322A, 0x322B, 0x322C, 0x322D, 0x322E, 0x322F, 0x3230, 0x3231, 0x3232, 0x3233, 0x3234,
    0x3235, 0x3236, 0x3237, 0x3238, 0x3239, 0x323A, 0x323B, 0x323C, 0x323D, 0x323E, 0x323F, 0x3240,
    0x3241, 0x3242, 0x3243, 0x3244, 0x3245, 0x3246, 0x3247, 0x3250, 0x3251, 0x3252, 0x3253, 0x3254,
    0x3255, 0x3256, 0x3257, 0x3258, 0x3259, 0x325A, 0x325B, 0x325C, 0x325D, 0x325E, 0x325F, 0x3260,
    0x3261, 0x3262, 0x3263, 0x3264, 0x3265, 0x3266, 0x3267, 0x3268, 0x3269, 0x326A, 0x326B, 0x326C,
    0x326D, 0x326E, 0x326F, 0x3270, 0x3271, 0x3272, 0x3273, 0x3274, 0x3275, 0x3276, 0x3277, 0x3278,
    0x3279, 0x327A, 0x327B, 0x327C, 0x327D, 0x327E, 0x3280, 0x3281, 0x3282, 0x3283, 0x3284, 0x3285,
    0x3286, 0x3287, 0x3288, 0x3289, 0x328A, 0x328B, 0x328C, 0x328D, 0x328E, 0x328F, 0x3290, 0x3291,
    0x3292, 0x3293, 0x3294, 0x3295, 0x3296, 0x3297, 0x3298, 0x3299, 0x329A, 0x329B, 0x329C, 0x329D,
    0x329E, 0x329F, 0x32A0, 0x32A1, 0x32A2, 0x32A3, 0x32A4, 0x32A5, 0x32A6, 0x32A7, 0x32A8, 0x32A9,
    0x32AA, 0x32AB, 0x32AC, 0x32AD, 0x32AE, 0x32AF, 0x32B0, 0x32B1, 0x32B2, 0x32B3, 0x32B4, 0x32B5,
    0x32B6, 0x32B7, 0x32B8, 0x32B9, 0x32BA, 0x32BB, 0x32BC, 0x32BD, 0x32BE, 0x32BF, 0x32C0, 0x32C1,
    0x32C2, 0x32C3, 0x32C4, 0x32C5, 0x32C6, 0x32C7, 0x32C8, 0x32C9, 0x32CA, 0x32CB, 0x32CC, 0x32CD,
    0x32CE, 0x32CF, 0x32D0, 0x32D1, 0x32D2, 0x32D3, 0x32D4, 0x32D5, 0x32D6, 0x32D7, 0x32D8, 0x32D9,
    0x32DA, 0x32DB, 0x32DC, 0x32DD, 0x32DE, 0x32DF, 0x32E0, 0x32E1, 0x32E2, 0x32E3, 0x32E4, 0x32E5,
    0x32E6, 0x32E7, 0x32E8, 0x32E9, 0x32EA, 0x32EB, 0x32EC, 0x32ED, 0x32EE, 0x32EF, 0x32F0, 0x32F1,
    0x32F2, 0x32F3, 0x32F4, 0x32F5, 0x32F6, 0x32F7, 0x32F8, 0x32F9, 0x32FA, 0x32FB, 0x32FC, 0x32FD,
    0x32FE, 0x32FF, 0x3300, 0x3301, 0x3302, 0x3303, 0x3304, 0x3305, 0x3306, 0x3307, 0x3308, 0x3309,
    0x330A, 0x330B, 0x330C, 0x330D, 0x330E, 0x330F, 0x3310, 0x3311, 0x3312, 0x3313, 0x3314, 0x3315,
    0x3316, 0x3317, 0x3318, 0x3319, 0x331A, 0x331B, 0x331C, 0x331D, 0x331E, 0x331F, 0x3320, 0x3321,
    0x3322, 0x3323, 0x3324, 0x3325, 0x3326, 0x3327, 0x3328, 0x3329, 0x332A, 0x332B, 0x332C, 0x332D,
    0x332E, 0x332F, 0x3330, 0x3331, 0x3332, 0x3333, 0x3334, 0x3335, 0x3336, 0x3337, 0x3338, 0x3339,
    0x333A, 0x333B, 0x333C, 0x333D, 0x333E, 0x333F, 0x3340, 0x3341, 0x3342, 0x3343, 0x3344, 0x3345,
    0x3346, 0x3347, 0x3348, 0x3349, 0x334A, 0x334B, 0x334C, 0x334D, 0x334E, 0x334F, 0x3350, 0x3351,
    0x3352, 0x3353, 0x3354, 0x3355, 0x3356, 0x3357, 0x3358, 0x3359, 0x335A, 0x335B, 0x335C, 0x335D,
    0x335E, 0x335F, 0x3360, 0x3361, 0x3362, 0x3363, 0x3364, 0x3365, 0x3366, 0x3367, 0x3368, 0x3369,
    0x336A, 0x336B, 0x336C, 0x336D, 0x336E, 0x336F, 0x3370, 0x3371, 0x3372, 0x3373, 0x3374, 0x3375,
    0x3376, 0x3377, 0x3378, 0x3379, 0x337A, 0x337B, 0x337C, 0x337D, 0x337E, 0x337F, 0x3380, 0x3381,
    0x3382, 0x3383, 0x3384, 0x3385, 0x3386, 0x3387, 0x3388, 0x3389, 0x338A, 0x338B, 0x338C, 0x338D,
    0x338E, 0x338F, 0x3390, 0x3391, 0x3392, 0x3393, 0x3394, 0x3395, 0x3396, 0x3397, 0x3398, 0x3399,
    0x339A, 0x339B, 0x339C, 0x339D, 0x339E, 0x339F, 0x33A0, 0x33A1, 0x33A2, 0x33A3, 0x33A4, 0x33A5,
    0x33A6, 0x33A7, 0x33A8, 0x33A9, 0x33AA, 0x33AB, 0x33AC, 0x33AD, 0x33AE, 0x33AF, 0x33B0, 0x33B1,
    0x33B2, 0x33B3, 0x33B4, 0x33B5, 0x33B6, 0x33B7, 0x33B8, 0x33B9, 0x33BA, 0x33BB, 0x33BC, 0x33BD,
    0x33BE, 0x33BF, 0x33C0, 0x33C1, 0x33C2, 0x33C3, 0x33C4, 0x33C5, 0x33C6, 0x33C7, 0x33C8, 0x33C9,
    0x33CA, 0x33CB, 0x33CC, 0x33CD, 0x33CE, 0x33CF, 0x33D0, 0x33D1, 0x33D2, 0x33D3, 0x33D4, 0x33D5,
    0x33D6, 0x33D7, 0x33D8, 0x33D9, 0x33DA, 0x33DB, 0x33DC, 0x33DD, 0x33DE, 0x33DF, 0x33E0, 0x33E1,
    0x33E2, 0x33E3, 0x33E4, 0x33E5, 0x33E6, 0x33E7, 0x33E8, 0x33E9, 0x33EA, 0x33EB, 0x33EC, 0x33ED,
    0x33EE, 0x33EF, 0x33F0, 0x33F1, 0x33F2, 0x33F3, 0x33F4, 0x33F5, 0x33F6, 0x33F7, 0x33F8, 0x33F9,
    0x33FA, 0x33FB, 0x33FC, 0x33FD, 0x33FE, 0x33FF, 0xA69C, 0xA69D, 0xA770, 0xA7F2, 0xA7F3, 0xA7F4,
    0xA7F8, 0xA7F9, 0xAB5C, 0xAB5D, 0xAB5E, 0xAB5F, 0xAB69, 0xF900, 0xF901, 0xF902, 0xF903, 0xF904,
    0xF905, 0xF906, 0xF907, 0xF908, 0xF909, 0xF90A, 0xF90B, 0xF90C, 0xF90D, 0xF90E, 0xF90F, 0xF910,
    0xF911, 0xF912, 0xF913, 0xF914, 0xF915, 0xF916, 0xF917, 0xF918, 0xF919, 0xF91A, 0xF91B, 0xF91C,
    0xF91D, 0xF91E, 0xF91F, 0xF920, 0xF921, 0xF922, 0xF923, 0xF924, 0xF925, 0xF926, 0xF927, 0xF928,
    0xF929, 0xF92A, 0xF92B, 0xF92C, 0xF92D, 0xF92E, 0xF92F, 0xF930, 0xF931, 0xF932, 0xF933, 0xF934,
    0xF935, 0xF936, 0xF937, 0xF938, 0xF939, 0xF93A, 0xF93B, 0xF93C, 0xF93D, 0xF93E, 0xF93F, 0xF940,
    0xF941, 0xF942, 0xF943, 0xF944, 0xF945, 0xF946, 0xF947, 0xF948, 0xF949, 0xF94A, 0xF94B, 0xF94C,
    0xF94D, 0xF94E, 0xF94F, 0xF950, 0xF951, 0xF952, 0xF953, 0xF954, 0xF955, 0xF956, 0xF957, 0xF958,
    0xF959, 0xF95A, 0xF95B, 0xF95C, 0xF95D, 0xF95E, 0xF95F, 0xF960, 0xF961, 0xF962, 0xF963, 0xF964,
    0xF965, 0xF966, 0xF967, 0xF968, 0xF969, 0xF96A, 0xF96B, 0xF96C, 0xF96D, 0xF96E, 0xF96F, 0xF970,
    0xF971, 0xF972, 0xF973, 0xF974, 0xF975, 0xF976, 0xF977, 0xF978, 0xF979, 0xF97A, 0xF97B, 0xF97C,
    0xF97D, 0xF97E, 0xF97F, 0xF980, 0xF981, 0xF982, 0xF983, 0xF984, 0xF985, 0xF986, 0xF987, 0xF988,
    0xF989, 0xF98A, 0xF98B, 0xF98C, 0xF98D, 0xF98E, 0xF98F, 0xF990, 0xF991, 0xF992, 0xF993, 0xF994,
    0xF995, 0xF996, 0xF997, 0xF998, 0xF999, 0xF99A, 0xF99B, 0xF99C, 0xF99D, 0xF99E, 0xF99F, 0xF9A0,
    0xF9A1, 0xF9A2, 0xF9A3, 0xF9A4, 0xF9A5, 0xF9A6, 0xF9A7, 0xF9A8, 0xF9A9, 0xF9AA, 0xF9AB, 0xF9AC,
    0xF9AD, 0xF9AE, 0xF9AF, 0xF9B0, 0xF9B1, 0xF9B2, 0xF9B3, 0xF9B4, 0xF9B5, 0xF9B6, 0xF9B7, 0xF9B8,
    0xF9B9, 0xF9BA, 0xF9BB, 0xF9BC, 0xF9BD, 0xF9BE, 0xF9BF, 0xF9C0, 0xF9C1, 0xF9C2, 0xF9C3, 0xF9C4,
    0xF9C5, 0xF9C6, 0xF9C7, 0xF9C8, 0xF9C9, 0xF9CA, 0xF9CB, 0xF9CC, 0xF9CD, 0xF9CE, 0xF9CF, 0xF9D0,
    0xF9D1, 0xF9D2, 0xF9D3, 0xF9D4, 0xF9D5, 0xF9D6, 0xF9D7, 0xF9D8, 0xF9D9, 0xF9DA, 0xF9DB, 0xF9DC,
    0xF9DD, 0xF9DE, 0xF9DF, 0xF9E0, 0xF9E1, 0xF9E2, 0xF9E3, 0xF9E4, 0xF9E5, 0xF9E6, 0xF9E7, 0xF9E8,
    0xF9E9, 0xF9EA, 0xF9EB, 0xF9EC, 0xF9ED, 0xF9EE, 0xF9EF, 0xF9F0, 0xF9F1, 0xF9F2, 0xF9F3, 0xF9F4,
    0xF9F5, 0xF9F6, 0xF9F7, 0xF9F8, 0xF9F9, 0xF9FA, 0xF9FB, 0xF9FC, 0xF9FD, 0xF9FE, 0xF9FF, 0xFA00,
    0xFA01, 0xFA02, 0xFA03, 0xFA04, 0xFA05, 0xFA06, 0xFA07, 0xFA08, 0xFA09, 0xFA0A, 0xFA0B, 0xFA0C,
    0xFA0D, 0xFA10, 0xFA12, 0xFA15, 0xFA16, 0xFA17, 0xFA18, 0xFA19, 0xFA1A, 0xFA1B, 0xFA1C, 0xFA1D,
    0xFA1E, 0xFA20, 0xFA22, 0xFA25, 0xFA26, 0xFA2A, 0xFA2B, 0xFA2C, 0xFA2D, 0xFA2E, 0xFA2F, 0xFA30,
    0xFA31, 0xFA32, 0xFA33, 0xFA34, 0xFA35, 0xFA36, 0xFA37, 0xFA38, 0xFA39, 0xFA3A, 0xFA3B, 0xFA3C,
    0xFA3D, 0xFA3E, 0xFA3F, 0xFA40, 0xFA41, 0xFA42, 0xFA43, 0xFA44, 0xFA45, 0xFA46, 0xFA47, 0xFA48,
    0xFA49, 0xFA4A, 0xFA4B, 0xFA4C, 0xFA4D, 0xFA4E, 0xFA4F, 0xFA50, 0xFA51, 0xFA52, 0xFA53, 0xFA54,
    0xFA55, 0xFA56, 0xFA57, 0xFA58, 0xFA59, 0xFA5A, 0xFA5B, 0xFA5C, 0xFA5D, 0xFA5E, 0xFA5F, 0xFA60,
    0xFA61, 0xFA62, 0xFA63, 0xFA64, 0xFA65, 0xFA66, 0xFA67, 0xFA68, 0xFA69, 0xFA6A, 0xFA6B, 0xFA6C,
    0xFA6D, 0xFA70, 0xFA71, 0xFA72, 0xFA73, 0xFA74, 0xFA75, 0xFA76, 0xFA77, 0xFA78, 0xFA79, 0xFA7A,
    0xFA7B, 0xFA7C, 0xFA7D, 0xFA7E, 0xFA7F, 0xFA80, 0xFA81, 0xFA82, 0xFA83, 0xFA84, 0xFA85, 0xFA86,
    0xFA87, 0xFA88, 0xFA89, 0xFA8A, 0xFA8B, 0xFA8C, 0xFA8D, 0xFA8E, 0xFA8F, 0xFA90, 0xFA91, 0xFA92,
    0xFA93, 0xFA94, 0xFA95, 0xFA96, 0xFA97, 0xFA98, 0xFA99, 0xFA9A, 0xFA9B, 0xFA9C, 0xFA9D, 0xFA9E,
    0xFA9F, 0xFAA0, 0xFAA1, 0xFAA2, 0xFAA3, 0xFAA4, 0xFAA5, 0xFAA6, 0xFAA7, 0xFAA8, 0xFAA9, 0xFAAA,
    0xFAAB, 0xFAAC, 0xFAAD, 0xFAAE, 0xFAAF, 0xFAB0, 0xFAB1, 0xFAB2, 0xFAB3, 0xFAB4, 0xFAB5, 0xFAB6,
    0xFAB7, 0xFAB8, 0xFAB9, 0xFABA, 0xFABB, 0xFABC, 0xFABD, 0xFABE, 0xFABF, 0xFAC0, 0xFAC1, 0xFAC2,
    0xFAC3, 0xFAC4, 0xFAC5, 0xFAC6, 0xFAC7, 0xFAC8, 0xFAC9, 0xFACA, 0xFACB, 0xFACC, 0xFACD, 0xFACE,
    0xFACF, 0xFAD0, 0xFAD1, 0xFAD2, 0xFAD3, 0xFAD4, 0xFAD5, 0xFAD6, 0xFAD7, 0xFAD8, 0xFAD9, 0xFB00,
    0xFB01, 0xFB02, 0xFB03, 0xFB04, 0xFB05, 0xFB06, 0xFB13, 0xFB14, 0xFB15, 0xFB16, 0xFB17, 0xFB1D,
    0xFB1F, 0xFB20, 0xFB21, 0xFB22, 0xFB23, 0xFB24, 0xFB25, 0xFB26, 0xFB27, 0xFB28, 0xFB29, 0xFB2A,
    0xFB2B, 0xFB2C, 0xFB2D, 0xFB2E, 0xFB2F, 0xFB30, 0xFB31, 0xFB32, 0xFB33, 0xFB34, 0xFB35, 0xFB36,
    0xFB38, 0xFB39, 0xFB3A, 0xFB3B, 0xFB3C, 0xFB3E, 0xFB40, 0xFB41, 0xFB43, 0xFB44, 0xFB46, 0xFB47,
    0xFB48, 0xFB49, 0xFB4A, 0xFB4B, 0xFB4C, 0xFB4D, 0xFB4E, 0xFB4F, 0xFB50, 0xFB51, 0xFB52, 0xFB53,
    0xFB54, 0xFB55, 0xFB56, 0xFB57, 0xFB58, 0xFB59, 0xFB5A, 0xFB5B, 0xFB5C, 0xFB5D, 0xFB5E, 0xFB5F,
    0xFB60, 0xFB61, 0xFB62, 0xFB63, 0xFB64, 0xFB65, 0xFB66, 0xFB67, 0xFB68, 0xFB69, 0xFB6A, 0xFB6B,
    0xFB6C, 0xFB6D, 0xFB6E, 0xFB6F, 0xFB70, 0xFB71, 0xFB72, 0xFB73, 0xFB74, 0xFB75, 0xFB76, 0xFB77,
    0xFB78, 0xFB79, 0xFB7A, 0xFB7B, 0xFB7C, 0xFB7D, 0xFB7E, 0xFB7F, 0xFB80, 0xFB81, 0xFB82, 0xFB83,
    0xFB84, 0xFB85, 0xFB86, 0xFB87, 0xFB88, 0xFB89, 0xFB8A, 0xFB8B, 0xFB8C, 0xFB8D, 0xFB8E, 0xFB8F,
    0xFB90, 0xFB91, 0xFB92, 0xFB93, 0xFB94, 0xFB95, 0xFB96, 0xFB97, 0xFB98, 0xFB99, 0xFB9A, 0xFB9B,
    0xFB9C, 0xFB9D, 0xFB9E, 0xFB9F, 0xFBA0, 0xFBA1, 0xFBA2, 0xFBA3, 0xFBA4, 0xFBA5, 0xFBA6, 0xFBA7,
    0xFBA8, 0xFBA9, 0xFBAA, 0xFBAB, 0xFBAC, 0xFBAD, 0xFBAE, 0xFBAF, 0xFBB0, 0xFBB1, 0xFBD3, 0xFBD4,
    0xFBD5, 0xFBD6, 0xFBD7, 0xFBD8, 0xFBD9, 0xFBDA, 0xFBDB, 0xFBDC, 0xFBDD, 0xFBDE, 0xFBDF, 0xFBE0,
    0xFBE1, 0xFBE2, 0xFBE3, 0xFBE4, 0xFBE5, 0xFBE6, 0xFBE7, 0xFBE8, 0xFBE9, 0xFBEA, 0xFBEB, 0xFBEC,
    0xFBED, 0xFBEE, 0xFBEF, 0xFBF0, 0xFBF1, 0xFBF2, 0xFBF3, 0xFBF4, 0xFBF5, 0xFBF6, 0xFBF7, 0xFBF8,
    0xFBF9, 0xFBFA, 0xFBFB, 0xFBFC, 0xFBFD, 0xFBFE, 0xFBFF, 0xFC00, 0xFC01, 0xFC02, 0xFC03, 0xFC04,
    0xFC05, 0xFC06, 0xFC07, 0xFC08, 0xFC09, 0xFC0A, 0xFC0B, 0xFC0C, 0xFC0D, 0xFC0E, 0xFC0F, 0xFC10,
    0xFC11, 0xFC12, 0xFC13, 0xFC14, 0xFC15, 0xFC16, 0xFC17, 0xFC18, 0xFC19, 0xFC1A, 0xFC1B, 0xFC1C,
    0xFC1D, 0xFC1E, 0xFC1F, 0xFC20, 0xFC21, 0xFC22, 0xFC23, 0xFC24, 0xFC25, 0xFC26, 0xFC27, 0xFC28,
    0xFC29, 0xFC2A, 0xFC2B, 0xFC2C, 0xFC2D, 0xFC2E, 0xFC2F, 0xFC30, 0xFC31, 0xFC32, 0xFC33, 0xFC34,
    0xFC35, 0xFC36, 0xFC37, 0xFC38, 0xFC39, 0xFC3A, 0xFC3B, 0xFC3C, 0xFC3D, 0xFC3E, 0xFC3F, 0xFC40,
    0xFC41, 0xFC42, 0xFC43, 0xFC44, 0xFC45, 0xFC46, 0xFC47, 0xFC48, 0xFC49, 0xFC4A, 0xFC4B, 0xFC4C,
    0xFC4D, 0xFC4E, 0xFC4F, 0xFC50, 0xFC51, 0xFC52, 0xFC53, 0xFC54, 0xFC55, 0xFC56, 0xFC57, 0xFC58,
    0xFC59, 0xFC5A, 0xFC5B, 0xFC5C, 0xFC5D, 0xFC64, 0xFC65, 0xFC66, 0xFC67, 0xFC68, 0xFC69, 0xFC6A,
    0xFC6B, 0xFC6C, 0xFC6D, 0xFC6E, 0xFC6F, 0xFC70, 0xFC71, 0xFC72, 0xFC73, 0xFC74, 0xFC75, 0xFC76,
    0xFC77, 0xFC78, 0xFC79, 0xFC7A, 0xFC7B, 0xFC7C, 0xFC7D, 0xFC7E, 0xFC7F, 0xFC80, 0xFC81, 0xFC82,
    0xFC83, 0xFC84, 0xFC85, 0xFC86, 0xFC87, 0xFC88, 0xFC89, 0xFC8A, 0xFC8B, 0xFC8C, 0xFC8D, 0xFC8E,
    0xFC8F, 0xFC90, 0xFC91, 0xFC92, 0xFC93, 0xFC94, 0xFC95, 0xFC96, 0xFC97, 0xFC98, 0xFC99, 0xFC9A,
    0xFC9B, 0xFC9C, 0xFC9D, 0xFC9E, 0xFC9F, 0xFCA0, 0xFCA1, 0xFCA2, 0xFCA3, 0xFCA4, 0xFCA5, 0xFCA6,
    0xFCA7, 0xFCA8, 0xFCA9, 0xFCAA, 0xFCAB, 0xFCAC, 0xFCAD, 0xFCAE, 0xFCAF, 0xFCB0, 0xFCB1, 0xFCB2,
    0xFCB3, 0xFCB4, 0xFCB5, 0xFCB6, 0xFCB7, 0xFCB8, 0xFCB9, 0xFCBA, 0xFCBB, 0xFCBC, 0xFCBD, 0xFCBE,
    0xFCBF, 0xFCC0, 0xFCC1, 0xFCC2, 0xFCC3, 0xFCC4, 0xFCC5, 0xFCC6, 0xFCC7, 0xFCC8, 0xFCC9, 0xFCCA,
    0xFCCB, 0xFCCC, 0xFCCD, 0xFCCE, 0xFCCF, 0xFCD0, 0xFCD1, 0xFCD2, 0xFCD3, 0xFCD4, 0xFCD5, 0xFCD6,
    0xFCD7, 0xFCD8, 0xFCD9, 0xFCDA, 0xFCDB, 0xFCDC, 0xFCDD, 0xFCDE, 0xFCDF, 0xFCE0, 0xFCE1, 0xFCE2,
    0xFCE3, 0xFCE4, 0xFCE5, 0xFCE6, 0xFCE7, 0xFCE8, 0xFCE9, 0xFCEA, 0xFCEB, 0xFCEC, 0xFCED, 0xFCEE,
    0xFCEF, 0xFCF0, 0xFCF1, 0xFCF2, 0xFCF3, 0xFCF4, 0xFCF5, 0xFCF6, 0xFCF7, 0xFCF8, 0xFCF9, 0xFCFA,
    0xFCFB, 0xFCFC, 0xFCFD, 0xFCFE, 0xFCFF, 0xFD00, 0xFD01, 0xFD02, 0xFD03, 0xFD04, 0xFD05, 0xFD06,
    0xFD07, 0xFD08, 0xFD09, 0xFD0A, 0xFD0B, 0xFD0C, 0xFD0D, 0xFD0E, 0xFD0F, 0xFD10, 0xFD11, 0xFD12,
    0xFD13, 0xFD14, 0xFD15, 0xFD16, 0xFD17, 0xFD18, 0xFD19, 0xFD1A, 0xFD1B, 0xFD1C, 0xFD1D, 0xFD1E,
    0xFD1F, 0xFD20, 0xFD21, 0xFD22, 0xFD23, 0xFD24, 0xFD25, 0xFD26, 0xFD27, 0xFD28, 0xFD29, 0xFD2A,
    0xFD2B, 0xFD2C, 0xFD2D, 0xFD2E, 0xFD2F, 0xFD30, 0xFD31, 0xFD32, 0xFD33, 0xFD34, 0xFD35, 0xFD36,
    0xFD37, 0xFD38, 0xFD39, 0xFD3A, 0xFD3B, 0xFD3C, 0xFD3D, 0xFD50, 0xFD51, 0xFD52, 0xFD53, 0xFD54,
    0xFD55, 0xFD56, 0xFD57, 0xFD58, 0xFD59, 0xFD5A, 0xFD5B, 0xFD5C, 0xFD5D, 0xFD5E, 0xFD5F, 0xFD60,
    0xFD61, 0xFD62, 0xFD63, 0xFD64, 0xFD65, 0xFD66, 0xFD67, 0xFD68, 0xFD69, 0xFD6A, 0xFD6B, 0xFD6C,
    0xFD6D, 0xFD6E, 0xFD6F, 0xFD70, 0xFD71, 0xFD72, 0xFD73, 0xFD74, 0xFD75, 0xFD76, 0xFD77, 0xFD78,
    0xFD79, 0xFD7A, 0xFD7B, 0xFD7C, 0xFD7D, 0xFD7E, 0xFD7F, 0xFD80, 0xFD81, 0xFD82, 0xFD83, 0xFD84,
    0xFD85, 0xFD86, 0xFD87, 0xFD88, 0xFD89, 0xFD8A, 0xFD8B, 0xFD8C, 0xFD8D, 0xFD8E, 0xFD8F, 0xFD92,
    0xFD93, 0xFD94, 0xFD95, 0xFD96, 0xFD97, 0xFD98, 0xFD99, 0xFD9A, 0xFD9B, 0xFD9C, 0xFD9D, 0xFD9E,
    0xFD9F, 0xFDA0, 0xFDA1, 0xFDA2, 0xFDA3, 0xFDA4, 0xFDA5, 0xFDA6, 0xFDA7, 0xFDA8, 0xFDA9, 0xFDAA,
    0xFDAB, 0xFDAC, 0xFDAD, 0xFDAE, 0xFDAF, 0xFDB0, 0xFDB1, 0xFDB2, 0xFDB3, 0xFDB4, 0xFDB5, 0xFDB6,
    0xFDB7, 0xFDB8, 0xFDB9, 0xFDBA, 0xFDBB, 0xFDBC, 0xFDBD, 0xFDBE, 0xFDBF, 0xFDC0, 0xFDC1, 0xFDC2,
    0xFDC3, 0xFDC4, 0xFDC5, 0xFDC6, 0xFDC7, 0xFDF0, 0xFDF1, 0xFDF2, 0xFDF3, 0xFDF4, 0xFDF5, 0xFDF6,
    0xFDF7, 0xFDF8, 0xFDF9, 0xFDFC, 0xFE10, 0xFE11, 0xFE12, 0xFE13, 0xFE14, 0xFE15, 0xFE16, 0xFE17,
    0xFE18, 0xFE19, 0xFE30, 0xFE31, 0xFE32, 0xFE33, 0xFE34, 0xFE35, 0xFE36, 0xFE37, 0xFE38, 0xFE39,
    0xFE3A, 0xFE3B, 0xFE3C, 0xFE3D, 0xFE3E, 0xFE3F, 0xFE40, 0xFE41, 0xFE42, 0xFE43, 0xFE44, 0xFE47,
    0xFE48, 0xFE4D, 0xFE4E, 0xFE4F, 0xFE50, 0xFE51, 0xFE52, 0xFE54, 0xFE55, 0xFE56, 0xFE57, 0xFE58,
    0xFE59, 0xFE5A, 0xFE5B, 0xFE5C, 0xFE5D, 0xFE5E, 0xFE5F, 0xFE60, 0xFE61, 0xFE62, 0xFE63, 0xFE64,
    0xFE65, 0xFE66, 0xFE68, 0xFE69, 0xFE6A, 0xFE6B, 0xFE71, 0xFE77, 0xFE79, 0xFE7B, 0xFE7D, 0xFE7F,
    0xFE80, 0xFE81, 0xFE82, 0xFE83, 0xFE84, 0xFE85, 0xFE86, 0xFE87, 0xFE88, 0xFE89, 0xFE8A, 0xFE8B,
    0xFE8C, 0xFE8D, 0xFE8E, 0xFE8F, 0xFE90, 0xFE91, 0xFE92, 0xFE93, 0xFE94, 0xFE95, 0xFE96, 0xFE97,
    0xFE98, 0xFE99, 0xFE9A, 0xFE9B, 0xFE9C, 0xFE9D, 0xFE9E, 0xFE9F, 0xFEA0, 0xFEA1, 0xFEA2, 0xFEA3,
    0xFEA4, 0xFEA5, 0xFEA6, 0xFEA7, 0xFEA8, 0xFEA9, 0xFEAA, 0xFEAB, 0xFEAC, 0xFEAD, 0xFEAE, 0xFEAF,
    0xFEB0, 0xFEB1, 0xFEB2, 0xFEB3, 0xFEB4, 0xFEB5, 0xFEB6, 0xFEB7, 0xFEB8, 0xFEB9, 0xFEBA, 0xFEBB,
    0xFEBC, 0xFEBD, 0xFEBE, 0xFEBF, 0xFEC0, 0xFEC1, 0xFEC2, 0xFEC3, 0xFEC4, 0xFEC5, 0xFEC6, 0xFEC7,
    0xFEC8, 0xFEC9, 0xFECA, 0xFECB, 0xFECC, 0xFECD, 0xFECE, 0xFECF, 0xFED0, 0xFED1, 0xFED2, 0xFED3,
    0xFED4, 0xFED5, 0xFED6, 0xFED7, 0xFED8, 0xFED9, 0xFEDA, 0xFEDB, 0xFEDC, 0xFEDD, 0xFEDE, 0xFEDF,
    0xFEE0, 0xFEE1, 0xFEE2, 0xFEE3, 0xFEE4, 0xFEE5, 0xFEE6, 0xFEE7, 0xFEE8, 0xFEE9, 0xFEEA, 0xFEEB,
    0xFEEC, 0xFEED, 0xFEEE, 0xFEEF, 0xFEF0, 0xFEF1, 0xFEF2, 0xFEF3, 0xFEF4, 0xFEF5, 0xFEF6, 0xFEF7,
    0xFEF8, 0xFEF9, 0xFEFA, 0xFEFB, 0xFEFC, 0xFF01, 0xFF02, 0xFF03, 0xFF04, 0xFF05, 0xFF06, 0xFF07,
    0xFF08, 0xFF09, 0xFF0A, 0xFF0B, 0xFF0C, 0xFF0D, 0xFF0E, 0xFF0F, 0xFF10, 0xFF11, 0xFF12, 0xFF13,
    0xFF14, 0xFF15, 0xFF16, 0xFF17, 0xFF18, 0xFF19, 0xFF1A, 0xFF1B, 0xFF1C, 0xFF1D, 0xFF1E, 0xFF1F,
    0xFF20, 0xFF21, 0xFF22, 0xFF23, 0xFF24, 0xFF25, 0xFF26, 0xFF27, 0xFF28, 0xFF29, 0xFF2A, 0xFF2B,
    0xFF2C, 0xFF2D, 0xFF2E, 0xFF2F, 0xFF30, 0xFF31, 0xFF32, 0xFF33, 0xFF34, 0xFF35, 0xFF36, 0xFF37,
    0xFF38, 0xFF39, 0xFF3A, 0xFF3B, 0xFF3C, 0xFF3D, 0xFF3E, 0xFF3F, 0xFF40, 0xFF41, 0xFF42, 0xFF43,
    0xFF44, 0xFF45, 0xFF46, 0xFF47, 0xFF48, 0xFF49, 0xFF4A, 0xFF4B, 0xFF4C, 0xFF4D, 0xFF4E, 0xFF4F,
    0xFF50, 0xFF51, 0xFF52, 0xFF53, 0xFF54, 0xFF55, 0xFF56, 0xFF57, 0xFF58, 0xFF59, 0xFF5A, 0xFF5B,
    0xFF5C, 0xFF5D, 0xFF5E, 0xFF5F, 0xFF60, 0xFF61, 0xFF62, 0xFF63, 0xFF64, 0xFF65, 0xFF66, 0xFF67,
    0xFF68, 0xFF69, 0xFF6A, 0xFF6B, 0xFF6C, 0xFF6D, 0xFF6E, 0xFF6F, 0xFF70, 0xFF71, 0xFF72, 0xFF73,
    0xFF74, 0xFF75, 0xFF76, 0xFF77, 0xFF78, 0xFF79, 0xFF7A, 0xFF7B, 0xFF7C, 0xFF7D, 0xFF7E, 0xFF7F,
    0xFF80, 0xFF81, 0xFF82, 0xFF83, 0xFF84, 0xFF85, 0xFF86, 0xFF87, 0xFF88, 0xFF89, 0xFF8A, 0xFF8B,
    0xFF8C, 0xFF8D, 0xFF8E, 0xFF8F, 0xFF90, 0xFF91, 0xFF92, 0xFF93, 0xFF94, 0xFF95, 0xFF96, 0xFF97,
    0xFF98, 0xFF99, 0xFF9A, 0xFF9B, 0xFF9C, 0xFF9D, 0xFF9E, 0xFF9F, 0xFFA0, 0xFFA1, 0xFFA2, 0xFFA3,
    0xFFA4, 0xFFA5, 0xFFA6, 0xFFA7, 0xFFA8, 0xFFA9, 0xFFAA, 0xFFAB, 0xFFAC, 0xFFAD, 0xFFAE, 0xFFAF,
    0xFFB0, 0xFFB1, 0xFFB2, 0xFFB3, 0xFFB4, 0xFFB5, 0xFFB6, 0xFFB7, 0xFFB8, 0xFFB9, 0xFFBA, 0xFFBB,
    0xFFBC, 0xFFBD, 0xFFBE, 0xFFC2, 0xFFC3, 0xFFC4, 0xFFC5, 0xFFC6, 0xFFC7, 0xFFCA, 0xFFCB, 0xFFCC,
    0xFFCD, 0xFFCE, 0xFFCF, 0xFFD2, 0xFFD3, 0xFFD4, 0xFFD5, 0xFFD6, 0xFFD7, 0xFFDA, 0xFFDB, 0xFFDC,
    0xFFE0, 0xFFE1, 0xFFE2, 0xFFE4, 0xFFE5, 0xFFE6, 0xFFE8, 0xFFE9, 0xFFEA, 0xFFEB, 0xFFEC, 0xFFED,
    0xFFEE, 0x10781, 0x10782, 0x10783, 0x10784, 0x10785, 0x10787, 0x10788, 0x10789, 0x1078A,
    0x1078B, 0x1078C, 0x1078D, 0x1078E, 0x1078F, 0x10790, 0x10791, 0x10792, 0x10793, 0x10794,
    0x10795, 0x10796, 0x10797, 0x10798, 0x10799, 0x1079A, 0x1079B, 0x1079C, 0x1079D, 0x1079E,
    0x1079F, 0x107A0, 0x107A1, 0x107A2, 0x107A3, 0x107A4, 0x107A5, 0x107A6, 0x107A7, 0x107A8,
    0x107A9, 0x107AA, 0x107AB, 0x107AC, 0x107AD, 0x107AE, 0x107AF, 0x107B0, 0x107B2, 0x107B3,
    0x107B4, 0x107B5, 0x107B6, 0x107B7, 0x107B8, 0x107B9, 0x107BA, 0x1D15E, 0x1D15F, 0x1D160,
    0x1D161, 0x1D162, 0x1D163, 0x1D164, 0x1D1BB, 0x1D1BC, 0x1D1BD, 0x1D1BE, 0x1D1BF, 0x1D1C0,
    0x1D400, 0x1D401, 0x1D402, 0x1D403, 0x1D404, 0x1D405, 0x1D406, 0x1D407, 0x1D408, 0x1D409,
    0x1D40A, 0x1D40B, 0x1D40C, 0x1D40D, 0x1D40E, 0x1D40F, 0x1D410, 0x1D411, 0x1D412, 0x1D413,
    0x1D414, 0x1D415, 0x1D416, 0x1D417, 0x1D418, 0x1D419, 0x1D41A, 0x1D41B, 0x1D41C, 0x1D41D,
    0x1D41E, 0x1D41F, 0x1D420, 0x1D421, 0x1D422, 0x1D423, 0x1D424, 0x1D425, 0x1D426, 0x1D427,
    0x1D428, 0x1D429, 0x1D42A, 0x1D42B, 0x1D42C, 0x1D42D, 0x1D42E, 0x1D42F, 0x1D430, 0x1D431,
    0x1D432, 0x1D433, 0x1D434, 0x1D435, 0x1D436, 0x1D437, 0x1D438, 0x1D439, 0x1D43A, 0x1D43B,
    0x1D43C, 0x1D43D, 0x1D43E, 0x1D43F, 0x1D440, 0x1D441, 0x1D442, 0x1D443, 0x1D444, 0x1D445,
    0x1D446, 0x1D447, 0x1D448, 0x1D449, 0x1D44A, 0x1D44B, 0x1D44C, 0x1D44D, 0x1D44E, 0x1D44F,
    0x1D450, 0x1D451, 0x1D452, 0x1D453, 0x1D454, 0x1D456, 0x1D457, 0x1D458, 0x1D459, 0x1D45A,
    0x1D45B, 0x1D45C, 0x1D45D, 0x1D45E, 0x1D45F, 0x1D460, 0x1D461, 0x1D462, 0x1D463, 0x1D464,
    0x1D465, 0x1D466, 0x1D467, 0x1D468, 0x1D469, 0x1D46A, 0x1D46B, 0x1D46C, 0x1D46D, 0x1D46E,
    0x1D46F, 0x1D470, 0x1D471, 0x1D472, 0x1D473, 0x1D474, 0x1D475, 0x1D476, 0x1D477, 0x1D478,
    0x1D479, 0x1D47A, 0x1D47B, 0x1D47C, 0x1D47D, 0x1D47E, 0x1D47F, 0x1D480, 0x1D481, 0x1D482,
    0x1D483, 0x1D484, 0x1D485, 0x1D486, 0x1D487, 0x1D488, 0x1D489, 0x1D48A, 0x1D48B, 0x1D48C,
    0x1D48D, 0x1D48E, 0x1D48F, 0x1D490, 0x1D491, 0x1D492, 0x1D493, 0x1D494, 0x1D495, 0x1D496,
    0x1D497, 0x1D498, 0x1D499, 0x1D49A, 0x1D49B, 0x1D49C, 0x1D49E, 0x1D49F, 0x1D4A2, 0x1D4A5,
    0x1D4A6, 0x1D4A9, 0x1D4AA, 0x1D4AB, 0x1D4AC, 0x1D4AE, 0x1D4AF, 0x1D4B0, 0x1D4B1, 0x1D4B2,
    0x1D4B3, 0x1D4B4, 0x1D4B5, 0x1D4B6, 0x1D4B7, 0x1D4B8, 0x1D4B9, 0x1D4BB, 0x1D4BD, 0x1D4BE,
    0x1D4BF, 0x1D4C0, 0x1D4C1, 0x1D4C2, 0x1D4C3, 0x1D4C5, 0x1D4C6, 0x1D4C7, 0x1D4C8, 0x1D4C9,
    0x1D4CA, 0x1D4CB, 0x1D4CC, 0x1D4CD, 0x1D4CE, 0x1D4CF, 0x1D4D0, 0x1D4D1, 0x1D4D2, 0x1D4D3,
    0x1D4D4, 0x1D4D5, 0x1D4D6, 0x1D4D7, 0x1D4D8, 0x1D4D9, 0x1D4DA, 0x1D4DB, 0x1D4DC, 0x1D4DD,
    0x1D4DE, 0x1D4DF, 0x1D4E0, 0x1D4E1, 0x1D4E2, 0x1D4E3, 0x1D4E4, 0x1D4E5, 0x1D4E6, 0x1D4E7,
    0x1D4E8, 0x1D4E9, 0x1D4EA, 0x1D4EB, 0x1D4EC, 0x1D4ED, 0x1D4EE, 0x1D4EF, 0x1D4F0, 0x1D4F1,
    0x1D4F2, 0x1D4F3, 0x1D4F4, 0x1D4F5, 0x1D4F6, 0x1D4F7, 0x1D4F8, 0x1D4F9, 0x1D4FA, 0x1D4FB,
    0x1D4FC, 0x1D4FD, 0x1D4FE, 0x1D4FF, 0x1D500, 0x1D501, 0x1D502, 0x1D503, 0x1D504, 0x1D505,
    0x1D507, 0x1D508, 0x1D509, 0x1D50A, 0x1D50D, 0x1D50E, 0x1D50F, 0x1D510, 0x1D511, 0x1D512,
    0x1D513, 0x1D514, 0x1D516, 0x1D517, 0x1D518, 0x1D519, 0x1D51A, 0x1D51B, 0x1D51C, 0x1D51E,
    0x1D51F, 0x1D520, 0x1D521, 0x1D522, 0x1D523, 0x1D524, 0x1D525, 0x1D526, 0x1D527, 0x1D528,
    0x1D529, 0x1D52A, 0x1D52B, 0x1D52C, 0x1D52D, 0x1D52E, 0x1D52F, 0x1D530, 0x1D531, 0x1D532,
    0x1D533, 0x1D534, 0x1D535, 0x1D536, 0x1D537, 0x1D538, 0x1D539, 0x1D53B, 0x1D53C, 0x1D53D,
    0x1D53E, 0x1D540, 0x1D541, 0x1D542, 0x1D543, 0x1D544, 0x1D546, 0x1D54A, 0x1D54B, 0x1D54C,
    0x1D54D, 0x1D54E, 0x1D54F, 0x1D550, 0x1D552, 0x1D553, 0x1D554, 0x1D555, 0x1D556, 0x1D557,
    0x1D558, 0x1D559, 0x1D55A, 0x1D55B, 0x1D55C, 0x1D55D, 0x1D55E, 0x1D55F, 0x1D560, 0x1D561,
    0x1D562, 0x1D563, 0x1D564, 0x1D565, 0x1D566, 0x1D567, 0x1D568, 0x1D569, 0x1D56A, 0x1D56B,
    0x1D56C, 0x1D56D, 0x1D56E, 0x1D56F, 0x1D570, 0x1D571, 0x1D572, 0x1D573, 0x1D574, 0x1D575,
    0x1D576, 0x1D577, 0x1D578, 0x1D579, 0x1D57A, 0x1D57B, 0x1D57C, 0x1D57D, 0x1D57E, 0x1D57F,
    0x1D580, 0x1D581, 0x1D582, 0x1D583, 0x1D584, 0x1D585, 0x1D586, 0x1D587, 0x1D588, 0x1D589,
    0x1D58A, 0x1D58B, 0x1D58C, 0x1D58D, 0x1D58E, 0x1D58F, 0x1D590, 0x1D591, 0x1D592, 0x1D593,
    0x1D594, 0x1D595, 0x1D596, 0x1D597, 0x1D598, 0x1D599, 0x1D59A, 0x1D59B, 0x1D59C, 0x1D59D,
    0x1D59E, 0x1D59F, 0x1D5A0, 0x1D5A1, 0x1D5A2, 0x1D5A3, 0x1D5A4, 0x1D5A5, 0x1D5A6, 0x1D5A7,
    0x1D5A8, 0x1D5A9, 0x1D5AA, 0x1D5AB, 0x1D5AC, 0x1D5AD, 0x1D5AE, 0x1D5AF, 0x1D5B0, 0x1D5B1,
    0x1D5B2, 0x1D5B3, 0x1D5B4, 0x1D5B5, 0x1D5B6, 0x1D5B7, 0x1D5B8, 0x1D5B9, 0x1D5BA, 0x1D5BB,
    0x1D5BC, 0x1D5BD, 0x1D5BE, 0x1D5BF, 0x1D5C0, 0x1D5C1, 0x1D5C2, 0x1D5C3, 0x1D5C4, 0x1D5C5,
    0x1D5C6, 0x1D5C7, 0x1D5C8, 0x1D5C9, 0x1D5CA, 0x1D5CB, 0x1D5CC, 0x1D5CD, 0x1D5CE, 0x1D5CF,
    0x1D5D0, 0x1D5D1, 0x1D5D2, 0x1D5D3, 0x1D5D4, 0x1D5D5, 0x1D5D6, 0x1D5D7, 0x1D5D8, 0x1D5D9,
    0x1D5DA, 0x1D5DB, 0x1D5DC, 0x1D5DD, 0x1D5DE, 0x1D5DF, 0x1D5E0, 0x1D5E1, 0x1D5E2, 0x1D5E3,
    0x1D5E4, 0x1D5E5, 0x1D5E6, 0x1D5E7, 0x1D5E8, 0x1D5E9, 0x1D5EA, 0x1D5EB, 0x1D5EC, 0x1D5ED,
    0x1D5EE, 0x1D5EF, 0x1D5F0, 0x1D5F1, 0x1D5F2, 0x1D5F3, 0x1D5F4, 0x1D5F5, 0x1D5F6, 0x1D5F7,
    0x1D5F8, 0x1D5F9, 0x1D5FA, 0x1D5FB, 0x1D5FC, 0x1D5FD, 0x1D5FE, 0x1D5FF, 0x1D600, 0x1D601,
    0x1D602, 0x1D603, 0x1D604, 0x1D605, 0x1D606, 0x1D607, 0x1D608, 0x1D609, 0x1D60A, 0x1D60B,
    0x1D60C, 0x1D60D, 0x1D60E, 0x1D60F, 0x1D610, 0x1D611, 0x1D612, 0x1D613, 0x1D614, 0x1D615,
    0x1D616, 0x1D617, 0x1D618, 0x1D619, 0x1D61A, 0x1D61B, 0x1D61C, 0x1D61D, 0x1D61E, 0x1D61F,
    0x1D620, 0x1D621, 0x1D622, 0x1D623, 0x1D624, 0x1D625, 0x1D626, 0x1D627, 0x1D628, 0x1D629,
    0x1D62A, 0x1D62B, 0x1D62C, 0x1D62D, 0x1D62E, 0x1D62F, 0x1D630, 0x1D631, 0x1D632, 0x1D633,
    0x1D634, 0x1D635, 0x1D636, 0x1D637, 0x1D638, 0x1D639, 0x1D63A, 0x1D63B, 0x1D63C, 0x1D63D,
    0x1D63E, 0x1D63F, 0x1D640, 0x1D641, 0x1D642, 0x1D643, 0x1D644, 0x1D645, 0x1D646, 0x1D647,
    0x1D648, 0x1D649, 0x1D64A, 0x1D64B, 0x1D64C, 0x1D64D, 0x1D64E, 0x1D64F, 0x1D650, 0x1D651,
    0x1D652, 0x1D653, 0x1D654, 0x1D655, 0x1D656, 0x1D657, 0x1D658, 0x1D659, 0x1D65A, 0x1D65B,
    0x1D65C, 0x1D65D, 0x1D65E, 0x1D65F, 0x1D660, 0x1D661, 0x1D662, 0x1D663, 0x1D664, 0x1D665,
    0x1D666, 0x1D667, 0x1D668, 0x1D669, 0x1D66A, 0x1D66B, 0x1D66C, 0x1D66D, 0x1D66E, 0x1D66F,
    0x1D670, 0x1D671, 0x1D672, 0x1D673, 0x1D674, 0x1D675, 0x1D676, 0x1D677, 0x1D678, 0x1D679,
    0x1D67A, 0x1D67B, 0x1D67C, 0x1D67D, 0x1D67E, 0x1D67F, 0x1D680, 0x1D681, 0x1D682, 0x1D683,
    0x1D684, 0x1D685, 0x1D686, 0x1D687, 0x1D688, 0x1D689, 0x1D68A, 0x1D68B, 0x1D68C, 0x1D68D,
    0x1D68E, 0x1D68F, 0x1D690, 0x1D691, 0x1D692, 0x1D693, 0x1D694, 0x1D695, 0x1D696, 0x1D697,
    0x1D698, 0x1D699, 0x1D69A, 0x1D69B, 0x1D69C, 0x1D69D, 0x1D69E, 0x1D69F, 0x1D6A0, 0x1D6A1,
    0x1D6A2, 0x1D6A3, 0x1D6A4, 0x1D6A5, 0x1D6A8, 0x1D6A9, 0x1D6AA, 0x1D6AB, 0x1D6AC, 0x1D6AD,
    0x1D6AE, 0x1D6AF, 0x1D6B0, 0x1D6B1, 0x1D6B2, 0x1D6B3, 0x1D6B4, 0x1D6B5, 0x1D6B6, 0x1D6B7,
    0x1D6B8, 0x1D6B9, 0x1D6BA, 0x1D6BB, 0x1D6BC, 0x1D6BD, 0x1D6BE, 0x1D6BF, 0x1D6C0, 0x1D6C1,
    0x1D6C2, 0x1D6C3, 0x1D6C4, 0x1D6C5, 0x1D6C6, 0x1D6C7, 0x1D6C8, 0x1D6C9, 0x1D6CA, 0x1D6CB,
    0x1D6CC, 0x1D6CD, 0x1D6CE, 0x1D6CF, 0x1D6D0, 0x1D6D1, 0x1D6D2, 0x1D6D3, 0x1D6D4, 0x1D6D5,
    0x1D6D6, 0x1D6D7, 0x1D6D8, 0x1D6D9, 0x1D6DA, 0x1D6DB, 0x1D6DC, 0x1D6DD, 0x1D6DE, 0x1D6DF,
    0x1D6E0, 0x1D6E1, 0x1D6E2, 0x1D6E3, 0x1D6E4, 0x1D6E5, 0x1D6E6, 0x1D6E7, 0x1D6E8, 0x1D6E9,
    0x1D6EA, 0x1D6EB, 0x1D6EC, 0x1D6ED, 0x1D6EE, 0x1D6EF, 0x1D6F0, 0x1D6F1, 0x1D6F2, 0x1D6F3,
    0x1D6F4, 0x1D6F5, 0x1D6F6, 0x1D6F7, 0x1D6F8, 0x1D6F9, 0x1D6FA, 0x1D6FB, 0x1D6FC, 0x1D6FD,
    0x1D6FE, 0x1D6FF, 0x1D700, 0x1D701, 0x1D702, 0x1D703, 0x1D704, 0x1D705, 0x1D706, 0x1D707,
    0x1D708, 0x1D709, 0x1D70A, 0x1D70B, 0x1D70C, 0x1D70D, 0x1D70E, 0x1D70F, 0x1D710, 0x1D711,
    0x1D712, 0x1D713, 0x1D714, 0x1D715, 0x1D716, 0x1D717, 0x1D718, 0x1D719, 0x1D71A, 0x1D71B,
    0x1D71C, 0x1D71D, 0x1D71E, 0x1D71F, 0x1D720, 0x1D721, 0x1D722, 0x1D723, 0x1D724, 0x1D725,
    0x1D726, 0x1D727, 0x1D728, 0x1D729, 0x1D72A, 0x1D72B, 0x1D72C, 0x1D72D, 0x1D72E, 0x1D72F,
    0x1D730, 0x1D731, 0x1D732, 0x1D733, 0x1D734, 0x1D735, 0x1D736, 0x1D737, 0x1D738, 0x1D739,
    0x1D73A, 0x1D73B, 0x1D73C, 0x1D73D, 0x1D73E, 0x1D73F, 0x1D740, 0x1D741, 0x1D742, 0x1D743,
    0x1D744, 0x1D745, 0x1D746, 0x1D747, 0x1D748, 0x1D749, 0x1D74A, 0x1D74B, 0x1D74C, 0x1D74D,
    0x1D74E, 0x1D74F, 0x1D750, 0x1D751, 0x1D752, 0x1D753, 0x1D754, 0x1D755, 0x1D756, 0x1D757,
    0x1D758, 0x1D759, 0x1D75A, 0x1D75B, 0x1D75C, 0x1D75D, 0x1D75E, 0x1D75F, 0x1D760, 0x1D761,
    0x1D762, 0x1D763, 0x1D764, 0x1D765, 0x1D766, 0x1D767, 0x1D768, 0x1D769, 0x1D76A, 0x1D76B,
    0x1D76C, 0x1D76D, 0x1D76E, 0x1D76F, 0x1D770, 0x1D771, 0x1D772, 0x1D773, 0x1D774, 0x1D775,
    0x1D776, 0x1D777, 0x1D778, 0x1D779, 0x1D77A, 0x1D77B, 0x1D77C, 0x1D77D, 0x1D77E, 0x1D77F,
    0x1D780, 0x1D781, 0x1D782, 0x1D783, 0x1D784, 0x1D785, 0x1D786, 0x1D787, 0x1D788, 0x1D789,
    0x1D78A, 0x1D78B, 0x1D78C, 0x1D78D, 0x1D78E, 0x1D78F, 0x1D790, 0x1D791, 0x1D792, 0x1D793,
    0x1D794, 0x1D795, 0x1D796, 0x1D797, 0x1D798, 0x1D799, 0x1D79A, 0x1D79B, 0x1D79C, 0x1D79D,
    0x1D79E, 0x1D79F, 0x1D7A0, 0x1D7A1, 0x1D7A2, 0x1D7A3, 0x1D7A4, 0x1D7A5, 0x1D7A6, 0x1D7A7,
    0x1D7A8, 0x1D7A9, 0x1D7AA, 0x1D7AB, 0x1D7AC, 0x1D7AD, 0x1D7AE, 0x1D7AF, 0x1D7B0, 0x1D7B1,
    0x1D7B2, 0x1D7B3, 0x1D7B4, 0x1D7B5, 0x1D7B6, 0x1D7B7, 0x1D7B8, 0x1D7B9, 0x1D7BA, 0x1D7BB,
    0x1D7BC, 0x1D7BD, 0x1D7BE, 0x1D7BF, 0x1D7C0, 0x1D7C1, 0x1D7C2, 0x1D7C3, 0x1D7C4, 0x1D7C5,
    0x1D7C6, 0x1D7C7, 0x1D7C8, 0x1D7C9, 0x1D7CA, 0x1D7CB, 0x1D7CE, 0x1D7CF, 0x1D7D0, 0x1D7D1,
    0x1D7D2, 0x1D7D3, 0x1D7D4, 0x1D7D5, 0x1D7D6, 0x1D7D7, 0x1D7D8, 0x1D7D9, 0x1D7DA, 0x1D7DB,
    0x1D7DC, 0x1D7DD, 0x1D7DE, 0x1D7DF, 0x1D7E0, 0x1D7E1, 0x1D7E2, 0x1D7E3, 0x1D7E4, 0x1D7E5,
    0x1D7E6, 0x1D7E7, 0x1D7E8, 0x1D7E9, 0x1D7EA, 0x1D7EB, 0x1D7EC, 0x1D7ED, 0x1D7EE, 0x1D7EF,
    0x1D7F0, 0x1D7F1, 0x1D7F2, 0x1D7F3, 0x1D7F4, 0x1D7F5, 0x1D7F6, 0x1D7F7, 0x1D7F8, 0x1D7F9,
    0x1D7FA, 0x1D7FB, 0x1D7FC, 0x1D7FD, 0x1D7FE, 0x1D7FF, 0x1E030, 0x1E031, 0x1E032, 0x1E033,
    0x1E034, 0x1E035, 0x1E036, 0x1E037, 0x1E038, 0x1E039, 0x1E03A, 0x1E03B, 0x1E03C, 0x1E03D,
    0x1E03E, 0x1E03F, 0x1E040, 0x1E041, 0x1E042, 0x1E043, 0x1E044, 0x1E045, 0x1E046, 0x1E047,
    0x1E048, 0x1E049, 0x1E04A, 0x1E04B, 0x1E04C, 0x1E04D, 0x1E04E, 0x1E04F, 0x1E050, 0x1E051,
    0x1E052, 0x1E053, 0x1E054, 0x1E055, 0x1E056, 0x1E057, 0x1E058, 0x1E059, 0x1E05A, 0x1E05B,
    0x1E05C, 0x1E05D, 0x1E05E, 0x1E05F, 0x1E060, 0x1E061, 0x1E062, 0x1E063, 0x1E064, 0x1E065,
    0x1E066, 0x1E067, 0x1E068, 0x1E069, 0x1E06A, 0x1E06B, 0x1E06C, 0x1E06D, 0x1EE00, 0x1EE01,
    0x1EE02, 0x1EE03, 0x1EE05, 0x1EE06, 0x1EE07, 0x1EE08, 0x1EE09, 0x1EE0A, 0x1EE0B, 0x1EE0C,
    0x1EE0D, 0x1EE0E, 0x1EE0F, 0x1EE10, 0x1EE11, 0x1EE12, 0x1EE13, 0x1EE14, 0x1EE15, 0x1EE16,
    0x1EE17, 0x1EE18, 0x1EE19, 0x1EE1A, 0x1EE1B, 0x1EE1C, 0x1EE1D, 0x1EE1E, 0x1EE1F, 0x1EE21,
    0x1EE22, 0x1EE24, 0x1EE27, 0x1EE29, 0x1EE2A, 0x1EE2B, 0x1EE2C, 0x1EE2D, 0x1EE2E, 0x1EE2F,
    0x1EE30, 0x1EE31, 0x1EE32, 0x1EE34, 0x1EE35, 0x1EE36, 0x1EE37, 0x1EE39, 0x1EE3B, 0x1EE42,
    0x1EE47, 0x1EE49, 0x1EE4B, 0x1EE4D, 0x1EE4E, 0x1EE4F, 0x1EE51, 0x1EE52, 0x1EE54, 0x1EE57,
    0x1EE59, 0x1EE5B, 0x1EE5D, 0x1EE5F, 0x1EE61, 0x1EE62, 0x1EE64, 0x1EE67, 0x1EE68, 0x1EE69,
    0x1EE6A, 0x1EE6C, 0x1EE6D, 0x1EE6E, 0x1EE6F, 0x1EE70, 0x1EE71, 0x1EE72, 0x1EE74, 0x1EE75,
    0x1EE76, 0x1EE77, 0x1EE79, 0x1EE7A, 0x1EE7B, 0x1EE7C, 0x1EE7E, 0x1EE80, 0x1EE81, 0x1EE82,
    0x1EE83, 0x1EE84, 0x1EE85, 0x1EE86, 0x1EE87, 0x1EE88, 0x1EE89, 0x1EE8B, 0x1EE8C, 0x1EE8D,
    0x1EE8E, 0x1EE8F, 0x1EE90, 0x1EE91, 0x1EE92, 0x1EE93, 0x1EE94, 0x1EE95, 0x1EE96, 0x1EE97,
    0x1EE98, 0x1EE99, 0x1EE9A, 0x1EE9B, 0x1EEA1, 0x1EEA2, 0x1EEA3, 0x1EEA5, 0x1EEA6, 0x1EEA7,
    0x1EEA8, 0x1EEA9, 0x1EEAB, 0x1EEAC, 0x1EEAD, 0x1EEAE, 0x1EEAF, 0x1EEB0, 0x1EEB1, 0x1EEB2,
    0x1EEB3, 0x1EEB4, 0x1EEB5, 0x1EEB6, 0x1EEB7, 0x1EEB8, 0x1EEB9, 0x1EEBA, 0x1EEBB, 0x1F100,
    0x1F101, 0x1F102, 0x1F103, 0x1F104, 0x1F105, 0x1F106, 0x1F107, 0x1F108, 0x1F109, 0x1F10A,
    0x1F110, 0x1F111, 0x1F112, 0x1F113, 0x1F114, 0x1F115, 0x1F116, 0x1F117, 0x1F118, 0x1F119,
    0x1F11A, 0x1F11B, 0x1F11C, 0x1F11D, 0x1F11E, 0x1F11F, 0x1F120, 0x1F121, 0x1F122, 0x1F123,
    0x1F124, 0x1F125, 0x1F126, 0x1F127, 0x1F128, 0x1F129, 0x1F12A, 0x1F12B, 0x1F12C, 0x1F12D,
    0x1F12E, 0x1F130, 0x1F131, 0x1F132, 0x1F133, 0x1F134, 0x1F135, 0x1F136, 0x1F137, 0x1F138,
    0x1F139, 0x1F13A, 0x1F13B, 0x1F13C, 0x1F13D, 0x1F13E, 0x1F13F, 0x1F140, 0x1F141, 0x1F142,
    0x1F143, 0x1F144, 0x1F145, 0x1F146, 0x1F147, 0x1F148, 0x1F149, 0x1F14A, 0x1F14B, 0x1F14C,
    0x1F14D, 0x1F14E, 0x1F14F, 0x1F16A, 0x1F16B, 0x1F16C, 0x1F190, 0x1F200, 0x1F201, 0x1F202,
    0x1F210, 0x1F211, 0x1F212, 0x1F213, 0x1F214, 0x1F215, 0x1F216, 0x1F217, 0x1F218, 0x1F219,
    0x1F21A, 0x1F21B, 0x1F21C, 0x1F21D, 0x1F21E, 0x1F21F, 0x1F220, 0x1F221, 0x1F222, 0x1F223,
    0x1F224, 0x1F225, 0x1F226, 0x1F227, 0x1F228, 0x1F229, 0x1F22A, 0x1F22B, 0x1F22C, 0x1F22D,
    0x1F22E, 0x1F22F, 0x1F230, 0x1F231, 0x1F232, 0x1F233, 0x1F234, 0x1F235, 0x1F236, 0x1F237,
    0x1F238, 0x1F239, 0x1F23A, 0x1F23B, 0x1F240, 0x1F241, 0x1F242, 0x1F243, 0x1F244, 0x1F245,
    0x1F246, 0x1F247, 0x1F248, 0x1F250, 0x1F251, 0x1FBF0, 0x1FBF1, 0x1FBF2, 0x1FBF3, 0x1FBF4,
    0x1FBF5, 0x1FBF6, 0x1FBF7, 0x1FBF8, 0x1FBF9, 0x2F800, 0x2F801, 0x2F802, 0x2F803, 0x2F804,
    0x2F805, 0x2F806, 0x2F807, 0x2F808, 0x2F809, 0x2F80A, 0x2F80B, 0x2F80C, 0x2F80D, 0x2F80E,
    0x2F80F, 0x2F810, 0x2F811, 0x2F812, 0x2F813, 0x2F814, 0x2F815, 0x2F816, 0x2F817, 0x2F818,
    0x2F819, 0x2F81A, 0x2F81B, 0x2F81C, 0x2F81D, 0x2F81E, 0x2F81F, 0x2F820, 0x2F821, 0x2F822,
    0x2F823, 0x2F824, 0x2F825, 0x2F826, 0x2F827, 0x2F828, 0x2F829, 0x2F82A, 0x2F82B, 0x2F82C,
    0x2F82D, 0x2F82E, 0x2F82F, 0x2F830, 0x2F831, 0x2F832, 0x2F833, 0x2F834, 0x2F835, 0x2F836,
    0x2F837, 0x2F838, 0x2F839, 0x2F83A, 0x2F83B, 0x2F83C, 0x2F83D, 0x2F83E, 0x2F83F, 0x2F840,
    0x2F841, 0x2F842, 0x2F843, 0x2F844, 0x2F845, 0x2F846, 0x2F847, 0x2F848, 0x2F849, 0x2F84A,
    0x2F84B, 0x2F84C, 0x2F84D, 0x2F84E, 0x2F84F, 0x2F850, 0x2F851, 0x2F852, 0x2F853, 0x2F854,
    0x2F855, 0x2F856, 0x2F857, 0x2F858, 0x2F859, 0x2F85A, 0x2F85B, 0x2F85C, 0x2F85D, 0x2F85E,
    0x2F85F, 0x2F860, 0x2F861, 0x2F862, 0x2F863, 0x2F864, 0x2F865, 0x2F866, 0x2F867, 0x2F868,
    0x2F869, 0x2F86A, 0x2F86B, 0x2F86C, 0x2F86D, 0x2F86E, 0x2F86F, 0x2F870, 0x2F871, 0x2F872,
    0x2F873, 0x2F874, 0x2F875, 0x2F876, 0x2F877, 0x2F878, 0x2F879, 0x2F87A, 0x2F87B, 0x2F87C,
    0x2F87D, 0x2F87E, 0x2F87F, 0x2F880, 0x2F881, 0x2F882, 0x2F883, 0x2F884, 0x2F885, 0x2F886,
    0x2F887, 0x2F888, 0x2F889, 0x2F88A, 0x2F88B, 0x2F88C, 0x2F88D, 0x2F88E, 0x2F88F, 0x2F890,
    0x2F891, 0x2F892, 0x2F893, 0x2F894, 0x2F895, 0x2F896, 0x2F897, 0x2F898, 0x2F899, 0x2F89A,
    0x2F89B, 0x2F89C, 0x2F89D, 0x2F89E, 0x2F89F, 0x2F8A0, 0x2F8A1, 0x2F8A2, 0x2F8A3, 0x2F8A4,
    0x2F8A5, 0x2F8A6, 0x2F8A7, 0x2F8A8, 0x2F8A9, 0x2F8AA, 0x2F8AB, 0x2F8AC, 0x2F8AD, 0x2F8AE,
    0x2F8AF, 0x2F8B0, 0x2F8B1, 0x2F8B2, 0x2F8B3, 0x2F8B4, 0x2F8B5, 0x2F8B6, 0x2F8B7, 0x2F8B8,
    0x2F8B9, 0x2F8BA, 0x2F8BB, 0x2F8BC, 0x2F8BD, 0x2F8BE, 0x2F8BF, 0x2F8C0, 0x2F8C1, 0x2F8C2,
    0x2F8C3, 0x2F8C4, 0x2F8C5, 0x2F8C6, 0x2F8C7, 0x2F8C8, 0x2F8C9, 0x2F8CA, 0x2F8CB, 0x2F8CC,
    0x2F8CD, 0x2F8CE, 0x2F8CF, 0x2F8D0, 0x2F8D1, 0x2F8D2, 0x2F8D3, 0x2F8D4, 0x2F8D5, 0x2F8D6,
    0x2F8D7, 0x2F8D8, 0x2F8D9, 0x2F8DA, 0x2F8DB, 0x2F8DC, 0x2F8DD, 0x2F8DE, 0x2F8DF, 0x2F8E0,
    0x2F8E1, 0x2F8E2, 0x2F8E3, 0x2F8E4, 0x2F8E5, 0x2F8E6, 0x2F8E7, 0x2F8E8, 0x2F8E9, 0x2F8EA,
    0x2F8EB, 0x2F8EC, 0x2F8ED, 0x2F8EE, 0x2F8EF, 0x2F8F0, 0x2F8F1, 0x2F8F2, 0x2F8F3, 0x2F8F4,
    0x2F8F5, 0x2F8F6, 0x2F8F7, 0x2F8F8, 0x2F8F9, 0x2F8FA, 0x2F8FB, 0x2F8FC, 0x2F8FD, 0x2F8FE,
    0x2F8FF, 0x2F900, 0x2F901, 0x2F902, 0x2F903, 0x2F904, 0x2F905, 0x2F906, 0x2F907, 0x2F908,
    0x2F909, 0x2F90A, 0x2F90B, 0x2F90C, 0x2F90D, 0x2F90E, 0x2F90F, 0x2F910, 0x2F911, 0x2F912,
    0x2F913, 0x2F914, 0x2F915, 0x2F916, 0x2F917, 0x2F918, 0x2F919, 0x2F91A, 0x2F91B, 0x2F91C,
    0x2F91D, 0x2F91E, 0x2F91F, 0x2F920, 0x2F921, 0x2F922, 0x2F923, 0x2F924, 0x2F925, 0x2F926,
    0x2F927, 0x2F928, 0x2F929, 0x2F92A, 0x2F92B, 0x2F92C, 0x2F92D, 0x2F92E, 0x2F92F, 0x2F930,
    0x2F931, 0x2F932, 0x2F933, 0x2F934, 0x2F935, 0x2F936, 0x2F937, 0x2F938, 0x2F939, 0x2F93A,
    0x2F93B, 0x2F93C, 0x2F93D, 0x2F93E, 0x2F93F, 0x2F940, 0x2F941, 0x2F942, 0x2F943, 0x2F944,
    0x2F945, 0x2F946, 0x2F947, 0x2F948, 0x2F949, 0x2F94A, 0x2F94B, 0x2F94C, 0x2F94D, 0x2F94E,
    0x2F94F, 0x2F950, 0x2F951, 0x2F952, 0x2F953, 0x2F954, 0x2F955, 0x2F956, 0x2F957, 0x2F958,
    0x2F959, 0x2F95A, 0x2F95B, 0x2F95C, 0x2F95D, 0x2F95E, 0x2F95F, 0x2F960, 0x2F961, 0x2F962,
    0x2F963, 0x2F964, 0x2F965, 0x2F966, 0x2F967, 0x2F968, 0x2F969, 0x2F96A, 0x2F96B, 0x2F96C,
    0x2F96D, 0x2F96E, 0x2F96F, 0x2F970, 0x2F971, 0x2F972, 0x2F973, 0x2F974, 0x2F975, 0x2F976,
    0x2F977, 0x2F978, 0x2F979, 0x2F97A, 0x2F97B, 0x2F97C, 0x2F97D, 0x2F97E, 0x2F97F, 0x2F980,
    0x2F981, 0x2F982, 0x2F983, 0x2F984, 0x2F985, 0x2F986, 0x2F987, 0x2F988, 0x2F989, 0x2F98A,
    0x2F98B, 0x2F98C, 0x2F98D, 0x2F98E, 0x2F98F, 0x2F990, 0x2F991, 0x2F992, 0x2F993, 0x2F994,
    0x2F995, 0x2F996, 0x2F997, 0x2F998, 0x2F999, 0x2F99A, 0x2F99B, 0x2F99C, 0x2F99D, 0x2F99E,
    0x2F99F, 0x2F9A0, 0x2F9A1, 0x2F9A2, 0x2F9A3, 0x2F9A4, 0x2F9A5, 0x2F9A6, 0x2F9A7, 0x2F9A8,
    0x2F9A9, 0x2F9AA, 0x2F9AB, 0x2F9AC, 0x2F9AD, 0x2F9AE, 0x2F9AF, 0x2F9B0, 0x2F9B1, 0x2F9B2,
    0x2F9B3, 0x2F9B4, 0x2F9B5, 0x2F9B6, 0x2F9B7, 0x2F9B8, 0x2F9B9, 0x2F9BA, 0x2F9BB, 0x2F9BC,
    0x2F9BD, 0x2F9BE, 0x2F9BF, 0x2F9C0, 0x2F9C1, 0x2F9C2, 0x2F9C3, 0x2F9C4, 0x2F9C5, 0x2F9C6,
    0x2F9C7, 0x2F9C8, 0x2F9C9, 0x2F9CA, 0x2F9CB, 0x2F9CC, 0x2F9CD, 0x2F9CE, 0x2F9CF, 0x2F9D0,
    0x2F9D1, 0x2F9D2, 0x2F9D3, 0x2F9D4, 0x2F9D5, 0x2F9D6, 0x2F9D7, 0x2F9D8, 0x2F9D9, 0x2F9DA,
    0x2F9DB, 0x2F9DC, 0x2F9DD, 0x2F9DE, 0x2F9DF, 0x2F9E0, 0x2F9E1, 0x2F9E2, 0x2F9E3, 0x2F9E4,
    0x2F9E5, 0x2F9E6, 0x2F9E7, 0x2F9E8, 0x2F9E9, 0x2F9EA, 0x2F9EB, 0x2F9EC, 0x2F9ED, 0x2F9EE,
    0x2F9EF, 0x2F9F0, 0x2F9F1, 0x2F9F2, 0x2F9F3, 0x2F9F4, 0x2F9F5, 0x2F9F6, 0x2F9F7, 0x2F9F8,
    0x2F9F9, 0x2F9FA, 0x2F9FB, 0x2F9FC, 0x2F9FD, 0x2F9FE, 0x2F9FF, 0x2FA00, 0x2FA01, 0x2FA02,
    0x2FA03, 0x2FA04, 0x2FA05, 0x2FA06, 0x2FA07, 0x2FA08, 0x2FA09, 0x2FA0A, 0x2FA0B, 0x2FA0C,
    0x2FA0D, 0x2FA0E, 0x2FA0F, 0x2FA10, 0x2FA11, 0x2FA12, 0x2FA13, 0x2FA14, 0x2FA15, 0x2FA16,
    0x2FA17, 0x2FA18, 0x2FA19, 0x2FA1A, 0x2FA1B, 0x2FA1C, 0x2FA1D,
];

static NFKC_OFFSETS: [u16; 4862] = [
    0, 1, 2, 3, 5, 6, 7, 12, 17, 22, 24, 26, 29, 32, 35, 36, 39, 42, 45, 47, 49, 51, 53, 55, 57,
    59, 61, 63, 64, 66, 67, 68, 70, 72, 74, 75, 76, 78, 79, 80, 81, 83, 85, 87, 89, 93, 95, 96, 98,
    100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 128, 132, 136, 140, 144, 150,
    156, 162, 168, 174, 180, 186, 192, 198, 204, 210, 216, 222, 228, 234, 240, 246, 252, 258, 264,
    270, 276, 282, 285, 291, 297, 303, 309, 315, 321, 327, 333, 339, 348, 354, 363, 369, 375, 381,
    387, 393, 399, 405, 408, 409, 411, 412, 413, 414, 416, 417, 418, 419, 420, 421, 422, 423, 424,
    425, 427, 428, 429, 430, 431, 432, 433, 435, 437, 440, 441, 442, 443, 445, 447, 449, 450, 451,
    452, 454, 455, 457, 460, 463, 464, 465, 466, 469, 471, 472, 475, 477, 479, 481, 483, 485, 486,
    487, 488, 489, 491, 493, 495, 497, 499, 501, 503, 504, 506, 508, 510, 511, 513, 515, 517, 519,
    521, 523, 526, 528, 530, 533, 535, 537, 539, 541, 543, 545, 547, 549, 551, 553, 555, 557, 559,
    562, 564, 566, 567, 569, 571, 573, 575, 578, 581, 583, 585, 587, 589, 591, 593, 595, 597, 599,
    601, 603, 605, 607, 609, 611, 612, 614, 616, 619, 620, 622, 625, 631, 640, 646, 655, 657, 659,
    661, 663, 675, 676, 677, 678, 679, 680, 681, 682, 683, 684, 687, 688, 689, 690, 691, 692, 693,
    694, 695, 696, 697, 698, 699, 700, 701, 702, 705, 706, 707, 708, 709, 710, 711, 712, 714, 715,
    716, 717, 718, 719, 720, 721, 722, 724, 727, 730, 731, 734, 737, 740, 742, 745, 746, 747, 748,
    749, 750, 752, 753, 754, 755, 756, 757, 759, 760, 761, 762, 763, 764, 766, 769, 771, 772, 774,
    775, 776, 778, 779, 780, 781, 782, 783, 784, 785, 787, 789, 791, 793, 794, 797, 799, 801, 803,
    805, 808, 809, 810, 811, 812, 813, 818, 823, 829, 834, 839, 844, 849, 854, 859, 864, 869, 874,
    879, 884, 889, 893, 894, 896, 899, 901, 902, 904, 907, 911, 913, 914, 916, 919, 920, 921, 922,
    923, 924, 926, 929, 931, 932, 934, 937, 941, 943, 944, 946, 949, 950, 951, 952, 953, 958, 964,
    973, 979, 988, 991, 994, 995, 996, 997, 998, 999, 1000, 1001, 1002, 1003, 1005, 1007, 1009,
    1011, 1013, 1015, 1017, 1019, 1021, 1023, 1025, 1028, 1031, 1034, 1037, 1040, 1043, 1046, 1049,
    1052, 1056, 1060, 1064, 1068, 1072, 1076, 1080, 1084, 1088, 1092, 1096, 1098, 1100, 1102, 1104,
    1106, 1108, 1110, 1112, 1114, 1117, 1120, 1123, 1126, 1129, 1132, 1135, 1138, 1141, 1144, 1147,
    1150, 1153, 1156, 1159, 1162, 1165, 1168, 1171, 1174, 1177, 1180, 1183, 1186, 1189, 1192, 1195,
    1198, 1201, 1204, 1207, 1210, 1213, 1216, 1219, 1222, 1225, 1226, 1227, 1228, 1229, 1230, 1231,
    1232, 1233, 1234, 1235, 1236, 1237, 1238, 1239, 1240, 1241, 1242, 1243, 1244, 1245, 1246, 1247,
    1248, 1249, 1250, 1251, 1252, 1253, 1254, 1255, 1256, 1257, 1258, 1259, 1260, 1261, 1262, 1263,
    1264, 1265, 1266, 1267, 1268, 1269, 1270, 1271, 1272, 1273, 1274, 1275, 1276, 1277, 1278, 1290,
    1293, 1295, 1298, 1303, 1304, 1305, 1308, 1311, 1314, 1317, 1320, 1323, 1326, 1329, 1332, 1335,
    1338, 1341, 1344, 1347, 1350, 1353, 1356, 1359, 1362, 1365, 1368, 1371, 1374, 1377, 1380, 1383,
    1386, 1389, 1392, 1395, 1398, 1401, 1404, 1407, 1410, 1413, 1416, 1419, 1422, 1425, 1428, 1431,
    1434, 1437, 1440, 1443, 1446, 1449, 1452, 1455, 1458, 1461, 1464, 1467, 1470, 1473, 1476, 1479,
    1482, 1485, 1488, 1491, 1494, 1497, 1500, 1503, 1506, 1509, 1512, 1515, 1518, 1521, 1524, 1527,
    1530, 1533, 1536, 1539, 1542, 1545, 1548, 1551, 1554, 1557, 1560, 1563, 1566, 1569, 1572, 1575,
    1578, 1581, 1584, 1587, 1590, 1593, 1596, 1599, 1602, 1605, 1608, 1611, 1614, 1617, 1620, 1623,
    1626, 1629, 1632, 1635, 1638, 1641, 1644, 1647, 1650, 1653, 1656, 1659, 1662, 1665, 1668, 1671,
    1674, 1677, 1680, 1683, 1686, 1689, 1692, 1695, 1698, 1701, 1704, 1707, 1710, 1713, 1716, 1719,
    1722, 1725, 1728, 1731, 1734, 1737, 1740, 1743, 1746, 1749, 1752, 1755, 1758, 1761, 1764, 1767,
    1770, 1773, 1776, 1779, 1782, 1785, 1788, 1791, 1794, 1797, 1800, 1803, 1806, 1809, 1812, 1815,
    1818, 1821, 1824, 1827, 1830, 1833, 1836, 1839, 1842, 1845, 1848, 1851, 1854, 1857, 1860, 1863,
    1866, 1869, 1872, 1875, 1878, 1881, 1884, 1887, 1890, 1893, 1896, 1899, 1902, 1905, 1908, 1911,
    1914, 1917, 1920, 1923, 1926, 1929, 1932, 1935, 1938, 1941, 1944, 1947, 1950, 1953, 1956, 1959,
    1962, 1965, 1968, 1974, 1980, 1983, 1986, 1989, 1992, 1995, 1998, 2001, 2004, 2007, 2010, 2013,
    2016, 2019, 2022, 2025, 2028, 2031, 2034, 2037, 2040, 2043, 2046, 2049, 2052, 2055, 2058, 2061,
    2064, 2067, 2070, 2073, 2076, 2079, 2082, 2085, 2088, 2091, 2094, 2097, 2100, 2103, 2106, 2109,
    2112, 2115, 2118, 2121, 2124, 2127, 2130, 2133, 2136, 2139, 2142, 2145, 2148, 2151, 2154, 2157,
    2160, 2163, 2166, 2169, 2172, 2175, 2178, 2181, 2184, 2187, 2190, 2193, 2196, 2199, 2202, 2205,
    2208, 2211, 2214, 2217, 2220, 2223, 2226, 2229, 2232, 2235, 2238, 2241, 2244, 2247, 2250, 2253,
    2256, 2259, 2262, 2265, 2268, 2271, 2274, 2277, 2280, 2283, 2286, 2289, 2292, 2295, 2298, 2301,
    2304, 2309, 2314, 2319, 2324, 2329, 2334, 2339, 2344, 2349, 2354, 2359, 2364, 2369, 2374, 2379,
    2384, 2389, 2394, 2399, 2404, 2409, 2414, 2419, 2424, 2429, 2434, 2439, 2444, 2449, 2457, 2465,
    2470, 2475, 2480, 2485, 2490, 2495, 2500, 2505, 2510, 2515, 2520, 2525, 2530, 2535, 2540, 2545,
    2550, 2555, 2560, 2565, 2570, 2575, 2580, 2585, 2590, 2595, 2600, 2605, 2610, 2615, 2620, 2625,
    2630, 2635, 2640, 2645, 2648, 2651, 2654, 2657, 2660, 2662, 2664, 2666, 2668, 2670, 2672, 2674,
    2676, 2678, 2680, 2682, 2684, 2686, 2688, 2690, 2693, 2696, 2699, 2702, 2705, 2708, 2711, 2714,
    2717, 2720, 2723, 2726, 2729, 2732, 2735, 2738, 2741, 2744, 2747, 2750, 2753, 2756, 2759, 2762,
    2765, 2768, 2771, 2774, 2780, 2786, 2789, 2792, 2795, 2798, 2801, 2804, 2807, 2810, 2813, 2816,
    2819, 2822, 2825, 2828, 2831, 2834, 2837, 2840, 2843, 2846, 2849, 2852, 2855, 2858, 2861, 2864,
    2867, 2870, 2873, 2876, 2879, 2882, 2885, 2888, 2891, 2894, 2897, 2900, 2903, 2906, 2909, 2912,
    2915, 2918, 2921, 2924, 2927, 2930, 2933, 2936, 2938, 2940, 2942, 2944, 2946, 2948, 2950, 2952,
    2954, 2956, 2958, 2960, 2962, 2964, 2966, 2970, 2974, 2978, 2982, 2986, 2990, 2994, 2998, 3002,
    3007, 3012, 3017, 3019, 3022, 3024, 3027, 3030, 3033, 3036, 3039, 3042, 3045, 3048, 3051, 3054,
    3057, 3060, 3063, 3066, 3069, 3072, 3075, 3078, 3081, 3084, 3087, 3090, 3093, 3096, 3099, 3102,
    3105, 3108, 3111, 3114, 3117, 3120, 3123, 3126, 3129, 3132, 3135, 3138, 3141, 3144, 3147, 3150,
    3153, 3156, 3159, 3162, 3165, 3168, 3174, 3186, 3198, 3210, 3219, 3231, 3240, 3249, 3264, 3276,
    3285, 3294, 3303, 3315, 3327, 3336, 3345, 3351, 3360, 3372, 3384, 3390, 3405, 3423, 3438, 3447,
    3462, 3477, 3489, 3498, 3507, 3516, 3528, 3543, 3555, 3564, 3573, 3582, 3588, 3594, 3600, 3606,
    3615, 3624, 3639, 3648, 3660, 3675, 3684, 3690, 3696, 3711, 3723, 3738, 3747, 3762, 3768, 3777,
    3786, 3795, 3804, 3813, 3825, 3834, 3840, 3849, 3858, 3867, 3879, 3888, 3897, 3906, 3921, 3933,
    3939, 3954, 3960, 3972, 3984, 3993, 4002, 4011, 4023, 4029, 4038, 4050, 4056, 4071, 4080, 4084,
    4088, 4092, 4096, 4100, 4104, 4108, 4112, 4116, 4120, 4125, 4130, 4135, 4140, 4145, 4150, 4155,
    4160, 4165, 4170, 4175, 4180, 4185, 4190, 4195, 4198, 4200, 4202, 4205, 4207, 4209, 4211, 4214,
    4217, 4219, 4225, 4231, 4237, 4243, 4255, 4257, 4259, 4262, 4264, 4266, 4268, 4270, 4272, 4275,
    4279, 4281, 4283, 4286, 4289, 4291, 4293, 4295, 4298, 4301, 4304, 4307, 4310, 4312, 4314, 4316,
    4318, 4320, 4323, 4325, 4327, 4329, 4332, 4335, 4337, 4340, 4343, 4346, 4348, 4351, 4356, 4362,
    4364, 4367, 4370, 4373, 4376, 4383, 4391, 4393, 4395, 4398, 4400, 4402, 4404, 4407, 4409, 4411,
    4413, 4415, 4417, 4420, 4422, 4424, 4426, 4429, 4432, 4436, 4438, 4440, 4442, 4448, 4451, 4453,
    4455, 4457, 4459, 4461, 4463, 4465, 4467, 4469, 4471, 4474, 4476, 4478, 4481, 4484, 4486, 4490,
    4493, 4495, 4497, 4499, 4501, 4506, 4511, 4515, 4519, 4523, 4527, 4531, 4535, 4539, 4543, 4547,
    4552, 4557, 4562, 4567, 4572, 4577, 4582, 4587, 4592, 4597, 4602, 4607, 4612, 4617, 4622, 4627,
    4632, 4637, 4642, 4647, 4652, 4657, 4660, 4662, 4664, 4667, 4668, 4669, 4670, 4672, 4674, 4677,
    4680, 4682, 4685, 4687, 4690, 4693, 4696, 4699, 4702, 4705, 4708, 4711, 4714, 4717, 4720, 4723,
    4726, 4729, 4732, 4735, 4738, 4741, 4744, 4747, 4750, 4753, 4756, 4759, 4762, 4765, 4768, 4771,
    4774, 4777, 4780, 4783, 4786, 4789, 4792, 4795, 4798, 4801, 4804, 4807, 4810, 4813, 4816, 4819,
    4822, 4825, 4828, 4831, 4834, 4837, 4840, 4843, 4846, 4849, 4852, 4855, 4858, 4861, 4864, 4867,
    4870, 4873, 4876, 4879, 4882, 4885, 4888, 4891, 4894, 4897, 4900, 4903, 4906, 4909, 4912, 4915,
    4918, 4921, 4924, 4927, 4930, 4933, 4936, 4939, 4942, 4945, 4948, 4951, 4954, 4957, 4960, 4963,
    4966, 4969, 4972, 4975, 4978, 4981, 4984, 4987, 4990, 4993, 4996, 4999, 5002, 5005, 5008, 5011,
    5014, 5017, 5020, 5023, 5026, 5029, 5032, 5035, 5038, 5041, 5044, 5047, 5050, 5053, 5056, 5059,
    5062, 5065, 5068, 5071, 5074, 5077, 5080, 5083, 5086, 5089, 5092, 5095, 5098, 5101, 5104, 5107,
    5110, 5113, 5116, 5119, 5122, 5125, 5128, 5131, 5134, 5137, 5140, 5143, 5146, 5149, 5152, 5155,
    5158, 5161, 5164, 5167, 5170, 5173, 5176, 5179, 5182, 5185, 5188, 5191, 5194, 5197, 5200, 5203,
    5206, 5209, 5212, 5215, 5218, 5221, 5224, 5227, 5230, 5233, 5236, 5239, 5242, 5245, 5248, 5251,
    5254, 5257, 5260, 5263, 5266, 5269, 5272, 5275, 5278, 5281, 5284, 5287, 5290, 5293, 5296, 5299,
    5302, 5305, 5308, 5311, 5314, 5317, 5320, 5323, 5326, 5329, 5332, 5335, 5338, 5341, 5344, 5347,
    5350, 5353, 5356, 5359, 5362, 5365, 5368, 5371, 5374, 5377, 5380, 5383, 5386, 5389, 5392, 5395,
    5398, 5401, 5404, 5407, 5410, 5413, 5416, 5419, 5422, 5425, 5428, 5431, 5434, 5437, 5440, 5443,
    5446, 5449, 5452, 5455, 5458, 5461, 5464, 5467, 5470, 5473, 5476, 5479, 5482, 5485, 5488, 5491,
    5494, 5497, 5500, 5503, 5506, 5509, 5512, 5515, 5518, 5521, 5524, 5527, 5530, 5533, 5536, 5539,
    5542, 5545, 5548, 5551, 5554, 5557, 5560, 5563, 5566, 5569, 5572, 5575, 5578, 5581, 5584, 5587,
    5590, 5593, 5596, 5599, 5602, 5605, 5608, 5611, 5614, 5617, 5620, 5623, 5626, 5629, 5632, 5635,
    5638, 5641, 5644, 5647, 5650, 5653, 5656, 5659, 5662, 5665, 5668, 5671, 5674, 5677, 5680, 5683,
    5686, 5689, 5692, 5695, 5698, 5701, 5704, 5707, 5710, 5713, 5716, 5719, 5722, 5725, 5728, 5731,
    5734, 5737, 5740, 5743, 5747, 5750, 5753, 5756, 5759, 5762, 5765, 5768, 5771, 5774, 5777, 5780,
    5783, 5786, 5789, 5792, 5795, 5798, 5801, 5804, 5807, 5810, 5813, 5816, 5819, 5822, 5825, 5828,
    5831, 5834, 5837, 5840, 5843, 5846, 5849, 5852, 5855, 5858, 5861, 5864, 5867, 5870, 5873, 5876,
    5879, 5882, 5885, 5888, 5891, 5894, 5897, 5900, 5903, 5906, 5909, 5912, 5915, 5918, 5921, 5924,
    5927, 5930, 5933, 5936, 5939, 5942, 5945, 5948, 5951, 5954, 5957, 5960, 5963, 5966, 5969, 5972,
    5975, 5978, 5981, 5984, 5987, 5990, 5993, 5996, 5999, 6002, 6005, 6008, 6011, 6014, 6017, 6020,
    6023, 6026, 6029, 6032, 6035, 6039, 6043, 6047, 6050, 6053, 6056, 6060, 6064, 6068, 6071, 6074,
    6076, 6078, 6080, 6083, 6086, 6088, 6090, 6094, 6098, 6102, 6106, 6110, 6114, 6118, 6120, 6122,
    6124, 6126, 6128, 6130, 6132, 6134, 6136, 6137, 6141, 6145, 6151, 6157, 6161, 6165, 6169, 6173,
    6177, 6181, 6185, 6189, 6193, 6197, 6201, 6205, 6209, 6213, 6217, 6221, 6225, 6229, 6233, 6237,
    6241, 6245, 6249, 6253, 6257, 6261, 6265, 6269, 6273, 6275, 6277, 6279, 6281, 6283, 6285, 6287,
    6289, 6291, 6293, 6295, 6297, 6299, 6301, 6303, 6305, 6307, 6309, 6311, 6313, 6315, 6317, 6319,
    6321, 6323, 6325, 6327, 6329, 6331, 6333, 6335, 6337, 6339, 6341, 6343, 6345, 6347, 6349, 6351,
    6353, 6355, 6357, 6359, 6361, 6363, 6365, 6367, 6369, 6371, 6373, 6375, 6377, 6379, 6381, 6383,
    6385, 6387, 6389, 6391, 6393, 6395, 6397, 6399, 6401, 6403, 6405, 6407, 6409, 6411, 6413, 6415,
    6417, 6419, 6421, 6423, 6425, 6427, 6429, 6431, 6433, 6435, 6437, 6439, 6441, 6443, 6445, 6447,
    6449, 6451, 6453, 6455, 6457, 6459, 6461, 6463, 6465, 6467, 6469, 6471, 6473, 6475, 6477, 6479,
    6481, 6483, 6485, 6487, 6489, 6493, 6495, 6497, 6499, 6501, 6503, 6505, 6507, 6509, 6511, 6513,
    6515, 6517, 6521, 6525, 6529, 6533, 6537, 6541, 6545, 6549, 6553, 6557, 6561, 6565, 6569, 6573,
    6577, 6581, 6585, 6589, 6591, 6593, 6595, 6597, 6601, 6605, 6609, 6613, 6617, 6621, 6625, 6629,
    6633, 6637, 6641, 6645, 6649, 6653, 6657, 6661, 6665, 6669, 6673, 6677, 6681, 6685, 6689, 6693,
    6697, 6701, 6705, 6709, 6713, 6717, 6721, 6725, 6729, 6733, 6737, 6741, 6745, 6749, 6753, 6757,
    6761, 6765, 6769, 6773, 6777, 6781, 6785, 6789, 6793, 6797, 6801, 6805, 6809, 6813, 6817, 6821,
    6825, 6829, 6833, 6837, 6841, 6845, 6849, 6853, 6857, 6861, 6865, 6869, 6873, 6877, 6881, 6885,
    6889, 6893, 6897, 6901, 6905, 6909, 6913, 6917, 6921, 6925, 6929, 6933, 6937, 6941, 6945, 6949,
    6953, 6957, 6961, 6965, 6969, 6973, 6977, 6981, 6985, 6989, 6993, 6997, 7001, 7005, 7009, 7013,
    7017, 7021, 7025, 7029, 7033, 7037, 7041, 7045, 7049, 7053, 7057, 7061, 7065, 7069, 7073, 7077,
    7081, 7085, 7089, 7093, 7097, 7101, 7105, 7109, 7113, 7117, 7121, 7125, 7129, 7133, 7137, 7141,
    7145, 7149, 7153, 7157, 7161, 7165, 7169, 7173, 7177, 7181, 7185, 7189, 7193, 7197, 7201, 7205,
    7209, 7213, 7217, 7221, 7225, 7229, 7233, 7237, 7241, 7245, 7249, 7253, 7257, 7261, 7265, 7269,
    7273, 7277, 7281, 7285, 7289, 7293, 7297, 7301, 7305, 7309, 7313, 7317, 7321, 7325, 7329, 7333,
    7337, 7341, 7345, 7349, 7353, 7357, 7361, 7365, 7369, 7373, 7377, 7381, 7385, 7389, 7393, 7397,
    7401, 7405, 7409, 7413, 7417, 7421, 7425, 7429, 7433, 7437, 7441, 7445, 7449, 7453, 7457, 7461,
    7465, 7469, 7473, 7477, 7481, 7485, 7489, 7493, 7497, 7501, 7505, 7509, 7513, 7517, 7521, 7525,
    7529, 7533, 7537, 7541, 7547, 7553, 7559, 7563, 7567, 7571, 7575, 7579, 7583, 7587, 7591, 7595,
    7599, 7603, 7607, 7611, 7615, 7619, 7623, 7627, 7631, 7635, 7639, 7643, 7647, 7651, 7655, 7659,
    7663, 7667, 7671, 7675, 7679, 7683, 7687, 7691, 7695, 7699, 7703, 7707, 7711, 7715, 7719, 7723,
    7727, 7731, 7735, 7739, 7743, 7747, 7751, 7755, 7759, 7763, 7767, 7771, 7775, 7779, 7783, 7787,
    7791, 7795, 7799, 7803, 7807, 7811, 7815, 7819, 7823, 7827, 7831, 7835, 7839, 7843, 7847, 7851,
    7857, 7863, 7869, 7875, 7881, 7887, 7893, 7899, 7905, 7911, 7917, 7923, 7929, 7935, 7941, 7947,
    7953, 7959, 7965, 7971, 7977, 7983, 7989, 7995, 8001, 8007, 8013, 8019, 8025, 8031, 8037, 8043,
    8049, 8055, 8061, 8067, 8073, 8079, 8085, 8091, 8097, 8103, 8109, 8115, 8121, 8127, 8133, 8139,
    8145, 8151, 8157, 8163, 8169, 8175, 8181, 8187, 8193, 8199, 8205, 8211, 8217, 8223, 8229, 8235,
    8241, 8247, 8253, 8259, 8265, 8271, 8277, 8283, 8289, 8295, 8301, 8307, 8313, 8319, 8325, 8331,
    8337, 8343, 8349, 8355, 8361, 8367, 8373, 8379, 8385, 8391, 8397, 8403, 8409, 8415, 8421, 8427,
    8433, 8439, 8445, 8451, 8457, 8463, 8469, 8475, 8481, 8487, 8493, 8499, 8505, 8511, 8517, 8523,
    8529, 8535, 8541, 8547, 8553, 8559, 8565, 8571, 8579, 8587, 8595, 8603, 8611, 8619, 8627, 8633,
    8641, 8642, 8645, 8648, 8649, 8650, 8651, 8652, 8655, 8658, 8661, 8663, 8666, 8669, 8670, 8671,
    8672, 8673, 8674, 8675, 8678, 8681, 8684, 8687, 8690, 8693, 8696, 8699, 8702, 8705, 8708, 8711,
    8712, 8713, 8714, 8715, 8716, 8717, 8720, 8721, 8722, 8723, 8724, 8725, 8728, 8729, 8730, 8731,
    8732, 8735, 8738, 8739, 8740, 8741, 8742, 8743, 8744, 8745, 8746, 8747, 8748, 8749, 8750, 8754,
    8758, 8762, 8766, 8770, 8774, 8776, 8778, 8780, 8782, 8784, 8786, 8788, 8790, 8792, 8794, 8796,
    8798, 8800, 8802, 8804, 8806, 8808, 8810, 8812, 8814, 8816, 8818, 8820, 8822, 8824, 8826, 8828,
    8830, 8832, 8834, 8836, 8838, 8840, 8842, 8844, 8846, 8848, 8850, 8852, 8854, 8856, 8858, 8860,
    8862, 8864, 8866, 8868, 8870, 8872, 8874, 8876, 8878, 8880, 8882, 8884, 8886, 8888, 8890, 8892,
    8894, 8896, 8898, 8900, 8902, 8904, 8906, 8908, 8910, 8912, 8914, 8916, 8918, 8920, 8922, 8924,
    8926, 8928, 8930, 8932, 8934, 8936, 8938, 8940, 8942, 8944, 8946, 8948, 8950, 8952, 8954, 8956,
    8958, 8960, 8962, 8964, 8966, 8968, 8970, 8972, 8974, 8976, 8978, 8980, 8982, 8984, 8986, 8988,
    8990, 8992, 8994, 8996, 8998, 9000, 9002, 9004, 9006, 9008, 9012, 9016, 9020, 9024, 9028, 9032,
    9036, 9040, 9041, 9042, 9043, 9044, 9045, 9046, 9047, 9048, 9049, 9050, 9051, 9052, 9053, 9054,
    9055, 9056, 9057, 9058, 9059, 9060, 9061, 9062, 9063, 9064, 9065, 9066, 9067, 9068, 9069, 9070,
    9071, 9072, 9073, 9074, 9075, 9076, 9077, 9078, 9079, 9080, 9081, 9082, 9083, 9084, 9085, 9086,
    9087, 9088, 9089, 9090, 9091, 9092, 9093, 9094, 9095, 9096, 9097, 9098, 9099, 9100, 9101, 9102,
    9103, 9104, 9105, 9106, 9107, 9108, 9109, 9110, 9111, 9112, 9113, 9114, 9115, 9116, 9117, 9118,
    9119, 9120, 9121, 9122, 9123, 9124, 9125, 9126, 9127, 9128, 9129, 9130, 9131, 9132, 9133, 9134,
    9137, 9140, 9143, 9146, 9149, 9152, 9155, 9158, 9161, 9164, 9167, 9170, 9173, 9176, 9179, 9182,
    9185, 9188, 9191, 9194, 9197, 9200, 9203, 9206, 9209, 9212, 9215, 9218, 9221, 9224, 9227, 9230,
    9233, 9236, 9239, 9242, 9245, 9248, 9251, 9254, 9257, 9260, 9263, 9266, 9269, 9272, 9275, 9278,
    9281, 9284, 9287, 9290, 9293, 9296, 9299, 9302, 9305, 9308, 9311, 9314, 9317, 9320, 9323, 9326,
    9329, 9332, 9335, 9338, 9341, 9344, 9347, 9350, 9353, 9356, 9359, 9362, 9365, 9368, 9371, 9374,
    9377, 9380, 9383, 9386, 9389, 9392, 9395, 9398, 9401, 9404, 9407, 9410, 9413, 9416, 9419, 9422,
    9425, 9428, 9431, 9434, 9437, 9440, 9443, 9446, 9449, 9452, 9455, 9458, 9461, 9464, 9467, 9470,
    9473, 9476, 9479, 9482, 9485, 9487, 9489, 9491, 9493, 9495, 9498, 9501, 9504, 9507, 9510, 9513,
    9516, 9519, 9521, 9523, 9525, 9527, 9529, 9531, 9534, 9536, 9538, 9540, 9542, 9545, 9547, 9549,
    9551, 9553, 9555, 9557, 9559, 9561, 9563, 9565, 9567, 9569, 9571, 9573, 9577, 9580, 9582, 9586,
    9588, 9592, 9594, 9596, 9598, 9599, 9601, 9605, 9607, 9609, 9611, 9613, 9615, 9618, 9620, 9622,
    9625, 9627, 9629, 9631, 9633, 9635, 9637, 9639, 9643, 9647, 9655, 9663, 9675, 9687, 9699, 9711,
    9723, 9731, 9739, 9751, 9763, 9775, 9787, 9788, 9789, 9790, 9791, 9792, 9793, 9794, 9795, 9796,
    9797, 9798, 9799, 9800, 9801, 9802, 9803, 9804, 9805, 9806, 9807, 9808, 9809, 9810, 9811, 9812,
    9813, 9814, 9815, 9816, 9817, 9818, 9819, 9820, 9821, 9822, 9823, 9824, 9825, 9826, 9827, 9828,
    9829, 9830, 9831, 9832, 9833, 9834, 9835, 9836, 9837, 9838, 9839, 9840, 9841, 9842, 9843, 9844,
    9845, 9846, 9847, 9848, 9849, 9850, 9851, 9852, 9853, 9854, 9855, 9856, 9857, 9858, 9859, 9860,
    9861, 9862, 9863, 9864, 9865, 9866, 9867, 9868, 9869, 9870, 9871, 9872, 9873, 9874, 9875, 9876,
    9877, 9878, 9879, 9880, 9881, 9882, 9883, 9884, 9885, 9886, 9887, 9888, 9889, 9890, 9891, 9892,
    9893, 9894, 9895, 9896, 9897, 9898, 9899, 9900, 9901, 9902, 9903, 9904, 9905, 9906, 9907, 9908,
    9909, 9910, 9911, 9912, 9913, 9914, 9915, 9916, 9917, 9918, 9919, 9920, 9921, 9922, 9923, 9924,
    9925, 9926, 9927, 9928, 9929, 9930, 9931, 9932, 9933, 9934, 9935, 9936, 9937, 9938, 9939, 9940,
    9941, 9942, 9943, 9944, 9945, 9946, 9947, 9948, 9949, 9950, 9951, 9952, 9953, 9954, 9955, 9956,
    9957, 9958, 9959, 9960, 9961, 9962, 9963, 9964, 9965, 9966, 9967, 9968, 9969, 9970, 9971, 9972,
    9973, 9974, 9975, 9976, 9977, 9978, 9979, 9980, 9981, 9982, 9983, 9984, 9985, 9986, 9987, 9988,
    9989, 9990, 9991, 9992, 9993, 9994, 9995, 9996, 9997, 9998, 9999, 10000, 10001, 10002, 10003,
    10004, 10005, 10006, 10007, 10008, 10009, 10010, 10011, 10012, 10013, 10014, 10015, 10016,
    10017, 10018, 10019, 10020, 10021, 10022, 10023, 10024, 10025, 10026, 10027, 10028, 10029,
    10030, 10031, 10032, 10033, 10034, 10035, 10036, 10037, 10038, 10039, 10040, 10041, 10042,
    10043, 10044, 10045, 10046, 10047, 10048, 10049, 10050, 10051, 10052, 10053, 10054, 10055,
    10056, 10057, 10058, 10059, 10060, 10061, 10062, 10063, 10064, 10065, 10066, 10067, 10068,
    10069, 10070, 10071, 10072, 10073, 10074, 10075, 10076, 10077, 10078, 10079, 10080, 10081,
    10082, 10083, 10084, 10085, 10086, 10087, 10088, 10089, 10090, 10091, 10092, 10093, 10094,
    10095, 10096, 10097, 10098, 10099, 10100, 10101, 10102, 10103, 10104, 10105, 10106, 10107,
    10108, 10109, 10110, 10111, 10112, 10113, 10114, 10115, 10116, 10117, 10118, 10119, 10120,
    10121, 10122, 10123, 10124, 10125, 10126, 10127, 10128, 10129, 10130, 10131, 10132, 10133,
    10134, 10135, 10136, 10137, 10138, 10139, 10140, 10141, 10142, 10143, 10144, 10145, 10146,
    10147, 10148, 10149, 10150, 10151, 10152, 10153, 10154, 10155, 10156, 10157, 10158, 10159,
    10160, 10161, 10162, 10163, 10164, 10165, 10166, 10167, 10168, 10169, 10170, 10171, 10172,
    10173, 10174, 10175, 10176, 10177, 10178, 10179, 10180, 10181, 10182, 10183, 10184, 10185,
    10186, 10187, 10188, 10189, 10190, 10191, 10192, 10193, 10194, 10195, 10196, 10197, 10198,
    10199, 10200, 10201, 10202, 10203, 10204, 10205, 10206, 10207, 10208, 10209, 10210, 10211,
    10212, 10213, 10214, 10215, 10216, 10217, 10218, 10219, 10220, 10221, 10222, 10223, 10224,
    10225, 10226, 10227, 10228, 10229, 10230, 10231, 10232, 10233, 10234, 10235, 10236, 10237,
    10238, 10239, 10240, 10241, 10242, 10243, 10244, 10245, 10246, 10247, 10248, 10249, 10250,
    10251, 10252, 10253, 10254, 10255, 10256, 10257, 10258, 10259, 10260, 10261, 10262, 10263,
    10264, 10265, 10266, 10267, 10268, 10269, 10270, 10271, 10272, 10273, 10274, 10275, 10276,
    10277, 10278, 10279, 10280, 10281, 10282, 10283, 10284, 10285, 10286, 10287, 10288, 10289,
    10290, 10291, 10292, 10293, 10294, 10295, 10296, 10297, 10298, 10299, 10300, 10301, 10302,
    10303, 10304, 10305, 10306, 10307, 10308, 10309, 10310, 10311, 10312, 10313, 10314, 10315,
    10316, 10317, 10318, 10319, 10320, 10321, 10322, 10323, 10324, 10325, 10326, 10327, 10328,
    10329, 10330, 10331, 10332, 10333, 10334, 10335, 10336, 10337, 10338, 10339, 10340, 10341,
    10342, 10343, 10344, 10345, 10346, 10347, 10348, 10349, 10350, 10351, 10352, 10353, 10354,
    10355, 10356, 10357, 10358, 10359, 10360, 10361, 10362, 10363, 10364, 10365, 10366, 10367,
    10368, 10369, 10370, 10371, 10372, 10373, 10374, 10375, 10376, 10377, 10378, 10379, 10380,
    10381, 10382, 10383, 10384, 10385, 10386, 10387, 10388, 10389, 10390, 10391, 10392, 10393,
    10394, 10395, 10396, 10397, 10398, 10399, 10400, 10401, 10402, 10403, 10404, 10405, 10406,
    10407, 10408, 10409, 10410, 10411, 10412, 10413, 10414, 10415, 10416, 10417, 10418, 10419,
    10420, 10421, 10422, 10423, 10424, 10425, 10426, 10427, 10428, 10429, 10430, 10431, 10432,
    10433, 10434, 10435, 10436, 10437, 10438, 10439, 10441, 10443, 10445, 10447, 10449, 10451,
    10453, 10455, 10457, 10459, 10461, 10463, 10465, 10467, 10469, 10471, 10473, 10475, 10477,
    10479, 10481, 10483, 10485, 10487, 10489, 10491, 10493, 10496, 10498, 10500, 10502, 10504,
    10506, 10508, 10510, 10512, 10514, 10516, 10518, 10520, 10522, 10524, 10526, 10528, 10530,
    10532, 10534, 10536, 10538, 10540, 10542, 10544, 10546, 10549, 10551, 10553, 10555, 10557,
    10559, 10561, 10563, 10565, 10567, 10569, 10571, 10573, 10575, 10577, 10579, 10581, 10583,
    10585, 10587, 10589, 10591, 10593, 10595, 10597, 10599, 10601, 10603, 10605, 10607, 10609,
    10611, 10614, 10616, 10618, 10620, 10622, 10624, 10626, 10628, 10630, 10632, 10634, 10636,
    10638, 10640, 10642, 10644, 10646, 10648, 10650, 10652, 10654, 10656, 10658, 10660, 10662,
    10664, 10667, 10669, 10671, 10673, 10675, 10677, 10679, 10681, 10683, 10685, 10687, 10689,
    10691, 10693, 10695, 10697, 10699, 10701, 10703, 10705, 10707, 10709, 10711, 10713, 10715,
    10717, 10719, 10721, 10723, 10725, 10727, 10729, 10732, 10734, 10736, 10738, 10740, 10742,
    10744, 10746, 10748, 10750, 10752, 10754, 10756, 10758, 10760, 10762, 10764, 10766, 10768,
    10770, 10772, 10774, 10776, 10778, 10780, 10782, 10785, 10787, 10789, 10791, 10793, 10795,
    10797, 10799, 10801, 10803, 10805, 10807, 10809, 10811, 10813, 10815, 10817, 10819, 10821,
    10823, 10825, 10827, 10829, 10831, 10833, 10835, 10837, 10839, 10841, 10843, 10845, 10847,
    10850, 10852, 10854, 10856, 10858, 10860, 10862, 10864, 10866, 10868, 10870, 10872, 10874,
    10876, 10878, 10880, 10882, 10884, 10886, 10888, 10890, 10892, 10894, 10896, 10898, 10900,
    10903, 10905, 10907, 10909, 10911, 10913, 10915, 10917, 10919, 10921, 10923, 10925, 10927,
    10929, 10931, 10933, 10935, 10937, 10939, 10941, 10943, 10945, 10947, 10949, 10951, 10953,
    10955, 10957, 10959, 10961, 10963, 10965, 10968, 10970, 10972, 10974, 10976, 10978, 10980,
    10982, 10984, 10986, 10988, 10990, 10992, 10994, 10996, 10998, 11000, 11002, 11004, 11006,
    11008, 11010, 11012, 11014, 11016, 11018, 11021, 11023, 11025, 11027, 11029, 11031, 11033,
    11035, 11037, 11038, 11039, 11040, 11041, 11042, 11043, 11044, 11045, 11046, 11047, 11048,
    11049, 11050, 11051, 11052, 11053, 11054, 11055, 11056, 11057, 11058, 11059, 11060, 11061,
    11062, 11063, 11064, 11065, 11066, 11067, 11068, 11069, 11070, 11071, 11072, 11073, 11074,
    11075, 11076, 11077, 11078, 11079, 11080, 11081, 11082, 11083, 11084, 11085, 11086, 11087,
    11089, 11091, 11093, 11095, 11097, 11099, 11101, 11103, 11105, 11107, 11109, 11111, 11113,
    11115, 11117, 11119, 11121, 11123, 11125, 11127, 11129, 11131, 11133, 11135, 11137, 11139,
    11142, 11144, 11146, 11148, 11150, 11152, 11154, 11156, 11158, 11160, 11162, 11164, 11166,
    11168, 11170, 11172, 11174, 11176, 11178, 11180, 11182, 11184, 11186, 11188, 11190, 11192,
    11194, 11196, 11198, 11200, 11202, 11204, 11206, 11208, 11211, 11213, 11215, 11217, 11219,
    11221, 11223, 11225, 11227, 11229, 11231, 11233, 11235, 11237, 11239, 11241, 11243, 11245,
    11247, 11249, 11251, 11253, 11255, 11257, 11259, 11261, 11263, 11265, 11267, 11269, 11271,
    11273, 11275, 11277, 11279, 11281, 11283, 11285, 11287, 11289, 11291, 11293, 11295, 11297,
    11299, 11301, 11303, 11305, 11307, 11309, 11311, 11313, 11315, 11317, 11319, 11321, 11323,
    11325, 11327, 11329, 11331, 11333, 11335, 11337, 11339, 11341, 11343, 11345, 11347, 11349,
    11351, 11353, 11355, 11357, 11359, 11361, 11363, 11365, 11367, 11369, 11371, 11373, 11375,
    11377, 11379, 11381, 11383, 11385, 11387, 11389, 11391, 11393, 11395, 11397, 11399, 11401,
    11403, 11405, 11407, 11409, 11411, 11413, 11415, 11417, 11419, 11421, 11423, 11425, 11427,
    11429, 11431, 11433, 11435, 11437, 11439, 11441, 11443, 11445, 11447, 11449, 11451, 11453,
    11455, 11457, 11459, 11461, 11463, 11465, 11467, 11469, 11471, 11473, 11475, 11477, 11479,
    11481, 11483, 11485, 11487, 11489, 11491, 11493, 11495, 11497, 11499, 11501, 11503, 11505,
    11507, 11509, 11511, 11513, 11515, 11517, 11520, 11523, 11526, 11529, 11532, 11535, 11538,
    11541, 11544, 11547, 11550, 11553, 11556, 11559, 11562, 11565, 11568, 11571, 11574, 11577,
    11580, 11583, 11586, 11589, 11592, 11595, 11602, 11603, 11604, 11606, 11608, 11609, 11610,
    11611, 11612, 11613, 11614, 11615, 11616, 11617, 11618, 11619, 11620, 11621, 11622, 11623,
    11624, 11625, 11626, 11627, 11628, 11629, 11630, 11631, 11632, 11633, 11634, 11636, 11638,
    11640, 11642, 11645, 11647, 11649, 11651, 11653, 11655, 11661, 11667, 11670, 11673, 11676,
    11679, 11682, 11685, 11688, 11691, 11694, 11697, 11700, 11703, 11706, 11709, 11712, 11715,
    11718, 11721, 11724, 11727, 11730, 11733, 11736, 11739, 11742, 11745, 11748, 11751, 11754,
    11757, 11760, 11763, 11766, 11769, 11772, 11775, 11778, 11781, 11784, 11787, 11790, 11793,
    11796, 11799, 11802, 11811, 11820, 11829, 11838, 11847, 11856, 11865, 11874, 11883, 11886,
    11889, 11890, 11891, 11892, 11893, 11894, 11895, 11896, 11897, 11898, 11899, 11902, 11905,
    11908, 11912, 11915, 11918, 11921, 11924, 11927, 11930, 11933, 11936, 11939, 11943, 11946,
    11949, 11952, 11955, 11959, 11962, 11965, 11968, 11972, 11975, 11978, 11981, 11984, 11987,
    11991, 11994, 11997, 12000, 12003, 12006, 12009, 12012, 12015, 12018, 12021, 12024, 12027,
    12030, 12033, 12036, 12039, 12042, 12045, 12048, 12051, 12054, 12057, 12060, 12064, 12067,
    12070, 12073, 12077, 12080, 12083, 12086, 12089, 12092, 12095, 12098, 12101, 12104, 12107,
    12110, 12113, 12116, 12119, 12122, 12125, 12128, 12131, 12134, 12137, 12140, 12143, 12146,
    12149, 12152, 12155, 12158, 12161, 12164, 12167, 12170, 12173, 12177, 12180, 12183, 12186,
    12189, 12192, 12195, 12199, 12203, 12206, 12209, 12212, 12215, 12218, 12221, 12224, 12227,
    12230, 12233, 12237, 12240, 12243, 12246, 12249, 12253, 12256, 12259, 12262, 12265, 12268,
    12271, 12274, 12277, 12280, 12284, 12287, 12291, 12294, 12297, 12300, 12303, 12306, 12309,
    12312, 12315, 12318, 12321, 12324, 12328, 12331, 12334, 12337, 12340, 12343, 12347, 12350,
    12354, 12358, 12361, 12364, 12367, 12370, 12374, 12378, 12381, 12384, 12387, 12390, 12393,
    12396, 12399, 12402, 12405, 12408, 12411, 12415, 12418, 12421, 12424, 12427, 12430, 12433,
    12436, 12439, 12442, 12445, 12448, 12451, 12454, 12457, 12460, 12463, 12466, 12469, 12472,
    12476, 12479, 12482, 12485, 12488, 12491, 12495, 12498, 12501, 12504, 12507, 12510, 12513,
    12516, 12519, 12522, 12525, 12528, 12532, 12535, 12538, 12541, 12544, 12547, 12550, 12553,
    12556, 12559, 12562, 12565, 12568, 12571, 12574, 12577, 12580, 12583, 12586, 12590, 12593,
    12596, 12599, 12602, 12605, 12609, 12612, 12615, 12618, 12621, 12624, 12627, 12630, 12633,
    12637, 12640, 12643, 12646, 12650, 12653, 12656, 12659, 12662, 12665, 12668, 12672, 12676,
    12680, 12683, 12687, 12690, 12693, 12696, 12699, 12702, 12705, 12708, 12711, 12714, 12717,
    12721, 12724, 12727, 12730, 12733, 12736, 12739, 12743, 12746, 12749, 12753, 12757, 12760,
    12763, 12766, 12769, 12772, 12775, 12778, 12781, 12784, 12788, 12791, 12795, 12798, 12802,
    12805, 12808, 12811, 12815, 12818, 12821, 12825, 12829, 12832, 12835, 12838, 12841, 12844,
    12847, 12850, 12853, 12856, 12859, 12862, 12865, 12868, 12872, 12875, 12879, 12882, 12886,
    12889, 12893, 12897, 12901, 12904, 12907, 12910, 12914, 12918, 12922, 12926, 12929, 12932,
    12935, 12938, 12941, 12944, 12947, 12950, 12954, 12957, 12960, 12963, 12966, 12970, 12973,
    12977, 12981, 12984, 12987, 12990, 12993, 12996, 12999, 13003, 13007, 13011, 13014, 13017,
    13021, 13024, 13027, 13030, 13034, 13037, 13040, 13043, 13046, 13049, 13053, 13056, 13059,
    13062, 13065, 13068, 13071, 13075, 13079, 13082, 13086, 13089, 13093, 13096, 13099, 13102,
    13106, 13110, 13113, 13117, 13120, 13124, 13127, 13130, 13133, 13136, 13139, 13142, 13146,
    13150, 13154, 13158, 13161, 13164, 13167, 13170, 13173, 13176, 13179, 13182, 13185, 13188,
    13191, 13194, 13198, 13201, 13204, 13207, 13210, 13213, 13216, 13219, 13222, 13225, 13228,
    13231, 13234, 13238, 13242, 13246, 13249, 13252, 13255, 13258, 13262, 13265, 13269, 13272,
    13275, 13279, 13283, 13286, 13289, 13292, 13295, 13298, 13301, 13304, 13307, 13310, 13313,
    13316, 13319, 13322, 13325, 13328, 13331, 13334, 13337, 13340, 13344, 13347, 13350, 13353,
    13356, 13359, 13363, 13367, 13370, 13373, 13376, 13379, 13382, 13385, 13389, 13392, 13395,
    13398, 13401, 13405, 13409, 13412, 13415, 13418, 13422, 13425, 13428, 13432, 13436, 13439,
    13442, 13445, 13449, 13452, 13455, 13458, 13461, 13464, 13467, 13470, 13474, 13477, 13480,
    13483, 13487, 13490, 13493, 13496, 13499, 13503, 13507, 13510, 13513, 13516, 13520, 13523,
    13527, 13530, 13533, 13536, 13540, 13543, 13546, 13549, 13552, 13555, 13558, 13561, 13565,
    13568, 13571, 13574, 13577, 13580, 13583, 13587, 13590, 13594, 13598, 13602, 13605, 13608,
    13611, 13614, 13617, 13620, 13623, 13626, 13630,
];

const NFKC_STRS: &str = "a23μ1o1⁄41⁄23⁄4IJijL·l·ʼnsDŽDždžLJLjljNJNjnjDZDzdzhɦjrɹɻʁwyɣlsxʕ\u{0300}\u{0301}\u{0313}\u{0308}\u{0301}ʹ;·βθΥΎΫφπκρςΘεΣեւاٴوٴۇٴيٴक\u{093C}ख\u{093C}ग\u{093C}ज\u{093C}ड\u{093C}ढ\u{093C}फ\u{093C}य\u{093C}ড\u{09BC}ঢ\u{09BC}য\u{09BC}ਲ\u{0A3C}ਸ\u{0A3C}ਖ\u{0A3C}ਗ\u{0A3C}ਜ\u{0A3C}ਫ\u{0A3C}ଡ\u{0B3C}ଢ\u{0B3C}\u{0E4D}า\u{0ECD}າຫນຫມ་ག\u{0FB7}ཌ\u{0FB7}ད\u{0FB7}བ\u{0FB7}ཛ\u{0FB7}ཀ\u{0FB5}\u{0F71}\u{0F72}\u{0F71}\u{0F74}\u{0FB2}\u{0F80}\u{0FB2}\u{0F71}\u{0F80}\u{0FB3}\u{0F80}\u{0FB3}\u{0F71}\u{0F80}\u{0F71}\u{0F80}\u{0F92}\u{0FB7}\u{0F9C}\u{0FB7}\u{0FA1}\u{0FB7}\u{0FA6}\u{0FB7}\u{0FAB}\u{0FB7}\u{0F90}\u{0FB5}ნAÆBDEƎGHIJKLMNOȢPRTUWaɐɑᴂbdeəɛɜgkmŋoɔᴖᴗptuᴝɯvᴥβγδφχiruvβγρφχнɒcɕðɜfɟɡɥɨɩɪᵻʝɭᶅʟɱɰɲɳɴɵɸʂʃƫʉʊᴜʋʌzʐʑʒθaʾṡάέήίόύώΆιΈΉΐΊΰΎ`ΌΏ‐......′′′′′‵‵‵‵‵!!???!!?′′′′0i456789+−=()n0123456789+−=()aeoxəhklmnpstRsa/ca/sC°Cc/oc/uƐ°FgHHHhħIILlNNoPQRRRSMTELTMZΩZKÅBCeEFMoאבגדiFAXπγΓΠ∑Ddeij1⁄71⁄91⁄101⁄32⁄31⁄52⁄53⁄54⁄51⁄65⁄61⁄83⁄85⁄87⁄81⁄IIIIIIIVVVIVIIVIIIIXXXIXIILCDMiiiiiiivvviviiviiiixxxixiilcdm0⁄3∫∫∫∫∫∮∮∮∮∮〈〉1234567891011121314151617181920(1)(2)(3)(4)(5)(6)(7)(8)(9)(10)(11)(12)(13)(14)(15)(16)(17)(18)(19)(20)1.2.3.4.5.6.7.8.9.10.11.12.13.14.15.16.17.18.19.20.(a)(b)(c)(d)(e)(f)(g)(h)(i)(j)(k)(l)(m)(n)(o)(p)(q)(r)(s)(t)(u)(v)(w)(x)(y)(z)ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0∫∫∫∫::======⫝\u{0338}jVⵡ母龟一丨丶丿乙亅二亠人儿入八冂冖冫几凵刀力勹匕匚匸十卜卩厂厶又口囗土士夂夊夕大女子宀寸小尢尸屮山巛工己巾干幺广廴廾弋弓彐彡彳心戈戶手支攴文斗斤方无日曰月木欠止歹殳毋比毛氏气水火爪父爻爿片牙牛犬玄玉瓜瓦甘生用田疋疒癶白皮皿目矛矢石示禸禾穴立竹米糸缶网羊羽老而耒耳聿肉臣自至臼舌舛舟艮色艸虍虫血行衣襾見角言谷豆豕豸貝赤走足身車辛辰辵邑酉釆里金長門阜隶隹雨靑非面革韋韭音頁風飛食首香馬骨高髟鬥鬯鬲鬼魚鳥鹵鹿麥麻黃黍黑黹黽鼎鼓鼠鼻齊齒龍龜龠〒十卄卅よりコトᄀᄁᆪᄂᆬᆭᄃᄄᄅᆰᆱᆲᆳᆴᆵᄚᄆᄇᄈᄡᄉᄊᄋᄌᄍᄎᄏᄐᄑ하ᅢᅣᅤᅥᅦᅧᅨᅩᅪᅫᅬᅭᅮᅯᅰᅱᅲᅳᅴᅵᅠᄔᄕᇇᇈᇌᇎᇓᇗᇙᄜᇝᇟᄝᄞᄠᄢᄣᄧᄩᄫᄬᄭᄮᄯᄲᄶᅀᅇᅌᇱᇲᅗᅘᅙᆄᆅᆈᆑᆒᆔᆞᆡ一二三四上中下甲乙丙丁天地人(ᄀ)(ᄂ)(ᄃ)(ᄅ)(ᄆ)(ᄇ)(ᄉ)(ᄋ)(ᄌ)(ᄎ)(ᄏ)(ᄐ)(ᄑ)(ᄒ)(가)(나)(다)(라)(마)(바)(사)(아)(자)(차)(카)(타)(파)(하)(주)(오전)(오후)(一)(二)(三)(四)(五)(六)(七)(八)(九)(十)(月)(火)(水)(木)(金)(土)(日)(株)(有)(社)(名)(特)(財)(祝)(労)(代)(呼)(学)(監)(企)(資)(協)(祭)(休)(自)(至)問幼文箏PTE212223242526272829303132333435ᄀᄂᄃᄅᄆᄇᄉᄋᄌᄎᄏᄐᄑᄒ가나다라마바사아자차카타파하참고주의우一二三四五六七八九十月火水木金土日株有社名特財祝労秘男女適優印注項休写正上中下左右医宗学監企資協夜3637383940414243444546474849501月2月3月4月5月6月7月8月9月10月11月12月HgergeVLTDアイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヰヱヲ令和アパートアルファアンペアアールイニングインチウォンエスクードエーカーオンスオームカイリカラットカロリーガロンガンマギガギニーキュリーギルダーキロキログラムキロメートルキロワットグラムグラムトンクルゼイロクローネケースコルナコーポサイクルサンチームシリングセンチセントダースデシドルトンナノノットハイツパーセントパーツバーレルピアストルピクルピコビルファラッドフィートブッシェルフランヘクタールペソペニヒヘルツペンスページベータポイントボルトホンポンドホールホーンマイクロマイルマッハマルクマンションミクロンミリミリバールメガメガトンメートルヤードヤールユアンリットルリラルピールーブルレムレントゲンワット0点1点2点3点4点5点6点7点8点9点10点11点12点13点14点15点16点17点18点19点20点21点22点23点24点hPadaAUbaroVpcdmdm2dm3IU平成昭和大正明治株式会社pAnAμAmAkAKBMBGBcalkcalpFnFμFμgmgkgHzkHzMHzGHzTHzμlmldlklfmnmμmmmcmkmmm2cm2m2km2mm3cm3m3km3m∕sm∕s2PakPaMPaGParadrad∕srad∕s2psnsμsmspVnVμVmVkVMVpWnWμWmWkWMWkΩMΩa.m.BqcccdC∕kgCo.dBGyhaHPinKKKMktlmlnloglxmbmilmolPHp.m.PPMPRsrSvWbV∕mA∕m1日2日3日4日5日6日7日8日9日10日11日12日13日14日15日16日17日18日19日20日21日22日23日24日25日26日27日28日29日30日31日galъьꝯCFQĦœꜧꬷɫꭒʍ豈更車賈滑串句龜龜契金喇奈懶癩羅蘿螺裸邏樂洛烙珞落酪駱亂卵欄爛蘭鸞嵐濫藍襤拉臘蠟廊朗浪狼郎來冷勞擄櫓爐盧老蘆虜路露魯鷺碌祿綠菉錄鹿論壟弄籠聾牢磊賂雷壘屢樓淚漏累縷陋勒肋凜凌稜綾菱陵讀拏樂諾丹寧怒率異北磻便復不泌數索參塞省葉說殺辰沈拾若掠略亮兩凉梁糧良諒量勵呂女廬旅濾礪閭驪麗黎力曆歷轢年憐戀撚漣煉璉秊練聯輦蓮連鍊列劣咽烈裂說廉念捻殮簾獵令囹寧嶺怜玲瑩羚聆鈴零靈領例禮醴隸惡了僚寮尿料樂燎療蓼遼龍暈阮劉杻柳流溜琉留硫紐類六戮陸倫崙淪輪律慄栗率隆利吏履易李梨泥理痢罹裏裡里離匿溺吝燐璘藺隣鱗麟林淋臨立笠粒狀炙識什茶刺切度拓糖宅洞暴輻行降見廓兀嗀塚晴凞猪益礼神祥福靖精羽蘒諸逸都飯飼館鶴郞隷侮僧免勉勤卑喝嘆器塀墨層屮悔慨憎懲敏既暑梅海渚漢煮爫琢碑社祉祈祐祖祝禍禎穀突節練縉繁署者臭艹艹著褐視謁謹賓贈辶逸難響頻恵𤋮舘並况全侀充冀勇勺喝啕喙嗢塚墳奄奔婢嬨廒廙彩徭惘慎愈憎慠懲戴揄搜摒敖晴朗望杖歹殺流滛滋漢瀞煮瞧爵犯猪瑱甆画瘝瘟益盛直睊着磌窱節类絛練缾者荒華蝹襁覆視調諸請謁諾諭謹變贈輸遲醙鉶陼難靖韛響頋頻鬒龜𢡊𢡄𣏕㮝䀘䀹𥉉𥳐𧻓齃龎fffiflffifflststմնմեմիվնմխי\u{05B4}ײ\u{05B7}עאדהכלםרת+ש\u{05C1}ש\u{05C2}ש\u{05BC}\u{05C1}ש\u{05BC}\u{05C2}א\u{05B7}א\u{05B8}א\u{05BC}ב\u{05BC}ג\u{05BC}ד\u{05BC}ה\u{05BC}ו\u{05BC}ז\u{05BC}ט\u{05BC}י\u{05BC}ך\u{05BC}כ\u{05BC}ל\u{05BC}מ\u{05BC}נ\u{05BC}ס\u{05BC}ף\u{05BC}פ\u{05BC}צ\u{05BC}ק\u{05BC}ר\u{05BC}ש\u{05BC}ת\u{05BC}ו\u{05B9}ב\u{05BF}כ\u{05BF}פ\u{05BF}אלٱٱٻٻٻٻپپپپڀڀڀڀٺٺٺٺٿٿٿٿٹٹٹٹڤڤڤڤڦڦڦڦڄڄڄڄڃڃڃڃچچچچڇڇڇڇڍڍڌڌڎڎڈڈژژڑڑککککگگگگڳڳڳڳڱڱڱڱںںڻڻڻڻۀۀہہہہھھھھےےۓۓڭڭڭڭۇۇۆۆۈۈۇٴۋۋۅۅۉۉېېېېىىئائائەئەئوئوئۇئۇئۆئۆئۈئۈئېئېئېئىئىئىییییئجئحئمئىئيبجبحبخبمبىبيتجتحتختمتىتيثجثمثىثيجحجمحجحمخجخحخمسجسحسخسمصحصمضجضحضخضمطحطمظمعجعمغجغمفجفحفخفمفىفيقحقمقىقيكاكجكحكخكلكمكىكيلجلحلخلملىليمجمحمخمممىمينجنحنخنمنىنيهجهمهىهييجيحيخيميىييذ\u{0670}ر\u{0670}ى\u{0670}ئرئزئمئنئىئيبربزبمبنبىبيترتزتمتنتىتيثرثزثمثنثىثيفىفيقىقيكاكلكمكىكيلملىليماممنرنزنمنننىنيى\u{0670}يريزيمينيىييئجئحئخئمئهبجبحبخبمبهتجتحتختمتهثمجحجمحجحمخجخمسجسحسخسمصحصخصمضجضحضخضمطحظمعجعمغجغمفجفحفخفمقحقمكجكحكخكلكملجلحلخلملهمجمحمخممنجنحنخنمنههجهمه\u{0670}يجيحيخيميهئمئهبمبهتمتهثمثهسمسهشمشهكلكملمنمنهيميهـ\u{064E}\u{0651}ـ\u{064F}\u{0651}ـ\u{0650}\u{0651}طىطيعىعيغىغيسىسيشىشيحىحيجىجيخىخيصىصيضىضيشجشحشخشمشرسرصرضرطىطيعىعيغىغيسىسيشىشيحىحيجىجيخىخيصىصيضىضيشجشحشخشمشرسرصرضرشجشحشخشمسهشهطمسجسحسخشجشحشخطمظما\u{064B}ا\u{064B}تجمتحجتحجتحمتخمتمجتمحتمخجمحجمححميحمىسحجسجحسجىسمحسمحسمجسممسممصححصححصممشحمشحمشجيشمخشمخشممشممضحىضخمضخمطمحطمحطممطميعجمعممعممعمىغممغميغمىفخمفخمقمحقمملحملحيلحىلججلججلخملخملمحلمحمحجمحممحيمجحمجممخجمخممجخهمجهممنحمنحىنجمنجمنجىنمينمىيمميممبخيتجيتجىتخيتخىتميتمىجميجحىجمىسخىصحيشحيضحيلجيلمييحييجييميمميقمينحيقمحلحمعميكمينجحمخيلجمكمملجمنجحجحيحجيمجيفميبحيكممعجمصممسخينجيصلےقلےاللهاكبرمحمدصلعمرسولعليهوسلمصلىریال,、。:;!?〖〗.....—–__(){}〔〕【】《》〈〉「」『』[]___,、.;:?!—(){}〔〕#&*+-<>=\\$%@ـ\u{064B}ـ\u{064E}ـ\u{064F}ـ\u{0650}ـ\u{0651}ـ\u{0652}ءآآأأؤؤإإئئئئااببببةةتتتتثثثثججججححححخخخخددذذررززسسسسششششصصصصضضضضططططظظظظععععغغغغففففققققككككللللممممننننههههووىىييييلآلآلألألإلإلالا!\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~⦅⦆。「」、・ヲァィゥェォャュョッーアイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワン\u{3099}\u{309A}ᅠᄀᄁᆪᄂᆬᆭᄃᄄᄅᆰᆱᆲᆳᆴᆵᄚᄆᄇᄈᄡᄉᄊᄋᄌᄍᄎᄏᄐᄑ하ᅢᅣᅤᅥᅦᅧᅨᅩᅪᅫᅬᅭᅮᅯᅰᅱᅲᅳᅴᅵ¢£¬¦¥₩│←↑→↓■○ːˑæʙɓʣꭦʥʤɖɗᶑɘɞʩɤɢɠʛħʜɧʄʪʫɬ𝼄ꞎɮ𝼅ʎ𝼆øɶɷqɺ𝼈ɽɾʀʨʦꭧʧʈⱱʏʡʢʘǀǁǂ𝼊𝼞𝅗\u{1D165}𝅘\u{1D165}𝅘\u{1D165}\u{1D16E}𝅘\u{1D165}\u{1D16F}𝅘\u{1D165}\u{1D170}𝅘\u{1D165}\u{1D171}𝅘\u{1D165}\u{1D172}𝆹\u{1D165}𝆺\u{1D165}𝆹\u{1D165}\u{1D16E}𝆺\u{1D165}\u{1D16E}𝆹\u{1D165}\u{1D16F}𝆺\u{1D165}\u{1D16F}ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZabcdefgijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzACDGJKNOPQSTUVWXYZabcdfhijklmnpqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzABDEFGJKLMNOPQSTUVWXYabcdefghijklmnopqrstuvwxyzABDEFGIJKLMOSTUVWXYabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzıȷΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΘΣΤΥΦΧΨΩ∇αβγδεζηθικλμνξοπρςστυφχψω∂εθκφρπΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΘΣΤΥΦΧΨΩ∇αβγδεζηθικλμνξοπρςστυφχψω∂εθκφρπΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΘΣΤΥΦΧΨΩ∇αβγδεζηθικλμνξοπρςστυφχψω∂εθκφρπΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΘΣΤΥΦΧΨΩ∇αβγδεζηθικλμνξοπρςστυφχψω∂εθκφρπΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΘΣΤΥΦΧΨΩ∇αβγδεζηθικλμνξοπρςστυφχψω∂εθκφρπϜϝ01234567890123456789012345678901234567890123456789абвгдежзиклмопрстуфхцчшыэюꚉәіјөүӏабвгдежзиклопсуфхцчшъыґіѕџҫꙑұابجدوزحطيكلمنسعفصقرشتثخذضظغٮںڡٯبجهحيكلمنسعفصقشتثخضغجحيلنسعصقشخضغںٯبجهحطيكمنسعفصقشتثخضظغٮڡابجدهوزحطيلمنسعفصقرشتثخذضظغبجدوزحطيلمنسعفصقرشتثخذضظغ0.0,1,2,3,4,5,6,7,8,9,(A)(B)(C)(D)(E)(F)(G)(H)(I)(J)(K)(L)(M)(N)(O)(P)(Q)(R)(S)(T)(U)(V)(W)(X)(Y)(Z)〔S〕CRCDWZABCDEFGHIJKLMNOPQRSTUVWXYZHVMVSDSSPPVWCMCMDMRDJほかココサ手字双デ二多解天交映無料前後再新初終生販声吹演投捕一三遊左中右指走打禁空合満有月申割営配〔本〕〔三〕〔二〕〔安〕〔点〕〔打〕〔盗〕〔勝〕〔敗〕得可0123456789丽丸乁𠄢你侮侻倂偺備僧像㒞𠘺免兔兤具𠔜㒹內再𠕋冗冤仌冬况𩇟凵刃㓟刻剆割剷㔕勇勉勤勺包匆北卉卑博即卽卿卿卿𠨬灰及叟𠭣叫叱吆咞吸呈周咢哶唐啓啣善善喙喫喳嗂圖嘆圗噑噴切壮城埴堍型堲報墬𡓤売壷夆多夢奢𡚨𡛪姬娛娧姘婦㛮㛼嬈嬾嬾𡧈寃寘寧寳𡬘寿将当尢㞁屠屮峀岍𡷤嵃𡷦嵮嵫嵼巡巢㠯巽帨帽幩㡢𢆃㡼庰庳庶廊𪎒廾𢌱𢌱舁弢弢㣇𣊸𦇚形彫㣣徚忍志忹悁㤺㤜悔𢛔惇慈慌慎慌慺憎憲憤憯懞懲懶成戛扝抱拔捐𢬌挽拼捨掃揤𢯱搢揅掩㨮摩摾撝摷㩬敏敬𣀊旣書晉㬙暑㬈㫤冒冕最暜肭䏙朗望朡杞杓𣏃㭉柺枅桒梅𣑭梎栟椔㮝楂榣槪檨𣚣櫛㰘次𣢧歔㱎歲殟殺殻𣪍𡴋𣫺汎𣲼沿泍汧洖派海流浩浸涅𣴞洴港湮㴳滋滇𣻑淹潮𣽞𣾎濆瀹瀞瀛㶖灊災灷炭𠔥煅𤉣熜𤎫爨爵牐𤘈犀犕𤜵𤠔獺王㺬玥㺸㺸瑇瑜瑱璅瓊㼛甤𤰶甾𤲒異𢆟瘐𤾡𤾸𥁄㿼䀈直𥃳𥃲𥄙𥄳眞真真睊䀹瞋䁆䂖𥐝硎碌磌䃣𥘦祖𥚚𥛅福秫䄯穀穊穏𥥼𥪧𥪧竮䈂𥮫篆築䈧𥲀糒䊠糨糣紀𥾆絣䌁緇縂繅䌴𦈨𦉇䍙𦋙罺𦌾羕翺者𦓚𦔣聠𦖨聰𣍟䏕育脃䐋脾媵𦞧𦞵𣎓𣎜舁舄辞䑫芑芋芝劳花芳芽苦𦬼若茝荣莭茣莽菧著荓菊菌菜𦰶𦵫𦳕䔫蓱蓳蔖𧏊蕤𦼬䕝䕡𦾱𧃒䕫虐虜虧虩蚩蚈蜎蛢蝹蜨蝫螆䗗蟡蠁䗹衠衣𧙧裗裞䘵裺㒻𧢮𧥦䚾䛇誠諭變豕𧲨貫賁贛起𧼯𠠄跋趼跰𠣞軔輸𨗒𨗭邔郱鄑𨜮鄛鈸鋗鋘鉼鏹鐕𨯺開䦕閷𨵷䧦雃嶲霣𩅅𩈚䩮䩶韠𩐊䪲𩒖頋頋頩𩖶飢䬳餩馧駂駾䯎𩬰鬒鱀鳽䳎䳭鵧𪃎䳸𪄅𪈎𪊑麻䵖黹黾鼅鼏鼖鼻𪘀";

const DEFAULT_SUDACHI_REWRITE_DEF: &str = r##"Ⅰ
Ⅱ
Ⅲ
Ⅳ
Ⅴ
Ⅵ
Ⅶ
Ⅷ
Ⅸ
Ⅹ
Ⅺ
Ⅻ
Ⅼ
Ⅽ
Ⅾ
Ⅿ
ⅰ
ⅱ
ⅲ
ⅳ
ⅴ
ⅵ
ⅶ
ⅷ
ⅸ
ⅹ
ⅺ
ⅻ
ⅼ
ⅽ
ⅾ
ⅿ
⺀
⺁
⺂
⺃
⺄
⺅
⺆
⺇
⺈
⺉
⺊
⺋
⺌
⺍
⺎
⺏
⺐
⺑
⺒
⺓
⺔
⺕
⺖
⺗
⺘
⺙
⺛
⺜
⺝
⺞
⺟
⺠
⺡
⺢
⺣
⺤
⺥
⺦
⺧
⺨
⺩
⺪
⺫
⺬
⺭
⺮
⺯
⺰
⺱
⺲
⺳
⺴
⺵
⺶
⺷
⺸
⺹
⺺
⺻
⺼
⺽
⺾
⺿
⻀
⻁
⻂
⻃
⻄
⻅
⻆
⻇
⻈
⻉
⻊
⻋
⻌
⻍
⻎
⻏
⻐
⻑
⻒
⻓
⻔
⻕
⻖
⻗
⻘
⻙
⻚
⻛
⻜
⻝
⻞
⻟
⻠
⻡
⻢
⻣
⻤
⻥
⻦
⻧
⻨
⻩
⻪
⻫
⻬
⻭
⻮
⻯
⻰
⻱
⻲
⻳
⼀
⼁
⼂
⼃
⼄
⼅
⼆
⼇
⼈
⼉
⼊
⼋
⼌
⼍
⼎
⼏
⼐
⼑
⼒
⼓
⼔
⼕
⼖
⼗
⼘
⼙
⼚
⼛
⼜
⼝
⼞
⼟
⼠
⼡
⼢
⼣
⼤
⼥
⼦
⼧
⼨
⼩
⼪
⼫
⼬
⼭
⼮
⼯
⼰
⼱
⼲
⼳
⼴
⼵
⼶
⼷
⼸
⼹
⼺
⼻
⼼
⼽
⼾
⼿
⽀
⽁
⽂
⽃
⽄
⽅
⽆
⽇
⽈
⽉
⽊
⽋
⽌
⽍
⽎
⽏
⽐
⽑
⽒
⽓
⽔
⽕
⽖
⽗
⽘
⽙
⽚
⽛
⽜
⽝
⽞
⽟
⽠
⽡
⽢
⽣
⽤
⽥
⽦
⽧
⽨
⽩
⽪
⽫
⽬
⽭
⽮
⽯
⽰
⽱
⽲
⽳
⽴
⽵
⽶
⽷
⽸
⽹
⽺
⽻
⽼
⽽
⽾
⽿
⾀
⾁
⾂
⾃
⾄
⾅
⾆
⾇
⾈
⾉
⾊
⾋
⾌
⾍
⾎
⾏
⾐
⾑
⾒
⾓
⾔
⾕
⾖
⾗
⾘
⾙
⾚
⾛
⾜
⾝
⾞
⾟
⾠
⾡
⾢
⾣
⾤
⾥
⾦
⾧
⾨
⾩
⾪
⾫
⾬
⾭
⾮
⾯
⾰
⾱
⾲
⾳
⾴
⾵
⾶
⾷
⾸
⾹
⾺
⾻
⾼
⾽
⾾
⾿
⿀
⿁
⿂
⿃
⿄
⿅
⿆
⿇
⿈
⿉
⿊
⿋
⿌
⿍
⿎
⿏
⿐
⿑
⿒
⿓
⿔
⿕
豈
更
車
賈
滑
串
句
龜
龜
契
金
喇
奈
懶
癩
羅
蘿
螺
裸
邏
樂
洛
烙
珞
落
酪
駱
亂
卵
欄
爛
蘭
鸞
嵐
濫
藍
襤
拉
臘
蠟
廊
朗
浪
狼
郎
來
冷
勞
擄
櫓
爐
盧
老
蘆
虜
路
露
魯
鷺
碌
祿
綠
菉
錄
鹿
論
壟
弄
籠
聾
牢
磊
賂
雷
壘
屢
樓
淚
漏
累
縷
陋
勒
肋
凜
凌
稜
綾
菱
陵
讀
拏
樂
諾
丹
寧
怒
率
異
北
磻
便
復
不
泌
數
索
參
塞
省
葉
說
殺
辰
沈
拾
若
掠
略
亮
兩
凉
梁
糧
良
諒
量
勵
呂
女
廬
旅
濾
礪
閭
驪
麗
黎
力
曆
歷
轢
年
憐
戀
撚
漣
煉
璉
秊
練
聯
輦
蓮
連
鍊
列
劣
咽
烈
裂
說
廉
念
捻
殮
簾
獵
令
囹
寧
嶺
怜
玲
瑩
羚
聆
鈴
零
靈
領
例
禮
醴
隸
惡
了
僚
寮
尿
料
樂
燎
療
蓼
遼
龍
暈
阮
劉
杻
柳
流
溜
琉
留
硫
紐
類
六
戮
陸
倫
崙
淪
輪
律
慄
栗
率
隆
利
吏
履
易
李
梨
泥
理
痢
罹
裏
裡
里
離
匿
溺
吝
燐
璘
藺
隣
鱗
麟
林
淋
臨
立
笠
粒
狀
炙
識
什
茶
刺
切
度
拓
糖
宅
洞
暴
輻
行
降
見
廓
兀
嗀
﨎
﨏
塚
﨑
晴
﨓
﨔
凞
猪
益
礼
神
祥
福
靖
精
羽
﨟
蘒
﨡
諸
﨣
﨤
逸
都
﨧
﨨
﨩
飯
飼
館
鶴
郞
隷
侮
僧
免
勉
勤
卑
喝
嘆
器
塀
墨
層
屮
悔
慨
憎
懲
敏
既
暑
梅
海
渚
漢
煮
爫
琢
碑
社
祉
祈
祐
祖
祝
禍
禎
穀
突
節
練
縉
繁
署
者
臭
艹
艹
著
褐
視
謁
謹
賓
贈
辶
逸
難
響
頻
恵
𤋮
舘
並
况
全
侀
充
冀
勇
勺
喝
啕
喙
嗢
塚
墳
奄
奔
婢
嬨
廒
廙
彩
徭
惘
慎
愈
憎
慠
懲
戴
揄
搜
摒
敖
晴
朗
望
杖
歹
殺
流
滛
滋
漢
瀞
煮
瞧
爵
犯
猪
瑱
甆
画
瘝
瘟
益
盛
直
睊
着
磌
窱
節
类
絛
練
缾
者
荒
華
蝹
襁
覆
視
調
諸
請
謁
諾
諭
謹
變
贈
輸
遲
醙
鉶
陼
難
靖
韛
響
頋
頻
鬒
龜
𢡊
𢡄
𣏕
㮝
䀘
䀹
𥉉
𥳐
𧻓
齃
龎
゛
゜
ｳﾞ	ヴ
ｶﾞ	ガ
ｷﾞ	ギ
ｸﾞ	グ
ｹﾞ	ゲ
ｺﾞ	ゴ
ｻﾞ	ザ
ｼﾞ	ジ
ｽﾞ	ズ
ｾﾞ	ゼ
ｿﾞ	ゾ
ﾀﾞ	ダ
ﾁﾞ	ヂ
ﾂﾞ	ヅ
ﾃﾞ	デ
ﾄﾞ	ド
ﾊﾞ	バ
ﾋﾞ	ビ
ﾌﾞ	ブ
ﾍﾞ	ベ
ﾎﾞ	ボ
ﾊﾟ	パ
ﾋﾟ	ピ
ﾌﾟ	プ
ﾍﾟ	ペ
ﾎﾟ	ポ
うﾞ	ゔ
かﾞ	が
きﾞ	ぎ
くﾞ	ぐ
けﾞ	げ
こﾞ	ご
さﾞ	ざ
しﾞ	じ
すﾞ	ず
せﾞ	ぜ
そﾞ	ぞ
たﾞ	だ
ちﾞ	ぢ
つﾞ	づ
てﾞ	で
とﾞ	ど
はﾞ	ば
ひﾞ	び
ふﾞ	ぶ
へﾞ	べ
ほﾞ	ぼ
はﾟ	ぱ
ひﾟ	ぴ
ふﾟ	ぷ
へﾟ	ぺ
ほﾟ	ぽ
ウﾞ	ヴ
カﾞ	ガ
キﾞ	ギ
クﾞ	グ
ケﾞ	ゲ
コﾞ	ゴ
サﾞ	ザ
シﾞ	ジ
スﾞ	ズ
セﾞ	ゼ
ソﾞ	ゾ
タﾞ	ダ
チﾞ	ヂ
ツﾞ	ヅ
テﾞ	デ
トﾞ	ド
ハﾞ	バ
ヒﾞ	ビ
フﾞ	ブ
ヘﾞ	ベ
ホﾞ	ボ
ハﾟ	パ
ヒﾟ	ピ
フﾟ	プ
ヘﾟ	ペ
ホﾟ	ポ
ゔ	ゔ
が	が
ぎ	ぎ
ぐ	ぐ
げ	げ
ご	ご
ざ	ざ
じ	じ
ず	ず
ぜ	ぜ
ぞ	ぞ
だ	だ
ぢ	ぢ
づ	づ
で	で
ど	ど
ば	ば
び	び
ぶ	ぶ
べ	べ
ぼ	ぼ
ぱ	ぱ
ぴ	ぴ
ぷ	ぷ
ぺ	ぺ
ぽ	ぽ
ヴ	ヴ
ガ	ガ
ギ	ギ
グ	グ
ゲ	ゲ
ゴ	ゴ
ザ	ザ
ジ	ジ
ズ	ズ
ゼ	ゼ
ゾ	ゾ
ダ	ダ
ヂ	ヂ
ヅ	ヅ
デ	デ
ド	ド
バ	バ
ビ	ビ
ブ	ブ
ベ	ベ
ボ	ボ
パ	パ
ピ	ピ
プ	プ
ペ	ペ
ポ	ポ
う゛	ゔ
か゛	が
き゛	ぎ
く゛	ぐ
け゛	げ
こ゛	ご
さ゛	ざ
し゛	じ
す゛	ず
せ゛	ぜ
そ゛	ぞ
た゛	だ
ち゛	ぢ
つ゛	づ
て゛	で
と゛	ど
は゛	ば
ひ゛	び
ふ゛	ぶ
へ゛	べ
ほ゛	ぼ
は゜	ぱ
ひ゜	ぴ
ふ゜	ぷ
へ゜	ぺ
ほ゜	ぽ
ウ゛	ヴ
カ゛	ガ
キ゛	ギ
ク゛	グ
ケ゛	ゲ
コ゛	ゴ
サ゛	ザ
シ゛	ジ
ス゛	ズ
セ゛	ゼ
ソ゛	ゾ
タ゛	ダ
チ゛	ヂ
ツ゛	ヅ
テ゛	デ
ト゛	ド
ハ゛	バ
ヒ゛	ビ
フ゛	ブ
ヘ゛	ベ
ホ゛	ボ
ハ゜	パ
ヒ゜	ピ
フ゜	プ
ヘ゜	ペ
ホ゜	ポ"##;
