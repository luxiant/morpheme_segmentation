//! Korean Hangul Jamo codec, predicate conjugation expander, bundled `Open Korean Text`
//! (`Apache-2.0`) lexicon loader, and `spaCy` Korean (`MIT`) lexical tables (`STOP_WORDS`,
//! `TAG_MAP`, and `ko_like_num`).

use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "bundled-dicts")]
use std::sync::{Arc, OnceLock};

use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::{Result, SpacyError};

use crate::engines::morph_lattice::{LatticeCandidateProvider, OktPos, ProfileCandidateToken};
#[cfg(feature = "bundled-dicts")]
use crate::lexicon::BoundedResourceLoader;
use crate::limits::SegmenterLimits;

// DD:F-1 — Load pure Apache-2.0 Open Korean Text core lexicons (excluding wikipedia_title_nouns.txt) and MIT spaCy ko tables.
// DD:DQ-5 — Keep bundled uncompressed Korean lexicon resources strictly within the 2 MiB ceiling.
// DD:DQ-11 — Enforce SegmenterLimits bounds when decompressing and parsing Korean lexicon data.
// DD:DQ-70 — Implement Hangul syllable/Jamo decomposition, 21-branch + reu-irregular predicate conjugation, and K1 core lexicon tables.
// DD:DQ-73 — Bind spaCy ko STOP_WORDS (58), TAG_MAP (43 + OktPos), and precision Korean/Hanja numeral matcher ko_like_num.

#[cfg(feature = "bundled-dicts")]
static BUNDLED_KO_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/ko_words.zlib");

#[cfg(feature = "bundled-dicts")]
static DEFAULT_KO_LEXICON: OnceLock<Arc<KoreanLexicon>> = OnceLock::new();

const HANGUL_BASE: u32 = 0xAC00;
const HANGUL_LAST: u32 = 0xD7A3;
const ONSET_BASE: u32 = 21 * 28;
const VOWEL_BASE: u32 = 28;

/// Canonical 19 Hangul syllable onsets (`초성`).
pub const HANGUL_ONSETS: [char; 19] = [
    'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ',
    'ㅌ', 'ㅍ', 'ㅎ',
];

/// Canonical 21 Hangul syllable vowels (`중성`).
pub const HANGUL_VOWELS: [char; 21] = [
    'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ',
    'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ',
];

/// Canonical 28 Hangul syllable codas (`종성`, `' '` at index `0` denoting no coda).
pub const HANGUL_CODAS: [char; 28] = [
    ' ', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ',
    'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ',
];

/// Double-consonant Hangul coda (`복자음 종성`) decomposition table (11 entries).
pub const DOUBLE_CODAS: &[(char, (char, char))] = &[
    ('ㄳ', ('ㄱ', 'ㅅ')),
    ('ㄵ', ('ㄴ', 'ㅈ')),
    ('ㄶ', ('ㄴ', 'ㅎ')),
    ('ㄺ', ('ㄹ', 'ㄱ')),
    ('ㄻ', ('ㄹ', 'ㅁ')),
    ('ㄼ', ('ㄹ', 'ㅂ')),
    ('ㄽ', ('ㄹ', 'ㅅ')),
    ('ㄾ', ('ㄹ', 'ㅌ')),
    ('ㄿ', ('ㄹ', 'ㅍ')),
    ('ㅀ', ('ㄹ', 'ㅎ')),
    ('ㅄ', ('ㅂ', 'ㅅ')),
];

/// Decomposed Hangul syllable `(onset, vowel, coda)` (`coda == ' '` when open).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HangulChar {
    /// Leading consonant (`초성`).
    pub onset: char,
    /// Medial vowel (`중성`).
    pub vowel: char,
    /// Final consonant (`종성`, `' '` when absent).
    pub coda: char,
}

// DD:DQ-83 — Keep internal Hangul classification, conjugation expansion, typo maps, and KoreanLexicon crate-private.

/// Returns `true` if `ch` is a precomposed Hangul syllable (`U+AC00..=U+D7A3`).
#[must_use]
pub(crate) const fn is_hangul_syllable(ch: char) -> bool {
    let cp = ch as u32;
    cp >= HANGUL_BASE && cp <= HANGUL_LAST
}

/// Returns `true` if `ch` is a Hangul Compatibility Jamo (`U+3131..=U+3163`, `'ㄱ'..='ㅣ'`).
#[must_use]
pub(crate) const fn is_hangul_compat_jamo(ch: char) -> bool {
    let cp = ch as u32;
    cp >= ('ㄱ' as u32) && cp <= ('ㅣ' as u32)
}

/// Returns `true` if `ch` belongs to Open Korean Text's `EXTENTED_KOREAN_REGEX` (`[ㄱ-ㅣ가-힣]`).
#[must_use]
pub(crate) const fn is_extended_korean(ch: char) -> bool {
    is_hangul_syllable(ch) || is_hangul_compat_jamo(ch)
}

/// Returns `true` if `ch` is a precomposed Hangul syllable carrying a non-empty coda (`종성`).
#[must_use]
pub const fn has_coda(ch: char) -> bool {
    if !is_hangul_syllable(ch) {
        return false;
    }
    !(ch as u32 - HANGUL_BASE).is_multiple_of(VOWEL_BASE)
}

/// Decomposes a precomposed Hangul syllable `ch` (`'가'..='힣'`) into `(onset, vowel, coda)`.
#[must_use]
pub(crate) const fn decompose_hangul(ch: char) -> Option<HangulChar> {
    if !is_hangul_syllable(ch) {
        return None;
    }
    let u = (ch as u32) - HANGUL_BASE;
    let onset_idx = (u / ONSET_BASE) as usize;
    let vowel_idx = ((u % ONSET_BASE) / VOWEL_BASE) as usize;
    let coda_idx = (u % VOWEL_BASE) as usize;
    Some(HangulChar {
        onset: HANGUL_ONSETS[onset_idx],
        vowel: HANGUL_VOWELS[vowel_idx],
        coda: HANGUL_CODAS[coda_idx],
    })
}

pub(crate) fn onset_index(ch: char) -> Option<u32> {
    HANGUL_ONSETS
        .iter()
        .position(|&c| c == ch)
        .and_then(|i| u32::try_from(i).ok())
}

pub(crate) fn vowel_index(ch: char) -> Option<u32> {
    HANGUL_VOWELS
        .iter()
        .position(|&c| c == ch)
        .and_then(|i| u32::try_from(i).ok())
}

pub(crate) fn coda_index(ch: char) -> Option<u32> {
    HANGUL_CODAS
        .iter()
        .position(|&c| c == ch)
        .and_then(|i| u32::try_from(i).ok())
}

/// Returns `true` if `ch` exists in [`HANGUL_CODAS`] (including `' '` or any valid consonant coda).
#[must_use]
pub(crate) fn is_valid_coda_entry(ch: char) -> bool {
    coda_index(ch).is_some()
}

/// Splits a double-consonant coda (`복자음 종성`) into its two constituent Jamo consonants.
#[must_use]
pub fn split_double_coda(coda: char) -> Option<(char, char)> {
    DOUBLE_CODAS
        .iter()
        .find_map(|&(k, pair)| (k == coda).then_some(pair))
}

/// Composes a precomposed Hangul syllable from `(onset, vowel, coda)` (`coda == ' '` for open syllable).
#[must_use]
pub(crate) fn compose_hangul(onset: char, vowel: char, coda: char) -> Option<char> {
    if onset == ' ' || vowel == ' ' {
        return None;
    }
    let o = onset_index(onset)?;
    let v = vowel_index(vowel)?;
    let c = coda_index(coda)?;
    char::from_u32(HANGUL_BASE + o * ONSET_BASE + v * VOWEL_BASE + c)
}

const fn compose_known(onset: char, vowel: char, coda: char) -> char {
    let mut oi = 0usize;
    while oi < HANGUL_ONSETS.len() {
        if HANGUL_ONSETS[oi] == onset {
            break;
        }
        oi += 1;
    }
    let mut vi = 0usize;
    while vi < HANGUL_VOWELS.len() {
        if HANGUL_VOWELS[vi] == vowel {
            break;
        }
        vi += 1;
    }
    let mut ci = 0usize;
    while ci < HANGUL_CODAS.len() {
        if HANGUL_CODAS[ci] == coda {
            break;
        }
        ci += 1;
    }
    let code = HANGUL_BASE + (oi as u32) * ONSET_BASE + (vi as u32) * VOWEL_BASE + (ci as u32);
    // INVARIANT: Valid onset (0..19), vowel (0..21), and coda (0..28) indices always fall inside U+AC00..=U+D7A3.
    char::from_u32(code).expect("valid Hangul syllable codepoint")
}

// ---------------------------------------------------------------------------
// Korean Conjugation Expander (`KoreanConjugation.scala` + Option 3-A Metadata)
// ---------------------------------------------------------------------------

const CODAS_COMMON: &[char] = &['ㅂ', 'ㅆ', 'ㄹ', 'ㄴ', 'ㅁ'];
const CODAS_FOR_CONTRACTION: &[char] = &['ㅆ', 'ㄹ', 'ㅁ'];
const CODAS_NO_PAST: &[char] = &['ㅂ', 'ㄹ', 'ㄴ', 'ㅁ'];

const PRE_EOMI_COMMON: &str = "게겠고구기긴길네다더던도든면자잖재져죠지진질";
const PRE_EOMI_1_1: &str = "야서써도준";
const PRE_EOMI_1_2: &str = "어었";
const PRE_EOMI_1_3: &str = "아았";
const PRE_EOMI_1_4: &str = "워웠";
const PRE_EOMI_1_5: &str = "여였";
const PRE_EOMI_2: &str = "노느니냐";
const PRE_EOMI_3: &str = "러려며";
const PRE_EOMI_4: &str = "으";
const PRE_EOMI_5: &str = "은";
const PRE_EOMI_6: &str = "는";
const PRE_EOMI_7: &str = "운";
const PRE_EOMI_RESPECT: &str = "세시실신셔습셨십";

/// Conjugated predicate metadata storing the canonical dictionary base form (`lemma`),
/// optional clean syllable split offset (`split_char_idx`) for `MorphemeSplit` (Option 3-A),
/// and optional underlying fused ending label for single-syllable or `-르` irregular contractions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ConjugatedPredicateInfo {
    /// Canonical dictionary citation form ending in `"다"` (e.g., `"하다"`, `"먹다"`, `"아름답다"`).
    pub(crate) lemma: Box<str>,
    /// Character offset (`1..surface_char_len`) separating the stem (or fused stem syllable)
    /// from an appended syllable-aligned ending (e.g., `"먹었"` -> `Some(1)`, `"아름다운"` -> `Some(3)`,
    /// `"입니"` -> `Some(1)`, `"해서"` -> `Some(1)`). `None` for bare stems and intra-syllable fusions.
    pub(crate) split_char_idx: Option<u16>,
    /// Underlying stem form prior to dictionary `"다"` suffixation (e.g., `"하"`, `"부르"`, `"만들"`).
    pub(crate) stem: Box<str>,
    /// Optional fused underlying ending label when a suffix fused into the stem syllable(s)
    /// without a separable trailing syllable boundary (e.g., `Some("였")` for `"했"`, `Some("어")` for `"불러"`).
    pub(crate) fused_ending: Option<&'static str>,
    /// Whether this surface form equals the uninflected dictionary stem (`surface == stem`).
    pub(crate) is_exact_stem: bool,
}

struct ExpandedTail {
    suffix: String,
    split_rel_chars: Option<u16>,
    fused_ending: Option<&'static str>,
}

fn push_pre_eomi(out: &mut Vec<ExpandedTail>, base_ch: char, group: &str) {
    for ch in group.chars() {
        let mut s = String::with_capacity(base_ch.len_utf8() + ch.len_utf8());
        s.push(base_ch);
        s.push(ch);
        out.push(ExpandedTail {
            suffix: s,
            split_rel_chars: Some(1),
            fused_ending: None,
        });
    }
}

fn push_pre_eomi_vowel(out: &mut Vec<ExpandedTail>, base_ch: char) {
    push_pre_eomi(out, base_ch, PRE_EOMI_COMMON);
    push_pre_eomi(out, base_ch, PRE_EOMI_2);
    push_pre_eomi(out, base_ch, PRE_EOMI_3);
    push_pre_eomi(out, base_ch, PRE_EOMI_RESPECT);
}

const fn coda_fused_label(coda: char) -> Option<&'static str> {
    match coda {
        'ㅂ' => Some("ㅂ"),
        'ㅆ' => Some("었"),
        'ㄹ' => Some("ㄹ"),
        'ㄴ' => Some("ㄴ"),
        'ㅁ' => Some("ㅁ"),
        'ㄻ' => Some("ㅁ"),
        _ => None,
    }
}

fn push_coda_forms(
    out: &mut Vec<ExpandedTail>,
    onset: char,
    vowel: char,
    codas: &[char],
    ha_past: bool,
) {
    for &c in codas {
        let ch = if ha_past && c == 'ㅆ' {
            compose_known('ㅎ', 'ㅐ', 'ㅆ')
        } else {
            compose_known(onset, vowel, c)
        };
        let label = if ha_past && c == 'ㅆ' {
            Some("였")
        } else {
            coda_fused_label(c)
        };
        out.push(ExpandedTail {
            suffix: String::from(ch),
            split_rel_chars: None,
            fused_ending: label,
        });
    }
}

fn push_single_fused(out: &mut Vec<ExpandedTail>, ch: char, fused_ending: Option<&'static str>) {
    out.push(ExpandedTail {
        suffix: String::from(ch),
        split_rel_chars: None,
        fused_ending,
    });
}

/// Expands a single verb or adjective stem (`word`, without trailing `"다"`) across all 21
/// `KoreanConjugation.conjugatePredicated` branches plus `-르` irregular expansion.
pub(crate) fn expand_predicate_stem(
    word: &str,
    is_adjective: bool,
    out_map: &mut BTreeMap<Box<str>, ConjugatedPredicateInfo>,
) {
    let chars: Vec<char> = word.chars().collect();
    if chars.is_empty() {
        return;
    }
    let last_char = chars[chars.len() - 1];
    let Some(hc) = decompose_hangul(last_char) else {
        return;
    };
    let init_chars = &chars[..chars.len() - 1];
    let init_str: String = init_chars.iter().collect();
    let init_len_u16 = u16::try_from(init_chars.len()).unwrap_or(0);
    let lemma_str = format!("{word}다");

    let mut tails: Vec<ExpandedTail> = Vec::with_capacity(64);
    let o = hc.onset;
    let v = hc.vowel;
    let c = hc.coda;

    if c == ' ' {
        if o == 'ㅎ' && v == 'ㅏ' {
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_COMMON);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_RESPECT);
            push_coda_forms(&mut tails, 'ㅎ', 'ㅏ', CODAS_COMMON, true);
            push_pre_eomi_vowel(&mut tails, '하');
            push_pre_eomi(&mut tails, '하', PRE_EOMI_1_5);
            push_pre_eomi(&mut tails, '하', PRE_EOMI_6);
            push_pre_eomi(&mut tails, '해', PRE_EOMI_1_1);
            push_single_fused(&mut tails, '합', Some("ㅂ"));
            push_single_fused(&mut tails, '해', Some("어"));
            if is_adjective {
                push_single_fused(&mut tails, '히', None);
                push_single_fused(&mut tails, '하', None);
            }
        } else if v == 'ㅗ' {
            push_pre_eomi_vowel(&mut tails, last_char);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_1_3);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
            push_coda_forms(&mut tails, o, 'ㅗ', CODAS_NO_PAST, false);
            push_single_fused(&mut tails, compose_known(o, 'ㅘ', ' '), Some("아"));
            push_single_fused(&mut tails, compose_known(o, 'ㅘ', 'ㅆ'), Some("았"));
            push_single_fused(&mut tails, last_char, None);
        } else if v == 'ㅜ' {
            push_pre_eomi_vowel(&mut tails, last_char);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_1_2);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
            push_coda_forms(&mut tails, o, 'ㅜ', CODAS_NO_PAST, false);
            push_single_fused(&mut tails, compose_known(o, 'ㅝ', ' '), Some("어"));
            push_single_fused(&mut tails, compose_known(o, 'ㅝ', 'ㅆ'), Some("었"));
            push_single_fused(&mut tails, last_char, None);
        } else if v == 'ㅡ' {
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
            push_coda_forms(&mut tails, o, 'ㅡ', CODAS_NO_PAST, false);
            push_single_fused(&mut tails, compose_known(o, 'ㅝ', ' '), Some("어"));
            push_single_fused(&mut tails, compose_known(o, 'ㅓ', ' '), Some("어"));
            push_single_fused(&mut tails, compose_known(o, 'ㅏ', ' '), Some("아"));
            push_single_fused(&mut tails, compose_known(o, 'ㅝ', 'ㅆ'), Some("었"));
            push_single_fused(&mut tails, compose_known(o, 'ㅓ', 'ㅆ'), Some("었"));
            push_single_fused(&mut tails, compose_known(o, 'ㅏ', 'ㅆ'), Some("았"));
            push_single_fused(&mut tails, last_char, None);
        } else if o == 'ㄱ' && v == 'ㅟ' {
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
            push_coda_forms(&mut tails, 'ㄱ', 'ㅟ', CODAS_NO_PAST, false);
            push_single_fused(&mut tails, compose_known('ㄱ', 'ㅕ', ' '), Some("어"));
            push_single_fused(&mut tails, compose_known('ㄱ', 'ㅕ', 'ㅆ'), Some("었"));
            push_single_fused(&mut tails, last_char, None);
        } else if v == 'ㅟ' {
            push_coda_forms(&mut tails, o, 'ㅟ', CODAS_NO_PAST, false);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
            push_single_fused(&mut tails, last_char, None);
        } else if v == 'ㅣ' {
            push_coda_forms(&mut tails, o, 'ㅣ', CODAS_NO_PAST, false);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_1_2);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
            let mut bni = String::with_capacity(6);
            bni.push(compose_known(o, 'ㅣ', 'ㅂ'));
            bni.push('니');
            tails.push(ExpandedTail {
                suffix: bni,
                split_rel_chars: Some(1),
                fused_ending: Some("ㅂ"),
            });
            push_single_fused(&mut tails, compose_known(o, 'ㅕ', ' '), Some("어"));
            push_single_fused(&mut tails, compose_known(o, 'ㅕ', 'ㅆ'), Some("었"));
            push_single_fused(&mut tails, last_char, None);
        } else if matches!(v, 'ㅞ' | 'ㅚ' | 'ㅙ') {
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
            push_coda_forms(&mut tails, o, v, CODAS_COMMON, false);
            push_single_fused(&mut tails, last_char, None);
        } else {
            push_coda_forms(&mut tails, o, v, CODAS_COMMON, false);
            push_pre_eomi_vowel(&mut tails, last_char);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_1_1);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
            push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
            push_single_fused(&mut tails, last_char, None);
        }
    } else if c == 'ㄹ' && ((o == 'ㅁ' && v == 'ㅓ') || matches!(v, 'ㅡ' | 'ㅏ' | 'ㅜ')) {
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_1_2);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_3);
        let dropped = compose_known(o, v, ' ');
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_2);
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_6);
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_RESPECT);
        push_single_fused(&mut tails, compose_known(o, v, 'ㄻ'), Some("ㅁ"));
        push_single_fused(&mut tails, compose_known(o, v, 'ㄴ'), Some("ㄴ"));
        push_single_fused(&mut tails, last_char, None);
    } else if v == 'ㅏ' && c == 'ㅅ' {
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
        let dropped = compose_known(o, 'ㅏ', ' ');
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_4);
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_5);
        push_single_fused(&mut tails, last_char, None);
    } else if o == 'ㅁ' && v == 'ㅜ' && c == 'ㄷ' {
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
        push_single_fused(&mut tails, compose_known('ㅁ', 'ㅜ', 'ㄹ'), None);
        push_single_fused(&mut tails, last_char, None);
    } else if v == 'ㅜ' && c == 'ㄷ' {
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
        let dropped = compose_known(o, 'ㅜ', ' ');
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_1_2);
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_1_4);
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_4);
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_5);
        push_single_fused(&mut tails, compose_known(o, 'ㅜ', 'ㄹ'), None);
        push_single_fused(&mut tails, last_char, None);
    } else if v == 'ㅜ' && c == 'ㅂ' {
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
        let dropped = compose_known(o, 'ㅜ', ' ');
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_1_4);
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_4);
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_5);
        push_single_fused(&mut tails, last_char, None);
    } else if v == 'ㅓ' && c == 'ㅂ' && is_adjective {
        let dropped = compose_known(o, 'ㅓ', ' ');
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_1_4);
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_7);
        push_single_fused(&mut tails, dropped, None);
        push_single_fused(&mut tails, compose_known(o, 'ㅓ', 'ㄴ'), Some("ㄴ"));
        push_single_fused(&mut tails, last_char, None);
    } else if c == 'ㅂ' && is_adjective {
        let dropped = compose_known(o, v, ' ');
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_1_4);
        push_pre_eomi(&mut tails, dropped, PRE_EOMI_7);
        push_single_fused(&mut tails, dropped, None);
        push_single_fused(&mut tails, last_char, None);
    } else if v == 'ㅗ' && c == 'ㅎ' {
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
        push_coda_forms(&mut tails, o, 'ㅗ', CODAS_COMMON, false);
        push_single_fused(&mut tails, compose_known(o, 'ㅘ', ' '), Some("아"));
        push_single_fused(&mut tails, compose_known(o, 'ㅗ', ' '), None);
        push_single_fused(&mut tails, last_char, None);
    } else if c == 'ㅎ' && is_adjective {
        push_coda_forms(&mut tails, o, v, CODAS_COMMON, false);
        for &cc in CODAS_FOR_CONTRACTION {
            push_single_fused(&mut tails, compose_known(o, 'ㅐ', cc), coda_fused_label(cc));
        }
        push_single_fused(&mut tails, compose_known(o, 'ㅐ', ' '), Some("아"));
        push_single_fused(&mut tails, compose_known(o, v, ' '), None);
        push_single_fused(&mut tails, last_char, None);
    } else if chars.len() == 1 || (is_adjective && c == 'ㅆ') {
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_COMMON);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_1_2);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_1_3);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_2);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_4);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_5);
        push_pre_eomi(&mut tails, last_char, PRE_EOMI_6);
        push_single_fused(&mut tails, last_char, None);
    } else {
        push_single_fused(&mut tails, last_char, None);
    }

    for t in tails {
        let mut surface = String::with_capacity(init_str.len() + t.suffix.len());
        surface.push_str(&init_str);
        surface.push_str(&t.suffix);
        insert_conjugated_entry(
            out_map,
            &surface,
            word,
            &lemma_str,
            t.split_rel_chars
                .map(|rel| init_len_u16.saturating_add(rel)),
            t.fused_ending,
            is_adjective,
        );
    }

    // `-르` irregular expansion (`부르다 -> 불러/불렀`, `고르다 -> 골라/골랐`).
    if last_char == '르'
        && let Some(&prev_init_ch) = init_chars.last()
        && !has_coda(prev_init_ch)
        && let Some(prev_hc) = decompose_hangul(prev_init_ch)
    {
        let mut new_init: String = init_chars[..init_chars.len() - 1].iter().collect();
        new_init.push(compose_known(prev_hc.onset, prev_hc.vowel, 'ㄹ'));
        let new_init_len_u16 = u16::try_from(init_chars.len()).unwrap_or(0);

        let mut irr_tails: Vec<ExpandedTail> = Vec::with_capacity(20);
        push_pre_eomi(&mut irr_tails, last_char, PRE_EOMI_2);
        push_pre_eomi(&mut irr_tails, last_char, PRE_EOMI_6);
        push_coda_forms(&mut irr_tails, o, 'ㅡ', CODAS_NO_PAST, false);
        push_single_fused(&mut irr_tails, compose_known(o, 'ㅝ', ' '), Some("어"));
        push_single_fused(&mut irr_tails, compose_known(o, 'ㅓ', ' '), Some("어"));
        push_single_fused(&mut irr_tails, compose_known(o, 'ㅏ', ' '), Some("아"));
        push_single_fused(&mut irr_tails, compose_known(o, 'ㅝ', 'ㅆ'), Some("었"));
        push_single_fused(&mut irr_tails, compose_known(o, 'ㅓ', 'ㅆ'), Some("었"));
        push_single_fused(&mut irr_tails, compose_known(o, 'ㅏ', 'ㅆ'), Some("았"));
        push_single_fused(&mut irr_tails, last_char, None);

        for t in irr_tails {
            let mut surface = String::with_capacity(new_init.len() + t.suffix.len());
            surface.push_str(&new_init);
            surface.push_str(&t.suffix);
            insert_conjugated_entry(
                out_map,
                &surface,
                word,
                &lemma_str,
                t.split_rel_chars
                    .map(|rel| new_init_len_u16.saturating_add(rel)),
                t.fused_ending,
                is_adjective,
            );
        }
    }
}

fn insert_conjugated_entry(
    out_map: &mut BTreeMap<Box<str>, ConjugatedPredicateInfo>,
    surface: &str,
    word: &str,
    lemma: &str,
    split_char_idx: Option<u16>,
    fused_ending: Option<&'static str>,
    is_adjective: bool,
) {
    if !is_adjective && matches!(surface, "아니" | "입" | "입니" | "나는") {
        return;
    }
    let is_exact_stem = surface == word;
    if let Some(existing) = out_map.get_mut(surface) {
        let upgrade_exact = is_exact_stem && !existing.is_exact_stem;
        let upgrade_primary_fused = !existing.is_exact_stem
            && existing.split_char_idx.is_some()
            && split_char_idx.is_none();
        if upgrade_exact || upgrade_primary_fused {
            *existing = ConjugatedPredicateInfo {
                lemma: lemma.into(),
                split_char_idx,
                stem: word.into(),
                fused_ending,
                is_exact_stem,
            };
        }
        return;
    }
    out_map.insert(
        surface.into(),
        ConjugatedPredicateInfo {
            lemma: lemma.into(),
            split_char_idx,
            stem: word.into(),
            fused_ending,
            is_exact_stem,
        },
    );
}

// ---------------------------------------------------------------------------
// Korean Lexicon (`resources/ko_words.zlib` K1 Core 33 + 100% `entity-freq`)
// ---------------------------------------------------------------------------

const PROPER_NOUN_SECTIONS: &[&str] = &[
    "noun/bible.txt",
    "noun/brand.txt",
    "noun/company_names.txt",
    "noun/congress.txt",
    "noun/entities.txt",
    "noun/fashion.txt",
    "noun/foreign.txt",
    "noun/geolocations.txt",
    "noun/kpop.txt",
    "noun/lol.txt",
    "noun/names.txt",
    "noun/neologism.txt",
    "noun/pokemon.txt",
    "noun/twitter.txt",
    "substantives/given_names.txt",
];

const FULL_NAME_SECTIONS: &[&str] = &["noun/foreign.txt", "noun/kpop.txt", "noun/names.txt"];

const NUMBER_CHARS: &str = "일이삼사오육칠팔구천백십해경조억만";
const NUMBER_LAST_CHARS: &str = "일이삼사오육칠팔구천백십해경조억만원배분초";

/// Typo lookup map keyed by misspelled substring.
pub(crate) type KoreanTypoMap = BTreeMap<Box<str>, Box<str>>;

/// Immutable Korean morphological lexicon compiled from `Open Korean Text` (`Apache-2.0`)
/// core 33 dictionaries plus `entity-freq` basis-point table and optional user nouns.
#[derive(Debug, Clone)]
pub(crate) struct KoreanLexicon {
    nouns: BTreeSet<Box<str>>,
    proper_nouns: BTreeSet<Box<str>>,
    verbs: BTreeMap<Box<str>, ConjugatedPredicateInfo>,
    adjectives: BTreeMap<Box<str>, ConjugatedPredicateInfo>,
    adverbs: BTreeSet<Box<str>>,
    determiners: BTreeSet<Box<str>>,
    exclamations: BTreeSet<Box<str>>,
    josa: BTreeSet<Box<str>>,
    eomi: BTreeSet<Box<str>>,
    pre_eomi: BTreeSet<Box<str>>,
    conjunctions: BTreeSet<Box<str>>,
    modifiers: BTreeSet<Box<str>>,
    verb_prefixes: BTreeSet<Box<str>>,
    suffixes: BTreeSet<Box<str>>,
    family_names: BTreeSet<Box<str>>,
    given_names: BTreeSet<Box<str>>,
    full_names: BTreeSet<Box<str>>,
    /// Typo correction groups ordered by descending key character length (`6 -> 4 -> 3 -> 2 -> 1`).
    typos_by_char_len_desc: Vec<(usize, KoreanTypoMap)>,
    /// Entity frequency table in basis points (`0..=10,000`).
    entity_freq_bp: BTreeMap<Box<str>, u16>,
}

impl KoreanLexicon {
    /// Returns a shared reference to the lazily initialized built-in [`KoreanLexicon`]
    /// loaded from `resources/ko_words.zlib`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled, or [`SpacyError`] if
    /// decompression or bounded validation fails under `limits`.
    pub(crate) fn bundled(limits: &SegmenterLimits) -> Result<std::sync::Arc<Self>> {
        #[cfg(feature = "bundled-dicts")]
        {
            if *limits == SegmenterLimits::default() {
                if let Some(cached) = DEFAULT_KO_LEXICON.get() {
                    return Ok(Arc::clone(cached));
                }
                let built = Arc::new(Self::load_bundled_raw(limits)?);
                let _ = DEFAULT_KO_LEXICON.set(Arc::clone(&built));
                return Ok(built);
            }
            Ok(Arc::new(Self::load_bundled_raw(limits)?))
        }
        #[cfg(not(feature = "bundled-dicts"))]
        {
            let _ = limits;
            Err(SpacyError::Config(String::from(
                "Korean ('ko') default lexicon requires Cargo feature 'bundled-dicts', custom user nouns, or an external mecab-ko dictionary directory",
            )))
        }
    }

    #[cfg(feature = "bundled-dicts")]
    fn load_bundled_raw(limits: &SegmenterLimits) -> Result<Self> {
        let loader = BoundedResourceLoader::new(*limits);
        let raw = loader.decompress_zlib_bytes(BUNDLED_KO_WORDS_ZLIB)?;
        let text = std::str::from_utf8(&raw).map_err(|e| {
            SpacyError::InvalidInput(format!("ko_words.zlib contains invalid UTF-8: {e}"))
        })?;
        Self::from_serialized_sections(text, limits)
    }

    /// Parses a [`KoreanLexicon`] from `#<section>`-delimited UTF-8 dictionary text.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `limits.max_lexicon_entries` is exceeded or a
    /// section line is malformed.
    pub(crate) fn from_serialized_sections(text: &str, limits: &SegmenterLimits) -> Result<Self> {
        let mut lex = Self::empty();
        let mut current_section = "";
        let mut entry_count = 0usize;
        let mut raw_typos: BTreeMap<usize, BTreeMap<Box<str>, Box<str>>> = BTreeMap::new();

        for (idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(sec) = line.strip_prefix('#') {
                current_section = sec.trim();
                continue;
            }

            entry_count = entry_count.saturating_add(1);
            limits.validate_entry_count(entry_count)?;

            if current_section == "freq/entity-freq" {
                let Some((word, bp_str)) = line.split_once('\t') else {
                    return Err(SpacyError::InvalidInput(format!(
                        "ko_words:{} malformed entity-freq line '{line}'",
                        idx + 1
                    )));
                };
                let bp = bp_str.trim().parse::<u16>().map_err(|e| {
                    SpacyError::InvalidInput(format!(
                        "ko_words:{} invalid entity-freq basis points '{bp_str}': {e}",
                        idx + 1
                    ))
                })?;
                lex.entity_freq_bp.insert(word.into(), bp.min(10_000));
                continue;
            }

            if current_section == "typos/typos.txt" {
                if let Some((src_typo, dst_corr)) = line.split_once(' ') {
                    let src_trimmed = src_typo.trim();
                    let dst_trimmed = dst_corr.trim();
                    if !src_trimmed.is_empty() && !dst_trimmed.is_empty() {
                        let klen = src_trimmed.chars().count();
                        raw_typos
                            .entry(klen)
                            .or_default()
                            .insert(src_trimmed.into(), dst_trimmed.into());
                    }
                }
                continue;
            }

            if current_section.starts_with("noun/")
                || current_section == "substantives/given_names.txt"
            {
                lex.nouns.insert(line.into());
                if PROPER_NOUN_SECTIONS.contains(&current_section) {
                    lex.proper_nouns.insert(line.into());
                }
                if FULL_NAME_SECTIONS.contains(&current_section) {
                    lex.full_names.insert(line.into());
                }
                if current_section == "substantives/given_names.txt" {
                    lex.given_names.insert(line.into());
                }
                continue;
            }

            match current_section {
                "verb/verb.txt" => expand_predicate_stem(line, false, &mut lex.verbs),
                "adjective/adjective.txt" => {
                    expand_predicate_stem(line, true, &mut lex.adjectives);
                }
                "adverb/adverb.txt" => {
                    lex.adverbs.insert(line.into());
                }
                "auxiliary/determiner.txt" => {
                    lex.determiners.insert(line.into());
                }
                "auxiliary/exclamation.txt" => {
                    lex.exclamations.insert(line.into());
                }
                "josa/josa.txt" => {
                    lex.josa.insert(line.into());
                }
                "verb/eomi.txt" => {
                    lex.eomi.insert(line.into());
                }
                "verb/pre_eomi.txt" => {
                    lex.pre_eomi.insert(line.into());
                }
                "auxiliary/conjunctions.txt" => {
                    lex.conjunctions.insert(line.into());
                }
                "substantives/modifier.txt" => {
                    lex.modifiers.insert(line.into());
                }
                "verb/verb_prefix.txt" => {
                    lex.verb_prefixes.insert(line.into());
                }
                "substantives/suffix.txt" => {
                    lex.suffixes.insert(line.into());
                }
                "substantives/family_names.txt" => {
                    lex.family_names.insert(line.into());
                }
                _ => {
                    // Unsectioned plain-text word list defaults to nouns.
                    lex.nouns.insert(line.into());
                }
            }
        }

        lex.typos_by_char_len_desc = raw_typos.into_iter().rev().collect();
        Ok(lex)
    }

    /// Creates an empty [`KoreanLexicon`] ready for caller-supplied nouns.
    #[must_use]
    pub(crate) fn empty() -> Self {
        Self {
            nouns: BTreeSet::new(),
            proper_nouns: BTreeSet::new(),
            verbs: BTreeMap::new(),
            adjectives: BTreeMap::new(),
            adverbs: BTreeSet::new(),
            determiners: BTreeSet::new(),
            exclamations: BTreeSet::new(),
            josa: BTreeSet::new(),
            eomi: BTreeSet::new(),
            pre_eomi: BTreeSet::new(),
            conjunctions: BTreeSet::new(),
            modifiers: BTreeSet::new(),
            verb_prefixes: BTreeSet::new(),
            suffixes: BTreeSet::new(),
            family_names: BTreeSet::new(),
            given_names: BTreeSet::new(),
            full_names: BTreeSet::new(),
            typos_by_char_len_desc: Vec::new(),
            entity_freq_bp: BTreeMap::new(),
        }
    }

    /// Inserts additional user-defined nouns into this lexicon while enforcing `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if total noun count exceeds `limits.max_lexicon_entries`.
    pub(crate) fn extend_nouns<I, S>(&mut self, words: I, limits: &SegmenterLimits) -> Result<()>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        for w in words {
            let trimmed = w.as_ref().trim();
            if trimmed.is_empty() {
                continue;
            }
            let next_len = self.nouns.len().saturating_add(1);
            limits.validate_entry_count(next_len)?;
            self.nouns.insert(trimmed.into());
        }
        Ok(())
    }

    /// Looks up conjugated predicate metadata for `pos` (`Verb` or `Adjective`) and `surface`.
    #[must_use]
    pub(crate) fn predicate_info(
        &self,
        pos: OktPos,
        surface: &str,
    ) -> Option<&ConjugatedPredicateInfo> {
        match pos {
            OktPos::Verb => self.verbs.get(surface),
            OktPos::Adjective => self.adjectives.get(surface),
            _ => None,
        }
    }

    /// Returns typo replacement tables grouped by descending typo character length.
    #[must_use]
    pub(crate) fn typos_by_char_len_desc(&self) -> &[(usize, KoreanTypoMap)] {
        &self.typos_by_char_len_desc
    }

    /// Returns `true` if `word` matches `KoreanSubstantive.isName`.
    #[must_use]
    pub(crate) fn is_name(&self, word: &str) -> bool {
        if self.full_names.contains(word) || self.given_names.contains(word) {
            return true;
        }
        let chars: Vec<char> = word.chars().collect();
        match chars.len() {
            3 => {
                let mut fam = [0u8; 4];
                let fam_s = chars[0].encode_utf8(&mut fam);
                if !self.family_names.contains(fam_s) {
                    return false;
                }
                let giv: String = chars[1..3].iter().collect();
                self.given_names.contains(giv.as_str())
            }
            4 => {
                let fam: String = chars[0..2].iter().collect();
                if !self.family_names.contains(fam.as_str()) {
                    return false;
                }
                let giv: String = chars[2..4].iter().collect();
                self.given_names.contains(giv.as_str())
            }
            _ => false,
        }
    }

    /// Returns `true` if `word` matches `KoreanSubstantive.isKoreanNumber`.
    #[must_use]
    pub(crate) fn is_korean_number(word: &str) -> bool {
        if word.is_empty() {
            return false;
        }
        let mut iter = word.chars().peekable();
        while let Some(ch) = iter.next() {
            if iter.peek().is_some() {
                if !NUMBER_CHARS.contains(ch) {
                    return false;
                }
            } else if !NUMBER_LAST_CHARS.contains(ch) {
                return false;
            }
        }
        true
    }

    /// Returns `true` if `word` matches `KoreanSubstantive.isKoreanNameVariation`
    /// (`'ㅇ'`-omitted colloquial name forms such as `"우혀니"` -> `"우현"` / `"우현이"`).
    #[must_use]
    pub(crate) fn is_korean_name_variation(&self, word: &str) -> bool {
        if self.is_name(word) {
            return true;
        }
        let chars: Vec<char> = word.chars().collect();
        if !(3..=5).contains(&chars.len()) {
            return false;
        }
        let mut decomp = Vec::with_capacity(chars.len());
        for &c in &chars {
            let Some(hc) = decompose_hangul(c) else {
                return false;
            };
            decomp.push(hc);
        }
        let last = decomp[decomp.len() - 1];
        if !is_valid_coda_entry(last.onset)
            || last.onset == 'ㅇ'
            || last.vowel != 'ㅣ'
            || last.coda != ' '
        {
            return false;
        }
        let penult = decomp[decomp.len() - 2];
        if penult.coda != ' ' {
            return false;
        }
        let Some(recomposed_penult) = compose_hangul(penult.onset, penult.vowel, last.onset) else {
            return false;
        };
        let mut base: String = chars[..chars.len() - 2].iter().collect();
        base.push(recomposed_penult);
        if self.is_name(&base) {
            return true;
        }
        base.push('이');
        self.is_name(&base)
    }

    /// Returns the entity frequency of `word` in basis points (`0..=10,000`).
    #[must_use]
    pub(crate) fn entity_freq_bp(&self, word: &str) -> u16 {
        self.entity_freq_bp.get(word).copied().unwrap_or(0)
    }
}

const DIRECT_MATCH_POS_ORDER: &[OktPos] = &[
    OktPos::Noun,
    OktPos::Determiner,
    OktPos::Adverb,
    OktPos::Conjunction,
    OktPos::Exclamation,
    OktPos::Josa,
    OktPos::Verb,
    OktPos::Adjective,
    OktPos::Eomi,
    OktPos::PreEomi,
    OktPos::Modifier,
    OktPos::VerbPrefix,
    OktPos::Suffix,
];

impl LatticeCandidateProvider for KoreanLexicon {
    fn contains_pos(&self, pos: OktPos, surface: &str) -> bool {
        match pos {
            OktPos::Noun => self.nouns.contains(surface),
            OktPos::ProperNoun => self.proper_nouns.contains(surface),
            OktPos::Verb => self.verbs.contains_key(surface),
            OktPos::Adjective => self.adjectives.contains_key(surface),
            OktPos::Adverb => self.adverbs.contains(surface),
            OktPos::Determiner => self.determiners.contains(surface),
            OktPos::Exclamation => self.exclamations.contains(surface),
            OktPos::Josa => self.josa.contains(surface),
            OktPos::Eomi => self.eomi.contains(surface),
            OktPos::PreEomi => self.pre_eomi.contains(surface),
            OktPos::Conjunction => self.conjunctions.contains(surface),
            OktPos::Modifier => self.modifiers.contains(surface),
            OktPos::VerbPrefix => self.verb_prefixes.contains(surface),
            OktPos::Suffix => self.suffixes.contains(surface),
            _ => false,
        }
    }

    fn build_token(
        &self,
        surface: &str,
        byte_span: std::ops::Range<usize>,
        char_offset: usize,
        pos: OktPos,
    ) -> ProfileCandidateToken {
        let mut tok = ProfileCandidateToken::new(surface, byte_span, char_offset, pos);
        if pos == OktPos::Noun {
            tok = tok.with_entity_freq_bp(self.entity_freq_bp(surface));
            if !self.nouns.contains(surface) {
                let known_special = self.is_name(surface)
                    || Self::is_korean_number(surface)
                    || self.is_korean_name_variation(surface);
                tok = tok.with_unknown(!known_special);
            }
        }
        tok
    }

    fn direct_matches(&self, chunk: &str, out: &mut Vec<ProfileCandidateToken>) {
        for &pos in DIRECT_MATCH_POS_ORDER {
            if self.contains_pos(pos, chunk) {
                let mut tok = ProfileCandidateToken::new(chunk, 0..chunk.len(), 0, pos);
                if pos == OktPos::Noun {
                    tok = tok.with_entity_freq_bp(self.entity_freq_bp(chunk));
                }
                out.push(tok);
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// `spaCy` `ko` (`MIT`) `STOP_WORDS` (58), `TAG_MAP` (43 + `OktPos`), `ko_like_num`
// ---------------------------------------------------------------------------

/// Canonical 58 unique Korean stop words from `spacy/lang/ko/stop_words.py` (`MIT`).
pub const KO_STOP_WORDS: &[&str] = &[
    "가",
    "같",
    "것",
    "그",
    "그것",
    "그러",
    "그러나",
    "그런",
    "그렇",
    "그리고",
    "나",
    "년",
    "놓",
    "다른",
    "더",
    "데",
    "되",
    "두",
    "들",
    "등",
    "때",
    "때문",
    "또",
    "많",
    "말",
    "말하",
    "못하",
    "받",
    "번",
    "보",
    "살",
    "수",
    "시키",
    "싶",
    "아니",
    "안",
    "않",
    "알",
    "어떤",
    "어떻",
    "없",
    "오",
    "원",
    "위하",
    "이",
    "이렇",
    "일",
    "있",
    "잘",
    "점",
    "좀",
    "좋",
    "주",
    "지",
    "크",
    "하",
    "하나",
    "한",
];

/// Canonical 43 Sejong / `mecab-ko-dic` fine-grained POS tag mappings from `spacy/lang/ko/tag_map.py` (`MIT`).
pub const KO_TAG_MAP: &[(&str, Pos)] = &[
    ("EC", Pos::X),
    ("EF", Pos::X),
    ("EP", Pos::X),
    ("ETM", Pos::X),
    ("ETN", Pos::X),
    ("IC", Pos::Intj),
    ("JC", Pos::Conj),
    ("JKB", Pos::Adp),
    ("JKC", Pos::Adp),
    ("JKG", Pos::Adp),
    ("JKO", Pos::Adp),
    ("JKQ", Pos::Adp),
    ("JKS", Pos::Adp),
    ("JKV", Pos::Adp),
    ("JX", Pos::Adp),
    ("MAG", Pos::Adv),
    ("MAJ", Pos::Conj),
    ("MM", Pos::Det),
    ("NNB", Pos::Noun),
    ("NNBC", Pos::Noun),
    ("NNG", Pos::Noun),
    ("NNP", Pos::Propn),
    ("NP", Pos::Pron),
    ("NR", Pos::Num),
    ("SC", Pos::Punct),
    ("SE", Pos::Punct),
    ("SF", Pos::Punct),
    ("SH", Pos::X),
    ("SL", Pos::X),
    ("SN", Pos::Num),
    ("SSC", Pos::Punct),
    ("SSO", Pos::Punct),
    ("SY", Pos::Sym),
    ("VA", Pos::Adj),
    ("VCN", Pos::Adj),
    ("VCP", Pos::Adp),
    ("VV", Pos::Verb),
    ("VX", Pos::Aux),
    ("XPN", Pos::X),
    ("XR", Pos::X),
    ("XSA", Pos::X),
    ("XSN", Pos::X),
    ("XSV", Pos::X),
];

/// Maps a Korean fine-grained POS tag (either a Sejong / `mecab-ko-dic` tag including `+`
/// compound tags such as `"VV+EC"` or an `Open Korean Text` `KoreanPos` name) to its Universal
/// Dependencies [`Pos`], defaulting to [`Pos::X`] for unmapped tags.
#[must_use]
pub fn ko_tag_to_pos(tag: &str) -> Pos {
    let first = tag.split('+').next().unwrap_or(tag).trim();
    if let Ok(idx) = KO_TAG_MAP.binary_search_by_key(&first, |&(k, _)| k) {
        return KO_TAG_MAP[idx].1;
    }
    match first {
        "Noun" => Pos::Noun,
        "ProperNoun" => Pos::Propn,
        "Verb" => Pos::Verb,
        "Adjective" => Pos::Adj,
        "Adverb" => Pos::Adv,
        "Determiner" => Pos::Det,
        "Exclamation" => Pos::Intj,
        "Josa" => Pos::Adp,
        "Conjunction" => Pos::Conj,
        "Number" => Pos::Num,
        "Punctuation" => Pos::Punct,
        "CashTag" => Pos::Sym,
        "Space" => Pos::Space,
        _ => Pos::X,
    }
}

pub(crate) const fn okt_pos_tag_str(pos: OktPos) -> &'static str {
    match pos {
        OktPos::Noun => "Noun",
        OktPos::ProperNoun => "ProperNoun",
        OktPos::Verb => "Verb",
        OktPos::Adjective => "Adjective",
        OktPos::Adverb => "Adverb",
        OktPos::Determiner => "Determiner",
        OktPos::Exclamation => "Exclamation",
        OktPos::Josa => "Josa",
        OktPos::Eomi => "Eomi",
        OktPos::PreEomi => "PreEomi",
        OktPos::Conjunction => "Conjunction",
        OktPos::Modifier => "Modifier",
        OktPos::VerbPrefix => "VerbPrefix",
        OktPos::Suffix => "Suffix",
        OktPos::Unknown => "Unknown",
        OktPos::Korean => "Korean",
        OktPos::Foreign => "Foreign",
        OktPos::Number => "Number",
        OktPos::KoreanParticle => "KoreanParticle",
        OktPos::Alpha => "Alpha",
        OktPos::Punctuation => "Punctuation",
        OktPos::Hashtag => "Hashtag",
        OktPos::ScreenName => "ScreenName",
        OktPos::Email => "Email",
        OktPos::Url => "URL",
        OktPos::CashTag => "CashTag",
        OktPos::Space => "Space",
        OktPos::Others => "Others",
    }
}

const SPACY_KO_NUM_WORDS: &[&str] = &[
    "공", "구", "넷", "다섯", "둘", "만", "마흔", "백", "백만", "백억", "사", "삼", "서른", "셋",
    "쉰", "스물", "십", "십만", "십억", "아홉", "아흔", "여덟", "여든", "여섯", "열", "영", "예순",
    "오", "육", "이", "일", "일곱", "일억", "일흔", "천", "천만", "칠", "팔", "하나",
];

const NATIVE_KO_TENS: &[&str] = &[
    "열", "스물", "스무", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔",
];

const NATIVE_KO_UNITS: &[&str] = &[
    "하나", "한", "둘", "두", "셋", "세", "넷", "네", "다섯", "여섯", "일곱", "여덟", "아홉",
];

const fn is_sino_korean_num_char(ch: char) -> bool {
    matches!(
        ch,
        '영' | '공'
            | '일'
            | '이'
            | '삼'
            | '사'
            | '오'
            | '육'
            | '륙'
            | '칠'
            | '팔'
            | '구'
            | '십'
            | '백'
            | '천'
            | '만'
            | '억'
            | '조'
    )
}

const fn is_sino_scale_char(ch: char) -> bool {
    matches!(ch, '십' | '백' | '천' | '만' | '억' | '조')
}

const fn is_hanja_num_char(ch: char) -> bool {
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
            | '萬'
            | '億'
            | '兆'
            | '壹'
            | '貳'
            | '參'
            | '肆'
            | '伍'
            | '陸'
            | '柒'
            | '捌'
            | '玖'
            | '拾'
    )
}

fn is_formatted_ascii_digits(s: &str) -> bool {
    let mut saw_digit = false;
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            saw_digit = true;
        } else if !matches!(ch, ',' | '.') {
            return false;
        }
    }
    saw_digit
}

fn is_native_korean_numeral(s: &str) -> bool {
    if NATIVE_KO_UNITS.contains(&s) || NATIVE_KO_TENS.contains(&s) {
        return true;
    }
    for &ten in NATIVE_KO_TENS {
        if let Some(rem) = s.strip_prefix(ten)
            && !rem.is_empty()
            && NATIVE_KO_UNITS.contains(&rem)
        {
            return true;
        }
    }
    false
}

/// Evaluates `LIKE_NUM` for Korean tokens, covering signed/formatted numbers, fractions,
/// `spaCy` Korean `_num_words` (39 entries), compound native/Sino-Korean numerals, mixed
/// digit-scale numerals (`"3억"`, `"100만"`), and Hanja numerals without single-character
/// substring false positives (`"이유"`, `"일요일"`).
#[must_use]
pub fn ko_like_num(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let body = trimmed
        .strip_prefix(['+', '-', '±', '~'])
        .unwrap_or(trimmed);
    if body.is_empty() {
        return false;
    }

    if is_formatted_ascii_digits(body) {
        return true;
    }

    if let Some((num, denom)) = body.split_once('/')
        && !denom.contains('/')
        && is_formatted_ascii_digits(num)
        && is_formatted_ascii_digits(denom)
    {
        return true;
    }

    if SPACY_KO_NUM_WORDS.binary_search(&body).is_ok() || is_native_korean_numeral(body) {
        return true;
    }

    if body.chars().all(is_sino_korean_num_char) || body.chars().all(is_hanja_num_char) {
        return true;
    }

    // Mixed Arabic digits + Sino-Korean scale suffix (e.g. "3억", "3천만", "100만").
    let first_non_digit = body
        .char_indices()
        .find(|&(_, ch)| !ch.is_ascii_digit() && !matches!(ch, ',' | '.'))
        .map(|(idx, _)| idx);
    if let Some(split_idx) = first_non_digit
        && split_idx > 0
        && is_formatted_ascii_digits(&body[..split_idx])
        && body[split_idx..].chars().all(is_sino_scale_char)
    {
        return true;
    }

    false
}
