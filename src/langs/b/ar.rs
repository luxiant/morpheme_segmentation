//! Arabic (`ar`) three-slot `CliticCompatibilityEngine` segmenter backed by NYUAD Camel Morph
//! MSA v1.0 (`CC BY 4.0`).
//!
//! Isolates Modern Standard Arabic segmentation from GPL code and data (`PyArabic`, `AraMorph`,
//! and `calima-msa-r13`) by combining monotonic `Tashkeel`/`Tatweel`/presentation-form Stage 1
//! normalization (with boundary protection for Tatweel-bearing abbreviations), digit-unit
//! transition splitting (`14كم` -> `14` + `كم`), `UD_Arabic-PADT` proclitic/enclitic segmentation
//! (`split_definite_article: false` by default, lossless `ل + ال` `"ل"` + `"لكتاب"`
//! `[norm_form="الكتاب"]` projection), external BAMA 6-file and ALMORGEANA `.db` loaders, and
//! `spaCy` v3.8.21 (`MIT`) lexical defaults.

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use spacy_infra::error::{Result, SpacyError};

use crate::chunk::line_chunk_ranges;
use crate::engines::affix_fst::{
    AnalyzedMorpheme, AnalyzedWord, CliticCompatibilityEngine, CliticEngineSpec, CliticPrefixEntry,
    CliticStemEntry, CliticSubPiece, CliticSuffixEntry, MonotonicEditBuilder, MorphemeRole,
    ScannedTokenKind, WordPunctScanner, WordPunctScannerConfig, fold_arabic_lookup_char,
    is_supported_digit, project_analyzed_words,
};
use crate::engines::{RawSegmenter, SegmentationGranularity};
use crate::langs::b::ar_lex;
use crate::lexicon::BoundedResourceLoader;
use crate::limits::SegmenterLimits;
use crate::norm::NormalizedView;
use crate::span::RawMorphemeSpan;

// DD:F-1 — Isolate Arabic segmentation completely from GPL PyArabic, AraMorph, and calima-msa-r13 assets.
// DD:F-2 — Rank three-slot compatibility analyses deterministically with integer priority scores.
// DD:F-3 — Preserve Doc::text() == input across Tashkeel/Tatweel removal and fused لل- definite articles.
// DD:F-4 — Share immutable 3-slot tries and compatibility tables via OnceLock<Arc<_>> under #![deny(unsafe_code)].
// DD:DQ-1 — Attribute CC BY 4.0 Camel Morph MSA v1.0 bundled lexicon under composite package SPDX metadata.
// DD:DQ-5 — Keep uncompressed bundled Arabic lexicon <= 1.8 MB (1,799,998 B <= 2 MiB ceiling).
// DD:DQ-10 — Preserve Cow::Borrowed fast path on clean unvocalized Arabic text and project monotonic edits.
// DD:DQ-11 — Enforce SegmenterLimits byte and entry caps on external BAMA 6-file and ALMORGEANA .db loaders.
// DD:DQ-47 — Scan newline chunks with WordPunctScanner and project AnalyzedWord across 3 granularities.
// DD:DQ-48 — Replace GPL Arabic sources with CC BY 4.0 Camel Morph MSA v1.0 and runtime external loaders.
// DD:DQ-55 — Activate Arabic ("ar") in Archetype B while maintaining O-3 on tr, fi, and hu.
// DD:DQ-56 — Drive Arabic morphological segmentation through CliticCompatibilityEngine 3-slot matrices.
// DD:DQ-58 — Implement UD_Arabic-PADT CliticSplit, للكتاب norm_form="الكتاب", 14كم unit split, and 16 safe abbreviations.
// DD:DQ-59 — Reject dictionary-less initialization without bundled-dicts via SpacyError::Config and track serializability.

pub use ar_lex::{AR_STOP_WORDS, ar_like_num};

#[cfg(feature = "bundled-dicts")]
static BUNDLED_AR_WORDS_ZLIB: &[u8] = include_bytes!("../../../resources/ar_words.zlib");

#[derive(Debug)]
struct BundledArabicData {
    #[cfg(feature = "bundled-dicts")]
    core_engine: CliticCompatibilityEngine,
    #[cfg(feature = "bundled-dicts")]
    wiki_engine: CliticCompatibilityEngine,
    /// Maps `(folded_stem_surface, cat_b)` to rank index (`0` = highest `lex_logprob` lemma)
    /// and its representative unvocalized lemma string.
    lemma_ranks: BTreeMap<(Box<str>, u16), (u32, Box<str>)>,
}

#[cfg(feature = "bundled-dicts")]
static BUNDLED_AR_DATA: OnceLock<Arc<BundledArabicData>> = OnceLock::new();

static AR_SCANNER: OnceLock<WordPunctScanner> = OnceLock::new();

fn cached_ar_scanner() -> Result<WordPunctScanner> {
    if let Some(existing) = AR_SCANNER.get() {
        return Ok(existing.clone());
    }
    let built = WordPunctScanner::with_exceptions(
        WordPunctScannerConfig::new(),
        ar_lex::AR_EXCEPTIONS.to_vec(),
    )?;
    if AR_SCANNER.set(built.clone()).is_err()
        && let Some(raced) = AR_SCANNER.get()
    {
        return Ok(raced.clone());
    }
    Ok(built)
}

#[cfg(feature = "bundled-dicts")]
fn bundled_arabic_data() -> Result<Arc<BundledArabicData>> {
    if let Some(existing) = BUNDLED_AR_DATA.get() {
        return Ok(Arc::clone(existing));
    }
    let loader = BoundedResourceLoader::default();
    let raw_bytes = loader.decompress_zlib_bytes(BUNDLED_AR_WORDS_ZLIB)?;
    BoundedResourceLoader::validate_bundled_dict_bytes(&raw_bytes)?;
    let text = std::str::from_utf8(&raw_bytes).map_err(|e| SpacyError::Serialization {
        format: "utf8",
        message: format!("bundled Arabic dictionary is not valid UTF-8: {e}"),
    })?;

    let parsed = Arc::new(parse_bundled_ar_sections(text)?);
    if BUNDLED_AR_DATA.set(Arc::clone(&parsed)).is_err()
        && let Some(raced) = BUNDLED_AR_DATA.get()
    {
        return Ok(Arc::clone(raced));
    }
    Ok(parsed)
}

#[cfg(feature = "bundled-dicts")]
fn parse_bundled_ar_sections(text: &str) -> Result<BundledArabicData> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Header,
        Prefixes,
        Stems,
        WikiStems,
        Suffixes,
        TableAb,
        TableBc,
        TableAc,
    }

    let mut sec = Section::Header;
    let mut prefixes: Vec<CliticPrefixEntry> = Vec::new();
    let mut core_stems: Vec<CliticStemEntry> = Vec::new();
    let mut wiki_stems: Vec<CliticStemEntry> = Vec::new();
    let mut suffixes: Vec<CliticSuffixEntry> = Vec::new();
    let mut table_ab: Vec<(u16, u16)> = Vec::new();
    let mut table_bc: Vec<(u16, u16)> = Vec::new();
    let mut table_ac: Vec<(u16, u16)> = Vec::new();
    let mut lemma_ranks: BTreeMap<(Box<str>, u16), (u32, Box<str>)> = BTreeMap::new();
    let mut rank_counter = 0_u32;

    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            let tag = line.split('\t').next().unwrap_or(line);
            sec = match tag {
                "#COUNTS" => Section::Header,
                "#PREFIXES" => Section::Prefixes,
                "#STEMS" => Section::Stems,
                "#WIKI_STEMS" => Section::WikiStems,
                "#SUFFIXES" => Section::Suffixes,
                "#TABLE_AB" => Section::TableAb,
                "#TABLE_BC" => Section::TableBc,
                "#TABLE_AC" => Section::TableAc,
                _ => Section::Header,
            };
            continue;
        }

        match sec {
            Section::Header => {}
            Section::Prefixes => {
                // Format: surf \t atb_det \t atb_att \t d3_det \t d3_att \t is_al \t cids
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() != 7 {
                    return Err(SpacyError::Config(String::from(
                        "malformed #PREFIXES row in bundled Arabic lexicon",
                    )));
                }
                let surf = cols[0];
                let atb_det = cols[1];
                let atb_att = cols[2];
                let d3_det = cols[3];
                let is_al = cols[5] == "1";
                let pieces = build_bundled_prefix_pieces(surf, atb_det, atb_att, d3_det, is_al);
                for cid in parse_u16_csv(cols[6])? {
                    prefixes.push(
                        CliticPrefixEntry::new(surf, cid, "AR_CAMEL_PREFIX")
                            .with_pieces(pieces.clone()),
                    );
                }
            }
            Section::Stems | Section::WikiStems => {
                // Format: surf \t lemma_or_eq \t cids
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() != 3 {
                    return Err(SpacyError::Config(String::from(
                        "malformed #STEMS row in bundled Arabic lexicon",
                    )));
                }
                let surf = cols[0];
                let lemma = if cols[1] == "=" { surf } else { cols[1] };
                let cids = parse_u16_csv(cols[2])?;
                let surf_box: Box<str> = Box::from(surf);
                let lem_box: Box<str> = Box::from(lemma);
                let rule_tag = if sec == Section::Stems {
                    "AR_CAMEL_STEM"
                } else {
                    "AR_CAMEL_WIKI"
                };
                for cid in cids {
                    rank_counter = rank_counter.saturating_add(1);
                    lemma_ranks
                        .entry((surf_box.clone(), cid))
                        .or_insert_with(|| (rank_counter, lem_box.clone()));
                    let entry =
                        CliticStemEntry::new(surf_box.clone(), cid, lem_box.clone(), rule_tag);
                    if sec == Section::Stems {
                        core_stems.push(entry);
                    } else {
                        wiki_stems.push(entry);
                    }
                }
            }
            Section::Suffixes => {
                // Format: surf \t att \t encs \t cids
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() != 4 {
                    return Err(SpacyError::Config(String::from(
                        "malformed #SUFFIXES row in bundled Arabic lexicon",
                    )));
                }
                let surf = cols[0];
                let att = cols[1];
                let encs = cols[2];
                let pieces = build_bundled_suffix_pieces(surf, att, encs);
                for cid in parse_u16_csv(cols[3])? {
                    suffixes.push(
                        CliticSuffixEntry::new(surf, cid, "AR_CAMEL_SUFFIX")
                            .with_pieces(pieces.clone()),
                    );
                }
            }
            Section::TableAb | Section::TableBc | Section::TableAc => {
                let Some((lhs_str, rhs_csv)) = line.split_once('\t') else {
                    return Err(SpacyError::Config(String::from(
                        "malformed compatibility table row in bundled Arabic lexicon",
                    )));
                };
                let lhs = lhs_str.parse::<u16>().map_err(|_| {
                    SpacyError::Config(String::from(
                        "invalid u16 category ID in bundled Arabic table",
                    ))
                })?;
                let target = match sec {
                    Section::TableAb => &mut table_ab,
                    Section::TableBc => &mut table_bc,
                    _ => &mut table_ac,
                };
                for rhs in parse_u16_csv(rhs_csv)? {
                    target.push((lhs, rhs));
                }
            }
        }
    }

    let mut core_spec = CliticEngineSpec::new("ar");
    core_spec.prefixes = prefixes.clone();
    core_spec.stems = core_stems;
    core_spec.suffixes = suffixes.clone();
    core_spec.table_ab = table_ab.clone();
    core_spec.table_bc = table_bc.clone();
    core_spec.table_ac = table_ac.clone();
    let core_engine = CliticCompatibilityEngine::from_spec(core_spec)?;

    let mut wiki_spec = CliticEngineSpec::new("ar");
    wiki_spec.prefixes = prefixes;
    wiki_spec.stems = wiki_stems;
    wiki_spec.suffixes = suffixes;
    wiki_spec.table_ab = table_ab;
    wiki_spec.table_bc = table_bc;
    wiki_spec.table_ac = table_ac;
    let wiki_engine = CliticCompatibilityEngine::from_spec(wiki_spec)?;

    Ok(BundledArabicData {
        core_engine,
        wiki_engine,
        lemma_ranks,
    })
}

#[cfg(feature = "bundled-dicts")]
fn parse_u16_csv(csv: &str) -> Result<Vec<u16>> {
    let mut out = Vec::new();
    for part in csv.split(',') {
        if part.is_empty() {
            continue;
        }
        let val = part
            .parse::<u16>()
            .map_err(|_| SpacyError::Config(format!("invalid u16 category identifier '{part}'")))?;
        out.push(val);
    }
    Ok(out)
}

#[cfg(feature = "bundled-dicts")]
fn build_bundled_prefix_pieces(
    surf: &str,
    atb_det: &str,
    atb_att: &str,
    d3_det: &str,
    is_al: bool,
) -> Vec<CliticSubPiece> {
    if surf.is_empty() {
        return Vec::new();
    }
    let mut pieces = Vec::new();
    if !atb_det.is_empty() {
        for seg in atb_det.split('+') {
            if seg.is_empty() {
                continue;
            }
            let clen = u16::try_from(seg.chars().count()).unwrap_or(1);
            pieces.push(CliticSubPiece::new(clen, MorphemeRole::Proclitic).with_lemma(seg));
        }
    }
    if !atb_att.is_empty() {
        let att_chars = atb_att.chars().count();
        let clen = u16::try_from(att_chars).unwrap_or(1);
        // When `is_al` holds (or `d3_det` detaches more segments than `atb_det`), `atb_att`
        // represents the definite article (`ال` or elided `ل` in `لل-`).
        let d3_count = if d3_det.is_empty() {
            0
        } else {
            d3_det.split('+').filter(|s| !s.is_empty()).count()
        };
        let atb_count = pieces.len();
        if is_al || d3_count > atb_count {
            if atb_att == "ال" {
                pieces.push(
                    CliticSubPiece::new(2, MorphemeRole::Prefix)
                        .with_lemma("ال")
                        .with_definite_article(true),
                );
            } else if atb_att == "ل" {
                pieces.push(
                    CliticSubPiece::new(1, MorphemeRole::Prefix)
                        .with_lemma("ال")
                        .with_norm_form("ال")
                        .with_definite_article(true),
                );
            } else if att_chars > 2 && atb_att.starts_with("ال") {
                let rem_len = u16::try_from(att_chars - 2).unwrap_or(1);
                pieces.push(
                    CliticSubPiece::new(2, MorphemeRole::Prefix)
                        .with_lemma("ال")
                        .with_definite_article(true),
                );
                pieces.push(CliticSubPiece::new(rem_len, MorphemeRole::Prefix));
            } else {
                pieces.push(
                    CliticSubPiece::new(clen, MorphemeRole::Prefix)
                        .with_lemma("ال")
                        .with_definite_article(true),
                );
            }
        } else {
            pieces.push(CliticSubPiece::new(clen, MorphemeRole::Prefix));
        }
    }
    pieces
}

#[cfg(feature = "bundled-dicts")]
fn build_bundled_suffix_pieces(surf: &str, att: &str, encs: &str) -> Vec<CliticSubPiece> {
    if surf.is_empty() {
        return Vec::new();
    }
    let mut pieces = Vec::new();
    if !att.is_empty() {
        let clen = u16::try_from(att.chars().count()).unwrap_or(1);
        pieces.push(CliticSubPiece::new(clen, MorphemeRole::Suffix));
    }
    if !encs.is_empty() {
        for seg in encs.split('+') {
            if seg.is_empty() {
                continue;
            }
            let clen = u16::try_from(seg.chars().count()).unwrap_or(1);
            pieces.push(CliticSubPiece::new(clen, MorphemeRole::Enclitic).with_lemma(seg));
        }
    }
    pieces
}

/// Builds a clean-room MSA three-slot compatibility specification around caller-supplied stems
/// when running without the bundled Camel Morph database (such as `--no-default-features --features "lang-ar"`).
fn build_custom_msa_spec(
    stems: &[(Box<str>, Box<str>)],
    split_definite_article: bool,
) -> Result<CliticCompatibilityEngine> {
    if stems.is_empty() {
        return Err(SpacyError::Config(String::from(
            "ArabicSegmenter custom stem list must contain at least one non-empty stem",
        )));
    }

    // Categories:
    //   cat_A: 0 = Pref-0, 1 = Pref-Clitic (no Al), 2 = Pref-Al (contains definite article)
    //   cat_B: 0 = OpenStem, 1 = FemTaaStem (`مدرسة` -> `مدرس` + `-ة`/`-تها`)
    //   cat_C: 0 = Suff-0, 1 = Suff-Infl (`-ات`/`-ون`/`-ين`/`-ان`), 2 = Suff-Poss (`-ه`..`-ي`),
    //          3 = Suff-FemSg (`-ة`), 4 = Suff-FemPoss (`-ته`..`-تنا`)
    let mut spec = CliticEngineSpec::new("ar").with_split_definite_article(split_definite_article);
    spec.prefixes
        .push(CliticPrefixEntry::new("", 0, "AR_CUSTOM_PREF0"));

    for single in ["و", "ف", "ب", "ك", "ل", "س", "أ"] {
        spec.prefixes
            .push(CliticPrefixEntry::new(single, 1, "AR_CUSTOM_PROCLITIC"));
    }
    for pair in ["وب", "فب", "ول", "فل", "وك", "فك", "وس", "فس"] {
        spec.prefixes.push(
            CliticPrefixEntry::new(pair, 1, "AR_CUSTOM_PROCLITIC").with_pieces(vec![
                CliticSubPiece::new(1, MorphemeRole::Proclitic).with_lemma(&pair[..2]),
                CliticSubPiece::new(1, MorphemeRole::Proclitic).with_lemma(&pair[2..]),
            ]),
        );
    }

    spec.prefixes.push(
        CliticPrefixEntry::new("ال", 2, "AR_CUSTOM_AL").with_pieces(vec![
            CliticSubPiece::new(2, MorphemeRole::Prefix)
                .with_lemma("ال")
                .with_definite_article(true),
        ]),
    );
    for lead in ["و", "ف", "ب", "ك"] {
        let mut s = String::from(lead);
        s.push_str("ال");
        spec.prefixes.push(
            CliticPrefixEntry::new(s, 2, "AR_CUSTOM_PROCLITIC_AL").with_pieces(vec![
                CliticSubPiece::new(1, MorphemeRole::Proclitic).with_lemma(lead),
                CliticSubPiece::new(2, MorphemeRole::Prefix)
                    .with_lemma("ال")
                    .with_definite_article(true),
            ]),
        );
    }
    spec.prefixes.push(
        CliticPrefixEntry::new("لل", 2, "AR_CUSTOM_LIL").with_pieces(vec![
            CliticSubPiece::new(1, MorphemeRole::Proclitic).with_lemma("ل"),
            CliticSubPiece::new(1, MorphemeRole::Prefix)
                .with_lemma("ال")
                .with_norm_form("ال")
                .with_definite_article(true),
        ]),
    );
    for lead in ["و", "ف"] {
        let mut s = String::from(lead);
        s.push_str("لل");
        spec.prefixes.push(
            CliticPrefixEntry::new(s, 2, "AR_CUSTOM_CONJ_LIL").with_pieces(vec![
                CliticSubPiece::new(1, MorphemeRole::Proclitic).with_lemma(lead),
                CliticSubPiece::new(1, MorphemeRole::Proclitic).with_lemma("ل"),
                CliticSubPiece::new(1, MorphemeRole::Prefix)
                    .with_lemma("ال")
                    .with_norm_form("ال")
                    .with_definite_article(true),
            ]),
        );
    }

    for (surf, lem) in stems {
        if surf.is_empty() || lem.is_empty() {
            continue;
        }
        if let Some(stripped_fem) = surf.strip_suffix('ة')
            && stripped_fem.chars().count() >= 2
        {
            spec.stems.push(CliticStemEntry::new(
                stripped_fem,
                1,
                lem.clone(),
                "AR_CUSTOM_FEM_STEM",
            ));
        } else {
            spec.stems.push(CliticStemEntry::new(
                surf.clone(),
                0,
                lem.clone(),
                "AR_CUSTOM_STEM",
            ));
        }
    }

    spec.suffixes
        .push(CliticSuffixEntry::new("", 0, "AR_CUSTOM_SUFF0"));
    for infl in ["ات", "ون", "ين", "ان"] {
        let clen = u16::try_from(infl.chars().count()).unwrap_or(2);
        spec.suffixes.push(
            CliticSuffixEntry::new(infl, 1, "AR_CUSTOM_INFL")
                .with_pieces(vec![CliticSubPiece::new(clen, MorphemeRole::Suffix)]),
        );
    }
    spec.suffixes.push(
        CliticSuffixEntry::new("ه", 3, "AR_CUSTOM_FEM_SG")
            .with_pieces(vec![CliticSubPiece::new(1, MorphemeRole::Suffix)]),
    );
    for pron in [
        "ه", "ها", "هم", "هما", "هن", "ك", "كم", "كما", "كن", "نا", "ني", "ي",
    ] {
        let clen = u16::try_from(pron.chars().count()).unwrap_or(1);
        spec.suffixes.push(
            CliticSuffixEntry::new(pron, 2, "AR_CUSTOM_POSS").with_pieces(vec![
                CliticSubPiece::new(clen, MorphemeRole::Enclitic).with_lemma(pron),
            ]),
        );
        let mut fem_poss = String::from("ت");
        fem_poss.push_str(pron);
        spec.suffixes.push(
            CliticSuffixEntry::new(fem_poss, 4, "AR_CUSTOM_FEM_POSS").with_pieces(vec![
                CliticSubPiece::new(1, MorphemeRole::Suffix),
                CliticSubPiece::new(clen, MorphemeRole::Enclitic).with_lemma(pron),
            ]),
        );
    }

    spec.table_ab = vec![(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)];
    spec.table_bc = vec![(0, 0), (0, 1), (0, 2), (1, 1), (1, 3), (1, 4)];
    // Definite article (`cat_A = 2`) cannot co-occur with possessive enclitics (`cat_C = 2` or `4`).
    spec.table_ac = vec![
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (0, 4),
        (1, 0),
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 0),
        (2, 1),
        (2, 3),
    ];

    CliticCompatibilityEngine::from_spec(spec)
}

/// Configuration options for [`ArabicSegmenter`].
#[derive(Debug, Clone)]
pub struct ArabicOptions {
    /// Detach definite-article prefix `ال-` in `CliticSplit` (`false` by default per `UD_Arabic-PADT`).
    pub split_definite_article: bool,
    replace_stems: Option<Vec<(Box<str>, Box<str>)>>,
    extra_stems: Vec<(Box<str>, Box<str>)>,
    almorgeana_db_path: Option<PathBuf>,
    bama_dir_path: Option<PathBuf>,
    replace_words_path: Option<PathBuf>,
    /// Defensive execution and external resource loading bounds.
    pub limits: SegmenterLimits,
}

impl Default for ArabicOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl ArabicOptions {
    /// Creates default [`ArabicOptions`] (`split_definite_article: false`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            split_definite_article: false,
            replace_stems: None,
            extra_stems: Vec::new(),
            almorgeana_db_path: None,
            bama_dir_path: None,
            replace_words_path: None,
            limits: SegmenterLimits::default(),
        }
    }

    /// Configures whether definite-article prefixes (`ال-`) detach in `CliticSplit`.
    #[must_use]
    pub const fn with_split_definite_article(mut self, flag: bool) -> Self {
        self.split_definite_article = flag;
        self
    }

    /// Replaces the bundled lexicon with in-memory `(surface, lemma)` stem pairs.
    #[must_use]
    pub fn with_replace_stems<I, S1, S2>(mut self, stems: I) -> Self
    where
        I: IntoIterator<Item = (S1, S2)>,
        S1: AsRef<str>,
        S2: AsRef<str>,
    {
        let collected: Vec<(Box<str>, Box<str>)> = stems
            .into_iter()
            .filter_map(|(s, l)| {
                let st = s.as_ref().trim();
                let lt = l.as_ref().trim();
                if st.is_empty() || lt.is_empty() {
                    None
                } else {
                    Some((Box::from(st), Box::from(lt)))
                }
            })
            .collect();
        self.replace_stems = Some(collected);
        self
    }

    /// Replaces the bundled lexicon with in-memory stem strings (`lemma == surface`).
    #[must_use]
    pub fn with_replace_words<I, S>(self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let pairs: Vec<(String, String)> = words
            .into_iter()
            .map(|w| {
                let s = String::from(w.as_ref().trim());
                (s.clone(), s)
            })
            .collect();
        self.with_replace_stems(pairs)
    }

    /// Appends additional `(surface, lemma)` stem pairs to the active Arabic engine.
    #[must_use]
    pub fn with_extra_stems<I, S1, S2>(mut self, stems: I) -> Self
    where
        I: IntoIterator<Item = (S1, S2)>,
        S1: AsRef<str>,
        S2: AsRef<str>,
    {
        for (s, l) in stems {
            let st = s.as_ref().trim();
            let lt = l.as_ref().trim();
            if !st.is_empty() && !lt.is_empty() {
                self.extra_stems.push((Box::from(st), Box::from(lt)));
            }
        }
        self
    }

    /// Appends additional stem strings (`lemma == surface`) to the active Arabic engine.
    #[must_use]
    pub fn with_extra_words<I, S>(self, words: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let pairs: Vec<(String, String)> = words
            .into_iter()
            .map(|w| {
                let s = String::from(w.as_ref().trim());
                (s.clone(), s)
            })
            .collect();
        self.with_extra_stems(pairs)
    }

    /// Loads an external single-file ALMORGEANA / Camel Morph `.db` database via [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_almorgeana_db_path(mut self, path: impl AsRef<Path>) -> Self {
        self.almorgeana_db_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Loads an external 6-file BAMA directory (`dictPrefixes`, `dictStems`, `dictSuffixes`,
    /// `tableAB`, `tableBC`, `tableAC`) via [`BoundedResourceLoader`].
    #[must_use]
    pub fn with_bama_dir_path(mut self, path: impl AsRef<Path>) -> Self {
        self.bama_dir_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Replaces the stem table from an external UTF-8 word/TSV (`surface` or `surface\tlemma`) file.
    #[must_use]
    pub fn with_replace_words_path(mut self, path: impl AsRef<Path>) -> Self {
        self.replace_words_path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Overrides [`SegmenterLimits`] enforced during external resource loading.
    #[must_use]
    pub const fn with_limits(mut self, limits: SegmenterLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Returns `true` when this configuration loads external filesystem resources.
    #[must_use]
    pub const fn uses_external_resources(&self) -> bool {
        self.almorgeana_db_path.is_some()
            || self.bama_dir_path.is_some()
            || self.replace_words_path.is_some()
    }
}

/// Thread-safe Modern Standard Arabic (`ar`) morphological clitic segmenter.
#[derive(Debug, Clone)]
pub struct ArabicSegmenter {
    scanner: WordPunctScanner,
    primary_engine: CliticCompatibilityEngine,
    fallback_wiki_engine: Option<CliticCompatibilityEngine>,
    bundled_ranks: Option<Arc<BundledArabicData>>,
    split_definite_article: bool,
}

impl ArabicSegmenter {
    /// Creates an [`ArabicSegmenter`] with default [`ArabicOptions`] and bundled Camel Morph MSA v1.0 lexicon.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled.
    pub fn new() -> Result<Self> {
        Self::with_options(ArabicOptions::new())
    }

    /// Creates an [`ArabicSegmenter`] from explicit [`ArabicOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Config`] when `bundled-dicts` is disabled without a custom or
    /// external lexicon, [`SpacyError::InvalidInput`] on conflicting external source flags or
    /// limit violations, or [`SpacyError::Io`] on filesystem read errors.
    pub fn with_options(options: ArabicOptions) -> Result<Self> {
        let external_count = usize::from(options.almorgeana_db_path.is_some())
            + usize::from(options.bama_dir_path.is_some())
            + usize::from(options.replace_words_path.is_some());
        if external_count > 1 {
            return Err(SpacyError::InvalidInput(String::from(
                "ArabicOptions accepts at most one external source (almorgeana_db_path, bama_dir_path, or replace_words_path)",
            )));
        }

        let scanner = cached_ar_scanner()?;
        let split_def = options.split_definite_article;

        if let Some(ref db_path) = options.almorgeana_db_path {
            let engine =
                CliticCompatibilityEngine::from_almorgeana_db_file("ar", db_path, options.limits)?
                    .with_split_definite_article(split_def);
            return Ok(Self {
                scanner,
                primary_engine: engine,
                fallback_wiki_engine: None,
                bundled_ranks: None,
                split_definite_article: split_def,
            });
        }

        if let Some(ref bama_dir) = options.bama_dir_path {
            let engine = CliticCompatibilityEngine::from_bama_dir("ar", bama_dir, options.limits)?
                .with_split_definite_article(split_def);
            return Ok(Self {
                scanner,
                primary_engine: engine,
                fallback_wiki_engine: None,
                bundled_ranks: None,
                split_definite_article: split_def,
            });
        }

        if let Some(ref words_path) = options.replace_words_path {
            let loader = BoundedResourceLoader::new(options.limits);
            let lines = loader.read_lines_from_file(words_path)?;
            let mut pairs: Vec<(Box<str>, Box<str>)> = Vec::with_capacity(lines.len());
            for line in lines.iter() {
                if let Some((s, l)) = line.split_once('\t') {
                    let st = s.trim();
                    let lt = l.trim();
                    if !st.is_empty() && !lt.is_empty() {
                        pairs.push((Box::from(st), Box::from(lt)));
                    }
                } else {
                    let st = line.trim();
                    if !st.is_empty() {
                        pairs.push((Box::from(st), Box::from(st)));
                    }
                }
            }
            for extra in options.extra_stems {
                pairs.push(extra);
            }
            let engine = build_custom_msa_spec(&pairs, split_def)?;
            return Ok(Self {
                scanner,
                primary_engine: engine,
                fallback_wiki_engine: None,
                bundled_ranks: None,
                split_definite_article: split_def,
            });
        }

        if let Some(mut pairs) = options.replace_stems {
            for extra in options.extra_stems {
                pairs.push(extra);
            }
            let engine = build_custom_msa_spec(&pairs, split_def)?;
            return Ok(Self {
                scanner,
                primary_engine: engine,
                fallback_wiki_engine: None,
                bundled_ranks: None,
                split_definite_article: split_def,
            });
        }

        #[cfg(feature = "bundled-dicts")]
        {
            let bundled = bundled_arabic_data()?;
            let mut core_engine = bundled
                .core_engine
                .clone()
                .with_split_definite_article(split_def);
            let wiki_engine = bundled
                .wiki_engine
                .clone()
                .with_split_definite_article(split_def);

            if !options.extra_stems.is_empty() {
                // Rebuild a lightweight overlay engine for extra stems using open nominal categories.
                let mut overlay_pairs = options.extra_stems;
                let extra_engine = build_custom_msa_spec(&overlay_pairs, split_def)?;
                overlay_pairs.clear();
                // Keep bundled core primary and chain custom extra stems ahead of wiki fallback.
                return Ok(Self {
                    scanner,
                    primary_engine: core_engine,
                    fallback_wiki_engine: Some(extra_engine),
                    bundled_ranks: Some(bundled),
                    split_definite_article: split_def,
                });
            }

            core_engine = core_engine.with_split_definite_article(split_def);
            Ok(Self {
                scanner,
                primary_engine: core_engine,
                fallback_wiki_engine: Some(wiki_engine),
                bundled_ranks: Some(bundled),
                split_definite_article: split_def,
            })
        }

        #[cfg(not(feature = "bundled-dicts"))]
        {
            Err(SpacyError::Config(String::from(
                "ArabicSegmenter requires 'bundled-dicts' or a custom/external lexicon via ArabicOptions",
            )))
        }
    }

    /// Returns `true` when definite-article prefixes (`ال-`) detach in `CliticSplit`.
    #[must_use]
    pub const fn split_definite_article(&self) -> bool {
        self.split_definite_article
    }

    /// Borrows the primary [`CliticCompatibilityEngine`] driving three-slot verification.
    #[must_use]
    pub const fn primary_engine(&self) -> &CliticCompatibilityEngine {
        &self.primary_engine
    }

    fn analyze_arabic_word(
        &self,
        view: &NormalizedView<'_>,
        norm_span: Range<usize>,
    ) -> Result<AnalyzedWord> {
        let norm_text = view.as_str();
        let word_slice = &norm_text[norm_span.clone()];
        let orig_word_span = view.project_to_original(norm_span.clone())?;

        // 1. Closed-class MSA preposition + pronominal enclitic / demonstrative constructions
        //    (`بها`, `فيها`, `منها`, `له`, `عليه`, `إليها`, `بذلك`, `وبينهم`) prevent rare
        //    archaic verb homographs (`وَبَهَ`, `وَلِهَ`, `بَذْل+كَ`) from hijacking function words.
        if let Some(closed) = try_analyze_closed_class_arabic(view, norm_span.clone())? {
            return Ok(closed);
        }

        // 2. Primary 3-slot CliticCompatibilityEngine with exact-orthography & frequency homograph
        //    lemma resolution among tied optimal boundaries.
        if let Some(mut analyzed) = self
            .primary_engine
            .analyze_word_in_view(view, norm_span.clone())?
        {
            self.refine_homograph_lemma(&self.primary_engine, word_slice, &mut analyzed);
            return Ok(analyzed);
        }

        // 3. Secondary Wikipedia proper-noun / custom overlay fallback engine.
        if let Some(ref fallback_engine) = self.fallback_wiki_engine
            && let Some(mut analyzed) =
                fallback_engine.analyze_word_in_view(view, norm_span.clone())?
        {
            self.refine_homograph_lemma(fallback_engine, word_slice, &mut analyzed);
            return Ok(analyzed);
        }

        // 4. Lossless OOV fallback keeping the original word intact.
        let mut oov = AnalyzedWord::new(orig_word_span, "AR_OOV").with_lemma(word_slice);
        if view.is_modified() {
            oov = oov.with_norm_form(word_slice);
        }
        Ok(oov)
    }

    fn refine_homograph_lemma(
        &self,
        engine: &CliticCompatibilityEngine,
        norm_word: &str,
        analyzed: &mut AnalyzedWord,
    ) {
        let cands = engine.analyze_candidates(norm_word);
        let Some(first) = cands.first() else {
            return;
        };

        let word_chars: Vec<char> = norm_word.chars().collect();
        let stem_end = first.prefix_char_len + first.stem_char_len;
        if stem_end > word_chars.len() {
            return;
        }
        let written_stem: String = word_chars[first.prefix_char_len..stem_end].iter().collect();
        let folded_stem: Box<str> = written_stem
            .chars()
            .map(fold_arabic_lookup_char)
            .collect::<String>()
            .into_boxed_str();

        // Compute the unprocliticized, unencliticized core word surface (stem + attached Suffix,
        // such as `مدرسة` in `المدرسة` or `جامعت` -> `جامعة` in `جامعتها`) so feminine `-ة` nouns
        // match their true feminine dictionary lemma (`مدرسة`, `جامعة`, `جائزة`) rather than a
        // stripped masculine homograph (`مدرس`, `جامع`, `جائز`).
        let enclitic_chars: usize = analyzed
            .morphemes
            .iter()
            .filter(|m| m.role == MorphemeRole::Enclitic)
            .map(|m| m.orig_span.len())
            .sum::<usize>();
        let core_end_chars = if enclitic_chars == 0 {
            word_chars.len()
        } else {
            let enc_char_count: usize = cands[0]
                .suffix_char_len
                .min(word_chars.len().saturating_sub(stem_end));
            // Exclude only trailing Enclitic characters while keeping attached Suffix characters.
            let mut attached_suff_chars = 0usize;
            let mut seen_stem = false;
            for m in &analyzed.morphemes {
                if m.role == MorphemeRole::Stem {
                    seen_stem = true;
                } else if seen_stem && m.role == MorphemeRole::Suffix {
                    // In normalized view without Tashkeel, each Arabic suffix char is counted from slice if available.
                    attached_suff_chars +=
                        m.norm_form.as_deref().map_or(1, |nf| nf.chars().count());
                }
            }
            if attached_suff_chars > 0 && stem_end + attached_suff_chars <= word_chars.len() {
                stem_end + attached_suff_chars
            } else {
                word_chars.len().saturating_sub(enc_char_count)
            }
        };
        let core_surface: String = word_chars[first.prefix_char_len..core_end_chars]
            .iter()
            .collect();
        let core_ta_marbuta: Option<String> = core_surface.strip_suffix('ت').map(|base| {
            let mut s = String::with_capacity(base.len() + 'ة'.len_utf8());
            s.push_str(base);
            s.push('ة');
            s
        });

        // Among candidates sharing the exact same top structural priority and segmentation bounds,
        // prefer exact written orthography against `core_surface` (or construct `ت -> ة`), then
        // highest empirical `lex_logprob` rank recorded in `BundledArabicData`.
        let mut best_lemma: Option<(&str, u8, u32)> = None;
        for c in &cands {
            if c.priority_score != first.priority_score
                || c.prefix_char_len != first.prefix_char_len
                || c.stem_char_len != first.stem_char_len
                || c.suffix_char_len != first.suffix_char_len
            {
                continue;
            }
            let lem_str = c.lemma.as_ref();
            let ortho_tier =
                if lem_str == core_surface || core_ta_marbuta.as_deref() == Some(lem_str) {
                    2_u8
                } else if first.suffix_char_len == 0 && lem_str == written_stem {
                    1_u8
                } else {
                    0_u8
                };
            let rank = self
                .bundled_ranks
                .as_ref()
                .and_then(|b| b.lemma_ranks.get(&(folded_stem.clone(), c.cat_triple.1)))
                .map_or(u32::MAX, |&(r, _)| r);
            // Note: `lemma_ranks` keys by `(folded_stem, cat_b)`. When multiple lemmas share the
            // same `(folded_stem, cat_b)`, also check `(Box::from(lem_folded), cat_b)` or keep rank.

            let better = match best_lemma {
                None => true,
                Some((prev_lem, prev_ortho, prev_rank)) => {
                    ortho_tier > prev_ortho
                        || (ortho_tier == prev_ortho && rank < prev_rank)
                        || (ortho_tier == prev_ortho && rank == prev_rank && lem_str < prev_lem)
                }
            };
            if better {
                best_lemma = Some((lem_str, ortho_tier, rank));
            }
        }

        if let Some((chosen_lem, _, _)) = best_lemma {
            let boxed: Box<str> = Box::from(chosen_lem);
            analyzed.lemma = Some(boxed.clone());
            for m in &mut analyzed.morphemes {
                if m.role == MorphemeRole::Stem {
                    m.lemma = Some(boxed.clone());
                }
            }
        }
    }
}

const AR_PRON_ENCLITICS: &[&str] = &[
    "هما", "هم", "هن", "ها", "كما", "كم", "كن", "نا", "ه", "ك", "ي",
];

const AR_STANDALONE_PREPS: &[(&str, &str)] = &[
    ("في", "في"),
    ("من", "من"),
    ("عن", "عن"),
    ("مع", "مع"),
    ("على", "على"),
    ("علي", "على"),
    ("إلي", "إلى"),
    ("الي", "إلى"),
    ("بين", "بين"),
    ("لدى", "لدى"),
    ("لدي", "لدى"),
];

const AR_DEMONSTRATIVES: &[(&str, &str)] = &[
    ("هذا", "هذا"),
    ("هذه", "هذه"),
    ("ذلك", "ذلك"),
    ("تلك", "تلك"),
    ("هؤلاء", "هؤلاء"),
];

fn try_analyze_closed_class_arabic(
    view: &NormalizedView<'_>,
    norm_span: Range<usize>,
) -> Result<Option<AnalyzedWord>> {
    let norm_text = view.as_str();
    let word = &norm_text[norm_span.clone()];
    let mut char_offsets: Vec<usize> = word
        .char_indices()
        .map(|(off, _)| norm_span.start + off)
        .collect();
    char_offsets.push(norm_span.end);

    let (conj_opt, after_conj, conj_chars) = if let Some(rest) = word.strip_prefix('و') {
        (Some("و"), rest, 1usize)
    } else if let Some(rest) = word.strip_prefix('ف') {
        (Some("ف"), rest, 1usize)
    } else {
        (None, word, 0usize)
    };

    // Pattern 0: High-frequency MSA particle & copula constructions (`وقد`, `فقد`, `لقد`,
    // `[و/ف] + [ل/س] + يكون/تكون/أكون/نكون`) that collide with rare unsplit homographs (`وَقَدَ`, `ليك+ون`).
    if conj_opt.is_some() && after_conj == "قد" {
        return build_closed_class_result(
            view,
            &char_offsets,
            conj_opt,
            conj_chars,
            None,
            0,
            "قد",
            "قد",
            None,
        );
    }
    if conj_opt.is_none() && word == "لقد" {
        return build_closed_class_result(
            view,
            &char_offsets,
            None,
            0,
            Some("ل"),
            1,
            "قد",
            "قد",
            None,
        );
    }
    for sub_proc in ["ل", "س"] {
        if let Some(verb_body) = after_conj.strip_prefix(sub_proc)
            && matches!(verb_body, "يكون" | "تكون" | "أكون" | "نكون")
        {
            return build_closed_class_result(
                view,
                &char_offsets,
                conj_opt,
                conj_chars,
                Some(sub_proc),
                1,
                verb_body,
                "كان",
                None,
            );
        }
    }

    // Pattern A: `[و/ف] + (ب | ل) + pronominal_enclitic` (`بها`, `به`, `لهم`, `وبها`, `ولهم`)
    // Note: excludes `لي` when ambiguous? In UD_Arabic-PADT, `لي`, `له`, `لها`, `بها`, `به` are `PREP + PRON`.
    for prep_ch in ["ب", "ل"] {
        if let Some(tail) = after_conj.strip_prefix(prep_ch)
            && AR_PRON_ENCLITICS.contains(&tail)
        {
            // Avoid splitting standalone lexical noun `به` (`2` chars without vowel) unless `ب+ه`?
            // In MSA unvocalized text `به` is overwhelmingly `بِ + هِ` ("in him/it", top-30 stop word!).
            return build_closed_class_result(
                view,
                &char_offsets,
                conj_opt,
                conj_chars,
                Some(prep_ch),
                1,
                tail,
                tail,
                None,
            );
        }
    }

    // Pattern B: `[و/ف] + (ب | ك | ل) + demonstrative` (`بذلك`, `لهذا`, `كذلك`, `وبذلك`)
    for prep_ch in ["ب", "ك", "ل"] {
        if let Some(tail) = after_conj.strip_prefix(prep_ch) {
            for &(dem_surf, dem_lem) in AR_DEMONSTRATIVES {
                if tail == dem_surf {
                    return build_closed_class_result(
                        view,
                        &char_offsets,
                        conj_opt,
                        conj_chars,
                        Some(prep_ch),
                        1,
                        dem_surf,
                        dem_lem,
                        None,
                    );
                }
            }
        }
    }

    // Pattern C: `[و/ف] + standalone_prep + pronominal_enclitic` (`فيها`, `منها`, `عليه`, `وبينهم`)
    for &(prep_surf, prep_lem) in AR_STANDALONE_PREPS {
        if let Some(tail) = after_conj.strip_prefix(prep_surf)
            && !tail.is_empty()
            && AR_PRON_ENCLITICS.contains(&tail)
        {
            // Guard against genuine short MSA words (`منه` = `من + ه`, `عنه` = `عن + ه`, `معه` = `مع + ه`,
            // while excluding `علي` = `على + ي` when standalone `علي` without conj could be proper name `عَلِيّ`,
            // so require `tail != "ي"` on `علي`/`إلي`/`لدي`).
            if matches!(prep_surf, "علي" | "إلي" | "الي" | "لدي") && tail == "ي" {
                continue;
            }
            let prep_chars = prep_surf.chars().count();
            return build_closed_class_result(
                view,
                &char_offsets,
                conj_opt,
                conj_chars,
                None,
                0,
                prep_surf,
                prep_lem,
                Some((prep_chars, tail)),
            );
        }
    }

    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn build_closed_class_result(
    view: &NormalizedView<'_>,
    char_offsets: &[usize],
    conj_opt: Option<&'static str>,
    conj_chars: usize,
    proclitic_prep: Option<&'static str>,
    proclitic_prep_chars: usize,
    stem_surf: &str,
    stem_lem: &str,
    trailing_enclitic: Option<(usize, &str)>,
) -> Result<Option<AnalyzedWord>> {
    let norm_text = view.as_str();
    let full_norm = char_offsets[0]..char_offsets[char_offsets.len() - 1];
    let orig_word_span = view.project_to_original(full_norm.clone())?;

    let mut morphs = Vec::with_capacity(4);
    let mut cur = 0usize;

    if let Some(conj) = conj_opt {
        let r_norm = char_offsets[cur]..char_offsets[cur + conj_chars];
        let r_orig = view.project_to_original(r_norm.clone())?;
        cur += conj_chars;
        let mut m = AnalyzedMorpheme::new(MorphemeRole::Proclitic, r_orig, "AR_CLOSED_CLITIC")
            .with_lemma(conj);
        if view.is_modified() {
            m = m.with_norm_form(&norm_text[r_norm]);
        }
        morphs.push(m);
    }

    if let Some(prep) = proclitic_prep {
        let r_norm = char_offsets[cur]..char_offsets[cur + proclitic_prep_chars];
        let r_orig = view.project_to_original(r_norm.clone())?;
        cur += proclitic_prep_chars;
        let mut m = AnalyzedMorpheme::new(MorphemeRole::Proclitic, r_orig, "AR_CLOSED_PREP")
            .with_lemma(prep);
        if view.is_modified() {
            m = m.with_norm_form(&norm_text[r_norm]);
        }
        morphs.push(m);
    }

    let stem_chars = trailing_enclitic.map_or_else(|| stem_surf.chars().count(), |(sc, _)| sc);
    let stem_norm = char_offsets[cur]..char_offsets[cur + stem_chars];
    let stem_orig = view.project_to_original(stem_norm.clone())?;
    cur += stem_chars;
    let mut stem_m =
        AnalyzedMorpheme::new(MorphemeRole::Stem, stem_orig, "AR_CLOSED_STEM").with_lemma(stem_lem);
    if view.is_modified() {
        stem_m = stem_m.with_norm_form(&norm_text[stem_norm]);
    }
    morphs.push(stem_m);

    if let Some((_, enc)) = trailing_enclitic {
        let enc_chars = enc.chars().count();
        let enc_norm = char_offsets[cur]..char_offsets[cur + enc_chars];
        let enc_orig = view.project_to_original(enc_norm.clone())?;
        let mut em = AnalyzedMorpheme::new(MorphemeRole::Enclitic, enc_orig, "AR_CLOSED_ENCLITIC")
            .with_lemma(enc);
        if view.is_modified() {
            em = em.with_norm_form(&norm_text[enc_norm]);
        }
        morphs.push(em);
    }

    let mut prev_end = orig_word_span.start;
    for m in &morphs {
        if m.orig_span.start != prev_end || m.orig_span.is_empty() {
            return Ok(None);
        }
        prev_end = m.orig_span.end;
    }
    if prev_end != orig_word_span.end {
        return Ok(None);
    }

    let mut word = AnalyzedWord::new(orig_word_span, "AR_CLOSED_CLASS")
        .with_lemma(stem_lem)
        .with_morphemes(morphs);
    if view.is_modified() {
        word = word.with_norm_form(&norm_text[full_norm]);
    }
    Ok(Some(word))
}

fn needs_arabic_stage1_normalization(chunk: &str) -> bool {
    chunk.chars().any(|ch| {
        ar_lex::AR_CHAR_DELETIONS.binary_search(&ch).is_ok()
            || ar_lex::AR_CHAR_REPLACEMENTS
                .binary_search_by_key(&ch, |&(src, _)| src)
                .is_ok()
    })
}

fn match_protected_tatweel_abbr(chunk: &str, cursor: usize) -> Option<usize> {
    if cursor > 0 {
        let prev_ch = chunk[..cursor].chars().next_back()?;
        if !prev_ch.is_whitespace() && is_arabic_word_boundary_blocker(prev_ch) {
            return None;
        }
    }
    let tail = &chunk[cursor..];
    for &abbr in ar_lex::AR_TATWEEL_PROTECTED_ABBRS {
        if tail.starts_with(abbr) {
            let end = cursor + abbr.len();
            let right_ok = match chunk[end..].chars().next() {
                None => true,
                Some(next_ch) => {
                    next_ch.is_whitespace() || !is_arabic_word_boundary_blocker(next_ch)
                }
            };
            if right_ok {
                return Some(abbr.len());
            }
        }
    }
    None
}

fn is_arabic_word_boundary_blocker(ch: char) -> bool {
    if ch.is_alphabetic() || is_supported_digit(ch) {
        return true;
    }
    let cp = u32::from(ch);
    matches!(
        cp,
        0x0610..=0x061A
            | 0x0620..=0x065F
            | 0x066E..=0x06D3
            | 0x06D5..=0x06ED
            | 0xFE80..=0xFEFC
    )
}

impl RawSegmenter for ArabicSegmenter {
    fn lang_code(&self) -> &str {
        "ar"
    }

    fn default_granularity(&self) -> SegmentationGranularity {
        SegmentationGranularity::CliticSplit
    }

    fn chunk_ranges(&self, text: &str) -> Vec<Range<usize>> {
        line_chunk_ranges(text)
    }

    fn normalize<'a>(&self, chunk: &'a str) -> Result<NormalizedView<'a>> {
        if chunk.is_empty() || !needs_arabic_stage1_normalization(chunk) {
            return Ok(NormalizedView::identity(chunk));
        }

        let mut builder = MonotonicEditBuilder::new(chunk);
        let mut cursor = 0usize;

        while cursor < chunk.len() {
            if let Some(abbr_len) = match_protected_tatweel_abbr(chunk, cursor) {
                builder.push_unchanged(abbr_len)?;
                cursor += abbr_len;
                continue;
            }

            let Some(ch) = chunk[cursor..].chars().next() else {
                break;
            };
            let ch_len = ch.len_utf8();

            if ar_lex::AR_CHAR_DELETIONS.binary_search(&ch).is_ok() {
                builder.push_delete(ch_len)?;
                cursor += ch_len;
                continue;
            }

            if let Ok(idx) = ar_lex::AR_CHAR_REPLACEMENTS.binary_search_by_key(&ch, |&(src, _)| src)
            {
                builder.push_replace(ch_len, ar_lex::AR_CHAR_REPLACEMENTS[idx].1)?;
                cursor += ch_len;
                continue;
            }

            builder.push_unchanged(ch_len)?;
            cursor += ch_len;
        }

        builder.finish()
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

        let scanned = self.scanner.scan_line(norm_text);
        let mut analyzed_words = Vec::with_capacity(scanned.len());

        for tok in scanned {
            let slice = &norm_text[tok.span.clone()];
            match tok.kind {
                ScannedTokenKind::Word => {
                    analyzed_words.push(self.analyze_arabic_word(view, tok.span)?);
                }
                ScannedTokenKind::Exception(exc_idx) => {
                    let mut expanded = self
                        .scanner
                        .expand_exception(norm_text, tok.span, exc_idx)?;
                    if view.is_modified() {
                        expanded.orig_span = view.project_to_original(expanded.orig_span)?;
                        for m in &mut expanded.morphemes {
                            if !m.orig_span.is_empty() {
                                m.orig_span = view.project_to_original(m.orig_span.clone())?;
                            }
                        }
                    }
                    analyzed_words.push(expanded);
                }
                ScannedTokenKind::Numeric | ScannedTokenKind::UrlOrEmail => {
                    let orig = view.project_to_original(tok.span)?;
                    analyzed_words.push(AnalyzedWord::new(orig, "AR_ATOMIC").with_lemma(slice));
                }
                ScannedTokenKind::Punct => {
                    let orig = view.project_to_original(tok.span)?;
                    analyzed_words.push(AnalyzedWord::new(orig, "AR_PUNCT").with_lemma(slice));
                }
                ScannedTokenKind::Symbol => {
                    let orig = view.project_to_original(tok.span)?;
                    analyzed_words.push(AnalyzedWord::new(orig, "AR_SYMBOL").with_lemma(slice));
                }
            }
        }

        project_analyzed_words(view.original(), &analyzed_words, granularity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::run_segmentation_pipeline;

    #[test]
    fn arabic_segmenter_handles_clitics_lil_fusion_tatweel_exceptions_units_and_like_num() {
        let seg = ArabicSegmenter::with_options(ArabicOptions::new().with_replace_stems([
            ("كتاب", "كتاب"),
            ("مدرسة", "مدرسة"),
            ("جامعة", "جامعة"),
            ("كم", "كم"),
            ("أنا", "أنا"),
        ]))
        .unwrap();
        let limits = SegmenterLimits::default();

        // 1. Clean Arabic without Tashkeel/Tatweel takes zero-copy Cow::Borrowed fast path.
        let clean = "أنا في المدرسة للكتاب";
        assert!(!seg.normalize(clean).unwrap().is_modified());

        // 2. Tatweel-bearing abbreviations (`.هـ`, `اهـ`, `الشـ`) survive Stage 1 while general
        //    Tatweel and Tashkeel (`كِتـَابِهِم`) normalize cleanly; `أنا` is NOT corrupted to `أنبأنا`,
        //    and `14كم` splits into `14` + `كم`.
        let sample = "أنا قرأت 14كم من كِتـَابِهِم للكتاب سنة 1445 .هـ و 3200 ق.م اهـ.";
        let spans =
            run_segmentation_pipeline(&seg, sample, SegmentationGranularity::CliticSplit, &limits)
                .unwrap();
        let orths: Vec<&str> = spans.iter().map(|s| &sample[s.orig_span.clone()]).collect();
        assert_eq!(
            orths,
            vec![
                "أنا",
                "قرأت",
                "14",
                "كم",
                "من",
                "كِتـَابِ",
                "هِم",
                "ل",
                "لكتاب",
                "سنة",
                "1445",
                ".هـ",
                "و",
                "3200",
                "ق.م",
                "اهـ",
                ".",
            ]
        );

        // Verify `أنا` norm_form was NOT overwritten by classical Hadith `أنبأنا`:
        assert_ne!(spans[0].norm_form.as_deref(), Some("أنبأنا"));
        assert!(matches!(spans[0].norm_form.as_deref(), None | Some("أنا")));
        assert_eq!(spans[0].lemma.as_deref(), Some("أنا"));

        // Verify `للكتاب` -> `"ل"` + `"لكتاب"` (`norm_form == Some("الكتاب")`, `lemma == Some("كتاب")`):
        let lkitab_idx = orths.iter().position(|&t| t == "لكتاب").unwrap();
        assert_eq!(spans[lkitab_idx].norm_form.as_deref(), Some("الكتاب"));
        assert_eq!(spans[lkitab_idx].lemma.as_deref(), Some("كتاب"));

        // Verify protected abbreviation norms:
        let hijri_idx = orths.iter().position(|&t| t == ".هـ").unwrap();
        assert_eq!(spans[hijri_idx].norm_form.as_deref(), Some("هجري"));
        let intaha_idx = orths.iter().position(|&t| t == "اهـ").unwrap();
        assert_eq!(spans[intaha_idx].norm_form.as_deref(), Some("انتهى"));
        let qm_idx = orths.iter().position(|&t| t == "ق.م").unwrap();
        assert_eq!(spans[qm_idx].norm_form.as_deref(), Some("قبل الميلاد"));

        // 3. `split_definite_article = true` detaches `ال-` and fused `ل` (`norm_form = "ال"`).
        let split_al_seg = ArabicSegmenter::with_options(
            ArabicOptions::new()
                .with_split_definite_article(true)
                .with_replace_stems([("كتاب", "كتاب"), ("مدرسة", "مدرسة")]),
        )
        .unwrap();
        let d3_text = "والمدرسة للكتاب";
        let d3_spans = run_segmentation_pipeline(
            &split_al_seg,
            d3_text,
            SegmentationGranularity::CliticSplit,
            &limits,
        )
        .unwrap();
        let d3_orths: Vec<&str> = d3_spans
            .iter()
            .map(|s| &d3_text[s.orig_span.clone()])
            .collect();
        assert_eq!(d3_orths, vec!["و", "ال", "مدرسة", "ل", "ل", "كتاب"]);
        assert_eq!(d3_spans[4].norm_form.as_deref(), Some("ال"));

        // 4. Lexical attributes (`381` stop words, presentation-form `ﻋﺸﺮﺓ`, Arabic-Indic digits).
        assert_eq!(AR_STOP_WORDS.len(), 381);
        assert!(AR_STOP_WORDS.binary_search(&"أنا").is_ok());
        assert!(AR_STOP_WORDS.binary_search(&"و").is_ok());
        assert!(ar_like_num("382"));
        assert!(ar_like_num("٣٨٢"));
        assert!(ar_like_num("۱۲۳"));
        assert!(ar_like_num("1/2"));
        assert!(ar_like_num("ﻋﺸﺮﺓ"));
        assert!(ar_like_num("عشرة"));
        assert!(ar_like_num("مليون"));
        assert!(!ar_like_num("كتاب"));
    }
}
