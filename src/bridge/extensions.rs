//! Custom `Token._.morphemes` extension registration and typed [`MorphemeRecord`] conversion.
//!
//! Registers the `"morphemes"` token extension on an explicit [`Vocab`] without global mutable
//! singletons and converts sub-word morpheme records losslessly to and from [`ExtValue`] so no
//! external `serde` dependency is required in the public API.

use std::collections::BTreeMap;
use std::ops::Range;

#[cfg(feature = "archetype-a")]
use spacy_core::Pos;
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::token::Token;
use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec};
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};

#[cfg(feature = "archetype-a")]
use crate::engines::rule_pack::MorphParadigmAnalyzer;

// DD:DQ-8 — Store sub-word morpheme sequences on Token._.morphemes across WordWithMorph and CliticSplit modes.
// DD:DQ-14 — Register Token._.morphemes on Vocab and propagate E090 when force == false collides.
// DD:DQ-28 — Project deterministic MorphParadigmAnalyzer candidates onto Token._.morphemes.
// DD:DQ-89 — Project top-ranked HindiMorphAnalyzer lemma and UD Morphology features onto Doc tokens alongside Token._.morphemes.
// DD:DQ-104 — Share top-ranked lemma and UD Morphology projection across Archetype A low-resource Indic paradigm analyzers.

/// Canonical `Token` custom extension attribute name (`Token._.morphemes`).
pub const MORPHEMES_EXTENSION_NAME: &str = "morphemes";

/// Structured sub-word morpheme annotation stored inside `Token._.morphemes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MorphemeRecord {
    /// Verbatim or segmented morpheme surface string.
    pub surface: String,
    /// Optional base lemma of this morpheme.
    pub lemma: Option<String>,
    /// Optional canonical Universal Dependencies part-of-speech tag name (`"NOUN"`, `"VERB"`, etc.).
    pub upos: Option<String>,
    /// Deterministically sorted morphological feature pairs.
    pub feats: BTreeMap<String, String>,
    /// Half-open UTF-8 byte range (`start..end`) in the owning `Doc::text`.
    pub byte_span: Range<usize>,
    /// Diagnostic rule or lexicon identifier that produced this morpheme.
    pub rule_tag: String,
}

impl MorphemeRecord {
    /// Converts this [`MorphemeRecord`] into a deterministic [`ExtValue::Map`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if either byte offset exceeds `i64::MAX`.
    pub fn to_ext_value(&self) -> Result<ExtValue> {
        let start_i64 = i64::try_from(self.byte_span.start).map_err(|_| {
            SpacyError::InvalidInput(String::from("morpheme start byte offset exceeds i64::MAX"))
        })?;
        let end_i64 = i64::try_from(self.byte_span.end).map_err(|_| {
            SpacyError::InvalidInput(String::from("morpheme end byte offset exceeds i64::MAX"))
        })?;

        let mut feats_map = BTreeMap::new();
        for (k, v) in &self.feats {
            feats_map.insert(k.clone(), ExtValue::String(v.clone()));
        }

        let mut map = BTreeMap::new();
        map.insert(
            String::from("surface"),
            ExtValue::String(self.surface.clone()),
        );
        map.insert(
            String::from("lemma"),
            match &self.lemma {
                Some(s) => ExtValue::String(s.clone()),
                None => ExtValue::Null,
            },
        );
        map.insert(
            String::from("upos"),
            match &self.upos {
                Some(s) => ExtValue::String(s.clone()),
                None => ExtValue::Null,
            },
        );
        map.insert(String::from("feats"), ExtValue::Map(feats_map));
        map.insert(String::from("start_byte"), ExtValue::Int(start_i64));
        map.insert(String::from("end_byte"), ExtValue::Int(end_i64));
        map.insert(
            String::from("rule_tag"),
            ExtValue::String(self.rule_tag.clone()),
        );
        Ok(ExtValue::Map(map))
    }

    /// Reconstructs a [`MorphemeRecord`] from an [`ExtValue::Map`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `value` is not a map or if any required field is
    /// missing, negative, or has an unexpected [`ExtValue`] variant.
    pub fn from_ext_value(value: &ExtValue) -> Result<Self> {
        let ExtValue::Map(map) = value else {
            return Err(SpacyError::InvalidInput(String::from(
                "expected ExtValue::Map for MorphemeRecord",
            )));
        };

        let surface = expect_string_field(map, "surface")?;
        let lemma = expect_optional_string_field(map, "lemma")?;
        let upos = expect_optional_string_field(map, "upos")?;
        let rule_tag = expect_string_field(map, "rule_tag")?;
        let start = expect_usize_field(map, "start_byte")?;
        let end = expect_usize_field(map, "end_byte")?;
        if start > end {
            return Err(SpacyError::InvalidInput(format!(
                "invalid MorphemeRecord byte_span ({start}..{end})"
            )));
        }

        let feats = match map.get("feats") {
            Some(ExtValue::Map(raw_feats)) => {
                let mut out = BTreeMap::new();
                for (k, v) in raw_feats {
                    let ExtValue::String(val_str) = v else {
                        return Err(SpacyError::InvalidInput(format!(
                            "expected string value for MorphemeRecord feat '{k}'"
                        )));
                    };
                    out.insert(k.clone(), val_str.clone());
                }
                out
            }
            _ => {
                return Err(SpacyError::InvalidInput(String::from(
                    "expected ExtValue::Map for MorphemeRecord field 'feats'",
                )));
            }
        };

        Ok(Self {
            surface,
            lemma,
            upos,
            feats,
            byte_span: start..end,
            rule_tag,
        })
    }
}

fn expect_string_field(map: &BTreeMap<String, ExtValue>, key: &str) -> Result<String> {
    match map.get(key) {
        Some(ExtValue::String(s)) => Ok(s.clone()),
        _ => Err(SpacyError::InvalidInput(format!(
            "expected ExtValue::String for MorphemeRecord field '{key}'"
        ))),
    }
}

fn expect_optional_string_field(
    map: &BTreeMap<String, ExtValue>,
    key: &str,
) -> Result<Option<String>> {
    match map.get(key) {
        None | Some(ExtValue::Null) => Ok(None),
        Some(ExtValue::String(s)) => Ok(Some(s.clone())),
        _ => Err(SpacyError::InvalidInput(format!(
            "expected ExtValue::String or Null for MorphemeRecord field '{key}'"
        ))),
    }
}

fn expect_usize_field(map: &BTreeMap<String, ExtValue>, key: &str) -> Result<usize> {
    match map.get(key) {
        Some(ExtValue::Int(n)) if *n >= 0 => usize::try_from(*n).map_err(|_| {
            SpacyError::InvalidInput(format!(
                "MorphemeRecord field '{key}' ({n}) exceeds platform usize"
            ))
        }),
        _ => Err(SpacyError::InvalidInput(format!(
            "expected non-negative ExtValue::Int for MorphemeRecord field '{key}'"
        ))),
    }
}

/// Encodes a slice of [`MorphemeRecord`] items into an [`ExtValue::Array`].
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if any record's byte span exceeds `i64::MAX`.
pub fn morphemes_to_ext_value(records: &[MorphemeRecord]) -> Result<ExtValue> {
    let mut items = Vec::with_capacity(records.len());
    for rec in records {
        items.push(rec.to_ext_value()?);
    }
    Ok(ExtValue::Array(items))
}

/// Decodes an [`ExtValue::Array`] stored under `Token._.morphemes` back into [`MorphemeRecord`] items.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `value` is not an array or if any element is malformed.
pub fn morphemes_from_ext_value(value: &ExtValue) -> Result<Vec<MorphemeRecord>> {
    let ExtValue::Array(items) = value else {
        return Err(SpacyError::InvalidInput(String::from(
            "expected ExtValue::Array for Token._.morphemes",
        )));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(MorphemeRecord::from_ext_value(item)?);
    }
    Ok(out)
}

/// Registers the `Token._.morphemes` custom extension attribute (defaulting to an empty list) on `vocab`.
///
/// # Errors
///
/// Returns [`SpacyError::Domain`] (`E090`) if `"morphemes"` is already registered on `Token`
/// in `vocab` and `force` is `false`.
///
/// # Examples
///
/// ```rust
/// use spacy_core::Vocab;
/// use morpheme_segmentation::bridge::register_morpheme_extensions;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let vocab = Vocab::new();
/// register_morpheme_extensions(&vocab, false)?;
/// assert_eq!(
///     register_morpheme_extensions(&vocab, false).unwrap_err().code(),
///     Some("E090")
/// );
/// register_morpheme_extensions(&vocab, true)?;
/// # Ok(())
/// # }
/// ```
pub fn register_morpheme_extensions(vocab: &Vocab, force: bool) -> Result<()> {
    Token::set_extension(
        vocab,
        MORPHEMES_EXTENSION_NAME,
        ExtensionSpec::default_value(ExtValue::Array(Vec::new())),
        force,
    )
}

/// Writes `records` into `Token._.morphemes` for the token at `token_index` in `doc`.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `token_index >= doc.len()`, or [`SpacyError::Domain`]
/// (`E047`) if [`register_morpheme_extensions`] was not called on `doc.vocab()`.
pub fn set_token_morphemes(
    doc: &mut Doc,
    token_index: usize,
    records: &[MorphemeRecord],
) -> Result<()> {
    let payload = morphemes_to_ext_value(records)?;
    let doc_len = doc.len();
    let mut tok = doc.token_mut(token_index).ok_or_else(|| {
        SpacyError::InvalidInput(format!(
            "token index {token_index} is out of bounds for Doc of length {doc_len}"
        ))
    })?;
    tok.ext_mut().set(MORPHEMES_EXTENSION_NAME, payload)
}

/// Reads typed [`MorphemeRecord`] items from `Token._.morphemes` on `token`.
///
/// # Errors
///
/// Returns [`SpacyError::Domain`] (`E046`) if [`register_morpheme_extensions`] was not called on
/// `token.doc().vocab()`, or [`SpacyError::InvalidInput`] if the stored extension value has an
/// incompatible schema.
pub fn get_token_morphemes(token: Token<'_>) -> Result<Vec<MorphemeRecord>> {
    let raw = token.ext().get(MORPHEMES_EXTENSION_NAME)?;
    morphemes_from_ext_value(&raw)
}

/// Projects [`MorphParadigmAnalyzer`] candidates for every non-whitespace token in `doc`
/// onto `Token._.morphemes` in deterministic descending-score order.
///
/// Automatically registers `Token._.morphemes` on `doc.vocab()` if not already present,
/// passes adjacent non-whitespace token surfaces as `(left_context, right_context)`, and
/// breaks candidate score ties deterministically by `(lemma, upos, feats, rule_tag)`.
///
/// # Errors
///
/// Propagates any [`SpacyError`] returned by `analyzer`, extension registration, or [`MorphemeRecord`] encoding.
#[cfg(feature = "archetype-a")]
pub fn annotate_doc_with_paradigm_analyzer(
    doc: &mut Doc,
    analyzer: &dyn MorphParadigmAnalyzer,
) -> Result<()> {
    annotate_doc_paradigm_inner(doc, analyzer, false)
}

#[cfg(feature = "archetype-a")]
pub(crate) fn annotate_doc_with_paradigm_and_top_morph(
    doc: &mut Doc,
    analyzer: &dyn MorphParadigmAnalyzer,
) -> Result<()> {
    annotate_doc_paradigm_inner(doc, analyzer, true)
}

#[cfg(feature = "archetype-a")]
fn annotate_doc_paradigm_inner(
    doc: &mut Doc,
    analyzer: &dyn MorphParadigmAnalyzer,
    project_top_to_token: bool,
) -> Result<()> {
    if !Token::has_extension(doc.vocab(), MORPHEMES_EXTENSION_NAME)? {
        register_morpheme_extensions(doc.vocab(), false)?;
    }

    struct TokenSnapshot {
        surface: String,
        byte_span: Range<usize>,
        is_space: bool,
    }

    let mut snapshots = Vec::with_capacity(doc.len());
    let mut byte_cursor = 0usize;
    for tok in doc.iter() {
        let surface = tok.text();
        let start = byte_cursor;
        let end = start + surface.len();
        byte_cursor += tok.text_with_ws().len();
        snapshots.push(TokenSnapshot {
            surface: String::from(surface),
            byte_span: start..end,
            is_space: tok.is_space(),
        });
    }

    for idx in 0..snapshots.len() {
        if snapshots[idx].is_space {
            set_token_morphemes(doc, idx, &[])?;
            continue;
        }

        let left_context = snapshots[..idx]
            .iter()
            .rev()
            .find(|s| !s.is_space)
            .map(|s| s.surface.as_str());
        let right_context = snapshots[idx + 1..]
            .iter()
            .find(|s| !s.is_space)
            .map(|s| s.surface.as_str());

        let mut candidates =
            analyzer.analyze_token(&snapshots[idx].surface, left_context, right_context)?;
        candidates.sort_by(|a, b| {
            b.score_milli
                .cmp(&a.score_milli)
                .then_with(|| a.lemma.cmp(&b.lemma))
                .then_with(|| {
                    a.upos
                        .map(Pos::as_str)
                        .unwrap_or("")
                        .cmp(b.upos.map(Pos::as_str).unwrap_or(""))
                })
                .then_with(|| a.feats.cmp(&b.feats))
                .then_with(|| a.rule_tag.cmp(b.rule_tag))
        });

        let mut records = Vec::with_capacity(candidates.len());
        for cand in candidates {
            let feats = cand
                .feats
                .into_iter()
                .map(|(k, v)| (String::from(k), String::from(v)))
                .collect();
            records.push(MorphemeRecord {
                surface: snapshots[idx].surface.clone(),
                lemma: Some(String::from(cand.lemma)),
                upos: cand
                    .upos
                    .filter(|&p| p != Pos::NoTag)
                    .map(|p| String::from(p.as_str())),
                feats,
                byte_span: snapshots[idx].byte_span.clone(),
                rule_tag: String::from(cand.rule_tag),
            });
        }

        if project_top_to_token && let Some(top) = records.first() {
            let morph_id = if top.feats.is_empty() {
                None
            } else {
                Some(doc.vocab().morphology().add_map(&top.feats)?)
            };
            if let Some(mut tok) = doc.token_mut(idx) {
                if let Some(ref lemma) = top.lemma {
                    tok.set_lemma_str(lemma)?;
                }
                if let Some(mid) = morph_id {
                    tok.set_morph(mid)?;
                }
            }
        }

        set_token_morphemes(doc, idx, &records)?;
    }

    Ok(())
}

#[cfg(all(test, feature = "archetype-a"))]
mod tests {
    use super::*;
    use crate::engines::rule_pack::MorphParadigmCandidate;
    use std::sync::Arc;

    struct DummyRussianParadigmAnalyzer;

    impl MorphParadigmAnalyzer for DummyRussianParadigmAnalyzer {
        fn lang_code(&self) -> &'static str {
            "ru"
        }

        fn analyze_token(
            &self,
            surface: &str,
            left_context: Option<&str>,
            right_context: Option<&str>,
        ) -> Result<Vec<MorphParadigmCandidate>> {
            match surface {
                "Люди" => Ok(vec![
                    MorphParadigmCandidate::new("человек", Some(Pos::Noun), 1000, "dummy:noun")
                        .with_feat("Case", "Nom")
                        .with_feat("Number", "Plur"),
                ]),
                "стали" => {
                    // Return lower-scored reading first to verify deterministic descending sort,
                    // and boost VERB when followed by an infinitive context ("работать").
                    let verb_score = if right_context == Some("работать") {
                        950
                    } else {
                        500
                    };
                    let noun_score = if left_context == Some("из") {
                        950
                    } else {
                        600
                    };
                    Ok(vec![
                        MorphParadigmCandidate::new(
                            "сталь",
                            Some(Pos::Noun),
                            noun_score,
                            "dummy:homonym_noun",
                        )
                        .with_feat("Case", "Gen")
                        .with_feat("Gender", "Fem"),
                        MorphParadigmCandidate::new(
                            "стать",
                            Some(Pos::Verb),
                            verb_score,
                            "dummy:homonym_verb",
                        )
                        .with_feat("Number", "Plur")
                        .with_feat("Tense", "Past"),
                    ])
                }
                "работать" => Ok(vec![
                    MorphParadigmCandidate::new("работать", Some(Pos::Verb), 1000, "dummy:inf")
                        .with_feat("VerbForm", "Inf"),
                ]),
                _ => Ok(Vec::new()),
            }
        }
    }

    #[test]
    fn dummy_paradigm_analyzer_projects_deterministic_candidates_onto_token_morphemes() {
        let vocab = Arc::new(Vocab::new());
        // Include double space to verify Pos::Space tokens are skipped in left/right context.
        let mut doc = Doc::from_words(
            vocab,
            &["Люди", " ", "стали", "работать"],
            Some(&[true, false, true, false]),
        )
        .unwrap();
        assert_eq!(doc.text(), "Люди  стали работать");

        let analyzer = DummyRussianParadigmAnalyzer;
        assert_eq!(analyzer.lang_code(), "ru");
        annotate_doc_with_paradigm_analyzer(&mut doc, &analyzer).unwrap();

        let m0 = get_token_morphemes(doc.get(0).unwrap()).unwrap();
        assert_eq!(m0.len(), 1);
        assert_eq!(m0[0].lemma.as_deref(), Some("человек"));
        assert_eq!(m0[0].upos.as_deref(), Some("NOUN"));
        assert_eq!(&doc.text()[m0[0].byte_span.clone()], "Люди");

        // Space token receives empty morphemes list.
        let m_space = get_token_morphemes(doc.get(1).unwrap()).unwrap();
        assert!(m_space.is_empty());

        // "стали" sees right_context == Some("работать") across preceding space token, ranking VERB (950) > NOUN (600).
        let m2 = get_token_morphemes(doc.get(2).unwrap()).unwrap();
        assert_eq!(m2.len(), 2);
        assert_eq!(m2[0].lemma.as_deref(), Some("стать"));
        assert_eq!(m2[0].upos.as_deref(), Some("VERB"));
        assert_eq!(m2[0].rule_tag, "dummy:homonym_verb");
        assert_eq!(m2[1].lemma.as_deref(), Some("сталь"));
        assert_eq!(m2[1].upos.as_deref(), Some("NOUN"));
        assert_eq!(&doc.text()[m2[0].byte_span.clone()], "стали");
    }
}
