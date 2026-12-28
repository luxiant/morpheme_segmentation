//! Stage 4 lossless [`Doc`] assembly (`build_lossless_doc`).
//!
//! Reconstructs a `spacy_core::Doc` from original-byte [`RawMorphemeSpan`] slices while
//! absorbing single ASCII spaces (`' '`) into `spaces = true`, emitting leading, consecutive,
//! and non-ASCII whitespace runs (`\t`, `\r\n`, `\u{3000}`) as `Pos::Space` tokens, and
//! guaranteeing `doc.text() == text` without ever triggering empty-token error `E031`.

use std::collections::BTreeMap;
use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::token::Token;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};

use crate::bridge::extensions::{MORPHEMES_EXTENSION_NAME, MorphemeRecord, morphemes_to_ext_value};
use crate::span::{RawMorphemeSpan, validate_monotonic_spans};

// DD:F-3 — Guarantee Doc::text() == text across all valid UTF-8 inputs without E031 empty tokens.
// DD:DQ-8 — Project RawMorphemeSpan::sub_morphemes onto Token._.morphemes when registered on Vocab.
// DD:DQ-10 — Absorb single inter-token ASCII spaces and emit non-trivial whitespace gaps as Pos::Space tokens.
// DD:DQ-43 — Emit constituent Vietnamese compound syllables as multi-element MorphemeRecord arrays.
// DD:DQ-73 — Assign fine-grained Token::tag_ annotations from RawMorphemeSpan::tag during lossless Doc assembly.

enum PieceOrigin<'a> {
    WhitespaceGap,
    UnclaimedTextGap,
    Span(&'a RawMorphemeSpan),
}

/// Assembles a lossless [`Doc`] from `text` and monotonically ordered `spans`.
///
/// - Empty `text` (`""`) returns an empty `Doc` (`doc.len() == 0`, `doc.text() == ""`).
/// - Single ASCII spaces (`" "`) immediately following an emitted token are absorbed into that
///   token's trailing whitespace flag (`spaces[i] = true`).
/// - Leading spaces, runs of two or more spaces, and non-ASCII or control whitespace (`\t`, `\r`,
///   `\n`, `\u{3000}`, etc.) are emitted as non-empty [`Pos::Space`] tokens.
/// - `lemma`, `norm_form`, `upos`, UD `feats`, and (when registered on `vocab`)
///   `Token._.morphemes` are populated on each emitted span token.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if `spans` fails [`validate_monotonic_spans`] or contains
/// malformed UD feature strings, or [`SpacyError::Internal`] if post-construction lossless text
/// verification fails.
pub fn build_lossless_doc(vocab: Arc<Vocab>, text: &str, spans: &[RawMorphemeSpan]) -> Result<Doc> {
    validate_monotonic_spans(text, spans)?;
    if text.is_empty() {
        return Ok(Doc::new(vocab));
    }

    let cap = spans.len().saturating_add(4);
    let mut words: Vec<&str> = Vec::with_capacity(cap);
    let mut spaces: Vec<bool> = Vec::with_capacity(cap);
    let mut origins: Vec<PieceOrigin<'_>> = Vec::with_capacity(cap);

    let mut cursor = 0usize;
    for span in spans {
        if cursor < span.orig_span.start {
            push_gap(
                &text[cursor..span.orig_span.start],
                &mut words,
                &mut spaces,
                &mut origins,
            );
        }

        let slice = &text[span.orig_span.clone()];
        words.push(slice);
        spaces.push(false);
        origins.push(PieceOrigin::Span(span));
        cursor = span.orig_span.end;
    }

    if cursor < text.len() {
        push_gap(
            &text[cursor..text.len()],
            &mut words,
            &mut spaces,
            &mut origins,
        );
    }

    let mut doc = Doc::from_words(Arc::clone(&vocab), &words, Some(&spaces))?;
    let has_morpheme_ext = Token::has_extension(&vocab, MORPHEMES_EXTENSION_NAME)?;

    for (idx, origin) in origins.iter().enumerate() {
        match origin {
            PieceOrigin::WhitespaceGap => {
                if let Some(mut tok) = doc.token_mut(idx) {
                    tok.set_pos(Pos::Space);
                }
            }
            PieceOrigin::UnclaimedTextGap => {}
            PieceOrigin::Span(span) => {
                let morph_id = if span.feats.is_empty() {
                    None
                } else {
                    let feat_map: BTreeMap<String, String> = span
                        .feats
                        .iter()
                        .map(|(k, v)| (k.to_string(), v.to_string()))
                        .collect();
                    Some(vocab.morphology().add_map(&feat_map)?)
                };

                let ext_payload = if has_morpheme_ext {
                    if span.sub_morphemes.is_empty() {
                        let record = MorphemeRecord {
                            surface: String::from(&text[span.orig_span.clone()]),
                            lemma: span.lemma.as_deref().map(String::from),
                            upos: span.upos.map(|p| String::from(p.as_str())),
                            feats: span
                                .feats
                                .iter()
                                .map(|(k, v)| (k.to_string(), v.to_string()))
                                .collect(),
                            byte_span: span.orig_span.clone(),
                            rule_tag: String::from(span.rule_tag),
                        };
                        Some(morphemes_to_ext_value(&[record])?)
                    } else {
                        let mut records = Vec::with_capacity(span.sub_morphemes.len());
                        for sub in &span.sub_morphemes {
                            records.push(MorphemeRecord {
                                surface: String::from(&text[sub.orig_span.clone()]),
                                lemma: sub.lemma.as_deref().map(String::from),
                                upos: sub.upos.map(|p| String::from(p.as_str())),
                                feats: sub
                                    .feats
                                    .iter()
                                    .map(|(k, v)| (k.to_string(), v.to_string()))
                                    .collect(),
                                byte_span: sub.orig_span.clone(),
                                rule_tag: String::from(sub.rule_tag),
                            });
                        }
                        Some(morphemes_to_ext_value(&records)?)
                    }
                } else {
                    None
                };

                if let Some(mut tok) = doc.token_mut(idx) {
                    if let Some(pos) = span.upos {
                        tok.set_pos(pos);
                    }
                    if let Some(ref tag) = span.tag {
                        tok.set_tag_str(tag)?;
                    }
                    if let Some(ref lemma) = span.lemma {
                        tok.set_lemma_str(lemma)?;
                    }
                    if let Some(ref norm) = span.norm_form {
                        tok.set_norm_str(norm)?;
                    }
                    if let Some(mid) = morph_id {
                        tok.set_morph(mid)?;
                    }
                    if let Some(payload) = ext_payload {
                        tok.ext_mut().set(MORPHEMES_EXTENSION_NAME, payload)?;
                    }
                }
            }
        }
    }

    if doc.text() != text {
        return Err(SpacyError::Internal(format!(
            "lossless Doc reconstruction invariant failed (expected {} bytes, got {} bytes)",
            text.len(),
            doc.text().len()
        )));
    }

    Ok(doc)
}

fn push_gap<'a>(
    gap: &'a str,
    words: &mut Vec<&'a str>,
    spaces: &mut Vec<bool>,
    origins: &mut Vec<PieceOrigin<'_>>,
) {
    if gap.is_empty() {
        return;
    }
    if gap == " "
        && let Some(last_space) = spaces.last_mut()
        && !*last_space
    {
        *last_space = true;
        return;
    }
    words.push(gap);
    spaces.push(false);
    if is_whitespace_or_format_gap(gap) {
        origins.push(PieceOrigin::WhitespaceGap);
    } else {
        origins.push(PieceOrigin::UnclaimedTextGap);
    }
}

fn is_whitespace_or_format_gap(gap: &str) -> bool {
    gap.chars().all(|c| {
        c.is_whitespace() || matches!(c, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}')
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_preserves_empty_leading_consecutive_and_ideographic_spaces() {
        let vocab = Arc::new(Vocab::new());

        let empty = build_lossless_doc(Arc::clone(&vocab), "", &[]).unwrap();
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.text(), "");

        let ws_only = " \t\r\n\u{3000}";
        let ws_doc = build_lossless_doc(Arc::clone(&vocab), ws_only, &[]).unwrap();
        assert_eq!(ws_doc.len(), 1);
        assert_eq!(ws_doc.text(), ws_only);
        assert_eq!(ws_doc.get(0).unwrap().pos(), Pos::Space);

        let text = "  Hello world\u{3000}Rust ";
        let spans = vec![
            RawMorphemeSpan::new(2..7, "WORD")
                .with_lemma("hello")
                .with_norm_form("hello")
                .with_upos(Pos::Intj)
                .with_tag("UH")
                .with_feat("Number", "Sing"),
            RawMorphemeSpan::new(8..13, "WORD").with_upos(Pos::Noun),
            RawMorphemeSpan::new(16..20, "WORD").with_upos(Pos::Propn),
        ];
        let doc = build_lossless_doc(Arc::clone(&vocab), text, &spans).unwrap();
        assert_eq!(doc.text(), text);
        assert_eq!(doc.get(0).unwrap().pos(), Pos::Space);
        assert_eq!(doc.get(1).unwrap().text(), "Hello");
        assert_eq!(doc.get(1).unwrap().whitespace_(), " ");
        assert_eq!(doc.get(1).unwrap().tag_().unwrap().as_ref(), "UH");
        assert_eq!(doc.get(1).unwrap().lemma_().unwrap().as_ref(), "hello");
        assert_eq!(doc.get(2).unwrap().text(), "world");
        assert_eq!(doc.get(3).unwrap().pos(), Pos::Space);
        assert_eq!(doc.get(3).unwrap().text(), "\u{3000}");
        assert_eq!(doc.get(4).unwrap().text(), "Rust");
        assert_eq!(doc.get(4).unwrap().whitespace_(), " ");
    }
}
