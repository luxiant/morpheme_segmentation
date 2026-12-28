//! Shared deterministic normalizing dummy segmenter used across offline harness integration tests.

use morpheme_segmentation::{
    EditSegment, NormalizedView, RawMorphemeSpan, RawSegmenter, SegmentationGranularity,
    SegmenterLimits,
};
use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::Result;

/// Deterministic test `RawSegmenter` exercising all four canonical normalization classes:
/// 1. Arabic combining diacritic (`harakat`) deletion (`\u{064B}..=\u{065F}`, `\u{0670}`).
/// 2. Korean repeated Jamo collapsing (3+ consecutive `'ㅋ'`, `'ㅎ'`, `'ㅠ'`, `'ㅜ'` -> 2 chars).
/// 3. Persian ZWNJ (`\u{200C}`) to ASCII space (`' '`) boundary substitution.
/// 4. Japanese/CJK fullwidth ASCII alphanumeric (`\u{FF10}..=\u{FF5A}`) halfwidth folding.
#[derive(Debug, Clone, Copy, Default)]
pub struct DummyNormalizingSegmenter;

impl RawSegmenter for DummyNormalizingSegmenter {
    fn lang_code(&self) -> &str {
        "xx"
    }

    fn normalize<'a>(&self, chunk: &'a str) -> Result<NormalizedView<'a>> {
        let chars: Vec<(usize, char)> = chunk.char_indices().collect();
        if chars.is_empty() {
            return Ok(NormalizedView::identity(chunk));
        }

        let mut normalized = String::with_capacity(chunk.len());
        let mut edits: Vec<EditSegment> = Vec::with_capacity(chars.len());
        let mut modified = false;

        let mut idx = 0usize;
        while idx < chars.len() {
            let (orig_start, ch) = chars[idx];
            let orig_end = chars
                .get(idx + 1)
                .map_or(chunk.len(), |&(next_byte, _)| next_byte);

            // 1. Strip Arabic harakat combining marks.
            if is_arabic_harakat(ch) {
                modified = true;
                let norm_pos = normalized.len();
                edits.push(EditSegment::new(orig_start..orig_end, norm_pos..norm_pos));
                idx += 1;
                continue;
            }

            // 2. Collapse 3+ consecutive Korean expressive Jamo down to 2 characters.
            if is_collapsible_korean_jamo(ch) {
                let mut run_end_idx = idx + 1;
                while run_end_idx < chars.len() && chars[run_end_idx].1 == ch {
                    run_end_idx += 1;
                }
                let run_len = run_end_idx - idx;
                if run_len >= 3 {
                    modified = true;
                    // Emit first two verbatim, delete remaining trailing repetitions.
                    for &(_, kept_ch) in &chars[idx..idx + 2] {
                        let c_orig_start = edits.last().map_or(orig_start, |e| e.orig_range.end);
                        let c_orig_end = c_orig_start + kept_ch.len_utf8();
                        let n_start = normalized.len();
                        normalized.push(kept_ch);
                        let n_end = normalized.len();
                        edits.push(EditSegment::new(c_orig_start..c_orig_end, n_start..n_end));
                    }
                    let tail_orig_start = edits.last().map_or(orig_start, |e| e.orig_range.end);
                    let tail_orig_end = chars
                        .get(run_end_idx)
                        .map_or(chunk.len(), |&(next_byte, _)| next_byte);
                    let norm_pos = normalized.len();
                    edits.push(EditSegment::new(
                        tail_orig_start..tail_orig_end,
                        norm_pos..norm_pos,
                    ));
                    idx = run_end_idx;
                    continue;
                }
            }

            // 3. Replace Persian ZWNJ (\u{200C}) with ASCII space (' ').
            if ch == '\u{200C}' {
                modified = true;
                let n_start = normalized.len();
                normalized.push(' ');
                let n_end = normalized.len();
                edits.push(EditSegment::new(orig_start..orig_end, n_start..n_end));
                idx += 1;
                continue;
            }

            // 4. Fold fullwidth ASCII digits and letters to halfwidth ASCII.
            if let Some(folded) = fold_fullwidth_ascii(ch) {
                modified = true;
                let n_start = normalized.len();
                normalized.push(folded);
                let n_end = normalized.len();
                edits.push(EditSegment::new(orig_start..orig_end, n_start..n_end));
                idx += 1;
                continue;
            }

            // Unmodified character: coalesce with preceding unmodified run if adjacent.
            let n_start = normalized.len();
            normalized.push(ch);
            let n_end = normalized.len();
            edits.push(EditSegment::new(orig_start..orig_end, n_start..n_end));
            idx += 1;
        }

        if !modified {
            Ok(NormalizedView::identity(chunk))
        } else {
            NormalizedView::from_edits(chunk, normalized, edits)
        }
    }

    fn segment_normalized(
        &self,
        view: &NormalizedView<'_>,
        _granularity: SegmentationGranularity,
        limits: &SegmenterLimits,
    ) -> Result<Vec<RawMorphemeSpan>> {
        let norm_text = view.as_str();
        let mut spans = Vec::new();
        let mut word_start: Option<usize> = None;
        let mut edge_count = 0usize;

        for (byte_idx, ch) in norm_text.char_indices() {
            if ch.is_whitespace() {
                if let Some(start) = word_start.take() {
                    edge_count += 1;
                    limits.validate_lattice_edges(edge_count)?;
                    spans.push(build_word_span(view, start, byte_idx)?);
                }
            } else if is_inline_punct(ch) {
                if let Some(start) = word_start.take() {
                    edge_count += 1;
                    limits.validate_lattice_edges(edge_count)?;
                    spans.push(build_word_span(view, start, byte_idx)?);
                }
                let punct_end = byte_idx + ch.len_utf8();
                edge_count += 1;
                limits.validate_lattice_edges(edge_count)?;
                let orig_range = view.project_to_original(byte_idx..punct_end)?;
                let punct_str = &norm_text[byte_idx..punct_end];
                spans.push(
                    RawMorphemeSpan::new(orig_range, "PUNCT")
                        .with_upos(Pos::Punct)
                        .with_lemma(punct_str),
                );
            } else if word_start.is_none() {
                word_start = Some(byte_idx);
            }
        }

        if let Some(start) = word_start {
            edge_count += 1;
            limits.validate_lattice_edges(edge_count)?;
            spans.push(build_word_span(view, start, norm_text.len())?);
        }

        Ok(spans)
    }
}

fn build_word_span(
    view: &NormalizedView<'_>,
    norm_start: usize,
    norm_end: usize,
) -> Result<RawMorphemeSpan> {
    let orig_range = view.project_to_original(norm_start..norm_end)?;
    let norm_slice = &view.as_str()[norm_start..norm_end];
    let orig_slice = &view.original()[orig_range.clone()];
    let lower_lemma = norm_slice.to_lowercase();

    let tag = if norm_slice != orig_slice {
        "NORM_WORD"
    } else {
        "RAW_WORD"
    };
    let upos = if norm_slice.chars().all(|c| c.is_ascii_digit()) {
        Pos::Num
    } else {
        Pos::Noun
    };

    let mut span = RawMorphemeSpan::new(orig_range, tag)
        .with_upos(upos)
        .with_lemma(lower_lemma.clone());
    if norm_slice != orig_slice {
        span = span.with_norm_form(lower_lemma);
    }
    Ok(span)
}

const fn is_arabic_harakat(ch: char) -> bool {
    matches!(ch, '\u{064B}'..='\u{065F}' | '\u{0670}')
}

const fn is_collapsible_korean_jamo(ch: char) -> bool {
    matches!(ch, 'ㅋ' | 'ㅎ' | 'ㅠ' | 'ㅜ')
}

const fn fold_fullwidth_ascii(ch: char) -> Option<char> {
    let cp = ch as u32;
    match cp {
        0xFF10..=0xFF19 => char::from_u32(cp - 0xFF10 + (b'0' as u32)),
        0xFF21..=0xFF3A => char::from_u32(cp - 0xFF21 + (b'A' as u32)),
        0xFF41..=0xFF5A => char::from_u32(cp - 0xFF41 + (b'a' as u32)),
        _ => None,
    }
}

const fn is_inline_punct(ch: char) -> bool {
    matches!(ch, '.' | ',' | '!' | '?' | ';' | ':' | '(' | ')')
}
