//! Non-destructive morpheme span representation and monotonic UTF-8 boundary validation.
//!
//! Defines [`RawSubMorpheme`], [`RawMorphemeSpan`], and [`validate_monotonic_spans`],
//! guaranteeing that every token and constituent sub-morpheme emitted by a segmenter maps back
//! to a non-empty, non-overlapping UTF-8 slice of the original input string.

use std::collections::BTreeMap;
use std::ops::Range;

use spacy_core::parts_of_speech::Pos;
use spacy_infra::error::{Result, SpacyError};

// DD:F-3 — Prevent empty spans (E031) and enforce monotonic UTF-8 byte offsets over original text.
// DD:F-4 — Store morphological features in BTreeMap for deterministic iteration and serialization.
// DD:DQ-8 — Carry constituent sub-word or syllable metadata without reverse Layer 1 -> Layer 5 dependencies.
// DD:DQ-9 — Keep Layer 1 span types decoupled from Layer 5 bridge extension types.
// DD:DQ-10 — Represent Stage 2/3 segmentation outputs as original-byte RawMorphemeSpan records.
// DD:DQ-43 — Record constituent Vietnamese compound syllables on RawMorphemeSpan::sub_morphemes.
// DD:DQ-69 — Carry fine-grained morphological tag metadata on RawMorphemeSpan for lattice segmenters.
// DD:DQ-73 — Propagate fine-grained language POS tags from RawMorphemeSpan to Doc tokens.

/// Fine-grained constituent sub-morpheme or syllable anchored to byte offsets inside a parent [`RawMorphemeSpan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawSubMorpheme {
    /// Half-open UTF-8 byte offset range (`start..end`) within the original input text.
    pub orig_span: Range<usize>,
    /// Optional base lemma assigned to this sub-morpheme.
    pub lemma: Option<Box<str>>,
    /// Optional coarse Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Optional fine-grained language-specific part-of-speech tag (`TAG`).
    pub tag: Option<Box<str>>,
    /// Deterministically sorted morphological feature key-value pairs.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Static identifier of the rule or lexicon path that produced this sub-morpheme.
    pub rule_tag: &'static str,
}

impl RawSubMorpheme {
    /// Creates a minimal [`RawSubMorpheme`] covering `orig_span` with `rule_tag`.
    #[must_use]
    pub fn new(orig_span: Range<usize>, rule_tag: &'static str) -> Self {
        Self {
            orig_span,
            lemma: None,
            upos: None,
            tag: None,
            feats: BTreeMap::new(),
            rule_tag,
        }
    }

    /// Sets the base lemma (`LEMMA`) of this sub-morpheme.
    #[must_use]
    pub fn with_lemma(mut self, lemma: impl Into<Box<str>>) -> Self {
        self.lemma = Some(lemma.into());
        self
    }

    /// Sets the coarse Universal Dependencies part-of-speech tag (`POS`) of this sub-morpheme.
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }

    /// Inserts a single morphological feature `key=value` pair onto this sub-morpheme.
    #[must_use]
    pub fn with_feat(mut self, key: impl Into<Box<str>>, value: impl Into<Box<str>>) -> Self {
        self.feats.insert(key.into(), value.into());
        self
    }
}

/// Single word, clitic, or morpheme span anchored to byte offsets in the original input string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawMorphemeSpan {
    /// Half-open UTF-8 byte offset range (`start..end`) within the original input text.
    pub orig_span: Range<usize>,
    /// Optional normalized surface string when Stage 1 normalization or compound joining modified the slice.
    pub norm_form: Option<Box<str>>,
    /// Optional base lemma assigned by the segmenter.
    pub lemma: Option<Box<str>>,
    /// Optional coarse Universal Dependencies part-of-speech tag.
    pub upos: Option<Pos>,
    /// Optional fine-grained language-specific part-of-speech tag (`TAG`).
    pub tag: Option<Box<str>>,
    /// Deterministically sorted morphological feature key-value pairs.
    pub feats: BTreeMap<Box<str>, Box<str>>,
    /// Static identifier of the rule or lexicon path that produced this span.
    pub rule_tag: &'static str,
    /// Optional constituent sub-morphemes or syllables projected into `Token._.morphemes`
    /// (empty `Vec` with zero heap allocation for single-unit tokens).
    pub sub_morphemes: Vec<RawSubMorpheme>,
}

impl RawMorphemeSpan {
    /// Creates a minimal [`RawMorphemeSpan`] covering `orig_span` with `rule_tag`.
    #[must_use]
    pub fn new(orig_span: Range<usize>, rule_tag: &'static str) -> Self {
        Self {
            orig_span,
            norm_form: None,
            lemma: None,
            upos: None,
            tag: None,
            feats: BTreeMap::new(),
            rule_tag,
            sub_morphemes: Vec::new(),
        }
    }

    /// Sets the normalized surface form (`NORM`).
    #[must_use]
    pub fn with_norm_form(mut self, norm_form: impl Into<Box<str>>) -> Self {
        self.norm_form = Some(norm_form.into());
        self
    }

    /// Sets the base lemma (`LEMMA`).
    #[must_use]
    pub fn with_lemma(mut self, lemma: impl Into<Box<str>>) -> Self {
        self.lemma = Some(lemma.into());
        self
    }

    /// Sets the coarse Universal Dependencies part-of-speech tag (`POS`).
    #[must_use]
    pub const fn with_upos(mut self, upos: Pos) -> Self {
        self.upos = Some(upos);
        self
    }

    /// Sets the fine-grained language-specific part-of-speech tag (`TAG`).
    #[must_use]
    pub fn with_tag(mut self, tag: impl Into<Box<str>>) -> Self {
        self.tag = Some(tag.into());
        self
    }

    /// Inserts a single morphological feature `key=value` pair.
    #[must_use]
    pub fn with_feat(mut self, key: impl Into<Box<str>>, value: impl Into<Box<str>>) -> Self {
        self.feats.insert(key.into(), value.into());
        self
    }

    /// Attaches constituent [`RawSubMorpheme`] items projected onto `Token._.morphemes`.
    #[must_use]
    pub fn with_sub_morphemes(mut self, sub_morphemes: Vec<RawSubMorpheme>) -> Self {
        self.sub_morphemes = sub_morphemes;
        self
    }

    /// Appends a single constituent [`RawSubMorpheme`] item.
    pub fn push_sub_morpheme(&mut self, sub_morpheme: RawSubMorpheme) {
        self.sub_morphemes.push(sub_morpheme);
    }

    /// Extracts the verbatim original text slice covered by [`Self::orig_span`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if [`Self::orig_span`] is empty, out of bounds,
    /// or does not align with UTF-8 character boundaries in `text`.
    pub fn slice<'a>(&self, text: &'a str) -> Result<&'a str> {
        validate_single_span(text, &self.orig_span, 0)?;
        Ok(&text[self.orig_span.clone()])
    }
}

fn validate_single_span(text: &str, range: &Range<usize>, index: usize) -> Result<()> {
    if range.start >= range.end {
        return Err(SpacyError::InvalidInput(format!(
            "span[{index}] ({}..{}) must be non-empty (start < end)",
            range.start, range.end
        )));
    }
    if range.end > text.len() {
        return Err(SpacyError::InvalidInput(format!(
            "span[{index}] ({}..{}) exceeds input byte length {}",
            range.start,
            range.end,
            text.len()
        )));
    }
    if !text.is_char_boundary(range.start) || !text.is_char_boundary(range.end) {
        return Err(SpacyError::InvalidInput(format!(
            "span[{index}] ({}..{}) does not align with UTF-8 character boundaries",
            range.start, range.end
        )));
    }
    Ok(())
}

/// Validates that `spans` are non-empty, strictly within `text`, aligned to UTF-8
/// character boundaries, and monotonically non-overlapping.
///
/// # Errors
///
/// Returns [`SpacyError::InvalidInput`] if any span is empty, exceeds `text.len()`,
/// splits a multi-byte UTF-8 scalar value, or overlaps a preceding span.
pub fn validate_monotonic_spans(text: &str, spans: &[RawMorphemeSpan]) -> Result<()> {
    let mut prev_end = 0usize;
    for (idx, span) in spans.iter().enumerate() {
        validate_single_span(text, &span.orig_span, idx)?;
        if span.orig_span.start < prev_end {
            return Err(SpacyError::InvalidInput(format!(
                "span[{idx}] ({}..{}) overlaps or precedes previous span end ({prev_end})",
                span.orig_span.start, span.orig_span.end
            )));
        }
        let mut prev_sub_end = span.orig_span.start;
        for (sub_idx, sub) in span.sub_morphemes.iter().enumerate() {
            validate_single_span(text, &sub.orig_span, idx)?;
            if sub.orig_span.start < prev_sub_end || sub.orig_span.end > span.orig_span.end {
                return Err(SpacyError::InvalidInput(format!(
                    "span[{idx}].sub_morphemes[{sub_idx}] ({}..{}) falls outside monotonic parent bounds ({}..{})",
                    sub.orig_span.start, sub.orig_span.end, prev_sub_end, span.orig_span.end
                )));
            }
            prev_sub_end = sub.orig_span.end;
        }
        prev_end = span.orig_span.end;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monotonic_span_validator_accepts_valid_utf8_and_rejects_violations() {
        let text = "안녕 Rust";
        let valid = vec![
            RawMorphemeSpan::new(0..6, "KO").with_upos(Pos::Intj),
            RawMorphemeSpan::new(7..11, "EN").with_lemma("rust"),
        ];
        assert!(validate_monotonic_spans(text, &valid).is_ok());
        assert_eq!(valid[0].slice(text).unwrap(), "안녕");

        // Empty span rejected
        let empty = vec![RawMorphemeSpan::new(0..0, "EMPTY")];
        assert!(matches!(
            validate_monotonic_spans(text, &empty),
            Err(SpacyError::InvalidInput(_))
        ));

        // Mid-character UTF-8 byte boundary rejected ("안" occupies bytes 0..3)
        let bad_utf8 = vec![RawMorphemeSpan::new(0..2, "SPLIT_CHAR")];
        assert!(matches!(
            validate_monotonic_spans(text, &bad_utf8),
            Err(SpacyError::InvalidInput(_))
        ));

        // Overlapping spans rejected
        let overlap = vec![
            RawMorphemeSpan::new(0..6, "A"),
            RawMorphemeSpan::new(3..6, "B"),
        ];
        assert!(matches!(
            validate_monotonic_spans(text, &overlap),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
