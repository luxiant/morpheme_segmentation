//! Piecewise monotonic normalization view (`NormalizedView`) with reverse byte-offset projection.
//!
//! Enables language normalizers (such as diacritic stripping, width folding, character
//! repetition collapsing, or ZWNJ substitution) to transform text for dictionary matching
//! while projecting every resulting span back onto valid UTF-8 character boundaries in the
//! original input string. Uses a zero-allocation `Cow::Borrowed` fast path when no edit occurs.

use std::borrow::Cow;
use std::ops::Range;

use spacy_infra::error::{Result, SpacyError};

// DD:F-3 — Project normalized byte ranges back to valid non-empty UTF-8 ranges in original text.
// DD:DQ-10 — Provide Cow::Borrowed fast path and piecewise monotonic EditSegment reverse projection.

/// Monotonic alignment record pairing a byte range in the original text with its normalized counterpart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditSegment {
    /// Half-open byte offset range (`start..end`) in the original text.
    pub orig_range: Range<usize>,
    /// Half-open byte offset range (`start..end`) in the normalized text.
    pub norm_range: Range<usize>,
}

impl EditSegment {
    /// Creates an [`EditSegment`] linking `orig_range` in original text to `norm_range` in normalized text.
    #[must_use]
    pub const fn new(orig_range: Range<usize>, norm_range: Range<usize>) -> Self {
        Self {
            orig_range,
            norm_range,
        }
    }
}

/// Normalized string view paired with a piecewise monotonic reverse byte-offset map.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::norm::{EditSegment, NormalizedView};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let fast = NormalizedView::identity("hello");
/// assert!(!fast.is_modified());
/// assert_eq!(fast.project_to_original(0..5)?, 0..5);
///
/// // Fullwidth "ＡＢ" (6 bytes) normalized to ASCII "AB" (2 bytes).
/// let view = NormalizedView::from_edits(
///     "ＡＢ",
///     String::from("AB"),
///     vec![EditSegment::new(0..3, 0..1), EditSegment::new(3..6, 1..2)],
/// )?;
/// assert!(view.is_modified());
/// assert_eq!(view.project_to_original(0..1)?, 0..3);
/// assert_eq!(view.project_to_original(1..2)?, 3..6);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct NormalizedView<'a> {
    original: &'a str,
    normalized: Cow<'a, str>,
    edits: Vec<EditSegment>,
}

impl<'a> NormalizedView<'a> {
    /// Constructs an unmodified zero-copy [`NormalizedView`] over `original` (`Cow::Borrowed`).
    #[must_use]
    pub const fn identity(original: &'a str) -> Self {
        Self {
            original,
            normalized: Cow::Borrowed(original),
            edits: Vec::new(),
        }
    }

    /// Constructs a [`NormalizedView`] from an explicit contiguous monotonic partition of `edits`.
    ///
    /// When `edits` is empty and `normalized == original`, automatically falls back to the
    /// `Cow::Borrowed` fast path.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `edits` does not form a contiguous, monotonic,
    /// UTF-8 boundary-aligned partition covering `0..original.len()` and `0..normalized.len()`.
    pub fn from_edits(
        original: &'a str,
        normalized: impl Into<String>,
        edits: Vec<EditSegment>,
    ) -> Result<Self> {
        let norm_string = normalized.into();
        if edits.is_empty() {
            if norm_string == original {
                return Ok(Self::identity(original));
            }
            return Err(SpacyError::InvalidInput(String::from(
                "NormalizedView::from_edits requires edit segments when normalized text differs from original",
            )));
        }

        let mut orig_cursor = 0usize;
        let mut norm_cursor = 0usize;
        for (idx, seg) in edits.iter().enumerate() {
            if seg.orig_range.start != orig_cursor || seg.norm_range.start != norm_cursor {
                return Err(SpacyError::InvalidInput(format!(
                    "edit[{idx}] start ({}, {}) does not match expected contiguous cursor ({orig_cursor}, {norm_cursor})",
                    seg.orig_range.start, seg.norm_range.start
                )));
            }
            if seg.orig_range.start > seg.orig_range.end
                || seg.norm_range.start > seg.norm_range.end
            {
                return Err(SpacyError::InvalidInput(format!(
                    "edit[{idx}] has inverted range bounds"
                )));
            }
            if seg.orig_range.end > original.len() || seg.norm_range.end > norm_string.len() {
                return Err(SpacyError::InvalidInput(format!(
                    "edit[{idx}] exceeds original or normalized byte length"
                )));
            }
            if !original.is_char_boundary(seg.orig_range.end)
                || !norm_string.is_char_boundary(seg.norm_range.end)
            {
                return Err(SpacyError::InvalidInput(format!(
                    "edit[{idx}] end ({}, {}) does not align with UTF-8 character boundaries",
                    seg.orig_range.end, seg.norm_range.end
                )));
            }
            orig_cursor = seg.orig_range.end;
            norm_cursor = seg.norm_range.end;
        }

        if orig_cursor != original.len() || norm_cursor != norm_string.len() {
            return Err(SpacyError::InvalidInput(format!(
                "edit partition ends at ({orig_cursor}, {norm_cursor}) instead of full lengths ({}, {})",
                original.len(),
                norm_string.len()
            )));
        }

        if norm_string == original {
            return Ok(Self::identity(original));
        }

        Ok(Self {
            original,
            normalized: Cow::Owned(norm_string),
            edits,
        })
    }

    /// Returns the unmodified original input string slice.
    #[must_use]
    pub const fn original(&self) -> &'a str {
        self.original
    }

    /// Returns the normalized string slice used during Stage 2 matching.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.normalized.as_ref()
    }

    /// Returns `true` if normalization altered the original string (`Cow::Owned`).
    #[must_use]
    pub const fn is_modified(&self) -> bool {
        matches!(self.normalized, Cow::Owned(_))
    }

    /// Returns the underlying monotonic [`EditSegment`] partition (`empty` on the fast path).
    #[must_use]
    pub fn edits(&self) -> &[EditSegment] {
        &self.edits
    }

    /// Projects a half-open byte range `norm_span` in [`Self::as_str`] back to a valid,
    /// UTF-8 character-aligned byte range in [`Self::original`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `norm_span` is inverted, out of bounds,
    /// misaligned with UTF-8 boundaries in the normalized string, or collapses to an empty
    /// original range when `norm_span` itself is non-empty.
    pub fn project_to_original(&self, norm_span: Range<usize>) -> Result<Range<usize>> {
        let norm_str = self.as_str();
        if norm_span.start > norm_span.end || norm_span.end > norm_str.len() {
            return Err(SpacyError::InvalidInput(format!(
                "normalized span ({}..{}) is out of bounds for normalized length {}",
                norm_span.start,
                norm_span.end,
                norm_str.len()
            )));
        }
        if !norm_str.is_char_boundary(norm_span.start) || !norm_str.is_char_boundary(norm_span.end)
        {
            return Err(SpacyError::InvalidInput(format!(
                "normalized span ({}..{}) is not aligned to UTF-8 character boundaries",
                norm_span.start, norm_span.end
            )));
        }

        if self.edits.is_empty() {
            return Ok(norm_span);
        }

        if norm_span.is_empty() {
            let pos = self.map_boundary(norm_span.start);
            return Ok(pos..pos);
        }

        let orig_start = self.map_boundary(norm_span.start);
        let orig_end = self.map_boundary(norm_span.end);
        if orig_start >= orig_end {
            return Err(SpacyError::InvalidInput(format!(
                "non-empty normalized span ({}..{}) collapsed to empty original span ({orig_start}..{orig_end})",
                norm_span.start, norm_span.end
            )));
        }
        Ok(orig_start..orig_end)
    }

    fn map_boundary(&self, norm_pos: usize) -> usize {
        let norm_len = self.as_str().len();
        if norm_pos == 0 {
            return 0;
        }
        if norm_pos >= norm_len {
            return self.original.len();
        }

        // Attach zero-length deletion segments (such as stripped combining diacritics)
        // to the preceding token boundary by selecting the last segment whose norm_range.end == norm_pos.
        let mut last_exact_end: Option<usize> = None;
        for seg in &self.edits {
            if seg.norm_range.end == norm_pos {
                last_exact_end = Some(seg.orig_range.end);
            } else if seg.norm_range.start > norm_pos {
                break;
            }
        }
        if let Some(orig_pos) = last_exact_end {
            return orig_pos;
        }

        // Otherwise norm_pos lies strictly inside a single segment (seg.norm_range.start < norm_pos < seg.norm_range.end).
        for seg in &self.edits {
            if seg.norm_range.start < norm_pos && norm_pos < seg.norm_range.end {
                let rel_norm = norm_pos - seg.norm_range.start;
                let orig_len = seg.orig_range.len();
                let norm_seg_len = seg.norm_range.len();

                if orig_len == norm_seg_len {
                    let direct = seg.orig_range.start + rel_norm;
                    if self.original.is_char_boundary(direct) {
                        return direct;
                    }
                }

                let approx = seg.orig_range.start + (rel_norm * orig_len) / norm_seg_len;
                return snap_char_boundary_within(
                    self.original,
                    approx,
                    seg.orig_range.start,
                    seg.orig_range.end,
                );
            }
        }

        self.original.len()
    }
}

fn snap_char_boundary_within(
    text: &str,
    target: usize,
    min_bound: usize,
    max_bound: usize,
) -> usize {
    let clamped = target.clamp(min_bound, max_bound);
    if text.is_char_boundary(clamped) && clamped > min_bound {
        return clamped;
    }
    let mut down = clamped;
    while down > min_bound && !text.is_char_boundary(down) {
        down -= 1;
    }
    if down > min_bound {
        return down;
    }
    let mut up = clamped + 1;
    while up < max_bound && !text.is_char_boundary(up) {
        up += 1;
    }
    up.min(max_bound)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_path_borrows_original_without_edits() {
        let view = NormalizedView::identity("Rust 2026");
        assert!(!view.is_modified());
        assert!(view.edits().is_empty());
        assert_eq!(view.project_to_original(0..4).unwrap(), 0..4);
        assert_eq!(view.project_to_original(5..9).unwrap(), 5..9);
    }

    #[test]
    fn reverse_projection_preserves_diacritics_contractions_and_zwnj() {
        // Arabic "كِتَاب" -> "كتاب" (kasra at 2..4 and fatha at 6..8 stripped)
        let orig = "كِتَاب";
        let view = NormalizedView::from_edits(
            orig,
            String::from("كتاب"),
            vec![
                EditSegment::new(0..2, 0..2),
                EditSegment::new(2..4, 2..2),
                EditSegment::new(4..6, 2..4),
                EditSegment::new(6..8, 4..4),
                EditSegment::new(8..10, 4..6),
                EditSegment::new(10..12, 6..8),
            ],
        )
        .unwrap();
        let s1 = view.project_to_original(0..2).unwrap();
        let s2 = view.project_to_original(2..8).unwrap();
        assert_eq!(&orig[s1.clone()], "كِ");
        assert_eq!(&orig[s2.clone()], "تَاب");
        assert_eq!(s1.end, s2.start);
    }
}
