//! Linear-time paragraph, newline, and Unicode script-transition chunking (`ScriptChunker` and
//! [`line_chunk_ranges`]).
//!
//! Splits input strings into contiguous, non-empty byte ranges either strictly at `\r\n` and `\n`
//! line breaks ([`iter_nonempty_lines`], [`line_chunk_ranges`]) or at paragraph breaks and major
//! script transitions ([`ScriptChunker`]) while keeping combining marks, joiners (ZWNJ/ZWJ),
//! numbers, and inline punctuation attached to their surrounding context.

use std::ops::Range;

// DD:DQ-10 — Pre-segment input linearly at paragraph breaks and heterogeneous script transitions.
// DD:DQ-33 — Provide newline-only line_chunk_ranges chunking preserving inline mixed-script runs.
// DD:DQ-47 — Share newline-only Stage 0 chunking across Archetype B and Archetype C segmenters.

/// Iterator yielding non-empty line slices `(line_start_byte, line_slice)` split strictly at
/// `\r\n` and `\n` boundaries.
#[derive(Debug, Clone)]
pub struct NonEmptyLines<'a> {
    text: &'a str,
    cursor: usize,
}

impl<'a> Iterator for NonEmptyLines<'a> {
    type Item = (usize, &'a str);

    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.text.as_bytes();
        let len = bytes.len();

        while self.cursor < len {
            let start = self.cursor;
            let mut nl_offset = None;
            for (idx, &b) in bytes[start..].iter().enumerate() {
                if b == b'\n' {
                    nl_offset = Some(start + idx);
                    break;
                }
            }

            let line_end = match nl_offset {
                Some(nl_pos) => {
                    self.cursor = nl_pos + 1;
                    if nl_pos > start && bytes[nl_pos - 1] == b'\r' {
                        nl_pos - 1
                    } else {
                        nl_pos
                    }
                }
                None => {
                    self.cursor = len;
                    len
                }
            };

            if start < line_end {
                return Some((start, &self.text[start..line_end]));
            }
        }

        None
    }
}

impl std::iter::FusedIterator for NonEmptyLines<'_> {}

/// Splits `text` strictly on `\r\n` and `\n` delimiters, yielding `(line_start_byte, line_slice)`
/// pairs for every non-empty line in ascending byte order.
///
/// Inline script transitions, spaces, tabs, and standalone `\r` characters not followed by `\n`
/// remain inside the yielded line slice.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::chunk::iter_nonempty_lines;
///
/// let lines: Vec<(usize, &str)> = iter_nonempty_lines("\nB超 100%\r\n\nHelloๆ\n").collect();
/// assert_eq!(lines, vec![(1, "B超 100%"), (13, "Helloๆ")]);
/// ```
#[must_use]
pub const fn iter_nonempty_lines(text: &str) -> NonEmptyLines<'_> {
    NonEmptyLines { text, cursor: 0 }
}

/// Collects [`iter_nonempty_lines`] into document-relative UTF-8 byte ranges suitable for
/// overriding [`RawSegmenter::chunk_ranges`](crate::engines::RawSegmenter::chunk_ranges).
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::chunk::line_chunk_ranges;
///
/// let ranges = line_chunk_ranges("buku-buku\r\n\nمی‌روم 20فیصد\n");
/// assert_eq!(ranges.len(), 2);
/// assert_eq!(&"buku-buku\r\n\nمی‌روم 20فیصد\n"[ranges[0].clone()], "buku-buku");
/// assert_eq!(&"buku-buku\r\n\nمی‌روم 20فیصد\n"[ranges[1].clone()], "می‌روم 20فیصد");
/// ```
#[must_use]
pub fn line_chunk_ranges(text: &str) -> Vec<Range<usize>> {
    iter_nonempty_lines(text)
        .map(|(start, line)| start..(start + line.len()))
        .collect()
}

/// Coarse Unicode script family used by [`ScriptChunker`] to isolate heterogeneous runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScriptGroup {
    /// Newline paragraph delimiters (`\r`, `\n`).
    ParagraphBreak,
    /// Whitespace, digits, punctuation, symbols, emojis, combining marks, and joiners.
    Neutral,
    /// Latin alphabetic scripts.
    Latin,
    /// Cyrillic scripts.
    Cyrillic,
    /// Greek and Coptic scripts.
    Greek,
    /// Arabic, Persian, and Urdu scripts.
    Arabic,
    /// Hebrew script.
    Hebrew,
    /// Bengali script.
    Bengali,
    /// Thai script.
    Thai,
    /// Korean Hangul syllables and Jamo.
    Hangul,
    /// Han ideographs, Hiragana, and Katakana grouped together for Japanese/Chinese mixed spans.
    CjkKana,
    /// Any other alphabetic Unicode script.
    OtherScript,
}

/// Stateless linear-time Stage 0 text chunker.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::chunk::ScriptChunker;
///
/// let chunker = ScriptChunker::new();
/// let text = "Hello 한국어\n東京2026";
/// let chunks = chunker.chunk(text);
/// let reconstructed: String = chunks.iter().map(|r| &text[r.clone()]).collect();
/// assert_eq!(reconstructed, text);
/// assert!(chunks.len() >= 3);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScriptChunker;

impl ScriptChunker {
    /// Creates a new [`ScriptChunker`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Classifies a single Unicode scalar value into its [`ScriptGroup`].
    #[must_use]
    pub fn classify_char(ch: char) -> ScriptGroup {
        if matches!(ch, '\n' | '\r') {
            return ScriptGroup::ParagraphBreak;
        }
        if is_attaching_or_joiner(ch) || ch.is_whitespace() || ch.is_ascii_digit() {
            return ScriptGroup::Neutral;
        }
        let cp = u32::from(ch);
        match cp {
            0x0041..=0x005A
            | 0x0061..=0x007A
            | 0x00C0..=0x00D6
            | 0x00D8..=0x00F6
            | 0x00F8..=0x02AF
            | 0x1E00..=0x1EFF
            | 0xFF21..=0xFF3A
            | 0xFF41..=0xFF5A => ScriptGroup::Latin,
            0x0370..=0x03FF | 0x1F00..=0x1FFF => ScriptGroup::Greek,
            0x0400..=0x052F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => ScriptGroup::Cyrillic,
            0x0590..=0x05FF | 0xFB1D..=0xFB4F => ScriptGroup::Hebrew,
            0x0600..=0x06FF
            | 0x0750..=0x077F
            | 0x08A0..=0x08FF
            | 0xFB50..=0xFDFF
            | 0xFE70..=0xFEFF => ScriptGroup::Arabic,
            0x0980..=0x09FF => ScriptGroup::Bengali,
            0x0E00..=0x0E7F => ScriptGroup::Thai,
            0x1100..=0x11FF
            | 0x3130..=0x318F
            | 0xA960..=0xA97F
            | 0xAC00..=0xD7AF
            | 0xD7B0..=0xD7FF => ScriptGroup::Hangul,
            0x3040..=0x309F
            | 0x30A0..=0x30FF
            | 0x31F0..=0x31FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF65..=0xFF9F
            | 0x20000..=0x2CEAF => ScriptGroup::CjkKana,
            _ if ch.is_alphabetic() => ScriptGroup::OtherScript,
            _ => ScriptGroup::Neutral,
        }
    }

    /// Partitions `text` into contiguous, non-empty UTF-8 byte ranges (`0..text.len()`).
    ///
    /// Returns an empty vector when `text` is empty.
    #[must_use]
    pub fn chunk(&self, text: &str) -> Vec<Range<usize>> {
        if text.is_empty() {
            return Vec::new();
        }

        let mut chunks = Vec::new();
        let mut chunk_start = 0usize;
        let mut active_script: Option<ScriptGroup> = None;
        let mut saw_paragraph_break = false;

        for (byte_idx, ch) in text.char_indices() {
            if is_attaching_or_joiner(ch) {
                continue;
            }

            let group = Self::classify_char(ch);
            match group {
                ScriptGroup::ParagraphBreak => {
                    saw_paragraph_break = true;
                }
                ScriptGroup::Neutral => {
                    if saw_paragraph_break && byte_idx > chunk_start {
                        chunks.push(chunk_start..byte_idx);
                        chunk_start = byte_idx;
                        active_script = None;
                        saw_paragraph_break = false;
                    }
                }
                script => {
                    if saw_paragraph_break && byte_idx > chunk_start {
                        chunks.push(chunk_start..byte_idx);
                        chunk_start = byte_idx;
                        active_script = Some(script);
                        saw_paragraph_break = false;
                    } else if let Some(prev_script) = active_script {
                        if prev_script != script && byte_idx > chunk_start {
                            chunks.push(chunk_start..byte_idx);
                            chunk_start = byte_idx;
                            active_script = Some(script);
                        }
                    } else {
                        active_script = Some(script);
                    }
                }
            }
        }

        if chunk_start < text.len() {
            chunks.push(chunk_start..text.len());
        }

        chunks
    }
}

fn is_attaching_or_joiner(ch: char) -> bool {
    let cp = u32::from(ch);
    matches!(
        cp,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06ED
            | 0x0981..=0x0983
            | 0x09BC
            | 0x09BE..=0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x200C..=0x200D
            | 0x20D0..=0x20FF
            | 0xFE00..=0xFE0F
            | 0xFE20..=0xFE2F
            | 0xE0100..=0xE01EF
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunker_covers_text_contiguously_and_keeps_combining_marks_attached() {
        let chunker = ScriptChunker::new();
        assert!(chunker.chunk("").is_empty());

        let mixed = "Hello السَّلَامُ 한국어\n日本語テスト ไทย বাংলা";
        let ranges = chunker.chunk(mixed);
        assert!(ranges.len() >= 5);

        let mut cursor = 0usize;
        for r in &ranges {
            assert!(r.start < r.end);
            assert_eq!(r.start, cursor);
            assert!(mixed.is_char_boundary(r.start));
            assert!(mixed.is_char_boundary(r.end));
            cursor = r.end;
        }
        assert_eq!(cursor, mixed.len());
    }

    #[test]
    fn line_chunk_ranges_preserves_inline_mixed_scripts_and_skips_blank_lines() {
        assert!(line_chunk_ranges("").is_empty());
        assert!(line_chunk_ranges("\n\r\n\n").is_empty());

        let text = "\nAliyaنے 20فیصد\r\n\nbuku-buku\rstandalone\n";
        let ranges = line_chunk_ranges(text);
        let slices: Vec<&str> = ranges.iter().map(|r| &text[r.clone()]).collect();
        assert_eq!(slices, vec!["Aliyaنے 20فیصد", "buku-buku\rstandalone"]);
    }
}
