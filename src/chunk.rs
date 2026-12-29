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
// DD:DQ-92 — Register nine Brahmi blocks, OlChiki, and MeeteiMayek transitions while keeping combining marks (including U+ABEC/U+ABED) and ZWNJ/ZWJ attached.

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
    /// Whitespace, digits, shared punctuation (including Indic dandas), symbols, emojis,
    /// combining marks, and zero-width joiners.
    Neutral,
    /// Latin alphabetic scripts.
    Latin,
    /// Cyrillic scripts.
    Cyrillic,
    /// Greek and Coptic scripts.
    Greek,
    /// Arabic, Persian, Urdu, Sindhi, and Kashmiri Perso-Arabic scripts.
    Arabic,
    /// Hebrew script.
    Hebrew,
    /// Devanagari (`U+0900..=U+097F`, `U+A8E0..=U+A8FF`, `U+1CD0..=U+1CFF`).
    Devanagari,
    /// Bengali and Assamese (`U+0980..=U+09FF`).
    Bengali,
    /// Gurmukhi (`U+0A00..=U+0A7F`).
    Gurmukhi,
    /// Gujarati (`U+0A80..=U+0AFF`).
    Gujarati,
    /// Odia / Oriya (`U+0B00..=U+0B7F`).
    Oriya,
    /// Tamil (`U+0B80..=U+0BFF`).
    Tamil,
    /// Telugu (`U+0C00..=U+0C7F`).
    Telugu,
    /// Kannada (`U+0C80..=U+0CFF`).
    Kannada,
    /// Malayalam (`U+0D00..=U+0D7F`).
    Malayalam,
    /// Santali Ol Chiki (`U+1C50..=U+1C7F`).
    OlChiki,
    /// Manipuri Meetei Mayek (`U+ABC0..=U+ABFF`, `U+AAE0..=U+AAFF`).
    MeeteiMayek,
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
        if is_attaching_or_joiner(ch)
            || ch.is_whitespace()
            || ch.is_ascii_digit()
            || matches!(ch, '\u{0964}' | '\u{0965}')
        {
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
            0x0900..=0x097F | 0x1CD0..=0x1CFF | 0xA8E0..=0xA8FF => ScriptGroup::Devanagari,
            0x0980..=0x09FF => ScriptGroup::Bengali,
            0x0A00..=0x0A7F => ScriptGroup::Gurmukhi,
            0x0A80..=0x0AFF => ScriptGroup::Gujarati,
            0x0B00..=0x0B7F => ScriptGroup::Oriya,
            0x0B80..=0x0BFF => ScriptGroup::Tamil,
            0x0C00..=0x0C7F => ScriptGroup::Telugu,
            0x0C80..=0x0CFF => ScriptGroup::Kannada,
            0x0D00..=0x0D7F => ScriptGroup::Malayalam,
            0x1C50..=0x1C7F => ScriptGroup::OlChiki,
            0xAAE0..=0xAAFF | 0xABC0..=0xABFF => ScriptGroup::MeeteiMayek,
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
            // Devanagari (Mn/Mc)
            | 0x0900..=0x0903
            | 0x093A..=0x093C
            | 0x093E..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            // Bengali-Assamese (Mn/Mc)
            | 0x0981..=0x0983
            | 0x09BC
            | 0x09BE..=0x09C4
            | 0x09C7..=0x09C8
            | 0x09CB..=0x09CD
            | 0x09D7
            | 0x09E2..=0x09E3
            | 0x09FE
            // Gurmukhi (Mn/Mc, including tippi U+0A70 and addak U+0A71)
            | 0x0A01..=0x0A03
            | 0x0A3C
            | 0x0A3E..=0x0A42
            | 0x0A47..=0x0A48
            | 0x0A4B..=0x0A4D
            | 0x0A51
            | 0x0A70..=0x0A71
            | 0x0A75
            // Gujarati (Mn/Mc)
            | 0x0A81..=0x0A83
            | 0x0ABC
            | 0x0ABE..=0x0AC5
            | 0x0AC7..=0x0AC9
            | 0x0ACB..=0x0ACD
            | 0x0AE2..=0x0AE3
            | 0x0AFA..=0x0AFF
            // Odia / Oriya (Mn/Mc)
            | 0x0B01..=0x0B03
            | 0x0B3C
            | 0x0B3E..=0x0B44
            | 0x0B47..=0x0B48
            | 0x0B4B..=0x0B4D
            | 0x0B55..=0x0B57
            | 0x0B62..=0x0B63
            // Tamil (Mn/Mc)
            | 0x0B82
            | 0x0BBE..=0x0BC2
            | 0x0BC6..=0x0BC8
            | 0x0BCA..=0x0BCD
            | 0x0BD7
            // Telugu (Mn/Mc)
            | 0x0C00..=0x0C04
            | 0x0C3C
            | 0x0C3E..=0x0C44
            | 0x0C46..=0x0C48
            | 0x0C4A..=0x0C4D
            | 0x0C55..=0x0C56
            | 0x0C62..=0x0C63
            // Kannada (Mn/Mc)
            | 0x0C81..=0x0C83
            | 0x0CBC
            | 0x0CBE..=0x0CC4
            | 0x0CC6..=0x0CC8
            | 0x0CCA..=0x0CCD
            | 0x0CD5..=0x0CD6
            | 0x0CE2..=0x0CE3
            | 0x0CF3
            // Malayalam (Mn/Mc)
            | 0x0D00..=0x0D03
            | 0x0D3B..=0x0D3C
            | 0x0D3E..=0x0D44
            | 0x0D46..=0x0D48
            | 0x0D4A..=0x0D4D
            | 0x0D57
            | 0x0D62..=0x0D63
            // Thai (Mn)
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            // Combining Diacritical Marks Extended / Supplement & Vedic Extensions
            | 0x1AB0..=0x1AFF
            | 0x1CD0..=0x1CD2
            | 0x1CD4..=0x1CE8
            | 0x1CED
            | 0x1CF4
            | 0x1CF7..=0x1CF9
            | 0x1DC0..=0x1DFF
            // ZWNJ / ZWJ and Combining Marks for Symbols
            | 0x200C..=0x200D
            | 0x20D0..=0x20FF
            // Devanagari Extended & Meetei Mayek Extensions / Meetei Mayek (including U+ABEC, U+ABED)
            | 0xA8E0..=0xA8F1
            | 0xA8FF
            | 0xAAEB..=0xAAEF
            | 0xAAF5..=0xAAF6
            | 0xABE3..=0xABEA
            | 0xABEC..=0xABED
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
    fn chunker_isolates_indic_scripts_while_preserving_combining_marks_dandas_and_meetei_marks() {
        let chunker = ScriptChunker::new();
        let sample = concat!(
            "हिन्दी क्षे\u{200D}त्र। ",
            "বাংলা অসমীয়া। ",
            "ਪੰਜਾਬੀ ਸੱਤ। ",
            "ગુજરાતી ",
            "ଓଡ଼ିଆ ",
            "தமிழ் ",
            "తెలుగు ",
            "ಕನ್ನಡ ",
            "മലയാളം അവ\u{0D28}\u{0D4D}\u{200D} ",
            "ᱥᱟᱱᱛᱟᱲᱤ᱾ ",
            "ꯀ\u{ABE5}\u{ABEC}ꯂ\u{ABED}ꯃ꯫ ",
            "سنڌي ڪتاب۔"
        );

        let ranges = chunker.chunk(sample);
        let slices: Vec<&str> = ranges.iter().map(|r| &sample[r.clone()]).collect();
        assert_eq!(
            slices,
            vec![
                "हिन्दी क्षे\u{200D}त्र। ",
                "বাংলা অসমীয়া। ",
                "ਪੰਜਾਬੀ ਸੱਤ। ",
                "ગુજરાતી ",
                "ଓଡ଼ିଆ ",
                "தமிழ் ",
                "తెలుగు ",
                "ಕನ್ನಡ ",
                "മലയാളം അവ\u{0D28}\u{0D4D}\u{200D} ",
                "ᱥᱟᱱᱛᱟᱲᱤ᱾ ",
                "ꯀ\u{ABE5}\u{ABEC}ꯂ\u{ABED}ꯃ꯫ ",
                "سنڌي ڪتاب۔",
            ]
        );
        let reconstructed: String = slices.concat();
        assert_eq!(reconstructed, sample);

        // Verify U+ABEC (Lum Iyek) and U+ABED (Apun Iyek) never split a Meetei Mayek word.
        let meetei_word = "ꯀ\u{ABEC}ꯂ\u{ABED}ꯃ";
        assert_eq!(chunker.chunk(meetei_word), vec![0..meetei_word.len()]);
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
