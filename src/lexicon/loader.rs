//! Size-bounded external dictionary, FST, and rule-file loader (`BoundedResourceLoader`).
//!
//! Enforces [`SegmenterLimits`] byte and entry caps during streaming reads, delegates zlib
//! decompression exclusively through `spacy_infra::serde::zlib_decompress_with_limit`, and
//! materializes all loaded buffers as immutable `Arc` slices without `unsafe` memory mapping.

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::zlib_decompress_with_limit;

use crate::limits::SegmenterLimits;

// DD:F-1 — Isolate copyleft and non-commercial assets behind runtime external loading.
// DD:F-4 — Load external resources into immutable Arc buffers under explicit SegmenterLimits.
// DD:DQ-4 — Support runtime external lexicon loading for copyleft or restricted-corpus languages.
// DD:DQ-5 — Enforce a 2 MiB uncompressed ceiling per language for bundled-dicts assets.
// DD:DQ-11 — Stream-enforce byte and entry limits and use spacy_infra::serde::zlib_decompress_with_limit.
// DD:rej:copyleft-noncommercial-bundling — Never bundle AGPL/GPL/LGPL or CC BY-NC-SA/BY-SA lexicons inside the crate.
// DD:rej:unsafe-mmap-loader — Reject unsafe memory-mapped file loading in favor of safe Arc buffers.

/// Maximum uncompressed byte size permitted for a single language's bundled dictionary (`2 MiB`).
pub const MAX_BUNDLED_DICT_BYTES: usize = 2 * 1024 * 1024;

/// Safe, limit-enforcing loader for external lexicons, FST tables, and compressed resources.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::lexicon::BoundedResourceLoader;
/// use morpheme_segmentation::limits::SegmenterLimits;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let loader = BoundedResourceLoader::new(SegmenterLimits::new().with_max_lexicon_entries(3));
/// let entries = loader.read_lines_from_reader("alpha\n# comment\nbeta\n".as_bytes())?;
/// assert_eq!(entries.len(), 2);
/// assert_eq!(entries[0].as_ref(), "alpha");
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BoundedResourceLoader {
    limits: SegmenterLimits,
}

impl BoundedResourceLoader {
    /// Creates a [`BoundedResourceLoader`] enforcing `limits`.
    #[must_use]
    pub const fn new(limits: SegmenterLimits) -> Self {
        Self { limits }
    }

    /// Returns the active [`SegmenterLimits`] enforced by this loader.
    #[must_use]
    pub const fn limits(&self) -> &SegmenterLimits {
        &self.limits
    }

    /// Validates that an embedded dictionary slice complies with [`MAX_BUNDLED_DICT_BYTES`] (`2 MiB`).
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `data.len() > MAX_BUNDLED_DICT_BYTES`.
    pub fn validate_bundled_dict_bytes(data: &[u8]) -> Result<()> {
        if data.len() > MAX_BUNDLED_DICT_BYTES {
            return Err(SpacyError::InvalidInput(format!(
                "bundled dictionary size ({} bytes) exceeds 2 MiB ceiling ({MAX_BUNDLED_DICT_BYTES} bytes)",
                data.len()
            )));
        }
        Ok(())
    }

    /// Reads raw bytes from `reader` while enforcing [`SegmenterLimits::max_resource_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] on underlying read failures or [`SpacyError::InvalidInput`]
    /// if the stream exceeds `max_resource_bytes`.
    pub fn read_bytes_from_reader<R: Read>(&self, reader: R) -> Result<Arc<[u8]>> {
        let cap = (self.limits.max_resource_bytes as u64).saturating_add(1);
        let mut limited = reader.take(cap);
        let mut buf = Vec::new();
        limited.read_to_end(&mut buf)?;
        self.limits.validate_resource_len(buf.len())?;
        Ok(Arc::from(buf))
    }

    /// Reads raw bytes from a local file at `path` while enforcing [`SegmenterLimits::max_resource_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] if opening or reading `path` fails, or [`SpacyError::InvalidInput`]
    /// if the file size exceeds `max_resource_bytes`.
    pub fn read_file_bytes(&self, path: impl AsRef<Path>) -> Result<Arc<[u8]>> {
        let file = File::open(path.as_ref())?;
        self.read_bytes_from_reader(file)
    }

    /// Decompresses a zlib-encoded payload using `spacy_infra::serde::zlib_decompress_with_limit`
    /// bounded by [`SegmenterLimits::max_resource_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Serialization`] if `compressed` is malformed or expands beyond
    /// `max_resource_bytes`.
    pub fn decompress_zlib_bytes(&self, compressed: &[u8]) -> Result<Arc<[u8]>> {
        let raw = zlib_decompress_with_limit(compressed, self.limits.max_resource_bytes)?;
        Ok(Arc::from(raw))
    }

    /// Streams non-empty, non-comment (`#`) UTF-8 lines from `reader`, enforcing both
    /// [`SegmenterLimits::max_resource_bytes`] and [`SegmenterLimits::max_lexicon_entries`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] on stream I/O or UTF-8 decoding errors, or
    /// [`SpacyError::InvalidInput`] if either the byte cap or entry count cap is exceeded.
    pub fn read_lines_from_reader<R: Read>(&self, reader: R) -> Result<Arc<[Box<str>]>> {
        let cap = (self.limits.max_resource_bytes as u64).saturating_add(1);
        let mut buf_reader = BufReader::new(reader.take(cap));
        let mut total_bytes = 0usize;
        let mut entries: Vec<Box<str>> = Vec::new();
        let mut line = String::new();

        loop {
            line.clear();
            let n = buf_reader.read_line(&mut line)?;
            if n == 0 {
                break;
            }
            total_bytes = total_bytes.saturating_add(n);
            self.limits.validate_resource_len(total_bytes)?;

            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.trim().is_empty() || trimmed.trim_start().starts_with('#') {
                continue;
            }

            let next_count = entries.len() + 1;
            self.limits.validate_entry_count(next_count)?;
            entries.push(trimmed.into());
        }

        Ok(Arc::from(entries))
    }

    /// Streams non-empty, non-comment UTF-8 lines from a local file at `path`.
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::Io`] if `path` cannot be read, or [`SpacyError::InvalidInput`]
    /// if byte or entry limits are exceeded.
    pub fn read_lines_from_file(&self, path: impl AsRef<Path>) -> Result<Arc<[Box<str>]>> {
        let file = File::open(path.as_ref())?;
        self.read_lines_from_reader(file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_infra::serde::zlib_compress;

    #[test]
    fn loader_enforces_byte_entry_bundled_and_zlib_limits() {
        assert!(BoundedResourceLoader::validate_bundled_dict_bytes(&[0_u8; 1024]).is_ok());
        assert!(matches!(
            BoundedResourceLoader::validate_bundled_dict_bytes(&vec![
                0_u8;
                MAX_BUNDLED_DICT_BYTES + 1
            ]),
            Err(SpacyError::InvalidInput(_))
        ));

        let limits = SegmenterLimits::new()
            .with_max_resource_bytes(32)
            .with_max_lexicon_entries(2);
        let loader = BoundedResourceLoader::new(limits);

        let ok_bytes = loader.read_bytes_from_reader(&b"hello"[..]).unwrap();
        assert_eq!(&*ok_bytes, b"hello");

        let too_big = vec![b'x'; 33];
        assert!(matches!(
            loader.read_bytes_from_reader(too_big.as_slice()),
            Err(SpacyError::InvalidInput(_))
        ));

        let ok_lines = loader
            .read_lines_from_reader(&b"# header\none\n\ntwo\n"[..])
            .unwrap();
        assert_eq!(ok_lines.len(), 2);

        assert!(matches!(
            loader.read_lines_from_reader(&b"a\nb\nc\n"[..]),
            Err(SpacyError::InvalidInput(_))
        ));

        let bomb = zlib_compress(&[b'a'; 128]).unwrap();
        assert!(matches!(
            loader.decompress_zlib_bytes(&bomb),
            Err(SpacyError::Serialization { format: "zlib", .. })
        ));

        let small_z = zlib_compress(b"safe payload").unwrap();
        assert_eq!(
            &*loader.decompress_zlib_bytes(&small_z).unwrap(),
            b"safe payload"
        );
    }
}
