//! Input size, external resource size, lexicon cardinality, and lattice edge bounds.
//!
//! Centralizes defensive execution limits in [`SegmenterLimits`] so untrusted inputs
//! and external dictionary files fail deterministically before exhausting memory.

use spacy_infra::error::{Result, SpacyError};

// DD:F-4 — Enforce explicit SegmenterLimits across input text, external resources, and lattice search.
// DD:DQ-11 — Fix default limits to 16 MiB input, 64 MiB resource, 1M entries, and 65,536 lattice edges.

/// Default maximum UTF-8 input byte length accepted per segmentation call (`16 MiB`).
pub const DEFAULT_MAX_INPUT_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum uncompressed byte size accepted for a runtime external resource (`64 MiB`).
pub const DEFAULT_MAX_RESOURCE_BYTES: usize = 64 * 1024 * 1024;

/// Default maximum number of entries accepted when loading a lexicon or rule file (`1,000,000`).
pub const DEFAULT_MAX_LEXICON_ENTRIES: usize = 1_000_000;

/// Default maximum number of candidate lattice edges evaluated per script chunk (`65,536`).
pub const DEFAULT_MAX_LATTICE_EDGES_PER_CHUNK: usize = 65_536;

/// Upper bounds governing input text length, runtime resource loading, and lattice search.
///
/// # Examples
///
/// ```rust
/// use morpheme_segmentation::limits::SegmenterLimits;
///
/// let limits = SegmenterLimits::new().with_max_input_bytes(8);
/// assert!(limits.validate_input_len("hello").is_ok());
/// assert!(limits.validate_input_len("012345678").is_err());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmenterLimits {
    /// Maximum UTF-8 byte length permitted for a single input text (`16 MiB` by default).
    pub max_input_bytes: usize,
    /// Maximum uncompressed byte size permitted when loading an external resource (`64 MiB` by default).
    pub max_resource_bytes: usize,
    /// Maximum number of entries permitted in an external lexicon or rule table (`1,000,000` by default).
    pub max_lexicon_entries: usize,
    /// Maximum number of lattice edges permitted within a single script chunk (`65,536` by default).
    pub max_lattice_edges_per_chunk: usize,
}

impl Default for SegmenterLimits {
    fn default() -> Self {
        Self::new()
    }
}

impl SegmenterLimits {
    /// Creates a [`SegmenterLimits`] configuration initialized to the canonical defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_input_bytes: DEFAULT_MAX_INPUT_BYTES,
            max_resource_bytes: DEFAULT_MAX_RESOURCE_BYTES,
            max_lexicon_entries: DEFAULT_MAX_LEXICON_ENTRIES,
            max_lattice_edges_per_chunk: DEFAULT_MAX_LATTICE_EDGES_PER_CHUNK,
        }
    }

    /// Returns a copy with `max_input_bytes` set to `limit`.
    #[must_use]
    pub const fn with_max_input_bytes(mut self, limit: usize) -> Self {
        self.max_input_bytes = limit;
        self
    }

    /// Returns a copy with `max_resource_bytes` set to `limit`.
    #[must_use]
    pub const fn with_max_resource_bytes(mut self, limit: usize) -> Self {
        self.max_resource_bytes = limit;
        self
    }

    /// Returns a copy with `max_lexicon_entries` set to `limit`.
    #[must_use]
    pub const fn with_max_lexicon_entries(mut self, limit: usize) -> Self {
        self.max_lexicon_entries = limit;
        self
    }

    /// Returns a copy with `max_lattice_edges_per_chunk` set to `limit`.
    #[must_use]
    pub const fn with_max_lattice_edges_per_chunk(mut self, limit: usize) -> Self {
        self.max_lattice_edges_per_chunk = limit;
        self
    }

    /// Validates that `text.len()` does not exceed [`Self::max_input_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `text.len() > self.max_input_bytes`.
    pub fn validate_input_len(&self, text: &str) -> Result<()> {
        if text.len() > self.max_input_bytes {
            return Err(SpacyError::InvalidInput(format!(
                "input text length ({} bytes) exceeds maximum allowed limit ({} bytes)",
                text.len(),
                self.max_input_bytes
            )));
        }
        Ok(())
    }

    /// Validates that an external resource byte length does not exceed [`Self::max_resource_bytes`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `byte_len > self.max_resource_bytes`.
    pub fn validate_resource_len(&self, byte_len: usize) -> Result<()> {
        if byte_len > self.max_resource_bytes {
            return Err(SpacyError::InvalidInput(format!(
                "resource payload size ({byte_len} bytes) exceeds maximum allowed limit ({} bytes)",
                self.max_resource_bytes
            )));
        }
        Ok(())
    }

    /// Validates that a lexicon entry count does not exceed [`Self::max_lexicon_entries`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `entry_count > self.max_lexicon_entries`.
    pub fn validate_entry_count(&self, entry_count: usize) -> Result<()> {
        if entry_count > self.max_lexicon_entries {
            return Err(SpacyError::InvalidInput(format!(
                "lexicon entry count ({entry_count}) exceeds maximum allowed limit ({})",
                self.max_lexicon_entries
            )));
        }
        Ok(())
    }

    /// Validates that a chunk's candidate lattice edge count does not exceed
    /// [`Self::max_lattice_edges_per_chunk`].
    ///
    /// # Errors
    ///
    /// Returns [`SpacyError::InvalidInput`] if `edge_count > self.max_lattice_edges_per_chunk`.
    pub fn validate_lattice_edges(&self, edge_count: usize) -> Result<()> {
        if edge_count > self.max_lattice_edges_per_chunk {
            return Err(SpacyError::InvalidInput(format!(
                "chunk lattice edge count ({edge_count}) exceeds maximum allowed limit ({})",
                self.max_lattice_edges_per_chunk
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_boundary_checks_enforce_exact_limits() {
        let defaults = SegmenterLimits::default();
        assert_eq!(defaults.max_input_bytes, 16 * 1024 * 1024);
        assert_eq!(defaults.max_resource_bytes, 64 * 1024 * 1024);
        assert_eq!(defaults.max_lexicon_entries, 1_000_000);
        assert_eq!(defaults.max_lattice_edges_per_chunk, 65_536);

        let tight = SegmenterLimits::new()
            .with_max_input_bytes(4)
            .with_max_resource_bytes(10)
            .with_max_lexicon_entries(2)
            .with_max_lattice_edges_per_chunk(3);

        assert!(tight.validate_input_len("abcd").is_ok());
        let err = tight.validate_input_len("abcde").unwrap_err();
        assert!(matches!(err, SpacyError::InvalidInput(_)));
        assert!(!err.to_string().contains("DD:"));

        assert!(tight.validate_resource_len(10).is_ok());
        assert!(matches!(
            tight.validate_resource_len(11),
            Err(SpacyError::InvalidInput(_))
        ));

        assert!(tight.validate_entry_count(2).is_ok());
        assert!(matches!(
            tight.validate_entry_count(3),
            Err(SpacyError::InvalidInput(_))
        ));

        assert!(tight.validate_lattice_edges(3).is_ok());
        assert!(matches!(
            tight.validate_lattice_edges(4),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
