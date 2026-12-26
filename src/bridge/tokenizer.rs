//! Polymorphic `DocTokenizer` adapter (`SegmenterDocTokenizer`) wrapping a [`RawSegmenter`].
//!
//! Connects Stages 0–3 ([`run_segmentation_pipeline`]) with Stage 4 ([`build_lossless_doc`]),
//! provides deterministic `(rule_tag, slice)` diagnostics via [`DocTokenizer::explain`], and
//! branches serialization capability (`is_serializable`) between in-memory/bundled mode (`true`)
//! and external large-file reference mode (`false`).

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};
use spacy_language::tokenizer::DocTokenizer;

use crate::bridge::doc_builder::build_lossless_doc;
use crate::engines::{RawSegmenter, SegmentationGranularity, run_segmentation_pipeline};
use crate::limits::SegmenterLimits;

// DD:F-4 — Statically assert Send + Sync on SegmenterDocTokenizer for lock-free concurrent pipelines.
// DD:DQ-14 — Implement DocTokenizer, deterministic explain(), and serializable state branching.

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SegmenterDocTokenizer>();
};

/// `spacy_language::tokenizer::DocTokenizer` adapter executing a [`RawSegmenter`].
///
/// # Thread Safety & Determinism
///
/// Holds immutable `Arc<Vocab>` and `Arc<dyn RawSegmenter>` handles (`Send + Sync`), enabling
/// lock-free concurrent `Language::call` and `Language::pipe_with_options` execution across OS threads.
pub struct SegmenterDocTokenizer {
    vocab: Arc<Vocab>,
    segmenter: Arc<dyn RawSegmenter>,
    granularity: SegmentationGranularity,
    limits: SegmenterLimits,
    serializable: bool,
}

impl fmt::Debug for SegmenterDocTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SegmenterDocTokenizer")
            .field("lang", &self.segmenter.lang_code())
            .field("granularity", &self.granularity)
            .field("limits", &self.limits)
            .field("serializable", &self.serializable)
            .finish_non_exhaustive()
    }
}

impl SegmenterDocTokenizer {
    /// Creates an in-memory/bundled [`SegmenterDocTokenizer`] (`serializable = true`) using
    /// `segmenter.default_granularity()` and [`SegmenterLimits::default`].
    #[must_use]
    pub fn new(vocab: Arc<Vocab>, segmenter: Arc<dyn RawSegmenter>) -> Self {
        let granularity = segmenter.default_granularity();
        Self::with_options(
            vocab,
            segmenter,
            granularity,
            SegmenterLimits::default(),
            true,
        )
    }

    /// Creates a [`SegmenterDocTokenizer`] with explicit granularity, limits, and serializability flag.
    ///
    /// Pass `serializable = false` when `segmenter` references external unbundled lexicon files on disk.
    #[must_use]
    pub fn with_options(
        vocab: Arc<Vocab>,
        segmenter: Arc<dyn RawSegmenter>,
        granularity: SegmentationGranularity,
        limits: SegmenterLimits,
        serializable: bool,
    ) -> Self {
        Self {
            vocab,
            segmenter,
            granularity,
            limits,
            serializable,
        }
    }

    /// Returns a shared reference to the backing [`Vocab`].
    #[must_use]
    pub const fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Borrows the underlying [`RawSegmenter`].
    #[must_use]
    pub fn segmenter(&self) -> &dyn RawSegmenter {
        self.segmenter.as_ref()
    }

    #[must_use]
    pub(crate) const fn segmenter_arc(&self) -> &Arc<dyn RawSegmenter> {
        &self.segmenter
    }

    /// Returns the configured [`SegmentationGranularity`].
    #[must_use]
    pub const fn granularity(&self) -> SegmentationGranularity {
        self.granularity
    }

    /// Updates the output [`SegmentationGranularity`].
    pub fn set_granularity(&mut self, granularity: SegmentationGranularity) {
        self.granularity = granularity;
    }

    /// Returns the active [`SegmenterLimits`].
    #[must_use]
    pub const fn limits(&self) -> &SegmenterLimits {
        &self.limits
    }

    /// Updates the active [`SegmenterLimits`].
    pub fn set_limits(&mut self, limits: SegmenterLimits) {
        self.limits = limits;
    }

    /// Updates whether this tokenizer permits binary/disk state serialization.
    pub fn set_serializable(&mut self, serializable: bool) {
        self.serializable = serializable;
    }
}

impl DocTokenizer for SegmenterDocTokenizer {
    fn tokenize(&self, text: &str) -> Result<Doc> {
        let spans = run_segmentation_pipeline(
            self.segmenter.as_ref(),
            text,
            self.granularity,
            &self.limits,
        )?;
        build_lossless_doc(Arc::clone(&self.vocab), text, &spans)
    }

    fn explain(&self, text: &str) -> Result<Vec<(String, String)>> {
        let spans = run_segmentation_pipeline(
            self.segmenter.as_ref(),
            text,
            self.granularity,
            &self.limits,
        )?;
        let mut out = Vec::with_capacity(spans.len());
        for span in spans {
            out.push((
                String::from(span.rule_tag),
                String::from(&text[span.orig_span]),
            ));
        }
        Ok(out)
    }

    fn is_serializable(&self) -> bool {
        self.serializable
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        if !self.serializable {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "SegmenterDocTokenizer referencing external resources is not serializable",
                ),
            });
        }

        let mut map = BTreeMap::new();
        map.insert(
            String::from("lang"),
            ExtValue::String(String::from(self.segmenter.lang_code())),
        );
        if !is_excluded("granularity", exclude) {
            map.insert(
                String::from("granularity"),
                ExtValue::String(String::from(self.granularity.as_str())),
            );
        }
        if !is_excluded("limits", exclude) {
            let max_in = i64::try_from(self.limits.max_input_bytes).map_err(|_| {
                SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from("max_input_bytes exceeds i64::MAX"),
                }
            })?;
            let max_res = i64::try_from(self.limits.max_resource_bytes).map_err(|_| {
                SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from("max_resource_bytes exceeds i64::MAX"),
                }
            })?;
            let max_lex = i64::try_from(self.limits.max_lexicon_entries).map_err(|_| {
                SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from("max_lexicon_entries exceeds i64::MAX"),
                }
            })?;
            let max_lat = i64::try_from(self.limits.max_lattice_edges_per_chunk).map_err(|_| {
                SpacyError::Serialization {
                    format: "msgpack",
                    message: String::from("max_lattice_edges_per_chunk exceeds i64::MAX"),
                }
            })?;

            map.insert(String::from("max_input_bytes"), ExtValue::Int(max_in));
            map.insert(String::from("max_resource_bytes"), ExtValue::Int(max_res));
            map.insert(String::from("max_lexicon_entries"), ExtValue::Int(max_lex));
            map.insert(
                String::from("max_lattice_edges_per_chunk"),
                ExtValue::Int(max_lat),
            );
        }

        msgpack_dumps(&ExtValue::Map(map))
    }

    #[allow(clippy::wrong_self_convention)]
    fn from_bytes(&mut self, data: &[u8], exclude: &[&str]) -> Result<()> {
        if !self.serializable {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "SegmenterDocTokenizer referencing external resources is not serializable",
                ),
            });
        }

        let decoded: ExtValue = msgpack_loads(data)?;
        let ExtValue::Map(map) = decoded else {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from("expected MessagePack map for SegmenterDocTokenizer payload"),
            });
        };

        if let Some(ExtValue::String(saved_lang)) = map.get("lang")
            && saved_lang != self.segmenter.lang_code()
        {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: format!(
                    "serialized tokenizer language '{saved_lang}' does not match active segmenter language '{}'",
                    self.segmenter.lang_code()
                ),
            });
        }

        if !is_excluded("granularity", exclude)
            && let Some(ExtValue::String(raw_gran)) = map.get("granularity")
        {
            self.granularity = SegmentationGranularity::parse(raw_gran).map_err(|e| {
                SpacyError::Serialization {
                    format: "msgpack",
                    message: e.to_string(),
                }
            })?;
        }

        if !is_excluded("limits", exclude) {
            if let Some(v) = extract_limit(&map, "max_input_bytes")? {
                self.limits.max_input_bytes = v;
            }
            if let Some(v) = extract_limit(&map, "max_resource_bytes")? {
                self.limits.max_resource_bytes = v;
            }
            if let Some(v) = extract_limit(&map, "max_lexicon_entries")? {
                self.limits.max_lexicon_entries = v;
            }
            if let Some(v) = extract_limit(&map, "max_lattice_edges_per_chunk")? {
                self.limits.max_lattice_edges_per_chunk = v;
            }
        }

        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

fn is_excluded(key: &str, exclude: &[&str]) -> bool {
    exclude.contains(&key)
}

fn extract_limit(map: &BTreeMap<String, ExtValue>, key: &str) -> Result<Option<usize>> {
    let Some(val) = map.get(key) else {
        return Ok(None);
    };
    match val {
        ExtValue::Int(n) if *n >= 0 => {
            usize::try_from(*n)
                .map(Some)
                .map_err(|_| SpacyError::Serialization {
                    format: "msgpack",
                    message: format!("limit '{key}' ({n}) exceeds platform usize"),
                })
        }
        _ => Err(SpacyError::Serialization {
            format: "msgpack",
            message: format!("expected non-negative integer for limit '{key}'"),
        }),
    }
}
