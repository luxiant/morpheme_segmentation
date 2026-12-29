//! Layer 5 integration adapters bridging low-level segmenters into `spacy-resf` pipelines.
//!
//! Provides lossless [`Doc`](spacy_core::Doc) assembly ([`build_lossless_doc`]), the polymorphic
//! [`SegmenterDocTokenizer`] (`DocTokenizer` adapter), `Token._.morphemes` custom extension
//! registration ([`register_morpheme_extensions`]), and explicit `LanguageRegistry` /
//! `RegistryHub` integration ([`register_segmenter_languages`], [`register_segmenter_registries`],
//! [`blank`], [`blank_with_options`]).

pub mod doc_builder;
pub mod extensions;
pub mod registry;
pub mod tokenizer;

pub use doc_builder::build_lossless_doc;
#[cfg(feature = "archetype-a")]
pub use extensions::annotate_doc_with_paradigm_analyzer;
pub use extensions::{
    MORPHEMES_EXTENSION_NAME, MorphemeRecord, get_token_morphemes, morphemes_from_ext_value,
    morphemes_to_ext_value, register_morpheme_extensions, set_token_morphemes,
};
pub use registry::{
    BlankOptions, SEGMENTER_TOKENIZER_FACTORY, SegmenterLanguageSpec, blank, blank_with_options,
    get_segmenter_language_spec, language_with_segmenter, register_segmenter_languages,
    register_segmenter_registries,
};
pub use tokenizer::SegmenterDocTokenizer;
