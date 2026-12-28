//! Offline pluggable `spacy-resf` registry assembly, `.cfg` pipeline, `Matcher`, and `DocBin` round-trip example.
//!
//! Run with: `cargo run --example pipeline_integration`

#![deny(unsafe_code)]

use std::sync::Arc;

use morpheme_segmentation::{
    SEGMENTER_TOKENIZER_FACTORY, get_token_morphemes, register_morpheme_extensions,
    register_segmenter_languages, register_segmenter_registries,
};
use spacy_core::tokens::{DEFAULT_DOCBIN_ATTRS, DocBin};
use spacy_infra::config::Config;
use spacy_infra::error::Result;
use spacy_infra::registry::RegistryHub;
use spacy_language::{FromConfigOptions, Language, LanguageRegistry};
use spacy_rules::{Matcher, TokenPattern, builtin_factory_registry};

fn main() -> Result<()> {
    let mut lang_registry = LanguageRegistry::new();
    register_segmenter_languages(&mut lang_registry)?;

    let factory_registry = builtin_factory_registry()?;

    let mut registry_hub = RegistryHub::new();
    register_segmenter_registries(&mut registry_hub)?;
    assert_eq!(
        SEGMENTER_TOKENIZER_FACTORY,
        "morpheme_segmentation.SegmenterTokenizer.v1"
    );
    assert!(registry_hub.contains("tokenizers", SEGMENTER_TOKENIZER_FACTORY));

    let cfg_str = r#"
[nlp]
lang = "ko"
pipeline = ["sentencizer"]

[nlp.tokenizer]
@tokenizers = "morpheme_segmentation.SegmenterTokenizer.v1"
lang = "ko"
granularity = "morpheme_split"

[components]

[components.sentencizer]
factory = "sentencizer"
"#;
    let cfg = Config::from_str(cfg_str)?;
    let nlp = Language::from_config_with_options(
        &cfg,
        FromConfigOptions {
            lang_registry: Some(&lang_registry),
            factory_registry: Some(&factory_registry),
            registry_hub: Some(&registry_hub),
            ..FromConfigOptions::default()
        },
    )?;
    register_morpheme_extensions(nlp.vocab(), false)?;

    let input = "서울 타워 근처에 살고 있습니다! 오늘 날씨가 매우 좋습니다.";
    let doc = nlp.call(input)?;
    assert_eq!(doc.text(), input);
    assert_eq!(doc.sents()?.len(), 2);

    let first_tok = doc.get(0).expect("non-empty segmented document");
    assert!(!get_token_morphemes(first_tok)?.is_empty());

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher.add(
        "SEOUL_TOWER",
        vec![vec![
            TokenPattern::new().with_orth("서울"),
            TokenPattern::new().with_orth("타워"),
        ]],
    )?;
    matcher.add(
        "GOOD_ADJ",
        vec![vec![TokenPattern::new().with_lemma("좋다")]],
    )?;
    let matches = matcher.call(&doc)?;
    assert_eq!(matches.len(), 2);

    let mut bin = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true)?;
    bin.add(&doc)?;
    let bytes = bin.to_bytes()?;

    let restored = DocBin::from_bytes(&bytes)?.get_docs(Arc::clone(nlp.vocab()))?;
    assert_eq!(restored.len(), 1);
    assert_eq!(restored[0].text(), input);
    assert_eq!(restored[0].sents()?.len(), 2);

    println!(
        "pipeline_integration ok: {} tokens, {} sents, {} matches, {} DocBin bytes",
        restored[0].len(),
        restored[0].sents()?.len(),
        matches.len(),
        bytes.len()
    );
    Ok(())
}
