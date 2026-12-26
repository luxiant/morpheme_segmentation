//! Baseline English (`en`) language specification delegating directly to `spacy-resf-rules`.
//!
//! Avoids duplicating English punctuation, contraction, stop-word, or lexical-attribute
//! tables by forwarding directly to [`spacy_rules::EnLanguage`] via
//! [`spacy_rules::builtin_language_spec`].

use std::sync::Arc;

use spacy_infra::error::Result;
use spacy_language::defaults::LanguageSpec;

// DD:DQ-22 — Delegate English (en) directly to spacy_rules::lang without duplicating rule tables.
// DD:DQ-23 — Connect Archetype A English directly to the native spacy-resf-language Tokenizer pipeline.

/// Returns the canonical English [`LanguageSpec`] from `spacy-resf-rules`.
///
/// # Errors
///
/// Propagates [`spacy_infra::error::SpacyError`] if the upstream built-in specification lookup fails.
pub fn en_language_spec() -> Result<Arc<dyn LanguageSpec>> {
    spacy_rules::builtin_language_spec("en")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn en_language_spec_matches_upstream_spacy_rules_en_tokenization_exactly() {
        let sat_spec = en_language_spec().unwrap();
        assert_eq!(sat_spec.lang_code(), "en");

        let sat_defaults = sat_spec.defaults();
        let sat_vocab = sat_defaults.create_vocab().unwrap();
        let sat_tok = sat_defaults
            .create_tokenizer(Arc::clone(&sat_vocab))
            .unwrap();

        let upstream_nlp = spacy_rules::blank("en").unwrap();

        let samples = [
            "I'm sure he don't won't can't.",
            "Dr. Smith visited the U.S. (e.g. Apple's HQ).",
            "A 20-year plan at 9a.m.!",
            "Check https://spacy.io/usage — cost is €42 :-)",
        ];

        for sample in samples {
            let sat_doc = sat_tok.tokenize(sample).unwrap();
            let up_doc = upstream_nlp.call(sample).unwrap();
            assert_eq!(sat_doc.text(), sample);
            assert_eq!(sat_doc.len(), up_doc.len());

            for idx in 0..sat_doc.len() {
                let st = sat_doc.get(idx).unwrap();
                let ut = up_doc.get(idx).unwrap();
                assert_eq!(st.text(), ut.text());
                assert_eq!(st.whitespace_(), ut.whitespace_());
                assert_eq!(st.norm_().unwrap(), ut.norm_().unwrap());
                assert_eq!(st.like_num(), ut.like_num());
                assert_eq!(st.is_stop(), ut.is_stop());
            }

            assert_eq!(
                sat_tok.explain(sample).unwrap(),
                upstream_nlp.tokenizer().explain(sample).unwrap()
            );
        }
    }
}
