//! Deterministic diagnostic records and formatting helpers for segmentation `explain()` output.
//!
//! Provides [`ExplainStep`] and conversion helpers used by Layer 5 tokenizer adapters
//! without coupling lower layers to `spacy_language::Language`.

use std::ops::Range;

// DD:DQ-9 — Isolate Layer 0 diagnostic primitives from spacy_language::Language.

/// Single diagnostic trace entry explaining why a byte span was emitted during segmentation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExplainStep {
    /// Identifier of the rule, dictionary lookup, or lattice transition that produced this token.
    pub rule_tag: String,
    /// Half-open UTF-8 byte offset range (`start..end`) in the original input text.
    pub orig_span: Range<usize>,
    /// Verbatim slice extracted from the original input text.
    pub text: String,
}

impl ExplainStep {
    /// Constructs a new [`ExplainStep`].
    #[must_use]
    pub fn new(
        rule_tag: impl Into<String>,
        orig_span: Range<usize>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            rule_tag: rule_tag.into(),
            orig_span,
            text: text.into(),
        }
    }

    /// Converts this step into the `(rule_tag, text)` pair expected by `DocTokenizer::explain`.
    #[must_use]
    pub fn into_pair(self) -> (String, String) {
        (self.rule_tag, self.text)
    }
}

/// Converts a slice of [`ExplainStep`] records into `(rule_tag, text)` pairs in input order.
#[must_use]
pub fn steps_to_pairs(steps: &[ExplainStep]) -> Vec<(String, String)> {
    steps
        .iter()
        .map(|s| (s.rule_tag.clone(), s.text.clone()))
        .collect()
}

/// Formats [`ExplainStep`] records as a deterministic multi-line trace table.
#[must_use]
pub fn format_explain_steps(steps: &[ExplainStep]) -> String {
    let mut lines = Vec::with_capacity(steps.len());
    for step in steps {
        lines.push(format!(
            "[{}..{}] {}\t{}",
            step.orig_span.start, step.orig_span.end, step.rule_tag, step.text
        ));
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explain_step_formatting_and_pair_conversion_are_deterministic() {
        let steps = vec![
            ExplainStep::new("ALPHA_WORD", 0..5, "Hello"),
            ExplainStep::new("PUNCT_SUFFIX", 5..6, "!"),
        ];
        assert_eq!(
            steps_to_pairs(&steps),
            vec![
                (String::from("ALPHA_WORD"), String::from("Hello")),
                (String::from("PUNCT_SUFFIX"), String::from("!")),
            ]
        );
        assert_eq!(
            format_explain_steps(&steps),
            "[0..5] ALPHA_WORD\tHello\n[5..6] PUNCT_SUFFIX\t!"
        );
        assert_eq!(
            steps[0].clone().into_pair(),
            (String::from("ALPHA_WORD"), String::from("Hello"))
        );
    }
}
