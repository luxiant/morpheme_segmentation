//! Offline JSONL golden parity harness with byte-offset mismatch reporting.

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use common::DummyNormalizingSegmenter;
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::read_jsonl;
use spacy_language::tokenizer::DocTokenizer;
use spacy_segmenters::SegmenterDocTokenizer;

// DD:DQ-17 — Load offline JSONL parity fixtures and report exact byte-offset diffs on mismatch.

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParityFixture {
    input: String,
    expected_tokens: Vec<String>,
    expected_spaces: Vec<bool>,
    expected_lemmas: Vec<String>,
    upstream_version: String,
}

fn load_parity_fixtures(path: impl AsRef<Path>) -> Result<Vec<ParityFixture>> {
    let reader = read_jsonl::<ExtValue>(path)?;
    let mut out = Vec::new();
    for (idx, item) in reader.enumerate() {
        let val = item?;
        let ExtValue::Map(map) = val else {
            return Err(SpacyError::InvalidInput(format!(
                "record {idx}: expected JSON object"
            )));
        };
        out.push(parse_fixture_record(&map, idx)?);
    }
    Ok(out)
}

fn parse_fixture_record(map: &BTreeMap<String, ExtValue>, idx: usize) -> Result<ParityFixture> {
    let input = get_str(map, "input", idx)?;
    let upstream_version = get_str(map, "upstream_version", idx)?;
    let expected_tokens = get_str_list(map, "expected_tokens", idx)?;
    let expected_spaces = get_bool_list(map, "expected_spaces", idx)?;
    let expected_lemmas = get_str_list(map, "expected_lemmas", idx)?;

    if expected_tokens.len() != expected_spaces.len()
        || expected_tokens.len() != expected_lemmas.len()
    {
        return Err(SpacyError::InvalidInput(format!(
            "record {idx}: mismatched lengths across expected_tokens ({}), expected_spaces ({}), expected_lemmas ({})",
            expected_tokens.len(),
            expected_spaces.len(),
            expected_lemmas.len()
        )));
    }

    Ok(ParityFixture {
        input,
        expected_tokens,
        expected_spaces,
        expected_lemmas,
        upstream_version,
    })
}

fn get_str(map: &BTreeMap<String, ExtValue>, key: &str, idx: usize) -> Result<String> {
    match map.get(key) {
        Some(ExtValue::String(s)) => Ok(s.clone()),
        _ => Err(SpacyError::InvalidInput(format!(
            "record {idx}: missing string field '{key}'"
        ))),
    }
}

fn get_str_list(map: &BTreeMap<String, ExtValue>, key: &str, idx: usize) -> Result<Vec<String>> {
    let Some(ExtValue::Array(arr)) = map.get(key) else {
        return Err(SpacyError::InvalidInput(format!(
            "record {idx}: missing array field '{key}'"
        )));
    };
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        let ExtValue::String(s) = elem else {
            return Err(SpacyError::InvalidInput(format!(
                "record {idx}: non-string element in '{key}'"
            )));
        };
        out.push(s.clone());
    }
    Ok(out)
}

fn get_bool_list(map: &BTreeMap<String, ExtValue>, key: &str, idx: usize) -> Result<Vec<bool>> {
    let Some(ExtValue::Array(arr)) = map.get(key) else {
        return Err(SpacyError::InvalidInput(format!(
            "record {idx}: missing array field '{key}'"
        )));
    };
    let mut out = Vec::with_capacity(arr.len());
    for elem in arr {
        let ExtValue::Bool(flag) = elem else {
            return Err(SpacyError::InvalidInput(format!(
                "record {idx}: non-boolean element in '{key}'"
            )));
        };
        out.push(*flag);
    }
    Ok(out)
}

/// Compares `doc` against `fixture`, returning `None` on exact match or a diagnostic
/// byte-offset diff string on the first divergence.
fn verify_parity_case(doc: &Doc, fixture: &ParityFixture) -> Option<String> {
    if doc.text() != fixture.input {
        return Some(format!(
            "[{}] lossless text mismatch: expected {:?} ({} bytes), got {:?} ({} bytes)",
            fixture.upstream_version,
            fixture.input,
            fixture.input.len(),
            doc.text(),
            doc.text().len()
        ));
    }

    let actual_tokens: Vec<String> = doc.iter().map(|t| String::from(t.text())).collect();
    let actual_spaces: Vec<bool> = doc.iter().map(|t| !t.whitespace_().is_empty()).collect();
    let actual_lemmas: Vec<String> = doc
        .iter()
        .map(|t| t.lemma_().map(|s| s.to_string()).unwrap_or_default())
        .collect();

    let mut actual_byte_cursor = 0usize;
    let mut expected_byte_cursor = 0usize;
    let max_len = actual_tokens.len().max(fixture.expected_tokens.len());

    for i in 0..max_len {
        let act_tok = actual_tokens.get(i).map(String::as_str);
        let exp_tok = fixture.expected_tokens.get(i).map(String::as_str);
        let act_sp = actual_spaces.get(i).copied();
        let exp_sp = fixture.expected_spaces.get(i).copied();
        let act_lem = actual_lemmas.get(i).map(String::as_str);
        let exp_lem = fixture.expected_lemmas.get(i).map(String::as_str);

        if act_tok != exp_tok || act_sp != exp_sp || act_lem != exp_lem {
            let act_end = actual_byte_cursor + act_tok.map_or(0, str::len);
            let exp_end = expected_byte_cursor + exp_tok.map_or(0, str::len);
            return Some(format!(
                "[{}] parity mismatch at token[{i}] (actual bytes {actual_byte_cursor}..{act_end}, expected bytes {expected_byte_cursor}..{exp_end}):\n  actual   = token:{act_tok:?}, space:{act_sp:?}, lemma:{act_lem:?}\n  expected = token:{exp_tok:?}, space:{exp_sp:?}, lemma:{exp_lem:?}",
                fixture.upstream_version,
            ));
        }

        if let Some(t) = act_tok {
            actual_byte_cursor += t.len() + usize::from(act_sp.unwrap_or(false));
        }
        if let Some(t) = exp_tok {
            expected_byte_cursor += t.len() + usize::from(exp_sp.unwrap_or(false));
        }
    }

    None
}

#[test]
fn dummy_smoke_jsonl_parity_fixtures_pass_completely() {
    let fixture_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity/dummy_smoke.jsonl");
    let fixtures = load_parity_fixtures(&fixture_path).unwrap();
    assert_eq!(fixtures.len(), 6);

    let vocab = Arc::new(Vocab::new());
    let tokenizer = SegmenterDocTokenizer::new(vocab, Arc::new(DummyNormalizingSegmenter));

    for (idx, case) in fixtures.iter().enumerate() {
        let doc = tokenizer.tokenize(&case.input).unwrap();
        if let Some(diff) = verify_parity_case(&doc, case) {
            panic!("fixture #{idx} failed parity verification:\n{diff}");
        }
    }
}

#[test]
fn parity_diff_formatter_reports_exact_byte_offsets_on_divergence() {
    let vocab = Arc::new(Vocab::new());
    let tokenizer = SegmenterDocTokenizer::new(vocab, Arc::new(DummyNormalizingSegmenter));
    let doc = tokenizer.tokenize("Hello world").unwrap();

    let wrong_fixture = ParityFixture {
        input: String::from("Hello world"),
        expected_tokens: vec![
            String::from("Hello"),
            String::from("wor"),
            String::from("ld"),
        ],
        expected_spaces: vec![true, false, false],
        expected_lemmas: vec![
            String::from("hello"),
            String::from("wor"),
            String::from("ld"),
        ],
        upstream_version: String::from("dummy-normalizer-0.1.0"),
    };

    let diff = verify_parity_case(&doc, &wrong_fixture).expect("expected parity mismatch diff");
    assert!(diff.contains("token[1]"));
    assert!(diff.contains("actual bytes 6..11"));
    assert!(diff.contains("expected bytes 6..9"));
}
