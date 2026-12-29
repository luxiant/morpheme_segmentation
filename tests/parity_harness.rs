//! Offline JSONL golden parity harness with byte-offset mismatch reporting.

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use common::DummyNormalizingSegmenter;
use morpheme_segmentation::SegmenterDocTokenizer;
use spacy_core::tokens::DocBin;
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::read_jsonl;
use spacy_language::language::AddPipeOptions;
use spacy_language::tokenizer::DocTokenizer;

// DD:DQ-17 — Load offline JSONL parity fixtures and report exact byte-offset diffs on mismatch.
// DD:DQ-22 — Verify delegated English blank pipeline matches upstream spacy-resf-rules tokenization.
// DD:DQ-24 — Verify Western European Archetype A languages against offline spaCy v3.8.21 JSONL parity fixtures.
// DD:DQ-30 — Verify all 25 Archetype A languages (including 13 Slavic, Baltic, Greek, Latin, and Bengali packs) against offline JSONL parity fixtures.
// DD:DQ-35 — Verify Thai blank("th") pipeline against offline PyThaiNLP 5.4.1 newmm JSONL parity fixtures.
// DD:DQ-36 — Verify Chinese blank("zh") pipeline against offline Jieba 0.42.1 dict.txt.small non-HMM JSONL parity fixtures.
// DD:DQ-38 — Validate >= 25 clean-room JSONL parity cases, Doc::text() == input, Sentencizer, and DocBin round-trips for th and zh.
// DD:DQ-44 — Verify Vietnamese blank("vi") pipeline (tokens, spaces, norm_, Sentencizer, DocBin) against >= 25 clean-room JSONL parity fixtures.
// DD:DQ-49 — Verify Indonesian ("id") and Malay ("ms") blank pipelines against >= 25 Sastrawi ECS + spaCy v3.8.21 JSONL parity fixtures.
// DD:DQ-50 — Verify Tagalog ("tl") blank pipeline against >= 25 clean-room Wiktionary + spaCy v3.8.21 JSONL parity fixtures.
// DD:DQ-51 — Verify Persian ("fa") blank pipeline against >= 25 Hazm + spaCy v3.8.21 RTL JSONL parity fixtures.
// DD:DQ-52 — Verify Urdu ("ur") blank pipeline against >= 25 UrduHack + Wiktionary + spaCy v3.8.21 RTL JSONL parity fixtures.
// DD:DQ-53 — Verify simultaneous expected_tokens, expected_spaces, and expected_lemmas parity across active Archetype B ISO codes.
// DD:DQ-57 — Verify Hebrew ("he") blank pipeline against >= 25 clean-room Wiktionary + spaCy v3.8.21 RTL JSONL parity fixtures.
// DD:DQ-58 — Verify Arabic ("ar") blank pipeline against >= 25 Camel Morph MSA v1.0 + spaCy v3.8.21 RTL JSONL parity fixtures.
// DD:DQ-59 — Verify simultaneous expected_tokens, expected_spaces, expected_lemmas, Sentencizer, and DocBin round-trips for he and ar.
// DD:DQ-63 — Verify Turkish ("tr") blank pipeline against >= 25 Zemberek + spaCy v3.8.21 JSONL parity fixtures.
// DD:DQ-64 — Verify Finnish ("fi") blank pipeline against >= 25 clean-room Kotus 2024 + spaCy v3.8.21 JSONL parity fixtures.
// DD:DQ-65 — Verify Hungarian ("hu") blank pipeline against >= 25 clean-room Wiktionary + spaCy v3.8.21 JSONL parity fixtures.
// DD:DQ-66 — Verify simultaneous expected_tokens, expected_spaces, expected_lemmas, Sentencizer, and DocBin round-trips across tr, fi, and hu.
// DD:DQ-70 — Verify Korean ("ko") blank pipeline default MorphemeSplit segmentation, irregular predicate lemmas, and colloquial norms.
// DD:DQ-73 — Verify >= 28 Korean offline golden JSONL parity fixtures, Sentencizer, and DocBin round-trips.
// DD:DQ-77 — Verify Japanese ("ja") blank pipeline default MorphemeSplit (SplitMode::A) hybrid JUMAN 7.0 + Sudachi segmentation and katuyou lemmas.
// DD:DQ-79 — Verify >= 28 Japanese offline golden JSONL parity fixtures, Sentencizer, and DocBin round-trips, completing all 40 ISO parity suites.
// DD:DQ-93 — Verify 7 Indo-Aryan rule-pack languages (hi, mr, gu, pa, or, as, ne) against >= 20 offline golden JSONL parity fixtures each.
// DD:DQ-97 — Verify Sanskrit ("sa") blank pipeline against >= 25 Devanagari sandhi and sup/tin offline golden JSONL parity fixtures.
// DD:DQ-98 — Verify Tamil ("ta") blank pipeline against >= 25 Nannool reverse-punarchi and clitic offline golden JSONL parity fixtures.
// DD:DQ-99 — Verify Malayalam ("ml") blank pipeline against >= 25 smc/mlmorph + spaCy offline golden JSONL parity fixtures.
// DD:DQ-100 — Verify Telugu ("te") and Kannada ("kn") blank pipelines against >= 25 Dravidian sandhi/oblique offline golden JSONL parity fixtures.
// DD:DQ-101 — Verify simultaneous expected_tokens, expected_spaces, expected_lemmas, Sentencizer, and DocBin round-trips across all 52 active ISO codes.
// DD:DQ-105 — Verify Sindhi ("sd") and Kashmiri ("ks") dual-script RTL Perso-Arabic and Devanagari offline golden JSONL parity fixtures.
// DD:DQ-106 — Verify Santali ("sat") Ol Chiki and Manipuri ("mni") Meetei Mayek offline golden JSONL parity fixtures.
// DD:DQ-107 — Verify Konkani ("gom"), Maithili ("mai"), Dogri ("doi"), and Bodo ("brx") offline golden JSONL parity fixtures, completing all 60 canonical ISO parity suites.

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParityFixture {
    input: String,
    expected_tokens: Vec<String>,
    expected_spaces: Vec<bool>,
    expected_lemmas: Vec<String>,
    expected_norms: Option<Vec<String>>,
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
    let expected_norms = if map.contains_key("expected_norms") {
        Some(get_str_list(map, "expected_norms", idx)?)
    } else {
        None
    };

    if expected_tokens.len() != expected_spaces.len()
        || expected_tokens.len() != expected_lemmas.len()
        || expected_norms
            .as_ref()
            .is_some_and(|norms| norms.len() != expected_tokens.len())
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
        expected_norms,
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
    let actual_norms: Vec<String> = doc
        .iter()
        .map(|t| t.norm_().map(|s| s.to_string()).unwrap_or_default())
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
        let norm_mismatch = fixture.expected_norms.as_ref().is_some_and(|norms| {
            actual_norms.get(i).map(String::as_str) != norms.get(i).map(String::as_str)
        });

        if act_tok != exp_tok || act_sp != exp_sp || act_lem != exp_lem || norm_mismatch {
            let act_end = actual_byte_cursor + act_tok.map_or(0, str::len);
            let exp_end = expected_byte_cursor + exp_tok.map_or(0, str::len);
            let act_norm = actual_norms.get(i).map(String::as_str);
            let exp_norm = fixture
                .expected_norms
                .as_ref()
                .and_then(|n| n.get(i).map(String::as_str));
            return Some(format!(
                "[{}] parity mismatch at token[{i}] (actual bytes {actual_byte_cursor}..{act_end}, expected bytes {expected_byte_cursor}..{exp_end}):\n  actual   = token:{act_tok:?}, space:{act_sp:?}, lemma:{act_lem:?}, norm:{act_norm:?}\n  expected = token:{exp_tok:?}, space:{exp_sp:?}, lemma:{exp_lem:?}, norm:{exp_norm:?}",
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
        expected_norms: None,
        upstream_version: String::from("dummy-normalizer-0.1.0"),
    };

    let diff = verify_parity_case(&doc, &wrong_fixture).expect("expected parity mismatch diff");
    assert!(diff.contains("token[1]"));
    assert!(diff.contains("actual bytes 6..11"));
    assert!(diff.contains("expected bytes 6..9"));
}

#[allow(dead_code)]
fn run_language_parity_suite(lang_code: &str, min_records: usize) {
    run_language_parity_suite_with_upstream(lang_code, min_records, "spacy-3.8.21");
}

#[allow(dead_code)]
fn run_language_parity_suite_with_upstream(
    lang_code: &str,
    min_records: usize,
    expected_upstream: &str,
) {
    let fixture_rel = format!("tests/fixtures/parity/{lang_code}.jsonl");
    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR")).join(&fixture_rel);
    let fixtures = load_parity_fixtures(&fixture_path).unwrap();
    assert!(
        fixtures.len() >= min_records,
        "expected at least {min_records} records in {fixture_rel}, found {}",
        fixtures.len()
    );

    let mut nlp = morpheme_segmentation::blank(lang_code).unwrap();
    nlp.add_pipe("sentencizer", AddPipeOptions::default())
        .unwrap();

    let mut bin = DocBin::new();
    let mut failures = Vec::new();
    for (idx, case) in fixtures.iter().enumerate() {
        assert_eq!(case.upstream_version, expected_upstream);
        let doc = nlp.call(&case.input).unwrap();
        if let Some(diff) = verify_parity_case(&doc, case) {
            failures.push(format!("{lang_code} fixture #{idx}:\n{diff}"));
        }
        let sents = doc.sents().unwrap();
        if !doc.is_empty() && doc.iter().any(|t| !t.is_space()) {
            assert!(
                !sents.is_empty(),
                "{lang_code} fixture #{idx} produced zero sentences for non-space input"
            );
        }
        bin.add(&doc).unwrap();
    }
    assert!(
        failures.is_empty(),
        "{lang_code} parity failures ({}):\n{}",
        failures.len(),
        failures.join("\n\n")
    );

    let payload = bin.to_bytes().unwrap();
    let restored = DocBin::from_bytes(&payload)
        .unwrap()
        .get_docs(Arc::clone(nlp.vocab()))
        .unwrap();
    assert_eq!(restored.len(), fixtures.len());
    for (restored_doc, case) in restored.iter().zip(fixtures.iter()) {
        assert_eq!(restored_doc.text(), case.input);
        assert_eq!(restored_doc.len(), case.expected_tokens.len());
    }
}

#[cfg(feature = "lang-en")]
#[test]
fn parity_en_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("en", 20);

    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parity/en.jsonl");
    let fixtures = load_parity_fixtures(&fixture_path).unwrap();
    let sat_nlp = morpheme_segmentation::blank("en").unwrap();
    let rules_nlp = spacy_rules::blank("en").unwrap();
    for case in &fixtures {
        let sat_doc = sat_nlp.call(&case.input).unwrap();
        let rules_doc = rules_nlp.call(&case.input).unwrap();
        let sat_toks: Vec<&str> = sat_doc.iter().map(|t| t.text()).collect();
        let rules_toks: Vec<&str> = rules_doc.iter().map(|t| t.text()).collect();
        assert_eq!(sat_toks, rules_toks);
    }
}

#[cfg(feature = "lang-es")]
#[test]
fn parity_es_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("es", 20);
}

#[cfg(feature = "lang-fr")]
#[test]
fn parity_fr_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("fr", 20);
}

#[cfg(feature = "lang-it")]
#[test]
fn parity_it_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("it", 20);
}

#[cfg(feature = "lang-pt")]
#[test]
fn parity_pt_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("pt", 20);
}

#[cfg(feature = "lang-ca")]
#[test]
fn parity_ca_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("ca", 20);
}

#[cfg(feature = "lang-ro")]
#[test]
fn parity_ro_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("ro", 20);
}

#[cfg(feature = "lang-de")]
#[test]
fn parity_de_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("de", 20);
}

#[cfg(feature = "lang-nl")]
#[test]
fn parity_nl_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("nl", 20);
}

#[cfg(feature = "lang-da")]
#[test]
fn parity_da_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("da", 20);
}

#[cfg(feature = "lang-nb")]
#[test]
fn parity_nb_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("nb", 20);
}

#[cfg(feature = "lang-sv")]
#[test]
fn parity_sv_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("sv", 20);
}

#[cfg(feature = "lang-pl")]
#[test]
fn parity_pl_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("pl", 20);
}

#[cfg(feature = "lang-cs")]
#[test]
fn parity_cs_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("cs", 20);
}

#[cfg(feature = "lang-sk")]
#[test]
fn parity_sk_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("sk", 20);
}

#[cfg(feature = "lang-hr")]
#[test]
fn parity_hr_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("hr", 20);
}

#[cfg(feature = "lang-sl")]
#[test]
fn parity_sl_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("sl", 20);
}

#[cfg(feature = "lang-ru")]
#[test]
fn parity_ru_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("ru", 20);
}

#[cfg(feature = "lang-uk")]
#[test]
fn parity_uk_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("uk", 20);
}

#[cfg(feature = "lang-bg")]
#[test]
fn parity_bg_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("bg", 20);
}

#[cfg(feature = "lang-mk")]
#[test]
fn parity_mk_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("mk", 20);
}

#[cfg(feature = "lang-lt")]
#[test]
fn parity_lt_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("lt", 20);
}

#[cfg(feature = "lang-el")]
#[test]
fn parity_el_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("el", 20);
}

#[cfg(feature = "lang-la")]
#[test]
fn parity_la_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("la", 20);
}

#[cfg(feature = "lang-bn")]
#[test]
fn parity_bn_matches_upstream_spacy_fixtures() {
    run_language_parity_suite("bn", 20);
}

#[cfg(all(feature = "lang-th", feature = "bundled-dicts"))]
#[test]
fn parity_th_matches_upstream_pythainlp_newmm_fixtures() {
    run_language_parity_suite_with_upstream("th", 25, "pythainlp-5.4.1-newmm");
}

#[cfg(all(feature = "lang-zh", feature = "bundled-dicts"))]
#[test]
fn parity_zh_matches_upstream_jieba_no_hmm_fixtures() {
    run_language_parity_suite_with_upstream("zh", 25, "jieba-0.42.1-dict.txt.small-no-hmm");
}

#[cfg(all(feature = "lang-vi", feature = "bundled-dicts"))]
#[test]
fn parity_vi_matches_clean_room_wiktionary_bimm_fixtures() {
    run_language_parity_suite_with_upstream("vi", 25, "wiktionary-cc-by-sa-4.0-bimm-v1");
}

#[cfg(all(feature = "lang-id", feature = "bundled-dicts"))]
#[test]
fn parity_id_matches_sastrawi_spacy_clitic_fixtures() {
    run_language_parity_suite_with_upstream("id", 25, "sastrawi-1.2.0-spacy-3.8.21-clitic-v1");
}

#[cfg(all(feature = "lang-ms", feature = "bundled-dicts"))]
#[test]
fn parity_ms_matches_sastrawi_spacy_clitic_fixtures() {
    run_language_parity_suite_with_upstream("ms", 25, "sastrawi-1.2.0-spacy-3.8.21-clitic-v1");
}

#[cfg(all(feature = "lang-tl", feature = "bundled-dicts"))]
#[test]
fn parity_tl_matches_clean_room_wiktionary_spacy_fixtures() {
    run_language_parity_suite_with_upstream("tl", 25, "cleanroom-tl-spacy-3.8.21-clitic-v1");
}

#[cfg(all(feature = "lang-fa", feature = "bundled-dicts"))]
#[test]
fn parity_fa_matches_hazm_spacy_clitic_fixtures() {
    run_language_parity_suite_with_upstream("fa", 25, "hazm-0.10-spacy-3.8.21-clitic-v1");
}

#[cfg(all(feature = "lang-ur", feature = "bundled-dicts"))]
#[test]
fn parity_ur_matches_urduhack_kaikki_spacy_fixtures() {
    run_language_parity_suite_with_upstream("ur", 25, "urduhack-1.1.1-kaikki-spacy-3.8.21-v1");
}

#[cfg(all(feature = "lang-he", feature = "bundled-dicts"))]
#[test]
fn parity_he_matches_clean_room_wiktionary_spacy_fixtures() {
    run_language_parity_suite_with_upstream(
        "he",
        25,
        "wiktionary-cc-by-sa-4.0-spacy-3.8.21-clitic-v1",
    );
}

#[cfg(all(feature = "lang-ar", feature = "bundled-dicts"))]
#[test]
fn parity_ar_matches_camel_morph_spacy_fixtures() {
    run_language_parity_suite_with_upstream("ar", 25, "camel-morph-msa-1.0-spacy-3.8.21-clitic-v1");
}

#[cfg(all(feature = "lang-tr", feature = "bundled-dicts"))]
#[test]
fn parity_tr_matches_zemberek_spacy_clitic_fixtures() {
    run_language_parity_suite_with_upstream("tr", 25, "zemberek-0.17.1-spacy-3.8.21-clitic-v1");
}

#[cfg(all(feature = "lang-fi", feature = "bundled-dicts"))]
#[test]
fn parity_fi_matches_kotus_spacy_clitic_fixtures() {
    run_language_parity_suite_with_upstream("fi", 25, "kotus-2024-spacy-3.8.21-clitic-v1");
}

#[cfg(all(feature = "lang-hu", feature = "bundled-dicts"))]
#[test]
fn parity_hu_matches_wiktionary_spacy_clitic_fixtures() {
    run_language_parity_suite_with_upstream(
        "hu",
        25,
        "wiktionary-cc-by-sa-4.0-spacy-3.8.21-clitic-v1",
    );
}

#[cfg(all(feature = "lang-ko", feature = "bundled-dicts"))]
#[test]
fn parity_ko_matches_okt_spacy_morpheme_fixtures() {
    run_language_parity_suite_with_upstream("ko", 28, "okt-2.3.1-spacy-3.8.21-morpheme-v1");
}

#[cfg(all(feature = "lang-ja", feature = "bundled-dicts"))]
#[test]
fn parity_ja_matches_juman_sudachi_spacy_morpheme_fixtures() {
    run_language_parity_suite_with_upstream("ja", 28, "juman-7.0-sudachi-spacy-3.8.21-morpheme-v1");
}

#[cfg(feature = "lang-hi")]
#[test]
fn parity_hi_matches_spacy_indic_fixtures() {
    run_language_parity_suite_with_upstream("hi", 20, "spacy-3.8.14-indic-v1");
}

#[cfg(feature = "lang-mr")]
#[test]
fn parity_mr_matches_spacy_indic_fixtures() {
    run_language_parity_suite_with_upstream("mr", 20, "spacy-3.8.14-indic-v1");
}

#[cfg(feature = "lang-gu")]
#[test]
fn parity_gu_matches_spacy_indic_fixtures() {
    run_language_parity_suite_with_upstream("gu", 20, "spacy-3.8.14-indic-v1");
}

#[cfg(feature = "lang-pa")]
#[test]
fn parity_pa_matches_clean_room_indic_fixtures() {
    run_language_parity_suite_with_upstream("pa", 20, "cleanroom-indic-kaikki-v1");
}

#[cfg(feature = "lang-or")]
#[test]
fn parity_or_matches_clean_room_indic_fixtures() {
    run_language_parity_suite_with_upstream("or", 20, "cleanroom-indic-kaikki-v1");
}

#[cfg(feature = "lang-as")]
#[test]
fn parity_as_matches_clean_room_indic_fixtures() {
    run_language_parity_suite_with_upstream("as", 20, "cleanroom-indic-kaikki-v1");
}

#[cfg(feature = "lang-ne")]
#[test]
fn parity_ne_matches_spacy_indic_fixtures() {
    run_language_parity_suite_with_upstream("ne", 20, "spacy-3.8.14-indic-v1");
}

#[cfg(all(feature = "lang-sa", feature = "bundled-dicts"))]
#[test]
fn parity_sa_matches_vidyut_kaikki_spacy_sandhi_fixtures() {
    run_language_parity_suite_with_upstream("sa", 25, "vidyut-mit-kaikki-spacy-3.8.14-clitic-v1");
}

#[cfg(all(feature = "lang-ta", feature = "bundled-dicts"))]
#[test]
fn parity_ta_matches_tamil_toolkit_thamizhi_kaikki_spacy_fixtures() {
    run_language_parity_suite_with_upstream(
        "ta",
        25,
        "tamil-toolkit-thamizhi-kaikki-spacy-3.8.14-clitic-v1",
    );
}

#[cfg(all(feature = "lang-ml", feature = "bundled-dicts"))]
#[test]
fn parity_ml_matches_mlmorph_kaikki_spacy_fixtures() {
    run_language_parity_suite_with_upstream("ml", 25, "mlmorph-mit-kaikki-spacy-3.8.14-clitic-v1");
}

#[cfg(all(feature = "lang-te", feature = "bundled-dicts"))]
#[test]
fn parity_te_matches_clean_room_kaikki_spacy_fixtures() {
    run_language_parity_suite_with_upstream("te", 25, "kaikki-cc-by-sa-4.0-spacy-3.8.14-clitic-v1");
}

#[cfg(all(feature = "lang-kn", feature = "bundled-dicts"))]
#[test]
fn parity_kn_matches_clean_room_kaikki_spacy_fixtures() {
    run_language_parity_suite_with_upstream("kn", 25, "kaikki-cc-by-sa-4.0-spacy-3.8.14-clitic-v1");
}

#[cfg(feature = "lang-sd")]
#[test]
fn parity_sd_matches_clean_room_dual_script_indic_fixtures() {
    run_language_parity_suite_with_upstream("sd", 20, "cleanroom-indic-kaikki-v1");
}

#[cfg(feature = "lang-ks")]
#[test]
fn parity_ks_matches_clean_room_dual_script_indic_fixtures() {
    run_language_parity_suite_with_upstream("ks", 20, "cleanroom-indic-kaikki-v1");
}

#[cfg(feature = "lang-gom")]
#[test]
fn parity_gom_matches_clean_room_konkani_indic_fixtures() {
    run_language_parity_suite_with_upstream("gom", 20, "cleanroom-indic-kaikki-v1");
}

#[cfg(feature = "lang-sat")]
#[test]
fn parity_sat_matches_clean_room_ol_chiki_fixtures() {
    run_language_parity_suite_with_upstream("sat", 20, "cleanroom-indic-kaikki-v1");
}

#[cfg(feature = "lang-mni")]
#[test]
fn parity_mni_matches_clean_room_meetei_mayek_fixtures() {
    run_language_parity_suite_with_upstream("mni", 20, "cleanroom-indic-kaikki-v1");
}

#[cfg(feature = "lang-mai")]
#[test]
fn parity_mai_matches_clean_room_maithili_fixtures() {
    run_language_parity_suite_with_upstream("mai", 20, "cleanroom-indic-v1");
}

#[cfg(feature = "lang-doi")]
#[test]
fn parity_doi_matches_clean_room_dogri_fixtures() {
    run_language_parity_suite_with_upstream("doi", 20, "cleanroom-indic-v1");
}

#[cfg(feature = "lang-brx")]
#[test]
fn parity_brx_matches_clean_room_bodo_fixtures() {
    run_language_parity_suite_with_upstream("brx", 20, "cleanroom-indic-v1");
}
