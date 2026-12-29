//! Pure-Rust workspace automation tool providing `check-ledger`, `ci`, and `release-check` subcommands.

#![deny(unsafe_code)]

// DD:DQ-15 — Validate five decision-ledger JSON registers against the canonical SPEC.md schema.
// DD:DQ-16 — Provide dependency-free pure-Rust check-ledger, six-stage CI runner, and release-check gate via cargo xtask.
// DD:DQ-18 — Read tracked docs/decisions/ registers so CI ledger checks reproduce identically in every clone.
// DD:DQ-85 — Automate isolated feature sweeps, example/bench builds, doc hygiene, package whitelist, and <10 MiB dry-run release gate.
// DD:DQ-101 — Expand release-check to 19 bundled .zlib resources, 20 dictionary-backed no-dict checks, and isolated sa/ta/ml profiles.
// DD:DQ-107 — Expand release-check isolated feature sweep to 15 profiles by adding lang-sd, lang-sat, and lang-mni.
// DD:DQ-111 — Parse root Cargo.toml [package] version dynamically in release-check to validate morpheme_segmentation-<version>.crate size limits.
// DD:DQ-112 — Enforce presence and public-doc hygiene of all four standalone runnable examples including examples/indic_languages.rs.
// DD:F-4 — Enforce #![deny(unsafe_code)], edition 2024, and deterministic BTreeMap/BTreeSet collections.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

const EXPECTED_SCHEMA_VERSION: &str = "1.0";

const REGISTER_NAMES: [&str; 5] = [
    "invariants",
    "decisions",
    "deferred",
    "rejected",
    "glossary",
];

const SOURCE_SCAN_DIRS: [&str; 4] = ["src", "crates/xtask/src", "tests", "benches"];

#[derive(Debug, Clone, PartialEq, Eq)]
struct XtaskError(String);

impl fmt::Display for XtaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

type Result<T> = std::result::Result<T, XtaskError>;

fn err(msg: impl Into<String>) -> XtaskError {
    XtaskError(msg.into())
}

fn main() -> ExitCode {
    match try_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("xtask error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn try_main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let workspace_root = locate_workspace_root()?;

    match args.first().map(String::as_str) {
        Some("check-ledger") if args.len() == 1 => {
            run_check_ledger(&workspace_root)?;
            Ok(())
        }
        Some("ci") if args.len() == 1 => run_ci(&workspace_root),
        Some("release-check") if args.len() == 1 => run_release_check(&workspace_root),
        Some("--help" | "-h" | "help") => {
            print_usage();
            Ok(())
        }
        Some(other) => Err(err(format!(
            "unrecognized arguments '{other}' (expected 'check-ledger', 'ci', or 'release-check')"
        ))),
        None => Err(err(
            "missing subcommand (expected 'cargo xtask check-ledger', 'cargo xtask ci', or 'cargo xtask release-check')",
        )),
    }
}

fn print_usage() {
    println!("Usage: cargo xtask <SUBCOMMAND>");
    println!();
    println!("Subcommands:");
    println!(
        "  check-ledger   Validate docs/decisions/*.json registers and // DD:<ID> source tags"
    );
    println!("  ci             Execute the full six-stage workspace verification pipeline");
    println!(
        "  release-check  Execute the five-stage crates.io packaging, hygiene, and dry-run gate"
    );
}

fn locate_workspace_root() -> Result<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(parent) = manifest_dir.parent().and_then(Path::parent)
        && parent.join("Cargo.toml").is_file()
        && parent.join("docs/decisions").is_dir()
    {
        return Ok(parent.to_path_buf());
    }

    let cwd = env::current_dir().map_err(|e| err(format!("failed to read current dir: {e}")))?;
    if cwd.join("Cargo.toml").is_file() && cwd.join("docs/decisions").is_dir() {
        return Ok(cwd);
    }

    Err(err(
        "could not locate workspace root containing Cargo.toml and docs/decisions/",
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LedgerSummary {
    counts_by_register: BTreeMap<String, usize>,
    total_entries: usize,
    scanned_files: usize,
    total_dd_markers: usize,
    unique_referenced_ids: usize,
}

fn run_check_ledger(workspace_root: &Path) -> Result<LedgerSummary> {
    let decisions_dir = workspace_root.join("docs/decisions");
    let mut global_ids: BTreeMap<String, String> = BTreeMap::new();
    let mut counts_by_register: BTreeMap<String, usize> = BTreeMap::new();

    for reg_name in REGISTER_NAMES {
        let path = decisions_dir.join(format!("{reg_name}.json"));
        let raw = fs::read_to_string(&path).map_err(|e| {
            err(format!(
                "failed to read ledger register '{}': {e}",
                path.display()
            ))
        })?;
        let parsed = parse_json(&raw).map_err(|e| err(format!("{}: {e}", path.display())))?;
        let ids = validate_register_document(reg_name, &parsed)
            .map_err(|e| err(format!("{}: {e}", path.display())))?;

        counts_by_register.insert(String::from(reg_name), ids.len());
        for id in ids {
            if let Some(prev_reg) = global_ids.insert(id.clone(), String::from(reg_name)) {
                return Err(err(format!(
                    "duplicate ledger entry ID '{id}' found in both '{prev_reg}' and '{reg_name}'"
                )));
            }
        }
    }

    let mut rs_files = Vec::new();
    for rel_dir in SOURCE_SCAN_DIRS {
        let dir_path = workspace_root.join(rel_dir);
        if dir_path.exists() {
            collect_rs_files(&dir_path, &mut rs_files)?;
        }
    }
    rs_files.sort();
    rs_files.dedup();

    let mut all_markers: Vec<DdMarker> = Vec::new();
    for file_path in &rs_files {
        let rel = file_path
            .strip_prefix(workspace_root)
            .unwrap_or(file_path.as_path());
        let content = fs::read_to_string(file_path).map_err(|e| {
            err(format!(
                "failed to read Rust source file '{}': {e}",
                rel.display()
            ))
        })?;
        let file_markers = extract_dd_markers_from_rust(&content, &rel.display().to_string())?;
        all_markers.extend(file_markers);
    }

    let mut dangling = Vec::new();
    let mut referenced_ids = BTreeSet::new();
    for marker in &all_markers {
        referenced_ids.insert(marker.id.clone());
        if !global_ids.contains_key(&marker.id) {
            dangling.push(format!(
                "{}:{}: dangling DD marker '{}'",
                marker.file, marker.line, marker.id
            ));
        }
    }

    if !dangling.is_empty() {
        return Err(err(format!(
            "found {} dangling DD marker(s):\n  {}",
            dangling.len(),
            dangling.join("\n  ")
        )));
    }

    let total_entries = global_ids.len();
    let summary = LedgerSummary {
        counts_by_register,
        total_entries,
        scanned_files: rs_files.len(),
        total_dd_markers: all_markers.len(),
        unique_referenced_ids: referenced_ids.len(),
    };

    println!(
        "check-ledger: OK (total_entries={}, invariants={}, decisions={}, deferred={}, rejected={}, glossary={}, scanned_rs_files={}, dd_markers={}, unique_dd_ids={}, dangling=0)",
        summary.total_entries,
        summary
            .counts_by_register
            .get("invariants")
            .copied()
            .unwrap_or(0),
        summary
            .counts_by_register
            .get("decisions")
            .copied()
            .unwrap_or(0),
        summary
            .counts_by_register
            .get("deferred")
            .copied()
            .unwrap_or(0),
        summary
            .counts_by_register
            .get("rejected")
            .copied()
            .unwrap_or(0),
        summary
            .counts_by_register
            .get("glossary")
            .copied()
            .unwrap_or(0),
        summary.scanned_files,
        summary.total_dd_markers,
        summary.unique_referenced_ids,
    );

    Ok(summary)
}

fn run_ci(workspace_root: &Path) -> Result<()> {
    let cargo_bin = env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo"));

    println!("=== [1/6] cargo fmt --all -- --check ===");
    run_cargo_cmd(
        &cargo_bin,
        workspace_root,
        &["fmt", "--all", "--", "--check"],
        &[],
    )?;

    println!("=== [2/6] cargo clippy --workspace --all-targets -- -D warnings ===");
    run_cargo_cmd(
        &cargo_bin,
        workspace_root,
        &[
            "clippy",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        ],
        &[],
    )?;

    println!("=== [3/6] cargo test --workspace ===");
    run_cargo_cmd(&cargo_bin, workspace_root, &["test", "--workspace"], &[])?;

    println!("=== [4/6] RUSTDOCFLAGS=\"-D warnings\" cargo doc --workspace --no-deps ===");
    run_cargo_cmd(
        &cargo_bin,
        workspace_root,
        &["doc", "--workspace", "--no-deps"],
        &[("RUSTDOCFLAGS", "-D warnings")],
    )?;

    println!("=== [5/6] check-ledger ===");
    run_check_ledger(workspace_root)?;

    println!("=== [6/6] feature matrix verification ===");
    println!("--- [6a/6] cargo check --no-default-features ---");
    run_cargo_cmd(
        &cargo_bin,
        workspace_root,
        &["check", "--no-default-features"],
        &[],
    )?;

    println!("--- [6b/6] cargo check --all-features ---");
    run_cargo_cmd(
        &cargo_bin,
        workspace_root,
        &["check", "--all-features"],
        &[],
    )?;

    println!("--- [6c/6] cargo test --all-features ---");
    run_cargo_cmd(&cargo_bin, workspace_root, &["test", "--all-features"], &[])?;

    println!(
        "--- [6d/6] RUSTDOCFLAGS=\"-D warnings\" cargo doc --no-deps --features all-languages ---"
    );
    run_cargo_cmd(
        &cargo_bin,
        workspace_root,
        &["doc", "--no-deps", "--features", "all-languages"],
        &[("RUSTDOCFLAGS", "-D warnings")],
    )?;

    println!("xtask ci: all 6 stages passed.");
    Ok(())
}

const SOFT_TARGET_CRATE_ARCHIVE_BYTES: u64 = 7_864_320; // 7.5 MiB
const MAX_CRATE_ARCHIVE_BYTES: u64 = 10_485_760; // 10 MiB

const EXPECTED_EXAMPLE_FILES: [&str; 4] = [
    "examples/basic_segmentation.rs",
    "examples/indic_languages.rs",
    "examples/morpheme_granularity.rs",
    "examples/pipeline_integration.rs",
];

const EXPECTED_BUNDLED_ZLIB_RESOURCES: [&str; 19] = [
    "resources/ar_words.zlib",
    "resources/fa_words.zlib",
    "resources/fi_words.zlib",
    "resources/he_words.zlib",
    "resources/hu_words.zlib",
    "resources/id_words.zlib",
    "resources/ja_words.zlib",
    "resources/kn_words.zlib",
    "resources/ko_words.zlib",
    "resources/ml_words.zlib",
    "resources/sa_words.zlib",
    "resources/ta_words.zlib",
    "resources/te_words.zlib",
    "resources/th_words.zlib",
    "resources/tl_words.zlib",
    "resources/tr_words.zlib",
    "resources/ur_words.zlib",
    "resources/vi_words.zlib",
    "resources/zh_dict_small.zlib",
];

const ISOLATED_LANG_PROFILES: [&str; 15] = [
    "lang-en",
    "lang-hi",
    "lang-sd",
    "lang-sat",
    "lang-mni",
    "lang-ms,bundled-dicts",
    "lang-ar,bundled-dicts",
    "lang-tr,bundled-dicts",
    "lang-sa,bundled-dicts",
    "lang-ta,bundled-dicts",
    "lang-ml,bundled-dicts",
    "lang-zh,bundled-dicts",
    "lang-vi,bundled-dicts",
    "lang-ko,bundled-dicts",
    "lang-ja,bundled-dicts",
];

fn run_release_check(workspace_root: &Path) -> Result<()> {
    let cargo_bin = env::var_os("CARGO").unwrap_or_else(|| OsString::from("cargo"));

    println!("=== [1/5] feature isolation sweep ===");
    println!("--- [1a/5] cargo check --no-default-features ---");
    run_cargo_cmd(
        &cargo_bin,
        workspace_root,
        &["check", "--no-default-features"],
        &[],
    )?;

    println!(
        "--- [1b/5] cargo test --no-default-features --features archetype-a,archetype-b,archetype-c,archetype-d ---"
    );
    run_cargo_cmd(
        &cargo_bin,
        workspace_root,
        &[
            "test",
            "--no-default-features",
            "--features",
            "archetype-a,archetype-b,archetype-c,archetype-d",
        ],
        &[],
    )?;

    println!(
        "--- [1c/5] cargo test --no-default-features (20 dictionary-backed languages without bundled-dicts) ---"
    );
    run_cargo_cmd(
        &cargo_bin,
        workspace_root,
        &[
            "test",
            "--no-default-features",
            "--features",
            "lang-ar,lang-fa,lang-fi,lang-he,lang-hu,lang-id,lang-kn,lang-ml,lang-ms,lang-sa,lang-ta,lang-te,lang-tl,lang-tr,lang-ur,lang-th,lang-zh,lang-vi,lang-ko,lang-ja",
            "--test",
            "pipeline_determinism",
            "all_20_dictionary_backed_languages_return_config_error_when_bundled_dicts_disabled",
        ],
        &[],
    )?;

    for profile in ISOLATED_LANG_PROFILES {
        println!("--- [1d/5] cargo test --no-default-features --features {profile} ---");
        run_cargo_cmd(
            &cargo_bin,
            workspace_root,
            &["test", "--no-default-features", "--features", profile],
            &[],
        )?;
    }

    println!("=== [2/5] examples and benchmarks target verification ===");
    println!("--- [2a/5] cargo check --examples --benches --all-features ---");
    run_cargo_cmd(
        &cargo_bin,
        workspace_root,
        &["check", "--examples", "--benches", "--all-features"],
        &[],
    )?;

    println!("--- [2b/5] cargo test --examples --all-features ---");
    run_cargo_cmd(
        &cargo_bin,
        workspace_root,
        &["test", "--examples", "--all-features"],
        &[],
    )?;

    println!("--- [2c/5] cargo bench --no-run ---");
    run_cargo_cmd(&cargo_bin, workspace_root, &["bench", "--no-run"], &[])?;

    println!("=== [3/5] public documentation and Rustdoc hygiene audit ===");
    audit_public_docs_and_rustdoc(workspace_root)?;

    println!("=== [4/5] cargo package --list whitelist and required files audit ===");
    audit_package_file_list(&cargo_bin, workspace_root)?;

    println!("=== [5/5] cargo publish --dry-run and .crate archive size verification ===");
    verify_publish_dry_run_and_archive_size(&cargo_bin, workspace_root)?;

    println!("xtask release-check: all 5 stages passed.");
    Ok(())
}

fn run_cargo_cmd_capture_stdout(
    cargo_bin: &OsString,
    workspace_root: &Path,
    args: &[&str],
) -> Result<String> {
    let output = Command::new(cargo_bin)
        .current_dir(workspace_root)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| err(format!("failed to spawn cargo {:?}: {e}", args)))?;
    if !output.status.success() {
        return Err(err(format!(
            "command `cargo {}` failed with status {}",
            args.join(" "),
            output.status
        )));
    }
    String::from_utf8(output.stdout).map_err(|e| {
        err(format!(
            "non-UTF-8 stdout from `cargo {}`: {e}",
            args.join(" ")
        ))
    })
}

fn audit_public_docs_and_rustdoc(workspace_root: &Path) -> Result<()> {
    let mut violations: Vec<String> = Vec::new();

    for rel in ["README.md", "CHANGELOG.md", "NOTICE"] {
        let path = workspace_root.join(rel);
        if !path.is_file() {
            return Err(err(format!(
                "missing required public release document '{}'",
                rel
            )));
        }
        let content =
            fs::read_to_string(&path).map_err(|e| err(format!("failed to read '{}': {e}", rel)))?;
        for (idx, line) in content.lines().enumerate() {
            if let Some(tok) = find_forbidden_public_token(line) {
                violations.push(format!("{rel}:{}: forbidden token '{tok}'", idx + 1));
            }
        }
    }

    let examples_dir = workspace_root.join("examples");
    for req_example in EXPECTED_EXAMPLE_FILES {
        if !workspace_root.join(req_example).is_file() {
            return Err(err(format!(
                "missing required runnable example file '{req_example}'"
            )));
        }
    }
    let mut example_files = Vec::new();
    if examples_dir.is_dir() {
        collect_rs_files(&examples_dir, &mut example_files)?;
    }
    if example_files.len() < EXPECTED_EXAMPLE_FILES.len() {
        return Err(err(format!(
            "expected at least {} runnable example files under examples/, found {}",
            EXPECTED_EXAMPLE_FILES.len(),
            example_files.len()
        )));
    }
    for path in &example_files {
        let rel = path
            .strip_prefix(workspace_root)
            .unwrap_or(path.as_path())
            .display()
            .to_string();
        let content =
            fs::read_to_string(path).map_err(|e| err(format!("failed to read '{}': {e}", rel)))?;
        for (idx, line) in content.lines().enumerate() {
            if let Some(tok) = find_forbidden_public_token(line) {
                violations.push(format!("{rel}:{}: forbidden token '{tok}'", idx + 1));
            }
        }
    }

    let src_dir = workspace_root.join("src");
    let mut src_files = Vec::new();
    collect_rs_files(&src_dir, &mut src_files)?;
    for path in &src_files {
        let rel = path
            .strip_prefix(workspace_root)
            .unwrap_or(path.as_path())
            .display()
            .to_string();
        let content =
            fs::read_to_string(path).map_err(|e| err(format!("failed to read '{}': {e}", rel)))?;
        scan_rustdoc_for_forbidden_tokens(&content, &rel, &mut violations);
    }

    if !violations.is_empty() {
        return Err(err(format!(
            "public documentation/Rustdoc hygiene audit found {} violation(s):\n  {}",
            violations.len(),
            violations.join("\n  ")
        )));
    }

    println!(
        "public doc hygiene: OK (checked README.md, CHANGELOG.md, NOTICE, {} examples, and {} src/*.rs files; 0 internal markers or legacy identifiers)",
        example_files.len(),
        src_files.len()
    );
    Ok(())
}

fn scan_rustdoc_for_forbidden_tokens(source: &str, file_label: &str, violations: &mut Vec<String>) {
    for (idx, line) in source.lines().enumerate() {
        let trimmed = line.trim_start();
        let is_outer_doc = trimmed.starts_with("///") && !trimmed.starts_with("////");
        let is_inner_doc = trimmed.starts_with("//!");
        if (is_outer_doc || is_inner_doc)
            && let Some(tok) = find_forbidden_public_token(trimmed)
        {
            violations.push(format!("{file_label}:{}: forbidden token '{tok}'", idx + 1));
        }
    }
}

fn find_forbidden_public_token(text: &str) -> Option<&'static str> {
    let legacy_underscore = concat!("spacy_", "segmenters");
    if text.contains(legacy_underscore) {
        return Some(legacy_underscore);
    }
    let legacy_hyphen = concat!("spacy-resf-", "segmenters");
    if text.contains(legacy_hyphen) {
        return Some(legacy_hyphen);
    }
    if text.contains("../for_reference") {
        return Some("../for_reference");
    }
    if contains_dd_tag_token(text) {
        return Some("DD:");
    }
    if contains_bounded_prefix_digits(text, b"DQ-") {
        return Some("DQ-");
    }
    [
        "O-1", "O-2", "O-3", "O-4", "O-5", "F-1", "F-2", "F-3", "F-4",
    ]
    .into_iter()
    .find(|&tok| contains_bounded_exact_id(text, tok))
}

fn contains_bounded_prefix_digits(text: &str, prefix: &[u8]) -> bool {
    let bytes = text.as_bytes();
    let plen = prefix.len();
    let mut idx = 0usize;
    while idx + plen < bytes.len() {
        if &bytes[idx..idx + plen] == prefix {
            let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
            let right_ok = bytes[idx + plen].is_ascii_digit();
            if left_ok && right_ok {
                return true;
            }
        }
        idx += 1;
    }
    false
}

fn contains_bounded_exact_id(text: &str, token: &str) -> bool {
    let bytes = text.as_bytes();
    let tbytes = token.as_bytes();
    let tlen = tbytes.len();
    let mut idx = 0usize;
    while idx + tlen <= bytes.len() {
        if &bytes[idx..idx + tlen] == tbytes {
            let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
            let right_ok = idx + tlen == bytes.len() || !bytes[idx + tlen].is_ascii_digit();
            if left_ok && right_ok {
                return true;
            }
        }
        idx += 1;
    }
    false
}

fn audit_package_file_list(cargo_bin: &OsString, workspace_root: &Path) -> Result<()> {
    let raw_list = run_cargo_cmd_capture_stdout(
        cargo_bin,
        workspace_root,
        &[
            "package",
            "--list",
            "--allow-dirty",
            "-p",
            "morpheme_segmentation",
        ],
    )?;

    let entries: BTreeSet<String> = raw_list
        .lines()
        .map(|l| l.trim().replace('\\', "/"))
        .filter(|l| !l.is_empty())
        .collect();
    validate_packaged_paths(&entries)?;

    println!(
        "package whitelist: OK ({} packaged files verified; {} resources/*.zlib, >={} examples/*.rs, and 0 internal/test files)",
        entries.len(),
        EXPECTED_BUNDLED_ZLIB_RESOURCES.len(),
        EXPECTED_EXAMPLE_FILES.len()
    );
    Ok(())
}

fn validate_packaged_paths(entries: &BTreeSet<String>) -> Result<()> {
    const FORBIDDEN_PREFIXES: [&str; 5] = ["tests/", "benches/", "docs/", "crates/", ".agents/"];
    const ALLOWED_ROOT_FILES: [&str; 8] = [
        "Cargo.toml",
        "Cargo.toml.orig",
        "Cargo.lock",
        ".cargo_vcs_info.json",
        "LICENSE",
        "NOTICE",
        "README.md",
        "CHANGELOG.md",
    ];

    for item in entries {
        if item == "GEMINI.md" || FORBIDDEN_PREFIXES.iter().any(|p| item.starts_with(p)) {
            return Err(err(format!(
                "forbidden internal or test file included in crate archive: '{item}'"
            )));
        }
        let is_allowed = ALLOWED_ROOT_FILES.contains(&item.as_str())
            || item.starts_with("src/")
            || item.starts_with("resources/")
            || item.starts_with("examples/");
        if !is_allowed {
            return Err(err(format!(
                "unwhitelisted path included in crate archive: '{item}'"
            )));
        }
    }

    for required in [
        "Cargo.toml",
        "LICENSE",
        "NOTICE",
        "README.md",
        "CHANGELOG.md",
    ] {
        if !entries.contains(required) {
            return Err(err(format!(
                "required release file '{required}' is missing from `cargo package --list`"
            )));
        }
    }

    for res in EXPECTED_BUNDLED_ZLIB_RESOURCES {
        if !entries.contains(res) {
            return Err(err(format!(
                "required bundled lexicon '{res}' is missing from `cargo package --list`"
            )));
        }
    }
    let zlib_count = entries
        .iter()
        .filter(|p| p.starts_with("resources/"))
        .count();
    if zlib_count != EXPECTED_BUNDLED_ZLIB_RESOURCES.len() {
        return Err(err(format!(
            "expected exactly {} files under resources/, found {zlib_count}",
            EXPECTED_BUNDLED_ZLIB_RESOURCES.len()
        )));
    }

    for req_example in EXPECTED_EXAMPLE_FILES {
        if !entries.contains(req_example) {
            return Err(err(format!(
                "required example file '{req_example}' is missing from `cargo package --list`"
            )));
        }
    }
    let example_rs_count = entries
        .iter()
        .filter(|p| {
            p.starts_with("examples/")
                && Path::new(p.as_str()).extension().and_then(|e| e.to_str()) == Some("rs")
        })
        .count();
    if example_rs_count < EXPECTED_EXAMPLE_FILES.len() {
        return Err(err(format!(
            "expected at least {} examples/*.rs files in `cargo package --list`, found {example_rs_count}",
            EXPECTED_EXAMPLE_FILES.len()
        )));
    }

    Ok(())
}

fn read_root_package_version(workspace_root: &Path) -> Result<String> {
    let manifest_path = workspace_root.join("Cargo.toml");
    let raw = fs::read_to_string(&manifest_path).map_err(|e| {
        err(format!(
            "failed to read root manifest '{}': {e}",
            manifest_path.display()
        ))
    })?;
    parse_root_package_version(&raw).map_err(|e| err(format!("{}: {e}", manifest_path.display())))
}

fn strip_toml_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, &b) in bytes.iter().enumerate() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_quotes = false;
            }
        } else if b == b'"' {
            in_quotes = true;
        } else if b == b'#' {
            return &line[..idx];
        }
    }
    line
}

fn is_valid_semver_version(version: &str) -> bool {
    let core_and_meta = version.split_once('+').map_or(version, |(lhs, rhs)| {
        if rhs.is_empty()
            || !rhs
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
        {
            return "";
        }
        lhs
    });
    if core_and_meta.is_empty() {
        return false;
    }
    let core = core_and_meta
        .split_once('-')
        .map_or(core_and_meta, |(lhs, rhs)| {
            if rhs.is_empty()
                || !rhs
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
            {
                return "";
            }
            lhs
        });
    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() != 3 {
        return false;
    }
    parts
        .iter()
        .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()))
}

fn parse_root_package_version(manifest_toml: &str) -> Result<String> {
    let mut in_package_section = false;

    for (line_idx, raw_line) in manifest_toml.lines().enumerate() {
        let stripped = strip_toml_line_comment(raw_line).trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped.starts_with('[') && stripped.ends_with(']') {
            in_package_section = stripped == "[package]";
            continue;
        }
        if !in_package_section {
            continue;
        }
        if let Some((lhs, rhs)) = stripped.split_once('=')
            && lhs.trim() == "version"
        {
            let val = rhs.trim();
            if val.len() < 2 || !val.starts_with('"') || !val.ends_with('"') {
                return Err(err(format!(
                    "line {}: [package] version must be a double-quoted string literal, found '{val}'",
                    line_idx + 1
                )));
            }
            let version = &val[1..val.len() - 1];
            if !is_valid_semver_version(version) {
                return Err(err(format!(
                    "line {}: invalid SemVer [package] version '{version}'",
                    line_idx + 1
                )));
            }
            return Ok(String::from(version));
        }
    }

    Err(err(
        "missing 'version = \"<MAJOR.MINOR.PATCH>\"' under [package] section",
    ))
}

fn verify_publish_dry_run_and_archive_size(
    cargo_bin: &OsString,
    workspace_root: &Path,
) -> Result<()> {
    let pkg_version = read_root_package_version(workspace_root)?;

    run_cargo_cmd(
        cargo_bin,
        workspace_root,
        &[
            "package",
            "--allow-dirty",
            "--no-verify",
            "-p",
            "morpheme_segmentation",
        ],
        &[],
    )?;

    run_cargo_cmd(
        cargo_bin,
        workspace_root,
        &[
            "publish",
            "--dry-run",
            "--allow-dirty",
            "-p",
            "morpheme_segmentation",
        ],
        &[],
    )?;

    let crate_archive = workspace_root.join(format!(
        "target/package/morpheme_segmentation-{pkg_version}.crate"
    ));
    let meta = fs::metadata(&crate_archive).map_err(|e| {
        err(format!(
            "expected packaged archive '{}' after dry-run: {e}",
            crate_archive.display()
        ))
    })?;
    let archive_bytes = meta.len();
    if archive_bytes >= MAX_CRATE_ARCHIVE_BYTES {
        return Err(err(format!(
            "crate archive '{}' is {} bytes, exceeding the 10 MiB ({MAX_CRATE_ARCHIVE_BYTES} B) crates.io limit",
            crate_archive.display(),
            archive_bytes
        )));
    }
    if archive_bytes >= SOFT_TARGET_CRATE_ARCHIVE_BYTES {
        return Err(err(format!(
            "crate archive '{}' is {} bytes, exceeding the 7.5 MiB ({SOFT_TARGET_CRATE_ARCHIVE_BYTES} B) soft archive budget",
            crate_archive.display(),
            archive_bytes
        )));
    }

    println!(
        "publish dry-run: OK (version='{pkg_version}', archive='{}', size={} bytes < {} bytes [7.5 MiB soft target] < {} bytes [10 MiB])",
        crate_archive
            .strip_prefix(workspace_root)
            .unwrap_or(crate_archive.as_path())
            .display(),
        archive_bytes,
        SOFT_TARGET_CRATE_ARCHIVE_BYTES,
        MAX_CRATE_ARCHIVE_BYTES
    );
    Ok(())
}

fn run_cargo_cmd(
    cargo_bin: &OsString,
    workspace_root: &Path,
    args: &[&str],
    envs: &[(&str, &str)],
) -> Result<()> {
    let mut cmd = Command::new(cargo_bin);
    cmd.current_dir(workspace_root)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    for &(k, v) in envs {
        cmd.env(k, v);
    }

    let status = cmd
        .status()
        .map_err(|e| err(format!("failed to spawn cargo {:?}: {e}", args)))?;
    if !status.success() {
        return Err(err(format!(
            "command `cargo {}` failed with status {status}",
            args.join(" ")
        )));
    }
    Ok(())
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let read_dir = fs::read_dir(dir)
        .map_err(|e| err(format!("failed to list directory '{}': {e}", dir.display())))?;
    let mut entries: Vec<PathBuf> = Vec::new();
    for item in read_dir {
        let entry = item.map_err(|e| {
            err(format!(
                "failed to read directory entry in '{}': {e}",
                dir.display()
            ))
        })?;
        entries.push(entry.path());
    }
    entries.sort();

    for path in entries {
        if path.is_dir() {
            collect_rs_files(&path, out)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Ledger Schema Validation
// ---------------------------------------------------------------------------

fn validate_register_document(expected_register: &str, root: &JsonValue) -> Result<Vec<String>> {
    let JsonValue::Object(top) = root else {
        return Err(err("top-level JSON value must be an object"));
    };

    check_allowed_keys(
        top,
        &["register", "schema_version", "entries"],
        &[],
        "top-level register object",
    )?;

    let reg_val = require_non_empty_string(top, "register", "top-level")?;
    if reg_val != expected_register {
        return Err(err(format!(
            "expected register == '{expected_register}', found '{reg_val}'"
        )));
    }

    let ver_val = require_non_empty_string(top, "schema_version", "top-level")?;
    if ver_val != EXPECTED_SCHEMA_VERSION {
        return Err(err(format!(
            "expected schema_version == '{EXPECTED_SCHEMA_VERSION}', found '{ver_val}'"
        )));
    }

    let Some(JsonValue::Array(entries)) = top.get("entries") else {
        return Err(err("field 'entries' must be a JSON array"));
    };

    let mut seen_local = BTreeSet::new();
    let mut ids = Vec::with_capacity(entries.len());

    for (idx, item) in entries.iter().enumerate() {
        let ctx = format!("entry[{idx}]");
        let JsonValue::Object(obj) = item else {
            return Err(err(format!("{ctx}: entry must be a JSON object")));
        };

        let id = match expected_register {
            "invariants" => validate_invariant_or_decision(obj, &ctx, "F-", "invariants")?,
            "decisions" => validate_invariant_or_decision(obj, &ctx, "DQ-", "decisions")?,
            "deferred" => validate_deferred(obj, &ctx)?,
            "rejected" => validate_rejected(obj, &ctx)?,
            "glossary" => validate_glossary(obj, &ctx)?,
            _ => {
                return Err(err(format!(
                    "internal error: unsupported register '{expected_register}'"
                )));
            }
        };

        if !seen_local.insert(id.clone()) {
            return Err(err(format!(
                "{ctx}: duplicate ID '{id}' within '{expected_register}'"
            )));
        }
        ids.push(id);
    }

    Ok(ids)
}

fn validate_invariant_or_decision(
    obj: &BTreeMap<String, JsonValue>,
    ctx: &str,
    prefix: &str,
    reg_label: &str,
) -> Result<String> {
    let required = ["id", "title", "statement", "basis", "source", "status"];
    check_allowed_keys(obj, &required, &[], ctx)?;
    for key in required {
        require_non_empty_string(obj, key, ctx)?;
    }

    let id = require_non_empty_string(obj, "id", ctx)?;
    if !is_valid_prefixed_positive_int(id, prefix) {
        return Err(err(format!(
            "{ctx}: invalid {reg_label} id '{id}' (expected '^{prefix}[1-9][0-9]*$')"
        )));
    }

    let status = require_non_empty_string(obj, "status", ctx)?;
    if !matches!(status, "active" | "superseded") {
        return Err(err(format!(
            "{ctx}: invalid status '{status}' for '{id}' (expected 'active' or 'superseded')"
        )));
    }

    Ok(String::from(id))
}

fn validate_deferred(obj: &BTreeMap<String, JsonValue>, ctx: &str) -> Result<String> {
    let required = ["id", "title", "reason", "reopen_trigger", "state", "source"];
    let optional = ["close_reason"];
    check_allowed_keys(obj, &required, &optional, ctx)?;
    for key in required {
        require_non_empty_string(obj, key, ctx)?;
    }

    let id = require_non_empty_string(obj, "id", ctx)?;
    if !is_valid_prefixed_positive_int(id, "O-") {
        return Err(err(format!(
            "{ctx}: invalid deferred id '{id}' (expected '^O-[1-9][0-9]*$')"
        )));
    }

    let state = require_non_empty_string(obj, "state", ctx)?;
    if !matches!(state, "살아 있음" | "발화" | "닫힘") {
        return Err(err(format!(
            "{ctx}: invalid deferred state '{state}' for '{id}'"
        )));
    }

    if let Some(close_val) = obj.get("close_reason") {
        let JsonValue::String(reason) = close_val else {
            return Err(err(format!(
                "{ctx}: optional field 'close_reason' must be a string"
            )));
        };
        if state != "닫힘" {
            return Err(err(format!(
                "{ctx}: 'close_reason' is only permitted when state == '닫힘' (id '{id}')"
            )));
        }
        if !matches!(reason.as_str(), "소비" | "해소" | "철회" | "기각") {
            return Err(err(format!(
                "{ctx}: invalid close_reason '{reason}' for '{id}'"
            )));
        }
    }

    Ok(String::from(id))
}

fn validate_rejected(obj: &BTreeMap<String, JsonValue>, ctx: &str) -> Result<String> {
    let required = ["id", "title", "reason", "source"];
    check_allowed_keys(obj, &required, &[], ctx)?;
    for key in required {
        require_non_empty_string(obj, key, ctx)?;
    }

    let id = require_non_empty_string(obj, "id", ctx)?;
    if !is_valid_prefixed_kebab_slug(id, "rej:") {
        return Err(err(format!(
            "{ctx}: invalid rejected id '{id}' (expected '^rej:[a-z0-9]+(?:-[a-z0-9]+)*$')"
        )));
    }

    Ok(String::from(id))
}

fn validate_glossary(obj: &BTreeMap<String, JsonValue>, ctx: &str) -> Result<String> {
    let required = ["id", "term", "definition", "source"];
    check_allowed_keys(obj, &required, &[], ctx)?;
    for key in required {
        require_non_empty_string(obj, key, ctx)?;
    }

    let id = require_non_empty_string(obj, "id", ctx)?;
    if !is_valid_prefixed_kebab_slug(id, "term:") {
        return Err(err(format!(
            "{ctx}: invalid glossary id '{id}' (expected '^term:[a-z0-9]+(?:-[a-z0-9]+)*$')"
        )));
    }

    Ok(String::from(id))
}

fn check_allowed_keys(
    obj: &BTreeMap<String, JsonValue>,
    required: &[&str],
    optional: &[&str],
    ctx: &str,
) -> Result<()> {
    for &req in required {
        if !obj.contains_key(req) {
            return Err(err(format!("{ctx}: missing required field '{req}'")));
        }
    }
    for key in obj.keys() {
        let k = key.as_str();
        if !required.contains(&k) && !optional.contains(&k) {
            return Err(err(format!("{ctx}: unexpected field '{k}'")));
        }
    }
    Ok(())
}

fn require_non_empty_string<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
    ctx: &str,
) -> Result<&'a str> {
    let Some(val) = obj.get(key) else {
        return Err(err(format!("{ctx}: missing required field '{key}'")));
    };
    let JsonValue::String(s) = val else {
        return Err(err(format!("{ctx}: field '{key}' must be a JSON string")));
    };
    if s.trim().is_empty() {
        return Err(err(format!(
            "{ctx}: field '{key}' must not be empty or whitespace-only"
        )));
    }
    Ok(s.as_str())
}

fn is_valid_prefixed_positive_int(id: &str, prefix: &str) -> bool {
    let Some(num) = id.strip_prefix(prefix) else {
        return false;
    };
    let mut bytes = num.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (b'1'..=b'9').contains(&first) && bytes.all(|b| b.is_ascii_digit())
}

fn is_valid_prefixed_kebab_slug(id: &str, prefix: &str) -> bool {
    let Some(slug) = id.strip_prefix(prefix) else {
        return false;
    };
    if slug.is_empty() {
        return false;
    }
    slug.split('-').all(|seg| {
        !seg.is_empty()
            && seg
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    })
}

// ---------------------------------------------------------------------------
// Rust Comment Scanner for `// DD:<ID>` Markers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct DdMarker {
    file: String,
    line: usize,
    id: String,
}

fn extract_dd_markers_from_rust(source: &str, file_label: &str) -> Result<Vec<DdMarker>> {
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut markers = Vec::new();

    while i < len {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            continue;
        }

        // Line or block comment
        if b == b'/' && i + 1 < len {
            if bytes[i + 1] == b'/' {
                let comment_line = line;
                let start = i;
                i += 2;
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
                let raw_comment = &source[start..i];
                inspect_line_comment(raw_comment, file_label, comment_line, &mut markers)?;
                continue;
            } else if bytes[i + 1] == b'*' {
                i += 2;
                let mut depth = 1usize;
                while i < len && depth > 0 {
                    if bytes[i] == b'\n' {
                        line += 1;
                        i += 1;
                    } else if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                        depth += 1;
                        i += 2;
                    } else if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                        depth -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                continue;
            }
        }

        // Byte or raw string prefix (`r"..."`, `r#"..."#`, `br"..."`, `br#"..."#`, `cr"..."`)
        if (b == b'r' || ((b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'r'))
            && let Some((next_idx, added_lines)) = try_skip_raw_string(bytes, i)
        {
            line += added_lines;
            i = next_idx;
            continue;
        }

        // Standard double-quoted string literal (`"..."`, `b"..."`, `c"..."`)
        if b == b'"' || ((b == b'b' || b == b'c') && i + 1 < len && bytes[i + 1] == b'"') {
            i += if b == b'"' { 1 } else { 2 };
            while i < len {
                if bytes[i] == b'\n' {
                    line += 1;
                    i += 1;
                } else if bytes[i] == b'\\' {
                    i += 1;
                    if i < len {
                        if bytes[i] == b'\n' {
                            line += 1;
                        }
                        i += 1;
                    }
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            continue;
        }

        // Character or byte-character literal (`'x'`, `'\''`, `b'x'`) distinguished from lifetimes
        if b == b'\'' || (b == b'b' && i + 1 < len && bytes[i + 1] == b'\'') {
            let quote_pos = if b == b'\'' { i } else { i + 1 };
            if let Some(after_char) = try_skip_char_literal(bytes, quote_pos) {
                i = after_char;
                continue;
            }
        }

        i += 1;
    }

    Ok(markers)
}

fn try_skip_raw_string(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    let len = bytes.len();
    let mut i = start;
    if bytes[i] == b'b' || bytes[i] == b'c' {
        i += 1;
    }
    if i >= len || bytes[i] != b'r' {
        return None;
    }
    i += 1;
    let mut hashes = 0usize;
    while i < len && bytes[i] == b'#' {
        hashes += 1;
        i += 1;
    }
    if i >= len || bytes[i] != b'"' {
        return None;
    }
    i += 1;

    let mut newlines = 0usize;
    while i < len {
        if bytes[i] == b'\n' {
            newlines += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b'"' {
            let mut matched = 0usize;
            while matched < hashes && i + 1 + matched < len && bytes[i + 1 + matched] == b'#' {
                matched += 1;
            }
            if matched == hashes {
                return Some((i + 1 + hashes, newlines));
            }
        }
        i += 1;
    }
    Some((len, newlines))
}

fn try_skip_char_literal(bytes: &[u8], quote_pos: usize) -> Option<usize> {
    let len = bytes.len();
    let mut i = quote_pos + 1;
    if i >= len || bytes[i] == b'\n' || bytes[i] == b'\r' {
        return None;
    }
    if bytes[i] == b'\\' {
        i += 1;
        while i < len && bytes[i] != b'\'' && bytes[i] != b'\n' {
            i += 1;
        }
        if i < len && bytes[i] == b'\'' {
            return Some(i + 1);
        }
        return None;
    }
    // Advance one UTF-8 scalar value and check for closing single quote.
    let first = bytes[i];
    let char_width = if first < 0x80 {
        1
    } else if (first & 0xE0) == 0xC0 {
        2
    } else if (first & 0xF0) == 0xE0 {
        3
    } else {
        4
    };
    if i + char_width < len && bytes[i + char_width] == b'\'' {
        Some(i + char_width + 1)
    } else {
        None
    }
}

fn inspect_line_comment(
    raw_comment: &str,
    file_label: &str,
    line: usize,
    out: &mut Vec<DdMarker>,
) -> Result<()> {
    let is_outer_doc = raw_comment.starts_with("///") && !raw_comment.starts_with("////");
    let is_inner_doc = raw_comment.starts_with("//!");

    if is_outer_doc || is_inner_doc {
        if contains_dd_tag_token(raw_comment) {
            return Err(err(format!(
                "{file_label}:{line}: forbidden DD marker inside rustdoc comment ('///' or '//!')"
            )));
        }
        return Ok(());
    }

    let body = raw_comment
        .strip_prefix("//")
        .unwrap_or(raw_comment)
        .trim_start();
    if let Some(after_prefix) = body.strip_prefix("DD:") {
        let id_end = after_prefix
            .find(|c: char| c.is_whitespace())
            .unwrap_or(after_prefix.len());
        let id = &after_prefix[..id_end];
        if id.is_empty() {
            return Err(err(format!(
                "{file_label}:{line}: malformed '// DD:' marker with empty identifier"
            )));
        }
        let remainder = &after_prefix[id_end..];
        if contains_dd_tag_token(remainder) {
            return Err(err(format!(
                "{file_label}:{line}: multiple DD markers on a single comment line are not permitted"
            )));
        }
        out.push(DdMarker {
            file: String::from(file_label),
            line,
            id: String::from(id),
        });
    }

    Ok(())
}

fn contains_dd_tag_token(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut idx = 0usize;
    while idx + 3 <= bytes.len() {
        if &bytes[idx..idx + 3] == b"DD:" {
            let boundary_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
            if boundary_ok {
                return true;
            }
        }
        idx += 1;
    }
    false
}

// ---------------------------------------------------------------------------
// Strict RFC 8259 JSON Parser (No External Dependencies, Rejects Duplicate Keys)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

fn parse_json(input: &str) -> Result<JsonValue> {
    let mut parser = JsonParser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.error_here("unexpected trailing characters after JSON document"));
    }
    Ok(value)
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn error_here(&self, msg: &str) -> XtaskError {
        let mut line = 1usize;
        let mut col = 1usize;
        for &b in &self.bytes[..self.pos.min(self.bytes.len())] {
            if b == b'\n' {
                line += 1;
                col = 1;
            } else {
                col += 1;
            }
        }
        err(format!("JSON parse error at line {line}, col {col}: {msg}"))
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(self.error_here("unexpected end of JSON input"));
        };
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'n' => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.error_here("unexpected character while parsing JSON value")),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<()> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(self.error_here("invalid JSON literal"))
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }

        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.error_here("expected double-quoted object key"));
            }
            let key = self.parse_string()?;
            if map.contains_key(&key) {
                return Err(self.error_here(&format!("duplicate key '{key}' in JSON object")));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.error_here("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);

            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.error_here("expected ',' or '}' in JSON object")),
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }

        loop {
            let item = self.parse_value()?;
            items.push(item);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.error_here("expected ',' or ']' in JSON array")),
            }
        }
        Ok(JsonValue::Array(items))
    }

    fn parse_string(&mut self) -> Result<String> {
        self.pos += 1; // opening '"'
        let mut out = String::new();

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(self.error_here("unescaped control character in JSON string"));
            }
            if b == b'\\' {
                self.pos += 1;
                let Some(esc) = self.peek() else {
                    return Err(self.error_here("unterminated escape sequence in JSON string"));
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(
                                    self.error_here("unpaired high surrogate in JSON string")
                                );
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(self.error_here("invalid low surrogate in JSON string"));
                            }
                            let combined = 0x10000
                                + (((u32::from(code) - 0xD800) << 10) | (u32::from(low) - 0xDC00));
                            char::from_u32(combined).ok_or_else(|| {
                                self.error_here("invalid Unicode scalar from surrogate pair")
                            })?
                        } else {
                            char::from_u32(u32::from(code)).ok_or_else(|| {
                                self.error_here("unpaired low surrogate in JSON string")
                            })?
                        };
                        out.push(ch);
                    }
                    _ => return Err(self.error_here("invalid escape character in JSON string")),
                }
            } else {
                let start = self.pos;
                while self.pos < self.bytes.len() {
                    let cur = self.bytes[self.pos];
                    if cur == b'"' || cur == b'\\' || cur < 0x20 {
                        break;
                    }
                    self.pos += 1;
                }
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| self.error_here("invalid UTF-8 bytes in JSON string"))?;
                out.push_str(chunk);
            }
        }

        Err(self.error_here("unterminated JSON string"))
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        let Some(slice) = self.bytes.get(self.pos..self.pos + 4) else {
            return Err(self.error_here("expected 4 hex digits in \\uXXXX escape"));
        };
        let mut val = 0u16;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => return Err(self.error_here("invalid hex digit in \\uXXXX escape")),
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.error_here("leading zeros are not allowed in JSON numbers"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.error_here("expected digit in JSON number")),
        }

        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.error_here("expected fractional digit after '.' in JSON number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.error_here("expected exponent digit in JSON number"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.error_here("invalid UTF-8 in JSON number"))?;
        Ok(JsonValue::Number(String::from(raw)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_parser_handles_unicode_escapes_and_rejects_duplicate_keys() {
        let valid = r#"{"register":"invariants","schema_version":"1.0","entries":[]}"#;
        let parsed = parse_json(valid).unwrap();
        assert!(matches!(parsed, JsonValue::Object(_)));

        let dup = r#"{"a": 1, "a": 2}"#;
        assert!(parse_json(dup).is_err());

        let surrogate = r#"{"emoji":"\uD83E\uDD80"}"#;
        let JsonValue::Object(map) = parse_json(surrogate).unwrap() else {
            panic!("expected object");
        };
        assert_eq!(
            map.get("emoji"),
            Some(&JsonValue::String(String::from("🦀")))
        );
    }

    #[test]
    fn id_validators_match_spec_regexes() {
        assert!(is_valid_prefixed_positive_int("F-1", "F-"));
        assert!(is_valid_prefixed_positive_int("DQ-18", "DQ-"));
        assert!(!is_valid_prefixed_positive_int("F-0", "F-"));
        assert!(!is_valid_prefixed_positive_int("F-01", "F-"));
        assert!(!is_valid_prefixed_positive_int("DQ-", "DQ-"));

        assert!(is_valid_prefixed_kebab_slug(
            "rej:copyleft-crate-license",
            "rej:"
        ));
        assert!(is_valid_prefixed_kebab_slug("term:tcc-cluster", "term:"));
        assert!(!is_valid_prefixed_kebab_slug("rej:Upper", "rej:"));
        assert!(!is_valid_prefixed_kebab_slug("rej:-leading", "rej:"));
        assert!(!is_valid_prefixed_kebab_slug("rej:trailing-", "rej:"));
        assert!(!is_valid_prefixed_kebab_slug("rej:double--dash", "rej:"));
    }

    #[test]
    fn rust_scanner_extracts_comment_markers_ignores_strings_and_rejects_rustdoc() {
        let sample = concat!(
            "// ",
            "DD:DQ-1 — Primary marker.\n",
            "let s = \"// ",
            "DD:FAKE-999 inside string literal\";\n",
            "let r = r#\"// ",
            "DD:RAW-999\"#;\n",
            "let x = 42; // ",
            "DD:F-4 — Inline marker.\n",
        );
        let markers = extract_dd_markers_from_rust(sample, "sample.rs").unwrap();
        assert_eq!(markers.len(), 2);
        assert_eq!(markers[0].id, "DQ-1");
        assert_eq!(markers[0].line, 1);
        assert_eq!(markers[1].id, "F-4");
        assert_eq!(markers[1].line, 4);

        let bad_doc = concat!("/// Forbidden ", "DD:DQ-1 in rustdoc.\npub struct S;\n");
        assert!(extract_dd_markers_from_rust(bad_doc, "bad.rs").is_err());
    }

    #[test]
    fn workspace_ledger_passes_validation() {
        let root = locate_workspace_root().unwrap();
        let summary = run_check_ledger(&root).unwrap();
        assert!(summary.total_entries >= 30);
    }

    #[test]
    fn public_hygiene_scanner_catches_internal_markers_without_false_positives() {
        assert_eq!(
            find_forbidden_public_token("Valid UTF-16 and ISO-15924 public prose."),
            None
        );
        assert_eq!(
            find_forbidden_public_token(&format!("// {}DQ-81", "DD:")),
            Some("DD:")
        );
        assert_eq!(
            find_forbidden_public_token(&format!("See {}-81 details.", "DQ")),
            Some("DQ-")
        );
        assert_eq!(
            find_forbidden_public_token(&format!("Deferred under {}-4.", "O")),
            Some("O-4")
        );
        assert_eq!(
            find_forbidden_public_token(&format!("Invariant {}-3 holds.", "F")),
            Some("F-3")
        );
        assert_eq!(
            find_forbidden_public_token("Path ../for_reference/Sudachi"),
            Some("../for_reference")
        );
        let old_u = concat!("spacy_", "segmenters");
        let old_h = concat!("spacy-resf-", "segmenters");
        assert_eq!(find_forbidden_public_token(old_u), Some(old_u));
        assert_eq!(find_forbidden_public_token(old_h), Some(old_h));
    }

    #[test]
    fn package_whitelist_validator_enforces_allowed_and_required_files() {
        let mut valid: BTreeSet<String> = [
            "Cargo.toml",
            "Cargo.toml.orig",
            "LICENSE",
            "NOTICE",
            "README.md",
            "CHANGELOG.md",
            "src/lib.rs",
            "examples/basic_segmentation.rs",
            "examples/indic_languages.rs",
            "examples/morpheme_granularity.rs",
            "examples/pipeline_integration.rs",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        for res in EXPECTED_BUNDLED_ZLIB_RESOURCES {
            valid.insert(String::from(res));
        }
        assert!(validate_packaged_paths(&valid).is_ok());

        let mut with_test = valid.clone();
        with_test.insert(String::from("tests/parity_harness.rs"));
        assert!(validate_packaged_paths(&with_test).is_err());

        let mut missing_indic_example = valid.clone();
        missing_indic_example.remove("examples/indic_languages.rs");
        assert!(validate_packaged_paths(&missing_indic_example).is_err());

        let mut missing_changelog = valid;
        missing_changelog.remove("CHANGELOG.md");
        assert!(validate_packaged_paths(&missing_changelog).is_err());
    }

    #[test]
    fn package_version_parser_extracts_root_manifest_version_and_rejects_malformed_inputs() {
        let root = locate_workspace_root().unwrap();
        assert_eq!(read_root_package_version(&root).unwrap(), "1.1.0");

        let sample = r#"
[workspace]
members = [".", "crates/xtask"]

[workspace.dependencies]
spacy-resf-core = { version = "1", default-features = false }

[package]
# version = "0.0.0"
name = "morpheme_segmentation"
version = "1.1.0" # inline comment

[dependencies]
foo = { version = "2.3.4" }
"#;
        assert_eq!(parse_root_package_version(sample).unwrap(), "1.1.0");

        let prerelease = "[package]\nname = \"x\"\nversion = \"1.2.0-rc.1+build.7\"\n";
        assert_eq!(
            parse_root_package_version(prerelease).unwrap(),
            "1.2.0-rc.1+build.7"
        );

        assert!(parse_root_package_version("[workspace]\nmembers = []\n").is_err());
        assert!(parse_root_package_version("[package]\nname = \"x\"\n").is_err());
        assert!(parse_root_package_version("[package]\nversion = \"\"\n").is_err());
        assert!(parse_root_package_version("[package]\nversion = \"1.1\"\n").is_err());
        assert!(parse_root_package_version("[package]\nversion = \"../1.1.0\"\n").is_err());
        assert!(parse_root_package_version("[package]\nversion = 110\n").is_err());
    }
}
