//! Phase 11 (v0.4.0) CLI & MCP integration tests.
//!
//! Covers:
//! - Issue #80: `babelea diff` and `babelea merge`

use babelea::serve::parse_json;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

fn babelea_bin() -> &'static str {
    env!("CARGO_BIN_EXE_babelea")
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "babelea_v040_p11_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn run_cli(args: &[&str]) -> Output {
    Command::new(babelea_bin())
        .args(args)
        .output()
        .expect("spawn babelea binary")
}

fn export_txt_to_bpack(dir: &Path, name: &str, content: &str) -> PathBuf {
    let txt_path = dir.join(format!("{name}.txt"));
    let pack_path = dir.join(format!("{name}.bpack"));
    std::fs::write(&txt_path, content).expect("write input txt");
    let out = run_cli(&[
        "export",
        txt_path.to_str().unwrap(),
        pack_path.to_str().unwrap(),
        "--pack",
        "spec",
    ]);
    assert!(
        out.status.success(),
        "babelea export failed for {name}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    pack_path
}

#[test]
fn cli_help_lists_diff_and_merge() {
    let out = run_cli(&["--help"]);
    assert!(out.status.success(), "babelea --help should exit 0");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("babelea diff <old.bpack> <new.bpack> [--json]"),
        "help must list diff subcommand, got:\n{stdout}"
    );
    assert!(
        stdout.contains("babelea merge <base.bpack> <ours.bpack> <theirs.bpack> -o <out.bpack> [--json]"),
        "help must list merge subcommand, got:\n{stdout}"
    );
}

#[test]
fn cli_diff_outputs_markdown_and_json_for_changes() {
    let dir = temp_dir("diff_basic");
    let old_pack = export_txt_to_bpack(
        &dir,
        "old",
        "Gateway timeout is 30 seconds.\nAlpha service runs in Tokyo.\nLegacy queue is enabled.\n",
    );
    let new_pack = export_txt_to_bpack(
        &dir,
        "new",
        "Gateway timeout is 45 seconds.\nAlpha service runs in Tokyo.\nBeta cache uses Redis.\n",
    );

    // Markdown output
    let md_out = run_cli(&[
        "diff",
        old_pack.to_str().unwrap(),
        new_pack.to_str().unwrap(),
    ]);
    assert!(
        md_out.status.success(),
        "babelea diff failed: {}",
        String::from_utf8_lossy(&md_out.stderr)
    );
    let md_text = String::from_utf8_lossy(&md_out.stdout);
    assert!(
        md_text.contains("# Epistemic Diff Report"),
        "expected markdown header, got:\n{md_text}"
    );
    assert!(
        md_text.contains("ValueAndTemporalShifts") && md_text.contains("AddedFacts"),
        "expected diff sections, got:\n{md_text}"
    );

    // JSON output
    let json_out = run_cli(&[
        "diff",
        old_pack.to_str().unwrap(),
        new_pack.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        json_out.status.success(),
        "babelea diff --json failed: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let json_str = String::from_utf8_lossy(&json_out.stdout);
    let parsed = parse_json(json_str.trim()).expect("diff --json must emit valid JSON");

    let stats = parsed.get("stats").expect("stats object");
    assert_eq!(
        stats.get("unchanged_live_facts").and_then(|v| v.as_f64()),
        Some(1.0),
        "Alpha service fact should be unchanged"
    );
    let added = parsed
        .get("added_facts")
        .and_then(|v| v.as_arr())
        .expect("added_facts array");
    let shifts = parsed
        .get("value_and_temporal_shifts")
        .and_then(|v| v.as_arr())
        .expect("value_and_temporal_shifts array");
    let retracted = parsed
        .get("retracted_facts")
        .and_then(|v| v.as_arr())
        .expect("retracted_facts array");
    assert!(!added.is_empty(), "expected at least one added fact");
    assert!(!retracted.is_empty(), "expected at least one retracted fact");
    assert!(
        !shifts.is_empty(),
        "expected numeric shift for Gateway timeout 30 -> 45, json={json_str}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_merge_clean_three_way_is_zero_retokenize_and_readable_by_inspect_and_query_pack() {
    let dir = temp_dir("merge_clean");
    let base_pack = export_txt_to_bpack(
        &dir,
        "base",
        "Core router listens on port 8080.\nAuth service validates JWT tokens.\n",
    );
    let ours_pack = export_txt_to_bpack(
        &dir,
        "ours",
        "Core router listens on port 8080.\nAuth service validates JWT tokens.\nBilling service runs in Osaka.\n",
    );
    let theirs_pack = export_txt_to_bpack(
        &dir,
        "theirs",
        "Core router listens on port 8080.\nAuth service validates JWT tokens.\nSearch service indexes Rust crates.\n",
    );
    let merged_path = dir.join("merged.bpack");

    let merge_out = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        merged_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        merge_out.status.success(),
        "babelea merge failed: {}",
        String::from_utf8_lossy(&merge_out.stderr)
    );
    assert!(merged_path.is_file(), "merged .bpack must be written");

    let json_str = String::from_utf8_lossy(&merge_out.stdout);
    let parsed = parse_json(json_str.trim()).expect("merge --json must emit valid JSON");
    assert_eq!(
        parsed.get("has_conflicts").and_then(|v| v.as_bool()),
        Some(false)
    );
    let stats = parsed.get("stats").expect("stats object");
    assert_eq!(
        stats.get("bpe_reencodes_performed").and_then(|v| v.as_f64()),
        Some(0.0),
        "3-way merge must perform 0 BPE re-encodes"
    );
    assert_eq!(
        stats.get("merged_live_facts").and_then(|v| v.as_f64()),
        Some(4.0),
        "merged pack should contain 2 base + 1 ours + 1 theirs = 4 facts"
    );

    // Verify with `babelea inspect`
    let inspect_out = run_cli(&["inspect", merged_path.to_str().unwrap()]);
    assert!(
        inspect_out.status.success(),
        "babelea inspect failed on merged pack: {}",
        String::from_utf8_lossy(&inspect_out.stderr)
    );
    let inspect_txt = String::from_utf8_lossy(&inspect_out.stdout);
    assert!(
        inspect_txt.contains("num_facts: 4"),
        "expected num_facts: 4 in inspect output, got:\n{inspect_txt}"
    );

    // Verify with `babelea query-pack` for both branch additions
    let q_ours = run_cli(&[
        "query-pack",
        merged_path.to_str().unwrap(),
        "Where does Billing service run?",
        "--show-pack",
    ]);
    assert!(q_ours.status.success(), "query-pack (ours) failed");
    assert!(
        String::from_utf8_lossy(&q_ours.stdout).contains("Osaka"),
        "merged pack must answer ours branch fact"
    );

    let q_theirs = run_cli(&[
        "query-pack",
        merged_path.to_str().unwrap(),
        "What does Search service index?",
        "--show-pack",
    ]);
    assert!(q_theirs.status.success(), "query-pack (theirs) failed");
    assert!(
        String::from_utf8_lossy(&q_theirs.stdout).contains("Rust"),
        "merged pack must answer theirs branch fact"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_merge_conflict_reports_deterministic_disputed_by_fork() {
    let dir = temp_dir("merge_conflict");
    let base_pack = export_txt_to_bpack(
        &dir,
        "base",
        "Gateway rate limit is 100 requests.\nCluster region is Osaka.\n",
    );
    let ours_pack = export_txt_to_bpack(
        &dir,
        "ours",
        "Gateway rate limit is 250 requests.\nCluster region is Osaka.\n",
    );
    let theirs_pack = export_txt_to_bpack(
        &dir,
        "theirs",
        "Gateway rate limit is 500 requests.\nCluster region is Osaka.\n",
    );
    let out_a = dir.join("conflict_a.bpack");
    let out_b = dir.join("conflict_b.bpack");

    let run_a = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        out_a.to_str().unwrap(),
        "--json",
    ]);
    let run_b = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        out_b.to_str().unwrap(),
        "--json",
    ]);
    assert!(run_a.status.success() && run_b.status.success());
    assert_eq!(
        run_a.stdout, run_b.stdout,
        "conflict JSON report must be bit-for-bit deterministic"
    );

    let json_str = String::from_utf8_lossy(&run_a.stdout);
    let parsed = parse_json(json_str.trim()).expect("valid JSON");
    assert_eq!(
        parsed.get("has_conflicts").and_then(|v| v.as_bool()),
        Some(true),
        "divergent numeric updates must produce a conflict fork, json={json_str}"
    );
    let forks = parsed
        .get("conflict_forks")
        .and_then(|v| v.as_arr())
        .expect("conflict_forks array");
    assert_eq!(forks.len(), 1);
    assert_eq!(
        forks[0].get("disputed_tag").and_then(|v| v.as_str()),
        Some("DISPUTED_BY")
    );

    // Markdown mode also prints DISPUTED_BY
    let md_run = run_cli(&[
        "merge",
        base_pack.to_str().unwrap(),
        ours_pack.to_str().unwrap(),
        theirs_pack.to_str().unwrap(),
        "-o",
        out_a.to_str().unwrap(),
    ]);
    assert!(md_run.status.success());
    let md_txt = String::from_utf8_lossy(&md_run.stdout);
    assert!(
        md_txt.contains("DISPUTED_BY"),
        "markdown merge report must surface DISPUTED_BY, got:\n{md_txt}"
    );

    // Output pack is still valid and inspectable
    let inspect = run_cli(&["inspect", out_a.to_str().unwrap()]);
    assert!(inspect.status.success());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_help_lists_what_if() {
    let out = run_cli(&["--help"]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("babelea what-if <file.bpack> --change <expr|signature>"),
        "help must list what-if subcommand, got:\n{stdout}"
    );
}

#[test]
fn cli_what_if_spec_contradiction_returns_muc_and_is_strictly_read_only() {
    let dir = temp_dir("what_if_spec");
    let pack = export_txt_to_bpack(
        &dir,
        "spec",
        "valve max_pressure <= 10 MPa.\nvalve min_pressure >= 2 MPa.\n",
    );
    let bytes_before = std::fs::read(&pack).expect("read bpack bytes before");

    // JSON output with contradicting counterfactual spec change
    let out_json = run_cli(&[
        "what-if",
        pack.to_str().unwrap(),
        "--change",
        "valve max_pressure >= 15 MPa",
        "--json",
    ]);
    assert!(
        out_json.status.success(),
        "babelea what-if --json failed: {}",
        String::from_utf8_lossy(&out_json.stderr)
    );
    let json_str = String::from_utf8_lossy(&out_json.stdout);
    let parsed = parse_json(json_str.trim()).expect("what-if --json must emit valid JSON");
    assert_eq!(
        parsed.get("has_violations").and_then(|v| v.as_bool()),
        Some(true),
        "contradicting pressure bound must trigger MUC violation, json={json_str}"
    );
    let mucs = parsed
        .get("violated_mucs")
        .and_then(|v| v.as_arr())
        .expect("violated_mucs array");
    assert!(!mucs.is_empty(), "expected at least one MUC");
    assert_eq!(
        mucs[0].get("verified_minimal").and_then(|v| v.as_bool()),
        Some(true),
        "MUC must be verified minimal"
    );
    let trace = mucs[0]
        .get("trace")
        .and_then(|v| v.as_str())
        .expect("trace string");
    assert!(
        trace.starts_with("[UNSAT "),
        "expected [UNSAT ...] trace, got {trace}"
    );

    // Markdown output
    let out_md = run_cli(&[
        "what-if",
        pack.to_str().unwrap(),
        "--change",
        "valve max_pressure >= 15 MPa",
    ]);
    assert!(out_md.status.success());
    let md_txt = String::from_utf8_lossy(&out_md.stdout);
    assert!(
        md_txt.contains("# Counterfactual What-If Report") && md_txt.contains("[UNSAT "),
        "expected markdown report with UNSAT trace, got:\n{md_txt}"
    );

    // Verify strictly read-only on `<file.bpack>`
    let bytes_after = std::fs::read(&pack).expect("read bpack bytes after");
    assert_eq!(
        bytes_before, bytes_after,
        "babelea what-if must never modify the input .bpack file"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_what_if_signature_mutation_computes_transitive_blast_radius() {
    let dir = temp_dir("what_if_sig");
    let repo_dir = dir.join("repo");
    std::fs::create_dir_all(repo_dir.join("src")).unwrap();
    std::fs::write(
        repo_dir.join("src/valve.rs"),
        "pub fn check_pressure(p: f64) -> bool { p <= 10.0 }\n\
         pub fn handle_valve(p: f64) -> bool { check_pressure(p) }\n\
         #[test]\n\
         fn test_valve_pressure() { assert!(handle_valve(5.0)); }\n",
    )
    .unwrap();

    let pack_path = dir.join("repo.bpack");
    let sync_out = run_cli(&[
        "sync",
        repo_dir.to_str().unwrap(),
        pack_path.to_str().unwrap(),
    ]);
    assert!(
        sync_out.status.success(),
        "babelea sync failed: {}",
        String::from_utf8_lossy(&sync_out.stderr)
    );
    let bytes_before = std::fs::read(&pack_path).unwrap();

    let out = run_cli(&[
        "what-if",
        pack_path.to_str().unwrap(),
        "--change",
        "pub fn check_pressure(p: f64, unit: u8) -> bool",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "babelea what-if signature mutation failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json_str = String::from_utf8_lossy(&out.stdout);
    let parsed = parse_json(json_str.trim()).expect("valid JSON");
    assert_eq!(
        parsed
            .get("signature_breaking_change")
            .and_then(|v| v.as_bool()),
        Some(true),
        "adding a parameter must be flagged as signature_breaking_change, json={json_str}"
    );
    let syms = parsed
        .get("affected_symbols")
        .and_then(|v| v.as_arr())
        .expect("affected_symbols array");
    let names: Vec<&str> = syms
        .iter()
        .filter_map(|s| s.get("qualified").and_then(|v| v.as_str()))
        .collect();
    assert!(
        names.iter().any(|n| n.contains("check_pressure")),
        "expected check_pressure in affected_symbols, got {names:?}"
    );
    assert!(
        names.iter().any(|n| n.contains("handle_valve")),
        "expected caller handle_valve in affected_symbols, got {names:?}"
    );

    let bytes_after = std::fs::read(&pack_path).unwrap();
    assert_eq!(bytes_before, bytes_after);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_help_lists_verify_proof_and_sigma_bench() {
    let out = run_cli(&["--help"]);
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("babelea verify-proof <proof.bproof> --bsrc <file.bsrc>"),
        "help must list verify-proof, got:\n{stdout}"
    );
    assert!(
        stdout.contains("babelea sigma-bench [--seed N] [--json]"),
        "help must list sigma-bench, got:\n{stdout}"
    );
}

#[test]
fn cli_verify_proof_valid_exits_zero_and_tamper_or_revoked_exits_nonzero() {
    use babelea::bpack::{write_bpack, Bpack, BuildOptions, Tombstone};
    use babelea::index::Index;
    use babelea::ingest::{ingest_raw_facts, RawFact};
    use babelea::serve::bproof::{
        BproofCertificate, BproofIssueParams, BproofSpanInput, BsrcMerkleTree,
        TRUST_TIER_L2_VERIFIED,
    };
    use babelea::store::Store;
    use babelea::tokenizer::NaiveTokenizer;

    let dir = temp_dir("verify_proof");
    let source_text = "Osaka datacenter maintains 99.99% uptime under SLA-2026.\n";
    let bsrc_path = dir.join("source.bsrc");
    std::fs::write(&bsrc_path, source_text.as_bytes()).unwrap();

    // Build a matching .bpack with exact source_span so --bpack verification succeeds
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();
    let raws = vec![RawFact {
        statement: source_text.trim().to_string(),
        source_span: (0, source_text.len()),
        aliases: Vec::new(),
        title: Some("sla.md".to_string()),
    }];
    ingest_raw_facts(&mut store, &mut index, &tok, &raws, "sla", 20400);
    let bpack_path = dir.join("sla.bpack");
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let opened = Bpack::open(&bpack_path).unwrap();
    let fact_id = opened.fact_meta_v2(0).unwrap().fact_id_hash;

    let tree = BsrcMerkleTree::build(source_text.as_bytes());
    let cert = BproofCertificate::issue(
        &tree,
        BproofIssueParams::default(),
        &[BproofSpanInput {
            fact_id,
            byte_start: 0,
            byte_len: source_text.len(),
            trust_tier: TRUST_TIER_L2_VERIFIED,
        }],
    )
    .unwrap();
    let proof_bytes = cert.to_bytes();
    let proof_path = dir.join("sla.bproof");
    std::fs::write(&proof_path, &proof_bytes).unwrap();

    // 1. Valid proof without --bpack -> exit 0
    let ok_out = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        bsrc_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        ok_out.status.success(),
        "valid proof must exit 0: stdout={} stderr={}",
        String::from_utf8_lossy(&ok_out.stdout),
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let ok_json = parse_json(String::from_utf8_lossy(&ok_out.stdout).trim()).unwrap();
    assert_eq!(ok_json.get("valid").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        ok_json.get("verified_spans").and_then(|v| v.as_f64()),
        Some(1.0)
    );

    // 2. Valid proof WITH --bpack -> exit 0
    let ok_bpack = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        bsrc_path.to_str().unwrap(),
        "--bpack",
        bpack_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        ok_bpack.status.success(),
        "valid proof with --bpack must exit 0: {}",
        String::from_utf8_lossy(&ok_bpack.stdout)
    );

    // 3. 1-bit tamper on .bsrc -> non-zero exit + reject_reason
    let tampered_bsrc = dir.join("tampered.bsrc");
    let mut bad_src = source_text.as_bytes().to_vec();
    bad_src[0] ^= 0x01;
    std::fs::write(&tampered_bsrc, &bad_src).unwrap();
    let tamper_src_out = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        tampered_bsrc.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        !tamper_src_out.status.success(),
        "1-bit tampered .bsrc must exit non-zero"
    );
    let tamper_src_json =
        parse_json(String::from_utf8_lossy(&tamper_src_out.stdout).trim()).unwrap();
    assert_eq!(
        tamper_src_json.get("valid").and_then(|v| v.as_bool()),
        Some(false)
    );
    assert!(
        tamper_src_json
            .get("reject_reason")
            .and_then(|v| v.as_str())
            .is_some(),
        "must report reject_reason on tampered .bsrc"
    );

    // 4. 1-bit tamper on .bproof -> non-zero exit + reject_reason
    let tampered_proof = dir.join("tampered.bproof");
    let mut bad_proof = proof_bytes.clone();
    let last = bad_proof.len() - 1;
    bad_proof[last] ^= 0x01;
    std::fs::write(&tampered_proof, &bad_proof).unwrap();
    let tamper_proof_out = run_cli(&[
        "verify-proof",
        tampered_proof.to_str().unwrap(),
        "--bsrc",
        bsrc_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        !tamper_proof_out.status.success(),
        "1-bit tampered .bproof must exit non-zero"
    );
    let tamper_proof_json =
        parse_json(String::from_utf8_lossy(&tamper_proof_out.stdout).trim()).unwrap();
    assert_eq!(
        tamper_proof_json.get("valid").and_then(|v| v.as_bool()),
        Some(false)
    );

    // 5. Revoked (tombstoned) fact in --bpack -> non-zero exit + reject_reason
    let tomb_path = dir.join("sla.bpack.btomb");
    let mut tomb = Tombstone::new(opened.num_facts());
    tomb.mark_dead(0);
    tomb.save_to_path(&tomb_path).unwrap();
    let revoked_out = run_cli(&[
        "verify-proof",
        proof_path.to_str().unwrap(),
        "--bsrc",
        bsrc_path.to_str().unwrap(),
        "--bpack",
        bpack_path.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        !revoked_out.status.success(),
        "revoked/tombstoned fact in --bpack must exit non-zero"
    );
    let revoked_json = parse_json(String::from_utf8_lossy(&revoked_out.stdout).trim()).unwrap();
    assert_eq!(
        revoked_json.get("valid").and_then(|v| v.as_bool()),
        Some(false)
    );
    assert!(
        revoked_json
            .get("reject_reason")
            .and_then(|v| v.as_str())
            .is_some(),
        "must report reject_reason on revoked proof"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_sigma_bench_outputs_markdown_and_deterministic_json() {
    let md_out = run_cli(&["sigma-bench", "--seed", "20261216"]);
    assert!(
        md_out.status.success(),
        "babelea sigma-bench failed: {}",
        String::from_utf8_lossy(&md_out.stderr)
    );
    let md_txt = String::from_utf8_lossy(&md_out.stdout);
    assert!(
        md_txt.contains("Babelea Sigma 7D Benchmark Report") && md_txt.contains("| 7 |"),
        "expected 7D markdown table, got:\n{md_txt}"
    );

    let json_a = run_cli(&["sigma-bench", "--seed", "20261216", "--json"]);
    let json_b = run_cli(&["sigma-bench", "--seed", "20261216", "--json"]);
    assert!(json_a.status.success() && json_b.status.success());

    let parsed_a = parse_json(String::from_utf8_lossy(&json_a.stdout).trim()).unwrap();
    let parsed_b = parse_json(String::from_utf8_lossy(&json_b.stdout).trim()).unwrap();
    assert_eq!(
        parsed_a.get("num_dimensions").and_then(|v| v.as_f64()),
        Some(7.0)
    );
    assert_eq!(
        parsed_a.get("corpus_digest_hex"),
        parsed_b.get("corpus_digest_hex"),
        "sigma-bench corpus digest must be deterministic for the same seed"
    );
    assert_eq!(
        parsed_a.get("seed").and_then(|v| v.as_f64()),
        Some(20261216.0)
    );
}

#[test]
fn mcp_tools_list_preserves_16_baseline_and_exposes_sigma_tools_via_tools_call() {
    use babelea::serve::{handle_rpc_line, JsonVal};
    use babelea::{BuildOptions, Index, NaiveTokenizer, OverlayEngine, Store};

    let dir = temp_dir("mcp_sigma");
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();
    let stmt = "Osaka cluster runs Babelea v0.4.0 Sigma.";
    let ids = babelea::ingest::ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[babelea::ingest::RawFact {
            statement: stmt.to_string(),
            source_span: (0, stmt.len()),
            aliases: Vec::new(),
            title: Some("cluster.md".to_string()),
        }],
        "infra",
        20_800,
    );
    let bpack_path = dir.join("cluster.bpack");
    babelea::bpack::write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default())
        .unwrap();

    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();

    // 1. tools/list returns 16 baseline + 4 Sigma = 20 tools
    let list_resp = handle_rpc_line(
        &mut engine,
        &tok,
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
    )
    .expect("tools/list response");
    let list_json = parse_json(&list_resp).unwrap();
    let tools = list_json
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(JsonVal::as_arr)
        .expect("tools array");
    assert_eq!(tools.len(), 20, "expected 16 baseline + 4 Sigma tools");

    let names: Vec<&str> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(JsonVal::as_str))
        .collect();
    assert_eq!(names[0], "babelea_query");
    assert_eq!(names[15], "babelea_stats");
    assert_eq!(
        &names[16..],
        &[
            "babelea_issue_proof",
            "babelea_verify_proof",
            "babelea_sigma_capabilities",
            "babelea_sigma_bench",
        ]
    );

    // 2. Call babelea_sigma_capabilities via standard MCP tools/call
    let cap_resp = handle_rpc_line(
        &mut engine,
        &tok,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_sigma_capabilities","arguments":{}}}"#,
    )
    .expect("capabilities response");
    let cap_json = parse_json(&cap_resp).unwrap();
    assert_eq!(
        cap_json
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert!(
        cap_json
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .is_some(),
        "tools/call must return structuredContent for babelea_sigma_capabilities"
    );

    // 3. Call babelea_issue_proof and babelea_verify_proof roundtrip via MCP tools/call
    let issue_req = format!(
        r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"babelea_issue_proof","arguments":{{"bsrc_text":"{stmt}","fact_ids":["{}"]}}}}}}"#,
        ids[0]
    );
    let issue_resp = handle_rpc_line(&mut engine, &tok, &issue_req).expect("issue_proof resp");
    let issue_json = parse_json(&issue_resp).unwrap();
    assert_eq!(
        issue_json
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(|v| v.as_bool()),
        Some(false),
        "babelea_issue_proof failed: {issue_resp}"
    );
    let cert_hex = issue_json
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .and_then(|s| s.get("certificate_hex"))
        .and_then(JsonVal::as_str)
        .expect("certificate_hex in structuredContent");

    let verify_req = format!(
        r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"babelea_verify_proof","arguments":{{"certificate_hex":"{cert_hex}","bsrc_text":"{stmt}"}}}}}}"#
    );
    let verify_resp = handle_rpc_line(&mut engine, &tok, &verify_req).expect("verify_proof resp");
    let verify_json = parse_json(&verify_resp).unwrap();
    assert_eq!(
        verify_json
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        verify_json
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .and_then(|s| s.get("valid"))
            .and_then(|v| v.as_bool()),
        Some(true),
        "MCP tools/call verify_proof must validate issued certificate: {verify_resp}"
    );

    // 4. Call babelea_sigma_bench via standard MCP tools/call
    let bench_resp = handle_rpc_line(
        &mut engine,
        &tok,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"babelea_sigma_bench","arguments":{"seed":20261216}}}"#,
    )
    .expect("sigma_bench resp");
    let bench_json = parse_json(&bench_resp).unwrap();
    assert_eq!(
        bench_json
            .get("result")
            .and_then(|r| r.get("isError"))
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        bench_json
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .and_then(|s| s.get("num_dimensions"))
            .and_then(|v| v.as_f64()),
        Some(7.0)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lib_v040_sigma_facade_reexports_are_accessible() {
    let schemas = babelea::sigma::sigma_tool_schemas();
    assert_eq!(schemas.len(), 4);
    assert!(babelea::sigma::is_sigma_rpc_method("babelea_sigma_bench"));
    assert!(babelea::sigma::is_sigma_rpc_method("babelea/sigma_bench"));
    assert_eq!(babelea::sigma::DEFAULT_SIGMA_BENCH_SEED, 0x516A_2026);
    assert_eq!(babelea::sigma::DISPUTED_BY_TAG, "DISPUTED_BY");

    let ws = babelea::sigma::CounterfactualWorkspace::new();
    assert_eq!(ws.symbol_count(), 0);
}
