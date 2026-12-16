//! Integration test suite for Babelea v0.4.0 Phase 12 (Parent Epic #84).
//!
//! - Sub-Issue #85: Monotonic KV-Prefix Pinning & Tail Δ-Frame default integration
//!   in `babelea hook prefetch --session S` and MCP session query handling.

use std::path::PathBuf;
use std::process::Command;

use babelea::bpack::{compile_to_bytes, write_bpack, Bpack, BuildOptions};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::repack::kv_delta::{KvDeltaCandidate, KvDeltaConfig, KvMonotonicSessionLedger};
use babelea::serve::{handle_rpc_line, parse_json, JsonVal};
use babelea::store::Store;
use babelea::tokenizer::{O200kTokenizer, Tokenizer};

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "babelea_v040_p12_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self { path: dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn phase12_corpus() -> Vec<&'static str> {
    vec![
        "Production PostgreSQL cluster runs in ap-northeast-3 Osaka on port 5432.",
        "Staging PostgreSQL replica runs in ap-northeast-1 Tokyo on port 5433.",
        "Redis session cache listens on port 6380 with 256MB maxmemory.",
        "Valkey rate-limiter shard listens on port 6381 in Osaka.",
        "Checkout microservice deploys via ArgoCD every Tuesday at 09:00 JST.",
        "Billing webhook signer uses Ed25519 key rotation every 90 days.",
        "Prometheus scrapes gateway metrics at /metrics on port 9090.",
        "Grafana alerting forwards P1 incidents to PagerDuty channel ops-core.",
        "OAuth2 token issuer enforces 15-minute access token TTL.",
        "CDN edge cache invalidation runs through CloudFront distribution E99ALPHA.",
        "Kafka order events topic uses 12 partitions with 7-day retention.",
        "Search indexer compacts bpack shards nightly at 03:00 UTC.",
    ]
}

fn build_phase12_store_and_index<T: Tokenizer>(tok: &T) -> (Store, Index) {
    let mut store = Store::new();
    let mut index = Index::new();
    let raws: Vec<RawFact> = phase12_corpus()
        .into_iter()
        .enumerate()
        .map(|(i, stmt)| RawFact {
            statement: stmt.to_string(),
            source_span: (0, stmt.len()),
            title: Some(format!("ops_{i}")),
            aliases: vec![],
        })
        .collect();
    ingest_raw_facts(&mut store, &mut index, tok, &raws, "ops", 20_400);
    (store, index)
}

#[test]
fn issue_85_kv_ledger_binary_roundtrip_and_checksum_guard() {
    let tok = O200kTokenizer::new();
    let mut ledger = KvMonotonicSessionLedger::new();
    let cfg = KvDeltaConfig {
        turn1_prefix_budget: 120,
        delta_budget: 48,
        ..KvDeltaConfig::default()
    };
    let c1 = KvDeltaCandidate {
        fact_id: 101,
        version_serial: 1,
        relevance: 9.0,
        bloom40: 0,
        verbatim_tokens: tok.encode_text("Production PostgreSQL runs in Osaka.").len(),
        skeleton_tokens: None,
        tier: 2,
        source_id: 1,
        subject: "postgresql".into(),
        attribute_key: "runs in".into(),
        value: "Osaka".into(),
        verbatim_span: "Production PostgreSQL runs in Osaka.".into(),
        year_month: "2026-12".into(),
        valid_from_year: Some(2026),
        valid_to_year: None,
        is_superseded: false,
        supersedes_fact_id: None,
    };

    let f1 = ledger.advance_turn_with_tokenizer("Where does PostgreSQL run?", std::slice::from_ref(&c1), &cfg, &tok);
    assert_eq!(f1.turn, 1);
    assert!(f1.prefix_byte_identical);
    assert_eq!(f1.prefix_retention_bps, 10_000);

    let f2 = ledger.advance_turn_with_tokenizer("Where does PostgreSQL run?", &[c1], &cfg, &tok);
    assert_eq!(f2.turn, 2);
    assert!(f2.prefix_byte_identical);
    assert!(f2.suppressed_duplicate_tokens > 0);
    assert_eq!(f2.suppressed_duplicate_facts, 1);

    let encoded = ledger.encode();
    let decoded = KvMonotonicSessionLedger::decode(&encoded).expect("decode valid ledger");
    assert_eq!(decoded.prefix_bytes(), ledger.prefix_bytes());
    assert_eq!(decoded.turn_count, 2);
    assert_eq!(
        decoded.total_suppressed_duplicate_tokens,
        ledger.total_suppressed_duplicate_tokens
    );
    assert!(decoded.verify_prefix_integrity());

    // Tampering any byte must fail FNV-1a checksum verification.
    let mut tampered = encoded;
    tampered[10] ^= 0xFF;
    assert!(KvMonotonicSessionLedger::decode(&tampered).is_err());
}

#[test]
fn issue_85_ten_turn_mcp_query_preserves_100pct_turn1_prefix_and_budget() {
    let tok = O200kTokenizer::new();
    let (store, index) = build_phase12_store_and_index(&tok);
    let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut eng = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).expect("open bpack"));

    let turn1_budget = 160usize;
    let delta_budget = 48usize;
    let queries = [
        "Where does Production PostgreSQL run?",
        "Where does Production PostgreSQL run?", // exact repeat -> duplicate suppression
        "What port does Redis session cache use?",
        "When does Checkout microservice deploy via ArgoCD?",
        "How often does Billing webhook signer rotate Ed25519 keys?",
        "Where does Prometheus scrape gateway metrics?",
        "Which channel does Grafana alerting forward P1 incidents to?",
        "What is the OAuth2 access token TTL?",
        "Which CloudFront distribution handles CDN edge cache invalidation?",
        "How many partitions does the Kafka order events topic use?",
    ];

    let mut turn1_prefix_bytes: Option<Vec<u8>> = None;
    let mut saw_suppressed_duplicates = false;
    let mut prev_total_suppressed = 0usize;

    for (idx, q) in queries.iter().enumerate() {
        let req = format!(
            r#"{{"jsonrpc":"2.0","id":{},"method":"tools/call","params":{{"name":"babelea_query","arguments":{{"query":"{}","session_id":"mcp-10turn","budget_tokens":{},"delta_budget_tokens":{}}}}}}}"#,
            idx + 1,
            q,
            turn1_budget,
            delta_budget
        );
        let raw_resp = handle_rpc_line(&mut eng, &tok, &req).expect("rpc response");
        let resp = parse_json(&raw_resp).expect("parse rpc json");
        let sc = resp
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .expect("structuredContent");

        assert_eq!(sc.get("kv_delta_mode").and_then(JsonVal::as_bool), Some(true));
        assert_eq!(
            sc.get("turn").and_then(JsonVal::as_u64),
            Some((idx + 1) as u64)
        );
        assert_eq!(
            sc.get("prefix_byte_identical").and_then(JsonVal::as_bool),
            Some(true),
            "Turn {} broke prefix byte-identity",
            idx + 1
        );
        assert_eq!(
            sc.get("prefix_retention_ratio").and_then(JsonVal::as_f64),
            Some(1.0)
        );

        let prefix_text = sc
            .get("prefix_text")
            .and_then(JsonVal::as_str)
            .expect("prefix_text");
        let prefix_tokens = sc
            .get("prefix_tokens")
            .and_then(JsonVal::as_usize)
            .expect("prefix_tokens");
        let delta_tokens = sc
            .get("delta_tokens")
            .and_then(JsonVal::as_usize)
            .expect("delta_tokens");
        let tail_delta = sc
            .get("tail_delta_text")
            .and_then(JsonVal::as_str)
            .expect("tail_delta_text");
        let suppressed_now = sc
            .get("suppressed_duplicate_tokens")
            .and_then(JsonVal::as_usize)
            .expect("suppressed_duplicate_tokens");
        let total_suppressed = sc
            .get("total_suppressed_duplicate_tokens")
            .and_then(JsonVal::as_usize)
            .expect("total_suppressed_duplicate_tokens");

        assert!(
            prefix_tokens <= turn1_budget,
            "Turn {} prefix_tokens {} exceeded budget {}",
            idx + 1,
            prefix_tokens,
            turn1_budget
        );
        assert!(
            delta_tokens <= delta_budget,
            "Turn {} delta_tokens {} exceeded delta_budget {}",
            idx + 1,
            delta_tokens,
            delta_budget
        );
        if !tail_delta.is_empty() {
            let real_delta_toks = tok.encode_text(tail_delta).len();
            assert!(
                real_delta_toks <= delta_budget,
                "Turn {} real delta tokens {} exceeded delta_budget {}",
                idx + 1,
                real_delta_toks,
                delta_budget
            );
        }

        if idx == 0 {
            assert!(!prefix_text.is_empty(), "Turn 1 must establish a non-empty prefix");
            assert_eq!(delta_tokens, 0, "Turn 1 must have 0 delta tokens");
            turn1_prefix_bytes = Some(prefix_text.as_bytes().to_vec());
        } else {
            assert_eq!(
                Some(prefix_text.as_bytes()),
                turn1_prefix_bytes.as_deref(),
                "Turn {} prefix bytes diverged from Turn 1",
                idx + 1
            );
        }

        if idx == 1 {
            assert!(
                suppressed_now > 0,
                "Repeated Turn-2 query must suppress duplicate tokens"
            );
            saw_suppressed_duplicates = true;
        }
        assert!(total_suppressed >= prev_total_suppressed);
        prev_total_suppressed = total_suppressed;
    }

    assert!(saw_suppressed_duplicates);
    assert!(prev_total_suppressed > 0);
}

#[test]
fn issue_85_ten_turn_hook_prefetch_cli_preserves_100pct_prefix_and_metrics() {
    let tok = O200kTokenizer::new();
    let tmp = TempDirGuard::new("hook_10turn");
    let bp = tmp.path.join("ops.bpack");
    let (store, index) = build_phase12_store_and_index(&tok);
    write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).expect("write bpack");

    let bin = env!("CARGO_BIN_EXE_babelea");
    let turn1_budget = 160usize;
    let delta_budget = 48usize;
    let queries = [
        "Where does Production PostgreSQL run?",
        "Where does Production PostgreSQL run?",
        "What port does Redis session cache use?",
        "When does Checkout microservice deploy via ArgoCD?",
        "How often does Billing webhook signer rotate Ed25519 keys?",
        "Where does Prometheus scrape gateway metrics?",
        "Which channel does Grafana alerting forward P1 incidents to?",
        "What is the OAuth2 access token TTL?",
        "Which CloudFront distribution handles CDN edge cache invalidation?",
        "How many partitions does the Kafka order events topic use?",
    ];

    let mut turn1_prefix_bytes: Option<Vec<u8>> = None;
    for (idx, q) in queries.iter().enumerate() {
        let out = Command::new(bin)
            .args([
                "hook",
                "prefetch",
                bp.to_str().unwrap(),
                q,
                "--session",
                "cli-10turn",
                "--budget",
                &turn1_budget.to_string(),
                "--delta-budget",
                &delta_budget.to_string(),
                "--json",
            ])
            .output()
            .expect("run babelea hook prefetch");
        assert!(
            out.status.success(),
            "hook prefetch failed on turn {}: {}",
            idx + 1,
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("[babelea-kv]") && stderr.contains("prefix_retention=100.0%"),
            "expected kv observability metrics on stderr, got: {stderr:?}"
        );

        let stdout = String::from_utf8_lossy(&out.stdout);
        let j = parse_json(stdout.trim()).expect("parse hook prefetch json");
        assert_eq!(j.get("kv_delta_mode").and_then(JsonVal::as_bool), Some(true));
        assert_eq!(
            j.get("turn").and_then(JsonVal::as_u64),
            Some((idx + 1) as u64)
        );
        assert_eq!(
            j.get("prefix_byte_identical").and_then(JsonVal::as_bool),
            Some(true)
        );
        assert_eq!(
            j.get("prefix_retention_ratio").and_then(JsonVal::as_f64),
            Some(1.0)
        );
        let prefix_text = j.get("prefix_text").and_then(JsonVal::as_str).unwrap();
        let prefix_tokens = j.get("prefix_tokens").and_then(JsonVal::as_usize).unwrap();
        let delta_tokens = j.get("delta_tokens").and_then(JsonVal::as_usize).unwrap();
        assert!(prefix_tokens <= turn1_budget);
        assert!(delta_tokens <= delta_budget);

        if idx == 0 {
            assert!(!prefix_text.is_empty());
            assert_eq!(delta_tokens, 0);
            turn1_prefix_bytes = Some(prefix_text.as_bytes().to_vec());
        } else {
            assert_eq!(
                Some(prefix_text.as_bytes()),
                turn1_prefix_bytes.as_deref(),
                "CLI Turn {} prefix bytes diverged from Turn 1",
                idx + 1
            );
        }
        if idx == 1 {
            let sup = j
                .get("suppressed_duplicate_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap();
            assert!(sup > 0, "CLI Turn 2 must suppress duplicate tokens");
        }
    }
}
