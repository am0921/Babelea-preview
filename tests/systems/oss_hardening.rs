//! Comprehensive regression tests for OSS hardening fixes across storage,
//! overlay/WAL/compaction, MCP/JSON-RPC, Neveremem, CLI, tokenizer, code AST,
//! date normalization, derivation retraction, text normalization, and federated pools.

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{merge_bpacks, write_bpack, Bpack, BsrcStore, BuildOptions};
use babelea::code::{
    atomize_python, atomize_rust, atomize_typescript, extract_call_edges, CodeFactOptions,
};
use babelea::derive::retract_derived;
use babelea::fact::{fact_id_for, Fact, FactKind, SourceRef, TokenBlock, TokenId};
use babelea::federated::{FederatedMount, PackDomain};
use babelea::index::Index;
use babelea::ingest::{ingest, ingest_raw_facts, RawFact};
use babelea::memory::{MappedMemoryPack, MemoryIndex};
use babelea::neveremem::{
    apply_deterministic_decay, build_repository_index, ingest_raw_text_to_repo,
    inject_within_budget_with_tokenizer, load_memory_repo, IngestOptions,
};
use babelea::normalize::{normalize_text, parse_iso_day, resolve_relative_date_additive};
use babelea::overlay::OverlayEngine;
use babelea::pack::Pack;
use babelea::resolve::days_from_civil;
use babelea::serialize::serialize_transition_chains_within_budget;
use babelea::serve::{handle_rpc_line, parse_json, serve_stdio};
use babelea::store::Store;
use babelea::text_norm::{content_stems, DedupSignature};
use babelea::tokenizer::{O200kTokenizer, PluggableBpeTokenizer, Tokenizer};
use std::collections::HashSet;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "babelea_hardening_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn bsrc_store_invalid_utf8_returns_empty_safely() {
    let tmp = TempDirGuard::new("bsrc_utf8");
    let p = tmp.path().join("ok.bsrc");
    BsrcStore::write(&p, "hello world").unwrap();

    let store = BsrcStore::open(&p).unwrap();
    assert_eq!(store.as_str(), "hello world");
    assert_eq!(store.excerpt((0, 5)), Some("hello"));
    assert_eq!(store.excerpt((100, 110)), None);

    // Simulate external corruption of the mapped payload into invalid UTF-8.
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        f.seek(SeekFrom::Start(24)).unwrap();
        f.write_all(&[0xFF, 0xFE, 0xFD, 0x80]).unwrap();
    }
    // On Linux, clean MAP_PRIVATE pages observe page-cache updates immediately,
    // so as_str() must detect invalid UTF-8 without UB and return "".
    #[cfg(target_os = "linux")]
    {
        assert_eq!(store.as_str(), "");
        assert_eq!(store.excerpt((0, 4)), None);
    }
    // On non-Linux Unix (e.g. macOS/XNU), an already-faulted MAP_PRIVATE page
    // may retain its private copy; either way, reading must remain safe (no UB).
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let s = store.as_str();
        assert!(s.is_empty() || s == "hello world", "unexpected text: {s:?}");
        if s.is_empty() {
            assert_eq!(store.excerpt((0, 4)), None);
        }
    }
    drop(store);
    // Reopening the corrupted file must fail cleanly on all platforms.
    assert!(BsrcStore::open(&p).is_err());

    // Also verify from_bytes rejects invalid UTF-8 deterministically on all platforms.
    let corrupted = std::fs::read(&p).unwrap();
    assert!(BsrcStore::from_bytes(corrupted).is_err());
}

#[test]
fn bmem_rejects_crafted_headers_and_oversized_counts() {
    let tok: &O200kTokenizer = super::token_fixture();
    let mut bad_idx = Vec::new();
    bad_idx.extend_from_slice(b"BMEM");
    bad_idx.extend_from_slice(&1u32.to_le_bytes());
    bad_idx.extend_from_slice(&0u32.to_le_bytes()); // num_turns
    bad_idx.extend_from_slice(&0u32.to_le_bytes()); // str_pool_len
    bad_idx.extend_from_slice(&u32::MAX.to_le_bytes()); // n_exp huge
    assert!(MemoryIndex::from_bytes(&bad_idx, tok).is_err());

    let mut bad_mapped = Vec::new();
    bad_mapped.extend_from_slice(b"BMEM");
    bad_mapped.extend_from_slice(&1u32.to_le_bytes());
    bad_mapped.extend_from_slice(&5u32.to_le_bytes()); // num_turns = 5
    bad_mapped.extend_from_slice(&0u32.to_le_bytes()); // str_pool_len = 0
    bad_mapped.extend_from_slice(&0u32.to_le_bytes()); // n_exp = 0
    bad_mapped.extend_from_slice(&0u32.to_le_bytes()); // num_postings = 0
                                                       // Truncated turn metadata -> must return Err, never panic.
    assert!(MappedMemoryPack::from_bytes(bad_mapped).is_err());
}

#[test]
fn bpack_merge_isolates_facets_and_lsm_shadows_tombstones() {
    let tmp = TempDirGuard::new("merge_lsm");
    let tok: &O200kTokenizer = super::token_fixture();
    let p1 = tmp.path().join("s1.bpack");
    let p2 = tmp.path().join("s2.bpack");
    let out = tmp.path().join("merged.bpack");

    // Shard 1: pack "alpha" has two facts.
    let mut s1 = Store::new();
    let mut i1 = Index::new();
    let ids1 = ingest(
        &mut s1,
        &mut i1,
        &SentenceAtomizer,
        tok,
        "Alpha service runs on port 8081. Alpha fallback runs on port 8082.",
        "alpha",
        20_000,
    );
    write_bpack(&p1, &s1, &i1, tok, &BuildOptions::default()).unwrap();

    // Shard 2: pack "beta" has one new fact + a superseded copy of shard 1's first fact (same pack "alpha" -> same FactId).
    let mut s2 = Store::new();
    let mut i2 = Index::new();
    ingest(
        &mut s2,
        &mut i2,
        &SentenceAtomizer,
        tok,
        "Alpha service runs on port 8081.",
        "alpha",
        20_001,
    );
    ingest(
        &mut s2,
        &mut i2,
        &SentenceAtomizer,
        tok,
        "Beta service runs on port 9090.",
        "beta",
        20_001,
    );
    // Mark shard 2's copy of ids1[0] as superseded so newer shard shadows shard 1.
    let beta_id = s2
        .active_facts()
        .find(|f| f.id != ids1[0])
        .map(|f| f.id)
        .unwrap();
    s2.apply_supersession(beta_id, ids1[0]);
    write_bpack(&p2, &s2, &i2, tok, &BuildOptions::default()).unwrap();

    let bp1 = Bpack::open(&p1).unwrap();
    let bp2 = Bpack::open(&p2).unwrap();
    merge_bpacks(
        &[(&bp1, None), (&bp2, None)],
        &out,
        &BuildOptions::default(),
    )
    .unwrap();

    let merged = Bpack::open(&out).unwrap();
    // Both facets must have distinct bit positions (no collision on bit 0).
    let mask_a = merged.facet_mask_for_pack("alpha").expect("alpha facet");
    let mask_b = merged.facet_mask_for_pack("beta").expect("beta facet");
    assert_ne!(
        mask_a, mask_b,
        "shard facets must not collide onto the same bit"
    );

    // Newer shard's superseded fact must NOT be resurrected by older shard 1.
    let qt = tok.encode_text("Alpha service port 8081");
    let (hits, _) = merged.search_block_max_wand(&qt, None, None, 16);
    assert!(
        hits.iter().all(|h| h.fact_id != ids1[0]),
        "superseded fact from newer shard must shadow older shard copy"
    );
}

#[test]
fn wal_torn_tail_truncates_and_subsequent_appends_survive_reopen() {
    let tmp = TempDirGuard::new("wal_torn");
    let tok: &O200kTokenizer = super::token_fixture();
    let bp = tmp.path().join("mem.bpack");
    let tomb = tmp.path().join("mem.btomb");
    let wal = tmp.path().join("mem.bwal");

    {
        let mut eng =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tomb), Some(&wal), tok).unwrap();
        eng.upsert_fact(
            tok,
            "First durable fact alpha.",
            "notes",
            None,
            vec![],
            None,
        )
        .unwrap();
    }
    // Simulate crash leaving 7 torn trailing bytes at EOF of WAL.
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().append(true).open(&wal).unwrap();
        f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03])
            .unwrap();
    }
    // Reopen (truncates torn tail) and append a second fact.
    {
        let mut eng =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tomb), Some(&wal), tok).unwrap();
        assert_eq!(eng.stats().delta_facts, 1);
        eng.upsert_fact(
            tok,
            "Second durable fact beta.",
            "notes",
            None,
            vec![],
            None,
        )
        .unwrap();
    }
    // Reopen again: both facts must survive!
    {
        let eng =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tomb), Some(&wal), tok).unwrap();
        assert_eq!(eng.stats().delta_facts, 2);
    }
}

#[test]
fn session_turn_respects_exact_budget_for_resident_plus_tail() {
    let tmp = TempDirGuard::new("session_budget");
    let tok: &O200kTokenizer = super::token_fixture();
    let bp = tmp.path().join("sess.bpack");
    let mut eng = OverlayEngine::open_or_create_with_wal(&bp, None, None, tok).unwrap();
    for i in 0..12 {
        eng.upsert_fact(
            tok,
            &format!(
                "Service worker {i} processes payment batch queue with timeout {} ms.",
                100 + i
            ),
            "ops",
            None,
            vec![],
            None,
        )
        .unwrap();
    }
    let budget = 24;
    let res = eng.session_turn(
        tok,
        "s1",
        "Service worker payment batch queue",
        budget,
        0.5,
        16,
    );
    assert!(
        res.resident_prefix_tokens.len() + res.fleeting_tail_tokens.len() <= budget,
        "resident ({}) + tail ({}) exceeded budget ({budget})",
        res.resident_prefix_tokens.len(),
        res.fleeting_tail_tokens.len()
    );
}

#[test]
fn json_parser_and_mcp_hardening_checks() {
    // 1. Deep nesting rejected cleanly.
    let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
    assert!(parse_json(&deep).is_err());

    // 2. Unpaired / malformed UTF-16 surrogates rejected without panic; valid pair decodes.
    assert!(parse_json(r#""\uD83D""#).is_err());
    assert!(parse_json(r#""\uD83D\u0041""#).is_err());
    assert!(parse_json(r#""\uDC00""#).is_err());
    assert_eq!(
        parse_json(r#""\uD83D\uDE00""#).unwrap().as_str(),
        Some("😀")
    );

    // 3. Unescaped control chars, trailing garbage, and non-finite numbers rejected.
    assert!(parse_json("\"hello\nworld\"").is_err());
    assert!(parse_json("{\"a\":1} trailing").is_err());
    assert!(parse_json("1e500").is_err());

    // 4. MCP protocol, schema array items, string fact_id, and unbound confinement.
    let tmp = TempDirGuard::new("mcp_hardening");
    let tok: &O200kTokenizer = super::token_fixture();
    let bp = tmp.path().join("mcp.bpack");
    let mut eng = OverlayEngine::open_or_create_with_wal(&bp, None, None, tok).unwrap();

    // Non-object JSON -> -32600.
    let arr_resp = parse_json(&handle_rpc_line(&mut eng, tok, "[1,2,3]").unwrap()).unwrap();
    assert_eq!(
        arr_resp
            .get("error")
            .and_then(|e| e.get("code"))
            .and_then(|c| c.as_f64()),
        Some(-32600.0)
    );

    // Unknown babelea/* direct RPC -> -32601.
    let unk_resp = parse_json(
        &handle_rpc_line(
            &mut eng,
            tok,
            r#"{"jsonrpc":"2.0","id":1,"method":"babelea/nope"}"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        unk_resp
            .get("error")
            .and_then(|e| e.get("code"))
            .and_then(|c| c.as_f64()),
        Some(-32601.0)
    );

    // Validate string arrays and the typed occurrence ID union.
    let list_resp = parse_json(
        &handle_rpc_line(
            &mut eng,
            tok,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        )
        .unwrap(),
    )
    .unwrap();
    let tools = list_resp
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(|t| t.as_arr())
        .unwrap();
    let mut saw_array_prop = false;
    for tool in tools {
        if let Some(props) = tool
            .get("inputSchema")
            .and_then(|s| s.get("properties"))
            .and_then(|p| p.as_obj())
        {
            for (key, schema) in props {
                if schema.get("type").and_then(|t| t.as_str()) == Some("array") {
                    saw_array_prop = true;
                    if key == "spans"
                        && tool.get("name").and_then(|v| v.as_str()) == Some("babelea_issue_proof")
                    {
                        let items = schema.get("items").unwrap();
                        assert_eq!(items.get("type").unwrap().as_str(), Some("object"));
                        for name in ["fact_id", "byte_start", "byte_len"] {
                            assert!(items.get("properties").unwrap().get(name).is_some());
                        }
                        continue;
                    }
                    if tool
                        .get("name")
                        .and_then(|n| n.as_str())
                        .is_some_and(|name| {
                            name.starts_with("babelea_research_") || name == "babelea_swarm"
                        })
                    {
                        let items = schema.get("items").unwrap();
                        match key.as_str() {
                            "answers" | "roots" | "targets" => {
                                assert_eq!(
                                    items.get("type").unwrap(),
                                    &parse_json(r#"["string","integer"]"#).unwrap()
                                );
                                continue;
                            }
                            "aliases" => {
                                assert_eq!(items.get("type").unwrap().as_str(), Some("array"));
                                assert!(items
                                    .get("items")
                                    .unwrap()
                                    .get("properties")
                                    .unwrap()
                                    .get("binder_occ")
                                    .is_some());
                                continue;
                            }
                            "tasks" => {
                                assert_eq!(items.get("type").unwrap().as_str(), Some("object"));
                                assert_eq!(
                                    items.get("required").unwrap(),
                                    &parse_json(r#"["task","approach","basin","subject_sha256","plan_sha256"]"#).unwrap()
                                );
                                for field in ["parents", "anchors"] {
                                    let nested = items
                                        .get("properties")
                                        .unwrap()
                                        .get(field)
                                        .unwrap()
                                        .get("items")
                                        .unwrap();
                                    assert_eq!(
                                        nested.get("type").unwrap().as_str(),
                                        Some("object")
                                    );
                                    assert_eq!(
                                        nested.get("required").unwrap().as_arr().unwrap().len(),
                                        2
                                    );
                                }
                                continue;
                            }
                            "scopes" | "confirmed_atoms" | "requires" => {
                                assert_eq!(items.get("type").unwrap().as_str(), Some("object"));
                                assert!(
                                    items.get("required").unwrap().as_arr().unwrap().len() >= 2
                                );
                                continue;
                            }
                            _ => {}
                        }
                    }
                    if key == "occ_ids" {
                        assert_eq!(schema.get("items").unwrap(), props.get("occ_id").unwrap());
                        continue;
                    }
                    assert_eq!(
                        schema
                            .get("items")
                            .and_then(|i| i.get("type"))
                            .and_then(|t| t.as_str()),
                        Some("string")
                    );
                }
            }
        }
    }
    assert!(saw_array_prop);

    // Unbound --mem-repo refuses arbitrary repo_dir.
    let outside_json = tmp
        .path()
        .join("outside")
        .to_string_lossy()
        .replace('\\', "\\\\");
    let req = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{{\"name\":\"babelea_neveremem_ingest\",\"arguments\":{{\"repo_dir\":\"{}\",\"text\":\"hello\"}}}}}}\n",
        outside_json
    );
    let mut out = Vec::new();
    serve_stdio(&mut eng, tok, Cursor::new(req.as_bytes()), &mut out).unwrap();
    let resp = parse_json(std::str::from_utf8(&out).unwrap().trim()).unwrap();
    assert_eq!(
        resp.get("result")
            .and_then(|r| r.get("isError"))
            .and_then(|v| v.as_bool()),
        Some(true)
    );

    // Upsert returns decimal string fact_ids (V8 safe).
    let up = parse_json(
        &handle_rpc_line(
            &mut eng,
            tok,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"babelea_upsert","arguments":{"text":"Billing API runs on port 8443."}}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    let fids = up
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .and_then(|sc| sc.get("fact_ids"))
        .and_then(|v| v.as_arr())
        .unwrap();
    assert!(
        fids[0].as_str().is_some(),
        "fact_id must be emitted as JSON string"
    );
}

#[test]
fn neveremem_control_chars_zero_budget_english_periods_and_archive_collision() {
    let tmp = TempDirGuard::new("neveremem_hardening");
    let repo = tmp.path().join("repo");
    let tok: &O200kTokenizer = super::token_fixture();

    // Control characters and newlines in subject override must not corrupt index.json or lock out rebuilds.
    let opts = IngestOptions {
        today_iso: "2026-10-01".to_string(),
        subject_override: Some("world\t\"bad\"\nline".to_string()),
        ..IngestOptions::default()
    };
    ingest_raw_text_to_repo(
        &repo,
        "Database runs PostgreSQL v16.2. Backup runs at 03:00 UTC.",
        &opts,
    )
    .unwrap();
    // Re-running build_repository_index must succeed (no self-lockout) and produce valid JSON.
    let n = build_repository_index(&repo).unwrap();
    assert!(n >= 1);
    let idx_json = std::fs::read_to_string(repo.join("index.json")).unwrap();
    assert!(
        parse_json(&idx_json).is_ok(),
        "index.json must remain valid JSON: {idx_json}"
    );

    // budget == 0 returns empty pack.
    let entries = load_memory_repo(&repo).unwrap();
    let empty_inj = inject_within_budget_with_tokenizer(tok, &entries, "PostgreSQL", 0, None, None);
    assert_eq!(empty_inj.used_tokens, 0);
    assert!(empty_inj.items.is_empty());

    // English period splitting separates sentences while preserving version `v16.2`.
    let inj =
        inject_within_budget_with_tokenizer(tok, &entries, "PostgreSQL v16.2", 100, None, None);
    assert!(
        inj.items.iter().any(|s| s.contains("v16.2")),
        "version number must not be split: {:?}",
        inj.items
    );

    // Archive filename collision must preserve existing archived file.
    let arch_dir = repo.join("archive");
    std::fs::create_dir_all(&arch_dir).unwrap();
    let entry_path = repo.join("entries").join("ep-collision.md");
    std::fs::write(
        &entry_path,
        "---\nid: ep-collision\ntype: episode\nsubject: world\nupdated: 2026-01-01\nsalience: 1\nstatus: active\ndepth: surface\n---\nOld episode.\n",
    )
    .unwrap();
    std::fs::write(arch_dir.join("ep-collision.md"), "EXISTING ARCHIVE").unwrap();

    let (_upd, archived) = apply_deterministic_decay(&repo, "2026-06-01").unwrap();
    assert_eq!(archived, 1);
    assert_eq!(
        std::fs::read_to_string(arch_dir.join("ep-collision.md")).unwrap(),
        "EXISTING ARCHIVE"
    );
    assert!(arch_dir.join("ep-collision-2.md").is_file());
}

#[test]
fn tokenizer_lossy_decode_preserves_kanji_and_emoji_around_truncated_utf8() {
    let tok: &O200kTokenizer = super::token_fixture();
    let mut seq = tok.encode_text("東京🚀");
    // Grab a single-byte non-ASCII token from an emoji split by taking only the first token of "😀".
    let emoji_toks = tok.encode_text("😀");
    if emoji_toks.len() >= 2 {
        seq.push(emoji_toks[0]); // dangling invalid UTF-8 lead byte
    }
    seq.extend(tok.encode_text("テスト"));
    let decoded = tok.decode(&seq);
    assert!(decoded.contains("東京"), "decoded lost 東京: {decoded:?}");
    assert!(decoded.contains("🚀"), "decoded lost 🚀: {decoded:?}");
    assert!(
        decoded.contains("テスト"),
        "decoded lost テスト: {decoded:?}"
    );

    let cl = PluggableBpeTokenizer::cl100k_base().unwrap();
    let mut seq2 = cl.encode_text("日本語🎉");
    let e2 = cl.encode_text("😀");
    if e2.len() >= 2 {
        seq2.push(e2[0]);
    }
    seq2.extend(cl.encode_text("完了"));
    let d2 = cl.decode(&seq2);
    assert!(d2.contains("日本語"), "cl100k decoded lost 日本語: {d2:?}");
    assert!(d2.contains("完了"), "cl100k decoded lost 完了: {d2:?}");

    // Reject malformed Base64 in from_tiktoken_str.
    assert!(
        PluggableBpeTokenizer::from_tiktoken_str("bad", "A=B= 0\n", "<|sep|>", r"\S+").is_err()
    );
}

#[test]
fn code_atomizers_and_call_edges_handle_docstrings_unsafe_impl_and_single_line_fns() {
    let py = r#"
def real_caller():
    """
    def fake_in_docstring():
        fake_call()
    """
    return real_callee()

def real_callee(): return 1
"#;
    let py_facts = atomize_python(&[("app.py".to_string(), py.to_string())]);
    assert!(py_facts
        .iter()
        .all(|f| !f.statement.contains("fake_in_docstring")));
    let py_edges = extract_call_edges("app.py", py, &HashSet::new());
    assert!(py_edges
        .iter()
        .any(|e| e.caller == "real_caller" && e.callee == "real_callee"));
    assert!(py_edges.iter().all(|e| e.caller != "fake_in_docstring"));

    let ts = "/*\nfunction commentedOut() {}\n*/\nexport function liveFn() { helperFn(); }\nfunction helperFn() {}\n";
    let ts_facts = atomize_typescript(&[("app.ts".to_string(), ts.to_string())]);
    assert!(ts_facts
        .iter()
        .all(|f| !f.statement.contains("commentedOut")));
    let ts_edges = extract_call_edges("app.ts", ts, &HashSet::new());
    assert!(ts_edges
        .iter()
        .any(|e| e.caller == "liveFn" && e.callee == "helperFn"));

    let rs = "pub struct Handle;\nunsafe impl Send for Handle {}\npub fn alpha() { beta(); }\npub fn beta() {}\n";
    let rs_facts = atomize_rust(
        &[("lib.rs".to_string(), rs.to_string())],
        CodeFactOptions::default(),
    );
    assert!(
        rs_facts
            .raws
            .iter()
            .any(|f| f.statement.contains("Handle") && f.statement.contains("Send")),
        "unsafe impl should be parsed: {:?}",
        rs_facts
            .raws
            .iter()
            .map(|r| &r.statement)
            .collect::<Vec<_>>()
    );
    let rs_edges = extract_call_edges("lib.rs", rs, &HashSet::new());
    assert!(rs_edges
        .iter()
        .any(|e| e.caller == "alpha" && e.callee == "beta"));
}

#[test]
fn dates_and_text_norm_and_memory_hardening() {
    assert!(parse_iso_day("2026-02-31").is_none());
    assert!(parse_iso_day("2026-01-01abc").is_none());
    let base = days_from_civil(2026, 3, 31);
    assert_eq!(parse_iso_day("2026-03-31"), Some(base));

    // ISO-8601 timestamp and word-internal "today" are preserved.
    let norm = normalize_text("Event at 2026-12-09T10:30:00Z via usatoday.com", base);
    assert!(
        norm.contains("2026-12-09T10:30:00Z"),
        "timestamp mangled: {norm}"
    );
    assert!(norm.contains("usatoday.com"), "domain mangled: {norm}");

    // Additive relative date: calendar-exact last month (Mar 31 -> Feb 28), non-date `[TAG]` allowed,
    // and multiple `"in "` occurrences handled.
    let lm = resolve_relative_date_additive("[OPS] reviewed last month", base);
    assert!(lm.ends_with("[2026-02-28]"), "got: {lm}");
    let multi_in = resolve_relative_date_additive("We live in Tokyo and deploy in 3 days", base);
    assert!(multi_in.ends_with("[2026-04-03]"), "got: {multi_in}");

    // Text normalization: Unicode Latin + '々' + comma-separated digit lists + symmetric digits.
    let stems = content_stems("résumé München 人々");
    assert!(stems.contains(&"résumé".to_string()), "{stems:?}");
    assert!(stems.contains(&"münchen".to_string()), "{stems:?}");
    assert!(stems.contains(&"人々".to_string()), "{stems:?}");

    let sig_list = DedupSignature::from_text("ports 1,2,3");
    let sig_num = DedupSignature::from_text("ports 123");
    assert_ne!(sig_list.digits, sig_num.digits);
    let sig_with_num = DedupSignature::from_text("Cache TTL is 300 seconds.");
    let sig_no_num = DedupSignature::from_text("Cache TTL is seconds.");
    assert!(!sig_no_num.is_near_duplicate_of(&[sig_with_num], 0.5));

    // Re-appending a named Unicode turn keeps only the newest occurrence visible.
    let tok: &O200kTokenizer = super::token_fixture();
    let mut mem = MemoryIndex::new();
    let text = "太郎：大阪オフィスへ移動しました。";
    let idx1 = mem.add_turn(tok, "s1", "t1", 20_000, text);
    let idx2 = mem.add_turn(tok, "s1", "t1", 20_000, text);
    assert_eq!((idx1, idx2, mem.len()), (0, 1, 2));
    assert!(mem.turn_view(idx1).is_none());
    assert_eq!(mem.turn_view(idx2), Some((20_000, "s1", "t1", text)));
}

#[test]
fn derive_retracts_cyclic_provenance_without_base_support() {
    let tok: &O200kTokenizer = super::token_fixture();
    let mut store = Store::new();
    let mut index = Index::new();

    let make_fact = |text: &str, derived_from: Vec<Vec<u64>>| {
        let block = tok.encode_fact(text);
        let id = fact_id_for(&block);
        Fact {
            id,
            surface_tokens: block.tokens.clone(),
            folded_tokens: Vec::new(),
            word_hashes: Vec::new(),
            block,
            entities: Vec::new(),
            kind: FactKind::Assertion,
            valid_from: None,
            valid_to: None,
            validity_explicit: false,
            recorded_at: 0,
            supersedes: None,
            superseded_by: None,
            subject: None,
            predicate: None,
            predicate_token_seqs: Vec::new(),
            predicate_ids: Vec::new(),
            source: SourceRef {
                pack: "p".to_string(),
                span: (0, 0),
                title: None,
            },
            relation: None,
            derived_from,
            derivation_depth: 1,
        }
    };

    let base = make_fact("Base premise P.", vec![]);
    let a_id = fact_id_for(&tok.encode_fact("Derived A."));
    let b_id = fact_id_for(&tok.encode_fact("Derived B."));
    let fa = make_fact("Derived A.", vec![vec![base.id], vec![b_id]]);
    let fb = make_fact("Derived B.", vec![vec![a_id]]);

    index.add(&base);
    store.insert(base.clone());
    index.add(&fa);
    store.insert(fa);
    index.add(&fb);
    store.insert(fb);

    // Remove the base premise: A <-> B cycle has no well-founded support and BOTH must retract.
    store.remove(base.id);
    index.remove(&base);
    let mut dead = HashSet::new();
    dead.insert(base.id);
    let retracted = retract_derived(&mut store, &mut index, &dead);
    assert_eq!(retracted, 2);
    assert!(store.get(a_id).is_none());
    assert!(store.get(b_id).is_none());
}

#[test]
fn transition_chains_within_budget_never_exceeds_budget() {
    let tok: &O200kTokenizer = super::token_fixture();
    let mut store = Store::new();
    let mut index = Index::new();
    let raws = vec![
        RawFact {
            statement: "Cache TTL is 60 seconds.".to_string(),
            source_span: (0, 0),
            aliases: vec![],
            title: None,
        },
        RawFact {
            statement: "Cache TTL is 600 seconds.".to_string(),
            source_span: (0, 0),
            aliases: vec![],
            title: None,
        },
    ];
    let ids = ingest_raw_facts(&mut store, &mut index, tok, &raws, "ops", 20_000);
    store.apply_supersession(ids[1], ids[0]);
    let pack = Pack {
        facts: vec![ids[1]],
        total_tokens: 10,
    };
    let budget = 10;
    let out =
        serialize_transition_chains_within_budget(&store, &pack, tok.delimiter(), tok, budget);
    assert!(
        out.len() <= budget,
        "exceeded budget: {} > {budget}",
        out.len()
    );
}

#[test]
fn federated_worker_panic_does_not_poison_pool() {
    struct PanicOnceTokenizer {
        inner: O200kTokenizer,
        should_panic: std::sync::atomic::AtomicBool,
    }
    impl Tokenizer for PanicOnceTokenizer {
        fn id(&self) -> &str {
            self.inner.id()
        }
        fn encode_fact(&self, text: &str) -> TokenBlock {
            self.inner.encode_fact(text)
        }
        fn encode_text(&self, text: &str) -> Vec<TokenId> {
            if self.should_panic.load(Ordering::Acquire) {
                panic!("simulated tokenizer panic in worker");
            }
            self.inner.encode_text(text)
        }
        fn decode(&self, tokens: &[TokenId]) -> String {
            self.inner.decode(tokens)
        }
        fn delimiter(&self) -> TokenId {
            self.inner.delimiter()
        }
    }

    let tmp = TempDirGuard::new("fed_panic");
    let tok = O200kTokenizer::new();
    let mut fed = FederatedMount::new();
    for idx in 0..2 {
        let p = tmp.path().join(format!("s{idx}.bpack"));
        let mut eng = OverlayEngine::open_or_create_with_wal(&p, None, None, &tok).unwrap();
        eng.upsert_fact(
            &tok,
            &format!("Shard {idx} hosts payment router service."),
            "ops",
            None,
            vec![],
            None,
        )
        .unwrap();
        eng.compact_to_path(&tok, &p).unwrap();
        fed.mount(format!("s{idx}"), PackDomain::General, eng);
    }

    let panic_tok = PanicOnceTokenizer {
        inner: O200kTokenizer::new(),
        should_panic: std::sync::atomic::AtomicBool::new(true),
    };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fed.search(&panic_tok, "payment router", &[], 8)
    }));
    assert!(res.is_err());

    // Subsequent search must succeed cleanly (pool Mutex was NOT poisoned).
    panic_tok.should_panic.store(false, Ordering::Release);
    let hits = fed.search(&panic_tok, "payment router", &[], 8);
    assert!(!hits.is_empty());
}

#[test]
fn cli_help_version_and_claude_code_hook_json() {
    let bin = env!("CARGO_BIN_EXE_babelea");
    let tmp = TempDirGuard::new("cli_hardening");

    let ver = Command::new(bin).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert_eq!(
        String::from_utf8_lossy(&ver.stdout).trim(),
        concat!(
            "babelea ",
            env!("CARGO_PKG_VERSION"),
            " (bpack=v2, btomb=v2, bmanifest=v3, bmem=v3, ledger=v3)"
        )
    );
    assert_eq!(
        Command::new(bin).arg("-V").output().unwrap().stdout,
        ver.stdout
    );

    // `babelea init --help` must exit 0 and MUST NOT create a `./--help` file.
    let help = Command::new(bin)
        .args(["init", "--help"])
        .current_dir(tmp.path())
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(!tmp.path().join("--help").exists());

    // Claude Code Stop hook JSON with transcript_path.
    let transcript = tmp.path().join("transcript.jsonl");
    std::fs::write(
        &transcript,
        "{\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Production Redis runs in Osaka.\"}]}}\n",
    )
    .unwrap();
    let bp = tmp.path().join("hook.bpack");
    let wal = tmp.path().join("hook.bwal");
    let transcript_json = transcript.to_string_lossy().replace('\\', "\\\\");
    let hook_json = format!(
        "{{\"session_id\":\"cc-1\",\"transcript_path\":\"{}\"}}",
        transcript_json
    );
    let mut child = Command::new(bin)
        .args([
            "hook",
            "ingest",
            bp.to_str().unwrap(),
            "--wal",
            wal.to_str().unwrap(),
        ])
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(hook_json.as_bytes())
            .unwrap();
    }
    assert!(child.wait().unwrap().success());

    let pref = Command::new(bin)
        .args([
            "hook",
            "prefetch",
            bp.to_str().unwrap(),
            "Where does Production Redis run?",
            "--wal",
            wal.to_str().unwrap(),
            "--budget",
            "64",
        ])
        .output()
        .unwrap();
    assert!(pref.status.success());
    let stdout = String::from_utf8_lossy(&pref.stdout);
    assert!(
        stdout.contains("Osaka"),
        "expected Osaka in hook prefetch: {stdout:?}"
    );
}

#[test]
fn issue5_neveremem_decay_preserves_body_with_crlf_frontmatter_and_lf_hr() {
    let cases = [
        (
            "mixed_crlf_fm_lf_hr",
            "---\r\nid: garden-01\r\ntype: fact\r\nupdated: 2026-01-01\r\n---\r\n# Garden plan\n\n- Plant basil\n\n---\n\nWater weekly.\n",
        ),
        (
            "all_lf",
            "---\nid: garden-01\ntype: fact\nupdated: 2026-01-01\n---\n# Garden plan\n\n- Plant basil\n\n---\n\nWater weekly.\n",
        ),
        (
            "all_crlf",
            "---\r\nid: garden-01\r\ntype: fact\r\nupdated: 2026-01-01\r\n---\r\n# Garden plan\r\n\r\n- Plant basil\r\n\r\n---\r\n\r\nWater weekly.\r\n",
        ),
    ];
    for (label, raw) in cases {
        let tmp = TempDirGuard::new(&format!("issue5_{label}"));
        let entries = tmp.path().join("entries");
        std::fs::create_dir_all(&entries).unwrap();
        let note = entries.join("garden.md");
        std::fs::write(&note, raw.as_bytes()).unwrap();

        let (updated, archived) = apply_deterministic_decay(tmp.path(), "2026-02-01")
            .expect("apply_deterministic_decay should succeed");
        assert_eq!(updated, 1, "{label}: expected 1 updated entry");
        assert_eq!(archived, 0, "{label}: expected 0 archived entries");

        let saved = std::fs::read_to_string(&note).unwrap();
        let h = saved
            .find("# Garden plan")
            .unwrap_or_else(|| panic!("{label}: missing heading in {saved:?}"));
        let b = saved
            .find("- Plant basil")
            .unwrap_or_else(|| panic!("{label}: missing basil item in {saved:?}"));
        let hr = saved[b..]
            .find("---")
            .map(|p| b + p)
            .unwrap_or_else(|| panic!("{label}: missing horizontal rule in {saved:?}"));
        let w = saved
            .find("Water weekly.")
            .unwrap_or_else(|| panic!("{label}: missing final sentence in {saved:?}"));
        assert!(
            h < b && b < hr && hr < w,
            "{label}: body order corrupted: {saved:?}"
        );
    }
}

#[test]
fn json_parser_rejects_signed_unicode_hex_escape() {
    assert!(babelea::serve::parse_json(r#""\u+001""#).is_err());
    assert!(babelea::serve::parse_json(r#""\u-001""#).is_err());
    assert_eq!(
        babelea::serve::parse_json(r#""\u0041""#).unwrap().as_str(),
        Some("A")
    );
}

#[test]
fn mcp_rejects_float_or_malformed_fact_ids() {
    let tok: &O200kTokenizer = super::token_fixture();
    let mut store = Store::new();
    let mut index = Index::new();
    let raw = [RawFact {
        statement: "Staging runs in Tokyo.".into(),
        source_span: (0, 22),
        title: None,
        aliases: vec![],
    }];
    ingest_raw_facts(&mut store, &mut index, tok, &raw, "ops", 20_000);
    let bytes = babelea::bpack::compile_to_bytes(&store, &index, tok, &BuildOptions::default());
    let mut eng = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).unwrap());

    // Float literal on babelea_tombstone must fail instead of truncating.
    let resp = babelea::serve::handle_rpc_line(
        &mut eng,
        tok,
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_tombstone","arguments":{"fact_id":1.5}}}"#,
    )
    .unwrap();
    assert!(
        resp.contains("\"isError\":true") || resp.contains("\"error\""),
        "resp={resp}"
    );

    // Malformed optional supersede_fact_id must fail instead of being silently ignored.
    let resp = babelea::serve::handle_rpc_line(
        &mut eng,
        tok,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_upsert","arguments":{"text":"Staging runs in Osaka.","supersede_fact_id":"not-a-number"}}}"#,
    )
    .unwrap();
    assert!(
        resp.contains("\"isError\":true") || resp.contains("\"error\""),
        "resp={resp}"
    );

    // Float optional pin_fact_id must fail instead of being silently ignored.
    let resp = babelea::serve::handle_rpc_line(
        &mut eng,
        tok,
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_session_turn","arguments":{"session_id":"s1","query":"Staging","pin_fact_id":1e20}}}"#,
    )
    .unwrap();
    assert!(
        resp.contains("\"isError\":true") || resp.contains("\"error\""),
        "resp={resp}"
    );
}

#[test]
fn issue_43_runtime_kill_switches_disable_phonetic_and_cap_stigmergy_waves() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let tok: &O200kTokenizer = super::token_fixture();
    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        "カメラのストラップを新しいものに交換しました。",
        "docs",
        20_100,
    );
    let bp = std::env::temp_dir().join(format!("babelea_issue43_ks_{}.bpack", std::process::id()));
    write_bpack(&bp, &store, &index, tok, &BuildOptions::default()).unwrap();

    let bin = env!("CARGO_BIN_EXE_babelea");
    let query_req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"babelea_query\",\"arguments\":{\"query\":\"Stripe\",\"top_k\":5}}}\n";

    // 1) Default (phonetic enabled): "Stripe" hits "ストラップ" via cross-script phonetic bridge.
    let mut child_on = Command::new(bin)
        .args(["serve", bp.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child_on
        .stdin
        .as_mut()
        .unwrap()
        .write_all(query_req.as_bytes())
        .unwrap();
    let out_on = child_on.wait_with_output().unwrap();
    assert!(out_on.status.success());
    let s_on = String::from_utf8(out_on.stdout).unwrap();
    assert!(
        s_on.contains("ストラップ"),
        "default serve should match phonetically: {s_on}"
    );

    // 2) CLI flag `--no-phonetic` disables cross-script phonetic matching.
    let mut child_off = Command::new(bin)
        .args(["serve", bp.to_str().unwrap(), "--no-phonetic"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child_off
        .stdin
        .as_mut()
        .unwrap()
        .write_all(query_req.as_bytes())
        .unwrap();
    let out_off = child_off.wait_with_output().unwrap();
    assert!(out_off.status.success());
    let s_off = String::from_utf8(out_off.stdout).unwrap();
    assert!(
        !s_off.contains("ストラップ"),
        "--no-phonetic must suppress phonetic hit: {s_off}"
    );

    // 3) Env var `BABELEA_DISABLE_PHONETIC=1` also disables phonetic matching.
    let mut child_env = Command::new(bin)
        .args(["serve", bp.to_str().unwrap()])
        .env("BABELEA_DISABLE_PHONETIC", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child_env
        .stdin
        .as_mut()
        .unwrap()
        .write_all(query_req.as_bytes())
        .unwrap();
    let out_env = child_env.wait_with_output().unwrap();
    assert!(out_env.status.success());
    let s_env = String::from_utf8(out_env.stdout).unwrap();
    assert!(
        !s_env.contains("ストラップ"),
        "BABELEA_DISABLE_PHONETIC=1 must suppress phonetic hit: {s_env}"
    );

    // 4) `--stigmergy-max-waves 1` caps Stigmergy to 1 wave even when max_waves=3 is requested.
    let stig_req = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"babelea_stigmergy\",\"arguments\":{\"query\":\"ストラップ\",\"max_waves\":3}}}\n";
    let mut child_w1 = Command::new(bin)
        .args(["serve", bp.to_str().unwrap(), "--stigmergy-max-waves", "1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child_w1
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stig_req.as_bytes())
        .unwrap();
    let out_w1 = child_w1.wait_with_output().unwrap();
    assert!(out_w1.status.success());
    let s_w1 = String::from_utf8(out_w1.stdout).unwrap();
    assert!(
        s_w1.contains("\"waves_fired\":1"),
        "expected waves_fired capped at 1: {s_w1}"
    );

    let _ = std::fs::remove_file(&bp);
}

#[test]
fn issue_45_eval_smoke_passes_and_blocks_regressions() {
    use std::process::Command;

    let tok: &O200kTokenizer = super::token_fixture();
    let mut store = Store::new();
    let mut index = Index::new();
    for stmt in [
        "Strata vision images are stored in the primary asset bucket.",
        "EDINET 全角数字の正規化は UTF-8 パイプラインで実施する。",
        "カメラのストレート撮影とアイデンティティ管理のメモ。",
    ] {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            tok,
            stmt,
            "docs",
            20_100,
        );
    }
    let bp = std::env::temp_dir().join(format!("babelea_issue45_{}.bpack", std::process::id()));
    write_bpack(&bp, &store, &index, tok, &BuildOptions::default()).unwrap();

    let cases_ok =
        std::env::temp_dir().join(format!("babelea_issue45_ok_{}.jsonl", std::process::id()));
    std::fs::write(
        &cases_ok,
        concat!(
            "{\"query\":\"Strata vision images\",\"expect_top_contains\":\"Strata vision images\",\"forbid_top_contains\":\"ストレート\"}\n",
            "{\"query\":\"EDINET 全角数字\",\"expect_top_contains\":\"EDINET\",\"forbid_top_contains\":\"アイデンティティ\"}\n",
            "{\"query\":\"今日は夕飯なに作ろうかな\",\"mode\":\"stigmergy\",\"expect_passthrough\":true}\n"
        ),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_babelea");
    let out_ok = Command::new(bin)
        .args([
            "eval-smoke",
            bp.to_str().unwrap(),
            cases_ok.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out_ok.status.success(),
        "expected eval-smoke PASS, stdout={} stderr={}",
        String::from_utf8_lossy(&out_ok.stdout),
        String::from_utf8_lossy(&out_ok.stderr)
    );
    assert!(String::from_utf8_lossy(&out_ok.stdout).contains("PASS (3/3)"));

    // Regression failure & missing-assertion-field guard
    let cases_fail =
        std::env::temp_dir().join(format!("babelea_issue45_fail_{}.jsonl", std::process::id()));
    std::fs::write(
        &cases_fail,
        concat!(
            "{\"query\":\"Strata vision images\",\"expect_top_contains\":\"NON_EXISTENT_NEEDLE\"}\n",
            "{\"query\":\"Strata vision images\"}\n"
        ),
    )
    .unwrap();
    let out_fail = Command::new(bin)
        .args([
            "eval-smoke",
            bp.to_str().unwrap(),
            cases_fail.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !out_fail.status.success(),
        "expected eval-smoke to fail on regression"
    );
    let fail_err = String::from_utf8_lossy(&out_fail.stderr);
    assert!(fail_err.contains("FAIL (0/2)"), "stderr={fail_err}");
    assert!(
        fail_err.contains("no assertion fields specified"),
        "stderr={fail_err}"
    );

    let _ = std::fs::remove_file(&bp);
    let _ = std::fs::remove_file(&cases_ok);
    let _ = std::fs::remove_file(&cases_fail);
}

#[test]
fn issue_75_pipe_and_mcp_unknown_facet_fail_closed() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let tok: &O200kTokenizer = super::token_fixture();
    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        "Tenant alpha secret token is ALPHA-SECRET-75.",
        "alpha",
        20_100,
    );
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        "Tenant beta secret token is BETA-SECRET-75.",
        "beta",
        20_100,
    );

    // Keep the shared search terms informative in the unfiltered control.
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        "Independent billing policy.",
        "billing",
        20_100,
    );

    let bp = std::env::temp_dir().join(format!("babelea_issue75_{}.bpack", std::process::id()));
    write_bpack(&bp, &store, &index, tok, &BuildOptions::default()).unwrap();

    // 1) CLI `babelea pipe`: unknown facet and non-string facet must return 0 hits (fail-closed),
    //    while known facet returns only its own data and empty facet returns unfiltered hits.
    let bin = env!("CARGO_BIN_EXE_babelea");
    let mut child = Command::new(bin)
        .args(["pipe", bp.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            r#"{{"id":"known","query":"secret token","facet":"alpha"}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"id":"unknown","query":"secret token","facet":"does-not-exist"}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"id":"badtype","query":"secret token","facet":42}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"id":"empty","query":"secret token","facet":""}}"#
        )
        .unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "babelea pipe failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(
        lines.len(),
        4,
        "expected 4 NDJSON responses, got stdout={stdout}"
    );

    assert!(
        lines[0].contains("ALPHA-SECRET-75") && !lines[0].contains("BETA-SECRET-75"),
        "known={}",
        lines[0]
    );
    assert!(
        !lines[1].contains("ALPHA-SECRET-75")
            && !lines[1].contains("BETA-SECRET-75")
            && lines[1].contains(r#""hits":0"#),
        "unknown facet must fail-closed in pipe: {}",
        lines[1]
    );
    assert!(
        !lines[2].contains("ALPHA-SECRET-75")
            && !lines[2].contains("BETA-SECRET-75")
            && lines[2].contains(r#""hits":0"#),
        "non-string facet must fail-closed in pipe: {}",
        lines[2]
    );
    assert!(
        lines[3].contains("ALPHA-SECRET-75") && lines[3].contains("BETA-SECRET-75"),
        "empty={}",
        lines[3]
    );

    // 2) MCP serve: unknown facet fails closed on query/reason/repack/hybrid_pack.
    let mut eng = OverlayEngine::from_bpack(Bpack::open(&bp).unwrap());
    for (tool, args_json) in [
        (
            "babelea_query",
            r#"{"query":"secret token","facet":"ghost"}"#,
        ),
        (
            "babelea_reason",
            r#"{"query":"secret token","facet":"ghost"}"#,
        ),
        (
            "babelea_repack",
            r#"{"original_request":"secret token","facet":"ghost"}"#,
        ),
        (
            "babelea_hybrid_pack",
            r#"{"query":"secret token","facet":"ghost"}"#,
        ),
    ] {
        let req = format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"{tool}","arguments":{args_json}}}}}"#
        );
        let resp = babelea::serve::handle_rpc_line(&mut eng, tok, &req).unwrap();
        assert!(
            !resp.contains("ALPHA-SECRET-75"),
            "{tool} leaked alpha: {resp}"
        );
        assert!(
            !resp.contains("BETA-SECRET-75"),
            "{tool} leaked beta: {resp}"
        );
    }

    let _ = std::fs::remove_file(&bp);
}

#[test]
fn sync_and_both_compaction_paths_reject_misplaced_manifests() {
    use babelea::{
        code::SyncManifest, ingest::biba_manifest::BmanifestV3, tokenizer::NaiveTokenizer,
    };
    use std::fs;
    let dir = TempDirGuard::new("sync_roles");
    let root = dir.path();
    let pack = root.join("dest.bpack");
    let sync = SyncManifest::default();
    let run = |p: &Path, m: &Path| {
        Command::new(env!("CARGO_BIN_EXE_babelea"))
            .arg("sync")
            .arg(root)
            .arg(p)
            .arg("--manifest")
            .arg(m)
            .output()
            .unwrap()
    };
    for ext in [
        "bmanifest",
        "bpack",
        "btomb",
        "bwal",
        "bmem",
        "bres",
        "bsrc",
        "BMANIFEST",
    ] {
        let path = pack.with_extension(ext);
        assert!(SyncManifest::load(&path).is_err());
        assert!(sync.save(&path).is_err());
        assert!(!path.exists());
    }
    let alias = root.join("dest.custom");
    assert!(!run(&alias, &alias).status.success());
    assert!(!alias.exists());
    fs::write(&alias, b"BMANlive").unwrap();
    assert!(!run(&pack, &alias).status.success());
    assert!(sync.save(&alias).is_err());
    assert_eq!(fs::read(&alias).unwrap(), b"BMANlive");
    assert!(!pack.exists());
    let m = pack.with_extension("bmanifest");
    let tok = Arc::new(NaiveTokenizer);
    let mut engine =
        OverlayEngine::open_or_create_with_wal(&root.join("source.bpack"), None, None, &*tok)
            .unwrap();
    OverlayEngine::ensure_bpack_exists(&pack, &*tok).unwrap();
    let before = fs::read(&pack).unwrap();
    for data in ["", "BMANcorrupt", "ffffffffffffffff\t論文.md\n"] {
        let error = BmanifestV3::decode(data.as_bytes()).unwrap_err();
        assert_eq!(error.to_string().contains(".bsync"), data.starts_with('f'));
        fs::write(&m, data).unwrap();
        assert!(OverlayEngine::open(&pack, None).is_err());
        assert!(engine.compact_to_path(&*tok, &pack).is_err());
        assert_eq!(fs::read_to_string(&m).unwrap(), data);
        assert_eq!(fs::read(&pack).unwrap(), before);
    }
}

#[test]
fn core_pinned_memory_is_grounded_in_hook_and_mcp() {
    let tmp = TempDirGuard::new("core_pin");
    let repo = tmp.path().join("notes");
    let pack = tmp.path().join("hook.bpack");
    let tok = O200kTokenizer::new();
    let mut engine = OverlayEngine::open_or_create_with_wal(&pack, None, None, &tok).unwrap();
    engine.set_mem_repo(repo.clone());
    for core in [true, false] {
        let mut ingest = Command::new(env!("CARGO_BIN_EXE_babelea"));
        ingest.arg("mem-ingest").arg(&repo);
        if core {
            ingest.args(["The cobalt database uses port 7123.", "--core", "--pin"]);
        } else {
            ingest.arg("The secondary cobalt cluster runs in Kyoto.");
        }
        assert!(ingest.output().unwrap().status.success());
        let out = Command::new(env!("CARGO_BIN_EXE_babelea"))
            .args(["hook", "prefetch"])
            .arg(&pack)
            .args(["cobalt database cluster", "--mem-repo"])
            .arg(&repo)
            .output()
            .unwrap();
        assert!(out.status.success());
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains("7123"), "{text}");
        let result=handle_rpc_line(&mut engine,&tok,r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_mem_inject","arguments":{"query":"cobalt database cluster"}}}"#).unwrap();
        let answer = parse_json(&result).unwrap();
        let data = answer
            .get("result")
            .unwrap()
            .get("structuredContent")
            .unwrap();
        assert_eq!(data.get("passthrough").unwrap().as_bool(), Some(false));
        assert!(data
            .get("core_fused")
            .unwrap()
            .as_str()
            .unwrap()
            .contains("7123"));
        assert_eq!(
            data.get("grounded_items")
                .unwrap()
                .as_arr()
                .unwrap()
                .is_empty(),
            core
        );
        assert_eq!(text.contains("Kyoto"), !core);
    }
}

#[test]
fn incremental_sync_matches_cold_after_edit_and_deletion() {
    use std::fs;
    let temp = TempDirGuard::new("sync_parity");
    let dir = temp.path().join("project");
    fs::create_dir_all(&dir).unwrap();
    let file = dir.join("identity.rs");
    fs::write(&file, "pub fn anonymous() {}\npub fn validate() {}\n").unwrap();
    fs::write(dir.join("caller.rs"),"pub fn apply() { validate(); anonymous(); wave_h_nonce(); }\npub fn today_day() {}\npub fn clock() { today_day(); }\n").unwrap();
    let pack = temp.path().join("live.bpack");
    let sync = |p: &Path| {
        let out = Command::new(env!("CARGO_BIN_EXE_babelea"))
            .arg("sync")
            .arg(&dir)
            .arg(p)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
    };
    sync(&pack);
    let manifest = pack.with_extension("bpack.bsync");
    let timestamp = fs::metadata(&manifest).unwrap().modified().unwrap();
    sync(&pack);
    assert_eq!(
        timestamp,
        fs::metadata(&manifest).unwrap().modified().unwrap()
    );
    let tok = super::token_fixture();
    let queries = [
        "anonymous",
        "identity",
        "validate",
        "apply",
        "wave_h_nonce",
        "clock",
        "today_day",
        "depends on",
        "located at",
        "caller.rs",
        "identity.rs",
        "pub fn",
        "apply validate",
        "anonymous validate",
        "clock today",
        "caller apply",
        "wave nonce",
        "function",
        "today day",
        "apply depends on wave_h_nonce",
    ];
    for stage in ["edit", "delete"] {
        if stage == "edit" {
            fs::write(&file, "pub fn wave_h_nonce() {}\npub fn validate() {}\n").unwrap();
        } else {
            fs::remove_file(&file).unwrap()
        }
        let cold = temp.path().join(format!("{stage}.bpack"));
        sync(&pack);
        sync(&cold);
        let ids = |p: &Path| {
            let bp = Bpack::open(p).unwrap();
            let mut ids = (0..bp.num_facts())
                .map(|i| bp.fact_meta(i).unwrap().fact_id_hash)
                .collect::<Vec<_>>();
            ids.sort_unstable();
            ids
        };
        assert_eq!(ids(&pack), ids(&cold), "{stage}");
        let a = OverlayEngine::open(&pack, None).unwrap();
        let b = OverlayEngine::open(&cold, None).unwrap();
        for q in queries {
            let search = |engine: &OverlayEngine| {
                let (hits, stats) = engine.search(tok, q, &[], None, 5);
                let text = engine.pack_hits(tok, &hits, 4096, 0., stats).text;
                (
                    hits.iter()
                        .map(|h| (h.fact_id, h.score.to_bits()))
                        .collect::<Vec<_>>(),
                    text,
                )
            };
            assert_eq!(search(&a), search(&b), "{stage} {q}");
            let direct = |p: &Path| {
                let out = Command::new(env!("CARGO_BIN_EXE_babelea"))
                    .arg("query-pack")
                    .arg(p)
                    .args([q, "--top-k", "5", "--budget", "4096", "--show-pack"])
                    .output()
                    .unwrap();
                assert!(out.status.success(), "{out:?}");
                String::from_utf8(out.stdout)
                    .unwrap()
                    .split_once("pack text:")
                    .unwrap()
                    .1
                    .to_owned()
            };
            assert_eq!(direct(&pack), direct(&cold), "{stage} {q}");
        }
    }
}

#[test]
fn tombstones_remove_only_dead_postings_from_document_frequency() {
    use babelea::bpack::{search_multi_shard_block_max_wand, Tombstone};
    let tok = super::token_fixture();
    let temp = TempDirGuard::new("live_df");
    let build = |name: &str, lines: &[&str]| {
        let mut store = Store::new();
        let mut index = Index::new();
        for line in lines {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                tok,
                line,
                "words",
                0,
            );
        }
        let path = temp.path().join(name);
        write_bpack(&path, &store, &index, tok, &BuildOptions::default()).unwrap();
        Bpack::open(&path).unwrap()
    };
    let live = ["Alpha is red.", "Beta is blue.", "Delta is green."];
    let old = build("old.bpack", &[live[0], live[1], live[2], "Alpha is white."]);
    let cold = build("cold.bpack", &live);
    let empty = build("empty.bpack", &[]);
    let mut tomb = Tombstone::new(old.num_facts());
    for i in 0..old.num_facts() {
        if tok.decode(&old.fact_tokens(i)).contains("white") {
            tomb.mark_dead(i);
        }
    }
    assert_eq!(tomb.dead_count(), 1);
    let query = tok.encode_text("Alpha is blue");
    let search = |p: &Bpack, t| {
        p.search_block_max_wand(&query, None, t, 5)
            .0
            .into_iter()
            .map(|h| (h.fact_id, h.score))
            .collect::<Vec<_>>()
    };
    let expected = search(&cold, None);
    assert!(!expected.is_empty());
    assert_eq!(search(&old, Some(&tomb)), expected);
    let actual =
        search_multi_shard_block_max_wand(&[(&old, Some(&tomb)), (&empty, None)], &query, None, 5)
            .0;
    assert_eq!(
        actual
            .into_iter()
            .map(|h| (h.fact_id, h.score))
            .collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn file_refresh_restores_support_on_unwind_and_matches_only_location_suffixes() {
    struct FailInsert(O200kTokenizer);
    impl Tokenizer for FailInsert {
        fn id(&self) -> &str {
            self.0.id()
        }
        fn encode_fact(&self, _: &str) -> TokenBlock {
            panic!("injected failure")
        }
        fn encode_text(&self, s: &str) -> Vec<TokenId> {
            self.0.encode_text(s)
        }
        fn decode(&self, t: &[TokenId]) -> String {
            self.0.decode(t)
        }
        fn delimiter(&self) -> TokenId {
            self.0.delimiter()
        }
    }
    let tok = super::token_fixture();
    let tmp = TempDirGuard::new("refresh_support");
    let path = tmp.path().join("graph.bpack");
    let mut engine = OverlayEngine::open_or_create_with_wal(&path, None, None, tok).unwrap();
    engine
        .upsert_fact(
            tok,
            "Albert Einstein was born in Ulm.",
            "bio",
            None,
            vec![],
            None,
        )
        .unwrap();
    engine
        .upsert_fact(
            tok,
            "Ulm is located in Germany.",
            "geo",
            Some("src/geo.rs:24"),
            vec![],
            None,
        )
        .unwrap();
    engine.compact_to_path(tok, &path).unwrap();
    let derived = (0..engine.base().num_facts())
        .find(|&d| engine.base().is_fact_derived(d))
        .unwrap();
    let survivor = engine
        .upsert_fact(
            tok,
            "An unrelated fact.",
            "geo",
            Some("src/geo.rs:24x"),
            vec![],
            None,
        )
        .unwrap()[0];
    let native = if cfg!(windows) {
        r"src\geo.rs"
    } else {
        "src/geo.rs"
    };
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = engine.refresh_file_raw_facts(
            &FailInsert(*tok),
            native,
            "geo",
            &[RawFact {
                statement: "Replacement fact.".into(),
                title: None,
                aliases: vec![],
                source_span: (0, 0),
            }],
        );
    }));
    assert!(panic.is_err());
    assert!(engine.tombstone().is_dead(derived));
    assert!(engine.delta_store().get(survivor).is_some());
    engine
        .refresh_file_raw_facts(
            tok,
            "src/geo.rs",
            "geo",
            &[RawFact {
                statement: "Ulm is located in Germany.".into(),
                title: Some(format!("{native}:37")),
                aliases: vec![],
                source_span: (0, 0),
            }],
        )
        .unwrap();
    assert!(!engine.tombstone().is_dead(derived));
    assert_eq!(
        engine
            .refresh_file_raw_facts(tok, "src/geo.rs", "geo", &[])
            .unwrap()
            .0,
        1
    );
    assert!(engine.tombstone().is_dead(derived));
}

fn run_store_cli(dir: &Path, args: &[&str], input: &str, success: bool) -> String {
    use std::io::Write;
    use std::process::Stdio;

    let mut child = Command::new(env!("CARGO_BIN_EXE_babelea"))
        .current_dir(dir)
        .env("HOME", dir)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.success(), success, "{args:?}: {out:?}");
    String::from_utf8(if success { out.stdout } else { out.stderr }).unwrap()
}

#[test]
fn companion_reads_follow_live_and_flushed_facts_without_repairing_peers() {
    let tmp = TempDirGuard::new("companion_reads");
    let dir = tmp.path();
    let tok = super::token_fixture();
    let bp = dir.join("peer.bpack");
    let wal = bp.with_extension("bwal");
    let tomb = bp.with_extension("btomb");
    let mut peer =
        OverlayEngine::open_or_create_with_wal(&bp, Some(&tomb), Some(&wal), tok).unwrap();
    let old = peer
        .upsert_fact(
            tok,
            "Orion relay runs on port 5551.",
            "old",
            None,
            vec![],
            None,
        )
        .unwrap()[0];
    peer.compact_to_path(tok, &bp).unwrap();
    peer.tombstone_fact(old).unwrap();
    peer.upsert_fact(
        tok,
        "Orion relay runs on port 8792.",
        "live",
        None,
        vec![],
        None,
    )
    .unwrap();
    let query = "Orion relay port";
    let mount = "knowledge:docs=~/peer.bpack";
    let hook = ["hook", "prefetch", "local.bpack", query, "--mount", mount];
    let pipe = ["pipe", "peer.bpack", "--dedup", "--reason", "--emit-slots"];
    let smoke = ["eval-smoke", "local.bpack", "cases.jsonl", "--mount", mount];
    std::fs::write(
        dir.join("cases.jsonl"),
        r#"{"query":"Orion relay port","expect_top_contains":"8792","forbid_top_contains":"5551"}
{"query":"Orion relay port","mode":"query","expect_passthrough":true}
"#,
    )
    .unwrap();
    for flushed in [false, true] {
        if flushed {
            peer.flush_delta_shard(tok).unwrap();
        }
        let before = std::fs::read(&wal).unwrap();
        let result = run_store_cli(
            dir,
            &[
                "query-pack",
                "peer.bpack",
                query,
                "--facet",
                "live",
                "--multihop",
                "--show-pack",
            ],
            "",
            true,
        );
        assert!(
            result.contains("8792") && !result.contains("5551"),
            "{result}"
        );
        let result = run_store_cli(
            dir,
            &pipe,
            "Orion relay port\n{\"query\":\"Orion relay port\",\"facet\":\"old\"}\n",
            true,
        );
        let mut lines = result.lines();
        let record = parse_json(lines.next().unwrap()).unwrap();
        assert!(record.get("slots").unwrap().as_arr().unwrap()[0]
            .as_str()
            .unwrap()
            .contains("8792"));
        assert!(!result.contains("5551"));
        assert!(lines.next().unwrap().contains("\"slots\":[]"));
        let result = run_store_cli(dir, &hook, "", true);
        assert!(
            result.contains("8792") && !result.contains("5551"),
            "{result}"
        );
        assert!(run_store_cli(dir, &smoke, "", true).contains("PASS (2/2)"));
        assert_eq!(std::fs::read(&wal).unwrap(), before);
    }

    let mut broken = std::fs::read(&wal).unwrap();
    broken.extend_from_slice(b"torn");
    std::fs::write(&wal, &broken).unwrap();
    for args in [
        &hook[..],
        &["serve", "local.bpack", "--mount", mount],
        &smoke,
    ] {
        assert!(run_store_cli(dir, args, "", false).contains("--mount"));
    }
    assert!(run_store_cli(dir, &pipe, "", false).contains("WAL"));
    assert_eq!(std::fs::read(&wal).unwrap(), broken);
    std::fs::remove_file(&wal).unwrap();
    assert!(run_store_cli(dir, &pipe, query, true).contains("8792"));
    std::fs::remove_file(&tomb).unwrap();
    assert!(run_store_cli(dir, &hook, "", false).contains("tombstone"));
    assert!(run_store_cli(
        dir,
        &[
            "hook",
            "prefetch",
            "local.bpack",
            query,
            "--mount",
            "missing=absent.bpack"
        ],
        "",
        false
    )
    .contains("absent.bpack"));
    assert!(!dir.join("absent.bpack.lock").exists());
}

#[test]
fn single_pack_reads_respect_companion_tombstones_with_and_without_profile() {
    let tmp = TempDirGuard::new("direct_tomb");
    let dir = tmp.path();
    let tok = super::token_fixture();
    let bp = dir.join("single.bpack");
    let tomb = bp.with_extension("btomb");
    let mut peer = OverlayEngine::open_or_create_with_wal(&bp, Some(&tomb), None, tok).unwrap();
    let id = peer
        .upsert_fact(
            tok,
            "Jupiter gateway port 9977.",
            "gateway",
            None,
            vec![],
            None,
        )
        .unwrap()[0];
    peer.compact_to_path(tok, &bp).unwrap();
    peer.tombstone_fact(id).unwrap();
    babelea::tune::BpackTuningProfile::default()
        .save_json(&dir.join("profile.json"))
        .unwrap();
    for flags in [&[][..], &["--profile", "profile.json"]] {
        for mut args in [
            vec!["pipe", "single.bpack"],
            vec![
                "query-pack",
                "single.bpack",
                "Jupiter gateway",
                "--show-pack",
            ],
        ] {
            args.extend_from_slice(flags);
            assert!(!run_store_cli(dir, &args, "Jupiter gateway", true).contains("9977"));
        }
    }
    std::fs::write(tomb, "bad bitmap").unwrap();
    assert!(run_store_cli(dir, &["pipe", "single.bpack"], "", false).contains("btomb"));
}

#[test]
fn hook_records_whole_turn_but_only_distills_user_statements() {
    let tmp = TempDirGuard::new("hook_roles");
    let tok = super::token_fixture();
    let dir = tmp.path();
    let input = r#"{"messages":[{"role":"user","content":"Orion runs in Kyoto. Which port is open?\n```\nFenced secret lives here.\n```"},{"role":"assistant","content":"**Fabricated** satellite port 9923."}]}"#;
    run_store_cli(
        dir,
        &["hook", "ingest", "notes.bpack", "--wal", "notes.bwal"],
        input,
        true,
    );
    let engine = OverlayEngine::open_read_only(&dir.join("notes.bpack"), tok).unwrap();
    assert_eq!(engine.stats().total_live, 1);
    assert_eq!(engine.stats().memory_turns, 1);
    let (hits, _) = engine.search(tok, "Orion", &[], None, 8);
    assert!(engine.hit_text(tok, &hits[0]).contains("Kyoto"));
    let (_, _, _, episode) = engine.memory().turn_view(0).unwrap();
    assert!(
        episode.contains("9923") && episode.contains("Kyoto"),
        "{episode}"
    );
}

#[test]
fn complete_store_reads_match_before_and_after_flush() {
    use std::fs;
    let tmp = TempDirGuard::new("complete");
    let dir = tmp.path();
    let tok = super::token_fixture();
    let run = |args: &[&str], input: &str| run_store_cli(dir, args, input, true);
    run(&["init", "empty.bpack"], "");
    let pack = dir.join("live.bpack");
    let mut e = OverlayEngine::open_or_create_with_wal(
        &pack,
        None,
        Some(&pack.with_extension("bwal")),
        tok,
    )
    .unwrap();
    let put = |e: &mut OverlayEngine, s: &str| {
        e.upsert_fact(tok, s, "live", None, vec![], None).unwrap()[0]
    };
    let id = put(&mut e, "Retired quartz host port is 5555.");
    e.flush_delta_shard(tok).unwrap();
    e.tombstone_fact(id).unwrap();
    put(&mut e, "Orion cobalt gateway port is 7777.");
    put(&mut e, "Orion amber relay port is 1234.");
    fs::write(dir.join("profile"), r#"{"top_k":1}"#).unwrap();
    fs::write(dir.join("qa.jsonl"),"{\"query\":\"Orion cobalt gateway port\",\"gold\":\"7777\"}\n{\"query\":\"Retired quartz host\",\"expect_abstain\":true}\n").unwrap();
    for flush in [false, true] {
        if flush {
            e.flush_delta_shard(tok).unwrap();
        }
        assert_eq!(e.base().num_facts(), 0);
        for (args, expected) in [
            (&["inspect", "live.bpack"][..], "num_facts: 2"),
            (&["diff", "empty.bpack", "live.bpack"], "added=2"),
            (
                &[
                    "merge",
                    "empty.bpack",
                    "live.bpack",
                    "empty.bpack",
                    "out.bpack",
                ],
                "facts=2",
            ),
            (
                &[
                    "query-pack",
                    "live.bpack",
                    "Orion",
                    "--profile",
                    "profile",
                    "--show-pack",
                ],
                "Orion",
            ),
            (
                &[
                    "tune",
                    "live.bpack",
                    "--queries",
                    "qa.jsonl",
                    "--rounds",
                    "1",
                ],
                "initial_score=1.0000",
            ),
        ] {
            let out = run(args, "");
            assert!(
                out.contains(expected) && !out.contains("5555"),
                "{args:?} {out}"
            );
        }
        let resp = run(
            &["pipe", "live.bpack", "--profile", "profile"],
            "Orion port\n{\"query\":\"Orion port\",\"top_k\":32}\n{\"query\":\"Orion port\",\"top_k\":0}\n",
        );
        let hits: Vec<_> = resp
            .lines()
            .map(|s| {
                parse_json(s)
                    .unwrap()
                    .get("hits")
                    .unwrap()
                    .as_usize()
                    .unwrap()
            })
            .collect();
        assert_eq!(hits, [1, 2, 0]);
        for bound in ["empty.bpack", "live.bpack"] {
            let diff = run(
                &["serve", bound],
                r#"{"jsonrpc":"2.0","id":1,"method":"babelea_epistemic_diff","params":{"old_bpack_path":"empty.bpack","new_bpack_path":"live.bpack"}}"#,
            );
            assert!(
                diff.contains(r#""added_count":2"#) && !diff.contains("5555"),
                "{diff}"
            );
        }
    }
}

#[test]
fn exact_facets_across_mask_collisions_and_shard_layouts() {
    use babelea::bpack::FacetFilter;
    let tmp = TempDirGuard::new("exact");
    let dir = tmp.path();
    let tok = super::token_fixture();
    let bp = dir.join("p.bpack");
    let mut engine =
        OverlayEngine::open_or_create_with_wal(&bp, None, Some(&bp.with_extension("bwal")), tok)
            .unwrap();
    for i in 0..66 {
        engine
            .upsert_fact(
                tok,
                &format!("Mercury gateway marker Secret{i:02}."),
                &format!("f{i:02}.rs"),
                None,
                vec![],
                None,
            )
            .unwrap();
    }
    for stage in 0..3 {
        if stage == 1 {
            engine.flush_delta_shard(tok).unwrap();
        }
        if stage == 2 {
            engine.compact_to_path(tok, &bp).unwrap();
        }
        for i in [0, 1, 64, 65] {
            let name = format!("f{i:02}.rs");
            let hits = engine
                .search(tok, "Mercury gateway", &[], FacetFilter::Named(&name), 1)
                .0;
            assert_eq!(hits.len(), 1);
            assert!(engine
                .hit_text(tok, &hits[0])
                .contains(&format!("Secret{i:02}")));
        }
        let args = r#"{"query":"Mercury gateway","facet":"f64.rs"}"#;
        for text in [
            run_store_cli(
                dir,
                &[
                    "query-pack",
                    "p.bpack",
                    "Mercury gateway",
                    "--facet",
                    "f64.rs",
                    "--show-pack",
                    "--multihop",
                ],
                "",
                true,
            ),
            run_store_cli(dir, &["pipe", "p.bpack"], args, true),
            handle_rpc_line(
                &mut engine,
                tok,
                &format!(r#"{{"id":1,"jsonrpc":"2.0","method":"babelea_query","params":{args}}}"#),
            )
            .unwrap(),
        ] {
            assert!(
                text.contains("Secret64") && !text.contains("Secret00"),
                "{stage}: {text}"
            );
        }
    }
}

#[test]
fn research_generations_reject_mixed_inputs_and_generic_writes() {
    use std::fs;
    let tmp = TempDirGuard::new("research_binding");
    let dir = tmp.path();
    let run = |args: &[&str], ok| run_store_cli(dir, args, "", ok);
    let bp = dir.join("p.bpack");
    let src = dir.join("p.bsrc");
    let ingest = ["research-ingest", "source.md", "p.bpack"];
    fs::write(dir.join("source.md"), "Jupiter is blue.").unwrap();
    run(&ingest, true);
    let bytes = fs::read(&bp).unwrap();
    let mut engine = OverlayEngine::open(&bp, None).unwrap();
    let id = engine.base().fact_meta_v2(0).unwrap().fact_id_hash;
    assert!(engine.proof_tree().is_ok());
    let tok = super::token_fixture();
    assert!(engine.tombstone_fact(id).unwrap());
    assert!(!OverlayEngine::open(&bp, None).unwrap().is_fact_alive(id));
    let issue = format!(
        r#"{{"id":1,"jsonrpc":"2.0","method":"babelea_issue_proof","params":{{"fact_ids":["{id}"]}}}}"#
    );
    assert!(!run_store_cli(dir, &["serve", "p.bpack"], &issue, true).contains("certificate_hex"));
    run(&ingest, true);
    assert!(!bp.with_extension("btomb").exists());
    assert!(OverlayEngine::open(&bp, None).unwrap().is_fact_alive(id));
    for ext in ["bmanifest", "bwal"] {
        let side = bp.with_extension(ext);
        fs::write(&side, "bad").unwrap();
        run(&ingest, false);
        assert_eq!(fs::read(&bp).unwrap(), bytes);
        assert_eq!(fs::read(&side).unwrap(), b"bad");
        fs::remove_file(side).unwrap();
    }
    for cmd in ["research-witness", "research-check"] {
        assert!(run(
            &[cmd, "log.jsonl", "--pack", "p.bpack", "--occ", "1"],
            false
        )
        .contains("unknown occurrence"));
        assert!(!dir.join("log.jsonl").exists());
    }
    assert!(run(
        &[
            "hook",
            "ingest",
            "p.bpack",
            "Another planet.",
            "--wal",
            "p.bwal"
        ],
        false
    )
    .contains("research"));
    assert!(!bp.with_extension("bwal").exists());
    fs::remove_file(bp.with_extension("bres")).unwrap();
    assert!(engine
        .upsert_fact(tok, "X", "a", None, vec![], None)
        .is_err());
    assert!(engine.compact_to_path(tok, &bp).is_err());
    assert_eq!(fs::read(&bp).unwrap(), bytes);
    // Even a change outside all indexed spans must fail for a bound pack.
    BsrcStore::write(&src, "Jupiter is blue. Extra text.").unwrap();
    assert!(engine.proof_tree().is_err());
    let pipe = ["pipe", "p.bpack", "--bsrc", "p.bsrc"];
    run(&pipe, false);
    run(&["export", "source.md", "p.bpack"], true);
    BsrcStore::write(&src, "Jupiter is pink.").unwrap();
    run(&pipe, false);
    assert!(OverlayEngine::open(&bp, None)
        .unwrap()
        .proof_tree()
        .is_err());
}

#[test]
fn reject_collisions_corrupt_payloads_and_invalid_cli_inputs() {
    use std::fs;
    let tmp = TempDirGuard::new("invalid_paths");
    let dir = tmp.path();
    let run = |args: &[&str]| run_store_cli(dir, args, "", false);
    for (flag, side) in [
        ("--wal", "p.bpack"),
        ("--wal", "p.bmanifest"),
        ("--wal", "p.bmem"),
        ("--tombstone", "p.bwal"),
        ("--mem-repo", "p.btomb"),
        ("--mem-repo", "p.bpack"),
    ] {
        run(&["serve", "p.bpack", flag, side]);
    }
    run(&[
        "hook",
        "ingest",
        "p.bpack",
        "Sample text.",
        "--wal",
        "custom",
        "--tombstone",
        "./custom",
    ]);
    let bp = dir.join("p.bpack");
    assert!(!bp.exists());
    fs::write(&bp, "old").unwrap();
    fs::hard_link(&bp, dir.join("alias")).unwrap();
    run(&["export", "p.bpack", "./p.bpack"]);
    run(&["export", "alias", "p.bpack"]);
    assert_eq!(fs::read(&bp).unwrap(), b"old");
    for cmd in ["mem-ingest", "mem-decay"] {
        run(&[cmd, "repo", "--today", "2026-02-31"]);
    }
    for bad in ["{", "{}", "not-json", r#"{"query":null}"#] {
        fs::write(
            dir.join("q.jsonl"),
            format!("{{\"query\":\"valid\"}}\n{bad}"),
        )
        .unwrap();
        run(&[
            "bench",
            "--synthetic",
            "5",
            "--queries",
            "q.jsonl",
            "--iters",
            "1",
        ]);
    }
    fs::remove_file(&bp).unwrap();
    run_store_cli(dir, &["init", "p.bpack"], "", true);
    let mut damaged = fs::read(&bp).unwrap();
    *damaged.last_mut().unwrap() ^= 1;
    fs::write(&bp, &damaged).unwrap();
    assert!(OverlayEngine::open(&bp, None).is_err());
    run(&["query-pack", "p.bpack", "hello"]);
    run(&["serve", "p.bpack"]);
    assert_eq!(fs::read(&bp).unwrap(), damaged);
}

#[cfg(unix)]
#[test]
fn sync_escapes_paths_and_checks_destination_on_unchanged_input() {
    use std::fs;
    let tmp = TempDirGuard::new("sync_binding");
    let dir = tmp.path();
    let name = "src\\n\\\n\r\t.rs";
    fs::create_dir(dir.join("src")).unwrap();
    fs::write(dir.join("src").join(name), "pub fn sample() {}").unwrap();
    let sync = ["sync", "src", "p.bpack"];
    run_store_cli(dir, &sync, "", true);
    let manifest = dir.join("p.bpack.bsync");
    let saved = fs::read(&manifest).unwrap();
    let state = babelea::code::SyncManifest::load(&manifest).unwrap();
    assert!(state.files.contains_key(name) && state.destination.unwrap().1 > 0);
    assert!(run_store_cli(dir, &sync, "", true).contains("added=0 modified=0 deleted=0"));
    let pack = dir.join("p.bpack");
    let mut bad = fs::read(&pack).unwrap();
    *bad.last_mut().unwrap() ^= 1;
    run_store_cli(dir, &["init", "empty.bpack"], "", true);
    for bytes in [bad, fs::read(dir.join("empty.bpack")).unwrap()] {
        fs::write(&pack, &bytes).unwrap();
        run_store_cli(dir, &sync, "", false);
        assert_eq!(fs::read(&pack).unwrap(), bytes);
        assert_eq!(fs::read(&manifest).unwrap(), saved);
    }
}

#[test]
fn sync_binds_supplied_source_and_rejects_unbound_symbol_proofs() {
    use std::fs;
    let tmp = TempDirGuard::new("sync_source");
    let dir = tmp.path();
    let pack = dir.join("a.bpack");
    let side = pack.with_extension("bsrc");
    let source = "pub fn chartreuse() {}\n";
    fs::create_dir(dir.join("src")).unwrap();
    fs::write(dir.join("src/lib.rs"), source).unwrap();
    let sync = ["sync", "src", "a.bpack"];
    let pipe = ["pipe", "a.bpack", "--bsrc", "a.bsrc"];
    let proof = || OverlayEngine::open(&pack, None).unwrap().proof_tree();
    run_store_cli(dir, &sync, "", true);
    BsrcStore::write(&dir.join("pink.bsrc"), "Jupiter is pink.").unwrap();
    run_store_cli(dir, &["pipe", "a.bpack", "--bsrc", "pink.bsrc"], "", false);
    BsrcStore::write(&side, source).unwrap();
    assert!(proof().is_err());
    // Attaching a real source to an existing sync also updates its destination identity.
    run_store_cli(dir, &sync, "", true);
    run_store_cli(dir, &pipe, "", true);
    assert!(proof().is_ok());
    let updated = "pub fn violet() {}\n";
    fs::write(dir.join("src/lib.rs"), updated).unwrap();
    BsrcStore::write(&side, updated).unwrap();
    run_store_cli(dir, &sync, "", true);
    assert!(proof().is_ok());
    let bound = Bpack::open(&pack).unwrap();
    assert!(bound.has_source_digest() && !bound.source_digest_matches(source));
    BsrcStore::write(&side, &format!("{updated} UNINDEXED CHANGES")).unwrap();
    run_store_cli(dir, &pipe, "", false);
    run_store_cli(dir, &sync, "", false);
    assert!(proof().is_err());
    BsrcStore::write(&dir.join("cold.bsrc"), updated).unwrap();
    run_store_cli(dir, &["sync", "src", "cold.bpack"], "", true);
    assert!(Bpack::open(&dir.join("cold.bpack"))
        .unwrap()
        .has_source_digest());
}

#[test]
fn required_manifest_sidecars_fail_closed_on_writable_and_read_only_open() {
    use std::fs;
    let tmp = TempDirGuard::new("required_sidecars");
    let tok = super::token_fixture();
    let pack = tmp.path().join("store.bpack");
    let mut engine = OverlayEngine::open_or_create_with_wal(&pack, None, None, tok).unwrap();
    let id = engine
        .upsert_fact(tok, "Atlas runs in Kyoto.", "notes", None, vec![], None)
        .unwrap()[0];
    engine.flush_delta_shard(tok).unwrap();
    engine.tombstone_fact(id).unwrap();
    engine
        .append_memory_turn(tok, "s", "t", 1, "Atlas is offline.")
        .unwrap();
    engine.flush_memory_shard(tok).unwrap();
    let paths = [
        engine
            .shards()
            .last()
            .unwrap()
            .tombstone_path
            .clone()
            .unwrap(),
        engine.memory_shards()[0].bmem_path.clone().unwrap(),
    ];
    drop(engine);
    for path in paths {
        let missing = tmp.path().join("missing");
        fs::rename(&path, &missing).unwrap();
        assert!(OverlayEngine::open(&pack, None).is_err());
        assert!(OverlayEngine::open_with_wal(&pack, None, None, tok).is_err());
        assert!(OverlayEngine::open_read_only(&pack, tok).is_err());
        fs::rename(missing, path).unwrap();
    }
    let reloaded = OverlayEngine::open(&pack, None).unwrap();
    assert!(!reloaded.is_fact_alive(id));
    assert_eq!(reloaded.mapped_memory_turns(), 1);
}

#[test]
fn wal_replacement_is_one_frame_and_empty_replacement_is_non_mutating() {
    use std::fs;
    let tmp = TempDirGuard::new("replace_frame");
    let tok = super::token_fixture();
    let pack = tmp.path().join("store.bpack");
    let wal = pack.with_extension("bwal");
    let tomb = pack.with_extension("btomb");
    let open =
        || OverlayEngine::open_or_create_with_wal(&pack, Some(&tomb), Some(&wal), tok).unwrap();
    let mut engine = open();
    let old = engine
        .upsert_fact(tok, "Atlas runs in Kyoto.", "notes", None, vec![], None)
        .unwrap()[0];
    engine.compact_to_path(tok, &pack).unwrap();
    let old_wal = fs::read(&wal).unwrap();
    let old_tomb = fs::read(&tomb).unwrap();
    let err = engine
        .upsert_fact(tok, " \t　", "notes", None, vec![], Some(old))
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    assert!(engine.is_fact_alive(old));
    assert_eq!(fs::read(&wal).unwrap(), old_wal);
    assert_eq!(fs::read(&tomb).unwrap(), old_tomb);
    let new = engine
        .upsert_fact(
            tok,
            "Atlas runs in Osaka.",
            "notes",
            None,
            vec![],
            Some(old),
        )
        .unwrap()[0];
    drop(engine);
    let bytes = fs::read(&wal).unwrap();
    let offset = old_wal.len();
    let len = u32::from_le_bytes(bytes[offset + 1..offset + 5].try_into().unwrap()) as usize;
    assert_eq!(bytes.len(), offset + len + 13);
    // Crash before .btomb publication, with a torn or complete replacement frame.
    fs::write(&tomb, old_tomb).unwrap();
    for end in [offset + 21, bytes.len() - 1, bytes.len()] {
        fs::write(&wal, &bytes[..end]).unwrap();
        let reopened = open();
        assert_eq!(reopened.stats().total_live, 1);
        assert_eq!(reopened.is_fact_alive(old), end != bytes.len());
        assert_eq!(reopened.is_fact_alive(new), end == bytes.len());
    }
}

#[test]
fn wal_keeps_source_spans_through_replay_and_memory_checkpoint() {
    let tmp = TempDirGuard::new("wal_span");
    let tok = super::token_fixture();
    let pack = tmp.path().join("store.bpack");
    let wal = pack.with_extension("bwal");
    let mut engine = OverlayEngine::open_or_create_with_wal(&pack, None, Some(&wal), tok).unwrap();
    let fact = RawFact {
        statement: "Atlas runs in Kyoto.".into(),
        title: None,
        aliases: vec![],
        source_span: (12, 32),
    };
    engine
        .refresh_file_raw_facts(tok, "a.txt", "notes", &[fact])
        .unwrap();
    let id = engine.delta_store().active_facts().next().unwrap().id;
    drop(engine);
    for checkpoint in [false, true] {
        let mut engine = OverlayEngine::open_with_wal(&pack, None, Some(&wal), tok).unwrap();
        assert_eq!(engine.delta_store().get(id).unwrap().source.span, (12, 32));
        if !checkpoint {
            engine
                .append_memory_turn(tok, "s", "t", 1, "Atlas is online.")
                .unwrap();
            engine.flush_memory_shard(tok).unwrap();
        } else {
            assert_eq!(
                engine
                    .refresh_file_raw_facts(tok, "a.txt", "notes", &[])
                    .unwrap(),
                (1, 0)
            );
        }
    }
}

#[test]
fn peer_mount_follows_external_wal_and_tombstones_without_repair() {
    use std::fs;
    let tmp = TempDirGuard::new("resident_peer");
    let tok = super::token_fixture();
    let pack = tmp.path().join("peer.bpack");
    let wal = pack.with_extension("bwal");
    let mut writer = OverlayEngine::open_or_create_with_wal(&pack, None, Some(&wal), tok).unwrap();
    let mut primary =
        OverlayEngine::open_or_create_with_wal(&tmp.path().join("primary.bpack"), None, None, tok)
            .unwrap();
    primary.add_peer_mount(
        "peer",
        PackDomain::Knowledge,
        OverlayEngine::open_read_only(&pack, tok).unwrap(),
    );
    let id = writer
        .upsert_fact(tok, "Atlas runs in Kyoto.", "notes", None, vec![], None)
        .unwrap()[0];
    assert!(primary.sync_external_changes(tok).unwrap());
    assert!(primary.peer_mounts()[0].2.is_fact_alive(id));
    writer.flush_delta_shard(tok).unwrap();
    assert!(primary.sync_external_changes(tok).unwrap());
    assert!(primary.peer_mounts()[0].2.is_fact_alive(id));
    let mut other = OverlayEngine::open(&pack, None).unwrap();
    other.tombstone_fact(id).unwrap();
    assert!(primary.sync_external_changes(tok).unwrap());
    assert!(!primary.peer_mounts()[0].2.is_fact_alive(id));
    let mut bytes = fs::read(&wal).unwrap();
    bytes.push(1);
    fs::write(&wal, &bytes).unwrap();
    assert!(primary.sync_external_changes(tok).is_err());
    assert_eq!(fs::read(wal).unwrap(), bytes);
}

#[test]
fn proof_source_requires_a_bound_base_and_survives_l1_flush_and_restart() {
    use babelea::serve::bproof::{
        verify_bproof_offline, BproofCertificate, BproofError, BproofIssueParams, BproofSpanInput,
        BproofVerifyContext,
    };
    let tmp = TempDirGuard::new("proof_l1");
    let tok = super::token_fixture();
    let pack = tmp.path().join("store.bpack");
    let mut engine = OverlayEngine::open_or_create_with_wal(&pack, None, None, tok).unwrap();
    let source = "Atlas runs in Kyoto.";
    assert!(engine.verify_source(tok, source).is_err());
    let fact = RawFact {
        statement: source.into(),
        title: None,
        aliases: vec![],
        source_span: (0, source.len()),
    };
    engine
        .refresh_file_raw_facts(tok, "a.txt", "notes", &[fact])
        .unwrap();
    let id = engine.delta_store().active_facts().next().unwrap().id;
    BsrcStore::write(&pack.with_extension("bsrc"), source).unwrap();
    engine
        .compact_to_path_with_source(tok, &pack, Some(source))
        .unwrap();
    let local = engine
        .upsert_fact(tok, "A conversational note.", "chat", None, vec![], None)
        .unwrap()[0];
    engine.flush_delta_shard(tok).unwrap();
    assert_eq!(engine.shard_levels(), [2, 1]);
    assert!(engine.verify_source(tok, "An unrelated source.").is_err());
    let tree = engine.proof_tree().unwrap();
    let params = BproofIssueParams {
        as_of_day: 30000,
        min_trust_tier: 1,
        ..Default::default()
    };
    let issue = |e: &OverlayEngine, fid| {
        BproofCertificate::issue_from_engine(e, &tree, params, &[(fid, 2)])
    };
    assert!(matches!(
        issue(&engine, local),
        Err(BproofError::MissingSourceSpan(_))
    ));
    issue(&engine, id).unwrap();
    assert!(matches!(
        BproofCertificate::issue(
            &tree,
            params,
            &[BproofSpanInput {
                fact_id: id,
                byte_start: 0,
                byte_len: source.len(),
                trust_tier: 0
            }]
        ),
        Err(BproofError::InvalidTrustTier(0))
    ));
    engine.compact_to_path(tok, &pack).unwrap();
    let cert = issue(&engine, id).unwrap();
    assert!(cert.header.manifest_gen > 0);
    drop(engine);
    let engine = OverlayEngine::open(&pack, None).unwrap();
    assert_eq!(engine.manifest_generation(), cert.header.manifest_gen);
    let ctx = BproofVerifyContext {
        engine: Some(&engine),
        expected_manifest_gen: Some(engine.manifest_generation()),
        ..Default::default()
    };
    assert!(verify_bproof_offline(&cert, source.as_bytes(), &ctx).valid);
}

#[test]
fn mcp_search_limits_sentinel_cost_and_catalog_are_consistent() {
    let tmp = TempDirGuard::new("mcp_limits");
    let tok = super::token_fixture();
    let mut engine =
        OverlayEngine::open_or_create_with_wal(&tmp.path().join("empty.bpack"), None, None, tok)
            .unwrap();
    let mut call = |method: &str, fields: &str| {
        let request = format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"{method}","params":{{"query":"Atlas","gate":true{fields}}}}}"#
        );
        parse_json(&handle_rpc_line(&mut engine, tok, &request).unwrap()).unwrap()
    };
    for method in ["babelea_query", "babelea_reason"] {
        for key in ["budget_tokens", "top_k"] {
            for bad in ["-1", "true", "1.5", "2.0", r#""5""#] {
                let result = call(method, &format!(r#","{key}":{bad}"#));
                assert_eq!(
                    result.get("error").unwrap().get("code").unwrap().as_f64(),
                    Some(-32602.0)
                );
            }
        }
        assert!(call(method, r#","top_k":0"#).get("error").is_some());
        for budget in [0, 1] {
            let response = call(method, &format!(r#","budget_tokens":{budget}"#));
            let result = response.get("result").unwrap();
            assert_eq!(result.get("pack_text").unwrap().as_str(), Some(""));
            assert_eq!(result.get("total_tokens").unwrap().as_usize(), Some(0));
            let flag = if method == "babelea_query" {
                "gated"
            } else {
                "gated_empty"
            };
            assert_eq!(result.get(flag).unwrap().as_bool(), Some(true));
        }
        let response = call(method, r#","budget_tokens":null,"top_k":null"#);
        let result = response.get("result").unwrap();
        let text = result.get("pack_text").unwrap().as_str().unwrap();
        assert_eq!(text, "[EVIDENCE: INSUFFICIENT]");
        assert_eq!(
            result.get("total_tokens").unwrap().as_usize(),
            Some(tok.encode_text(text).len())
        );
    }
    let list = call("tools/list", "");
    let tools = list
        .get("result")
        .unwrap()
        .get("tools")
        .unwrap()
        .as_arr()
        .unwrap();
    assert_eq!(tools.len(), 30);
    assert!(!tools
        .iter()
        .any(|t| t.get("name").unwrap().as_str() == Some("babelea_stigmergic_pack")));
    assert!(call("babelea_stigmergic_pack", "").get("result").is_some());
}

#[cfg(unix)]
#[test]
fn sync_stages_before_manifest_failure_and_preserves_literal_backslashes() {
    use std::fs;
    let tmp = TempDirGuard::new("sync_staging");
    let dir = tmp.path();
    fs::create_dir_all(dir.join("src/a")).unwrap();
    fs::write(dir.join("src/a/b.txt"), "Violet lives in Kyoto.").unwrap();
    let literal = dir.join(r"src/a\b.txt");
    fs::write(&literal, "Amber lives in Osaka.").unwrap();
    let sync = ["sync", "src", "p.bpack"];
    run_store_cli(dir, &sync, "", true);
    let pack = dir.join("p.bpack");
    let before = fs::read(&pack).unwrap();
    let manifest = "x".repeat(250);
    fs::copy(dir.join("p.bpack.bsync"), dir.join(&manifest)).unwrap();
    fs::write(&literal, "Amber lives in Tokyo.").unwrap();
    let error = run_store_cli(
        dir,
        &["sync", "src", "p.bpack", "--manifest", &manifest],
        "",
        false,
    );
    assert!(error.contains("cannot save manifest"), "{error}");
    assert_eq!(fs::read(&pack).unwrap(), before);
    assert!(!pack.with_extension("btomb").exists());
    run_store_cli(dir, &sync, "", true);
    assert!(!pack.with_extension("bmanifest").exists());
    let bp = Bpack::open_verified(&pack).unwrap();
    let titles: HashSet<_> = (0..bp.num_facts())
        .filter_map(|d| bp.fact_title(d))
        .collect();
    assert_eq!(titles, HashSet::from(["a/b.txt", r"a\b.txt"]));
}
