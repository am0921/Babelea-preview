//! Phase 9 integration tests for Babelea Sigma:
//! - Sub-Issue #39: 4,096-byte `.bsrc` Page Merkle Tree, 64-byte `BproofCertificate`,
//!   and sub-100µs zero-LLM offline verifier (`babelea::serve::bproof`).

use babelea::bpack::{compile_to_bytes, Bpack, BsrcStore, BuildOptions};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::serve::bproof::{
    hash256, hex_decode_32, hex_encode_32, verify_bproof_offline, BproofCertificate, BproofError,
    BproofHeader, BproofIssueParams, BproofRejectReason, BproofSpanDescriptor, BproofSpanInput,
    BproofVerifyContext, BsrcMerkleTree, Hasher256, BPROOF_HEADER_BYTES, BPROOF_MAGIC,
    BPROOF_PAGE_SIZE, BPROOF_SPAN_BYTES, TRUST_TIER_COLD_ARCHIVE, TRUST_TIER_L0_UNTRUSTED,
    TRUST_TIER_L1_CORROBORATED, TRUST_TIER_L2_VERIFIED, TRUST_TIER_L3_SOVEREIGN,
};
use babelea::store::Store;
use babelea::tokenizer::NaiveTokenizer;

#[test]
fn issue_39_pure_rust_256bit_hash_matches_nist_vectors_and_streaming_chunks() {
    assert_eq!(
        hex_encode_32(&hash256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex_encode_32(&hash256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex_encode_32(&hash256(
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
        )),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    // 10,000-byte payload hashed in irregular chunk sizes equals one-shot hash256.
    let payload: Vec<u8> = (0..10_000).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
    let expected = hash256(&payload);
    let mut streaming = Hasher256::new();
    let mut pos = 0usize;
    let mut step = 1usize;
    while pos < payload.len() {
        let end = (pos + step).min(payload.len());
        streaming.update(&payload[pos..end]);
        pos = end;
        step = (step * 3 + 7) % 137 + 1;
    }
    assert_eq!(streaming.finalize(), expected);
    assert_eq!(hex_decode_32(&hex_encode_32(&expected)).unwrap(), expected);
}

#[test]
fn issue_39_merkle_tree_handles_empty_odd_even_and_cross_page_spans() {
    // Empty source has 1 leaf page.
    let empty_tree = BsrcMerkleTree::build(b"");
    assert_eq!(empty_tree.num_pages(), 1);
    let empty_proof = empty_tree.prove_span(0, 0).unwrap();
    assert!(empty_proof.verify_against_source(b"", &empty_tree.root()));

    // Odd 5-page corpus (20,000 bytes) with single-page and cross-4KiB-boundary spans.
    let source: Vec<u8> = (0..20_000)
        .map(|i| b'a' + ((i * 31 + 5) % 26) as u8)
        .collect();
    let tree = BsrcMerkleTree::build(&source);
    assert_eq!(tree.num_pages(), 5);

    let spans = [
        (0usize, 128usize),
        (BPROOF_PAGE_SIZE - 16, 48), // Straddles page 0 -> page 1
        (BPROOF_PAGE_SIZE * 2 + 100, 300),
        (BPROOF_PAGE_SIZE * 3 - 8, BPROOF_PAGE_SIZE + 24), // Straddles pages 2, 3, 4
        (19_900, 100),                                     // Tail odd page 4
    ];

    for (start, len) in spans {
        let proof = tree.prove_span(start, len).unwrap();
        assert!(
            proof.verify_against_source(&source, &tree.root()),
            "valid proof failed for ({start}, {len})"
        );

        // Flipping any byte inside the span must break verification 100% of the time.
        let mut tampered = source.clone();
        tampered[start + len / 2] ^= 0x01;
        assert!(
            !proof.verify_against_source(&tampered, &tree.root()),
            "tampered byte undetected for ({start}, {len})"
        );
    }

    assert!(matches!(
        tree.prove_span(19_950, 100),
        Err(BproofError::SpanOutOfBounds { .. })
    ));
}

#[test]
fn issue_39_64b_bproof_header_wire_format_and_structural_guards() {
    assert_eq!(std::mem::size_of::<BproofHeader>(), BPROOF_HEADER_BYTES);
    assert_eq!(
        std::mem::size_of::<BproofSpanDescriptor>(),
        BPROOF_SPAN_BYTES
    );

    let source_text = "Vault-Alpha primary port is 9443.\n".repeat(300); // > 10 KiB (3 pages)
    let dir = std::env::temp_dir().join(format!("bproof_sidecar_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let bsrc_path = dir.join("corpus.bsrc");
    BsrcStore::write(&bsrc_path, &source_text).unwrap();
    let bsrc = BsrcStore::open(&bsrc_path).unwrap();
    let tree = BsrcMerkleTree::from_bsrc_store(&bsrc);

    let params = BproofIssueParams {
        manifest_gen: 77,
        as_of_day: 20_804,
        modality: 2,
        conformal_alpha_q8: 13,
        min_trust_tier: TRUST_TIER_L2_VERIFIED,
        unsat_checked: true,
    };
    let cert = BproofCertificate::issue(
        &tree,
        params,
        &[
            BproofSpanInput {
                fact_id: 1001,
                byte_start: 0,
                byte_len: 33,
                trust_tier: TRUST_TIER_L2_VERIFIED,
            },
            BproofSpanInput {
                fact_id: 1002,
                byte_start: 4080,
                byte_len: 34,
                trust_tier: TRUST_TIER_L3_SOVEREIGN,
            },
        ],
    )
    .unwrap();

    let raw = cert.to_bytes();
    assert_eq!(&raw[0..8], &BPROOF_MAGIC);
    assert_eq!(raw.len(), cert.byte_len());

    let parsed = BproofCertificate::from_bytes(&raw).unwrap();
    assert_eq!(parsed, cert);
    assert_eq!(parsed.header.manifest_gen, 77);
    assert_eq!(parsed.header.as_of_day, 20_804);
    assert_eq!(parsed.header.modality, 2);
    assert_eq!(parsed.header.conformal_alpha_q8, 13);
    assert_eq!(parsed.header.min_trust_tier, TRUST_TIER_L2_VERIFIED);
    assert_eq!(parsed.header.unsat_checked, 1);
    assert_eq!(parsed.header.num_spans, 2);

    // Non-zero reserved field must be rejected.
    let mut bad_reserved = raw.clone();
    bad_reserved[26] = 1;
    assert!(matches!(
        BproofCertificate::from_bytes(&bad_reserved),
        Err(BproofError::NonZeroReserved(1))
    ));

    // Trailing garbage byte must be rejected.
    let mut trailing = raw.clone();
    trailing.push(0xff);
    assert!(matches!(
        BproofCertificate::from_bytes(&trailing),
        Err(BproofError::TrailingBytes { .. })
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn issue_39_offline_verifier_detects_tamper_tombstone_and_trust_mismatch_under_100us() {
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();

    let f1 = "Reactor-Kestrel operating limit is 18.4 MPa on 2026-12-01.";
    let f2 = "Backup valve V-19 opens automatically at 19.0 MPa on 2026-12-01.";
    let f3 = "Coolant loop C-04 flow threshold is 420 L/s on 2026-12-01.";

    let mut full_source = String::with_capacity(18_000);
    full_source.push_str(f1);
    full_source.push('\n');
    let f2_start = full_source.len();
    full_source.push_str(f2);
    full_source.push('\n');
    let pad = "Telemetry nominal filler block for 4KiB page separation.\n".repeat(160);
    full_source.push_str(&pad);
    let f3_start = full_source.len();
    full_source.push_str(f3);
    full_source.push('\n');
    full_source.push_str(&pad);

    let raw_facts = [
        RawFact {
            statement: f1.to_string(),
            source_span: (0, f1.len()),
            aliases: vec![],
            title: Some("spec-1".to_string()),
        },
        RawFact {
            statement: f2.to_string(),
            source_span: (f2_start, f2_start + f2.len()),
            aliases: vec![],
            title: Some("spec-2".to_string()),
        },
        RawFact {
            statement: f3.to_string(),
            source_span: (f3_start, f3_start + f3.len()),
            aliases: vec![],
            title: Some("spec-3".to_string()),
        },
    ];
    let ids = ingest_raw_facts(&mut store, &mut index, &tok, &raw_facts, "safety", 20_790);
    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut engine = OverlayEngine::from_bpack(Bpack::from_bytes(bpack_bytes).unwrap());

    let src_bytes = full_source.as_bytes();
    let tree = BsrcMerkleTree::build(src_bytes);
    assert!(tree.num_pages() >= 4);

    // 1. Sub-100us offline audit SLA across a multi-page .bsrc Merkle tree (2 sealed spans).
    let sla_cert = BproofCertificate::issue_from_engine(
        &engine,
        &tree,
        BproofIssueParams {
            manifest_gen: engine.manifest_generation(),
            as_of_day: 20_804,
            modality: 1,
            conformal_alpha_q8: 10,
            min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            unsat_checked: true,
        },
        &[
            (ids[0], TRUST_TIER_L2_VERIFIED),
            (ids[1], TRUST_TIER_L1_CORROBORATED),
        ],
    )
    .unwrap();

    let base_ctx = BproofVerifyContext {
        expected_merkle_root: Some(tree.root()),
        expected_manifest_gen: Some(engine.manifest_generation()),
        required_as_of_day: Some(20_804),
        required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
        require_unsat_checked: true,
        max_conformal_alpha_q8: Some(25),
        engine: Some(&engine),
        revoked_fact_ids: &[],
        live_trust_tiers: &[],
        enforce_bitemporal_window: true,
    };
    let _warmup = verify_bproof_offline(&sla_cert, src_bytes, &base_ctx);
    let mut latencies_ns = Vec::with_capacity(15);
    for _ in 0..15 {
        let rep = verify_bproof_offline(&sla_cert, src_bytes, &base_ctx);
        assert!(rep.valid, "expected valid proof, got {rep:?}");
        assert_eq!(rep.verified_spans, 2);
        latencies_ns.push(rep.elapsed_ns);
    }
    latencies_ns.sort_unstable();
    let median_us = (latencies_ns[latencies_ns.len() / 2] as f64) / 1_000.0;
    assert!(
        median_us < 100.0,
        "expected < 100us offline verification latency, got median {median_us:.2}us"
    );

    // 2. Multi-page certificate (Page 0 + Page 2): 100% detection across 32 distinct 1-byte .bsrc modifications.
    let multi_cert = BproofCertificate::issue_from_engine(
        &engine,
        &tree,
        BproofIssueParams {
            manifest_gen: engine.manifest_generation(),
            as_of_day: 20_804,
            modality: 1,
            conformal_alpha_q8: 10,
            min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            unsat_checked: true,
        },
        &[
            (ids[0], TRUST_TIER_L2_VERIFIED),
            (ids[2], TRUST_TIER_L1_CORROBORATED),
        ],
    )
    .unwrap();

    let unpinned_ctx = BproofVerifyContext {
        engine: Some(&engine),
        required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
        ..BproofVerifyContext::default()
    };
    for probe in 0..32usize {
        let mut tampered = src_bytes.to_vec();
        let target_offset = if probe < 16 {
            (probe * 3) % f1.len()
        } else {
            f3_start + ((probe - 16) * 3) % f3.len()
        };
        tampered[target_offset] ^= 0x01;
        let rep = verify_bproof_offline(&multi_cert, &tampered, &unpinned_ctx);
        assert!(
            !rep.valid,
            "1-byte .bsrc tamper at {target_offset} must fail"
        );
        assert!(matches!(
            rep.reject_reason,
            Some(BproofRejectReason::MerkleProofFailed { .. })
        ));
    }

    // 3. 100% detection of trust-tier mismatches (policy elevation & live demotion).
    let elevated_policy = BproofVerifyContext {
        required_min_trust_tier: TRUST_TIER_L2_VERIFIED,
        ..unpinned_ctx.clone()
    };
    let rep_tier = verify_bproof_offline(&multi_cert, src_bytes, &elevated_policy);
    assert!(!rep_tier.valid);
    assert!(matches!(
        rep_tier.reject_reason,
        Some(BproofRejectReason::TrustTierMismatch { .. })
    ));

    let live_demoted_tiers = [(ids[0], TRUST_TIER_COLD_ARCHIVE)];
    let demoted_ctx = BproofVerifyContext {
        live_trust_tiers: &live_demoted_tiers,
        ..unpinned_ctx.clone()
    };
    let rep_demoted = verify_bproof_offline(&multi_cert, src_bytes, &demoted_ctx);
    assert!(!rep_demoted.valid);
    assert!(matches!(
        rep_demoted.reject_reason,
        Some(BproofRejectReason::TrustTierMismatch {
            fact_id,
            live_tier: Some(TRUST_TIER_COLD_ARCHIVE),
            ..
        }) if fact_id == ids[0]
    ));

    let low_span_cert = BproofCertificate::issue(
        &tree,
        BproofIssueParams {
            min_trust_tier: TRUST_TIER_L2_VERIFIED,
            ..BproofIssueParams::default()
        },
        &[BproofSpanInput {
            fact_id: ids[0],
            byte_start: 0,
            byte_len: f1.len(),
            trust_tier: TRUST_TIER_L0_UNTRUSTED,
        }],
    )
    .unwrap();
    let rep_low_span =
        verify_bproof_offline(&low_span_cert, src_bytes, &BproofVerifyContext::default());
    assert!(!rep_low_span.valid);
    assert!(matches!(
        rep_low_span.reject_reason,
        Some(BproofRejectReason::TrustTierMismatch { .. })
    ));

    // 4. 100% detection of tombstoned fact revocation in OverlayEngine (.btomb).
    assert!(engine.tombstone_fact(ids[2]).unwrap());
    let post_tomb_ctx = BproofVerifyContext {
        engine: Some(&engine),
        required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
        ..BproofVerifyContext::default()
    };
    let rep_revoked = verify_bproof_offline(&multi_cert, src_bytes, &post_tomb_ctx);
    assert!(!rep_revoked.valid);
    assert_eq!(
        rep_revoked.reject_reason,
        Some(BproofRejectReason::FactRevoked { fact_id: ids[2] })
    );
}

// ===========================================================================
// Sub-Issue #40: Sigma JSON-RPC, AssociativeCoprocessor & Bound Confinement
// ===========================================================================

use babelea::bpack::write_bpack;
use babelea::serve::sigma_rpc::{
    handle_sigma_rpc_method, handle_sigma_rpc_method_with, sigma_tool_schemas,
    AssociativeCoprocessor, L3AssociativeAdapter, NullCoprocessor, SigmaFeatureToggles,
    MINIDORA_L3_FOOTPRINT_BYTES,
};
use babelea::serve::{handle_rpc_line, parse_json, JsonVal};

#[test]
fn issue_40_associative_coprocessor_and_feature_toggles_contract() {
    let tok = babelea::tokenizer::O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    let f_direct = "Gateway-Nord listens on port 7070.";
    let f_assoc = "ZephyrVault uses mTLS rotation interval 900s.";
    let f_bg1 = "Telemetry collector flushes metrics every 60s.";
    let f_bg2 = "Storage pool allocates 4KiB aligned extents.";
    let f_bg3 = "Audit daemon writes daily checkpoints at midnight.";
    let source = format!("{f_direct}\n{f_assoc}\n{f_bg1}\n{f_bg2}\n{f_bg3}\n");
    let off2 = f_direct.len() + 1;
    let off3 = off2 + f_assoc.len() + 1;
    let off4 = off3 + f_bg1.len() + 1;
    let off5 = off4 + f_bg2.len() + 1;
    let raws = [
        RawFact {
            statement: f_direct.to_string(),
            source_span: (0, f_direct.len()),
            aliases: vec![],
            title: None,
        },
        RawFact {
            statement: f_assoc.to_string(),
            source_span: (off2, off2 + f_assoc.len()),
            aliases: vec![],
            title: None,
        },
        RawFact {
            statement: f_bg1.to_string(),
            source_span: (off3, off3 + f_bg1.len()),
            aliases: vec![],
            title: None,
        },
        RawFact {
            statement: f_bg2.to_string(),
            source_span: (off4, off4 + f_bg2.len()),
            aliases: vec![],
            title: None,
        },
        RawFact {
            statement: f_bg3.to_string(),
            source_span: (off5, off5 + f_bg3.len()),
            aliases: vec![],
            title: None,
        },
    ];
    ingest_raw_facts(&mut store, &mut index, &tok, &raws, "net", 20_800);
    let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut engine = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).unwrap());

    // Attach L3AssociativeAdapter (7.55 MiB Minidora L3 footprint) mapping "Gateway-Nord" -> "ZephyrVault".
    let mut minidora = L3AssociativeAdapter::default();
    assert_eq!(minidora.resident_bytes(), MINIDORA_L3_FOOTPRINT_BYTES);
    assert!(minidora.is_attached());
    minidora.register_association("gateway-nord", "ZephyrVault", 2.5, 0.82);

    let initial_surprise = minidora.score_surprise("ZephyrVault rotation interval");
    minidora.observe_feedback("gateway-nord", &[f_assoc.to_string()]);
    let post_feedback_surprise = minidora.score_surprise("ZephyrVault rotation interval");
    assert!(
        post_feedback_surprise < initial_surprise,
        "online feedback should lower surprise ({post_feedback_surprise} < {initial_surprise})"
    );

    let toggles = SigmaFeatureToggles::default();
    let caps = handle_sigma_rpc_method_with(
        &mut engine,
        &tok,
        &minidora,
        &toggles,
        "babelea_sigma_capabilities",
        &parse_json(r#"{"probe_query":"Check Gateway-Nord TLS"}"#).unwrap(),
    )
    .unwrap();
    let coproc_obj = caps.get("coprocessor").unwrap();
    assert_eq!(
        coproc_obj.get("name").and_then(JsonVal::as_str),
        Some("babelea-minidora-l3")
    );
    assert_eq!(
        coproc_obj.get("resident_bytes").and_then(JsonVal::as_u64),
        Some(MINIDORA_L3_FOOTPRINT_BYTES as u64)
    );
    assert_eq!(
        coproc_obj
            .get("probe_hints")
            .and_then(JsonVal::as_arr)
            .map(|a| a.len()),
        Some(1)
    );

    // Issue proof using query + attached coprocessor seed hints.
    let issue_args = parse_json(&format!(
        r#"{{"query":"Gateway-Nord","bsrc_text":"{}"}}"#,
        source.replace('\n', "\\n")
    ))
    .unwrap();
    let issued = handle_sigma_rpc_method_with(
        &mut engine,
        &tok,
        &minidora,
        &toggles,
        "babelea_issue_proof",
        &issue_args,
    )
    .unwrap();
    let hints_used = issued
        .get("coprocessor_hints_used")
        .and_then(JsonVal::as_arr)
        .unwrap();
    assert_eq!(hints_used.len(), 1);
    assert_eq!(hints_used[0].as_str(), Some("ZephyrVault"));
    assert_eq!(issued.get("num_spans").and_then(JsonVal::as_u64), Some(2));

    // Disabling bproof_verifier via feature toggles must fail closed.
    let disabled = SigmaFeatureToggles {
        bproof_verifier: false,
        ..SigmaFeatureToggles::default()
    };
    assert!(handle_sigma_rpc_method_with(
        &mut engine,
        &tok,
        &NullCoprocessor,
        &disabled,
        "babelea_issue_proof",
        &issue_args,
    )
    .is_err());

    // Schema check: all array properties in sigma_tool_schemas specify items.type == "string".
    for schema in sigma_tool_schemas() {
        if let Some(props) = schema
            .get("inputSchema")
            .and_then(|s| s.get("properties"))
            .and_then(JsonVal::as_obj)
        {
            for p in props.values() {
                if p.get("type").and_then(JsonVal::as_str) == Some("array") {
                    assert_eq!(
                        p.get("items")
                            .and_then(|i| i.get("type"))
                            .and_then(JsonVal::as_str),
                        Some("string")
                    );
                }
            }
        }
    }
}

#[test]
fn issue_40_jsonrpc_stdio_preserves_16_mcp_tools_and_enforces_bound_path_confinement() {
    let tok = NaiveTokenizer;
    let base_dir = std::env::temp_dir().join(format!("sigma_rpc_bound_{}", std::process::id()));
    let outside_dir =
        std::env::temp_dir().join(format!("sigma_rpc_outside_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_dir);
    let _ = std::fs::remove_dir_all(&outside_dir);
    std::fs::create_dir_all(&base_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    let stmt = "ChronosCluster quorum size is 5 nodes on 2026-12-10.";
    let mut store = Store::new();
    let mut index = Index::new();
    let ids = ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[RawFact {
            statement: stmt.to_string(),
            source_span: (0, stmt.len()),
            aliases: vec![],
            title: Some("cluster".to_string()),
        }],
        "infra",
        20_800,
    );

    let bpack_path = base_dir.join("store.bpack");
    let bsrc_path = base_dir.join("store.bsrc");
    let outside_bsrc = outside_dir.join("escape.bsrc");
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    BsrcStore::write(&bsrc_path, stmt).unwrap();
    BsrcStore::write(&outside_bsrc, stmt).unwrap();

    // 1. Unbound in-memory engine must reject any filesystem bsrc_path / out_proof_path.
    let mut unbound = OverlayEngine::from_bpack(Bpack::open(&bpack_path).unwrap());
    let unbound_err = handle_sigma_rpc_method(
        &mut unbound,
        &tok,
        "babelea_issue_proof",
        &parse_json(&format!(
            r#"{{"bsrc_path":"{}"}}"#,
            bsrc_path.to_string_lossy().replace('\\', "\\\\")
        ))
        .unwrap(),
    );
    assert!(unbound_err.is_err(), "unbound engine must reject bsrc_path");

    // 2. Bound engine preserves exact 16 tools in tools/list while serving Sigma RPC methods.
    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();
    let list_json = parse_json(
        &handle_rpc_line(
            &mut engine,
            &tok,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        list_json
            .get("result")
            .and_then(|r| r.get("tools"))
            .and_then(JsonVal::as_arr)
            .map(|a| a.len()),
        Some(16),
        "tools/list must preserve exact 16 baseline MCP tools"
    );

    // 3. Traversal and outside-directory paths must be rejected.
    for bad_path in [
        "../escape.bsrc".to_string(),
        outside_bsrc.to_string_lossy().into_owned(),
        base_dir.join("wrong_ext.txt").to_string_lossy().into_owned(),
    ] {
        let escaped = bad_path.replace('\\', "\\\\");
        let res = handle_sigma_rpc_method(
            &mut engine,
            &tok,
            "babelea_issue_proof",
            &parse_json(&format!(r#"{{"bsrc_path":"{escaped}"}}"#)).unwrap(),
        );
        assert!(res.is_err(), "expected confinement rejection for {bad_path}");
    }

    // 4. Valid bound sidecar issue_proof -> verify_proof -> tombstone revocation over JSON-RPC.
    let issue_req = format!(
        r#"{{"jsonrpc":"2.0","id":2,"method":"babelea/issue_proof","params":{{"bsrc_path":"store.bsrc","out_proof_path":"cert.bproof","fact_ids":["{}"]}}}}"#,
        ids[0]
    );
    let issue_resp = parse_json(&handle_rpc_line(&mut engine, &tok, &issue_req).unwrap()).unwrap();
    let cert_hex = issue_resp
        .get("result")
        .and_then(|r| r.get("certificate_hex"))
        .and_then(JsonVal::as_str)
        .expect("expected certificate_hex")
        .to_string();

    let verify_req = r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_verify_proof","arguments":{"proof_path":"cert.bproof","bsrc_path":"store.bsrc"}}}"#;
    let verify_resp = parse_json(&handle_rpc_line(&mut engine, &tok, verify_req).unwrap()).unwrap();
    let sc = verify_resp
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .unwrap();
    assert_eq!(sc.get("valid").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(sc.get("verified_spans").and_then(JsonVal::as_u64), Some(1));

    // Tombstone the fact via standard MCP tool, then re-verify the proof: must report fact_revoked.
    let tomb_req = format!(
        r#"{{"jsonrpc":"2.0","id":4,"method":"babelea/tombstone","params":{{"fact_id":"{}"}}}}"#,
        ids[0]
    );
    let _ = handle_rpc_line(&mut engine, &tok, &tomb_req).unwrap();

    let reverify_req = format!(
        r#"{{"jsonrpc":"2.0","id":5,"method":"babelea/verify_proof","params":{{"certificate_hex":"{cert_hex}","bsrc_path":"store.bsrc"}}}}"#
    );
    let reverify_resp =
        parse_json(&handle_rpc_line(&mut engine, &tok, &reverify_req).unwrap()).unwrap();
    let rev_res = reverify_resp.get("result").unwrap();
    assert_eq!(rev_res.get("valid").and_then(JsonVal::as_bool), Some(false));
    assert_eq!(
        rev_res.get("failure_code").and_then(JsonVal::as_str),
        Some("fact_revoked")
    );

    // 5. babelea_sigma_bench RPC smoke call succeeds.
    let bench_resp = parse_json(
        &handle_rpc_line(
            &mut engine,
            &tok,
            r#"{"jsonrpc":"2.0","id":6,"method":"babelea/sigma_bench","params":{"seed":20261216}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        bench_resp
            .get("result")
            .and_then(|r| r.get("all_passed"))
            .and_then(JsonVal::as_bool),
        Some(true)
    );

    let _ = std::fs::remove_dir_all(&base_dir);
    let _ = std::fs::remove_dir_all(&outside_dir);
}

// ===========================================================================
// Sub-Issue #41: 7-Dimensional Babelea Sigma Benchmark Suite (sigma-bench)
// ===========================================================================

use babelea::serve::sigma_bench::run_sigma_benchmark_suite;

#[test]
fn issue_41_seven_dimensional_sigma_benchmark_suite_passes_and_is_deterministic() {
    let seed = 0x516A_2026_1216;
    let rep1 = run_sigma_benchmark_suite(seed);
    let rep2 = run_sigma_benchmark_suite(seed);
    let rep_other = run_sigma_benchmark_suite(seed ^ 0xDEAD_BEEF);

    assert_eq!(rep1.dimensions.len(), 7);
    assert_eq!(rep1.corpus_digest_hex, rep2.corpus_digest_hex);
    assert_ne!(rep1.corpus_digest_hex, rep_other.corpus_digest_hex);

    for (d1, d2) in rep1.dimensions.iter().zip(rep2.dimensions.iter()) {
        assert_eq!(d1.id, d2.id);
        assert_eq!(d1.key, d2.key);
        assert!(
            (d1.score - d2.score).abs() < 1e-12,
            "non-deterministic score on dim {}: {} vs {}",
            d1.key,
            d1.score,
            d2.score
        );
        assert!(
            d1.passed,
            "dimension {} ({}) failed: score={} < threshold={}, details={:?}",
            d1.id,
            d1.title,
            d1.score,
            d1.target_threshold,
            d1.details
        );
    }
    assert!(rep1.all_passed);
    assert!(
        rep1.bproof_median_verify_us < 100.0,
        "expected < 100us median bproof verify in dim 7, got {}us",
        rep1.bproof_median_verify_us
    );
    assert_eq!(rep1.bproof_tamper_rejection_rate, 1.0);

    // Structured JsonVal roundtrip & Markdown table validation.
    let as_json = rep1.to_json();
    let reparsed = parse_json(&as_json.to_json_string()).expect("valid report JSON");
    assert_eq!(
        reparsed.get("num_dimensions").and_then(JsonVal::as_u64),
        Some(7)
    );
    assert_eq!(
        reparsed.get("all_passed").and_then(JsonVal::as_bool),
        Some(true)
    );

    let md = rep1.to_markdown_table();
    assert!(md.contains("| 1 | Budget 100/250/500 Tok Answer & Scope Survival |"));
    assert!(md.contains("| 2 | Multilingual & Synthetic-DSL Exact Recall (EN/JA/ZH/Code) |"));
    assert!(md.contains("| 3 | Temporal Update & Contradiction Detection Accuracy |"));
    assert!(md.contains("| 4 | Prefix Stability & Multi-Turn Delta Efficiency |"));
    assert!(md.contains("| 5 | Multi-Source Independence & Summary-Drift Immunity |"));
    assert!(md.contains("| 6 | Snapshot Diff & Merge Determinism |"));
    assert!(md.contains("| 7 | Sub-100us Bproof Offline Audit & Tamper Rejection |"));
    assert!(md.contains("ALL 7 PASSED"));
}

#[test]
fn issue_41_sigma_bench_jsonrpc_returns_full_7d_report() {
    let tok = NaiveTokenizer;
    let store = Store::new();
    let index = Index::new();
    let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut engine = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).unwrap());

    let resp = parse_json(
        &handle_rpc_line(
            &mut engine,
            &tok,
            r#"{"jsonrpc":"2.0","id":41,"method":"babelea/sigma_bench","params":{"seed":414141}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    let res = resp.get("result").expect("sigma_bench result");
    assert_eq!(res.get("num_dimensions").and_then(JsonVal::as_u64), Some(7));
    assert_eq!(res.get("all_passed").and_then(JsonVal::as_bool), Some(true));
    assert_eq!(
        res.get("bproof_tamper_rejection_rate")
            .and_then(JsonVal::as_f64),
        Some(1.0)
    );
}
