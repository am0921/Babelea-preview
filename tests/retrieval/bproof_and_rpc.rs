use babelea::bpack::{compile_to_bytes_with_source, write_bpack, Bpack, BsrcStore, BuildOptions};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::serve::bproof::{
    hash256, hex_decode_32, hex_encode_32, lookup_engine_fact_span, verify_bproof_excerpt_pages,
    verify_bproof_full_source, verify_bproof_offline, BproofCertificate, BproofError, BproofHeader,
    BproofIssueParams, BproofRejectReason, BproofSpanDescriptor, BproofSpanInput,
    BproofVerifyContext, BsrcMerkleTree, Hasher256, BPROOF_HEADER_BYTES, BPROOF_MAGIC,
    BPROOF_PAGE_SIZE, BPROOF_SPAN_BYTES, TRUST_TIER_COLD_ARCHIVE, TRUST_TIER_L0_UNTRUSTED,
    TRUST_TIER_L1_CORROBORATED, TRUST_TIER_L2_VERIFIED, TRUST_TIER_L3_SOVEREIGN,
};
use babelea::serve::{parse_json, JsonVal};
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
    let empty_tree = BsrcMerkleTree::build(b"");
    assert_eq!(empty_tree.num_pages(), 1);
    let empty_proof = empty_tree.prove_span(0, 0).unwrap();
    assert!(empty_proof.verify_against_source(b"", &empty_tree.root()));

    let source: Vec<u8> = (0..20_000)
        .map(|i| b'a' + ((i * 31 + 5) % 26) as u8)
        .collect();
    let tree = BsrcMerkleTree::build(&source);
    assert_eq!(tree.num_pages(), 5);

    let spans = [
        (0usize, 128usize),
        (BPROOF_PAGE_SIZE - 16, 48),
        (BPROOF_PAGE_SIZE * 2 + 100, 300),
        (BPROOF_PAGE_SIZE * 3 - 8, BPROOF_PAGE_SIZE + 24),
        (19_900, 100),
    ];

    for (start, len) in spans {
        let proof = tree.prove_span(start, len).unwrap();
        assert!(
            proof.verify_against_source(&source, &tree.root()),
            "valid proof failed for ({start}, {len})"
        );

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

    let source_text = "Vault-Alpha primary port is 9443.\n".repeat(300);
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

    let mut bad_reserved = raw.clone();
    bad_reserved[26] = 1;
    assert!(matches!(
        BproofCertificate::from_bytes(&bad_reserved),
        Err(BproofError::NonZeroReserved(1))
    ));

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

    let f1 = "Reactor.max_pressure <= 18.4 MPa";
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
    let bpack_bytes =
        compile_to_bytes_with_source(&store, &index, &tok, &BuildOptions::default(), &full_source);
    let mut engine = OverlayEngine::from_bpack(Bpack::from_bytes(bpack_bytes).unwrap());

    let src_bytes = full_source.as_bytes();
    engine.bind_proof_source(src_bytes).unwrap();
    let tree = BsrcMerkleTree::build(src_bytes);
    assert!(tree.num_pages() >= 4);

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
        ..BproofVerifyContext::default()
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

    let elevated_policy = BproofVerifyContext {
        required_min_trust_tier: TRUST_TIER_L3_SOVEREIGN,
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

    let low_span_err = BproofCertificate::issue(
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
    .unwrap_err();
    assert_eq!(
        low_span_err,
        BproofError::InvalidTrustTier(TRUST_TIER_L0_UNTRUSTED)
    );

    let mut forged_low_span = multi_cert.clone();
    forged_low_span.header.min_trust_tier = TRUST_TIER_L2_VERIFIED;
    forged_low_span.spans[0].trust_tier = TRUST_TIER_L0_UNTRUSTED;
    let rep_low_span =
        verify_bproof_offline(&forged_low_span, src_bytes, &BproofVerifyContext::default());
    assert!(!rep_low_span.valid);
    assert!(matches!(
        rep_low_span.reject_reason,
        Some(BproofRejectReason::TrustTierMismatch { .. })
    ));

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

#[test]
fn issue_39_rejects_spanless_appended_facts_before_and_after_shard_flush_and_empty_certs() {
    let tok = NaiveTokenizer;
    let dir = std::env::temp_dir().join(format!("bproof_spanless_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let base_stmt = "AnchorGate TLS endpoint is 8443 on 2026-12-10.";
    let mut store = Store::new();
    let mut index = Index::new();
    let base_ids = ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[RawFact {
            statement: base_stmt.to_string(),
            source_span: (0, base_stmt.len()),
            aliases: vec![],
            title: None,
        }],
        "net",
        20_800,
    );
    let bpack_path = dir.join("store.bpack");
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let tree = BsrcMerkleTree::build(base_stmt.as_bytes());

    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();
    assert_eq!(
        lookup_engine_fact_span(&engine, base_ids[0]),
        Some((0, base_stmt.len()))
    );

    let appended_ids = engine
        .upsert_fact(
            &tok,
            "Unbacked runtime note without .bsrc provenance.",
            "notes",
            None,
            Vec::new(),
            None,
        )
        .unwrap();
    let appended_id = appended_ids[0];

    assert_eq!(lookup_engine_fact_span(&engine, appended_id), None);
    assert_eq!(
        BproofCertificate::issue_from_engine(
            &engine,
            &tree,
            BproofIssueParams::default(),
            &[(appended_id, TRUST_TIER_L1_CORROBORATED)],
        ),
        Err(BproofError::MissingSourceSpan(appended_id))
    );

    engine.flush_delta_shard(&tok).unwrap();
    assert_eq!(lookup_engine_fact_span(&engine, appended_id), None);
    assert_eq!(
        BproofCertificate::issue_from_engine(
            &engine,
            &tree,
            BproofIssueParams::default(),
            &[(appended_id, TRUST_TIER_L1_CORROBORATED)],
        ),
        Err(BproofError::MissingSourceSpan(appended_id))
    );

    assert_eq!(
        BproofCertificate::issue(&tree, BproofIssueParams::default(), &[]),
        Err(BproofError::EmptySpanBatch)
    );
    assert_eq!(
        BproofCertificate::issue(
            &tree,
            BproofIssueParams::default(),
            &[BproofSpanInput {
                fact_id: base_ids[0],
                byte_start: 0,
                byte_len: 0,
                trust_tier: TRUST_TIER_L1_CORROBORATED,
            }],
        ),
        Err(BproofError::MissingSourceSpan(base_ids[0]))
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn issue_39_adversarial_fact_span_binding_non_target_page_audit_and_authenticated_policy() {
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();

    let f_page0 = "VaultEast.quorum >= 7";
    let pad = "PageFiller block separating 4096-byte Merkle leaves cleanly.\n".repeat(150);
    let f_page2 = "Vault-West standby quorum threshold is 3 nodes on 2026-12-01.";

    let mut source = String::with_capacity(20_000);
    source.push_str(f_page0);
    source.push('\n');
    source.push_str(&pad);
    let f2_start = source.len();
    source.push_str(f_page2);
    source.push('\n');
    source.push_str(&pad);

    let ids = ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[
            RawFact {
                statement: f_page0.to_string(),
                source_span: (0, f_page0.len()),
                aliases: vec![],
                title: None,
            },
            RawFact {
                statement: f_page2.to_string(),
                source_span: (f2_start, f2_start + f_page2.len()),
                aliases: vec![],
                title: None,
            },
        ],
        "quorum",
        20_790,
    );
    let bpack = Bpack::from_bytes(compile_to_bytes_with_source(
        &store,
        &index,
        &tok,
        &BuildOptions::default(),
        &source,
    ))
    .unwrap();
    let mut engine = OverlayEngine::from_bpack(bpack);
    engine.bind_proof_source(source.as_bytes()).unwrap();
    let src_bytes = source.as_bytes();
    let tree = BsrcMerkleTree::build(src_bytes);
    assert!(tree.num_pages() >= 4);

    let swapped_span_cert = BproofCertificate::issue(
        &tree,
        BproofIssueParams {
            manifest_gen: engine.manifest_generation(),
            as_of_day: 20_804,
            min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            ..BproofIssueParams::default()
        },
        &[BproofSpanInput {
            fact_id: ids[1],
            byte_start: 0,
            byte_len: f_page0.len(),
            trust_tier: TRUST_TIER_L1_CORROBORATED,
        }],
    )
    .unwrap();
    let engine_ctx = BproofVerifyContext {
        expected_merkle_root: Some(tree.root()),
        engine: Some(&engine),
        required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
        ..BproofVerifyContext::default()
    };
    let rep_swapped = verify_bproof_offline(&swapped_span_cert, src_bytes, &engine_ctx);
    assert!(!rep_swapped.valid);
    assert!(matches!(
        rep_swapped.reject_reason,
        Some(BproofRejectReason::FactSpanMismatch { fact_id, .. }) if fact_id == ids[1]
    ));

    let genuine_cert = BproofCertificate::issue_from_engine(
        &engine,
        &tree,
        BproofIssueParams {
            manifest_gen: engine.manifest_generation(),
            as_of_day: 20_804,
            conformal_alpha_q8: 12,
            min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            unsat_checked: true,
            ..BproofIssueParams::default()
        },
        &[(ids[0], TRUST_TIER_L1_CORROBORATED)],
    )
    .unwrap();
    let pinned_commit = genuine_cert.commitment_digest();

    let mut non_target_tampered = src_bytes.to_vec();
    let page3_off = BPROOF_PAGE_SIZE * 3 + 42;
    non_target_tampered[page3_off] ^= 0x01;
    let rep_non_target =
        verify_bproof_full_source(&genuine_cert, &non_target_tampered, &engine_ctx);
    assert!(!rep_non_target.valid);
    assert_eq!(
        rep_non_target.reject_reason,
        Some(BproofRejectReason::RootMismatch)
    );

    let page0_slice = &src_bytes[..BPROOF_PAGE_SIZE];
    let light_ctx = BproofVerifyContext {
        expected_merkle_root: Some(tree.root()),
        expected_commitment_digest: Some(pinned_commit),
        required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
        require_unsat_checked: true,
        max_conformal_alpha_q8: Some(20),
        expected_fact_spans: &[(ids[0], 0, f_page0.len() as u16)],
        ..BproofVerifyContext::default()
    };
    let rep_light = verify_bproof_excerpt_pages(&genuine_cert, &[(0, page0_slice)], &light_ctx);
    assert!(
        rep_light.valid,
        "light-client excerpt proof failed: {rep_light:?}"
    );

    let unauth_policy_ctx = BproofVerifyContext {
        expected_merkle_root: Some(tree.root()),
        require_unsat_checked: true,
        ..BproofVerifyContext::default()
    };
    let rep_unauth = verify_bproof_offline(&genuine_cert, src_bytes, &unauth_policy_ctx);
    assert!(!rep_unauth.valid);
    assert_eq!(
        rep_unauth.reject_reason,
        Some(BproofRejectReason::UnauthenticatedPolicyMetadata)
    );

    let forged_low_alpha = BproofCertificate::issue(
        &tree,
        BproofIssueParams {
            manifest_gen: engine.manifest_generation(),
            as_of_day: 20_804,
            conformal_alpha_q8: 2,
            min_trust_tier: TRUST_TIER_L0_UNTRUSTED,
            unsat_checked: true,
            ..BproofIssueParams::default()
        },
        &[BproofSpanInput {
            fact_id: ids[0],
            byte_start: 0,
            byte_len: f_page0.len(),
            trust_tier: TRUST_TIER_L0_UNTRUSTED,
        }],
    )
    .unwrap();
    let engine_alpha_ctx = BproofVerifyContext {
        engine: Some(&engine),
        max_conformal_alpha_q8: Some(25),
        ..BproofVerifyContext::default()
    };
    let rep_forged_alpha = verify_bproof_offline(&forged_low_alpha, src_bytes, &engine_alpha_ctx);
    assert!(!rep_forged_alpha.valid);
    assert!(matches!(
        rep_forged_alpha.reject_reason,
        Some(BproofRejectReason::ConformalAlphaExceeded {
            max_q8: 25,
            actual_q8: 64
        })
    ));
}

#[test]
fn issue_39_large_contiguous_multipage_span_verifies_in_linear_time() {
    let big_len = 512 * BPROOF_PAGE_SIZE;
    let big_source: Vec<u8> = (0..big_len).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
    let tree = BsrcMerkleTree::build(&big_source);
    assert_eq!(tree.num_pages(), 512);
    let span_proof = tree.prove_span(128, big_len - 256).unwrap();
    assert_eq!(span_proof.page_count, 512);
    assert!(span_proof.verify_against_source(&big_source, &tree.root()));
}

#[test]
fn issue_40_adversarial_rpc_bitemporal_spanless_symlink_empty_and_4096_cap_guards() {
    let tok = NaiveTokenizer;
    let base_dir = std::env::temp_dir().join(format!("sigma_rpc_adv_{}", std::process::id()));
    let outside_dir =
        std::env::temp_dir().join(format!("sigma_rpc_adv_ext_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_dir);
    let _ = std::fs::remove_dir_all(&outside_dir);
    std::fs::create_dir_all(&base_dir).unwrap();
    std::fs::create_dir_all(&outside_dir).unwrap();

    let stmt = "HeliosVault primary frequency is 440 Hz on 2026-12-10.";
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
            title: None,
        }],
        "acoustics",
        20_800,
    );
    let bpack_path = base_dir.join("pack.bpack");
    let bsrc_path = base_dir.join("pack.bsrc");
    let outside_secret = outside_dir.join("secret.bsrc");
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    BsrcStore::write(&bsrc_path, stmt).unwrap();
    BsrcStore::write(&outside_secret, "TOP_SECRET_OUTSIDE_WORKSPACE_PAYLOAD").unwrap();

    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();

    let appended = engine
        .upsert_fact(
            &tok,
            "Runtime appended fact with no .bsrc span.",
            "notes",
            None,
            Vec::new(),
            None,
        )
        .unwrap();
    let err_spanless = handle_sigma_rpc_method(
        &mut engine,
        &tok,
        "babelea_issue_proof",
        &parse_json(&format!(
            r#"{{"bsrc_path":"pack.bsrc","as_of_day":20804,"fact_ids":["{}"]}}"#,
            appended[0]
        ))
        .unwrap(),
    )
    .unwrap_err();
    assert!(
        err_spanless.contains("provenance span"),
        "unexpected error for spanless fact: {err_spanless}"
    );

    let err_past_id = handle_sigma_rpc_method(
        &mut engine,
        &tok,
        "babelea_issue_proof",
        &parse_json(&format!(
            r#"{{"bsrc_path":"pack.bsrc","as_of_day":20799,"fact_ids":["{}"]}}"#,
            ids[0]
        ))
        .unwrap(),
    )
    .unwrap_err();
    assert!(
        err_past_id.contains("bitemporal validity window"),
        "expected bitemporal rejection, got: {err_past_id}"
    );

    let err_past_query = handle_sigma_rpc_method(
        &mut engine,
        &tok,
        "babelea_issue_proof",
        &parse_json(
            r#"{"bsrc_path":"pack.bsrc","as_of_day":20799,"query":"HeliosVault frequency"}"#,
        )
        .unwrap(),
    )
    .unwrap_err();
    assert!(
        err_past_query.contains("as_of_day 20799"),
        "expected empty query window rejection, got: {err_past_query}"
    );

    let err_empty_target = handle_sigma_rpc_method(
        &mut engine,
        &tok,
        "babelea_issue_proof",
        &parse_json(r#"{"bsrc_path":"pack.bsrc","as_of_day":20804}"#).unwrap(),
    )
    .unwrap_err();
    assert!(err_empty_target.contains("missing proof target"));

    let valid_issue = handle_sigma_rpc_method(
        &mut engine,
        &tok,
        "babelea_issue_proof",
        &parse_json(&format!(
            r#"{{"bsrc_path":"pack.bsrc","out_proof_path":"valid.bproof","as_of_day":20804,"fact_ids":["{}"]}}"#,
            ids[0]
        ))
        .unwrap(),
    )
    .unwrap();
    let cert_hex = valid_issue
        .get("certificate_hex")
        .and_then(JsonVal::as_str)
        .unwrap()
        .to_string();

    let mut big_list: Vec<String> = (1..=MAX_RPC_PROOF_BATCH)
        .map(|i| format!("\"{}\"", (i as u64) + 9_000_000))
        .collect();
    big_list.push(format!("\"{}\"", ids[0]));
    let over_cap_json = parse_json(&format!(
        r#"{{"certificate_hex":"{cert_hex}","bsrc_path":"pack.bsrc","revoked_fact_ids":[{}]}}"#,
        big_list.join(",")
    ))
    .unwrap();
    let err_over_cap =
        handle_sigma_rpc_method(&mut engine, &tok, "babelea_verify_proof", &over_cap_json)
            .unwrap_err();
    assert!(
        err_over_cap.contains("exceeds maximum list size 4096"),
        "expected 4096 cap error, got: {err_over_cap}"
    );

    #[cfg(unix)]
    {
        std::fs::remove_file(&bsrc_path).unwrap();
        std::os::unix::fs::symlink(&outside_secret, &bsrc_path).unwrap();
        let err_default_symlink = handle_sigma_rpc_method(
            &mut engine,
            &tok,
            "babelea_issue_proof",
            &parse_json(&format!(
                r#"{{"as_of_day":20804,"fact_ids":["{}"]}}"#,
                ids[0]
            ))
            .unwrap(),
        )
        .unwrap_err();
        assert!(
            err_default_symlink.contains("symlink"),
            "expected default .bsrc symlink rejection, got: {err_default_symlink}"
        );
    }

    let _ = std::fs::remove_dir_all(&base_dir);
    let _ = std::fs::remove_dir_all(&outside_dir);
}
use babelea::serve::sigma_rpc::{handle_sigma_rpc_method, MAX_RPC_PROOF_BATCH};
