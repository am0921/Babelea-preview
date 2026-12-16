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
