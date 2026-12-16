use babelea::atomize::SentenceAtomizer;
use babelea::index::Index;
use babelea::ingest::ingest;
use babelea::store::Store;
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
use std::sync::OnceLock;
use std::time::Instant;

fn shared_o200k() -> &'static O200kTokenizer {
    static TOK: OnceLock<O200kTokenizer> = OnceLock::new();
    TOK.get_or_init(O200kTokenizer::new)
}

#[test]
fn issue31_evidence_frame_resolves_serial_timestamp_trust_and_unsat_conflicts() {
    use babelea::serialize::evidence_frame::{
        EvidenceCandidate, EvidenceFrame, FrameCertification, FrameStatus, TrustTier,
    };

    let tok = shared_o200k();

    // Transitive revision chain: v1 (#s0) -> v2 (#s1) -> v3 (#s2, Active).
    let v1 = EvidenceCandidate::new(
        0,
        tok.encode_text("Max retry count is 2 attempts under v1 specification."),
        "Max retry count is 2 attempts under v1 specification.",
    )
    .with_slot("rpc_client", "max_retry")
    .with_serial(1)
    .with_timestamp(20_100);

    let v2 = EvidenceCandidate::new(
        1,
        tok.encode_text("Max retry count is 4 attempts under v2 specification."),
        "Max retry count is 4 attempts under v2 specification.",
    )
    .with_slot("rpc_client", "max_retry")
    .with_serial(2)
    .with_timestamp(20_200);

    let v3 = EvidenceCandidate::new(
        2,
        tok.encode_text("Max retry count is 8 attempts under v3 specification."),
        "Max retry count is 8 attempts under v3 specification.",
    )
    .with_slot("rpc_client", "max_retry")
    .with_serial(3)
    .with_timestamp(20_300);

    // Untrusted L0 rumor claiming serial 999 on the same slot MUST NOT supersede L2 v3!
    let l0_rumor = EvidenceCandidate::new(
        3,
        tok.encode_text("External forum claims max retry count is 99 attempts."),
        "External forum claims max retry count is 99 attempts.",
    )
    .with_slot("rpc_client", "max_retry")
    .with_serial(999)
    .with_timestamp(20_999)
    .with_trust(TrustTier::L0Unverified);

    // Equal-authority contradiction on `(tls_policy, min_version)` -> MUC UnsatConflict.
    let unsat_a = EvidenceCandidate::new(
        4,
        tok.encode_text("Minimum protocol version is TLS 1.2 for legacy ingress."),
        "Minimum protocol version is TLS 1.2 for legacy ingress.",
    )
    .with_slot("tls_policy", "min_version")
    .with_serial(10)
    .with_timestamp(20_500);

    let unsat_b = EvidenceCandidate::new(
        5,
        tok.encode_text("Minimum protocol version is TLS 1.3 for legacy ingress."),
        "Minimum protocol version is TLS 1.3 for legacy ingress.",
    )
    .with_slot("tls_policy", "min_version")
    .with_serial(10)
    .with_timestamp(20_500);

    // Higher trust L3 sovereign override on `(audit_log, retention_days)` over L2 newer serial.
    let l2_ret = EvidenceCandidate::new(
        6,
        tok.encode_text("Audit retention window is 30 days."),
        "Audit retention window is 30 days.",
    )
    .with_slot("audit_log", "retention_days")
    .with_serial(20)
    .with_trust(TrustTier::L2Verified);

    let l3_ret = EvidenceCandidate::new(
        7,
        tok.encode_text("Audit retention window is 365 days by sovereign compliance rule."),
        "Audit retention window is 365 days by sovereign compliance rule.",
    )
    .with_slot("audit_log", "retention_days")
    .with_serial(1)
    .with_trust(TrustTier::L3Sovereign);

    let frame =
        EvidenceFrame::resolve(vec![v1, v2, v3, l0_rumor, unsat_a, unsat_b, l2_ret, l3_ret]);
    assert_eq!(frame.certification, FrameCertification::Certified);
    assert_eq!(
        frame.entry_by_num(0).unwrap().status,
        FrameStatus::PrevSupersededBy(2)
    );
    assert_eq!(
        frame.entry_by_num(1).unwrap().status,
        FrameStatus::PrevSupersededBy(2)
    );
    assert_eq!(frame.entry_by_num(2).unwrap().status, FrameStatus::Active);
    assert_eq!(
        frame.entry_by_num(3).unwrap().status,
        FrameStatus::L0Unverified
    );
    assert_eq!(
        frame.entry_by_num(4).unwrap().status,
        FrameStatus::UnsatConflict(5)
    );
    assert_eq!(
        frame.entry_by_num(5).unwrap().status,
        FrameStatus::UnsatConflict(4)
    );
    assert_eq!(
        frame.entry_by_num(6).unwrap().status,
        FrameStatus::PrevSupersededBy(7)
    );
    assert_eq!(frame.entry_by_num(7).unwrap().status, FrameStatus::Active);
}

#[test]
fn issue31_serialize_evidence_frame_enforces_le_12_percent_overhead_and_zero_token_passthrough() {
    use babelea::pack::Pack;
    use babelea::serialize::evidence_frame::{
        serialize_evidence_frame, EvidenceCandidate, EvidenceFrame, NoCertifiedEvidence,
        MAX_METADATA_OVERHEAD_RATIO,
    };

    let tok = shared_o200k();

    // Build realistic technical specification candidates (mix of short & medium spans)
    // and test every budget across 100..=500 tokens.
    let texts = [
        "Cluster coordinator maintains quorum heartbeat every 250 milliseconds across three availability zones in Tokyo region with automatic leader lease renewal and deterministic fencing tokens.",
        "Storage engine maps 64-byte aligned FactMetaV2 headers and packed 24-bit TokenArena slices directly from read-only POSIX virtual memory pages without intermediate heap copies.",
        "Speculative continuation drafter indexes 2-token bigrams in a 4096-slot L1 hash table to assemble depth-16 candidate token trees under 10 microseconds per decoding step.",
        "Constrained vocabulary bitmask automaton precomputes 25,000-byte o200k_base masks guaranteeing zero ungrounded span tags, numeric literals, or code identifiers.",
        "Sub-claim verifier inspects every generated clause for numeric fidelity, identifier grounding, SCOPE_NEGATED polarity consistency, and L0 provenance annotations under 500 microseconds.",
        "Short active fact one on port 8443.",
        "Short active fact two on port 9443.",
        "Short active fact three with timeout 150ms.",
    ];

    let candidates: Vec<EvidenceCandidate> = texts
        .iter()
        .enumerate()
        .map(|(i, &t)| EvidenceCandidate::new(i as u32, tok.encode_text(t), t))
        .collect();
    let frame = EvidenceFrame::resolve(candidates);

    for budget in [100usize, 150, 250, 350, 500] {
        let ser = serialize_evidence_frame(&frame, tok, budget);
        assert!(ser.total_tokens() > 0);
        assert!(
            ser.total_tokens() <= budget,
            "serialized tokens {} exceeded budget {budget}",
            ser.total_tokens()
        );
        assert!(
            ser.metadata_overhead_ratio() <= MAX_METADATA_OVERHEAD_RATIO,
            "metadata token overhead {:.4} exceeded 12% at budget {budget} (meta={}, total={})",
            ser.metadata_overhead_ratio(),
            ser.metadata_tokens,
            ser.total_tokens()
        );
        assert!(
            ser.budget_metadata_ratio() <= MAX_METADATA_OVERHEAD_RATIO,
            "budget metadata ratio {:.4} exceeded 12% at budget {budget}",
            ser.budget_metadata_ratio()
        );
    }

    // Verify clean 0-token NoCertifiedEvidence passthrough on ungrounded / gated queries.
    let mut store = Store::new();
    let mut index = Index::new();
    let fid = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        "Babelea runs in Tokyo.",
        "doc",
        20_500,
    )[0];
    let pack = Pack {
        facts: vec![fid],
        total_tokens: 8,
    };
    // Interrogative price trap ("What is the monthly price of Babelea?") against non-monetary fact -> NoCertifiedEvidence!
    let gated_frame = EvidenceFrame::from_store_pack(
        &store,
        &pack,
        tok,
        Some("What is the monthly price of Babelea?"),
    );
    assert_eq!(gated_frame.certification, NoCertifiedEvidence);
    let gated_ser = serialize_evidence_frame(&gated_frame, tok, 200);
    assert_eq!(gated_ser.certification, NoCertifiedEvidence);
    assert_eq!(gated_ser.total_tokens(), 0);
    assert!(gated_ser.tokens.is_empty());
}

#[test]
fn issue31_adversarial_temporal_exceptions_coalescing_signed_and_tied_winners() {
    use babelea::pack::Pack;
    use babelea::resolve::days_from_civil;
    use babelea::serialize::evidence_frame::{
        serialize_evidence_frame, EvidenceCandidate, EvidenceFrame, FrameStatus,
    };

    let tok = shared_o200k();

    // 1) Bounded historical exception (1942..1944 Algiers) must never supersede permanent rule (1789..open Paris) in 2026.
    let mut store = Store::new();
    let mut index = Index::new();
    let day_2026 = days_from_civil(2026, 12, 16);
    let paris = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        "The capital of France is Paris (from 1789-10-05).",
        "atlas",
        day_2026,
    )[0];
    let algiers = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        "The capital of France is Algiers (from 1942 to 1944).",
        "atlas",
        day_2026,
    )[0];
    let pack = Pack {
        facts: vec![paris, algiers],
        total_tokens: 36,
    };
    let hist_frame = EvidenceFrame::from_store_pack_as_of(&store, &pack, tok, None, Some(day_2026));
    assert_eq!(
        hist_frame.entry_by_num(0).unwrap().status,
        FrameStatus::Active
    );
    assert_eq!(
        hist_frame.entry_by_num(1).unwrap().status,
        FrameStatus::PrevSupersededBy(0)
    );

    // 2) Coalesced short spans maintain 1-to-1 emitted_span_ids and lexicon spans (`#s0` covers both 8443 and 9443, `#s1` absent).
    let short_frame = EvidenceFrame::resolve(vec![
        EvidenceCandidate::new(0, tok.encode_text("Port is 8443."), "Port is 8443."),
        EvidenceCandidate::new(1, tok.encode_text("Port is 9443."), "Port is 9443."),
    ]);
    let ser = serialize_evidence_frame(&short_frame, tok, 120);
    assert_eq!(ser.emitted_span_ids, vec!["#s0".to_string()]);
    let ser_lexicon = SpanLexicon::build(tok, &ser.grounded_spans());
    assert!(ser_lexicon.contains_span_id("#s0"));
    assert!(!ser_lexicon.contains_span_id("#s1"));
    assert!(ser_lexicon.is_number_grounded_in_span("#s0", "8443"));
    assert!(ser_lexicon.is_number_grounded_in_span("#s0", "9443"));

    // 3) Signed value conflict (`-5` vs `5` -> UnsatConflict) & tied latest agreement retires stale value.
    let mixed = EvidenceFrame::resolve(vec![
        EvidenceCandidate::new(0, tok.encode_text("Offset is -5."), "Offset is -5.")
            .with_slot("pll", "offset")
            .with_serial(1),
        EvidenceCandidate::new(1, tok.encode_text("Offset is 5."), "Offset is 5.")
            .with_slot("pll", "offset")
            .with_serial(1),
        EvidenceCandidate::new(2, tok.encode_text("Timeout is 100ms."), "Timeout is 100ms.")
            .with_slot("gw", "timeout")
            .with_serial(1),
        EvidenceCandidate::new(3, tok.encode_text("Timeout is 250ms."), "Timeout is 250ms.")
            .with_slot("gw", "timeout")
            .with_serial(2),
        EvidenceCandidate::new(4, tok.encode_text("Timeout is 250ms."), "Timeout is 250ms.")
            .with_slot("gw", "timeout")
            .with_serial(2),
    ]);
    assert_eq!(
        mixed.entry_by_num(0).unwrap().status,
        FrameStatus::UnsatConflict(1)
    );
    assert_eq!(
        mixed.entry_by_num(1).unwrap().status,
        FrameStatus::UnsatConflict(0)
    );
    assert_eq!(
        mixed.entry_by_num(2).unwrap().status,
        FrameStatus::PrevSupersededBy(3)
    );
    assert_eq!(mixed.entry_by_num(3).unwrap().status, FrameStatus::Active);
    assert_eq!(mixed.entry_by_num(4).unwrap().status, FrameStatus::Active);
}

// ============================================================================
// Sub-Issue #32: Sub-500µs Text-Mode SubClaimRepair (EN + JA 4-Class Grounding)
// ============================================================================

#[test]
fn issue32_subclaim_repair_100_percent_detection_bilingual_and_sub_500us_latency() {
    use babelea::serialize::evidence_frame::{EvidenceCandidate, EvidenceFrame, TrustTier};
    use babelea::serialize::subclaim_repair::{
        ClauseDisposition, RepairMode, SubClaimRepair, SubClaimViolation, L0_UNVERIFIED_PREFIX,
    };

    let tok = shared_o200k();

    let s0_old = "Timeout limit is 100ms in v1.";
    let s1_active = "Struct VocabBitmask200k computes SHA-256 masks in 15µs on 2026-12-16.";
    let s2_neg_en = "External outbound sockets are never permitted inside SpanLexicon.";
    let s3_neg_ja = "外部ネットワーク接続は本番環境では利用不可です。";
    let s4_l0_ja = "外部ブログによれば推論速度が2.3倍に向上します。";
    let s5_unsat_a = "Port is 8080.";
    let s6_unsat_b = "Port is 9090.";

    let frame = EvidenceFrame::resolve(vec![
        EvidenceCandidate::new(0, tok.encode_text(s0_old), s0_old)
            .with_slot("engine", "timeout")
            .with_serial(1),
        EvidenceCandidate::new(1, tok.encode_text(s1_active), s1_active)
            .with_slot("engine", "bitmask")
            .with_serial(2),
        EvidenceCandidate::new(2, tok.encode_text(s2_neg_en), s2_neg_en).with_negated(true),
        EvidenceCandidate::new(3, tok.encode_text(s3_neg_ja), s3_neg_ja).with_negated(true),
        EvidenceCandidate::new(4, tok.encode_text(s4_l0_ja), s4_l0_ja)
            .with_trust(TrustTier::L0Unverified),
        EvidenceCandidate::new(5, tok.encode_text(s5_unsat_a), s5_unsat_a)
            .with_slot("engine", "port")
            .with_serial(1),
        EvidenceCandidate::new(6, tok.encode_text(s6_unsat_b), s6_unsat_b)
            .with_slot("engine", "port")
            .with_serial(1),
        EvidenceCandidate::new(
            7,
            tok.encode_text("Timeout limit is 250ms in v2."),
            "Timeout limit is 250ms in v2.",
        )
        .with_slot("engine", "timeout")
        .with_serial(2),
    ]);

    let lexicon = SubClaimRepair::build_lexicon_for_frame(tok, &frame);
    let repairer = SubClaimRepair::new(&frame, &lexicon);

    // Multi-clause bilingual draft mixing valid clauses with all 4 required violation types + stale/UNSAT citations:
    // Clause 0 (VALID): exact numeric/date/identifier match on #s1 -> Preserved!
    // Clause 1 (VIOLATION 1 - Numeric/Unit drift `50ms` vs `15µs`): coordinated after `, ` -> Replaced with #s1 .bsrc!
    // Clause 2 (VIOLATION 2 - Ungrounded CamelCase/Model identifier `QuantumMask9000` / `SHA-512`) -> Replaced with #s1 .bsrc!
    // Clause 3 (VIOLATION 3a - EN Negation polarity drop: omits `never`/`not` on negated #s2) -> Replaced with #s2 .bsrc!
    // Clause 4 (VIOLATION 3b - JA Negation polarity drop: omits `不可`/`ない` on negated #s3) -> Replaced with #s3 .bsrc!
    // Clause 5 (VIOLATION 4 - Missing `[未検証外部情報]` prefix on L0 #s4) -> PrefixedL0!
    // Clause 6 (VALID L0 - Already carries `[未検証外部情報]` on #s4) -> Preserved!
    // Clause 7 (UNSAT conflict citation #s5) -> Pruned!
    // Clause 8 (Stale superseded citation #s0 -> upgraded to active winner #s7 .bsrc!) -> Replaced!
    let draft = concat!(
        "Struct VocabBitmask200k computes SHA-256 masks in 15µs on 2026-12-16 [#s1], ",
        "and latency reaches 77ms [#s1]. ",
        "Struct QuantumMask9000 computes SHA-512 masks in 15µs [#s1]. ",
        "External outbound sockets are permitted inside SpanLexicon [#s2]. ",
        "外部ネットワーク接続は本番環境で利用可能です [#s3]。",
        "外部ブログによれば推論速度が2.3倍に向上します [#s4]。",
        "[未検証外部情報] 外部ブログによれば推論速度が2.3倍に向上します [#s4]。",
        "Port is 8080 [#s5]. ",
        "Timeout limit is 100ms in v1 [#s0]."
    );

    let report = repairer.verify_and_repair(draft);
    assert_eq!(report.clauses.len(), 9, "got clauses: {:?}", report.clauses);

    // Verify exact per-clause violation types and dispositions (100% detection across all 4 classes).
    assert_eq!(report.clauses[0].disposition, ClauseDisposition::Preserved);
    assert!(report.clauses[1]
        .violations
        .iter()
        .any(|v| matches!(v, SubClaimViolation::UngroundedNumericOrUnit { .. })));
    assert_eq!(
        report.clauses[1].disposition,
        ClauseDisposition::ReplacedWithVerbatim
    );

    assert!(report.clauses[2]
        .violations
        .iter()
        .any(|v| matches!(v, SubClaimViolation::UngroundedIdentifier { .. })));
    assert_eq!(
        report.clauses[2].disposition,
        ClauseDisposition::ReplacedWithVerbatim
    );

    assert!(report.clauses[3]
        .violations
        .iter()
        .any(|v| matches!(v, SubClaimViolation::NegationPolarityMismatch { .. })));
    assert!(report.clauses[4]
        .violations
        .iter()
        .any(|v| matches!(v, SubClaimViolation::NegationPolarityMismatch { .. })));

    assert!(report.clauses[5]
        .violations
        .iter()
        .any(|v| matches!(v, SubClaimViolation::MissingL0UnverifiedPrefix { .. })));
    assert_eq!(report.clauses[5].disposition, ClauseDisposition::PrefixedL0);

    assert_eq!(report.clauses[6].disposition, ClauseDisposition::Preserved);
    assert_eq!(report.clauses[7].disposition, ClauseDisposition::Pruned);
    assert_eq!(
        report.clauses[8].disposition,
        ClauseDisposition::ReplacedWithVerbatim
    );

    // Repaired text must contain zero ungrounded drifts, contain exact .bsrc excerpts, and be idempotent.
    assert!(!report.repaired_text.contains("77ms"));
    assert!(!report.repaired_text.contains("QuantumMask9000"));
    assert!(!report.repaired_text.contains("SHA-512"));
    assert!(!report.repaired_text.contains("8080"));
    assert!(!report.repaired_text.contains("100ms"));
    assert!(report.repaired_text.contains(s2_neg_en));
    assert!(report.repaired_text.contains(s3_neg_ja));
    assert!(report
        .repaired_text
        .contains("Timeout limit is 250ms in v2."));
    assert!(report.repaired_text.contains(L0_UNVERIFIED_PREFIX));

    let recheck = repairer.verify_and_repair(&report.repaired_text);
    assert!(
        recheck.is_clean(),
        "repaired output must have 0 remaining violations, got: {:?}",
        recheck.clauses
    );

    // Verify PruneOnly mode selectively drops corrupted clauses while preserving valid ones.
    let pruner = SubClaimRepair::new(&frame, &lexicon).with_mode(RepairMode::PruneOnly);
    let pruned_rep = pruner.verify_and_repair(draft);
    assert_eq!(pruned_rep.preserved_count, 2);
    assert_eq!(pruned_rep.prefixed_l0_count, 1);
    assert_eq!(pruned_rep.pruned_count, 6);

    // Latency gate: full bilingual response verification + repair must execute in < 500µs.
    for _ in 0..16 {
        let _ = repairer.verify_and_repair(draft);
    }
    let iters = 500usize;
    let t0 = Instant::now();
    let mut total_len = 0usize;
    for _ in 0..iters {
        let r = repairer.verify_and_repair(draft);
        total_len = total_len.wrapping_add(r.repaired_text.len());
    }
    let avg_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);
    assert!(total_len > 0);
    assert!(
        avg_us < 500.0,
        "SubClaimRepair exceeded 500µs budget: {avg_us:.2}µs"
    );
}

#[test]
fn issue32_adversarial_parentheticals_signed_coupled_polarity_and_uncited_l0() {
    use babelea::serialize::evidence_frame::{EvidenceCandidate, EvidenceFrame, TrustTier};
    use babelea::serialize::subclaim_repair::{
        ClauseDisposition, SubClaimRepair, SubClaimViolation, L0_UNVERIFIED_PREFIX,
    };

    let tok = shared_o200k();

    let c0 = EvidenceCandidate::new(
        0,
        tok.encode_text("Outbound connections are not allowed on port 8443."),
        "Outbound connections are not allowed on port 8443.",
    )
    .with_negated(true);
    let c1 = EvidenceCandidate::new(
        1,
        tok.encode_text("Outbound connections are allowed on port 443."),
        "Outbound connections are allowed on port 443.",
    );
    let c2 = EvidenceCandidate::new(
        2,
        tok.encode_text("The minimum temperature is -20 degrees."),
        "The minimum temperature is -20 degrees.",
    );
    let c3 = EvidenceCandidate::new(
        3,
        tok.encode_text("The timeout is 250ms."),
        "The timeout is 250ms.",
    );
    let c4 = EvidenceCandidate::new(
        4,
        tok.encode_text("The benchmark reports 2.1x speedup."),
        "The benchmark reports 2.1x speedup.",
    )
    .with_trust(TrustTier::L0Unverified);

    let frame = EvidenceFrame::resolve(vec![c0, c1, c2, c3, c4]);
    let lexicon = SubClaimRepair::build_lexicon_for_frame(tok, &frame);
    let repairer = SubClaimRepair::new(&frame, &lexicon);

    // Combine all 4 PR #72 adversarial cases in one multi-clause response:
    // 1) Mixed parenthetical `(999ms [#s3])` -> UngroundedNumericOrUnit("999ms") -> Replaced!
    // 2) Opposite sign `20 degrees [#s2]` vs `-20 degrees` -> UngroundedNumericOrUnit("20") -> Replaced!
    // 3) Multi-citation polarity masking `allowed on port 8443 [#s0, #s1]` -> NegationPolarityMismatch("#s0") -> Replaced!
    // 4) Uncited L0 claim `The benchmark reports 2.1x speedup.` -> MissingL0UnverifiedPrefix("#s4") -> PrefixedL0!
    // 5) Valid mixed parenthetical `(250ms [#s3])` -> Preserved!
    let draft = concat!(
        "The timeout (999ms [#s3]) is configurable. ",
        "The minimum temperature is 20 degrees [#s2]. ",
        "Outbound connections are allowed on port 8443 [#s0, #s1]. ",
        "The benchmark reports 2.1x speedup. ",
        "The timeout (250ms [#s3]) is verified."
    );

    let report = repairer.verify_and_repair(draft);
    assert_eq!(report.clauses.len(), 5, "clauses: {:?}", report.clauses);

    assert!(report.clauses[0]
        .violations
        .iter()
        .any(|v| matches!(v, SubClaimViolation::UngroundedNumericOrUnit { literal } if literal == "999ms")));
    assert_eq!(
        report.clauses[0].disposition,
        ClauseDisposition::ReplacedWithVerbatim
    );

    assert!(report.clauses[1].violations.iter().any(
        |v| matches!(v, SubClaimViolation::UngroundedNumericOrUnit { literal } if literal == "20")
    ));
    assert_eq!(
        report.clauses[1].disposition,
        ClauseDisposition::ReplacedWithVerbatim
    );

    assert!(report.clauses[2].violations.iter().any(|v| matches!(
        v,
        SubClaimViolation::NegationPolarityMismatch { span_id, expected_negated: true, found_negated: false }
            if span_id == "#s0"
    )));
    assert_eq!(
        report.clauses[2].disposition,
        ClauseDisposition::ReplacedWithVerbatim
    );

    assert!(report.clauses[3]
        .violations
        .iter()
        .any(|v| matches!(v, SubClaimViolation::MissingL0UnverifiedPrefix { span_id } if span_id == "#s4")));
    assert_eq!(report.clauses[3].disposition, ClauseDisposition::PrefixedL0);

    assert_eq!(report.clauses[4].disposition, ClauseDisposition::Preserved);

    assert!(!report.repaired_text.contains("999ms"));
    assert!(report.repaired_text.contains("-20 degrees"));
    assert!(report.repaired_text.contains("not allowed on port 8443"));
    assert!(report.repaired_text.contains(&format!(
        "{L0_UNVERIFIED_PREFIX} The benchmark reports 2.1x speedup [#s4]."
    )));

    let idempotent = repairer.verify_and_repair(&report.repaired_text);
    assert!(
        idempotent.is_clean(),
        "expected clean second pass, got {:?}",
        idempotent.clauses
    );
}
use babelea::serialize::span_lexicon::SpanLexicon;
