//! Phase 7B Integration & Acceptance Suite (Epic #6: Sub-Issues #29, #30, #31, #32).

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{write_bpack, Bpack, BuildOptions};
use babelea::index::Index;
use babelea::ingest::ingest;
use babelea::serialize::draft_tree::{
    build_continuation_draft_tree, build_continuation_draft_tree_into, ContinuationDraftTree,
    DraftTreeArena, DraftTreeConfig, MAX_DRAFT_BRANCH, MAX_DRAFT_DEPTH,
};
use babelea::store::Store;
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
use std::sync::OnceLock;
use std::time::Instant;

fn shared_o200k() -> &'static O200kTokenizer {
    static TOK: OnceLock<O200kTokenizer> = OnceLock::new();
    TOK.get_or_init(O200kTokenizer::new)
}

fn temp_bpack_path(tag: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "babelea_sigma7b_{}_{}.bpack",
        std::process::id(),
        tag
    ));
    p
}

#[test]
fn issue29_draft_tree_sub_10us_latency_and_mean_accepted_length_ge_4() {
    let tok = shared_o200k();
    let evidence_corpus = [
        "Specification arXiv:2311.08252 defines Retrieval-Based Speculative Decoding without auxiliary weights.",
        "According to arXiv:2411.10666, SAM-Decoding constructs suffix-automaton continuation trees.",
        "Function GroundedDecodingDfa::compute_allowed_vocab_bitmask populates 25,000 bytes in under 15 microseconds.",
        "Method Bpack::fact_tokens_into reads packed u24 TokenArena blocks with zero heap allocation.",
        "Production cluster parameter max_connections = 4096 with p99_timeout_ms = 250 and SLA = 99.95%.",
        "Cryptographic verification requires SHA-256 page digests over 4096-byte aligned .bsrc blocks.",
        "Policy header FrameStatus::PrevSupersededBy deterministic resolution eliminates revision drift.",
        "Text verifier SubClaimRepair enforces SCOPE_NEGATED polarity and L0Unverified provenance tags.",
    ];

    let encoded_facts: Vec<Vec<u32>> = evidence_corpus
        .iter()
        .map(|s| tok.encode_text(s))
        .collect();
    let arena = DraftTreeArena::from_token_slices(&encoded_facts);
    let cfg = DraftTreeConfig::default()
        .with_max_depth(MAX_DRAFT_DEPTH)
        .with_max_branch(MAX_DRAFT_BRANCH);

    let eval_cases = [
        (
            "As shown in According to arXiv:",
            "According to arXiv:2411.10666, SAM-Decoding constructs suffix-automaton continuation trees.",
            "According to arXiv:",
        ),
        (
            "We invoke Function GroundedDecodingDfa::",
            "Function GroundedDecodingDfa::compute_allowed_vocab_bitmask populates 25,000 bytes in under 15 microseconds.",
            "Function GroundedDecodingDfa::",
        ),
        (
            "Zero-copy reader uses Method Bpack::",
            "Method Bpack::fact_tokens_into reads packed u24 TokenArena blocks with zero heap allocation.",
            "Method Bpack::",
        ),
        (
            "Configured limit: Production cluster parameter max_connections",
            "Production cluster parameter max_connections = 4096 with p99_timeout_ms = 250 and SLA = 99.95%.",
            "Production cluster parameter max_connections",
        ),
        (
            "Integrity check: Cryptographic verification requires SHA-256",
            "Cryptographic verification requires SHA-256 page digests over 4096-byte aligned .bsrc blocks.",
            "Cryptographic verification requires SHA-256",
        ),
        (
            "Serializer emits Policy header FrameStatus::",
            "Policy header FrameStatus::PrevSupersededBy deterministic resolution eliminates revision drift.",
            "Policy header FrameStatus::",
        ),
    ];

    let mut total_accepted = 0usize;
    let mut reusable_tree = ContinuationDraftTree::empty();

    for (gen_prefix_str, full_evidence_str, anchor_str) in &eval_cases {
        let gen_prefix = tok.encode_text(gen_prefix_str);
        let full_toks = tok.encode_text(full_evidence_str);
        let anchor_toks = tok.encode_text(anchor_str);
        assert!(
            full_toks.starts_with(&anchor_toks),
            "anchor tokenization mismatch for {anchor_str}"
        );
        let oracle_continuation = &full_toks[anchor_toks.len()..];

        build_continuation_draft_tree_into(&arena, &gen_prefix, &cfg, &mut reusable_tree);
        assert!(!reusable_tree.is_empty());
        assert!(
            (2..=8).contains(&reusable_tree.matched_suffix_len()),
            "matched suffix len out of 2..=8: {}",
            reusable_tree.matched_suffix_len()
        );

        let accepted = reusable_tree.verify_greedy_continuation(oracle_continuation);
        assert!(
            accepted >= 4,
            "expected >= 4 accepted tokens on {anchor_str}, got {accepted}"
        );
        total_accepted += accepted;
    }

    let mean_accepted = total_accepted as f64 / eval_cases.len() as f64;
    assert!(
        mean_accepted >= 4.0,
        "mean accepted draft length must be >= 4.0, got {mean_accepted:.2}"
    );

    let bench_prefix = tok.encode_text("Hot loop probe: Function GroundedDecodingDfa::");
    for _ in 0..32 {
        build_continuation_draft_tree_into(&arena, &bench_prefix, &cfg, &mut reusable_tree);
    }
    let iters = 2_000usize;
    let t0 = Instant::now();
    let mut checksum = 0usize;
    for _ in 0..iters {
        build_continuation_draft_tree_into(&arena, &bench_prefix, &cfg, &mut reusable_tree);
        checksum = checksum.wrapping_add(reusable_tree.len());
    }
    let avg_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);
    assert!(checksum > 0);
    assert!(
        avg_us < 10.0,
        "draft tree build exceeded 10µs budget: {avg_us:.3}µs"
    );
}

#[test]
fn issue29_draft_tree_bpack_u24_arena_and_boundary_invariants() {
    let tok = shared_o200k();
    let mut store = Store::new();
    let mut index = Index::new();

    let f1 = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        "Protocol alpha uses TLS_AES_256_GCM_SHA384 cipher suite on port 8443.",
        "spec",
        20_500,
    )[0];
    let f2 = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        "Protocol beta uses CHACHA20_POLY1305_SHA256 cipher suite on port 9443.",
        "spec",
        20_501,
    )[0];
    assert_ne!(f1, f2);

    let path = temp_bpack_path("issue29");
    write_bpack(&path, &store, &index, tok, &BuildOptions::default()).expect("write .bpack v2");
    let bpack = Bpack::open(&path).expect("open .bpack v2");
    let _ = std::fs::remove_file(&path);
    assert!(
        bpack.is_u24_arena(),
        ".bpack v2 should default to u24 TokenArena"
    );

    let dense_ids: Vec<u32> = (0..bpack.num_facts()).collect();
    let arena = DraftTreeArena::from_bpack(&bpack, &dense_ids);
    assert_eq!(arena.num_facts(), 2);

    let cfg = DraftTreeConfig::default().with_max_depth(16).with_max_branch(3);
    let prefix_multi = tok.encode_text("cipher suite on port");
    let tree = build_continuation_draft_tree(&arena, &prefix_multi, &cfg);
    assert!(!tree.is_empty());

    let mut child_counts = std::collections::HashMap::<i16, usize>::new();
    for (idx, node) in tree.nodes().iter().enumerate() {
        assert!(node.parent < idx as i16, "non-topological parent index");
        assert!((1..=16).contains(&node.depth));
        *child_counts.entry(node.parent).or_insert(0) += 1;

        let mask = tree.attention_ancestor_mask(idx);
        assert_ne!(
            mask & (1u128 << idx),
            0,
            "self bit must be set in causal mask"
        );
        assert_eq!(
            mask.count_ones() as u8,
            node.depth,
            "ancestor bit count must equal node depth"
        );
    }
    for (&parent, &cnt) in &child_counts {
        assert!(
            cnt <= 3,
            "parent {parent} exceeded max_branch=3 with {cnt} children"
        );
    }

    for tail in ["on port 8443.", "on port 9443."] {
        let end_toks = tok.encode_text(tail);
        let end_tree = build_continuation_draft_tree(&arena, &end_toks, &cfg);
        assert!(
            end_tree.is_empty(),
            "continuation must not cross sentinel after {tail}"
        );
    }
}

#[test]
fn issue29_adversarial_collision_branch_starvation_and_max_nodes_support() {
    let mut arena = DraftTreeArena::new();
    arena.push_fact_tokens(&[5, 8, 10, 20, 42, 43]);
    arena.push_fact_tokens(&[7, 10, 20, 30, 31]);
    for x in 0..180u32 {
        arena.push_fact_tokens(&[10, 20, 1000 + x]);
        arena.push_fact_tokens(&[9, 10, 20, 2000 + x]);
    }

    let cfg3 = DraftTreeConfig::default().with_suffix_window(3, 8);
    let tree3 = build_continuation_draft_tree(&arena, &[99, 7, 10, 20], &cfg3);
    assert_eq!(tree3.matched_suffix_len(), 3);
    assert_eq!(tree3.nodes()[0].token, 30);

    let tree4 = build_continuation_draft_tree(&arena, &[5, 8, 10, 20], &cfg3);
    assert_eq!(tree4.matched_suffix_len(), 4);
    assert_eq!(tree4.nodes()[0].token, 42);

    arena.clear();
    arena.push_fact_tokens(&[10, 20, 40, 41]);
    for x in 0..40u32 {
        arena.push_fact_tokens(&[10, 20, 30, 500 + (x % 12)]);
    }
    let tree_branch = build_continuation_draft_tree(
        &arena,
        &[10, 20],
        &DraftTreeConfig::default().with_max_branch(4),
    );
    let roots: Vec<_> = tree_branch
        .children_of(-1)
        .map(|(_, n)| (n.token, n.support_count))
        .collect();
    assert_eq!(roots, vec![(30, 40), (40, 1)]);

    let tree_capped = build_continuation_draft_tree(
        &arena,
        &[10, 20],
        &DraftTreeConfig::default().with_max_nodes(1).with_max_branch(4),
    );
    assert_eq!(tree_capped.len(), 1);
    assert_eq!(tree_capped.nodes()[0].token, 30);
    assert_eq!(tree_capped.nodes()[0].support_count, 40);
}

// ============================================================================
// Sub-Issue #30: 25,000-Byte VocabBitmask200k & Sub-15µs GroundedDecodingDfa
// ============================================================================

#[test]
fn issue30_vocab_bitmask_dfa_sub_15us_and_zero_ungrounded_emissions() {
    use babelea::serialize::dfa_mask::{
        DfaState, GroundedDecodingDfa, GroundedSpanInput, VocabBitmask200k, VOCAB_200K_BYTES,
        VOCAB_200K_SIZE, VOCAB_200K_WORDS,
    };

    assert_eq!(VOCAB_200K_WORDS, 3_125);
    assert_eq!(VOCAB_200K_SIZE, 200_000);
    assert_eq!(std::mem::size_of::<VocabBitmask200k>(), VOCAB_200K_BYTES);

    let tok = shared_o200k();
    let s0 = "Kernel struct VocabBitmask200k enforces max_connections = 4096 with 99.95% uptime on 2026-12-16.";
    let s1 = "Engine GroundedDecodingDfa validates TLS_AES_256_GCM_SHA384 within 15µs budget.";

    let spans = vec![
        GroundedSpanInput::new("#s0", tok.encode_text(s0), s0),
        GroundedSpanInput::new("#s1", tok.encode_text(s1), s1),
    ];
    let dfa = GroundedDecodingDfa::build(tok, &spans);
    let mut mask = VocabBitmask200k::new_empty();

    // 1) FreeProse allows ordinary vocab tokens while blocking the pack delimiter (199_999).
    dfa.compute_allowed_vocab_bitmask(DfaState::FreeProse, &[], &mut mask);
    assert_eq!(mask.count_allowed(), VOCAB_200K_SIZE - 1);
    assert!(!mask.is_allowed(tok.delimiter()));

    // 2) SpanTagCitation: 0.0% ungrounded span IDs across `#s2`..`#s60`.
    let cite_ctx = tok.encode_text("Evidence");
    assert!(dfa.accepts_token_sequence(
        DfaState::SpanTagCitation,
        &cite_ctx,
        &tok.encode_text(" [#s0]")
    ));
    assert!(dfa.accepts_token_sequence(
        DfaState::SpanTagCitation,
        &cite_ctx,
        &tok.encode_text(" [#s1]")
    ));
    let mut ungrounded_span_hits = 0usize;
    for bad_id in 2..=60 {
        let bad_seq = tok.encode_text(&format!(" [#s{bad_id}]"));
        if dfa.accepts_token_sequence(DfaState::SpanTagCitation, &cite_ctx, &bad_seq) {
            ungrounded_span_hits += 1;
        }
    }
    assert_eq!(
        ungrounded_span_hits, 0,
        "expected 0.0% ungrounded span IDs, got {ungrounded_span_hits}"
    );

    // Corrupted citation prefix `[#s99` must fail closed (0 allowed tokens).
    let corrupt_cite = tok.encode_text("Evidence [#s99");
    dfa.compute_allowed_vocab_bitmask(DfaState::SpanTagCitation, &corrupt_cite, &mut mask);
    assert_eq!(mask.count_allowed(), 0);

    // 3) GroundedNumericOrIdentifier: 100% of grounded literals accepted, 0.0% of ungrounded literals accepted.
    let slot_ctx = tok.encode_text("The value is");
    for grounded in [
        " VocabBitmask200k",
        " GroundedDecodingDfa",
        " TLS_AES_256_GCM_SHA384",
        " max_connections",
        " 4096",
        " 99.95%",
        " 2026-12-16",
        " 15µs",
    ] {
        assert!(
            dfa.accepts_token_sequence(
                DfaState::GroundedNumericOrIdentifier,
                &slot_ctx,
                &tok.encode_text(grounded)
            ),
            "grounded literal {grounded:?} must be accepted"
        );
    }

    let mut ungrounded_lit_hits = 0usize;
    for ungrounded in [
        " 4097",
        " 8192",
        " 999",
        " 31337",
        " 56",
        " 00k",
        " 99.99%",
        " 2026-12-17",
        " 50µs",
        " VocabBitmask999k",
        " QuantumFluxEngine",
        " AES_128_CBC_MD5",
    ] {
        if dfa.accepts_token_sequence(
            DfaState::GroundedNumericOrIdentifier,
            &slot_ctx,
            &tok.encode_text(ungrounded),
        ) {
            ungrounded_lit_hits += 1;
        }
    }
    assert_eq!(
        ungrounded_lit_hits, 0,
        "expected 0.0% ungrounded numbers/identifiers, got {ungrounded_lit_hits}"
    );

    // 4) VerbatimQuote: step-by-step exact contiguous BPE quote verification.
    let mut quote_ctx = tok.encode_text("The spec states \"");
    let quote_target = tok.encode_text("enforces max_connections = 4096");
    for &qt in &quote_target {
        dfa.compute_allowed_vocab_bitmask(DfaState::VerbatimQuote, &quote_ctx, &mut mask);
        assert!(
            mask.is_allowed(qt),
            "verbatim quote token {qt} must be allowed"
        );
        let hallucinated = tok.encode_text(" banana")[0];
        assert!(!mask.is_allowed(hallucinated));
        quote_ctx.push(qt);
    }

    // 5) Latency benchmark: average across all 4 states must be < 15µs.
    let p_cite = tok.encode_text("Ref [#s");
    let p_num = tok.encode_text("Value =");
    let p_quote = tok.encode_text("Quote \"enforces max_connections");
    for _ in 0..32 {
        dfa.compute_allowed_vocab_bitmask(DfaState::SpanTagCitation, &p_cite, &mut mask);
        dfa.compute_allowed_vocab_bitmask(
            DfaState::GroundedNumericOrIdentifier,
            &p_num,
            &mut mask,
        );
        dfa.compute_allowed_vocab_bitmask(DfaState::VerbatimQuote, &p_quote, &mut mask);
        dfa.compute_allowed_vocab_bitmask(DfaState::FreeProse, &p_num, &mut mask);
    }
    let rounds = 500usize; // 500 * 4 = 2,000 mask computations
    let t0 = Instant::now();
    let mut guard = 0u64;
    for _ in 0..rounds {
        dfa.compute_allowed_vocab_bitmask(DfaState::SpanTagCitation, &p_cite, &mut mask);
        guard ^= mask.words[0];
        dfa.compute_allowed_vocab_bitmask(
            DfaState::GroundedNumericOrIdentifier,
            &p_num,
            &mut mask,
        );
        guard ^= mask.words[1];
        dfa.compute_allowed_vocab_bitmask(DfaState::VerbatimQuote, &p_quote, &mut mask);
        guard ^= mask.words[2];
        dfa.compute_allowed_vocab_bitmask(DfaState::FreeProse, &p_num, &mut mask);
        guard ^= mask.words[3];
    }
    let avg_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / ((rounds * 4) as f64);
    assert_ne!(guard, u64::MAX - 12345);
    assert!(
        avg_us < 15.0,
        "compute_allowed_vocab_bitmask exceeded 15µs budget: {avg_us:.3}µs"
    );
}

#[test]
fn issue30_dfa_builds_directly_from_bpack_u24_token_arena() {
    use babelea::serialize::dfa_mask::{DfaState, GroundedDecodingDfa, VocabBitmask200k};

    let tok = shared_o200k();
    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        "Cipher CHACHA20_POLY1305_SHA256 listens on port 9443.",
        "net",
        20_600,
    );

    let path = temp_bpack_path("issue30");
    write_bpack(&path, &store, &index, tok, &BuildOptions::default()).expect("write bpack");
    let bpack = Bpack::open(&path).expect("open bpack");
    let _ = std::fs::remove_file(&path);

    let dfa = GroundedDecodingDfa::from_bpack(tok, &bpack, &[0]);
    assert!(dfa.contains_span_id("#s0"));
    assert!(!dfa.contains_span_id("#s1"));
    assert!(dfa.is_number_grounded_in_span("#s0", "9443"));
    assert!(dfa.is_identifier_grounded_in_span("#s0", "CHACHA20_POLY1305_SHA256"));

    let prefix = tok.encode_text("Port is ");
    let mut mask = VocabBitmask200k::new_empty();
    dfa.compute_allowed_vocab_bitmask(DfaState::GroundedNumericOrIdentifier, &prefix, &mut mask);
    assert!(mask.is_allowed(tok.encode_text("9443")[0]));
    assert!(!mask.is_allowed(tok.encode_text("8080")[0]));
    assert!(dfa.accepts_token_sequence(
        DfaState::GroundedNumericOrIdentifier,
        &tok.encode_text("Port is"),
        &tok.encode_text(" 9443")
    ));
    assert!(!dfa.accepts_token_sequence(
        DfaState::GroundedNumericOrIdentifier,
        &tok.encode_text("Port is"),
        &tok.encode_text(" 8080")
    ));
}

// Sub-Issue #31: Policy-Separated EvidenceFrame & <= 12% Metadata Overhead
// ============================================================================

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

    let frame = EvidenceFrame::resolve(vec![
        v1, v2, v3, l0_rumor, unsat_a, unsat_b, l2_ret, l3_ret,
    ]);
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
fn issue30_adversarial_splicing_quotes_and_signed_numbers() {
    use babelea::serialize::dfa_mask::{DfaState, GroundedDecodingDfa, GroundedSpanInput};

    let tok = shared_o200k();
    let s0 = "Code A is 123456 and Code B is 456789 with offset -5 degrees.";
    let s1 = "Cats are really fond of milk";
    let s2 = "Dogs are really fond of milk and cheese.";
    let s3 = "The quick brown fox jumps over every obstacle cleanly.";
    let spans = vec![
        GroundedSpanInput::new("#s0", tok.encode_text(s0), s0),
        GroundedSpanInput::new("#s1", tok.encode_text(s1), s1),
        GroundedSpanInput::new("#s2", tok.encode_text(s2), s2),
        GroundedSpanInput::new("#s3", tok.encode_text(s3), s3),
    ];
    let dfa = GroundedDecodingDfa::build(tok, &spans);

    // 1) Never splice `123456` + `456789` into `123456789`, and preserve unary minus `-5` (blocking `5`).
    let ctx = tok.encode_text("Result:");
    assert!(dfa.accepts_token_sequence(
        DfaState::GroundedNumericOrIdentifier,
        &ctx,
        &tok.encode_text(" 123456")
    ));
    assert!(!dfa.accepts_token_sequence(
        DfaState::GroundedNumericOrIdentifier,
        &ctx,
        &tok.encode_text(" 123456789")
    ));
    assert!(dfa.accepts_token_sequence(
        DfaState::GroundedNumericOrIdentifier,
        &ctx,
        &tok.encode_text(" -5")
    ));
    assert!(!dfa.accepts_token_sequence(
        DfaState::GroundedNumericOrIdentifier,
        &ctx,
        &tok.encode_text(" 5")
    ));

    // 2) Never cross-splice quotes across #s1 and #s2, allow closing quote at end of span,
    //    and continue mid-sentence space-stripped quotes past 3 words.
    let qctx = tok.encode_text("Quote: \"");
    assert!(dfa.accepts_token_sequence(
        DfaState::VerbatimQuote,
        &qctx,
        &tok.encode_text("Cats are really fond of milk\"")
    ));
    assert!(!dfa.accepts_token_sequence(
        DfaState::VerbatimQuote,
        &qctx,
        &tok.encode_text("Cats are really fond of milk and cheese")
    ));
    assert!(dfa.accepts_token_sequence(
        DfaState::VerbatimQuote,
        &qctx,
        &tok.encode_text("quick brown fox jumps over every obstacle cleanly.\"")
    ));
}


#[test]
fn issue31_adversarial_temporal_exceptions_coalescing_signed_and_tied_winners() {
    use babelea::pack::Pack;
    use babelea::resolve::days_from_civil;
    use babelea::serialize::dfa_mask::{DfaState, GroundedDecodingDfa};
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
    let hist_frame =
        EvidenceFrame::from_store_pack_as_of(&store, &pack, tok, None, Some(day_2026));
    assert_eq!(hist_frame.entry_by_num(0).unwrap().status, FrameStatus::Active);
    assert_eq!(
        hist_frame.entry_by_num(1).unwrap().status,
        FrameStatus::PrevSupersededBy(0)
    );

    // 2) Coalesced short spans maintain 1-to-1 emitted_span_ids and DFA spans (`#s0` covers both 8443 and 9443, `#s1` absent).
    let short_frame = EvidenceFrame::resolve(vec![
        EvidenceCandidate::new(0, tok.encode_text("Port is 8443."), "Port is 8443."),
        EvidenceCandidate::new(1, tok.encode_text("Port is 9443."), "Port is 9443."),
    ]);
    let ser = serialize_evidence_frame(&short_frame, tok, 120);
    assert_eq!(ser.emitted_span_ids, vec!["#s0".to_string()]);
    let ser_dfa = GroundedDecodingDfa::build(tok, &ser.to_dfa_spans());
    assert!(ser_dfa.contains_span_id("#s0"));
    assert!(!ser_dfa.contains_span_id("#s1"));
    assert!(ser_dfa.is_number_grounded_in_span("#s0", "8443"));
    assert!(ser_dfa.is_number_grounded_in_span("#s0", "9443"));
    assert!(!ser_dfa.accepts_token_sequence(
        DfaState::SpanTagCitation,
        &tok.encode_text("Ref"),
        &tok.encode_text(" [#s1]")
    ));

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
    assert_eq!(mixed.entry_by_num(0).unwrap().status, FrameStatus::UnsatConflict(1));
    assert_eq!(mixed.entry_by_num(1).unwrap().status, FrameStatus::UnsatConflict(0));
    assert_eq!(
        mixed.entry_by_num(2).unwrap().status,
        FrameStatus::PrevSupersededBy(3)
    );
    assert_eq!(mixed.entry_by_num(3).unwrap().status, FrameStatus::Active);
    assert_eq!(mixed.entry_by_num(4).unwrap().status, FrameStatus::Active);
}
