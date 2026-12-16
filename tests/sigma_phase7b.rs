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

    // Measure average tree build latency across 2,000 iterations (< 10µs acceptance gate).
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

    // Topological ordering, depth <= 16, branching <= 3, and valid causal ancestor masks.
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

    // Verify end-of-fact sentinel isolation on both facts regardless of hash sort order.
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
    // 1) >128 2-gram & 3-gram collisions must not starve an earlier 4-token or 3-token match.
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

    // 2) Arena clear() reuse + >32 repeated continuations must not starve distinct root branches,
    //    and max_nodes cutoff must still accumulate exact support_count on existing prefix nodes.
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
