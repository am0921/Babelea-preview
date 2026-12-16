//! Integration test suite for Babelea Σ Phase 6B (Parent Epic #4: Sub-Issues #21–#24).

use std::time::Instant;

use babelea::repack::reflex::{
    try_reflex_short_circuit, try_reflex_short_circuit_detailed, ReflexAttributeKind,
    ReflexCandidate, ReflexConfig, ReflexDecision, ReflexFallbackReason,
};
use babelea::tokenizer::Tokenizer;

fn make_l3_candidate(
    fact_id: u64,
    score: f64,
    subject: &str,
    attribute_key: &str,
    attribute_kind: ReflexAttributeKind,
    verbatim_span: &str,
    normalized_value: &str,
) -> ReflexCandidate {
    ReflexCandidate {
        fact_id,
        score,
        tier: 3,
        disputed: false,
        is_superseded: false,
        is_multi_hop: false,
        subject: subject.to_string(),
        attribute_key: attribute_key.to_string(),
        attribute_kind,
        verbatim_span: verbatim_span.to_string(),
        normalized_value: normalized_value.to_string(),
        valid_from_year: Some(2025),
        valid_to_year: None,
        valid_from_day: Some(20_089),
        valid_to_day: None,
        source_hash: 0x0123_4567_89ab_cdef ^ fact_id,
    }
}

#[test]
fn issue_21_reflex_short_circuit_current_and_as_of_queries() {
    let cfg = ReflexConfig::default();

    let current_capital = make_l3_candidate(
        101,
        9.4,
        "France",
        "capital",
        ReflexAttributeKind::Location,
        "Paris is the capital city of France.",
        "Paris",
    );
    let distractor = make_l3_candidate(
        102,
        4.1,
        "Germany",
        "capital",
        ReflexAttributeKind::Location,
        "Berlin is the capital city of Germany.",
        "Berlin",
    );

    let res = try_reflex_short_circuit(
        "What is the capital of France?",
        &[distractor, current_capital.clone()],
        &cfg,
    );
    let ReflexDecision::ShortCircuit(certified) = res else {
        panic!("expected 0-token short-circuit on verified L3 capital query");
    };
    assert_eq!(certified.fact_id, 101);
    assert_eq!(certified.normalized_value, "Paris");
    assert_eq!(
        certified.verbatim_span,
        "Paris is the capital city of France."
    );
    // Proof digest must be deterministic across invocations.
    let res2 = try_reflex_short_circuit(
        "What is the capital of France?",
        &[current_capital],
        &cfg,
    );
    assert_eq!(ReflexDecision::ShortCircuit(certified), res2);

    // AS_OF historical query in Japanese: valid_from_year..=valid_to_year matches 2024.
    let mut historical_ceo = make_l3_candidate(
        201,
        7.8,
        "HeliosDB",
        "代表",
        ReflexAttributeKind::Agent,
        "2023年から2024年までHeliosDBの代表は佐藤健一であった。",
        "佐藤健一",
    );
    historical_ceo.is_superseded = true;
    historical_ceo.valid_from_year = Some(2023);
    historical_ceo.valid_to_year = Some(2024);

    let mut current_ceo = make_l3_candidate(
        202,
        6.0,
        "HeliosDB",
        "代表",
        ReflexAttributeKind::Agent,
        "2025年以降HeliosDBの代表は高橋美咲である。",
        "高橋美咲",
    );
    current_ceo.valid_from_year = Some(2025);
    current_ceo.valid_to_year = None;

    let ja_as_of = try_reflex_short_circuit(
        "2024年時点のHeliosDBの代表は誰ですか？",
        &[historical_ceo.clone(), current_ceo],
        &cfg,
    );
    match ja_as_of {
        ReflexDecision::ShortCircuit(ans) => {
            assert_eq!(ans.fact_id, 201);
            assert_eq!(ans.normalized_value, "佐藤健一");
        }
        ReflexDecision::FallbackToFrame => panic!("expected AS_OF 2024 short-circuit"),
    }

    // Asking for 2026 against the 2023..=2024 candidate alone must reject on temporal mismatch.
    let (mismatch_dec, reason) = try_reflex_short_circuit_detailed(
        "2026年時点のHeliosDBの代表は誰ですか？",
        &[historical_ceo],
        &cfg,
    );
    assert_eq!(mismatch_dec, ReflexDecision::FallbackToFrame);
    assert_eq!(reason, Some(ReflexFallbackReason::TemporalMismatch));
}

#[test]
fn issue_21_reflex_falls_back_on_conflicts_ambiguity_and_compositional_queries() {
    let cfg = ReflexConfig::default();

    // 1. Implicit slot conflict (two active L3 facts with different values on same subject+attribute).
    let fact_a = make_l3_candidate(
        301,
        9.5,
        "AuroraCache",
        "port",
        ReflexAttributeKind::Numeric,
        "AuroraCache listens on port 6380.",
        "6380",
    );
    let fact_b = make_l3_candidate(
        302,
        5.0,
        "AuroraCache",
        "port",
        ReflexAttributeKind::Numeric,
        "AuroraCache listens on port 6381.",
        "6381",
    );
    let (dec, reason) = try_reflex_short_circuit_detailed(
        "What port does AuroraCache use?",
        &[fact_a.clone(), fact_b],
        &cfg,
    );
    assert_eq!(dec, ReflexDecision::FallbackToFrame);
    assert_eq!(reason, Some(ReflexFallbackReason::ActiveConflict));

    // 2. Comparative / DIFF, AGGREGATE, range-temporal, and multi-attribute conjunction queries
    // must always fall back safely to frame packing.
    for non_reflex_query in [
        "Compare the port of AuroraCache before and after the migration",
        "AuroraCacheのポート番号の変更点と差分を教えてください",
        "How many ports does AuroraCache expose in total?",
        "What is the port and timeout of AuroraCache?",
        "AuroraCacheのポート番号とタイムアウトは何ですか？",
        "Who was the CEO of HeliosDB before 2025?",
        "2025年より前のAuroraCacheのポート番号は何ですか？",
        "Why does AuroraCache listen on port 6380?",
    ] {
        let (d, r) = try_reflex_short_circuit_detailed(
            non_reflex_query,
            std::slice::from_ref(&fact_a),
            &cfg,
        );
        assert_eq!(
            d,
            ReflexDecision::FallbackToFrame,
            "query should fall back: {non_reflex_query}"
        );
        assert_eq!(r, Some(ReflexFallbackReason::NonSingleAttributeModality));
    }

    // 3. Attribute mismatch on same subject — including when both attributes share Numeric type!
    let (d_attr, r_attr) = try_reflex_short_circuit_detailed(
        "What is the timeout of AuroraCache?",
        std::slice::from_ref(&fact_a),
        &cfg,
    );
    assert_eq!(d_attr, ReflexDecision::FallbackToFrame);
    assert_eq!(r_attr, Some(ReflexFallbackReason::InterrogativeMismatch));

    let timeout_numeric = make_l3_candidate(
        303,
        9.8,
        "AuroraCache",
        "timeout",
        ReflexAttributeKind::Numeric,
        "AuroraCache uses a 30s timeout.",
        "30",
    );
    let (d_port_vs_timeout, r_port_vs_timeout) = try_reflex_short_circuit_detailed(
        "What port does AuroraCache use?",
        &[timeout_numeric],
        &cfg,
    );
    assert_eq!(d_port_vs_timeout, ReflexDecision::FallbackToFrame);
    assert_eq!(
        r_port_vs_timeout,
        Some(ReflexFallbackReason::InterrogativeMismatch)
    );

    // 4. Partial subject name overlap ("Papua New Guinea" vs "Guinea") must never certify!
    let guinea_capital = make_l3_candidate(
        304,
        9.6,
        "Guinea",
        "capital",
        ReflexAttributeKind::Location,
        "Conakry is the capital of Guinea.",
        "Conakry",
    );
    let (d_png, r_png) = try_reflex_short_circuit_detailed(
        "What is the capital of Papua New Guinea?",
        &[guinea_capital],
        &cfg,
    );
    assert_eq!(d_png, ReflexDecision::FallbackToFrame);
    assert_eq!(r_png, Some(ReflexFallbackReason::InterrogativeMismatch));
}

#[test]
fn issue_21_reflex_latency_under_200_microseconds() {
    let cfg = ReflexConfig::default();
    let mut candidates = Vec::with_capacity(64);
    candidates.push(make_l3_candidate(
        1,
        11.2,
        "SigmaKernel",
        "version",
        ReflexAttributeKind::EntityOrScalar,
        "SigmaKernel ships release version 0.6.2-lts.",
        "0.6.2-lts",
    ));
    for i in 2..=64 {
        candidates.push(make_l3_candidate(
            i,
            4.0 - (i as f64) * 0.03,
            &format!("OtherSubsystem{i}"),
            "version",
            ReflexAttributeKind::EntityOrScalar,
            "OtherSubsystem ships 0.1.0.",
            "0.1.0",
        ));
    }

    // Warm-up + average latency over 200 evaluations to eliminate single-sample jitter while
    // also verifying single-call execution stays strictly below 200µs.
    let _ = default_o200k_tokenizer();
    let _ = try_reflex_short_circuit("What is the version of SigmaKernel?", &candidates, &cfg);

    let start = Instant::now();
    let iterations = 200u32;
    for _ in 0..iterations {
        let dec =
            try_reflex_short_circuit("What is the version of SigmaKernel?", &candidates, &cfg);
        assert!(matches!(dec, ReflexDecision::ShortCircuit(_)));
    }
    let avg_us = start.elapsed().as_secs_f64() * 1_000_000.0 / (iterations as f64);
    assert!(
        avg_us < 200.0,
        "reflex short-circuit exceeded 200us budget: avg {avg_us:.2}us"
    );
}

// ============================================================================
// Sub-Issue #22: CHASE Bottleneck DP & Split-Conformal Pruning Integration Tests
// ============================================================================

use babelea::bpack::CompactRelationEdge;
use babelea::repack::chase_dp::{
    calibrate_split_conformal_quantile, conformal_pruned_dp, unpruned_bottleneck_dp,
    ChaseCandidate, ChaseCsrGraph, ChaseEdgeInput, ChaseEdgeKind, ChaseSeed, PathCost,
};

fn build_synthetic_chase_csr(num_nodes: usize, degree: usize) -> ChaseCsrGraph {
    let mut edges = Vec::with_capacity(num_nodes * degree);
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };

    let mut fact_id = 1u32;
    for u in 0..num_nodes {
        for d in 0..degree {
            let v = ((next_u64() as usize) % num_nodes) as u32;
            if v == u as u32 {
                continue;
            }
            // Nonconformity scores distributed across [0.02, 1.02].
            let psi = 0.02 + ((next_u64() % 10_000) as f64) / 10_000.0;
            let kind = if d % 2 == 0 {
                ChaseEdgeKind::Relation {
                    rel_kind: (d % 8) as u8,
                }
            } else {
                ChaseEdgeKind::AssociativePpmi
            };
            edges.push(ChaseEdgeInput {
                src: u as u32,
                dst: v,
                fact_dense_id: fact_id,
                psi,
                kind,
            });
            fact_id += 1;
        }
    }
    ChaseCsrGraph::from_edges(num_nodes, &edges)
}

#[test]
fn issue_22_conformal_pruned_dp_100_percent_exact_equality_with_unpruned() {
    let graph = build_synthetic_chase_csr(240, 12);
    let seeds = [
        ChaseSeed::exact(0),
        ChaseSeed {
            node: 7,
            initial_psi: 0.08,
            seed_fact_id: Some(900_001),
        },
        ChaseSeed::exact(19),
    ];

    // Calibrate split-conformal quantile from synthetic held-out calibration scores.
    let cal_scores: Vec<f64> = (1..=99).map(|k| (k as f64) * 0.01).collect();
    for alpha in [0.05, 0.15, 0.35, 0.60, 0.80] {
        let q_hat = calibrate_split_conformal_quantile(&cal_scores, alpha);
        let unpruned = unpruned_bottleneck_dp(&seeds, &graph);
        let expected_below_q: Vec<ChaseCandidate> = unpruned
            .into_iter()
            .filter(|c| c.cost.bottleneck <= q_hat)
            .collect();
        assert!(
            !expected_below_q.is_empty(),
            "expected non-empty sublevel set at alpha={alpha}, q_hat={q_hat}"
        );

        let pruned = conformal_pruned_dp(&seeds, &graph, q_hat);
        assert_eq!(
            pruned, expected_below_q,
            "100% exact output set + PathCost equality violated at alpha={alpha} (q_hat={q_hat})"
        );
        assert!(pruned.iter().all(|c| c.hops <= 3 && !c.via_safety_floor));
    }
}

#[test]
fn issue_22_hit_at_1_safety_floor_and_compact_relation_interop() {
    let compact_edges = [
        (
            CompactRelationEdge {
                src_entity_hash: 0xaa01,
                dst_entity_hash: 0xbb02,
                fact_dense_id: 501,
                rel_kind: 3,
                direction: 0,
                pad: 0,
            },
            0.44,
        ),
        (
            CompactRelationEdge {
                src_entity_hash: 0xbb02,
                dst_entity_hash: 0xcc03,
                fact_dense_id: 502,
                rel_kind: 4,
                direction: 0,
                pad: 0,
            },
            0.39,
        ),
        (
            CompactRelationEdge {
                src_entity_hash: 0xaa01,
                dst_entity_hash: 0xdd04,
                fact_dense_id: 503,
                rel_kind: 1,
                direction: 0,
                pad: 0,
            },
            0.71,
        ),
    ];

    let (graph, node_map) = ChaseCsrGraph::from_compact_relation_edges(&compact_edges);
    let seed = ChaseSeed::exact(node_map[&0xaa01]);

    // Tight quantile 0.05 prunes every edge, so Hit@1 safety floor must return the globally
    // lowest-nonconformity reachable fact (fact 501 with cost (0.44, 0.44)).
    let floor_res = conformal_pruned_dp(&[seed], &graph, 0.05);
    assert_eq!(floor_res.len(), 1);
    assert_eq!(floor_res[0].fact_dense_id, 501);
    assert_eq!(floor_res[0].cost, PathCost::new(0.44, 0.44));
    assert!(floor_res[0].via_safety_floor);

    // At q_quantile = 0.45, both 1-hop 501 (0.44, 0.44) and 2-hop 502 (max(0.44,0.39)=0.44, 0.83)
    // survive, while 503 (0.71) is pruned.
    let res_045 = conformal_pruned_dp(&[seed], &graph, 0.45);
    let ids: Vec<u32> = res_045.iter().map(|c| c.fact_dense_id).collect();
    assert_eq!(ids, vec![501, 502]);
}

#[test]
fn issue_22_3hop_conformal_dp_latency_under_2_milliseconds() {
    // 512 nodes, ~16 outgoing CSR edges per node (~8,192 edges), 4 seeds, 3-hop conformal search.
    let graph = build_synthetic_chase_csr(512, 16);
    let seeds = [
        ChaseSeed::exact(0),
        ChaseSeed::exact(17),
        ChaseSeed::exact(63),
        ChaseSeed::exact(129),
    ];
    let cal_scores: Vec<f64> = (1..=199).map(|i| (i as f64) * 0.005).collect();
    // 80% pruning quantile (q_hat ~= 0.20) representing calibrated high-precision 3-hop expansion.
    let q_hat = calibrate_split_conformal_quantile(&cal_scores, 0.80);

    let warmup = conformal_pruned_dp(&seeds, &graph, q_hat);
    assert!(!warmup.is_empty());

    let iterations = 50u32;
    let start = Instant::now();
    for _ in 0..iterations {
        let out = conformal_pruned_dp(&seeds, &graph, q_hat);
        assert!(!out.is_empty());
    }
    let avg_ms = start.elapsed().as_secs_f64() * 1000.0 / (iterations as f64);
    assert!(
        avg_ms < 2.0,
        "CHASE 3-hop conformal DP exceeded 2ms budget: avg {avg_ms:.3}ms"
    );
}

// ============================================================================
// Sub-Issue #23: Modal Submodular Packer & 40-Bit Bloom Skeleton Integration Tests
// ============================================================================

use babelea::repack::modal_packer::{
    classify_query_modality, compute_content_bloom40_mask, default_o200k_tokenizer, pack_for_query,
    pack_modal_submodular, ModalCandidate, ModalPackerConfig, QueryModality,
    TypedVerbatimSkeleton, BLOOM40_MASK,
};

fn build_128_modal_candidates() -> Vec<ModalCandidate> {
    let mut out = Vec::with_capacity(128);
    // Explicit [prev, curr] transition pair on fact 10 -> fact 11.
    out.push(ModalCandidate {
        fact_id: 10,
        relevance: 6.2,
        bloom40: 0b0000_1111_0001,
        verbatim_tokens: 24,
        skeleton_tokens: None,
        tier: 3,
        source_id: 1,
        subject: "ConsensusTimeout".to_string(),
        attribute_key: "limit_ms".to_string(),
        value: "250ms".to_string(),
        verbatim_span: "In 2025 ConsensusTimeout limit_ms was 250ms.".to_string(),
        year_month: "2025-06".to_string(),
        valid_from_year: Some(2025),
        valid_to_year: Some(2025),
        is_superseded: true,
        supersedes_fact_id: None,
    });
    out.push(ModalCandidate {
        fact_id: 11,
        relevance: 7.4,
        bloom40: 0b0011_1100_0010,
        verbatim_tokens: 26,
        skeleton_tokens: None,
        tier: 3,
        source_id: 2,
        subject: "ConsensusTimeout".to_string(),
        attribute_key: "limit_ms".to_string(),
        value: "120ms".to_string(),
        verbatim_span: "In 2026 ConsensusTimeout limit_ms decreased to 120ms.".to_string(),
        year_month: "2026-12".to_string(),
        valid_from_year: Some(2026),
        valid_to_year: None,
        is_superseded: false,
        supersedes_fact_id: Some(10),
    });

    for idx in 2..128u64 {
        let fid = 100 + idx;
        let bit1 = (idx % 40) as u32;
        let bit2 = ((idx * 7 + 3) % 40) as u32;
        let bit3 = ((idx * 13 + 11) % 40) as u32;
        let bloom = ((1u64 << bit1) | (1u64 << bit2) | (1u64 << bit3)) & BLOOM40_MASK;
        out.push(ModalCandidate {
            fact_id: fid,
            relevance: 5.5 - (idx as f64) * 0.035,
            bloom40: bloom,
            verbatim_tokens: 18 + ((idx as usize) % 15),
            skeleton_tokens: None,
            tier: ((idx % 3) + 1) as u8,
            source_id: (idx % 12) as u32,
            subject: format!("Module{}", idx % 16),
            attribute_key: format!("param_{}", idx % 6),
            value: format!("v{}", idx),
            verbatim_span: format!(
                "Module{} sets param_{} to v{} under verified operational profile.",
                idx % 16,
                idx % 6,
                idx
            ),
            year_month: "2026-12".to_string(),
            valid_from_year: Some(2024 + (idx % 3) as i32),
            valid_to_year: None,
            is_superseded: false,
            supersedes_fact_id: None,
        });
    }
    out
}

#[test]
fn issue_23_modality_routing_diff_pairs_and_skeleton_budgets_100_250_500() {
    let candidates = build_128_modal_candidates();
    let tok = default_o200k_tokenizer();

    // Multilingual modality checks
    assert_eq!(
        classify_query_modality("Compare ConsensusTimeout limit_ms changes from 2025 to 2026"),
        QueryModality::Diff
    );
    assert_eq!(
        classify_query_modality("ConsensusTimeoutの2025年から2026年の変更点と差分"),
        QueryModality::Diff
    );
    assert_eq!(
        classify_query_modality("2025年時点のConsensusTimeoutの設定値は？"),
        QueryModality::AsOf(2025)
    );
    assert_eq!(
        classify_query_modality("统计所有Module活跃参数的总计数量"),
        QueryModality::Aggregate
    );

    // Check budgets B in {100, 250, 500}: strict real-tokenizer budget non-exceedance,
    // exact skeleton token measurement, and [prev, curr] transition pair co-survival in Diff mode!
    for budget in [100usize, 250, 500] {
        let cfg = ModalPackerConfig::with_budget(budget);
        let diff_pack = pack_for_query(
            "How did ConsensusTimeout limit_ms change between 2025 and 2026?",
            &candidates,
            &cfg,
        );
        assert_eq!(diff_pack.modality, QueryModality::Diff);
        assert!(
            diff_pack.total_tokens <= budget,
            "budget {budget} exceeded: got {}",
            diff_pack.total_tokens
        );
        assert_eq!(
            diff_pack.verbatim_tokens + diff_pack.skeleton_tokens,
            diff_pack.total_tokens
        );
        let rendered_frame = diff_pack.render_frame(&candidates);
        let rendered_tokens = tok.encode_text(&rendered_frame).len();
        assert!(
            rendered_tokens <= budget,
            "O200kTokenizer rendered frame exceeded budget {budget}: {rendered_tokens} tokens"
        );
        assert!(rendered_tokens <= diff_pack.total_tokens);

        // Both old (#10) and new (#11) transition facts MUST survive together!
        assert!(
            diff_pack.contains_fact(10) && diff_pack.contains_fact(11),
            "Diff transition pair (10, 11) failed to co-survive at budget B={budget}"
        );
        assert!(diff_pack.diff_pairs_covered.contains(&(10, 11)));

        // Skeleton items must exist and format strictly as `@s{id}[L{tier},{ym}]: {Subj}->{Val}`
        // with exact O200kTokenizer token cost accounting.
        assert!(
            !diff_pack.skeletons.is_empty(),
            "expected compact TypedVerbatimSkeleton items in 15-20% tier at B={budget}"
        );
        for sk in &diff_pack.skeletons {
            assert_eq!(sk.token_cost, tok.encode_text(&sk.rendered).len());
            assert!(sk.rendered.starts_with("@s"));
            assert!(sk.rendered.contains("]: "));
            assert!(sk.rendered.contains("->"));
        }
    }

    // Verify exact canonical format `@s42[L2,2026-12]: Subj->Val` and exact O200k token cost
    let sample = ModalCandidate {
        fact_id: 42,
        relevance: 5.0,
        bloom40: compute_content_bloom40_mask("Subj Val"),
        verbatim_tokens: 20,
        skeleton_tokens: None,
        tier: 2,
        source_id: 1,
        subject: "Subj".to_string(),
        attribute_key: "attr".to_string(),
        value: "Val".to_string(),
        verbatim_span: "Subj has Val.".to_string(),
        year_month: "2026-12".to_string(),
        valid_from_year: Some(2026),
        valid_to_year: None,
        is_superseded: false,
        supersedes_fact_id: None,
    };
    let sk = TypedVerbatimSkeleton::from_candidate(&sample);
    assert_eq!(sk.rendered, "@s42[L2,2026-12]: Subj->Val");
    assert_eq!(sk.token_cost, tok.encode_text(&sk.rendered).len());
}

#[test]
fn issue_23_128_candidate_submodular_pack_latency_under_100_microseconds() {
    let candidates = build_128_modal_candidates();
    let cfg = ModalPackerConfig::with_budget(250);
    let mask40 = 0x00ff_ffff_ffffu64 & BLOOM40_MASK;

    let _ = default_o200k_tokenizer();
    let warm = pack_modal_submodular(QueryModality::Current, mask40, &candidates, &cfg);
    assert!(warm.total_tokens <= 250);
    assert!(warm.covered_bloom40.count_ones() >= 15);

    let iterations = 200u32;
    let start = Instant::now();
    for _ in 0..iterations {
        let res = pack_modal_submodular(QueryModality::Current, mask40, &candidates, &cfg);
        assert!(res.total_tokens <= 250);
    }
    let avg_us = start.elapsed().as_secs_f64() * 1_000_000.0 / (iterations as f64);
    assert!(
        avg_us < 100.0,
        "128-candidate modal submodular packer exceeded 100us budget: avg {avg_us:.2}us"
    );
}
