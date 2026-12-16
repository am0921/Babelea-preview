//! Integration test suite for Babelea Σ Phase 6B (Parent Epic #4: Sub-Issues #21–#24).

use std::time::Instant;

use babelea::repack::reflex::{
    try_reflex_short_circuit, try_reflex_short_circuit_detailed, ReflexAttributeKind,
    ReflexCandidate, ReflexConfig, ReflexDecision, ReflexFallbackReason,
};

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
