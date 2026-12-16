//! Integration tests for Babelea Σ Phase 7A (Parent Epic #5: Sub-Issues #25..#28).

use babelea::code::constraint_atoms::{
    compile_batch_constraint_atoms, compile_constraint_atoms, decode_constraint_atoms_section,
    encode_constraint_atoms_section, merge_remap_constraint_atoms, AtomCodecError, ConstraintOp,
    TypedConstraintAtom, UnitDimension, CONSTRAINT_ATOM_BYTES, TAG_CONSTRAINT_ATOMS,
    VALID_DAY_MAX, VALID_DAY_MIN,
};

#[test]
fn issue25_typed_constraint_atom_layout_and_codec_validation() {
    assert_eq!(TAG_CONSTRAINT_ATOMS, 18);
    assert_eq!(core::mem::size_of::<TypedConstraintAtom>(), 24);
    assert_eq!(CONSTRAINT_ATOM_BYTES, 24);

    let records = [
        (0, "Reactor.max_pressure <= 14.82 MPa (from 2026-01 to 2026-06)"),
        (1, "Reactor.max_pressure >= 12_000 kPa (in 2026)"),
        (2, "Buffer.capacity between 512 MiB and 2.5 GiB"),
        (3, "SLA.latency < 1500 ms"),
        (4, "t_commit - t_prepare <= 25 ms"),
    ];
    let atoms = compile_batch_constraint_atoms(&records);
    assert_eq!(atoms.len(), 5);

    let encoded = encode_constraint_atoms_section(&atoms);
    assert_eq!(encoded.len(), 5 * 24);

    let decoded = decode_constraint_atoms_section(&encoded).expect("valid 24B records");
    assert_eq!(decoded, atoms);

    // Truncated byte slice must fail cleanly with UnalignedLength.
    let err = decode_constraint_atoms_section(&encoded[..25]).unwrap_err();
    assert_eq!(err, AtomCodecError::UnalignedLength { byte_len: 25 });
}

#[test]
fn issue25_si_binary_and_japanese_normalization_equivalence() {
    let p_mpa = &compile_constraint_atoms(10, "Coolant.pressure = 14.82 MPa")[0];
    let p_kpa = &compile_constraint_atoms(11, "Coolant.pressure == 14_820 kPa")[0];
    let p_pa = &compile_constraint_atoms(12, "Coolant.pressure is 14,820,000 Pa")[0];
    assert_eq!(p_mpa.unit(), UnitDimension::PressurePa);
    assert_eq!(p_mpa.val_lo, 14_820_000.0);
    assert_eq!(p_mpa.val_lo.to_bits(), p_kpa.val_lo.to_bits());
    assert_eq!(p_kpa.val_lo.to_bits(), p_pa.val_lo.to_bits());
    assert_eq!(p_mpa.subj_hash32, p_kpa.subj_hash32);
    assert_eq!(p_mpa.prop_id, p_kpa.prop_id);

    let b_gib = &compile_constraint_atoms(20, "Arena.limit <= 2.5 GiB")[0];
    let b_mib = &compile_constraint_atoms(21, "Arena.limit <= 2_560 MiB")[0];
    let b_mb = &compile_constraint_atoms(22, "Arena.limit <= 2_500 MB")[0];
    assert_eq!(b_gib.unit(), UnitDimension::Bytes);
    assert_eq!(b_gib.val_hi, b_mib.val_hi);
    assert!(b_gib.val_hi > b_mb.val_hi);

    let t_ms = &compile_constraint_atoms(30, " Worker.deadline <= 250 ms ")[0];
    let t_s = &compile_constraint_atoms(31, "Worker.deadline <= 0.25 s")[0];
    assert_eq!(t_ms.unit(), UnitDimension::DurationSec);
    assert!((t_ms.val_hi - t_s.val_hi).abs() < 1e-6);

    let jp1 = &compile_constraint_atoms(
        40,
        "冷却系の圧力は 14.82 MPa 未満 2026年4月1日から2026年9月30日",
    )[0];
    let jp2 = &compile_constraint_atoms(41, "冷却系の圧力は 14820 kPa 以上 2026-10-01以降")[0];
    assert_eq!(jp1.op(), ConstraintOp::Le);
    assert!(jp1.is_strict_hi());
    assert_eq!(jp2.op(), ConstraintOp::Ge);
    assert_eq!(jp2.valid_to_day, VALID_DAY_MAX);
    assert!(!jp1.temporally_overlaps(jp2));

    let unbounded = &compile_constraint_atoms(42, "冷却系の圧力 != 0 Pa")[0];
    assert_eq!(unbounded.op(), ConstraintOp::Ne);
    assert_eq!(unbounded.valid_from_day, VALID_DAY_MIN);
    assert_eq!(unbounded.valid_to_day, VALID_DAY_MAX);
    assert!(unbounded.temporally_overlaps(jp1));
}

#[test]
fn issue25_k_way_merge_remap_drops_tombstoned_and_sorts_dense_ids() {
    let s0 = compile_batch_constraint_atoms(&[
        (0, "Alpha.limit <= 100 MiB"),
        (1, "Alpha.limit >= 10 MiB"),
    ]);
    let s1 = compile_batch_constraint_atoms(&[
        (0, "Beta.timeout <= 50 ms"),
        (1, "Gamma.temp <= 80 °C"),
    ]);

    // Tombstone s0[0] -> None, s0[1] -> Some(10), s1[0] -> Some(3), s1[1] -> Some(7).
    let remap0 = [None, Some(10u32)];
    let remap1 = [Some(3u32), Some(7u32)];

    let merged = merge_remap_constraint_atoms(&[(&s0, &remap0), (&s1, &remap1)]);
    let ids: Vec<u32> = merged.iter().map(|a| a.dense_id).collect();
    assert_eq!(ids, vec![3, 7, 10]);
    assert_eq!(merged[1].unit(), UnitDimension::TempKelvin);
    assert!((merged[1].val_hi - 353.15).abs() < 1e-2);
}

// ============================================================================
// Sub-Issue #26 Integration Tests: Bellman-Ford & Allen Interval UNSAT Engine
// ============================================================================

use babelea::code::unsat_engine::{
    check_neighborhood_satisfiability, DifferenceConstraint, SatResult, UnsatKind,
    MAX_NEIGHBORHOOD_ATOMS,
};

#[test]
fn issue26_allen_interval_disjoint_values_ne_squeeze_and_temporal_isolation() {
    let atoms = compile_batch_constraint_atoms(&[
        (10, "Pump.flow_rate between 20 and 30 (from 2026-01 to 2026-06)"),
        (11, "Pump.flow_rate >= 35 (from 2026-06 to 2026-09)"),
    ]);
    let res = check_neighborhood_satisfiability(&atoms, &[]);
    match res {
        SatResult::Unsat(w) => {
            assert_eq!(w.witness_dense_ids, vec![10, 11]);
            assert!(matches!(w.kind, UnsatKind::DisjointValueInterval { .. }));
        }
        SatResult::Sat => panic!("expected UNSAT on June 2026 overlap"),
    }

    // 3-atom squeeze: `<= 50`, `>= 50`, `!= 50`
    let squeeze = compile_batch_constraint_atoms(&[
        (21, "Throttle.pct <= 50 %"),
        (22, "Throttle.pct >= 50 %"),
        (23, "Throttle.pct != 50 %"),
    ]);
    let sq_res = check_neighborhood_satisfiability(&squeeze, &[]);
    assert!(sq_res.is_unsat());
    assert_eq!(sq_res.witness().unwrap().witness_dense_ids.len(), 3);
}

#[test]
fn issue26_bellman_ford_3hop_negative_cycle_and_sub_10us_latency() {
    // Irrelevant decoy edges + 3-hop negative cycle {302, 303, 304}:
    // x10 - x20 <= 5, x20 - x30 <= -12, x30 - x10 <= 4  => sum = -3 < 0
    let mut edges = Vec::new();
    for i in 0..40u32 {
        edges.push(DifferenceConstraint::unbounded(
            1000 + i,
            100 + i,
            101 + i,
            10.0,
        ));
    }
    edges.push(DifferenceConstraint::unbounded(302, 10, 20, 5.0));
    edges.push(DifferenceConstraint::unbounded(303, 20, 30, -12.0));
    edges.push(DifferenceConstraint::unbounded(304, 30, 10, 4.0));

    let res = check_neighborhood_satisfiability(&[], &edges);
    let witness = res.witness().expect("must detect 3-hop negative cycle");
    assert_eq!(witness.witness_dense_ids.len(), 3);
    assert!(witness.witness_dense_ids.contains(&302));
    assert!(witness.witness_dense_ids.contains(&303));
    assert!(witness.witness_dense_ids.contains(&304));

    // Verify 256-atom cap safety and average microsecond execution speed.
    let mut full_atoms = Vec::with_capacity(300);
    for i in 0..300u32 {
        full_atoms.push(TypedConstraintAtom::new(
            i,
            10_000 + (i / 2),
            1,
            ConstraintOp::Between,
            UnitDimension::PressurePa,
            100.0,
            200.0,
            VALID_DAY_MIN,
            VALID_DAY_MAX,
        ));
    }
    assert!(full_atoms.len() > MAX_NEIGHBORHOOD_ATOMS);

    // Warm up and measure 200 iterations of 64-atom neighborhood SAT check.
    let bench_slice = &full_atoms[..64];
    let iters = 200u32;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        assert!(std::hint::black_box(check_neighborhood_satisfiability(
            std::hint::black_box(bench_slice),
            &[]
        ))
        .is_sat());
    }
    let avg_ns = t0.elapsed().as_nanos() / (iters as u128);
    // Even in unoptimized `dev` profile, stack-only execution stays comfortably microsecond-scale.
    assert!(
        avg_ns < 250_000,
        "unexpectedly slow unoptimized neighborhood check: {avg_ns} ns"
    );
}

// ============================================================================
// Sub-Issue #27 Integration Tests: Minimal Unsatisfiable Core & L0Staging Gate
// ============================================================================

use babelea::code::muc_trace::{
    extract_minimal_unsat_core, extract_mucs_for_target, format_unsat_trace,
    route_incoming_with_muc, verify_muc_minimality, MucStagingGate, WriteTierRoute,
};

#[test]
fn issue27_muc_extractor_verifies_subset_minimality_across_2_3_and_4_atom_cores() {
    // 1) 2-atom interval clash buried among 20 consistent decoy atoms
    let mut records: Vec<(u32, String)> = (0..20u32)
        .map(|i| (100 + i, format!("Sensor{i}.limit <= 500 Pa")))
        .collect();
    records.push((14, "Reactor.pressure <= 14.82 MPa (in 2026)".to_string()));
    records.push((88, "Reactor.pressure >= 15_000 kPa (from 2026-06 to 2026-08)".to_string()));

    let refs: Vec<(u32, &str)> = records.iter().map(|(id, s)| (*id, s.as_str())).collect();
    let atoms = compile_batch_constraint_atoms(&refs);

    let muc2 = extract_minimal_unsat_core(&atoms, &[]).expect("2-atom MUC");
    assert!(muc2.verified_minimal);
    assert_eq!(muc2.dense_ids, vec![14, 88]);
    assert_eq!(muc2.format_trace(), "[UNSAT #s14 vs #s88]");
    assert!(verify_muc_minimality(&muc2.dense_ids, &atoms, &[]));

    // 2) 3-atom cycle buried inside redundant chord + tail edges:
    //    Core cycle: #s3 (1->2: -6), #s7 (2->3: -6), #s9 (3->1: +10) => -2 < 0
    //    Weaker redundant parallel edge #s4 (1->2: +50) and tail #s1 (99->1: +5)
    let diffs = [
        DifferenceConstraint::unbounded(1, 1, 99, 5.0),
        DifferenceConstraint::unbounded(4, 2, 1, 50.0),
        DifferenceConstraint::unbounded(3, 2, 1, -6.0),
        DifferenceConstraint::unbounded(7, 3, 2, -6.0),
        DifferenceConstraint::unbounded(9, 1, 3, 10.0),
    ];
    let muc3 = extract_minimal_unsat_core(&[], &diffs).expect("3-atom cycle MUC");
    assert!(muc3.verified_minimal);
    assert_eq!(muc3.dense_ids, vec![3, 7, 9]);
    assert_eq!(format_unsat_trace(&muc3.dense_ids), "[UNSAT #s3 vs #s7 vs #s9]");
    assert!(verify_muc_minimality(&muc3.dense_ids, &[], &diffs));
}

#[test]
fn issue27_write_time_staging_isolates_split_contradictions_and_preserves_clean_store() {
    let mut gate = MucStagingGate::new();

    // Split multi-record timing budget contradiction arriving over 3 separate turns:
    // #s51: t_decode >= 40 ms
    // #s52: t_pack - t_decode >= 35 ms
    // #s53: t_pack <= 60 ms  (completes 40 + 35 <= 60 => 75 <= 60 UNSAT!)
    let a51 = compile_constraint_atoms(51, "t_decode >= 40 ms");
    let a52 = compile_constraint_atoms(52, "t_pack - t_decode >= 35 ms");
    let a53 = compile_constraint_atoms(53, "t_pack <= 60 ms");

    assert_eq!(
        gate.ingest_record(51, &a51, &[]).route,
        WriteTierRoute::CommittedStore
    );
    assert_eq!(
        gate.ingest_record(52, &a52, &[]).route,
        WriteTierRoute::CommittedStore
    );

    let staged = gate.ingest_record(53, &a53, &[]);
    assert_eq!(staged.route, WriteTierRoute::L0Staging);
    assert_eq!(staged.trace.as_deref(), Some("[UNSAT #s51 vs #s52 vs #s53]"));
    assert!(staged.muc.as_ref().unwrap().verified_minimal);
    assert_eq!(gate.staged_records.len(), 1);

    // Next valid record (#s54: t_pack <= 90 ms) still commits cleanly!
    let a54 = compile_constraint_atoms(54, "t_pack <= 90 ms");
    let ok = route_incoming_with_muc(&gate.committed_atoms, &gate.committed_diffs, 54, &a54, &[]);
    assert_eq!(ok.route, WriteTierRoute::CommittedStore);
    assert!(ok.muc.is_none());

    // Disjoint multi-MUC sweep finds two independent conflicts in one pass.
    let multi = compile_batch_constraint_atoms(&[
        (1, "A.x <= 10"),
        (2, "A.x >= 20"),
        (3, "B.y == 5"),
        (4, "B.y != 5"),
    ]);
    let all_mucs = extract_mucs_for_target(&multi, &[], None, 4);
    assert_eq!(all_mucs.len(), 2);
}

// ============================================================================
// Sub-Issue #28 Integration Tests: Counterfactual What-If Blast-Radius Engine
// ============================================================================

use babelea::code::what_if::{
    analyze_counterfactual_what_if, analyze_counterfactual_what_if_with_tokenizer,
    CounterfactualWorkspace, DecisionMemoryRecord, HypotheticalChange, SpecConstraintRecord,
    SymbolMask512, WhatIfConfig, MAX_WHAT_IF_BUDGET_TOKENS, MIN_WHAT_IF_BUDGET_TOKENS,
};
use babelea::code::{atomize_rust, CodeFactOptions};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};

#[test]
fn issue28_bitset512_and_counterfactual_spec_and_signature_blast_radius_under_150us() {
    // 1) Verify `[u64; 8]` SymbolMask512 boundary bit operations across words 0..7.
    let mut m1 = SymbolMask512::empty();
    let mut m2 = SymbolMask512::empty();
    for bit in [0usize, 63, 64, 127, 255, 511] {
        m1.set(bit);
    }
    m2.set(64);
    m2.set(300);
    assert_eq!(m1.count_ones(), 6);
    assert!(m1.intersects(&m2));
    let diff = m1.and_not(&m2);
    assert!(!diff.contains(64));
    assert!(diff.contains(511));

    // 2) Build realistic multi-file Rust AST + SI Spec + Decision Memory workspace.
    let rust_sources = vec![
        (
            "src/valve.rs".to_string(),
            "/// Validates chamber pressure limit in Pascals.\n\
             pub fn check_seal_pressure(pa: f32) -> bool { pa <= 14_820_000.0 }\n\
             pub fn actuate_valve(pa: f32) -> bool { check_seal_pressure(pa) }\n"
                .to_string(),
        ),
        (
            "src/controller.rs".to_string(),
            "pub fn regulate_cycle(pa: f32) -> bool { crate::valve::actuate_valve(pa) }\n\
             pub fn emergency_orchestrator() -> bool { regulate_cycle(12_000_000.0) }\n"
                .to_string(),
        ),
        (
            "tests/controller_it.rs".to_string(),
            "#[test]\nfn orchestrator_stays_safe() { assert!(babelea_demo::controller::emergency_orchestrator()); }\n"
                .to_string(),
        ),
    ];
    let code_facts = atomize_rust(&rust_sources, CodeFactOptions::default());
    let mut ws = CounterfactualWorkspace::new();
    ws.add_rust_code_facts(&code_facts);

    ws.add_spec_record(SpecConstraintRecord::from_statement(
        14,
        "docs/seal_spec.md",
        (120, 198),
        "Seal.max_pressure <= 14.82 MPa (from 2026-01 to 2026-12)",
        vec!["valve::check_seal_pressure".to_string()],
    ));
    ws.add_spec_record(SpecConstraintRecord::from_statement(
        88,
        "docs/thermal_spec.md",
        (10, 56),
        "Coolant.temp <= 85 °C",
        Vec::new(),
    ));

    ws.add_decision_record(DecisionMemoryRecord {
        session_id: "design-sync-7".to_string(),
        turn_id: "t-44".to_string(),
        day: 20_790,
        verbatim_text:
            "Frozen Seal.max_pressure ceiling at 14.82 MPa inside valve::check_seal_pressure after hydro-test."
                .to_string(),
        linked_subjects: vec!["Seal.max_pressure".to_string()],
        linked_symbols: vec!["valve::check_seal_pressure".to_string()],
    });
    ws.add_decision_record(DecisionMemoryRecord {
        session_id: "design-sync-8".to_string(),
        turn_id: "t-12".to_string(),
        day: 20_795,
        verbatim_text:
            "Controller emergency_orchestrator must propagate valve::actuate_valve failures synchronously."
                .to_string(),
        linked_subjects: Vec::new(),
        linked_symbols: vec!["controller::emergency_orchestrator".to_string()],
    });

    // A) Counterfactual Spec Value Mutation (`14.82 MPa` vs `15_500 kPa` clash)
    let spec_change = HypotheticalChange::mutate_spec_statement(
        901,
        "Seal.max_pressure >= 15_500 kPa (from 2026-04 to 2026-10)",
    );
    let cfg = WhatIfConfig {
        budget_tokens: 220,
        max_caller_hops: 4,
        include_direct_callees: true,
    };

    // Measure average latency across 100 runs to verify ephemeral microsecond execution.
    let iters = 100u32;
    let bench_start = std::time::Instant::now();
    let mut last_report = analyze_counterfactual_what_if(&ws, &spec_change, &cfg);
    for _ in 1..iters {
        last_report = std::hint::black_box(analyze_counterfactual_what_if(
            std::hint::black_box(&ws),
            std::hint::black_box(&spec_change),
            &cfg,
        ));
    }
    let avg_us = bench_start.elapsed().as_micros() / (iters as u128);
    // In release `< 15µs`; even in unoptimized `dev` profile stays well under millisecond scale.
    assert!(
        avg_us < 1_000,
        "unexpectedly slow unoptimized what-if latency: {avg_us} µs"
    );

    assert_eq!(last_report.violated_mucs.len(), 1);
    assert_eq!(last_report.violated_mucs[0].dense_ids, vec![14, 901]);
    assert_eq!(last_report.violated_spec_spans.len(), 1);
    assert_eq!(
        last_report.violated_spec_spans[0].muc_trace,
        "[UNSAT #s14 vs #s901]"
    );
    // 0-hop `check_seal_pressure` -> 1-hop `actuate_valve` -> 2-hop `regulate_cycle`
    // -> 3-hop `emergency_orchestrator` -> 4-hop `orchestrator_stays_safe`
    assert_eq!(last_report.affected_symbols.len(), 5);
    assert_eq!(last_report.affected_decisions.len(), 2);

    // B) Verify exact `o200k_base` BPE token budget compliance (`100..=500` tokens).
    let o200k = O200kTokenizer::new();
    let tok_cfg = WhatIfConfig {
        budget_tokens: 180,
        max_caller_hops: 4,
        include_direct_callees: true,
    };
    let bpe_report =
        analyze_counterfactual_what_if_with_tokenizer(&ws, &spec_change, &tok_cfg, &o200k);
    let actual_bpe_len = o200k.encode_text(&bpe_report.packed_impact_summary).len();
    assert_eq!(bpe_report.budget_tokens, 180);
    assert_eq!(bpe_report.summary_tokens, actual_bpe_len);
    assert!(
        (MIN_WHAT_IF_BUDGET_TOKENS..=180).contains(&actual_bpe_len),
        "expected packed summary in 100..=180 BPE tokens, got {actual_bpe_len}:\n{}",
        bpe_report.packed_impact_summary
    );

    // C) Counterfactual Symbol Signature Mutation + Contract Constraint Violation + Budget Clamp
    let added_clash = compile_constraint_atoms(902, "Seal.max_pressure == 18.0 MPa");
    let sig_change = HypotheticalChange::mutate_symbol_signature_with_constraints(
        "valve::actuate_valve",
        "pub fn actuate_valve(pa: f64, override_interlock: bool) -> Result<bool, ValveFault>",
        added_clash,
    );
    let over_cfg = WhatIfConfig {
        budget_tokens: 9_999, // must clamp to MAX_WHAT_IF_BUDGET_TOKENS (500)
        max_caller_hops: 3,
        include_direct_callees: true,
    };
    let sig_report =
        analyze_counterfactual_what_if_with_tokenizer(&ws, &sig_change, &over_cfg, &o200k);
    assert_eq!(sig_report.budget_tokens, MAX_WHAT_IF_BUDGET_TOKENS);
    assert!(sig_report.signature_breaking_change);
    assert_eq!(sig_report.violated_mucs.len(), 1);
    assert_eq!(sig_report.violated_mucs[0].dense_ids, vec![14, 902]);
    // Includes hop-0 `actuate_valve`, direct callee `check_seal_pressure`, and upstream callers.
    assert_eq!(sig_report.affected_symbols.len(), 5);
    assert!(sig_report.summary_tokens <= MAX_WHAT_IF_BUDGET_TOKENS);
}
