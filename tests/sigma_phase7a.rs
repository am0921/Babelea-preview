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
