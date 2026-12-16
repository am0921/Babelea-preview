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
