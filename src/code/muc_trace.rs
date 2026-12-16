//! Phase 7A (#27): Minimal Unsatisfiable Core (MUC) Extractor, Proof-Trace
//! Formatter (`[UNSAT #s14 vs #s88]`), and Write-Time `L0Staging` Isolation Gate.
//!
//! Guarantees strict subset minimality: for every returned [`MinimalUnsatCore`] $M$,
//! the induced sub-instance $(A|_M, D|_M)$ is unsatisfiable, and removing **any**
//! single `dense_id` $d \in M$ restores satisfiability.

use crate::code::constraint_atoms::TypedConstraintAtom;
use crate::code::unsat_engine::{
    check_neighborhood_satisfiability, DifferenceConstraint, SatResult, UnsatKind,
    MAX_NEIGHBORHOOD_ATOMS,
};

/// Certified Minimal Unsatisfiable Core (MUC) over `dense_id` records.
#[derive(Clone, Debug, PartialEq)]
pub struct MinimalUnsatCore {
    /// Sorted, deduplicated minimal conflicting `dense_id` subset.
    pub dense_ids: Vec<u32>,
    /// Underlying unsatisfiability kind of the minimal core.
    pub kind: UnsatKind,
    /// True iff subset unsatisfiability and 1-deletion satisfiability were both verified.
    pub verified_minimal: bool,
}

impl MinimalUnsatCore {
    /// Render the compact query-time proof trace, e.g. `"[UNSAT #s14 vs #s88]"`.
    #[inline]
    pub fn format_trace(&self) -> String {
        format_unsat_trace(&self.dense_ids)
    }
}

/// Destination write tier assigned by [`route_incoming_with_muc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WriteTierRoute {
    /// Incoming record is consistent with committed neighborhood; safe to commit.
    CommittedStore,
    /// Incoming record completes a 2-way or multi-record split contradiction;
    /// isolated into `L0_Staging` alongside its minimal proof trace.
    L0Staging,
}

/// Write-time staging classification result for an incoming record.
#[derive(Clone, Debug, PartialEq)]
pub struct StagingClassification {
    pub incoming_dense_id: u32,
    pub route: WriteTierRoute,
    pub muc: Option<MinimalUnsatCore>,
    pub trace: Option<String>,
}

/// Format a slice of conflicting `dense_id`s into the canonical compact Babelea Σ
/// proof trace: `"[UNSAT #s14 vs #s88]"` or `"[UNSAT #s10 vs #s11 vs #s12]"`.
pub fn format_unsat_trace(dense_ids: &[u32]) -> String {
    if dense_ids.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(12 + dense_ids.len() * 8);
    out.push_str("[UNSAT ");
    for (idx, id) in dense_ids.iter().enumerate() {
        if idx > 0 {
            out.push_str(" vs ");
        }
        out.push_str("#s");
        out.push_str(&id.to_string());
    }
    out.push(']');
    out
}

fn filter_by_ids(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
    keep_ids: &[u32],
) -> (Vec<TypedConstraintAtom>, Vec<DifferenceConstraint>) {
    let sub_atoms = atoms
        .iter()
        .copied()
        .filter(|a| keep_ids.contains(&a.dense_id))
        .collect();
    let sub_diffs = diff_edges
        .iter()
        .copied()
        .filter(|d| keep_ids.contains(&d.dense_id))
        .collect();
    (sub_atoms, sub_diffs)
}

fn collect_all_dense_ids(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(atoms.len() + diff_edges.len());
    for a in atoms.iter().take(MAX_NEIGHBORHOOD_ATOMS) {
        if !ids.contains(&a.dense_id) {
            ids.push(a.dense_id);
        }
    }
    for d in diff_edges.iter().take(MAX_NEIGHBORHOOD_ATOMS) {
        if !ids.contains(&d.dense_id) {
            ids.push(d.dense_id);
        }
    }
    ids.sort_unstable();
    ids
}

/// Verify the two defining MUC invariants explicitly:
/// 1. `(atoms, diff_edges)` restricted to `muc_ids` is `Unsat`.
/// 2. Removing any single `d` from `muc_ids` makes the restricted instance `Sat`.
pub fn verify_muc_minimality(
    muc_ids: &[u32],
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
) -> bool {
    if muc_ids.is_empty() {
        return false;
    }
    let (core_atoms, core_diffs) = filter_by_ids(atoms, diff_edges, muc_ids);
    if check_neighborhood_satisfiability(&core_atoms, &core_diffs).is_sat() {
        return false;
    }
    for &drop_id in muc_ids {
        let reduced: Vec<u32> = muc_ids.iter().copied().filter(|&x| x != drop_id).collect();
        let (r_atoms, r_diffs) = filter_by_ids(atoms, diff_edges, &reduced);
        if check_neighborhood_satisfiability(&r_atoms, &r_diffs).is_unsat() {
            return false;
        }
    }
    true
}

/// Shrink an unsatisfiable candidate `dense_id` set down to an exact 1-minimal MUC
/// via witness-guided deletion minimization. When `prefer_keep` is provided, other
/// elements are tested for deletion first so a core involving `prefer_keep` is retained
/// whenever `prefer_keep` participates in an unsatisfiable core of `candidate_ids`.
fn minimize_core_with_preference(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
    initial_witness_ids: &[u32],
    prefer_keep: Option<u32>,
) -> Option<MinimalUnsatCore> {
    let mut active: Vec<u32> = Vec::with_capacity(initial_witness_ids.len());
    for &id in initial_witness_ids {
        if !active.contains(&id) {
            active.push(id);
        }
    }
    active.sort_unstable();

    let (w_atoms, w_diffs) = filter_by_ids(atoms, diff_edges, &active);
    let mut current_unsat = match check_neighborhood_satisfiability(&w_atoms, &w_diffs) {
        SatResult::Unsat(w) => w,
        SatResult::Sat => {
            // Fallback: start from the full neighborhood ID set if witness needed implicit bounds.
            active = collect_all_dense_ids(atoms, diff_edges);
            let (all_a, all_d) = filter_by_ids(atoms, diff_edges, &active);
            match check_neighborhood_satisfiability(&all_a, &all_d) {
                SatResult::Unsat(w) => w,
                SatResult::Sat => return None,
            }
        }
    };

    // Order deletion candidates so `prefer_keep` (if present) is tested last.
    let mut trial_order = active.clone();
    if let Some(pin) = prefer_keep {
        if let Some(pos) = trial_order.iter().position(|&x| x == pin) {
            trial_order.remove(pos);
            trial_order.push(pin);
        }
    }

    for candidate in trial_order {
        if !active.contains(&candidate) {
            continue;
        }
        let without: Vec<u32> = active.iter().copied().filter(|&x| x != candidate).collect();
        let (sub_a, sub_d) = filter_by_ids(atoms, diff_edges, &without);
        if let SatResult::Unsat(shorter_witness) =
            check_neighborhood_satisfiability(&sub_a, &sub_d)
        {
            // `candidate` was redundant; tighten `active` to `without` (or the shorter witness if self-contained).
            let mut tightened: Vec<u32> = shorter_witness.witness_dense_ids.clone();
            tightened.sort_unstable();
            tightened.dedup();
            let (ta, td) = filter_by_ids(atoms, diff_edges, &tightened);
            if let SatResult::Unsat(tw) = check_neighborhood_satisfiability(&ta, &td) {
                active = tightened;
                current_unsat = tw;
            } else {
                active = without;
                current_unsat = shorter_witness;
            }
        }
    }

    active.sort_unstable();
    active.dedup();
    let (final_a, final_d) = filter_by_ids(atoms, diff_edges, &active);
    let final_kind = match check_neighborhood_satisfiability(&final_a, &final_d) {
        SatResult::Unsat(w) => w.kind,
        SatResult::Sat => current_unsat.kind,
    };
    let verified = verify_muc_minimality(&active, atoms, diff_edges);

    Some(MinimalUnsatCore {
        dense_ids: active,
        kind: final_kind,
        verified_minimal: verified,
    })
}

/// Extract an exact, verified [`MinimalUnsatCore`] from a neighborhood of constraint atoms
/// and difference constraints, returning `None` if the neighborhood is satisfiable.
pub fn extract_minimal_unsat_core(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
) -> Option<MinimalUnsatCore> {
    let n_atoms = atoms.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let n_diffs = diff_edges.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let atoms = &atoms[..n_atoms];
    let diff_edges = &diff_edges[..n_diffs];

    match check_neighborhood_satisfiability(atoms, diff_edges) {
        SatResult::Sat => None,
        SatResult::Unsat(witness) => {
            minimize_core_with_preference(atoms, diff_edges, &witness.witness_dense_ids, None)
        }
    }
}

/// Extract multiple distinct [`MinimalUnsatCore`]s by iteratively hitting found cores.
/// When `focus_dense_id` is `Some(target)`, prioritizes and collects cores containing `target`
/// even if unrelated background contradictions exist elsewhere in the slice.
pub fn extract_mucs_for_target(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
    focus_dense_id: Option<u32>,
    max_cores: usize,
) -> Vec<MinimalUnsatCore> {
    let n_atoms = atoms.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let n_diffs = diff_edges.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let base_atoms = &atoms[..n_atoms];
    let base_diffs = &diff_edges[..n_diffs];

    let mut working_ids = collect_all_dense_ids(base_atoms, base_diffs);
    let mut found: Vec<MinimalUnsatCore> = Vec::new();
    let cap = max_cores.max(1);

    while found.len() < cap && !working_ids.is_empty() {
        let (cur_a, cur_d) = filter_by_ids(base_atoms, base_diffs, &working_ids);
        let SatResult::Unsat(witness) = check_neighborhood_satisfiability(&cur_a, &cur_d) else {
            break;
        };
        let Some(muc) = minimize_core_with_preference(
            &cur_a,
            &cur_d,
            &witness.witness_dense_ids,
            focus_dense_id,
        ) else {
            break;
        };

        if let Some(target) = focus_dense_id {
            if muc.dense_ids.contains(&target) {
                // Drop a non-target peer from `working_ids` so we can find additional MUCs for `target`.
                let drop_peer = muc
                    .dense_ids
                    .iter()
                    .copied()
                    .find(|&id| id != target)
                    .unwrap_or(target);
                working_ids.retain(|&id| id != drop_peer);
                if !found.iter().any(|m| m.dense_ids == muc.dense_ids) {
                    found.push(muc);
                }
            } else {
                // Pre-existing conflict unrelated to `target`: excise one member and keep probing.
                let drop_any = muc.dense_ids[0];
                working_ids.retain(|&id| id != drop_any);
            }
        } else {
            // Unfocused sweep: excise the entire disjoint MUC to uncover independent conflicts.
            for &id in &muc.dense_ids {
                working_ids.retain(|&x| x != id);
            }
            found.push(muc);
        }
    }

    found
}

/// Write-time staging classifier isolating 2-way or multi-record split contradictions
/// into [`WriteTierRoute::L0Staging`] upon arrival of the final completing record.
pub fn route_incoming_with_muc(
    committed_atoms: &[TypedConstraintAtom],
    committed_diffs: &[DifferenceConstraint],
    incoming_dense_id: u32,
    incoming_atoms: &[TypedConstraintAtom],
    incoming_diffs: &[DifferenceConstraint],
) -> StagingClassification {
    if incoming_atoms.is_empty() && incoming_diffs.is_empty() {
        return StagingClassification {
            incoming_dense_id,
            route: WriteTierRoute::CommittedStore,
            muc: None,
            trace: None,
        };
    }

    let mut combined_atoms =
        Vec::with_capacity((committed_atoms.len() + incoming_atoms.len()).min(MAX_NEIGHBORHOOD_ATOMS));
    let keep_committed_atoms = MAX_NEIGHBORHOOD_ATOMS.saturating_sub(incoming_atoms.len());
    combined_atoms.extend_from_slice(&committed_atoms[..committed_atoms.len().min(keep_committed_atoms)]);
    for mut a in incoming_atoms.iter().copied() {
        a.dense_id = incoming_dense_id;
        if combined_atoms.len() < MAX_NEIGHBORHOOD_ATOMS {
            combined_atoms.push(a);
        }
    }

    let mut combined_diffs =
        Vec::with_capacity((committed_diffs.len() + incoming_diffs.len()).min(MAX_NEIGHBORHOOD_ATOMS));
    let keep_committed_diffs = MAX_NEIGHBORHOOD_ATOMS.saturating_sub(incoming_diffs.len());
    combined_diffs.extend_from_slice(&committed_diffs[..committed_diffs.len().min(keep_committed_diffs)]);
    for mut d in incoming_diffs.iter().copied() {
        d.dense_id = incoming_dense_id;
        if combined_diffs.len() < MAX_NEIGHBORHOOD_ATOMS {
            combined_diffs.push(d);
        }
    }

    let mucs = extract_mucs_for_target(
        &combined_atoms,
        &combined_diffs,
        Some(incoming_dense_id),
        1,
    );

    if let Some(muc) = mucs.into_iter().next() {
        let trace = muc.format_trace();
        StagingClassification {
            incoming_dense_id,
            route: WriteTierRoute::L0Staging,
            muc: Some(muc),
            trace: Some(trace),
        }
    } else {
        StagingClassification {
            incoming_dense_id,
            route: WriteTierRoute::CommittedStore,
            muc: None,
            trace: None,
        }
    }
}

/// Stateful write-time staging accumulator tracking committed constraints vs isolated
/// `L0Staging` records across sequential multi-record ingestion streams.
#[derive(Clone, Debug, Default)]
pub struct MucStagingGate {
    pub committed_atoms: Vec<TypedConstraintAtom>,
    pub committed_diffs: Vec<DifferenceConstraint>,
    pub staged_records: Vec<StagingClassification>,
}

impl MucStagingGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Route an incoming record: commits its constraints if consistent, or isolates it into
    /// `staged_records` (`L0Staging`) with a verified MUC proof trace if it completes a conflict.
    pub fn ingest_record(
        &mut self,
        incoming_dense_id: u32,
        incoming_atoms: &[TypedConstraintAtom],
        incoming_diffs: &[DifferenceConstraint],
    ) -> StagingClassification {
        let decision = route_incoming_with_muc(
            &self.committed_atoms,
            &self.committed_diffs,
            incoming_dense_id,
            incoming_atoms,
            incoming_diffs,
        );
        match decision.route {
            WriteTierRoute::CommittedStore => {
                for mut a in incoming_atoms.iter().copied() {
                    a.dense_id = incoming_dense_id;
                    self.committed_atoms.push(a);
                }
                for mut d in incoming_diffs.iter().copied() {
                    d.dense_id = incoming_dense_id;
                    self.committed_diffs.push(d);
                }
            }
            WriteTierRoute::L0Staging => {
                self.staged_records.push(decision.clone());
            }
        }
        decision
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::constraint_atoms::{compile_batch_constraint_atoms, compile_constraint_atoms};

    #[test]
    fn muc_extraction_drops_decoys_and_verifies_exact_minimality() {
        let atoms = compile_batch_constraint_atoms(&[
            (1, "Motor.rpm <= 6000"),
            (2, "Motor.rpm >= 1000"),
            (14, "ValveA.pressure <= 14.0 MPa (from 2026-01 to 2026-06)"),
            (55, "Sensor.temp <= 85 °C"),
            (88, "ValveA.pressure >= 14_820 kPa (from 2026-05 to 2026-12)"),
        ]);
        let muc = extract_minimal_unsat_core(&atoms, &[]).expect("must extract MUC");
        assert!(muc.verified_minimal);
        assert_eq!(muc.dense_ids, vec![14, 88]);
        assert_eq!(muc.format_trace(), "[UNSAT #s14 vs #s88]");
    }

    #[test]
    fn split_4record_negative_cycle_isolates_final_completing_record_into_l0_staging() {
        let mut gate = MucStagingGate::new();

        // 4-record difference-logic chain + 1 unrelated decoy record (#s50):
        // #s10: x1 - x2 <= -10
        // #s20: x2 - x3 <= -10
        // #s50: x9 - x8 <= 100 (decoy)
        // #s30: x3 - x4 <= -10
        // #s40 (final completing record!): x4 - x1 <= 25  => sum = -5 < 0!
        let r10 = gate.ingest_record(10, &[], &[DifferenceConstraint::unbounded(10, 1, 2, -10.0)]);
        assert_eq!(r10.route, WriteTierRoute::CommittedStore);

        let r20 = gate.ingest_record(20, &[], &[DifferenceConstraint::unbounded(20, 2, 3, -10.0)]);
        assert_eq!(r20.route, WriteTierRoute::CommittedStore);

        let r50 = gate.ingest_record(
            50,
            &compile_constraint_atoms(50, "Aux.limit <= 512 MiB"),
            &[DifferenceConstraint::unbounded(50, 9, 8, 100.0)],
        );
        assert_eq!(r50.route, WriteTierRoute::CommittedStore);

        let r30 = gate.ingest_record(30, &[], &[DifferenceConstraint::unbounded(30, 3, 4, -10.0)]);
        assert_eq!(r30.route, WriteTierRoute::CommittedStore);

        let r40 = gate.ingest_record(40, &[], &[DifferenceConstraint::unbounded(40, 4, 1, 25.0)]);
        assert_eq!(r40.route, WriteTierRoute::L0Staging);
        let muc = r40.muc.expect("must attach MUC");
        assert!(muc.verified_minimal);
        assert_eq!(muc.dense_ids, vec![10, 20, 30, 40]);
        assert_eq!(
            r40.trace.as_deref(),
            Some("[UNSAT #s10 vs #s20 vs #s30 vs #s40]")
        );

        // Because #s40 was isolated to L0Staging, committed store remains clean!
        assert!(
            check_neighborhood_satisfiability(&gate.committed_atoms, &gate.committed_diffs)
                .is_sat()
        );
    }
}
