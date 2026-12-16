//! Phase 7A (#26): Zero-dependency, stack-friendly `< 10µs` Difference-Logic &
//! Allen Temporal Interval UNSAT detector (`check_neighborhood_satisfiability`).
//!
//! Operates over at most [`MAX_NEIGHBORHOOD_ATOMS`] (256) neighborhood constraint
//! atoms and difference-logic edges with zero heap allocations on the satisfiable
//! fast path:
//! 1. **Allen Temporal + Functional Value Interval Clashes**: detects overlapping
//!    validity windows (`max(from1, from2) <= min(to1, to2)`) on single-valued
//!    `(subj_hash32, prop_id)` attributes whose numeric ranges are disjoint
//!    (`hi1 + eps < lo2`, strict boundary collision, or `Ne` point violation,
//!    including 3-way `<= v` + `>= v` + `!= v` point squeezes).
//! 2. **Bellman-Ford Negative-Cycle Detection ($x_u - x_v \le c$)**: maps explicit
//!    [`DifferenceConstraint`] edges, compiled `ConstraintOp::DiffLe` atoms, and
//!    unary lower/upper bounds anchored at virtual node $x_0 = 0$ onto fixed-size
//!    stack arrays and extracts simple negative-weight cycles via parent pointers,
//!    respecting Helly temporal intersection across active edges.

use crate::code::constraint_atoms::{
    ConstraintOp, TypedConstraintAtom, UnitDimension, SAFE_HASH30_MASK, VALID_DAY_MAX,
    VALID_DAY_MIN,
};

/// Maximum neighborhood atoms/edges evaluated per micro-solver invocation.
pub const MAX_NEIGHBORHOOD_ATOMS: usize = 256;

const MAX_GRAPH_NODES: usize = 257;
const MAX_GRAPH_EDGES: usize = 768;
const REL_EPS: f64 = 1e-6;
const CYCLE_NEG_TOL: f64 = 1e-6;

/// Explicit difference-logic constraint $x_u - x_v \le \text{max\_diff}$ active over
/// Allen temporal interval `[valid_from_day, valid_to_day]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DifferenceConstraint {
    pub dense_id: u32,
    pub var_u: u32,
    pub var_v: u32,
    pub max_diff: f32,
    pub valid_from_day: i16,
    pub valid_to_day: i16,
}

impl DifferenceConstraint {
    /// Construct a temporally unbounded difference constraint $x_u - x_v \le \text{max\_diff}$.
    #[inline]
    pub const fn unbounded(dense_id: u32, var_u: u32, var_v: u32, max_diff: f32) -> Self {
        Self {
            dense_id,
            var_u: var_u & SAFE_HASH30_MASK,
            var_v: var_v & SAFE_HASH30_MASK,
            max_diff,
            valid_from_day: VALID_DAY_MIN,
            valid_to_day: VALID_DAY_MAX,
        }
    }

    /// Construct a temporally bounded difference constraint $x_u - x_v \le \text{max\_diff}$.
    #[inline]
    pub const fn with_validity(
        dense_id: u32,
        var_u: u32,
        var_v: u32,
        max_diff: f32,
        valid_from_day: i16,
        valid_to_day: i16,
    ) -> Self {
        let (from, to) = if valid_from_day <= valid_to_day {
            (valid_from_day, valid_to_day)
        } else {
            (valid_to_day, valid_from_day)
        };
        Self {
            dense_id,
            var_u: var_u & SAFE_HASH30_MASK,
            var_v: var_v & SAFE_HASH30_MASK,
            max_diff,
            valid_from_day: from,
            valid_to_day: to,
        }
    }
}

/// Derive a canonical 30-bit difference-logic variable key for `(subj_hash32, prop_id)`.
/// When `prop_id == 0`, preserves `subj_hash32 & SAFE_HASH30_MASK` directly so bare
/// variable names in compiled `DiffLe` atoms join seamlessly with unary bounds.
#[inline]
pub const fn difference_var_key(subj_hash32: u32, prop_id: u16) -> u32 {
    let base = subj_hash32 & SAFE_HASH30_MASK;
    if prop_id == 0 {
        if base == 0 { 1 } else { base }
    } else {
        let mixed = (base ^ ((prop_id as u32).wrapping_mul(0x9E37_79B1))) & SAFE_HASH30_MASK;
        if mixed == 0 { 1 } else { mixed }
    }
}

/// Classification of the detected unsatisfiability cause.
#[derive(Clone, Debug, PartialEq)]
pub enum UnsatKind {
    /// Single-valued functional attribute has disjoint numeric ranges or a `Ne` point clash
    /// on an overlapping Allen temporal window `[overlap_from_day, overlap_to_day]`.
    DisjointValueInterval {
        subj_hash32: u32,
        prop_id: u16,
        overlap_from_day: i16,
        overlap_to_day: i16,
    },
    /// Difference-logic graph ($x_u - x_v \le c$) contains a negative-weight directed cycle
    /// simultaneously active on `[overlap_from_day, overlap_to_day]`.
    NegativeDifferenceCycle {
        cycle_weight: f64,
        overlap_from_day: i16,
        overlap_to_day: i16,
    },
}

/// Witness certificate returned when a neighborhood is unsatisfiable.
#[derive(Clone, Debug, PartialEq)]
pub struct UnsatWitness {
    pub kind: UnsatKind,
    /// Conflicting `dense_id`s witnessing unsatisfiability (deduplicated in encounter/cycle order).
    pub witness_dense_ids: Vec<u32>,
}

/// Result of `< 10µs` neighborhood satisfiability checking.
#[derive(Clone, Debug, PartialEq)]
pub enum SatResult {
    Sat,
    Unsat(UnsatWitness),
}

impl SatResult {
    #[inline]
    pub fn is_sat(&self) -> bool {
        matches!(self, Self::Sat)
    }

    #[inline]
    pub fn is_unsat(&self) -> bool {
        matches!(self, Self::Unsat(_))
    }

    #[inline]
    pub fn witness(&self) -> Option<&UnsatWitness> {
        match self {
            Self::Sat => None,
            Self::Unsat(w) => Some(w),
        }
    }
}

#[inline]
fn pair_eps(a: f64, b: f64) -> f64 {
    let scale = a.abs().max(b.abs()).max(1.0);
    if scale.is_finite() {
        REL_EPS * scale
    } else {
        REL_EPS
    }
}

#[inline]
fn units_compatible(u1: UnitDimension, u2: UnitDimension) -> bool {
    u1 == u2 || u1 == UnitDimension::Dimensionless || u2 == UnitDimension::Dimensionless
}

fn check_single_atom_validity(atom: &TypedConstraintAtom) -> Option<UnsatWitness> {
    if atom.op() == ConstraintOp::DiffLe || atom.op() == ConstraintOp::Ne {
        return None;
    }
    let lo = atom.val_lo as f64;
    let hi = atom.val_hi as f64;
    let eps = pair_eps(lo, hi);
    let empty = hi + eps < lo
        || ((hi - lo).abs() <= eps && (atom.is_strict_lo() || atom.is_strict_hi()));
    if empty {
        Some(UnsatWitness {
            kind: UnsatKind::DisjointValueInterval {
                subj_hash32: atom.subj_hash32,
                prop_id: atom.prop_id,
                overlap_from_day: atom.valid_from_day,
                overlap_to_day: atom.valid_to_day,
            },
            witness_dense_ids: vec![atom.dense_id],
        })
    } else {
        None
    }
}

fn check_pair_functional_clash(
    a: &TypedConstraintAtom,
    b: &TypedConstraintAtom,
) -> Option<UnsatWitness> {
    if !a.is_single_valued() || !b.is_single_valued() {
        return None;
    }
    if a.op() == ConstraintOp::DiffLe || b.op() == ConstraintOp::DiffLe {
        return None;
    }
    if !units_compatible(a.unit(), b.unit()) {
        return None;
    }
    let ov_from = a.valid_from_day.max(b.valid_from_day);
    let ov_to = a.valid_to_day.min(b.valid_to_day);
    if ov_from > ov_to {
        return None;
    }

    let a_op = a.op();
    let b_op = b.op();
    let conflict = match (a_op == ConstraintOp::Ne, b_op == ConstraintOp::Ne) {
        (true, true) => false,
        (true, false) => is_point_pinned_to(b, a.val_lo as f64),
        (false, true) => is_point_pinned_to(a, b.val_lo as f64),
        (false, false) => intervals_disjoint(a, b),
    };

    if conflict {
        let mut ids = Vec::with_capacity(2);
        ids.push(a.dense_id);
        if b.dense_id != a.dense_id {
            ids.push(b.dense_id);
        }
        Some(UnsatWitness {
            kind: UnsatKind::DisjointValueInterval {
                subj_hash32: a.subj_hash32,
                prop_id: a.prop_id,
                overlap_from_day: ov_from,
                overlap_to_day: ov_to,
            },
            witness_dense_ids: ids,
        })
    } else {
        None
    }
}

#[inline]
fn is_point_pinned_to(atom: &TypedConstraintAtom, target: f64) -> bool {
    let lo = atom.val_lo as f64;
    let hi = atom.val_hi as f64;
    if !lo.is_finite() || !hi.is_finite() {
        return false;
    }
    let eps = pair_eps(lo.abs().max(hi.abs()), target);
    (hi - lo).abs() <= eps && (lo - target).abs() <= eps
}

#[inline]
fn intervals_disjoint(a: &TypedConstraintAtom, b: &TypedConstraintAtom) -> bool {
    let a_lo = a.val_lo as f64;
    let a_hi = a.val_hi as f64;
    let b_lo = b.val_lo as f64;
    let b_hi = b.val_hi as f64;

    let lo = a_lo.max(b_lo);
    let hi = a_hi.min(b_hi);
    let eps = pair_eps(lo, hi);

    if hi + eps < lo {
        return true;
    }
    if (hi - lo).abs() <= eps && lo.is_finite() && hi.is_finite() {
        let strict_lo = if a_lo > b_lo + eps {
            a.is_strict_lo()
        } else if b_lo > a_lo + eps {
            b.is_strict_lo()
        } else {
            a.is_strict_lo() || b.is_strict_lo()
        };
        let strict_hi = if a_hi < b_hi - eps {
            a.is_strict_hi()
        } else if b_hi < a_hi - eps {
            b.is_strict_hi()
        } else {
            a.is_strict_hi() || b.is_strict_hi()
        };
        if strict_lo || strict_hi {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy)]
struct StackEdge {
    from: u16,
    to: u16,
    weight: f64,
    dense_id: u32,
    valid_from: i16,
    valid_to: i16,
}

impl Default for StackEdge {
    fn default() -> Self {
        Self {
            from: 0,
            to: 0,
            weight: 0.0,
            dense_id: 0,
            valid_from: VALID_DAY_MIN,
            valid_to: VALID_DAY_MAX,
        }
    }
}

#[inline]
fn intern_var(vars: &mut [u32; MAX_GRAPH_NODES], num_vars: &mut usize, key: u32) -> Option<u16> {
    if key == 0 {
        return Some(0);
    }
    let mut i = 1usize;
    while i < *num_vars {
        if vars[i] == key {
            return Some(i as u16);
        }
        i += 1;
    }
    if *num_vars >= MAX_GRAPH_NODES {
        return None;
    }
    let idx = *num_vars;
    vars[idx] = key;
    *num_vars += 1;
    Some(idx as u16)
}

#[inline]
fn find_interned_var(vars: &[u32; MAX_GRAPH_NODES], num_vars: usize, key: u32) -> Option<u16> {
    let mut i = 1usize;
    while i < num_vars {
        if vars[i] == key {
            return Some(i as u16);
        }
        i += 1;
    }
    None
}

/// Check satisfiability of up to 256 neighborhood [`TypedConstraintAtom`]s and
/// [`DifferenceConstraint`]s in `< 10µs` using zero-allocation stack buffers.
pub fn check_neighborhood_satisfiability(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
) -> SatResult {
    let n_atoms = atoms.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let atoms = &atoms[..n_atoms];
    let n_diffs = diff_edges.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let diff_edges = &diff_edges[..n_diffs];

    // ------------------------------------------------------------------------
    // Pass 1: Stack-sorted functional attribute + Allen temporal interval check
    // ------------------------------------------------------------------------
    let mut order = [0u16; MAX_NEIGHBORHOOD_ATOMS];
    let mut has_inline_diff = false;
    for (i, atom) in atoms.iter().enumerate() {
        if atom.op() == ConstraintOp::DiffLe {
            has_inline_diff = true;
        } else if let Some(w) = check_single_atom_validity(atom) {
            return SatResult::Unsat(w);
        }
        order[i] = i as u16;
    }

    // Shell sort `order[..n_atoms]` on stack by `(subj_hash32, prop_id, valid_from_day)`.
    let mut gap = n_atoms / 2;
    while gap > 0 {
        let mut i = gap;
        while i < n_atoms {
            let tmp = order[i];
            let a_tmp = &atoms[tmp as usize];
            let key_tmp = (a_tmp.subj_hash32, a_tmp.prop_id, a_tmp.valid_from_day);
            let mut j = i;
            while j >= gap {
                let prev = order[j - gap];
                let a_prev = &atoms[prev as usize];
                if (a_prev.subj_hash32, a_prev.prop_id, a_prev.valid_from_day) <= key_tmp {
                    break;
                }
                order[j] = prev;
                j -= gap;
            }
            order[j] = tmp;
            i += 1;
        }
        gap /= 2;
    }

    let mut group_start = 0usize;
    while group_start < n_atoms {
        let first = &atoms[order[group_start] as usize];
        let key = (first.subj_hash32, first.prop_id);
        let mut group_end = group_start + 1;
        while group_end < n_atoms {
            let cur = &atoms[order[group_end] as usize];
            if (cur.subj_hash32, cur.prop_id) != key {
                break;
            }
            group_end += 1;
        }

        // Pairwise check within equal-`(subj_hash32, prop_id)` group.
        let mut p = group_start;
        while p < group_end {
            let a = &atoms[order[p] as usize];
            let mut q = p + 1;
            while q < group_end {
                let b = &atoms[order[q] as usize];
                // Sorted by `valid_from_day`: once `b.valid_from_day > a.valid_to_day`, no
                // later atom in this group can overlap `a`!
                if b.valid_from_day > a.valid_to_day {
                    break;
                }
                if let Some(witness) = check_pair_functional_clash(a, b) {
                    return SatResult::Unsat(witness);
                }
                q += 1;
            }
            p += 1;
        }

        // 3-atom point squeeze check: `x <= v`, `x >= v`, and `x != v` overlapping simultaneously.
        if group_end - group_start >= 3 {
            let mut ne_idx = group_start;
            while ne_idx < group_end {
                let ne_atom = &atoms[order[ne_idx] as usize];
                if ne_atom.op() == ConstraintOp::Ne && ne_atom.is_single_valued() {
                    let target = ne_atom.val_lo as f64;
                    let mut u_idx = group_start;
                    while u_idx < group_end {
                        let upper = &atoms[order[u_idx] as usize];
                        if u_idx != ne_idx
                            && upper.is_single_valued()
                            && upper.op() != ConstraintOp::Ne
                            && upper.op() != ConstraintOp::DiffLe
                            && units_compatible(ne_atom.unit(), upper.unit())
                            && (upper.val_hi as f64 - target).abs()
                                <= pair_eps(upper.val_hi as f64, target)
                        {
                            let mut l_idx = group_start;
                            while l_idx < group_end {
                                let lower = &atoms[order[l_idx] as usize];
                                if l_idx != ne_idx
                                    && l_idx != u_idx
                                    && lower.is_single_valued()
                                    && lower.op() != ConstraintOp::Ne
                                    && lower.op() != ConstraintOp::DiffLe
                                    && units_compatible(ne_atom.unit(), lower.unit())
                                    && (lower.val_lo as f64 - target).abs()
                                        <= pair_eps(lower.val_lo as f64, target)
                                {
                                    let ov_from = ne_atom
                                        .valid_from_day
                                        .max(upper.valid_from_day)
                                        .max(lower.valid_from_day);
                                    let ov_to = ne_atom
                                        .valid_to_day
                                        .min(upper.valid_to_day)
                                        .min(lower.valid_to_day);
                                    if ov_from <= ov_to {
                                        let mut ids = vec![upper.dense_id];
                                        if !ids.contains(&lower.dense_id) {
                                            ids.push(lower.dense_id);
                                        }
                                        if !ids.contains(&ne_atom.dense_id) {
                                            ids.push(ne_atom.dense_id);
                                        }
                                        return SatResult::Unsat(UnsatWitness {
                                            kind: UnsatKind::DisjointValueInterval {
                                                subj_hash32: key.0,
                                                prop_id: key.1,
                                                overlap_from_day: ov_from,
                                                overlap_to_day: ov_to,
                                            },
                                            witness_dense_ids: ids,
                                        });
                                    }
                                }
                                l_idx += 1;
                            }
                        }
                        u_idx += 1;
                    }
                }
                ne_idx += 1;
            }
        }

        group_start = group_end;
    }

    if n_diffs == 0 && !has_inline_diff {
        return SatResult::Sat;
    }

    // ------------------------------------------------------------------------
    // Pass 2: Stack Bellman-Ford Difference-Logic Negative Cycle Detection
    //         Constraint `x_u - x_v <= c` <=> directed edge `v -> u` weight `c`
    // ------------------------------------------------------------------------
    let mut vars = [0u32; MAX_GRAPH_NODES];
    let mut num_vars = 1usize; // node 0 = virtual zero variable x_0 = 0
    let mut edges = [StackEdge::default(); MAX_GRAPH_EDGES];
    let mut num_edges = 0usize;

    for dc in diff_edges {
        if !dc.max_diff.is_finite() || num_edges >= MAX_GRAPH_EDGES {
            continue;
        }
        let u_key = dc.var_u & SAFE_HASH30_MASK;
        let v_key = dc.var_v & SAFE_HASH30_MASK;
        let (Some(u_node), Some(v_node)) = (
            intern_var(&mut vars, &mut num_vars, u_key),
            intern_var(&mut vars, &mut num_vars, v_key),
        ) else {
            continue;
        };
        edges[num_edges] = StackEdge {
            from: v_node,
            to: u_node,
            weight: dc.max_diff as f64,
            dense_id: dc.dense_id,
            valid_from: dc.valid_from_day,
            valid_to: dc.valid_to_day,
        };
        num_edges += 1;
    }

    for atom in atoms {
        if atom.op() == ConstraintOp::DiffLe {
            if !atom.val_hi.is_finite() || num_edges >= MAX_GRAPH_EDGES {
                continue;
            }
            let u_key = difference_var_key(atom.subj_hash32, atom.prop_id);
            let Some(v_key) = atom.diff_rhs_var_hash32() else {
                continue;
            };
            let (Some(u_node), Some(v_node)) = (
                intern_var(&mut vars, &mut num_vars, u_key),
                intern_var(&mut vars, &mut num_vars, v_key),
            ) else {
                continue;
            };
            edges[num_edges] = StackEdge {
                from: v_node,
                to: u_node,
                weight: atom.val_hi as f64,
                dense_id: atom.dense_id,
                valid_from: atom.valid_from_day,
                valid_to: atom.valid_to_day,
            };
            num_edges += 1;
        }
    }

    if num_edges == 0 {
        return SatResult::Sat;
    }

    // Anchor unary bounds (`x_u <= hi` -> `0 -> u` weight `hi`; `x_u >= lo` -> `u -> 0` weight `-lo`)
    // for variables participating in the difference-logic graph.
    for atom in atoms {
        if matches!(atom.op(), ConstraintOp::DiffLe | ConstraintOp::Ne) {
            continue;
        }
        let key_exact = difference_var_key(atom.subj_hash32, atom.prop_id);
        let node = find_interned_var(&vars, num_vars, key_exact).or_else(|| {
            if atom.prop_id != 0 {
                find_interned_var(&vars, num_vars, atom.subj_hash32 & SAFE_HASH30_MASK)
            } else {
                None
            }
        });
        let Some(u_node) = node else {
            continue;
        };

        if atom.val_hi.is_finite() && num_edges < MAX_GRAPH_EDGES {
            let mut hi = atom.val_hi as f64;
            if atom.is_strict_hi() {
                hi -= (hi.abs() * REL_EPS).max(REL_EPS);
            }
            edges[num_edges] = StackEdge {
                from: 0,
                to: u_node,
                weight: hi,
                dense_id: atom.dense_id,
                valid_from: atom.valid_from_day,
                valid_to: atom.valid_to_day,
            };
            num_edges += 1;
        }
        if atom.val_lo.is_finite() && num_edges < MAX_GRAPH_EDGES {
            let mut neg_lo = -(atom.val_lo as f64);
            if atom.is_strict_lo() {
                neg_lo -= (neg_lo.abs() * REL_EPS).max(REL_EPS);
            }
            edges[num_edges] = StackEdge {
                from: u_node,
                to: 0,
                weight: neg_lo,
                dense_id: atom.dense_id,
                valid_from: atom.valid_from_day,
                valid_to: atom.valid_to_day,
            };
            num_edges += 1;
        }
    }

    // Collect distinct `valid_from` Helly test points across all graph edges.
    let mut probe_days = [0i16; MAX_GRAPH_EDGES];
    let mut num_probes = 0usize;
    let mut e_i = 0usize;
    while e_i < num_edges {
        let day = edges[e_i].valid_from;
        let mut seen = false;
        let mut p_i = 0usize;
        while p_i < num_probes {
            if probe_days[p_i] == day {
                seen = true;
                break;
            }
            p_i += 1;
        }
        if !seen {
            probe_days[num_probes] = day;
            num_probes += 1;
        }
        e_i += 1;
    }

    let mut p_idx = 0usize;
    while p_idx < num_probes {
        let day = probe_days[p_idx];
        if let Some(witness) =
            bellman_ford_at_day(&edges[..num_edges], num_vars, day)
        {
            return SatResult::Unsat(witness);
        }
        p_idx += 1;
    }

    SatResult::Sat
}

fn bellman_ford_at_day(
    edges: &[StackEdge],
    num_vars: usize,
    probe_day: i16,
) -> Option<UnsatWitness> {
    // Initialize all potentials to 0.0 (equivalent to a super-source connected to every vertex with weight 0).
    let mut dist = [0.0f64; MAX_GRAPH_NODES];
    let mut pred_node = [u16::MAX; MAX_GRAPH_NODES];
    let mut pred_edge = [u16::MAX; MAX_GRAPH_NODES];

    let mut last_relaxed_node = u16::MAX;
    let mut iter = 0usize;
    while iter < num_vars {
        let mut changed = false;
        last_relaxed_node = u16::MAX;
        for (e_idx, e) in edges.iter().enumerate() {
            if probe_day < e.valid_from || probe_day > e.valid_to {
                continue;
            }
            let u = e.from as usize;
            let v = e.to as usize;
            let cand = dist[u] + e.weight;
            if cand + CYCLE_NEG_TOL < dist[v] {
                dist[v] = cand;
                pred_node[v] = e.from;
                pred_edge[v] = e_idx as u16;
                changed = true;
                last_relaxed_node = e.to;
            }
        }
        if !changed {
            return None;
        }
        iter += 1;
    }

    if last_relaxed_node == u16::MAX {
        return None;
    }

    // Walk back `num_vars` steps to guarantee `anchor` lies strictly on the negative cycle.
    let mut anchor = last_relaxed_node as usize;
    let mut step = 0usize;
    while step < num_vars {
        let pn = pred_node[anchor];
        if pn == u16::MAX {
            return None;
        }
        anchor = pn as usize;
        step += 1;
    }

    // Extract the exact simple negative cycle in forward/reverse predecessor order.
    let mut cycle_edges = [0u16; MAX_GRAPH_NODES];
    let mut cycle_len = 0usize;
    let mut visited_pos = [usize::MAX; MAX_GRAPH_NODES];
    let mut cur = anchor;

    loop {
        if visited_pos[cur] != usize::MAX {
            let start_pos = visited_pos[cur];
            let slice = &cycle_edges[start_pos..cycle_len];
            let mut total_weight = 0.0f64;
            let mut ov_from = VALID_DAY_MIN;
            let mut ov_to = VALID_DAY_MAX;
            let mut ids: Vec<u32> = Vec::with_capacity(slice.len());

            // Reverse so edges follow directed cycle progression.
            for &ei in slice.iter().rev() {
                let edge = &edges[ei as usize];
                total_weight += edge.weight;
                ov_from = ov_from.max(edge.valid_from);
                ov_to = ov_to.min(edge.valid_to);
                if !ids.contains(&edge.dense_id) {
                    ids.push(edge.dense_id);
                }
            }
            return Some(UnsatWitness {
                kind: UnsatKind::NegativeDifferenceCycle {
                    cycle_weight: total_weight,
                    overlap_from_day: ov_from,
                    overlap_to_day: ov_to,
                },
                witness_dense_ids: ids,
            });
        }
        if cycle_len >= MAX_GRAPH_NODES {
            return None;
        }
        visited_pos[cur] = cycle_len;
        let pe = pred_edge[cur];
        let pn = pred_node[cur];
        if pe == u16::MAX || pn == u16::MAX {
            return None;
        }
        cycle_edges[cycle_len] = pe;
        cycle_len += 1;
        cur = pn as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::constraint_atoms::{compile_batch_constraint_atoms, compile_constraint_atoms};

    #[test]
    fn detects_allen_overlap_disjoint_value_and_allows_disjoint_dates() {
        let clash = compile_batch_constraint_atoms(&[
            (14, "ValveA.pressure <= 14.0 MPa (from 2026-01 to 2026-06)"),
            (88, "ValveA.pressure >= 14_820 kPa (from 2026-05 to 2026-12)"),
        ]);
        let res = check_neighborhood_satisfiability(&clash, &[]);
        assert!(res.is_unsat(), "{res:?}");
        assert_eq!(res.witness().unwrap().witness_dense_ids, vec![14, 88]);

        let non_overlapping = compile_batch_constraint_atoms(&[
            (14, "ValveA.pressure <= 14.0 MPa (from 2026-01 to 2026-04)"),
            (88, "ValveA.pressure >= 14_820 kPa (from 2026-05 to 2026-12)"),
        ]);
        assert!(check_neighborhood_satisfiability(&non_overlapping, &[]).is_sat());
    }

    #[test]
    fn detects_strict_boundary_and_ne_violations() {
        let strict_clash = compile_batch_constraint_atoms(&[
            (1, "バルブAの最大圧力は 14.82 MPa 未満"),
            (2, "バルブAの最大圧力は 14820 kPa 以上"),
        ]);
        assert!(check_neighborhood_satisfiability(&strict_clash, &[]).is_unsat());

        let ne_clash = compile_batch_constraint_atoms(&[
            (3, "Port.number == 8080"),
            (4, "Port.number != 8080"),
        ]);
        let res = check_neighborhood_satisfiability(&ne_clash, &[]);
        assert_eq!(res.witness().unwrap().witness_dense_ids, vec![3, 4]);
    }

    #[test]
    fn detects_3hop_bellman_ford_negative_cycle_and_grounded_bounds() {
        // Pure 3-hop cycle: (x1 - x2 <= -10) + (x2 - x3 <= -15) + (x3 - x1 <= 20) => 0 <= -5 UNSAT
        let edges = [
            DifferenceConstraint::unbounded(101, 1, 2, -10.0),
            DifferenceConstraint::unbounded(102, 2, 3, -15.0),
            DifferenceConstraint::unbounded(103, 3, 1, 20.0),
        ];
        let res = check_neighborhood_satisfiability(&[], &edges);
        assert!(res.is_unsat(), "{res:?}");
        let w = res.witness().unwrap();
        assert_eq!(w.witness_dense_ids.len(), 3);
        assert!(
            w.witness_dense_ids.contains(&101)
                && w.witness_dense_ids.contains(&102)
                && w.witness_dense_ids.contains(&103)
        );

        // Compiled inline text difference constraints + unary bounds:
        // t_start >= 100 ms, t_mid - t_start >= 30 ms, t_end - t_mid >= 25 ms, t_end <= 140 ms
        let mixed = [
            compile_constraint_atoms(201, "t_start >= 100 ms")[0],
            compile_constraint_atoms(202, "t_mid - t_start >= 30 ms")[0],
            compile_constraint_atoms(203, "t_end - t_mid >= 25 ms")[0],
            compile_constraint_atoms(204, "t_end <= 140 ms")[0],
        ];
        let res2 = check_neighborhood_satisfiability(&mixed, &[]);
        assert!(res2.is_unsat(), "{res2:?}");
        assert_eq!(res2.witness().unwrap().witness_dense_ids.len(), 4);
    }
}
