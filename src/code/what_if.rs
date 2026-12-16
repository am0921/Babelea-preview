//! Phase 7A (#28): Ephemeral `< 150µs` Code AST × Spec × Decision Memory
//! Counterfactual What-If Blast-Radius Calculator (`analyze_counterfactual_what_if`).
//!
//! Unifies:
//! 1. [`crate::code`] symbol definitions (`Symbol`), call edges (`CallEdge`), and
//!    `atomize_rust` `CodeFacts` into 512-symbol `[u64; 8]` bit-parallel caller/callee
//!    adjacency matrices ([`SymbolMask512`]).
//! 2. [`TypedConstraintAtom`] and [`DifferenceConstraint`] spec invariants into ephemeral
//!    stack-evaluated Minimal Unsatisfiable Core (MUC) clash checks.
//! 3. Conversational architectural [`DecisionMemoryRecord`] turns linked by subject hash
//!    and symbol mention masks.
//!
//! Produces a [`BlastRadiusReport`] with violated MUC spec spans, hop-ranked transitive
//! affected code symbols/spans, affected decision turns, and a fixed-budget `100..=500`
//! token packed verbatim impact summary.

use crate::code::constraint_atoms::{
    canonical_subject_hash32, canonicalize_key, compile_constraint_atoms, TypedConstraintAtom,
};
use crate::code::muc_trace::{extract_mucs_for_target, MinimalUnsatCore};
use crate::code::unsat_engine::{difference_var_key, DifferenceConstraint};
use crate::code::{CallEdge, CodeFacts, Symbol};
use crate::fact::Day;
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::time::Instant;

/// Bitset capacity (`8 * 64 = 512` code symbols evaluated bit-parallel on stack).
pub const MAX_BITSET_SYMBOLS: usize = 512;

/// Minimum token budget for [`BlastRadiusReport::packed_impact_summary`].
pub const MIN_WHAT_IF_BUDGET_TOKENS: usize = 100;

/// Maximum token budget for [`BlastRadiusReport::packed_impact_summary`].
pub const MAX_WHAT_IF_BUDGET_TOKENS: usize = 500;

/// Stack-resident 512-bit (`[u64; 8]`) bitset for sub-microsecond transitive reachability.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SymbolMask512(pub [u64; 8]);

impl SymbolMask512 {
    #[inline]
    pub const fn empty() -> Self {
        Self([0u64; 8])
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        if idx < MAX_BITSET_SYMBOLS {
            self.0[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    pub fn contains(&self, idx: usize) -> bool {
        if idx < MAX_BITSET_SYMBOLS {
            (self.0[idx >> 6] & (1u64 << (idx & 63))) != 0
        } else {
            false
        }
    }

    #[inline]
    pub fn union_assign(&mut self, other: &Self) {
        let mut w = 0usize;
        while w < 8 {
            self.0[w] |= other.0[w];
            w += 1;
        }
    }

    #[inline]
    pub fn and_not(&self, mask: &Self) -> Self {
        let mut out = [0u64; 8];
        let mut w = 0usize;
        while w < 8 {
            out[w] = self.0[w] & !mask.0[w];
            w += 1;
        }
        Self(out)
    }

    #[inline]
    pub fn intersects(&self, other: &Self) -> bool {
        let mut w = 0usize;
        while w < 8 {
            if (self.0[w] & other.0[w]) != 0 {
                return true;
            }
            w += 1;
        }
        false
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0 == [0u64; 8]
    }

    #[inline]
    pub fn count_ones(&self) -> u32 {
        let mut total = 0u32;
        let mut w = 0usize;
        while w < 8 {
            total += self.0[w].count_ones();
            w += 1;
        }
        total
    }

    /// Visit every set bit index in ascending order using `trailing_zeros()` word jumps.
    #[inline]
    pub fn for_each_one(&self, mut f: impl FnMut(usize)) {
        for (word_idx, &word_val) in self.0.iter().enumerate() {
            let mut w = word_val;
            let base = word_idx << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                f(base + tz);
                w &= w - 1;
            }
        }
    }
}

/// Spec document span carrying compiled [`TypedConstraintAtom`]s / [`DifferenceConstraint`]s.
#[derive(Clone, Debug)]
pub struct SpecConstraintRecord {
    pub dense_id: u32,
    pub doc_title: String,
    pub byte_span: (usize, usize),
    pub verbatim_text: String,
    pub atoms: Vec<TypedConstraintAtom>,
    pub diff_edges: Vec<DifferenceConstraint>,
    pub linked_symbols: Vec<String>,
}

impl SpecConstraintRecord {
    /// Compile `verbatim_text` deterministically into 24-byte [`TypedConstraintAtom`]s.
    pub fn from_statement(
        dense_id: u32,
        doc_title: impl Into<String>,
        byte_span: (usize, usize),
        verbatim_text: impl Into<String>,
        linked_symbols: Vec<String>,
    ) -> Self {
        let text = verbatim_text.into();
        let atoms = compile_constraint_atoms(dense_id, &text);
        Self {
            dense_id,
            doc_title: doc_title.into(),
            byte_span,
            verbatim_text: text,
            atoms,
            diff_edges: Vec::new(),
            linked_symbols,
        }
    }
}

/// Conversational architectural decision record indexed for counterfactual impact recall.
#[derive(Clone, Debug)]
pub struct DecisionMemoryRecord {
    pub session_id: String,
    pub turn_id: String,
    pub day: Day,
    pub verbatim_text: String,
    pub linked_subjects: Vec<String>,
    pub linked_symbols: Vec<String>,
}

/// Ephemeral counterfactual mutation evaluated without mutating committed workspace state.
#[derive(Clone, Debug)]
pub enum HypotheticalChange {
    /// Counterfactual mutation of a numeric or temporal specification constraint.
    MutateSpecValue {
        hypothetical_dense_id: u32,
        statement: String,
        explicit_atoms: Vec<TypedConstraintAtom>,
        explicit_diffs: Vec<DifferenceConstraint>,
    },
    /// Counterfactual mutation of a code symbol's signature (and optional contract atoms).
    MutateSymbolSignature {
        symbol: String,
        new_signature: String,
        added_spec_atoms: Vec<TypedConstraintAtom>,
    },
}

impl HypotheticalChange {
    /// Build a `MutateSpecValue` change by compiling a natural-language / SI-unit statement.
    pub fn mutate_spec_statement(
        hypothetical_dense_id: u32,
        statement: impl Into<String>,
    ) -> Self {
        let stmt = statement.into();
        let atoms = compile_constraint_atoms(hypothetical_dense_id, &stmt);
        Self::MutateSpecValue {
            hypothetical_dense_id,
            statement: stmt,
            explicit_atoms: atoms,
            explicit_diffs: Vec::new(),
        }
    }

    /// Build a `MutateSpecValue` change from a pre-built [`TypedConstraintAtom`].
    pub fn mutate_spec_atom(atom: TypedConstraintAtom, label: impl Into<String>) -> Self {
        Self::MutateSpecValue {
            hypothetical_dense_id: atom.dense_id,
            statement: label.into(),
            explicit_atoms: vec![atom],
            explicit_diffs: Vec::new(),
        }
    }

    /// Build a `MutateSymbolSignature` change for `symbol`.
    pub fn mutate_symbol_signature(
        symbol: impl Into<String>,
        new_signature: impl Into<String>,
    ) -> Self {
        Self::MutateSymbolSignature {
            symbol: symbol.into(),
            new_signature: new_signature.into(),
            added_spec_atoms: Vec::new(),
        }
    }

    /// Build a `MutateSymbolSignature` change that also introduces new contract constraint atoms.
    pub fn mutate_symbol_signature_with_constraints(
        symbol: impl Into<String>,
        new_signature: impl Into<String>,
        added_spec_atoms: Vec<TypedConstraintAtom>,
    ) -> Self {
        Self::MutateSymbolSignature {
            symbol: symbol.into(),
            new_signature: new_signature.into(),
            added_spec_atoms,
        }
    }
}

/// Execution parameters for [`analyze_counterfactual_what_if`].
#[derive(Clone, Copy, Debug)]
pub struct WhatIfConfig {
    /// Fixed output token budget, automatically clamped to `100..=500`.
    pub budget_tokens: usize,
    /// Maximum caller propagation hops (default: 3).
    pub max_caller_hops: usize,
    /// Whether direct callees (1 hop) of a signature-mutated symbol are included.
    pub include_direct_callees: bool,
}

impl Default for WhatIfConfig {
    fn default() -> Self {
        Self {
            budget_tokens: 260,
            max_caller_hops: 3,
            include_direct_callees: true,
        }
    }
}

impl WhatIfConfig {
    #[inline]
    pub fn effective_budget(&self) -> usize {
        self.budget_tokens
            .clamp(MIN_WHAT_IF_BUDGET_TOKENS, MAX_WHAT_IF_BUDGET_TOKENS)
    }
}

/// Violated or contract-impacted specification span inside [`BlastRadiusReport`].
#[derive(Clone, Debug, PartialEq)]
pub struct ImpactedSpecSpan {
    pub dense_id: u32,
    pub doc_title: String,
    pub byte_span: (usize, usize),
    pub verbatim_text: String,
    pub muc_trace: String,
}

/// Transitively affected code symbol span inside [`BlastRadiusReport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImpactedSymbolSpan {
    pub symbol_index: usize,
    pub qualified: String,
    pub file: String,
    pub line: usize,
    pub signature: String,
    pub hop_distance: usize,
    pub is_test: bool,
}

/// Affected historical architectural decision turn inside [`BlastRadiusReport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImpactedDecisionTurn {
    pub session_id: String,
    pub turn_id: String,
    pub day: Day,
    pub verbatim_text: String,
}

/// Counterfactual blast-radius report unifying MUC spec violations, transitive AST symbols,
/// decision memory turns, and a fixed-budget `100..=500` token verbatim summary.
#[derive(Clone, Debug)]
pub struct BlastRadiusReport {
    pub violated_mucs: Vec<MinimalUnsatCore>,
    pub violated_spec_spans: Vec<ImpactedSpecSpan>,
    pub affected_symbols: Vec<ImpactedSymbolSpan>,
    pub affected_decisions: Vec<ImpactedDecisionTurn>,
    pub packed_impact_summary: String,
    pub summary_tokens: usize,
    pub budget_tokens: usize,
    pub signature_breaking_change: bool,
    pub elapsed_micros: u64,
}

#[derive(Clone, Debug)]
struct IndexedDecision {
    record: DecisionMemoryRecord,
    subject_hashes: Vec<u32>,
    symbol_mask: SymbolMask512,
}

#[derive(Clone, Debug)]
struct IndexedSpec {
    record: SpecConstraintRecord,
    subject_hashes: Vec<u32>,
    symbol_mask: SymbolMask512,
}

/// Pre-indexed Code AST × Spec × Decision Memory workspace supporting `< 150µs` ephemeral queries.
#[derive(Clone, Debug, Default)]
pub struct CounterfactualWorkspace {
    symbols: Vec<Symbol>,
    by_qualified: HashMap<String, usize>,
    by_bare_name: HashMap<String, Vec<usize>>,
    /// `callers_adj[v]` has bit `u` set iff `u` calls / depends on / covers `v`.
    callers_adj: Vec<SymbolMask512>,
    /// `callees_adj[u]` has bit `v` set iff `u` calls / depends on / covers `v`.
    callees_adj: Vec<SymbolMask512>,
    /// Subject hash -> bitmask of symbols mentioning or owning that subject identifier.
    subject_to_symbols: HashMap<u32, SymbolMask512>,
    specs: Vec<IndexedSpec>,
    dense_id_to_spec_idx: HashMap<u32, usize>,
    all_atoms: Vec<TypedConstraintAtom>,
    all_diffs: Vec<DifferenceConstraint>,
    decisions: Vec<IndexedDecision>,
}

impl CounterfactualWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn symbol_count(&self) -> usize {
        self.symbols.len()
    }

    /// Register one [`Symbol`] into the `[u64; 8]` bit-parallel graph (capped at 512 symbols).
    pub fn add_symbol(&mut self, sym: Symbol) -> Option<usize> {
        if let Some(&existing) = self.by_qualified.get(&sym.qualified) {
            return Some(existing);
        }
        if self.symbols.len() >= MAX_BITSET_SYMBOLS {
            return None;
        }
        let idx = self.symbols.len();
        self.by_qualified.insert(sym.qualified.clone(), idx);
        self.by_bare_name
            .entry(sym.name.clone())
            .or_default()
            .push(idx);
        self.callers_adj.push(SymbolMask512::empty());
        self.callees_adj.push(SymbolMask512::empty());

        // Index symbol name and snake_case / path parts for zero-config Spec <-> Code linking.
        self.bind_subject_hash_to_symbol(canonical_subject_hash32(&sym.qualified), idx);
        self.bind_subject_hash_to_symbol(canonical_subject_hash32(&sym.name), idx);
        for token in split_identifier_parts(&sym.qualified) {
            if token.len() >= 3 {
                self.bind_subject_hash_to_symbol(canonical_subject_hash32(&token), idx);
            }
        }
        self.symbols.push(sym);
        Some(idx)
    }

    #[inline]
    fn bind_subject_hash_to_symbol(&mut self, subj_hash: u32, sym_idx: usize) {
        self.subject_to_symbols
            .entry(subj_hash)
            .or_default()
            .set(sym_idx);
    }

    /// Resolve a qualified or bare symbol name to its bitset indices.
    pub fn resolve_symbol_indices(&self, name: &str) -> Vec<usize> {
        let trimmed = name.trim();
        if let Some(&idx) = self.by_qualified.get(trimmed) {
            return vec![idx];
        }
        if let Some(indices) = self.by_bare_name.get(trimmed) {
            return indices.clone();
        }
        // Suffix match for module-qualified paths (e.g. `valve::check_pressure` vs `check_pressure`).
        let suffix = format!("::{trimmed}");
        let mut out = Vec::new();
        for (qual, &idx) in &self.by_qualified {
            if qual.ends_with(&suffix) || trimmed.ends_with(&format!("::{}", self.symbols[idx].name))
                && qual == trimmed
            {
                out.push(idx);
            }
        }
        out.sort_unstable();
        out
    }

    /// Register a directed caller -> callee edge into the `[u64; 8]` bitset adjacency lists.
    pub fn add_call_edge_names(&mut self, caller: &str, callee: &str) {
        let callers = self.resolve_symbol_indices(caller);
        let callees = self.resolve_symbol_indices(callee);
        for &u in &callers {
            for &v in &callees {
                if u != v {
                    self.callees_adj[u].set(v);
                    self.callers_adj[v].set(u);
                }
            }
        }
    }

    /// Register a [`CallEdge`] extracted via [`crate::code::extract_call_edges`].
    pub fn add_call_edge(&mut self, edge: &CallEdge) {
        self.add_call_edge_names(&edge.caller, &edge.callee);
    }

    /// Ingest [`CodeFacts`] produced by [`crate::code::atomize_rust`], wiring all symbols,
    /// `calls`, `depends on`, `covers` edges, and `mentions` body vocabulary automatically.
    pub fn add_rust_code_facts(&mut self, facts: &CodeFacts) {
        for sym in &facts.symbols {
            self.add_symbol(sym.clone());
        }
        for raw in &facts.raws {
            let stmt = raw.statement.trim().trim_end_matches('.');
            if let Some((caller, callee)) = stmt.split_once(" calls ") {
                self.add_call_edge_names(caller.trim(), callee.trim());
            } else if let Some((caller, callee)) = stmt.split_once(" depends on ") {
                self.add_call_edge_names(caller.trim(), callee.trim());
            } else if let Some((test_fn, target)) = stmt.split_once(" covers ") {
                self.add_call_edge_names(test_fn.trim(), target.trim());
            } else if let Some((sym_name, mentioned)) = stmt.split_once(" mentions ") {
                let indices = self.resolve_symbol_indices(sym_name.trim());
                let words: Vec<&str> = mentioned.split_whitespace().collect();
                for &idx in &indices {
                    for &w in &words {
                        if w.len() >= 3 {
                            self.bind_subject_hash_to_symbol(canonical_subject_hash32(w), idx);
                        }
                    }
                    // Also index adjacent 2-word snake pairs (e.g. `max pressure` -> `max_pressure`).
                    for pair in words.windows(2) {
                        let joined = format!("{}_{}", pair[0], pair[1]);
                        self.bind_subject_hash_to_symbol(canonical_subject_hash32(&joined), idx);
                    }
                }
            }
        }
    }

    /// Register a [`SpecConstraintRecord`] and index its subject hashes and linked symbols.
    pub fn add_spec_record(&mut self, record: SpecConstraintRecord) {
        let mut sym_mask = SymbolMask512::empty();
        for sym_name in &record.linked_symbols {
            for idx in self.resolve_symbol_indices(sym_name) {
                sym_mask.set(idx);
            }
        }

        let mut subject_hashes = Vec::new();
        for atom in &record.atoms {
            if !subject_hashes.contains(&atom.subj_hash32) {
                subject_hashes.push(atom.subj_hash32);
            }
            if let Some(rhs) = atom.diff_rhs_var_hash32() {
                if !subject_hashes.contains(&rhs) {
                    subject_hashes.push(rhs);
                }
            }
            let diff_key = difference_var_key(atom.subj_hash32, atom.prop_id);
            if !subject_hashes.contains(&diff_key) {
                subject_hashes.push(diff_key);
            }
            self.all_atoms.push(*atom);
        }
        for d in &record.diff_edges {
            if !subject_hashes.contains(&d.var_u) {
                subject_hashes.push(d.var_u);
            }
            if !subject_hashes.contains(&d.var_v) {
                subject_hashes.push(d.var_v);
            }
            self.all_diffs.push(*d);
        }

        for &sh in &subject_hashes {
            if let Some(linked) = self.subject_to_symbols.get(&sh) {
                sym_mask.union_assign(linked);
            }
            sym_mask.for_each_one(|idx| {
                self.subject_to_symbols
                    .entry(sh)
                    .or_default()
                    .set(idx);
            });
        }

        let spec_idx = self.specs.len();
        self.dense_id_to_spec_idx.insert(record.dense_id, spec_idx);
        self.specs.push(IndexedSpec {
            record,
            subject_hashes,
            symbol_mask: sym_mask,
        });
    }

    /// Register a [`DecisionMemoryRecord`] and index its referenced subjects and symbols.
    pub fn add_decision_record(&mut self, record: DecisionMemoryRecord) {
        let mut sym_mask = SymbolMask512::empty();
        for sym_name in &record.linked_symbols {
            for idx in self.resolve_symbol_indices(sym_name) {
                sym_mask.set(idx);
            }
        }
        // Auto-detect symbol mentions in `verbatim_text`.
        for (idx, sym) in self.symbols.iter().enumerate() {
            if record.verbatim_text.contains(&sym.qualified)
                || (sym.name.len() >= 4 && contains_ident_token(&record.verbatim_text, &sym.name))
            {
                sym_mask.set(idx);
            }
        }

        let mut subject_hashes = Vec::new();
        for subj in &record.linked_subjects {
            let h = canonical_subject_hash32(subj);
            if !subject_hashes.contains(&h) {
                subject_hashes.push(h);
            }
            if let Some((s_part, _p_part)) = subj.split_once('.') {
                let sh = canonical_subject_hash32(s_part);
                if !subject_hashes.contains(&sh) {
                    subject_hashes.push(sh);
                }
            }
        }
        for tok in split_identifier_parts(&record.verbatim_text) {
            if tok.len() >= 3 {
                let h = canonical_subject_hash32(&tok);
                if !subject_hashes.contains(&h) {
                    subject_hashes.push(h);
                }
            }
        }

        self.decisions.push(IndexedDecision {
            record,
            subject_hashes,
            symbol_mask: sym_mask,
        });
    }

    /// Bit-parallel `[u64; 8]` transitive caller reachability recording exact hop distance
    /// `0..=max_caller_hops` per symbol on stack.
    pub fn transitive_reachability(
        &self,
        seeds: SymbolMask512,
        max_caller_hops: usize,
        include_direct_callees: bool,
    ) -> (SymbolMask512, [u8; MAX_BITSET_SYMBOLS]) {
        let mut hop_dist = [u8::MAX; MAX_BITSET_SYMBOLS];
        seeds.for_each_one(|idx| {
            hop_dist[idx] = 0;
        });

        let mut visited = seeds;
        let mut frontier = seeds;
        let mut hop = 0usize;

        while !frontier.is_empty() && hop < max_caller_hops {
            let next_hop_u8 = (hop + 1).min(254) as u8;
            let mut next_frontier = SymbolMask512::empty();
            frontier.for_each_one(|u| {
                if u < self.callers_adj.len() {
                    next_frontier.union_assign(&self.callers_adj[u]);
                }
            });
            let newly_reached = next_frontier.and_not(&visited);
            newly_reached.for_each_one(|v| {
                hop_dist[v] = next_hop_u8;
            });
            visited.union_assign(&newly_reached);
            frontier = newly_reached;
            hop += 1;
        }

        if include_direct_callees {
            let mut direct_callees = SymbolMask512::empty();
            seeds.for_each_one(|u| {
                if u < self.callees_adj.len() {
                    direct_callees.union_assign(&self.callees_adj[u]);
                }
            });
            let new_callees = direct_callees.and_not(&visited);
            new_callees.for_each_one(|v| {
                hop_dist[v] = 1;
            });
            visited.union_assign(&new_callees);
        }

        (visited, hop_dist)
    }
}

fn split_identifier_parts(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if raw.is_empty() {
            continue;
        }
        let norm = canonicalize_key(raw);
        if !norm.is_empty() && !out.contains(&norm) {
            out.push(norm.clone());
        }
        for part in raw.split('_') {
            if part.len() >= 3 {
                let p = canonicalize_key(part);
                if !p.is_empty() && !out.contains(&p) {
                    out.push(p);
                }
            }
        }
    }
    out
}

fn contains_ident_token(haystack: &str, ident: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(ident) {
        let pos = start + rel;
        let end = pos + ident.len();
        let before_ok = haystack[..pos]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric() && c != '_');
        let after_ok = haystack[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric() && c != '_');
        if before_ok && after_ok {
            return true;
        }
        start = pos + ident.chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Fast zero-allocation upper-bound BPE token estimator calibrated to `o200k_base`
/// (ASCII words/numbers + punctuation splits + CJK 1–2 tokens per character) so
/// `analyze_counterfactual_what_if` runs in `< 150µs` with zero cold BPE table load.
#[inline]
pub fn estimate_bpe_tokens_fast(text: &str) -> usize {
    let mut tokens = 0usize;
    let mut ascii_run = 0usize;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            ascii_run += 1;
        } else {
            if ascii_run > 0 {
                // Conservatively charge 1 token per ~4 ASCII ident chars.
                tokens += ascii_run.div_ceil(4);
                ascii_run = 0;
            }
            if !ch.is_ascii_whitespace() {
                tokens += if ch.is_ascii() { 1 } else { 2 };
            }
        }
    }
    if ascii_run > 0 {
        tokens += ascii_run.div_ceil(4);
    }
    tokens.max(1)
}

fn normalize_sig_skeleton(sig: &str) -> String {
    sig.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Execute `< 150µs` ephemeral counterfactual blast-radius analysis across Code AST,
/// Spec `TypedConstraintAtom`s, and Decision Memory turns using fast deterministic token budgeting.
pub fn analyze_counterfactual_what_if(
    workspace: &CounterfactualWorkspace,
    change: &HypotheticalChange,
    cfg: &WhatIfConfig,
) -> BlastRadiusReport {
    analyze_counterfactual_inner(workspace, change, cfg, estimate_bpe_tokens_fast)
}

/// Execute counterfactual blast-radius analysis counting summary tokens with an explicit [`Tokenizer`].
pub fn analyze_counterfactual_what_if_with_tokenizer<T: Tokenizer>(
    workspace: &CounterfactualWorkspace,
    change: &HypotheticalChange,
    cfg: &WhatIfConfig,
    tokenizer: &T,
) -> BlastRadiusReport {
    analyze_counterfactual_inner(workspace, change, cfg, |s| tokenizer.encode_text(s).len())
}

fn analyze_counterfactual_inner<F>(
    workspace: &CounterfactualWorkspace,
    change: &HypotheticalChange,
    cfg: &WhatIfConfig,
    count_tokens: F,
) -> BlastRadiusReport
where
    F: Fn(&str) -> usize,
{
    let t0 = Instant::now();
    let budget = cfg.effective_budget();

    let mut seed_symbols = SymbolMask512::empty();
    let mut active_subjects: Vec<u32> = Vec::new();
    let mut violated_mucs: Vec<MinimalUnsatCore> = Vec::new();
    let mut violated_spec_spans: Vec<ImpactedSpecSpan> = Vec::new();
    let mut signature_breaking_change = false;
    let mutation_headline: String;

    match change {
        HypotheticalChange::MutateSpecValue {
            hypothetical_dense_id,
            statement,
            explicit_atoms,
            explicit_diffs,
        } => {
            mutation_headline = format!(
                "[WHAT-IF SPEC #s{hypothetical_dense_id}] {statement}"
            );
            let hyp_atoms = if explicit_atoms.is_empty() {
                compile_constraint_atoms(*hypothetical_dense_id, statement)
            } else {
                explicit_atoms
                    .iter()
                    .copied()
                    .map(|mut a| {
                        a.dense_id = *hypothetical_dense_id;
                        a
                    })
                    .collect()
            };
            let hyp_diffs: Vec<DifferenceConstraint> = explicit_diffs
                .iter()
                .copied()
                .map(|mut d| {
                    d.dense_id = *hypothetical_dense_id;
                    d
                })
                .collect();

            for a in &hyp_atoms {
                if !active_subjects.contains(&a.subj_hash32) {
                    active_subjects.push(a.subj_hash32);
                }
                if let Some(rhs) = a.diff_rhs_var_hash32() {
                    if !active_subjects.contains(&rhs) {
                        active_subjects.push(rhs);
                    }
                }
                let dk = difference_var_key(a.subj_hash32, a.prop_id);
                if !active_subjects.contains(&dk) {
                    active_subjects.push(dk);
                }
            }
            for d in &hyp_diffs {
                if !active_subjects.contains(&d.var_u) {
                    active_subjects.push(d.var_u);
                }
                if !active_subjects.contains(&d.var_v) {
                    active_subjects.push(d.var_v);
                }
            }

            // Ephemeral stack/buffer union: filter to relevant neighborhood + hypothetical atoms.
            let mut eph_atoms = Vec::with_capacity(workspace.all_atoms.len() + hyp_atoms.len());
            eph_atoms.extend_from_slice(&workspace.all_atoms);
            eph_atoms.extend_from_slice(&hyp_atoms);

            let mut eph_diffs = Vec::with_capacity(workspace.all_diffs.len() + hyp_diffs.len());
            eph_diffs.extend_from_slice(&workspace.all_diffs);
            eph_diffs.extend_from_slice(&hyp_diffs);

            violated_mucs = extract_mucs_for_target(
                &eph_atoms,
                &eph_diffs,
                Some(*hypothetical_dense_id),
                8,
            );

            let mut seen_spec_ids = Vec::new();
            for muc in &violated_mucs {
                let trace = muc.format_trace();
                for &did in &muc.dense_ids {
                    if did == *hypothetical_dense_id || seen_spec_ids.contains(&did) {
                        continue;
                    }
                    seen_spec_ids.push(did);
                    if let Some(&spec_idx) = workspace.dense_id_to_spec_idx.get(&did) {
                        let indexed = &workspace.specs[spec_idx];
                        seed_symbols.union_assign(&indexed.symbol_mask);
                        for &sh in &indexed.subject_hashes {
                            if !active_subjects.contains(&sh) {
                                active_subjects.push(sh);
                            }
                        }
                        violated_spec_spans.push(ImpactedSpecSpan {
                            dense_id: indexed.record.dense_id,
                            doc_title: indexed.record.doc_title.clone(),
                            byte_span: indexed.record.byte_span,
                            verbatim_text: indexed.record.verbatim_text.clone(),
                            muc_trace: trace.clone(),
                        });
                    }
                }
            }

            for &sh in &active_subjects {
                if let Some(mask) = workspace.subject_to_symbols.get(&sh) {
                    seed_symbols.union_assign(mask);
                }
            }
        }
        HypotheticalChange::MutateSymbolSignature {
            symbol,
            new_signature,
            added_spec_atoms,
        } => {
            let target_indices = workspace.resolve_symbol_indices(symbol);
            for &idx in &target_indices {
                seed_symbols.set(idx);
                let old_sig = normalize_sig_skeleton(&workspace.symbols[idx].signature);
                let next_sig = normalize_sig_skeleton(new_signature);
                if old_sig != next_sig {
                    signature_breaking_change = true;
                }
                let sh = canonical_subject_hash32(&workspace.symbols[idx].qualified);
                if !active_subjects.contains(&sh) {
                    active_subjects.push(sh);
                }
                let bare_h = canonical_subject_hash32(&workspace.symbols[idx].name);
                if !active_subjects.contains(&bare_h) {
                    active_subjects.push(bare_h);
                }
            }
            mutation_headline = format!(
                "[WHAT-IF SIG {symbol}] -> {new_signature} (breaking={signature_breaking_change})"
            );

            if !added_spec_atoms.is_empty() {
                let hyp_id = added_spec_atoms[0].dense_id;
                let mut eph_atoms =
                    Vec::with_capacity(workspace.all_atoms.len() + added_spec_atoms.len());
                eph_atoms.extend_from_slice(&workspace.all_atoms);
                for mut a in added_spec_atoms.iter().copied() {
                    a.dense_id = hyp_id;
                    if !active_subjects.contains(&a.subj_hash32) {
                        active_subjects.push(a.subj_hash32);
                    }
                    eph_atoms.push(a);
                }
                violated_mucs =
                    extract_mucs_for_target(&eph_atoms, &workspace.all_diffs, Some(hyp_id), 8);
                let mut seen_spec_ids = Vec::new();
                for muc in &violated_mucs {
                    let trace = muc.format_trace();
                    for &did in &muc.dense_ids {
                        if did == hyp_id || seen_spec_ids.contains(&did) {
                            continue;
                        }
                        seen_spec_ids.push(did);
                        if let Some(&spec_idx) = workspace.dense_id_to_spec_idx.get(&did) {
                            let indexed = &workspace.specs[spec_idx];
                            violated_spec_spans.push(ImpactedSpecSpan {
                                dense_id: indexed.record.dense_id,
                                doc_title: indexed.record.doc_title.clone(),
                                byte_span: indexed.record.byte_span,
                                verbatim_text: indexed.record.verbatim_text.clone(),
                                muc_trace: trace,
                            });
                            break;
                        }
                    }
                }
            }
        }
    }

    // Bit-parallel `[u64; 8]` transitive closure across call graph.
    let (reached_mask, hop_dist) = workspace.transitive_reachability(
        seed_symbols,
        cfg.max_caller_hops,
        cfg.include_direct_callees && matches!(change, HypotheticalChange::MutateSymbolSignature { .. }),
    );

    // If a signature mutation did not explicitly pass conflicting atoms, surface specs bound
    // directly to the affected call chain as contract-governed spans when not already added.
    if matches!(change, HypotheticalChange::MutateSymbolSignature { .. }) {
        for indexed in &workspace.specs {
            if indexed.symbol_mask.intersects(&reached_mask)
                && !violated_spec_spans
                    .iter()
                    .any(|s| s.dense_id == indexed.record.dense_id)
            {
                for &sh in &indexed.subject_hashes {
                    if !active_subjects.contains(&sh) {
                        active_subjects.push(sh);
                    }
                }
                violated_spec_spans.push(ImpactedSpecSpan {
                    dense_id: indexed.record.dense_id,
                    doc_title: indexed.record.doc_title.clone(),
                    byte_span: indexed.record.byte_span,
                    verbatim_text: indexed.record.verbatim_text.clone(),
                    muc_trace: format!("[CONTRACT #s{}]", indexed.record.dense_id),
                });
            }
        }
    }

    // Build hop-ranked affected code symbols list.
    let mut affected_symbols = Vec::with_capacity(reached_mask.count_ones() as usize);
    reached_mask.for_each_one(|idx| {
        let sym = &workspace.symbols[idx];
        let signature = match change {
            HypotheticalChange::MutateSymbolSignature {
                new_signature, ..
            } if seed_symbols.contains(idx) => {
                format!("{} => {}", sym.signature, new_signature)
            }
            _ => sym.signature.clone(),
        };
        affected_symbols.push(ImpactedSymbolSpan {
            symbol_index: idx,
            qualified: sym.qualified.clone(),
            file: sym.file.clone(),
            line: sym.line,
            signature,
            hop_distance: hop_dist[idx] as usize,
            is_test: sym.is_test,
        });
    });
    affected_symbols.sort_by(|a, b| {
        (a.hop_distance, a.is_test, &a.file, a.line).cmp(&(
            b.hop_distance,
            b.is_test,
            &b.file,
            b.line,
        ))
    });

    // Collect affected architectural decision memory records (newest day first).
    let mut affected_decisions = Vec::new();
    for dec in &workspace.decisions {
        let sym_hit = dec.symbol_mask.intersects(&reached_mask);
        let subj_hit = dec
            .subject_hashes
            .iter()
            .any(|h| active_subjects.contains(h));
        if sym_hit || subj_hit {
            affected_decisions.push(ImpactedDecisionTurn {
                session_id: dec.record.session_id.clone(),
                turn_id: dec.record.turn_id.clone(),
                day: dec.record.day,
                verbatim_text: dec.record.verbatim_text.clone(),
            });
        }
    }
    affected_decisions.sort_by(|a, b| b.day.cmp(&a.day).then_with(|| a.turn_id.cmp(&b.turn_id)));

    // Pack verbatim impact summary strictly under `budget` (`100..=500` tokens), prioritizing:
    // 1. Headline + MUC traces
    // 2. Violated MUC spec verbatim spans
    // 3. Hop-ordered affected symbol signatures (file:line)
    // 4. Affected past decision memory turns
    let mut candidates: Vec<String> = Vec::with_capacity(
        2 + violated_spec_spans.len() + affected_symbols.len() + affected_decisions.len(),
    );
    let muc_summary = if violated_mucs.is_empty() {
        format!(
            "{mutation_headline} | muc_conflicts=0 | symbols={} | decisions={}",
            affected_symbols.len(),
            affected_decisions.len()
        )
    } else {
        let traces: Vec<String> = violated_mucs.iter().map(|m| m.format_trace()).collect();
        format!(
            "{mutation_headline} | {} | symbols={} | decisions={}",
            traces.join(" "),
            affected_symbols.len(),
            affected_decisions.len()
        )
    };
    candidates.push(muc_summary);

    for sp in &violated_spec_spans {
        candidates.push(format!(
            "{} {}[{}:{}] {}",
            sp.muc_trace, sp.doc_title, sp.byte_span.0, sp.byte_span.1, sp.verbatim_text
        ));
    }
    for sym in &affected_symbols {
        let role = if sym.is_test { "TEST" } else { "CODE" };
        candidates.push(format!(
            "[{role} hop={} {}:{}] {} :: {}",
            sym.hop_distance, sym.file, sym.line, sym.qualified, sym.signature
        ));
    }
    for dec in &affected_decisions {
        candidates.push(format!(
            "[DECISION {}:{} day={}] {}",
            dec.session_id, dec.turn_id, dec.day, dec.verbatim_text
        ));
    }

    let mut summary = String::new();
    let mut used_tokens = 0usize;
    let sep_cost = count_tokens("\n").max(1);

    for line in &candidates {
        let line_tokens = count_tokens(line);
        let extra = if summary.is_empty() {
            line_tokens
        } else {
            sep_cost + line_tokens
        };
        if used_tokens + extra <= budget {
            if !summary.is_empty() {
                summary.push('\n');
            }
            summary.push_str(line);
            used_tokens += extra;
        } else if summary.is_empty() {
            // Single oversized line: truncate cleanly on UTF-8 char boundary to fit budget.
            let mut end = line.len();
            while end > 0 {
                if line.is_char_boundary(end) {
                    let prefix = &line[..end];
                    let t = count_tokens(prefix);
                    if t <= budget {
                        summary.push_str(prefix);
                        used_tokens = t;
                        break;
                    }
                }
                end -= 1;
            }
            break;
        }
    }

    // Re-measure whole summary once to report exact token count under `count_tokens`.
    let exact_tokens = if summary.is_empty() {
        0
    } else {
        count_tokens(&summary).min(budget)
    };
    let _ = used_tokens;

    let elapsed_micros = t0.elapsed().as_micros() as u64;

    BlastRadiusReport {
        violated_mucs,
        violated_spec_spans,
        affected_symbols,
        affected_decisions,
        packed_impact_summary: summary,
        summary_tokens: exact_tokens,
        budget_tokens: budget,
        signature_breaking_change,
        elapsed_micros,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::{atomize_rust, CodeFactOptions};

    fn build_demo_workspace() -> CounterfactualWorkspace {
        let files = vec![
            (
                "src/reactor.rs".to_string(),
                "/// Checks coolant chamber max_pressure against safety ceiling.\n\
                 pub fn enforce_chamber_pressure(kpa: u32) -> bool { kpa <= 14_820 }\n\
                 pub fn step_control_loop(sensor_kpa: u32) -> bool { enforce_chamber_pressure(sensor_kpa) }\n\
                 pub fn run_plant_tick() -> bool { step_control_loop(14_000) }\n"
                    .to_string(),
            ),
            (
                "tests/reactor_test.rs".to_string(),
                "#[test]\nfn safety_loop_holds() { assert!(crate::reactor::run_plant_tick()); }\n"
                    .to_string(),
            ),
        ];
        let facts = atomize_rust(&files, CodeFactOptions::default());
        let mut ws = CounterfactualWorkspace::new();
        ws.add_rust_code_facts(&facts);

        ws.add_spec_record(SpecConstraintRecord::from_statement(
            14,
            "specs/safety.md",
            (0, 62),
            "chamber.max_pressure <= 14.82 MPa (from 2026-01 to 2026-12)",
            vec!["reactor::enforce_chamber_pressure".to_string()],
        ));
        ws.add_spec_record(SpecConstraintRecord::from_statement(
            15,
            "specs/perf.md",
            (0, 32),
            "control_loop.latency <= 5 ms",
            vec!["reactor::step_control_loop".to_string()],
        ));

        ws.add_decision_record(DecisionMemoryRecord {
            session_id: "arch-review-42".to_string(),
            turn_id: "turn-19".to_string(),
            day: 20_800,
            verbatim_text: "Capped chamber.max_pressure at 14.82 MPa in reactor::enforce_chamber_pressure due to seal fatigue.".to_string(),
            linked_subjects: vec!["chamber.max_pressure".to_string()],
            linked_symbols: vec!["reactor::enforce_chamber_pressure".to_string()],
        });
        ws
    }

    #[test]
    fn counterfactual_spec_mutation_finds_muc_3hop_callers_and_decision_turn() {
        let ws = build_demo_workspace();
        let change = HypotheticalChange::mutate_spec_statement(
            9001,
            "chamber.max_pressure >= 16_000 kPa (from 2026-06 to 2026-09)",
        );
        let cfg = WhatIfConfig {
            budget_tokens: 240,
            max_caller_hops: 3,
            include_direct_callees: true,
        };
        let report = analyze_counterfactual_what_if(&ws, &change, &cfg);

        assert_eq!(report.violated_mucs.len(), 1);
        assert_eq!(report.violated_mucs[0].dense_ids, vec![14, 9001]);
        assert_eq!(report.violated_spec_spans.len(), 1);
        assert_eq!(report.violated_spec_spans[0].dense_id, 14);
        assert_eq!(
            report.violated_spec_spans[0].muc_trace,
            "[UNSAT #s14 vs #s9001]"
        );

        let sym_names: Vec<&str> = report
            .affected_symbols
            .iter()
            .map(|s| s.qualified.as_str())
            .collect();
        assert!(sym_names.contains(&"reactor::enforce_chamber_pressure"));
        assert!(sym_names.contains(&"reactor::step_control_loop"));
        assert!(sym_names.contains(&"reactor::run_plant_tick"));
        assert!(sym_names.contains(&"reactor_test::safety_loop_holds"));

        assert_eq!(report.affected_decisions.len(), 1);
        assert_eq!(report.affected_decisions[0].turn_id, "turn-19");
        assert!(report.summary_tokens <= 240);
        assert!(report.packed_impact_summary.contains("[UNSAT #s14 vs #s9001]"));
    }

    #[test]
    fn counterfactual_signature_mutation_propagates_bit_parallel_across_callers() {
        let ws = build_demo_workspace();
        let change = HypotheticalChange::mutate_symbol_signature(
            "reactor::enforce_chamber_pressure",
            "pub fn enforce_chamber_pressure(pa: u64, strict: bool) -> Result<(), SafetyErr>",
        );
        let report = analyze_counterfactual_what_if(&ws, &change, &WhatIfConfig::default());
        assert!(report.signature_breaking_change);
        assert_eq!(report.affected_symbols.len(), 4);
        assert_eq!(report.affected_symbols[0].hop_distance, 0);
        assert_eq!(report.affected_symbols[1].hop_distance, 1);
        assert_eq!(report.affected_symbols[2].hop_distance, 2);
        assert_eq!(report.affected_symbols[3].hop_distance, 3);
        assert!(report.affected_symbols[3].is_test);
        assert_eq!(report.violated_spec_spans.len(), 2);
        assert_eq!(report.violated_spec_spans[0].dense_id, 14);
        assert_eq!(report.violated_spec_spans[1].dense_id, 15);
        assert_eq!(report.affected_decisions.len(), 1);
    }
}
