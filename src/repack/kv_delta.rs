//! Phase 6B Sub-Issue #24: KV-Monotonic Prefix Pinning & Tail Δ-Frame.
//!
//! Eliminates multi-turn prefix KV-cache invalidations by sealing the Turn-1
//! packed frame inside [`KvMonotonicSessionLedger::pinned_prefix_bytes`] (`100%`
//! byte-identical across all turns $t \ge 2$) while maintaining:
//! - `pinned_fact_ids`: ordered ledger of all facts injected in $S_{1..t-1}$,
//! - `pinned_bloom40_union`: cumulative 40-bit Content Bloom union across prior turns,
//! - `fact_version_serials`: per-fact monotonic version serials + slot transition map.
//!
//! On Turn $t \ge 2$, [`KvMonotonicSessionLedger::advance_turn`] evaluates
//! conditional marginal gain $\Delta F(s \mid S_{1..t-1})$ against
//! `pinned_bloom40_union` and emits **only** genuinely uncovered spans plus
//! append-only state-transition patches (`[PATCH #s12->#s42]`) bounded within
//! `delta_budget` (`30–80` tokens, or a `0`-token empty delta when prior turns
//! already cover the query).

use std::collections::HashMap;

use crate::fact::{fnv1a, FactId};
use crate::repack::modal_packer::{
    classify_query_modality, compute_content_bloom40_mask, pack_modal_submodular, ModalCandidate,
    ModalPackerConfig, TypedVerbatimSkeleton, BLOOM40_MASK,
};

/// Token overhead charged for the `[PATCH #s{old}->#s{new}] ` prefix header.
pub const PATCH_HEADER_TOKENS: usize = 6;

/// Candidate fact evaluated by [`KvMonotonicSessionLedger`] on Turn 1 or Turn $t \ge 2$.
#[derive(Clone, Debug)]
pub struct KvDeltaCandidate {
    pub fact_id: FactId,
    /// Monotonic version serial for this fact / state revision (default `1`).
    pub version_serial: u64,
    pub relevance: f64,
    pub bloom40: u64,
    pub verbatim_tokens: usize,
    pub skeleton_tokens: Option<usize>,
    pub tier: u8,
    pub source_id: u32,
    pub subject: String,
    pub attribute_key: String,
    pub value: String,
    pub verbatim_span: String,
    pub year_month: String,
    pub valid_from_year: Option<i32>,
    pub valid_to_year: Option<i32>,
    pub is_superseded: bool,
    /// Optional predecessor `fact_id` superseded by this revision (`[PATCH #s{old}->#s{new}]`).
    pub supersedes_fact_id: Option<FactId>,
}

impl KvDeltaCandidate {
    pub fn from_modal(c: &ModalCandidate, version_serial: u64) -> Self {
        Self {
            fact_id: c.fact_id,
            version_serial,
            relevance: c.relevance,
            bloom40: c.bloom40 & BLOOM40_MASK,
            verbatim_tokens: c.verbatim_tokens,
            skeleton_tokens: c.skeleton_tokens,
            tier: c.tier,
            source_id: c.source_id,
            subject: c.subject.clone(),
            attribute_key: c.attribute_key.clone(),
            value: c.value.clone(),
            verbatim_span: c.verbatim_span.clone(),
            year_month: c.year_month.clone(),
            valid_from_year: c.valid_from_year,
            valid_to_year: c.valid_to_year,
            is_superseded: c.is_superseded,
            supersedes_fact_id: c.supersedes_fact_id,
        }
    }

    pub fn to_modal(&self) -> ModalCandidate {
        ModalCandidate {
            fact_id: self.fact_id,
            relevance: self.relevance,
            bloom40: self.bloom40 & BLOOM40_MASK,
            verbatim_tokens: self.verbatim_tokens,
            skeleton_tokens: self.skeleton_tokens,
            tier: self.tier,
            source_id: self.source_id,
            subject: self.subject.clone(),
            attribute_key: self.attribute_key.clone(),
            value: self.value.clone(),
            verbatim_span: self.verbatim_span.clone(),
            year_month: self.year_month.clone(),
            valid_from_year: self.valid_from_year,
            valid_to_year: self.valid_to_year,
            is_superseded: self.is_superseded,
            supersedes_fact_id: self.supersedes_fact_id,
        }
    }
}

/// Configuration for Turn-1 prefix pinning and Turn-2+ tail Δ-Frame budgets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvDeltaConfig {
    /// Turn-1 frozen prefix budget ($B_1 \in [100, 500]$, default `250`).
    pub turn1_prefix_budget: usize,
    /// Turn-$t \ge 2$ tail Δ-Frame token budget ($\Delta B \in [30, 80]$, default `64`).
    pub delta_budget: usize,
    /// Minimum conditional marginal gain $\Delta F(s \mid S_{1..t-1})$ required to admit a
    /// non-patch span on Turn $t \ge 2$. Queries already covered by `pinned_bloom40_union`
    /// fall below this threshold and emit a `0`-token empty delta.
    pub min_conditional_gain: f64,
    /// Weight per uncovered query 40-bit Bloom feature bit in $\Delta F(s \mid S_{1..t-1})$.
    pub weight_new_query_bits: f64,
    /// Weight per uncovered global 40-bit Bloom feature bit in $\Delta F(s \mid S_{1..t-1})$.
    pub weight_new_global_bits: f64,
    /// Weight on base relevance for genuinely uncovered facts (`new_bits > 0`).
    pub weight_novel_relevance: f64,
}

impl Default for KvDeltaConfig {
    fn default() -> Self {
        Self {
            turn1_prefix_budget: 250,
            delta_budget: 64,
            min_conditional_gain: 1.50,
            weight_new_query_bits: 0.95,
            weight_new_global_bits: 0.25,
            weight_novel_relevance: 0.35,
        }
    }
}

/// Append-only state-transition patch overriding a previously pinned fact without mutating
/// the frozen prefix bytes (`[PATCH #s12->#s42] ...`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateTransitionPatch {
    pub old_fact_id: FactId,
    pub new_fact_id: FactId,
    pub new_version_serial: u64,
    pub rendered: String,
    pub token_cost: usize,
}

impl StateTransitionPatch {
    /// Returns the canonical patch marker `[PATCH #s{old}->#s{new}]`.
    pub fn header_tag(&self) -> String {
        format!("[PATCH #s{}->#s{}]", self.old_fact_id, self.new_fact_id)
    }
}

/// Per-turn output emitted by [`KvMonotonicSessionLedger::advance_turn`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvTurnFrame {
    /// 1-indexed turn number (`1` = frozen prefix establishment; `>= 2` = tail Δ-Frame).
    pub turn: u32,
    /// `true` iff `pinned_prefix_bytes` remained 100% byte-identical to Turn 1 (`0` invalidations).
    pub prefix_byte_identical: bool,
    /// Token count of the Turn-1 frozen prefix.
    pub prefix_tokens: usize,
    /// Appended tail Δ-Frame token count (`0` on Turn 1 or when already covered; `<= delta_budget` on Turn 2+).
    pub delta_tokens: usize,
    /// Fact IDs newly injected in this turn (prefix facts on Turn 1; delta/patch facts on Turn 2+).
    pub newly_emitted_fact_ids: Vec<FactId>,
    /// State-transition patches emitted in this turn's tail Δ-Frame.
    pub patches: Vec<StateTransitionPatch>,
    /// Serialized tail Δ-Frame text (`""` on Turn 1 or on a `0`-token covered turn).
    pub tail_delta_payload: String,
}

/// Session-scoped KV-Monotonic Ledger (`Frozen Prefix Pinning + Tail Δ-Frame`).
#[derive(Clone, Debug, Default)]
pub struct KvMonotonicSessionLedger {
    /// Immutable UTF-8 byte sequence of the Turn-1 prefix frame (`0` mutations on Turn 2+).
    pub pinned_prefix_bytes: Vec<u8>,
    /// Ordered list of all `FactId`s injected into the session context across turns $1 \dots t$.
    pub pinned_fact_ids: Vec<FactId>,
    /// Cumulative 40-bit Content Bloom union across all facts injected in turns $1 \dots t$.
    pub pinned_bloom40_union: u64,
    /// Per-fact monotonic version serials recorded across turns $1 \dots t$.
    pub fact_version_serials: HashMap<FactId, u64>,
    /// Number of facts belonging strictly to the frozen Turn-1 prefix.
    pub frozen_prefix_fact_count: usize,
    /// Token count consumed by the frozen Turn-1 prefix.
    pub pinned_prefix_tokens: usize,
    /// Current 1-indexed turn counter (`0` before Turn 1).
    pub turn_count: u32,
    /// Cumulative count of prefix KV-cache invalidations (invariant: always `0`).
    pub prefix_kv_invalidations: usize,
    pinned_prefix_digest: u64,
    /// Maps normalized `(subject, attribute_key)` slot hash -> `(active_fact_id, version_serial)`.
    slot_active_revision: HashMap<u64, (FactId, u64)>,
}

impl KvMonotonicSessionLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the immutable Turn-1 prefix bytes as a `&[u8]` slice.
    #[inline]
    pub fn prefix_bytes(&self) -> &[u8] {
        &self.pinned_prefix_bytes
    }

    /// Returns the slice of `FactId`s frozen inside the Turn-1 prefix.
    #[inline]
    pub fn frozen_prefix_fact_ids(&self) -> &[FactId] {
        &self.pinned_fact_ids[..self.frozen_prefix_fact_count]
    }

    /// Verifies that `pinned_prefix_bytes` is 100% byte-identical to the digest sealed on Turn 1.
    #[inline]
    pub fn verify_prefix_integrity(&self) -> bool {
        if self.turn_count == 0 {
            self.pinned_prefix_bytes.is_empty()
        } else {
            fnv1a(&self.pinned_prefix_bytes) == self.pinned_prefix_digest
        }
    }

    /// Evaluates conditional marginal gain $\Delta F(s \mid S_{1..t-1})$ against `union_bloom40`
    /// and already-pinned `fact_version_serials`.
    ///
    /// Already-injected facts (with `version_serial <= recorded_serial`) and candidates that
    /// uncover zero new 40-bit Content Bloom bits yield `0.0` conditional gain, preventing
    /// redundant re-injection across multi-turn dialogues.
    pub fn conditional_marginal_gain(
        &self,
        cand: &KvDeltaCandidate,
        working_bloom40: u64,
        query_mask40: u64,
        cfg: &KvDeltaConfig,
    ) -> f64 {
        if cand.is_superseded {
            return 0.0;
        }
        if let Some(&prev_serial) = self.fact_version_serials.get(&cand.fact_id) {
            if cand.version_serial <= prev_serial {
                return 0.0;
            }
        }

        let cand_bloom = cand.bloom40 & BLOOM40_MASK;
        let uncovered_global = (!working_bloom40) & cand_bloom;
        let new_global_bits = uncovered_global.count_ones();
        if new_global_bits == 0 {
            return 0.0;
        }
        let new_query_bits = (uncovered_global & query_mask40).count_ones();

        (cfg.weight_new_query_bits * (new_query_bits as f64))
            + (cfg.weight_new_global_bits * (new_global_bits as f64))
            + (cfg.weight_novel_relevance * cand.relevance.max(0.0))
    }

    /// Advances the multi-turn session by one turn:
    /// - **Turn 1**: Packs the initial frame within `cfg.turn1_prefix_budget` and seals
    ///   `pinned_prefix_bytes` permanently.
    /// - **Turn $t \ge 2$**: Preserves `pinned_prefix_bytes` untouched (`0` KV invalidations)
    ///   and packs only state-transition patches (`[PATCH #s12->#s42]`) plus genuinely new
    ///   high-gain spans within `cfg.delta_budget` (`30–80` tokens, or `0` tokens if covered).
    pub fn advance_turn(
        &mut self,
        query: &str,
        candidates: &[KvDeltaCandidate],
        cfg: &KvDeltaConfig,
    ) -> KvTurnFrame {
        if self.turn_count == 0 {
            self.establish_turn1_prefix(query, candidates, cfg)
        } else {
            self.emit_tail_delta_turn(query, candidates, cfg)
        }
    }

    fn establish_turn1_prefix(
        &mut self,
        query: &str,
        candidates: &[KvDeltaCandidate],
        cfg: &KvDeltaConfig,
    ) -> KvTurnFrame {
        let modal_cands: Vec<ModalCandidate> =
            candidates.iter().map(KvDeltaCandidate::to_modal).collect();
        let modality = classify_query_modality(query);
        let mask40 = {
            let m = compute_content_bloom40_mask(query);
            if m == 0 {
                BLOOM40_MASK
            } else {
                m
            }
        };
        let pack_cfg = ModalPackerConfig::with_budget(cfg.turn1_prefix_budget);
        let packed = pack_modal_submodular(modality, mask40, &modal_cands, &pack_cfg);
        let rendered = packed.render_frame(&modal_cands);

        self.pinned_prefix_bytes = rendered.into_bytes();
        self.pinned_prefix_digest = fnv1a(&self.pinned_prefix_bytes);
        self.pinned_prefix_tokens = packed.total_tokens;
        self.turn_count = 1;

        let mut emitted = Vec::with_capacity(packed.verbatim_fact_ids.len() + packed.skeletons.len());
        for &fid in &packed.verbatim_fact_ids {
            emitted.push(fid);
        }
        for sk in &packed.skeletons {
            if !emitted.contains(&sk.fact_id) {
                emitted.push(sk.fact_id);
            }
        }

        for &fid in &emitted {
            if let Some(orig) = candidates.iter().find(|c| c.fact_id == fid) {
                self.record_injected_candidate(orig);
            }
        }
        self.pinned_bloom40_union |= packed.covered_bloom40 & BLOOM40_MASK;
        self.frozen_prefix_fact_count = self.pinned_fact_ids.len();

        KvTurnFrame {
            turn: 1,
            prefix_byte_identical: true,
            prefix_tokens: self.pinned_prefix_tokens,
            delta_tokens: 0,
            newly_emitted_fact_ids: emitted,
            patches: Vec::new(),
            tail_delta_payload: String::new(),
        }
    }

    fn emit_tail_delta_turn(
        &mut self,
        query: &str,
        candidates: &[KvDeltaCandidate],
        cfg: &KvDeltaConfig,
    ) -> KvTurnFrame {
        // Verify frozen prefix immutability BEFORE and AFTER turn processing.
        let intact_before = self.verify_prefix_integrity();
        if !intact_before {
            self.prefix_kv_invalidations += 1;
        }

        self.turn_count = self.turn_count.saturating_add(1);
        let delta_budget = cfg.delta_budget;
        if delta_budget == 0 || candidates.is_empty() {
            return KvTurnFrame {
                turn: self.turn_count,
                prefix_byte_identical: intact_before && self.verify_prefix_integrity(),
                prefix_tokens: self.pinned_prefix_tokens,
                delta_tokens: 0,
                newly_emitted_fact_ids: Vec::new(),
                patches: Vec::new(),
                tail_delta_payload: String::new(),
            };
        }

        let query_mask40 = {
            let m = compute_content_bloom40_mask(query);
            if m == 0 {
                BLOOM40_MASK
            } else {
                m
            }
        };

        let mut working_bloom40 = self.pinned_bloom40_union;
        let mut used_tokens = 0usize;
        let mut emitted_ids: Vec<FactId> = Vec::new();
        let mut patches: Vec<StateTransitionPatch> = Vec::new();
        let mut lines: Vec<String> = Vec::new();
        let mut handled = vec![false; candidates.len()];

        // ====================================================================
        // Phase A: State-Transition Patches (`[PATCH #s12->#s42]`)
        // Detect candidates superseding any already-pinned fact without touching
        // `pinned_prefix_bytes`!
        // ====================================================================
        let mut patch_candidates: Vec<(usize, FactId)> = Vec::new();
        for (idx, c) in candidates.iter().enumerate() {
            if c.is_superseded {
                continue;
            }
            if let Some(&recorded_ser) = self.fact_version_serials.get(&c.fact_id) {
                if c.version_serial <= recorded_ser {
                    handled[idx] = true;
                    continue;
                }
            }
            if let Some(old_id) = self.detect_superseded_pinned_fact(c) {
                patch_candidates.push((idx, old_id));
            }
        }
        // Rank patches by descending relevance.
        patch_candidates.sort_unstable_by(|&(ia, _), &(ib, _)| {
            candidates[ib]
                .relevance
                .total_cmp(&candidates[ia].relevance)
                .then_with(|| candidates[ia].fact_id.cmp(&candidates[ib].fact_id))
        });

        for (idx, old_id) in patch_candidates {
            let rem = delta_budget.saturating_sub(used_tokens);
            let c = &candidates[idx];
            let modal_view = c.to_modal();
            let sk = TypedVerbatimSkeleton::from_candidate(&modal_view);

            let full_patch_cost = PATCH_HEADER_TOKENS + c.verbatim_tokens.max(1);
            let compact_patch_cost = PATCH_HEADER_TOKENS + sk.token_cost;

            let (rendered_patch, patch_cost) = if full_patch_cost <= rem && full_patch_cost <= 36 {
                (
                    format!(
                        "[PATCH #s{}->#s{}] {}",
                        old_id, c.fact_id, c.verbatim_span
                    ),
                    full_patch_cost,
                )
            } else if compact_patch_cost <= rem {
                (
                    format!("[PATCH #s{}->#s{}] {}", old_id, c.fact_id, sk.rendered),
                    compact_patch_cost,
                )
            } else {
                continue;
            };

            used_tokens += patch_cost;
            working_bloom40 |= c.bloom40 & BLOOM40_MASK;
            handled[idx] = true;
            emitted_ids.push(c.fact_id);
            lines.push(rendered_patch.clone());
            patches.push(StateTransitionPatch {
                old_fact_id: old_id,
                new_fact_id: c.fact_id,
                new_version_serial: c.version_serial,
                rendered: rendered_patch,
                token_cost: patch_cost,
            });
            self.record_injected_candidate(c);
        }

        // ====================================================================
        // Phase B: Conditional Submodular Greedy over Genuinely Uncovered Spans
        // ====================================================================
        loop {
            let rem = delta_budget.saturating_sub(used_tokens);
            if rem < 6 {
                break;
            }

            let mut best_choice: Option<(usize, bool, usize, f64)> = None;
            let mut best_ratio = 0.0f64;

            for (idx, c) in candidates.iter().enumerate() {
                if handled[idx] || c.is_superseded {
                    continue;
                }
                let gain = self.conditional_marginal_gain(c, working_bloom40, query_mask40, cfg);
                if gain < cfg.min_conditional_gain {
                    continue;
                }

                let v_cost = c.verbatim_tokens.max(1);
                if v_cost <= rem {
                    let ratio = gain / (v_cost as f64);
                    if ratio > best_ratio {
                        best_ratio = ratio;
                        best_choice = Some((idx, true, v_cost, gain));
                    }
                } else {
                    // When full verbatim exceeds remaining tight delta_budget (30-80 tok),
                    // fall back cleanly to a 6-8 token TypedVerbatimSkeleton if it fits!
                    let sk = TypedVerbatimSkeleton::from_candidate(&c.to_modal());
                    if sk.token_cost <= rem {
                        let sk_gain = gain * 0.85;
                        if sk_gain >= cfg.min_conditional_gain {
                            let ratio = sk_gain / (sk.token_cost as f64);
                            if ratio > best_ratio {
                                best_ratio = ratio;
                                best_choice = Some((idx, false, sk.token_cost, sk_gain));
                            }
                        }
                    }
                }
            }

            let Some((chosen_idx, as_verbatim, step_cost, _gain)) = best_choice else {
                break;
            };

            let c = &candidates[chosen_idx];
            if as_verbatim {
                lines.push(c.verbatim_span.clone());
            } else {
                let sk = TypedVerbatimSkeleton::from_candidate(&c.to_modal());
                lines.push(sk.rendered);
            }
            used_tokens += step_cost;
            working_bloom40 |= c.bloom40 & BLOOM40_MASK;
            handled[chosen_idx] = true;
            emitted_ids.push(c.fact_id);
            self.record_injected_candidate(c);
        }

        self.pinned_bloom40_union = working_bloom40 & BLOOM40_MASK;
        let intact_after = self.verify_prefix_integrity();
        if !intact_after {
            self.prefix_kv_invalidations += 1;
        }

        KvTurnFrame {
            turn: self.turn_count,
            prefix_byte_identical: intact_before && intact_after,
            prefix_tokens: self.pinned_prefix_tokens,
            delta_tokens: used_tokens,
            newly_emitted_fact_ids: emitted_ids,
            patches,
            tail_delta_payload: lines.join("\n"),
        }
    }

    fn detect_superseded_pinned_fact(&self, cand: &KvDeltaCandidate) -> Option<FactId> {
        if let Some(old_id) = cand.supersedes_fact_id {
            if old_id != cand.fact_id && self.fact_version_serials.contains_key(&old_id) {
                return Some(old_id);
            }
        }
        if !cand.subject.is_empty() && !cand.attribute_key.is_empty() {
            let slot = slot_key_hash(&cand.subject, &cand.attribute_key);
            if let Some(&(old_id, old_serial)) = self.slot_active_revision.get(&slot) {
                if old_id != cand.fact_id && cand.version_serial > old_serial {
                    return Some(old_id);
                }
            }
        }
        None
    }

    fn record_injected_candidate(&mut self, cand: &KvDeltaCandidate) {
        if !self.fact_version_serials.contains_key(&cand.fact_id) {
            self.pinned_fact_ids.push(cand.fact_id);
        }
        self.fact_version_serials
            .insert(cand.fact_id, cand.version_serial);
        self.pinned_bloom40_union |= cand.bloom40 & BLOOM40_MASK;

        if !cand.subject.is_empty() && !cand.attribute_key.is_empty() && !cand.is_superseded {
            let slot = slot_key_hash(&cand.subject, &cand.attribute_key);
            let should_update = self
                .slot_active_revision
                .get(&slot)
                .is_none_or(|&(_, prev_ser)| cand.version_serial >= prev_ser);
            if should_update {
                self.slot_active_revision
                    .insert(slot, (cand.fact_id, cand.version_serial));
            }
        }
    }
}

fn slot_key_hash(subject: &str, attribute_key: &str) -> u64 {
    let mut buf = Vec::with_capacity(subject.len() + attribute_key.len() + 1);
    for b in subject.bytes() {
        buf.push(b.to_ascii_lowercase());
    }
    buf.push(b':');
    for b in attribute_key.bytes() {
        buf.push(b.to_ascii_lowercase());
    }
    fnv1a(&buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cand(
        fact_id: FactId,
        version_serial: u64,
        slot: (&str, &str, &str),
        span: &str,
        bloom40: u64,
        tokens: usize,
        supersedes: Option<FactId>,
    ) -> KvDeltaCandidate {
        let (subject, attr, value) = slot;
        KvDeltaCandidate {
            fact_id,
            version_serial,
            relevance: 6.0,
            bloom40: bloom40 & BLOOM40_MASK,
            verbatim_tokens: tokens,
            skeleton_tokens: None,
            tier: 3,
            source_id: (fact_id as u32) % 8,
            subject: subject.to_string(),
            attribute_key: attr.to_string(),
            value: value.to_string(),
            verbatim_span: span.to_string(),
            year_month: "2026-12".to_string(),
            valid_from_year: Some(2026),
            valid_to_year: None,
            is_superseded: false,
            supersedes_fact_id: supersedes,
        }
    }

    #[test]
    fn turn1_freezes_prefix_and_turn2_emits_zero_delta_when_covered_then_patch_on_transition() {
        let mut ledger = KvMonotonicSessionLedger::new();
        let cfg = KvDeltaConfig {
            turn1_prefix_budget: 120,
            delta_budget: 60,
            ..KvDeltaConfig::default()
        };

        let f12 = mk_cand(
            12,
            1,
            ("Gateway", "port", "8080"),
            "Gateway listens on port 8080.",
            0b0001_1111,
            18,
            None,
        );
        let f15 = mk_cand(
            15,
            1,
            ("Gateway", "tls", "mTLS"),
            "Gateway enforces mTLS 1.3.",
            0b1110_0000,
            16,
            None,
        );

        // Turn 1: establishes frozen prefix
        let t1 = ledger.advance_turn("What are the Gateway port and tls settings?", &[f12.clone(), f15.clone()], &cfg);
        assert_eq!(t1.turn, 1);
        assert!(t1.prefix_byte_identical);
        assert_eq!(t1.delta_tokens, 0);
        let turn1_prefix_snapshot = ledger.pinned_prefix_bytes.clone();
        assert!(!turn1_prefix_snapshot.is_empty());

        // Turn 2: asks about already-covered facts -> 0-token empty delta, prefix 100% identical!
        let t2 = ledger.advance_turn("Confirm Gateway port and mTLS.", &[f12, f15.clone()], &cfg);
        assert_eq!(t2.turn, 2);
        assert_eq!(t2.delta_tokens, 0);
        assert!(t2.tail_delta_payload.is_empty());
        assert_eq!(ledger.pinned_prefix_bytes, turn1_prefix_snapshot);

        // Turn 3: state transition #s12 -> #s42 + one genuinely new span #s50 within delta_budget=60
        let f42 = mk_cand(
            42,
            2,
            ("Gateway", "port", "9443"),
            "Gateway migrated to port 9443.",
            0b0001_0001_0000_0000,
            14,
            Some(12),
        );
        let f50 = mk_cand(
            50,
            1,
            ("RateLimiter", "burst", "500rps"),
            "RateLimiter allows 500rps burst.",
            0b1110_0000_0000_0000,
            16,
            None,
        );
        let t3 = ledger.advance_turn(
            "What changed on Gateway port and what is RateLimiter burst?",
            &[f15, f42, f50],
            &cfg,
        );
        assert_eq!(t3.turn, 3);
        assert!(t3.prefix_byte_identical);
        assert_eq!(ledger.pinned_prefix_bytes, turn1_prefix_snapshot);
        assert_eq!(ledger.prefix_kv_invalidations, 0);
        assert!(t3.delta_tokens > 0 && t3.delta_tokens <= 60);
        assert_eq!(t3.patches.len(), 1);
        assert!(t3.tail_delta_payload.contains("[PATCH #s12->#s42]"));
        assert!(t3.newly_emitted_fact_ids.contains(&42));
        assert!(t3.newly_emitted_fact_ids.contains(&50));
    }
}
