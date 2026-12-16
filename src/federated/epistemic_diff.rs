//! Phase 8A (#33): $O(N)$ Streaming Epistemic `.bpack` Diff Engine (`babelea diff`).
//!
//! Performs an $O(N_{\text{old}} + N_{\text{new}})$ two-pointer merge scan across two
//! sorted `.bpack` snapshots (or sorted typed-record streams), decoding **only** changed
//! items when a [`Tokenizer`] is supplied (`0` BPE decodes on unchanged surviving facts).
//!
//! Classifies changes into five deterministic epistemic categories:
//! 1. [`AddedFact`] (`AddedFacts`)
//! 2. [`RetractedFact`] (`RetractedFacts`: newly tombstoned, superseded, or missing)
//! 3. [`ValueAndTemporalShift`] (`ValueAndTemporalShifts`: same subject/relation hash,
//!    title anchor, or token template where numeric value, token sequence, or
//!    `valid_from_day..valid_to_day` changed, e.g. `14.82 MPa -> 12.0 MPa`)
//! 4. [`TrustPromotion`] (`TrustPromotions`: e.g. `L0 -> L1` via multi-domain corroboration)
//! 5. [`ContradictionCandidate`] (`ContradictionCandidates`: MUC conflict pairs among
//!    simultaneously live facts with overlapping validity intervals)

use crate::bpack::{Bpack, FactMetaV2, Tombstone};
use crate::fact::{fnv1a, Day, FactId, TokenId};
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;

/// Sentinel stored in `FactMeta` / `FactMetaV2` when a `Day` bound is open (`None`).
const BPACK_DAY_NONE: i32 = i32::MIN;

/// BMAN v3 Biba epistemic trust lattice (`ColdArchive < L0 < L1 < L2 < L3`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrustTier {
    ColdArchive = 0,
    #[default]
    L0 = 1,
    L1 = 2,
    L2 = 3,
    L3 = 4,
}

impl TrustTier {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            TrustTier::ColdArchive => "ColdArchive",
            TrustTier::L0 => "L0",
            TrustTier::L1 => "L1",
            TrustTier::L2 => "L2",
            TrustTier::L3 => "L3",
        }
    }

    #[inline]
    pub fn rank(self) -> u8 {
        self as u8
    }

    /// Auto-promote `L0 -> L1` when independent domain observations reach `popcnt >= 2`.
    #[inline]
    pub fn effective_with_domain_bloom(self, origin_domain_bloom: u64) -> Self {
        if self == TrustTier::L0 && origin_domain_bloom.count_ones() >= 2 {
            TrustTier::L1
        } else {
            self
        }
    }
}

/// Optional per-fact epistemic provenance, trust, and typed subject/relation sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactEpistemicSidecar {
    pub trust_tier: TrustTier,
    pub origin_domain_bloom: u64,
    pub subject_hash: Option<u64>,
    pub relation_hash: Option<u64>,
    pub single_valued: bool,
}

impl Default for FactEpistemicSidecar {
    fn default() -> Self {
        Self {
            trust_tier: TrustTier::L0,
            origin_domain_bloom: 0,
            subject_hash: None,
            relation_hash: None,
            single_valued: true,
        }
    }
}

impl FactEpistemicSidecar {
    #[inline]
    pub fn effective_trust_tier(&self) -> TrustTier {
        self.trust_tier
            .effective_with_domain_bloom(self.origin_domain_bloom)
    }

    #[inline]
    pub fn explicit_anchor_hash(&self) -> Option<u64> {
        match (self.subject_hash, self.relation_hash) {
            (Some(s), Some(r)) => Some(combine_u64_pair(0x5352_414e_4348_4f52, s, r)),
            (Some(s), None) => Some(combine_u64_pair(0x5355_424a_4f4e_4c59, s, 0)),
            _ => None,
        }
    }
}

/// Lookup map attaching optional epistemic trust and subject/relation metadata to `FactId`s.
pub type EpistemicSidecarMap = HashMap<FactId, FactEpistemicSidecar>;

/// Typed epistemic record for streaming diff over pre-extracted or external record streams.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedEpistemicRecord {
    pub fact_id: FactId,
    pub dense_id: u32,
    pub is_live: bool,
    pub is_superseded: bool,
    pub valid_from_day: Option<Day>,
    pub valid_to_day: Option<Day>,
    pub title: Option<String>,
    pub tokens: Vec<TokenId>,
    pub text: Option<String>,
    pub sidecar: FactEpistemicSidecar,
}

impl TypedEpistemicRecord {
    pub fn new_live(fact_id: FactId, dense_id: u32, tokens: Vec<TokenId>) -> Self {
        Self {
            fact_id,
            dense_id,
            is_live: true,
            is_superseded: false,
            valid_from_day: None,
            valid_to_day: None,
            title: None,
            tokens,
            text: None,
            sidecar: FactEpistemicSidecar::default(),
        }
    }
}

/// High-level epistemic diff classification categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiffCategory {
    AddedFacts,
    RetractedFacts,
    ValueAndTemporalShifts,
    TrustPromotions,
    ContradictionCandidates,
}

/// Reason a previously live fact was retracted in the new snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RetractionKind {
    Tombstoned,
    Superseded,
    Missing,
}

impl RetractionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RetractionKind::Tombstoned => "tombstoned",
            RetractionKind::Superseded => "superseded",
            RetractionKind::Missing => "missing",
        }
    }
}

/// Dimension(s) along which an anchored fact shifted between snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShiftKind {
    NumericAndTemporal,
    NumericValue,
    TemporalValidity,
    TokenSequence,
}

impl ShiftKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ShiftKind::NumericAndTemporal => "numeric+temporal",
            ShiftKind::NumericValue => "numeric",
            ShiftKind::TemporalValidity => "temporal",
            ShiftKind::TokenSequence => "token_sequence",
        }
    }
}

/// MUC conflict mechanism detected between two simultaneously live facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContradictionKind {
    NumericValueConflict,
    NegationPolarityConflict,
    SingleValuedAnchorConflict,
}

impl ContradictionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ContradictionKind::NumericValueConflict => "numeric_value_conflict",
            ContradictionKind::NegationPolarityConflict => "negation_polarity_conflict",
            ContradictionKind::SingleValuedAnchorConflict => "single_valued_anchor_conflict",
        }
    }
}

/// (1) Newly added live fact in `new_pack` without a paired prior version in `old_pack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddedFact {
    pub fact_id: FactId,
    pub new_dense_id: u32,
    pub valid_from_day: Option<Day>,
    pub valid_to_day: Option<Day>,
    pub trust_tier: TrustTier,
    pub title: Option<String>,
    pub tokens: Vec<TokenId>,
    pub decoded_text: Option<String>,
}

/// (2) Previously live fact in `old_pack` that was tombstoned, superseded, or removed in `new_pack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetractedFact {
    pub fact_id: FactId,
    pub old_dense_id: u32,
    pub reason: RetractionKind,
    pub valid_from_day: Option<Day>,
    pub valid_to_day: Option<Day>,
    pub title: Option<String>,
    pub tokens: Vec<TokenId>,
    pub decoded_text: Option<String>,
}

/// (3) Fact sharing the same subject/relation hash, title anchor, or token template whose
/// value, token sequence, or `valid_from_day..valid_to_day` shifted across snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueAndTemporalShift {
    pub anchor_hash: u64,
    pub shift_kind: ShiftKind,
    pub old_fact_id: FactId,
    pub new_fact_id: FactId,
    pub old_dense_id: u32,
    pub new_dense_id: u32,
    pub title: Option<String>,
    pub old_numeric_value: Option<String>,
    pub new_numeric_value: Option<String>,
    pub old_validity: (Option<Day>, Option<Day>),
    pub new_validity: (Option<Day>, Option<Day>),
    pub old_tokens: Vec<TokenId>,
    pub new_tokens: Vec<TokenId>,
    pub old_text: Option<String>,
    pub new_text: Option<String>,
}

impl ValueAndTemporalShift {
    /// Human-readable delta summary (e.g., `"14.82 MPa -> 12.0 MPa"`).
    pub fn delta_summary(&self) -> String {
        if let (Some(ref ov), Some(ref nv)) = (&self.old_numeric_value, &self.new_numeric_value) {
            if ov != nv {
                if self.old_validity != self.new_validity {
                    return format!(
                        "{ov} -> {nv} (validity {} -> {})",
                        format_validity(self.old_validity),
                        format_validity(self.new_validity)
                    );
                }
                return format!("{ov} -> {nv}");
            }
        }
        if self.old_validity != self.new_validity && self.old_tokens == self.new_tokens {
            return format!(
                "validity {} -> {}",
                format_validity(self.old_validity),
                format_validity(self.new_validity)
            );
        }
        format!(
            "tokens[{}] -> tokens[{}] (validity {} -> {})",
            self.old_tokens.len(),
            self.new_tokens.len(),
            format_validity(self.old_validity),
            format_validity(self.new_validity)
        )
    }
}

/// (4) Live fact whose effective Biba trust tier increased across snapshots (e.g. `L0 -> L1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustPromotion {
    pub old_fact_id: FactId,
    pub new_fact_id: FactId,
    pub old_tier: TrustTier,
    pub new_tier: TrustTier,
    pub old_domain_bloom: u64,
    pub new_domain_bloom: u64,
    pub decoded_text: Option<String>,
}

/// (5) Minimal Unsatisfiable Core (MUC) contradiction pair among simultaneously live facts in `new_pack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContradictionCandidate {
    pub anchor_hash: u64,
    pub kind: ContradictionKind,
    pub left_fact_id: FactId,
    pub right_fact_id: FactId,
    pub left_dense_id: u32,
    pub right_dense_id: u32,
    pub overlap_validity: (Option<Day>, Option<Day>),
    pub left_value: Option<String>,
    pub right_value: Option<String>,
    pub left_text: Option<String>,
    pub right_text: Option<String>,
}

/// Execution telemetry proving $O(N)$ streaming scan and minimal changed-only BPE decodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiffExecutionStats {
    pub old_total_facts: usize,
    pub new_total_facts: usize,
    pub unchanged_live_facts: usize,
    pub bpe_decodes_performed: usize,
}

/// Deterministic epistemic diff report with CLI-ready Markdown and JSON formatters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EpistemicDiffReport {
    pub added_facts: Vec<AddedFact>,
    pub retracted_facts: Vec<RetractedFact>,
    pub value_and_temporal_shifts: Vec<ValueAndTemporalShift>,
    pub trust_promotions: Vec<TrustPromotion>,
    pub contradiction_candidates: Vec<ContradictionCandidate>,
    pub stats: DiffExecutionStats,
}

impl EpistemicDiffReport {
    pub fn is_empty(&self) -> bool {
        self.added_facts.is_empty()
            && self.retracted_facts.is_empty()
            && self.value_and_temporal_shifts.is_empty()
            && self.trust_promotions.is_empty()
            && self.contradiction_candidates.is_empty()
    }

    pub fn total_changes(&self) -> usize {
        self.added_facts.len()
            + self.retracted_facts.len()
            + self.value_and_temporal_shifts.len()
            + self.trust_promotions.len()
            + self.contradiction_candidates.len()
    }

    /// Deterministic CLI-ready Markdown rendering of the epistemic diff report.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str("# Epistemic Diff Report\n\n");
        out.push_str(&format!(
            "- Summary: +{} added, -{} retracted, ~{} shifts, ^{} trust promotions, !{} contradiction candidates (unchanged={}, bpe_decodes={})\n\n",
            self.added_facts.len(),
            self.retracted_facts.len(),
            self.value_and_temporal_shifts.len(),
            self.trust_promotions.len(),
            self.contradiction_candidates.len(),
            self.stats.unchanged_live_facts,
            self.stats.bpe_decodes_performed,
        ));

        out.push_str("## AddedFacts\n");
        if self.added_facts.is_empty() {
            out.push_str("- (none)\n");
        } else {
            for a in &self.added_facts {
                let preview = a
                    .decoded_text
                    .as_deref()
                    .unwrap_or("<token-space block>");
                out.push_str(&format!(
                    "- + [0x{:016x}] ({}, validity={}) {}\n",
                    a.fact_id,
                    a.trust_tier.as_str(),
                    format_validity((a.valid_from_day, a.valid_to_day)),
                    preview
                ));
            }
        }
        out.push('\n');

        out.push_str("## RetractedFacts\n");
        if self.retracted_facts.is_empty() {
            out.push_str("- (none)\n");
        } else {
            for r in &self.retracted_facts {
                let preview = r
                    .decoded_text
                    .as_deref()
                    .unwrap_or("<token-space block>");
                out.push_str(&format!(
                    "- - [0x{:016x}] (reason={}, validity={}) {}\n",
                    r.fact_id,
                    r.reason.as_str(),
                    format_validity((r.valid_from_day, r.valid_to_day)),
                    preview
                ));
            }
        }
        out.push('\n');

        out.push_str("## ValueAndTemporalShifts\n");
        if self.value_and_temporal_shifts.is_empty() {
            out.push_str("- (none)\n");
        } else {
            for s in &self.value_and_temporal_shifts {
                out.push_str(&format!(
                    "- ~ [0x{:016x} -> 0x{:016x}] ({}) {}\n",
                    s.old_fact_id,
                    s.new_fact_id,
                    s.shift_kind.as_str(),
                    s.delta_summary()
                ));
            }
        }
        out.push('\n');

        out.push_str("## TrustPromotions\n");
        if self.trust_promotions.is_empty() {
            out.push_str("- (none)\n");
        } else {
            for p in &self.trust_promotions {
                out.push_str(&format!(
                    "- ^ [0x{:016x} -> 0x{:016x}] {} -> {} (domains: {} -> {})\n",
                    p.old_fact_id,
                    p.new_fact_id,
                    p.old_tier.as_str(),
                    p.new_tier.as_str(),
                    p.old_domain_bloom.count_ones(),
                    p.new_domain_bloom.count_ones(),
                ));
            }
        }
        out.push('\n');

        out.push_str("## ContradictionCandidates\n");
        if self.contradiction_candidates.is_empty() {
            out.push_str("- (none)\n");
        } else {
            for c in &self.contradiction_candidates {
                let lv = c.left_value.as_deref().unwrap_or("?");
                let rv = c.right_value.as_deref().unwrap_or("?");
                out.push_str(&format!(
                    "- MUC [0x{:016x} vs 0x{:016x}] ({}, overlap={}) {} vs {}\n",
                    c.left_fact_id,
                    c.right_fact_id,
                    c.kind.as_str(),
                    format_validity(c.overlap_validity),
                    lv,
                    rv
                ));
            }
        }

        out
    }

    /// Deterministic zero-dependency JSON serialization of the epistemic diff report.
    pub fn to_json(&self) -> String {
        let mut out = String::from("{");
        out.push_str(&format!(
            "\"stats\":{{\"old_total_facts\":{},\"new_total_facts\":{},\"unchanged_live_facts\":{},\"bpe_decodes_performed\":{}}},",
            self.stats.old_total_facts,
            self.stats.new_total_facts,
            self.stats.unchanged_live_facts,
            self.stats.bpe_decodes_performed,
        ));

        out.push_str("\"added_facts\":[");
        for (idx, a) in self.added_facts.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"fact_id\":\"0x{:016x}\",\"new_dense_id\":{},\"trust_tier\":\"{}\",\"valid_from_day\":{},\"valid_to_day\":{},\"title\":{},\"token_len\":{},\"decoded_text\":{}}}",
                a.fact_id,
                a.new_dense_id,
                a.trust_tier.as_str(),
                opt_day_json(a.valid_from_day),
                opt_day_json(a.valid_to_day),
                opt_str_json(a.title.as_deref()),
                a.tokens.len(),
                opt_str_json(a.decoded_text.as_deref()),
            ));
        }
        out.push_str("],");

        out.push_str("\"retracted_facts\":[");
        for (idx, r) in self.retracted_facts.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"fact_id\":\"0x{:016x}\",\"old_dense_id\":{},\"reason\":\"{}\",\"valid_from_day\":{},\"valid_to_day\":{},\"title\":{},\"token_len\":{},\"decoded_text\":{}}}",
                r.fact_id,
                r.old_dense_id,
                r.reason.as_str(),
                opt_day_json(r.valid_from_day),
                opt_day_json(r.valid_to_day),
                opt_str_json(r.title.as_deref()),
                r.tokens.len(),
                opt_str_json(r.decoded_text.as_deref()),
            ));
        }
        out.push_str("],");

        out.push_str("\"value_and_temporal_shifts\":[");
        for (idx, s) in self.value_and_temporal_shifts.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"anchor_hash\":\"0x{:016x}\",\"shift_kind\":\"{}\",\"old_fact_id\":\"0x{:016x}\",\"new_fact_id\":\"0x{:016x}\",\"delta\":\"{}\",\"old_numeric_value\":{},\"new_numeric_value\":{},\"old_valid_from\":{},\"old_valid_to\":{},\"new_valid_from\":{},\"new_valid_to\":{},\"old_text\":{},\"new_text\":{}}}",
                s.anchor_hash,
                s.shift_kind.as_str(),
                s.old_fact_id,
                s.new_fact_id,
                json_escape(&s.delta_summary()),
                opt_str_json(s.old_numeric_value.as_deref()),
                opt_str_json(s.new_numeric_value.as_deref()),
                opt_day_json(s.old_validity.0),
                opt_day_json(s.old_validity.1),
                opt_day_json(s.new_validity.0),
                opt_day_json(s.new_validity.1),
                opt_str_json(s.old_text.as_deref()),
                opt_str_json(s.new_text.as_deref()),
            ));
        }
        out.push_str("],");

        out.push_str("\"trust_promotions\":[");
        for (idx, p) in self.trust_promotions.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"old_fact_id\":\"0x{:016x}\",\"new_fact_id\":\"0x{:016x}\",\"old_tier\":\"{}\",\"new_tier\":\"{}\",\"old_domain_popcnt\":{},\"new_domain_popcnt\":{},\"decoded_text\":{}}}",
                p.old_fact_id,
                p.new_fact_id,
                p.old_tier.as_str(),
                p.new_tier.as_str(),
                p.old_domain_bloom.count_ones(),
                p.new_domain_bloom.count_ones(),
                opt_str_json(p.decoded_text.as_deref()),
            ));
        }
        out.push_str("],");

        out.push_str("\"contradiction_candidates\":[");
        for (idx, c) in self.contradiction_candidates.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"anchor_hash\":\"0x{:016x}\",\"kind\":\"{}\",\"left_fact_id\":\"0x{:016x}\",\"right_fact_id\":\"0x{:016x}\",\"left_value\":{},\"right_value\":{},\"left_text\":{},\"right_text\":{}}}",
                c.anchor_hash,
                c.kind.as_str(),
                c.left_fact_id,
                c.right_fact_id,
                opt_str_json(c.left_value.as_deref()),
                opt_str_json(c.right_value.as_deref()),
                opt_str_json(c.left_text.as_deref()),
                opt_str_json(c.right_text.as_deref()),
            ));
        }
        out.push_str("]}");
        out
    }
}

/// Top-level $O(N)$ streaming `.bpack` epistemic diff (pure binary/token-space, `0` BPE decodes).
pub fn diff_bpacks(
    old_pack: &Bpack,
    old_tomb: Option<&Tombstone>,
    new_pack: &Bpack,
    new_tomb: Option<&Tombstone>,
) -> EpistemicDiffReport {
    EpistemicDiffEngine::new().diff_bpacks(old_pack, old_tomb, new_pack, new_tomb)
}

/// Convenience $O(N)$ streaming `.bpack` diff decoding **only** changed items via `tokenizer`.
pub fn diff_bpacks_with_tokenizer<T: Tokenizer>(
    old_pack: &Bpack,
    old_tomb: Option<&Tombstone>,
    new_pack: &Bpack,
    new_tomb: Option<&Tombstone>,
    tokenizer: &T,
) -> EpistemicDiffReport {
    EpistemicDiffEngine::new().diff_bpacks_with_tokenizer(
        old_pack,
        old_tomb,
        new_pack,
        new_tomb,
        Some(tokenizer),
    )
}

/// Configurable $O(N)$ streaming epistemic diff engine supporting `.bpack` snapshots,
/// optional trust/provenance sidecars, and typed-record streams.
#[derive(Clone, Copy, Default)]
pub struct EpistemicDiffEngine<'a> {
    old_sidecars: Option<&'a EpistemicSidecarMap>,
    new_sidecars: Option<&'a EpistemicSidecarMap>,
}

impl<'a> EpistemicDiffEngine<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_sidecars(
        old_sidecars: Option<&'a EpistemicSidecarMap>,
        new_sidecars: Option<&'a EpistemicSidecarMap>,
    ) -> Self {
        Self {
            old_sidecars,
            new_sidecars,
        }
    }

    pub fn diff_bpacks(
        &self,
        old_pack: &Bpack,
        old_tomb: Option<&Tombstone>,
        new_pack: &Bpack,
        new_tomb: Option<&Tombstone>,
    ) -> EpistemicDiffReport {
        self.diff_bpacks_with_tokenizer::<crate::tokenizer::NaiveTokenizer>(
            old_pack,
            old_tomb,
            new_pack,
            new_tomb,
            None,
        )
    }

    /// $O(N_{\text{old}} + N_{\text{new}})$ two-pointer merge scan over sorted `TAG_FACT_META`.
    /// Unchanged live facts incur **zero** `TokenId` heap allocations and **zero** BPE `decode` calls.
    pub fn diff_bpacks_with_tokenizer<T: Tokenizer>(
        &self,
        old_pack: &Bpack,
        old_tomb: Option<&Tombstone>,
        new_pack: &Bpack,
        new_tomb: Option<&Tombstone>,
        tokenizer: Option<&T>,
    ) -> EpistemicDiffReport {
        let n_old = old_pack.num_facts();
        let n_new = new_pack.num_facts();
        let mut stats = DiffExecutionStats {
            old_total_facts: n_old as usize,
            new_total_facts: n_new as usize,
            unchanged_live_facts: 0,
            bpe_decodes_performed: 0,
        };

        let mut retracted_facts: Vec<RetractedFact> = Vec::new();
        let mut value_and_temporal_shifts: Vec<ValueAndTemporalShift> = Vec::new();
        let mut trust_promotions: Vec<TrustPromotion> = Vec::new();
        let mut unmatched_old: Vec<(u32, FactMetaV2, RetractionKind)> = Vec::new();
        let mut unmatched_new: Vec<(u32, FactMetaV2)> = Vec::new();

        let mut i = 0u32;
        let mut j = 0u32;

        while i < n_old && j < n_new {
            let Some(om) = old_pack.fact_meta_v2(i) else {
                i += 1;
                continue;
            };
            let Some(nm) = new_pack.fact_meta_v2(j) else {
                j += 1;
                continue;
            };

            match om.fact_id_hash.cmp(&nm.fact_id_hash) {
                std::cmp::Ordering::Equal => {
                    let old_live = is_bpack_fact_live(&om, old_tomb, i);
                    let new_dead_tomb = new_tomb.is_some_and(|t| t.is_dead(j));
                    let new_live = !nm.is_superseded() && !new_dead_tomb;

                    match (old_live, new_live) {
                        (false, false) => {}
                        (true, false) => {
                            let reason = if new_dead_tomb {
                                RetractionKind::Tombstoned
                            } else {
                                RetractionKind::Superseded
                            };
                            unmatched_old.push((i, om, reason));
                        }
                        (false, true) => {
                            unmatched_new.push((j, nm));
                        }
                        (true, true) => {
                            let old_sc = self.lookup_old_sidecar(om.fact_id_hash);
                            let new_sc = self.lookup_new_sidecar(nm.fact_id_hash);
                            let old_tier = old_sc.effective_trust_tier();
                            let new_tier = new_sc.effective_trust_tier();

                            let validity_eq =
                                om.valid_from == nm.valid_from && om.valid_to == nm.valid_to;
                            let tokens_eq =
                                raw_bpack_tokens_equal(old_pack, i, &om, new_pack, j, &nm);
                            let tier_promoted = new_tier > old_tier;

                            if validity_eq && tokens_eq && !tier_promoted {
                                // Fast path: 0 allocations, 0 BPE decodes!
                                stats.unchanged_live_facts += 1;
                            } else {
                                let mut cached_new_text: Option<String> = None;
                                if !validity_eq || !tokens_eq {
                                    let old_toks = old_pack.fact_tokens(i);
                                    let new_toks = new_pack.fact_tokens(j);
                                    let old_txt = tokenizer.map(|tok| {
                                        stats.bpe_decodes_performed += 1;
                                        tok.decode(&old_toks)
                                    });
                                    let new_txt = if tokens_eq {
                                        old_txt.clone()
                                    } else {
                                        tokenizer.map(|tok| {
                                            stats.bpe_decodes_performed += 1;
                                            tok.decode(&new_toks)
                                        })
                                    };
                                    cached_new_text = new_txt.clone();

                                    let old_num = old_txt
                                        .as_deref()
                                        .and_then(primary_numeric_mention_display);
                                    let new_num = new_txt
                                        .as_deref()
                                        .and_then(primary_numeric_mention_display);
                                    let shift_kind = classify_shift_kind(
                                        !tokens_eq,
                                        old_num.as_deref(),
                                        new_num.as_deref(),
                                        !validity_eq,
                                    );
                                    let anchor_hash = new_sc
                                        .explicit_anchor_hash()
                                        .or_else(|| old_sc.explicit_anchor_hash())
                                        .unwrap_or(om.fact_id_hash);
                                    value_and_temporal_shifts.push(ValueAndTemporalShift {
                                        anchor_hash,
                                        shift_kind,
                                        old_fact_id: om.fact_id_hash,
                                        new_fact_id: nm.fact_id_hash,
                                        old_dense_id: i,
                                        new_dense_id: j,
                                        title: new_pack
                                            .fact_title(j)
                                            .or_else(|| old_pack.fact_title(i))
                                            .map(str::to_string),
                                        old_numeric_value: old_num,
                                        new_numeric_value: new_num,
                                        old_validity: decode_meta_validity(&om),
                                        new_validity: decode_meta_validity(&nm),
                                        old_tokens: old_toks,
                                        new_tokens: new_toks,
                                        old_text: old_txt,
                                        new_text: new_txt,
                                    });
                                } else {
                                    stats.unchanged_live_facts += 1;
                                }

                                if tier_promoted {
                                    let txt = match cached_new_text {
                                        Some(t) => Some(t),
                                        None => tokenizer.map(|tok| {
                                            let new_toks = new_pack.fact_tokens(j);
                                            stats.bpe_decodes_performed += 1;
                                            tok.decode(&new_toks)
                                        }),
                                    };
                                    trust_promotions.push(TrustPromotion {
                                        old_fact_id: om.fact_id_hash,
                                        new_fact_id: nm.fact_id_hash,
                                        old_tier,
                                        new_tier,
                                        old_domain_bloom: old_sc.origin_domain_bloom,
                                        new_domain_bloom: new_sc.origin_domain_bloom,
                                        decoded_text: txt,
                                    });
                                }
                            }
                        }
                    }
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => {
                    if is_bpack_fact_live(&om, old_tomb, i) {
                        unmatched_old.push((i, om, RetractionKind::Missing));
                    }
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    if is_bpack_fact_live(&nm, new_tomb, j) {
                        unmatched_new.push((j, nm));
                    }
                    j += 1;
                }
            }
        }

        while i < n_old {
            if let Some(om) = old_pack.fact_meta_v2(i) {
                if is_bpack_fact_live(&om, old_tomb, i) {
                    unmatched_old.push((i, om, RetractionKind::Missing));
                }
            }
            i += 1;
        }

        while j < n_new {
            if let Some(nm) = new_pack.fact_meta_v2(j) {
                if is_bpack_fact_live(&nm, new_tomb, j) {
                    unmatched_new.push((j, nm));
                }
            }
            j += 1;
        }

        // Materialize changed items ONLY (decoding strictly changed items when `tokenizer` is provided).
        let old_changed: Vec<AnalyzedFact> = unmatched_old
            .into_iter()
            .map(|(d, meta, reason)| {
                let tokens = old_pack.fact_tokens(d);
                let title = old_pack.fact_title(d).map(str::to_string);
                let text = tokenizer.map(|tok| {
                    stats.bpe_decodes_performed += 1;
                    tok.decode(&tokens)
                });
                let sidecar = self.lookup_old_sidecar(meta.fact_id_hash);
                AnalyzedFact::build(
                    meta.fact_id_hash,
                    d,
                    decode_meta_validity(&meta),
                    title,
                    tokens,
                    text,
                    sidecar,
                    Some(reason),
                )
            })
            .collect();

        let new_changed: Vec<AnalyzedFact> = unmatched_new
            .into_iter()
            .map(|(d, meta)| {
                let tokens = new_pack.fact_tokens(d);
                let title = new_pack.fact_title(d).map(str::to_string);
                let text = tokenizer.map(|tok| {
                    stats.bpe_decodes_performed += 1;
                    tok.decode(&tokens)
                });
                let sidecar = self.lookup_new_sidecar(meta.fact_id_hash);
                AnalyzedFact::build(
                    meta.fact_id_hash,
                    d,
                    decode_meta_validity(&meta),
                    title,
                    tokens,
                    text,
                    sidecar,
                    None,
                )
            })
            .collect();

        let mut report = EpistemicDiffReport {
            added_facts: Vec::new(),
            retracted_facts: Vec::new(),
            value_and_temporal_shifts,
            trust_promotions,
            contradiction_candidates: Vec::new(),
            stats,
        };

        classify_unmatched_and_contradictions(
            &old_changed,
            &new_changed,
            Some((new_pack, new_tomb, self.new_sidecars)),
            &mut report.added_facts,
            &mut report.retracted_facts,
            &mut report.value_and_temporal_shifts,
            &mut report.trust_promotions,
            &mut report.contradiction_candidates,
        );

        retracted_facts.append(&mut report.retracted_facts);
        report.retracted_facts = retracted_facts;
        sort_report_deterministically(&mut report);
        report
    }

    /// Streaming diff over typed epistemic record slices (auto-sorted by `fact_id` ascending if needed).
    pub fn diff_typed_records<T: Tokenizer>(
        &self,
        old_records: &[TypedEpistemicRecord],
        new_records: &[TypedEpistemicRecord],
        tokenizer: Option<&T>,
    ) -> EpistemicDiffReport {
        let mut old_sorted: Vec<&TypedEpistemicRecord> = old_records.iter().collect();
        let mut new_sorted: Vec<&TypedEpistemicRecord> = new_records.iter().collect();
        if !is_sorted_by_fact_id(&old_sorted) {
            old_sorted.sort_unstable_by_key(|r| r.fact_id);
        }
        if !is_sorted_by_fact_id(&new_sorted) {
            new_sorted.sort_unstable_by_key(|r| r.fact_id);
        }
        self.diff_typed_record_streams(old_sorted.into_iter(), new_sorted.into_iter(), tokenizer)
    }

    /// Single-pass $O(N_{\text{old}} + N_{\text{new}})$ streaming diff over two `FactId`-sorted iterators.
    pub fn diff_typed_record_streams<'r, IOld, INew, T>(
        &self,
        mut old_iter: IOld,
        mut new_iter: INew,
        tokenizer: Option<&T>,
    ) -> EpistemicDiffReport
    where
        IOld: Iterator<Item = &'r TypedEpistemicRecord>,
        INew: Iterator<Item = &'r TypedEpistemicRecord>,
        T: Tokenizer,
    {
        let mut stats = DiffExecutionStats::default();
        let mut value_and_temporal_shifts = Vec::new();
        let mut trust_promotions = Vec::new();
        let mut old_changed: Vec<AnalyzedFact> = Vec::new();
        let mut new_changed: Vec<AnalyzedFact> = Vec::new();
        let mut surviving_live: Vec<AnalyzedFact> = Vec::new();

        let mut cur_old = old_iter.next();
        let mut cur_new = new_iter.next();

        if cur_old.is_some() {
            stats.old_total_facts += 1;
        }
        if cur_new.is_some() {
            stats.new_total_facts += 1;
        }

        let mut advance_old = |stats: &mut DiffExecutionStats| -> Option<&'r TypedEpistemicRecord> {
            let nxt = old_iter.next();
            if nxt.is_some() {
                stats.old_total_facts += 1;
            }
            nxt
        };
        let mut advance_new = |stats: &mut DiffExecutionStats| -> Option<&'r TypedEpistemicRecord> {
            let nxt = new_iter.next();
            if nxt.is_some() {
                stats.new_total_facts += 1;
            }
            nxt
        };

        while let (Some(o), Some(n)) = (cur_old, cur_new) {
            match o.fact_id.cmp(&n.fact_id) {
                std::cmp::Ordering::Equal => {
                    let o_live = o.is_live && !o.is_superseded;
                    let n_live = n.is_live && !n.is_superseded;
                    match (o_live, n_live) {
                        (false, false) => {}
                        (true, false) => {
                            let reason = if n.is_superseded {
                                RetractionKind::Superseded
                            } else {
                                RetractionKind::Tombstoned
                            };
                            old_changed.push(analyze_typed_record(
                                o,
                                self.old_sidecars,
                                tokenizer,
                                &mut stats,
                                Some(reason),
                            ));
                        }
                        (false, true) => {
                            new_changed.push(analyze_typed_record(
                                n,
                                self.new_sidecars,
                                tokenizer,
                                &mut stats,
                                None,
                            ));
                        }
                        (true, true) => {
                            let osc = self
                                .old_sidecars
                                .and_then(|m| m.get(&o.fact_id).copied())
                                .unwrap_or(o.sidecar);
                            let nsc = self
                                .new_sidecars
                                .and_then(|m| m.get(&n.fact_id).copied())
                                .unwrap_or(n.sidecar);
                            let o_tier = osc.effective_trust_tier();
                            let n_tier = nsc.effective_trust_tier();
                            let o_val = (o.valid_from_day, o.valid_to_day);
                            let n_val = (n.valid_from_day, n.valid_to_day);
                            let toks_eq = o.tokens == n.tokens;
                            let val_eq = o_val == n_val;
                            let promoted = n_tier > o_tier;

                            if toks_eq && val_eq && !promoted {
                                stats.unchanged_live_facts += 1;
                                // Zero BPE decode for unchanged surviving record!
                                surviving_live.push(AnalyzedFact::build(
                                    n.fact_id,
                                    n.dense_id,
                                    n_val,
                                    n.title.clone(),
                                    n.tokens.clone(),
                                    n.text.clone(),
                                    nsc,
                                    None,
                                ));
                            } else {
                                let o_txt = resolve_record_text(o, tokenizer, &mut stats);
                                let n_txt = if toks_eq && n.text.is_none() {
                                    o_txt.clone()
                                } else {
                                    resolve_record_text(n, tokenizer, &mut stats)
                                };
                                if !toks_eq || !val_eq {
                                    let old_num = o_txt
                                        .as_deref()
                                        .and_then(primary_numeric_mention_display);
                                    let new_num = n_txt
                                        .as_deref()
                                        .and_then(primary_numeric_mention_display);
                                    let shift_kind = classify_shift_kind(
                                        !toks_eq,
                                        old_num.as_deref(),
                                        new_num.as_deref(),
                                        !val_eq,
                                    );
                                    value_and_temporal_shifts.push(ValueAndTemporalShift {
                                        anchor_hash: nsc
                                            .explicit_anchor_hash()
                                            .or_else(|| osc.explicit_anchor_hash())
                                            .unwrap_or(o.fact_id),
                                        shift_kind,
                                        old_fact_id: o.fact_id,
                                        new_fact_id: n.fact_id,
                                        old_dense_id: o.dense_id,
                                        new_dense_id: n.dense_id,
                                        title: n.title.clone().or_else(|| o.title.clone()),
                                        old_numeric_value: old_num,
                                        new_numeric_value: new_num,
                                        old_validity: o_val,
                                        new_validity: n_val,
                                        old_tokens: o.tokens.clone(),
                                        new_tokens: n.tokens.clone(),
                                        old_text: o_txt,
                                        new_text: n_txt.clone(),
                                    });
                                } else {
                                    stats.unchanged_live_facts += 1;
                                }
                                if promoted {
                                    trust_promotions.push(TrustPromotion {
                                        old_fact_id: o.fact_id,
                                        new_fact_id: n.fact_id,
                                        old_tier: o_tier,
                                        new_tier: n_tier,
                                        old_domain_bloom: osc.origin_domain_bloom,
                                        new_domain_bloom: nsc.origin_domain_bloom,
                                        decoded_text: n_txt.clone(),
                                    });
                                }
                                surviving_live.push(AnalyzedFact::build(
                                    n.fact_id,
                                    n.dense_id,
                                    n_val,
                                    n.title.clone(),
                                    n.tokens.clone(),
                                    n_txt,
                                    nsc,
                                    None,
                                ));
                            }
                        }
                    }
                    cur_old = advance_old(&mut stats);
                    cur_new = advance_new(&mut stats);
                }
                std::cmp::Ordering::Less => {
                    if o.is_live && !o.is_superseded {
                        old_changed.push(analyze_typed_record(
                            o,
                            self.old_sidecars,
                            tokenizer,
                            &mut stats,
                            Some(RetractionKind::Missing),
                        ));
                    }
                    cur_old = advance_old(&mut stats);
                }
                std::cmp::Ordering::Greater => {
                    if n.is_live && !n.is_superseded {
                        new_changed.push(analyze_typed_record(
                            n,
                            self.new_sidecars,
                            tokenizer,
                            &mut stats,
                            None,
                        ));
                    }
                    cur_new = advance_new(&mut stats);
                }
            }
        }

        while let Some(o) = cur_old {
            if o.is_live && !o.is_superseded {
                old_changed.push(analyze_typed_record(
                    o,
                    self.old_sidecars,
                    tokenizer,
                    &mut stats,
                    Some(RetractionKind::Missing),
                ));
            }
            cur_old = advance_old(&mut stats);
        }

        while let Some(n) = cur_new {
            if n.is_live && !n.is_superseded {
                new_changed.push(analyze_typed_record(
                    n,
                    self.new_sidecars,
                    tokenizer,
                    &mut stats,
                    None,
                ));
            }
            cur_new = advance_new(&mut stats);
        }

        let mut report = EpistemicDiffReport {
            added_facts: Vec::new(),
            retracted_facts: Vec::new(),
            value_and_temporal_shifts,
            trust_promotions,
            contradiction_candidates: Vec::new(),
            stats,
        };

        classify_unmatched_and_contradictions(
            &old_changed,
            &new_changed,
            None,
            &mut report.added_facts,
            &mut report.retracted_facts,
            &mut report.value_and_temporal_shifts,
            &mut report.trust_promotions,
            &mut report.contradiction_candidates,
        );

        // Check newly added facts against surviving live typed records without decoding unchanged records.
        for added in &new_changed {
            for surv in &surviving_live {
                if let Some(muc) = detect_pair_contradiction(surv, added) {
                    push_unique_contradiction(&mut report.contradiction_candidates, muc);
                }
            }
        }

        sort_report_deterministically(&mut report);
        report
    }

    #[inline]
    fn lookup_old_sidecar(&self, fact_id: FactId) -> FactEpistemicSidecar {
        self.old_sidecars
            .and_then(|m| m.get(&fact_id).copied())
            .unwrap_or_default()
    }

    #[inline]
    fn lookup_new_sidecar(&self, fact_id: FactId) -> FactEpistemicSidecar {
        self.new_sidecars
            .and_then(|m| m.get(&fact_id).copied())
            .unwrap_or_default()
    }
}

// ============================================================================
// Shared Epistemic Semantic, Numeric, Negation & Token-Template Primitives
// ============================================================================

/// Structured numeric mention extracted from fact text (e.g., `"14.82 MPa"` -> `14.82`, `"MPa"`).
#[derive(Clone, Debug, PartialEq)]
pub struct NumericMention {
    pub raw: String,
    pub value: f64,
    pub unit: String,
}

/// Extract numeric quantities and optional adjacent measurement units (e.g., `14.82 MPa`, `-40 C`, `3000ms`, `99.9%`).
pub fn extract_numeric_mentions(text: &str) -> Vec<NumericMention> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out = Vec::new();
    let mut idx = 0usize;

    while idx < len {
        let b = bytes[idx];
        let is_signed_num = (b == b'-' || b == b'+')
            && idx + 1 < len
            && bytes[idx + 1].is_ascii_digit()
            && (idx == 0 || bytes[idx - 1].is_ascii_whitespace() || bytes[idx - 1] == b'(');
        if !b.is_ascii_digit() && !is_signed_num {
            idx += 1;
            continue;
        }
        // Skip alphanumeric identifiers like `Valve-A1`, `pay-gw-02`, `L0`, `sha256`.
        if b.is_ascii_digit() && idx > 0 {
            let prev = bytes[idx - 1];
            if prev.is_ascii_alphabetic() || prev == b'_' || prev == b'-' {
                idx += 1;
                continue;
            }
        }

        let start = idx;
        if b == b'-' || b == b'+' {
            idx += 1;
        }
        while idx < len && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx + 1 < len && bytes[idx] == b'.' && bytes[idx + 1].is_ascii_digit() {
            idx += 1;
            while idx < len && bytes[idx].is_ascii_digit() {
                idx += 1;
            }
        }
        let num_end = idx;
        // Skip identifier suffixes like `0x1234` or `12ab_cd` unless it is a clean unit.
        let num_str = &text[start..num_end];
        let Ok(value) = num_str.parse::<f64>() else {
            continue;
        };

        // Parse optional unit (either immediately attached like `3000ms`, `99.9%`, or after 1 space like `14.82 MPa`).
        let mut unit_start = num_end;
        while unit_start < len && bytes[unit_start] == b' ' {
            unit_start += 1;
        }
        let mut unit_end = unit_start;
        if unit_start < len {
            if bytes[unit_start] == b'%' {
                unit_end = unit_start + 1;
            } else {
                let tail = &text[unit_start..];
                for ch in tail.chars() {
                    if ch.is_alphabetic() || ch == '/' || ch == '°' || ch == 'μ' || ch == 'µ' {
                        unit_end += ch.len_utf8();
                    } else {
                        break;
                    }
                }
            }
        }

        let candidate_unit = if unit_end > unit_start {
            let u = &text[unit_start..unit_end];
            if is_stopword_non_unit(u) {
                ""
            } else {
                u
            }
        } else {
            ""
        };

        let (raw, unit) = if !candidate_unit.is_empty() {
            idx = unit_end;
            (text[start..unit_end].trim().to_string(), candidate_unit.to_string())
        } else {
            (num_str.to_string(), String::new())
        };

        out.push(NumericMention { raw, value, unit });
    }
    out
}

fn is_stopword_non_unit(word: &str) -> bool {
    matches!(
        word.to_ascii_lowercase().as_str(),
        "is"
            | "are"
            | "was"
            | "were"
            | "and"
            | "or"
            | "to"
            | "from"
            | "in"
            | "on"
            | "at"
            | "by"
            | "of"
            | "for"
            | "with"
            | "than"
            | "per"
            | "a"
            | "an"
            | "the"
            | "not"
            | "no"
    )
}

pub fn primary_numeric_mention_display(text: &str) -> Option<String> {
    let mentions = extract_numeric_mentions(text);
    if mentions.is_empty() {
        None
    } else if mentions.len() == 1 {
        Some(mentions[0].raw.clone())
    } else {
        Some(
            mentions
                .iter()
                .map(|m| m.raw.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        )
    }
}

/// Detect negation / prohibition polarity markers in English or Japanese fact statements.
pub fn has_negation_marker(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    for w in low.split(|c: char| !c.is_ascii_alphanumeric() && c != '\'') {
        if matches!(
            w,
            "not"
                | "never"
                | "no"
                | "none"
                | "cannot"
                | "can't"
                | "mustn't"
                | "shouldn't"
                | "won't"
                | "don't"
                | "doesn't"
                | "didn't"
                | "isn't"
                | "aren't"
                | "wasn't"
                | "weren't"
                | "prohibited"
                | "forbidden"
                | "disabled"
        ) {
            return true;
        }
    }
    for ja_neg in ["ではない", "でない", "ません", "禁止", "不可", "無効", "してはならない"] {
        if text.contains(ja_neg) {
            return true;
        }
    }
    false
}

/// Returns `true` iff two closed-open/inclusive day intervals `[a_from, a_to]` and `[b_from, b_to]` overlap.
#[inline]
pub fn intervals_overlap(a: (Option<Day>, Option<Day>), b: (Option<Day>, Option<Day>)) -> bool {
    let a_start = a.0.unwrap_or(Day::MIN);
    let a_end = a.1.unwrap_or(Day::MAX);
    let b_start = b.0.unwrap_or(Day::MIN);
    let b_end = b.1.unwrap_or(Day::MAX);
    a_start <= b_end && b_start <= a_end
}

#[inline]
pub fn intersect_intervals(
    a: (Option<Day>, Option<Day>),
    b: (Option<Day>, Option<Day>),
) -> (Option<Day>, Option<Day>) {
    let start = match (a.0, b.0) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    };
    let end = match (a.1, b.1) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    };
    (start, end)
}

/// Canonical semantic anchor skeleton computed from decoded fact text + optional title:
/// 1. `numeric_skeleton_hash`: statement with numbers/units normalized to `<num>` and negation tokens stripped
///    (pairs `"Valve-A pressure is 14.82 MPa."` with `"Valve-A pressure is 12.0 MPa."`, and
///    `"Valve-A is pressurized."` with `"Valve-A is not pressurized."`).
/// 2. `lhs_copula_hash`: `(subject_lhs, relation_copula)` hash before `" is "`, `" was "`, `" = "`, `" -> "`, `"は"`
///    (pairs `"The capital of Gondor is Osgiliath."` with `"The capital of Gondor is Minas Tirith."`).
pub(crate) fn compute_decoded_anchors(
    title: Option<&str>,
    text: &str,
) -> (u64, Option<u64>, Option<String>) {
    let mut norm = text.to_lowercase();
    for ja_neg in ["ではない", "でない", "禁止", "してはならない"] {
        norm = norm.replace(ja_neg, " ");
    }

    // Replace numeric mentions in descending byte position order with `<num>`.
    let mentions = extract_numeric_mentions(text);
    let mut masked = text.to_string();
    for m in mentions.iter().rev() {
        if let Some(pos) = masked.rfind(&m.raw) {
            masked.replace_range(pos..pos + m.raw.len(), " <num> ");
        }
    }

    let mut skel_words: Vec<String> = Vec::new();
    for raw_tok in masked.split(|c: char| c.is_whitespace() || matches!(c, '.' | ',' | ';' | '!' | '?' | '。' | '、')) {
        if raw_tok.is_empty() {
            continue;
        }
        let low = raw_tok.to_lowercase();
        if matches!(
            low.as_str(),
            "not" | "never" | "no" | "cannot" | "isn't" | "aren't" | "wasn't" | "weren't" | "mustn't"
        ) {
            continue;
        }
        skel_words.push(low);
    }
    let title_prefix = title.unwrap_or("").trim().to_lowercase();
    let skel_joined = format!("{}||{}", title_prefix, skel_words.join(" "));
    let numeric_skeleton_hash = fnv1a(skel_joined.as_bytes());

    // LHS subject+relation copula split for single-valued object shifts/conflicts.
    let low_clean = text.trim().trim_end_matches(['.', '!', '?', '。']);
    let low_ascii = low_clean.to_lowercase();
    let mut lhs_copula_hash = None;
    let mut rhs_object = None;
    for marker in [
        " is located in ",
        " was born in ",
        " died in ",
        " is headquartered in ",
        " is a citizen of ",
        " has capital ",
        " was created by ",
        " has country of origin ",
        " routes outbound traffic to ",
        " routes to ",
        " connects to ",
        " equals ",
        " costs ",
        " is ",
        " was ",
        " = ",
        " -> ",
        ": ",
    ] {
        if let Some(pos) = low_ascii.find(marker) {
            let lhs = low_ascii[..pos].trim();
            let rhs = low_clean[pos + marker.len()..].trim();
            if lhs.len() >= 2 && !rhs.is_empty() {
                let lhs_key = format!("{}||{}||{}", title_prefix, lhs, marker.trim());
                lhs_copula_hash = Some(fnv1a(lhs_key.as_bytes()));
                rhs_object = Some(rhs.to_string());
                break;
            }
        }
    }
    if lhs_copula_hash.is_none() {
        if let Some(pos) = low_clean.find('は') {
            let lhs = low_clean[..pos].trim();
            let rhs = low_clean[pos + 'は'.len_utf8()..]
                .trim()
                .trim_end_matches("である")
                .trim_end_matches("です")
                .trim();
            if lhs.chars().count() >= 2 && !rhs.is_empty() {
                let lhs_key = format!("{title_prefix}||{lhs}||は");
                lhs_copula_hash = Some(fnv1a(lhs_key.as_bytes()));
                rhs_object = Some(rhs.to_string());
            }
        }
    }

    (numeric_skeleton_hash, lhs_copula_hash, rhs_object)
}

/// Token-space Longest Common Prefix (`lcp`) and non-overlapping Longest Common Suffix (`lcs`).
#[inline]
pub(crate) fn token_lcp_lcs(a: &[TokenId], b: &[TokenId]) -> (usize, usize) {
    let min_len = a.len().min(b.len());
    let mut lcp = 0usize;
    while lcp < min_len && a[lcp] == b[lcp] {
        lcp += 1;
    }
    let rem = min_len - lcp;
    let mut lcs = 0usize;
    while lcs < rem && a[a.len() - 1 - lcs] == b[b.len() - 1 - lcs] {
        lcs += 1;
    }
    (lcp, lcs)
}

/// Returns `true` when two distinct token sequences share a dominant subject+frame template
/// around a localized interior value edit (enabling `0`-decode binary shift/conflict detection).
#[inline]
pub(crate) fn tokens_share_subject_frame_template(a: &[TokenId], b: &[TokenId]) -> bool {
    if a == b || a.len() < 4 || b.len() < 4 {
        return false;
    }
    let (lcp, lcs) = token_lcp_lcs(a, b);
    let max_len = a.len().max(b.len());
    lcp >= 2 && (lcp + lcs) * 2 >= max_len && (lcp + lcs) >= 3
}

#[derive(Clone, Debug)]
pub(crate) struct AnalyzedFact {
    pub fact_id: FactId,
    pub dense_id: u32,
    pub validity: (Option<Day>, Option<Day>),
    pub title: Option<String>,
    pub title_hash: Option<u64>,
    pub tokens: Vec<TokenId>,
    pub text: Option<String>,
    pub numeric_display: Option<String>,
    pub numeric_mentions: Vec<NumericMention>,
    pub negated: bool,
    pub sidecar: FactEpistemicSidecar,
    pub explicit_anchor: Option<u64>,
    pub skeleton_anchor: Option<u64>,
    pub lhs_copula_anchor: Option<u64>,
    pub rhs_object: Option<String>,
    pub retraction_reason: Option<RetractionKind>,
}

impl AnalyzedFact {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        fact_id: FactId,
        dense_id: u32,
        validity: (Option<Day>, Option<Day>),
        title: Option<String>,
        tokens: Vec<TokenId>,
        text: Option<String>,
        sidecar: FactEpistemicSidecar,
        retraction_reason: Option<RetractionKind>,
    ) -> Self {
        let title_hash = title
            .as_deref()
            .filter(|t| !t.trim().is_empty())
            .map(|t| fnv1a(t.trim().to_lowercase().as_bytes()));
        let explicit_anchor = sidecar.explicit_anchor_hash();
        let (numeric_mentions, numeric_display, negated, skeleton_anchor, lhs_copula_anchor, rhs_object) =
            if let Some(ref txt) = text {
                let mentions = extract_numeric_mentions(txt);
                let num_disp = primary_numeric_mention_display(txt);
                let neg = has_negation_marker(txt);
                let (skel, lhs, rhs) = compute_decoded_anchors(title.as_deref(), txt);
                (mentions, num_disp, neg, Some(skel), lhs, rhs)
            } else {
                (Vec::new(), None, false, None, None, None)
            };

        Self {
            fact_id,
            dense_id,
            validity,
            title,
            title_hash,
            tokens,
            text,
            numeric_display,
            numeric_mentions,
            negated,
            sidecar,
            explicit_anchor,
            skeleton_anchor,
            lhs_copula_anchor,
            rhs_object,
            retraction_reason,
        }
    }

}

/// Score whether an unmatched `old` fact and an unmatched `new` fact represent the same
/// anchored subject+relation undergoing a `ValueAndTemporalShift`.
pub(crate) fn match_shift_anchor(old: &AnalyzedFact, new: &AnalyzedFact) -> Option<(u8, u64)> {
    if !old.sidecar.single_valued || !new.sidecar.single_valued {
        return None;
    }
    // Tier 4 (strongest): explicit `(subject_hash, relation_hash)` sidecar match.
    if let (Some(oa), Some(na)) = (old.explicit_anchor, new.explicit_anchor) {
        if oa == na {
            return Some((4, oa));
        }
    }
    // Tier 3: identical `<num>` / negation-stripped semantic skeleton hash.
    if let (Some(os), Some(ns)) = (old.skeleton_anchor, new.skeleton_anchor) {
        if os == ns {
            return Some((3, os));
        }
    }
    // Tier 2: identical `(subject_lhs, relation_copula)` anchor (e.g. `"The capital of X is Y"`).
    if let (Some(ol), Some(nl)) = (old.lhs_copula_anchor, new.lhs_copula_anchor) {
        if ol == nl {
            return Some((2, ol));
        }
    }
    // Tier 1: identical non-empty source title anchor OR token-space prefix+suffix frame template.
    if let (Some(ot), Some(nt)) = (old.title_hash, new.title_hash) {
        if ot == nt {
            return Some((1, ot));
        }
    }
    if tokens_share_subject_frame_template(&old.tokens, &new.tokens) {
        let (lcp, _) = token_lcp_lcs(&old.tokens, &new.tokens);
        let mut buf = Vec::with_capacity(lcp * 4);
        for &t in &old.tokens[..lcp] {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        return Some((1, fnv1a(&buf)));
    }
    None
}

/// Detect whether two **simultaneously live** facts form a MUC `ContradictionCandidate`.
pub(crate) fn detect_pair_contradiction(
    left: &AnalyzedFact,
    right: &AnalyzedFact,
) -> Option<ContradictionCandidate> {
    if left.fact_id == right.fact_id
        || !left.sidecar.single_valued
        || !right.sidecar.single_valued
        || !intervals_overlap(left.validity, right.validity)
    {
        return None;
    }

    let (a, b) = if left.fact_id < right.fact_id {
        (left, right)
    } else {
        (right, left)
    };
    let overlap = intersect_intervals(a.validity, b.validity);

    // 1. Explicit single-valued `(subject_hash, relation_hash)` sidecar collision.
    if let (Some(la), Some(ra)) = (a.explicit_anchor, b.explicit_anchor) {
        if la == ra && a.tokens != b.tokens {
            let kind = if a.negated != b.negated {
                ContradictionKind::NegationPolarityConflict
            } else if a.numeric_display.is_some()
                && b.numeric_display.is_some()
                && a.numeric_display != b.numeric_display
            {
                ContradictionKind::NumericValueConflict
            } else {
                ContradictionKind::SingleValuedAnchorConflict
            };
            return Some(ContradictionCandidate {
                anchor_hash: la,
                kind,
                left_fact_id: a.fact_id,
                right_fact_id: b.fact_id,
                left_dense_id: a.dense_id,
                right_dense_id: b.dense_id,
                overlap_validity: overlap,
                left_value: a
                    .numeric_display
                    .clone()
                    .or_else(|| a.rhs_object.clone()),
                right_value: b
                    .numeric_display
                    .clone()
                    .or_else(|| b.rhs_object.clone()),
                left_text: a.text.clone(),
                right_text: b.text.clone(),
            });
        }
    }

    // 2. Decoded semantic skeleton collision (numeric value conflict or negation polarity conflict).
    if let (Some(ls), Some(rs)) = (a.skeleton_anchor, b.skeleton_anchor) {
        if ls == rs {
            if a.negated != b.negated {
                return Some(ContradictionCandidate {
                    anchor_hash: ls,
                    kind: ContradictionKind::NegationPolarityConflict,
                    left_fact_id: a.fact_id,
                    right_fact_id: b.fact_id,
                    left_dense_id: a.dense_id,
                    right_dense_id: b.dense_id,
                    overlap_validity: overlap,
                    left_value: Some(if a.negated { "negated" } else { "affirmed" }.to_string()),
                    right_value: Some(if b.negated { "negated" } else { "affirmed" }.to_string()),
                    left_text: a.text.clone(),
                    right_text: b.text.clone(),
                });
            }
            if !a.numeric_mentions.is_empty()
                && a.numeric_mentions.len() == b.numeric_mentions.len()
                && a.numeric_mentions
                    .iter()
                    .zip(b.numeric_mentions.iter())
                    .any(|(x, y)| (x.value - y.value).abs() > 1e-9 || x.unit != y.unit)
            {
                return Some(ContradictionCandidate {
                    anchor_hash: ls,
                    kind: ContradictionKind::NumericValueConflict,
                    left_fact_id: a.fact_id,
                    right_fact_id: b.fact_id,
                    left_dense_id: a.dense_id,
                    right_dense_id: b.dense_id,
                    overlap_validity: overlap,
                    left_value: a.numeric_display.clone(),
                    right_value: b.numeric_display.clone(),
                    left_text: a.text.clone(),
                    right_text: b.text.clone(),
                });
            }
        }
    }

    // 3. Decoded single-valued `(subject_lhs, copula)` object conflict.
    if let (Some(ll), Some(rl)) = (a.lhs_copula_anchor, b.lhs_copula_anchor) {
        if ll == rl {
            if let (Some(ref lo), Some(ref ro)) = (&a.rhs_object, &b.rhs_object) {
                if !lo.eq_ignore_ascii_case(ro) {
                    let kind = if a.negated != b.negated {
                        ContradictionKind::NegationPolarityConflict
                    } else if a.numeric_display.is_some()
                        && b.numeric_display.is_some()
                        && a.numeric_display != b.numeric_display
                    {
                        ContradictionKind::NumericValueConflict
                    } else {
                        ContradictionKind::SingleValuedAnchorConflict
                    };
                    return Some(ContradictionCandidate {
                        anchor_hash: ll,
                        kind,
                        left_fact_id: a.fact_id,
                        right_fact_id: b.fact_id,
                        left_dense_id: a.dense_id,
                        right_dense_id: b.dense_id,
                        overlap_validity: overlap,
                        left_value: a.numeric_display.clone().or_else(|| Some(lo.clone())),
                        right_value: b.numeric_display.clone().or_else(|| Some(ro.clone())),
                        left_text: a.text.clone(),
                        right_text: b.text.clone(),
                    });
                }
            }
        }
    }

    // 4. Pure token-space template fallback (detects conflicts with 0 BPE decodes on surviving peers!).
    if tokens_share_subject_frame_template(&a.tokens, &b.tokens) {
        let (lcp, lcs) = token_lcp_lcs(&a.tokens, &b.tokens);
        // Require a strong prefix anchor (`lcp >= 3`) when at least one side is undecoded.
        if lcp >= 3 && (a.text.is_none() || b.text.is_none()) {
            let mut buf = Vec::with_capacity(lcp * 4);
            for &t in &a.tokens[..lcp] {
                buf.extend_from_slice(&t.to_le_bytes());
            }
            let anchor = fnv1a(&buf);
            let a_mid = &a.tokens[lcp..a.tokens.len().saturating_sub(lcs)];
            let b_mid = &b.tokens[lcp..b.tokens.len().saturating_sub(lcs)];
            return Some(ContradictionCandidate {
                anchor_hash: anchor,
                kind: ContradictionKind::SingleValuedAnchorConflict,
                left_fact_id: a.fact_id,
                right_fact_id: b.fact_id,
                left_dense_id: a.dense_id,
                right_dense_id: b.dense_id,
                overlap_validity: overlap,
                left_value: a
                    .numeric_display
                    .clone()
                    .or_else(|| Some(format!("tokens{a_mid:?}"))),
                right_value: b
                    .numeric_display
                    .clone()
                    .or_else(|| Some(format!("tokens{b_mid:?}"))),
                left_text: a.text.clone(),
                right_text: b.text.clone(),
            });
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
fn classify_unmatched_and_contradictions(
    old_changed: &[AnalyzedFact],
    new_changed: &[AnalyzedFact],
    surviving_bpack: Option<(&Bpack, Option<&Tombstone>, Option<&EpistemicSidecarMap>)>,
    added_out: &mut Vec<AddedFact>,
    retracted_out: &mut Vec<RetractedFact>,
    shifts_out: &mut Vec<ValueAndTemporalShift>,
    promotions_out: &mut Vec<TrustPromotion>,
    contradictions_out: &mut Vec<ContradictionCandidate>,
) {
    // 1. Check intra-`new_changed` contradictions FIRST: if two newly added facts contradict
    // each other simultaneously, flag the MUC pair and avoid collapsing both onto one old shift.
    for idx in 0..new_changed.len() {
        for jdx in (idx + 1)..new_changed.len() {
            if let Some(muc) = detect_pair_contradiction(&new_changed[idx], &new_changed[jdx]) {
                push_unique_contradiction(contradictions_out, muc);
            }
        }
    }

    // 2. Greedy highest-tier 1-to-1 pairing between `old_changed` and `new_changed` for shifts.
    let mut candidate_pairs: Vec<(u8, usize, usize, u64)> = Vec::new();
    for (oi, o) in old_changed.iter().enumerate() {
        for (ni, n) in new_changed.iter().enumerate() {
            if let Some((tier, anchor)) = match_shift_anchor(o, n) {
                candidate_pairs.push((tier, oi, ni, anchor));
            }
        }
    }
    // Highest tier first, deterministic tie-break by (old_fact_id, new_fact_id).
    candidate_pairs.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| old_changed[a.1].fact_id.cmp(&old_changed[b.1].fact_id))
            .then_with(|| new_changed[a.2].fact_id.cmp(&new_changed[b.2].fact_id))
    });

    let mut used_old = vec![false; old_changed.len()];
    let mut used_new = vec![false; new_changed.len()];

    for (_tier, oi, ni, anchor_hash) in candidate_pairs {
        if used_old[oi] || used_new[ni] {
            continue;
        }
        used_old[oi] = true;
        used_new[ni] = true;

        let o = &old_changed[oi];
        let n = &new_changed[ni];
        let val_changed = o.validity != n.validity;
        let tok_changed = o.tokens != n.tokens;
        let shift_kind = classify_shift_kind(
            tok_changed,
            o.numeric_display.as_deref(),
            n.numeric_display.as_deref(),
            val_changed,
        );

        shifts_out.push(ValueAndTemporalShift {
            anchor_hash,
            shift_kind,
            old_fact_id: o.fact_id,
            new_fact_id: n.fact_id,
            old_dense_id: o.dense_id,
            new_dense_id: n.dense_id,
            title: n.title.clone().or_else(|| o.title.clone()),
            old_numeric_value: o.numeric_display.clone(),
            new_numeric_value: n.numeric_display.clone(),
            old_validity: o.validity,
            new_validity: n.validity,
            old_tokens: o.tokens.clone(),
            new_tokens: n.tokens.clone(),
            old_text: o.text.clone(),
            new_text: n.text.clone(),
        });

        let o_tier = o.sidecar.effective_trust_tier();
        let n_tier = n.sidecar.effective_trust_tier();
        if n_tier > o_tier {
            promotions_out.push(TrustPromotion {
                old_fact_id: o.fact_id,
                new_fact_id: n.fact_id,
                old_tier: o_tier,
                new_tier: n_tier,
                old_domain_bloom: o.sidecar.origin_domain_bloom,
                new_domain_bloom: n.sidecar.origin_domain_bloom,
                decoded_text: n.text.clone(),
            });
        }
    }

    // 3. Remaining unmatched `old_changed` -> `RetractedFacts`.
    for (oi, o) in old_changed.iter().enumerate() {
        if used_old[oi] {
            continue;
        }
        retracted_out.push(RetractedFact {
            fact_id: o.fact_id,
            old_dense_id: o.dense_id,
            reason: o.retraction_reason.unwrap_or(RetractionKind::Missing),
            valid_from_day: o.validity.0,
            valid_to_day: o.validity.1,
            title: o.title.clone(),
            tokens: o.tokens.clone(),
            decoded_text: o.text.clone(),
        });
    }

    // 4. Remaining unmatched `new_changed` -> `AddedFacts` + $O(\log N)$ Block-Max WAND
    // contradiction probe against surviving unchanged facts in `new_pack` (with 0 BPE decodes!).
    let changed_new_ids: std::collections::HashSet<FactId> =
        new_changed.iter().map(|n| n.fact_id).collect();

    for (ni, n) in new_changed.iter().enumerate() {
        if !used_new[ni] {
            added_out.push(AddedFact {
                fact_id: n.fact_id,
                new_dense_id: n.dense_id,
                valid_from_day: n.validity.0,
                valid_to_day: n.validity.1,
                trust_tier: n.sidecar.effective_trust_tier(),
                title: n.title.clone(),
                tokens: n.tokens.clone(),
                decoded_text: n.text.clone(),
            });
        }

        if let Some((new_pack, new_tomb, new_sidecars)) = surviving_bpack {
            let probe_len = n.tokens.len().min(8);
            if probe_len > 0 {
                let (hits, _) =
                    new_pack.search_block_max_wand(&n.tokens[..probe_len], None, new_tomb, 8);
                for hit in hits {
                    if changed_new_ids.contains(&hit.fact_id) {
                        continue;
                    }
                    let Some(pmeta) = new_pack.fact_meta_v2(hit.dense_id) else {
                        continue;
                    };
                    let peer_validity = decode_meta_validity(&pmeta);
                    if !intervals_overlap(n.validity, peer_validity) {
                        continue;
                    }
                    let peer_sc = new_sidecars
                        .and_then(|m| m.get(&hit.fact_id).copied())
                        .unwrap_or_default();
                    let peer_tokens = new_pack.fact_tokens(hit.dense_id);
                    // Zero BPE decode on unchanged surviving fact (`text = None`)!
                    let peer = AnalyzedFact::build(
                        hit.fact_id,
                        hit.dense_id,
                        peer_validity,
                        new_pack.fact_title(hit.dense_id).map(str::to_string),
                        peer_tokens,
                        None,
                        peer_sc,
                        None,
                    );
                    if let Some(muc) = detect_pair_contradiction(&peer, n) {
                        push_unique_contradiction(contradictions_out, muc);
                    }
                }
            }
        }
    }
}

fn push_unique_contradiction(
    list: &mut Vec<ContradictionCandidate>,
    cand: ContradictionCandidate,
) {
    if !list
        .iter()
        .any(|x| x.left_fact_id == cand.left_fact_id && x.right_fact_id == cand.right_fact_id)
    {
        list.push(cand);
    }
}

fn classify_shift_kind(
    tok_changed: bool,
    old_num: Option<&str>,
    new_num: Option<&str>,
    val_changed: bool,
) -> ShiftKind {
    let num_changed = match (old_num, new_num) {
        (Some(a), Some(b)) => a != b,
        _ => false,
    };
    match (num_changed, val_changed, tok_changed) {
        (true, true, _) => ShiftKind::NumericAndTemporal,
        (true, false, _) => ShiftKind::NumericValue,
        (false, true, false) => ShiftKind::TemporalValidity,
        (false, true, true) => ShiftKind::NumericAndTemporal,
        (false, false, _) => ShiftKind::TokenSequence,
    }
}

fn sort_report_deterministically(r: &mut EpistemicDiffReport) {
    r.added_facts.sort_by_key(|a| a.fact_id);
    r.retracted_facts.sort_by_key(|x| x.fact_id);
    r.value_and_temporal_shifts
        .sort_by_key(|s| (s.old_fact_id, s.new_fact_id));
    r.trust_promotions
        .sort_by_key(|p| (p.old_fact_id, p.new_fact_id));
    r.contradiction_candidates
        .sort_by_key(|c| (c.left_fact_id, c.right_fact_id));
}

#[inline]
pub(crate) fn is_bpack_fact_live(
    meta: &FactMetaV2,
    tomb: Option<&Tombstone>,
    dense_id: u32,
) -> bool {
    !meta.is_superseded() && !tomb.is_some_and(|t| t.is_dead(dense_id))
}

#[inline]
pub(crate) fn decode_meta_validity(meta: &FactMetaV2) -> (Option<Day>, Option<Day>) {
    let from = if meta.valid_from == BPACK_DAY_NONE {
        None
    } else {
        Some(meta.valid_from as Day)
    };
    let to = if meta.valid_to == BPACK_DAY_NONE {
        None
    } else {
        Some(meta.valid_to as Day)
    };
    (from, to)
}

/// Zero-allocation raw `TokenArena` comparison across two `.bpack` shards (`u24` or `u32`).
#[inline]
pub(crate) fn raw_bpack_tokens_equal(
    a_pack: &Bpack,
    a_dense: u32,
    a_meta: &FactMetaV2,
    b_pack: &Bpack,
    b_dense: u32,
    b_meta: &FactMetaV2,
) -> bool {
    if a_meta.block_len != b_meta.block_len {
        return false;
    }
    let count = a_meta.block_len as usize;
    if count == 0 {
        return true;
    }
    if a_pack.is_u24_arena() == b_pack.is_u24_arena() {
        let stride = if a_pack.is_u24_arena() { 3usize } else { 4usize };
        let a_arena = a_pack.raw_token_arena_slice();
        let b_arena = b_pack.raw_token_arena_slice();
        if let (Some(a_off), Some(b_off), Some(byte_len)) = (
            usize::try_from(a_meta.block_offset())
                .ok()
                .and_then(|o| o.checked_mul(stride)),
            usize::try_from(b_meta.block_offset())
                .ok()
                .and_then(|o| o.checked_mul(stride)),
            count.checked_mul(stride),
        ) {
            if let (Some(a_slice), Some(b_slice)) = (
                a_arena.get(a_off..a_off + byte_len),
                b_arena.get(b_off..b_off + byte_len),
            ) {
                return a_slice == b_slice;
            }
        }
    }
    a_pack.fact_tokens(a_dense) == b_pack.fact_tokens(b_dense)
}

fn is_sorted_by_fact_id(slice: &[&TypedEpistemicRecord]) -> bool {
    slice.windows(2).all(|w| w[0].fact_id <= w[1].fact_id)
}

fn resolve_record_text<T: Tokenizer>(
    rec: &TypedEpistemicRecord,
    tokenizer: Option<&T>,
    stats: &mut DiffExecutionStats,
) -> Option<String> {
    if let Some(ref s) = rec.text {
        Some(s.clone())
    } else {
        tokenizer.map(|tok| {
            stats.bpe_decodes_performed += 1;
            tok.decode(&rec.tokens)
        })
    }
}

fn analyze_typed_record<T: Tokenizer>(
    rec: &TypedEpistemicRecord,
    sidecars: Option<&EpistemicSidecarMap>,
    tokenizer: Option<&T>,
    stats: &mut DiffExecutionStats,
    retraction_reason: Option<RetractionKind>,
) -> AnalyzedFact {
    let sc = sidecars
        .and_then(|m| m.get(&rec.fact_id).copied())
        .unwrap_or(rec.sidecar);
    let txt = resolve_record_text(rec, tokenizer, stats);
    AnalyzedFact::build(
        rec.fact_id,
        rec.dense_id,
        (rec.valid_from_day, rec.valid_to_day),
        rec.title.clone(),
        rec.tokens.clone(),
        txt,
        sc,
        retraction_reason,
    )
}

#[inline]
pub(crate) fn combine_u64_pair(tag: u64, a: u64, b: u64) -> u64 {
    let mut buf = [0u8; 24];
    buf[0..8].copy_from_slice(&tag.to_le_bytes());
    buf[8..16].copy_from_slice(&a.to_le_bytes());
    buf[16..24].copy_from_slice(&b.to_le_bytes());
    fnv1a(&buf)
}

fn format_validity(v: (Option<Day>, Option<Day>)) -> String {
    let f = v
        .0
        .map(|d| d.to_string())
        .unwrap_or_else(|| "-inf".to_string());
    let t = v
        .1
        .map(|d| d.to_string())
        .unwrap_or_else(|| "+inf".to_string());
    format!("{f}..{t}")
}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn opt_str_json(s: Option<&str>) -> String {
    match s {
        Some(v) => format!("\"{}\"", json_escape(v)),
        None => "null".to_string(),
    }
}

fn opt_day_json(d: Option<Day>) -> String {
    match d {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpack::{compile_to_bytes, BuildOptions};
    use crate::index::Index;
    use crate::ingest::{ingest_raw_facts, RawFact};
    use crate::store::Store;
    use crate::tokenizer::O200kTokenizer;

    fn build_test_bpack(tok: &O200kTokenizer, statements: &[(&str, Option<&str>)]) -> Bpack {
        let mut store = Store::new();
        let mut index = Index::new();
        let raws: Vec<RawFact> = statements
            .iter()
            .map(|(s, title)| RawFact {
                statement: (*s).to_string(),
                source_span: (0, s.len()),
                aliases: Vec::new(),
                title: title.map(str::to_string),
            })
            .collect();
        ingest_raw_facts(&mut store, &mut index, tok, &raws, "spec", 20000);
        let bytes = compile_to_bytes(&store, &index, tok, &BuildOptions::default());
        Bpack::from_bytes(bytes).unwrap()
    }

    #[test]
    fn numeric_mention_extraction_parses_mpa_and_skips_identifiers() {
        let mentions =
            extract_numeric_mentions("Valve-A1 maximum operating pressure is 14.82 MPa.");
        assert_eq!(mentions.len(), 1);
        assert_eq!(mentions[0].raw, "14.82 MPa");
        assert!((mentions[0].value - 14.82).abs() < 1e-9);
        assert_eq!(mentions[0].unit, "MPa");
    }

    #[test]
    fn unit_diff_bpacks_detects_numeric_shift_and_formats_markdown_and_json() {
        let tok = O200kTokenizer::new();
        let old_pack = build_test_bpack(
            &tok,
            &[
                ("Valve-A maximum operating pressure is 14.82 MPa.", None),
                ("Coolant loop beta remains active.", None),
            ],
        );
        let new_pack = build_test_bpack(
            &tok,
            &[
                ("Valve-A maximum operating pressure is 12.0 MPa.", None),
                ("Coolant loop beta remains active.", None),
            ],
        );

        let report = diff_bpacks_with_tokenizer(&old_pack, None, &new_pack, None, &tok);
        assert_eq!(report.stats.unchanged_live_facts, 1);
        assert_eq!(report.stats.bpe_decodes_performed, 2);
        assert_eq!(report.value_and_temporal_shifts.len(), 1);
        assert_eq!(
            report.value_and_temporal_shifts[0].delta_summary(),
            "14.82 MPa -> 12.0 MPa"
        );
        assert!(report.to_markdown().contains("14.82 MPa -> 12.0 MPa"));
        assert!(report.to_json().contains("14.82 MPa -> 12.0 MPa"));
    }
}
