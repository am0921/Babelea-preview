//! Phase 6B Sub-Issue #23: Zero-LLM Query Modality Classifier & 40-Bit Bloom
//! 4-Term Monotone Submodular Packer with 1-Pass `TypedVerbatimSkeleton`.
//!
//! Combines:
//! 1. Multilingual (`EN`/`JA`/`ZH`) deterministic query modality routing
//!    ([`classify_query_modality`] -> `Current`, `AsOf(i32)`, `Diff`, `Aggregate`).
//! 2. 4-term monotone submodular objective:
//!    $$F(S) = F_{\text{rel}}(S) + F_{\text{cov}}(S) + F_{\text{fac}}(S) + F_{\text{div}}(S)$$
//!    evaluated via 1-cycle 40-bit Content Bloom bitwise coverage
//!    `((!covered_bloom40) & cand.bloom40 & mask40).count_ones()`.
//! 3. Upper-bound pruned Lin–Bilmes cost-normalized greedy optimization with singleton fallback.
//! 4. `Diff` mode `[prev, curr]` transition-pair bundling plus an 80–85% verbatim /
//!    15–20% compact 6–8 token [`TypedVerbatimSkeleton`] (`@s42[L2,2026-12]: Subj->Val`)
//!    two-tier budget partition (`< 100µs` for 128 candidates, $B \in [100, 500]$).

use crate::fact::{fnv1a, FactId};

/// Mask selecting the low 40 content-Bloom bits stored in `FactMetaV2::content_bloom40()`.
pub const BLOOM40_MASK: u64 = (1u64 << 40) - 1;

/// Precomputed concave diversity increments $\sqrt{k + 1} - \sqrt{k}$ for $k \in 0..16$.
const SQRT_DIFF_LUT: [f64; 16] = [
    1.000_000_000_000_00,
    0.414_213_562_373_10,
    0.317_837_245_195_78,
    0.267_949_192_431_12,
    0.236_067_977_499_79,
    0.213_421_765_283_39,
    0.196_261_568_294_60,
    0.182_675_813_681_48,
    0.171_572_875_253_81,
    0.162_277_660_168_38,
    0.154_347_130_187_02,
    0.147_467_556_793_53,
    0.141_421_356_237_31,
    0.136_055_512_754_64,
    0.131_249_219_725_04,
    0.126_905_654_600_40,
];

/// Temporal and comparative query modality classified with zero LLM calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryModality {
    /// Latest active non-superseded factual state.
    Current,
    /// Point-in-time historical snapshot anchored to a 4-digit year (`YYYY`).
    AsOf(i32),
    /// State-transition / comparative query requiring `[prev, curr]` evidence pairs.
    Diff,
    /// Enumeration, count, sum, average, or multi-entity synthesis across active facts.
    Aggregate,
}

/// Deterministically classifies `query` into [`QueryModality`] across English,
/// Japanese, and Chinese temporal & comparative lexical cues (`0` LLM tokens).
pub fn classify_query_modality(query: &str) -> QueryModality {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return QueryModality::Current;
    }

    let years = extract_all_years(&q);

    const DIFF_CUES: &[&str] = &[
        "diff ",
        "difference",
        "compare ",
        "comparison",
        " vs ",
        " vs.",
        "versus",
        "changed",
        "change from",
        "changes between",
        "before and after",
        "transition",
        "evolution",
        "migrated",
        "superseded",
        "history of",
        "timeline of",
        "previous and current",
        "old vs new",
        // Japanese
        "差分",
        "違い",
        "比較",
        "変更",
        "どう変わ",
        "変わっ",
        "変遷",
        "推移",
        "新旧",
        "前後",
        "履歴",
        // Chinese
        "差异",
        "区别",
        "比较",
        "对比",
        "变化",
        "变更",
        "演变",
        "新旧",
        "前后",
        "历史",
    ];
    if DIFF_CUES.iter().any(|c| q.contains(c)) || years.len() >= 2 {
        return QueryModality::Diff;
    }

    const AGG_CUES: &[&str] = &[
        "how many",
        "total ",
        "total?",
        "sum of",
        "average",
        "mean ",
        "median",
        "count of",
        "list all",
        "all active",
        "across all",
        "every ",
        "summarize",
        "summary of",
        "breakdown",
        // Japanese
        "合計",
        "総数",
        "総計",
        "平均",
        "一覧",
        "すべて",
        "全て",
        "いくつ",
        "何件",
        "何個",
        "何人",
        "件数",
        "集計",
        "まとめ",
        "内訳",
        // Chinese
        "总计",
        "合计",
        "总数",
        "平均",
        "所有",
        "全部",
        "多少个",
        "多少条",
        "汇总",
        "统计",
        "列表",
    ];
    if AGG_CUES.iter().any(|c| q.contains(c)) {
        return QueryModality::Aggregate;
    }

    if let Some(&year) = years.first() {
        const AS_OF_CUES: &[&str] = &[
            "as of",
            "in ",
            "during ",
            "at the end of",
            "back in",
            "circa",
            "on ",
            // Japanese
            "時点",
            "当時",
            "年現在",
            "年の",
            "年における",
            "において",
            "年",
            // Chinese
            "截至",
            "当时",
            "年时",
            "年的",
            "在",
        ];
        if AS_OF_CUES.iter().any(|c| q.contains(c)) {
            return QueryModality::AsOf(year);
        }
    }

    QueryModality::Current
}

/// Hashes normalized content stems of `text` into a 40-bit Bloom mask (`BLOOM40_MASK`).
pub fn compute_content_bloom40_mask(text: &str) -> u64 {
    let mut mask = 0u64;
    for stem in crate::text_norm::content_stems(text) {
        let h = fnv1a(stem.as_bytes());
        let bit_a = (h % 40) as u32;
        let bit_b = ((h >> 16) % 40) as u32;
        mask |= (1u64 << bit_a) | (1u64 << bit_b);
    }
    mask & BLOOM40_MASK
}

/// Candidate fact record supplied to the Phase 6B modal submodular packer.
#[derive(Clone, Debug)]
pub struct ModalCandidate {
    pub fact_id: FactId,
    /// Base retrieval / CHASE relevance score ($\ge 0$).
    pub relevance: f64,
    /// 40-bit content-feature Bloom mask (`FactMetaV2::content_bloom40()`).
    pub bloom40: u64,
    /// Token cost of the full verbatim span (`>= 1`).
    pub verbatim_tokens: usize,
    /// Optional explicit token cost for the compact skeleton (`6..=8` if `None`).
    pub skeleton_tokens: Option<usize>,
    /// Biba trust tier (`0..=3`, rendered as `L0`..`L3` in skeletons).
    pub tier: u8,
    /// Provenance source/document group identifier for concave source diversity.
    pub source_id: u32,
    /// Canonical subject surface (used for slot saturation, `Diff` pairing, and skeletons).
    pub subject: String,
    /// Canonical predicate / attribute key (used for slot saturation and `Diff` pairing).
    pub attribute_key: String,
    /// Compact normalized value rendered on the right-hand side of `Subj->Val` skeletons.
    pub value: String,
    /// Full verbatim evidence span text.
    pub verbatim_span: String,
    /// `YYYY-MM` timestamp tag (e.g. `"2026-12"`) rendered inside [`TypedVerbatimSkeleton`].
    pub year_month: String,
    /// Optional validity start year (`YYYY`).
    pub valid_from_year: Option<i32>,
    /// Optional validity end year (`YYYY`; `None` = open-ended).
    pub valid_to_year: Option<i32>,
    /// `true` if superseded by a newer state transition.
    pub is_superseded: bool,
    /// Optional predecessor `fact_id` superseded by this candidate (explicit `Diff` link).
    pub supersedes_fact_id: Option<FactId>,
}

/// Compact 6–8 token typed skeleton entry (`@s42[L2,2026-12]: Subj->Val`) eliminating
/// multi-turn round-trip dereference passes under tight 100–500 token budgets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedVerbatimSkeleton {
    pub fact_id: FactId,
    pub tier: u8,
    pub year_month: String,
    pub rendered: String,
    pub token_cost: usize,
}

impl TypedVerbatimSkeleton {
    /// Formats a candidate as `@s{id}[L{tier},{ym}]: {Subj}->{Val}` with deterministic
    /// UTF-8 character truncation keeping the token footprint strictly within `6..=8` tokens.
    pub fn from_candidate(cand: &ModalCandidate) -> Self {
        let tier = cand.tier.min(3);
        let ym_raw = cand.year_month.trim();
        let ym = if ym_raw.is_empty() {
            "2026-12".to_string()
        } else if ym_raw.is_ascii() && ym_raw.len() <= 7 && !ym_raw.contains(' ') {
            ym_raw.to_string()
        } else {
            let mut s = String::with_capacity(7);
            push_compact_clean(&mut s, ym_raw, 7);
            s
        };

        let mut rendered = String::with_capacity(40);
        rendered.push_str("@s");
        push_u64_decimal(&mut rendered, cand.fact_id);
        rendered.push_str("[L");
        rendered.push((b'0' + tier) as char);
        rendered.push(',');
        rendered.push_str(&ym);
        rendered.push_str("]: ");
        push_compact_clean(&mut rendered, &cand.subject, 12);
        rendered.push_str("->");
        push_compact_clean(&mut rendered, &cand.value, 12);

        let default_cost = estimate_skeleton_tokens_fast(&cand.subject, &cand.value);
        let token_cost = cand.skeleton_tokens.unwrap_or(default_cost).clamp(6, 8);
        Self {
            fact_id: cand.fact_id,
            tier,
            year_month: ym,
            rendered,
            token_cost,
        }
    }
}

/// Objective weights and budget ratios for [`pack_modal_submodular`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModalPackerConfig {
    /// Hard total token budget $B$ (e.g. $B \in [100, 500]$).
    pub budget_tokens: usize,
    /// Fraction of `budget_tokens` reserved for full verbatim spans (`0.80..=0.85`, default `0.82`);
    /// the remaining `15..=20%` is allocated to compact 6–8 token [`TypedVerbatimSkeleton`] items.
    pub verbatim_budget_ratio: f64,
    /// Weight on modality-adjusted relevance ($F_{\text{rel}}$).
    pub weight_relevance: f64,
    /// Weight per newly covered query 40-bit Bloom bit ($F_{\text{cov}}$).
    pub weight_query_coverage: f64,
    /// Weight on predicate-slot + corpus Bloom facility saturation ($F_{\text{fac}}$).
    pub weight_facility_saturation: f64,
    /// Decay factor $\gamma \in (0, 1)$ for slot saturation $(1 - \gamma^k)$.
    pub facility_gamma: f64,
    /// Weight on concave per-source square-root diversity $\sum_s \sqrt{c_s}$ ($F_{\text{div}}$).
    pub weight_source_diversity: f64,
    /// Co-survival bonus awarded to complete `[prev, curr]` transition pairs in `Diff` mode.
    pub diff_pair_bonus: f64,
}

impl Default for ModalPackerConfig {
    fn default() -> Self {
        Self {
            budget_tokens: 250,
            verbatim_budget_ratio: 0.82,
            weight_relevance: 1.0,
            weight_query_coverage: 0.65,
            weight_facility_saturation: 0.85,
            facility_gamma: 0.35,
            weight_source_diversity: 0.55,
            diff_pair_bonus: 2.0,
        }
    }
}

impl ModalPackerConfig {
    #[inline]
    pub fn with_budget(budget_tokens: usize) -> Self {
        Self {
            budget_tokens,
            ..Self::default()
        }
    }
}

/// Output of a 1-pass Phase 6B modal submodular pack.
#[derive(Clone, Debug, PartialEq)]
pub struct ModalPackResult {
    pub modality: QueryModality,
    /// Fact IDs packed as full verbatim spans (80–85% primary budget tier).
    pub verbatim_fact_ids: Vec<FactId>,
    /// Compact 6–8 token typed skeletons packed in the 15–20% secondary tier.
    pub skeletons: Vec<TypedVerbatimSkeleton>,
    /// Matched `(prev_fact_id, curr_fact_id)` transition pairs surviving in `Diff` mode.
    pub diff_pairs_covered: Vec<(FactId, FactId)>,
    pub verbatim_tokens: usize,
    pub skeleton_tokens: usize,
    pub total_tokens: usize,
    /// Final 40-bit Content Bloom union across all packed verbatim + skeleton items.
    pub covered_bloom40: u64,
    /// Total 4-term monotone submodular objective value $F(S)$.
    pub objective_value: f64,
}

impl ModalPackResult {
    /// Returns `true` if `fact_id` survived in either the verbatim tier or skeleton tier.
    pub fn contains_fact(&self, fact_id: FactId) -> bool {
        self.verbatim_fact_ids.contains(&fact_id)
            || self.skeletons.iter().any(|s| s.fact_id == fact_id)
    }

    /// Renders the 1-pass frame payload combining verbatim spans and compact typed skeletons.
    pub fn render_frame(&self, candidates: &[ModalCandidate]) -> String {
        let mut out = String::new();
        for &fid in &self.verbatim_fact_ids {
            if let Some(c) = candidates.iter().find(|c| c.fact_id == fid) {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&c.verbatim_span);
            }
        }
        for sk in &self.skeletons {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&sk.rendered);
        }
        out
    }
}

#[derive(Clone, Copy, Default)]
struct FastCand {
    modal_rel: f64,
    inv_v_cost: f64,
    inv_s_cost: f64,
    bloom40: u64,
    verbatim_cost: u16,
    skeleton_cost: u16,
    slot_idx: u16,
    src_idx: u16,
}

#[derive(Clone, Copy)]
struct FastWeights {
    w_rel: f64,
    w_cov: f64,
    w_fac_global_bit: f64,
    slot_gain_lut: [f64; 16],
    src_gain_lut: [f64; 16],
    diff_pair_bonus: f64,
    gamma: f64,
    w_fac: f64,
    w_div: f64,
}

impl FastWeights {
    fn from_cfg(cfg: &ModalPackerConfig) -> Self {
        let mut slot_gain_lut = [0.0f64; 16];
        let mut g_pow = 1.0f64;
        let base_slot = cfg.weight_facility_saturation * (1.0 - cfg.facility_gamma);
        for item in &mut slot_gain_lut {
            *item = base_slot * g_pow;
            g_pow *= cfg.facility_gamma;
        }
        let mut src_gain_lut = [0.0f64; 16];
        for (k, item) in src_gain_lut.iter_mut().enumerate() {
            *item = cfg.weight_source_diversity * SQRT_DIFF_LUT[k];
        }
        Self {
            w_rel: cfg.weight_relevance,
            w_cov: cfg.weight_query_coverage,
            w_fac_global_bit: cfg.weight_facility_saturation * 0.05,
            slot_gain_lut,
            src_gain_lut,
            diff_pair_bonus: cfg.diff_pair_bonus,
            gamma: cfg.facility_gamma,
            w_fac: cfg.weight_facility_saturation,
            w_div: cfg.weight_source_diversity,
        }
    }

    #[inline(always)]
    fn slot_gain(&self, k: u16) -> f64 {
        let ku = k as usize;
        if ku < 16 {
            self.slot_gain_lut[ku]
        } else {
            self.w_fac * (1.0 - self.gamma) * self.gamma.powi(k as i32)
        }
    }

    #[inline(always)]
    fn src_gain(&self, k: u16) -> f64 {
        let ku = k as usize;
        if ku < 16 {
            self.src_gain_lut[ku]
        } else {
            let kf = k as f64;
            self.w_div * ((kf + 1.0).sqrt() - kf.sqrt())
        }
    }
}

/// Runs query modality classification + 4-term monotone submodular packing with Lin–Bilmes
/// singleton fallback and 80–85% verbatim / 15–20% `TypedVerbatimSkeleton` budget allocation.
pub fn pack_for_query(
    query: &str,
    candidates: &[ModalCandidate],
    cfg: &ModalPackerConfig,
) -> ModalPackResult {
    let modality = classify_query_modality(query);
    let query_mask40 = compute_content_bloom40_mask(query);
    pack_modal_submodular(modality, query_mask40, candidates, cfg)
}

/// Core 4-term monotone submodular packer (`< 100µs` for 128 candidates).
pub fn pack_modal_submodular(
    modality: QueryModality,
    query_bloom40_mask: u64,
    candidates: &[ModalCandidate],
    cfg: &ModalPackerConfig,
) -> ModalPackResult {
    let budget = cfg.budget_tokens;
    if budget == 0 || candidates.is_empty() {
        return ModalPackResult {
            modality,
            verbatim_fact_ids: Vec::new(),
            skeletons: Vec::new(),
            diff_pairs_covered: Vec::new(),
            verbatim_tokens: 0,
            skeleton_tokens: 0,
            total_tokens: 0,
            covered_bloom40: 0,
            objective_value: 0.0,
        };
    }

    let mask40 = if query_bloom40_mask == 0 {
        BLOOM40_MASK
    } else {
        query_bloom40_mask & BLOOM40_MASK
    };

    if candidates.len() <= 128 {
        return pack_fast_128(modality, mask40, candidates, cfg);
    }

    pack_general_large(modality, mask40, candidates, cfg)
}

fn pack_fast_128(
    modality: QueryModality,
    mask40: u64,
    candidates: &[ModalCandidate],
    cfg: &ModalPackerConfig,
) -> ModalPackResult {
    let n = candidates.len();
    let budget = cfg.budget_tokens;
    let ratio = cfg.verbatim_budget_ratio.clamp(0.80, 0.85);
    let verbatim_budget = ((budget as f64) * ratio).floor() as usize;
    let skeleton_budget_target = budget.saturating_sub(verbatim_budget);
    let fw = FastWeights::from_cfg(cfg);

    let mut diff_pairs_buf = [(0usize, 0usize); 64];
    let mut num_diff_pairs = 0usize;
    let mut in_diff_mask: u128 = 0;
    if modality == QueryModality::Diff {
        num_diff_pairs = discover_diff_pairs_128(candidates, &mut diff_pairs_buf);
        let mut p = 0usize;
        while p < num_diff_pairs {
            let (pi, ci) = diff_pairs_buf[p];
            in_diff_mask |= (1u128 << pi) | (1u128 << ci);
            p += 1;
        }
    }
    let diff_pairs = &diff_pairs_buf[..num_diff_pairs];

    let mut slot_keys = [0u64; 256];
    let mut slot_ids = [0u16; 256];
    let mut num_slots = 0u16;

    let mut src_keys = [u32::MAX; 256];
    let mut src_ids = [0u16; 256];
    let mut num_srcs = 0u16;

    let mut fast = [FastCand::default(); 128];
    let mut ub_ratio = [0.0f64; 128];
    let mut best_single_val = 0.0f64;
    let mut best_single_pick: Option<(usize, Option<usize>, usize)> = None;

    let mut idx = 0usize;
    while idx < n {
        let c = &candidates[idx];
        let sh = compute_slot_hash_swar(&c.subject, &c.attribute_key, c.fact_id);
        let mut pos = (sh as usize) & 255;
        let slot_idx = loop {
            let k = slot_keys[pos];
            if k == 0 {
                slot_keys[pos] = sh;
                slot_ids[pos] = num_slots;
                let id = num_slots;
                num_slots += 1;
                break id;
            } else if k == sh {
                break slot_ids[pos];
            }
            pos = (pos + 1) & 255;
        };

        let sk_raw = c.source_id ^ 0x5a5a_5a5a;
        let mut spos = ((sk_raw as usize).wrapping_mul(0x9e37_79b1)) & 255;
        let src_idx = loop {
            let k = src_keys[spos];
            if k == u32::MAX {
                src_keys[spos] = c.source_id;
                src_ids[spos] = num_srcs;
                let id = num_srcs;
                num_srcs += 1;
                break id;
            } else if k == c.source_id {
                break src_ids[spos];
            }
            spos = (spos + 1) & 255;
        };

        let v_cost = c.verbatim_tokens.clamp(1, u16::MAX as usize) as u16;
        let s_cost = match c.skeleton_tokens {
            Some(st) => st.clamp(6, 8) as u16,
            None => estimate_skeleton_tokens_fast(&c.subject, &c.value) as u16,
        };
        let in_pair = (in_diff_mask & (1u128 << idx)) != 0;
        let modal_rel = adjust_relevance_for_modality(c, modality, in_pair);
        let bloom40 = c.bloom40 & BLOOM40_MASK;
        let inv_v = 1.0 / (v_cost as f64);
        let inv_s = 1.0 / (s_cost as f64);

        fast[idx] = FastCand {
            modal_rel,
            inv_v_cost: inv_v,
            inv_s_cost: inv_s,
            bloom40,
            verbatim_cost: v_cost,
            skeleton_cost: s_cost,
            slot_idx,
            src_idx,
        };

        if (v_cost as usize) <= verbatim_budget {
            let g0 = fw.w_rel * modal_rel
                + fw.w_cov * ((bloom40 & mask40).count_ones() as f64)
                + fw.slot_gain_lut[0]
                + fw.w_fac_global_bit * (bloom40.count_ones() as f64)
                + fw.src_gain_lut[0];
            ub_ratio[idx] = g0 * inv_v;
            if g0 > best_single_val {
                best_single_val = g0;
                best_single_pick = Some((idx, None, v_cost as usize));
            }
        }
        idx += 1;
    }

    let mut pair_ub_ratio = [0.0f64; 64];
    for (p_i, &(pi, ci)) in diff_pairs.iter().enumerate() {
        let pair_cost = (fast[pi].verbatim_cost as usize) + (fast[ci].verbatim_cost as usize);
        if pair_cost <= verbatim_budget {
            let val = pair_gain_raw(0, &[0; 128], &[0; 128], &fast[pi], &fast[ci], mask40, &fw);
            pair_ub_ratio[p_i] = val / (pair_cost as f64);
            if val > best_single_val {
                best_single_val = val;
                best_single_pick = Some((pi, Some(ci), pair_cost));
            }
        }
    }

    let full_mask: u128 = if n == 128 {
        u128::MAX
    } else {
        (1u128 << n) - 1
    };
    let mut rem_mask: u128 = full_mask;
    let mut covered_bloom: u64 = 0;
    let mut slot_counts = [0u16; 128];
    let mut src_counts = [0u16; 128];
    let mut greedy_obj = 0.0f64;
    let mut greedy_cost = 0usize;
    let mut verbatim_picks = [0usize; 128];
    let mut num_verbatim = 0usize;

    loop {
        let rem_budget = verbatim_budget.saturating_sub(greedy_cost);
        if rem_budget == 0 || rem_mask == 0 {
            break;
        }

        let mut best_ratio = 0.0f64;
        let mut best_choice: Option<(usize, Option<usize>, usize)> = None;

        for (p_i, &(pi, ci)) in diff_pairs.iter().enumerate() {
            let p_bit = (1u128 << pi) | (1u128 << ci);
            if (rem_mask & p_bit) != p_bit || pair_ub_ratio[p_i] <= best_ratio {
                continue;
            }
            let pair_cost = (fast[pi].verbatim_cost as usize) + (fast[ci].verbatim_cost as usize);
            if pair_cost > rem_budget {
                pair_ub_ratio[p_i] = 0.0;
                continue;
            }
            let gain = pair_gain_raw(
                covered_bloom,
                &slot_counts,
                &src_counts,
                &fast[pi],
                &fast[ci],
                mask40,
                &fw,
            );
            let r = gain / (pair_cost as f64);
            pair_ub_ratio[p_i] = r;
            if r > best_ratio {
                best_ratio = r;
                best_choice = Some((pi, Some(ci), pair_cost));
            }
        }

        let mut scan = rem_mask;
        while scan != 0 {
            let i = scan.trailing_zeros() as usize;
            scan &= scan - 1;

            if ub_ratio[i] <= best_ratio {
                continue;
            }
            let c = &fast[i];
            let cost = c.verbatim_cost as usize;
            if cost > rem_budget {
                ub_ratio[i] = 0.0;
                rem_mask &= !(1u128 << i);
                continue;
            }
            let gain = single_gain_raw(covered_bloom, &slot_counts, &src_counts, c, mask40, &fw);
            let r = gain * c.inv_v_cost;
            ub_ratio[i] = r;
            if r > best_ratio {
                best_ratio = r;
                best_choice = Some((i, None, cost));
            }
        }

        let Some((first_idx, second_opt, step_cost)) = best_choice else {
            break;
        };

        let g1 = single_gain_raw(
            covered_bloom,
            &slot_counts,
            &src_counts,
            &fast[first_idx],
            mask40,
            &fw,
        );
        covered_bloom |= fast[first_idx].bloom40;
        slot_counts[fast[first_idx].slot_idx as usize] += 1;
        src_counts[fast[first_idx].src_idx as usize] += 1;
        greedy_obj += g1;
        rem_mask &= !(1u128 << first_idx);
        verbatim_picks[num_verbatim] = first_idx;
        num_verbatim += 1;

        if let Some(sec_idx) = second_opt {
            let g2 = single_gain_raw(
                covered_bloom,
                &slot_counts,
                &src_counts,
                &fast[sec_idx],
                mask40,
                &fw,
            ) + fw.diff_pair_bonus;
            covered_bloom |= fast[sec_idx].bloom40;
            slot_counts[fast[sec_idx].slot_idx as usize] += 1;
            src_counts[fast[sec_idx].src_idx as usize] += 1;
            greedy_obj += g2;
            rem_mask &= !(1u128 << sec_idx);
            verbatim_picks[num_verbatim] = sec_idx;
            num_verbatim += 1;
        }
        greedy_cost += step_cost;
    }

    let mut packed_mask: u128 = 0;
    if best_single_val > greedy_obj {
        if let Some((first_idx, second_opt, cost)) = best_single_pick {
            covered_bloom = 0;
            slot_counts = [0u16; 128];
            src_counts = [0u16; 128];
            num_verbatim = 0;

            let g1 = single_gain_raw(
                covered_bloom,
                &slot_counts,
                &src_counts,
                &fast[first_idx],
                mask40,
                &fw,
            );
            covered_bloom |= fast[first_idx].bloom40;
            slot_counts[fast[first_idx].slot_idx as usize] += 1;
            src_counts[fast[first_idx].src_idx as usize] += 1;
            greedy_obj = g1;
            verbatim_picks[num_verbatim] = first_idx;
            num_verbatim += 1;
            packed_mask |= 1u128 << first_idx;

            if let Some(sec_idx) = second_opt {
                let g2 = single_gain_raw(
                    covered_bloom,
                    &slot_counts,
                    &src_counts,
                    &fast[sec_idx],
                    mask40,
                    &fw,
                ) + fw.diff_pair_bonus;
                covered_bloom |= fast[sec_idx].bloom40;
                slot_counts[fast[sec_idx].slot_idx as usize] += 1;
                src_counts[fast[sec_idx].src_idx as usize] += 1;
                greedy_obj += g2;
                verbatim_picks[num_verbatim] = sec_idx;
                num_verbatim += 1;
                packed_mask |= 1u128 << sec_idx;
            }
            greedy_cost = cost;
        }
    } else {
        for &vi in &verbatim_picks[..num_verbatim] {
            packed_mask |= 1u128 << vi;
        }
    }

    let verbatim_used = greedy_cost;

    let max_skeleton_cap = if num_verbatim == 0 {
        budget
    } else {
        let twenty_pct = ((budget as f64) * 0.20).ceil() as usize;
        skeleton_budget_target
            .max(twenty_pct)
            .min(budget.saturating_sub(verbatim_used))
    };

    let mut skeleton_picks = [0usize; 64];
    let mut num_skeletons = 0usize;
    let mut skeleton_used = 0usize;

    if modality == QueryModality::Diff {
        for &(pi, ci) in diff_pairs {
            let p_in = (packed_mask & (1u128 << pi)) != 0;
            let c_in = (packed_mask & (1u128 << ci)) != 0;
            let partner_opt = if p_in && !c_in {
                Some(ci)
            } else if c_in && !p_in {
                Some(pi)
            } else {
                None
            };
            if let Some(partner) = partner_opt {
                let scost = fast[partner].skeleton_cost as usize;
                if skeleton_used + scost <= max_skeleton_cap {
                    let g = single_gain_raw(
                        covered_bloom,
                        &slot_counts,
                        &src_counts,
                        &fast[partner],
                        mask40,
                        &fw,
                    ) + fw.diff_pair_bonus;
                    covered_bloom |= fast[partner].bloom40;
                    slot_counts[fast[partner].slot_idx as usize] += 1;
                    src_counts[fast[partner].src_idx as usize] += 1;
                    greedy_obj += g;
                    packed_mask |= 1u128 << partner;
                    skeleton_picks[num_skeletons] = partner;
                    num_skeletons += 1;
                    skeleton_used += scost;
                }
            }
        }
    }

    let mut sk_rem_mask = full_mask & !packed_mask;
    let sk_stage_budget = max_skeleton_cap.saturating_sub(skeleton_used);

    if sk_stage_budget >= 6 && sk_rem_mask != 0 {
        let base_bloom = covered_bloom;
        let base_obj = greedy_obj;
        let base_num_sk = num_skeletons;
        let base_sk_used = skeleton_used;

        let mut sk_ub = [0.0f64; 128];
        let mut best_sk_single_gain = 0.0f64;
        let mut best_sk_single_idx: Option<usize> = None;

        let mut init_scan = sk_rem_mask;
        while init_scan != 0 {
            let i = init_scan.trailing_zeros() as usize;
            init_scan &= init_scan - 1;
            let c = &fast[i];
            if (c.skeleton_cost as usize) <= sk_stage_budget {
                let g = single_gain_raw(covered_bloom, &slot_counts, &src_counts, c, mask40, &fw);
                sk_ub[i] = g * c.inv_s_cost;
                if g > best_sk_single_gain {
                    best_sk_single_gain = g;
                    best_sk_single_idx = Some(i);
                }
            } else {
                sk_rem_mask &= !(1u128 << i);
            }
        }

        let mut extra_used = 0usize;
        loop {
            let rem = sk_stage_budget.saturating_sub(extra_used);
            if rem < 6 || sk_rem_mask == 0 {
                break;
            }
            let mut best_r = 0.0f64;
            let mut best_i: Option<(usize, f64)> = None;

            let mut scan = sk_rem_mask;
            while scan != 0 {
                let i = scan.trailing_zeros() as usize;
                scan &= scan - 1;
                if sk_ub[i] <= best_r {
                    continue;
                }
                let c = &fast[i];
                if (c.skeleton_cost as usize) > rem {
                    sk_ub[i] = 0.0;
                    sk_rem_mask &= !(1u128 << i);
                    continue;
                }
                let g = single_gain_raw(covered_bloom, &slot_counts, &src_counts, c, mask40, &fw);
                let r = g * c.inv_s_cost;
                sk_ub[i] = r;
                if r > best_r {
                    best_r = r;
                    best_i = Some((i, g));
                }
            }

            let Some((chosen, gain)) = best_i else {
                break;
            };
            covered_bloom |= fast[chosen].bloom40;
            slot_counts[fast[chosen].slot_idx as usize] += 1;
            src_counts[fast[chosen].src_idx as usize] += 1;
            greedy_obj += gain;
            extra_used += fast[chosen].skeleton_cost as usize;
            sk_rem_mask &= !(1u128 << chosen);
            packed_mask |= 1u128 << chosen;
            skeleton_picks[num_skeletons] = chosen;
            num_skeletons += 1;
        }
        skeleton_used += extra_used;

        if base_obj + best_sk_single_gain > greedy_obj {
            if let Some(idx) = best_sk_single_idx {
                covered_bloom = base_bloom | fast[idx].bloom40;
                greedy_obj = base_obj + best_sk_single_gain;
                num_skeletons = base_num_sk;
                skeleton_picks[num_skeletons] = idx;
                num_skeletons += 1;
                skeleton_used = base_sk_used + (fast[idx].skeleton_cost as usize);
                packed_mask = 0;
                for &vi in &verbatim_picks[..num_verbatim] {
                    packed_mask |= 1u128 << vi;
                }
                for &si in &skeleton_picks[..num_skeletons] {
                    packed_mask |= 1u128 << si;
                }
            }
        }
    }

    let mut verbatim_fact_ids = Vec::with_capacity(num_verbatim);
    for &vi in &verbatim_picks[..num_verbatim] {
        verbatim_fact_ids.push(candidates[vi].fact_id);
    }

    let mut skeletons = Vec::with_capacity(num_skeletons);
    for &si in &skeleton_picks[..num_skeletons] {
        skeletons.push(TypedVerbatimSkeleton::from_candidate(&candidates[si]));
    }

    let mut diff_pairs_covered = Vec::new();
    for &(pi, ci) in diff_pairs {
        let both = (1u128 << pi) | (1u128 << ci);
        if (packed_mask & both) == both {
            diff_pairs_covered.push((candidates[pi].fact_id, candidates[ci].fact_id));
        }
    }

    ModalPackResult {
        modality,
        verbatim_fact_ids,
        skeletons,
        diff_pairs_covered,
        verbatim_tokens: verbatim_used,
        skeleton_tokens: skeleton_used,
        total_tokens: verbatim_used + skeleton_used,
        covered_bloom40: covered_bloom,
        objective_value: greedy_obj,
    }
}

fn pack_general_large(
    modality: QueryModality,
    mask40: u64,
    candidates: &[ModalCandidate],
    cfg: &ModalPackerConfig,
) -> ModalPackResult {
    let mut indices: Vec<usize> = (0..candidates.len()).collect();
    indices.sort_unstable_by(|&a, &b| {
        let ra = candidates[a].relevance / (candidates[a].verbatim_tokens.max(1) as f64);
        let rb = candidates[b].relevance / (candidates[b].verbatim_tokens.max(1) as f64);
        rb.total_cmp(&ra)
    });
    indices.truncate(128);
    let top_slice: Vec<ModalCandidate> =
        indices.into_iter().map(|i| candidates[i].clone()).collect();
    pack_fast_128(modality, mask40, &top_slice, cfg)
}

#[inline(always)]
fn single_gain_raw(
    covered_bloom: u64,
    slot_counts: &[u16; 128],
    src_counts: &[u16; 128],
    c: &FastCand,
    query_mask40: u64,
    fw: &FastWeights,
) -> f64 {
    let uncovered_cand = (!covered_bloom) & c.bloom40;
    let new_query_bits = (uncovered_cand & query_mask40).count_ones() as f64;
    let new_global_bits = uncovered_cand.count_ones() as f64;

    fw.w_rel * c.modal_rel
        + fw.w_cov * new_query_bits
        + fw.slot_gain(slot_counts[c.slot_idx as usize])
        + fw.w_fac_global_bit * new_global_bits
        + fw.src_gain(src_counts[c.src_idx as usize])
}

#[inline(always)]
fn pair_gain_raw(
    covered_bloom: u64,
    slot_counts: &[u16; 128],
    src_counts: &[u16; 128],
    a: &FastCand,
    b: &FastCand,
    query_mask40: u64,
    fw: &FastWeights,
) -> f64 {
    let g_a = single_gain_raw(covered_bloom, slot_counts, src_counts, a, query_mask40, fw);
    let cov_after_a = covered_bloom | a.bloom40;
    let uncovered_b = (!cov_after_a) & b.bloom40;
    let new_q_b = (uncovered_b & query_mask40).count_ones() as f64;
    let new_glob_b = uncovered_b.count_ones() as f64;

    let slot_k_b = slot_counts[b.slot_idx as usize] + u16::from(b.slot_idx == a.slot_idx);
    let src_k_b = src_counts[b.src_idx as usize] + u16::from(b.src_idx == a.src_idx);

    let g_b = fw.w_rel * b.modal_rel
        + fw.w_cov * new_q_b
        + fw.slot_gain(slot_k_b)
        + fw.w_fac_global_bit * new_glob_b
        + fw.src_gain(src_k_b);

    g_a + g_b + fw.diff_pair_bonus
}

#[inline(always)]
fn adjust_relevance_for_modality(
    c: &ModalCandidate,
    modality: QueryModality,
    in_diff_pair: bool,
) -> f64 {
    let base = if c.relevance > 0.0 { c.relevance } else { 0.0 };
    match modality {
        QueryModality::Current => {
            if c.is_superseded {
                base * 0.20
            } else {
                base
            }
        }
        QueryModality::AsOf(year) => {
            let after_start = match c.valid_from_year {
                Some(y) => year >= y,
                None => true,
            };
            let before_end = match c.valid_to_year {
                Some(y) => year <= y,
                None => true,
            };
            if after_start && before_end {
                base * 1.25
            } else {
                base * 0.15
            }
        }
        QueryModality::Diff => {
            if in_diff_pair || c.supersedes_fact_id.is_some() {
                base * 1.20
            } else {
                base * 0.85
            }
        }
        QueryModality::Aggregate => {
            if c.is_superseded {
                base * 0.25
            } else {
                base
            }
        }
    }
}

fn discover_diff_pairs_128(
    candidates: &[ModalCandidate],
    out: &mut [(usize, usize); 64],
) -> usize {
    let mut count = 0usize;
    let mut paired_mask: u128 = 0;

    for (curr_idx, curr) in candidates.iter().enumerate() {
        if count >= 64 {
            break;
        }
        if let Some(prev_fid) = curr.supersedes_fact_id {
            if (paired_mask & (1u128 << curr_idx)) != 0 {
                continue;
            }
            for (prev_idx, p) in candidates.iter().enumerate() {
                if prev_idx != curr_idx
                    && p.fact_id == prev_fid
                    && (paired_mask & (1u128 << prev_idx)) == 0
                {
                    paired_mask |= (1u128 << prev_idx) | (1u128 << curr_idx);
                    out[count] = (prev_idx, curr_idx);
                    count += 1;
                    break;
                }
            }
        }
    }

    for (curr_idx, curr) in candidates.iter().enumerate() {
        if count >= 64 {
            break;
        }
        if (paired_mask & (1u128 << curr_idx)) != 0
            || curr.is_superseded
            || curr.subject.is_empty()
            || curr.attribute_key.is_empty()
        {
            continue;
        }
        for (pi, prev) in candidates.iter().enumerate() {
            if pi != curr_idx
                && (paired_mask & (1u128 << pi)) == 0
                && prev.is_superseded
                && prev.subject.eq_ignore_ascii_case(&curr.subject)
                && prev.attribute_key.eq_ignore_ascii_case(&curr.attribute_key)
                && prev.value != curr.value
            {
                paired_mask |= (1u128 << pi) | (1u128 << curr_idx);
                out[count] = (pi, curr_idx);
                count += 1;
                break;
            }
        }
    }

    count
}

/// 8-byte SWAR case-folded slot hash (`O(len / 8)` word mix with zero per-byte function calls).
#[inline(always)]
fn compute_slot_hash_swar(subject: &str, attribute_key: &str, fact_id: FactId) -> u64 {
    let sb = subject.as_bytes();
    let ab = attribute_key.as_bytes();
    if sb.is_empty() && ab.is_empty() {
        return if fact_id == 0 { 1 } else { fact_id };
    }
    let h1 = fold_case_bytes_u64(sb, 0x9e37_79b9_7f4a_7c15);
    let h2 = fold_case_bytes_u64(ab, h1 ^ 0xbf58_476d_1ce4_e5b9);
    if h2 == 0 {
        1
    } else {
        h2
    }
}

#[inline(always)]
fn fold_case_bytes_u64(bytes: &[u8], mut acc: u64) -> u64 {
    let len = bytes.len();
    acc ^= len as u64;
    let mut off = 0usize;
    while off + 8 <= len {
        let mut chunk = [0u8; 8];
        chunk.copy_from_slice(&bytes[off..off + 8]);
        let w = u64::from_le_bytes(chunk) | 0x2020_2020_2020_2020;
        acc = (acc ^ w).wrapping_mul(0x94d0_49bb_1331_11eb);
        off += 8;
    }
    if off < len {
        let mut tail = 0u64;
        let mut shift = 0u32;
        while off < len {
            tail |= ((bytes[off] | 0x20) as u64) << shift;
            shift += 8;
            off += 1;
        }
        acc = (acc ^ tail).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    acc ^ (acc >> 31)
}

fn push_u64_decimal(out: &mut String, mut v: u64) {
    if v == 0 {
        out.push('0');
        return;
    }
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    while v > 0 {
        digits[len] = b'0' + (v % 10) as u8;
        v /= 10;
        len += 1;
    }
    while len > 0 {
        len -= 1;
        out.push(digits[len] as char);
    }
}

fn push_compact_clean(out: &mut String, raw: &str, max_chars: usize) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        out.push('_');
        return;
    }
    if trimmed.is_ascii() {
        let bytes = trimmed.as_bytes();
        let start = out.len();
        let mut count = 0usize;
        let mut i = 0usize;
        while i < bytes.len() && count < max_chars {
            let b = bytes[i];
            if !b.is_ascii_whitespace() {
                out.push(b as char);
                count += 1;
            }
            i += 1;
        }
        if out.len() == start {
            out.push('_');
        }
        return;
    }
    let start_len = out.len();
    let mut count = 0usize;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if count >= max_chars {
            break;
        }
        out.push(ch);
        count += 1;
    }
    if out.len() == start_len {
        out.push('_');
    }
}

#[inline(always)]
fn estimate_skeleton_tokens_fast(subject: &str, value: &str) -> usize {
    let s_len = if subject.len() < 12 { subject.len() } else { 12 };
    let v_len = if value.len() < 12 { value.len() } else { 12 };
    let approx_len = s_len + v_len;
    if approx_len <= 8 {
        6
    } else if approx_len <= 16 {
        7
    } else {
        8
    }
}

fn extract_all_years(q_lower: &str) -> Vec<i32> {
    let bytes = q_lower.as_bytes();
    let mut years = Vec::new();
    if bytes.len() < 4 {
        return years;
    }
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        if bytes[i..i + 4].iter().all(|b| b.is_ascii_digit()) {
            let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
            let next_digit = i + 4 < bytes.len() && bytes[i + 4].is_ascii_digit();
            if !prev_digit && !next_digit {
                if let Ok(s) = std::str::from_utf8(&bytes[i..i + 4]) {
                    if let Ok(y) = s.parse::<i32>() {
                        if (1800..=2200).contains(&y) && !years.contains(&y) {
                            years.push(y);
                        }
                    }
                }
            }
            i += 4;
        } else {
            i += 1;
        }
    }
    years
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_modalities_across_en_ja_zh() {
        assert_eq!(
            classify_query_modality("What is the current port of BabeleaRPC?"),
            QueryModality::Current
        );
        assert_eq!(
            classify_query_modality("As of 2024, who led HeliosDB?"),
            QueryModality::AsOf(2024)
        );
        assert_eq!(
            classify_query_modality("2025年時点のBabeleaのバージョンは？"),
            QueryModality::AsOf(2025)
        );
        assert_eq!(
            classify_query_modality("截至2023年系统的默认端口是多少？"),
            QueryModality::AsOf(2023)
        );
        assert_eq!(
            classify_query_modality("How did the memory limit change between 2024 and 2026?"),
            QueryModality::Diff
        );
        assert_eq!(
            classify_query_modality("旧仕様と新仕様の差分を比較してください"),
            QueryModality::Diff
        );
        assert_eq!(
            classify_query_modality("比较新旧版本的配置差异"),
            QueryModality::Diff
        );
        assert_eq!(
            classify_query_modality("How many microservices are active in total?"),
            QueryModality::Aggregate
        );
        assert_eq!(
            classify_query_modality("有効なエンドポイントの総数と一覧を教えて"),
            QueryModality::Aggregate
        );
        assert_eq!(
            classify_query_modality("统计所有活跃节点的数量总计"),
            QueryModality::Aggregate
        );
    }

    #[test]
    fn lin_bilmes_singleton_fallback_beats_greedy_knapsack_trap() {
        let trap_small = ModalCandidate {
            fact_id: 1,
            relevance: 1.5,
            bloom40: 0b1,
            verbatim_tokens: 10,
            skeleton_tokens: Some(6),
            tier: 2,
            source_id: 1,
            subject: "Trap".to_string(),
            attribute_key: "note".to_string(),
            value: "x".to_string(),
            verbatim_span: "Short distractor note.".to_string(),
            year_month: "2026-12".to_string(),
            valid_from_year: Some(2026),
            valid_to_year: None,
            is_superseded: false,
            supersedes_fact_id: None,
        };
        let gold_large = ModalCandidate {
            fact_id: 2,
            relevance: 10.5,
            bloom40: 0x00ff_ffff,
            verbatim_tokens: 80,
            skeleton_tokens: Some(8),
            tier: 3,
            source_id: 2,
            subject: "GoldSpec".to_string(),
            attribute_key: "contract".to_string(),
            value: "v3".to_string(),
            verbatim_span:
                "Complete verified specification block covering 24 query Bloom features."
                    .to_string(),
            year_month: "2026-12".to_string(),
            valid_from_year: Some(2026),
            valid_to_year: None,
            is_superseded: false,
            supersedes_fact_id: None,
        };

        let cfg = ModalPackerConfig::with_budget(100);
        let res = pack_modal_submodular(
            QueryModality::Current,
            0x00ff_ffff,
            &[trap_small, gold_large],
            &cfg,
        );
        assert_eq!(res.verbatim_fact_ids, vec![2]);
        assert_eq!(res.skeletons.len(), 1);
        assert_eq!(res.skeletons[0].fact_id, 1);
        assert!(res.total_tokens <= 100);
    }
}
