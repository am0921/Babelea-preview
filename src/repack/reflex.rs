//! Phase 6B Sub-Issue #21: 0-Token Certified Reflex Short-Circuit.
//!
//! Dual of Babelea's `0`-token no-match passthrough: when a single-attribute
//! factual query (`CURRENT` or `AS_OF`) resolves to a verified (`tier >= 3`),
//! conflict-free (`disputed == false`), interrogative-aligned top candidate
//! exceeding the calibrated runner-up score margin (`score_gap >= threshold`),
//! `try_reflex_short_circuit` returns a deterministic [`ReflexCertifiedAnswer`]
//! in `< 200µs` without invoking an LLM (`0` tokens consumed). Any ambiguity,
//! active conflict, temporal mismatch, or multi-hop / comparative / aggregate
//! composition falls back safely to [`ReflexDecision::FallbackToFrame`].

use crate::fact::{fnv1a, Day, FactId};

/// Semantic category of an atomic fact's value slot, checked against the
/// query's interrogative frame before permitting a 0-token short-circuit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReflexAttributeKind {
    /// Person or organization agent (`who`, `だれ`, `誰`, `谁`).
    Agent,
    /// Geographic location, region, or address (`where`, `どこ`, `哪里`).
    Location,
    /// Date, year, timestamp, or schedule point (`when`, `いつ`, `何时`).
    Temporal,
    /// Numeric quantity, port, version, price, or scalar metric (`how much`, `いくら`, `多少`).
    Numeric,
    /// General symbolic entity, status, identifier, or string value (`what`, `which`, `何`).
    EntityOrScalar,
}

/// Temporal modality permitted by the 0-token reflex gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReflexQueryWindow {
    /// Latest active non-superseded state (`CURRENT`).
    Current { reference_day: Option<Day> },
    /// Point-in-time historical lookup (`AS_OF`, constrained to a year or epoch day).
    AsOfYear(i32),
}

/// Candidate fact evaluated by [`try_reflex_short_circuit`].
#[derive(Clone, Debug, PartialEq)]
pub struct ReflexCandidate {
    pub fact_id: FactId,
    pub score: f64,
    /// Biba trust-lattice tier (`0..=3`; verified short-circuit defaults to `tier >= 3`).
    pub tier: u8,
    /// `true` if `TAG_CONSTRAINT_ATOMS` / supersession audit detected an active conflict (`UNSAT > 0`).
    pub disputed: bool,
    /// `true` if superseded by a newer fact in `CURRENT` mode.
    pub is_superseded: bool,
    /// `true` if synthesized via multi-hop graph composition rather than a direct single-hop span.
    pub is_multi_hop: bool,
    /// Canonical subject surface or alias matched by the fact.
    pub subject: String,
    /// Canonical attribute / predicate key (e.g. `"capital"`, `"port"`, `"ceo"`, `"首都"`).
    pub attribute_key: String,
    /// Value-type category for interrogative alignment.
    pub attribute_kind: ReflexAttributeKind,
    /// Verbatim UTF-8 source span backing this fact.
    pub verbatim_span: String,
    /// Canonical normalized value extracted from the span.
    pub normalized_value: String,
    /// Optional start year (`YYYY`) for `AS_OF` validity checks.
    pub valid_from_year: Option<i32>,
    /// Optional inclusive end year (`YYYY`) for `AS_OF` validity checks (`None` = still open).
    pub valid_to_year: Option<i32>,
    /// Optional validity start day (Unix epoch days).
    pub valid_from_day: Option<Day>,
    /// Optional validity end day (Unix epoch days; `None` = open-ended).
    pub valid_to_day: Option<Day>,
    /// Source-page / provenance digest seed folded into `proof_digest`.
    pub source_hash: u64,
}

impl ReflexCandidate {
    fn covers_window(&self, window: ReflexQueryWindow) -> bool {
        match window {
            ReflexQueryWindow::Current { reference_day } => {
                if self.is_superseded {
                    return false;
                }
                if let Some(day) = reference_day {
                    if let Some(from) = self.valid_from_day {
                        if day < from {
                            return false;
                        }
                    }
                    if let Some(to) = self.valid_to_day {
                        if day > to {
                            return false;
                        }
                    }
                }
                true
            }
            ReflexQueryWindow::AsOfYear(year) => {
                if let Some(from) = self.valid_from_year {
                    if year < from {
                        return false;
                    }
                }
                if let Some(to) = self.valid_to_year {
                    if year > to {
                        return false;
                    }
                }
                // An `AS_OF` query without explicit year bounds on a superseded fact cannot
                // certify historical validity safely.
                !(self.is_superseded
                    && self.valid_from_year.is_none()
                    && self.valid_to_year.is_none())
            }
        }
    }
}

/// Configuration thresholds for the 0-token certified reflex gate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflexConfig {
    /// Minimum Biba trust tier required for short-circuiting (default: `3`).
    pub min_trust_tier: u8,
    /// Minimum absolute retrieval score for the top candidate.
    pub min_top_score: f64,
    /// Minimum calibrated score margin `top.score - runner_up.score` (`score_gap >= threshold`).
    pub score_gap_threshold: f64,
    /// Optional reference day for `CURRENT` temporal validity checks.
    pub reference_day: Option<Day>,
}

impl Default for ReflexConfig {
    fn default() -> Self {
        Self {
            min_trust_tier: 3,
            min_top_score: 1.0,
            score_gap_threshold: 0.75,
            reference_day: None,
        }
    }
}

/// Deterministic 0-token answer payload emitted when all reflex safety invariants hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflexCertifiedAnswer {
    pub fact_id: FactId,
    pub verbatim_span: String,
    pub normalized_value: String,
    /// Deterministic 256-bit proof digest binding `fact_id`, `tier`, `source_hash`,
    /// `verbatim_span`, and `normalized_value`.
    pub proof_digest: [u8; 32],
}

impl ReflexCertifiedAnswer {
    /// Hex-encodes `proof_digest` as a lowercase 64-character string for wire transport.
    pub fn proof_digest_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &b in &self.proof_digest {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }
}

/// Outcome of the 0-token reflex gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReflexDecision {
    /// Certified deterministic answer returned in `< 200µs` with `0` LLM tokens.
    ShortCircuit(ReflexCertifiedAnswer),
    /// Any ambiguity, conflict, low trust, or compositional query safely defers to frame packing.
    FallbackToFrame,
}

/// Diagnostic reason when [`try_reflex_short_circuit_detailed`] falls back to the full frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReflexFallbackReason {
    EmptyQueryOrCandidates,
    NonSingleAttributeModality,
    UntrustedTier,
    ActiveConflict,
    MultiHopCandidate,
    TemporalMismatch,
    InterrogativeMismatch,
    InsufficientScoreMargin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InterrogativeExpectation {
    Agent,
    Location,
    Temporal,
    Numeric,
    GeneralSingleAttribute,
}

/// Attempt a `< 200µs`, `0`-token certified reflex short-circuit over scored candidates.
pub fn try_reflex_short_circuit(
    query: &str,
    candidates: &[ReflexCandidate],
    cfg: &ReflexConfig,
) -> ReflexDecision {
    try_reflex_short_circuit_detailed(query, candidates, cfg).0
}

/// Same as [`try_reflex_short_circuit`], additionally returning the exact fallback reason
/// whenever [`ReflexDecision::FallbackToFrame`] is chosen.
pub fn try_reflex_short_circuit_detailed(
    query: &str,
    candidates: &[ReflexCandidate],
    cfg: &ReflexConfig,
) -> (ReflexDecision, Option<ReflexFallbackReason>) {
    let trimmed = query.trim();
    if trimmed.is_empty() || candidates.is_empty() {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::EmptyQueryOrCandidates),
        );
    }

    let q_lower = trimmed.to_lowercase();

    // 1. Modality & single-attribute composition guard (`CURRENT` / `AS_OF` only).
    let Some(window) = classify_reflex_window(&q_lower, cfg.reference_day) else {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::NonSingleAttributeModality),
        );
    };

    // Filter out NaN/infinite scores defensively and rank descending by score, tie-breaking by fact_id.
    let mut ranked: Vec<&ReflexCandidate> = candidates
        .iter()
        .filter(|c| c.score.is_finite())
        .collect();
    if ranked.is_empty() {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::EmptyQueryOrCandidates),
        );
    }
    ranked.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.fact_id.cmp(&b.fact_id))
    });

    let top = ranked[0];

    // 2. Trust-lattice gate (`tier >= min_trust_tier`, default L3).
    if top.tier < cfg.min_trust_tier {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::UntrustedTier),
        );
    }

    // 3. Multi-hop guard: reflex answers only single-hop verbatim facts with non-empty payload.
    if top.is_multi_hop
        || top.verbatim_span.trim().is_empty()
        || top.normalized_value.trim().is_empty()
    {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::MultiHopCandidate),
        );
    }

    // 4. Temporal window validity (`CURRENT` vs `AS_OF`).
    if !top.covers_window(window) {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::TemporalMismatch),
        );
    }

    // 5. Conflict / UNSAT guard: explicit `disputed` flag OR rival active candidate on same
    // `(subject, attribute_key)` slot with a distinct normalized value.
    if top.disputed || has_slot_conflict(top, &ranked[1..], window) {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::ActiveConflict),
        );
    }

    // 6. Interrogative & subject-attribute alignment guard.
    let expectation = detect_interrogative(&q_lower);
    if !satisfies_interrogative_and_anchor(&q_lower, expectation, top) {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::InterrogativeMismatch),
        );
    }

    // 7. Calibrated score floor & runner-up score gap (`score_gap >= threshold`).
    if top.score < cfg.min_top_score {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::InsufficientScoreMargin),
        );
    }
    let runner_up_score = ranked
        .iter()
        .skip(1)
        .find(|c| !same_corroborated_claim(top, c))
        .map(|c| c.score)
        .unwrap_or(0.0);

    let score_gap = top.score - runner_up_score;
    if score_gap < cfg.score_gap_threshold {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::InsufficientScoreMargin),
        );
    }

    let proof_digest = compute_proof_digest(top);
    (
        ReflexDecision::ShortCircuit(ReflexCertifiedAnswer {
            fact_id: top.fact_id,
            verbatim_span: top.verbatim_span.clone(),
            normalized_value: top.normalized_value.clone(),
            proof_digest,
        }),
        None,
    )
}

fn same_corroborated_claim(a: &ReflexCandidate, b: &ReflexCandidate) -> bool {
    !a.subject.is_empty()
        && !a.attribute_key.is_empty()
        && a.subject.eq_ignore_ascii_case(&b.subject)
        && a.attribute_key.eq_ignore_ascii_case(&b.attribute_key)
        && a.normalized_value.trim() == b.normalized_value.trim()
}

fn has_slot_conflict(
    top: &ReflexCandidate,
    others: &[&ReflexCandidate],
    window: ReflexQueryWindow,
) -> bool {
    if top.subject.is_empty() || top.attribute_key.is_empty() {
        return false;
    }
    let top_subj = top.subject.to_lowercase();
    let top_attr = top.attribute_key.to_lowercase();
    let top_val = top.normalized_value.trim();

    others.iter().any(|cand| {
        cand.covers_window(window)
            && cand.subject.to_lowercase() == top_subj
            && cand.attribute_key.to_lowercase() == top_attr
            && cand.normalized_value.trim() != top_val
    })
}

/// Returns `Some(ReflexQueryWindow)` iff `q_lower` is a single-attribute `CURRENT` or `AS_OF`
/// factual query without multi-hop, comparative (`DIFF`), aggregate (`AGG`), or open-ended cues.
fn classify_reflex_window(q_lower: &str, reference_day: Option<Day>) -> Option<ReflexQueryWindow> {
    let qmark_count = q_lower.chars().filter(|&c| c == '?' || c == '？').count();
    if qmark_count > 1 {
        return None;
    }

    const NON_REFLEX_CUES: &[&str] = &[
        "compare ",
        "comparison",
        "difference",
        "diff ",
        " vs ",
        " vs.",
        "versus",
        "changed",
        "change from",
        "transition",
        "evolution",
        "history of",
        "timeline",
        "before and after",
        "比較",
        "違い",
        "差分",
        "変遷",
        "推移",
        "履歴",
        "変更点",
        "どう変わ",
        "比较",
        "区别",
        "差异",
        "变化",
        "演变",
        "how many",
        "total ",
        "sum of",
        "average ",
        "count of",
        "list all",
        "all the ",
        "every ",
        "summarize",
        "summary",
        "合計",
        "総数",
        "平均",
        "一覧",
        "すべて",
        "全て",
        "いくつ",
        "何件",
        "何人",
        "まとめ",
        "总计",
        "合计",
        "平均",
        "所有",
        "全部",
        "多少个",
        "汇总",
        "why ",
        "how does ",
        "how do ",
        "explain ",
        " step by step",
        " between ",
        " and also ",
        "なぜ",
        "どうして",
        "理由",
        "仕組み",
        "説明して",
        "为什么",
        "原因",
        "解释",
    ];
    if NON_REFLEX_CUES.iter().any(|cue| q_lower.contains(cue)) {
        return None;
    }

    if q_lower.contains(" and ")
        || q_lower.contains(" or ")
        || q_lower.contains("および")
        || q_lower.contains("ならびに")
        || q_lower.contains("以及")
    {
        return None;
    }

    if let Some(year) = extract_as_of_year(q_lower) {
        Some(ReflexQueryWindow::AsOfYear(year))
    } else {
        Some(ReflexQueryWindow::Current { reference_day })
    }
}

fn extract_as_of_year(q_lower: &str) -> Option<i32> {
    const AS_OF_CUES: &[&str] = &[
        "as of ",
        "in ",
        "during ",
        "at the end of ",
        "時点",
        "年当時",
        "年の",
        "において",
        "截至",
        "在",
    ];
    let has_temporal_cue = AS_OF_CUES.iter().any(|c| q_lower.contains(c));
    if !has_temporal_cue {
        return None;
    }
    find_four_digit_year(q_lower)
}

fn find_four_digit_year(s: &str) -> Option<i32> {
    let bytes = s.as_bytes();
    if bytes.len() < 4 {
        return None;
    }
    for i in 0..=bytes.len() - 4 {
        if bytes[i..i + 4].iter().all(|b| b.is_ascii_digit()) {
            let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
            let next_digit = i + 4 < bytes.len() && bytes[i + 4].is_ascii_digit();
            if !prev_digit && !next_digit {
                if let Ok(year_str) = std::str::from_utf8(&bytes[i..i + 4]) {
                    if let Ok(year) = year_str.parse::<i32>() {
                        if (1800..=2200).contains(&year) {
                            return Some(year);
                        }
                    }
                }
            }
        }
    }
    None
}

fn detect_interrogative(q_lower: &str) -> InterrogativeExpectation {
    const AGENT_CUES: &[&str] = &[
        "who ", "whom ", "whose ", "だれ", "誰", "どなた", "谁",
    ];
    const LOCATION_CUES: &[&str] = &[
        "where ",
        "which city",
        "which country",
        "located",
        "どこ",
        "どの都市",
        "どの国",
        "所在地",
        "場所",
        "哪里",
        "在哪",
        "哪个城市",
    ];
    const TEMPORAL_CUES: &[&str] = &[
        "when ",
        "what year",
        "what date",
        "what time",
        "いつ",
        "何年",
        "何月",
        "何日",
        "何时",
        "什么时候",
        "哪一年",
        "哪年",
    ];
    const NUMERIC_CUES: &[&str] = &[
        "how much",
        "what port",
        "which port",
        "what version",
        "price of",
        "cost of",
        "いくら",
        "何円",
        "ポート番号",
        "バージョンは",
        "価格",
        "料金",
        "多少钱",
        "多少",
        "端口号",
    ];

    if AGENT_CUES
        .iter()
        .any(|c| q_lower.starts_with(c.trim()) || q_lower.contains(c))
    {
        InterrogativeExpectation::Agent
    } else if LOCATION_CUES
        .iter()
        .any(|c| q_lower.starts_with(c.trim()) || q_lower.contains(c))
    {
        InterrogativeExpectation::Location
    } else if TEMPORAL_CUES
        .iter()
        .any(|c| q_lower.starts_with(c.trim()) || q_lower.contains(c))
    {
        InterrogativeExpectation::Temporal
    } else if NUMERIC_CUES
        .iter()
        .any(|c| q_lower.starts_with(c.trim()) || q_lower.contains(c))
    {
        InterrogativeExpectation::Numeric
    } else {
        InterrogativeExpectation::GeneralSingleAttribute
    }
}

fn satisfies_interrogative_and_anchor(
    q_lower: &str,
    expectation: InterrogativeExpectation,
    cand: &ReflexCandidate,
) -> bool {
    let subj_lower = cand.subject.trim().to_lowercase();
    if subj_lower.is_empty() {
        return false;
    }
    let subject_matched = q_lower.contains(&subj_lower)
        || subj_lower
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|tok| tok.chars().count() >= 3)
            .any(|tok| q_lower.contains(tok));
    if !subject_matched {
        return false;
    }

    let kind_ok = match expectation {
        InterrogativeExpectation::Agent => cand.attribute_kind == ReflexAttributeKind::Agent,
        InterrogativeExpectation::Location => cand.attribute_kind == ReflexAttributeKind::Location,
        InterrogativeExpectation::Temporal => cand.attribute_kind == ReflexAttributeKind::Temporal,
        InterrogativeExpectation::Numeric => cand.attribute_kind == ReflexAttributeKind::Numeric,
        InterrogativeExpectation::GeneralSingleAttribute => true,
    };
    if !kind_ok {
        return false;
    }

    let attr_lower = cand.attribute_key.trim().to_lowercase();
    if attr_lower.is_empty() {
        return expectation != InterrogativeExpectation::GeneralSingleAttribute;
    }
    if q_lower.contains(&attr_lower) {
        return true;
    }
    let attr_token_hit = attr_lower
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|tok| tok.chars().count() >= 2)
        .any(|tok| q_lower.contains(tok));
    if attr_token_hit {
        return true;
    }

    expectation != InterrogativeExpectation::GeneralSingleAttribute
}

fn compute_proof_digest(cand: &ReflexCandidate) -> [u8; 32] {
    const DOMAINS: [u64; 4] = [
        0x5245_464c_4558_3031,
        0x4250_524f_4f46_3032,
        0x5349_474d_415f_3033,
        0x4249_4241_4c33_3034,
    ];

    let mut out = [0u8; 32];
    for (lane, &dom) in DOMAINS.iter().enumerate() {
        let mut buf = Vec::with_capacity(
            32 + cand.subject.len()
                + cand.attribute_key.len()
                + cand.verbatim_span.len()
                + cand.normalized_value.len(),
        );
        buf.extend_from_slice(&dom.to_le_bytes());
        buf.extend_from_slice(&cand.fact_id.to_le_bytes());
        buf.push(cand.tier);
        buf.extend_from_slice(&cand.source_hash.to_le_bytes());
        buf.extend_from_slice(cand.subject.as_bytes());
        buf.push(0xff);
        buf.extend_from_slice(cand.attribute_key.as_bytes());
        buf.push(0xff);
        buf.extend_from_slice(cand.verbatim_span.as_bytes());
        buf.push(0xff);
        buf.extend_from_slice(cand.normalized_value.as_bytes());

        let h = splitmix64(fnv1a(&buf) ^ dom.wrapping_mul((lane as u64) + 1));
        out[lane * 8..(lane + 1) * 8].copy_from_slice(&h.to_le_bytes());
    }
    out
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_candidate() -> ReflexCandidate {
        ReflexCandidate {
            fact_id: 42,
            score: 8.5,
            tier: 3,
            disputed: false,
            is_superseded: false,
            is_multi_hop: false,
            subject: "BabeleaRPC".to_string(),
            attribute_key: "port".to_string(),
            attribute_kind: ReflexAttributeKind::Numeric,
            verbatim_span: "BabeleaRPC listens on TCP port 9417 by default.".to_string(),
            normalized_value: "9417".to_string(),
            valid_from_year: Some(2026),
            valid_to_year: None,
            valid_from_day: None,
            valid_to_day: None,
            source_hash: 0xdead_beef_cafe_0001,
        }
    }

    #[test]
    fn short_circuits_verified_unambiguous_single_attribute_query() {
        let top = sample_candidate();
        let mut runner_up = sample_candidate();
        runner_up.fact_id = 99;
        runner_up.score = 3.2;
        runner_up.subject = "MetricsExporter".to_string();
        runner_up.normalized_value = "9100".to_string();

        let decision = try_reflex_short_circuit(
            "What port does BabeleaRPC listen on?",
            &[runner_up, top],
            &ReflexConfig::default(),
        );
        match decision {
            ReflexDecision::ShortCircuit(ans) => {
                assert_eq!(ans.fact_id, 42);
                assert_eq!(ans.normalized_value, "9417");
                assert!(ans.verbatim_span.contains("9417"));
                assert_ne!(ans.proof_digest, [0u8; 32]);
                assert_eq!(ans.proof_digest_hex().len(), 64);
            }
            ReflexDecision::FallbackToFrame => panic!("expected certified short-circuit"),
        }
    }

    #[test]
    fn falls_back_on_low_tier_conflict_margin_or_wrong_interrogative() {
        let cfg = ReflexConfig::default();

        let mut low_tier = sample_candidate();
        low_tier.tier = 2;
        assert_eq!(
            try_reflex_short_circuit("What is the port of BabeleaRPC?", &[low_tier], &cfg),
            ReflexDecision::FallbackToFrame
        );

        let mut disputed = sample_candidate();
        disputed.disputed = true;
        assert_eq!(
            try_reflex_short_circuit("What is the port of BabeleaRPC?", &[disputed], &cfg),
            ReflexDecision::FallbackToFrame
        );

        let numeric = sample_candidate();
        assert_eq!(
            try_reflex_short_circuit("Where is BabeleaRPC located?", &[numeric], &cfg),
            ReflexDecision::FallbackToFrame
        );

        let top = sample_candidate();
        let mut close_rival = sample_candidate();
        close_rival.fact_id = 43;
        close_rival.score = 8.1;
        close_rival.subject = "BabeleaRPC_Shadow".to_string();
        close_rival.normalized_value = "9418".to_string();
        assert_eq!(
            try_reflex_short_circuit("What port is BabeleaRPC?", &[top, close_rival], &cfg),
            ReflexDecision::FallbackToFrame
        );
    }
}
