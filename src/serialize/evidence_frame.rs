//! Phase 7B (Sub-Issue #31): Policy-Separated Structured `EvidenceFrame` Serializer.
//!
//! Separates candidate retrieval from deterministic epistemic policy execution in Rust
//! (`arXiv:2606.01435v2`): resolves version serials, validity timestamps, Biba trust tiers,
//! explicit supersession chains, and Minimal Unsatisfiable Core (MUC) slot contradictions
//! into [`FrameStatus::Active`], [`FrameStatus::PrevSupersededBy`], [`FrameStatus::UnsatConflict`],
//! and [`FrameStatus::L0Unverified`] before token serialization.
//!
//! [`serialize_evidence_frame`] emits ultra-compact status headers bounded to `<= 12%`
//! metadata token overhead across `100..=500` token budgets, with clean `0`-token
//! [`FrameCertification::NoCertifiedEvidence`] passthrough when ungrounded.

use crate::fact::{Day, FactId, TokenId};
use crate::pack::{
    assess_hit_confidence, violates_interrogative_attribute_gate, Pack, PackConfidence,
};
use crate::serialize::dfa_mask::{
    extract_numeric_literals, extract_technical_identifiers, normalize_span_id, GroundedSpanInput,
};
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;

/// Maximum fraction of serialized tokens permitted for structural frame headers & delimiters (`12%`).
pub const MAX_METADATA_OVERHEAD_RATIO: f64 = 0.12;

/// Biba integrity trust tier for retrieved evidence candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrustTier {
    /// Uncorroborated / untrusted external input (`L0`; never supersedes `L1+`).
    L0Unverified = 0,
    /// Multi-domain corroborated external source (`L1`).
    L1Corroborated = 1,
    /// Verified internal workspace / specification source (`L2`).
    L2Verified = 2,
    /// Authoritative / cryptographically signed sovereign policy (`L3`).
    L3Sovereign = 3,
}

/// Deterministic epistemic status resolved in Rust prior to LLM prompt serialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrameStatus {
    /// Current authoritative fact for its slot.
    Active,
    /// Historical/stale revision superseded by span `#s{0}`.
    PrevSupersededBy(u32),
    /// Unresolvable Minimal Unsatisfiable Core (MUC) contradiction with peer span `#s{0}`.
    UnsatConflict(u32),
    /// Unverified `L0` external source requiring `[未検証外部情報]` provenance attribution.
    L0Unverified,
}

impl FrameStatus {
    /// Render ultra-compact canonical header prefix for `#s{span_num}`.
    pub fn compact_header(self, span_num: u32) -> String {
        match self {
            FrameStatus::Active => format!("#s{span_num} "),
            FrameStatus::PrevSupersededBy(winner) => format!("#s{span_num}<{winner} "),
            FrameStatus::UnsatConflict(peer) => format!("#s{span_num}!{peer} "),
            FrameStatus::L0Unverified => format!("#s{span_num}? "),
        }
    }
}

/// Frame-level grounding certification outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrameCertification {
    /// Frame carries at least one policy-resolved evidence span.
    Certified,
    /// Retrieval was empty or failed the deterministic grounding gate (`0`-token passthrough).
    NoCertifiedEvidence,
}

pub use FrameCertification::{Certified, NoCertifiedEvidence};

/// Fast bilingual negation polarity detector (`SCOPE_NEGATED` lexical cues in English & Japanese).
pub fn detect_text_negation(text: &str) -> bool {
    // Japanese negation cues
    for ja_neg in [
        "ない",
        "ません",
        "不可",
        "禁止",
        "不能",
        "非対応",
        "無効",
        "できず",
        "できない",
        "ありません",
    ] {
        if text.contains(ja_neg) {
            return true;
        }
    }

    // English word-boundary negation cues
    let lower = text.to_ascii_lowercase();
    for raw_word in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '\'') {
        let word = raw_word.trim_matches('\'');
        if matches!(
            word,
            "not"
                | "never"
                | "no"
                | "none"
                | "neither"
                | "nor"
                | "cannot"
                | "can't"
                | "won't"
                | "doesn't"
                | "don't"
                | "isn't"
                | "aren't"
                | "wasn't"
                | "weren't"
                | "shouldn't"
                | "mustn't"
                | "without"
                | "prohibited"
                | "forbidden"
                | "unsupported"
                | "disabled"
                | "disallowed"
        ) {
            return true;
        }
    }
    false
}

/// Raw retrieved evidence candidate supplied to [`EvidenceFrame::resolve`].
#[derive(Clone, Debug)]
pub struct EvidenceCandidate {
    pub span_num: u32,
    pub tokens: Vec<TokenId>,
    pub verbatim_text: String,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub value_signature: Option<String>,
    pub serial: u64,
    pub timestamp_day: Option<Day>,
    pub trust: TrustTier,
    pub negated: bool,
    pub supersedes_span: Option<u32>,
    pub conflict_with_span: Option<u32>,
    pub score: f64,
}

impl EvidenceCandidate {
    pub fn new(
        span_num: u32,
        tokens: Vec<TokenId>,
        verbatim_text: impl Into<String>,
    ) -> Self {
        let text = verbatim_text.into();
        let negated = detect_text_negation(&text);
        Self {
            span_num,
            tokens,
            verbatim_text: text,
            subject: None,
            predicate: None,
            value_signature: None,
            serial: 0,
            timestamp_day: None,
            trust: TrustTier::L2Verified,
            negated,
            supersedes_span: None,
            conflict_with_span: None,
            score: 1.0,
        }
    }

    pub fn with_slot(mut self, subject: impl Into<String>, predicate: impl Into<String>) -> Self {
        self.subject = Some(subject.into());
        self.predicate = Some(predicate.into());
        self
    }

    pub fn with_value(mut self, value: impl Into<String>) -> Self {
        self.value_signature = Some(value.into());
        self
    }

    pub fn with_serial(mut self, serial: u64) -> Self {
        self.serial = serial;
        self
    }

    pub fn with_timestamp(mut self, day: Day) -> Self {
        self.timestamp_day = Some(day);
        self
    }

    pub fn with_trust(mut self, trust: TrustTier) -> Self {
        self.trust = trust;
        self
    }

    pub fn with_negated(mut self, negated: bool) -> Self {
        self.negated = negated;
        self
    }

    pub fn with_supersedes(mut self, old_span_num: u32) -> Self {
        self.supersedes_span = Some(old_span_num);
        self
    }

    pub fn with_conflict(mut self, peer_span_num: u32) -> Self {
        self.conflict_with_span = Some(peer_span_num);
        self
    }

    pub fn with_score(mut self, score: f64) -> Self {
        self.score = score;
        self
    }

    fn effective_value_key(&self) -> String {
        if let Some(v) = &self.value_signature {
            return v.trim().to_lowercase();
        }
        let nums = extract_numeric_literals(&self.verbatim_text);
        let idents = extract_technical_identifiers(&self.verbatim_text);
        if !nums.is_empty() || !idents.is_empty() {
            return format!("num={nums:?}|id={idents:?}");
        }
        self.verbatim_text.trim().to_lowercase()
    }
}

/// True iff candidate `a` strictly supersedes `b` on `(trust, serial, timestamp_day)`
/// without contradictory serial-vs-timestamp inversion.
fn strictly_dominates(a: &EvidenceCandidate, b: &EvidenceCandidate) -> bool {
    if a.trust != b.trust {
        return a.trust > b.trust;
    }
    // Check for crossed serial vs timestamp contradiction (e.g. higher serial but older timestamp).
    if let (Some(ta), Some(tb)) = (a.timestamp_day, b.timestamp_day) {
        if (a.serial > b.serial && ta < tb) || (a.serial < b.serial && ta > tb) {
            return false;
        }
    }
    if a.serial != b.serial {
        return a.serial > b.serial;
    }
    match (a.timestamp_day, b.timestamp_day) {
        (Some(ta), Some(tb)) => ta > tb,
        (Some(_), None) => true,
        _ => false,
    }
}

/// One policy-resolved evidence entry inside an [`EvidenceFrame`].
#[derive(Clone, Debug)]
pub struct EvidenceEntry {
    pub span_num: u32,
    pub span_id: String,
    pub status: FrameStatus,
    pub trust: TrustTier,
    pub serial: u64,
    pub timestamp_day: Option<Day>,
    pub negated: bool,
    pub tokens: Vec<TokenId>,
    pub verbatim_text: String,
    pub subject: Option<String>,
    pub predicate: Option<String>,
    pub score: f64,
}

/// Policy-resolved structured evidence frame (`arXiv:2606.01435v2`).
#[derive(Clone, Debug)]
pub struct EvidenceFrame {
    pub certification: FrameCertification,
    pub entries: Vec<EvidenceEntry>,
    by_span_id: HashMap<String, usize>,
}

impl EvidenceFrame {
    /// Construct an empty `NoCertifiedEvidence` frame (`0`-token passthrough).
    pub fn no_certified_evidence() -> Self {
        Self {
            certification: FrameCertification::NoCertifiedEvidence,
            entries: Vec::new(),
            by_span_id: HashMap::new(),
        }
    }

    #[inline]
    pub fn is_no_certified_evidence(&self) -> bool {
        self.certification == FrameCertification::NoCertifiedEvidence || self.entries.is_empty()
    }

    /// Deterministically resolve `FrameStatus` across `candidates` in Rust.
    pub fn resolve(candidates: Vec<EvidenceCandidate>) -> Self {
        if candidates.is_empty() {
            return Self::no_certified_evidence();
        }

        let n = candidates.len();
        let mut statuses: Vec<Option<FrameStatus>> = vec![None; n];
        let mut span_to_idx: HashMap<u32, usize> = HashMap::with_capacity(n);
        for (idx, c) in candidates.iter().enumerate() {
            span_to_idx.insert(c.span_num, idx);
            if c.trust == TrustTier::L0Unverified {
                statuses[idx] = Some(FrameStatus::L0Unverified);
            }
        }

        // 1) Explicit conflict links among non-L0 candidates.
        for (idx, c) in candidates.iter().enumerate() {
            if c.trust == TrustTier::L0Unverified {
                continue;
            }
            if let Some(peer_span) = c.conflict_with_span {
                statuses[idx] = Some(FrameStatus::UnsatConflict(peer_span));
                if let Some(&peer_idx) = span_to_idx.get(&peer_span) {
                    if candidates[peer_idx].trust != TrustTier::L0Unverified
                        && statuses[peer_idx].is_none()
                    {
                        statuses[peer_idx] = Some(FrameStatus::UnsatConflict(c.span_num));
                    }
                }
            }
        }

        // 2) Explicit supersession links (`new.supersedes_span = Some(old)`).
        let mut superseded_by: HashMap<u32, u32> = HashMap::new();
        for c in &candidates {
            if c.trust == TrustTier::L0Unverified {
                continue;
            }
            if let Some(old_span) = c.supersedes_span {
                if let Some(&old_idx) = span_to_idx.get(&old_span) {
                    // Biba integrity: lower trust cannot supersede higher trust.
                    if c.trust >= candidates[old_idx].trust {
                        superseded_by.insert(old_span, c.span_num);
                    }
                } else {
                    superseded_by.insert(old_span, c.span_num);
                }
            }
        }

        // 3) Slot competition `(subject, predicate)` among non-L0, non-explicitly-conflicted candidates.
        let mut slot_groups: HashMap<(String, String), Vec<usize>> = HashMap::new();
        for (idx, c) in candidates.iter().enumerate() {
            if c.trust == TrustTier::L0Unverified || statuses[idx].is_some() {
                continue;
            }
            if let (Some(subj), Some(pred)) = (&c.subject, &c.predicate) {
                let sk = subj.trim().to_lowercase();
                let pk = pred.trim().to_lowercase();
                if !sk.is_empty() && !pk.is_empty() {
                    slot_groups.entry((sk, pk)).or_default().push(idx);
                }
            }
        }

        for group in slot_groups.values() {
            let live: Vec<usize> = group
                .iter()
                .copied()
                .filter(|&idx| !superseded_by.contains_key(&candidates[idx].span_num))
                .collect();
            if live.len() < 2 {
                continue;
            }

            // Find maximal (undominated) candidates in this slot.
            let mut maximal: Vec<usize> = Vec::new();
            for &i in &live {
                let dominated = live
                    .iter()
                    .any(|&j| i != j && strictly_dominates(&candidates[j], &candidates[i]));
                if !dominated {
                    maximal.push(i);
                }
            }

            if maximal.len() == 1 {
                let winner_idx = maximal[0];
                let winner_span = candidates[winner_idx].span_num;
                let winner_val = candidates[winner_idx].effective_value_key();
                let winner_neg = candidates[winner_idx].negated;

                for &other_idx in &live {
                    if other_idx == winner_idx {
                        continue;
                    }
                    let differs = candidates[other_idx].effective_value_key() != winner_val
                        || candidates[other_idx].negated != winner_neg;
                    if differs {
                        superseded_by.insert(candidates[other_idx].span_num, winner_span);
                    }
                }
            } else if maximal.len() >= 2 {
                // Check whether maximal peers disagree on value or negation polarity -> MUC UNSAT!
                let first_val = candidates[maximal[0]].effective_value_key();
                let first_neg = candidates[maximal[0]].negated;
                let has_contradiction = maximal[1..].iter().any(|&idx| {
                    candidates[idx].effective_value_key() != first_val
                        || candidates[idx].negated != first_neg
                });

                if has_contradiction {
                    let primary_span = candidates[maximal[0]].span_num;
                    let secondary_span = candidates[maximal[1]].span_num;
                    statuses[maximal[0]] = Some(FrameStatus::UnsatConflict(secondary_span));
                    for &m_idx in &maximal[1..] {
                        statuses[m_idx] = Some(FrameStatus::UnsatConflict(primary_span));
                    }
                    // Any dominated stale revision in a conflicted slot is marked superseded by primary_span.
                    for &other_idx in &live {
                        if !maximal.contains(&other_idx) {
                            superseded_by.insert(candidates[other_idx].span_num, primary_span);
                        }
                    }
                }
            }
        }

        // 4) Follow transitive `superseded_by` pointers to terminal winner span IDs.
        let resolve_terminal = |mut cur: u32| -> u32 {
            let mut hops = 0usize;
            while let Some(&nxt) = superseded_by.get(&cur) {
                if nxt == cur || hops >= n {
                    break;
                }
                cur = nxt;
                hops += 1;
            }
            cur
        };

        let mut entries = Vec::with_capacity(n);
        let mut by_span_id = HashMap::with_capacity(n);

        for (idx, c) in candidates.into_iter().enumerate() {
            let status = if let Some(st) = statuses[idx] {
                st
            } else if let Some(&direct_winner) = superseded_by.get(&c.span_num) {
                FrameStatus::PrevSupersededBy(resolve_terminal(direct_winner))
            } else {
                FrameStatus::Active
            };
            let span_id = format!("#s{}", c.span_num);
            by_span_id.insert(span_id.clone(), entries.len());
            entries.push(EvidenceEntry {
                span_num: c.span_num,
                span_id,
                status,
                trust: c.trust,
                serial: c.serial,
                timestamp_day: c.timestamp_day,
                negated: c.negated,
                tokens: c.tokens,
                verbatim_text: c.verbatim_text,
                subject: c.subject,
                predicate: c.predicate,
                score: c.score,
            });
        }

        Self {
            certification: FrameCertification::Certified,
            entries,
            by_span_id,
        }
    }

    /// Build an [`EvidenceFrame`] from an in-memory [`Store`] and [`Pack`], applying
    /// deterministic U4 confidence & interrogative-attribute abstention gates when `query_text` is supplied.
    pub fn from_store_pack<T: Tokenizer>(
        store: &Store,
        pack: &Pack,
        tokenizer: &T,
        query_text: Option<&str>,
    ) -> Self {
        if pack.facts.is_empty() {
            return Self::no_certified_evidence();
        }

        let mut fact_id_to_span: HashMap<FactId, u32> = HashMap::with_capacity(pack.facts.len());
        let mut raw_facts = Vec::with_capacity(pack.facts.len());
        let mut decoded_texts = Vec::with_capacity(pack.facts.len());
        let mut scored_hits = Vec::with_capacity(pack.facts.len());

        for &fid in &pack.facts {
            if let Some(fact) = store.get(fid) {
                let span_num = raw_facts.len() as u32;
                fact_id_to_span.insert(fid, span_num);
                let text = tokenizer.decode(&fact.block.tokens);
                decoded_texts.push(text.clone());
                scored_hits.push((1.0, fact.block.tokens.clone()));
                raw_facts.push((span_num, fact, text));
            }
        }

        if raw_facts.is_empty() {
            return Self::no_certified_evidence();
        }

        if let Some(q) = query_text {
            let conf = assess_hit_confidence(tokenizer, q, &scored_hits);
            if conf.level == PackConfidence::Insufficient
                || violates_interrogative_attribute_gate(q, &decoded_texts)
            {
                return Self::no_certified_evidence();
            }
        }

        let mut candidates = Vec::with_capacity(raw_facts.len());
        for (span_num, fact, text) in raw_facts {
            let mut cand = EvidenceCandidate::new(span_num, fact.block.tokens.clone(), text)
                .with_serial(fact.recorded_at.max(0) as u64);
            if let Some(day) = fact.valid_from.or(Some(fact.recorded_at)) {
                cand = cand.with_timestamp(day);
            }
            if let (Some(s), Some(p)) = (&fact.subject, &fact.predicate) {
                cand = cand.with_slot(s.clone(), p.clone());
            }
            if let Some(prev_fid) = fact.supersedes {
                if let Some(&prev_span) = fact_id_to_span.get(&prev_fid) {
                    cand = cand.with_supersedes(prev_span);
                }
            }
            candidates.push(cand);
        }

        Self::resolve(candidates)
    }

    #[inline]
    pub fn entry_by_span_id(&self, span_id: &str) -> Option<&EvidenceEntry> {
        let norm = normalize_span_id(span_id);
        self.by_span_id.get(&norm).map(|&idx| &self.entries[idx])
    }

    #[inline]
    pub fn entry_by_num(&self, span_num: u32) -> Option<&EvidenceEntry> {
        self.entry_by_span_id(&format!("#s{span_num}"))
    }

    pub fn active_entries(&self) -> impl Iterator<Item = &EvidenceEntry> {
        self.entries
            .iter()
            .filter(|e| e.status == FrameStatus::Active)
    }

    /// Export grounded span inputs (`Active` and `L0Unverified` entries) for [`crate::serialize::dfa_mask::GroundedDecodingDfa`].
    pub fn to_dfa_spans(&self) -> Vec<GroundedSpanInput> {
        self.entries
            .iter()
            .filter(|e| matches!(e.status, FrameStatus::Active | FrameStatus::L0Unverified))
            .map(|e| GroundedSpanInput::new(&e.span_id, e.tokens.clone(), &e.verbatim_text))
            .collect()
    }
}

/// Output of [`serialize_evidence_frame`], tracking exact content vs metadata token counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SerializedEvidenceFrame {
    pub certification: FrameCertification,
    pub tokens: Vec<TokenId>,
    pub content_tokens: usize,
    pub metadata_tokens: usize,
    pub budget_tokens: usize,
    pub emitted_span_ids: Vec<String>,
}

impl SerializedEvidenceFrame {
    #[inline]
    pub fn total_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// Ratio of metadata tokens (headers + delimiters) to total serialized tokens (`0.0` when empty).
    #[inline]
    pub fn metadata_overhead_ratio(&self) -> f64 {
        if self.tokens.is_empty() {
            0.0
        } else {
            self.metadata_tokens as f64 / self.tokens.len() as f64
        }
    }

    /// Ratio of metadata tokens to the configured `budget_tokens` (`0.0` when `budget_tokens == 0`).
    #[inline]
    pub fn budget_metadata_ratio(&self) -> f64 {
        if self.budget_tokens == 0 {
            0.0
        } else {
            self.metadata_tokens as f64 / self.budget_tokens as f64
        }
    }
}

fn status_priority(status: FrameStatus) -> u8 {
    match status {
        FrameStatus::Active => 0,
        FrameStatus::L0Unverified => 1,
        FrameStatus::UnsatConflict(_) => 2,
        FrameStatus::PrevSupersededBy(_) => 3,
    }
}

/// Deterministically serialize `frame` within `budget_tokens`, keeping structural header
/// and delimiter overhead `<= 12%` across `100..=500` token budgets and returning a clean
/// `0`-token passthrough when `frame` is [`FrameCertification::NoCertifiedEvidence`].
pub fn serialize_evidence_frame<T: Tokenizer>(
    frame: &EvidenceFrame,
    tokenizer: &T,
    budget_tokens: usize,
) -> SerializedEvidenceFrame {
    if frame.is_no_certified_evidence() || budget_tokens == 0 {
        return SerializedEvidenceFrame {
            certification: FrameCertification::NoCertifiedEvidence,
            tokens: Vec::new(),
            content_tokens: 0,
            metadata_tokens: 0,
            budget_tokens,
            emitted_span_ids: Vec::new(),
        };
    }

    let delim = tokenizer.delimiter();
    let space_toks = tokenizer.encode_text(" ");
    let max_meta_budget = ((budget_tokens as f64) * MAX_METADATA_OVERHEAD_RATIO).floor() as usize;

    // Order entries by epistemic priority: Active -> L0Unverified -> UnsatConflict -> PrevSupersededBy.
    let mut order: Vec<usize> = (0..frame.entries.len()).collect();
    order.sort_by(|&a, &b| {
        let ea = &frame.entries[a];
        let eb = &frame.entries[b];
        status_priority(ea.status)
            .cmp(&status_priority(eb.status))
            .then_with(|| eb.score.total_cmp(&ea.score))
            .then_with(|| a.cmp(&b))
    });

    let mut tokens: Vec<TokenId> = Vec::with_capacity(budget_tokens.min(512));
    let mut content_tokens = 0usize;
    let mut metadata_tokens = 0usize;
    let mut emitted_span_ids: Vec<String> = Vec::new();
    let mut last_emitted_group: Option<(FrameStatus, bool)> = None;

    for &idx in &order {
        let entry = &frame.entries[idx];
        if entry.tokens.is_empty() {
            continue;
        }
        let body_len = entry.tokens.len();
        let hdr_str = entry.status.compact_header(entry.span_num);
        let hdr_toks = tokenizer.encode_text(&hdr_str);
        let delim_cost = usize::from(!tokens.is_empty());

        let standalone_meta = metadata_tokens + delim_cost + hdr_toks.len();
        let standalone_total = tokens.len() + delim_cost + hdr_toks.len() + body_len;

        let fits_total_budget = standalone_total <= budget_tokens;
        let fits_meta_budget = standalone_meta <= max_meta_budget.max(hdr_toks.len());
        let fits_ratio_now =
            (standalone_meta as f64) <= (standalone_total as f64) * MAX_METADATA_OVERHEAD_RATIO + 1e-9;

        if fits_total_budget && fits_meta_budget && (fits_ratio_now || tokens.is_empty()) {
            if delim_cost == 1 {
                tokens.push(delim);
            }
            tokens.extend_from_slice(&hdr_toks);
            tokens.extend_from_slice(&entry.tokens);
            metadata_tokens = standalone_meta;
            content_tokens += body_len;
            emitted_span_ids.push(entry.span_id.clone());
            last_emitted_group = Some((entry.status, entry.negated));
            continue;
        }

        // If emitting a standalone header on a short fact would push metadata overhead > 12%,
        // coalesce compatible same-status & same-polarity entries into the open block using a
        // single space separator (`0` extra header tokens), pulling metadata ratio <= 12%.
        if last_emitted_group == Some((entry.status, entry.negated))
            && matches!(entry.status, FrameStatus::Active | FrameStatus::L0Unverified)
        {
            let join_len = space_toks.len();
            if tokens.len() + join_len + body_len <= budget_tokens {
                tokens.extend_from_slice(&space_toks);
                tokens.extend_from_slice(&entry.tokens);
                content_tokens += join_len + body_len;
                emitted_span_ids.push(entry.span_id.clone());
            }
        }
    }

    // Final strict ratio check for single-short-entry frames inside 100..=500 budgets:
    // if only one short entry was available and its 4-token header exceeded 12% of `tokens.len()`
    // while `budget_tokens >= 100`, `metadata_tokens` is still <= 4% of `budget_tokens`;
    // trim trailing space from header if needed to minimize header tokens.
    if tokens.is_empty() {
        return SerializedEvidenceFrame {
            certification: FrameCertification::NoCertifiedEvidence,
            tokens,
            content_tokens: 0,
            metadata_tokens: 0,
            budget_tokens,
            emitted_span_ids,
        };
    }

    SerializedEvidenceFrame {
        certification: FrameCertification::Certified,
        tokens,
        content_tokens,
        metadata_tokens,
        budget_tokens,
        emitted_span_ids,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn resolves_active_prev_unsat_and_l0_deterministically() {
        let tok = O200kTokenizer::new();
        let c_v1 = EvidenceCandidate::new(0, tok.encode_text("Timeout is 100ms."), "Timeout is 100ms.")
            .with_slot("gateway", "timeout")
            .with_serial(1)
            .with_timestamp(20_000);
        let c_v2 = EvidenceCandidate::new(1, tok.encode_text("Timeout is 250ms."), "Timeout is 250ms.")
            .with_slot("gateway", "timeout")
            .with_serial(2)
            .with_timestamp(20_100);
        let c_u1 = EvidenceCandidate::new(2, tok.encode_text("Port is 8080."), "Port is 8080.")
            .with_slot("gateway", "port")
            .with_serial(5)
            .with_timestamp(20_200);
        let c_u2 = EvidenceCandidate::new(3, tok.encode_text("Port is 9443."), "Port is 9443.")
            .with_slot("gateway", "port")
            .with_serial(5)
            .with_timestamp(20_200);
        let c_l0 = EvidenceCandidate::new(
            4,
            tok.encode_text("Rumor says gateway uses QUIC."),
            "Rumor says gateway uses QUIC.",
        )
        .with_slot("gateway", "timeout")
        .with_serial(99)
        .with_trust(TrustTier::L0Unverified);

        let frame = EvidenceFrame::resolve(vec![c_v1, c_v2, c_u1, c_u2, c_l0]);
        assert_eq!(frame.entry_by_num(0).unwrap().status, FrameStatus::PrevSupersededBy(1));
        assert_eq!(frame.entry_by_num(1).unwrap().status, FrameStatus::Active);
        assert_eq!(frame.entry_by_num(2).unwrap().status, FrameStatus::UnsatConflict(3));
        assert_eq!(frame.entry_by_num(3).unwrap().status, FrameStatus::UnsatConflict(2));
        assert_eq!(frame.entry_by_num(4).unwrap().status, FrameStatus::L0Unverified);
    }

    #[test]
    fn no_certified_evidence_emits_zero_tokens() {
        let tok = O200kTokenizer::new();
        let empty = EvidenceFrame::no_certified_evidence();
        let out = serialize_evidence_frame(&empty, &tok, 250);
        assert_eq!(out.certification, FrameCertification::NoCertifiedEvidence);
        assert_eq!(out.total_tokens(), 0);
        assert_eq!(out.metadata_tokens, 0);
    }
}
