//! Phase 7B (Sub-Issue #32): Sub-500µs Text-Mode `SubClaimRepair` Verifier & Repairer.
//!
//! Applies the same pre-indexed literal, identifier, and citation tables from
//! [`GroundedDecodingDfa`] alongside [`EvidenceFrame`] epistemic policies in
//! text response verification mode (`arXiv:2609.38222`), executing in `< 500µs` per response:
//! 1. Splits draft responses into atomic sub-claims + `[#sID]` span bindings.
//! 2. Checks numeric/unit/date fidelity against the cited `.bsrc` verbatim excerpt.
//! 3. Checks CamelCase / UPPER / snake_case / model-number technical identifier grounding.
//! 4. Checks `SCOPE_NEGATED` negation polarity alignment (`not`/`never`/`ない`/`不可`).
//! 5. Enforces mandatory `[未検証外部情報]` provenance annotation on `L0Unverified` claims.
//! 6. Selectively prunes or replaces ungrounded clauses with exact `.bsrc` verbatim excerpts
//!    while preserving valid clauses untouched.

use crate::serialize::dfa_mask::{
    extract_numeric_literals, extract_technical_identifiers, GroundedDecodingDfa,
};
use crate::serialize::evidence_frame::{
    detect_text_negation, EvidenceEntry, EvidenceFrame, FrameStatus, TrustTier,
};
use crate::tokenizer::Tokenizer;

/// Mandatory provenance tag required on any sub-claim backed by `FrameStatus::L0Unverified`.
pub const L0_UNVERIFIED_PREFIX: &str = "[未検証外部情報]";

/// Repair policy applied to sub-claims that fail grounding verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RepairMode {
    /// Replace corrupted cited sub-claims with exact `.bsrc` verbatim excerpts when a certified
    /// span target exists; prune clauses bound to unknown/UNSAT spans or uncited hallucinations.
    #[default]
    ReplaceWithBsrcOrPrune,
    /// Prune any factually ungrounded sub-claim (still prepending `[未検証外部情報]` when an L0
    /// sub-claim is factually grounded and only lacks its provenance prefix).
    PruneOnly,
}

/// Specific grounding violation detected on an atomic sub-claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubClaimViolation {
    /// Numeric, percentage, date, or unit expression absent from cited `.bsrc` excerpt.
    UngroundedNumericOrUnit { literal: String },
    /// CamelCase, UPPER, snake_case, or model/version identifier absent from cited `.bsrc` excerpt.
    UngroundedIdentifier { identifier: String },
    /// Negation polarity (`not`/`never`/`ない`/`不可`) contradicts source `negated` flag.
    NegationPolarityMismatch {
        span_id: String,
        expected_negated: bool,
        found_negated: bool,
    },
    /// Claim cites an `L0Unverified` span without the mandatory `[未検証外部情報]` prefix.
    MissingL0UnverifiedPrefix { span_id: String },
    /// Claim cites a stale superseded span `#s{old}` instead of `#s{winner}`.
    SupersededSpan {
        cited_span_id: String,
        winner_span_id: String,
    },
    /// Claim cites a non-existent `#sID` or an unresolved `UnsatConflict` span.
    InvalidOrConflictedSpan { span_id: String },
}

/// Disposition of an individual atomic sub-claim after verification & repair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClauseDisposition {
    /// Clause passed all grounding checks and was retained verbatim.
    Preserved,
    /// Factually valid L0 clause received the mandatory `[未検証外部情報]` prefix.
    PrefixedL0,
    /// Corrupted clause was replaced with the cited (or superseding) exact `.bsrc` excerpt.
    ReplacedWithVerbatim,
    /// Unrepairable or uncited hallucinated clause was pruned.
    Pruned,
}

/// Audit record for one inspected sub-claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditedSubClaim {
    pub original_text: String,
    pub cited_span_ids: Vec<String>,
    pub violations: Vec<SubClaimViolation>,
    pub disposition: ClauseDisposition,
    pub emitted_text: Option<String>,
}

/// Complete verification and repair report returned by [`SubClaimRepair::verify_and_repair`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubClaimRepairReport {
    /// Repaired response text with valid clauses preserved and invalid clauses repaired or pruned.
    pub repaired_text: String,
    /// Per-clause audit trail.
    pub clauses: Vec<AuditedSubClaim>,
    pub preserved_count: usize,
    pub replaced_count: usize,
    pub prefixed_l0_count: usize,
    pub pruned_count: usize,
    pub total_violations: usize,
}

impl SubClaimRepairReport {
    #[inline]
    pub fn is_clean(&self) -> bool {
        self.total_violations == 0
    }
}

/// Extract all canonical `#s<ID>` span bindings referenced inside `clause`.
pub fn extract_citation_span_ids(clause: &str) -> Vec<String> {
    let bytes = clause.as_bytes();
    let len = bytes.len();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0usize;

    while i + 2 <= len {
        if bytes[i] == b'#' && (bytes[i + 1] == b's' || bytes[i + 1] == b'S') {
            let id_start = i + 2;
            let mut j = id_start;
            while j < len && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j > id_start {
                let norm = format!("#s{}", &clause[id_start..j]);
                if !out.contains(&norm) {
                    out.push(norm);
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Strip `[#s...]` / `(#s...)` / `#s...` citation markers and `[未検証外部情報]` prefix
/// from `clause` so claim text inspection examines purely the asserted proposition.
fn strip_citations_and_l0_tag(clause: &str) -> String {
    let mut cleaned = clause.trim();
    if let Some(rest) = cleaned.strip_prefix(L0_UNVERIFIED_PREFIX) {
        cleaned = rest.trim_start();
    }

    let bytes = cleaned.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        // Strip bracketed `[#s...]` or `(#s...)` citation groups (including `[#s0, #s1]`).
        if matches!(bytes[i], b'[' | b'(') {
            let close_ch = if bytes[i] == b'[' { b']' } else { b')' };
            if let Some(rel_end) = bytes[i + 1..].iter().position(|&b| b == close_ch) {
                let inner = &cleaned[i + 1..i + 1 + rel_end];
                if inner.contains("#s") || inner.contains("#S") {
                    i += rel_end + 2;
                    continue;
                }
            }
        }
        // Strip bare `#s<id>`
        if bytes[i] == b'#'
            && i + 2 < len
            && (bytes[i + 1] == b's' || bytes[i + 1] == b'S')
            && bytes[i + 2].is_ascii_alphanumeric()
        {
            i += 2;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            continue;
        }
        let ch = cleaned[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Split `draft_text` into atomic sub-claims while keeping decimal numbers (`99.95%`),
/// version/spec strings (`v0.2.0`, `arXiv:2609.38222`, `.bsrc`), and post-period
/// citations (`"Fact. [#s0]"`) intact, and splitting coordinated multi-citation
/// clauses (`"Clause A [#s0], and Clause B [#s1]."` / `"節A [#s0]、節B [#s1]。"`).
pub fn split_into_subclaims(draft_text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let bytes = draft_text.as_bytes();
    let len = bytes.len();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut bracket_depth = 0usize;

    let push_trimmed = |s: &str, dst: &mut Vec<String>| {
        let t = s.trim();
        if !t.is_empty() {
            dst.push(t.to_string());
        }
    };

    while i < len {
        let b = bytes[i];
        if b == b'[' || b == b'(' {
            bracket_depth = bracket_depth.saturating_add(1);
            i += 1;
            continue;
        }
        if b == b']' || b == b')' {
            let was_cite_close = bracket_depth == 1 && {
                let seg = &draft_text[start..=i];
                seg.rfind(['[', '('])
                    .is_some_and(|open_pos| seg[open_pos..].contains("#s") || seg[open_pos..].contains("#S"))
            };
            bracket_depth = bracket_depth.saturating_sub(1);
            i += 1;

            // Clause-level split: `[#s0], and ... [#s1]` or `[#s0]、... [#s1]`.
            if was_cite_close && i < len {
                let mut p = i;
                while p < len && bytes[p] == b' ' {
                    p += 1;
                }
                let comma_len = if p < len && bytes[p] == b',' {
                    Some(1usize)
                } else if p < len && draft_text[p..].starts_with('、') {
                    Some('、'.len_utf8())
                } else {
                    None
                };
                if let Some(clen) = comma_len {
                    let mut after_comma = p + clen;
                    while after_comma < len && bytes[after_comma] == b' ' {
                        after_comma += 1;
                    }
                    // Do NOT split multi-citation lists like `[#s0], [#s1]`.
                    let next_is_immediate_cite = after_comma < len
                        && (draft_text[after_comma..].starts_with("[#s")
                            || draft_text[after_comma..].starts_with("(#s")
                            || draft_text[after_comma..].starts_with("#s"));
                    if !next_is_immediate_cite && after_comma < len {
                        // Split if the remainder up to newline/period contains another proposition.
                        push_trimmed(&draft_text[start..p], &mut out);
                        // Strip leading coordinating conjunction (`and `, `while `, `but `) cleanly or keep as clause.
                        start = after_comma;
                        i = after_comma;
                        continue;
                    }
                }
            }
            continue;
        }

        if b == b'\n' {
            push_trimmed(&draft_text[start..i], &mut out);
            i += 1;
            start = i;
            bracket_depth = 0;
            continue;
        }

        if bracket_depth == 0 {
            // Japanese sentence terminators `。`, `！`, `？`
            let ja_term_len = if draft_text[i..].starts_with('。') {
                Some('。'.len_utf8())
            } else if draft_text[i..].starts_with('！') {
                Some('！'.len_utf8())
            } else if draft_text[i..].starts_with('？') {
                Some('？'.len_utf8())
            } else {
                None
            };

            if let Some(tlen) = ja_term_len {
                let mut end = i + tlen;
                end = absorb_post_terminator_citations(draft_text, end);
                push_trimmed(&draft_text[start..end], &mut out);
                i = end;
                start = end;
                continue;
            }

            // English sentence/clause terminators `;`, `!`, `?`, and non-decimal `.`
            if matches!(b, b';' | b'!' | b'?' | b'.') {
                let is_non_boundary_dot = b == b'.' && {
                    let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
                    let next_digit = i + 1 < len && bytes[i + 1].is_ascii_digit();
                    let next_ident_ext = i + 1 < len
                        && bytes[i + 1].is_ascii_alphabetic()
                        && (i == start || bytes[i - 1] == b' ');
                    (prev_digit && next_digit) || next_ident_ext
                };
                if !is_non_boundary_dot {
                    let mut end = i + 1;
                    end = absorb_post_terminator_citations(draft_text, end);
                    push_trimmed(&draft_text[start..end], &mut out);
                    i = end;
                    start = end;
                    continue;
                }
            }
        }

        let ch_len = draft_text[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
    }

    if start < len {
        push_trimmed(&draft_text[start..len], &mut out);
    }
    out
}

/// Absorb immediate post-period citations like `"Sentence. [#s0]"` into the preceding sentence.
fn absorb_post_terminator_citations(text: &str, mut pos: usize) -> usize {
    let bytes = text.as_bytes();
    let len = bytes.len();
    loop {
        let mut p = pos;
        while p < len && bytes[p] == b' ' {
            p += 1;
        }
        if p < len && matches!(bytes[p], b'[' | b'(') {
            let close_ch = if bytes[p] == b'[' { b']' } else { b')' };
            if let Some(rel_end) = bytes[p + 1..].iter().position(|&b| b == close_ch) {
                let inner = &text[p + 1..p + 1 + rel_end];
                if inner.contains("#s") || inner.contains("#S") {
                    pos = p + 1 + rel_end + 1;
                    if pos < len && bytes[pos] == b'.' {
                        pos += 1;
                    }
                    continue;
                }
            }
        }
        break;
    }
    pos
}

/// Text-mode sub-claim verifier & repair engine (`arXiv:2609.38222`), reusing
/// [`EvidenceFrame`] epistemic statuses and [`GroundedDecodingDfa`] literal/identifier tables.
#[derive(Clone, Debug)]
pub struct SubClaimRepair<'a> {
    frame: &'a EvidenceFrame,
    dfa: &'a GroundedDecodingDfa,
    mode: RepairMode,
}

impl<'a> SubClaimRepair<'a> {
    /// Create a verifier sharing existing [`EvidenceFrame`] and [`GroundedDecodingDfa`] tables.
    pub fn new(frame: &'a EvidenceFrame, dfa: &'a GroundedDecodingDfa) -> Self {
        Self {
            frame,
            dfa,
            mode: RepairMode::ReplaceWithBsrcOrPrune,
        }
    }

    pub fn with_mode(mut self, mode: RepairMode) -> Self {
        self.mode = mode;
        self
    }

    /// Convenience helper building [`GroundedDecodingDfa`] from `frame.to_dfa_spans()`.
    pub fn build_dfa_for_frame<T: Tokenizer>(
        tokenizer: &T,
        frame: &EvidenceFrame,
    ) -> GroundedDecodingDfa {
        GroundedDecodingDfa::build(tokenizer, &frame.to_dfa_spans())
    }

    /// Verify and repair `draft_text` in `< 500µs`.
    pub fn verify_and_repair(&self, draft_text: &str) -> SubClaimRepairReport {
        let raw_clauses = split_into_subclaims(draft_text);
        let mut clauses = Vec::with_capacity(raw_clauses.len());
        let mut emitted_segments: Vec<String> = Vec::with_capacity(raw_clauses.len());
        let mut preserved_count = 0usize;
        let mut replaced_count = 0usize;
        let mut prefixed_l0_count = 0usize;
        let mut pruned_count = 0usize;
        let mut total_violations = 0usize;

        for clause in raw_clauses {
            let audited = self.audit_single_clause(&clause);
            total_violations += audited.violations.len();
            match audited.disposition {
                ClauseDisposition::Preserved => preserved_count += 1,
                ClauseDisposition::PrefixedL0 => prefixed_l0_count += 1,
                ClauseDisposition::ReplacedWithVerbatim => replaced_count += 1,
                ClauseDisposition::Pruned => pruned_count += 1,
            }
            if let Some(emitted) = &audited.emitted_text {
                if !emitted.is_empty() {
                    emitted_segments.push(emitted.clone());
                }
            }
            clauses.push(audited);
        }

        let repaired_text = join_repaired_clauses(&emitted_segments);
        SubClaimRepairReport {
            repaired_text,
            clauses,
            preserved_count,
            replaced_count,
            prefixed_l0_count,
            pruned_count,
            total_violations,
        }
    }

    fn audit_single_clause(&self, clause: &str) -> AuditedSubClaim {
        let trimmed = clause.trim();
        let cited_span_ids = extract_citation_span_ids(trimmed);
        let stripped_bullet = trimmed.trim_start_matches(['-', '*', ' ']);
        let has_l0_prefix = stripped_bullet.starts_with(L0_UNVERIFIED_PREFIX);
        let proposition = strip_citations_and_l0_tag(trimmed);

        let mut violations: Vec<SubClaimViolation> = Vec::new();
        let mut valid_entries: Vec<&EvidenceEntry> = Vec::new();
        let mut repair_target: Option<&EvidenceEntry> = None;

        if cited_span_ids.is_empty() {
            // Uncited clause: verify no ungrounded numbers or technical identifiers are asserted.
            for num in extract_numeric_literals(&proposition) {
                if !self.dfa.is_number_grounded_globally(&num) {
                    violations.push(SubClaimViolation::UngroundedNumericOrUnit { literal: num });
                }
            }
            for ident in extract_technical_identifiers(&proposition) {
                if !self.dfa.is_identifier_grounded_globally(&ident) {
                    violations.push(SubClaimViolation::UngroundedIdentifier { identifier: ident });
                }
            }

            if violations.is_empty() {
                return AuditedSubClaim {
                    original_text: trimmed.to_string(),
                    cited_span_ids,
                    violations,
                    disposition: ClauseDisposition::Preserved,
                    emitted_text: Some(trimmed.to_string()),
                };
            }
            return AuditedSubClaim {
                original_text: trimmed.to_string(),
                cited_span_ids,
                violations,
                disposition: ClauseDisposition::Pruned,
                emitted_text: None,
            };
        }

        // Resolve cited span IDs against `EvidenceFrame` + `GroundedDecodingDfa`.
        let mut requires_l0_tag = false;
        let mut l0_trigger_span = String::new();

        for sid in &cited_span_ids {
            match self.frame.entry_by_span_id(sid) {
                Some(entry) => match entry.status {
                    FrameStatus::Active => {
                        valid_entries.push(entry);
                        if repair_target.is_none() {
                            repair_target = Some(entry);
                        }
                    }
                    FrameStatus::L0Unverified => {
                        valid_entries.push(entry);
                        requires_l0_tag = true;
                        if l0_trigger_span.is_empty() {
                            l0_trigger_span.clone_from(&entry.span_id);
                        }
                        if repair_target.is_none() {
                            repair_target = Some(entry);
                        }
                    }
                    FrameStatus::PrevSupersededBy(winner_num) => {
                        let winner_id = format!("#s{winner_num}");
                        violations.push(SubClaimViolation::SupersededSpan {
                            cited_span_id: sid.clone(),
                            winner_span_id: winner_id.clone(),
                        });
                        if repair_target.is_none() {
                            if let Some(w_entry) = self.frame.entry_by_num(winner_num) {
                                if matches!(
                                    w_entry.status,
                                    FrameStatus::Active | FrameStatus::L0Unverified
                                ) {
                                    repair_target = Some(w_entry);
                                }
                            }
                        }
                    }
                    FrameStatus::UnsatConflict(_) => {
                        violations.push(SubClaimViolation::InvalidOrConflictedSpan {
                            span_id: sid.clone(),
                        });
                    }
                },
                None => {
                    violations.push(SubClaimViolation::InvalidOrConflictedSpan {
                        span_id: sid.clone(),
                    });
                }
            }
        }

        // Check (4): Mandatory `[未検証外部情報]` prefix on L0Unverified-backed claims.
        if (requires_l0_tag
            || valid_entries
                .iter()
                .any(|e| e.trust == TrustTier::L0Unverified))
            && !has_l0_prefix
        {
            violations.push(SubClaimViolation::MissingL0UnverifiedPrefix {
                span_id: l0_trigger_span,
            });
        }

        if !valid_entries.is_empty() {
            // Check (1): Numeric / unit / date presence in cited verbatim excerpt(s).
            for num in extract_numeric_literals(&proposition) {
                let grounded = valid_entries
                    .iter()
                    .any(|e| self.dfa.is_number_grounded_in_span(&e.span_id, &num));
                if !grounded {
                    violations.push(SubClaimViolation::UngroundedNumericOrUnit { literal: num });
                }
            }

            // Check (2): CamelCase / UPPER / snake_case / model-number identifier grounding.
            for ident in extract_technical_identifiers(&proposition) {
                let grounded = valid_entries
                    .iter()
                    .any(|e| self.dfa.is_identifier_grounded_in_span(&e.span_id, &ident));
                if !grounded {
                    violations.push(SubClaimViolation::UngroundedIdentifier { identifier: ident });
                }
            }

            // Check (3): Negation polarity reversal against source `negated` flag.
            let claim_negated = detect_text_negation(&proposition);
            let polarity_matches_any = valid_entries.iter().any(|e| e.negated == claim_negated);
            if !polarity_matches_any {
                let primary = valid_entries[0];
                violations.push(SubClaimViolation::NegationPolarityMismatch {
                    span_id: primary.span_id.clone(),
                    expected_negated: primary.negated,
                    found_negated: claim_negated,
                });
            }
        }

        if violations.is_empty() {
            return AuditedSubClaim {
                original_text: trimmed.to_string(),
                cited_span_ids,
                violations,
                disposition: ClauseDisposition::Preserved,
                emitted_text: Some(trimmed.to_string()),
            };
        }

        // If the ONLY violation is `MissingL0UnverifiedPrefix`, prepend `[未検証外部情報] ` in place.
        let only_missing_l0 = violations
            .iter()
            .all(|v| matches!(v, SubClaimViolation::MissingL0UnverifiedPrefix { .. }));
        if only_missing_l0 {
            let prefixed = format!("{L0_UNVERIFIED_PREFIX} {trimmed}");
            return AuditedSubClaim {
                original_text: trimmed.to_string(),
                cited_span_ids,
                violations,
                disposition: ClauseDisposition::PrefixedL0,
                emitted_text: Some(prefixed),
            };
        }

        // Factual / polarity / supersession violation: replace with exact `.bsrc` excerpt or prune.
        if self.mode == RepairMode::ReplaceWithBsrcOrPrune {
            if let Some(target) = repair_target {
                let bsrc = target.verbatim_text.trim();
                let replacement = if target.status == FrameStatus::L0Unverified
                    || target.trust == TrustTier::L0Unverified
                {
                    format!("{L0_UNVERIFIED_PREFIX} {bsrc} [{}]", target.span_id)
                } else {
                    format!("{bsrc} [{}]", target.span_id)
                };
                return AuditedSubClaim {
                    original_text: trimmed.to_string(),
                    cited_span_ids,
                    violations,
                    disposition: ClauseDisposition::ReplacedWithVerbatim,
                    emitted_text: Some(replacement),
                };
            }
        }

        AuditedSubClaim {
            original_text: trimmed.to_string(),
            cited_span_ids,
            violations,
            disposition: ClauseDisposition::Pruned,
            emitted_text: None,
        }
    }
}

fn join_repaired_clauses(segments: &[String]) -> String {
    if segments.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for seg in segments {
        if !out.is_empty() {
            // Omit ASCII space right after Japanese `。` when the next clause starts with CJK/brackets?
            // Keeping a single space after ASCII punctuation and no extra space after `。` is natural,
            // or single space when ASCII. Let's preserve natural spacing:
            if !out.ends_with('。') {
                out.push(' ');
            }
        }
        let s = seg.trim();
        out.push_str(s);
        if !s.ends_with(['.', '!', '?', '。', '！', '？', ']']) {
            out.push('.');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serialize::evidence_frame::EvidenceCandidate;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn catches_all_four_violation_classes_and_preserves_valid_clauses() {
        let tok = O200kTokenizer::new();
        let c0 = EvidenceCandidate::new(
            0,
            tok.encode_text("Max connections is 4096 on 2026-12-16."),
            "Max connections is 4096 on 2026-12-16.",
        );
        let c1 = EvidenceCandidate::new(
            1,
            tok.encode_text("External network access is not allowed in GroundedDecodingDfa."),
            "External network access is not allowed in GroundedDecodingDfa.",
        )
        .with_negated(true);
        let c2 = EvidenceCandidate::new(
            2,
            tok.encode_text("Community benchmark reports 2.1x speedup."),
            "Community benchmark reports 2.1x speedup.",
        )
        .with_trust(TrustTier::L0Unverified);

        let frame = EvidenceFrame::resolve(vec![c0, c1, c2]);
        let dfa = SubClaimRepair::build_dfa_for_frame(&tok, &frame);
        let verifier = SubClaimRepair::new(&frame, &dfa);

        let draft = "Max connections is 4096 on 2026-12-16 [#s0]. \
                     Max connections is 8192 [#s0]. \
                     QuantumEngine runs inside GroundedDecodingDfa [#s1]. \
                     External network access is allowed in GroundedDecodingDfa [#s1]. \
                     Community benchmark reports 2.1x speedup [#s2].";

        let report = verifier.verify_and_repair(draft);
        assert_eq!(report.preserved_count, 1);
        assert_eq!(report.prefixed_l0_count, 1);
        assert_eq!(report.replaced_count, 3);
        assert!(report.repaired_text.contains("[未検証外部情報] Community benchmark reports 2.1x speedup [#s2]."));
        assert!(!report.repaired_text.contains("8192"));
        assert!(!report.repaired_text.contains("QuantumEngine"));

        // Re-verifying the repaired text must yield 0 violations (idempotent).
        let second_pass = verifier.verify_and_repair(&report.repaired_text);
        assert!(
            second_pass.is_clean(),
            "repaired output failed idempotency check: {:?}",
            second_pass.clauses
        );
    }
}
