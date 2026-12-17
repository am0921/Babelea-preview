//! Graph bindings for host receipts. The pack digest is deliberately absent
//! so adding an independent document cannot invalidate a proof.
use super::{
    ids, num, Action, ClaimRevision, EvidenceLedger, ResearchIndex, ResearchView, State, J,
};
use crate::{
    crypto::{hash256, hex_encode_32, Hasher256},
    json::obj,
};
use std::collections::BTreeSet;

impl Action {
    /// Bind packless work to an explicit context, defaulting to its subject.
    /// Replay uses Action::parse directly and never supplies missing fields.
    pub fn parse_task(mut input: J, allow_check: bool) -> Result<Self, String> {
        if matches!(
            input.get("kind").and_then(J::as_str),
            Some("propose" | "check")
        ) {
            let J::Obj(ref mut fields) = input else {
                unreachable!()
            };
            let subject = fields
                .get("subject_sha256")
                .ok_or("missing subject_sha256")?
                .clone();
            fields.entry("context_sha256".to_owned()).or_insert(subject);
        }
        Self::parse(&input, allow_check)
    }
}

impl EvidenceLedger {
    /// Evaluate only receipts for the current scoped proposal. A missing live
    /// context (for instance an occurrence no longer in the graph) fails closed.
    pub fn gate(
        &self,
        revision: &ClaimRevision,
        context: Option<[u8; 32]>,
        subject: Option<[u8; 32]>,
        plan: Option<[u8; 32]>,
    ) -> J {
        use super::CheckOutcome::{FormalPass, Reproduced};
        let s = self.state(revision);
        let stale = s.proposal.is_some() && (context.is_none() || context != s.context_sha256);
        let latest = || {
            self.events()
                .iter()
                .rev()
                .find_map(|e| match &e.governance {
                    Some((
                        _,
                        Action::Check {
                            proposal,
                            plan_sha256,
                            outcome: FormalPass | Reproduced,
                            ..
                        },
                    )) if Some(*proposal) == s.proposal && e.revision == *revision => {
                        Some(*plan_sha256)
                    }
                    _ => None,
                })
        };
        let reason = if s.proposal.is_none() {
            "no_proposal"
        } else if stale {
            "stale_context"
        } else if subject.is_some() && subject != s.subject_sha256 {
            "subject_mismatch"
        } else if s.refuted {
            "refuted"
        } else if !s.pending.is_empty() {
            "pending_challenge"
        } else if !s.reviewed {
            "review_required"
        } else if !s.spec_audited() {
            "passing_check_required"
        } else if plan.is_some() && plan != latest() {
            "plan_mismatch"
        } else {
            "ok"
        };
        obj(vec![
            ("ok", J::Bool(reason == "ok")),
            ("proposal", s.proposal.map_or(J::Null, num)),
            ("reviewed", J::Bool(s.reviewed)),
            ("formal", J::Bool(s.formal)),
            ("reproduced", J::Bool(s.reproduced)),
            ("spec_audited", J::Bool(s.spec_audited())),
            ("stale_context", J::Bool(stale)),
            ("reason", J::Str(reason.into())),
        ])
    }
}

impl ResearchIndex {
    pub fn context_sha256(&self, revision: &ClaimRevision) -> Option<[u8; 32]> {
        let roots = ClaimRevision::scoped(revision.occ_ids.clone(), revision.scope.clone())
            .ok()?
            .occ_ids;
        let mut h = Hasher256::new();
        h.update(b"babelea.proof-context.v1");
        h.update(&hash256(revision.scope.json().to_json_string().as_bytes()));
        h.update(&(roots.len() as u64).to_le_bytes());
        for root in roots {
            let mut nodes = self.closure(root)?;
            nodes.sort_unstable();
            h.update(&root.to_le_bytes());
            h.update(&(nodes.len() as u64).to_le_bytes());
            for n in nodes {
                let (d, o) = self.lookup(n)?;
                h.update(&n.to_le_bytes());
                h.update(&hash256(d.doc_id.as_bytes()));
                h.update(&hash256(d.extractor_id.as_bytes()));
                h.update(&d.structure_version.to_le_bytes());
                h.update(&d.extracted_sha256);
                // Lean headers omit the implementation and proof terms.
                if d.extractor_id == super::lean::EXTRACTOR {
                    h.update(&d.source_sha256);
                }
                h.update(&(o.scope_path.len() as u64).to_le_bytes());
                for part in &o.scope_path {
                    h.update(&hash256(part.as_bytes()));
                }
                h.update(&o.uncertainty_flags.to_le_bytes());
                h.update(&o.byte_span.0.to_le_bytes());
                h.update(&o.byte_span.1.to_le_bytes());
                h.update(&[o.role as u8]);
                let raw = d
                    .extracted
                    .get(o.byte_span.0 as usize..o.byte_span.1 as usize)?;
                h.update(&hash256(raw.as_bytes()));
                let mut arcs: Vec<_> = self
                    .dependencies(n)
                    .iter()
                    .filter(|e| e.kind.is_prerequisite())
                    .map(|e| (e.kind as u8, e.to_occ))
                    .collect();
                arcs.sort_unstable();
                arcs.dedup();
                h.update(&(arcs.len() as u64).to_le_bytes());
                for (kind, to) in arcs {
                    h.update(&[kind]);
                    h.update(&to.to_le_bytes());
                }
            }
        }
        Some(h.finalize())
    }

    /// Supply the live digest at the host boundary. Ledger replay instead
    /// requires the recorded digest and never infers one from today's graph.
    pub fn parse_action(
        &self,
        revision: &ClaimRevision,
        mut input: J,
        allow_check: bool,
    ) -> Result<Action, String> {
        if matches!(
            input.get("kind").and_then(J::as_str),
            Some("propose" | "check")
        ) {
            let hash = self
                .context_sha256(revision)
                .ok_or("invalid proof context")?;
            let J::Obj(ref mut fields) = input else {
                unreachable!()
            };
            let live = J::Str(hex_encode_32(&hash));
            if fields.get("context_sha256").is_some_and(|v| *v != live) {
                return Err("stale proof context".into());
            }
            fields.insert("context_sha256".into(), live);
        }
        Action::parse(&input, allow_check)
    }
}

impl ResearchView<'_> {
    fn stale(&self, r: &ClaimRevision, s: &State) -> bool {
        if s.proposal.is_none() {
            // An observational v1 formal report has no authenticated graph.
            return self.ledger.mask(r) & super::Outcome::FormallyChecked as u16 != 0;
        }
        s.context_sha256.is_none() || s.context_sha256 != self.index.context_sha256(r)
    }

    pub(super) fn revision_state(&self, r: &ClaimRevision) -> (State, bool) {
        let mut s = self.ledger.state(r);
        let stale = self.stale(r, &s);
        if stale {
            s.formal = false;
            s.reproduced = false;
            s.reviewed = false;
        }
        (s, stale)
    }

    /// Joint evidence covers its roots together. It cannot turn a member
    /// into a standalone premise or bypass a challenge to that member.
    pub fn inspect_state(&self, r: &ClaimRevision) -> J {
        let (state, stale) = self.revision_state(r);
        let eligible =
            self.scope == r.scope && state.proof_eligible() && self.roots_supported(&r.occ_ids);
        let J::Obj(mut fields) = self.ledger.describe_state(r, &state) else {
            unreachable!()
        };
        fields.insert("stale_context".into(), J::Bool(stale));
        fields.insert("proof_eligible".into(), J::Bool(eligible));
        J::Obj(fields)
    }

    pub(super) fn current(&self, id: u64) -> impl Iterator<Item = &super::ledger::EvidenceEvent> {
        self.ledger.current(id).filter(|e| {
            if !self.scope.is_empty()
                && !e.revision.scope.is_empty()
                && e.revision.scope != self.scope
            {
                return false;
            }
            !matches!(
                &e.governance,
                Some((
                    _,
                    Action::Accept { .. }
                        | Action::AcceptWithNote { .. }
                        | Action::Check {
                            outcome: super::CheckOutcome::FormalPass
                                | super::CheckOutcome::Reproduced,
                            ..
                        }
                ))
            ) || !self.stale(&e.revision, &self.ledger.state(&e.revision))
        })
    }
}

/// Compare immutable pack generations and classify outstanding proposals
/// against the digest actually recorded for each scoped revision.
pub fn research_diff(old: &ResearchIndex, new: &ResearchIndex, ledger: &EvidenceLedger) -> J {
    let documents = |idx: &ResearchIndex| {
        idx.docs
            .iter()
            .map(|d| d.doc_id.clone())
            .collect::<BTreeSet<_>>()
    };
    let (a, b) = (documents(old), documents(new));
    let docs = |v: Vec<_>| J::Arr(v.into_iter().map(J::Str).collect());
    let left: BTreeSet<_> = old.dense.iter().copied().collect();
    let right: BTreeSet<_> = new.dense.iter().copied().collect();
    let retained = || left.intersection(&right).copied();
    let drifted = retained().filter(|&n| {
        let r = ClaimRevision::new(vec![n], "");
        old.context_sha256(&r) != new.context_sha256(&r)
    });
    let mut preserved = vec![];
    let mut invalid = vec![];
    let view = new.view(ledger, Default::default());
    for r in ledger
        .events()
        .iter()
        .map(|e| &e.revision)
        .collect::<BTreeSet<_>>()
    {
        let state = ledger.state(r);
        let stale = view.stale(r, &state);
        if state.proposal.is_none() && !stale {
            continue;
        }
        let mut row = vec![
            ("proposal", state.proposal.map_or(J::Null, num)),
            ("revision_id", J::Str(hex_encode_32(&r.revision_id()))),
            (
                "context_sha256",
                state
                    .context_sha256
                    .map_or(J::Null, |h| J::Str(hex_encode_32(&h))),
            ),
            ("occ_ids", ids(r.occ_ids.iter().copied())),
            ("scope", r.scope.json()),
        ];
        if stale {
            let reason = if state.context_sha256.is_none() {
                "unanchored"
            } else if r.occ_ids.iter().any(|id| !right.contains(id)) {
                "missing_occurrence"
            } else {
                "context_drift"
            };
            row.push(("reason", J::Str(reason.into())));
            invalid.push(obj(row));
        } else {
            preserved.push(obj(row));
        }
    }
    obj(vec![
        ("added_documents", docs(b.difference(&a).cloned().collect())),
        (
            "removed_documents",
            docs(a.difference(&b).cloned().collect()),
        ),
        (
            "retained_documents",
            docs(a.intersection(&b).cloned().collect()),
        ),
        ("added_occurrences", ids(right.difference(&left).copied())),
        ("removed_occurrences", ids(left.difference(&right).copied())),
        ("retained_occurrences", ids(retained())),
        ("retained_but_context_drifted", ids(drifted)),
        ("preserved_revisions", J::Arr(preserved)),
        ("invalidated_revisions", J::Arr(invalid.clone())),
        ("recheck_queue", J::Arr(invalid)),
    ])
}
