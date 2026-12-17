//! Host roles and the deterministic per-revision state machine. The host CLI
//! and trusted ledger files constitute the authority boundary.
use super::{array, closed, field, id, ids, num, string};
use crate::crypto::{hex_decode_32, hex_encode_32};
use crate::json::{obj, parse_json, JsonVal as J};
use std::{collections::BTreeSet, str::FromStr};

type Hash = [u8; 32];
fn hex(h: &Hash) -> J {
    J::Str(hex_encode_32(h))
}
fn hash(v: &J, key: &str) -> Result<Hash, String> {
    let s = string(v, key)?;
    if s.len() != 64 {
        return Err(format!("expected 64 hex digits for {key}"));
    }
    hex_decode_32(s).map_err(|_| format!("invalid {key}"))
}
use babelea_core::identity::key;
fn bounded(s: &str) -> Result<(), String> {
    if s.len() > 4096 {
        return Err("text exceeds 4 KiB".into());
    }
    Ok(())
}

#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Binding {
    pub slot: String,
    pub dimension: String,
    pub value: String,
}
impl Binding {
    pub(crate) fn parse(v: &J) -> Result<Self, String> {
        closed(v, &["slot", "dimension", "value"])?;
        let slot = string(v, "slot")?;
        let dimension = string(v, "dimension")?;
        let value = string(v, "value")?;
        bounded(value)?;
        if !key(slot)
            || !key(dimension)
            || value.trim().is_empty()
            || (!key(value) && (slot, dimension) != ("legacy", "text"))
        {
            return Err("invalid scope binding".into());
        }
        Ok(Self {
            slot: slot.into(),
            dimension: dimension.into(),
            value: value.into(),
        })
    }
    pub(crate) fn json(&self) -> J {
        obj(vec![
            ("slot", J::Str(self.slot.clone())),
            ("dimension", J::Str(self.dimension.clone())),
            ("value", J::Str(self.value.clone())),
        ])
    }
}
#[derive(Default, Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Scope(Vec<Binding>);
impl Scope {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn bindings(&self) -> &[Binding] {
        &self.0
    }
    pub fn json(&self) -> J {
        J::Arr(self.0.iter().map(Binding::json).collect())
    }
    pub fn parse(v: Option<&J>) -> Result<Self, String> {
        let Some(v) = v else {
            return Ok(Self::default());
        };
        if let J::Str(s) = v {
            return s.parse();
        }
        let a = v
            .as_arr()
            .filter(|a| a.len() <= 128)
            .ok_or("invalid scope")?;
        Self::canonical(a.iter().map(Binding::parse).collect::<Result<_, _>>()?)
    }
    fn canonical(mut a: Vec<Binding>) -> Result<Self, String> {
        a.sort();
        if a.len() > 128
            || a.windows(2)
                .any(|p| p[0].slot == p[1].slot && p[0].dimension == p[1].dimension)
        {
            return Err("duplicate or excessive scope assignments".into());
        }
        Ok(Self(a))
    }
    pub(crate) fn legacy(s: &str) -> Self {
        if s.is_empty() {
            return Self::default();
        }
        Self(vec![Binding {
            slot: "legacy".into(),
            dimension: "text".into(),
            value: s.into(),
        }])
    }
    pub(crate) fn legacy_text(&self) -> String {
        match &self.0[..] {
            [] => String::new(),
            [b] if b.slot == "legacy" && b.dimension == "text" => b.value.clone(),
            _ => self.json().to_json_string(),
        }
    }
}
impl FromStr for Scope {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        bounded(s)?;
        let s = s.trim();
        if s.starts_with('[') {
            let v = parse_json(s)?;
            if v.as_arr().is_none() {
                return Err("expected scope array".into());
            }
            return Self::parse(Some(&v));
        }
        if !s
            .split(',')
            .any(|p| p.split_once('=').is_some_and(|(k, _)| k.contains('.')))
        {
            return Ok(Self::legacy(s));
        }
        let mut a = vec![];
        for p in s.split(',') {
            let (k, value) = p.split_once('=').ok_or("expected slot.dimension=value")?;
            let (slot, dimension) = k.split_once('.').ok_or("expected slot.dimension")?;
            let (slot, dimension, value) = (slot.trim(), dimension.trim(), value.trim());
            if !key(slot) || !key(dimension) || !key(value) {
                return Err("invalid scope binding".into());
            }
            a.push(Binding {
                slot: slot.into(),
                dimension: dimension.into(),
                value: value.into(),
            })
        }
        Self::canonical(a)
    }
}

pub use babelea_core::identity::{Actor, Role};

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ReportOutcome {
    EnvFail,
    Inconclusive,
    CounterexampleCandidate,
}
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum CheckOutcome {
    FormalPass,
    Reproduced,
    CheckFailed,
    Refuted,
    EnvFail,
}
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum Action {
    Propose {
        require_review: bool,
        context_sha256: Hash,
        subject_sha256: Hash,
        answers: BTreeSet<u64>,
        note: String,
    },
    Challenge {
        proposal: u64,
        objection: String,
    },
    Accept {
        proposal: u64,
    },
    Withdraw {
        proposal: u64,
    },
    AcceptWithNote {
        proposal: u64,
        note: String,
    },
    WithdrawWithNote {
        proposal: u64,
        note: String,
    },
    Report {
        outcome: ReportOutcome,
        note: String,
        artifact_sha256: Option<Hash>,
    },
    Check {
        proposal: u64,
        context_sha256: Hash,
        subject_sha256: Hash,
        plan_sha256: Hash,
        result_sha256: Hash,
        outcome: CheckOutcome,
    },
}
use Action::*;
impl Action {
    pub fn json(&self) -> J {
        let mut fields = vec![];
        let kind = match self {
            Propose {
                require_review,
                context_sha256,
                subject_sha256,
                answers,
                note,
            } => {
                fields.extend([
                    ("context_sha256", hex(context_sha256)),
                    ("subject_sha256", hex(subject_sha256)),
                    ("answers", ids(answers.iter().copied())),
                    ("note", J::Str(note.clone())),
                ]);
                if *require_review {
                    fields.push(("require_review", J::Bool(true)));
                }
                "propose"
            }
            Challenge {
                proposal,
                objection,
            } => {
                fields.extend([
                    ("proposal", num(*proposal)),
                    ("objection", J::Str(objection.clone())),
                ]);
                "challenge"
            }
            AcceptWithNote { proposal, note } | WithdrawWithNote { proposal, note } => {
                fields.push(("proposal", num(*proposal)));
                fields.push(("note", J::Str(note.clone())));
                if matches!(self, AcceptWithNote { .. }) {
                    "accept"
                } else {
                    "withdraw"
                }
            }
            Accept { proposal } => {
                fields.push(("proposal", num(*proposal)));
                "accept"
            }
            Withdraw { proposal } => {
                fields.push(("proposal", num(*proposal)));
                "withdraw"
            }
            Report {
                outcome,
                note,
                artifact_sha256,
            } => {
                let s = match outcome {
                    ReportOutcome::EnvFail => "env_fail",
                    ReportOutcome::Inconclusive => "inconclusive",
                    ReportOutcome::CounterexampleCandidate => "counterexample_candidate",
                };
                fields.extend([
                    ("outcome", J::Str(s.into())),
                    ("note", J::Str(note.clone())),
                ]);
                if let Some(h) = artifact_sha256 {
                    fields.push(("artifact_sha256", hex(h)))
                }
                "report"
            }
            Check {
                proposal,
                context_sha256,
                subject_sha256,
                plan_sha256,
                result_sha256,
                outcome,
            } => {
                let s = match outcome {
                    CheckOutcome::FormalPass => "formal_pass",
                    CheckOutcome::Reproduced => "reproduced",
                    CheckOutcome::CheckFailed => "check_failed",
                    CheckOutcome::Refuted => "refuted",
                    CheckOutcome::EnvFail => "env_fail",
                };
                fields.extend([
                    ("proposal", num(*proposal)),
                    ("context_sha256", hex(context_sha256)),
                    ("subject_sha256", hex(subject_sha256)),
                    ("plan_sha256", hex(plan_sha256)),
                    ("result_sha256", hex(result_sha256)),
                    ("outcome", J::Str(s.into())),
                ]);
                "check"
            }
        };
        fields.push(("kind", J::Str(kind.into())));
        obj(fields)
    }
    /// Parse an event object. Only trusted host code may set allow_check.
    pub fn parse(v: &J, allow_check: bool) -> Result<Self, String> {
        let proposal = || id(field(v, "proposal")?);
        let note = || {
            v.get("note")
                .map(|_| string(v, "note"))
                .transpose()
                .map(|n| n.unwrap_or("").to_owned())
        };
        Ok(match string(v, "kind")? {
            "propose" => {
                closed(
                    v,
                    &[
                        "kind",
                        "answers",
                        "require_review",
                        "context_sha256",
                        "subject_sha256",
                        "note",
                    ],
                )?;
                let values = array(v, "answers", 128)?;
                let answers: BTreeSet<_> = values.iter().map(id).collect::<Result<_, _>>()?;
                if answers.len() != values.len() {
                    return Err("duplicate answer".into());
                }
                Propose {
                    require_review: match v.get("require_review") {
                        Some(J::Bool(value)) => *value,
                        None => false,
                        _ => return Err("require_review must be boolean".into()),
                    },
                    context_sha256: hash(v, "context_sha256")?,
                    subject_sha256: hash(v, "subject_sha256")?,
                    answers,
                    note: note()?,
                }
            }
            "challenge" => {
                closed(v, &["kind", "proposal", "objection"])?;
                Challenge {
                    proposal: proposal()?,
                    objection: string(v, "objection")?.into(),
                }
            }
            "accept" | "withdraw" => {
                closed(v, &["kind", "proposal", "note"])?;
                let proposal = proposal()?;
                let accept = string(v, "kind")? == "accept";
                if v.get("note").is_some() {
                    let note = note()?;
                    bounded(&note)?;
                    if accept {
                        AcceptWithNote { proposal, note }
                    } else {
                        WithdrawWithNote { proposal, note }
                    }
                } else if accept {
                    Accept { proposal }
                } else {
                    Withdraw { proposal }
                }
            }
            "report" => {
                closed(v, &["kind", "outcome", "note", "artifact_sha256"])?;
                let outcome =
                    match string(v, "outcome")? {
                        "counterexample" | "counterexample_candidate" => {
                            ReportOutcome::CounterexampleCandidate
                        }
                        "inconclusive" => ReportOutcome::Inconclusive,
                        "env_fail" => ReportOutcome::EnvFail,
                        _ => return Err(
                            "reports allow env_fail, inconclusive or counterexample_candidate only"
                                .into(),
                        ),
                    };
                Report {
                    outcome,
                    note: note()?,
                    artifact_sha256: v
                        .get("artifact_sha256")
                        .map(|_| hash(v, "artifact_sha256"))
                        .transpose()?,
                }
            }
            "check" if allow_check => {
                closed(
                    v,
                    &[
                        "kind",
                        "proposal",
                        "context_sha256",
                        "subject_sha256",
                        "plan_sha256",
                        "result_sha256",
                        "outcome",
                    ],
                )?;
                let outcome = match string(v, "outcome")? {
                    "formal_pass" => CheckOutcome::FormalPass,
                    "reproduced" => CheckOutcome::Reproduced,
                    "check_failed" => CheckOutcome::CheckFailed,
                    "refuted" => CheckOutcome::Refuted,
                    "env_fail" => CheckOutcome::EnvFail,
                    _ => return Err("invalid checker outcome".into()),
                };
                Check {
                    proposal: proposal()?,
                    context_sha256: hash(v, "context_sha256")?,
                    subject_sha256: hash(v, "subject_sha256")?,
                    plan_sha256: hash(v, "plan_sha256")?,
                    result_sha256: hash(v, "result_sha256")?,
                    outcome,
                }
            }
            _ => return Err("unknown or forbidden action".into()),
        })
    }
}

#[derive(Default, Debug, Clone, Eq, PartialEq)]
pub struct State {
    pub proposal: Option<u64>,
    pub author: Option<Actor>,
    pub context_sha256: Option<Hash>,
    pub subject_sha256: Option<Hash>,
    pub pending: BTreeSet<u64>,
    pub require_review: bool,
    /// Challenges and failed checks impose review on all later proposals.
    pub ever_challenged: bool,
    pub reviewed: bool,
    pub formal: bool,
    pub reproduced: bool,
    pub refuted: bool,
    pub retryable: bool,
    pub last_epoch: u64,
}
impl State {
    pub fn spec_audited(&self) -> bool {
        self.reviewed
            && (self.formal || self.reproduced)
            && !self.refuted
            && self.pending.is_empty()
    }
    pub fn proof_eligible(&self) -> bool {
        self.proposal.is_some()
            && self.context_sha256.is_some()
            && self.formal
            && !self.refuted
            && self.pending.is_empty()
            && (!self.require_review || self.reviewed)
    }
    pub fn json(&self) -> J {
        self.json_with_reports(self.last_epoch != 0)
    }

    pub(super) fn json_with_reports(&self, reported: bool) -> J {
        let tier = if self.refuted {
            "unverified"
        } else if self.spec_audited() {
            "dual_model_audited"
        } else if self.formal || self.reproduced {
            "host_verifier_checked"
        } else if self.reviewed {
            "peer_reviewed_only"
        } else if self.proposal.is_some() || reported {
            "self_reported_only"
        } else {
            "unverified"
        };
        obj(vec![
            ("verification_tier", J::Str(tier.into())),
            ("proposal", self.proposal.map_or(J::Null, num)),
            ("author", self.author.as_ref().map_or(J::Null, Actor::json)),
            (
                "subject_sha256",
                self.subject_sha256.as_ref().map_or(J::Null, hex),
            ),
            (
                "context_sha256",
                self.context_sha256.as_ref().map_or(J::Null, hex),
            ),
            ("pending", ids(self.pending.iter().copied())),
            ("require_review", J::Bool(self.require_review)),
            ("reviewed", J::Bool(self.reviewed)),
            ("spec_audited", J::Bool(self.spec_audited())),
            ("formal", J::Bool(self.formal)),
            ("reproduced", J::Bool(self.reproduced)),
            ("refuted", J::Bool(self.refuted)),
            ("retryable", J::Bool(self.retryable)),
            ("proof_eligible", J::Bool(self.proof_eligible())),
            ("last_epoch", num(self.last_epoch)),
        ])
    }
    fn block(&mut self, epoch: u64) -> Result<(), String> {
        if self.pending.len() >= 128 {
            return Err("too many pending challenges".into());
        }
        self.ever_challenged = true;
        self.require_review = true;
        self.pending.insert(epoch);
        self.reviewed = false;
        self.formal = false;
        self.reproduced = false;
        Ok(())
    }
    /// Rejected events are atomic and do not consume an epoch.
    pub fn apply(&mut self, epoch: u64, actor: &Actor, event: &Action) -> Result<(), String> {
        actor.validate()?;
        if epoch <= self.last_epoch {
            return Err("stale epoch".into());
        }
        if let AcceptWithNote { note, .. } | WithdrawWithNote { note, .. } = event {
            bounded(note)?;
        }
        let current = |p: &u64| Some(*p) == self.proposal;
        match event {
            Propose {
                require_review,
                context_sha256,
                subject_sha256,
                answers,
                note,
            } if actor.role == Role::Proposer => {
                bounded(note)?;
                if *context_sha256 == [0; 32]
                    || *subject_sha256 == [0; 32]
                    || answers != &self.pending
                    || (!answers.is_empty() && note.trim().is_empty())
                {
                    return Err("expected subject and exact answers with explanation".into());
                }
                self.require_review = self.ever_challenged || *require_review;
                self.proposal = Some(epoch);
                self.author = Some(actor.clone());
                self.context_sha256 = Some(*context_sha256);
                self.subject_sha256 = Some(*subject_sha256);
                self.reviewed = false;
                self.formal = false;
                self.reproduced = false;
                self.retryable = false;
            }
            Challenge {
                proposal,
                objection,
            } if actor.role == Role::Auditor && current(proposal) => {
                bounded(objection)?;
                if objection.trim().is_empty() {
                    return Err("empty objection".into());
                }
                self.block(epoch)?;
            }
            Accept { proposal } | AcceptWithNote { proposal, .. }
                if actor.role == Role::Auditor && current(proposal) =>
            {
                let author = self.author.as_ref().ok_or("missing author")?;
                if actor.family.eq_ignore_ascii_case(&author.family)
                    || actor.principal.eq_ignore_ascii_case(&author.principal)
                    || self.pending.last().is_some_and(|e| e >= proposal)
                {
                    return Err("independent audit of a fresh answer required".into());
                }
                self.reviewed = true;
                self.pending.clear()
            }
            Withdraw { proposal } | WithdrawWithNote { proposal, .. }
                if actor.role == Role::Proposer
                    && current(proposal)
                    && self.author.as_ref() == Some(actor) =>
            {
                self.proposal = None;
                self.author = None;
                self.context_sha256 = None;
                self.subject_sha256 = None;
                self.reviewed = false;
                self.formal = false;
                self.reproduced = false;
                self.retryable = false;
            }
            Report { outcome, note, .. } => {
                bounded(note)?;
                if *outcome == ReportOutcome::EnvFail {
                    self.retryable = true
                }
            }
            Check {
                proposal,
                context_sha256,
                subject_sha256,
                plan_sha256,
                result_sha256,
                outcome,
            } if actor.role == Role::Verifier
                && current(proposal)
                && self.context_sha256 == Some(*context_sha256)
                && self.subject_sha256 == Some(*subject_sha256)
                && *plan_sha256 != [0; 32]
                && *result_sha256 != [0; 32] =>
            {
                match outcome {
                    CheckOutcome::FormalPass | CheckOutcome::Reproduced => {
                        if !self.pending.is_empty() || self.ever_challenged && !self.reviewed {
                            return Err("pending challenge or review".into());
                        }
                        if *outcome == CheckOutcome::FormalPass {
                            self.formal = true;
                        } else {
                            self.reproduced = true;
                        }
                    }
                    CheckOutcome::CheckFailed => self.block(epoch)?,
                    CheckOutcome::Refuted => {
                        self.refuted = true;
                        self.formal = false;
                        self.reproduced = false
                    }
                    CheckOutcome::EnvFail => {}
                }
                self.retryable = *outcome == CheckOutcome::EnvFail;
            }
            _ => return Err("forbidden role, stale proposal or invalid receipt".into()),
        }
        self.last_epoch = epoch;
        Ok(())
    }
}
