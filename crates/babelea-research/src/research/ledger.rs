//! SHA-256 chained, canonical JSON Lines. An epoch is a record count.
//! Integrity checks detect corruption, not rollback by a trusted writer.
pub use super::governance::*;
use super::{field, id, ids, num, string};
use crate::crypto::{hash256, hex_encode_32};
use crate::fs_lock::StoreLockGuard;
use crate::json::{obj, parse_json, JsonVal};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;

#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ClaimRevision {
    pub occ_ids: Vec<u64>,
    pub scope: Scope,
}
impl ClaimRevision {
    pub fn new(mut occ_ids: Vec<u64>, scope: impl Into<String>) -> Self {
        occ_ids.sort_unstable();
        occ_ids.dedup();
        Self {
            occ_ids,
            scope: {
                let s = scope.into();
                s.parse().unwrap_or_else(|_| Scope::legacy(&s))
            },
        }
    }
    /// A stable deliverable identity independent of the changing subject bytes.
    pub fn task(slug: &str, scope: Scope) -> Result<Self, String> {
        let slug = slug.trim();
        if slug.is_empty() || slug.len() > 256 {
            return Err("expected a task slug of 1..=256 bytes".into());
        }
        Self::scoped(
            vec![super::short_hash(&[b"task-v1", slug.as_bytes()])],
            scope,
        )
    }
    pub fn scoped(mut occ_ids: Vec<u64>, scope: Scope) -> Result<Self, String> {
        if !(1..=128).contains(&occ_ids.len()) {
            return Err("expected 1..=128 occurrences".into());
        }
        occ_ids.sort_unstable();
        occ_ids.dedup();
        Ok(Self { occ_ids, scope })
    }
    pub fn revision_id(&self) -> [u8; 32] {
        let ids: Vec<_> = self
            .occ_ids
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        super::digest(&[b"claim-v1", &ids, self.scope.legacy_text().as_bytes()])
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum Outcome {
    FormallyChecked = 1,
    ReproducedUnderScope = 2,
    CounterexampleFound = 4,
    EnvFailureRetryable = 8,
    Inconclusive = 16,
    Revoked = 32,
}
pub const CONFLICT: u16 = 64;
impl FromStr for Outcome {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        use Outcome::*;
        Ok(match s {
            "formal" | "FormallyChecked" => FormallyChecked,
            "reproduced" | "ReproducedUnderScope" => ReproducedUnderScope,
            "counterexample" | "CounterexampleFound" => CounterexampleFound,
            "env_fail" | "EnvFailureRetryable" => EnvFailureRetryable,
            "inconclusive" | "Inconclusive" => Inconclusive,
            "revoke" | "Revoked" => Revoked,
            _ => return Err(format!("invalid witness outcome {s}")),
        })
    }
}

#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Witness {
    pub artifact: String,
    pub verifier: String,
    pub note: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvidenceEvent {
    pub epoch: u64,
    pub governance: Option<(Actor, Action)>,
    pub revision: ClaimRevision,
    pub outcome: Outcome,
    pub witness: Witness,
    pub previous: [u8; 32],
    pub sha256: [u8; 32],
}
impl EvidenceEvent {
    fn payload(&self) -> BTreeMap<String, JsonVal> {
        use JsonVal::*;
        if let Some((actor, event)) = &self.governance {
            return BTreeMap::from([
                ("version".into(), UInt(3)),
                ("epoch".into(), num(self.epoch)),
                ("previous".into(), Str(hex_encode_32(&self.previous))),
                (
                    "revision".into(),
                    obj(vec![
                        ("occ_ids", ids(self.revision.occ_ids.iter().copied())),
                        ("scope", self.revision.scope.json()),
                    ]),
                ),
                ("actor".into(), actor.json()),
                ("event".into(), event.json()),
            ]);
        }
        BTreeMap::from([
            ("version".into(), UInt(1)),
            ("epoch".into(), UInt(self.epoch)),
            ("previous".into(), Str(hex_encode_32(&self.previous))),
            (
                "revision".into(),
                Str(hex_encode_32(&self.revision.revision_id())),
            ),
            (
                "occ_ids".into(),
                Arr(self
                    .revision
                    .occ_ids
                    .iter()
                    .map(|id| Str(id.to_string()))
                    .collect()),
            ),
            ("scope".into(), Str(self.revision.scope.legacy_text())),
            ("outcome".into(), Str(format!("{:?}", self.outcome))),
            ("artifact".into(), Str(self.witness.artifact.clone())),
            ("verifier".into(), Str(self.witness.verifier.clone())),
            ("note".into(), Str(self.witness.note.clone())),
        ])
    }
    pub fn json(&self) -> JsonVal {
        let mut fields = self.payload();
        fields.insert("sha256".into(), JsonVal::Str(hex_encode_32(&self.sha256)));
        JsonVal::Obj(fields)
    }
}

#[derive(Default, Debug, Clone)]
pub struct EvidenceLedger {
    // The first shard used with this epoch keeps its dense hint vector.
    // Every mutation takes &mut self and invalidates this snapshot.
    resident: std::sync::OnceLock<ResearchProjection>,
    events: Vec<EvidenceEvent>,
    by_occ: HashMap<u64, Vec<usize>>,
    active: HashMap<ClaimRevision, Vec<usize>>,
    refutations: HashMap<u64, std::collections::HashSet<Scope>>,
    states: HashMap<ClaimRevision, State>,
    disk: Option<(PathBuf, super::resident::Signature)>,
    prefix: crate::crypto::Hasher256,
}
impl EvidenceLedger {
    pub fn epoch(&self) -> u64 {
        self.events.len() as u64
    }
    pub fn events(&self) -> &[EvidenceEvent] {
        &self.events
    }
    pub fn for_occ(&self, id: u64) -> impl Iterator<Item = &EvidenceEvent> {
        self.by_occ
            .get(&id)
            .into_iter()
            .flatten()
            .map(|&i| &self.events[i])
    }
    // Inspect keeps the entire chain. Retrieval must not render superseded
    // approvals or earlier passes as current support for a new proposal.
    fn relevant(&self, e: &EvidenceEvent) -> bool {
        let Some((_, action)) = &e.governance else {
            return true;
        };
        let s = &self.states[&e.revision];
        match action {
            Action::Propose { .. } => s.proposal == Some(e.epoch),
            Action::Challenge { .. } => s.pending.contains(&e.epoch),
            Action::Accept { proposal } | Action::AcceptWithNote { proposal, .. } => {
                s.reviewed && s.proposal == Some(*proposal)
            }
            Action::Withdraw { .. } | Action::WithdrawWithNote { .. } => s.proposal.is_none(),
            Action::Report { .. } => true,
            Action::Check {
                proposal, outcome, ..
            } => match outcome {
                CheckOutcome::Refuted => true,
                CheckOutcome::CheckFailed => s.pending.contains(&e.epoch),
                CheckOutcome::FormalPass => s.proposal == Some(*proposal) && s.proof_eligible(),
                CheckOutcome::Reproduced => {
                    s.proposal == Some(*proposal) && s.reproduced && !s.refuted
                }
                CheckOutcome::EnvFail => s.proposal == Some(*proposal) && s.retryable,
            },
        }
    }
    pub fn current(&self, id: u64) -> impl Iterator<Item = &EvidenceEvent> {
        self.for_occ(id).filter(|e| {
            self.active[&e.revision]
                .binary_search(&((e.epoch - 1) as usize))
                .is_ok()
                && self.relevant(e)
        })
    }
    pub fn mask(&self, r: &ClaimRevision) -> u16 {
        let bits = self
            .active
            .get(r)
            .into_iter()
            .flatten()
            .filter(|&&i| self.relevant(&self.events[i]))
            .fold(0, |m, &i| m | self.events[i].outcome as u16);
        if bits & Outcome::CounterexampleFound as u16 != 0
            && bits & (Outcome::FormallyChecked as u16 | Outcome::ReproducedUnderScope as u16) != 0
        {
            bits | CONFLICT
        } else {
            bits
        }
    }
    pub(super) fn conflicting_refutation(&self, id: u64, scope: &Scope) -> bool {
        self.refutations.get(&id).is_some_and(|set| {
            scope.is_empty() || set.contains(scope) || set.contains(&Scope::default())
        })
    }
    pub fn state(&self, revision: &ClaimRevision) -> State {
        self.states.get(revision).cloned().unwrap_or_default()
    }
    /// Include observations without treating a legacy record as a verifier receipt.
    pub fn state_json(&self, revision: &ClaimRevision) -> JsonVal {
        self.describe_state(revision, &self.state(revision))
    }

    pub(super) fn describe_state(&self, revision: &ClaimRevision, state: &State) -> JsonVal {
        let reported = state.proposal.is_none()
            && self.active.get(revision).is_some_and(|events| {
                events.iter().any(|&i| {
                    let event = &self.events[i];
                    match &event.governance {
                        None => event.outcome != Outcome::Revoked,
                        Some((_, action)) => matches!(action, Action::Report { .. }),
                    }
                })
            });
        state.json_with_reports(reported)
    }

    pub fn head(&self) -> [u8; 32] {
        self.events.last().map(|e| e.sha256).unwrap_or_default()
    }
    fn prepare(
        &self,
        revision: ClaimRevision,
        governance: Option<(Actor, Action)>,
        outcome: Outcome,
        witness: Witness,
    ) -> Result<(EvidenceEvent, Option<State>), String> {
        if !(1..=128).contains(&revision.occ_ids.len())
            || revision.occ_ids.windows(2).any(|w| w[0] >= w[1])
        {
            return Err("expected 1..=128 sorted occurrences".into());
        }
        if [&witness.note, &witness.artifact, &witness.verifier]
            .iter()
            .any(|v| v.len() > 4096)
            || revision
                .scope
                .bindings()
                .iter()
                .any(|v| v.value.len() > 4096)
            || governance.is_none() && revision.scope.legacy_text().len() > 4096
        {
            return Err("oversized witness".into());
        }
        let epoch = self.epoch() + 1;
        let state = if let Some((actor, action)) = &governance {
            let mut state = self.state(&revision);
            state.apply(epoch, actor, action)?;
            Some(state)
        } else {
            None
        };
        let mut event = EvidenceEvent {
            epoch,
            revision,
            governance,
            outcome,
            witness,
            previous: self.head(),
            sha256: [0; 32],
        };
        event.sha256 = hash256(JsonVal::Obj(event.payload()).to_json_string().as_bytes());
        Ok((event, state))
    }
    fn prepare_action(
        &self,
        revision: ClaimRevision,
        actor: Actor,
        action: Action,
    ) -> Result<(EvidenceEvent, Option<State>), String> {
        // Legacy masks are retrieval hints. Only State can authorize a premise.
        use Action::*;
        use Outcome::*;
        let mut w = Witness::default();
        let outcome = match &action {
            Propose { note, .. } => {
                w.note = note.clone();
                Inconclusive
            }
            Challenge { objection, .. } => {
                w.note = objection.clone();
                CounterexampleFound
            }
            AcceptWithNote { note, .. } => {
                w.note = note.clone();
                Inconclusive
            }
            WithdrawWithNote { note, .. } => {
                w.note = note.clone();
                Revoked
            }
            Accept { .. } => Inconclusive,
            Withdraw { .. } => Revoked,
            Report {
                outcome,
                note,
                artifact_sha256,
            } => {
                w.note = note.clone();
                if let Some(a) = artifact_sha256 {
                    w.artifact = hex_encode_32(a)
                }
                match outcome {
                    ReportOutcome::EnvFail => EnvFailureRetryable,
                    ReportOutcome::Inconclusive => Inconclusive,
                    ReportOutcome::CounterexampleCandidate => CounterexampleFound,
                }
            }
            Check {
                outcome,
                result_sha256,
                ..
            } => {
                w.artifact = hex_encode_32(result_sha256);
                w.verifier = actor.principal.clone();
                match outcome {
                    CheckOutcome::FormalPass => FormallyChecked,
                    CheckOutcome::Reproduced => ReproducedUnderScope,
                    CheckOutcome::CheckFailed | CheckOutcome::Refuted => CounterexampleFound,
                    CheckOutcome::EnvFail => EnvFailureRetryable,
                }
            }
        };
        self.prepare(revision, Some((actor, action)), outcome, w)
    }
    fn commit(&mut self, (e, state): (EvidenceEvent, Option<State>)) -> &EvidenceEvent {
        self.disk = None;
        self.resident.take();
        let i = self.events.len();
        for &id in &e.revision.occ_ids {
            self.by_occ.entry(id).or_default().push(i)
        }
        if let Some(state) = state {
            if state.refuted && e.revision.occ_ids.len() == 1 {
                self.refutations
                    .entry(e.revision.occ_ids[0])
                    .or_default()
                    .insert(e.revision.scope.clone());
            }
            self.states.insert(e.revision.clone(), state);
        }
        let active = self.active.entry(e.revision.clone()).or_default();
        if e.governance.is_none() && e.outcome == Outcome::Revoked {
            active.retain(|&j| self.events[j].governance.is_some());
        }
        active.push(i);
        self.events.push(e);
        &self.events[i]
    }
    /// Legacy records are observations, never checker receipts.
    pub fn record(
        &mut self,
        revision: ClaimRevision,
        outcome: Outcome,
        witness: Witness,
    ) -> Result<&EvidenceEvent, String> {
        let event = self.prepare(revision, None, outcome, witness)?;
        Ok(self.commit(event))
    }
    pub fn record_action(
        &mut self,
        revision: ClaimRevision,
        actor: Actor,
        action: Action,
    ) -> Result<&EvidenceEvent, String> {
        let event = self.prepare_action(revision, actor, action)?;
        Ok(self.commit(event))
    }
    fn replay(&mut self, line: &str) -> Result<(), String> {
        let row = parse_json(line)?;
        let legacy = match field(&row, "version")? {
            JsonVal::UInt(1) => true,
            JsonVal::UInt(3) => false,
            _ => return Err("unsupported ledger version".into()),
        };
        let rev = if legacy {
            &row
        } else {
            field(&row, "revision")?
        };
        let occurrences = super::array(rev, "occ_ids", 128)?
            .iter()
            .map(id)
            .collect::<Result<_, _>>()?;
        let scope = if legacy {
            Scope::legacy(string(rev, "scope")?)
        } else {
            Scope::parse(rev.get("scope"))?
        };
        let r = ClaimRevision::scoped(occurrences, scope)?;
        let next = if legacy {
            self.prepare(
                r,
                None,
                string(&row, "outcome")?.parse()?,
                Witness {
                    artifact: string(&row, "artifact")?.into(),
                    verifier: string(&row, "verifier")?.into(),
                    note: string(&row, "note")?.into(),
                },
            )?
        } else {
            self.prepare_action(
                r,
                Actor::parse(field(&row, "actor")?)?,
                Action::parse(field(&row, "event")?, true)?,
            )?
        };
        if next.0.json().to_json_string() != line {
            return Err(format!("invalid ledger chain at epoch {}", next.0.epoch));
        }
        self.commit(next);
        Ok(())
    }
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut ledger = Self::default();
        ledger.reload(path)?;
        Ok(ledger)
    }
    pub fn reload(&mut self, path: &Path) -> Result<(), String> {
        let _lock = StoreLockGuard::acquire(Some(path)).map_err(|e| e.to_string())?;
        self.reload_locked(path)
    }
    fn reload_locked(&mut self, path: &Path) -> Result<(), String> {
        if let Err(e) = self.refresh(path) {
            // Never leave a partially replayed snapshot available to readers.
            *self = Self::default();
            return Err(e);
        }
        Ok(())
    }
    fn refresh(&mut self, path: &Path) -> Result<(), String> {
        let sig = match fs::symlink_metadata(path) {
            Ok(m) => super::resident::Signature::new(&m)?,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                if self.disk.is_some() || !self.events.is_empty() {
                    *self = Self::default()
                }
                return Ok(());
            }
            Err(e) => return Err(e.to_string()),
        };
        let cached = self
            .disk
            .as_ref()
            .filter(|(p, _)| p == path)
            .map(|(_, s)| s);
        if cached == Some(&sig) {
            return Ok(());
        }
        let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
        // Reuse parsed events only if every previously verified byte is intact.
        let mut offset = 0;
        if let Some(prev) = cached.filter(|old| old.same_file(&sig) && old.len < sig.len) {
            let mut hash = crate::crypto::Hasher256::new();
            let mut buf = [0; 64 * 1024];
            let mut prefix = Read::by_ref(&mut file).take(prev.len);
            loop {
                let n = prefix.read(&mut buf).map_err(|e| e.to_string())?;
                if n == 0 {
                    break;
                }
                hash.update(&buf[..n]);
            }
            if hash.finalize() == self.prefix.clone().finalize() {
                offset = prev.len;
            } else {
                file.rewind().map_err(|e| e.to_string())?;
            }
        }
        if offset == 0 {
            *self = Self::default()
        }
        let mut reader = BufReader::new(file);
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader
                .by_ref()
                .take(128 * 1024)
                .read_line(&mut line)
                .map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            self.prefix.update(line.as_bytes());
            self.replay(
                line.strip_suffix('\n')
                    .ok_or("incomplete or oversized ledger line")?,
            )?;
        }
        self.disk = Some((path.to_owned(), sig));
        Ok(())
    }
    fn persist(
        &mut self,
        path: &Path,
        event: (EvidenceEvent, Option<State>),
    ) -> Result<EvidenceEvent, String> {
        let line = event.0.json().to_json_string() + "\n";
        let mut file = OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        file.write_all(line.as_bytes())
            .and_then(|_| file.sync_all())
            .map_err(|e| e.to_string())?;
        let sig = super::resident::Signature::new(&file.metadata().map_err(|e| e.to_string())?)?;
        self.prefix.update(line.as_bytes());
        let saved = self.commit(event).clone();
        self.disk = Some((path.to_owned(), sig));
        Ok(saved)
    }
    pub fn append(
        path: &Path,
        revision: ClaimRevision,
        outcome: Outcome,
        witness: Witness,
    ) -> Result<EvidenceEvent, String> {
        let _lock = StoreLockGuard::acquire(Some(path)).map_err(|e| e.to_string())?;
        let mut ledger = Self::default();
        ledger.reload_locked(path)?;
        let event = ledger.prepare(revision, None, outcome, witness)?;
        ledger.persist(path, event)
    }
    pub fn append_action(
        &mut self,
        path: &Path,
        revision: ClaimRevision,
        actor: Actor,
        action: Action,
        expected_head: Option<[u8; 32]>,
    ) -> Result<EvidenceEvent, String> {
        let _lock = StoreLockGuard::acquire(Some(path)).map_err(|e| e.to_string())?;
        self.reload_locked(path)?;
        if expected_head.is_some_and(|h| h != self.head()) {
            return Err("stale ledger snapshot".into());
        }
        let event = self.prepare_action(revision, actor, action)?;
        self.persist(path, event)
    }
    /// The dense order must match the shard's fact table. Bits across scopes
    /// are retrieval hints only. Eligibility always checks a full revision.
    pub fn project(&self, shard_digest: [u8; 32], ids: &[u64]) -> ResearchProjection {
        let dense: HashMap<_, _> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        self.projection(shard_digest, ids.len(), |id| dense.get(&id).copied())
    }

    fn projection(
        &self,
        shard_digest: [u8; 32],
        count: usize,
        dense: impl Fn(u64) -> Option<usize>,
    ) -> ResearchProjection {
        let mut epistemic_mask = vec![0u16; count];
        for rev in self.active.keys() {
            let mask = self.mask(rev);
            for &id in &rev.occ_ids {
                if let Some(i) = dense(id) {
                    epistemic_mask[i] |= mask
                }
            }
        }
        ResearchProjection {
            ledger_epoch: self.epoch(),
            shard_digest,
            epistemic_mask,
        }
    }
}

impl super::ResearchIndex {
    pub fn resident_projection<'a>(
        &self,
        ledger: &'a EvidenceLedger,
    ) -> std::borrow::Cow<'a, ResearchProjection> {
        let cached = ledger.resident.get_or_init(|| self.projection(ledger));
        if cached.shard_digest == self.shard_digest && cached.ledger_epoch == ledger.epoch() {
            std::borrow::Cow::Borrowed(cached)
        } else {
            std::borrow::Cow::Owned(self.projection(ledger))
        }
    }
    pub fn projection(&self, ledger: &EvidenceLedger) -> ResearchProjection {
        ledger.projection(self.shard_digest, self.locations.len(), |id| {
            self.locations.get(&id).map(|x| x.2)
        })
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResearchProjection {
    pub ledger_epoch: u64,
    pub shard_digest: [u8; 32],
    pub epistemic_mask: Vec<u16>,
}

/// Traceability, extraction, assumptions, dependency resolution, independent
/// evidence, task fit, obligation gain, discrimination, novelty, feasibility.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResearchFeatures10 {
    pub values: [u8; 10],
    pub observed: u16,
}
impl ResearchFeatures10 {
    pub fn set(&mut self, axis: usize, value: u8) {
        self.try_set(axis, value)
            .expect("invalid research feature axis")
    }
    pub fn try_set(&mut self, axis: usize, value: u8) -> Result<(), String> {
        *self
            .values
            .get_mut(axis)
            .ok_or("invalid research feature axis")? = value;
        self.observed |= 1 << axis;
        Ok(())
    }
    /// Missing axes contribute neither positive nor negative evidence.
    pub fn utility(&self) -> f64 {
        let mut sum = 0u32;
        let mut n = 0u32;
        for (i, &value) in self.values.iter().enumerate() {
            if self.observed & (1 << i) != 0 {
                sum += u32::from(value);
                n += 1
            }
        }
        if n == 0 {
            1.0
        } else {
            1.0 + f64::from(sum) / f64::from(n * 255)
        }
    }
}
