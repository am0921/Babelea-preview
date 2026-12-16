//! SHA-256 chained, canonical JSON Lines. An epoch is a record count.
//! Integrity checks detect corruption, not rollback by a trusted writer.
use crate::overlay::StoreLockGuard;
use crate::serve::bproof::{hash256, hex_encode_32};
use crate::serve::{parse_json, JsonVal};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::Path;
use std::str::FromStr;

#[derive(Debug, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ClaimRevision {
    pub occ_ids: Vec<u64>,
    pub scope: String,
}
impl ClaimRevision {
    pub fn new(mut occ_ids: Vec<u64>, scope: impl Into<String>) -> Self {
        occ_ids.sort_unstable();
        occ_ids.dedup();
        Self {
            occ_ids,
            scope: scope.into(),
        }
    }
    pub fn revision_id(&self) -> [u8; 32] {
        let ids: Vec<_> = self
            .occ_ids
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        super::digest(&[b"claim-v1", &ids, self.scope.as_bytes()])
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
    pub revision: ClaimRevision,
    pub outcome: Outcome,
    pub witness: Witness,
    pub previous: [u8; 32],
    pub sha256: [u8; 32],
}
impl EvidenceEvent {
    fn payload(&self) -> BTreeMap<String, JsonVal> {
        use JsonVal::*;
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
            ("scope".into(), Str(self.revision.scope.clone())),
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
    active: BTreeMap<ClaimRevision, Vec<usize>>,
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
    pub fn current(&self, id: u64) -> impl Iterator<Item = &EvidenceEvent> {
        self.for_occ(id).filter(|e| {
            self.active[&e.revision]
                .binary_search(&((e.epoch - 1) as usize))
                .is_ok()
        })
    }
    pub fn mask(&self, r: &ClaimRevision) -> u16 {
        let bits = self
            .active
            .get(r)
            .into_iter()
            .flatten()
            .fold(0, |m, &i| m | self.events[i].outcome as u16);
        if bits & Outcome::CounterexampleFound as u16 != 0
            && bits & (Outcome::FormallyChecked as u16 | Outcome::ReproducedUnderScope as u16) != 0
        {
            bits | CONFLICT
        } else {
            bits
        }
    }
    pub fn record(
        &mut self,
        revision: ClaimRevision,
        outcome: Outcome,
        witness: Witness,
    ) -> Result<&EvidenceEvent, String> {
        if revision.occ_ids.is_empty() || revision.occ_ids.windows(2).any(|w| w[0] >= w[1]) {
            return Err("expected a nonempty sorted set of occurrences".into());
        }
        let mut e = EvidenceEvent {
            epoch: self.epoch() + 1,
            previous: self.events.last().map(|e| e.sha256).unwrap_or_default(),
            revision,
            outcome,
            witness,
            sha256: [0; 32],
        };
        e.sha256 = hash256(JsonVal::Obj(e.payload()).to_json_string().as_bytes());
        self.resident.take();
        let i = self.events.len();
        for &id in &e.revision.occ_ids {
            self.by_occ.entry(id).or_default().push(i)
        }
        let active = self.active.entry(e.revision.clone()).or_default();
        // Revocation invalidates earlier evidence only for this exact revision.
        if outcome == Outcome::Revoked {
            active.clear()
        }
        active.push(i);
        self.events.push(e);
        Ok(&self.events[i])
    }
    pub fn open(path: &Path) -> Result<Self, String> {
        let raw = match fs::read_to_string(path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
        };
        if !raw.is_empty() && !raw.ends_with('\n') {
            return Err("incomplete evidence ledger".into());
        }
        let mut ledger = Self::default();
        for line in raw.split_terminator('\n') {
            let row = parse_json(line)?;
            let string = |k: &str| {
                row.get(k)
                    .and_then(JsonVal::as_str)
                    .ok_or_else(|| format!("missing {k} in ledger"))
            };
            let ids = row
                .get("occ_ids")
                .and_then(JsonVal::as_arr)
                .ok_or("missing occurrence IDs")?
                .iter()
                .map(|x| x.as_u64().ok_or("invalid occurrence ID"))
                .collect::<Result<Vec<_>, _>>()?;
            let rev = ClaimRevision::new(ids, string("scope")?);
            let witness = Witness {
                artifact: string("artifact")?.into(),
                verifier: string("verifier")?.into(),
                note: string("note")?.into(),
            };
            let e = ledger.record(rev, string("outcome")?.parse()?, witness)?;
            if e.json().to_json_string() != line {
                return Err(format!("invalid ledger chain at epoch {}", e.epoch));
            }
        }
        Ok(ledger)
    }
    /// Re-read the tail under the same interprocess lock as the append.
    pub fn append(
        path: &Path,
        revision: ClaimRevision,
        outcome: Outcome,
        witness: Witness,
    ) -> Result<EvidenceEvent, String> {
        let _lock = StoreLockGuard::acquire(Some(path)).map_err(|e| e.to_string())?;
        let mut ledger = Self::open(path)?;
        let event = ledger.record(revision, outcome, witness)?;
        let line = event.json().to_json_string() + "\n";
        let mut file = OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        file.write_all(line.as_bytes())
            .and_then(|_| file.sync_all())
            .map_err(|e| e.to_string())?;
        Ok(event.clone())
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
        self.values[axis] = value;
        self.observed |= 1 << axis;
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
