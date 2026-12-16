//! Source-preserving research ingestion, retrieval and evidence tracking.
pub mod cold_start;
pub mod ir;
pub mod ledger;
pub mod math_rel;
pub mod packer;
mod storage;
pub use ir::ResearchDocIR;
pub use ledger::{
    Action, Actor, CheckOutcome, ClaimRevision, EvidenceLedger, Outcome, ReportOutcome, Role,
    Scope, State,
};
pub use packer::{QueryOptions, ResearchMode};
pub use storage::{ingest, ResearchIndex};

use crate::crypto::Hasher256;

/// Parse a decimal or `0x`/`0X` hexadecimal occurrence ID without signs or separators.
pub fn parse_occ_id(id: &str) -> Option<u64> {
    let (digits, radix) = id
        .strip_prefix("0x")
        .or_else(|| id.strip_prefix("0X"))
        .map_or((id, 10), |hex| (hex, 16));
    if !digits.starts_with(|c: char| c.is_digit(radix)) {
        return None;
    }
    u64::from_str_radix(digits, radix).ok()
}

/// Length prefixes prevent ambiguous concatenation of variable-width fields.
fn digest(fields: &[&[u8]]) -> [u8; 32] {
    let mut h = Hasher256::new();
    for field in fields {
        h.update(&(field.len() as u64).to_le_bytes());
        h.update(field);
    }
    h.finalize()
}

fn short_hash(fields: &[&[u8]]) -> u64 {
    u64::from_le_bytes(digest(fields)[..8].try_into().unwrap())
}

pub mod compose;
pub mod frontier;
mod governance;
mod resident;
use crate::serve::JsonVal as J;
pub(crate) use resident::Resident;

fn field<'a>(v: &'a J, key: &str) -> Result<&'a J, String> {
    v.get(key).ok_or_else(|| format!("missing {key}"))
}
fn string<'a>(v: &'a J, key: &str) -> Result<&'a str, String> {
    field(v, key)?
        .as_str()
        .ok_or_else(|| format!("invalid {key}"))
}
fn closed(v: &J, keys: &[&str]) -> Result<(), String> {
    for key in v.as_obj().ok_or("expected object")?.keys() {
        if !keys.contains(&key.as_str()) {
            return Err(format!("unexpected {key}"));
        }
    }
    Ok(())
}
fn array<'a>(v: &'a J, key: &str, max: usize) -> Result<&'a [J], String> {
    match v.get(key) {
        None => Ok(&[]),
        Some(J::Arr(a)) if a.len() <= max => Ok(a),
        _ => Err(format!("invalid {key} (limit {max})")),
    }
}
fn id(v: &J) -> Result<u64, String> {
    match v {
        J::UInt(n) => Ok(*n),
        J::Str(s) => parse_occ_id(s).ok_or_else(|| "invalid ID".into()),
        _ => Err("invalid ID".into()),
    }
}
fn num(n: u64) -> J {
    J::Str(n.to_string())
}
fn ids(it: impl IntoIterator<Item = u64>) -> J {
    J::Arr(it.into_iter().map(num).collect())
}

use crate::{bpack::Tombstone, crypto::hex_encode_32, serve::obj};

/// A single immutable read of the graph, evidence and live overlay.
pub struct ResearchView<'a> {
    index: &'a ResearchIndex,
    ledger: &'a EvidenceLedger,
    scope: Scope,
    overlay: Option<&'a Tombstone>,
}
impl ResearchIndex {
    pub fn view<'a>(&'a self, ledger: &'a EvidenceLedger, scope: Scope) -> ResearchView<'a> {
        ResearchView {
            index: self,
            ledger,
            scope,
            overlay: None,
        }
    }
}
impl<'a> ResearchView<'a> {
    pub fn with_overlay(mut self, tomb: &'a Tombstone) -> Self {
        self.overlay = Some(tomb);
        self
    }
    pub fn dead(&self, id: u64) -> bool {
        self.index.locations.get(&id).is_none_or(|&(_, _, i)| {
            self.overlay
                .into_iter()
                .chain(self.index.tombstone.as_ref())
                .any(|t| t.is_dead(i as u32))
        })
    }
    fn state(&self, id: u64) -> ledger::State {
        self.ledger.state(&ClaimRevision {
            occ_ids: vec![id],
            scope: self.scope.clone(),
        })
    }
    fn premise(&self, id: u64) -> bool {
        !self.dead(id)
            && self
                .index
                .lookup(id)
                .is_some_and(|(_, o)| o.uncertainty_flags == 0)
            && self.state(id).proof_eligible()
            && !self.ledger.conflicting_refutation(id, &self.scope)
    }
    pub fn proof_eligible(&self, id: u64) -> bool {
        self.index
            .closure(id)
            .is_some_and(|chain| chain.into_iter().all(|n| self.supported(n, id)))
    }
    pub fn snapshot(&self) -> J {
        obj(vec![
            (
                "shard_sha256",
                J::Str(hex_encode_32(&self.index.shard_digest)),
            ),
            (
                "ledger_head_sha256",
                J::Str(hex_encode_32(&self.ledger.head())),
            ),
        ])
    }
    pub fn inspect_claim(&self, id: u64) -> Result<J, String> {
        let idx = self.index;
        let ledger = self.ledger;
        let (doc, o) = idx.lookup(id).ok_or("unknown occurrence")?;
        let deps = idx
            .dependencies(id)
            .iter()
            .map(|e| {
                obj(vec![
                    ("kind", J::Str(format!("{:?}", e.kind))),
                    ("to_occ", J::Str(e.to_occ.to_string())),
                ])
            })
            .collect();
        let eligible = self.proof_eligible(id);
        let J::Obj(mut state) = self.state(id).json() else {
            unreachable!()
        };
        state.insert("proof_eligible".into(), J::Bool(eligible));
        Ok(obj(vec![
            ("snapshot", self.snapshot()),
            ("state", J::Obj(state)),
            ("scope", self.scope.json()),
            ("tombstoned", J::Bool(self.dead(id))),
            ("proof_eligible", J::Bool(eligible)),
            ("doc_id", J::Str(doc.doc_id.clone())),
            ("occ_id", J::Str(id.to_string())),
            ("source_sha256", J::Str(hex_encode_32(&doc.source_sha256))),
            (
                "extracted_sha256",
                J::Str(hex_encode_32(&doc.extracted_sha256)),
            ),
            ("extractor_id", J::Str(doc.extractor_id.clone())),
            ("structure_version", J::UInt(doc.structure_version.into())),
            (
                "scope_path",
                J::Arr(o.scope_path.iter().cloned().map(J::Str).collect()),
            ),
            ("role", J::Str(format!("{:?}", o.role))),
            ("text", J::Str(doc.raw(o).to_owned())),
            (
                "byte_span",
                J::Arr(vec![
                    J::UInt(o.byte_span.0.into()),
                    J::UInt(o.byte_span.1.into()),
                ]),
            ),
            ("uncertainty_flags", J::UInt(o.uncertainty_flags.into())),
            ("dependencies", J::Arr(deps)),
            ("ledger_epoch", J::UInt(ledger.epoch())),
            (
                "events",
                J::Arr(ledger.for_occ(id).map(|e| e.json()).collect()),
            ),
        ]))
    }

    fn supported(&self, id: u64, root: u64) -> bool {
        let Some((_, o)) = self.index.lookup(id) else {
            return false;
        };
        if id != root && o.is_hypothesis() {
            let state = self.state(id);
            return !self.dead(id)
                && o.uncertainty_flags == 0
                && state.pending.is_empty()
                && (!state.require_review || state.reviewed)
                && !state.refuted
                && !self.ledger.conflicting_refutation(id, &self.scope);
        }
        self.premise(id)
    }
}

impl ResearchView<'_> {
    pub fn inspect_revision(&self, values: &[u64]) -> Result<J, String> {
        let revision = ClaimRevision::scoped(values.to_vec(), self.scope.clone())?;
        if revision.occ_ids.len() == 1 {
            return self.inspect_claim(revision.occ_ids[0]);
        }
        let occurrences = revision
            .occ_ids
            .iter()
            .map(|&n| self.inspect_claim(n))
            .collect::<Result<_, _>>()?;
        let events = self
            .ledger
            .for_occ(revision.occ_ids[0])
            .filter(|e| e.revision == revision)
            .map(|e| e.json())
            .collect();
        Ok(obj(vec![
            ("snapshot", self.snapshot()),
            ("state", self.ledger.state(&revision).json()),
            ("occurrences", J::Arr(occurrences)),
            ("events", J::Arr(events)),
        ]))
    }
}
