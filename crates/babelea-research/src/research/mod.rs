//! Source-preserving research ingestion, retrieval and evidence tracking.
pub mod cold_start;
pub mod ir;
mod lean;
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
mod context;
pub use context::research_diff;
pub mod frontier;
mod governance;
mod resident;
use crate::json::JsonVal as J;
pub use resident::Resident;

use babelea_core::json::{field, string};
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

use crate::{bpack::Tombstone, crypto::hex_encode_32, json::obj};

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
        self.revision_state(&ClaimRevision {
            occ_ids: vec![id],
            scope: self.scope.clone(),
        })
        .0
    }
    fn premise(&self, id: u64) -> bool {
        self.supported(id, false)
    }
    pub fn proof_eligible(&self, id: u64) -> bool {
        self.state(id).proof_eligible() && self.roots_supported(&[id])
    }
    fn roots_supported(&self, roots: &[u64]) -> bool {
        self.check_prerequisites(roots).is_ok()
    }

    // A joint receipt covers its roots, but never waives a challenge or
    // substitutes for proof of an independent mandatory claim.
    fn check_prerequisites(&self, roots: &[u64]) -> Result<(), &'static str> {
        let mut nodes = std::collections::BTreeSet::new();
        for &root in roots {
            nodes.extend(self.index.checked_closure(root)?);
        }
        if nodes.iter().any(|&n| self.dead(n)) {
            return Err("tombstoned");
        }
        if nodes.iter().any(|&n| {
            self.index
                .lookup(n)
                .is_some_and(|(_, o)| o.uncertainty_flags != 0)
        }) {
            return Err("uncertain_occurrence");
        }
        if nodes.iter().any(|&n| self.vacuous(n)) {
            return Err("vacuous_premises");
        }
        for n in nodes {
            let covered =
                roots.contains(&n) || self.index.lookup(n).is_some_and(|(_, o)| o.is_hypothesis());
            if !self.evidence_supported(n, covered) {
                return Err("unsupported_prerequisites");
            }
        }
        Ok(())
    }

    /// Gate a graph revision against current evidence. An audited reproduction
    /// may release the root without making it usable as a formal premise.
    pub fn gate(
        &self,
        revision: &ClaimRevision,
        expected_context: Option<[u8; 32]>,
        subject: Option<[u8; 32]>,
        plan: Option<[u8; 32]>,
    ) -> J {
        let support = self.check_prerequisites(&revision.occ_ids);
        let context = self.index.context_sha256(revision).filter(|digest| {
            self.scope == revision.scope
                && support != Err("tombstoned")
                && expected_context.is_none_or(|expected| expected == *digest)
        });
        let mut verdict = self.ledger.gate(revision, context, subject, plan);
        if let Err(reason) = support {
            // Keep more specific ledger diagnostics (e.g. an open challenge
            // on the root itself) when a receipt would already fail.
            if reason != "unsupported_prerequisites" || verdict.get("ok") == Some(&J::Bool(true)) {
                if let J::Obj(fields) = &mut verdict {
                    fields.insert("ok".into(), J::Bool(false));
                    fields.insert("reason".into(), J::Str(reason.into()));
                }
            }
        }
        verdict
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
        let revision = ClaimRevision::scoped(vec![id], self.scope.clone())?;
        let state = self.inspect_state(&revision);
        let core = self.vacuous_core(id);
        let eligible = state.get("proof_eligible").unwrap().clone();
        Ok(obj(vec![
            ("snapshot", self.snapshot()),
            ("state", state),
            ("scope", self.scope.json()),
            ("tombstoned", J::Bool(self.dead(id))),
            ("proof_eligible", eligible),
            ("vacuous", J::Bool(!core.is_empty())),
            ("vacuous_core", ids(core)),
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

    fn supported(&self, id: u64, covered: bool) -> bool {
        !self.dead(id)
            && !self.vacuous(id)
            && self
                .index
                .lookup(id)
                .is_some_and(|(_, o)| o.uncertainty_flags == 0)
            && self.evidence_supported(id, covered)
    }

    fn evidence_supported(&self, id: u64, covered: bool) -> bool {
        let state = self.state(id);
        state.pending.is_empty()
            && (!state.require_review || state.reviewed)
            && !state.refuted
            && (covered || state.proof_eligible())
            && !self.ledger.conflicting_refutation(id, &self.scope)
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
            ("state", self.inspect_state(&revision)),
            ("occurrences", J::Arr(occurrences)),
            ("events", J::Arr(events)),
        ]))
    }
}
