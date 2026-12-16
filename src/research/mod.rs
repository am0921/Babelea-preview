//! Source-preserving research ingestion, retrieval and evidence tracking.
pub mod cold_start;
pub mod ir;
pub mod ledger;
pub mod math_rel;
pub mod packer;
mod storage;
pub use ir::ResearchDocIR;
pub use ledger::{ClaimRevision, EvidenceLedger, Outcome};
pub use packer::{QueryOptions, ResearchMode};
pub use storage::{ingest, ResearchIndex};

use crate::serve::bproof::Hasher256;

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
