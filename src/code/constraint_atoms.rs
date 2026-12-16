//! Phase 7A (#25): `TAG_CONSTRAINT_ATOMS = 18` — 24-byte fixed-width
//! [`TypedConstraintAtom`] wire format, K-way compaction merge remapper, and
//! deterministic zero-LLM SI/binary-unit + Allen temporal interval compiler.
//!
//! Layout (`#[repr(C)]`, 24 bytes exact, little-endian wire encoding):
//! - `dense_id: u32`       (offset 0..4)
//! - `subj_hash32: u32`    (offset 4..8)
//! - `prop_id: u16`        (offset 8..10)
//! - `op_and_unit: u16`    (offset 10..12)
//! - `val_lo: f32`         (offset 12..16)
//! - `val_hi: f32`         (offset 16..20)
//! - `valid_from_day: i16` (offset 20..22)
//! - `valid_to_day: i16`   (offset 22..24)

use crate::fact::fnv1a;
use crate::ingest::parse_validity_clause;
use crate::resolve::days_from_civil;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;

/// `.bpack` section directory tag for 24-byte [`TypedConstraintAtom`] arrays.
pub const TAG_CONSTRAINT_ATOMS: u32 = 18;

/// Fixed wire size in bytes of a single [`TypedConstraintAtom`].
pub const CONSTRAINT_ATOM_BYTES: usize = 24;

/// Unbounded start sentinel (`-∞`) for `valid_from_day`.
pub const VALID_DAY_MIN: i16 = i16::MIN;

/// Unbounded end sentinel (`+∞`) for `valid_to_day`.
pub const VALID_DAY_MAX: i16 = i16::MAX;

/// Mask for `ConstraintOp` in `op_and_unit` (bits `0..=3`).
pub const OP_MASK: u16 = 0x000F;

/// Shift for `UnitDimension` in `op_and_unit` (bits `4..=7`).
pub const UNIT_SHIFT: u16 = 4;

/// Mask for shifted `UnitDimension` in `op_and_unit`.
pub const UNIT_MASK: u16 = 0x00F0;

/// Attribute is single-valued / functional over any overlapping temporal window.
pub const OP_FLAG_SINGLE_VALUED: u16 = 1 << 8;

/// Lower bound `val_lo` is strict (`>` rather than `>=`).
pub const OP_FLAG_STRICT_LO: u16 = 1 << 9;

/// Upper bound `val_hi` is strict (`<` / `未満` rather than `<=` / `以下`).
pub const OP_FLAG_STRICT_HI: u16 = 1 << 10;

const KNOWN_FLAGS_MASK: u16 = OP_FLAG_SINGLE_VALUED | OP_FLAG_STRICT_LO | OP_FLAG_STRICT_HI;

/// Mask clearing IEEE-754 exponent MSB so 30-bit variable hashes embedded in
/// `DiffLe`'s `val_lo` bits are always finite non-NaN floats.
pub const SAFE_HASH30_MASK: u32 = 0x3FFF_FFFF;

/// Relational operator encoded in bits `0..=3` of `op_and_unit`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ConstraintOp {
    /// Exact equality (`x == v`, stored as `[v, v]`).
    Eq = 0,
    /// Upper bound (`x <= hi` or `x < hi` with [`OP_FLAG_STRICT_HI`]).
    Le = 1,
    /// Lower bound (`x >= lo` or `x > lo` with [`OP_FLAG_STRICT_LO`]).
    Ge = 2,
    /// Closed/half-open interval (`lo <= x <= hi`).
    Between = 3,
    /// Point disequality (`x != v`, stored as `val_lo = val_hi = v`).
    Ne = 4,
    /// Difference-logic upper bound (`x_u - x_v <= val_hi`).
    DiffLe = 5,
}

impl ConstraintOp {
    pub fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Eq),
            1 => Some(Self::Le),
            2 => Some(Self::Ge),
            3 => Some(Self::Between),
            4 => Some(Self::Ne),
            5 => Some(Self::DiffLe),
            _ => None,
        }
    }
}

/// Canonical SI / binary base dimension encoded in bits `4..=7` of `op_and_unit`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum UnitDimension {
    /// Pure scalar / count without physical dimension.
    Dimensionless = 0,
    /// Pressure normalized to Pascals (`Pa`).
    PressurePa = 1,
    /// Duration normalized to seconds (`s`).
    DurationSec = 2,
    /// Information size normalized to bytes (`B`).
    Bytes = 3,
    /// Ratio normalized to percentage points (`%`, where `100% == 100.0`).
    RatioPct = 4,
    /// Thermodynamic temperature normalized to Kelvin (`K`).
    TempKelvin = 5,
    /// Monetary amount normalized to minor currency units (`cents`).
    CurrencyCent = 6,
}

impl UnitDimension {
    pub fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Dimensionless),
            1 => Some(Self::PressurePa),
            2 => Some(Self::DurationSec),
            3 => Some(Self::Bytes),
            4 => Some(Self::RatioPct),
            5 => Some(Self::TempKelvin),
            6 => Some(Self::CurrencyCent),
            _ => None,
        }
    }
}

/// Wire-format decoding error for `TAG_CONSTRAINT_ATOMS = 18`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AtomCodecError {
    UnalignedLength { byte_len: usize },
    InvalidOperator { raw: u8 },
    InvalidUnit { raw: u8 },
    UnknownFlags { raw: u16 },
    NanValue { dense_id: u32 },
    InvertedTemporalWindow { dense_id: u32, from: i16, to: i16 },
}

impl fmt::Display for AtomCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnalignedLength { byte_len } => write!(
                f,
                "TAG_CONSTRAINT_ATOMS section length {byte_len} is not a multiple of 24"
            ),
            Self::InvalidOperator { raw } => {
                write!(f, "invalid ConstraintOp discriminant: {raw}")
            }
            Self::InvalidUnit { raw } => write!(f, "invalid UnitDimension discriminant: {raw}"),
            Self::UnknownFlags { raw } => {
                write!(f, "unknown op_and_unit flag bits: 0x{raw:04x}")
            }
            Self::NanValue { dense_id } => {
                write!(f, "NaN bound in TypedConstraintAtom dense_id={dense_id}")
            }
            Self::InvertedTemporalWindow { dense_id, from, to } => write!(
                f,
                "inverted temporal window [{from}, {to}] in dense_id={dense_id}"
            ),
        }
    }
}

impl std::error::Error for AtomCodecError {}

/// Pack `(op, unit, flags)` into the 16-bit `op_and_unit` field.
#[inline]
pub const fn pack_op_and_unit(op: ConstraintOp, unit: UnitDimension, flags: u16) -> u16 {
    (op as u16) | ((unit as u16) << UNIT_SHIFT) | (flags & KNOWN_FLAGS_MASK)
}

/// Unpack `op_and_unit` into `(ConstraintOp, UnitDimension, flags)`, rejecting unknown discriminants.
#[inline]
pub fn unpack_op_and_unit(raw: u16) -> Result<(ConstraintOp, UnitDimension, u16), AtomCodecError> {
    let op_raw = (raw & OP_MASK) as u8;
    let unit_raw = ((raw & UNIT_MASK) >> UNIT_SHIFT) as u8;
    let unknown = raw & !(OP_MASK | UNIT_MASK | KNOWN_FLAGS_MASK);
    if unknown != 0 {
        return Err(AtomCodecError::UnknownFlags { raw });
    }
    let op = ConstraintOp::from_u8(op_raw).ok_or(AtomCodecError::InvalidOperator { raw: op_raw })?;
    let unit =
        UnitDimension::from_u8(unit_raw).ok_or(AtomCodecError::InvalidUnit { raw: unit_raw })?;
    Ok((op, unit, raw & KNOWN_FLAGS_MASK))
}

/// Fixed 24-byte compiled numeric/temporal constraint atom stored in `TAG_CONSTRAINT_ATOMS = 18`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TypedConstraintAtom {
    pub dense_id: u32,
    pub subj_hash32: u32,
    pub prop_id: u16,
    pub op_and_unit: u16,
    pub val_lo: f32,
    pub val_hi: f32,
    pub valid_from_day: i16,
    pub valid_to_day: i16,
}

const _: () = assert!(core::mem::size_of::<TypedConstraintAtom>() == CONSTRAINT_ATOM_BYTES);
const _: () = assert!(core::mem::align_of::<TypedConstraintAtom>() == 4);

impl TypedConstraintAtom {
    /// Construct a single-valued functional constraint atom.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dense_id: u32,
        subj_hash32: u32,
        prop_id: u16,
        op: ConstraintOp,
        unit: UnitDimension,
        val_lo: f32,
        val_hi: f32,
        valid_from_day: i16,
        valid_to_day: i16,
    ) -> Self {
        Self::with_flags(
            dense_id,
            subj_hash32,
            prop_id,
            op,
            unit,
            OP_FLAG_SINGLE_VALUED,
            val_lo,
            val_hi,
            valid_from_day,
            valid_to_day,
        )
    }

    /// Construct a constraint atom with explicit `OP_FLAG_*` bits.
    #[allow(clippy::too_many_arguments)]
    pub fn with_flags(
        dense_id: u32,
        subj_hash32: u32,
        prop_id: u16,
        op: ConstraintOp,
        unit: UnitDimension,
        flags: u16,
        val_lo: f32,
        val_hi: f32,
        valid_from_day: i16,
        valid_to_day: i16,
    ) -> Self {
        let (from, to) = if valid_from_day <= valid_to_day {
            (valid_from_day, valid_to_day)
        } else {
            (valid_to_day, valid_from_day)
        };
        Self {
            dense_id,
            subj_hash32,
            prop_id,
            op_and_unit: pack_op_and_unit(op, unit, flags),
            val_lo,
            val_hi,
            valid_from_day: from,
            valid_to_day: to,
        }
    }

    /// Construct a `DiffLe` ($x_u - x_v \le c$) atom embedding the 30-bit safe RHS
    /// variable hash inside `val_lo` and the maximum difference $c$ in `val_hi`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_diff_le(
        dense_id: u32,
        var_u_hash32: u32,
        var_v_hash32: u32,
        prop_id: u16,
        unit: UnitDimension,
        max_diff: f32,
        valid_from_day: i16,
        valid_to_day: i16,
    ) -> Self {
        let safe_u = var_u_hash32 & SAFE_HASH30_MASK;
        let safe_v = var_v_hash32 & SAFE_HASH30_MASK;
        Self::with_flags(
            dense_id,
            safe_u,
            prop_id,
            ConstraintOp::DiffLe,
            unit,
            OP_FLAG_SINGLE_VALUED,
            f32::from_bits(safe_v),
            max_diff,
            valid_from_day,
            valid_to_day,
        )
    }

    /// Extract the operator encoded in `op_and_unit`.
    #[inline]
    pub fn op(&self) -> ConstraintOp {
        ConstraintOp::from_u8((self.op_and_unit & OP_MASK) as u8).unwrap_or(ConstraintOp::Eq)
    }

    /// Extract the unit dimension encoded in `op_and_unit`.
    #[inline]
    pub fn unit(&self) -> UnitDimension {
        UnitDimension::from_u8(((self.op_and_unit & UNIT_MASK) >> UNIT_SHIFT) as u8)
            .unwrap_or(UnitDimension::Dimensionless)
    }

    /// Extract the `OP_FLAG_*` bits.
    #[inline]
    pub fn flags(&self) -> u16 {
        self.op_and_unit & KNOWN_FLAGS_MASK
    }

    #[inline]
    pub fn is_single_valued(&self) -> bool {
        (self.op_and_unit & OP_FLAG_SINGLE_VALUED) != 0
    }

    #[inline]
    pub fn is_strict_lo(&self) -> bool {
        (self.op_and_unit & OP_FLAG_STRICT_LO) != 0
    }

    #[inline]
    pub fn is_strict_hi(&self) -> bool {
        (self.op_and_unit & OP_FLAG_STRICT_HI) != 0
    }

    /// For `ConstraintOp::DiffLe`, recover the embedded RHS variable hash $v$ in $x_u - x_v \le c$.
    #[inline]
    pub fn diff_rhs_var_hash32(&self) -> Option<u32> {
        if self.op() == ConstraintOp::DiffLe {
            Some(self.val_lo.to_bits() & SAFE_HASH30_MASK)
        } else {
            None
        }
    }

    /// Allen temporal overlap test (`max(from1, from2) <= min(to1, to2)`).
    #[inline]
    pub fn temporally_overlaps(&self, other: &Self) -> bool {
        self.valid_from_day.max(other.valid_from_day) <= self.valid_to_day.min(other.valid_to_day)
    }

    /// Encode this atom into its canonical 24-byte little-endian representation.
    #[inline]
    pub fn to_le_bytes(&self) -> [u8; CONSTRAINT_ATOM_BYTES] {
        let mut out = [0u8; CONSTRAINT_ATOM_BYTES];
        out[0..4].copy_from_slice(&self.dense_id.to_le_bytes());
        out[4..8].copy_from_slice(&self.subj_hash32.to_le_bytes());
        out[8..10].copy_from_slice(&self.prop_id.to_le_bytes());
        out[10..12].copy_from_slice(&self.op_and_unit.to_le_bytes());
        out[12..16].copy_from_slice(&self.val_lo.to_le_bytes());
        out[16..20].copy_from_slice(&self.val_hi.to_le_bytes());
        out[20..22].copy_from_slice(&self.valid_from_day.to_le_bytes());
        out[22..24].copy_from_slice(&self.valid_to_day.to_le_bytes());
        out
    }

    /// Decode and validate a single 24-byte little-endian atom record.
    pub fn from_le_bytes(buf: [u8; CONSTRAINT_ATOM_BYTES]) -> Result<Self, AtomCodecError> {
        let dense_id = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let subj_hash32 = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let prop_id = u16::from_le_bytes([buf[8], buf[9]]);
        let op_and_unit = u16::from_le_bytes([buf[10], buf[11]]);
        let (op, _unit, _flags) = unpack_op_and_unit(op_and_unit)?;
        let val_lo = f32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        let val_hi = f32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
        if (op != ConstraintOp::DiffLe && val_lo.is_nan()) || val_hi.is_nan() {
            return Err(AtomCodecError::NanValue { dense_id });
        }
        let valid_from_day = i16::from_le_bytes([buf[20], buf[21]]);
        let valid_to_day = i16::from_le_bytes([buf[22], buf[23]]);
        if valid_from_day > valid_to_day {
            return Err(AtomCodecError::InvertedTemporalWindow {
                dense_id,
                from: valid_from_day,
                to: valid_to_day,
            });
        }
        Ok(Self {
            dense_id,
            subj_hash32,
            prop_id,
            op_and_unit,
            val_lo,
            val_hi,
            valid_from_day,
            valid_to_day,
        })
    }
}

/// Serialize a slice of [`TypedConstraintAtom`]s into a `TAG_CONSTRAINT_ATOMS = 18` binary payload.
pub fn encode_constraint_atoms_section(atoms: &[TypedConstraintAtom]) -> Vec<u8> {
    let mut out = Vec::with_capacity(atoms.len() * CONSTRAINT_ATOM_BYTES);
    for atom in atoms {
        out.extend_from_slice(&atom.to_le_bytes());
    }
    out
}

/// Deserialize a `TAG_CONSTRAINT_ATOMS = 18` binary payload back into validated [`TypedConstraintAtom`]s.
pub fn decode_constraint_atoms_section(
    bytes: &[u8],
) -> Result<Vec<TypedConstraintAtom>, AtomCodecError> {
    if bytes.len() % CONSTRAINT_ATOM_BYTES != 0 {
        return Err(AtomCodecError::UnalignedLength {
            byte_len: bytes.len(),
        });
    }
    let count = bytes.len() / CONSTRAINT_ATOM_BYTES;
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(CONSTRAINT_ATOM_BYTES) {
        let mut arr = [0u8; CONSTRAINT_ATOM_BYTES];
        arr.copy_from_slice(chunk);
        out.push(TypedConstraintAtom::from_le_bytes(arr)?);
    }
    Ok(out)
}

#[derive(Clone, Copy)]
struct HeapCursor {
    atom: TypedConstraintAtom,
    shard_idx: usize,
    next_idx: usize,
}

impl PartialEq for HeapCursor {
    fn eq(&self, other: &Self) -> bool {
        self.sort_key() == other.sort_key()
    }
}

impl Eq for HeapCursor {}

impl HeapCursor {
    #[inline]
    fn sort_key(&self) -> (u32, u32, u16, i16, i16, usize) {
        (
            self.atom.dense_id,
            self.atom.subj_hash32,
            self.atom.prop_id,
            self.atom.valid_from_day,
            self.atom.valid_to_day,
            self.shard_idx,
        )
    }
}

impl PartialOrd for HeapCursor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapCursor {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse order so BinaryHeap pops the smallest `dense_id` first.
        other.sort_key().cmp(&self.sort_key())
    }
}

fn advance_shard_cursor(
    atoms: &[TypedConstraintAtom],
    remap: &[Option<u32>],
    start_idx: usize,
) -> Option<(TypedConstraintAtom, usize)> {
    let mut idx = start_idx;
    while idx < atoms.len() {
        let mut atom = atoms[idx];
        idx += 1;
        if let Some(Some(new_dense_id)) = remap.get(atom.dense_id as usize).copied() {
            atom.dense_id = new_dense_id;
            return Some((atom, idx));
        }
    }
    None
}

/// K-way merge and `dense_id` remap for `.bpack` compaction of `TAG_CONSTRAINT_ATOMS = 18` sections.
///
/// Each shard supplies `(atoms, dense_id_remap)` where `dense_id_remap[old_dense_id]` yields
/// `Some(new_dense_id)` for live facts and `None` for tombstoned/superseded facts.
/// When input shards are ordered by remapped `dense_id`, the min-heap streams in $O(N \log K)$;
/// out-of-order remaps are finalized into strict `(dense_id, subj_hash32, prop_id)` order.
pub fn merge_remap_constraint_atoms(
    shards: &[(&[TypedConstraintAtom], &[Option<u32>])],
) -> Vec<TypedConstraintAtom> {
    let total_upper: usize = shards.iter().map(|(a, _)| a.len()).sum();
    let mut out: Vec<TypedConstraintAtom> = Vec::with_capacity(total_upper);
    let mut heap = BinaryHeap::with_capacity(shards.len());

    for (shard_idx, &(atoms, remap)) in shards.iter().enumerate() {
        if let Some((atom, next_idx)) = advance_shard_cursor(atoms, remap, 0) {
            heap.push(HeapCursor {
                atom,
                shard_idx,
                next_idx,
            });
        }
    }

    let mut strictly_sorted = true;
    while let Some(cur) = heap.pop() {
        if let Some(prev) = out.last() {
            if (cur.atom.dense_id, cur.atom.subj_hash32, cur.atom.prop_id)
                < (prev.dense_id, prev.subj_hash32, prev.prop_id)
            {
                strictly_sorted = false;
            }
        }
        out.push(cur.atom);
        let (atoms, remap) = shards[cur.shard_idx];
        if let Some((next_atom, next_idx)) = advance_shard_cursor(atoms, remap, cur.next_idx) {
            heap.push(HeapCursor {
                atom: next_atom,
                shard_idx: cur.shard_idx,
                next_idx,
            });
        }
    }

    if !strictly_sorted {
        out.sort_by(|a, b| {
            (
                a.dense_id,
                a.subj_hash32,
                a.prop_id,
                a.valid_from_day,
                a.valid_to_day,
            )
                .cmp(&(
                    b.dense_id,
                    b.subj_hash32,
                    b.prop_id,
                    b.valid_from_day,
                    b.valid_to_day,
                ))
        });
    }
    out
}

// ============================================================================
// Deterministic Zero-LLM Text-to-Atom Compiler (SI/Binary Units + Allen Dates)
// ============================================================================

/// Canonicalize an identifier / entity name by trimming articles/particles, collapsing
/// separators (`_`, `-`, `.`, whitespace) to single `_`, and lowercasing ASCII.
pub fn canonicalize_key(raw: &str) -> String {
    let mut s = raw.trim();
    for prefix in [
        "the ", "The ", "a ", "A ", "an ", "An ", "spec ", "Spec ", "parameter ", "Parameter ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim();
        }
    }
    for suffix in [" is", " are", " must be", " shall be", " should be", " ==", " ="] {
        if let Some(rest) = s.strip_suffix(suffix) {
            s = rest.trim();
        }
    }
    s = s.trim_matches(|c: char| {
        c.is_whitespace() || matches!(c, ':' | ';' | ',' | '"' | '\'' | '`' | '(' | ')')
    });
    for jp_particle in ["は", "が", "を", "の"] {
        if let Some(rest) = s.strip_suffix(jp_particle) {
            if !rest.trim().is_empty() {
                s = rest.trim();
            }
        }
    }

    let mut norm = String::with_capacity(s.len());
    let mut prev_sep = false;
    for ch in s.chars() {
        if ch.is_whitespace() || matches!(ch, '_' | '-' | '/') {
            if !norm.is_empty() && !prev_sep {
                norm.push('_');
                prev_sep = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                norm.push(lc);
            }
            prev_sep = false;
        }
    }
    while norm.ends_with('_') {
        norm.pop();
    }
    norm
}

/// Deterministic 32-bit subject hash (masked to 30 bits for safe `DiffLe` interoperability).
pub fn canonical_subject_hash32(subject: &str) -> u32 {
    let key = canonicalize_key(subject);
    let h = fnv1a(key.as_bytes());
    let folded = ((h >> 32) as u32) ^ (h as u32);
    let safe = folded & SAFE_HASH30_MASK;
    if safe == 0 { 1 } else { safe }
}

/// Deterministic 16-bit property identifier (`0` reserved for direct scalar subject without sub-property).
pub fn canonical_prop_id(property: &str) -> u16 {
    let key = canonicalize_key(property);
    if key.is_empty() || key == "value" || key == "val" || key == "値" {
        return 0;
    }
    let h = fnv1a(key.as_bytes());
    let folded = ((h >> 16) as u16) ^ (h as u16);
    if folded == 0 { 1 } else { folded }
}

/// Split a left-hand target phrase into `(subject, property)` so forms like
/// `"ValveA.max_pressure"`, `"ValveA max_pressure"`, `"max_pressure of ValveA"`, and
/// `"バルブAの最大圧力"` map deterministically to `(subj_hash32, prop_id)`.
pub fn split_subject_and_property(lhs: &str) -> (u32, u16) {
    let cleaned = lhs.trim().trim_matches(|c: char| matches!(c, ':' | ',' | ';'));
    if let Some((prop, subj)) = cleaned.split_once(" of ") {
        let p = canonicalize_key(prop);
        let s = canonicalize_key(subj);
        if !s.is_empty() && !p.is_empty() {
            return (canonical_subject_hash32(&s), canonical_prop_id(&p));
        }
    }
    if let Some((subj, prop)) = cleaned.split_once("の") {
        let s = canonicalize_key(subj);
        let p = canonicalize_key(prop);
        if !s.is_empty() && !p.is_empty() {
            return (canonical_subject_hash32(&s), canonical_prop_id(&p));
        }
    }
    if let Some((subj, prop)) = cleaned.rsplit_once('.') {
        if !subj.trim().is_empty()
            && !prop.trim().is_empty()
            && !subj.chars().all(|c| c.is_ascii_digit())
        {
            return (
                canonical_subject_hash32(subj),
                canonical_prop_id(prop),
            );
        }
    }
    if let Some((subj, prop)) = cleaned.rsplit_once("::") {
        if !subj.trim().is_empty() && !prop.trim().is_empty() {
            return (
                canonical_subject_hash32(subj),
                canonical_prop_id(prop),
            );
        }
    }
    let words: Vec<&str> = cleaned.split_whitespace().collect();
    if words.len() == 2
        && !matches!(
            words[0].to_ascii_lowercase().as_str(),
            "the" | "a" | "an" | "spec" | "parameter"
        )
    {
        return (
            canonical_subject_hash32(words[0]),
            canonical_prop_id(words[1]),
        );
    }
    (canonical_subject_hash32(cleaned), 0)
}

/// Convert a `(value, unit_token)` pair into canonical base SI/binary `(f32, UnitDimension)`
/// using `f64` intermediate arithmetic so `14.82 MPa`, `14_820 kPa`, and `14_820_000 Pa`
/// converge to the exact bit-identical `14_820_000.0_f32`.
pub fn normalize_unit_value(value: f64, unit_raw: &str) -> Option<(f32, UnitDimension)> {
    let u = unit_raw.trim().trim_end_matches('.');
    if u.is_empty() {
        return Some((value as f32, UnitDimension::Dimensionless));
    }

    // Case-sensitive SI / IEC units first (e.g. `MPa` vs `mPa`, `MB` vs `MiB`, `K` vs `k`).
    let exact: Option<(f64, UnitDimension)> = match u {
        // Pressure -> Pa
        "GPa" => Some((value * 1_000_000_000.0, UnitDimension::PressurePa)),
        "MPa" => Some((value * 1_000_000.0, UnitDimension::PressurePa)),
        "kPa" => Some((value * 1_000.0, UnitDimension::PressurePa)),
        "hPa" => Some((value * 100.0, UnitDimension::PressurePa)),
        "Pa" => Some((value, UnitDimension::PressurePa)),
        "mPa" => Some((value * 1e-3, UnitDimension::PressurePa)),
        "bar" => Some((value * 100_000.0, UnitDimension::PressurePa)),
        "mbar" => Some((value * 100.0, UnitDimension::PressurePa)),
        "atm" => Some((value * 101_325.0, UnitDimension::PressurePa)),

        // Bytes -> B (IEC binary vs SI decimal)
        "TiB" => Some((value * 1_099_511_627_776.0, UnitDimension::Bytes)),
        "GiB" => Some((value * 1_073_741_824.0, UnitDimension::Bytes)),
        "MiB" => Some((value * 1_048_576.0, UnitDimension::Bytes)),
        "KiB" => Some((value * 1_024.0, UnitDimension::Bytes)),
        "TB" => Some((value * 1_000_000_000_000.0, UnitDimension::Bytes)),
        "GB" => Some((value * 1_000_000_000.0, UnitDimension::Bytes)),
        "MB" => Some((value * 1_000_000.0, UnitDimension::Bytes)),
        "KB" | "kB" => Some((value * 1_000.0, UnitDimension::Bytes)),
        "B" | "byte" | "bytes" | "バイト" => Some((value, UnitDimension::Bytes)),

        // Duration -> s
        "ns" | "ナノ秒" => Some((value * 1e-9, UnitDimension::DurationSec)),
        "us" | "µs" | "μs" | "マイクロ秒" => Some((value * 1e-6, UnitDimension::DurationSec)),
        "ms" | "ミリ秒" => Some((value * 1e-3, UnitDimension::DurationSec)),
        "s" | "sec" | "secs" | "second" | "seconds" | "秒" => {
            Some((value, UnitDimension::DurationSec))
        }
        "min" | "mins" | "minute" | "minutes" | "分" => {
            Some((value * 60.0, UnitDimension::DurationSec))
        }
        "h" | "hr" | "hrs" | "hour" | "hours" | "時間" => {
            Some((value * 3_600.0, UnitDimension::DurationSec))
        }
        "d" | "day" | "days" | "日" => Some((value * 86_400.0, UnitDimension::DurationSec)),

        // Ratio -> %
        "%" | "pct" | "percent" | "パーセント" => Some((value, UnitDimension::RatioPct)),
        "bps" => Some((value * 0.01, UnitDimension::RatioPct)),
        "ppm" => Some((value * 0.0001, UnitDimension::RatioPct)),

        // Temperature -> Kelvin
        "K" | "kelvin" | "Kelvin" => Some((value, UnitDimension::TempKelvin)),
        "°C" | "℃" | "degC" | "C" => Some((value + 273.15, UnitDimension::TempKelvin)),
        "°F" | "℉" | "degF" => {
            Some(((value - 32.0) * (5.0 / 9.0) + 273.15, UnitDimension::TempKelvin))
        }

        // Currency -> minor unit (cents)
        "USD" | "$" | "dollar" | "dollars" => Some((value * 100.0, UnitDimension::CurrencyCent)),
        "cent" | "cents" | "¢" => Some((value, UnitDimension::CurrencyCent)),
        "JPY" | "円" => Some((value * 100.0, UnitDimension::CurrencyCent)),
        _ => None,
    };

    if let Some((scaled, dim)) = exact {
        return Some((scaled as f32, dim));
    }

    // Case-insensitive fallback for spelled-out English unit words.
    let lower = u.to_ascii_lowercase();
    let ci: Option<(f64, UnitDimension)> = match lower.as_str() {
        "mpa" => Some((value * 1_000_000.0, UnitDimension::PressurePa)),
        "kpa" => Some((value * 1_000.0, UnitDimension::PressurePa)),
        "gpa" => Some((value * 1_000_000_000.0, UnitDimension::PressurePa)),
        "pa" | "pascal" | "pascals" => Some((value, UnitDimension::PressurePa)),
        "gib" => Some((value * 1_073_741_824.0, UnitDimension::Bytes)),
        "mib" => Some((value * 1_048_576.0, UnitDimension::Bytes)),
        "kib" => Some((value * 1_024.0, UnitDimension::Bytes)),
        "tib" => Some((value * 1_099_511_627_776.0, UnitDimension::Bytes)),
        "millisecond" | "milliseconds" => Some((value * 1e-3, UnitDimension::DurationSec)),
        "microsecond" | "microseconds" => Some((value * 1e-6, UnitDimension::DurationSec)),
        "second" | "seconds" => Some((value, UnitDimension::DurationSec)),
        "minute" | "minutes" => Some((value * 60.0, UnitDimension::DurationSec)),
        "hour" | "hours" => Some((value * 3_600.0, UnitDimension::DurationSec)),
        "celsius" => Some((value + 273.15, UnitDimension::TempKelvin)),
        "fahrenheit" => Some(((value - 32.0) * (5.0 / 9.0) + 273.15, UnitDimension::TempKelvin)),
        "usd" | "dollar" | "dollars" => Some((value * 100.0, UnitDimension::CurrencyCent)),
        "cent" | "cents" => Some((value, UnitDimension::CurrencyCent)),
        _ => None,
    };
    ci.map(|(scaled, dim)| (scaled as f32, dim))
}

#[inline]
fn clamp_day_i16(day: i64) -> i16 {
    day.clamp((VALID_DAY_MIN + 1) as i64, (VALID_DAY_MAX - 1) as i64) as i16
}

/// Parse an ISO `YYYY-MM-DD`, slash `YYYY/MM/DD`, `YYYY-MM`, `YYYY年M月D日`, or `YYYY` date token
/// into `(first_day_i16, last_day_i16)`.
pub fn parse_date_bounds_i16(token: &str) -> Option<(i16, i16)> {
    let t = token
        .trim()
        .trim_matches(|c: char| matches!(c, '[' | ']' | '(' | ')' | ',' | '.'));
    if t.is_empty() {
        return None;
    }

    // Japanese `YYYY年M月D日` or `YYYY年M月` or `YYYY年`
    if let Some((y_str, rest)) = t.split_once('年') {
        let y: i64 = y_str.trim().parse().ok()?;
        if !(1900..=2100).contains(&y) {
            return None;
        }
        let rest = rest.trim();
        if rest.is_empty() {
            return Some((
                clamp_day_i16(days_from_civil(y, 1, 1)),
                clamp_day_i16(days_from_civil(y, 12, 31)),
            ));
        }
        if let Some((m_str, d_rest)) = rest.split_once('月') {
            let m: u32 = m_str.trim().parse().ok()?;
            if !(1..=12).contains(&m) {
                return None;
            }
            let d_rest = d_rest.trim();
            if let Some(d_str) = d_rest.strip_suffix('日') {
                let d: u32 = d_str.trim().parse().ok()?;
                if !(1..=31).contains(&d) {
                    return None;
                }
                let day = clamp_day_i16(days_from_civil(y, m, d));
                return Some((day, day));
            }
            if d_rest.is_empty() {
                let first = days_from_civil(y, m, 1);
                let last = if m == 12 {
                    days_from_civil(y + 1, 1, 1) - 1
                } else {
                    days_from_civil(y, m + 1, 1) - 1
                };
                return Some((clamp_day_i16(first), clamp_day_i16(last)));
            }
        }
    }

    // ISO `YYYY-MM-DD`, `YYYY/MM/DD`, or `YYYY-MM`
    let sep = if t.contains('-') {
        Some('-')
    } else if t.contains('/') {
        Some('/')
    } else {
        None
    };
    if let Some(ch) = sep {
        let parts: Vec<&str> = t.split(ch).collect();
        if parts.len() == 3 && parts[0].len() == 4 {
            let y: i64 = parts[0].parse().ok()?;
            let m: u32 = parts[1].parse().ok()?;
            let d: u32 = parts[2].parse().ok()?;
            if (1900..=2100).contains(&y) && (1..=12).contains(&m) && (1..=31).contains(&d) {
                let day = clamp_day_i16(days_from_civil(y, m, d));
                return Some((day, day));
            }
        } else if parts.len() == 2 && parts[0].len() == 4 {
            let y: i64 = parts[0].parse().ok()?;
            let m: u32 = parts[1].parse().ok()?;
            if (1900..=2100).contains(&y) && (1..=12).contains(&m) {
                let first = days_from_civil(y, m, 1);
                let last = if m == 12 {
                    days_from_civil(y + 1, 1, 1) - 1
                } else {
                    days_from_civil(y, m + 1, 1) - 1
                };
                return Some((clamp_day_i16(first), clamp_day_i16(last)));
            }
        }
    }

    // 4-digit year `YYYY`
    if t.len() == 4 && t.bytes().all(|b| b.is_ascii_digit()) {
        let y: i64 = t.parse().ok()?;
        if (1900..=2100).contains(&y) {
            return Some((
                clamp_day_i16(days_from_civil(y, 1, 1)),
                clamp_day_i16(days_from_civil(y, 12, 31)),
            ));
        }
    }
    None
}

/// Extract an optional Allen temporal interval `(valid_from_day, valid_to_day)` and return
/// `(stripped_statement_core, valid_from_day, valid_to_day)`.
fn extract_temporal_window(statement: &str) -> (String, i16, i16) {
    let trimmed = statement.trim();

    // 1. Standard Babelea `ValidityClause` parenthetical at statement tail: `(from 2026-01 to 2026-06)`.
    if let Some(vc) = parse_validity_clause(trimmed) {
        let from = vc.valid_from.map_or(VALID_DAY_MIN, clamp_day_i16);
        let to = vc.valid_to.map_or(VALID_DAY_MAX, clamp_day_i16);
        let mut core = String::with_capacity(trimmed.len());
        core.push_str(&trimmed[..vc.span.0]);
        core.push_str(&trimmed[vc.span.1..]);
        return (core.trim().to_string(), from, to);
    }

    // 2. Bracketed or parenthesized tail date window `[2026-01-01..2026-06-30]`, `[2026-01-01, 2026-06-30]`,
    //    `(2026-01-01..2026-06-30)`, `(2026年1月1日〜2026年6月30日)`.
    let no_dot = trimmed.strip_suffix('.').unwrap_or(trimmed).trim_end();
    for (open_ch, close_ch) in [('[', ']'), ('(', ')')] {
        if no_dot.ends_with(close_ch) {
            if let Some(open_pos) = no_dot.rfind(open_ch) {
                let inner = no_dot[open_pos + 1..no_dot.len() - 1].trim();
                if let Some((from, to)) = parse_inline_date_expression(inner) {
                    return (no_dot[..open_pos].trim().to_string(), from, to);
                }
            }
        }
    }

    // 3. Inline temporal prepositional suffixes:
    //    `from YYYY-MM-DD to YYYY-MM-DD`, `between YYYY-MM-DD and YYYY-MM-DD`,
    //    `since YYYY-MM-DD`, `until YYYY-MM-DD`, `during YYYY`, `in YYYY`,
    //    `YYYY年M月D日からYYYY年M月D日`, `YYYY-MM-DD以降`, `YYYY-MM-DDまで`.
    for marker in [" from ", " between ", " since ", " until ", " through ", " during ", " in "] {
        if let Some(pos) = no_dot.rfind(marker) {
            let tail = no_dot[pos + 1..].trim();
            if let Some((from, to)) = parse_inline_date_expression(tail) {
                return (no_dot[..pos].trim().to_string(), from, to);
            }
        }
    }

    // Japanese leading or trailing temporal qualifiers (`2026年1月1日から2026年6月30日まで`, `2026-03-01以降`, etc.)
    for (tok_idx, tok) in no_dot.split_whitespace().enumerate() {
        if let Some((from, to)) = parse_inline_date_expression(tok) {
            let parts: Vec<&str> = no_dot.split_whitespace().collect();
            let mut kept = Vec::with_capacity(parts.len());
            for (i, p) in parts.iter().enumerate() {
                if i != tok_idx {
                    kept.push(*p);
                }
            }
            return (kept.join(" "), from, to);
        }
    }

    (no_dot.to_string(), VALID_DAY_MIN, VALID_DAY_MAX)
}

fn parse_inline_date_expression(expr: &str) -> Option<(i16, i16)> {
    let e = expr.trim().trim_end_matches(['.', '。', '、', ',']);
    if let Some(rest) = e.strip_prefix("from ") {
        if let Some((a, b)) = rest.split_once(" to ") {
            let (from, _) = parse_date_bounds_i16(a)?;
            let (_, to) = parse_date_bounds_i16(b)?;
            return Some((from.min(to), from.max(to)));
        }
        let (from, _) = parse_date_bounds_i16(rest)?;
        return Some((from, VALID_DAY_MAX));
    }
    if let Some(rest) = e.strip_prefix("between ") {
        if let Some((a, b)) = rest.split_once(" and ") {
            let (from, _) = parse_date_bounds_i16(a)?;
            let (_, to) = parse_date_bounds_i16(b)?;
            return Some((from.min(to), from.max(to)));
        }
    }
    if let Some(rest) = e.strip_prefix("since ") {
        let (from, _) = parse_date_bounds_i16(rest)?;
        return Some((from, VALID_DAY_MAX));
    }
    if let Some(rest) = e
        .strip_prefix("until ")
        .or_else(|| e.strip_prefix("through "))
    {
        let (_, to) = parse_date_bounds_i16(rest)?;
        return Some((VALID_DAY_MIN, to));
    }
    if let Some(rest) = e.strip_prefix("during ").or_else(|| e.strip_prefix("in ")) {
        return parse_date_bounds_i16(rest);
    }

    for sep in ["..=", "..", " to ", "〜", "~", ",", "から"] {
        if let Some((a, b_raw)) = e.split_once(sep) {
            let b = b_raw.trim().strip_suffix("まで").unwrap_or(b_raw.trim());
            if let (Some((from, _)), Some((_, to))) =
                (parse_date_bounds_i16(a), parse_date_bounds_i16(b))
            {
                return Some((from.min(to), from.max(to)));
            }
        }
    }

    if let Some(base) = e.strip_suffix("以降") {
        let (from, _) = parse_date_bounds_i16(base)?;
        return Some((from, VALID_DAY_MAX));
    }
    if let Some(base) = e.strip_suffix("まで") {
        let (_, to) = parse_date_bounds_i16(base)?;
        return Some((VALID_DAY_MIN, to));
    }
    None
}

#[derive(Clone, Debug)]
struct ParsedQuantity {
    raw_val: f64,
    unit_token: String,
    byte_end: usize,
}

/// Parse a leading numeric literal (supporting `_` and `,` thousand separators, sign, decimal,
/// scientific notation, and leading `$` currency symbol) plus an optional adjacent unit token.
fn parse_quantity_at(s: &str) -> Option<ParsedQuantity> {
    let trimmed = s.trim_start();
    let lead_ws = s.len() - trimmed.len();
    if trimmed.is_empty() {
        return None;
    }

    let (prefix_currency, after_curr, curr_len) = if let Some(rest) = trimmed.strip_prefix('$') {
        let inner = rest.trim_start();
        (true, inner, trimmed.len() - inner.len())
    } else {
        (false, trimmed, 0)
    };

    let bytes = after_curr.as_bytes();
    let mut i = 0usize;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let digit_start = i;
    let mut saw_digit = false;
    let mut num_buf = String::new();
    if digit_start == 1 && bytes[0] == b'-' {
        num_buf.push('-');
    }

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_digit() {
            saw_digit = true;
            num_buf.push(b as char);
            i += 1;
        } else if (b == b'_' || b == b',')
            && saw_digit
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
        {
            i += 1;
        } else if b == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() && !num_buf.contains('.') {
            num_buf.push('.');
            i += 1;
        } else {
            break;
        }
    }
    if !saw_digit {
        return None;
    }

    // Optional scientific exponent `e+6` / `E-3`
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut j = i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let exp_digits_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > exp_digits_start {
            num_buf.push_str(&after_curr[i..j]);
            i = j;
        }
    }

    let raw_val: f64 = num_buf.parse().ok()?;
    if !raw_val.is_finite() {
        return None;
    }

    let tail = &after_curr[i..];
    let tail_trimmed = tail.trim_start();
    let ws_after_num = tail.len() - tail_trimmed.len();

    if prefix_currency {
        return Some(ParsedQuantity {
            raw_val,
            unit_token: "USD".to_string(),
            byte_end: lead_ws + curr_len + i,
        });
    }

    // Extract candidate unit token right after the number.
    let mut unit_end = 0usize;
    for (idx, ch) in tail_trimmed.char_indices() {
        if ch == '%'
            || ch == '°'
            || ch == '℃'
            || ch == '℉'
            || ch == 'µ'
            || ch == 'μ'
            || ch == '¢'
            || ch.is_ascii_alphabetic()
            || matches!(
                ch,
                '秒' | '分' | '時' | '間' | '日' | '円' | 'ミ' | 'リ' | 'マ' | 'イ' | 'ク'
                    | 'ロ' | 'ナ' | 'ノ' | 'バ' | 'ト' | 'パ' | 'ー' | 'セ' | 'ン'
            )
        {
            unit_end = idx + ch.len_utf8();
            if ch == '%' || ch == '℃' || ch == '℉' || ch == '¢' {
                break;
            }
        } else {
            break;
        }
    }

    let candidate_unit = &tail_trimmed[..unit_end];
    if !candidate_unit.is_empty() && normalize_unit_value(raw_val, candidate_unit).is_some() {
        Some(ParsedQuantity {
            raw_val,
            unit_token: candidate_unit.to_string(),
            byte_end: lead_ws + curr_len + i + ws_after_num + unit_end,
        })
    } else {
        Some(ParsedQuantity {
            raw_val,
            unit_token: String::new(),
            byte_end: lead_ws + curr_len + i,
        })
    }
}

fn resolve_pair_quantities(
    q1: &ParsedQuantity,
    q2: &ParsedQuantity,
) -> Option<(f32, f32, UnitDimension)> {
    let eff_unit1 = if q1.unit_token.is_empty() {
        &q2.unit_token
    } else {
        &q1.unit_token
    };
    let eff_unit2 = if q2.unit_token.is_empty() {
        &q1.unit_token
    } else {
        &q2.unit_token
    };
    let (v1, d1) = normalize_unit_value(q1.raw_val, eff_unit1)?;
    let (v2, d2) = normalize_unit_value(q2.raw_val, eff_unit2)?;
    if d1 != d2 && d1 != UnitDimension::Dimensionless && d2 != UnitDimension::Dimensionless {
        return None;
    }
    let dim = if d1 != UnitDimension::Dimensionless {
        d1
    } else {
        d2
    };
    Some((v1, v2, dim))
}

fn try_compile_diff_clause(
    dense_id: u32,
    clause: &str,
    valid_from: i16,
    valid_to: i16,
) -> Option<TypedConstraintAtom> {
    let (op_pos, op_len, is_ge, strict) = if let Some(p) = clause.find("<=") {
        (p, 2, false, false)
    } else if let Some(p) = clause.find('≤') {
        (p, '≤'.len_utf8(), false, false)
    } else if let Some(p) = clause.find(">=") {
        (p, 2, true, false)
    } else if let Some(p) = clause.find('≥') {
        (p, '≥'.len_utf8(), true, false)
    } else if let Some(p) = clause.find('<') {
        (p, 1, false, true)
    } else {
        let p = clause.find('>')?;
        (p, 1, true, true)
    };

    let lhs = clause[..op_pos].trim();
    let rhs = clause[op_pos + op_len..].trim();
    let (var_a_raw, var_b_raw) = lhs.split_once(" - ")?;
    if var_a_raw.trim().is_empty() || var_b_raw.trim().is_empty() {
        return None;
    }
    let q = parse_quantity_at(rhs)?;
    let (bound, unit) = normalize_unit_value(q.raw_val, &q.unit_token)?;

    let hash_a = canonical_subject_hash32(var_a_raw);
    let hash_b = canonical_subject_hash32(var_b_raw);
    // `a - b >= c` <=> `b - a <= -c`
    let (u, v, mut max_diff) = if is_ge {
        (hash_b, hash_a, -bound)
    } else {
        (hash_a, hash_b, bound)
    };
    if strict {
        let step = (max_diff.abs() * 1e-6).max(1e-6);
        max_diff -= step;
    }
    let mut atom =
        TypedConstraintAtom::new_diff_le(dense_id, u, v, 0, unit, max_diff, valid_from, valid_to);
    if strict {
        atom.op_and_unit |= OP_FLAG_STRICT_HI;
    }
    Some(atom)
}

fn compile_single_clause(dense_id: u32, raw_clause: &str) -> Option<TypedConstraintAtom> {
    let trimmed = raw_clause.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (clause, valid_from, valid_to) = extract_temporal_window(trimmed);
    if clause.is_empty() {
        return None;
    }

    // 1. Difference-logic clause: `var_u - var_v <= c [unit]`
    if let Some(diff_atom) = try_compile_diff_clause(dense_id, &clause, valid_from, valid_to) {
        return Some(diff_atom);
    }

    // 2. Explicit range forms: `<lhs> between <q1> and <q2>`
    let lower = clause.to_ascii_lowercase();
    if let Some(bw_pos) = lower.find(" between ") {
        let lhs = &clause[..bw_pos];
        let rhs = &clause[bw_pos + " between ".len()..];
        if let Some(q1) = parse_quantity_at(rhs) {
            let after_q1 = rhs[q1.byte_end..].trim_start();
            if let Some(after_and) = after_q1
                .strip_prefix("and ")
                .or_else(|| after_q1.strip_prefix("to "))
            {
                if let Some(q2) = parse_quantity_at(after_and) {
                    let (v1, v2, dim) = resolve_pair_quantities(&q1, &q2)?;
                    let (subj, prop) = split_subject_and_property(lhs);
                    return Some(TypedConstraintAtom::new(
                        dense_id,
                        subj,
                        prop,
                        ConstraintOp::Between,
                        dim,
                        v1.min(v2),
                        v1.max(v2),
                        valid_from,
                        valid_to,
                    ));
                }
            }
        }
    }

    // 3.Symbolic / verbal operator table (ordered longest-first to avoid `<` matching `<=`).
    const OPS: &[(&str, ConstraintOp, u16)] = &[
        ("!=", ConstraintOp::Ne, 0),
        ("≠", ConstraintOp::Ne, 0),
        ("not equal to ", ConstraintOp::Ne, 0),
        ("must not equal ", ConstraintOp::Ne, 0),
        ("<=", ConstraintOp::Le, 0),
        ("≤", ConstraintOp::Le, 0),
        (">=", ConstraintOp::Ge, 0),
        ("≥", ConstraintOp::Ge, 0),
        ("==", ConstraintOp::Eq, 0),
        (" at most ", ConstraintOp::Le, 0),
        (" no more than ", ConstraintOp::Le, 0),
        (" max ", ConstraintOp::Le, 0),
        (" less than or equal to ", ConstraintOp::Le, 0),
        (" less than ", ConstraintOp::Le, OP_FLAG_STRICT_HI),
        (" under ", ConstraintOp::Le, OP_FLAG_STRICT_HI),
        (" below ", ConstraintOp::Le, OP_FLAG_STRICT_HI),
        (" at least ", ConstraintOp::Ge, 0),
        (" no less than ", ConstraintOp::Ge, 0),
        (" min ", ConstraintOp::Ge, 0),
        (" greater than or equal to ", ConstraintOp::Ge, 0),
        (" greater than ", ConstraintOp::Ge, OP_FLAG_STRICT_LO),
        (" exceeds ", ConstraintOp::Ge, OP_FLAG_STRICT_LO),
        (" above ", ConstraintOp::Ge, OP_FLAG_STRICT_LO),
        (" over ", ConstraintOp::Ge, OP_FLAG_STRICT_LO),
        (" equals ", ConstraintOp::Eq, 0),
        (" equal to ", ConstraintOp::Eq, 0),
        ("<", ConstraintOp::Le, OP_FLAG_STRICT_HI),
        (">", ConstraintOp::Ge, OP_FLAG_STRICT_LO),
        ("=", ConstraintOp::Eq, 0),
        (" is ", ConstraintOp::Eq, 0),
        ("は", ConstraintOp::Eq, 0),
        (": ", ConstraintOp::Eq, 0),
    ];

    for &(pat, base_op, base_flags) in OPS {
        let hit_pos = if pat.is_ascii() && pat.chars().any(|c| c.is_ascii_alphabetic()) {
            lower.find(pat)
        } else {
            clause.find(pat)
        };
        let Some(pos) = hit_pos else {
            continue;
        };
        let lhs = clause[..pos].trim();
        let rhs = clause[pos + pat.len()..].trim();
        if lhs.is_empty() || rhs.is_empty() {
            continue;
        }
        let Some(q1) = parse_quantity_at(rhs) else {
            continue;
        };
        let after_q1 = rhs[q1.byte_end..].trim();

        // Range on RHS: `x = 10..20 MPa`, `x: 10〜20 ms`, `圧力は 10 MPa から 15 MPa`
        for rsep in ["..=", "..", "〜", "~", " to ", "から"] {
            if let Some(after_sep) = after_q1.strip_prefix(rsep.trim()) {
                if let Some(q2) = parse_quantity_at(after_sep) {
                    let (v1, v2, dim) = resolve_pair_quantities(&q1, &q2)?;
                    let (subj, prop) = split_subject_and_property(lhs);
                    return Some(TypedConstraintAtom::new(
                        dense_id,
                        subj,
                        prop,
                        ConstraintOp::Between,
                        dim,
                        v1.min(v2),
                        v1.max(v2),
                        valid_from,
                        valid_to,
                    ));
                }
            }
        }

        // Japanese postpositional comparators after quantity: `以下`, `未満`, `以上`, `超`, `より大きい`, `より小さい`
        let (op, extra_flags) = if after_q1.starts_with("未満") || after_q1.starts_with("より小さい") {
            (ConstraintOp::Le, OP_FLAG_STRICT_HI)
        } else if after_q1.starts_with("以下") || after_q1.starts_with("以内") {
            (ConstraintOp::Le, 0)
        } else if after_q1.starts_with("超") || after_q1.starts_with("より大きい") {
            (ConstraintOp::Ge, OP_FLAG_STRICT_LO)
        } else if after_q1.starts_with("以上") {
            (ConstraintOp::Ge, 0)
        } else {
            (base_op, base_flags)
        };

        let (val, unit) = normalize_unit_value(q1.raw_val, &q1.unit_token)?;
        let (subj, prop) = split_subject_and_property(lhs);
        let (val_lo, val_hi) = match op {
            ConstraintOp::Eq | ConstraintOp::Ne => (val, val),
            ConstraintOp::Le => (f32::NEG_INFINITY, val),
            ConstraintOp::Ge => (val, f32::INFINITY),
            ConstraintOp::Between => (val, val),
            ConstraintOp::DiffLe => unreachable!(),
        };
        return Some(TypedConstraintAtom::with_flags(
            dense_id,
            subj,
            prop,
            op,
            unit,
            OP_FLAG_SINGLE_VALUED | extra_flags,
            val_lo,
            val_hi,
            valid_from,
            valid_to,
        ));
    }

    // 4. Japanese space-separated or postpositional form without `は`: e.g. `最大圧力 14.82 MPa 未満`
    for (idx, _) in clause.char_indices() {
        if idx == 0 {
            continue;
        }
        let prev = clause[..idx].chars().next_back().unwrap_or(' ');
        if !prev.is_whitespace() {
            continue;
        }
        let lhs = clause[..idx].trim();
        let rhs = &clause[idx..];
        let Some(q1) = parse_quantity_at(rhs) else {
            continue;
        };
        let after_q1 = rhs[q1.byte_end..].trim();
        let (op, extra_flags) = if after_q1.starts_with("未満") || after_q1.starts_with("より小さい") {
            (ConstraintOp::Le, OP_FLAG_STRICT_HI)
        } else if after_q1.starts_with("以下") || after_q1.starts_with("以内") {
            (ConstraintOp::Le, 0)
        } else if after_q1.starts_with("超") || after_q1.starts_with("より大きい") {
            (ConstraintOp::Ge, OP_FLAG_STRICT_LO)
        } else if after_q1.starts_with("以上") {
            (ConstraintOp::Ge, 0)
        } else {
            continue;
        };
        let (val, unit) = normalize_unit_value(q1.raw_val, &q1.unit_token)?;
        let (subj, prop) = split_subject_and_property(lhs);
        let (val_lo, val_hi) = match op {
            ConstraintOp::Le => (f32::NEG_INFINITY, val),
            ConstraintOp::Ge => (val, f32::INFINITY),
            _ => (val, val),
        };
        return Some(TypedConstraintAtom::with_flags(
            dense_id,
            subj,
            prop,
            op,
            unit,
            OP_FLAG_SINGLE_VALUED | extra_flags,
            val_lo,
            val_hi,
            valid_from,
            valid_to,
        ));
    }

    None
}

/// Deterministic zero-LLM text-to-atom compiler normalizing SI/binary units (`MPa`/`kPa`/`Pa`,
/// `GiB`/`MiB`, `ms`/`s`, `%`/`bps`/`ppm`, `°C`/`K`, `USD`/`cents`), English & Japanese
/// relational comparators (`<=`, `>=`, `未満`, `以上`, `between`, `DiffLe`), and Allen date windows
/// into 24-byte [`TypedConstraintAtom`] records.
pub fn compile_constraint_atoms(dense_id: u32, text: &str) -> Vec<TypedConstraintAtom> {
    let mut atoms = Vec::new();
    for line in text.lines() {
        for clause in line.split([';', '；']) {
            if let Some(atom) = compile_single_clause(dense_id, clause) {
                atoms.push(atom);
            }
        }
    }
    atoms
}

/// Compile a batch of `(dense_id, statement)` pairs into sorted [`TypedConstraintAtom`]s.
pub fn compile_batch_constraint_atoms(records: &[(u32, &str)]) -> Vec<TypedConstraintAtom> {
    let mut out = Vec::with_capacity(records.len());
    for &(dense_id, stmt) in records {
        out.extend(compile_constraint_atoms(dense_id, stmt));
    }
    out.sort_by_key(|a| (a.dense_id, a.subj_hash32, a.prop_id));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_and_section_roundtrip_are_exact_24_bytes() {
        assert_eq!(core::mem::size_of::<TypedConstraintAtom>(), 24);
        assert_eq!(TAG_CONSTRAINT_ATOMS, 18);

        let a1 = compile_constraint_atoms(7, "ValveA.max_pressure <= 14.82 MPa (from 2026-01 to 2026-06)")[0];
        let a2 = compile_constraint_atoms(9, "cache_limit >= 2.5 GiB")[0];
        let bytes = encode_constraint_atoms_section(&[a1, a2]);
        assert_eq!(bytes.len(), 48);

        let decoded = decode_constraint_atoms_section(&bytes).unwrap();
        assert_eq!(decoded, vec![a1, a2]);
    }

    #[test]
    fn si_and_binary_units_normalize_to_identical_values() {
        let mpa = compile_constraint_atoms(1, "chamber.pressure == 14.82 MPa")[0];
        let kpa = compile_constraint_atoms(2, "chamber.pressure == 14_820 kPa")[0];
        let pa = compile_constraint_atoms(3, "chamber.pressure == 14,820,000 Pa")[0];
        assert_eq!(mpa.unit(), UnitDimension::PressurePa);
        assert_eq!(mpa.val_lo, 14_820_000.0);
        assert_eq!(mpa.val_lo, kpa.val_lo);
        assert_eq!(kpa.val_lo, pa.val_lo);
        assert_eq!(mpa.subj_hash32, kpa.subj_hash32);
        assert_eq!(mpa.prop_id, kpa.prop_id);

        let gib = compile_constraint_atoms(4, "heap.quota <= 2.5 GiB")[0];
        let mib = compile_constraint_atoms(5, "heap.quota <= 2560 MiB")[0];
        assert_eq!(gib.unit(), UnitDimension::Bytes);
        assert_eq!(gib.val_hi, mib.val_hi);

        let ms = compile_constraint_atoms(6, "rpc.timeout <= 1500 ms")[0];
        let sec = compile_constraint_atoms(7, "rpc.timeout <= 1.5 s")[0];
        assert_eq!(ms.unit(), UnitDimension::DurationSec);
        assert!((ms.val_hi - sec.val_hi).abs() < 1e-6);
    }

    #[test]
    fn japanese_comparators_and_k_way_merge_remap() {
        let jp_lt = compile_constraint_atoms(10, "バルブAの最大圧力は 14.82 MPa 未満 2026年1月1日から2026年6月30日")[0];
        let jp_ge = compile_constraint_atoms(11, "バルブAの最大圧力は 14820 kPa 以上 2026-03-01以降")[0];
        assert_eq!(jp_lt.op(), ConstraintOp::Le);
        assert!(jp_lt.is_strict_hi());
        assert_eq!(jp_ge.op(), ConstraintOp::Ge);
        assert!(!jp_ge.is_strict_lo());
        assert!(jp_lt.temporally_overlaps(&jp_ge));

        let shard0 = vec![jp_lt];
        let remap0 = vec![None; 10]
            .into_iter()
            .chain([Some(2u32)])
            .collect::<Vec<_>>();
        let shard1 = vec![jp_ge];
        let remap1 = vec![None; 11]
            .into_iter()
            .chain([Some(0u32)])
            .collect::<Vec<_>>();

        let merged = merge_remap_constraint_atoms(&[(&shard0, &remap0), (&shard1, &remap1)]);
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].dense_id, 0);
        assert_eq!(merged[1].dense_id, 2);
    }
}
