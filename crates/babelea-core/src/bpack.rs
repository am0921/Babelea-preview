//! `.bpack` v1 & v2 — zero-copy `mmap`-backed binary knowledge pack with
//! O(1) cold-open header verification, 64B cache-line-aligned `FactMetaV2`,
//! packed `u24` `TokenArena`, separated `BlockSkipEntry` $O(\log B)$ Block-Max
//! WAND pruning, write-time precompiled cross-script phonetic index, facet-mask
//! isolation, CSR relation graphs, and sidecar `.btomb` tombstones.
//!
//! Layout (all little-endian, 64-byte aligned sections):
//! - Header (64B): magic `BPACK\0\x02\0` (or legacy `BPACK\0\x01\0`), version,
//!   flags, tokenizer hash, counts, section directory count, O(1) header+dir CRC
//!   (v2) or full-file FNV-1a (v1), and v2 payload checksum (`pad`).
//! - Section directory: `num_sections * SectionEntry(24B)`.
//! - Sections:
//!   1. `FactMeta[]` (`56B` in v1; `64B` `FactMetaV2` in v2, indexed by dense `u32` id)
//!   2. `TokenArena` (`[u24]` 3B packed when `BPACK_FLAG_ARENA_U24`, else `[u32]`)
//!   3. `TokenDict` + `TokenPostings` (128-doc blocks; separated `BlockSkipEntry[]` in v2)
//!   4. `WordDict` + `WordPostings` (same Block-Max format for ASCII word hashes)
//!   5. `EntityDict` + `EntityPostings` (same Block-Max format for entity surface hashes)
//!   6. `AliasCsr` (per-fact alias & predicate token sequences; `u32` or `u64` offsets)
//!   7. `RelationCsr` (entity -> outgoing/incoming typed relation edges)
//!   8. `StringPool` (UTF-8 titles)
//!   9. `FacetTable` (`(bit, pack_name)` entries indexed by 32-bit `source_pack_id`)
//!  10. `PhoneticIndex` (v2 write-time Katakana & ASCII consonant-skeleton CSR + postings)

use crate::atomize::span_scope::{
    build_scope_record_from_decoded_fact, decode_scope_record_at, encode_scope_section,
    extract_span_scopes_batch, parse_heading_line_rel, SpanScopeRecord, SPAN_SCOPE_RECORD_BYTES,
    TAG_SPAN_SCOPE,
};
use crate::fact::{fnv1a, Day, Fact, FactId, FactKind, RelationKind, TokenId};
use crate::index::Index;
use crate::reasoning::PhoneticToken;
use crate::retrieve::kind_weight;
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use std::collections::{BinaryHeap, HashMap};
#[cfg(unix)]
use std::fs::File;
use std::io;
use std::path::Path;

pub mod lexical;

pub const BPACK_MAGIC_V1: [u8; 8] = *b"BPACK\x00\x01\x00";
pub const BPACK_MAGIC: [u8; 8] = *b"BPACK\x00\x02\x00";
pub const BPACK_VERSION_V1: u32 = 1;
pub const BPACK_VERSION: u32 = 2;
pub const BLOCK_SIZE: usize = 128;

/// `.bpack` v2 header flags (`BpackHeader::flags`).
pub const BPACK_FLAG_ARENA_U24: u32 = 1 << 0;
pub const BPACK_FLAG_SEPARATED_SKIP: u32 = 1 << 1;
pub const BPACK_FLAG_HEADER_CRC_O1: u32 = 1 << 2;
pub const BPACK_FLAG_ALIAS_U64: u32 = 1 << 3;

const SECTION_ALIGN: usize = 64;
const U24_MAX: u32 = 0x00ff_ffff;
const U48_MAX: u64 = (1u64 << 48) - 1;

const TAG_FACT_META: u32 = 1;
const TAG_TOKEN_ARENA: u32 = 2;
const TAG_TOKEN_DICT: u32 = 3;
const TAG_TOKEN_POSTINGS: u32 = 4;
const TAG_WORD_DICT: u32 = 5;
const TAG_WORD_POSTINGS: u32 = 6;
const TAG_ENTITY_DICT: u32 = 7;
const TAG_ENTITY_POSTINGS: u32 = 8;
const TAG_ALIAS_CSR: u32 = 9;
const TAG_RELATION_CSR: u32 = 10;
const TAG_STRING_POOL: u32 = 11;
const TAG_FACET_TABLE: u32 = 12;
const TAG_PHONETIC_INDEX: u32 = 13;
const TAG_SHARD_BLOOM: u32 = 14;
// One byte per facet, in source_pack_id order. Older readers ignore this section.
const TAG_EXPLICIT_FACETS: u32 = 16;
const TAG_SOURCE_SHA256: u32 = 17;
const TAG_RESEARCH: u32 = 18;
/// Raw masks can select multiple sources. Names are resolved independently
/// on each shard, where bit positions may be shared or reassigned.
#[derive(Clone, Copy, Debug)]
pub enum FacetFilter<'a> {
    All,
    Mask(u64),
    Named(&'a str),
}

impl From<Option<u64>> for FacetFilter<'_> {
    fn from(mask: Option<u64>) -> Self {
        mask.map_or(Self::All, Self::Mask)
    }
}

impl FacetFilter<'_> {
    pub(crate) fn resolve(self, pack: &Bpack) -> impl Fn(&FactMetaV2) -> bool {
        let (mask, source) = match self {
            Self::All => (None, None),
            Self::Mask(mask) => (Some(mask), None),
            Self::Named(name) => pack
                .facet_names
                .iter()
                .enumerate()
                .find(|(_, (_, n))| n == name)
                .map_or((Some(0), None), |(id, (bit, _))| {
                    (Some(1u64 << bit), Some(id as u32))
                }),
        };
        move |meta| {
            mask.is_none_or(|mask| meta.facet_mask & mask != 0)
                && source.is_none_or(|id| meta.source_pack_id == id)
        }
    }
}

const SHARD_BLOOM_BYTES: usize = 8192; // 65,536-bit 2-hash shard Bloom filter
const MAX_KIND_WEIGHT_F32: f32 = 1.25;

/// Bit flags packed into `FactMeta::kind_flags` / `FactMetaV2::kind_flags`.
pub const FLAG_KIND_MASK: u16 = 0b11;
pub const FLAG_DERIVED: u16 = 1 << 2;
pub const FLAG_EXPLICIT_VALIDITY: u16 = 1 << 3;
pub const FLAG_SUPERSEDED: u16 = 1 << 4;

const DAY_NONE: i32 = i32::MIN;

/// Fixed 64-byte header at offset 0 of every `.bpack` file.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BpackHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub tokenizer_hash: u64,
    pub num_facts: u32,
    pub num_entities: u32,
    pub num_sections: u32,
    pub reserved: u32,
    pub doc_count: u64,
    pub checksum: u64,
    pub pad: u64,
}

/// Fixed 24-byte section directory entry.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectionEntry {
    pub tag: u32,
    pub reserved: u32,
    pub offset: u64,
    pub length: u64,
}

/// Fixed 56-byte per-fact metadata record (`.bpack` v1 wire layout & legacy API view).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactMeta {
    pub fact_id_hash: u64,
    pub facet_mask: u64,
    pub block_off: u32,
    pub block_len: u16,
    pub kind_flags: u16,
    pub valid_from: i32,
    pub valid_to: i32,
    pub recorded_at: i32,
    pub title_off: u32,
    pub title_len: u16,
    pub source_pack_id: u16,
    pub span_start: u32,
    pub span_end: u32,
    pub pad: u32,
}

impl FactMeta {
    pub fn kind(&self) -> FactKind {
        match self.kind_flags & FLAG_KIND_MASK {
            0 => FactKind::Assertion,
            1 => FactKind::Event,
            2 => FactKind::Preference,
            _ => FactKind::Instruction,
        }
    }

    pub fn is_derived(&self) -> bool {
        (self.kind_flags & FLAG_DERIVED) != 0
    }

    pub fn is_superseded(&self) -> bool {
        (self.kind_flags & FLAG_SUPERSEDED) != 0
    }

    pub fn valid_from_day(&self) -> Option<Day> {
        if self.valid_from == DAY_NONE {
            None
        } else {
            Some(self.valid_from as Day)
        }
    }

    pub fn valid_to_day(&self) -> Option<Day> {
        if self.valid_to == DAY_NONE {
            None
        } else {
            Some(self.valid_to as Day)
        }
    }
}

/// Fixed 64-byte (1 CPU cache line) per-fact metadata record in `.bpack` v2.
///
/// Expands `.bpack` v1 (`56B`) to support:
/// - 48-bit token arena offset (`281.47T` tokens per shard vs `4.29B` in v1)
/// - 32-bit `source_pack_id` (`4.29B` distinct source files/packs vs `65,535` in v1)
/// - 64-bit verbatim `.bsrc` byte offset (`16 EiB` vs `4 GiB` in v1) + 24-bit span length
/// - 40-bit zero-false-negative content-feature Bloom mask (`content_bloom40()`)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactMetaV2 {
    pub fact_id_hash: u64,
    pub facet_mask: u64,
    pub block_off_lo: u32,
    pub block_off_hi: u16,
    pub block_len: u16,
    pub kind_flags: u16,
    pub title_len: u16,
    pub source_pack_id: u32,
    pub valid_from: i32,
    pub valid_to: i32,
    pub recorded_at: i32,
    pub title_off: u32,
    pub span_start: u64,
    pub content_bloom_and_span_len: u64,
}

impl FactMetaV2 {
    #[inline]
    pub fn block_offset(&self) -> u64 {
        ((self.block_off_hi as u64) << 32) | (self.block_off_lo as u64)
    }

    #[inline]
    pub fn span_len(&self) -> u32 {
        (self.content_bloom_and_span_len & (U24_MAX as u64)) as u32
    }

    #[inline]
    pub fn content_bloom40(&self) -> u64 {
        self.content_bloom_and_span_len >> 24
    }

    #[inline]
    pub fn kind(&self) -> FactKind {
        match self.kind_flags & FLAG_KIND_MASK {
            0 => FactKind::Assertion,
            1 => FactKind::Event,
            2 => FactKind::Preference,
            _ => FactKind::Instruction,
        }
    }

    #[inline]
    pub fn is_derived(&self) -> bool {
        (self.kind_flags & FLAG_DERIVED) != 0
    }

    #[inline]
    pub fn is_superseded(&self) -> bool {
        (self.kind_flags & FLAG_SUPERSEDED) != 0
    }

    #[inline]
    pub fn to_v1_compat(&self) -> FactMeta {
        let off64 = self.block_offset();
        let s_start = self.span_start.min(u32::MAX as u64) as u32;
        let s_end = self
            .span_start
            .saturating_add(self.span_len() as u64)
            .min(u32::MAX as u64) as u32;
        FactMeta {
            fact_id_hash: self.fact_id_hash,
            facet_mask: self.facet_mask,
            block_off: off64.min(u32::MAX as u64) as u32,
            block_len: self.block_len,
            kind_flags: self.kind_flags,
            valid_from: self.valid_from,
            valid_to: self.valid_to,
            recorded_at: self.recorded_at,
            title_off: self.title_off,
            title_len: self.title_len,
            source_pack_id: self.source_pack_id.min(u16::MAX as u32) as u16,
            span_start: s_start,
            span_end: s_end,
            pad: 0,
        }
    }
}

/// Fixed 32-byte posting dictionary entry (`.bpack` v1 wire layout), sorted by `key` ascending.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PostingDictEntry {
    pub key: u64,
    pub offset: u64,
    pub byte_len: u32,
    pub df: u32,
    pub num_blocks: u32,
    pub max_score_bits: u32,
}

impl PostingDictEntry {
    pub fn max_score(&self) -> f32 {
        f32::from_bits(self.max_score_bits)
    }
}

/// Fixed 40-byte posting dictionary entry in `.bpack` v2 (`64-bit` `byte_len`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PostingDictEntryV2 {
    pub key: u64,
    pub offset: u64,
    pub byte_len: u64,
    pub df: u32,
    pub num_blocks: u32,
    pub max_score_bits: u32,
    pub reserved: u32,
}

impl PostingDictEntryV2 {
    #[inline]
    pub fn max_score(&self) -> f32 {
        f32::from_bits(self.max_score_bits)
    }
}

/// Fixed 12-byte contiguous block-skip record at the head of each `.bpack` v2 posting list,
/// enabling $O(\log B)$ galloping/binary block jumps without touching varint payload pages.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSkipEntry {
    pub last_doc: u32,
    pub block_max_bits: u32,
    pub rel_payload_end: u32,
}

/// Fixed 24-byte relation edge in `RelationCsr`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactRelationEdge {
    pub src_entity_hash: u64,
    pub dst_entity_hash: u64,
    pub fact_dense_id: u32,
    pub rel_kind: u8,
    pub direction: u8, // 0 = forward (src -> dst), 1 = reverse (dst -> src)
    pub pad: u16,
}

// Compile-time size assertions for binary stability.
const _: () = assert!(std::mem::size_of::<BpackHeader>() == 64);
const _: () = assert!(std::mem::size_of::<SectionEntry>() == 24);
const _: () = assert!(std::mem::size_of::<FactMeta>() == 56);
const _: () = assert!(std::mem::size_of::<FactMetaV2>() == 64);
const _: () = assert!(std::mem::size_of::<PostingDictEntry>() == 32);
const _: () = assert!(std::mem::size_of::<PostingDictEntryV2>() == 40);
const _: () = assert!(std::mem::size_of::<BlockSkipEntry>() == 12);
const _: () = assert!(std::mem::size_of::<CompactRelationEdge>() == 24);

/// Diagnostics returned by Block-Max WAND search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchStats {
    pub docs_scored: usize,
    pub blocks_skipped: usize,
    pub blocks_decoded: usize,
}

/// One search hit from `Bpack`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BpackHit {
    pub dense_id: u32,
    pub fact_id: FactId,
    pub score: f64,
}

/// One search hit from [`search_multi_shard_block_max_wand`] or [`search_multi_shard_phonetic_cross_script`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiShardHit {
    pub shard_idx: usize,
    pub dense_id: u32,
    pub fact_id: FactId,
    pub score: f64,
}

/// Diagnostics returned by [`search_multi_shard_block_max_wand`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MultiShardSearchStats {
    pub stats: SearchStats,
    pub shards_bloom_pruned: usize,
    pub shards_theta_pruned: usize,
    pub shards_evaluated: usize,
}

#[inline]
fn shard_bloom_hashes(domain: u8, key: u64) -> (usize, usize) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    h1 ^= domain as u64;
    h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
    for &b in &key.to_le_bytes() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let h2 = h1.rotate_right(17).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((h1 & 0xffff) as usize, (h2 & 0xffff) as usize)
}

#[inline]
fn shard_bloom_insert(bloom: &mut [u8], domain: u8, key: u64) {
    let (b1, b2) = shard_bloom_hashes(domain, key);
    bloom[b1 >> 3] |= 1u8 << (b1 & 7);
    bloom[b2 >> 3] |= 1u8 << (b2 & 7);
}

#[inline]
fn shard_bloom_test(bloom: &[u8], domain: u8, key: u64) -> bool {
    if bloom.len() < SHARD_BLOOM_BYTES {
        return true;
    }
    let (b1, b2) = shard_bloom_hashes(domain, key);
    ((bloom[b1 >> 3] >> (b1 & 7)) & 1) != 0 && ((bloom[b2 >> 3] >> (b2 & 7)) & 1) != 0
}

fn build_shard_bloom_from_maps(
    tok_keys: impl Iterator<Item = u64>,
    kata_skels: impl Iterator<Item = impl AsRef<str>>,
    ascii_skels: impl Iterator<Item = impl AsRef<str>>,
) -> Vec<u8> {
    let mut bloom = vec![0u8; SHARD_BLOOM_BYTES];
    for tk in tok_keys {
        shard_bloom_insert(&mut bloom, 1, tk);
    }
    for sk in kata_skels {
        let sb = sk.as_ref().as_bytes();
        if sb.len() >= 2 {
            let pre2 = u16::from_le_bytes([sb[0], sb[1]]) as u64;
            let suf2 = (u16::from_le_bytes([sb[sb.len() - 2], sb[sb.len() - 1]]) as u64) | 0x1_0000;
            shard_bloom_insert(&mut bloom, 2, pre2);
            shard_bloom_insert(&mut bloom, 2, suf2);
        }
    }
    for sk in ascii_skels {
        let sb = sk.as_ref().as_bytes();
        if sb.len() >= 2 {
            let pre2 = u16::from_le_bytes([sb[0], sb[1]]) as u64;
            let suf2 = (u16::from_le_bytes([sb[sb.len() - 2], sb[sb.len() - 1]]) as u64) | 0x1_0000;
            shard_bloom_insert(&mut bloom, 3, pre2);
            shard_bloom_insert(&mut bloom, 3, suf2);
        }
    }
    bloom
}

/// Sidecar `.btomb` tombstone bitmap for non-destructive patch removal
/// and supersession without mutating an immutable `.bpack` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tombstone {
    pub num_facts: u32,
    bits: Vec<u64>,
}

const BTOMB_MAGIC: [u8; 8] = *b"BTOMB\x00\x02\x00";

impl Tombstone {
    pub fn new(num_facts: u32) -> Self {
        let words = (num_facts as usize).div_ceil(64);
        Self {
            num_facts,
            bits: vec![0u64; words],
        }
    }

    #[inline]
    pub fn is_dead(&self, dense_id: u32) -> bool {
        if dense_id >= self.num_facts {
            return false;
        }
        let idx = dense_id as usize;
        let word = idx / 64;
        if word >= self.bits.len() {
            return false;
        }
        (self.bits[word] & (1u64 << (idx % 64))) != 0
    }

    #[inline]
    pub fn mark_dead(&mut self, dense_id: u32) {
        if dense_id >= self.num_facts {
            return;
        }
        let idx = dense_id as usize;
        let word = idx / 64;
        if word < self.bits.len() {
            self.bits[word] |= 1u64 << (idx % 64);
        }
    }

    #[inline]
    pub fn revive(&mut self, dense_id: u32) {
        if dense_id >= self.num_facts {
            return;
        }
        let idx = dense_id as usize;
        let word = idx / 64;
        if word < self.bits.len() {
            self.bits[word] &= !(1u64 << (idx % 64));
        }
    }

    pub fn dead_count(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Mark all facts belonging to `facet_mask` bits as dead (reversible
    /// equivalent of `remove_patch` on an immutable `.bpack`).
    pub fn mask_out_facet(&mut self, pack: &Bpack, facet_bit: u64) -> usize {
        let mut count = 0usize;
        for dense_id in 0..pack.num_facts() {
            if let Some(meta) = pack.fact_meta_v2(dense_id) {
                if (meta.facet_mask & facet_bit) != 0 && !self.is_dead(dense_id) {
                    self.mark_dead(dense_id);
                    count += 1;
                }
            }
        }
        count
    }

    // The u32 count determines the exact number of bitmap words.
    fn encoded_len(num_facts: u32) -> usize {
        12 + (num_facts as usize).div_ceil(64) * 8 + 8
    }

    /// Encode a v2 bitmap with an FNV-1a trailer covering the header and words.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(Self::encoded_len(self.num_facts));
        out.extend_from_slice(&BTOMB_MAGIC);
        out.extend_from_slice(&self.num_facts.to_le_bytes());
        for w in &self.bits {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&fnv1a(&out).to_le_bytes());
        out
    }

    pub fn save_to_path(&self, path: &Path) -> io::Result<()> {
        write_atomic_bytes(path, &self.to_bytes())
    }

    /// A missing sidecar means no deletions. A malformed sidecar must
    /// never turn a revoked fact back into a live one.
    pub fn for_pack(path: &Path, pack: &Bpack) -> io::Result<Option<Self>> {
        Self::for_count(path, pack.num_facts())
    }

    pub fn for_count(path: &Path, num_facts: u32) -> io::Result<Option<Self>> {
        let side = path.with_extension("btomb");
        let meta = match side.symlink_metadata() {
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            other => other?,
        };
        if !meta.is_file() || meta.len() != Self::encoded_len(num_facts) as u64 {
            // Check the legacy prefix even on size mismatch, without reading an unbounded file.
            if meta.is_file() && meta.len() >= 8 {
                use std::io::Read;
                let mut header = [0; 8];
                std::fs::File::open(&side)?.read_exact(&mut header)?;
                Self::reject_legacy(&header)?;
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .btomb sidecar",
            ));
        }
        let tomb = Self::load_from_path(&side)?;
        if tomb.num_facts != num_facts {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".btomb count mismatch",
            ));
        }
        Ok(Some(tomb))
    }

    pub fn load_from_path(path: &Path) -> io::Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    fn reject_legacy(bytes: &[u8]) -> io::Result<()> {
        if bytes.starts_with(b"BTOMB\x00\x01\x00") {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "unsupported legacy .btomb v1 sidecar: rebuild pack from source rather than deleting .btomb so tombstoned facts are not resurrected"));
        }
        Ok(())
    }

    /// Reject incomplete, noncanonical or corrupt bitmaps, including unchecked v1 files.
    pub fn from_bytes(bytes: &[u8]) -> io::Result<Self> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidData, message);
        Self::reject_legacy(bytes)?;
        if bytes.len() < 12 || bytes[..8] != BTOMB_MAGIC {
            return Err(invalid("invalid .btomb header"));
        }
        let num_facts = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if bytes.len() != Self::encoded_len(num_facts) {
            return Err(invalid("invalid .btomb size"));
        }
        let (body, checksum) = bytes.split_at(bytes.len() - 8);
        if checksum != fnv1a(body).to_le_bytes() {
            return Err(invalid(".btomb checksum mismatch"));
        }
        let bits: Vec<_> = body[12..]
            .chunks_exact(8)
            .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
            .collect();
        let rem = num_facts % 64;
        if rem != 0 && bits.last().is_some_and(|word| word >> rem != 0) {
            return Err(invalid("nonzero .btomb padding"));
        }
        Ok(Self { num_facts, bits })
    }
}

/// Backing buffer for `Bpack`: read-only POSIX `mmap` on Unix, or owned bytes.
pub struct Backing(BackingKind);

enum BackingKind {
    #[cfg(all(unix, target_pointer_width = "64"))]
    Mmap {
        ptr: *mut u8,
        len: usize,
    },
    Owned(Vec<u8>),
}

// Safety: Mmap is read-only (`PROT_READ | MAP_PRIVATE`) and immutable for its lifetime.
#[cfg(all(unix, target_pointer_width = "64"))]
unsafe impl Send for Backing {}
#[cfg(all(unix, target_pointer_width = "64"))]
unsafe impl Sync for Backing {}

impl Backing {
    pub fn owned(bytes: Vec<u8>) -> Self {
        Self(BackingKind::Owned(bytes))
    }
    pub fn as_slice(&self) -> &[u8] {
        match &self.0 {
            #[cfg(all(unix, target_pointer_width = "64"))]
            BackingKind::Mmap { ptr, len } => {
                if *len == 0 {
                    &[]
                } else {
                    // Safety: ptr was mapped for `len` bytes (validated `1..=isize::MAX as usize`
                    // in `validate_mmap_len`) and stays valid until Drop.
                    unsafe { std::slice::from_raw_parts(*ptr as *const u8, *len) }
                }
            }
            BackingKind::Owned(v) => v.as_slice(),
        }
    }
}

impl Drop for Backing {
    fn drop(&mut self) {
        #[cfg(all(unix, target_pointer_width = "64"))]
        if let BackingKind::Mmap { ptr, len } = &mut self.0 {
            if *len > 0 {
                extern "C" {
                    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> core::ffi::c_int;
                }
                // Safety: ptr/len came directly from mmap.
                unsafe {
                    let _ = munmap(*ptr as *mut core::ffi::c_void, *len);
                }
            }
        }
    }
}

pub use crate::fs_lock::write_atomic_bytes;

/// Truncate a UTF-8 string to at most `max_bytes` bytes without splitting a scalar value.
#[inline]
fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &[u8] {
    if s.len() <= max_bytes {
        return s.as_bytes();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s.as_bytes()[..end]
}

fn validate_mmap_len(raw_len: u64) -> io::Result<usize> {
    let len = usize::try_from(raw_len).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            ".bpack file too large for address space",
        )
    })?;
    if len == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "empty .bpack file",
        ));
    }
    if len > isize::MAX as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            ".bpack file exceeds isize::MAX slice limit",
        ));
    }
    Ok(len)
}

#[cfg(all(unix, target_pointer_width = "64"))]
pub fn mmap_readonly(path: &Path) -> io::Result<Backing> {
    use core::ffi::{c_int, c_void};
    use std::os::unix::io::AsRawFd;
    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 2;

    let file = File::open(path)?;
    let raw_len = file.metadata()?.len();
    let len = validate_mmap_len(raw_len)?;

    let ptr: *mut u8 = {
        extern "C" {
            fn mmap(
                addr: *mut c_void,
                length: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: i64,
            ) -> *mut c_void;
        }
        unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            ) as *mut u8
        }
    };

    if ptr == (!0usize as *mut u8) {
        return Err(io::Error::last_os_error());
    }

    // Advise random access (MADV_RANDOM = 1 on Linux/macOS/BSD) for Block-Max WAND jumps.
    #[cfg(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    {
        extern "C" {
            fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
        }
        unsafe {
            let _ = madvise(ptr as *mut c_void, len, 1);
        }
    }

    Ok(Backing(BackingKind::Mmap { ptr, len }))
}

#[cfg(not(all(unix, target_pointer_width = "64")))]
pub fn mmap_readonly(path: &Path) -> io::Result<Backing> {
    validate_mmap_len(std::fs::metadata(path)?.len())?;
    Ok(Backing::owned(std::fs::read(path)?))
}

/// Options controlling `.bpack` compilation.
#[derive(Clone, Debug, Default)]
pub struct BuildOptions {
    /// Explicit mapping from `fact.source.pack` to facet bit index (0..64).
    /// Any pack not listed here receives an automatic bit index in sorted
    /// pack-name order (modulo 64).
    pub pack_facets: HashMap<String, u8>,
}

fn record_explicit_facets(
    sections: &mut Vec<(u32, Vec<u8>)>,
    entries: &[(u8, String)],
    explicit: &BuildOptions,
) {
    // A flush can pin an automatic bit that differs from its new sorted index.
    // Omit the section when legacy inference is already exact for all rows.
    if !explicit.pack_facets.is_empty()
        || entries
            .iter()
            .enumerate()
            .any(|(i, (bit, _))| *bit != (i % 64) as u8)
    {
        sections.push((
            TAG_EXPLICIT_FACETS,
            entries
                .iter()
                .map(|(_, name)| u8::from(explicit.pack_facets.contains_key(name)))
                .collect(),
        ));
    }
}

fn validate_facet(name: &str, bit: u8) -> io::Result<()> {
    if name.len() > 4096 || bit >= 64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid facet bit or name longer than 4096 bytes",
        ));
    }
    Ok(())
}

fn validate_facets(store: &Store, opts: &BuildOptions) -> io::Result<()> {
    for (name, &bit) in &opts.pack_facets {
        validate_facet(name, bit)?;
    }
    for fact in store.all_facts() {
        validate_facet(&fact.source.pack, 0)?;
    }
    Ok(())
}

/// Immutable, zero-copy `mmap`-backed knowledge pack (`.bpack` v1 and v2).
pub struct Bpack {
    backing: Backing,
    header: BpackHeader,
    sections: HashMap<u32, (usize, usize)>,
    facet_names: Vec<(u8, String)>,
    superseded: std::sync::OnceLock<Vec<u32>>,
    generation: std::sync::Arc<()>,
    overlaps: lexical::Overlaps,
}

/// Alias for [`Bpack`] zero-copy view.
pub type BpackView = Bpack;

/// Encode a `u32` using unsigned LEB128 varint.
#[inline]
fn write_varint(mut v: u32, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Decode a `u32` unsigned LEB128 varint, advancing `pos`.
#[inline]
fn read_varint(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let mut result = 0u32;
    let mut shift = 0u32;
    while *pos < buf.len() {
        let byte = buf[*pos];
        *pos += 1;
        result |= ((byte & 0x7f) as u32) << shift;
        if (byte & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
        if shift >= 35 {
            return None;
        }
    }
    None
}

fn pad_to_align(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn fact_kind_code(k: FactKind) -> u16 {
    match k {
        FactKind::Assertion => 0,
        FactKind::Event => 1,
        FactKind::Preference => 2,
        FactKind::Instruction => 3,
    }
}

// Stable wire codes in TAG_RELATION_CSR. Keep encoding and decoding paired.
const RELATION_KINDS: [RelationKind; 17] = [
    RelationKind::LocatedIn,
    RelationKind::BornIn,
    RelationKind::DiedIn,
    RelationKind::HeadquarteredIn,
    RelationKind::CitizenOf,
    RelationKind::Capital,
    RelationKind::CreatedBy,
    RelationKind::CountryOfOrigin,
    RelationKind::SubclassOf,
    RelationKind::PartOf,
    RelationKind::DependsOn,
    RelationKind::Requires,
    RelationKind::Before,
    RelationKind::Comparative,
    RelationKind::Unavailable,
    RelationKind::UniversalIsA,
    RelationKind::NoIsA,
];

fn rel_kind_code(k: RelationKind) -> u8 {
    RELATION_KINDS.iter().position(|&kind| kind == k).unwrap() as u8
}

fn encode_day(d: Option<Day>) -> i32 {
    match d {
        None => DAY_NONE,
        Some(v) => v.clamp((DAY_NONE + 1) as i64, i32::MAX as i64) as i32,
    }
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

fn write_header(h: &BpackHeader, out: &mut [u8]) {
    out[0..8].copy_from_slice(&h.magic);
    out[8..12].copy_from_slice(&h.version.to_le_bytes());
    out[12..16].copy_from_slice(&h.flags.to_le_bytes());
    out[16..24].copy_from_slice(&h.tokenizer_hash.to_le_bytes());
    out[24..28].copy_from_slice(&h.num_facts.to_le_bytes());
    out[28..32].copy_from_slice(&h.num_entities.to_le_bytes());
    out[32..36].copy_from_slice(&h.num_sections.to_le_bytes());
    out[36..40].copy_from_slice(&h.reserved.to_le_bytes());
    out[40..48].copy_from_slice(&h.doc_count.to_le_bytes());
    out[48..56].copy_from_slice(&h.checksum.to_le_bytes());
    out[56..64].copy_from_slice(&h.pad.to_le_bytes());
}

fn parse_header(b: &[u8]) -> io::Result<BpackHeader> {
    if b.len() < 64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "file smaller than 64B header",
        ));
    }
    let mut magic = [0u8; 8];
    magic.copy_from_slice(&b[0..8]);
    let version = read_u32_le(b, 8);
    let valid_magic_ver = (magic == BPACK_MAGIC_V1 && version == BPACK_VERSION_V1)
        || ((magic == BPACK_MAGIC || magic == BPACK_MAGIC_V1) && version == BPACK_VERSION);
    if !valid_magic_ver {
        if magic != BPACK_MAGIC && magic != BPACK_MAGIC_V1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .bpack magic",
            ));
        }
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported .bpack version {version}"),
        ));
    }
    Ok(BpackHeader {
        magic,
        version,
        flags: read_u32_le(b, 12),
        tokenizer_hash: read_u64_le(b, 16),
        num_facts: read_u32_le(b, 24),
        num_entities: read_u32_le(b, 28),
        num_sections: read_u32_le(b, 32),
        reserved: read_u32_le(b, 36),
        doc_count: read_u64_le(b, 40),
        checksum: read_u64_le(b, 48),
        pad: read_u64_le(b, 56),
    })
}

/// Legacy `.bpack` v1 full-file FNV-1a checksum (`header[0..48] + body[64..]`).
fn compute_v1_checksum(buf: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in &buf[0..48] {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &byte in &buf[64..] {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// $O(1)$ `.bpack` v2 header + file-size + section-directory checksum (`< 1 µs` on `mmap` open,
/// touching only the first 4 KiB page regardless of total `.bpack` size).
fn compute_v2_header_checksum(buf: &[u8], dir_end: usize) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in &buf[0..48] {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &byte in &(buf.len() as u64).to_le_bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &byte in &buf[64..dir_end] {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Full-payload FNV-1a stored in `BpackHeader::pad` for `.bpack` v2 (`verify_integrity()`).
fn compute_v2_payload_checksum(buf: &[u8], dir_end: usize) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in &buf[dir_end..] {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn encode_fact_meta_v1(m: &FactMeta, out: &mut Vec<u8>) {
    out.extend_from_slice(&m.fact_id_hash.to_le_bytes());
    out.extend_from_slice(&m.facet_mask.to_le_bytes());
    out.extend_from_slice(&m.block_off.to_le_bytes());
    out.extend_from_slice(&m.block_len.to_le_bytes());
    out.extend_from_slice(&m.kind_flags.to_le_bytes());
    out.extend_from_slice(&m.valid_from.to_le_bytes());
    out.extend_from_slice(&m.valid_to.to_le_bytes());
    out.extend_from_slice(&m.recorded_at.to_le_bytes());
    out.extend_from_slice(&m.title_off.to_le_bytes());
    out.extend_from_slice(&m.title_len.to_le_bytes());
    out.extend_from_slice(&m.source_pack_id.to_le_bytes());
    out.extend_from_slice(&m.span_start.to_le_bytes());
    out.extend_from_slice(&m.span_end.to_le_bytes());
    out.extend_from_slice(&m.pad.to_le_bytes());
}

fn decode_fact_meta_v1(b: &[u8]) -> FactMeta {
    FactMeta {
        fact_id_hash: read_u64_le(b, 0),
        facet_mask: read_u64_le(b, 8),
        block_off: read_u32_le(b, 16),
        block_len: read_u16_le(b, 20),
        kind_flags: read_u16_le(b, 22),
        valid_from: read_i32_le(b, 24),
        valid_to: read_i32_le(b, 28),
        recorded_at: read_i32_le(b, 32),
        title_off: read_u32_le(b, 36),
        title_len: read_u16_le(b, 40),
        source_pack_id: read_u16_le(b, 42),
        span_start: read_u32_le(b, 44),
        span_end: read_u32_le(b, 48),
        pad: read_u32_le(b, 52),
    }
}

fn encode_fact_meta_v2(m: &FactMetaV2, out: &mut Vec<u8>) {
    out.extend_from_slice(&m.fact_id_hash.to_le_bytes());
    out.extend_from_slice(&m.facet_mask.to_le_bytes());
    out.extend_from_slice(&m.block_off_lo.to_le_bytes());
    out.extend_from_slice(&m.block_off_hi.to_le_bytes());
    out.extend_from_slice(&m.block_len.to_le_bytes());
    out.extend_from_slice(&m.kind_flags.to_le_bytes());
    out.extend_from_slice(&m.title_len.to_le_bytes());
    out.extend_from_slice(&m.source_pack_id.to_le_bytes());
    out.extend_from_slice(&m.valid_from.to_le_bytes());
    out.extend_from_slice(&m.valid_to.to_le_bytes());
    out.extend_from_slice(&m.recorded_at.to_le_bytes());
    out.extend_from_slice(&m.title_off.to_le_bytes());
    out.extend_from_slice(&m.span_start.to_le_bytes());
    out.extend_from_slice(&m.content_bloom_and_span_len.to_le_bytes());
}

#[inline]
fn decode_fact_meta_v2(b: &[u8]) -> FactMetaV2 {
    FactMetaV2 {
        fact_id_hash: read_u64_le(b, 0),
        facet_mask: read_u64_le(b, 8),
        block_off_lo: read_u32_le(b, 16),
        block_off_hi: read_u16_le(b, 20),
        block_len: read_u16_le(b, 22),
        kind_flags: read_u16_le(b, 24),
        title_len: read_u16_le(b, 26),
        source_pack_id: read_u32_le(b, 28),
        valid_from: read_i32_le(b, 32),
        valid_to: read_i32_le(b, 36),
        recorded_at: read_i32_le(b, 40),
        title_off: read_u32_le(b, 44),
        span_start: read_u64_le(b, 48),
        content_bloom_and_span_len: read_u64_le(b, 56),
    }
}

fn encode_dict_entry_v1(e: &PostingDictEntry, out: &mut Vec<u8>) {
    out.extend_from_slice(&e.key.to_le_bytes());
    out.extend_from_slice(&e.offset.to_le_bytes());
    out.extend_from_slice(&e.byte_len.to_le_bytes());
    out.extend_from_slice(&e.df.to_le_bytes());
    out.extend_from_slice(&e.num_blocks.to_le_bytes());
    out.extend_from_slice(&e.max_score_bits.to_le_bytes());
}

fn decode_dict_entry_v1_as_v2(b: &[u8]) -> PostingDictEntryV2 {
    PostingDictEntryV2 {
        key: read_u64_le(b, 0),
        offset: read_u64_le(b, 8),
        byte_len: read_u32_le(b, 16) as u64,
        df: read_u32_le(b, 20),
        num_blocks: read_u32_le(b, 24),
        max_score_bits: read_u32_le(b, 28),
        reserved: 0,
    }
}

fn encode_dict_entry_v2(e: &PostingDictEntryV2, out: &mut Vec<u8>) {
    out.extend_from_slice(&e.key.to_le_bytes());
    out.extend_from_slice(&e.offset.to_le_bytes());
    out.extend_from_slice(&e.byte_len.to_le_bytes());
    out.extend_from_slice(&e.df.to_le_bytes());
    out.extend_from_slice(&e.num_blocks.to_le_bytes());
    out.extend_from_slice(&e.max_score_bits.to_le_bytes());
    out.extend_from_slice(&e.reserved.to_le_bytes());
}

#[inline]
fn decode_dict_entry_v2(b: &[u8]) -> PostingDictEntryV2 {
    PostingDictEntryV2 {
        key: read_u64_le(b, 0),
        offset: read_u64_le(b, 8),
        byte_len: read_u64_le(b, 16),
        df: read_u32_le(b, 24),
        num_blocks: read_u32_le(b, 28),
        max_score_bits: read_u32_le(b, 32),
        reserved: read_u32_le(b, 36),
    }
}

/// Build legacy `.bpack` v1 interleaved Block-Max postings and 32B dictionary.
fn build_block_max_channel_v1(
    postings_map: &HashMap<u64, Vec<u32>>,
    doc_count: u64,
    fact_kind_weights: &[f32],
) -> (Vec<u8>, Vec<u8>) {
    let mut keys: Vec<u64> = postings_map.keys().copied().collect();
    keys.sort_unstable();

    let mut dict_bytes = Vec::with_capacity(keys.len() * 32);
    let mut post_bytes = Vec::new();
    let n = doc_count.max(1) as f64;

    for key in keys {
        let docs = &postings_map[&key];
        if docs.is_empty() {
            continue;
        }
        let df = docs.len() as u32;
        let surprisal = (n / df as f64).log2() as f32;
        let start_off = post_bytes.len() as u64;
        let mut global_max: f32 = 0.0;
        let mut num_blocks: u32 = 0;

        for chunk in docs.chunks(BLOCK_SIZE) {
            num_blocks += 1;
            let last_doc = *chunk.last().unwrap();
            let mut block_max: f32 = 0.0;
            for &d in chunk {
                let s = surprisal * fact_kind_weights[d as usize];
                if s > block_max {
                    block_max = s;
                }
            }
            if block_max > global_max {
                global_max = block_max;
            }

            let mut delta_buf = Vec::with_capacity(chunk.len() * 2);
            let mut prev = 0u32;
            for (i, &d) in chunk.iter().enumerate() {
                let delta = if i == 0 { d } else { d - prev };
                write_varint(delta, &mut delta_buf);
                prev = d;
            }

            post_bytes.extend_from_slice(&last_doc.to_le_bytes());
            post_bytes.extend_from_slice(&block_max.to_bits().to_le_bytes());
            post_bytes.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
            post_bytes.extend_from_slice(&(delta_buf.len() as u16).to_le_bytes());
            post_bytes.extend_from_slice(&delta_buf);
        }

        let byte_len = (post_bytes.len() as u64 - start_off) as u32;
        let entry = PostingDictEntry {
            key,
            offset: start_off,
            byte_len,
            df,
            num_blocks,
            max_score_bits: global_max.to_bits(),
        };
        encode_dict_entry_v1(&entry, &mut dict_bytes);
    }

    (dict_bytes, post_bytes)
}

/// Build `.bpack` v2 separated-skip Block-Max postings (`[BlockSkipEntry(12B); B]` + `[varint_payloads]`)
/// and 40B dictionary entries (`u64` byte length).
fn build_block_max_channel_v2(
    postings_map: &HashMap<u64, Vec<u32>>,
    doc_count: u64,
    fact_kind_weights: &[f32],
) -> (Vec<u8>, Vec<u8>) {
    let mut keys: Vec<u64> = postings_map.keys().copied().collect();
    keys.sort_unstable();

    let mut dict_bytes = Vec::with_capacity(keys.len() * 40);
    let mut post_bytes = Vec::new();
    let n = doc_count.max(1) as f64;

    let mut skip_buf: Vec<u8> = Vec::new();
    let mut payload_buf: Vec<u8> = Vec::new();

    for key in keys {
        let docs = &postings_map[&key];
        if docs.is_empty() {
            continue;
        }
        let df = docs.len() as u32;
        let surprisal = (n / df as f64).log2() as f32;
        let start_off = post_bytes.len() as u64;
        let mut global_max: f32 = 0.0;
        let num_blocks = docs.len().div_ceil(BLOCK_SIZE) as u32;

        skip_buf.clear();
        skip_buf.reserve((num_blocks as usize) * 12);
        payload_buf.clear();
        payload_buf.reserve(docs.len() * 2);

        for chunk in docs.chunks(BLOCK_SIZE) {
            let last_doc = *chunk.last().unwrap();
            let mut block_max: f32 = 0.0;
            for &d in chunk {
                let s = surprisal * fact_kind_weights[d as usize];
                if s > block_max {
                    block_max = s;
                }
            }
            if block_max > global_max {
                global_max = block_max;
            }

            let mut prev = 0u32;
            for (i, &d) in chunk.iter().enumerate() {
                let delta = if i == 0 { d } else { d - prev };
                write_varint(delta, &mut payload_buf);
                prev = d;
            }
            let rel_payload_end = payload_buf.len().min(u32::MAX as usize) as u32;
            skip_buf.extend_from_slice(&last_doc.to_le_bytes());
            skip_buf.extend_from_slice(&block_max.to_bits().to_le_bytes());
            skip_buf.extend_from_slice(&rel_payload_end.to_le_bytes());
        }

        post_bytes.extend_from_slice(&skip_buf);
        post_bytes.extend_from_slice(&payload_buf);

        let byte_len = post_bytes.len() as u64 - start_off;
        let entry = PostingDictEntryV2 {
            key,
            offset: start_off,
            byte_len,
            df,
            num_blocks,
            max_score_bits: global_max.to_bits(),
            reserved: 0,
        };
        encode_dict_entry_v2(&entry, &mut dict_bytes);
    }

    (dict_bytes, post_bytes)
}

/// Encode one script's phonetic consonant-skeleton CSR + 2-char prefix/suffix bucket index +
/// delta-varint `dense_id` postings for zero-copy `TAG_PHONETIC_INDEX` lookup.
fn encode_phonetic_subtable(map: &HashMap<String, Vec<u32>>) -> Vec<u8> {
    let mut skels: Vec<(&String, &Vec<u32>)> = map
        .iter()
        .filter(|(k, v)| k.len() >= 2 && !v.is_empty())
        .collect();
    skels.sort_unstable_by(|a, b| a.0.cmp(b.0));

    let num_skels = skels.len() as u32;
    let mut skel_entries = Vec::with_capacity(skels.len() * 24);
    let mut str_pool = Vec::new();
    let mut postings = Vec::new();
    let mut prefix_pairs: Vec<(u16, u32)> = Vec::with_capacity(skels.len());
    let mut suffix_pairs: Vec<(u16, u32)> = Vec::with_capacity(skels.len());

    for (sid, (skel, docs)) in skels.iter().enumerate() {
        let sb = skel.as_bytes();
        let str_off = str_pool.len() as u32;
        let str_len = sb.len().min(u16::MAX as usize) as u16;
        str_pool.extend_from_slice(&sb[..str_len as usize]);

        let post_off = postings.len() as u64;
        let mut prev = 0u32;
        for (i, &d) in docs.iter().enumerate() {
            let delta = if i == 0 { d } else { d - prev };
            write_varint(delta, &mut postings);
            prev = d;
        }
        let post_byte_len = ((postings.len() as u64) - post_off).min(u32::MAX as u64) as u32;
        let df = docs.len() as u32;

        // SkelEntry (24B): str_off(u32), df(u32), post_off(u64), post_byte_len(u32), str_len(u16), pad(u16)
        skel_entries.extend_from_slice(&str_off.to_le_bytes());
        skel_entries.extend_from_slice(&df.to_le_bytes());
        skel_entries.extend_from_slice(&post_off.to_le_bytes());
        skel_entries.extend_from_slice(&post_byte_len.to_le_bytes());
        skel_entries.extend_from_slice(&str_len.to_le_bytes());
        skel_entries.extend_from_slice(&0u16.to_le_bytes());

        let pre2 = u16::from_le_bytes([sb[0], sb[1]]);
        let suf2 = u16::from_le_bytes([sb[sb.len() - 2], sb[sb.len() - 1]]);
        prefix_pairs.push((pre2, sid as u32));
        suffix_pairs.push((suf2, sid as u32));
    }

    fn build_u16_bucket_csr(mut pairs: Vec<(u16, u32)>) -> (u32, Vec<u8>, u32, Vec<u8>) {
        pairs.sort_unstable();
        let mut buckets = Vec::new();
        let mut ids = Vec::with_capacity(pairs.len() * 4);
        let mut i = 0usize;
        let mut num_buckets = 0u32;
        while i < pairs.len() {
            let key = pairs[i].0;
            let start = i;
            while i < pairs.len() && pairs[i].0 == key {
                ids.extend_from_slice(&pairs[i].1.to_le_bytes());
                i += 1;
            }
            let count = (i - start) as u32;
            buckets.extend_from_slice(&key.to_le_bytes());
            buckets.extend_from_slice(&0u16.to_le_bytes());
            buckets.extend_from_slice(&(start as u32).to_le_bytes());
            buckets.extend_from_slice(&count.to_le_bytes());
            num_buckets += 1;
        }
        (num_buckets, buckets, pairs.len() as u32, ids)
    }

    let (num_pre_b, pre_buckets, pre_ids_cnt, pre_ids) = build_u16_bucket_csr(prefix_pairs);
    let (num_suf_b, suf_buckets, suf_ids_cnt, suf_ids) = build_u16_bucket_csr(suffix_pairs);

    let mut out = Vec::with_capacity(
        32 + skel_entries.len()
            + pre_buckets.len()
            + pre_ids.len()
            + suf_buckets.len()
            + suf_ids.len()
            + str_pool.len()
            + postings.len(),
    );
    out.extend_from_slice(&num_skels.to_le_bytes());
    out.extend_from_slice(&num_pre_b.to_le_bytes());
    out.extend_from_slice(&num_suf_b.to_le_bytes());
    out.extend_from_slice(&(skel_entries.len() as u32).to_le_bytes());
    out.extend_from_slice(&pre_ids_cnt.to_le_bytes());
    out.extend_from_slice(&suf_ids_cnt.to_le_bytes());
    out.extend_from_slice(&(str_pool.len() as u32).to_le_bytes());
    out.extend_from_slice(&(postings.len() as u32).to_le_bytes());

    out.extend_from_slice(&skel_entries);
    out.extend_from_slice(&pre_buckets);
    out.extend_from_slice(&pre_ids);
    out.extend_from_slice(&suf_buckets);
    out.extend_from_slice(&suf_ids);
    out.extend_from_slice(&str_pool);
    out.extend_from_slice(&postings);
    out
}

fn encode_phonetic_section(
    kata_map: &HashMap<String, Vec<u32>>,
    ascii_map: &HashMap<String, Vec<u32>>,
) -> Vec<u8> {
    let kata_sub = encode_phonetic_subtable(kata_map);
    let ascii_sub = encode_phonetic_subtable(ascii_map);
    let mut out = Vec::with_capacity(16 + kata_sub.len() + ascii_sub.len());
    out.extend_from_slice(&(kata_sub.len() as u64).to_le_bytes());
    out.extend_from_slice(&(ascii_sub.len() as u64).to_le_bytes());
    out.extend_from_slice(&kata_sub);
    out.extend_from_slice(&ascii_sub);
    out
}

struct ParsedPhoneticSub<'a> {
    num_skels: usize,
    num_pre_b: usize,
    num_suf_b: usize,
    skel_entries: &'a [u8],
    pre_buckets: &'a [u8],
    pre_ids: &'a [u8],
    suf_buckets: &'a [u8],
    suf_ids: &'a [u8],
    str_pool: &'a [u8],
    postings: &'a [u8],
}

impl<'a> ParsedPhoneticSub<'a> {
    fn parse(sub: &'a [u8]) -> Option<Self> {
        if sub.len() < 32 {
            return None;
        }
        let num_skels = read_u32_le(sub, 0) as usize;
        let num_pre_b = read_u32_le(sub, 4) as usize;
        let num_suf_b = read_u32_le(sub, 8) as usize;
        let skel_entries_len = read_u32_le(sub, 12) as usize;
        let pre_ids_cnt = read_u32_le(sub, 16) as usize;
        let suf_ids_cnt = read_u32_le(sub, 20) as usize;
        let str_pool_len = read_u32_le(sub, 24) as usize;
        let postings_len = read_u32_le(sub, 28) as usize;

        if num_skels.checked_mul(24)? != skel_entries_len {
            return None;
        }
        let pre_b_len = num_pre_b.checked_mul(12)?;
        let pre_i_len = pre_ids_cnt.checked_mul(4)?;
        let suf_b_len = num_suf_b.checked_mul(12)?;
        let suf_i_len = suf_ids_cnt.checked_mul(4)?;

        let o1 = 32usize.checked_add(skel_entries_len)?;
        let o2 = o1.checked_add(pre_b_len)?;
        let o3 = o2.checked_add(pre_i_len)?;
        let o4 = o3.checked_add(suf_b_len)?;
        let o5 = o4.checked_add(suf_i_len)?;
        let o6 = o5.checked_add(str_pool_len)?;
        let o7 = o6.checked_add(postings_len)?;
        if o7 > sub.len() {
            return None;
        }
        Some(Self {
            num_skels,
            num_pre_b,
            num_suf_b,
            skel_entries: &sub[32..o1],
            pre_buckets: &sub[o1..o2],
            pre_ids: &sub[o2..o3],
            suf_buckets: &sub[o3..o4],
            suf_ids: &sub[o4..o5],
            str_pool: &sub[o5..o6],
            postings: &sub[o6..o7],
        })
    }

    fn collect_bucket_ids(
        buckets: &[u8],
        num_b: usize,
        ids_buf: &[u8],
        target_key: u16,
        out: &mut Vec<u32>,
    ) {
        let mut lo = 0usize;
        let mut hi = num_b;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let k = read_u16_le(buckets, mid * 12);
            if k < target_key {
                lo = mid + 1;
            } else if k > target_key {
                hi = mid;
            } else {
                let start = read_u32_le(buckets, mid * 12 + 4) as usize;
                let count = read_u32_le(buckets, mid * 12 + 8) as usize;
                if let Some(end) = start.checked_add(count) {
                    if let Some(byte_end) = end.checked_mul(4) {
                        if byte_end <= ids_buf.len() {
                            let byte_start = start * 4;
                            for chunk in ids_buf[byte_start..byte_end].chunks_exact(4) {
                                out.push(u32::from_le_bytes(chunk.try_into().unwrap()));
                            }
                        }
                    }
                }
                return;
            }
        }
    }

    fn skel_record(&self, sid: u32) -> Option<(&'a str, u32, &'a [u8])> {
        let idx = sid as usize;
        if idx >= self.num_skels {
            return None;
        }
        let base = idx * 24;
        let str_off = read_u32_le(self.skel_entries, base) as usize;
        let df = read_u32_le(self.skel_entries, base + 4);
        let post_off = usize::try_from(read_u64_le(self.skel_entries, base + 8)).ok()?;
        let post_len = read_u32_le(self.skel_entries, base + 16) as usize;
        let str_len = read_u16_le(self.skel_entries, base + 20) as usize;

        let str_end = str_off.checked_add(str_len)?;
        let post_end = post_off.checked_add(post_len)?;
        if str_end > self.str_pool.len() || post_end > self.postings.len() {
            return None;
        }
        let s = std::str::from_utf8(&self.str_pool[str_off..str_end]).ok()?;
        Some((s, df, &self.postings[post_off..post_end]))
    }
}

/// Compile an in-memory `Store` + `Index` into `.bpack` v2 bytes.
pub fn compile_to_bytes<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
) -> Vec<u8> {
    compile_to_bytes_with_version(store, index, tokenizer, opts, opts, BPACK_VERSION, None)
}

/// Compile a delta with temporarily pinned bits, retaining only user assignments on major compaction.
pub fn compile_with_pinned_facets<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    layout: &BuildOptions,
    explicit: &BuildOptions,
) -> io::Result<Vec<u8>> {
    validate_facets(store, layout)?;
    Ok(compile_to_bytes_with_version(
        store,
        index,
        tokenizer,
        layout,
        explicit,
        BPACK_VERSION,
        None,
    ))
}

/// Compile an in-memory `Store` + `Index` paired with its verbatim `source_text` into `.bpack` v2 bytes,
/// extracting exact `.bsrc`-aligned parent headings and `<= 96B` guard spans into `TAG_SPAN_SCOPE`.
pub fn compile_to_bytes_with_source<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
    source_text: &str,
) -> Vec<u8> {
    compile_to_bytes_with_version(
        store,
        index,
        tokenizer,
        opts,
        opts,
        BPACK_VERSION,
        Some((source_text, false)),
    )
}

/// Research packs have a separate occurrence index and must never be rewritten by generic compaction.
pub fn compile_research_pack<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    text: &str,
) -> Vec<u8> {
    let opts = BuildOptions::default();
    compile_to_bytes_with_version(
        store,
        index,
        tokenizer,
        &opts,
        &opts,
        BPACK_VERSION,
        Some((text, true)),
    )
}

/// Compile an in-memory `Store` + `Index` into legacy `.bpack` v1 bytes (for backward-compatibility tests).
pub fn compile_to_bytes_v1<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
) -> Vec<u8> {
    compile_to_bytes_with_version(store, index, tokenizer, opts, opts, BPACK_VERSION_V1, None)
}

// Decode aliases on the calling thread: Tokenizer need not be Sync.
// Workers write disjoint rows, consumed in dense ID order by the serializer.
const FEATURE_BATCH: usize = 4096;
type ContentFeatures = (Vec<PhoneticToken>, u64);

fn content_features<T: Tokenizer>(
    tokenizer: &T,
    facts: &[&Fact],
    texts: &[String],
    workers: usize,
) -> Vec<ContentFeatures> {
    let aliases: Vec<Vec<_>> = facts
        .iter()
        .map(|f| {
            f.entities
                .iter()
                .flat_map(|e| &e.alias_token_seqs)
                .chain(&f.predicate_token_seqs)
                .filter(|seq| !seq.is_empty() && !f.block.tokens.is_empty())
                .map(|seq| tokenizer.decode(seq))
                .collect()
        })
        .collect();
    let mut rows = vec![ContentFeatures::default(); facts.len()];
    let fill = |start: usize, chunk: &mut [ContentFeatures]| {
        for (i, row) in (start..).zip(chunk) {
            if facts[i].block.tokens.is_empty() {
                continue;
            }
            if facts[i].superseded_by.is_none() {
                row.0 = crate::reasoning::extract_phonetic_tokens(&texts[i]);
            }
            row.1 = std::iter::once(&texts[i])
                .chain(&aliases[i])
                .fold(0, |mask, text| {
                    mask | crate::reasoning::compute_fact_content_bloom40(text)
                });
        }
    };
    if rows.len() < 256 || workers == 1 {
        fill(0, &mut rows);
    } else {
        std::thread::scope(|scope| {
            let n = rows.len().div_ceil(workers);
            for (i, chunk) in rows.chunks_mut(n).enumerate() {
                let fill = &fill;
                scope.spawn(move || fill(i * n, chunk));
            }
        });
    }
    rows
}

fn compile_to_bytes_with_version<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
    explicit: &BuildOptions,
    format_version: u32,
    source: Option<(&str, bool)>,
) -> Vec<u8> {
    let is_v2 = format_version >= BPACK_VERSION;

    // 1. Canonical deterministic ordering of facts by FactId ascending.
    let mut facts: Vec<&Fact> = store.all_facts().collect();
    facts.sort_unstable_by_key(|f| f.id);

    let num_facts = facts.len() as u32;
    let mut fact_id_to_dense: HashMap<FactId, u32> = HashMap::with_capacity(facts.len());
    for (idx, f) in facts.iter().enumerate() {
        fact_id_to_dense.insert(f.id, idx as u32);
    }

    // 2. Assign 32-bit source pack IDs and facet bits (0..64).
    let mut pack_names: Vec<String> = facts.iter().map(|f| f.source.pack.clone()).collect();
    pack_names.extend(opts.pack_facets.keys().cloned());
    pack_names.sort();
    pack_names.dedup();
    let mut pack_to_id: HashMap<String, u32> = HashMap::with_capacity(pack_names.len());
    let mut pack_to_facet_bit: HashMap<String, u8> = HashMap::with_capacity(pack_names.len());
    let mut facet_table_entries: Vec<(u8, String)> = Vec::with_capacity(pack_names.len());
    for (idx, name) in pack_names.iter().enumerate() {
        pack_to_id.insert(name.clone(), idx as u32);
        let bit = opts
            .pack_facets
            .get(name)
            .copied()
            .unwrap_or((idx % 64) as u8);
        pack_to_facet_bit.insert(name.clone(), bit);
        facet_table_entries.push((bit, name.clone()));
    }

    // Determine whether all tokens fit in packed u24 (3 bytes/token).
    let use_u24 = is_v2
        && facts
            .iter()
            .all(|f| f.block.tokens.iter().all(|&t| t <= U24_MAX));

    // 3. Build StringPool, TokenArena, FactMeta[], per-fact weights, and v2 PhoneticIndex.
    let mut string_pool: Vec<u8> = Vec::new();
    let mut token_arena: Vec<u8> = Vec::new();
    let mut fact_metas: Vec<u8> = Vec::with_capacity(facts.len() * if is_v2 { 64 } else { 56 });
    let mut fact_kind_weights: Vec<f32> = Vec::with_capacity(facts.len());
    let mut token_word_offset: u64 = 0;

    let mut kata_phon_map: HashMap<String, Vec<u32>> = HashMap::new();
    let mut ascii_phon_map: HashMap<String, Vec<u32>> = HashMap::new();

    // Pre-decode v2 fact token blocks once so content_bloom40, PhoneticIndex, and TAG_SPAN_SCOPE
    // share the decoded text with zero extra BPE decode calls.
    let decoded_v2_stmts: Vec<String> = if is_v2 {
        facts
            .iter()
            .map(|f| {
                if f.block.tokens.is_empty() {
                    String::new()
                } else {
                    tokenizer.decode(&f.block.tokens)
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    let scope_records: Vec<SpanScopeRecord> = if is_v2 {
        if let Some((src, _)) = source {
            let spans: Vec<(usize, usize)> = facts.iter().map(|f| f.source.span).collect();
            let subj_hints: Vec<Option<&str>> =
                facts.iter().map(|f| f.subject.as_deref()).collect();
            let mut batch = extract_span_scopes_batch(src, &spans, Some(&subj_hints));
            for (idx, f) in facts.iter().enumerate() {
                let (s, e) = f.source.span;
                let valid_in_src =
                    s < e && e <= src.len() && src.is_char_boundary(s) && src.is_char_boundary(e);
                if !valid_in_src {
                    batch[idx] = build_scope_record_from_decoded_fact(
                        &decoded_v2_stmts[idx],
                        (0, 0),
                        None,
                        f.subject.as_deref(),
                    );
                }
            }
            batch
        } else {
            // Infer per-pack `.bsrc` heading spans when all non-empty direct spans in a pack form
            // a single disjoint coordinate space (as produced by `SentenceAtomizer` / `babelea export`).
            let num_packs = pack_names.len();
            let mut pack_direct_spans: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_packs];
            let mut pack_headings: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_packs];
            for (idx, f) in facts.iter().enumerate() {
                let Some(&pid) = pack_to_id.get(&f.source.pack) else {
                    continue;
                };
                let p = pid as usize;
                let (s, e) = f.source.span;
                if f.derived_from.is_empty() && s < e {
                    pack_direct_spans[p].push((s, e));
                    let dec = &decoded_v2_stmts[idx];
                    if dec.len() == e - s {
                        if let Some((rel_hs, rel_he)) = parse_heading_line_rel(dec) {
                            pack_headings[p].push((s + rel_hs, s + rel_he));
                        }
                    }
                }
            }
            let mut valid_pack_headings: Vec<Option<Vec<(usize, usize)>>> =
                Vec::with_capacity(num_packs);
            for p in 0..num_packs {
                let spans = &mut pack_direct_spans[p];
                spans.sort_unstable();
                spans.dedup();
                let disjoint = spans.windows(2).all(|w| w[0].1 <= w[1].0);
                if disjoint && !pack_headings[p].is_empty() {
                    let mut hs = std::mem::take(&mut pack_headings[p]);
                    hs.sort_unstable();
                    hs.dedup();
                    valid_pack_headings.push(Some(hs));
                } else {
                    valid_pack_headings.push(None);
                }
            }

            facts
                .iter()
                .enumerate()
                .map(|(idx, f)| {
                    let pid = pack_to_id.get(&f.source.pack).copied().unwrap_or(0) as usize;
                    let headings = valid_pack_headings.get(pid).and_then(|opt| opt.as_deref());
                    build_scope_record_from_decoded_fact(
                        &decoded_v2_stmts[idx],
                        f.source.span,
                        headings,
                        f.subject.as_deref(),
                    )
                })
                .collect()
        }
    } else {
        Vec::new()
    };

    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    let mut features = Vec::new().into_iter();
    for (dense_idx, f) in facts.iter().enumerate() {
        let dense_id = dense_idx as u32;
        let kw = kind_weight(f.kind) as f32;
        fact_kind_weights.push(kw);

        let block_off64 = token_word_offset.min(U48_MAX);
        let block_len = f.block.tokens.len().min(u16::MAX as usize) as u16;
        if use_u24 {
            for &tok in &f.block.tokens[..block_len as usize] {
                let le = tok.to_le_bytes();
                token_arena.push(le[0]);
                token_arena.push(le[1]);
                token_arena.push(le[2]);
            }
        } else {
            for &tok in &f.block.tokens[..block_len as usize] {
                token_arena.extend_from_slice(&tok.to_le_bytes());
            }
        }
        token_word_offset = token_word_offset.saturating_add(block_len as u64);

        let (title_off, title_len) = if let Some(ref t) = f.source.title {
            let off = string_pool.len().min(u32::MAX as usize) as u32;
            let bytes = truncate_utf8_bytes(t, u16::MAX as usize);
            string_pool.extend_from_slice(bytes);
            (off, bytes.len() as u16)
        } else {
            (0, 0)
        };

        let mut flags = fact_kind_code(f.kind);
        if !f.derived_from.is_empty() {
            flags |= FLAG_DERIVED;
        }
        if f.validity_explicit {
            flags |= FLAG_EXPLICIT_VALIDITY;
        }
        if f.superseded_by.is_some() {
            flags |= FLAG_SUPERSEDED;
        }

        let facet_bit = *pack_to_facet_bit.get(&f.source.pack).unwrap_or(&0);
        let facet_mask = 1u64 << (facet_bit & 63);
        let source_pack_id = *pack_to_id.get(&f.source.pack).unwrap_or(&0);

        if is_v2 {
            if features.len() == 0 {
                let end = (dense_idx + FEATURE_BATCH).min(facts.len());
                features = content_features(
                    tokenizer,
                    &facts[dense_idx..end],
                    &decoded_v2_stmts[dense_idx..end],
                    workers,
                )
                .into_iter();
            }
            let (phonetics, content_bloom40) = features.next().expect("one row per fact");
            for pt in phonetics {
                let map = if pt.is_katakana {
                    &mut kata_phon_map
                } else {
                    &mut ascii_phon_map
                };
                map.entry(pt.skeleton).or_default().push(dense_id);
            }

            let span_start = f.source.span.0 as u64;
            let raw_span_len = f.source.span.1.saturating_sub(f.source.span.0);
            let span_len24 = (raw_span_len as u64).min(U24_MAX as u64);
            let content_bloom_and_span_len = (content_bloom40 << 24) | span_len24;

            let meta_v2 = FactMetaV2 {
                fact_id_hash: f.id,
                facet_mask,
                block_off_lo: (block_off64 & 0xffff_ffff) as u32,
                block_off_hi: ((block_off64 >> 32) & 0xffff) as u16,
                block_len,
                kind_flags: flags,
                title_len,
                source_pack_id,
                valid_from: encode_day(f.valid_from),
                valid_to: encode_day(f.valid_to),
                recorded_at: encode_day(Some(f.recorded_at)),
                title_off,
                span_start,
                content_bloom_and_span_len,
            };
            encode_fact_meta_v2(&meta_v2, &mut fact_metas);
        } else {
            let meta_v1 = FactMeta {
                fact_id_hash: f.id,
                facet_mask,
                block_off: block_off64.min(u32::MAX as u64) as u32,
                block_len,
                kind_flags: flags,
                valid_from: encode_day(f.valid_from),
                valid_to: encode_day(f.valid_to),
                recorded_at: encode_day(Some(f.recorded_at)),
                title_off,
                title_len,
                source_pack_id: source_pack_id.min(u16::MAX as u32) as u16,
                span_start: f.source.span.0.min(u32::MAX as usize) as u32,
                span_end: f.source.span.1.min(u32::MAX as usize) as u32,
                pad: 0,
            };
            encode_fact_meta_v1(&meta_v1, &mut fact_metas);
        }
    }

    if use_u24 && !token_arena.is_empty() {
        // 1 trailing zero byte allows branchless 4-byte little-endian reads on the last u24 token.
        token_arena.push(0);
    }

    // 4. Build Block-Max postings for Token, Word, and Entity channels.
    let mut tok_postings: HashMap<u64, Vec<u32>> = HashMap::new();
    for (&tok, ids) in &index.postings {
        let mut dense: Vec<u32> = ids
            .iter()
            .filter_map(|id| fact_id_to_dense.get(id).copied())
            .collect();
        dense.sort_unstable();
        dense.dedup();
        if !dense.is_empty() {
            tok_postings.insert(tok as u64, dense);
        }
    }
    let (tok_dict, tok_post) = if is_v2 {
        build_block_max_channel_v2(&tok_postings, index.doc_count, &fact_kind_weights)
    } else {
        build_block_max_channel_v1(&tok_postings, index.doc_count, &fact_kind_weights)
    };

    let mut word_postings: HashMap<u64, Vec<u32>> = HashMap::new();
    for (&wh, ids) in &index.word_postings {
        let mut dense: Vec<u32> = ids
            .iter()
            .filter_map(|id| fact_id_to_dense.get(id).copied())
            .collect();
        dense.sort_unstable();
        dense.dedup();
        if !dense.is_empty() {
            word_postings.insert(wh, dense);
        }
    }
    let (word_dict, word_post) = if is_v2 {
        build_block_max_channel_v2(&word_postings, index.doc_count, &fact_kind_weights)
    } else {
        build_block_max_channel_v1(&word_postings, index.doc_count, &fact_kind_weights)
    };

    let mut ent_postings: HashMap<u64, Vec<u32>> = HashMap::new();
    for (surf, ids) in &index.entity_postings {
        let key = fnv1a(surf.to_lowercase().as_bytes());
        let entry = ent_postings.entry(key).or_default();
        for id in ids {
            if let Some(&d) = fact_id_to_dense.get(id) {
                entry.push(d);
            }
        }
    }
    for v in ent_postings.values_mut() {
        v.sort_unstable();
        v.dedup();
    }
    let num_entities = ent_postings.len() as u32;
    let (ent_dict, ent_post) = if is_v2 {
        build_block_max_channel_v2(&ent_postings, index.doc_count, &fact_kind_weights)
    } else {
        build_block_max_channel_v1(&ent_postings, index.doc_count, &fact_kind_weights)
    };

    // 5. Build Alias & Predicate CSR:
    let mut alias_offsets: Vec<u64> = Vec::with_capacity(facts.len() + 1);
    let mut alias_payload: Vec<u8> = Vec::new();
    for f in &facts {
        alias_offsets.push(alias_payload.len() as u64);
        for ent in &f.entities {
            for seq in &ent.alias_token_seqs {
                if seq.is_empty() || seq.len() > u16::MAX as usize {
                    continue;
                }
                alias_payload.push(0u8);
                alias_payload.extend_from_slice(&(seq.len() as u16).to_le_bytes());
                for &t in seq {
                    alias_payload.extend_from_slice(&t.to_le_bytes());
                }
            }
        }
        for seq in &f.predicate_token_seqs {
            if seq.is_empty() || seq.len() > u16::MAX as usize {
                continue;
            }
            alias_payload.push(1u8);
            alias_payload.extend_from_slice(&(seq.len() as u16).to_le_bytes());
            for &t in seq {
                alias_payload.extend_from_slice(&t.to_le_bytes());
            }
        }
    }
    alias_offsets.push(alias_payload.len() as u64);
    let alias_u64 = is_v2 && alias_payload.len() > (u32::MAX as usize);
    let mut alias_csr = Vec::with_capacity(
        alias_offsets.len() * if alias_u64 { 8 } else { 4 } + alias_payload.len(),
    );
    if alias_u64 {
        for off in alias_offsets {
            alias_csr.extend_from_slice(&off.to_le_bytes());
        }
    } else {
        for off in alias_offsets {
            alias_csr.extend_from_slice(&(off.min(u32::MAX as u64) as u32).to_le_bytes());
        }
    }
    alias_csr.extend_from_slice(&alias_payload);

    // 6. Build RelationGraph CSR (sorted by src_entity_hash ascending for O(log E) range lookup).
    let mut rel_edges: Vec<CompactRelationEdge> = Vec::new();
    for (idx, f) in facts.iter().enumerate() {
        if f.superseded_by.is_some() {
            continue;
        }
        if let Some(ref rel) = f.relation {
            let src_h = fnv1a(rel.subject.to_lowercase().as_bytes());
            let dst_h = fnv1a(rel.object.to_lowercase().as_bytes());
            let rk = rel_kind_code(rel.kind);
            rel_edges.push(CompactRelationEdge {
                src_entity_hash: src_h,
                dst_entity_hash: dst_h,
                fact_dense_id: idx as u32,
                rel_kind: rk,
                direction: 0,
                pad: 0,
            });
            rel_edges.push(CompactRelationEdge {
                src_entity_hash: dst_h,
                dst_entity_hash: src_h,
                fact_dense_id: idx as u32,
                rel_kind: rk,
                direction: 1,
                pad: 0,
            });
        }
    }
    rel_edges.sort_unstable_by_key(|e| (e.src_entity_hash, e.direction, e.fact_dense_id));
    let mut rel_csr = Vec::with_capacity(rel_edges.len() * 24);
    for e in &rel_edges {
        rel_csr.extend_from_slice(&e.src_entity_hash.to_le_bytes());
        rel_csr.extend_from_slice(&e.dst_entity_hash.to_le_bytes());
        rel_csr.extend_from_slice(&e.fact_dense_id.to_le_bytes());
        rel_csr.push(e.rel_kind);
        rel_csr.push(e.direction);
        rel_csr.extend_from_slice(&e.pad.to_le_bytes());
    }

    // 7. Build Facet table section: [count: u32] repeated [(bit: u8, name_len: u16, name_utf8)]
    let mut facet_table = Vec::new();
    facet_table.extend_from_slice(&(facet_table_entries.len() as u32).to_le_bytes());
    for (bit, name) in &facet_table_entries {
        let nb = truncate_utf8_bytes(name, u16::MAX as usize);
        facet_table.push(*bit);
        facet_table.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        facet_table.extend_from_slice(nb);
    }

    // 8. Assemble file with 64-byte section alignment.
    let mut sections_data: Vec<(u32, Vec<u8>)> = vec![
        (TAG_FACT_META, fact_metas),
        (TAG_TOKEN_ARENA, token_arena),
        (TAG_TOKEN_DICT, tok_dict),
        (TAG_TOKEN_POSTINGS, tok_post),
        (TAG_WORD_DICT, word_dict),
        (TAG_WORD_POSTINGS, word_post),
        (TAG_ENTITY_DICT, ent_dict),
        (TAG_ENTITY_POSTINGS, ent_post),
        (TAG_ALIAS_CSR, alias_csr),
        (TAG_RELATION_CSR, rel_csr),
        (TAG_STRING_POOL, string_pool),
        (TAG_FACET_TABLE, facet_table),
    ];
    if is_v2 {
        let shard_bloom = build_shard_bloom_from_maps(
            tok_postings.keys().copied(),
            kata_phon_map.keys(),
            ascii_phon_map.keys(),
        );
        sections_data.push((
            TAG_PHONETIC_INDEX,
            encode_phonetic_section(&kata_phon_map, &ascii_phon_map),
        ));
        sections_data.push((TAG_SHARD_BLOOM, shard_bloom));
        sections_data.push((TAG_SPAN_SCOPE, encode_scope_section(&scope_records)));
    }

    if let Some((src, research)) = source {
        sections_data.push((
            TAG_SOURCE_SHA256,
            crate::crypto::hash256(src.as_bytes()).to_vec(),
        ));
        if research {
            sections_data.push((TAG_RESEARCH, vec![1]));
        }
    }
    record_explicit_facets(&mut sections_data, &facet_table_entries, explicit);
    let num_sections = sections_data.len() as u32;
    let dir_bytes_len = sections_data.len() * 24;
    let dir_end = 64 + dir_bytes_len;
    let mut out = vec![0u8; dir_end];
    pad_to_align(&mut out, SECTION_ALIGN);

    let mut dir_entries: Vec<SectionEntry> = Vec::with_capacity(sections_data.len());
    for (tag, data) in sections_data {
        pad_to_align(&mut out, SECTION_ALIGN);
        let offset = out.len() as u64;
        let length = data.len() as u64;
        out.extend_from_slice(&data);
        dir_entries.push(SectionEntry {
            tag,
            reserved: 0,
            offset,
            length,
        });
    }

    // Write section directory immediately after 64B header.
    for (i, entry) in dir_entries.iter().enumerate() {
        let base = 64 + i * 24;
        out[base..base + 4].copy_from_slice(&entry.tag.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&entry.reserved.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&entry.offset.to_le_bytes());
        out[base + 16..base + 24].copy_from_slice(&entry.length.to_le_bytes());
    }

    let mut hdr_flags = 0u32;
    if is_v2 {
        hdr_flags |= BPACK_FLAG_SEPARATED_SKIP | BPACK_FLAG_HEADER_CRC_O1;
        if use_u24 {
            hdr_flags |= BPACK_FLAG_ARENA_U24;
        }
        if alias_u64 {
            hdr_flags |= BPACK_FLAG_ALIAS_U64;
        }
    }

    let mut header = BpackHeader {
        magic: if is_v2 { BPACK_MAGIC } else { BPACK_MAGIC_V1 },
        version: if is_v2 {
            BPACK_VERSION
        } else {
            BPACK_VERSION_V1
        },
        flags: hdr_flags,
        tokenizer_hash: fnv1a(tokenizer.id().as_bytes()),
        num_facts,
        num_entities,
        num_sections,
        reserved: 0,
        doc_count: index.doc_count,
        checksum: 0,
        pad: 0,
    };
    write_header(&header, &mut out[0..64]);
    if is_v2 {
        header.checksum = compute_v2_header_checksum(&out, dir_end);
        header.pad = compute_v2_payload_checksum(&out, dir_end);
    } else {
        header.checksum = compute_v1_checksum(&out);
    }
    write_header(&header, &mut out[0..64]);
    out
}

/// Write a compiled `.bpack` v2 file atomically to disk.
pub fn write_bpack<T: Tokenizer>(
    path: &Path,
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
) -> io::Result<usize> {
    if let Some(source) = BsrcStore::for_pack(path)? {
        return write_bpack_with_source(path, store, index, tokenizer, opts, source.as_str());
    }
    validate_facets(store, opts)?;
    let bytes = compile_to_bytes(store, index, tokenizer, opts);
    write_atomic_bytes(path, &bytes)?;
    Ok(bytes.len())
}

/// Write a compiled `.bpack` v2 file paired with verbatim `source_text` atomically to disk,
/// populating `TAG_SPAN_SCOPE` directly from `source_text` spans and headings.
pub fn write_bpack_with_source<T: Tokenizer>(
    path: &Path,
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
    source_text: &str,
) -> io::Result<usize> {
    validate_facets(store, opts)?;
    let bytes = compile_to_bytes_with_source(store, index, tokenizer, opts, source_text);
    write_atomic_bytes(path, &bytes)?;
    Ok(bytes.len())
}

/// Write a legacy `.bpack` v1 file atomically to disk (for backward-compatibility tests).
pub fn write_bpack_v1<T: Tokenizer>(
    path: &Path,
    store: &Store,
    index: &Index,
    tokenizer: &T,
    opts: &BuildOptions,
) -> io::Result<usize> {
    validate_facets(store, opts)?;
    let bytes = compile_to_bytes_v1(store, index, tokenizer, opts);
    write_atomic_bytes(path, &bytes)?;
    Ok(bytes.len())
}

impl Bpack {
    /// Open a `.bpack` file (v1 or v2) via read-only `mmap`.
    ///
    /// On `.bpack` v2 `mmap` opens, validates magic, version, file size, section bounds,
    /// and the $O(1)$ header + directory checksum in `< 50 µs` without page-faulting payload
    /// sections (call [`Bpack::verify_integrity`] for an explicit full-payload FNV-1a scan).
    pub fn open(path: &Path) -> io::Result<Self> {
        let backing = mmap_readonly(path)?;
        Self::from_backing(backing, false)
    }

    /// Map a pack only after verifying the complete payload.
    pub fn open_verified(path: &Path) -> io::Result<Self> {
        Self::from_backing(mmap_readonly(path)?, true)
    }

    /// Construct a `Bpack` directly from owned bytes, verifying full header and payload integrity.
    pub fn from_bytes(bytes: Vec<u8>) -> io::Result<Self> {
        Self::from_backing(Backing::owned(bytes), true)
    }

    fn from_backing(backing: Backing, verify_full_payload: bool) -> io::Result<Self> {
        let buf = backing.as_slice();
        let header = parse_header(buf)?;

        let dir_end = (header.num_sections as usize)
            .checked_mul(24)
            .and_then(|n| n.checked_add(64))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "section directory overflow")
            })?;
        if dir_end > buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated section directory",
            ));
        }

        if header.version == BPACK_VERSION_V1 {
            let expected_checksum = compute_v1_checksum(buf);
            if header.checksum != expected_checksum {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupted .bpack v1 checksum",
                ));
            }
        } else {
            let expected_hdr_crc = compute_v2_header_checksum(buf, dir_end);
            if header.checksum != expected_hdr_crc {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupted .bpack v2 header/directory checksum",
                ));
            }
            if verify_full_payload {
                let expected_pay_crc = compute_v2_payload_checksum(buf, dir_end);
                if header.pad != expected_pay_crc {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "corrupted .bpack v2 payload checksum",
                    ));
                }
            }
        }

        let mut sections = HashMap::with_capacity(header.num_sections as usize);
        for i in 0..(header.num_sections as usize) {
            let base = 64 + i * 24;
            let tag = read_u32_le(buf, base);
            let raw_off = read_u64_le(buf, base + 8);
            let raw_len = read_u64_le(buf, base + 16);
            let off = usize::try_from(raw_off).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("section {tag} offset overflow"),
                )
            })?;
            let len = usize::try_from(raw_len).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("section {tag} length overflow"),
                )
            })?;
            if off.checked_add(len).is_none_or(|end| end > buf.len()) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("section {tag} out of bounds"),
                ));
            }
            if off < dir_end || sections.insert(tag, (off, len)).is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "overlapping header or duplicate section",
                ));
            }
        }

        // v1/v2 embed block offsets in fixed-size fact records. Alias CSR
        // has a separate offset per fact plus a sentinel.
        let n = u64::from(header.num_facts);
        let stride = if header.version == BPACK_VERSION_V1 {
            56
        } else {
            64
        };
        let section_len = |tag| sections.get(&tag).map_or(0, |&(_, len)| len as u64);
        let alias_width = if header.flags & BPACK_FLAG_ALIAS_U64 != 0 {
            8
        } else {
            4
        };
        if n.checked_mul(stride) != Some(section_len(TAG_FACT_META))
            || (n > 0
                && (section_len(TAG_ALIAS_CSR) < (n + 1) * alias_width
                    || !sections.contains_key(&TAG_TOKEN_ARENA)))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid fact metadata or arena directory",
            ));
        }
        // Check the terminal block extent without scanning the mmap.
        if n > 0 {
            let (off, len) = sections[&TAG_FACT_META];
            let last = &buf[off + len - stride as usize..off + len];
            let (start, count) = if header.version == BPACK_VERSION_V1 {
                let m = decode_fact_meta_v1(last);
                (u64::from(m.block_off), m.block_len)
            } else {
                let m = decode_fact_meta_v2(last);
                (m.block_offset(), m.block_len)
            };
            let width = if header.flags & BPACK_FLAG_ARENA_U24 != 0 {
                3
            } else {
                4
            };
            // Empty blocks consume no arena space. The fixed-stride metadata
            // above already bounds the fact count independently of token count.
            if (start + u64::from(count)) * width > section_len(TAG_TOKEN_ARENA) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated token arena",
                ));
            }
        }

        if let Some(&(_off, len)) = sections.get(&TAG_SPAN_SCOPE) {
            let expected_len = (header.num_facts as usize)
                .checked_mul(SPAN_SCOPE_RECORD_BYTES)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "TAG_SPAN_SCOPE length overflow")
                })?;
            if len != expected_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "TAG_SPAN_SCOPE length {len} != num_facts * {SPAN_SCOPE_RECORD_BYTES} ({expected_len})"
                    ),
                ));
            }
        }

        // Parse facet table for human-readable inspection and facet_mask lookup.
        let mut facet_names = Vec::new();
        if let Some(&(off, len)) = sections.get(&TAG_FACET_TABLE) {
            let invalid = || io::Error::new(io::ErrorKind::InvalidData, "malformed facet table");
            let sec = &buf[off..off + len];
            if len < 4 {
                return Err(invalid());
            }
            let mut pos = 4usize;
            for _ in 0..read_u32_le(sec, 0) {
                let field = sec.get(pos..pos + 3).ok_or_else(invalid)?;
                let bit = field[0];
                let nlen = read_u16_le(field, 1) as usize;
                pos += 3;
                let name = std::str::from_utf8(sec.get(pos..pos + nlen).ok_or_else(invalid)?)
                    .map_err(|_| invalid())?;
                validate_facet(name, bit).map_err(|_| invalid())?;
                facet_names.push((bit, name.to_owned()));
                pos += nlen;
            }
            if pos != len {
                return Err(invalid());
            }
        }
        if let Some(&(off, len)) = sections.get(&TAG_EXPLICIT_FACETS) {
            if len != facet_names.len() || buf[off..off + len].iter().any(|&flag| flag > 1) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid explicit facet flags",
                ));
            }
        }

        Ok(Self {
            backing,
            header,
            sections,
            facet_names,
            superseded: Default::default(),
            generation: Default::default(),
            overlaps: Default::default(),
        })
    }

    /// Explicitly verify both the $O(1)$ header checksum and full-file payload FNV-1a checksum.
    pub fn verify_integrity(&self) -> io::Result<()> {
        let buf = self.backing.as_slice();
        if self.header.version == BPACK_VERSION_V1 {
            if self.header.checksum != compute_v1_checksum(buf) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupted .bpack v1 checksum",
                ));
            }
            return Ok(());
        }
        let dir_end = (self.header.num_sections as usize)
            .checked_mul(24)
            .and_then(|n| n.checked_add(64))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "directory overflow"))?;
        if self.header.checksum != compute_v2_header_checksum(buf, dir_end) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted .bpack v2 header checksum",
            ));
        }
        if self.header.pad != compute_v2_payload_checksum(buf, dir_end) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "corrupted .bpack v2 payload checksum",
            ));
        }
        Ok(())
    }

    pub fn header(&self) -> &BpackHeader {
        &self.header
    }

    #[inline]
    pub fn version(&self) -> u32 {
        self.header.version
    }

    #[inline]
    pub fn is_u24_arena(&self) -> bool {
        (self.header.flags & BPACK_FLAG_ARENA_U24) != 0
    }

    #[inline]
    pub fn token_arena_byte_len(&self) -> usize {
        self.section_slice(TAG_TOKEN_ARENA).len()
    }

    #[inline]
    pub fn has_separated_skip(&self) -> bool {
        (self.header.flags & BPACK_FLAG_SEPARATED_SKIP) != 0
    }

    #[inline]
    pub fn has_content_bloom(&self) -> bool {
        self.header.version >= BPACK_VERSION
    }

    #[inline]
    pub fn has_phonetic_index(&self) -> bool {
        self.sections.contains_key(&TAG_PHONETIC_INDEX)
    }

    #[inline]
    pub fn has_shard_bloom(&self) -> bool {
        self.section_slice(TAG_SHARD_BLOOM).len() >= SHARD_BLOOM_BYTES
    }

    /// Returns `true` if this pack carries a `TAG_SPAN_SCOPE` (`tag = 15`) section.
    #[inline]
    pub fn has_span_scope(&self) -> bool {
        self.sections.contains_key(&TAG_SPAN_SCOPE)
    }

    /// Raw zero-copy slice of the `TAG_SPAN_SCOPE` section (`&[]` on legacy v1/v2 shards without tag 15).
    #[inline]
    pub fn raw_span_scope_slice(&self) -> &[u8] {
        self.section_slice(TAG_SPAN_SCOPE)
    }

    /// $O(1)$ zero-heap lookup of a fact's 16-byte [`SpanScopeRecord`] from `TAG_SPAN_SCOPE`.
    /// Returns `None` if `dense_id >= num_facts` or if this shard predates `TAG_SPAN_SCOPE`.
    #[inline]
    pub fn fact_span_scope(&self, dense_id: u32) -> Option<SpanScopeRecord> {
        if dense_id >= self.header.num_facts {
            return None;
        }
        decode_scope_record_at(self.section_slice(TAG_SPAN_SCOPE), dense_id)
    }

    /// $O(1)$ lookup of a fact's [`SpanScopeRecord`], returning `SpanScopeRecord::default()`
    /// transparently for legacy v1/v2 shards without `TAG_SPAN_SCOPE`.
    #[inline]
    pub fn fact_span_scope_or_default(&self, dense_id: u32) -> SpanScopeRecord {
        self.fact_span_scope(dense_id).unwrap_or_default()
    }

    #[inline]
    pub(crate) fn raw_span_scope_record_bytes(&self, dense_id: u32) -> Option<&[u8]> {
        if dense_id >= self.header.num_facts {
            return None;
        }
        let sec = self.section_slice(TAG_SPAN_SCOPE);
        let s = (dense_id as usize).checked_mul(SPAN_SCOPE_RECORD_BYTES)?;
        let e = s.checked_add(SPAN_SCOPE_RECORD_BYTES)?;
        sec.get(s..e)
    }

    /// $O(1)$ zero-false-negative check whether `token` may exist in this shard's `TokenDict`.
    #[inline]
    pub fn bloom_contains_token(&self, token: TokenId) -> bool {
        shard_bloom_test(self.section_slice(TAG_SHARD_BLOOM), 1, token as u64)
    }

    /// $O(|Q|)$ check whether at least one token in `query_tokens` may exist in this shard.
    #[inline]
    pub fn bloom_might_match_tokens(&self, query_tokens: &[TokenId]) -> bool {
        if self.header.num_facts == 0 {
            return false;
        }
        let bloom = self.section_slice(TAG_SHARD_BLOOM);
        if bloom.len() < SHARD_BLOOM_BYTES {
            return true;
        }
        query_tokens
            .iter()
            .any(|&t| shard_bloom_test(bloom, 1, t as u64))
    }

    /// $O(|Q|)$ zero-false-negative check whether any cross-script phonetic skeleton in `q_phon`
    /// shares a 2-char prefix or suffix bucket in this shard.
    #[inline]
    pub fn bloom_might_match_phonetics(&self, q_phon: &[PhoneticToken]) -> bool {
        if self.header.num_facts == 0 || q_phon.is_empty() {
            return false;
        }
        if !self.has_phonetic_index() {
            return true;
        }
        let bloom = self.section_slice(TAG_SHARD_BLOOM);
        if bloom.len() < SHARD_BLOOM_BYTES {
            return true;
        }
        for qt in q_phon {
            let qb = qt.skeleton.as_bytes();
            if qb.len() < 2 {
                continue;
            }
            let target_domain = if qt.is_katakana { 3 } else { 2 };
            let pre2 = u16::from_le_bytes([qb[0], qb[1]]) as u64;
            let suf2 = (u16::from_le_bytes([qb[qb.len() - 2], qb[qb.len() - 1]]) as u64) | 0x1_0000;
            if shard_bloom_test(bloom, target_domain, pre2)
                || shard_bloom_test(bloom, target_domain, suf2)
            {
                return true;
            }
        }
        false
    }

    pub fn phonetic_has_katakana(&self) -> bool {
        let sec = self.section_slice(TAG_PHONETIC_INDEX);
        if sec.len() < 16 {
            return false;
        }
        let Some(kata_len) = usize::try_from(read_u64_le(sec, 0)).ok() else {
            return false;
        };
        if kata_len < 4 || 16usize.checked_add(kata_len).is_none_or(|e| e > sec.len()) {
            return false;
        }
        read_u32_le(sec, 16) > 0
    }

    pub fn num_facts(&self) -> u32 {
        self.header.num_facts
    }

    pub fn doc_count(&self) -> u64 {
        self.header.doc_count
    }

    pub fn verify_tokenizer<T: Tokenizer>(&self, tokenizer: &T) -> bool {
        fnv1a(tokenizer.id().as_bytes()) == self.header.tokenizer_hash
    }

    pub fn is_research(&self) -> bool {
        self.sections.contains_key(&TAG_RESEARCH)
    }

    pub fn facet_names(&self) -> &[(u8, String)] {
        &self.facet_names
    }

    /// Legacy packs only expose bit positions, so infer non-sequential overrides there.
    pub fn explicit_facets(&self) -> impl Iterator<Item = (&str, u8)> {
        let flags = self.section_slice(TAG_EXPLICIT_FACETS);
        self.facet_names
            .iter()
            .enumerate()
            .filter_map(move |(id, (bit, name))| {
                let explicit = flags
                    .get(id)
                    .map_or(*bit != (id % 64) as u8, |&flag| flag == 1);
                explicit.then_some((name.as_str(), *bit))
            })
    }

    /// Resolve a pack name to its single-bit `facet_mask`.
    pub fn facet_mask_for_pack(&self, pack_name: &str) -> Option<u64> {
        self.facet_names
            .iter()
            .find(|(_, name)| name == pack_name)
            .map(|(bit, _)| 1u64 << (*bit & 63))
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.backing.as_slice()
    }

    pub fn section_slice(&self, tag: u32) -> &[u8] {
        match self.sections.get(&tag) {
            Some(&(off, len)) => &self.backing.as_slice()[off..off + len],
            None => &[],
        }
    }

    /// O(1) lookup of a fact's 64-byte v2 metadata by dense id (lifting v1 56B records transparently).
    #[inline]
    pub fn fact_meta_v2(&self, dense_id: u32) -> Option<FactMetaV2> {
        if dense_id >= self.header.num_facts {
            return None;
        }
        let sec = self.section_slice(TAG_FACT_META);
        if self.header.version >= BPACK_VERSION {
            let off = (dense_id as usize).checked_mul(64)?;
            let end = off.checked_add(64)?;
            if end > sec.len() {
                return None;
            }
            Some(decode_fact_meta_v2(&sec[off..end]))
        } else {
            let off = (dense_id as usize).checked_mul(56)?;
            let end = off.checked_add(56)?;
            if end > sec.len() {
                return None;
            }
            let m = decode_fact_meta_v1(&sec[off..end]);
            let span_len = m.span_end.saturating_sub(m.span_start).min(U24_MAX) as u64;
            Some(FactMetaV2 {
                fact_id_hash: m.fact_id_hash,
                facet_mask: m.facet_mask,
                block_off_lo: m.block_off,
                block_off_hi: 0,
                block_len: m.block_len,
                kind_flags: m.kind_flags,
                title_len: m.title_len,
                source_pack_id: m.source_pack_id as u32,
                valid_from: m.valid_from,
                valid_to: m.valid_to,
                recorded_at: m.recorded_at,
                title_off: m.title_off,
                span_start: m.span_start as u64,
                content_bloom_and_span_len: span_len,
            })
        }
    }

    /// O(log N) binary search over `TAG_FACT_META` (sorted ascending by `fact_id_hash`).
    /// Returns `true` if `fact_id` is present in this shard (live, tombstoned, or superseded).
    #[inline]
    pub fn contains_fact_id(&self, fact_id: FactId) -> bool {
        self.dense_for_id(fact_id).is_some()
    }

    fn dense_for_id(&self, fact_id: FactId) -> Option<u32> {
        let mut lo = 0u32;
        let mut hi = self.header.num_facts;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let meta = self.fact_meta_v2(mid)?;
            match meta.fact_id_hash.cmp(&fact_id) {
                std::cmp::Ordering::Equal => return Some(mid),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    /// O(1) lookup of a fact's fixed metadata by dense id (legacy `FactMeta` API view).
    #[inline]
    pub fn fact_meta(&self, dense_id: u32) -> Option<FactMeta> {
        if dense_id >= self.header.num_facts {
            return None;
        }
        if self.header.version == BPACK_VERSION_V1 {
            let sec = self.section_slice(TAG_FACT_META);
            let off = (dense_id as usize).checked_mul(56)?;
            let end = off.checked_add(56)?;
            if end > sec.len() {
                return None;
            }
            Some(decode_fact_meta_v1(&sec[off..end]))
        } else {
            self.fact_meta_v2(dense_id).map(|m| m.to_v1_compat())
        }
    }

    /// O(1) read of a fact's 40-bit content-feature Bloom mask (`0` on legacy `.bpack` v1).
    #[inline]
    pub fn fact_content_bloom40(&self, dense_id: u32) -> u64 {
        self.fact_meta_v2(dense_id)
            .map(|m| m.content_bloom40())
            .unwrap_or(0)
    }

    /// Zero-allocation read of a fact's `TokenBlock` into a reusable buffer (supporting both `u24` and `u32` arenas).
    pub fn fact_tokens_into(&self, dense_id: u32, out: &mut Vec<TokenId>) {
        out.clear();
        let Some(meta) = self.fact_meta_v2(dense_id) else {
            return;
        };
        let arena = self.section_slice(TAG_TOKEN_ARENA);
        let count = meta.block_len as usize;
        if count == 0 {
            return;
        }
        let Some(off_elems) = usize::try_from(meta.block_offset()).ok() else {
            return;
        };

        if self.is_u24_arena() {
            let Some(start) = off_elems.checked_mul(3) else {
                return;
            };
            let Some(byte_len) = count.checked_mul(3) else {
                return;
            };
            let Some(end) = start.checked_add(byte_len) else {
                return;
            };
            if end > arena.len() {
                return;
            }
            out.reserve(count);
            if end < arena.len() {
                for i in 0..count {
                    let p = start + i * 3;
                    let w =
                        u32::from_le_bytes([arena[p], arena[p + 1], arena[p + 2], arena[p + 3]]);
                    out.push(w & U24_MAX);
                }
            } else {
                for i in 0..(count - 1) {
                    let p = start + i * 3;
                    let w =
                        u32::from_le_bytes([arena[p], arena[p + 1], arena[p + 2], arena[p + 3]]);
                    out.push(w & U24_MAX);
                }
                let last_p = start + (count - 1) * 3;
                out.push(u32::from_le_bytes([
                    arena[last_p],
                    arena[last_p + 1],
                    arena[last_p + 2],
                    0,
                ]));
            }
        } else {
            let Some(start) = off_elems.checked_mul(4) else {
                return;
            };
            let Some(end) = count.checked_mul(4).and_then(|n| start.checked_add(n)) else {
                return;
            };
            if end > arena.len() {
                return;
            }
            out.reserve(count);
            for chunk in arena[start..end].chunks_exact(4) {
                out.push(u32::from_le_bytes(chunk.try_into().unwrap()));
            }
        }
    }

    /// Return the verbatim 64-bit byte span `(start, end)` stored in `FactMetaV2` / `FactMeta`.
    pub fn fact_span(&self, dense_id: u32) -> Option<(usize, usize)> {
        let meta = self.fact_meta_v2(dense_id)?;
        let len = meta.span_len() as u64;
        if len == 0 {
            return None;
        }
        let s = usize::try_from(meta.span_start).ok()?;
        let e = usize::try_from(meta.span_start.checked_add(len)?).ok()?;
        if e > s {
            Some((s, e))
        } else {
            None
        }
    }

    /// Extract the exact verbatim slice from `source_text` using `FactMeta`'s byte span (E4).
    pub fn verbatim_excerpt<'a>(&self, dense_id: u32, source_text: &'a str) -> Option<&'a str> {
        let (s, e) = self.fact_span(dense_id)?;
        if e <= source_text.len()
            && source_text.is_char_boundary(s)
            && source_text.is_char_boundary(e)
        {
            Some(&source_text[s..e])
        } else {
            None
        }
    }

    /// Read a fact's `TokenBlock` directly from `TokenArena`.
    pub fn fact_tokens(&self, dense_id: u32) -> Vec<TokenId> {
        let mut out = Vec::new();
        self.fact_tokens_into(dense_id, &mut out);
        out
    }

    /// Read a fact's optional source title from `StringPool`.
    pub fn fact_title(&self, dense_id: u32) -> Option<&str> {
        let meta = self.fact_meta_v2(dense_id)?;
        if meta.title_len == 0 {
            return None;
        }
        let pool = self.section_slice(TAG_STRING_POOL);
        let start = meta.title_off as usize;
        let end = start.checked_add(meta.title_len as usize)?;
        if end > pool.len() {
            return None;
        }
        std::str::from_utf8(&pool[start..end]).ok()
    }

    /// Resolve a fact's exact `source.pack` name via 32-bit `FactMetaV2::source_pack_id` (preserving
    /// distinct pack names across up to 4.29B packs even when sharing the 64-bit `facet_mask` modulo 64).
    pub fn fact_pack_name(&self, dense_id: u32) -> Option<&str> {
        let meta = self.fact_meta_v2(dense_id)?;
        if let Some((_, name)) = self.facet_names.get(meta.source_pack_id as usize) {
            return Some(name.as_str());
        }
        if meta.facet_mask != 0 {
            let bit = meta.facet_mask.trailing_zeros() as u8;
            if let Some((_, name)) = self.facet_names.iter().find(|(b, _)| *b == bit) {
                return Some(name.as_str());
            }
        }
        None
    }

    /// Decode `FactMetaV2::recorded_at` back to an optional [`Day`].
    pub fn fact_recorded_day(&self, dense_id: u32) -> Option<Day> {
        let meta = self.fact_meta_v2(dense_id)?;
        if meta.recorded_at == DAY_NONE {
            None
        } else {
            Some(meta.recorded_at as Day)
        }
    }

    /// Returns `true` if `dense_id` was derived transitively at write time (`FLAG_DERIVED`).
    pub fn is_fact_derived(&self, dense_id: u32) -> bool {
        self.fact_meta_v2(dense_id)
            .map(|m| m.is_derived())
            .unwrap_or(false)
    }

    /// Read all `(kind, token_ids)` sequences from `TAG_ALIAS_CSR` for `dense_id`
    /// (`kind == 0`: entity alias sequence; `kind == 1`: predicate sequence).
    pub fn fact_alias_token_seqs(&self, dense_id: u32) -> Vec<(u8, Vec<TokenId>)> {
        let mut out = Vec::new();
        if dense_id >= self.header.num_facts {
            return out;
        }
        let sec = self.section_slice(TAG_ALIAS_CSR);
        let n_offsets = (self.header.num_facts as usize).saturating_add(1);
        let alias_u64 = (self.header.flags & BPACK_FLAG_ALIAS_U64) != 0;
        let stride = if alias_u64 { 8 } else { 4 };
        let Some(header_bytes) = n_offsets.checked_mul(stride) else {
            return out;
        };
        if sec.len() < header_bytes {
            return out;
        }
        let idx = dense_id as usize;
        let (off_start, off_end) = if alias_u64 {
            let Some(s) = usize::try_from(read_u64_le(sec, idx * 8)).ok() else {
                return out;
            };
            let Some(e) = usize::try_from(read_u64_le(sec, (idx + 1) * 8)).ok() else {
                return out;
            };
            (s, e)
        } else {
            (
                read_u32_le(sec, idx * 4) as usize,
                read_u32_le(sec, (idx + 1) * 4) as usize,
            )
        };
        let Some(abs_start) = header_bytes.checked_add(off_start) else {
            return out;
        };
        let Some(abs_end) = header_bytes.checked_add(off_end) else {
            return out;
        };
        if abs_start > abs_end || abs_end > sec.len() {
            return out;
        }
        let mut pos = abs_start;
        while pos.checked_add(3).is_some_and(|e| e <= abs_end) {
            let kind = sec[pos];
            let seq_len = read_u16_le(sec, pos + 1) as usize;
            pos += 3;
            let Some(byte_len) = seq_len.checked_mul(4) else {
                break;
            };
            let Some(seq_end) = pos.checked_add(byte_len) else {
                break;
            };
            if seq_end > abs_end {
                break;
            }
            let mut toks = Vec::with_capacity(seq_len);
            for chunk in sec[pos..seq_end].chunks_exact(4) {
                toks.push(u32::from_le_bytes(chunk.try_into().unwrap()));
            }
            out.push((kind, toks));
            pos = seq_end;
        }
        out
    }

    /// Binary search a sorted posting dictionary section (supporting both 32B v1 and 40B v2 entries).
    fn lookup_dict(&self, dict_tag: u32, key: u64) -> Option<PostingDictEntryV2> {
        let dict = self.section_slice(dict_tag);
        let stride = if self.header.version >= BPACK_VERSION {
            40
        } else {
            32
        };
        let n = dict.len() / stride;
        if n == 0 {
            return None;
        }
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let base = mid * stride;
            let k = read_u64_le(dict, base);
            if k < key {
                lo = mid + 1;
            } else if k > key {
                hi = mid;
            } else {
                return if stride == 40 {
                    Some(decode_dict_entry_v2(&dict[base..base + 40]))
                } else {
                    Some(decode_dict_entry_v1_as_v2(&dict[base..base + 32]))
                };
            }
        }
        None
    }

    /// Surprisal `-log2(df / N)` for a token directly from `TokenDict`.
    pub fn token_df(&self, token: TokenId) -> u32 {
        if !self.bloom_contains_token(token) {
            return 0;
        }
        self.lookup_dict(TAG_TOKEN_DICT, token as u64)
            .map_or(0, |e| e.df)
    }

    /// Count only live postings when scoring delta hits against the base.
    pub fn live_token_df(&self, token: TokenId, tomb: &Tombstone) -> u32 {
        self.lookup_dict(TAG_TOKEN_DICT, token as u64)
            .map_or(0, |e| {
                self.live_df(&e, Some(tomb), &mut SearchStats::default())
            })
    }

    fn live_df(
        &self,
        entry: &PostingDictEntryV2,
        tomb: Option<&Tombstone>,
        stats: &mut SearchStats,
    ) -> u32 {
        let Some(tomb) = tomb.filter(|t| t.dead_count() > 0) else {
            return entry.df;
        };
        let Ok(start) = usize::try_from(entry.offset) else {
            return 0;
        };
        let Some(bytes) = self
            .section_slice(TAG_TOKEN_POSTINGS)
            .get(start..start.saturating_add(entry.byte_len as usize))
        else {
            return 0;
        };
        let mut cursor = BlockCursor::new(
            bytes,
            entry.num_blocks as usize,
            entry.df as usize,
            entry.max_score(),
            1.0,
            self.has_separated_skip(),
            stats,
        );
        let mut live = 0;
        while cursor.has_doc() {
            live += u32::from(!tomb.is_dead(cursor.cur_doc()));
            cursor.advance_one(stats);
        }
        live
    }

    pub fn token_surprisal(&self, token: TokenId) -> f64 {
        if self.header.doc_count == 0 {
            return 0.0;
        }
        match self.lookup_dict(TAG_TOKEN_DICT, token as u64) {
            Some(entry) if entry.df > 0 => (self.header.doc_count as f64 / entry.df as f64).log2(),
            _ => (self.header.doc_count as f64 + 1.0).log2(),
        }
    }

    /// Look up all compact relation edges incident on `entity_surface`
    /// (direction 0 = outgoing, 1 = incoming).
    pub fn relation_edges(&self, entity_surface: &str) -> Vec<CompactRelationEdge> {
        let key = fnv1a(entity_surface.to_lowercase().as_bytes());
        self.relation_edges_by_hash(key)
    }

    /// Look up all compact relation edges incident on a pre-hashed lowercase entity key (`O(log E)`).
    pub fn relation_edges_by_hash(&self, key: u64) -> Vec<CompactRelationEdge> {
        let sec = self.section_slice(TAG_RELATION_CSR);
        let n = sec.len() / 24;
        if n == 0 {
            return Vec::new();
        }
        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let k = read_u64_le(sec, mid * 24);
            if k < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut out = Vec::new();
        let mut idx = lo;
        while idx < n {
            let off = idx * 24;
            let k = read_u64_le(sec, off);
            if k != key {
                break;
            }
            let d = read_u32_le(sec, off + 16);
            if self.fact_meta_v2(d).is_some_and(|m| !m.is_superseded()) {
                out.push(CompactRelationEdge {
                    src_entity_hash: k,
                    dst_entity_hash: read_u64_le(sec, off + 8),
                    fact_dense_id: d,
                    rel_kind: sec[off + 20],
                    direction: sec[off + 21],
                    pad: 0,
                });
            }
            idx += 1;
        }
        out
    }

    /// One forward arc per active relation, excluding the reverse lookup entries.
    pub fn live_relations<'a>(
        &'a self,
        tombstone: &'a Tombstone,
    ) -> impl Iterator<Item = (u32, u64, RelationKind, u64)> + 'a {
        self.section_slice(TAG_RELATION_CSR)
            .chunks_exact(24)
            .filter_map(move |e| {
                let d = read_u32_le(e, 16);
                if e[21] != 0 || tombstone.is_dead(d) || self.fact_meta_v2(d)?.is_superseded() {
                    return None;
                }
                Some((
                    d,
                    read_u64_le(e, 0),
                    *RELATION_KINDS.get(e[20] as usize)?,
                    read_u64_le(e, 8),
                ))
            })
    }

    /// Returns `true` iff at least one relation edge in `TAG_RELATION_CSR` belongs to a tombstoned fact.
    pub fn has_dead_relation_edge(&self, tombstone: &Tombstone) -> bool {
        if tombstone.dead_count() == 0 {
            return false;
        }
        let sec = self.section_slice(TAG_RELATION_CSR);
        let n = sec.len() / 24;
        for idx in 0..n {
            let d = read_u32_le(sec, idx * 24 + 16);
            if tombstone.is_dead(d) {
                return true;
            }
        }
        false
    }

    /// Collects sorted unique non-dead, non-superseded, non-derived relation premise `dense_id`s within `max_hops`
    /// of `seed_hashes` across `TAG_RELATION_CSR` (localized relation closure without full-pack decode).
    pub fn collect_relation_neighborhood_dense_ids(
        &self,
        seed_hashes: &[u64],
        max_hops: usize,
        tombstone: Option<&Tombstone>,
    ) -> Vec<u32> {
        if seed_hashes.is_empty()
            || max_hops == 0
            || self.section_slice(TAG_RELATION_CSR).len() < 24
        {
            return Vec::new();
        }
        let mut visited_entities: std::collections::HashSet<u64> =
            seed_hashes.iter().copied().collect();
        let mut frontier: Vec<u64> = visited_entities.iter().copied().collect();
        let mut dense_ids: Vec<u32> = Vec::new();

        for _ in 0..max_hops {
            if frontier.is_empty() {
                break;
            }
            let mut next_frontier = Vec::new();
            for eh in frontier {
                for edge in self.relation_edges_by_hash(eh) {
                    let d = edge.fact_dense_id;
                    if tombstone.is_some_and(|t| t.is_dead(d))
                        || self.is_fact_derived(d)
                        || self.fact_meta_v2(d).is_none_or(|m| m.is_superseded())
                    {
                        continue;
                    }
                    dense_ids.push(d);
                    if visited_entities.insert(edge.dst_entity_hash) {
                        next_frontier.push(edge.dst_entity_hash);
                    }
                }
            }
            frontier = next_frontier;
        }
        dense_ids.sort_unstable();
        dense_ids.dedup();
        dense_ids
    }

    /// Collects all surviving non-superseded, non-derived relation premise `dense_id`s referenced in `TAG_RELATION_CSR`.
    pub fn all_live_relation_premise_dense_ids(&self, tombstone: Option<&Tombstone>) -> Vec<u32> {
        let sec = self.section_slice(TAG_RELATION_CSR);
        let n = sec.len() / 24;
        let mut out = Vec::new();
        for idx in 0..n {
            let d = read_u32_le(sec, idx * 24 + 16);
            if tombstone.is_some_and(|t| t.is_dead(d))
                || self.is_fact_derived(d)
                || self.fact_meta_v2(d).is_none_or(|m| m.is_superseded())
            {
                continue;
            }
            out.push(d);
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    #[inline]
    pub fn raw_token_arena_slice(&self) -> &[u8] {
        self.section_slice(TAG_TOKEN_ARENA)
    }

    #[inline]
    pub fn raw_title_bytes(&self, meta: &FactMetaV2) -> &[u8] {
        if meta.title_len == 0 {
            return &[];
        }
        let pool = self.section_slice(TAG_STRING_POOL);
        let start = meta.title_off as usize;
        let Some(end) = start.checked_add(meta.title_len as usize) else {
            return &[];
        };
        if end <= pool.len() {
            &pool[start..end]
        } else {
            &[]
        }
    }

    #[inline]
    pub fn raw_alias_payload_slice(&self, dense_id: u32) -> &[u8] {
        if dense_id >= self.header.num_facts {
            return &[];
        }
        let sec = self.section_slice(TAG_ALIAS_CSR);
        let n_offsets = (self.header.num_facts as usize).saturating_add(1);
        let alias_u64 = (self.header.flags & BPACK_FLAG_ALIAS_U64) != 0;
        let stride = if alias_u64 { 8 } else { 4 };
        let Some(header_bytes) = n_offsets.checked_mul(stride) else {
            return &[];
        };
        if sec.len() < header_bytes {
            return &[];
        }
        let idx = dense_id as usize;
        let (off_start, off_end) = if alias_u64 {
            let Some(s) = usize::try_from(read_u64_le(sec, idx * 8)).ok() else {
                return &[];
            };
            let Some(e) = usize::try_from(read_u64_le(sec, (idx + 1) * 8)).ok() else {
                return &[];
            };
            (s, e)
        } else {
            (
                read_u32_le(sec, idx * 4) as usize,
                read_u32_le(sec, (idx + 1) * 4) as usize,
            )
        };
        let Some(abs_start) = header_bytes.checked_add(off_start) else {
            return &[];
        };
        let Some(abs_end) = header_bytes.checked_add(off_end) else {
            return &[];
        };
        if abs_start <= abs_end && abs_end <= sec.len() {
            &sec[abs_start..abs_end]
        } else {
            &[]
        }
    }

    /// Zero-copy cross-script Katakana ↔ ASCII phonetic search directly over `.bpack` v2's
    /// precompiled `TAG_PHONETIC_INDEX` section (0 BPE decodes, 0 heap index build).
    pub fn search_phonetic_cross_script<'f>(
        &self,
        q_phon: &[PhoneticToken],
        facet_filter: impl Into<FacetFilter<'f>>,
        tombstone: Option<&Tombstone>,
        top_k: usize,
    ) -> Vec<BpackHit> {
        self.search_phonetic_cross_script_with_doc_count(
            q_phon,
            facet_filter,
            tombstone,
            top_k,
            self.header.num_facts as u64,
        )
    }

    pub(crate) fn search_phonetic_cross_script_with_doc_count<'f>(
        &self,
        q_phon: &[PhoneticToken],
        facet_filter: impl Into<FacetFilter<'f>>,
        tombstone: Option<&Tombstone>,
        top_k: usize,
        corpus_docs: u64,
    ) -> Vec<BpackHit> {
        let matches_facet = facet_filter.into().resolve(self);
        if q_phon.is_empty()
            || top_k == 0
            || crate::reasoning::phonetic_bridge_disabled()
            || !self.bloom_might_match_phonetics(q_phon)
        {
            return Vec::new();
        }
        let sec = self.section_slice(TAG_PHONETIC_INDEX);
        if sec.len() < 16 {
            return Vec::new();
        }
        let Some(kata_len) = usize::try_from(read_u64_le(sec, 0)).ok() else {
            return Vec::new();
        };
        let Some(ascii_len) = usize::try_from(read_u64_le(sec, 8)).ok() else {
            return Vec::new();
        };
        let Some(kata_end) = 16usize.checked_add(kata_len) else {
            return Vec::new();
        };
        let Some(ascii_end) = kata_end.checked_add(ascii_len) else {
            return Vec::new();
        };
        if ascii_end > sec.len() {
            return Vec::new();
        }
        let Some(kata_sub) = ParsedPhoneticSub::parse(&sec[16..kata_end]) else {
            return Vec::new();
        };
        let Some(ascii_sub) = ParsedPhoneticSub::parse(&sec[kata_end..ascii_end]) else {
            return Vec::new();
        };

        let num_docs = (corpus_docs.max(self.header.num_facts as u64).max(2)) as f64;
        let phon_mult = crate::reasoning::phonetic_weight_multiplier();
        // Deduplicate by target (is_ascii_target, sid) keeping the maximum weight so that
        // overlapping query tokens (e.g. single token + adjacent 2-word compound skeleton)
        // never double-count the same target skeleton in the same document.
        let mut best_skel_weight: HashMap<(bool, u32), f64> = HashMap::new();
        let mut cand_sids: Vec<u32> = Vec::new();

        for qt in q_phon {
            if qt.skeleton.len() < 2 {
                continue;
            }
            let target_is_ascii = qt.is_katakana;
            let target = if target_is_ascii {
                if ascii_sub.num_skels == 0 {
                    continue;
                }
                &ascii_sub
            } else {
                if kata_sub.num_skels == 0 {
                    continue;
                }
                &kata_sub
            };

            let qb = qt.skeleton.as_bytes();
            let pre2 = u16::from_le_bytes([qb[0], qb[1]]);
            let suf2 = u16::from_le_bytes([qb[qb.len() - 2], qb[qb.len() - 1]]);

            cand_sids.clear();
            ParsedPhoneticSub::collect_bucket_ids(
                target.pre_buckets,
                target.num_pre_b,
                target.pre_ids,
                pre2,
                &mut cand_sids,
            );
            ParsedPhoneticSub::collect_bucket_ids(
                target.suf_buckets,
                target.num_suf_b,
                target.suf_ids,
                suf2,
                &mut cand_sids,
            );
            cand_sids.sort_unstable();
            cand_sids.dedup();

            for &sid in &cand_sids {
                let Some((skel_str, df, _)) = target.skel_record(sid) else {
                    continue;
                };
                if !crate::reasoning::phonetic_skeletons_match(&qt.skeleton, skel_str) {
                    continue;
                }
                let df_f = df.max(1) as f64;
                let idf = ((num_docs + 1.0) / (df_f + 0.5)).log2().max(1.5);
                // Keep cross-script phonetic contribution strictly below same-df exact lexical BM25.
                let exact_bonus = if skel_str == qt.skeleton { 1.0 } else { 0.8 };
                let weight = idf * phon_mult * exact_bonus;
                best_skel_weight
                    .entry((target_is_ascii, sid))
                    .and_modify(|w| {
                        if weight > *w {
                            *w = weight;
                        }
                    })
                    .or_insert(weight);
            }
        }

        let mut scores: HashMap<u32, f64> = HashMap::new();
        for ((target_is_ascii, sid), weight) in best_skel_weight {
            let target = if target_is_ascii {
                &ascii_sub
            } else {
                &kata_sub
            };
            let Some((_, df, post_bytes)) = target.skel_record(sid) else {
                continue;
            };
            let mut pos = 0usize;
            let mut prev = 0u32;
            let mut idx = 0u32;
            while idx < df && pos < post_bytes.len() {
                let Some(delta) = read_varint(post_bytes, &mut pos) else {
                    break;
                };
                let dense_id = if idx == 0 {
                    delta
                } else {
                    prev.saturating_add(delta)
                };
                prev = dense_id;
                idx += 1;

                if tombstone.is_some_and(|t| t.is_dead(dense_id)) {
                    continue;
                }
                let Some(meta) = self.fact_meta_v2(dense_id) else {
                    continue;
                };
                if meta.is_superseded() {
                    continue;
                }
                if !matches_facet(&meta) {
                    continue;
                }
                *scores.entry(dense_id).or_insert(0.0) += weight;
            }
        }

        let mut out: Vec<BpackHit> = scores
            .into_iter()
            .filter_map(|(dense_id, score)| {
                let meta = self.fact_meta_v2(dense_id)?;
                if meta.is_superseded() {
                    return None;
                }
                Some(BpackHit {
                    dense_id,
                    fact_id: meta.fact_id_hash,
                    score,
                })
            })
            .collect();
        out.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.dense_id.cmp(&b.dense_id))
        });
        out.truncate(top_k);
        out
    }

    /// Exact Top-K retrieval using **Block-Max WAND** over 128-doc blocks
    /// (with $O(\log B)$ separated `BlockSkipEntry` galloping/binary skips on `.bpack` v2),
    /// optional `facet_filter` (bitmask; `None` = all facets), and optional `.btomb` tombstone bitmap.
    ///
    /// Returns `(hits sorted by (score desc, fact_id asc), SearchStats)`.
    pub fn search_block_max_wand<'f>(
        &self,
        query_tokens: &[TokenId],
        facet_filter: impl Into<FacetFilter<'f>>,
        tombstone: Option<&Tombstone>,
        top_k: usize,
    ) -> (Vec<BpackHit>, SearchStats) {
        // Tombstones change both IDF and the stored upper bounds. Reuse
        // the global scorer, which rescales bounds against live frequencies.
        if tombstone.is_some_and(|t| t.dead_count() > 0) {
            let (hits, stats) = search_multi_shard_block_max_wand(
                &[(self, tombstone)],
                query_tokens,
                facet_filter,
                top_k,
            );
            return (
                hits.into_iter()
                    .map(|h| BpackHit {
                        dense_id: h.dense_id,
                        fact_id: h.fact_id,
                        score: h.score,
                    })
                    .collect(),
                stats.stats,
            );
        }
        let matches_facet = facet_filter.into().resolve(self);
        let mut stats = SearchStats::default();
        if top_k == 0 || query_tokens.is_empty() || self.header.num_facts == 0 {
            return (Vec::new(), stats);
        }

        let mut uniq: Vec<TokenId> = query_tokens.to_vec();
        uniq.sort_unstable();
        uniq.dedup();

        let separated_skip = self.has_separated_skip();
        let post_sec = self.section_slice(TAG_TOKEN_POSTINGS);
        let mut cursors: Vec<BlockCursor<'_>> = Vec::new();
        for tok in uniq {
            if !self.bloom_contains_token(tok) {
                continue;
            }
            if let Some(entry) = self.lookup_dict(TAG_TOKEN_DICT, tok as u64) {
                let Some(start) = usize::try_from(entry.offset).ok() else {
                    continue;
                };
                let Some(blen) = usize::try_from(entry.byte_len).ok() else {
                    continue;
                };
                let Some(end) = start.checked_add(blen) else {
                    continue;
                };
                if end <= post_sec.len() && entry.num_blocks > 0 {
                    let surprisal =
                        (self.header.doc_count.max(1) as f64 / entry.df.max(1) as f64).log2();
                    if self.header.num_facts > 1 && surprisal <= 0.0 {
                        stats.blocks_skipped += entry.num_blocks as usize;
                        continue;
                    }
                    let c = BlockCursor::new(
                        &post_sec[start..end],
                        entry.num_blocks as usize,
                        entry.df as usize,
                        entry.max_score(),
                        surprisal,
                        separated_skip,
                        &mut stats,
                    );
                    if c.has_doc() {
                        cursors.push(c);
                    }
                }
            }
        }
        if cursors.is_empty() {
            return (Vec::new(), stats);
        }

        let mut heap: BinaryHeap<HeapHit> =
            BinaryHeap::with_capacity(top_k.min(self.header.num_facts as usize).saturating_add(1));
        let mut theta: f64 = 0.0;

        loop {
            cursors.retain(|c| c.has_doc());
            if cursors.is_empty() {
                break;
            }
            cursors.sort_unstable_by_key(|c| c.cur_doc());

            // 1. Find pivot term where cumulative global upper bound + eps >= theta
            //    (preserves fact_id tie-break on equal scores and tolerates f32 UB rounding).
            let eps = wand_score_eps(theta);
            let mut ub_sum = 0.0f64;
            let mut pivot_idx = None;
            for (i, c) in cursors.iter().enumerate() {
                ub_sum += c.global_max as f64;
                // Zero-score ties can only improve the heap while this
                // sorted shard still has smaller FactIds.
                let tie_can_win = theta == 0.0
                    && ub_sum == 0.0
                    && heap.peek().is_some_and(|worst| {
                        self.fact_meta_v2(cursors[0].cur_doc())
                            .is_some_and(|m| m.fact_id_hash < worst.fact_id)
                    });
                if heap.len() < top_k || tie_can_win || (ub_sum > 0.0 && ub_sum + eps >= theta) {
                    pivot_idx = Some(i);
                    break;
                }
            }
            let Some(p_idx) = pivot_idx else {
                break;
            };
            let pivot_doc = cursors[p_idx].cur_doc();

            let mut p_end = p_idx;
            while p_end + 1 < cursors.len() && cursors[p_end + 1].cur_doc() == pivot_doc {
                p_end += 1;
            }

            // 2. Block-Max check: sum block_max_score for all cursors up to p_end
            //    aligned to blocks covering pivot_doc ($O(\log B)$ via separated BlockSkipEntry on v2).
            let mut bm_sum = 0.0f64;
            let mut min_block_end = u32::MAX;
            for c in &mut cursors[..=p_end] {
                if let Some((b_max, b_end)) = c.shallow_block_for(pivot_doc, &mut stats) {
                    bm_sum += b_max as f64;
                    if b_end < min_block_end {
                        min_block_end = b_end;
                    }
                }
            }

            if heap.len() >= top_k && bm_sum + eps < theta {
                let next_after_pivot = if p_end + 1 < cursors.len() {
                    cursors[p_end + 1].cur_doc()
                } else {
                    u32::MAX
                };
                let next_target = min_block_end
                    .saturating_add(1)
                    .min(next_after_pivot)
                    .max(pivot_doc.saturating_add(1));
                let mut best_c = 0usize;
                for i in 1..=p_end {
                    if cursors[i].global_max > cursors[best_c].global_max {
                        best_c = i;
                    }
                }
                if cursors[best_c].cur_doc() < next_target {
                    cursors[best_c].advance_to(next_target, &mut stats);
                } else {
                    cursors[best_c].advance_one(&mut stats);
                }
                continue;
            }

            // 3. Score pivot_doc if cursors[0] is aligned; else advance cursors[..p_idx] to pivot_doc.
            if cursors[0].cur_doc() == pivot_doc {
                let mut base_score = 0.0f64;
                for c in &mut cursors[..=p_end] {
                    if c.cur_doc() == pivot_doc {
                        base_score += c.surprisal;
                        c.advance_one(&mut stats);
                    }
                }

                let dead = tombstone.is_some_and(|t| t.is_dead(pivot_doc));
                if !dead {
                    if let Some(meta) = self.fact_meta_v2(pivot_doc) {
                        let facet_ok = matches_facet(&meta);
                        if !meta.is_superseded() && facet_ok {
                            stats.docs_scored += 1;
                            let final_score = base_score * kind_weight(meta.kind());
                            if self.header.num_facts > 1 && final_score <= 0.0 {
                                continue;
                            }
                            let candidate = HeapHit {
                                dense_id: pivot_doc,
                                fact_id: meta.fact_id_hash,
                                score: final_score,
                            };
                            if heap.len() < top_k {
                                heap.push(candidate);
                                if heap.len() == top_k {
                                    theta = heap.peek().unwrap().score;
                                }
                            } else if let Some(worst) = heap.peek() {
                                if candidate.better_than(worst) {
                                    heap.pop();
                                    heap.push(candidate);
                                    theta = heap.peek().unwrap().score;
                                }
                            }
                        }
                    }
                }
            } else {
                for c in &mut cursors[..p_idx] {
                    if c.cur_doc() < pivot_doc {
                        c.advance_to(pivot_doc, &mut stats);
                    }
                }
            }
        }

        let mut results: Vec<BpackHit> = heap
            .into_iter()
            .map(|h| BpackHit {
                dense_id: h.dense_id,
                fact_id: h.fact_id,
                score: h.score,
            })
            .collect();
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.fact_id.cmp(&b.fact_id))
        });
        (results, stats)
    }

    /// Serialize selected dense fact IDs into a fixed-budget token pack
    /// directly from `TokenArena` (zero text re-tokenization).
    pub fn pack_tokens_within_budget(
        &self,
        hits: &[BpackHit],
        delimiter: TokenId,
        budget_tokens: usize,
    ) -> (Vec<u32>, Vec<TokenId>) {
        let mut selected = Vec::new();
        let mut out = Vec::new();
        let mut toks = Vec::new();
        for hit in hits {
            self.fact_tokens_into(hit.dense_id, &mut toks);
            let delim_cost = if selected.is_empty() { 0 } else { 1 };
            if out.len() + delim_cost + toks.len() > budget_tokens {
                continue;
            }
            if delim_cost == 1 {
                out.push(delimiter);
            }
            out.extend_from_slice(&toks);
            selected.push(hit.dense_id);
        }
        (selected, out)
    }
}

/// Min-heap wrapper so `BinaryHeap::peek` returns the lowest-ranked hit
/// (lowest score, or highest `fact_id` on tie).
/// Scale-aware tolerance for WAND upper-bound comparisons (`f32` UB vs `f64` theta)
/// so equal-score `fact_id` tie-breaking and high-score rounding never mis-prune.
#[inline]
fn wand_score_eps(theta: f64) -> f64 {
    1e-6_f64.max(theta.abs() * 1e-5)
}

#[derive(Clone, Copy, Debug)]
struct HeapHit {
    dense_id: u32,
    fact_id: FactId,
    score: f64,
}

impl HeapHit {
    fn better_than(&self, other: &Self) -> bool {
        match self
            .score
            .partial_cmp(&other.score)
            .unwrap_or(std::cmp::Ordering::Equal)
        {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => self.fact_id < other.fact_id,
        }
    }
}

impl PartialEq for HeapHit {
    fn eq(&self, other: &Self) -> bool {
        self.fact_id == other.fact_id && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for HeapHit {}

impl PartialOrd for HeapHit {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapHit {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| self.fact_id.cmp(&other.fact_id))
    }
}

/// Lazy cursor over Block-Max encoded postings for one term (supporting both
/// `.bpack` v2 separated `BlockSkipEntry[]` $O(\log B)$ binary/galloping skips
/// and legacy `.bpack` v1 interleaved 12B block headers).
struct BlockCursor<'a> {
    data: &'a [u8],
    separated_skip: bool,
    skip_table_bytes: usize,
    total_df: usize,
    num_blocks: usize,
    block_idx: usize,
    block_offset: usize,
    score_scale: f32,
    zero_surp_block_ub: f32,
    global_max: f32,
    surprisal: f64,
    decoded_block_idx: Option<usize>,
    block_docs: Vec<u32>,
    in_block_pos: usize,
    cur_block_last: u32,
    cur_block_max: f32,
    cur_block_next_off: usize,
    exhausted: bool,
}

impl<'a> BlockCursor<'a> {
    fn new(
        data: &'a [u8],
        num_blocks: usize,
        total_df: usize,
        global_max: f32,
        surprisal: f64,
        separated_skip: bool,
        stats: &mut SearchStats,
    ) -> Self {
        Self::new_scaled(
            data,
            num_blocks,
            total_df,
            global_max,
            surprisal,
            1.0,
            0.0,
            separated_skip,
            stats,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_scaled(
        data: &'a [u8],
        num_blocks: usize,
        total_df: usize,
        raw_global_max: f32,
        surprisal: f64,
        score_scale: f32,
        zero_surp_block_ub: f32,
        separated_skip: bool,
        stats: &mut SearchStats,
    ) -> Self {
        let skip_table_bytes = if separated_skip {
            num_blocks.saturating_mul(12)
        } else {
            0
        };
        let valid = num_blocks > 0 && (!separated_skip || skip_table_bytes <= data.len());
        let global_max = if zero_surp_block_ub > 0.0 {
            zero_surp_block_ub
        } else {
            raw_global_max * score_scale
        };
        let mut c = Self {
            data,
            separated_skip,
            skip_table_bytes,
            total_df,
            num_blocks,
            block_idx: 0,
            block_offset: 0,
            score_scale,
            zero_surp_block_ub,
            global_max,
            surprisal,
            decoded_block_idx: None,
            block_docs: Vec::with_capacity(BLOCK_SIZE),
            in_block_pos: 0,
            cur_block_last: 0,
            cur_block_max: 0.0,
            cur_block_next_off: 0,
            exhausted: !valid,
        };
        if !c.exhausted {
            c.read_current_block_header();
            c.decode_current_block(stats);
        }
        c
    }

    #[inline]
    fn has_doc(&self) -> bool {
        !self.exhausted
    }

    #[inline]
    fn cur_doc(&self) -> u32 {
        self.block_docs[self.in_block_pos]
    }

    #[inline]
    fn v2_skip_last_doc(&self, idx: usize) -> u32 {
        read_u32_le(self.data, idx * 12)
    }

    #[inline]
    fn scale_block_max(&self, raw: f32) -> f32 {
        if self.zero_surp_block_ub > 0.0 {
            self.zero_surp_block_ub
        } else {
            raw * self.score_scale
        }
    }

    #[inline]
    fn v2_skip_max_score(&self, idx: usize) -> f32 {
        self.scale_block_max(f32::from_bits(read_u32_le(self.data, idx * 12 + 4)))
    }

    #[inline]
    fn v2_payload_bounds(&self, idx: usize) -> Option<(usize, usize)> {
        let rel_start = if idx == 0 {
            0usize
        } else {
            read_u32_le(self.data, (idx - 1) * 12 + 8) as usize
        };
        let rel_end = read_u32_le(self.data, idx * 12 + 8) as usize;
        let abs_start = self.skip_table_bytes.checked_add(rel_start)?;
        let abs_end = self.skip_table_bytes.checked_add(rel_end)?;
        if abs_start <= abs_end && abs_end <= self.data.len() {
            Some((abs_start, abs_end))
        } else {
            None
        }
    }

    /// Galloping (exponential) + binary search over contiguous 12B `BlockSkipEntry[]`
    /// starting at `start_idx` ($O(\log \Delta B)$, zero varint payload page touches).
    #[inline]
    fn v2_find_block_from(&self, start_idx: usize, target_doc: u32) -> Option<usize> {
        if start_idx >= self.num_blocks {
            return None;
        }
        if self.v2_skip_last_doc(start_idx) >= target_doc {
            return Some(start_idx);
        }
        let mut prev = start_idx;
        let mut step = 1usize;
        let mut hi = start_idx + 1;
        while hi < self.num_blocks && self.v2_skip_last_doc(hi) < target_doc {
            prev = hi;
            step = step.saturating_mul(2);
            hi = start_idx.saturating_add(step);
        }
        let mut lo = prev + 1;
        let mut right = hi.min(self.num_blocks - 1) + 1;
        while lo < right {
            let mid = lo + (right - lo) / 2;
            if self.v2_skip_last_doc(mid) < target_doc {
                lo = mid + 1;
            } else {
                right = mid;
            }
        }
        if lo < self.num_blocks && self.v2_skip_last_doc(lo) >= target_doc {
            Some(lo)
        } else {
            None
        }
    }

    fn read_current_block_header(&mut self) {
        if self.block_idx >= self.num_blocks {
            self.exhausted = true;
            return;
        }
        if self.separated_skip {
            self.cur_block_last = self.v2_skip_last_doc(self.block_idx);
            self.cur_block_max = self.v2_skip_max_score(self.block_idx);
        } else {
            if self
                .block_offset
                .checked_add(12)
                .is_none_or(|e| e > self.data.len())
            {
                self.exhausted = true;
                return;
            }
            let off = self.block_offset;
            self.cur_block_last = read_u32_le(self.data, off);
            self.cur_block_max =
                self.scale_block_max(f32::from_bits(read_u32_le(self.data, off + 4)));
            let payload_len = read_u16_le(self.data, off + 10) as usize;
            let Some(next) = off
                .checked_add(12)
                .and_then(|p| p.checked_add(payload_len))
                .filter(|&e| e <= self.data.len())
            else {
                self.exhausted = true;
                return;
            };
            self.cur_block_next_off = next;
        }
    }

    fn decode_current_block(&mut self, stats: &mut SearchStats) {
        if self.exhausted || self.decoded_block_idx == Some(self.block_idx) {
            return;
        }
        stats.blocks_decoded += 1;
        self.block_docs.clear();
        self.in_block_pos = 0;
        if self.separated_skip {
            let Some((p_start, p_end)) = self.v2_payload_bounds(self.block_idx) else {
                self.exhausted = true;
                return;
            };
            let payload = &self.data[p_start..p_end];
            let expected_count = if self.block_idx + 1 < self.num_blocks {
                BLOCK_SIZE
            } else {
                self.total_df
                    .saturating_sub(self.block_idx * BLOCK_SIZE)
                    .min(BLOCK_SIZE)
            };
            let mut pos = 0usize;
            let mut prev = 0u32;
            let mut i = 0usize;
            while pos < payload.len() && (expected_count == 0 || i < expected_count) {
                let Some(delta) = read_varint(payload, &mut pos) else {
                    break;
                };
                let doc = if i == 0 {
                    delta
                } else {
                    let Some(next_doc) = prev.checked_add(delta) else {
                        self.exhausted = true;
                        break;
                    };
                    next_doc
                };
                self.block_docs.push(doc);
                prev = doc;
                i += 1;
            }
        } else {
            let off = self.block_offset;
            if off.checked_add(12).is_none_or(|e| e > self.data.len()) {
                self.exhausted = true;
                return;
            }
            let count = read_u16_le(self.data, off + 8) as usize;
            let payload_len = read_u16_le(self.data, off + 10) as usize;
            let Some(end) = (off + 12).checked_add(payload_len) else {
                self.exhausted = true;
                return;
            };
            if end > self.data.len() {
                self.exhausted = true;
                return;
            }
            let payload = &self.data[off + 12..end];
            let mut pos = 0usize;
            let mut prev = 0u32;
            for i in 0..count {
                if let Some(delta) = read_varint(payload, &mut pos) {
                    let doc = if i == 0 {
                        delta
                    } else {
                        let Some(next_doc) = prev.checked_add(delta) else {
                            self.exhausted = true;
                            break;
                        };
                        next_doc
                    };
                    self.block_docs.push(doc);
                    prev = doc;
                } else {
                    break;
                }
            }
        }
        self.decoded_block_idx = Some(self.block_idx);
        if self.block_docs.is_empty() {
            self.exhausted = true;
        }
    }

    /// Shallowly inspect the block header covering `target_doc` without decoding
    /// intermediate blocks ($O(\log \Delta B)$ binary/galloping lookup on `.bpack` v2).
    fn shallow_block_for(&self, target_doc: u32, _stats: &mut SearchStats) -> Option<(f32, u32)> {
        if self.exhausted {
            return None;
        }
        if self.separated_skip {
            let b_idx = self.v2_find_block_from(self.block_idx, target_doc)?;
            return Some((self.v2_skip_max_score(b_idx), self.v2_skip_last_doc(b_idx)));
        }
        let mut b_idx = self.block_idx;
        let mut off = self.block_offset;
        while b_idx < self.num_blocks && off.checked_add(12)? <= self.data.len() {
            let last_doc = read_u32_le(self.data, off);
            let b_max = self.scale_block_max(f32::from_bits(read_u32_le(self.data, off + 4)));
            let payload_len = read_u16_le(self.data, off + 10) as usize;
            if last_doc >= target_doc {
                return Some((b_max, last_doc));
            }
            off = off.checked_add(12)?.checked_add(payload_len)?;
            b_idx += 1;
        }
        None
    }

    fn advance_one(&mut self, stats: &mut SearchStats) {
        if self.exhausted {
            return;
        }
        self.in_block_pos += 1;
        if self.in_block_pos < self.block_docs.len() {
            return;
        }
        self.block_idx += 1;
        if !self.separated_skip {
            self.block_offset = self.cur_block_next_off;
        }
        if self.block_idx >= self.num_blocks {
            self.exhausted = true;
            return;
        }
        self.read_current_block_header();
        if !self.exhausted {
            self.decode_current_block(stats);
        }
    }

    fn advance_to(&mut self, target_doc: u32, stats: &mut SearchStats) {
        if self.exhausted || self.cur_doc() >= target_doc {
            return;
        }
        if self.cur_block_last < target_doc {
            if self.separated_skip {
                match self.v2_find_block_from(self.block_idx + 1, target_doc) {
                    Some(target_idx) => {
                        stats.blocks_skipped += target_idx - self.block_idx;
                        self.block_idx = target_idx;
                        self.read_current_block_header();
                    }
                    None => {
                        stats.blocks_skipped += self.num_blocks - self.block_idx;
                        self.exhausted = true;
                        return;
                    }
                }
            } else {
                while !self.exhausted && self.cur_block_last < target_doc {
                    self.block_idx += 1;
                    self.block_offset = self.cur_block_next_off;
                    stats.blocks_skipped += 1;
                    if self.block_idx >= self.num_blocks {
                        self.exhausted = true;
                        return;
                    }
                    self.read_current_block_header();
                }
            }
        }
        if self.exhausted {
            return;
        }
        if self.decoded_block_idx != Some(self.block_idx) {
            self.decode_current_block(stats);
        }
        if self.exhausted || self.in_block_pos >= self.block_docs.len() {
            self.exhausted = true;
            return;
        }
        let slice = &self.block_docs[self.in_block_pos..];
        match slice.binary_search(&target_doc) {
            Ok(rel) => self.in_block_pos += rel,
            Err(rel) => {
                self.in_block_pos += rel;
                if self.in_block_pos >= self.block_docs.len() {
                    self.advance_one(stats);
                }
            }
        }
    }
}

// ============================================================================
// Phase 2: Zero-Retokenize K-Way Binary Streaming Merge (`merge_bpacks*`)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct FactMergeHead {
    fact_id_hash: u64,
    shard_idx: usize,
    dense_id: u32,
    meta: FactMetaV2,
    is_live: bool,
}

impl PartialEq for FactMergeHead {
    fn eq(&self, other: &Self) -> bool {
        self.fact_id_hash == other.fact_id_hash && self.shard_idx == other.shard_idx
    }
}
impl Eq for FactMergeHead {}

impl PartialOrd for FactMergeHead {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FactMergeHead {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Min-heap on `fact_id_hash` ascending; on tie, NEWER shard (`shard_idx` higher) pops first.
        other
            .fact_id_hash
            .cmp(&self.fact_id_hash)
            .then_with(|| self.shard_idx.cmp(&other.shard_idx))
    }
}

fn next_shard_fact(
    pack: &Bpack,
    tomb: Option<&Tombstone>,
    mut start_dense: u32,
) -> Option<(u32, FactMetaV2, bool)> {
    let n = pack.num_facts();
    while start_dense < n {
        let d = start_dense;
        start_dense += 1;
        let Some(meta) = pack.fact_meta_v2(d) else {
            continue;
        };
        let is_live = !tomb.is_some_and(|t| t.is_dead(d)) && !meta.is_superseded();
        return Some((d, meta, is_live));
    }
    None
}

struct ShardDictIter<'a> {
    dict: &'a [u8],
    post: &'a [u8],
    stride: usize,
    separated_skip: bool,
    idx: usize,
    count: usize,
}

impl<'a> ShardDictIter<'a> {
    fn new(pack: &'a Bpack, dict_tag: u32, post_tag: u32) -> Self {
        let dict = pack.section_slice(dict_tag);
        let post = pack.section_slice(post_tag);
        let stride = if pack.version() >= BPACK_VERSION {
            40
        } else {
            32
        };
        let count = dict.len() / stride;
        Self {
            dict,
            post,
            stride,
            separated_skip: pack.has_separated_skip(),
            idx: 0,
            count,
        }
    }

    #[inline]
    fn current_entry(&self) -> Option<PostingDictEntryV2> {
        if self.idx >= self.count {
            return None;
        }
        let base = self.idx * self.stride;
        if self.stride == 40 {
            Some(decode_dict_entry_v2(&self.dict[base..base + 40]))
        } else {
            Some(decode_dict_entry_v1_as_v2(&self.dict[base..base + 32]))
        }
    }

    #[inline]
    fn advance(&mut self) {
        self.idx += 1;
    }

    fn decode_remapped_into(&self, entry: &PostingDictEntryV2, remap: &[u32], out: &mut Vec<u32>) {
        if entry.num_blocks == 0 || entry.df == 0 {
            return;
        }
        let Some(start) = usize::try_from(entry.offset).ok() else {
            return;
        };
        let Some(blen) = usize::try_from(entry.byte_len).ok() else {
            return;
        };
        let Some(end) = start.checked_add(blen) else {
            return;
        };
        if end > self.post.len() {
            return;
        }
        let data = &self.post[start..end];
        let num_blocks = entry.num_blocks as usize;
        let total_df = entry.df as usize;

        if self.separated_skip {
            let Some(skip_bytes) = num_blocks.checked_mul(12) else {
                return;
            };
            if skip_bytes > data.len() {
                return;
            }
            for b in 0..num_blocks {
                let rel_start = if b == 0 {
                    0usize
                } else {
                    read_u32_le(data, (b - 1) * 12 + 8) as usize
                };
                let rel_end = read_u32_le(data, b * 12 + 8) as usize;
                let Some(abs_start) = skip_bytes.checked_add(rel_start) else {
                    break;
                };
                let Some(abs_end) = skip_bytes.checked_add(rel_end) else {
                    break;
                };
                if abs_start > abs_end || abs_end > data.len() {
                    break;
                }
                let payload = &data[abs_start..abs_end];
                let expected = if b + 1 < num_blocks {
                    BLOCK_SIZE
                } else {
                    total_df.saturating_sub(b * BLOCK_SIZE).min(BLOCK_SIZE)
                };
                let mut pos = 0usize;
                let mut prev = 0u32;
                let mut i = 0usize;
                while pos < payload.len() && (expected == 0 || i < expected) {
                    let Some(delta) = read_varint(payload, &mut pos) else {
                        break;
                    };
                    let doc = if i == 0 {
                        delta
                    } else {
                        prev.saturating_add(delta)
                    };
                    prev = doc;
                    i += 1;
                    if let Some(&new_d) = remap.get(doc as usize) {
                        if new_d != u32::MAX {
                            out.push(new_d);
                        }
                    }
                }
            }
        } else {
            let mut off = 0usize;
            for _ in 0..num_blocks {
                if off.checked_add(12).is_none_or(|e| e > data.len()) {
                    break;
                }
                let count = read_u16_le(data, off + 8) as usize;
                let plen = read_u16_le(data, off + 10) as usize;
                let Some(p_end) = (off + 12).checked_add(plen) else {
                    break;
                };
                if p_end > data.len() {
                    break;
                }
                let payload = &data[off + 12..p_end];
                let mut pos = 0usize;
                let mut prev = 0u32;
                for i in 0..count {
                    let Some(delta) = read_varint(payload, &mut pos) else {
                        break;
                    };
                    let doc = if i == 0 {
                        delta
                    } else {
                        prev.saturating_add(delta)
                    };
                    prev = doc;
                    if let Some(&new_d) = remap.get(doc as usize) {
                        if new_d != u32::MAX {
                            out.push(new_d);
                        }
                    }
                }
                off = p_end;
            }
        }
    }
}

/// K-way streaming merge of one Block-Max dictionary + postings channel without building
/// a corpus-wide `HashMap<u64, Vec<u32>>`. Holds at most one term's postings in RAM at a time.
fn merge_posting_channel_streaming(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    remap: &[Vec<u32>],
    dict_tag: u32,
    post_tag: u32,
    new_doc_count: u64,
    fact_kind_weights: &[f32],
) -> (Vec<u8>, Vec<u8>, u32) {
    let mut iters: Vec<ShardDictIter<'_>> = inputs
        .iter()
        .map(|(pack, _)| ShardDictIter::new(pack, dict_tag, post_tag))
        .collect();
    let mut heap: BinaryHeap<std::cmp::Reverse<(u64, usize)>> =
        BinaryHeap::with_capacity(iters.len());
    for (s, it) in iters.iter().enumerate() {
        if let Some(e) = it.current_entry() {
            heap.push(std::cmp::Reverse((e.key, s)));
        }
    }

    let mut dict_bytes = Vec::new();
    let mut post_bytes = Vec::new();
    let mut distinct_keys = 0u32;

    let mut merged_docs: Vec<u32> = Vec::new();
    let mut skip_buf: Vec<u8> = Vec::new();
    let mut payload_buf: Vec<u8> = Vec::new();
    let n = new_doc_count.max(1) as f64;

    while let Some(std::cmp::Reverse((key, _))) = heap.peek().copied() {
        merged_docs.clear();
        while let Some(std::cmp::Reverse((k2, s))) = heap.peek().copied() {
            if k2 != key {
                break;
            }
            heap.pop();
            if let Some(entry) = iters[s].current_entry() {
                iters[s].decode_remapped_into(&entry, &remap[s], &mut merged_docs);
            }
            iters[s].advance();
            if let Some(next_e) = iters[s].current_entry() {
                heap.push(std::cmp::Reverse((next_e.key, s)));
            }
        }

        if merged_docs.is_empty() {
            continue;
        }
        merged_docs.sort_unstable();
        merged_docs.dedup();
        distinct_keys = distinct_keys.saturating_add(1);

        let df = merged_docs.len() as u32;
        let surprisal = (n / df as f64).log2() as f32;
        let start_off = post_bytes.len() as u64;
        let mut global_max: f32 = 0.0;
        let num_blocks = merged_docs.len().div_ceil(BLOCK_SIZE) as u32;

        skip_buf.clear();
        skip_buf.reserve((num_blocks as usize) * 12);
        payload_buf.clear();
        payload_buf.reserve(merged_docs.len() * 2);

        for chunk in merged_docs.chunks(BLOCK_SIZE) {
            let last_doc = *chunk.last().unwrap();
            let mut block_max: f32 = 0.0;
            for &d in chunk {
                let s = surprisal * fact_kind_weights[d as usize];
                if s > block_max {
                    block_max = s;
                }
            }
            if block_max > global_max {
                global_max = block_max;
            }
            let mut prev = 0u32;
            for (i, &d) in chunk.iter().enumerate() {
                let delta = if i == 0 { d } else { d - prev };
                write_varint(delta, &mut payload_buf);
                prev = d;
            }
            let rel_payload_end = payload_buf.len().min(u32::MAX as usize) as u32;
            skip_buf.extend_from_slice(&last_doc.to_le_bytes());
            skip_buf.extend_from_slice(&block_max.to_bits().to_le_bytes());
            skip_buf.extend_from_slice(&rel_payload_end.to_le_bytes());
        }

        post_bytes.extend_from_slice(&skip_buf);
        post_bytes.extend_from_slice(&payload_buf);

        let byte_len = post_bytes.len() as u64 - start_off;
        encode_dict_entry_v2(
            &PostingDictEntryV2 {
                key,
                offset: start_off,
                byte_len,
                df,
                num_blocks,
                max_score_bits: global_max.to_bits(),
                reserved: 0,
            },
            &mut dict_bytes,
        );
    }

    (dict_bytes, post_bytes, distinct_keys)
}

fn remap_phonetic_subtable_into(
    sub: &ParsedPhoneticSub<'_>,
    shard_remap: &[u32],
    dest: &mut HashMap<String, Vec<u32>>,
) {
    let mut local_ids = Vec::new();
    for sid in 0..(sub.num_skels as u32) {
        let Some((skel_str, df, post_bytes)) = sub.skel_record(sid) else {
            continue;
        };
        local_ids.clear();
        let mut pos = 0usize;
        let mut prev = 0u32;
        let mut idx = 0u32;
        while idx < df && pos < post_bytes.len() {
            let Some(delta) = read_varint(post_bytes, &mut pos) else {
                break;
            };
            let old_d = if idx == 0 {
                delta
            } else {
                prev.saturating_add(delta)
            };
            prev = old_d;
            idx += 1;
            if let Some(&new_d) = shard_remap.get(old_d as usize) {
                if new_d != u32::MAX {
                    local_ids.push(new_d);
                }
            }
        }
        if !local_ids.is_empty() {
            dest.entry(skel_str.to_string())
                .or_default()
                .extend_from_slice(&local_ids);
        }
    }
}

type V1DecodeFn<'a> = &'a dyn Fn(&[TokenId]) -> String;

// In a resolved three-way merge each mask excludes unselected rows.
// Unlike LSM tombstones, excluded rows must not shadow a selected peer.
pub fn merge_selected<T: Tokenizer>(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    tokenizer: Option<&T>,
    opts: &BuildOptions,
) -> io::Result<Vec<u8>> {
    match tokenizer {
        Some(tok) => {
            merge_bpacks_core(inputs, Some(&|ids| tok.decode(ids)), true, opts, opts, None)
        }
        None => merge_bpacks_core(inputs, None, true, opts, opts, None),
    }
}

// Newer tombstones shadow older copies, except when masks select rows
// for a resolved merge. Facets and row serialization must see the same winners.
fn merge_winners<'a>(
    inputs: &'a [(&Bpack, Option<&Tombstone>)],
    selection_only: bool,
) -> impl Iterator<Item = FactMergeHead> + 'a {
    let next = move |s: usize, mut from: u32| loop {
        let (pack, tomb) = inputs[s];
        let (dense_id, meta, is_live) = next_shard_fact(pack, tomb, from)?;
        if !selection_only || is_live {
            return Some(FactMergeHead {
                fact_id_hash: meta.fact_id_hash,
                shard_idx: s,
                dense_id,
                meta,
                is_live,
            });
        }
        from = dense_id + 1;
    };
    let mut heap: BinaryHeap<_> = (0..inputs.len()).filter_map(|s| next(s, 0)).collect();
    std::iter::from_fn(move || loop {
        let winner = *heap.peek()?;
        while heap
            .peek()
            .is_some_and(|w| w.fact_id_hash == winner.fact_id_hash)
        {
            let w = heap.pop().unwrap();
            if let Some(row) = next(w.shard_idx, w.dense_id + 1) {
                heap.push(row);
            }
        }
        if winner.is_live {
            return Some(winner);
        }
    })
}

fn merged_facets(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    selection_only: bool,
    opts: &BuildOptions,
) -> io::Result<Vec<(u8, String)>> {
    // 1. Build unified FacetTable & per-shard O(1) `(new_source_pack_id, new_facet_mask)` lookup.
    // Explicit `opts.pack_facets` bits are honored; auto-assigned packs receive deterministic
    // non-colliding `(idx % 64)` bits across the merged sorted pack list rather than reusing
    // each shard's local `bit = 0`.
    let pack_to_bit = &opts.pack_facets;
    let mut all_pack_names: Vec<String> = opts.pack_facets.keys().cloned().collect();
    let mut live: Vec<_> = inputs
        .iter()
        .map(|(p, _)| vec![false; p.facet_names().len()])
        .collect();
    for row in merge_winners(inputs, selection_only) {
        let flag = live[row.shard_idx]
            .get_mut(row.meta.source_pack_id as usize)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid source pack ID"))?;
        *flag = true;
    }
    for ((pack, _), flags) in inputs.iter().zip(live) {
        for ((_, name), used) in pack.facet_names().iter().zip(flags) {
            if used {
                all_pack_names.push(name.clone());
            }
        }
    }
    all_pack_names.sort();
    all_pack_names.dedup();

    let mut used_bits: u64 = 0;
    for (name, &b) in pack_to_bit {
        validate_facet(name, b)?;
        used_bits |= 1u64 << (b & 63);
    }
    let mut next_free_bit = 0usize;

    let mut facet_table_entries: Vec<(u8, String)> = Vec::with_capacity(all_pack_names.len());
    for name in all_pack_names {
        let bit = if let Some(&explicit) = pack_to_bit.get(&name) {
            explicit
        } else {
            let mut assigned = (next_free_bit % 64) as u8;
            if used_bits != u64::MAX {
                for _ in 0..64 {
                    let cand = (next_free_bit % 64) as u8;
                    next_free_bit += 1;
                    if (used_bits & (1u64 << cand)) == 0 {
                        assigned = cand;
                        used_bits |= 1u64 << cand;
                        break;
                    }
                }
            } else {
                next_free_bit += 1;
            }
            assigned
        };
        facet_table_entries.push((bit, name));
    }

    Ok(facet_table_entries)
}

fn merge_bpacks_core(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    v1_decode_fn: Option<V1DecodeFn<'_>>,
    selection_only: bool,
    explicit: &BuildOptions,
    opts: &BuildOptions,
    source_digest: Option<[u8; 32]>,
) -> io::Result<Vec<u8>> {
    if inputs.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "merge_bpacks requires at least one input .bpack",
        ));
    }

    let mut non_empty_tok_hash: Option<u64> = None;
    for &(pack, _) in inputs {
        if pack.num_facts() > 0 {
            let h = pack.header().tokenizer_hash;
            match non_empty_tok_hash {
                None => non_empty_tok_hash = Some(h),
                Some(prev) if prev != h => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "cannot merge .bpack shards compiled with different tokenizers",
                    ));
                }
                _ => {}
            }
        }
    }
    let tokenizer_hash = non_empty_tok_hash.unwrap_or_else(|| inputs[0].0.header().tokenizer_hash);

    let facet_table_entries = merged_facets(inputs, selection_only, opts)?;
    let pack_ids: HashMap<_, _> = facet_table_entries
        .iter()
        .enumerate()
        .map(|(id, (bit, name))| (name, (id as u32, 1u64 << (bit & 63))))
        .collect();
    let mut shard_pack_lookup = Vec::with_capacity(inputs.len());
    for &(pack, _) in inputs {
        let mut table = Vec::with_capacity(pack.facet_names().len());
        for &(_old_bit, ref name) in pack.facet_names() {
            table.push(pack_ids.get(name).copied());
        }
        shard_pack_lookup.push(table);
    }

    // 2. Determine `use_u24` in O(K) when all shards already use u24; scan only non-u24 shards.
    let mut use_u24 = true;
    let mut tok_scratch: Vec<TokenId> = Vec::new();
    for &(pack, tomb) in inputs {
        if pack.num_facts() == 0 || pack.is_u24_arena() {
            continue;
        }
        for d in 0..pack.num_facts() {
            if tomb.is_some_and(|t| t.is_dead(d)) {
                continue;
            }
            pack.fact_tokens_into(d, &mut tok_scratch);
            if tok_scratch.iter().any(|&t| t > U24_MAX) {
                use_u24 = false;
                break;
            }
        }
        if !use_u24 {
            break;
        }
    }

    let mut remap: Vec<Vec<u32>> = inputs
        .iter()
        .map(|(p, _)| vec![u32::MAX; p.num_facts() as usize])
        .collect();
    let mut string_pool: Vec<u8> = Vec::new();
    let mut token_arena: Vec<u8> = Vec::new();
    let mut fact_metas: Vec<u8> = Vec::new();
    let mut span_scope_bytes: Vec<u8> = Vec::new();
    let mut fact_kind_weights: Vec<f32> = Vec::new();
    let mut alias_offsets: Vec<u64> = Vec::new();
    let mut alias_payload: Vec<u8> = Vec::new();
    let mut v1_kata_phon: HashMap<String, Vec<u32>> = HashMap::new();
    let mut v1_ascii_phon: HashMap<String, Vec<u32>> = HashMap::new();
    let mut phonetic_complete = true;

    let mut token_word_offset: u64 = 0;
    let mut next_new_dense: u32 = 0;

    for winner in merge_winners(inputs, selection_only) {
        let new_dense_id = next_new_dense;
        next_new_dense = next_new_dense.checked_add(1).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "merged fact count exceeds u32::MAX",
            )
        })?;
        remap[winner.shard_idx][winner.dense_id as usize] = new_dense_id;

        let src_pack = inputs[winner.shard_idx].0;
        let wm = winner.meta;
        fact_kind_weights.push(kind_weight(wm.kind()) as f32);

        // Stream-copy 16B TAG_SPAN_SCOPE record (or safe 16B zero default for legacy v1/v2 shards).
        match src_pack.raw_span_scope_record_bytes(winner.dense_id) {
            Some(rec_bytes) => span_scope_bytes.extend_from_slice(rec_bytes),
            None => span_scope_bytes.extend_from_slice(&[0u8; SPAN_SCOPE_RECORD_BYTES]),
        }

        // Direct binary copy of TokenArena slice (zero BPE decode).
        let block_off64 = token_word_offset.min(U48_MAX);
        let count = wm.block_len as usize;
        let mut written_tokens = 0u64;
        if count > 0 {
            let src_arena = src_pack.raw_token_arena_slice();
            let src_off = usize::try_from(wm.block_offset()).unwrap_or(usize::MAX);
            if src_pack.is_u24_arena() && use_u24 {
                let b_start = src_off.checked_mul(3);
                let b_end =
                    b_start.and_then(|bs| count.checked_mul(3).and_then(|n| bs.checked_add(n)));
                if let (Some(bs), Some(be)) = (b_start, b_end) {
                    if be <= src_arena.len() {
                        token_arena.extend_from_slice(&src_arena[bs..be]);
                        written_tokens = count as u64;
                    } else {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "corrupted u24 TokenArena slice in input .bpack",
                        ));
                    }
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "u24 TokenArena offset overflow in input .bpack",
                    ));
                }
            } else if !src_pack.is_u24_arena() && !use_u24 {
                let b_start = src_off.checked_mul(4);
                let b_end =
                    b_start.and_then(|bs| count.checked_mul(4).and_then(|n| bs.checked_add(n)));
                if let (Some(bs), Some(be)) = (b_start, b_end) {
                    if be <= src_arena.len() {
                        token_arena.extend_from_slice(&src_arena[bs..be]);
                        written_tokens = count as u64;
                    } else {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "corrupted u32 TokenArena slice in input .bpack",
                        ));
                    }
                } else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "u32 TokenArena offset overflow in input .bpack",
                    ));
                }
            } else {
                src_pack.fact_tokens_into(winner.dense_id, &mut tok_scratch);
                written_tokens = tok_scratch.len() as u64;
                if use_u24 {
                    for &tok in &tok_scratch {
                        let le = tok.to_le_bytes();
                        token_arena.push(le[0]);
                        token_arena.push(le[1]);
                        token_arena.push(le[2]);
                    }
                } else {
                    for &tok in &tok_scratch {
                        token_arena.extend_from_slice(&tok.to_le_bytes());
                    }
                }
            }
        }
        token_word_offset = token_word_offset.saturating_add(written_tokens);

        // Direct binary copy of StringPool title bytes.
        let raw_title = src_pack.raw_title_bytes(&wm);
        let (title_off, title_len) = if !raw_title.is_empty() {
            let off = string_pool.len().min(u32::MAX as usize) as u32;
            let len = raw_title.len().min(u16::MAX as usize);
            string_pool.extend_from_slice(&raw_title[..len]);
            (off, len as u16)
        } else {
            (0, 0)
        };

        // Direct binary copy of AliasCsr raw token sequence slice.
        alias_offsets.push(alias_payload.len() as u64);
        let raw_aliases = src_pack.raw_alias_payload_slice(winner.dense_id);
        if !raw_aliases.is_empty() {
            alias_payload.extend_from_slice(raw_aliases);
        }

        // Remap source_pack_id & facet_mask.
        let (new_source_pack_id, new_facet_mask) = shard_pack_lookup[winner.shard_idx]
            .get(wm.source_pack_id as usize)
            .copied()
            .flatten()
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "missing live source facet")
            })?;

        // Preserve 40-bit content Bloom directly on v2 shards; upgrade v1 shards cleanly
        // (including entity/predicate alias token sequences so Bloom stays zero-false-negative).
        let needs_phonetic = !src_pack.has_phonetic_index();
        let content_bloom40 = if src_pack.has_content_bloom() {
            if needs_phonetic {
                if let Some(dec) = v1_decode_fn {
                    src_pack.fact_tokens_into(winner.dense_id, &mut tok_scratch);
                    if !tok_scratch.is_empty() {
                        let decoded = dec(&tok_scratch);
                        for pt in crate::reasoning::extract_phonetic_tokens(&decoded) {
                            if pt.is_katakana {
                                v1_kata_phon
                                    .entry(pt.skeleton)
                                    .or_default()
                                    .push(new_dense_id);
                            } else {
                                v1_ascii_phon
                                    .entry(pt.skeleton)
                                    .or_default()
                                    .push(new_dense_id);
                            }
                        }
                    }
                } else {
                    phonetic_complete = false;
                }
            }
            wm.content_bloom40()
        } else if let Some(dec) = v1_decode_fn {
            src_pack.fact_tokens_into(winner.dense_id, &mut tok_scratch);
            let mut bloom = if tok_scratch.is_empty() {
                0
            } else {
                let decoded = dec(&tok_scratch);
                if needs_phonetic {
                    for pt in crate::reasoning::extract_phonetic_tokens(&decoded) {
                        if pt.is_katakana {
                            v1_kata_phon
                                .entry(pt.skeleton)
                                .or_default()
                                .push(new_dense_id);
                        } else {
                            v1_ascii_phon
                                .entry(pt.skeleton)
                                .or_default()
                                .push(new_dense_id);
                        }
                    }
                }
                crate::reasoning::compute_fact_content_bloom40(&decoded)
            };
            for (_, seq) in src_pack.fact_alias_token_seqs(winner.dense_id) {
                if !seq.is_empty() {
                    let alias_txt = dec(&seq);
                    bloom |= crate::reasoning::compute_fact_content_bloom40(&alias_txt);
                }
            }
            bloom
        } else {
            if needs_phonetic {
                phonetic_complete = false;
            }
            (1u64 << 40) - 1
        };

        let span_len24 = (wm.span_len() as u64).min(U24_MAX as u64);
        let new_meta = FactMetaV2 {
            fact_id_hash: wm.fact_id_hash,
            facet_mask: new_facet_mask,
            block_off_lo: (block_off64 & 0xffff_ffff) as u32,
            block_off_hi: ((block_off64 >> 32) & 0xffff) as u16,
            block_len: written_tokens.min(u16::MAX as u64) as u16,
            kind_flags: wm.kind_flags & !FLAG_SUPERSEDED,
            title_len,
            source_pack_id: new_source_pack_id,
            valid_from: wm.valid_from,
            valid_to: wm.valid_to,
            recorded_at: wm.recorded_at,
            title_off,
            span_start: wm.span_start,
            content_bloom_and_span_len: (content_bloom40 << 24) | span_len24,
        };
        encode_fact_meta_v2(&new_meta, &mut fact_metas);
    }

    if use_u24 && !token_arena.is_empty() {
        token_arena.push(0);
    }

    alias_offsets.push(alias_payload.len() as u64);
    let alias_u64 = alias_payload.len() > (u32::MAX as usize);
    let mut alias_csr = Vec::with_capacity(
        alias_offsets.len() * if alias_u64 { 8 } else { 4 } + alias_payload.len(),
    );
    if alias_u64 {
        for off in alias_offsets {
            alias_csr.extend_from_slice(&off.to_le_bytes());
        }
    } else {
        for off in alias_offsets {
            alias_csr.extend_from_slice(&(off as u32).to_le_bytes());
        }
    }
    alias_csr.extend_from_slice(&alias_payload);

    // 4. Pass 2: K-way streaming dictionary & postings merge across Token, Word, and Entity channels.
    let new_num_facts = next_new_dense;
    let new_doc_count = new_num_facts as u64;

    let (tok_dict, tok_post, _) = merge_posting_channel_streaming(
        inputs,
        &remap,
        TAG_TOKEN_DICT,
        TAG_TOKEN_POSTINGS,
        new_doc_count,
        &fact_kind_weights,
    );
    let (word_dict, word_post, _) = merge_posting_channel_streaming(
        inputs,
        &remap,
        TAG_WORD_DICT,
        TAG_WORD_POSTINGS,
        new_doc_count,
        &fact_kind_weights,
    );
    let (ent_dict, ent_post, num_entities) = merge_posting_channel_streaming(
        inputs,
        &remap,
        TAG_ENTITY_DICT,
        TAG_ENTITY_POSTINGS,
        new_doc_count,
        &fact_kind_weights,
    );

    // 5. Pass 3: Remap RelationCsr and PhoneticIndex without BPE decoding on v2 shards.
    let mut rel_edges: Vec<CompactRelationEdge> = Vec::new();
    for (s, &(pack, _)) in inputs.iter().enumerate() {
        let sec = pack.section_slice(TAG_RELATION_CSR);
        let n = sec.len() / 24;
        for idx in 0..n {
            let off = idx * 24;
            let old_d = read_u32_le(sec, off + 16);
            if let Some(&new_d) = remap[s].get(old_d as usize) {
                if new_d != u32::MAX {
                    rel_edges.push(CompactRelationEdge {
                        src_entity_hash: read_u64_le(sec, off),
                        dst_entity_hash: read_u64_le(sec, off + 8),
                        fact_dense_id: new_d,
                        rel_kind: sec[off + 20],
                        direction: sec[off + 21],
                        pad: 0,
                    });
                }
            }
        }
    }
    rel_edges.sort_unstable_by_key(|e| {
        (
            e.src_entity_hash,
            e.direction,
            e.fact_dense_id,
            e.dst_entity_hash,
            e.rel_kind,
        )
    });
    rel_edges.dedup();
    let mut rel_csr = Vec::with_capacity(rel_edges.len() * 24);
    for e in &rel_edges {
        rel_csr.extend_from_slice(&e.src_entity_hash.to_le_bytes());
        rel_csr.extend_from_slice(&e.dst_entity_hash.to_le_bytes());
        rel_csr.extend_from_slice(&e.fact_dense_id.to_le_bytes());
        rel_csr.push(e.rel_kind);
        rel_csr.push(e.direction);
        rel_csr.extend_from_slice(&e.pad.to_le_bytes());
    }

    let phonetic_sec = if phonetic_complete {
        let mut kata_phon_map = v1_kata_phon;
        let mut ascii_phon_map = v1_ascii_phon;
        for (s, &(pack, _)) in inputs.iter().enumerate() {
            if !pack.has_phonetic_index() {
                continue;
            }
            let sec = pack.section_slice(TAG_PHONETIC_INDEX);
            if sec.len() < 16 {
                continue;
            }
            let Ok(kata_len) = usize::try_from(read_u64_le(sec, 0)) else {
                continue;
            };
            let Ok(ascii_len) = usize::try_from(read_u64_le(sec, 8)) else {
                continue;
            };
            let Some(kata_end) = 16usize.checked_add(kata_len) else {
                continue;
            };
            let Some(ascii_end) = kata_end.checked_add(ascii_len) else {
                continue;
            };
            if ascii_end > sec.len() {
                continue;
            }
            if let Some(ksub) = ParsedPhoneticSub::parse(&sec[16..kata_end]) {
                remap_phonetic_subtable_into(&ksub, &remap[s], &mut kata_phon_map);
            }
            if let Some(asub) = ParsedPhoneticSub::parse(&sec[kata_end..ascii_end]) {
                remap_phonetic_subtable_into(&asub, &remap[s], &mut ascii_phon_map);
            }
        }
        for list in kata_phon_map.values_mut() {
            list.sort_unstable();
            list.dedup();
        }
        for list in ascii_phon_map.values_mut() {
            list.sort_unstable();
            list.dedup();
        }
        let sec = encode_phonetic_section(&kata_phon_map, &ascii_phon_map);
        Some((sec, kata_phon_map, ascii_phon_map))
    } else {
        None
    };
    let merged_tok_keys = (0..(tok_dict.len() / 40)).map(|i| read_u64_le(&tok_dict, i * 40));
    let shard_bloom = match &phonetic_sec {
        Some((_, kata_phon_map, ascii_phon_map)) => build_shard_bloom_from_maps(
            merged_tok_keys,
            kata_phon_map.keys(),
            ascii_phon_map.keys(),
        ),
        None => build_shard_bloom_from_maps(
            merged_tok_keys,
            std::iter::empty::<&String>(),
            std::iter::empty::<&String>(),
        ),
    };

    // 6. Facet table & final `.bpack` v2 assembly.
    let mut facet_table = Vec::new();
    facet_table.extend_from_slice(&(facet_table_entries.len() as u32).to_le_bytes());
    for (bit, name) in &facet_table_entries {
        let nb = truncate_utf8_bytes(name, u16::MAX as usize);
        facet_table.push(*bit);
        facet_table.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        facet_table.extend_from_slice(nb);
    }

    let mut sections_data: Vec<(u32, Vec<u8>)> = vec![
        (TAG_FACT_META, fact_metas),
        (TAG_TOKEN_ARENA, token_arena),
        (TAG_TOKEN_DICT, tok_dict),
        (TAG_TOKEN_POSTINGS, tok_post),
        (TAG_WORD_DICT, word_dict),
        (TAG_WORD_POSTINGS, word_post),
        (TAG_ENTITY_DICT, ent_dict),
        (TAG_ENTITY_POSTINGS, ent_post),
        (TAG_ALIAS_CSR, alias_csr),
        (TAG_RELATION_CSR, rel_csr),
        (TAG_STRING_POOL, string_pool),
        (TAG_FACET_TABLE, facet_table),
    ];
    if let Some((sec, _, _)) = phonetic_sec {
        sections_data.push((TAG_PHONETIC_INDEX, sec));
    }
    sections_data.push((TAG_SHARD_BLOOM, shard_bloom));
    sections_data.push((TAG_SPAN_SCOPE, span_scope_bytes));
    // Keep a common source commitment across compaction and read-only snapshots.
    let mut digests = inputs
        .iter()
        .map(|(p, _)| p.section_slice(TAG_SOURCE_SHA256))
        .filter(|d| !d.is_empty());
    if let Some(digest) = source_digest {
        sections_data.push((TAG_SOURCE_SHA256, digest.to_vec()));
    } else if let Some(first) = digests.next() {
        if digests.all(|d| d == first) {
            sections_data.push((TAG_SOURCE_SHA256, first.to_vec()));
        }
    }

    record_explicit_facets(&mut sections_data, &facet_table_entries, explicit);
    let num_sections = sections_data.len() as u32;
    let dir_end = 64 + sections_data.len() * 24;
    let mut out = vec![0u8; dir_end];
    pad_to_align(&mut out, SECTION_ALIGN);

    let mut dir_entries: Vec<SectionEntry> = Vec::with_capacity(sections_data.len());
    for (tag, data) in sections_data {
        pad_to_align(&mut out, SECTION_ALIGN);
        let offset = out.len() as u64;
        let length = data.len() as u64;
        out.extend_from_slice(&data);
        dir_entries.push(SectionEntry {
            tag,
            reserved: 0,
            offset,
            length,
        });
    }

    for (i, entry) in dir_entries.iter().enumerate() {
        let base = 64 + i * 24;
        out[base..base + 4].copy_from_slice(&entry.tag.to_le_bytes());
        out[base + 4..base + 8].copy_from_slice(&entry.reserved.to_le_bytes());
        out[base + 8..base + 16].copy_from_slice(&entry.offset.to_le_bytes());
        out[base + 16..base + 24].copy_from_slice(&entry.length.to_le_bytes());
    }

    let mut hdr_flags = BPACK_FLAG_SEPARATED_SKIP | BPACK_FLAG_HEADER_CRC_O1;
    if use_u24 {
        hdr_flags |= BPACK_FLAG_ARENA_U24;
    }
    if alias_u64 {
        hdr_flags |= BPACK_FLAG_ALIAS_U64;
    }

    let mut header = BpackHeader {
        magic: BPACK_MAGIC,
        version: BPACK_VERSION,
        flags: hdr_flags,
        tokenizer_hash,
        num_facts: new_num_facts,
        num_entities,
        num_sections,
        reserved: 0,
        doc_count: new_doc_count,
        checksum: 0,
        pad: 0,
    };
    write_header(&header, &mut out[0..64]);
    header.checksum = compute_v2_header_checksum(&out, dir_end);
    header.pad = compute_v2_payload_checksum(&out, dir_end);
    write_header(&header, &mut out[0..64]);
    Ok(out)
}

/// Zero-retokenize K-way binary merge of `inputs` (ordered oldest `0` to newest `K - 1`,
/// so newer shards win on `FactId` collisions) into `.bpack` v2 bytes without requiring a `Tokenizer`.
pub fn merge_bpacks_to_bytes(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    opts: &BuildOptions,
) -> io::Result<Vec<u8>> {
    merge_bpacks_core(inputs, None, false, opts, opts, None)
}

/// Zero-retokenize K-way binary merge of `inputs` written atomically to `out_path` (no `Tokenizer` required).
pub fn merge_bpacks(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    out_path: &Path,
    opts: &BuildOptions,
) -> io::Result<usize> {
    let bytes = merge_bpacks_core(inputs, None, false, opts, opts, None)?;
    write_atomic_bytes(out_path, &bytes)?;
    Ok(bytes.len())
}

/// Zero-retokenize K-way binary merge into `.bpack` v2 bytes. `.bpack` v2 shards incur zero
/// `tokenizer.decode` calls; optional `tokenizer` is used strictly to upgrade legacy `.bpack` v1
/// shards with exact 40-bit content Bloom masks and phonetic postings.
pub fn merge_bpacks_to_bytes_with_tokenizer<T: Tokenizer>(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    tokenizer: Option<&T>,
    opts: &BuildOptions,
) -> io::Result<Vec<u8>> {
    match tokenizer {
        Some(tok) => {
            let dec = |toks: &[TokenId]| tok.decode(toks);
            merge_bpacks_core(inputs, Some(&dec), false, opts, opts, None)
        }
        None => merge_bpacks_core(inputs, None, false, opts, opts, None),
    }
}

/// Zero-retokenize K-way binary merge written atomically to `out_path` (`.bpack` v2 shards incur
/// zero `tokenizer.decode` calls).
pub fn merge_bpacks_with_tokenizer<T: Tokenizer>(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    out_path: &Path,
    tokenizer: Option<&T>,
    opts: &BuildOptions,
) -> io::Result<usize> {
    let bytes = merge_bpacks_to_bytes_with_tokenizer(inputs, tokenizer, opts)?;
    write_atomic_bytes(out_path, &bytes)?;
    Ok(bytes.len())
}

// ============================================================================
// Phase 3: Shared-Theta Multi-Shard Block-Max WAND, Shard Bloom Pruning &
//          Size-Capped Partitioned Binary Merge
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct MultiHeapHit {
    shard_idx: usize,
    dense_id: u32,
    fact_id: FactId,
    score: f64,
}

impl MultiHeapHit {
    fn better_than(&self, other: &Self) -> bool {
        match self
            .score
            .partial_cmp(&other.score)
            .unwrap_or(std::cmp::Ordering::Equal)
        {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => self.fact_id < other.fact_id,
        }
    }
}

impl PartialEq for MultiHeapHit {
    fn eq(&self, other: &Self) -> bool {
        self.fact_id == other.fact_id && self.score.to_bits() == other.score.to_bits()
    }
}
impl Eq for MultiHeapHit {}

impl PartialOrd for MultiHeapHit {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for MultiHeapHit {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| self.fact_id.cmp(&other.fact_id))
    }
}

/// Exact Top-K retrieval across multiple `.bpack` shards (`shards[0]` = oldest .. `shards[S - 1]` = newest)
/// combining:
/// 1. **Per-Shard 64-Kbit Bloom Pruning** (skipping cold shards in $O(|Q|)$ without dictionary `mmap` reads),
/// 2. **Exact Unified Global IDF** (`global_doc_count` & summed `global_df`), and
/// 3. **Shared-Theta Block-Max WAND** (carrying one monotonic Top-$K$ threshold `theta` from newest to oldest shards,
///    skipping whole shards whose total upper bound `<= theta` and skipping blocks in $O(\log \Delta B)$).
pub fn search_multi_shard_block_max_wand<'f>(
    shards: &[(&Bpack, Option<&Tombstone>)],
    query_tokens: &[TokenId],
    facet_filter: impl Into<FacetFilter<'f>>,
    top_k: usize,
) -> (Vec<MultiShardHit>, MultiShardSearchStats) {
    let facet_filter = facet_filter.into();
    let mut mstats = MultiShardSearchStats::default();
    if top_k == 0 || query_tokens.is_empty() || shards.is_empty() {
        return (Vec::new(), mstats);
    }

    if shards.len() == 1 && shards[0].1.is_none_or(|t| t.dead_count() == 0) {
        let (pack, tomb) = shards[0];
        if !pack.bloom_might_match_tokens(query_tokens) {
            if pack.num_facts() > 0 {
                mstats.shards_bloom_pruned = 1;
            }
            return (Vec::new(), mstats);
        }
        let (hits, st) = pack.search_block_max_wand(query_tokens, facet_filter, tomb, top_k);
        mstats.stats = st;
        if pack.num_facts() > 0 {
            mstats.shards_evaluated = 1;
        }
        let out = hits
            .into_iter()
            .map(|h| MultiShardHit {
                shard_idx: 0,
                dense_id: h.dense_id,
                fact_id: h.fact_id,
                score: h.score,
            })
            .collect();
        return (out, mstats);
    }

    let mut uniq: Vec<TokenId> = query_tokens.to_vec();
    uniq.sort_unstable();
    uniq.dedup();

    let mut global_doc_count: u64 = 0;
    let mut shard_live_docs: Vec<u64> = Vec::with_capacity(shards.len());
    for &(pack, tomb) in shards {
        let dead = tomb.map_or(0u64, |t| t.dead_count() as u64);
        let live = if pack.num_facts() == 0 || dead >= pack.num_facts() as u64 {
            0
        } else {
            pack.doc_count().saturating_sub(dead)
        };
        shard_live_docs.push(live);
        global_doc_count = global_doc_count.saturating_add(live);
    }
    global_doc_count = global_doc_count.max(1);

    let mut global_df = vec![0u64; uniq.len()];
    let mut shard_entries: Vec<Vec<(usize, PostingDictEntryV2)>> = Vec::with_capacity(shards.len());

    for (s_idx, &(pack, _)) in shards.iter().enumerate() {
        let live = shard_live_docs[s_idx];
        if pack.num_facts() == 0 || live == 0 {
            shard_entries.push(Vec::new());
            continue;
        }
        if !pack.bloom_might_match_tokens(&uniq) {
            mstats.shards_bloom_pruned += 1;
            shard_entries.push(Vec::new());
            continue;
        }
        let mut matched_terms = Vec::new();
        for (q_idx, &tok) in uniq.iter().enumerate() {
            if !pack.bloom_contains_token(tok) {
                continue;
            }
            if let Some(entry) = pack.lookup_dict(TAG_TOKEN_DICT, tok as u64) {
                if entry.df > 0 && entry.num_blocks > 0 {
                    let df_contrib =
                        u64::from(pack.live_df(&entry, shards[s_idx].1, &mut mstats.stats));
                    global_df[q_idx] = global_df[q_idx].saturating_add(df_contrib);
                    matched_terms.push((q_idx, entry));
                }
            }
        }
        if matched_terms.is_empty() {
            mstats.shards_evaluated += 1;
        }
        shard_entries.push(matched_terms);
    }

    let mut global_surprisal = vec![0.0f64; uniq.len()];
    for (q_idx, &gdf) in global_df.iter().enumerate() {
        if gdf > 0 {
            let n_eff = global_doc_count.max(gdf);
            global_surprisal[q_idx] = ((n_eff as f64) / (gdf as f64)).log2();
        }
    }

    let mut heap: BinaryHeap<MultiHeapHit> =
        BinaryHeap::with_capacity(top_k.min(global_doc_count as usize).saturating_add(1));
    let mut theta: f64 = 0.0;
    let mut seen_fact_ids: std::collections::HashSet<FactId> = std::collections::HashSet::new();

    // Evaluate from newest shard (S - 1) down to oldest shard (0) so newer L1 shards
    // win on FactId overlap and raise `theta` early before entering large L2 base shards.
    for s_idx in (0..shards.len()).rev() {
        let terms = &shard_entries[s_idx];
        if terms.is_empty() {
            continue;
        }
        let (pack, tombstone) = shards[s_idx];
        let matches_facet = facet_filter.resolve(pack);
        let post_sec = pack.section_slice(TAG_TOKEN_POSTINGS);
        let separated_skip = pack.has_separated_skip();
        let shard_doc_n = pack.doc_count().max(1) as f64;

        let mut cursors: Vec<BlockCursor<'_>> = Vec::with_capacity(terms.len());
        let mut shard_ub_sum = 0.0f64;

        for &(q_idx, ref entry) in terms {
            let Some(start) = usize::try_from(entry.offset).ok() else {
                continue;
            };
            let Some(blen) = usize::try_from(entry.byte_len).ok() else {
                continue;
            };
            let Some(end) = start.checked_add(blen) else {
                continue;
            };
            if end > post_sec.len() {
                continue;
            }
            let g_surp = global_surprisal[q_idx];
            if global_doc_count > 1 && g_surp <= 0.0 {
                mstats.stats.blocks_skipped += entry.num_blocks as usize;
                continue;
            }
            let local_surp = (shard_doc_n / (entry.df.max(1) as f64)).log2() as f32;
            let (scale, zero_ub) = if local_surp > 1e-6 {
                ((g_surp as f32) / local_surp, 0.0f32)
            } else {
                (1.0f32, (g_surp as f32) * MAX_KIND_WEIGHT_F32)
            };
            let c = BlockCursor::new_scaled(
                &post_sec[start..end],
                entry.num_blocks as usize,
                entry.df as usize,
                entry.max_score(),
                g_surp,
                scale,
                zero_ub,
                separated_skip,
                &mut mstats.stats,
            );
            if c.has_doc() {
                shard_ub_sum += c.global_max as f64;
                cursors.push(c);
            }
        }

        if cursors.is_empty() {
            mstats.shards_evaluated += 1;
            continue;
        }
        if heap.len() >= top_k && shard_ub_sum + wand_score_eps(theta) < theta {
            mstats.shards_theta_pruned += 1;
            continue;
        }
        mstats.shards_evaluated += 1;

        loop {
            cursors.retain(|c| c.has_doc());
            if cursors.is_empty() {
                break;
            }
            cursors.sort_unstable_by_key(|c| c.cur_doc());

            let eps = wand_score_eps(theta);
            let mut ub_sum = 0.0f64;
            let mut pivot_idx = None;
            for (i, c) in cursors.iter().enumerate() {
                ub_sum += c.global_max as f64;
                // Zero-score ties can only improve the heap while this
                // sorted shard still has smaller FactIds.
                let tie_can_win = theta == 0.0
                    && ub_sum == 0.0
                    && heap.peek().is_some_and(|worst| {
                        pack.fact_meta_v2(cursors[0].cur_doc())
                            .is_some_and(|m| m.fact_id_hash < worst.fact_id)
                    });
                if heap.len() < top_k || tie_can_win || (ub_sum > 0.0 && ub_sum + eps >= theta) {
                    pivot_idx = Some(i);
                    break;
                }
            }
            let Some(p_idx) = pivot_idx else {
                break;
            };
            let pivot_doc = cursors[p_idx].cur_doc();

            let mut p_end = p_idx;
            while p_end + 1 < cursors.len() && cursors[p_end + 1].cur_doc() == pivot_doc {
                p_end += 1;
            }

            let mut bm_sum = 0.0f64;
            let mut min_block_end = u32::MAX;
            for c in &mut cursors[..=p_end] {
                if let Some((b_max, b_end)) = c.shallow_block_for(pivot_doc, &mut mstats.stats) {
                    bm_sum += b_max as f64;
                    if b_end < min_block_end {
                        min_block_end = b_end;
                    }
                }
            }

            if heap.len() >= top_k && bm_sum + eps < theta {
                let next_after_pivot = if p_end + 1 < cursors.len() {
                    cursors[p_end + 1].cur_doc()
                } else {
                    u32::MAX
                };
                let next_target = min_block_end
                    .saturating_add(1)
                    .min(next_after_pivot)
                    .max(pivot_doc.saturating_add(1));
                let mut best_c = 0usize;
                for i in 1..=p_end {
                    if cursors[i].global_max > cursors[best_c].global_max {
                        best_c = i;
                    }
                }
                if cursors[best_c].cur_doc() < next_target {
                    cursors[best_c].advance_to(next_target, &mut mstats.stats);
                } else {
                    cursors[best_c].advance_one(&mut mstats.stats);
                }
                continue;
            }

            if cursors[0].cur_doc() == pivot_doc {
                let mut base_score = 0.0f64;
                for c in &mut cursors[..=p_end] {
                    if c.cur_doc() == pivot_doc {
                        base_score += c.surprisal;
                        c.advance_one(&mut mstats.stats);
                    }
                }

                if let Some(meta) = pack.fact_meta_v2(pivot_doc) {
                    let fid = meta.fact_id_hash;
                    if seen_fact_ids.insert(fid) {
                        let dead = tombstone.is_some_and(|t| t.is_dead(pivot_doc));
                        let facet_ok = matches_facet(&meta);
                        if !dead
                            && !meta.is_superseded()
                            && facet_ok
                            && !is_shadowed_by_newer_shard(shards, s_idx, fid)
                        {
                            mstats.stats.docs_scored += 1;
                            let final_score = base_score * kind_weight(meta.kind());
                            if global_doc_count > 1 && final_score <= 0.0 {
                                continue;
                            }
                            let candidate = MultiHeapHit {
                                shard_idx: s_idx,
                                dense_id: pivot_doc,
                                fact_id: fid,
                                score: final_score,
                            };
                            if heap.len() < top_k {
                                heap.push(candidate);
                                if heap.len() == top_k {
                                    theta = heap.peek().unwrap().score;
                                }
                            } else if let Some(worst) = heap.peek() {
                                if candidate.better_than(worst) {
                                    heap.pop();
                                    heap.push(candidate);
                                    theta = heap.peek().unwrap().score;
                                }
                            }
                        }
                    }
                }
            } else {
                for c in &mut cursors[..p_idx] {
                    if c.cur_doc() < pivot_doc {
                        c.advance_to(pivot_doc, &mut mstats.stats);
                    }
                }
            }
        }
    }

    let mut results: Vec<MultiShardHit> = heap
        .into_iter()
        .map(|h| MultiShardHit {
            shard_idx: h.shard_idx,
            dense_id: h.dense_id,
            fact_id: h.fact_id,
            score: h.score,
        })
        .collect();
    results.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.fact_id.cmp(&b.fact_id))
    });
    (results, mstats)
}

#[inline]
fn is_shadowed_by_newer_shard(
    shards: &[(&Bpack, Option<&Tombstone>)],
    s_idx: usize,
    fact_id: FactId,
) -> bool {
    shards[s_idx + 1..]
        .iter()
        .any(|(newer, _)| newer.contains_fact_id(fact_id))
}

/// Multi-shard cross-script Katakana ↔ ASCII phonetic search with per-shard 64-Kbit Bloom pruning.
pub fn search_multi_shard_phonetic_cross_script<'f>(
    shards: &[(&Bpack, Option<&Tombstone>)],
    q_phon: &[PhoneticToken],
    facet_filter: impl Into<FacetFilter<'f>>,
    top_k: usize,
) -> Vec<MultiShardHit> {
    let facet_filter = facet_filter.into();
    if q_phon.is_empty() || top_k == 0 || shards.is_empty() {
        return Vec::new();
    }
    let global_docs: u64 = shards
        .iter()
        .map(|(p, t)| {
            let dead = t.map_or(0u64, |tb| tb.dead_count() as u64);
            (p.num_facts() as u64).saturating_sub(dead)
        })
        .sum::<u64>()
        .max(2);
    let mut by_fid: HashMap<FactId, MultiShardHit> = HashMap::new();
    for s_idx in (0..shards.len()).rev() {
        let (pack, tomb) = shards[s_idx];
        if !pack.bloom_might_match_phonetics(q_phon) {
            continue;
        }
        for ph in pack.search_phonetic_cross_script_with_doc_count(
            q_phon,
            facet_filter,
            tomb,
            top_k,
            global_docs,
        ) {
            if by_fid.contains_key(&ph.fact_id)
                || is_shadowed_by_newer_shard(shards, s_idx, ph.fact_id)
            {
                continue;
            }
            by_fid.insert(
                ph.fact_id,
                MultiShardHit {
                    shard_idx: s_idx,
                    dense_id: ph.dense_id,
                    fact_id: ph.fact_id,
                    score: ph.score,
                },
            );
        }
    }
    let mut out: Vec<MultiShardHit> = by_fid.into_values().collect();
    out.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.fact_id.cmp(&b.fact_id))
    });
    out.truncate(top_k);
    out
}

/// Partitioned K-way zero-retokenize binary merge: when total surviving facts exceed
/// `max_facts_per_shard`, splits the merged output into multiple size-capped `.bpack` v2 partitions
/// (`<= max_facts_per_shard` each), lifting the single-file `u32` (`4.29B` fact) ceiling.
pub fn merge_bpacks_partitioned_with_tokenizer<T: Tokenizer>(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    max_facts_per_shard: u32,
    tokenizer: Option<&T>,
    opts: &BuildOptions,
) -> io::Result<Vec<Vec<u8>>> {
    merge_with_pinned_facets(inputs, max_facts_per_shard, tokenizer, opts, opts)
}

/// Partition a tiered merge while distinguishing temporary layout pins from user assignments.
pub fn merge_with_pinned_facets<T: Tokenizer>(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    max_facts_per_shard: u32,
    tokenizer: Option<&T>,
    opts: &BuildOptions,
    explicit: &BuildOptions,
) -> io::Result<Vec<Vec<u8>>> {
    merge_partitions(inputs, max_facts_per_shard, tokenizer, opts, explicit, None)
}

/// Commit a verified source to every partition in the same publication as its facts.
pub fn merge_partitions<T: Tokenizer>(
    inputs: &[(&Bpack, Option<&Tombstone>)],
    max_facts_per_shard: u32,
    tokenizer: Option<&T>,
    opts: &BuildOptions,
    explicit: &BuildOptions,
    source_digest: Option<[u8; 32]>,
) -> io::Result<Vec<Vec<u8>>> {
    let merge = |parts: &[(&Bpack, Option<&Tombstone>)], layout: &BuildOptions| match tokenizer {
        Some(tok) => merge_bpacks_core(
            parts,
            Some(&|ids| tok.decode(ids)),
            false,
            explicit,
            layout,
            source_digest,
        ),
        None => merge_bpacks_core(parts, None, false, explicit, layout, source_digest),
    };
    let cap = max_facts_per_shard.max(1);
    let total_upper: u64 = inputs
        .iter()
        .map(|(p, t)| {
            let dead = t.map_or(0u64, |tb| tb.dead_count() as u64);
            (p.num_facts() as u64).saturating_sub(dead)
        })
        .sum();
    if total_upper <= cap as u64 {
        return Ok(vec![merge(inputs, opts)?]);
    }

    // Deduplicate surviving `(shard_idx, dense_id)` winners in `fact_id_hash` order,
    // then slice into `<= cap` partition tombstones and emit each partition via `merge_bpacks_to_bytes_with_tokenizer`.
    let winners: Vec<_> = merge_winners(inputs, false)
        .map(|w| (w.shard_idx, w.dense_id))
        .collect();

    if winners.len() <= cap as usize {
        return Ok(vec![merge(inputs, opts)?]);
    }

    // All partitions share one live table, even when an individual
    // partition contains only a subset of those source packs.
    let shared = BuildOptions {
        pack_facets: merged_facets(inputs, false, opts)?
            .into_iter()
            .map(|(bit, name)| (name, bit))
            .collect(),
    };
    let mut partitions = Vec::new();
    for chunk in winners.chunks(cap as usize) {
        let mut part_tombs: Vec<Tombstone> = inputs
            .iter()
            .map(|(p, _)| {
                let mut t = Tombstone::new(p.num_facts());
                for d in 0..p.num_facts() {
                    t.mark_dead(d);
                }
                t
            })
            .collect();
        for &(s_idx, d_id) in chunk {
            part_tombs[s_idx].revive(d_id);
        }
        let part_inputs: Vec<(&Bpack, Option<&Tombstone>)> = inputs
            .iter()
            .enumerate()
            .map(|(s, &(p, _))| (p, Some(&part_tombs[s])))
            .collect();
        partitions.push(merge(&part_inputs, &shared)?);
    }
    Ok(partitions)
}

// ============================================================================
// U3: .bsrc Verbatim Source Sidecar (mmap) & High-Confidence Verbatim Promotion
// ============================================================================

const BSRC_MAGIC: [u8; 8] = *b"BSRC\x00\x01\x00\x00";
const BSRC_HEADER_LEN: usize = 24;

/// Zero-copy `mmap`-backed verbatim source text store (`.bsrc` sidecar).
/// Pairs with `.bpack` `FactMeta` byte spans `(span_start, span_end)` so
/// high-confidence facts can be promoted to exact verbatim excerpts on demand.
pub struct BsrcStore {
    backing: Backing,
    text_len: usize,
}

impl BsrcStore {
    /// Load a supplied source sidecar, distinguishing absence from an invalid file.
    pub fn for_pack(path: &Path) -> io::Result<Option<Self>> {
        let source = path.with_extension("bsrc");
        match source.symlink_metadata() {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
            Ok(meta) if meta.is_file() && source != path => Self::open(&source).map(Some),
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid .bsrc path",
            )),
        }
    }

    /// Atomically write UTF-8 verbatim source text to a `.bsrc` file with FNV-1a checksum.
    pub fn write(path: &Path, source_text: &str) -> io::Result<usize> {
        let bytes = source_text.as_bytes();
        let checksum = fnv1a(bytes);
        let mut buf = Vec::with_capacity(BSRC_HEADER_LEN + bytes.len());
        buf.extend_from_slice(&BSRC_MAGIC);
        buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf.extend_from_slice(bytes);
        write_atomic_bytes(path, &buf)?;
        Ok(buf.len())
    }

    /// Open a `.bsrc` file via zero-copy `mmap` (on Unix) and verify magic + checksum.
    pub fn open(path: &Path) -> io::Result<Self> {
        let backing = mmap_readonly(path)?;
        Self::from_backing(backing)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> io::Result<Self> {
        Self::from_backing(Backing::owned(bytes))
    }

    fn from_backing(backing: Backing) -> io::Result<Self> {
        let slice = backing.as_slice();
        if slice.len() < BSRC_HEADER_LEN || slice[..8] != BSRC_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .bsrc magic or truncated header",
            ));
        }
        let raw_text_len = u64::from_le_bytes(slice[8..16].try_into().unwrap());
        let expected_crc = u64::from_le_bytes(slice[16..24].try_into().unwrap());
        let Some(text_len) = usize::try_from(raw_text_len).ok() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "overflow in .bsrc payload length",
            ));
        };
        let Some(payload_end) = BSRC_HEADER_LEN.checked_add(text_len) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "overflow in .bsrc payload end",
            ));
        };
        if slice.len() != payload_end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid .bsrc payload length",
            ));
        }
        let payload = &slice[BSRC_HEADER_LEN..payload_end];
        if fnv1a(payload) != expected_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bsrc checksum mismatch",
            ));
        }
        if std::str::from_utf8(payload).is_err() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                ".bsrc payload is not valid UTF-8",
            ));
        }
        Ok(Self { backing, text_len })
    }

    /// Revalidate on access because mapped pages can reflect external writes.
    pub fn as_str(&self) -> &str {
        let bytes = &self.backing.as_slice()[BSRC_HEADER_LEN..][..self.text_len];
        std::str::from_utf8(bytes).unwrap_or("")
    }

    /// Slice a bounds- and char-boundary-checked verbatim excerpt.
    pub fn excerpt(&self, span: (usize, usize)) -> Option<&str> {
        let (s, e) = span;
        let bytes = &self.backing.as_slice()[BSRC_HEADER_LEN..][..self.text_len];
        if s < e && e <= bytes.len() {
            std::str::from_utf8(&bytes[s..e]).ok()
        } else {
            None
        }
    }
}

impl Bpack {
    /// Verify the binding, including packs predating the embedded digest.
    pub fn verify_source<T: Tokenizer>(
        &self,
        tok: &T,
        text: &str,
        path: Option<&Path>,
    ) -> io::Result<()> {
        use crate::crypto::hash256;
        let mismatch = || io::Error::new(io::ErrorKind::InvalidData, "mismatched .bsrc source");
        if !self.verify_tokenizer(tok) || !self.source_digest_matches(text) {
            return Err(mismatch());
        }
        // Older research writers committed both digests in the BRES v1 envelope.
        if let Some(path) = path.filter(|_| !self.has_source_digest()) {
            let side = path.with_extension("bres");
            if side.try_exists()? {
                let bytes = std::fs::read(side)?;
                if bytes.len() < 104
                    || bytes[..8] != *b"BRES\x01\0\0\0"
                    || bytes[8..40] != hash256(self.as_bytes())
                    || bytes[40..72] != hash256(text.as_bytes())
                    || bytes[bytes.len() - 32..] != hash256(&bytes[..bytes.len() - 32])
                {
                    return Err(mismatch());
                }
            }
        }
        let legacy = !self.has_source_digest();
        let mut spans = Vec::new();
        for d in 0..self.num_facts() {
            if let Some(span) = self.fact_span(d) {
                self.checked_excerpt(tok, d, text).ok_or_else(mismatch)?;
                if legacy {
                    spans.push(span);
                }
            }
        }
        // Legacy packs can attest only to indexed text and whitespace separators.
        if legacy {
            spans.sort_unstable();
            let mut covered_end = 0;
            for (start, end) in spans {
                if start > covered_end
                    && !text
                        .get(covered_end..start)
                        .is_some_and(|s| s.trim().is_empty())
                {
                    return Err(mismatch());
                }
                covered_end = covered_end.max(end);
            }
            if covered_end == 0 || covered_end != text.len() {
                return Err(mismatch());
            }
        }
        Ok(())
    }

    pub fn has_source_digest(&self) -> bool {
        self.sections.contains_key(&TAG_SOURCE_SHA256)
    }

    pub fn source_digest_matches(&self, text: &str) -> bool {
        if self.has_source_digest() {
            self.section_slice(TAG_SOURCE_SHA256) == crate::crypto::hash256(text.as_bytes())
        } else {
            !self.is_research()
        }
    }

    /// Direct research occurrences are raw. Generic ingest also normalizes
    /// dates, width and number grouping before encoding the statement.
    pub fn checked_excerpt<'a, T: Tokenizer>(
        &self,
        tok: &T,
        d: u32,
        text: &'a str,
    ) -> Option<&'a str> {
        let excerpt = self.verbatim_excerpt(d, text)?;
        let tokens = self.fact_tokens(d);
        let day = self.fact_meta_v2(d)?.recorded_at as Day;
        (!tokens.is_empty()
            && (tok.encode_fact(excerpt).tokens == tokens
                || (!self.is_research()
                    && tok
                        .encode_fact(&crate::normalize::normalize_text(excerpt, day))
                        .tokens
                        == tokens)))
            .then_some(excerpt)
    }

    /// Pack top hits within `budget_tokens`, promoting the highest-confidence hit(s)
    /// to their exact verbatim source excerpt from `bsrc` whenever the verbatim span
    /// fits within the remaining token budget (U3).
    pub fn pack_with_verbatim_promotion<T: Tokenizer>(
        &self,
        tokenizer: &T,
        hits: &[BpackHit],
        budget_tokens: usize,
        bsrc: Option<&BsrcStore>,
        max_promoted: usize,
    ) -> Vec<TokenId> {
        let delim = tokenizer.delimiter();
        let mut out = Vec::new();
        let mut used = 0usize;
        let bsrc = bsrc
            .map(BsrcStore::as_str)
            .filter(|text| self.source_digest_matches(text));
        let mut promoted = 0usize;
        let mut tok_buf = Vec::new();

        for hit in hits {
            let mut candidate_tokens: Option<Vec<TokenId>> = None;
            if promoted < max_promoted {
                if let Some(src) = bsrc {
                    if let Some(excerpt) = self.checked_excerpt(tokenizer, hit.dense_id, src) {
                        let enc = tokenizer.encode_text(excerpt);
                        if !enc.is_empty() {
                            let cost = enc.len() + usize::from(!out.is_empty());
                            if used + cost <= budget_tokens {
                                candidate_tokens = Some(enc);
                                promoted += 1;
                            }
                        }
                    }
                }
            }

            let toks: &[TokenId] = if let Some(ref c) = candidate_tokens {
                c.as_slice()
            } else {
                self.fact_tokens_into(hit.dense_id, &mut tok_buf);
                tok_buf.as_slice()
            };
            if toks.is_empty() {
                continue;
            }
            let cost = toks.len() + usize::from(!out.is_empty());
            if used + cost > budget_tokens {
                continue;
            }
            if !out.is_empty() {
                out.push(delim);
            }
            out.extend_from_slice(toks);
            used += cost;
        }
        out
    }
}

#[cfg(test)]
mod u3_tests {
    use super::*;
    use crate::index::Index;
    use crate::store::Store;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn empty_facet_round_trips_and_invalid_flags_fail_closed() {
        let tok = O200kTokenizer::new();
        let opts = BuildOptions {
            pack_facets: HashMap::from([("empty".to_owned(), 0)]),
        };
        let pack =
            Bpack::from_bytes(compile_to_bytes(&Store::new(), &Index::new(), &tok, &opts)).unwrap();
        let mut bytes = merge_bpacks_to_bytes(&[(&pack, None)], &opts).unwrap();
        let merged = Bpack::from_bytes(bytes.clone()).unwrap();
        assert_eq!(merged.facet_names(), pack.facet_names());
        assert_eq!(merged.explicit_facets().collect::<Vec<_>>(), [("empty", 0)]);
        bytes[merged.sections[&TAG_EXPLICIT_FACETS].0] = 2;
        assert!(matches!(Bpack::from_bytes(bytes),Err(e) if e.kind()==io::ErrorKind::InvalidData));
        let oversized = BuildOptions {
            pack_facets: HashMap::from([("x".repeat(4097), 17)]),
        };
        assert!(merge_bpacks_to_bytes(&[(&pack, None)], &oversized).is_err());
    }

    #[test]
    fn parallel_content_features_match_dense_serial_order() {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let raws = (0..263)
            .map(|n| crate::ingest::RawFact {
                statement: format!("Tokyo processes カタカナ item {n}."),
                source_span: (0, 0),
                aliases: vec![("Tokyo".into(), "東京".into())],
                title: None,
            })
            .collect::<Vec<_>>();
        crate::ingest::ingest_raw_facts(&mut store, &mut index, &tok, &raws, "test", 0);
        let facts: Vec<_> = store.all_facts().collect();
        let texts: Vec<_> = facts.iter().map(|f| tok.decode(&f.block.tokens)).collect();
        assert_eq!(facts.len(), 263);
        assert_eq!(
            content_features(&tok, &facts, &texts, 1),
            content_features(&tok, &facts, &texts, 4)
        );
    }

    #[test]
    fn empty_token_block_roundtrips_in_both_pack_versions() {
        let tok = crate::tokenizer::NaiveTokenizer;
        let mut store = Store::new();
        let mut index = Index::new();
        let ids = crate::ingest::ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[crate::ingest::RawFact {
                statement: "Stub".into(),
                source_span: (0, 4),
                aliases: vec![],
                title: None,
            }],
            "spec",
            20000,
        );
        let mut fact = store.remove(ids[0]).unwrap();
        fact.block.tokens.clear();
        store.insert(fact);

        let opts = BuildOptions::default();
        for bytes in [
            compile_to_bytes_v1(&store, &index, &tok, &opts),
            compile_to_bytes(&store, &index, &tok, &opts),
        ] {
            let pack = Bpack::from_bytes(bytes).unwrap();
            assert_eq!(pack.num_facts(), 1);
            assert!(pack.contains_fact_id(ids[0]));
            assert_eq!(pack.token_arena_byte_len(), 0);
            assert!(pack.fact_tokens(0).is_empty());
        }
    }

    #[test]
    fn atomic_writer_replaces_files_and_cleans_up_after_failed_rename() {
        let dir = std::env::temp_dir().join(format!("babelea_atomic_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pack");
        write_atomic_bytes(&path, b"old").unwrap();
        write_atomic_bytes(&path, b"new").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        let existing_dir = dir.join("directory");
        std::fs::create_dir(&existing_dir).unwrap();
        assert!(write_atomic_bytes(&existing_dir, b"cannot publish").is_err());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn u3_bsrc_sidecar_roundtrip_and_verbatim_promotion() {
        let tok = O200kTokenizer::new();
        let source = "Reactor-7 nominal pressure is 14.82 MPa at 312.5 K under steady load.";
        let mut store = Store::new();
        let mut index = Index::new();
        crate::ingest::ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[crate::ingest::RawFact {
                statement: source.to_string(),
                source_span: (0, source.len()),
                aliases: vec![],
                title: None,
            }],
            "spec",
            20000,
        );

        let dir = std::env::temp_dir().join(format!("babelea_u3_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bpack_path = dir.join("test.bpack");
        let bsrc_path = dir.join("test.bsrc");

        write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
        BsrcStore::write(&bsrc_path, source).unwrap();

        write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
        let pack = Bpack::open(&bpack_path).unwrap();
        assert!(pack.has_source_digest());
        assert!(!pack.source_digest_matches(&format!("{source} extra")));
        let bsrc = BsrcStore::open(&bsrc_path).unwrap();
        assert_eq!(bsrc.as_str(), source);

        let qt = tok.encode_text("Reactor-7 nominal pressure");
        let (hits, _) = pack.search_block_max_wand(&qt, None, None, 5);
        assert!(!hits.is_empty());
        let promoted = pack.pack_with_verbatim_promotion(&tok, &hits, 200, Some(&bsrc), 1);
        let text = tok.decode(&promoted);
        assert!(
            text.contains("14.82 MPa"),
            "verbatim excerpt should be promoted, got: {text}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupted_tag_span_scope_length_is_rejected_on_open() {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        crate::ingest::ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[crate::ingest::RawFact {
                statement: "Unless disabled, node retries.".to_string(),
                source_span: (0, 30),
                aliases: vec![],
                title: None,
            }],
            "spec",
            20000,
        );
        let mut bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
        assert!(Bpack::from_bytes(bytes.clone()).is_ok());

        // Locate TAG_SPAN_SCOPE (tag = 15) in the section directory, shrink its length by 1 byte,
        // and recompute both v2 checksums so only the record-count check triggers.
        let num_sec = read_u32_le(&bytes, 32) as usize;
        let dir_end = 64 + num_sec * 24;
        let mut found = false;
        for i in 0..num_sec {
            let base = 64 + i * 24;
            if read_u32_le(&bytes, base) == TAG_SPAN_SCOPE {
                let len = read_u64_le(&bytes, base + 16);
                assert_eq!(len, 16);
                bytes[base + 16..base + 24].copy_from_slice(&15u64.to_le_bytes());
                found = true;
                break;
            }
        }
        assert!(
            found,
            "TAG_SPAN_SCOPE must be emitted in v2 compile_to_bytes"
        );
        let hdr_crc = compute_v2_header_checksum(&bytes, dir_end);
        let pay_crc = compute_v2_payload_checksum(&bytes, dir_end);
        bytes[48..56].copy_from_slice(&hdr_crc.to_le_bytes());
        bytes[56..64].copy_from_slice(&pay_crc.to_le_bytes());
        assert!(Bpack::from_bytes(bytes).is_err());
    }

    #[test]
    fn malformed_overflow_headers_return_invalid_data_without_panic() {
        // Malformed .bsrc with u64::MAX length
        let mut bad_bsrc = Vec::new();
        bad_bsrc.extend_from_slice(&BSRC_MAGIC);
        bad_bsrc.extend_from_slice(&u64::MAX.to_le_bytes());
        bad_bsrc.extend_from_slice(&0u64.to_le_bytes());
        assert!(BsrcStore::from_bytes(bad_bsrc).is_err());
    }

    #[test]
    fn validate_mmap_len_enforces_nonzero_and_isize_max_bound() {
        let empty = validate_mmap_len(0).unwrap_err();
        assert_eq!(empty.kind(), io::ErrorKind::InvalidData);

        assert_eq!(validate_mmap_len(1).unwrap(), 1);
        assert_eq!(
            validate_mmap_len(isize::MAX as u64).unwrap(),
            isize::MAX as usize
        );

        let too_large = validate_mmap_len((isize::MAX as u64) + 1).unwrap_err();
        assert_eq!(too_large.kind(), io::ErrorKind::InvalidData);

        let max_u64 = validate_mmap_len(u64::MAX).unwrap_err();
        assert_eq!(max_u64.kind(), io::ErrorKind::InvalidData);
    }

    #[cfg(unix)]
    #[test]
    fn mmap_readonly_rejects_empty_and_maps_valid_file() {
        let dir = std::env::temp_dir().join(format!("babelea_issue62_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        let empty_path = dir.join("empty.bpack");
        std::fs::write(&empty_path, b"").unwrap();
        let err = mmap_readonly(&empty_path)
            .err()
            .expect("empty file must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let valid_path = dir.join("valid.bpack");
        std::fs::write(&valid_path, b"BPACK-TEST").unwrap();
        let backing = mmap_readonly(&valid_path).unwrap();
        assert_eq!(backing.as_slice(), b"BPACK-TEST");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
