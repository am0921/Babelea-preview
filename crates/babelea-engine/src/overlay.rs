//! Hierarchical 3-tier LSM overlay engine:
//! - `L0`: live in-memory `Store`/`Index` delta + crash-safe `.bwal` write-ahead log,
//! - `L1`: immutable `mmap`-backed minor `.bpack` v2 delta shards flushed in $O(|\Delta|)$ without rewriting `L2`,
//! - `L2+`: size-tiered / partitioned `mmap`-backed `.bpack` v2 base shards tracked by CRC-verified `.bmanifest`,
//!   queried via per-shard 64-Kbit Bloom pruning + Unified Global IDF + Shared-Theta Multi-Shard Block-Max WAND.

use crate::bpack::{
    compile_with_pinned_facets, merge_bpacks_partitioned_with_tokenizer,
    merge_bpacks_with_tokenizer, merge_with_pinned_facets, search_multi_shard_block_max_wand,
    search_multi_shard_phonetic_cross_script, write_bpack, Bpack, BuildOptions, SearchStats,
    Tombstone,
};
use crate::entities::extract_entities;
use crate::fact::{fnv1a, Day, FactId, TokenId};
use crate::index::Index;
use crate::ingest::biba_manifest::{
    evaluate_biba_write, search_trusted_shards_block_max_wand, shard_matches_trust_mask,
    BibaResolution, BmanifestV3, BmanifestV3Entry, TrustTier, TRUST_MASK_VERIFIED_DEFAULT,
};
use crate::ingest::{ingest_raw_facts, RawFact};
use crate::memory::{
    content_stems, merge_bmem_shards, retrieve_and_pack_multi_shard, MappedMemoryPack,
    MemoryConfig, MemoryIndex, MemoryPack, MultiShardMemoryStats,
};
use crate::repack::RepackRequest;
use crate::retrieve::candidates_for_query;
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const BWAL_MAGIC: [u8; 8] = *b"BWAL\x00\x01\x00\x00";
const WAL_TAG_UPSERT: u8 = 1;
const WAL_TAG_TOMBSTONE: u8 = 2;
const WAL_TAG_MEMORY_TURN: u8 = 3;

// Local upserts (including legacy WAL frames) are verified local writes.
pub const LOCAL_WRITE_TIER: TrustTier = TrustTier::L2Verified;

/// Origin of a hit returned by [`OverlayEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlaySource {
    Base { dense_id: u32 },
    Shard { shard_idx: u16, dense_id: u32 },
    Delta,
}

#[inline]
fn make_shard_source(shard_idx: usize, dense_id: u32) -> OverlaySource {
    if shard_idx == 0 {
        OverlaySource::Base { dense_id }
    } else {
        OverlaySource::Shard {
            shard_idx: shard_idx.min(u16::MAX as usize) as u16,
            dense_id,
        }
    }
}

#[inline]
fn shard_and_dense_of(src: OverlaySource) -> Option<(usize, u32)> {
    match src {
        OverlaySource::Base { dense_id } => Some((0, dense_id)),
        OverlaySource::Shard {
            shard_idx,
            dense_id,
        } => Some((shard_idx as usize, dense_id)),
        OverlaySource::Delta => None,
    }
}

/// One merged search hit from either an immutable `.bpack` shard or the live delta layer.
#[derive(Clone, Debug)]
pub struct OverlayHit {
    pub fact_id: FactId,
    pub source: OverlaySource,
    pub score: f64,
    pub anchor_matched: bool,
}

/// Diagnostic stats for an [`OverlayEngine`] search call.
#[derive(Clone, Copy, Debug, Default)]
pub struct OverlaySearchStats {
    pub base_stats: SearchStats,
    pub shards_evaluated: usize,
    pub shards_bloom_pruned: usize,
    pub shards_theta_pruned: usize,
    pub delta_candidates: usize,
    pub elapsed_us: u128,
}

/// Configuration for hierarchical 3-tier LSM multi-shard compaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LsmConfig {
    /// Consecutive same-tier shard count triggering a logarithmic Size-Tiered Merge (default `4`).
    pub tier_merge_fanout: usize,
    /// Size ratio (`older.live <= combined_newer.live * size_tier_ratio`) for cascading into older tiers (default `4`).
    pub size_tier_ratio: usize,
    /// Maximum surviving facts per `.bpack` v2 partition during major `L2` consolidation (default `64_000_000`).
    pub max_shard_facts: u32,
}

impl Default for LsmConfig {
    fn default() -> Self {
        Self {
            tier_merge_fanout: 4,
            size_tier_ratio: 4,
            max_shard_facts: 64_000_000,
        }
    }
}

pub use crate::ingest::biba_manifest::{
    is_safe_manifest_filename, Bmanifest, BmanifestEntry, BmemManifestEntry,
};

/// Derive the `.bmanifest` path corresponding to an anchor `.bpack` path.
pub fn manifest_path_for(bpack_path: &Path) -> PathBuf {
    if bpack_path.extension().and_then(|e| e.to_str()) == Some("bpack") {
        bpack_path.with_extension("bmanifest")
    } else {
        PathBuf::from(format!("{}.bmanifest", bpack_path.display()))
    }
}

/// Derive the primary `L2` `.bmem` sidecar path corresponding to an anchor `.bpack` path.
pub fn bmem_path_for(bpack_path: &Path) -> PathBuf {
    if bpack_path.extension().and_then(|e| e.to_str()) == Some("bpack") {
        bpack_path.with_extension("bmem")
    } else {
        PathBuf::from(format!("{}.bmem", bpack_path.display()))
    }
}

use babelea_core::fs_lock::anchor_parent_dir;

fn anchor_stem_prefix(anchor_path: &Path) -> io::Result<String> {
    let fname = anchor_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid anchor .bpack filename",
            )
        })?;
    if !is_safe_manifest_filename(fname) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unsafe anchor .bpack filename",
        ));
    }
    Ok(fname.strip_suffix(".bpack").unwrap_or(fname).to_string())
}

fn shard_bpack_rel(anchor_path: &Path, shard_id: u64) -> io::Result<String> {
    let stem = anchor_stem_prefix(anchor_path)?;
    Ok(format!("{stem}.s{shard_id:08x}.bpack"))
}

fn shard_btomb_rel(anchor_path: &Path, shard_id: u64) -> io::Result<String> {
    let stem = anchor_stem_prefix(anchor_path)?;
    Ok(format!("{stem}.s{shard_id:08x}.btomb"))
}

fn mem_shard_rel(anchor_path: &Path, mem_shard_id: u64) -> io::Result<String> {
    let stem = anchor_stem_prefix(anchor_path)?;
    Ok(format!("{stem}.m{mem_shard_id:08x}.bmem"))
}

/// One immutable `mmap`-backed `.bpack` shard + per-shard `.btomb` bitset in [`OverlayEngine`].
pub struct OverlayShard {
    pub shard_id: u64,
    pub level: u8,
    pub trust_tier: TrustTier,
    pub origin_domain_bloom: u64,
    pub bpack: std::sync::Arc<Bpack>,
    pub bpack_path: Option<PathBuf>,
    pub tombstone: Tombstone,
    // Physical deletions plus presently unsupported conclusions. Never persisted.
    visibility: Option<Tombstone>,
    pub tombstone_path: Option<PathBuf>,
    last_bpack_sig: Option<FileSig>,
    last_tomb_sig: Option<FileSig>,
    phonetic_index: std::sync::OnceLock<crate::reasoning::PhoneticBpackIndex>,
}

impl OverlayShard {
    pub(crate) fn visible_tombstone(&self) -> &Tombstone {
        self.visibility.as_ref().unwrap_or(&self.tombstone)
    }

    pub fn live_facts(&self) -> usize {
        (self.bpack.num_facts() as usize).saturating_sub(self.visible_tombstone().dead_count())
    }
}

fn merged_shard_trust_and_bloom(shards: &[OverlayShard], has_delta: bool) -> (TrustTier, u64) {
    let bloom = shards
        .iter()
        .fold(0u64, |acc, sh| acc | sh.origin_domain_bloom);
    if shards.is_empty() {
        return (TrustTier::L2Verified, bloom);
    }
    let mut min_tier = shards[0].trust_tier;
    for sh in &shards[1..] {
        if sh.trust_tier < min_tier {
            min_tier = sh.trust_tier;
        }
    }
    if has_delta && LOCAL_WRITE_TIER < min_tier {
        min_tier = LOCAL_WRITE_TIER;
    }
    (min_tier, bloom)
}

/// One immutable `mmap`-backed `.bmem` v3 conversational memory shard in [`OverlayEngine`].
pub struct OverlayMemoryShard {
    pub mem_shard_id: u64,
    pub level: u8,
    pub bmem: std::sync::Arc<MappedMemoryPack>,
    pub bmem_path: Option<PathBuf>,
    last_bmem_sig: Option<FileSig>,
}

impl OverlayMemoryShard {
    pub fn num_turns(&self) -> usize {
        self.bmem.num_turns()
    }
}

/// Result of a fixed-budget pack or checkpoint repack over [`OverlayEngine`].
#[derive(Clone, Debug)]
pub struct OverlayPack {
    pub hits: Vec<OverlayHit>,
    pub tokens: Vec<TokenId>,
    pub text: String,
    pub total_tokens: usize,
    pub base_hits: usize,
    pub delta_hits: usize,
    pub gated_empty: bool,
    pub stats: OverlaySearchStats,
}

/// Unified semantic (`.bpack` + delta) + episodic (`MemoryIndex`) pack within one exact token budget.
#[derive(Clone, Debug)]
pub struct HybridPack {
    pub knowledge_pack: OverlayPack,
    pub memory_pack: MemoryPack,
    pub tokens: Vec<TokenId>,
    pub text: String,
    pub total_tokens: usize,
}

/// Summary statistics for the multi-shard LSM engine.
#[derive(Clone, Copy, Debug)]
pub struct OverlayStats {
    pub base_facts: u32,
    pub base_dead: usize,
    pub base_live: usize,
    pub delta_facts: usize,
    pub total_live: usize,
    pub memory_turns: usize,
}

/// Per-session monotonic resident KV & pre-conscious recall state (L1 + L2 + L3).
#[derive(Clone, Debug)]
pub struct OverlaySessionState {
    pub resident_anchors: Vec<(FactId, Vec<TokenId>)>,
    pub max_resident_anchors: usize,
    pub promotion_hits: usize,
    pub recency_decay: f64,
    pub seen_counts: HashMap<FactId, usize>,
    pub emitted_facts: HashSet<FactId>,
    pub seen_triggers: HashSet<String>,
    pub last_prefix_tokens: Vec<TokenId>,
}

impl Default for OverlaySessionState {
    fn default() -> Self {
        Self {
            resident_anchors: Vec::new(),
            max_resident_anchors: 12,
            promotion_hits: 2,
            recency_decay: 0.65,
            seen_counts: HashMap::new(),
            emitted_facts: HashSet::new(),
            seen_triggers: HashSet::new(),
            last_prefix_tokens: Vec::new(),
        }
    }
}

/// Output of one stateful session turn (`OverlayEngine::session_turn`, L1 + L2).
#[derive(Clone, Debug)]
pub struct OverlaySessionTurnResult {
    pub session_id: String,
    pub passthrough: bool,
    pub premise: crate::reasoning::IntrinsicPremise,
    pub resident_prefix_tokens: Vec<TokenId>,
    pub resident_prefix_text: String,
    pub fleeting_tail_tokens: Vec<TokenId>,
    pub fleeting_tail_text: String,
    pub shared_prefix_tokens: usize,
    pub prefix_reused: bool,
    pub best_synthesis: Option<String>,
    pub elapsed_us: u128,
}

/// Output of sub-conscious stream / thought delta repack (`OverlayEngine::preconscious_delta_repack`, L3).
#[derive(Clone, Debug)]
pub struct PreconsciousDeltaResult {
    pub session_id: String,
    pub triggered: bool,
    pub novel_triggers: Vec<String>,
    pub delta_premise: String,
    pub delta_slots: Vec<String>,
    pub delta_tokens: usize,
    pub resident_prefix_tokens: usize,
    pub elapsed_us: u128,
}

/// Output of multi-wave Stigmergic Blackboard recall over [`OverlayEngine`] + optional peer shards.
#[derive(Clone, Debug)]
pub struct OverlayStigmergyResult {
    pub passthrough: bool,
    pub waves_fired: usize,
    pub activated_shards: Vec<(String, usize, f64)>,
    pub blackboard_symbols: Vec<String>,
    pub intrinsic_premise: String,
    pub slots: Vec<String>,
    pub total_tokens: usize,
    pub elapsed_us: u128,
}

#[derive(Clone, Debug)]
struct WalTurnEntry {
    day: Day,
    session_id: String,
    turn_id: String,
    text: String,
}

type FileSig = (u64, u64, i64, i64);

#[cfg(unix)]
fn file_signature(path: &Path) -> Option<FileSig> {
    use std::os::unix::fs::MetadataExt;
    let m = std::fs::metadata(path).ok()?;
    Some((m.ino(), m.size(), m.mtime(), m.mtime_nsec()))
}

#[cfg(not(unix))]
fn file_signature(path: &Path) -> Option<FileSig> {
    let m = std::fs::metadata(path).ok()?;
    let (sec, nsec) = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs() as i64, d.subsec_nanos() as i64))
        .unwrap_or((0, 0));
    Some((0, m.len(), sec, nsec))
}

#[cfg(unix)]
fn wal_ino_and_len(path: &Path) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path)
        .map(|m| (m.ino(), m.size()))
        .unwrap_or((0, 0))
}

#[cfg(not(unix))]
fn wal_ino_and_len(path: &Path) -> (u64, u64) {
    std::fs::metadata(path)
        .map(|m| (0, m.len()))
        .unwrap_or((0, 0))
}

pub use babelea_core::fs_lock::{write_atomic_bytes, write_bytes_atomic, StoreLockGuard};

const MAX_OVERLAY_SESSIONS: usize = 1024;

#[derive(Clone, Debug)]
struct WalUpsertEntry {
    ids: Vec<FactId>,
    day: Day,
    pack: String,
    title: Option<String>,
    aliases: Vec<(String, String)>,
    text: String,
}

pub struct OverlayEngine {
    // The facade supplies its resident state lazily, once per engine.
    resident: std::sync::OnceLock<
        Box<dyn std::any::Any + Send + Sync + std::panic::RefUnwindSafe + std::panic::UnwindSafe>,
    >,
    research_actor: Option<babelea_core::identity::Actor>,
    shards: Vec<OverlayShard>,
    mem_shards: Vec<OverlayMemoryShard>,
    bpack_path: Option<PathBuf>,
    tombstone_path: Option<PathBuf>,
    manifest_path: Option<PathBuf>,
    last_manifest_sig: Option<FileSig>,
    last_default_bmem_sig: Option<FileSig>,
    manifest_generation: u64,
    next_shard_id: u64,
    next_mem_shard_id: u64,
    allowed_trust_mask: u8,
    lsm_config: LsmConfig,
    wal_path: Option<PathBuf>,
    last_wal_ino: u64,
    wal_read_offset: u64,
    reload: ReloadState,
    has_dead_relations: bool,
    defer_support: bool,
    auto_compact: Option<(usize, PathBuf)>,
    auto_flush_memory: Option<usize>,
    mem_repo_path: Option<PathBuf>,
    delta_store: Store,
    delta_index: Index,
    delta_upsert_log: Vec<WalUpsertEntry>,
    memory: MemoryIndex,
    memory_turn_log: Vec<WalTurnEntry>,
    next_delta_salt: u64,
    pending_compaction: Option<PendingCompaction>,
    sessions: HashMap<String, OverlaySessionState>,
    pub(crate) proof_cache: std::sync::Mutex<Option<crate::bproof::CachedSource>>,
    pub(crate) workspace_cache: Option<crate::workspace::WorkspaceCache>,
    peer_mounts: Vec<(String, crate::federated::PackDomain, OverlayEngine)>,
}

struct CompactionDiskBaseline {
    file_sigs: Vec<(PathBuf, Option<FileSig>)>,
    tomb_sigs: Vec<(PathBuf, Option<FileSig>)>,
    wal_state: Option<(PathBuf, u64, u64)>,
}

impl CompactionDiskBaseline {
    fn push_unique(list: &mut Vec<(PathBuf, Option<FileSig>)>, path: PathBuf) {
        if !list.iter().any(|(p, _)| p == &path) {
            let sig = file_signature(&path);
            list.push((path, sig));
        }
    }

    fn matches_disk(&self) -> bool {
        for (p, expected) in &self.file_sigs {
            if file_signature(p) != *expected {
                return false;
            }
        }
        for (p, expected) in &self.tomb_sigs {
            if file_signature(p) != *expected {
                return false;
            }
        }
        if let Some((ref wp, base_ino, base_len)) = self.wal_state {
            let (cur_ino, cur_len) = wal_ino_and_len(wp);
            if (base_len > 0 && cur_ino != base_ino) || cur_len < base_len {
                return false;
            }
        }
        true
    }
}

enum CompactionJob {
    Running(std::thread::JoinHandle<io::Result<AsyncCompactionOutput>>),
    Ready(Box<AsyncCompactionOutput>),
}

struct AsyncCompactionOutput {
    staged_anchor: (PathBuf, PathBuf),
    staged_extra_shards: Vec<(u64, PathBuf, PathBuf, PathBuf)>,
    staged_bmem: Option<(PathBuf, PathBuf)>,
    manifest_to_write: Option<BmanifestV3>,
    compacted_tier: TrustTier,
    compacted_bloom: u64,
    manifest_generation: u64,
    next_shard_id: u64,
    next_mem_shard_id: u64,
    anchor_renamed: bool,
    extra_renamed: Vec<bool>,
    bmem_renamed: bool,
    manifest_committed: bool,
}

impl AsyncCompactionOutput {
    fn any_committed(&self) -> bool {
        self.anchor_renamed
            || self.bmem_renamed
            || self.manifest_committed
            || self.extra_renamed.iter().any(|&r| r)
    }

    fn cleanup_staged(&self) {
        if !self.anchor_renamed {
            let _ = std::fs::remove_file(&self.staged_anchor.0);
        }
        for (idx, (_, staged_bp, _, _)) in self.staged_extra_shards.iter().enumerate() {
            if !self.extra_renamed.get(idx).copied().unwrap_or(false) {
                let _ = std::fs::remove_file(staged_bp);
            }
        }
        if !self.bmem_renamed {
            if let Some((ref staged_m, _)) = self.staged_bmem {
                let _ = std::fs::remove_file(staged_m);
            }
        }
    }
}

#[derive(PartialEq)]
enum ReloadState {
    Current,
    Required,
    // The next explicit sync must report the external change even if wait
    // already rebuilt the live buffer for immutable readers.
    Replayed,
}

type ReconcileSnapshot = Box<dyn FnOnce(&mut OverlayEngine) -> io::Result<()> + Send + Sync>;

struct PendingCompaction {
    job: Option<CompactionJob>,
    frozen_delta_ids: HashSet<FactId>,
    frozen_turn_count: usize,
    concurrent_tombstones: HashSet<FactId>,
    // Expected EOF after just our own appends, including the initial WAL header.
    expected_wal_end: u64,
    reconcile: ReconcileSnapshot,
    retired_shard_files: Vec<PathBuf>,
    baseline: CompactionDiskBaseline,
    external_conflict: bool,
}

impl PendingCompaction {
    fn record_append(&mut self, bytes: u64) {
        self.expected_wal_end = self.expected_wal_end.max(8) + bytes;
    }

    fn mixed_tail(&self) -> bool {
        self.baseline
            .wal_state
            .as_ref()
            .is_some_and(|(wp, _, _)| wal_ino_and_len(wp).1 != self.expected_wal_end)
    }

    fn discard_staged(&mut self) {
        match self.job.take() {
            Some(CompactionJob::Running(handle)) => {
                if let Ok(Ok(out)) = handle.join() {
                    out.cleanup_staged()
                }
            }
            Some(CompactionJob::Ready(out)) => out.cleanup_staged(),
            None => {}
        }
    }
}

impl Drop for OverlayEngine {
    fn drop(&mut self) {
        if let Some(pending) = &mut self.pending_compaction {
            pending.discard_staged();
        }
    }
}

struct LoadedAnchorState {
    shards: Vec<OverlayShard>,
    mem_shards: Vec<OverlayMemoryShard>,
    manifest_sig: Option<FileSig>,
    manifest_generation: u64,
    next_shard_id: u64,
    next_mem_shard_id: u64,
}

fn today_day() -> Day {
    (SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
        / 86_400) as Day
}

fn load_shard_tombstone(path: &Path, num_facts: u32) -> io::Result<Tombstone> {
    let tomb = Tombstone::load_from_path(path)?;
    if tomb.num_facts != num_facts {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "tombstone fact count mismatch",
        ));
    }
    Ok(tomb)
}

// This heuristic only examines the final clause, so that an earlier
// qualifier does not mask a subsequent assertion. It cannot determine
// the scope of a negation or disambiguate every adjective.
fn has_nonassertive_ja_ending(text: &str) -> bool {
    let body = text.trim_end_matches(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '。' | '．'
                    | '！'
                    | '？'
                    | '…'
                    | '.'
                    | '!'
                    | '?'
                    | '」'
                    | '』'
                    | '）'
                    | ')'
                    | '】'
                    | '］'
                    | ']'
                    | '"'
                    | '\''
                    | '”'
                    | '’'
            )
    });
    // Remove one final copula, as in との噂だ / との噂です.
    let stem = body
        .strip_suffix("です")
        .or_else(|| body.strip_suffix('だ'))
        .unwrap_or(body);
    if stem.ends_with("らしい") {
        // Lexical i-adjectives ending in らしい (not the hearsay auxiliary).
        const RASHII_ADJECTIVES: &[&str] = &[
            "素晴らしい",
            "すばらしい",
            "新しい",
            "あたらしい",
            "珍しい",
            "めずらしい",
            "愛らしい",
            "あいらしい",
            "誇らしい",
            "ほこらしい",
            "憎らしい",
            "にくらしい",
            "いじらしい",
            "みすぼらしい",
            "わざとらしい",
            "馬鹿らしい",
            "ばからしい",
            "バカらしい",
        ];
        return !RASHII_ADJECTIVES.iter().any(|adj| stem.ends_with(adj));
    }
    [
        "ではない",
        "ではありません",
        "ではありませんでした",
        "ではなかった",
        "ではなさそう",
        "じゃない",
        "じゃありません",
        "じゃありませんでした",
        "じゃなかった",
        "じゃなさそう",
        "かもしれない",
        "かもしれません",
        "かもしれませんでした",
        "かもしれなかった",
        "との噂",
        "だそう",
    ]
    .iter()
    .any(|suffix| stem.ends_with(suffix))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RelationReplay {
    Neighborhood,
    All,
    // A tier merge runs after the new delta shard is already mapped.
    MappedOnly,
}

fn find_bpack_dense_id(pack: &Bpack, fact_id: FactId) -> Option<u32> {
    let n = pack.num_facts();
    if n == 0 {
        return None;
    }
    let mut lo: u32 = 0;
    let mut hi: u32 = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let meta = pack.fact_meta(mid)?;
        if meta.fact_id_hash == fact_id {
            return Some(mid);
        } else if meta.fact_id_hash < fact_id {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}

fn live_shard_location(shards: &[OverlayShard], fact_id: FactId) -> Option<(usize, u32)> {
    for s_idx in (0..shards.len()).rev() {
        let sh = &shards[s_idx];
        if let Some(d) = find_bpack_dense_id(&sh.bpack, fact_id) {
            if !sh.visible_tombstone().is_dead(d)
                && sh.bpack.fact_meta_v2(d).is_some_and(|m| !m.is_superseded())
            {
                return Some((s_idx, d));
            }
            // Newer shard shadows older shards even when dead/superseded.
            return None;
        }
    }
    None
}

fn regular_sidecar(path: &Path) -> io::Result<bool> {
    match path.symlink_metadata() {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
        Ok(meta) if meta.is_file() => Ok(true),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid sidecar {}", path.display()),
        )),
    }
}

fn load_shards_for_anchor(
    bpack_path: &Path,
    primary_tomb_path: Option<&Path>,
    reuse_pool: Option<&[OverlayShard]>,
    reuse_mem_pool: Option<&[OverlayMemoryShard]>,
    read_only: bool,
) -> io::Result<LoadedAnchorState> {
    let mpath = manifest_path_for(bpack_path);
    let try_reuse = |sp: &Path| -> io::Result<(std::sync::Arc<Bpack>, Option<FileSig>)> {
        let sig = file_signature(sp);
        if let (Some(pool), Some(cur_sig)) = (reuse_pool, sig) {
            for old in pool {
                if old.bpack_path.as_deref() == Some(sp) && old.last_bpack_sig == Some(cur_sig) {
                    return Ok((std::sync::Arc::clone(&old.bpack), sig));
                }
            }
        }
        Ok((std::sync::Arc::new(Bpack::open(sp)?), sig))
    };
    let try_reuse_bmem =
        |mp: &Path| -> io::Result<(std::sync::Arc<MappedMemoryPack>, Option<FileSig>)> {
            let sig = file_signature(mp);
            if let (Some(pool), Some(cur_sig)) = (reuse_mem_pool, sig) {
                for old in pool {
                    if old.bmem_path.as_deref() == Some(mp) && old.last_bmem_sig == Some(cur_sig) {
                        return Ok((std::sync::Arc::clone(&old.bmem), sig));
                    }
                }
            }
            Ok((std::sync::Arc::new(MappedMemoryPack::open(mp)?), sig))
        };

    if regular_sidecar(&mpath)? {
        let manifest = BmanifestV3::load_from_path(&mpath)?;
        let msig = file_signature(&mpath);
        let dir = anchor_parent_dir(bpack_path);
        let mut shards = Vec::with_capacity(manifest.entries.len());
        let mut max_sid = 0u64;

        for (idx, entry) in manifest.entries.iter().enumerate() {
            max_sid = max_sid.max(entry.shard_id);
            let sp = dir.join(&entry.bpack_rel);
            let (bpack, bsig) = try_reuse(&sp)?;
            let nfacts = bpack.num_facts();
            let manifest_tp = if entry.btomb_rel.is_empty() {
                None
            } else {
                Some(dir.join(&entry.btomb_rel))
            };
            if read_only {
                if let Some(path) = &manifest_tp {
                    if !regular_sidecar(path)? {
                        return Err(io::Error::new(
                            io::ErrorKind::NotFound,
                            format!("missing manifest tombstone {}", path.display()),
                        ));
                    }
                }
            }
            let effective_tp = if idx == 0 {
                primary_tomb_path
                    .map(Path::to_path_buf)
                    .or_else(|| manifest_tp.clone())
            } else {
                manifest_tp.clone().or_else(|| {
                    shard_btomb_rel(bpack_path, entry.shard_id)
                        .ok()
                        .map(|r| dir.join(r))
                })
            };

            let mut tomb = match effective_tp.as_deref() {
                Some(p) if regular_sidecar(p)? => load_shard_tombstone(p, nfacts)?,
                _ => Tombstone::new(nfacts),
            };
            if idx == 0 {
                if let (Some(ptp), Some(mtp)) = (primary_tomb_path, manifest_tp.as_deref()) {
                    if ptp != mtp && regular_sidecar(mtp)? {
                        let extra = load_shard_tombstone(mtp, nfacts)?;
                        for d in 0..nfacts {
                            if extra.is_dead(d) {
                                tomb.mark_dead(d);
                            }
                        }
                    }
                }
            }
            let tsig = effective_tp.as_deref().and_then(file_signature);
            shards.push(OverlayShard {
                shard_id: entry.shard_id,
                level: entry.level,
                trust_tier: entry.trust_tier,
                origin_domain_bloom: entry.origin_domain_bloom,
                bpack,
                bpack_path: Some(sp),
                tombstone: tomb,
                tombstone_path: effective_tp,
                last_bpack_sig: bsig,
                last_tomb_sig: tsig,
                visibility: None,
                phonetic_index: std::sync::OnceLock::new(),
            });
        }

        let mut mem_shards = Vec::with_capacity(manifest.mem_entries.len().max(1));
        let mut max_msid = 0u64;
        if !manifest.mem_entries.is_empty() {
            for me in &manifest.mem_entries {
                max_msid = max_msid.max(me.mem_shard_id);
                let mp = dir.join(&me.bmem_rel);
                if regular_sidecar(&mp)? {
                    let (bmem, bmsig) = try_reuse_bmem(&mp)?;
                    mem_shards.push(OverlayMemoryShard {
                        mem_shard_id: me.mem_shard_id,
                        level: me.level,
                        bmem,
                        bmem_path: Some(mp),
                        last_bmem_sig: bmsig,
                    });
                } else if read_only {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("missing manifest memory shard {}", mp.display()),
                    ));
                }
            }
        } else {
            let default_bmem = bmem_path_for(bpack_path);
            if regular_sidecar(&default_bmem)? {
                let (bmem, bmsig) = try_reuse_bmem(&default_bmem)?;
                mem_shards.push(OverlayMemoryShard {
                    mem_shard_id: 0,
                    level: 2,
                    bmem,
                    bmem_path: Some(default_bmem),
                    last_bmem_sig: bmsig,
                });
            }
        }

        let next_sid = manifest.next_shard_id.max(max_sid.saturating_add(1));
        let next_msid = manifest
            .next_mem_shard_id
            .max(max_msid.saturating_add(1))
            .max(1);
        Ok(LoadedAnchorState {
            shards,
            mem_shards,
            manifest_sig: msig,
            manifest_generation: manifest.generation,
            next_shard_id: next_sid,
            next_mem_shard_id: next_msid,
        })
    } else {
        let (bpack, bsig) = try_reuse(bpack_path)?;
        let nfacts = bpack.num_facts();
        let tombstone = match primary_tomb_path {
            Some(p) if regular_sidecar(p)? => load_shard_tombstone(p, nfacts)?,
            _ => Tombstone::new(nfacts),
        };
        let shard0 = OverlayShard {
            shard_id: 0,
            level: 2,
            trust_tier: TrustTier::L2Verified,
            origin_domain_bloom: 0,
            bpack,
            bpack_path: Some(bpack_path.to_path_buf()),
            tombstone,
            tombstone_path: primary_tomb_path.map(Path::to_path_buf),
            last_bpack_sig: bsig,
            last_tomb_sig: primary_tomb_path.and_then(file_signature),
            visibility: None,
            phonetic_index: std::sync::OnceLock::new(),
        };
        let mut mem_shards = Vec::new();
        let default_bmem = bmem_path_for(bpack_path);
        if regular_sidecar(&default_bmem)? {
            let (bmem, bmsig) = try_reuse_bmem(&default_bmem)?;
            mem_shards.push(OverlayMemoryShard {
                mem_shard_id: 0,
                level: 2,
                bmem,
                bmem_path: Some(default_bmem),
                last_bmem_sig: bmsig,
            });
        }
        Ok(LoadedAnchorState {
            shards: vec![shard0],
            mem_shards,
            manifest_sig: None,
            manifest_generation: 0,
            next_shard_id: 1,
            next_mem_shard_id: 1,
        })
    }
}

impl OverlayEngine {
    /// Open an immutable `.bpack` (and any companion `.bmanifest` LSM shard hierarchy)
    /// via `mmap` and attach an optional `.btomb` sidecar.
    pub fn open(bpack_path: &Path, tombstone_path: Option<&Path>) -> io::Result<Self> {
        let _lock = StoreLockGuard::acquire(Some(bpack_path))?;
        let mut engine = Self::open_locked(bpack_path, tombstone_path, false)?;
        engine.refresh_support(None);
        Ok(engine)
    }

    /// Whether CLI reads need the multi-shard or live WAL search path.
    pub fn has_overlay(path: &Path) -> io::Result<bool> {
        Ok(regular_sidecar(&manifest_path_for(path))?
            || regular_sidecar(&path.with_extension("bwal"))?)
    }

    /// Load a snapshot for querying. Never create files, attach a writable WAL,
    /// or repair an incomplete tail in a peer's store.
    pub fn open_read_only<T: Tokenizer>(path: &Path, tokenizer: &T) -> io::Result<Self> {
        let _lock = StoreLockGuard::acquire_existing(path)?;
        if !path.metadata()?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a regular pack",
            ));
        }
        let tomb = path.with_extension("btomb");
        let mut engine = Self::open_locked(path, regular_sidecar(&tomb)?.then_some(&tomb), true)?;
        for shard in &engine.shards {
            shard.bpack.verify_integrity()?;
        }
        for shard in &engine.mem_shards {
            if !shard.bmem.verify_integrity() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "corrupt memory shard",
                ));
            }
        }
        let wal = path.with_extension("bwal");
        if regular_sidecar(&wal)? {
            let consumed = engine.replay_wal_from_offset(&wal, 0, tokenizer)?;
            if consumed < 8 || consumed != wal.metadata()?.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("corrupt or incomplete WAL {}", wal.display()),
                ));
            }
        }
        engine.refresh_support(Some(tokenizer));
        Ok(engine)
    }

    fn open_locked(
        bpack_path: &Path,
        tombstone_path: Option<&Path>,
        read_only: bool,
    ) -> io::Result<Self> {
        let loaded = load_shards_for_anchor(bpack_path, tombstone_path, None, None, read_only)?;
        let mpath = manifest_path_for(bpack_path);
        let default_bmem_sig = file_signature(&bmem_path_for(bpack_path));
        Ok(Self {
            resident: Default::default(),
            research_actor: None,
            shards: loaded.shards,
            mem_shards: loaded.mem_shards,
            bpack_path: Some(bpack_path.to_path_buf()),
            tombstone_path: tombstone_path.map(Path::to_path_buf),
            manifest_path: Some(mpath),
            last_manifest_sig: loaded.manifest_sig,
            last_default_bmem_sig: default_bmem_sig,
            manifest_generation: loaded.manifest_generation,
            next_shard_id: loaded.next_shard_id,
            next_mem_shard_id: loaded.next_mem_shard_id,
            allowed_trust_mask: TRUST_MASK_VERIFIED_DEFAULT,
            lsm_config: LsmConfig::default(),
            wal_path: None,
            last_wal_ino: 0,
            wal_read_offset: 0,
            reload: ReloadState::Current,
            has_dead_relations: false,
            defer_support: false,
            auto_compact: None,
            auto_flush_memory: None,
            mem_repo_path: None,
            delta_store: Store::new(),
            delta_index: Index::new(),
            delta_upsert_log: Vec::new(),
            memory: MemoryIndex::new(),
            memory_turn_log: Vec::new(),
            next_delta_salt: 1,
            pending_compaction: None,
            sessions: HashMap::new(),
            proof_cache: Default::default(),
            workspace_cache: None,
            peer_mounts: Vec::new(),
        })
    }

    /// Open `.bpack` (and optional `.bmanifest` shard tree) with `.btomb` and crash-safe `.bwal`.
    /// Any committed records in `wal_path` are replayed deterministically into the live delta
    /// and episodic memory layers; torn trailing records at EOF are truncated cleanly so
    /// subsequent appends remain recoverable.
    pub fn open_with_wal<T: Tokenizer>(
        bpack_path: &Path,
        tombstone_path: Option<&Path>,
        wal_path: Option<&Path>,
        tokenizer: &T,
    ) -> io::Result<Self> {
        let _lock = StoreLockGuard::acquire(Some(bpack_path))?;
        let mut engine = Self::open_locked(bpack_path, tombstone_path, false)?;
        if let Some(wp) = wal_path {
            if let Some(parent) = wp.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            engine.wal_path = Some(wp.to_path_buf());
            if wp.exists() {
                let consumed = engine.replay_wal_from_offset(wp, 0, tokenizer)?;
                let (_, cur_len) = wal_ino_and_len(wp);
                if consumed < cur_len {
                    let _ = truncate_wal_to(wp, consumed);
                }
                let (ino, _) = wal_ino_and_len(wp);
                engine.last_wal_ino = ino;
                engine.wal_read_offset = consumed;
            }
        }
        engine.refresh_support(Some(tokenizer));
        engine.refresh_disk_signatures_preserving_wal();
        Ok(engine)
    }

    /// Ensure `bpack_path` exists on disk: if missing, create parent directories and atomically
    /// write a valid empty `.bpack` header + empty index for `tokenizer` under `StoreLockGuard`.
    /// Returns `Ok(true)` if newly created.
    pub fn ensure_bpack_exists<T: Tokenizer>(bpack_path: &Path, tokenizer: &T) -> io::Result<bool> {
        if bpack_path.exists() {
            return Ok(false);
        }
        if let Some(parent) = bpack_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let _lock = StoreLockGuard::acquire(Some(bpack_path))?;
        if bpack_path.exists() {
            return Ok(false);
        }
        let empty_store = Store::new();
        let empty_index = Index::new();
        write_bpack(
            bpack_path,
            &empty_store,
            &empty_index,
            tokenizer,
            &BuildOptions::default(),
        )?;
        Ok(true)
    }

    /// Zero-friction open: automatically initializes an empty `.bpack` (and parent directories)
    /// when `bpack_path` does not exist yet, then opens it with optional `.btomb` and `.bwal`.
    pub fn open_or_create_with_wal<T: Tokenizer>(
        bpack_path: &Path,
        tombstone_path: Option<&Path>,
        wal_path: Option<&Path>,
        tokenizer: &T,
    ) -> io::Result<Self> {
        Self::ensure_bpack_exists(bpack_path, tokenizer)?;
        if let Some(tp) = tombstone_path {
            if let Some(parent) = tp.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
        }
        Self::open_with_wal(bpack_path, tombstone_path, wal_path, tokenizer)
    }

    /// Configure automatic `L0 -> L1` shard flush (and logarithmic Size-Tiered Merge) anchored at
    /// `out_path` whenever `delta_store.len() >= max_delta_facts`.
    pub fn set_auto_compact(&mut self, max_delta_facts: usize, out_path: PathBuf) {
        if max_delta_facts > 0 {
            self.auto_compact = Some((max_delta_facts, out_path));
        } else {
            self.auto_compact = None;
        }
    }

    /// Configure 3-tier LSM compaction parameters (`tier_merge_fanout`, `size_tier_ratio`, `max_shard_facts`).
    pub fn set_lsm_config(&mut self, mut cfg: LsmConfig) {
        cfg.tier_merge_fanout = cfg.tier_merge_fanout.max(2);
        cfg.size_tier_ratio = cfg.size_tier_ratio.max(1);
        cfg.max_shard_facts = cfg.max_shard_facts.max(1);
        self.lsm_config = cfg;
    }

    pub fn lsm_config(&self) -> LsmConfig {
        self.lsm_config
    }

    pub fn num_shards(&self) -> usize {
        self.shards.len()
    }

    pub fn shards(&self) -> &[OverlayShard] {
        &self.shards
    }

    pub fn shard_levels(&self) -> Vec<u8> {
        self.shards.iter().map(|s| s.level).collect()
    }

    pub fn shard_trust_tiers(&self) -> Vec<TrustTier> {
        self.shards.iter().map(|s| s.trust_tier).collect()
    }

    pub fn shard_origin_domain_blooms(&self) -> Vec<u64> {
        self.shards.iter().map(|s| s.origin_domain_bloom).collect()
    }

    pub fn allowed_trust_mask(&self) -> u8 {
        self.allowed_trust_mask
    }

    pub fn set_allowed_trust_mask(&mut self, mask: u8) {
        self.allowed_trust_mask = mask;
    }

    pub fn manifest_path(&self) -> Option<&Path> {
        self.manifest_path.as_deref()
    }

    pub fn manifest_generation(&self) -> u64 {
        self.manifest_generation
    }

    /// Configure automatic `L0 -> L1` `.bmem` v3 shard flush whenever live `self.memory.len() >= max_live_turns`.
    pub fn set_auto_flush_memory(&mut self, max_live_turns: usize) {
        self.auto_flush_memory = (max_live_turns > 0).then_some(max_live_turns);
    }

    pub fn num_memory_shards(&self) -> usize {
        self.mem_shards.len()
    }

    pub fn memory_shards(&self) -> &[OverlayMemoryShard] {
        &self.mem_shards
    }

    pub fn memory_shard_levels(&self) -> Vec<u8> {
        self.mem_shards.iter().map(|m| m.level).collect()
    }

    pub fn mapped_memory_turns(&self) -> usize {
        self.mem_shards
            .iter()
            .map(OverlayMemoryShard::num_turns)
            .sum()
    }

    pub fn total_memory_turns(&self) -> usize {
        self.mapped_memory_turns() + self.memory.len()
    }

    /// Construct an engine from an already-loaded [`Bpack`] (useful for tests).
    pub fn from_bpack(base: Bpack) -> Self {
        let num_facts = base.num_facts();
        let shard0 = OverlayShard {
            shard_id: 0,
            level: 2,
            trust_tier: TrustTier::L2Verified,
            origin_domain_bloom: 0,
            bpack: std::sync::Arc::new(base),
            bpack_path: None,
            tombstone: Tombstone::new(num_facts),
            tombstone_path: None,
            last_bpack_sig: None,
            last_tomb_sig: None,
            visibility: None,
            phonetic_index: std::sync::OnceLock::new(),
        };
        Self {
            resident: Default::default(),
            research_actor: None,
            shards: vec![shard0],
            mem_shards: Vec::new(),
            bpack_path: None,
            tombstone_path: None,
            manifest_path: None,
            last_manifest_sig: None,
            last_default_bmem_sig: None,
            manifest_generation: 0,
            next_shard_id: 1,
            next_mem_shard_id: 1,
            allowed_trust_mask: TRUST_MASK_VERIFIED_DEFAULT,
            lsm_config: LsmConfig::default(),
            wal_path: None,
            last_wal_ino: 0,
            wal_read_offset: 0,
            reload: ReloadState::Current,
            has_dead_relations: false,
            defer_support: false,
            auto_compact: None,
            auto_flush_memory: None,
            mem_repo_path: None,
            delta_store: Store::new(),
            delta_index: Index::new(),
            delta_upsert_log: Vec::new(),
            memory: MemoryIndex::new(),
            memory_turn_log: Vec::new(),
            next_delta_salt: 1,
            pending_compaction: None,
            sessions: HashMap::new(),
            proof_cache: Default::default(),
            workspace_cache: None,
            peer_mounts: Vec::new(),
        }
    }

    pub fn memory(&self) -> &MemoryIndex {
        &self.memory
    }

    pub fn memory_mut(&mut self) -> &mut MemoryIndex {
        self.workspace_cache = None;
        &mut self.memory
    }

    /// Bind a host-supplied identity for research governance calls.
    pub fn bind_research_actor(&mut self, actor: babelea_core::identity::Actor) {
        self.research_actor = Some(actor);
    }

    #[doc(hidden)]
    pub fn research_actor(&self) -> Option<&babelea_core::identity::Actor> {
        self.research_actor.as_ref()
    }

    /// A single extension slot for the host's resident cache. A conflicting
    /// type fails closed instead of overwriting a live generation.
    #[doc(hidden)]
    pub fn resident_cache<T>(&self) -> Option<&std::sync::Mutex<T>>
    where
        T: Default + Send + 'static,
    {
        let cache: &dyn std::any::Any = self
            .resident
            .get_or_init(|| Box::new(std::sync::Mutex::new(T::default())))
            .as_ref();
        cache.downcast_ref()
    }

    pub fn base(&self) -> &Bpack {
        &self.shards[0].bpack
    }

    pub fn bpack_path(&self) -> Option<&Path> {
        self.bpack_path.as_deref()
    }

    fn lock_anchor_path(&self) -> Option<PathBuf> {
        self.bpack_path.clone().or_else(|| self.wal_path.clone())
    }

    fn refresh_disk_signatures_preserving_wal(&mut self) {
        self.last_manifest_sig = self.manifest_path.as_deref().and_then(file_signature);
        self.last_default_bmem_sig = self
            .bpack_path
            .as_deref()
            .map(bmem_path_for)
            .and_then(|p| file_signature(&p));
        for sh in &mut self.shards {
            sh.last_bpack_sig = sh.bpack_path.as_deref().and_then(file_signature);
            sh.last_tomb_sig = sh.tombstone_path.as_deref().and_then(file_signature);
        }
        for ms in &mut self.mem_shards {
            ms.last_bmem_sig = ms.bmem_path.as_deref().and_then(file_signature);
        }
    }

    fn refresh_disk_signatures(&mut self) {
        self.refresh_disk_signatures_preserving_wal();
        if let Some(ref wp) = self.wal_path {
            let (ino, len) = wal_ino_and_len(wp);
            self.last_wal_ino = ino;
            self.wal_read_offset = len;
        }
    }

    fn needs_external_sync(&self) -> bool {
        if self.reload == ReloadState::Required {
            return true;
        }
        if let Some(ref mp) = self.manifest_path {
            if file_signature(mp) != self.last_manifest_sig {
                return true;
            }
        }
        if let Some(ref bp) = self.bpack_path {
            if file_signature(&bmem_path_for(bp)) != self.last_default_bmem_sig {
                return true;
            }
        }
        for sh in &self.shards {
            if let Some(ref sp) = sh.bpack_path {
                if file_signature(sp) != sh.last_bpack_sig {
                    return true;
                }
            }
            if let Some(ref tp) = sh.tombstone_path {
                if file_signature(tp) != sh.last_tomb_sig {
                    return true;
                }
            }
        }
        for ms in &self.mem_shards {
            if let Some(ref mp) = ms.bmem_path {
                if file_signature(mp) != ms.last_bmem_sig {
                    return true;
                }
            }
        }
        if let Some(ref wp) = self.wal_path {
            if wal_ino_and_len(wp) != (self.last_wal_ino, self.wal_read_offset) {
                return true;
            }
        }
        false
    }

    /// Synchronize any external updates (`.bwal` appends, per-shard `.btomb` bit flips,
    /// `.bmanifest` L1/L2 `.bpack`/`.bmem` shard flushes, or compaction swaps) committed by sibling processes.
    /// Fast-paths in ~1–3 µs (`stat` only, zero locking) when no external files changed.
    pub fn sync_external_changes<T: Tokenizer>(&mut self, tokenizer: &T) -> io::Result<bool> {
        let mut changed = self.reload == ReloadState::Replayed;
        if self.needs_external_sync() {
            let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
            changed |= self.sync_external_changes_locked(tokenizer)?;
        }
        if self.reload == ReloadState::Replayed {
            self.reload = ReloadState::Current;
        }
        Ok(changed)
    }

    // Run under the store lock before both local mutations and commit. For
    // example a synchronized delete must first observe a sibling's insert.
    fn discard_conflicting_snapshot_locked(&mut self) -> io::Result<bool> {
        let Some(p) = &self.pending_compaction else {
            return Ok(false);
        };
        if matches!(&p.job, Some(CompactionJob::Ready(out)) if out.any_committed())
            || (!p.external_conflict && !p.mixed_tail() && p.baseline.matches_disk())
        {
            return Ok(false);
        }
        let mut pending = self.pending_compaction.take().unwrap();
        pending.discard_staged();
        // The live buffer already includes our own tail. Incremental replay
        // would duplicate unnamed turns. Rebuild from the snapshot and WAL
        // in append order, never grouping records by writer or content.
        if self.wal_path.is_some() {
            self.reload = ReloadState::Required;
            (pending.reconcile)(self)?;
        }
        Ok(true)
    }

    fn refresh_tombstones(&mut self) -> io::Result<bool> {
        let mut changed = false;
        for sh in &mut self.shards {
            let Some(path) = &sh.tombstone_path else {
                continue;
            };
            let sig = file_signature(path);
            if sig != sh.last_tomb_sig && path.exists() {
                let external = load_shard_tombstone(path, sh.bpack.num_facts())?;
                for d in 0..sh.bpack.num_facts() {
                    if external.is_dead(d) {
                        sh.tombstone.mark_dead(d);
                    }
                }
                changed = true;
                sh.last_tomb_sig = sig;
            }
        }
        Ok(changed)
    }

    fn sync_external_changes_locked<T: Tokenizer>(&mut self, tokenizer: &T) -> io::Result<bool> {
        if self.pending_compaction.is_some() {
            return if self.wal_path.is_some() {
                self.discard_conflicting_snapshot_locked()
            } else {
                Ok(false)
            };
        }
        if !self.needs_external_sync() {
            return Ok(false);
        }
        self.workspace_cache = None;
        let manifest_changed = self
            .manifest_path
            .as_deref()
            .is_some_and(|mp| file_signature(mp) != self.last_manifest_sig);
        let default_bmem_changed = self
            .bpack_path
            .as_deref()
            .is_some_and(|bp| file_signature(&bmem_path_for(bp)) != self.last_default_bmem_sig);
        let any_bpack_changed = self.shards.iter().any(|sh| {
            sh.bpack_path
                .as_deref()
                .is_some_and(|sp| file_signature(sp) != sh.last_bpack_sig)
        });
        let any_bmem_changed = self.mem_shards.iter().any(|ms| {
            ms.bmem_path
                .as_deref()
                .is_some_and(|mp| file_signature(mp) != ms.last_bmem_sig)
        });
        let (cur_wal_ino, cur_wal_len) = self
            .wal_path
            .as_deref()
            .map(wal_ino_and_len)
            .unwrap_or((0, 0));
        let wal_rotated = self.wal_path.is_some()
            && ((self.wal_read_offset > 0 && cur_wal_ino != self.last_wal_ino)
                || cur_wal_len < self.wal_read_offset);

        if self.reload == ReloadState::Required
            || manifest_changed
            || default_bmem_changed
            || any_bpack_changed
            || any_bmem_changed
            || wal_rotated
        {
            if let Some(bp) = self.bpack_path.clone() {
                if bp.exists() {
                    let loaded = load_shards_for_anchor(
                        &bp,
                        self.tombstone_path.as_deref(),
                        Some(&self.shards),
                        Some(&self.mem_shards),
                        false,
                    )?;
                    self.shards = loaded.shards;
                    self.mem_shards = loaded.mem_shards;
                    self.last_manifest_sig = loaded.manifest_sig;
                    self.manifest_generation = loaded.manifest_generation;
                    self.next_shard_id = loaded.next_shard_id;
                    self.next_mem_shard_id = loaded.next_mem_shard_id;
                }
            }
            let saved_lex = self.memory.lexicon_clone();
            self.delta_store = Store::new();
            self.delta_index = Index::new();
            self.delta_upsert_log.clear();
            self.memory = MemoryIndex::new();
            self.memory.set_lexicon(saved_lex);
            self.memory_turn_log.clear();
            if let Some(wp) = self.wal_path.clone() {
                if wp.exists() {
                    let consumed = self.replay_wal_from_offset(&wp, 0, tokenizer)?;
                    let (_, post_len) = wal_ino_and_len(&wp);
                    if consumed < post_len {
                        let _ = truncate_wal_to(&wp, consumed);
                    }
                    let (ino, _) = wal_ino_and_len(&wp);
                    self.last_wal_ino = ino;
                    self.wal_read_offset = consumed;
                } else {
                    self.last_wal_ino = 0;
                    self.wal_read_offset = 0;
                }
            }
            self.refresh_disk_signatures_preserving_wal();
            self.refresh_support(Some(tokenizer));
            self.reload = ReloadState::Current;
            return Ok(true);
        }

        let mut changed = self.refresh_tombstones()?;

        if let Some(wp) = self.wal_path.clone() {
            if wp.exists() && cur_wal_len > self.wal_read_offset {
                let start = if self.wal_read_offset >= 8 {
                    self.wal_read_offset
                } else {
                    0
                };
                let consumed = self.replay_wal_from_offset(&wp, start, tokenizer)?;
                let (_, post_len) = wal_ino_and_len(&wp);
                if consumed < post_len {
                    let _ = truncate_wal_to(&wp, consumed);
                }
                let (ino, _) = wal_ino_and_len(&wp);
                self.last_wal_ino = ino;
                self.wal_read_offset = consumed;
                changed = true;
            }
        }
        if changed {
            self.refresh_support(Some(tokenizer));
        }
        Ok(changed)
    }

    /// Recompute once per changed snapshot, never during search. Only physical
    /// tombstones can trigger this path or be written to the sidecar.
    fn refresh_support(&mut self, tokenizer: Option<&dyn Tokenizer>) {
        use crate::derive::{close_support, RelationEntity, SupportArc, SupportEdge};
        let previously_masked = self.has_dead_relations;
        self.has_dead_relations = self
            .shards
            .iter()
            .any(|sh| sh.bpack.has_dead_relation_edge(&sh.tombstone));
        if previously_masked {
            for sh in &mut self.shards {
                sh.visibility = None;
            }
        }
        if !self.has_dead_relations {
            return;
        }

        // Tokenizer-free open/delete can still verify the standard binding.
        // For opaque bindings all participants must use CSR keys, including L0.
        let binding = self
            .shards
            .iter()
            .find(|sh| sh.bpack.num_facts() != 0)
            .map(|sh| sh.bpack.header().tokenizer_hash);
        let decoder = tokenizer
            .or_else(|| {
                static STANDARD: std::sync::OnceLock<crate::tokenizer::O200kTokenizer> =
                    std::sync::OnceLock::new();
                (binding == Some(fnv1a(b"o200k_base:1")))
                    .then(|| STANDARD.get_or_init(Default::default) as &dyn Tokenizer)
            })
            .filter(|t| t.id() != "naive-fnv:0" && binding == Some(fnv1a(t.id().as_bytes())));
        let mut base_edges = HashSet::new();
        let mut direct = HashSet::new();
        let mut conclusions = HashMap::new();
        for (idx, sh) in self.shards.iter().enumerate() {
            for d in 0..sh.bpack.num_facts() {
                if !sh.tombstone.is_dead(d) && sh.bpack.is_fact_derived(d) {
                    conclusions.insert((idx, d), None);
                }
            }
            for (d, src, kind, dst) in sh.bpack.live_relations(&sh.tombstone) {
                let Some(meta) = sh.bpack.fact_meta(d) else {
                    continue;
                };
                let arc = if let Some(tok) = decoder {
                    let text = tok.decode(&sh.bpack.fact_tokens(d));
                    let clause = crate::ingest::parse_validity_clause(&text);
                    let Some(r) = crate::ingest::parse_relation(&text, clause.as_ref(), &[])
                        .filter(|r| {
                            r.kind == kind
                                && fnv1a(r.subject.to_lowercase().as_bytes()) == src
                                && fnv1a(r.object.to_lowercase().as_bytes()) == dst
                        })
                    else {
                        continue;
                    };
                    // A dated assertion shares its CSR arc with the undated
                    // conclusion, but only the same statement blocks it.
                    if !meta.is_derived() {
                        direct.insert(text);
                    }
                    SupportArc::from(&r)
                } else {
                    SupportArc {
                        src: RelationEntity::Hash(src),
                        kind,
                        dst: RelationEntity::Hash(dst),
                        label: None,
                    }
                };
                if meta.is_derived() {
                    conclusions.insert((idx, d), Some(arc));
                } else {
                    base_edges.insert(SupportEdge {
                        arc,
                        valid_from: meta.valid_from_day(),
                        valid_to: meta.valid_to_day(),
                        recorded_at: sh.bpack.fact_recorded_day(d).unwrap_or_else(today_day),
                    });
                }
            }
        }
        // A write during staging can leave a live L0 conclusion with a
        // frozen premise that has moved to a mapped shard at commit.
        let mut delta_conclusions = Vec::new();
        for f in self.delta_store.active_facts() {
            let Some(r) = &f.relation else {
                if !f.derived_from.is_empty() {
                    delta_conclusions.push((f.id, None));
                }
                continue;
            };
            let arc = if decoder.is_some() {
                SupportArc::from(r)
            } else {
                SupportArc {
                    src: RelationEntity::Hash(fnv1a(r.subject.to_lowercase().as_bytes())),
                    kind: r.kind,
                    dst: RelationEntity::Hash(fnv1a(r.object.to_lowercase().as_bytes())),
                    label: None,
                }
            };
            if f.derived_from.is_empty() {
                if let Some(t) = decoder {
                    direct.insert(t.decode(&f.block.tokens));
                }
                base_edges.insert(SupportEdge {
                    arc,
                    valid_from: f.valid_from,
                    valid_to: f.valid_to,
                    recorded_at: f.recorded_at,
                });
            } else {
                delta_conclusions.push((f.id, Some(arc)));
            }
        }
        if conclusions.is_empty() && delta_conclusions.is_empty() {
            return;
        }
        let (derived_edges, terminal) = close_support(base_edges, &direct);
        let terminal_stands =
            |tokens: &[TokenId]| decoder.is_some_and(|t| terminal.contains(&t.decode(tokens)));
        for (id, edge) in delta_conclusions {
            if !edge.map_or_else(
                || terminal_stands(&self.delta_store.get(id).unwrap().block.tokens),
                |e| derived_edges.contains(&e),
            ) {
                if let Some(fact) = self.delta_store.remove(id) {
                    self.delta_index.remove(&fact);
                }
            }
        }
        for ((idx, d), edge) in conclusions {
            let sh = &mut self.shards[idx];
            if !edge.map_or_else(
                || terminal_stands(&sh.bpack.fact_tokens(d)),
                |e| derived_edges.contains(&e),
            ) {
                sh.visibility
                    .get_or_insert_with(|| sh.tombstone.clone())
                    .mark_dead(d);
            }
        }
    }

    /// Attach a default Neveremem structural Markdown repository directory for MCP `babelea serve`.
    pub fn set_mem_repo(&mut self, path: PathBuf) {
        self.mem_repo_path = Some(path);
    }

    /// Returns the attached default Neveremem repository directory, if configured.
    pub fn mem_repo(&self) -> Option<&Path> {
        self.mem_repo_path.as_deref()
    }

    /// Attach a secondary `.bpack` shard for cross-shard Multi-Wave Stigmergic Blackboard recall.
    pub fn add_peer_mount(
        &mut self,
        name: impl Into<String>,
        domain: crate::federated::PackDomain,
        engine: OverlayEngine,
    ) {
        self.peer_mounts.push((name.into(), domain, engine));
    }

    /// Return all attached peer `.bpack` mounts `(name, domain, engine)`.
    pub fn peer_mounts(&self) -> &[(String, crate::federated::PackDomain, OverlayEngine)] {
        &self.peer_mounts
    }

    /// Locate the newest live `(shard_idx, dense_id)` containing `fact_id` across all `mmap` shards.
    pub fn find_shard_location(&self, fact_id: FactId) -> Option<(usize, u32)> {
        live_shard_location(&self.shards, fact_id)
    }

    /// Returns `true` if `fact_id` is currently live (not superseded/tombstoned) in `delta_store`
    /// or any `.bpack` shard.
    pub fn is_fact_alive(&self, fact_id: FactId) -> bool {
        if let Some(f) = self.delta_store.get(fact_id) {
            return f.superseded_by.is_none();
        }
        self.find_shard_location(fact_id).is_some()
    }

    pub fn tombstone(&self) -> &Tombstone {
        self.shards[0].visible_tombstone()
    }

    pub fn delta_store(&self) -> &Store {
        &self.delta_store
    }

    pub fn stats(&self) -> OverlayStats {
        let mut base_facts: u64 = 0;
        let mut base_dead: usize = 0;
        for sh in &self.shards {
            base_facts += sh.bpack.num_facts() as u64;
            base_dead += sh.visible_tombstone().dead_count();
        }
        let base_live = (base_facts as usize).saturating_sub(base_dead);
        let delta_facts = self.delta_store.active_facts().count();
        OverlayStats {
            base_facts: base_facts.min(u32::MAX as u64) as u32,
            base_dead,
            base_live,
            delta_facts,
            total_live: base_live + delta_facts,
            memory_turns: self.total_memory_turns(),
        }
    }

    /// Binary-search `FactMeta` in Shard 0 (`base`) for `fact_id` (`O(log N)`).
    pub fn find_base_dense_id(&self, fact_id: FactId) -> Option<u32> {
        find_bpack_dense_id(&self.shards[0].bpack, fact_id)
    }

    /// Resolve a pack/facet name to its bitmask across the multi-shard `.bpack` stack.
    pub fn facet_mask_for_pack(&self, pack_name: &str) -> Option<u64> {
        self.shards
            .iter()
            .rev()
            .find_map(|sh| sh.bpack.facet_mask_for_pack(pack_name))
            .or_else(|| {
                if self.delta_store.is_empty() {
                    return None;
                }
                self.unified_build_options()
                    .pack_facets
                    .get(pack_name)
                    .map(|bit| 1u64 << bit)
            })
    }

    /// Insert one live fact into the in-memory `L0` delta layer.
    ///
    /// If `supersede_base_fact_id` is provided, the old fact is marked dead across all shards atomically.
    pub fn upsert_fact<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        text: &str,
        pack: &str,
        title: Option<&str>,
        aliases: Vec<(String, String)>,
        supersede_base_fact_id: Option<FactId>,
    ) -> io::Result<Vec<FactId>> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        self.upsert_fact_locked(
            tokenizer,
            text,
            pack,
            title,
            aliases,
            supersede_base_fact_id,
        )
    }

    fn upsert_fact_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        text: &str,
        pack: &str,
        title: Option<&str>,
        aliases: Vec<(String, String)>,
        supersede_base_fact_id: Option<FactId>,
    ) -> io::Result<Vec<FactId>> {
        let raw = RawFact {
            statement: text.to_string(),
            source_span: (0, 0),
            aliases,
            title: title.map(str::to_string),
        };
        self.upsert_raw_fact_locked(tokenizer, raw, pack, supersede_base_fact_id)
    }

    fn upsert_raw_fact_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        raw: RawFact,
        pack: &str,
        supersede_base_fact_id: Option<FactId>,
    ) -> io::Result<Vec<FactId>> {
        if let Some(old_id) = supersede_base_fact_id {
            if let Some((i, _)) = self.find_shard_location(old_id) {
                if evaluate_biba_write(LOCAL_WRITE_TIER, self.shards[i].trust_tier)
                    != BibaResolution::Supersede
                {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "cannot supersede a higher trust tier",
                    ));
                }
            }
            self.tombstone_fact_locked(old_id, Some(tokenizer))?;
        }
        let day = today_day();
        let wal_text = raw.statement.clone();
        let wal_title = raw.title.clone();
        let wal_aliases = raw.aliases.clone();
        let ids = self.upsert_raw_fact_internal(tokenizer, raw, pack, day);
        if self.has_dead_relations && !self.defer_support {
            self.refresh_support(Some(tokenizer));
        }
        if let Some(pending) = self.pending_compaction.as_mut() {
            // Re-inserting an ID during background compaction (e.g. `refresh_file_facts`)
            // supersedes any earlier frozen snapshot or tombstone for that ID.
            for &id in &ids {
                pending.frozen_delta_ids.remove(&id);
                pending.concurrent_tombstones.remove(&id);
            }
        }
        if let Some(wp) = self.wal_path.clone() {
            let bytes = append_wal_upsert(
                &wp,
                day,
                pack,
                wal_title.as_deref(),
                &wal_text,
                &wal_aliases,
            )?;
            if let Some(pending) = self.pending_compaction.as_mut() {
                pending.record_append(bytes);
            }
        }
        if self.pending_compaction.is_none() {
            self.refresh_disk_signatures();
        }
        self.maybe_auto_compact_locked(tokenizer)?;
        Ok(ids)
    }

    fn upsert_fact_internal<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        text: &str,
        pack: &str,
        title: Option<&str>,
        aliases: Vec<(String, String)>,
        day: Day,
    ) -> Vec<FactId> {
        let raw = RawFact {
            statement: text.to_string(),
            source_span: (0, 0),
            aliases,
            title: title.map(str::to_string),
        };
        self.upsert_raw_fact_internal(tokenizer, raw, pack, day)
    }

    fn upsert_raw_fact_internal<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        raw: RawFact,
        pack: &str,
        day: Day,
    ) -> Vec<FactId> {
        let saved_title = raw.title.clone();
        let saved_aliases = raw.aliases.clone();
        let saved_text = raw.statement.clone();
        let ids = ingest_raw_facts(
            &mut self.delta_store,
            &mut self.delta_index,
            tokenizer,
            &[raw],
            pack,
            day,
        );
        if !ids.is_empty() {
            self.delta_upsert_log.push(WalUpsertEntry {
                ids: ids.clone(),
                day,
                pack: pack.to_string(),
                title: saved_title,
                aliases: saved_aliases,
                text: saved_text,
            });
        }
        self.next_delta_salt = self.next_delta_salt.wrapping_add(1);
        ids
    }

    /// Insert a live fact and automatically tombstone older live facts across all `.bpack` shards
    /// and `delta_store` sharing the same primary entity and predicate stems.
    /// Skip the similarity-based deletion for certain Japanese negative
    /// and tentative endings. The new statement is still stored.
    pub fn upsert_fact_auto_supersede<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        text: &str,
        pack: &str,
        title: Option<&str>,
        aliases: Vec<(String, String)>,
    ) -> io::Result<(Vec<FactId>, Vec<FactId>)> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        if has_nonassertive_ja_ending(text) {
            let ids = self.upsert_fact_locked(tokenizer, text, pack, title, aliases, None)?;
            return Ok((ids, Vec::new()));
        }
        let day = today_day();
        let ordered_stems = content_stems(text);
        let new_stems: HashSet<String> = ordered_stems.iter().cloned().collect();
        let mut subject_anchors: Vec<String> = Vec::new();
        if let Some(first_stem) = ordered_stems.first() {
            subject_anchors.push(first_stem.clone());
        }
        for e in extract_entities(text, tokenizer) {
            let low = e.surface.to_ascii_lowercase();
            if !subject_anchors.contains(&low) {
                subject_anchors.push(low);
            }
        }

        let mut superseded = Vec::new();
        if let Some(primary_ent) = subject_anchors.first() {
            let ent_stems: HashSet<String> = content_stems(primary_ent).into_iter().collect();
            let pred_stems: HashSet<String> = new_stems.difference(&ent_stems).cloned().collect();
            let q_toks = tokenizer.encode_text(text);
            let mut cand_locs: Vec<(usize, u32, FactId)> = {
                let shard_refs: Vec<(&Bpack, Option<&Tombstone>)> = self
                    .shards
                    .iter()
                    .map(|s| (s.bpack.as_ref(), Some(s.visible_tombstone())))
                    .collect();
                let (cand_hits, _) =
                    search_multi_shard_block_max_wand(&shard_refs, &q_toks, None, 16);
                cand_hits
                    .into_iter()
                    .map(|h| (h.shard_idx, h.dense_id, h.fact_id))
                    .collect()
            };
            let total_shard_facts: u64 =
                self.shards.iter().map(|s| s.bpack.num_facts() as u64).sum();
            if cand_locs.is_empty() && total_shard_facts <= 64 {
                for (s_idx, sh) in self.shards.iter().enumerate() {
                    for d in 0..sh.bpack.num_facts() {
                        if !sh.visible_tombstone().is_dead(d) {
                            if let Some(m) = sh.bpack.fact_meta(d) {
                                cand_locs.push((s_idx, d, m.fact_id_hash));
                            }
                        }
                    }
                }
            }
            for (s_idx, dense_id, fact_id) in cand_locs {
                let (recorded_at, base_toks) = {
                    let sh = &self.shards[s_idx];
                    let Some(meta) = sh.bpack.fact_meta(dense_id) else {
                        continue;
                    };
                    (meta.recorded_at, sh.bpack.fact_tokens(dense_id))
                };
                if (recorded_at as i64) > day {
                    continue;
                }
                let base_text = tokenizer.decode(&base_toks);
                if base_text.trim().eq_ignore_ascii_case(text.trim()) {
                    continue;
                }
                let base_low = base_text.to_ascii_lowercase();
                let base_stems: HashSet<String> = content_stems(&base_text).into_iter().collect();
                if !base_low.contains(primary_ent.as_str())
                    && !base_stems.contains(primary_ent.as_str())
                {
                    continue;
                }
                let shared_pred = pred_stems.intersection(&base_stems).count();
                if shared_pred >= 1
                    && (shared_pred * 2 >= pred_stems.len().min(4))
                    && evaluate_biba_write(LOCAL_WRITE_TIER, self.shards[s_idx].trust_tier)
                        == BibaResolution::Supersede
                {
                    self.tombstone_fact_locked(fact_id, Some(tokenizer))?;
                    superseded.push(fact_id);
                }
            }

            let delta_candidates: Vec<(FactId, String)> = self
                .delta_store
                .active_facts()
                .map(|f| (f.id, tokenizer.decode(&f.block.tokens)))
                .collect();
            for (dfid, dtext) in delta_candidates {
                if dtext.trim().eq_ignore_ascii_case(text.trim()) {
                    continue;
                }
                let dlow = dtext.to_ascii_lowercase();
                let dstems: HashSet<String> = content_stems(&dtext).into_iter().collect();
                if !dlow.contains(primary_ent.as_str()) && !dstems.contains(primary_ent.as_str()) {
                    continue;
                }
                let shared_pred = pred_stems.intersection(&dstems).count();
                if shared_pred >= 1 && (shared_pred * 2 >= pred_stems.len().min(4)) {
                    self.tombstone_fact_locked(dfid, Some(tokenizer))?;
                    superseded.push(dfid);
                }
            }
        }

        let ids = self.upsert_fact_locked(tokenizer, text, pack, title, aliases, None)?;
        Ok((ids, superseded))
    }

    /// Append one conversational turn into the live `L0` [`MemoryIndex`] (and `.bwal` if attached),
    /// automatically flushing to an immutable `L1` `.bmem` v3 `mmap` shard if `auto_flush_memory` is reached.
    pub fn append_memory_turn<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        session_id: impl Into<String>,
        turn_id: impl Into<String>,
        day: Day,
        text: &str,
    ) -> io::Result<usize> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        let sid = session_id.into();
        let tid = turn_id.into();
        let global_ord = self.mapped_memory_turns()
            + self
                .memory
                .add_turn(tokenizer, sid.clone(), tid.clone(), day, text);
        let turn_entry = WalTurnEntry {
            day,
            session_id: sid.clone(),
            turn_id: tid.clone(),
            text: text.to_string(),
        };
        if let Some(wp) = &self.wal_path {
            let bytes = append_wal_memory_turn(wp, day, &sid, &tid, text)?;
            if let Some(pending) = self.pending_compaction.as_mut() {
                pending.record_append(bytes);
            }
        }
        self.memory_turn_log.push(turn_entry);
        if self.pending_compaction.is_none() {
            self.refresh_disk_signatures();
            if let (Some(max_turns), Some(anchor)) =
                (self.auto_flush_memory, self.bpack_path.clone())
            {
                if self.memory.len() >= max_turns {
                    self.flush_memory_to_lsm_locked(tokenizer, &anchor)?;
                }
            }
        }
        Ok(global_ord)
    }

    /// Retrieve and pack conversational memory turns across all `mmap` `.bmem` v3 shards + live `L0`
    /// `MemoryIndex` within an exact token budget, returning shard Bloom pruning diagnostics.
    pub fn memory_pack_with_stats<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        query_day: Option<Day>,
        cfg: &MemoryConfig,
    ) -> (MemoryPack, MultiShardMemoryStats) {
        if self.mem_shards.is_empty() {
            let p = self
                .memory
                .retrieve_and_pack_at(tokenizer, query, query_day, cfg);
            let st = MultiShardMemoryStats {
                shards_evaluated: 0,
                shards_bloom_pruned: 0,
                sparse_turns_scored: p.hits.len(),
            };
            return (p, st);
        }
        let refs: Vec<&MappedMemoryPack> =
            self.mem_shards.iter().map(|m| m.bmem.as_ref()).collect();
        retrieve_and_pack_multi_shard(&refs, &self.memory, tokenizer, query, query_day, cfg)
    }

    /// Retrieve and pack conversational memory turns within an exact token budget.
    pub fn memory_pack<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        query_day: Option<Day>,
        cfg: &MemoryConfig,
    ) -> MemoryPack {
        self.memory_pack_with_stats(tokenizer, query, query_day, cfg)
            .0
    }

    /// Unified semantic (`.bpack` shards + delta) + episodic (`.bmem` shards + `MemoryIndex`) pack
    /// within one exact `budget_tokens` cap. If either side produces fewer tokens than its share,
    /// the unused budget is automatically redistributed to the other side.
    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_pack<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        query_day: Option<Day>,
        anchors: &[String],
        facet_filter: Option<u64>,
        budget_tokens: usize,
        memory_ratio: f64,
    ) -> HybridPack {
        self.hybrid_pack_dedup(
            tokenizer,
            query,
            query_day,
            anchors,
            facet_filter,
            budget_tokens,
            memory_ratio,
            crate::text_norm::DEFAULT_DEDUP_THRESHOLD,
        )
    }

    /// Unified semantic + episodic pack with conflict-safe [`crate::text_norm::DedupSignature`]
    /// near-duplicate suppression.
    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_pack_dedup<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        query_day: Option<Day>,
        anchors: &[String],
        facet_filter: Option<u64>,
        budget_tokens: usize,
        memory_ratio: f64,
        dedup_threshold: f64,
    ) -> HybridPack {
        let ratio = memory_ratio.clamp(0.0, 1.0);
        let mem_budget = if self.total_memory_turns() == 0 {
            0
        } else {
            ((budget_tokens as f64) * ratio).round() as usize
        };
        let mem_cfg = MemoryConfig {
            budget_tokens: mem_budget,
            ..MemoryConfig::default()
        };
        let mut memory_pack = if mem_budget > 0 {
            self.memory_pack(tokenizer, query, query_day, &mem_cfg)
        } else {
            MemoryPack {
                hits: Vec::new(),
                tokens: Vec::new(),
                total_tokens: 0,
            }
        };

        let delim_cost = if memory_pack.total_tokens > 0 { 1 } else { 0 };
        let know_budget = budget_tokens.saturating_sub(memory_pack.total_tokens + delim_cost);
        let (hits, stats) = self.search(tokenizer, query, anchors, facet_filter, 32);
        let knowledge_pack =
            self.pack_hits_dedup(tokenizer, &hits, know_budget, 0.0, dedup_threshold, stats);
        let remaining = budget_tokens.saturating_sub(
            knowledge_pack.total_tokens + usize::from(!knowledge_pack.tokens.is_empty()),
        );
        if remaining > mem_budget && self.total_memory_turns() > 0 {
            memory_pack = self.memory_pack(
                tokenizer,
                query,
                query_day,
                &MemoryConfig {
                    budget_tokens: remaining,
                    ..mem_cfg
                },
            );
        }

        let mut tokens = Vec::with_capacity(budget_tokens.min(4096));
        tokens.extend_from_slice(&knowledge_pack.tokens);
        if !tokens.is_empty() && !memory_pack.tokens.is_empty() {
            tokens.push(tokenizer.delimiter());
        }
        tokens.extend_from_slice(&memory_pack.tokens);
        if tokens.len() > budget_tokens {
            tokens.truncate(budget_tokens);
        }
        let text = tokenizer.decode(&tokens);
        let total_tokens = tokens.len();
        HybridPack {
            knowledge_pack,
            memory_pack,
            tokens,
            text,
            total_tokens,
        }
    }

    fn maybe_auto_compact_locked<T: Tokenizer>(&mut self, tokenizer: &T) -> io::Result<()> {
        if self.pending_compaction.is_some() {
            return Ok(());
        }
        if let Some((threshold, out_path)) = self.auto_compact.clone() {
            if self.delta_store.len() >= threshold {
                self.flush_delta_to_lsm_locked(tokenizer, &out_path)?;
            }
        }
        Ok(())
    }

    fn replay_wal_from_offset<T: Tokenizer>(
        &mut self,
        wal_path: &Path,
        start_offset: u64,
        tokenizer: &T,
    ) -> io::Result<u64> {
        let mut buf = Vec::new();
        File::open(wal_path)?.read_to_end(&mut buf)?;
        if buf.len() < 8 {
            return Ok(0);
        }
        if buf[..8] != BWAL_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid BWAL magic header in {}", wal_path.display()),
            ));
        }
        let mut pos = (start_offset as usize).max(8);
        if pos > buf.len() {
            return Ok(buf.len() as u64);
        }
        while pos.checked_add(5).is_some_and(|e| e <= buf.len()) {
            let tag = buf[pos];
            let payload_len =
                u32::from_le_bytes(buf[pos + 1..pos + 5].try_into().unwrap()) as usize;
            let Some(rec_end) = pos
                .checked_add(5)
                .and_then(|p| p.checked_add(payload_len))
                .and_then(|p| p.checked_add(8))
            else {
                break;
            };
            if rec_end > buf.len() {
                break;
            }
            let payload = &buf[pos + 5..pos + 5 + payload_len];
            let stored_crc =
                u64::from_le_bytes(buf[pos + 5 + payload_len..rec_end].try_into().unwrap());
            let mut check_slice = Vec::with_capacity(1 + payload.len());
            check_slice.push(tag);
            check_slice.extend_from_slice(payload);
            if fnv1a(&check_slice) != stored_crc {
                break;
            }
            pos = rec_end;

            let invalid = || {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "invalid WAL record in {} at byte {}",
                        wal_path.display(),
                        rec_end - payload_len - 13
                    ),
                )
            };
            let mut p = 0;
            match tag {
                WAL_TAG_UPSERT => {
                    let day = read_i64(payload, &mut p).ok_or_else(invalid)?;
                    let pack = read_str(payload, &mut p).ok_or_else(invalid)?;
                    let title = match read_u8(payload, &mut p) {
                        Some(0) => None,
                        Some(1) => Some(read_str(payload, &mut p).ok_or_else(invalid)?),
                        _ => return Err(invalid()),
                    };
                    let text = read_str(payload, &mut p).ok_or_else(invalid)?;
                    let mut aliases = Vec::new();
                    if p < payload.len() {
                        let count = read_u32(payload, &mut p).ok_or_else(invalid)?;
                        for i in 0..count {
                            let name = read_str(payload, &mut p).ok_or_else(invalid)?;
                            let alias = read_str(payload, &mut p).ok_or_else(invalid)?;
                            if i < 256 {
                                aliases.push((name, alias));
                            }
                        }
                    }
                    if p != payload.len() {
                        return Err(invalid());
                    }
                    let ids = self.upsert_fact_internal(
                        tokenizer,
                        &text,
                        &pack,
                        title.as_deref(),
                        aliases,
                        day,
                    );
                    if let Some(pending) = self.pending_compaction.as_mut() {
                        for id in &ids {
                            pending.frozen_delta_ids.remove(id);
                            pending.concurrent_tombstones.remove(id);
                        }
                    }
                }
                WAL_TAG_TOMBSTONE if payload.len() == 8 => {
                    let fid = read_u64(payload, &mut p).ok_or_else(invalid)?;
                    for sh in &mut self.shards {
                        if let Some(dense_id) = find_bpack_dense_id(&sh.bpack, fid) {
                            sh.tombstone.mark_dead(dense_id);
                        }
                    }
                    if let Some(fact) = self.delta_store.remove(fid) {
                        self.delta_index.remove(&fact);
                    }
                    self.remove_delta_upsert_id(fid);
                    if let Some(pending) = self.pending_compaction.as_mut() {
                        pending.concurrent_tombstones.insert(fid);
                    }
                }
                WAL_TAG_MEMORY_TURN => {
                    let day = read_i64(payload, &mut p).ok_or_else(invalid)?;
                    let sid = read_str(payload, &mut p).ok_or_else(invalid)?;
                    let tid = read_str(payload, &mut p).ok_or_else(invalid)?;
                    let text = read_str(payload, &mut p).ok_or_else(invalid)?;
                    if p != payload.len() {
                        return Err(invalid());
                    }
                    self.memory
                        .add_turn(tokenizer, sid.clone(), tid.clone(), day, &text);
                    self.memory_turn_log.push(WalTurnEntry {
                        day,
                        session_id: sid,
                        turn_id: tid,
                        text,
                    });
                }
                _ => return Err(invalid()),
            }
        }
        Ok(pos as u64)
    }

    /// File-level incremental AST/source refresh across all `.bpack` shards and live delta.
    pub fn refresh_file_facts<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        file_path: &str,
        pack: &str,
        new_facts: &[String],
    ) -> io::Result<(usize, usize)> {
        let raws: Vec<RawFact> = new_facts
            .iter()
            .map(|text| RawFact {
                statement: text.clone(),
                source_span: (0, 0),
                aliases: Vec::new(),
                title: Some(file_path.to_string()),
            })
            .collect();
        self.refresh_file_raw_facts(tokenizer, file_path, pack, &raws)
    }

    /// File-level incremental AST/source refresh across all `.bpack` shards and live delta,
    /// preserving each [`RawFact`]'s `aliases`, `title`, and `source_span` metadata.
    pub fn refresh_file_raw_facts<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        file_path: &str,
        pack: &str,
        new_facts: &[RawFact],
    ) -> io::Result<(usize, usize)> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        let path = file_path.replace('\\', "/");
        let matches_file = |title: &str| {
            let normalized;
            let title = if title.contains('\\') {
                normalized = title.replace('\\', "/");
                normalized.as_str()
            } else {
                title
            };
            title == path
                || title
                    .strip_prefix(&path)
                    .and_then(|suffix| suffix.strip_prefix(':'))
                    .is_some_and(|line| {
                        !line.is_empty() && line.bytes().all(|c| c.is_ascii_digit())
                    })
        };
        let mut to_remove: Vec<FactId> = Vec::new();
        for sh in &self.shards {
            for d in 0..sh.bpack.num_facts() {
                if !sh.tombstone.is_dead(d) && sh.bpack.fact_title(d).is_some_and(matches_file) {
                    if let Some(m) = sh.bpack.fact_meta(d) {
                        to_remove.push(m.fact_id_hash);
                    }
                }
            }
        }
        for fact in self.delta_store.all_facts() {
            if fact.source.title.as_deref().is_some_and(matches_file) {
                to_remove.push(fact.id);
            }
        }
        // Keep eager updates for durable writes and background snapshots.
        // Never defer support across WAL, tombstone or compaction publication.
        struct Batch<'a> {
            engine: &'a mut OverlayEngine,
            tokenizer: &'a dyn Tokenizer,
        }
        impl Drop for Batch<'_> {
            fn drop(&mut self) {
                self.engine.defer_support = false;
                self.engine.refresh_support(Some(self.tokenizer));
            }
        }
        self.defer_support = self.shards.len() == 1
            && self.wal_path.is_none()
            && self.pending_compaction.is_none()
            && self.auto_compact.is_none()
            && self.shards.iter().all(|s| s.tombstone_path.is_none());
        let batch = Batch {
            engine: self,
            tokenizer,
        };
        let mut removed = 0usize;
        for fid in to_remove {
            if batch.engine.tombstone_fact_locked(fid, Some(tokenizer))? {
                removed += 1;
            }
        }
        let mut inserted = 0usize;
        for raw in new_facts {
            let owned = RawFact {
                statement: raw.statement.clone(),
                source_span: raw.source_span,
                aliases: raw.aliases.clone(),
                title: raw.title.clone().or_else(|| Some(file_path.to_string())),
            };
            let ids = batch
                .engine
                .upsert_raw_fact_locked(tokenizer, owned, pack, None)?;
            inserted += ids.len();
        }
        Ok((removed, inserted))
    }

    /// Synchronize any external `.bmanifest`/`.bpack`/`.btomb`/`.bwal` changes under the store
    /// lock before tombstoning `fact_id`.
    pub fn tombstone_fact_synced<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        fact_id: FactId,
    ) -> io::Result<bool> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        let res = self.tombstone_fact_locked(fact_id, Some(tokenizer))?;
        for sh in &mut self.shards {
            sh.last_tomb_sig = sh.tombstone_path.as_deref().and_then(file_signature);
        }
        if self.pending_compaction.is_none() {
            if let Some(ref wp) = self.wal_path {
                let (ino, len) = wal_ino_and_len(wp);
                self.last_wal_ino = ino;
                self.wal_read_offset = len;
            }
        }
        Ok(res)
    }

    /// Mark a fact dead across any `.bpack` shard(s) containing it or remove it from `delta_store`.
    pub fn tombstone_fact(&mut self, fact_id: FactId) -> io::Result<bool> {
        let _lock = StoreLockGuard::acquire(self.lock_anchor_path().as_deref())?;
        if self.wal_path.is_some() {
            self.discard_conflicting_snapshot_locked()?;
        }
        if self.pending_compaction.is_none() {
            let manifest_changed = self
                .manifest_path
                .as_deref()
                .is_some_and(|mp| file_signature(mp) != self.last_manifest_sig);
            let any_bpack_changed = self.shards.iter().any(|sh| {
                sh.bpack_path
                    .as_deref()
                    .is_some_and(|sp| file_signature(sp) != sh.last_bpack_sig)
            });
            if manifest_changed || any_bpack_changed {
                if let Some(bp) = self.bpack_path.clone() {
                    if bp.exists() {
                        let loaded = load_shards_for_anchor(
                            &bp,
                            self.tombstone_path.as_deref(),
                            Some(&self.shards),
                            Some(&self.mem_shards),
                            false,
                        )?;
                        self.shards = loaded.shards;
                        self.mem_shards = loaded.mem_shards;
                        self.last_manifest_sig = loaded.manifest_sig;
                        self.manifest_generation = loaded.manifest_generation;
                        self.next_shard_id = loaded.next_shard_id;
                        self.next_mem_shard_id = loaded.next_mem_shard_id;
                    }
                }
            }
        }
        let external_tomb_changed = self.refresh_tombstones()?;
        if external_tomb_changed {
            if let Some(pending) = self.pending_compaction.as_mut() {
                pending.external_conflict = true;
            }
        }
        // Track whether sibling WAL bytes were already pending before our write so
        // we never advance `wal_read_offset` past un-replayed sibling records.
        let wal_synced_before = match &self.wal_path {
            Some(wp) => wal_ino_and_len(wp) == (self.last_wal_ino, self.wal_read_offset),
            None => true,
        };
        let res = self.tombstone_fact_locked(fact_id, None)?;
        if !res && !wal_synced_before {
            if let Some(pending) = self.pending_compaction.as_mut() {
                pending.concurrent_tombstones.insert(fact_id);
            }
            if let Some(wp) = &self.wal_path {
                let bytes = append_wal_tombstone(wp, fact_id)?;
                if let Some(pending) = self.pending_compaction.as_mut() {
                    pending.record_append(bytes);
                }
            }
        }
        for sh in &mut self.shards {
            sh.last_tomb_sig = sh.tombstone_path.as_deref().and_then(file_signature);
        }
        if wal_synced_before && self.pending_compaction.is_none() {
            if let Some(ref wp) = self.wal_path {
                let (ino, len) = wal_ino_and_len(wp);
                self.last_wal_ino = ino;
                self.wal_read_offset = len;
            }
        }
        Ok(res)
    }

    fn tombstone_fact_locked(
        &mut self,
        fact_id: FactId,
        tokenizer: Option<&dyn Tokenizer>,
    ) -> io::Result<bool> {
        let mut touched = false;
        let anchor_clone = self.bpack_path.clone();
        let mut saved_tombs: Vec<(PathBuf, Option<FileSig>, Option<FileSig>)> = Vec::new();
        for (idx, sh) in self.shards.iter_mut().enumerate() {
            if let Some(dense_id) = find_bpack_dense_id(&sh.bpack, fact_id) {
                if !sh.tombstone.is_dead(dense_id) {
                    sh.tombstone.mark_dead(dense_id);
                    touched = true;
                    if sh.tombstone_path.is_none() && idx > 0 {
                        if let Some(ref anc) = anchor_clone {
                            if let Ok(rel) = shard_btomb_rel(anc, sh.shard_id) {
                                sh.tombstone_path = Some(anchor_parent_dir(anc).join(rel));
                            }
                        }
                    }
                    if let Some(ref path) = sh.tombstone_path {
                        let pre_sig = file_signature(path);
                        sh.tombstone.save_to_path(path)?;
                        saved_tombs.push((path.clone(), pre_sig, file_signature(path)));
                    }
                }
            }
        }
        if !saved_tombs.is_empty() {
            if let Some(pending) = self.pending_compaction.as_mut() {
                for (path, pre_sig, post_sig) in saved_tombs {
                    if let Some((_, expected)) = pending
                        .baseline
                        .tomb_sigs
                        .iter_mut()
                        .find(|(p, _)| p == &path)
                    {
                        if *expected == pre_sig {
                            *expected = post_sig;
                        } else {
                            pending.external_conflict = true;
                        }
                    }
                }
            }
        }
        if let Some(fact) = self.delta_store.remove(fact_id) {
            self.delta_index.remove(&fact);
            self.remove_delta_upsert_id(fact_id);
            touched = true;
        }
        if !self.defer_support {
            self.refresh_support(tokenizer);
        }
        if touched {
            if let Some(pending) = self.pending_compaction.as_mut() {
                pending.concurrent_tombstones.insert(fact_id);
            }
            if let Some(wp) = &self.wal_path {
                let bytes = append_wal_tombstone(wp, fact_id)?;
                if let Some(pending) = self.pending_compaction.as_mut() {
                    pending.record_append(bytes);
                }
            }
        }
        Ok(touched)
    }

    fn remove_delta_upsert_id(&mut self, fact_id: FactId) {
        for entry in &mut self.delta_upsert_log {
            entry.ids.retain(|&id| id != fact_id);
        }
        self.delta_upsert_log.retain(|e| !e.ids.is_empty());
        let shards = &self.shards;
        crate::derive::retract_derived_with_external(
            &mut self.delta_store,
            &mut self.delta_index,
            &HashSet::from([fact_id]),
            |id| {
                let (idx, d) = live_shard_location(shards, id)?;
                Some(u8::from(shards[idx].bpack.is_fact_derived(d)))
            },
        );
    }

    /// Persist Shard 0's `.btomb` sidecar to `path`.
    pub fn save_tombstone(&self, path: &Path) -> io::Result<()> {
        self.shards[0].tombstone.save_to_path(path)
    }

    /// Fetch the raw token sequence for any [`OverlayHit`] without re-tokenizing.
    pub fn hit_tokens(&self, hit: &OverlayHit) -> Vec<TokenId> {
        let mut out = Vec::new();
        self.hit_tokens_into(hit, &mut out);
        out
    }

    fn hit_tokens_into(&self, hit: &OverlayHit, out: &mut Vec<TokenId>) {
        out.clear();
        if let Some((idx, dense_id)) = shard_and_dense_of(hit.source) {
            if let Some(sh) = self.shards.get(idx).filter(|sh| {
                !sh.visible_tombstone().is_dead(dense_id)
                    && sh
                        .bpack
                        .fact_meta_v2(dense_id)
                        .is_some_and(|m| m.fact_id_hash == hit.fact_id)
            }) {
                sh.bpack.fact_tokens_into(dense_id, out);
            }
        } else if let Some(f) = self.delta_store.get(hit.fact_id) {
            out.extend_from_slice(&f.block.tokens);
        }
    }

    /// Decode one hit's text via `tokenizer`.
    pub fn hit_text<T: Tokenizer>(&self, tokenizer: &T, hit: &OverlayHit) -> String {
        let toks = self.hit_tokens(hit);
        tokenizer.decode(&toks)
    }

    /// Resolve optional title (`file`), `.bsrc` byte span `(start, end)`, and Biba `TrustTier`
    /// (`0..=4`) for any [`OverlayHit`].
    pub fn hit_provenance(&self, hit: &OverlayHit) -> (Option<String>, (usize, usize), TrustTier) {
        match hit.source {
            OverlaySource::Base { dense_id } => {
                if let Some(sh) = self.shards.first() {
                    let title = sh.bpack.fact_title(dense_id).map(str::to_string);
                    let span = sh.bpack.fact_span(dense_id).unwrap_or((0, 0));
                    (title, span, sh.trust_tier)
                } else {
                    (None, (0, 0), TrustTier::L2Verified)
                }
            }
            OverlaySource::Shard {
                shard_idx,
                dense_id,
            } => {
                if let Some(sh) = self.shards.get(shard_idx as usize) {
                    let title = sh.bpack.fact_title(dense_id).map(str::to_string);
                    let span = sh.bpack.fact_span(dense_id).unwrap_or((0, 0));
                    (title, span, sh.trust_tier)
                } else {
                    (None, (0, 0), TrustTier::L2Verified)
                }
            }
            OverlaySource::Delta => {
                if let Some(f) = self.delta_store.get(hit.fact_id) {
                    (f.source.title.clone(), f.source.span, LOCAL_WRITE_TIER)
                } else {
                    (None, (0, 0), LOCAL_WRITE_TIER)
                }
            }
        }
    }

    /// Merged deterministic search across permitted `.bpack` shards (filtered by
    /// `self.allowed_trust_mask()` + 64-Kbit Shard Bloom pruning + Unified Global IDF +
    /// Shared-Theta Multi-Shard Block-Max WAND) and `delta_index` (`L0`).
    pub fn search<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query_text: &str,
        anchor_texts: &[String],
        facet_filter: Option<u64>,
        top_k: usize,
    ) -> (Vec<OverlayHit>, OverlaySearchStats) {
        self.search_with_trust_mask(
            tokenizer,
            query_text,
            anchor_texts,
            facet_filter,
            self.allowed_trust_mask,
            top_k,
        )
    }

    /// Merged deterministic search across `.bpack` shards whose [`TrustTier`] satisfies
    /// `allowed_trust_mask` (plus live `delta_index` when active tiers are enabled).
    pub fn search_with_trust_mask<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query_text: &str,
        anchor_texts: &[String],
        facet_filter: Option<u64>,
        allowed_trust_mask: u8,
        top_k: usize,
    ) -> (Vec<OverlayHit>, OverlaySearchStats) {
        let t0 = Instant::now();
        if top_k == 0 || allowed_trust_mask == 0 || query_text.trim().is_empty() {
            return (Vec::new(), OverlaySearchStats::default());
        }

        let query_tokens = tokenizer.encode_text(query_text);
        let anchor_seqs: Vec<Vec<TokenId>> = anchor_texts
            .iter()
            .map(|a| tokenizer.encode_text(a))
            .filter(|s| !s.is_empty())
            .collect();

        let base_k = if anchor_seqs.is_empty() {
            top_k
        } else {
            (top_k * 2).max(32)
        };
        let mut ranking = crate::retrieve::TestFactRanking::new(query_text);
        let trusted_shards: Vec<(TrustTier, &Bpack, Option<&Tombstone>)> = self
            .shards
            .iter()
            .map(|s| (s.trust_tier, s.bpack.as_ref(), Some(s.visible_tombstone())))
            .collect();
        let (shard_hits, mstats) = ranking.search(
            base_k,
            |limit| {
                search_trusted_shards_block_max_wand(
                    &trusted_shards,
                    allowed_trust_mask,
                    &query_tokens,
                    facet_filter,
                    limit,
                )
            },
            |h| tokenizer.decode(&self.shards[h.shard_idx].bpack.fact_tokens(h.dense_id)),
        );

        let mut merged: HashMap<FactId, OverlayHit> = HashMap::new();
        for h in shard_hits {
            let mut score = h.score;
            let mut anchor_matched = false;
            if !anchor_seqs.is_empty() {
                let toks = self.shards[h.shard_idx].bpack.fact_tokens(h.dense_id);
                let matched_anchors = anchor_seqs
                    .iter()
                    .filter(|seq| contains_subseq(&toks, seq))
                    .count();
                if matched_anchors > 0 {
                    anchor_matched = true;
                    score += (matched_anchors as f64) * 4.0;
                }
            }
            merged.insert(
                h.fact_id,
                OverlayHit {
                    fact_id: h.fact_id,
                    source: make_shard_source(h.shard_idx, h.dense_id),
                    score,
                    anchor_matched,
                },
            );
        }

        // 2) Live L0 Delta layer: unified Global-IDF scoring across permitted shards + delta.
        let mut delta_candidates = 0usize;
        let allowed_shard_indices: Vec<usize> = self
            .shards
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| {
                shard_matches_trust_mask(s.trust_tier, allowed_trust_mask).then_some(idx)
            })
            .collect();
        let global_base_docs: u64 = allowed_shard_indices
            .iter()
            .map(|&idx| {
                let s = &self.shards[idx];
                s.bpack
                    .doc_count()
                    .saturating_sub(s.visible_tombstone().dead_count() as u64)
            })
            .sum();
        let include_live_delta = shard_matches_trust_mask(LOCAL_WRITE_TIER, allowed_trust_mask);

        // Resolve L0 names with the same assignments that a shard flush will use.
        // An unseen name used to match every facet until the first flush.
        let delta_filter = facet_filter
            .filter(|_| !self.delta_store.is_empty())
            .map(|mask| (mask, self.unified_build_options().pack_facets));
        let matches_delta = |id| {
            delta_filter.as_ref().is_none_or(|(mask, facets)| {
                self.delta_store
                    .get(id)
                    .and_then(|fact| facets.get(&fact.source.pack))
                    .is_some_and(|bit| mask & (1u64 << bit) != 0)
            })
        };
        if include_live_delta && !self.delta_store.is_empty() {
            let mut uniq_q = query_tokens.clone();
            uniq_q.sort_unstable();
            uniq_q.dedup();
            let total_docs = (global_base_docs + self.delta_store.len() as u64).max(2) as f64;

            let mut delta_scores: HashMap<FactId, f64> = HashMap::new();
            for &tok in &uniq_q {
                if let Some(fids) = self.delta_index.postings.get(&tok) {
                    let base_s = if global_base_docs == 0 {
                        0.0
                    } else {
                        let g_df: u64 = allowed_shard_indices
                            .iter()
                            .map(|&idx| {
                                let sh = &self.shards[idx];
                                u64::from(sh.bpack.live_token_df(tok, sh.visible_tombstone()))
                            })
                            .sum();
                        if g_df > 0 {
                            (global_base_docs.max(g_df) as f64 / g_df as f64).log2()
                        } else {
                            (global_base_docs as f64 + 1.0).log2()
                        }
                    };
                    let w = if base_s > 0.0 {
                        base_s
                    } else {
                        (total_docs / (fids.len().max(1) as f64)).log2().max(0.5)
                    };
                    for &fid in fids {
                        if self
                            .delta_store
                            .get(fid)
                            .is_some_and(|f| f.superseded_by.is_none())
                        {
                            *delta_scores.entry(fid).or_insert(0.0) += w;
                        }
                    }
                }
            }

            // Pass empty anchors here because uniform `+4.0 * matched_anchors` boost
            // is applied once below for both shard and L0 delta hits.
            let (delta_scored, _) = candidates_for_query(
                &self.delta_store,
                &self.delta_index,
                tokenizer,
                query_text,
                &[],
                (top_k * 2).max(32),
            );
            for (fid, s) in delta_scored {
                if !self
                    .delta_store
                    .get(fid)
                    .is_some_and(|f| f.superseded_by.is_none())
                {
                    continue;
                }
                let entry = delta_scores.entry(fid).or_insert(0.0);
                if s > *entry {
                    *entry = s;
                }
            }

            delta_candidates = delta_scores.len();
            for (fid, mut score) in delta_scores {
                if !matches_delta(fid) {
                    continue;
                }
                let mut anchor_matched = false;
                if !anchor_seqs.is_empty() {
                    if let Some(fact) = self.delta_store.get(fid) {
                        let matched_anchors = anchor_seqs
                            .iter()
                            .filter(|seq| contains_subseq(&fact.block.tokens, seq))
                            .count();
                        if matched_anchors > 0 {
                            anchor_matched = true;
                            score += (matched_anchors as f64) * 4.0;
                        }
                    }
                }
                merged.insert(
                    fid,
                    OverlayHit {
                        fact_id: fid,
                        source: OverlaySource::Delta,
                        score,
                        anchor_matched,
                    },
                );
            }
        }

        // 3) Zero-dictionary Cross-Script Katakana <-> ASCII Metaphone Bridge with Shard Bloom pruning.
        // Suppress phonetic fallback for query terms that already have exact lexical matches in top hits.
        let raw_q_phon = crate::reasoning::extract_phonetic_tokens(query_text);
        let mut decoded = HashMap::new();
        let q_phon = if !raw_q_phon.is_empty()
            && !merged.is_empty()
            && !crate::reasoning::phonetic_bridge_disabled()
        {
            let mut lex_top: Vec<&OverlayHit> = merged.values().collect();
            lex_top.sort_by(|a, b| b.score.total_cmp(&a.score));
            lex_top.truncate(top_k.max(8));
            let lex_texts: Vec<_> = lex_top
                .iter()
                .map(|h| self.hit_text(tokenizer, h))
                .collect();
            let phons = crate::reasoning::filter_phonetic_tokens_for_lexical_matches(
                query_text,
                &raw_q_phon,
                &lex_texts,
            );
            decoded.extend(
                lex_top
                    .into_iter()
                    .zip(lex_texts)
                    .map(|(h, t)| (h.fact_id, (h.source, t))),
            );
            phons
        } else {
            raw_q_phon
        };
        if !q_phon.is_empty() && !crate::reasoning::phonetic_bridge_disabled() {
            let allowed_phon_refs: Vec<(&Bpack, Option<&Tombstone>)> = allowed_shard_indices
                .iter()
                .map(|&idx| {
                    let s = &self.shards[idx];
                    (s.bpack.as_ref(), Some(s.visible_tombstone()))
                })
                .collect();
            if !allowed_phon_refs.is_empty()
                && allowed_shard_indices
                    .iter()
                    .all(|&idx| self.shards[idx].bpack.has_phonetic_index())
            {
                for ph in search_multi_shard_phonetic_cross_script(
                    &allowed_phon_refs,
                    &q_phon,
                    facet_filter,
                    base_k,
                ) {
                    let orig_idx = allowed_shard_indices[ph.shard_idx];
                    merged
                        .entry(ph.fact_id)
                        .and_modify(|e| e.score += ph.score)
                        .or_insert(OverlayHit {
                            fact_id: ph.fact_id,
                            source: make_shard_source(orig_idx, ph.dense_id),
                            score: ph.score,
                            anchor_matched: false,
                        });
                }
            } else {
                let q_has_kata = q_phon.iter().any(|p| p.is_katakana);
                let mut seen_phon_fids: HashSet<FactId> = HashSet::new();
                for &s_idx in allowed_shard_indices.iter().rev() {
                    let sh = &self.shards[s_idx];
                    if !sh.bpack.bloom_might_match_phonetics(&q_phon) {
                        continue;
                    }
                    let phon_idx = sh.phonetic_index.get_or_init(|| {
                        crate::reasoning::PhoneticBpackIndex::build(&sh.bpack, tokenizer)
                    });
                    if q_has_kata || phon_idx.has_katakana() {
                        for ph in phon_idx.search_cross_script(
                            &sh.bpack,
                            &q_phon,
                            facet_filter,
                            Some(sh.visible_tombstone()),
                            base_k,
                        ) {
                            if !seen_phon_fids.insert(ph.fact_id) {
                                continue;
                            }
                            merged
                                .entry(ph.fact_id)
                                .and_modify(|e| e.score += ph.score)
                                .or_insert(OverlayHit {
                                    fact_id: ph.fact_id,
                                    source: make_shard_source(s_idx, ph.dense_id),
                                    score: ph.score,
                                    anchor_matched: false,
                                });
                        }
                    }
                }
            }

            if include_live_delta && !self.delta_store.is_empty() {
                let total_docs = (global_base_docs + self.delta_store.len() as u64).max(2) as f64;
                let base_idf = (total_docs / 1.5).log2().max(1.5);
                let phon_mult = crate::reasoning::phonetic_weight_multiplier();
                for fact in self.delta_store.active_facts() {
                    if !matches_delta(fact.id) {
                        continue;
                    }
                    let text = tokenizer.decode(&fact.block.tokens);
                    let f_phon = crate::reasoning::extract_phonetic_tokens(&text);
                    let xhits =
                        crate::reasoning::count_cross_script_phonetic_hits(&q_phon, &f_phon);
                    if xhits > 0 {
                        let add_sc = (xhits as f64) * base_idf * phon_mult;
                        merged
                            .entry(fact.id)
                            .and_modify(|e| {
                                e.source = OverlaySource::Delta;
                                e.score += add_sc;
                            })
                            .or_insert(OverlayHit {
                                fact_id: fact.id,
                                source: OverlaySource::Delta,
                                score: add_sc,
                                anchor_matched: false,
                            });
                    }
                }
            }
        }

        let q_matcher = crate::reasoning::QueryContentMatcher::new(query_text);
        let q_bloom = q_matcher.disjunctive_bloom40();
        let mut results: Vec<OverlayHit> = merged.into_values().collect();
        results.retain_mut(|h| {
            if self
                .delta_store
                .get(h.fact_id)
                .is_some_and(|f| f.superseded_by.is_some())
            {
                return false;
            }
            if h.anchor_matched {
                let mut score = h.score;
                ranking.adjust(h.fact_id, &mut score, || self.hit_text(tokenizer, h));
                h.score = score;
                return true;
            }
            if let (Some((s_idx, dense_id)), Some(qm)) = (shard_and_dense_of(h.source), q_bloom) {
                let sh = &self.shards[s_idx];
                if sh.bpack.has_content_bloom()
                    && (sh.bpack.fact_content_bloom40(dense_id) & qm) == 0
                {
                    return false;
                }
            }
            let text = decoded
                .remove(&h.fact_id)
                .filter(|(src, _)| *src == h.source)
                .map_or_else(|| self.hit_text(tokenizer, h), |(_, s)| s);
            ranking.adjust(h.fact_id, &mut h.score, || &text);
            if q_matcher.matches_fact(&text) {
                return true;
            }
            match shard_and_dense_of(h.source) {
                Some((s_idx, dense_id)) => self.shards[s_idx]
                    .bpack
                    .fact_alias_token_seqs(dense_id)
                    .into_iter()
                    .any(|(_, seq)| q_matcher.matches_fact(&tokenizer.decode(&seq))),
                None => self.delta_store.get(h.fact_id).is_some_and(|f| {
                    f.entities.iter().any(|e| {
                        e.alias_token_seqs
                            .iter()
                            .any(|seq| q_matcher.matches_fact(&tokenizer.decode(seq)))
                    }) || f
                        .predicate_token_seqs
                        .iter()
                        .any(|seq| q_matcher.matches_fact(&tokenizer.decode(seq)))
                }),
            }
        });
        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.fact_id.cmp(&b.fact_id))
        });
        ranking.diversify(&mut results, |h| h.fact_id);
        results.truncate(top_k);

        let stats = OverlaySearchStats {
            base_stats: mstats.stats,
            shards_evaluated: mstats.shards_evaluated,
            shards_bloom_pruned: mstats.shards_bloom_pruned,
            shards_theta_pruned: mstats.shards_theta_pruned,
            delta_candidates,
            elapsed_us: t0.elapsed().as_micros(),
        };
        (results, stats)
    }

    /// 2–3 hop directional entity-chain search (`RHS(S_1) -> LHS(S_2) [-> LHS(S_3)]`)
    /// across all `mmap` `.bpack` shards and live delta overlay.
    pub fn search_multihop<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query_text: &str,
        anchor_texts: &[String],
        facet_filter: Option<u64>,
        top_k: usize,
    ) -> (Vec<OverlayHit>, OverlaySearchStats) {
        let t0 = Instant::now();
        let (hop1, mut stats) =
            self.search(tokenizer, query_text, anchor_texts, facet_filter, top_k);
        if hop1.is_empty() || top_k == 0 {
            return (hop1, stats);
        }

        let mut merged: HashMap<FactId, OverlayHit> =
            hop1.iter().map(|h| (h.fact_id, h.clone())).collect();
        let mut queried_bridges: Vec<String> = Vec::new();
        let mut hop2_accepted: Vec<(OverlayHit, String)> = Vec::new();

        for seed in hop1.iter().take(6) {
            let seed_text = self.hit_text(tokenizer, seed);
            for b1 in crate::reasoning::extract_rhs_bridge_entities(&seed_text, query_text) {
                if queried_bridges.len() >= 6
                    || queried_bridges.iter().any(|x| x.eq_ignore_ascii_case(&b1))
                {
                    continue;
                }
                queried_bridges.push(b1.clone());
                let (cand2, st2) = self.search(tokenizer, &b1, &[], facet_filter, 8);
                stats.base_stats.docs_scored += st2.base_stats.docs_scored;
                stats.base_stats.blocks_skipped += st2.base_stats.blocks_skipped;
                stats.base_stats.blocks_decoded += st2.base_stats.blocks_decoded;
                stats.shards_evaluated += st2.shards_evaluated;
                stats.shards_bloom_pruned += st2.shards_bloom_pruned;
                stats.shards_theta_pruned += st2.shards_theta_pruned;
                stats.delta_candidates += st2.delta_candidates;
                for mut h2 in cand2 {
                    let t2 = self.hit_text(tokenizer, &h2);
                    if crate::reasoning::fact_lhs_mentions_entity(&t2, &b1) {
                        h2.score = (seed.score * 0.88).max(h2.score * 0.75);
                        merged
                            .entry(h2.fact_id)
                            .and_modify(|e| {
                                if h2.score > e.score {
                                    e.score = h2.score;
                                }
                            })
                            .or_insert_with(|| h2.clone());
                        if hop2_accepted.len() < 6
                            && !hop2_accepted.iter().any(|(x, _)| x.fact_id == h2.fact_id)
                        {
                            hop2_accepted.push((h2, t2));
                        }
                    }
                }
            }
        }

        let mut hop3_queries = 0usize;
        for (h2, t2) in &hop2_accepted {
            for b2 in crate::reasoning::extract_rhs_bridge_entities(t2, query_text) {
                if hop3_queries >= 6 || queried_bridges.iter().any(|x| x.eq_ignore_ascii_case(&b2))
                {
                    continue;
                }
                queried_bridges.push(b2.clone());
                hop3_queries += 1;
                let (cand3, st3) = self.search(tokenizer, &b2, &[], facet_filter, 8);
                stats.base_stats.docs_scored += st3.base_stats.docs_scored;
                stats.base_stats.blocks_skipped += st3.base_stats.blocks_skipped;
                stats.base_stats.blocks_decoded += st3.base_stats.blocks_decoded;
                stats.shards_evaluated += st3.shards_evaluated;
                stats.shards_bloom_pruned += st3.shards_bloom_pruned;
                stats.shards_theta_pruned += st3.shards_theta_pruned;
                stats.delta_candidates += st3.delta_candidates;
                for mut h3 in cand3 {
                    let t3 = self.hit_text(tokenizer, &h3);
                    if crate::reasoning::fact_lhs_mentions_entity(&t3, &b2) {
                        h3.score = (h2.score * 0.90).max(h3.score * 0.70);
                        merged
                            .entry(h3.fact_id)
                            .and_modify(|e| {
                                if h3.score > e.score {
                                    e.score = h3.score;
                                }
                            })
                            .or_insert(h3);
                    }
                }
            }
        }

        let mut results: Vec<OverlayHit> = merged.into_values().collect();
        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.fact_id.cmp(&b.fact_id))
        });
        results.truncate(top_k);
        stats.elapsed_us = t0.elapsed().as_micros();
        (results, stats)
    }

    /// Pack hits into an exact token budget with a deterministic relevance gate.
    pub fn pack_hits<T: Tokenizer>(
        &self,
        tokenizer: &T,
        hits: &[OverlayHit],
        budget_tokens: usize,
        min_score: f64,
        stats: OverlaySearchStats,
    ) -> OverlayPack {
        self.pack_filtered(tokenizer, hits, budget_tokens, min_score, None, stats)
    }

    /// Pack hits into an exact token budget while suppressing near-duplicate paraphrases
    /// via [`crate::text_norm::DedupSignature`].
    pub fn pack_hits_dedup<T: Tokenizer>(
        &self,
        tokenizer: &T,
        hits: &[OverlayHit],
        budget_tokens: usize,
        min_score: f64,
        dedup_threshold: f64,
        stats: OverlaySearchStats,
    ) -> OverlayPack {
        self.pack_filtered(
            tokenizer,
            hits,
            budget_tokens,
            min_score,
            Some(dedup_threshold),
            stats,
        )
    }

    fn pack_filtered<T: Tokenizer>(
        &self,
        tokenizer: &T,
        hits: &[OverlayHit],
        budget_tokens: usize,
        min_score: f64,
        near: Option<f64>,
        stats: OverlaySearchStats,
    ) -> OverlayPack {
        let mut relevant = hits
            .iter()
            .filter(|h| h.anchor_matched || h.score >= min_score)
            .peekable();
        let gated = budget_tokens == 0 || relevant.peek().is_none();
        let delim = tokenizer.delimiter();
        let mut selected = Vec::new();
        let mut out_tokens = Vec::new();
        let mut base_hits = 0usize;
        let mut delta_hits = 0usize;
        let mut seen_tokens: HashSet<Vec<TokenId>> = HashSet::new();
        let mut dedup_pool: Vec<crate::text_norm::DedupSignature> = Vec::new();

        let mut toks = Vec::new();
        for hit in relevant {
            if out_tokens.len() >= budget_tokens {
                break;
            }
            self.hit_tokens_into(hit, &mut toks);
            if toks.is_empty()
                || out_tokens.len() + usize::from(!selected.is_empty()) + toks.len() > budget_tokens
                || seen_tokens.contains(&toks)
            {
                continue;
            }
            if let Some(threshold) = near {
                let sig = crate::text_norm::DedupSignature::from_text(&tokenizer.decode(&toks));
                if sig.is_near_duplicate_of(&dedup_pool, threshold) {
                    continue;
                }
                dedup_pool.push(sig);
            }
            if !selected.is_empty() {
                out_tokens.push(delim);
            }
            out_tokens.extend_from_slice(&toks);
            seen_tokens.insert(std::mem::take(&mut toks));
            match hit.source {
                OverlaySource::Base { .. } | OverlaySource::Shard { .. } => base_hits += 1,
                OverlaySource::Delta => delta_hits += 1,
            }
            selected.push(hit.clone());
        }

        let text = if gated {
            String::new()
        } else {
            tokenizer.decode(&out_tokens)
        };
        let total_tokens = out_tokens.len();
        OverlayPack {
            hits: selected,
            tokens: out_tokens,
            text,
            total_tokens,
            base_hits,
            delta_hits,
            gated_empty: total_tokens == 0,
            stats,
        }
    }

    /// Run a deterministic checkpoint repack directly over the multi-shard LSM engine.
    pub fn repack<T: Tokenizer>(
        &self,
        tokenizer: &T,
        request: &RepackRequest,
        budget_tokens: usize,
        facet_filter: Option<u64>,
        top_k: usize,
    ) -> OverlayPack {
        let query = request.query_text();
        let anchors = request.anchor_texts();
        let (hits, stats) = self.search(tokenizer, &query, &anchors, facet_filter, top_k);
        self.pack_hits(tokenizer, &hits, budget_tokens, 1.0, stats)
    }

    fn unpersisted_shard_tombstone_ids(&self) -> Vec<FactId> {
        let mut out = Vec::new();
        for sh in &self.shards {
            if sh.tombstone_path.is_none() && sh.tombstone.dead_count() > 0 {
                for d in 0..sh.bpack.num_facts() {
                    if sh.tombstone.is_dead(d) {
                        if let Some(meta) = sh.bpack.fact_meta(d) {
                            out.push(meta.fact_id_hash);
                        }
                    }
                }
            }
        }
        out
    }

    fn explicit_build_options(&self) -> BuildOptions {
        let mut opts = BuildOptions::default();
        for sh in &self.shards {
            for (name, bit) in sh.bpack.explicit_facets() {
                opts.pack_facets.entry(name.to_owned()).or_insert(bit);
            }
        }
        opts
    }

    fn unified_build_options(&self) -> BuildOptions {
        let mut pack_to_bit: HashMap<String, u8> = HashMap::new();
        for sh in &self.shards {
            for (bit, name) in sh.bpack.facet_names() {
                pack_to_bit.entry(name.clone()).or_insert(*bit);
            }
        }
        let mut used = pack_to_bit
            .values()
            .fold(0u64, |bits, bit| bits | (1 << bit));
        let mut names: Vec<_> = self
            .delta_store
            .all_facts()
            .map(|fact| fact.source.pack.as_str())
            .filter(|name| !pack_to_bit.contains_key(*name))
            .collect();
        names.sort_unstable();
        names.dedup();
        for name in names {
            let bit = if used == u64::MAX {
                (pack_to_bit.len() % 64) as u8
            } else {
                used.trailing_ones() as u8
            };
            used |= 1u64 << bit;
            pack_to_bit.insert(name.to_owned(), bit);
        }
        BuildOptions {
            pack_facets: pack_to_bit,
        }
    }

    fn collect_multi_shard_relation_neighborhood(
        &self,
        seed_hashes: &[u64],
        max_hops: usize,
    ) -> Vec<Vec<u32>> {
        let mut per_shard_sets: Vec<HashSet<u32>> = vec![HashSet::new(); self.shards.len()];
        let mut seen_entities: HashSet<u64> = seed_hashes.iter().copied().collect();
        let mut frontier: Vec<u64> = seen_entities.iter().copied().collect();

        for _ in 0..max_hops {
            if frontier.is_empty() {
                break;
            }
            let mut next_frontier = Vec::new();
            for &eh in &frontier {
                for (s_idx, sh) in self.shards.iter().enumerate() {
                    let (bp, tb) = (&sh.bpack, sh.visible_tombstone());
                    for edge in bp.relation_edges_by_hash(eh) {
                        if tb.is_dead(edge.fact_dense_id) || bp.is_fact_derived(edge.fact_dense_id)
                        {
                            continue;
                        }
                        if let Some(m) = bp.fact_meta_v2(edge.fact_dense_id) {
                            if !m.is_superseded() {
                                per_shard_sets[s_idx].insert(edge.fact_dense_id);
                                if seen_entities.insert(edge.dst_entity_hash) {
                                    next_frontier.push(edge.dst_entity_hash);
                                }
                            }
                        }
                    }
                }
            }
            frontier = next_frontier;
        }

        per_shard_sets
            .into_iter()
            .map(|set| {
                let mut v: Vec<u32> = set.into_iter().collect();
                v.sort_unstable();
                v
            })
            .collect()
    }

    /// Flushes visit only the neighborhood of new relations. A major merge
    /// after a deletion also regenerates conclusions previously blocked by
    /// a directly stated fact, starting from all surviving base premises.
    fn compile_delta_shard_bytes<T: Tokenizer>(
        &self,
        tokenizer: &T,
        opts: &BuildOptions,
        replay: RelationReplay,
    ) -> io::Result<Vec<u8>> {
        let per_shard_rel = if replay != RelationReplay::Neighborhood {
            self.shards
                .iter()
                .map(|sh| {
                    sh.bpack
                        .all_live_relation_premise_dense_ids(Some(&sh.tombstone))
                })
                .collect()
        } else {
            let mut seed_hashes = Vec::new();
            for f in self.delta_store.active_facts() {
                if let Some(ref rel) = f.relation {
                    seed_hashes.push(fnv1a(rel.subject.to_lowercase().as_bytes()));
                    seed_hashes.push(fnv1a(rel.object.to_lowercase().as_bytes()));
                }
            }
            if seed_hashes.is_empty() {
                Vec::new()
            } else {
                self.collect_multi_shard_relation_neighborhood(
                    &seed_hashes,
                    usize::from(crate::derive::MAX_DERIVATION_DEPTH),
                )
            }
        };
        let explicit = self.explicit_build_options();
        let delta = (replay != RelationReplay::MappedOnly).then_some(&self.delta_store);
        if delta.is_some() && per_shard_rel.iter().all(Vec::is_empty) {
            return compile_with_pinned_facets(
                &self.delta_store,
                &self.delta_index,
                tokenizer,
                opts,
                &explicit,
            );
        }

        let fallback_day = today_day();
        let mut by_pack_day: BTreeMap<(Day, String), Vec<RawFact>> = BTreeMap::new();
        for (s_idx, dense_list) in per_shard_rel.iter().enumerate() {
            let bp = &self.shards[s_idx].bpack;
            let bit_to_pack: HashMap<u8, String> = bp.facet_names().iter().cloned().collect();
            for &d in dense_list {
                let Some(meta) = bp.fact_meta_v2(d) else {
                    continue;
                };
                let toks = bp.fact_tokens(d);
                let text = tokenizer.decode(&toks);
                let title = bp.fact_title(d).map(str::to_string);
                let pack = bp
                    .fact_pack_name(d)
                    .map(str::to_string)
                    .unwrap_or_else(|| first_pack_name(meta.facet_mask, &bit_to_pack));
                let rec_day = bp.fact_recorded_day(d).unwrap_or(fallback_day);
                let span = bp.fact_span(d).unwrap_or((0, 0));
                by_pack_day
                    .entry((rec_day, pack))
                    .or_default()
                    .push(RawFact {
                        source_span: span,
                        statement: text,
                        aliases: Vec::new(),
                        title,
                    });
            }
        }
        for f in delta.into_iter().flat_map(Store::active_facts) {
            if !f.derived_from.is_empty() || f.relation.is_none() {
                continue;
            }
            let text = tokenizer.decode(&f.block.tokens);
            by_pack_day
                .entry((f.recorded_at, f.source.pack.clone()))
                .or_default()
                .push(RawFact {
                    source_span: f.source.span,
                    statement: text,
                    aliases: Vec::new(),
                    title: f.source.title.clone(),
                });
        }

        let mut rel_store = Store::new();
        let mut rel_index = Index::new();
        for ((rec_day, pack), raws) in &by_pack_day {
            ingest_raw_facts(
                &mut rel_store,
                &mut rel_index,
                tokenizer,
                raws,
                pack,
                *rec_day,
            );
        }

        let mut delta_merge_store = Store::new();
        let mut delta_merge_index = Index::new();
        for f in delta.into_iter().flat_map(Store::all_facts) {
            delta_merge_index.add(f);
            delta_merge_store.insert(f.clone());
        }
        for df in rel_store.active_facts() {
            if !df.derived_from.is_empty() && delta_merge_store.get(df.id).is_none() {
                delta_merge_index.add(df);
                delta_merge_store.insert(df.clone());
            }
        }
        compile_with_pinned_facets(
            &delta_merge_store,
            &delta_merge_index,
            tokenizer,
            opts,
            &explicit,
        )
    }

    fn persist_manifest_locked(&mut self, anchor_path: &Path) -> io::Result<()> {
        let mpath = manifest_path_for(anchor_path);
        let existing = mpath.try_exists()?;
        if existing {
            BmanifestV3::load_from_path(&mpath)?;
        }
        let default_bmem = bmem_path_for(anchor_path);
        let dir = anchor_parent_dir(anchor_path);
        let single_default_bmem = self.mem_shards.is_empty()
            || (self.mem_shards.len() == 1
                && self.mem_shards[0].bmem_path.as_deref() == Some(default_bmem.as_path()));

        let has_non_default_tomb = self.shards.first().is_some_and(|sh| {
            let differs_from_primary =
                sh.tombstone_path.as_deref() != self.tombstone_path.as_deref();
            let has_unbacked_dead = sh.tombstone.dead_count() > 0 && self.tombstone_path.is_none();
            (differs_from_primary
                && (sh.tombstone.dead_count() > 0
                    || sh.tombstone_path.as_deref().is_some_and(Path::exists)))
                || has_unbacked_dead
        });

        let has_non_default_trust = self
            .shards
            .iter()
            .any(|sh| sh.trust_tier != TrustTier::L2Verified || sh.origin_domain_bloom != 0);

        if self.shards.len() <= 1
            && single_default_bmem
            && !has_non_default_tomb
            && !has_non_default_trust
        {
            if existing {
                std::fs::remove_file(&mpath)?;
            }
            self.manifest_path = Some(mpath);
            self.last_manifest_sig = None;
            return Ok(());
        }

        let mut entries = Vec::with_capacity(self.shards.len());
        for (idx, sh) in self.shards.iter_mut().enumerate() {
            let bpack_rel = sh
                .bpack_path
                .as_deref()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "missing shard .bpack filename")
                })?
                .to_string();

            let btomb_rel = if let Some(ref tp) = sh.tombstone_path {
                if anchor_parent_dir(tp) == dir {
                    tp.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string()
                } else {
                    let fallback_rel = shard_btomb_rel(anchor_path, sh.shard_id)?;
                    if sh.tombstone.dead_count() > 0 {
                        sh.tombstone.save_to_path(&dir.join(&fallback_rel))?;
                    }
                    fallback_rel
                }
            } else if idx == 0 && sh.tombstone.dead_count() == 0 {
                String::new()
            } else {
                let rel = shard_btomb_rel(anchor_path, sh.shard_id)?;
                let tp = dir.join(&rel);
                if sh.tombstone.dead_count() > 0 {
                    sh.tombstone.save_to_path(&tp)?;
                }
                sh.tombstone_path = Some(tp);
                rel
            };

            // Every named bitmap must be readable by a read-only snapshot,
            // including a new shard with no deletions yet.
            if !btomb_rel.is_empty() && !regular_sidecar(&dir.join(&btomb_rel))? {
                sh.tombstone.save_to_path(&dir.join(&btomb_rel))?;
            }
            entries.push(BmanifestV3Entry {
                shard_id: sh.shard_id,
                level: sh.level,
                trust_tier: sh.trust_tier,
                origin_domain_bloom: sh.origin_domain_bloom,
                bpack_rel,
                btomb_rel,
            });
        }

        let mut mem_entries = Vec::with_capacity(self.mem_shards.len());
        for ms in &self.mem_shards {
            let bmem_rel = ms
                .bmem_path
                .as_deref()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "missing shard .bmem filename")
                })?
                .to_string();
            mem_entries.push(BmemManifestEntry {
                mem_shard_id: ms.mem_shard_id,
                level: ms.level,
                bmem_rel,
            });
        }

        self.manifest_generation = self.manifest_generation.saturating_add(1);
        let manifest = BmanifestV3 {
            generation: self.manifest_generation,
            next_shard_id: self.next_shard_id,
            entries,
            next_mem_shard_id: self.next_mem_shard_id,
            mem_entries,
        };
        manifest.save_atomic(&mpath)?;
        self.manifest_path = Some(mpath);
        Ok(())
    }

    /// Flush live `L0` conversational turns (`self.memory`) into an immutable `mmap`-backed `L1`
    /// `.bmem` v3 shard without rewriting large `L2` `.bmem` base shards, running logarithmic
    /// Size-Tiered Merge in binary space and removing all flushed turns from `.bwal`.
    pub fn flush_memory_shard<T: Tokenizer>(&mut self, tokenizer: &T) -> io::Result<OverlayStats> {
        if self.pending_compaction.is_some() {
            let _ = self.finish_compaction()?;
        }
        let Some(anchor) = self.bpack_path.clone() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot flush_memory_shard on an in-memory engine without bpack_path",
            ));
        };
        let _lock = StoreLockGuard::acquire(Some(&anchor))?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        self.flush_memory_to_lsm_locked(tokenizer, &anchor)
    }

    fn flush_memory_to_lsm_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        anchor_path: &Path,
    ) -> io::Result<OverlayStats> {
        let retired_mem = self.append_live_memory_to_lsm_shards_locked(tokenizer, anchor_path)?;
        self.persist_manifest_locked(anchor_path)?;
        for rf in retired_mem {
            let _ = std::fs::remove_file(rf);
        }
        if let Some(ref wp) = self.wal_path {
            let unpersisted_tombs = self.unpersisted_shard_tombstone_ids();
            checkpoint_wal(
                wp,
                &self.memory_turn_log,
                &self.delta_upsert_log,
                &unpersisted_tombs,
                &[],
            )?;
        }
        self.refresh_disk_signatures();
        Ok(self.stats())
    }

    fn append_live_memory_to_lsm_shards_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        anchor_path: &Path,
    ) -> io::Result<Vec<PathBuf>> {
        if self.memory.is_empty() {
            return Ok(Vec::new());
        }
        let dir = anchor_parent_dir(anchor_path);
        let bmem_bytes = self.memory.to_bytes_with_tokenizer(tokenizer);
        let msid = self.next_mem_shard_id;
        self.next_mem_shard_id = self.next_mem_shard_id.saturating_add(1);
        let m_rel = mem_shard_rel(anchor_path, msid)?;
        let m_path = dir.join(&m_rel);
        write_bytes_atomic(&m_path, &bmem_bytes, "mflush")?;
        let mapped = std::sync::Arc::new(MappedMemoryPack::open(&m_path)?);
        self.mem_shards.push(OverlayMemoryShard {
            mem_shard_id: msid,
            level: 1,
            bmem: mapped,
            bmem_path: Some(m_path),
            last_bmem_sig: None,
        });

        let saved_lex = self.memory.lexicon_clone();
        self.memory = MemoryIndex::new();
        self.memory.set_lexicon(saved_lex);
        self.memory_turn_log.clear();

        self.maybe_merge_tiered_mem_shards_locked(tokenizer, anchor_path)
    }

    /// Cascading logarithmic Size-Tiered Merge for `.bmem` v3 shards (`0` re-stemming, `0` BPE
    /// re-encoding): whenever `>= tier_merge_fanout` trailing `.bmem` shards share the same `level`,
    /// merges them (and any preceding shard satisfying `prev.num_turns() <= combined_turns * size_tier_ratio`)
    /// into the next tier while leaving large `L2` `<stem>.bmem` base shards untouched.
    fn maybe_merge_tiered_mem_shards_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        anchor_path: &Path,
    ) -> io::Result<Vec<PathBuf>> {
        let fanout = self.lsm_config.tier_merge_fanout.max(2);
        let ratio = self.lsm_config.size_tier_ratio.max(1);
        let dir = anchor_parent_dir(anchor_path);
        let default_bmem = bmem_path_for(anchor_path);
        let mut retired_files: Vec<PathBuf> = Vec::new();

        loop {
            if self.mem_shards.len() < fanout {
                break;
            }
            let tail_level = self.mem_shards.last().unwrap().level;
            let mut run_start = self.mem_shards.len() - 1;
            while run_start > 0 && self.mem_shards[run_start - 1].level == tail_level {
                run_start -= 1;
            }
            let run_len = self.mem_shards.len() - run_start;
            if run_len < fanout {
                break;
            }

            let mut merge_start = run_start;
            let mut combined_turns: usize = self.mem_shards[merge_start..]
                .iter()
                .map(OverlayMemoryShard::num_turns)
                .sum();

            while merge_start > 0 {
                let prev_turns = self.mem_shards[merge_start - 1].num_turns();
                if prev_turns <= combined_turns.saturating_mul(ratio) {
                    combined_turns = combined_turns.saturating_add(prev_turns);
                    merge_start -= 1;
                } else {
                    break;
                }
            }

            let promoted_level = tail_level.saturating_add(1).max(2);
            let merged_bytes = {
                let refs: Vec<&MappedMemoryPack> = self.mem_shards[merge_start..]
                    .iter()
                    .map(|m| m.bmem.as_ref())
                    .collect();
                merge_bmem_shards(&refs, Some(tokenizer))?
            };

            let (target_msid, target_path) = if merge_start == 0 {
                (0u64, default_bmem.clone())
            } else {
                let msid = self.next_mem_shard_id;
                self.next_mem_shard_id = self.next_mem_shard_id.saturating_add(1);
                (msid, dir.join(mem_shard_rel(anchor_path, msid)?))
            };
            write_bytes_atomic(&target_path, &merged_bytes, "mtier")?;
            let mapped = std::sync::Arc::new(MappedMemoryPack::open(&target_path)?);

            for old_ms in self.mem_shards.drain(merge_start..) {
                if let Some(mp) = old_ms.bmem_path {
                    if mp != target_path {
                        retired_files.push(mp);
                    }
                }
            }
            self.mem_shards.push(OverlayMemoryShard {
                mem_shard_id: target_msid,
                level: promoted_level,
                bmem: mapped,
                bmem_path: Some(target_path),
                last_bmem_sig: None,
            });
        }

        Ok(retired_files)
    }

    /// Flush live `L0` `delta_store` (and any pending `L0` conversational turns) into immutable `L1`
    /// `.bpack` / `.bmem` v3 shards + `.bmanifest` without rewriting large `L2` base shards, shrinking
    /// `.bwal` to its 8-byte header.
    pub fn flush_delta_shard<T: Tokenizer>(&mut self, tokenizer: &T) -> io::Result<OverlayStats> {
        if self.pending_compaction.is_some() {
            let _ = self.finish_compaction()?;
        }
        let Some(anchor) = self.bpack_path.clone() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot flush_delta_shard on an in-memory engine without bpack_path",
            ));
        };
        let _lock = StoreLockGuard::acquire(Some(&anchor))?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        self.flush_delta_to_lsm_locked(tokenizer, &anchor)
    }

    fn flush_delta_to_lsm_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        anchor_path: &Path,
    ) -> io::Result<OverlayStats> {
        let anchor_changed = self.bpack_path.as_deref() != Some(anchor_path);
        let _new_anchor_lock = if anchor_changed {
            if let Some(parent) = anchor_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            Some(StoreLockGuard::acquire(Some(anchor_path))?)
        } else {
            None
        };
        if anchor_changed {
            let opts = self.explicit_build_options();
            if self.shards.len() == 1 && self.shards[0].tombstone.dead_count() == 0 {
                if let Some(ref src_bp) = self.shards[0].bpack_path {
                    if src_bp.exists() && src_bp != anchor_path {
                        let tmp = PathBuf::from(format!(
                            "{}.migrate.{}.tmp",
                            anchor_path.display(),
                            std::process::id()
                        ));
                        std::fs::copy(src_bp, &tmp)?;
                        std::fs::rename(&tmp, anchor_path)?;
                    }
                } else {
                    merge_bpacks_with_tokenizer(
                        &[(&self.shards[0].bpack, None)],
                        anchor_path,
                        Some(tokenizer),
                        &opts,
                    )?;
                }
            } else {
                let inputs: Vec<(&Bpack, Option<&Tombstone>)> = self
                    .shards
                    .iter()
                    .map(|s| (s.bpack.as_ref(), Some(s.visible_tombstone())))
                    .collect();
                let tmp = PathBuf::from(format!(
                    "{}.migrate.{}.tmp",
                    anchor_path.display(),
                    std::process::id()
                ));
                merge_bpacks_with_tokenizer(&inputs, &tmp, Some(tokenizer), &opts)?;
                std::fs::rename(&tmp, anchor_path)?;
            }

            if !self.mem_shards.is_empty() {
                let refs: Vec<&MappedMemoryPack> =
                    self.mem_shards.iter().map(|m| m.bmem.as_ref()).collect();
                let mbytes = merge_bmem_shards(&refs, Some(tokenizer))?;
                let target_bmem = bmem_path_for(anchor_path);
                write_bytes_atomic(&target_bmem, &mbytes, "mmigrate")?;
                let mapped = std::sync::Arc::new(MappedMemoryPack::open(&target_bmem)?);
                self.mem_shards = vec![OverlayMemoryShard {
                    mem_shard_id: 0,
                    level: 2,
                    bmem: mapped,
                    bmem_path: Some(target_bmem.clone()),
                    last_bmem_sig: file_signature(&target_bmem),
                }];
            }

            let reopened = std::sync::Arc::new(Bpack::open(anchor_path)?);
            let nfacts = reopened.num_facts();
            let clean_tomb = Tombstone::new(nfacts);
            let new_tomb_path = if self.tombstone_path.is_some() {
                let tp = anchor_path.with_extension("btomb");
                clean_tomb.save_to_path(&tp)?;
                Some(tp)
            } else {
                None
            };
            let (migrated_tier, migrated_bloom) = merged_shard_trust_and_bloom(&self.shards, false);
            self.tombstone_path = new_tomb_path.clone();
            self.shards = vec![OverlayShard {
                shard_id: 0,
                level: 2,
                trust_tier: migrated_tier,
                origin_domain_bloom: migrated_bloom,
                bpack: reopened,
                bpack_path: Some(anchor_path.to_path_buf()),
                tombstone: clean_tomb,
                tombstone_path: new_tomb_path.clone(),
                last_bpack_sig: file_signature(anchor_path),
                last_tomb_sig: new_tomb_path.as_deref().and_then(file_signature),
                visibility: None,
                phonetic_index: std::sync::OnceLock::new(),
            }];
            self.bpack_path = Some(anchor_path.to_path_buf());
            self.manifest_path = Some(manifest_path_for(anchor_path));
            self.manifest_generation = 0;
            self.next_shard_id = 1;
            self.next_mem_shard_id = 1;
        }

        let mut retired_files: Vec<PathBuf> = Vec::new();
        if !self.delta_store.is_empty() {
            let opts = self.unified_build_options();
            let l1_bytes =
                self.compile_delta_shard_bytes(tokenizer, &opts, RelationReplay::Neighborhood)?;
            let dir = anchor_parent_dir(anchor_path);
            let sid = self.next_shard_id;
            self.next_shard_id = self.next_shard_id.saturating_add(1);

            let bpack_rel = shard_bpack_rel(anchor_path, sid)?;
            let btomb_rel = shard_btomb_rel(anchor_path, sid)?;
            let s_bp = dir.join(&bpack_rel);
            let s_tp = dir.join(&btomb_rel);
            write_bytes_atomic(&s_bp, &l1_bytes, "flush")?;
            let new_bpack = std::sync::Arc::new(Bpack::open(&s_bp)?);

            let mut dirty_shards = vec![false; self.shards.len()];
            for d in 0..new_bpack.num_facts() {
                if let Some(meta) = new_bpack.fact_meta_v2(d) {
                    for (s_idx, sh) in self.shards.iter_mut().enumerate() {
                        if evaluate_biba_write(LOCAL_WRITE_TIER, sh.trust_tier)
                            != BibaResolution::Supersede
                        {
                            continue;
                        }
                        if let Some(old_d) = find_bpack_dense_id(&sh.bpack, meta.fact_id_hash) {
                            if !sh.tombstone.is_dead(old_d) {
                                sh.tombstone.mark_dead(old_d);
                                dirty_shards[s_idx] = true;
                            }
                        }
                    }
                }
            }
            for (s_idx, &dirty) in dirty_shards.iter().enumerate() {
                if dirty {
                    let sh = &mut self.shards[s_idx];
                    if sh.tombstone_path.is_none() {
                        let rel = shard_btomb_rel(anchor_path, sh.shard_id)?;
                        sh.tombstone_path = Some(dir.join(rel));
                    }
                    if let Some(ref tp) = sh.tombstone_path {
                        sh.tombstone.save_to_path(tp)?;
                    }
                }
            }

            let n_new = new_bpack.num_facts();
            self.shards.push(OverlayShard {
                shard_id: sid,
                level: 1,
                trust_tier: LOCAL_WRITE_TIER,
                origin_domain_bloom: 0,
                bpack: new_bpack,
                bpack_path: Some(s_bp),
                tombstone: Tombstone::new(n_new),
                tombstone_path: Some(s_tp),
                last_bpack_sig: None,
                last_tomb_sig: None,
                visibility: None,
                phonetic_index: std::sync::OnceLock::new(),
            });

            self.refresh_support(Some(tokenizer));
            retired_files.extend(self.maybe_merge_tiered_shards_locked(
                tokenizer,
                anchor_path,
                &opts,
            )?);
            self.delta_store = Store::new();
            self.delta_index = Index::new();
            self.delta_upsert_log.clear();
        }

        retired_files.extend(self.append_live_memory_to_lsm_shards_locked(tokenizer, anchor_path)?);
        self.persist_manifest_locked(anchor_path)?;
        for old_file in retired_files {
            let _ = std::fs::remove_file(old_file);
        }

        if let Some(ref wp) = self.wal_path {
            let unpersisted_tombs = self.unpersisted_shard_tombstone_ids();
            checkpoint_wal(wp, &self.memory_turn_log, &[], &unpersisted_tombs, &[])?;
        }
        self.refresh_disk_signatures();
        Ok(self.stats())
    }

    /// Cascading logarithmic Size-Tiered Merge: whenever `>= tier_merge_fanout` trailing shards
    /// share the same `level`, merges them (and any preceding shard satisfying
    /// `prev.live_facts() <= combined_live * size_tier_ratio`) into the next LSM level via
    /// zero-retokenize K-way binary streaming merge, leaving large `L2` base shards untouched.
    fn maybe_merge_tiered_shards_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        anchor_path: &Path,
        opts: &BuildOptions,
    ) -> io::Result<Vec<PathBuf>> {
        let fanout = self.lsm_config.tier_merge_fanout.max(2);
        let ratio = self.lsm_config.size_tier_ratio.max(1);
        let max_shard_facts = self.lsm_config.max_shard_facts.max(1);
        const MAX_TIER_MERGE_ITERS: usize = 256;
        let dir = anchor_parent_dir(anchor_path);
        let mut retired_files: Vec<PathBuf> = Vec::new();

        for _ in 0..MAX_TIER_MERGE_ITERS {
            if self.shards.len() <= 1 {
                break;
            }
            let prev_shard_count = self.shards.len();
            let tail_last = self.shards.last().unwrap();
            let tail_level = tail_last.level;
            let tail_tier = tail_last.trust_tier;
            let mut run_start = self.shards.len() - 1;
            while run_start > 1
                && self.shards[run_start - 1].level == tail_level
                && self.shards[run_start - 1].trust_tier == tail_tier
            {
                run_start -= 1;
            }
            let run_len = self.shards.len() - run_start;
            if run_len < fanout {
                break;
            }

            let mut merge_start = run_start;
            let mut combined_live: usize = self.shards[merge_start..]
                .iter()
                .map(OverlayShard::live_facts)
                .sum();

            while merge_start > 0 {
                if self.shards[merge_start - 1].trust_tier != tail_tier {
                    break;
                }
                let prev_live = self.shards[merge_start - 1].live_facts();
                if prev_live <= combined_live.saturating_mul(ratio) {
                    combined_live = combined_live.saturating_add(prev_live);
                    merge_start -= 1;
                } else {
                    break;
                }
            }

            // A relation tombstone may mask conclusions in any older shard.
            // Retire that evidence only when all shards can be rewritten
            // together, without mixing trust tiers.
            let mut regenerated = None;
            if let Some(last_dead) = self.shards[merge_start..]
                .iter()
                .rposition(|s| s.bpack.has_dead_relation_edge(&s.tombstone))
            {
                if self.shards[..merge_start]
                    .iter()
                    .all(|s| s.trust_tier == tail_tier)
                {
                    merge_start = 0;
                    let bytes = self.compile_delta_shard_bytes(
                        tokenizer,
                        opts,
                        RelationReplay::MappedOnly,
                    )?;
                    regenerated = Some(Bpack::from_bytes(bytes)?);
                } else {
                    merge_start += last_dead + 1;
                    if self.shards.len() - merge_start < fanout {
                        break;
                    }
                }
            }

            let merged_bloom = self.shards[merge_start..]
                .iter()
                .fold(0u64, |acc, s| acc | s.origin_domain_bloom);
            let promoted_level = tail_level.saturating_add(1).max(2);
            let partitions = {
                let mut inputs: Vec<(&Bpack, Option<&Tombstone>)> = self.shards[merge_start..]
                    .iter()
                    .map(|s| (s.bpack.as_ref(), Some(s.visible_tombstone())))
                    .collect();
                if let Some(pack) = &regenerated {
                    inputs.push((pack, None));
                }
                merge_with_pinned_facets(
                    &inputs,
                    max_shard_facts,
                    Some(tokenizer),
                    opts,
                    &self.explicit_build_options(),
                )?
            };

            let mut new_shards = Vec::with_capacity(partitions.len());
            for (p_idx, part_bytes) in partitions.into_iter().enumerate() {
                if merge_start == 0 && p_idx == 0 {
                    write_bytes_atomic(anchor_path, &part_bytes, "tier0")?;
                    let bp = std::sync::Arc::new(Bpack::open(anchor_path)?);
                    let nf = bp.num_facts();
                    let tomb = Tombstone::new(nf);
                    if let Some(ref tp) = self.tombstone_path {
                        if tp.exists() {
                            tomb.save_to_path(tp)?;
                        }
                    }
                    new_shards.push(OverlayShard {
                        shard_id: 0,
                        level: promoted_level,
                        trust_tier: tail_tier,
                        origin_domain_bloom: merged_bloom,
                        bpack: bp,
                        bpack_path: Some(anchor_path.to_path_buf()),
                        tombstone: tomb,
                        tombstone_path: self.tombstone_path.clone(),
                        last_bpack_sig: None,
                        last_tomb_sig: None,
                        visibility: None,
                        phonetic_index: std::sync::OnceLock::new(),
                    });
                } else {
                    let sid = self.next_shard_id;
                    self.next_shard_id = self.next_shard_id.saturating_add(1);
                    let s_bp = dir.join(shard_bpack_rel(anchor_path, sid)?);
                    let s_tp = dir.join(shard_btomb_rel(anchor_path, sid)?);
                    write_bytes_atomic(&s_bp, &part_bytes, "tier")?;
                    let bp = std::sync::Arc::new(Bpack::open(&s_bp)?);
                    let nf = bp.num_facts();
                    new_shards.push(OverlayShard {
                        shard_id: sid,
                        level: promoted_level,
                        trust_tier: tail_tier,
                        origin_domain_bloom: merged_bloom,
                        bpack: bp,
                        bpack_path: Some(s_bp),
                        tombstone: Tombstone::new(nf),
                        tombstone_path: Some(s_tp),
                        last_bpack_sig: None,
                        last_tomb_sig: None,
                        visibility: None,
                        phonetic_index: std::sync::OnceLock::new(),
                    });
                }
            }

            for old_sh in self.shards.drain(merge_start..) {
                if let Some(sp) = old_sh.bpack_path {
                    if sp != anchor_path {
                        retired_files.push(sp);
                    }
                }
                if let Some(tp) = old_sh.tombstone_path {
                    if self.tombstone_path.as_deref() != Some(tp.as_path()) {
                        retired_files.push(tp);
                    }
                }
            }
            let new_shard_count = new_shards.len();
            self.shards.extend(new_shards);
            self.refresh_support(Some(tokenizer));

            if (promoted_level == tail_level && new_shard_count >= fanout)
                || self.shards.len() >= prev_shard_count
            {
                break;
            }
        }

        Ok(retired_files)
    }

    /// Prepare an $O(S)$-shard-snapshot major compaction plan across all `.bpack` shards + `delta_store`
    /// (`0` BPE decodes on `.bpack` v2 facts, preserving 64-bit `.bsrc` spans and `AliasCsr`),
    /// running localized multi-shard `TAG_RELATION_CSR` derivation/retraction strictly when relation edges changed.
    #[allow(clippy::type_complexity)]
    fn prepare_zero_retokenize_compaction<T: Tokenizer>(
        &self,
        tokenizer: &T,
    ) -> io::Result<(
        Vec<(std::sync::Arc<Bpack>, Tombstone)>,
        Option<Bpack>,
        BuildOptions,
        HashSet<FactId>,
    )> {
        let shard_snaps = self
            .shards
            .iter()
            .map(|sh| (sh.bpack.clone(), sh.visible_tombstone().clone()))
            .collect();
        // Flush pins the current bit layout. A full compaction can instead
        // rebuild automatic source bits from the surviving merge winners.
        // Keep user facets with no source rows and custom bit assignments.
        let opts = self.explicit_build_options();
        let frozen_delta_ids = self.delta_store.all_facts().map(|fact| fact.id).collect();
        let delta_bpack = if self.delta_store.is_empty() && !self.has_dead_relations {
            None
        } else {
            let bytes = self.compile_delta_shard_bytes(
                tokenizer,
                &opts,
                if self.has_dead_relations {
                    RelationReplay::All
                } else {
                    RelationReplay::Neighborhood
                },
            )?;
            let pack = Bpack::from_bytes(bytes)?;
            (pack.num_facts() != 0).then_some(pack)
        };
        Ok((shard_snaps, delta_bpack, opts, frozen_delta_ids))
    }

    /// Major `L2` consolidation: merges all `.bpack` shards (excluding tombstoned facts) +
    /// `delta_store` into `out_path` via zero-retokenize K-way binary merge, automatically
    /// splitting into size-capped `<= lsm_config.max_shard_facts` `.bpack` v2 partitions +
    /// `.bmanifest` when surviving facts exceed `max_shard_facts`.
    pub fn compact_to_path<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        out_path: &Path,
    ) -> io::Result<OverlayStats> {
        if self.pending_compaction.is_some() {
            let _ = self.finish_compaction()?;
        }
        let _locks = StoreLockGuard::acquire_pair(self.lock_anchor_path(), out_path)?;
        let _ = self.sync_external_changes_locked(tokenizer)?;
        self.compact_to_path_locked(tokenizer, out_path)
    }

    fn compact_to_path_locked<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        out_path: &Path,
    ) -> io::Result<OverlayStats> {
        let (shard_snaps, delta_bpack, opts, _) =
            self.prepare_zero_retokenize_compaction(tokenizer)?;

        let mut inputs: Vec<(&Bpack, Option<&Tombstone>)> = shard_snaps
            .iter()
            .map(|(bp, tb)| (bp.as_ref(), Some(tb)))
            .collect();
        if let Some(ref dbp) = delta_bpack {
            inputs.push((dbp, None));
        }

        let partitions = merge_bpacks_partitioned_with_tokenizer(
            &inputs,
            self.lsm_config.max_shard_facts,
            Some(tokenizer),
            &opts,
        )?;

        let same_anchor = self.bpack_path.as_deref() == Some(out_path);
        let mut retired_files: Vec<PathBuf> = Vec::new();
        if same_anchor {
            for sh in self.shards.iter().skip(1) {
                if let Some(ref sp) = sh.bpack_path {
                    retired_files.push(sp.clone());
                }
                if let Some(ref tp) = sh.tombstone_path {
                    if self.tombstone_path.as_deref() != Some(tp.as_path()) {
                        retired_files.push(tp.clone());
                    }
                }
            }
            for ms in &self.mem_shards {
                if let Some(ref mp) = ms.bmem_path {
                    retired_files.push(mp.clone());
                }
            }
        }
        let (compacted_tier, compacted_bloom) =
            merged_shard_trust_and_bloom(&self.shards, delta_bpack.is_some());
        let target_mpath = manifest_path_for(out_path);
        if target_mpath.try_exists()? {
            let old_m = BmanifestV3::load_from_path(&target_mpath)?;
            let tdir = anchor_parent_dir(out_path);
            for e in old_m.entries.iter().skip(1) {
                retired_files.push(tdir.join(&e.bpack_rel));
                if !e.btomb_rel.is_empty() {
                    retired_files.push(tdir.join(&e.btomb_rel));
                }
            }
            for me in &old_m.mem_entries {
                retired_files.push(tdir.join(&me.bmem_rel));
            }
        }

        let dir = anchor_parent_dir(out_path);
        let mut new_shards = Vec::with_capacity(partitions.len());
        let mut keep_paths: HashSet<PathBuf> = HashSet::new();
        keep_paths.insert(out_path.to_path_buf());
        if let Some(ref tp) = self.tombstone_path {
            keep_paths.insert(tp.clone());
        }

        for (p_idx, part_bytes) in partitions.into_iter().enumerate() {
            if p_idx == 0 {
                write_bytes_atomic(out_path, &part_bytes, "compact")?;
                let bp = std::sync::Arc::new(Bpack::open(out_path)?);
                let nf = bp.num_facts();
                let tomb = Tombstone::new(nf);
                if let Some(ref p) = self.tombstone_path {
                    tomb.save_to_path(p)?;
                }
                new_shards.push(OverlayShard {
                    shard_id: 0,
                    level: 2,
                    trust_tier: compacted_tier,
                    origin_domain_bloom: compacted_bloom,
                    bpack: bp,
                    bpack_path: Some(out_path.to_path_buf()),
                    tombstone: tomb,
                    tombstone_path: self.tombstone_path.clone(),
                    last_bpack_sig: None,
                    last_tomb_sig: None,
                    visibility: None,
                    phonetic_index: std::sync::OnceLock::new(),
                });
            } else {
                let sid = self.next_shard_id;
                self.next_shard_id = self.next_shard_id.saturating_add(1);
                let s_bp = dir.join(shard_bpack_rel(out_path, sid)?);
                let s_tp = dir.join(shard_btomb_rel(out_path, sid)?);
                write_bytes_atomic(&s_bp, &part_bytes, "compact")?;
                keep_paths.insert(s_bp.clone());
                keep_paths.insert(s_tp.clone());
                let bp = std::sync::Arc::new(Bpack::open(&s_bp)?);
                let nf = bp.num_facts();
                new_shards.push(OverlayShard {
                    shard_id: sid,
                    level: 2,
                    trust_tier: compacted_tier,
                    origin_domain_bloom: compacted_bloom,
                    bpack: bp,
                    bpack_path: Some(s_bp),
                    tombstone: Tombstone::new(nf),
                    tombstone_path: Some(s_tp),
                    last_bpack_sig: None,
                    last_tomb_sig: None,
                    visibility: None,
                    phonetic_index: std::sync::OnceLock::new(),
                });
            }
        }

        // Consolidate all `.bmem` shards + live `L0` memory turns into `<out_stem>.bmem` v3 (`mmap`),
        // permanently removing compacted turns from `.bwal`!
        let target_bmem = bmem_path_for(out_path);
        if self.total_memory_turns() > 0 {
            let live_bmem = if self.memory.is_empty() {
                None
            } else {
                Some(MappedMemoryPack::from_bytes(
                    self.memory.to_bytes_with_tokenizer(tokenizer),
                )?)
            };
            let mut mrefs: Vec<&MappedMemoryPack> =
                self.mem_shards.iter().map(|m| m.bmem.as_ref()).collect();
            if let Some(ref lb) = live_bmem {
                mrefs.push(lb);
            }
            let merged_bmem = merge_bmem_shards(&mrefs, Some(tokenizer))?;
            write_bytes_atomic(&target_bmem, &merged_bmem, "mcompact")?;
            keep_paths.insert(target_bmem.clone());
            let mapped = std::sync::Arc::new(MappedMemoryPack::open(&target_bmem)?);
            self.mem_shards = vec![OverlayMemoryShard {
                mem_shard_id: 0,
                level: 2,
                bmem: mapped,
                bmem_path: Some(target_bmem),
                last_bmem_sig: None,
            }];
            let saved_lex = self.memory.lexicon_clone();
            self.memory = MemoryIndex::new();
            self.memory.set_lexicon(saved_lex);
            self.memory_turn_log.clear();
        } else {
            self.mem_shards.clear();
        }

        self.shards = new_shards;
        self.has_dead_relations = false;
        self.bpack_path = Some(out_path.to_path_buf());
        self.persist_manifest_locked(out_path)?;
        for rf in retired_files {
            if !keep_paths.contains(&rf) {
                let _ = std::fs::remove_file(rf);
            }
        }

        self.delta_store = Store::new();
        self.delta_index = Index::new();
        self.delta_upsert_log.clear();
        if let Some(wp) = &self.wal_path {
            checkpoint_wal(wp, &self.memory_turn_log, &[], &[], &[])?;
        }
        self.refresh_disk_signatures();

        Ok(self.stats())
    }
}
fn contains_subseq(haystack: &[TokenId], needle: &[TokenId]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn first_pack_name(facet_mask: u64, bit_to_pack: &HashMap<u8, String>) -> String {
    if facet_mask != 0 {
        let bit = facet_mask.trailing_zeros() as u8;
        if let Some(name) = bit_to_pack.get(&bit) {
            return name.clone();
        }
    }
    "default".to_string()
}

fn truncate_wal_to(path: &Path, consumed: u64) -> io::Result<()> {
    let f = OpenOptions::new().write(true).open(path)?;
    f.set_len(consumed)?;
    f.sync_data()?;
    Ok(())
}

fn append_wal_record(path: &Path, tag: u8, payload: &[u8]) -> io::Result<u64> {
    let needs_header = !path.exists()
        || std::fs::metadata(path)
            .map(|m| m.len() == 0)
            .unwrap_or(true);
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    if needs_header {
        f.write_all(&BWAL_MAGIC)?;
    }
    let mut rec = Vec::with_capacity(13 + payload.len());
    encode_wal_record_into(&mut rec, tag, payload);
    f.write_all(&rec)?;
    f.sync_data()?;
    Ok(rec.len() as u64)
}

fn encode_wal_record_into(out: &mut Vec<u8>, tag: u8, payload: &[u8]) {
    let mut check = Vec::with_capacity(1 + payload.len());
    check.push(tag);
    check.extend_from_slice(payload);
    let crc = fnv1a(&check);

    out.push(tag);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    out.extend_from_slice(&crc.to_le_bytes());
}

fn build_upsert_wal_frame(u: &WalUpsertEntry) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&u.day.to_le_bytes());
    write_str(&mut payload, &u.pack);
    match &u.title {
        Some(t) => {
            payload.push(1);
            write_str(&mut payload, t);
        }
        None => payload.push(0),
    }
    write_str(&mut payload, &u.text);
    if !u.aliases.is_empty() {
        payload.extend_from_slice(&(u.aliases.len() as u32).to_le_bytes());
        for (s, a) in &u.aliases {
            write_str(&mut payload, s);
            write_str(&mut payload, a);
        }
    }
    let mut frame = Vec::new();
    encode_wal_record_into(&mut frame, WAL_TAG_UPSERT, &payload);
    frame
}

fn build_turn_wal_frame(t: &WalTurnEntry) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&t.day.to_le_bytes());
    write_str(&mut payload, &t.session_id);
    write_str(&mut payload, &t.turn_id);
    write_str(&mut payload, &t.text);
    let mut frame = Vec::new();
    encode_wal_record_into(&mut frame, WAL_TAG_MEMORY_TURN, &payload);
    frame
}

fn build_tombstone_wal_frame(fid: FactId) -> Vec<u8> {
    let mut frame = Vec::new();
    encode_wal_record_into(&mut frame, WAL_TAG_TOMBSTONE, &fid.to_le_bytes());
    frame
}

fn checkpoint_wal(
    path: &Path,
    turns: &[WalTurnEntry],
    surviving_upserts: &[WalUpsertEntry],
    surviving_tombstones: &[FactId],
    raw_tail: &[u8],
) -> io::Result<()> {
    let mut buf = Vec::with_capacity(
        8 + turns.len() * 64
            + surviving_upserts.len() * 64
            + surviving_tombstones.len() * 24
            + raw_tail.len(),
    );
    buf.extend_from_slice(&BWAL_MAGIC);

    for &fid in surviving_tombstones {
        buf.extend_from_slice(&build_tombstone_wal_frame(fid));
    }
    for u in surviving_upserts {
        buf.extend_from_slice(&build_upsert_wal_frame(u));
    }
    for t in turns {
        buf.extend_from_slice(&build_turn_wal_frame(t));
    }
    buf.extend_from_slice(raw_tail);

    crate::bpack::write_atomic_bytes(path, &buf)
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn append_wal_upsert(
    path: &Path,
    day: Day,
    pack: &str,
    title: Option<&str>,
    text: &str,
    aliases: &[(String, String)],
) -> io::Result<u64> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&day.to_le_bytes());
    write_str(&mut buf, pack);
    match title {
        Some(t) => {
            buf.push(1);
            write_str(&mut buf, t);
        }
        None => buf.push(0),
    }
    write_str(&mut buf, text);
    if !aliases.is_empty() {
        buf.extend_from_slice(&(aliases.len() as u32).to_le_bytes());
        for (s, a) in aliases {
            write_str(&mut buf, s);
            write_str(&mut buf, a);
        }
    }
    append_wal_record(path, WAL_TAG_UPSERT, &buf)
}

fn append_wal_tombstone(path: &Path, fact_id: FactId) -> io::Result<u64> {
    append_wal_record(path, WAL_TAG_TOMBSTONE, &fact_id.to_le_bytes())
}

fn append_wal_memory_turn(
    path: &Path,
    day: Day,
    session_id: &str,
    turn_id: &str,
    text: &str,
) -> io::Result<u64> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&day.to_le_bytes());
    write_str(&mut buf, session_id);
    write_str(&mut buf, turn_id);
    write_str(&mut buf, text);
    append_wal_record(path, WAL_TAG_MEMORY_TURN, &buf)
}

fn read_u8(buf: &[u8], pos: &mut usize) -> Option<u8> {
    let v = *buf.get(*pos)?;
    *pos += 1;
    Some(v)
}

fn read_u32(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    Some(u32::from_le_bytes(sl.try_into().ok()?))
}

fn read_i64(buf: &[u8], pos: &mut usize) -> Option<i64> {
    let end = pos.checked_add(8)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    Some(i64::from_le_bytes(sl.try_into().ok()?))
}

fn read_u64(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    Some(u64::from_le_bytes(sl.try_into().ok()?))
}

fn read_str(buf: &[u8], pos: &mut usize) -> Option<String> {
    let len = read_u32(buf, pos)? as usize;
    let end = pos.checked_add(len)?;
    let sl = buf.get(*pos..end)?;
    *pos = end;
    String::from_utf8(sl.to_vec()).ok()
}

impl OverlayEngine {
    // ========================================================================
    // U2: Async Double-Buffer Compaction (zero foreground stall)
    // ========================================================================

    /// Returns `true` if a background compaction thread is currently in flight.
    pub fn is_compacting(&self) -> bool {
        self.pending_compaction.is_some()
    }

    /// Snapshot all live `.bpack` shards, `.bmem` shards, `delta_store`, and `memory` in $O(S)$
    /// and launch a background `std::thread` that writes the compacted `.bpack` (or partitioned
    /// `.bpack` v2 shards + staged `.bmem`) to unique temporary files. The atomic renames into
    /// `out_path`/shard paths, `.bmanifest` update, `.btomb`/`.bwal` checkpointing, and retired
    /// shard cleanup run under `StoreLockGuard` inside [`Self::poll_compaction`] /
    /// [`Self::wait_compaction`], preventing split-brain `.bpack`/`.btomb` windows or sibling WAL loss.
    /// Returns `Ok(false)` if a compaction is already in flight.
    pub fn start_async_compaction<T: Tokenizer + Send + Sync + 'static>(
        &mut self,
        tokenizer: std::sync::Arc<T>,
        out_path: PathBuf,
    ) -> io::Result<bool> {
        if self.pending_compaction.is_some() {
            return Ok(false);
        }

        let _locks = StoreLockGuard::acquire_pair(self.lock_anchor_path(), &out_path)?;
        let _ = self.sync_external_changes_locked(tokenizer.as_ref())?;

        let (shard_snaps, delta_bpack, opts, frozen_delta_ids) =
            self.prepare_zero_retokenize_compaction(tokenizer.as_ref())?;
        let mem_shard_snaps: Vec<std::sync::Arc<MappedMemoryPack>> = self
            .mem_shards
            .iter()
            .map(|m| std::sync::Arc::clone(&m.bmem))
            .collect();
        let frozen_turn_count = self.memory_turn_log.len();
        let frozen_live_bmem = if self.memory.is_empty() {
            None
        } else {
            Some(MappedMemoryPack::from_bytes(
                self.memory.to_bytes_with_tokenizer(tokenizer.as_ref()),
            )?)
        };

        let (compacted_tier, compacted_bloom) =
            merged_shard_trust_and_bloom(&self.shards, delta_bpack.is_some());
        let max_shard_facts = self.lsm_config.max_shard_facts;
        let mut next_sid = self.next_shard_id;
        let next_msid = self.next_mem_shard_id.max(1);
        let next_gen = self.manifest_generation.saturating_add(1);
        let primary_tp = self.tombstone_path.clone();

        let mut retired_shard_files = Vec::new();
        if self.bpack_path.as_deref() == Some(out_path.as_path()) {
            for sh in self.shards.iter().skip(1) {
                if let Some(ref sp) = sh.bpack_path {
                    retired_shard_files.push(sp.clone());
                }
                if let Some(ref tp) = sh.tombstone_path {
                    if self.tombstone_path.as_deref() != Some(tp.as_path()) {
                        retired_shard_files.push(tp.clone());
                    }
                }
            }
            for ms in &self.mem_shards {
                if let Some(ref mp) = ms.bmem_path {
                    retired_shard_files.push(mp.clone());
                }
            }
        }
        let target_mpath = manifest_path_for(&out_path);
        if target_mpath.try_exists()? {
            let old_m = BmanifestV3::load_from_path(&target_mpath)?;
            let tdir = anchor_parent_dir(&out_path);
            for e in old_m.entries.iter().skip(1) {
                retired_shard_files.push(tdir.join(&e.bpack_rel));
                if !e.btomb_rel.is_empty() {
                    retired_shard_files.push(tdir.join(&e.btomb_rel));
                }
            }
            for me in &old_m.mem_entries {
                retired_shard_files.push(tdir.join(&me.bmem_rel));
            }
        }

        let mut baseline = CompactionDiskBaseline {
            file_sigs: Vec::new(),
            tomb_sigs: Vec::new(),
            wal_state: self.wal_path.as_ref().map(|wp| {
                let (ino, len) = wal_ino_and_len(wp);
                (wp.clone(), ino, len)
            }),
        };
        if let Some(ref mp) = self.manifest_path {
            CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, mp.clone());
        }
        CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, target_mpath);
        CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, out_path.clone());
        CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, bmem_path_for(&out_path));
        if let Some(ref bp) = self.bpack_path {
            CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, bp.clone());
            CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, bmem_path_for(bp));
        }
        for sh in &self.shards {
            if let Some(ref sp) = sh.bpack_path {
                CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, sp.clone());
            }
            if let Some(ref tp) = sh.tombstone_path {
                CompactionDiskBaseline::push_unique(&mut baseline.tomb_sigs, tp.clone());
            }
        }
        if let Some(ref tp) = self.tombstone_path {
            CompactionDiskBaseline::push_unique(&mut baseline.tomb_sigs, tp.clone());
        }
        for ms in &self.mem_shards {
            if let Some(ref mp) = ms.bmem_path {
                CompactionDiskBaseline::push_unique(&mut baseline.file_sigs, mp.clone());
            }
        }

        let pid = std::process::id();
        static STAGE_SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq0 = STAGE_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let staged_anchor_path =
            PathBuf::from(format!("{}.async.{}.{}.tmp", out_path.display(), pid, seq0));
        let bmem_seq = seq0;

        let replay_tokenizer = tokenizer.clone();
        let handle = std::thread::spawn(move || -> io::Result<AsyncCompactionOutput> {
            let mut created_staged: Vec<PathBuf> = Vec::new();
            let res: io::Result<AsyncCompactionOutput> = (|| {
                let mut inputs: Vec<(&Bpack, Option<&Tombstone>)> = shard_snaps
                    .iter()
                    .map(|(bp, tb)| (bp.as_ref(), Some(tb)))
                    .collect();
                if let Some(ref dbp) = delta_bpack {
                    inputs.push((dbp, None));
                }
                let partitions = merge_bpacks_partitioned_with_tokenizer(
                    &inputs,
                    max_shard_facts,
                    Some(tokenizer.as_ref()),
                    &opts,
                )?;
                if partitions.is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "compaction produced zero partitions",
                    ));
                }

                let dir = anchor_parent_dir(&out_path);
                let mut staged_extra_shards = Vec::new();
                let mut entries = Vec::with_capacity(partitions.len());

                for (p_idx, part_bytes) in partitions.into_iter().enumerate() {
                    if p_idx == 0 {
                        crate::bpack::write_atomic_bytes(&staged_anchor_path, &part_bytes)?;
                        created_staged.push(staged_anchor_path.clone());
                        let anchor_rel = out_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .ok_or_else(|| {
                                io::Error::new(
                                    io::ErrorKind::InvalidInput,
                                    "invalid out_path filename",
                                )
                            })?
                            .to_string();
                        let btomb_rel = primary_tp
                            .as_deref()
                            .filter(|tp| anchor_parent_dir(tp) == dir)
                            .and_then(|tp| tp.file_name())
                            .and_then(|s| s.to_str())
                            .unwrap_or("")
                            .to_string();
                        entries.push(BmanifestV3Entry {
                            shard_id: 0,
                            level: 2,
                            trust_tier: compacted_tier,
                            origin_domain_bloom: compacted_bloom,
                            bpack_rel: anchor_rel,
                            btomb_rel,
                        });
                    } else {
                        let sid = next_sid;
                        next_sid = next_sid.saturating_add(1);
                        let bpack_rel = shard_bpack_rel(&out_path, sid)?;
                        let btomb_rel = shard_btomb_rel(&out_path, sid)?;
                        let s_bp = dir.join(&bpack_rel);
                        let s_tp = dir.join(&btomb_rel);
                        let staged_s_bp = PathBuf::from(format!(
                            "{}.async.{}.{}.{}.tmp",
                            s_bp.display(),
                            pid,
                            seq0,
                            p_idx
                        ));
                        crate::bpack::write_atomic_bytes(&staged_s_bp, &part_bytes)?;
                        created_staged.push(staged_s_bp.clone());
                        entries.push(BmanifestV3Entry {
                            shard_id: sid,
                            level: 2,
                            trust_tier: compacted_tier,
                            origin_domain_bloom: compacted_bloom,
                            bpack_rel,
                            btomb_rel,
                        });
                        staged_extra_shards.push((sid, staged_s_bp, s_bp, s_tp));
                    }
                }

                let mut mrefs: Vec<&MappedMemoryPack> =
                    mem_shard_snaps.iter().map(|m| m.as_ref()).collect();
                if let Some(ref fl) = frozen_live_bmem {
                    mrefs.push(fl);
                }
                let mut mem_entries = Vec::new();
                let staged_bmem = if !mrefs.is_empty() {
                    let target_bmem = bmem_path_for(&out_path);
                    let mbytes = merge_bmem_shards(&mrefs, Some(tokenizer.as_ref()))?;
                    let staged_bmem_path = PathBuf::from(format!(
                        "{}.masync.{}.{}.tmp",
                        target_bmem.display(),
                        pid,
                        bmem_seq
                    ));
                    crate::bpack::write_atomic_bytes(&staged_bmem_path, &mbytes)?;
                    created_staged.push(staged_bmem_path.clone());
                    if let Some(mrel) = target_bmem.file_name().and_then(|s| s.to_str()) {
                        mem_entries.push(BmemManifestEntry {
                            mem_shard_id: 0,
                            level: 2,
                            bmem_rel: mrel.to_string(),
                        });
                    }
                    Some((staged_bmem_path, target_bmem))
                } else {
                    None
                };

                let manifest_to_write = if entries.len() > 1
                    || compacted_tier != TrustTier::L2Verified
                    || compacted_bloom != 0
                {
                    Some(BmanifestV3 {
                        generation: next_gen,
                        next_shard_id: next_sid,
                        entries,
                        next_mem_shard_id: next_msid,
                        mem_entries,
                    })
                } else {
                    None
                };

                let extra_renamed = vec![false; staged_extra_shards.len()];
                Ok(AsyncCompactionOutput {
                    staged_anchor: (staged_anchor_path, out_path),
                    staged_extra_shards,
                    staged_bmem,
                    manifest_to_write,
                    compacted_tier,
                    compacted_bloom,
                    manifest_generation: next_gen,
                    next_shard_id: next_sid,
                    next_mem_shard_id: next_msid,
                    anchor_renamed: false,
                    extra_renamed,
                    bmem_renamed: false,
                    manifest_committed: false,
                })
            })();
            if res.is_err() {
                for p in &created_staged {
                    let _ = std::fs::remove_file(p);
                }
            }
            res
        });

        self.pending_compaction = Some(PendingCompaction {
            job: Some(CompactionJob::Running(handle)),
            frozen_delta_ids,
            frozen_turn_count,
            concurrent_tombstones: HashSet::new(),
            expected_wal_end: self.wal_read_offset,
            reconcile: Box::new(move |engine| {
                if engine.reload == ReloadState::Required {
                    engine.sync_external_changes_locked(replay_tokenizer.as_ref())?;
                    engine.reload = ReloadState::Replayed;
                } else {
                    engine.refresh_support(Some(replay_tokenizer.as_ref()));
                }
                Ok(())
            }),
            retired_shard_files,
            baseline,
            external_conflict: false,
        });
        Ok(true)
    }

    /// Non-blocking poll: if the background compaction thread has finished,
    /// atomically swaps `self.shards` / `self.mem_shards` to the compacted outputs under
    /// `StoreLockGuard`, resets tombstones, drops only the frozen delta IDs (preserving concurrent
    /// and sibling-agent writes), and returns `Ok(Some(stats))`. Returns `Ok(None)` if still
    /// running or if discarded due to concurrent external disk modifications.
    pub fn poll_compaction(&mut self) -> io::Result<Option<OverlayStats>> {
        let ready = self
            .pending_compaction
            .as_ref()
            .is_some_and(|p| match p.job.as_ref() {
                Some(CompactionJob::Running(h)) => h.is_finished(),
                Some(CompactionJob::Ready(_)) => true,
                None => true,
            });
        if !ready {
            return Ok(None);
        }
        self.finish_compaction()
    }

    /// Block until any in-flight background compaction completes and swap it in.
    /// Returns `Ok(None)` if no compaction is pending or if discarded due to concurrent
    /// external disk modifications.
    pub fn wait_compaction(&mut self) -> io::Result<Option<OverlayStats>> {
        if self.pending_compaction.is_none() {
            return Ok(None);
        }
        self.finish_compaction()
    }

    fn finish_compaction(&mut self) -> io::Result<Option<OverlayStats>> {
        if self.pending_compaction.is_none() {
            return Ok(None);
        }

        // Join background thread without prematurely consuming `pending_compaction`.
        let job = self.pending_compaction.as_mut().and_then(|p| p.job.take());
        match job {
            None => {
                self.pending_compaction = None;
                return Ok(None);
            }
            Some(CompactionJob::Running(handle)) => match handle.join() {
                Ok(Ok(out)) => {
                    if let Some(p) = self.pending_compaction.as_mut() {
                        p.job = Some(CompactionJob::Ready(Box::new(out)));
                    }
                }
                Ok(Err(e)) => {
                    self.pending_compaction = None;
                    return Err(e);
                }
                Err(_) => {
                    self.pending_compaction = None;
                    return Err(io::Error::other("background compaction thread panicked"));
                }
            },
            Some(CompactionJob::Ready(out)) => {
                if let Some(p) = self.pending_compaction.as_mut() {
                    p.job = Some(CompactionJob::Ready(out));
                }
            }
        }

        let Some(CompactionJob::Ready(out)) = self
            .pending_compaction
            .as_ref()
            .and_then(|p| p.job.as_ref())
        else {
            return Ok(None);
        };
        let _locks = StoreLockGuard::acquire_pair(self.lock_anchor_path(), &out.staged_anchor.1)?;

        // Re-verify baseline disk signatures under lock before touching any live files.
        if self.discard_conflicting_snapshot_locked()? {
            return Ok(None);
        }
        let mixed_tail = self.pending_compaction.as_ref().unwrap().mixed_tail();

        // Commit multi-file renames and manifest update while keeping `pending_compaction`
        // intact so any partial failure can be observed/retried without split-brain.
        {
            let p = self.pending_compaction.as_mut().unwrap();
            let Some(CompactionJob::Ready(out)) = p.job.as_mut() else {
                unreachable!();
            };
            let mpath = manifest_path_for(&out.staged_anchor.1);
            if !out.manifest_committed && mpath.try_exists()? {
                BmanifestV3::load_from_path(&mpath)?;
            }
            for (idx, (_, staged_bp, final_bp, _)) in out.staged_extra_shards.iter().enumerate() {
                if !out.extra_renamed[idx] {
                    std::fs::rename(staged_bp, final_bp)?;
                    out.extra_renamed[idx] = true;
                }
            }
            if let Some((ref staged_m, ref final_m)) = out.staged_bmem {
                if !out.bmem_renamed {
                    std::fs::rename(staged_m, final_m)?;
                    out.bmem_renamed = true;
                }
            }
            if !out.anchor_renamed {
                std::fs::rename(&out.staged_anchor.0, &out.staged_anchor.1)?;
                out.anchor_renamed = true;
            }
            if !out.manifest_committed {
                if let Some(ref m) = out.manifest_to_write {
                    m.save_atomic(&mpath)?;
                } else if mpath.try_exists()? {
                    std::fs::remove_file(&mpath)?;
                }
                out.manifest_committed = true;
            }
        }

        // Open all newly committed shards/memory packs and persist tombstones + WAL checkpoint
        // before mutating in-memory state or consuming `pending_compaction`.
        let (new_shards, new_mem_shards, keep_paths, mpath, surviving_upserts, surviving_turns) = {
            let p = self.pending_compaction.as_ref().unwrap();
            let Some(CompactionJob::Ready(out)) = p.job.as_ref() else {
                unreachable!();
            };
            let mpath = manifest_path_for(&out.staged_anchor.1);
            let mut new_shards = Vec::with_capacity(1 + out.staged_extra_shards.len());
            let mut keep_paths: HashSet<PathBuf> = HashSet::new();
            keep_paths.insert(out.staged_anchor.1.clone());
            if let Some(ref tp) = self.tombstone_path {
                keep_paths.insert(tp.clone());
            }

            let new_base = std::sync::Arc::new(Bpack::open(&out.staged_anchor.1)?);
            let n0 = new_base.num_facts();
            new_shards.push(OverlayShard {
                shard_id: 0,
                level: 2,
                trust_tier: out.compacted_tier,
                origin_domain_bloom: out.compacted_bloom,
                bpack: new_base,
                bpack_path: Some(out.staged_anchor.1.clone()),
                tombstone: Tombstone::new(n0),
                tombstone_path: self.tombstone_path.clone(),
                last_bpack_sig: None,
                last_tomb_sig: None,
                visibility: None,
                phonetic_index: std::sync::OnceLock::new(),
            });
            for (sid, _, s_bp, s_tp) in &out.staged_extra_shards {
                keep_paths.insert(s_bp.clone());
                keep_paths.insert(s_tp.clone());
                let bp = std::sync::Arc::new(Bpack::open(s_bp)?);
                let nf = bp.num_facts();
                new_shards.push(OverlayShard {
                    shard_id: *sid,
                    level: 2,
                    trust_tier: out.compacted_tier,
                    origin_domain_bloom: out.compacted_bloom,
                    bpack: bp,
                    bpack_path: Some(s_bp.clone()),
                    tombstone: Tombstone::new(nf),
                    tombstone_path: Some(s_tp.clone()),
                    last_bpack_sig: None,
                    last_tomb_sig: None,
                    visibility: None,
                    phonetic_index: std::sync::OnceLock::new(),
                });
            }

            let mut unpersisted_tombstones: Vec<FactId> = Vec::new();
            for &fid in &p.concurrent_tombstones {
                for sh in &mut new_shards {
                    if let Some(dense_id) = find_bpack_dense_id(&sh.bpack, fid) {
                        sh.tombstone.mark_dead(dense_id);
                        if sh.tombstone_path.is_none() {
                            unpersisted_tombstones.push(fid);
                        }
                    }
                }
            }

            let mut new_mem_shards = Vec::new();
            if let Some((_, ref bmem_p)) = out.staged_bmem {
                keep_paths.insert(bmem_p.clone());
                let mapped = std::sync::Arc::new(MappedMemoryPack::open(bmem_p)?);
                new_mem_shards.push(OverlayMemoryShard {
                    mem_shard_id: 0,
                    level: 2,
                    bmem: mapped,
                    bmem_path: Some(bmem_p.clone()),
                    last_bmem_sig: None,
                });
            }

            for sh in &new_shards {
                if let Some(ref tp) = sh.tombstone_path {
                    sh.tombstone.save_to_path(tp)?;
                }
            }

            let mut surviving_upserts = self.delta_upsert_log.clone();
            for entry in &mut surviving_upserts {
                entry.ids.retain(|id| !p.frozen_delta_ids.contains(id));
            }
            surviving_upserts.retain(|e| !e.ids.is_empty());

            let surviving_turns: Vec<WalTurnEntry> = if p.frozen_turn_count > 0 {
                self.memory_turn_log
                    .iter()
                    .skip(p.frozen_turn_count)
                    .cloned()
                    .collect()
            } else {
                self.memory_turn_log.clone()
            };

            if let Some(ref wp) = self.wal_path {
                if mixed_tail {
                    // Only possible on retry after a partial rename. Keep the
                    // entire original tail, including interleaved local frames.
                    let bytes = std::fs::read(wp)?;
                    let tail = bytes
                        .get(self.wal_read_offset.max(8) as usize..)
                        .ok_or_else(|| io::Error::other("WAL rotated during compaction retry"))?;
                    checkpoint_wal(wp, &[], &[], &[], tail)?;
                } else {
                    checkpoint_wal(
                        wp,
                        &surviving_turns,
                        &surviving_upserts,
                        &unpersisted_tombstones,
                        &[],
                    )?;
                }
            }

            (
                new_shards,
                new_mem_shards,
                keep_paths,
                mpath,
                surviving_upserts,
                surviving_turns,
            )
        };

        // All fallible multi-file updates have succeeded: now atomically consume
        // `pending_compaction` and swap in-memory state.
        let pending = self.pending_compaction.take().unwrap();
        let Some(CompactionJob::Ready(out)) = pending.job else {
            unreachable!();
        };

        let mut surviving_store = Store::new();
        let mut surviving_index = Index::new();
        for fact in self.delta_store.all_facts() {
            if !pending.frozen_delta_ids.contains(&fact.id) {
                surviving_index.add(fact);
                surviving_store.insert(fact.clone());
            }
        }
        self.delta_store = surviving_store;
        self.delta_index = surviving_index;
        self.delta_upsert_log = surviving_upserts;

        if pending.frozen_turn_count > 0 {
            let saved_lex = self.memory.lexicon_clone();
            let mut next_mem = MemoryIndex::new();
            next_mem.set_lexicon(saved_lex);
            for t in &surviving_turns {
                next_mem.add_turn_raw(t.session_id.clone(), t.turn_id.clone(), t.day, &t.text);
            }
            self.memory = next_mem;
            self.memory_turn_log = surviving_turns;
        }

        self.shards = new_shards;
        self.mem_shards = new_mem_shards;
        self.bpack_path = Some(out.staged_anchor.1);
        self.manifest_path = Some(mpath);
        self.manifest_generation = out.manifest_generation;
        self.next_shard_id = out.next_shard_id;
        self.next_mem_shard_id = out.next_mem_shard_id;

        for rf in pending.retired_shard_files {
            if !keep_paths.contains(&rf) {
                let _ = std::fs::remove_file(rf);
            }
        }

        self.refresh_disk_signatures();
        if mixed_tail {
            self.reload = ReloadState::Required;
        }
        (pending.reconcile)(self)?;
        Ok(Some(self.stats()))
    }
}

impl OverlayEngine {
    // ========================================================================
    // L1 + L2 + L3 + Stigmergy: Pre-Existing Cognitive State Operations
    // ========================================================================

    fn ensure_session_capacity(&mut self, session_id: &str) {
        if !self.sessions.contains_key(session_id) && self.sessions.len() >= MAX_OVERLAY_SESSIONS {
            if let Some(evict_key) = self
                .sessions
                .keys()
                .find(|k| k.as_str() != session_id)
                .cloned()
            {
                self.sessions.remove(&evict_key);
            }
        }
    }

    /// Explicitly pin a live `FactId` into `session_id`'s monotonic append-only resident KV prefix.
    pub fn pin_session_anchor(&mut self, session_id: &str, fact_id: FactId) -> bool {
        let toks = if let Some(f) = self.delta_store.get(fact_id) {
            if f.superseded_by.is_some() {
                return false;
            }
            f.block.tokens.clone()
        } else if let Some((s_idx, d)) = self.find_shard_location(fact_id) {
            self.shards[s_idx].bpack.fact_tokens(d)
        } else {
            return false;
        };
        if toks.is_empty() {
            return false;
        }
        self.ensure_session_capacity(session_id);
        let sess = self.sessions.entry(session_id.to_string()).or_default();
        if !sess.resident_anchors.iter().any(|(id, _)| *id == fact_id)
            && sess.resident_anchors.len() < sess.max_resident_anchors
        {
            sess.resident_anchors.push((fact_id, toks));
            sess.emitted_facts.insert(fact_id);
            return true;
        }
        false
    }
    /// Execute one stateful session turn combining:
    /// - **L2 Monotonic Append-Only Resident KV Prefix** (never drops active anchors across topic switches),
    /// - **L1 Unlabeled Epistemic World-State Premise & `U4` Known-Unknown Boundary** (zero meta-tags,
    ///   0 tokens on unrelated queries when no resident anchors exist, explicit boundary on missing attributes).
    pub fn session_turn<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        session_id: &str,
        query: &str,
        budget_tokens: usize,
        resident_ratio: f64,
        top_k: usize,
    ) -> OverlaySessionTurnResult {
        let t0 = Instant::now();
        let delim = tokenizer.delimiter();
        let ratio = resident_ratio.clamp(0.10, 0.85);
        let resident_cap = ((budget_tokens as f64) * ratio).round() as usize;

        let alive_anchors: Vec<(FactId, Vec<TokenId>)> = {
            let existing = self
                .sessions
                .get(session_id)
                .map(|s| s.resident_anchors.clone())
                .unwrap_or_default();
            existing
                .into_iter()
                .filter(|(fid, _)| self.is_fact_alive(*fid))
                .collect()
        };

        let mut kept_anchors = Vec::new();
        let mut resident_prefix_tokens = Vec::new();
        let mut resident_sents = Vec::new();
        for (fid, toks) in &alive_anchors {
            let dc = if resident_prefix_tokens.is_empty() {
                0
            } else {
                1
            };
            if resident_prefix_tokens.len() + dc + toks.len()
                <= resident_cap.max(toks.len()).min(budget_tokens)
            {
                if dc == 1 {
                    resident_prefix_tokens.push(delim);
                }
                let clean = crate::reasoning::clean_premise_sentence(&tokenizer.decode(toks));
                if !clean.is_empty() {
                    resident_sents.push(clean);
                }
                resident_prefix_tokens.extend_from_slice(toks);
                kept_anchors.push((*fid, toks.clone()));
            }
        }
        let anchor_ids: HashSet<FactId> = kept_anchors.iter().map(|(id, _)| *id).collect();
        let resident_prefix_text = crate::reasoning::join_premise_sentences(&resident_sents);

        let (raw_hits, stats) = self.search_multihop(tokenizer, query, &[], None, top_k.max(16));
        self.ensure_session_capacity(session_id);
        let (seen_snapshot, recency_decay, last_prefix_snapshot, max_anchors, promotion_hits) = {
            let sess = self.sessions.entry(session_id.to_string()).or_default();
            // Keep all still-alive anchors across low-budget turns; only dead facts are pruned.
            sess.resident_anchors = alive_anchors;
            (
                sess.seen_counts.clone(),
                sess.recency_decay,
                sess.last_prefix_tokens.clone(),
                sess.max_resident_anchors,
                sess.promotion_hits,
            )
        };

        let mut tail_candidates: Vec<OverlayHit> = raw_hits
            .iter()
            .filter(|h| !anchor_ids.contains(&h.fact_id))
            .map(|h| {
                let seen = seen_snapshot.get(&h.fact_id).copied().unwrap_or(0);
                let mut adj = h.clone();
                adj.score *= recency_decay.powi(seen.min(8) as i32);
                adj
            })
            .collect();
        tail_candidates.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.fact_id.cmp(&b.fact_id))
        });

        let delim_between = if resident_prefix_tokens.is_empty() {
            0
        } else {
            1
        };
        let tail_budget =
            budget_tokens.saturating_sub(resident_prefix_tokens.len() + delim_between);
        let tail_packed = self.pack_hits_dedup(
            tokenizer,
            &tail_candidates,
            tail_budget,
            0.0,
            crate::text_norm::DEFAULT_DEDUP_THRESHOLD,
            stats,
        );

        let mut eval_scored: Vec<(f64, Vec<TokenId>)> = Vec::new();
        for h in &raw_hits {
            if anchor_ids.contains(&h.fact_id) {
                eval_scored.push((h.score, self.hit_tokens(h)));
            }
        }
        for h in &tail_packed.hits {
            eval_scored.push((h.score, self.hit_tokens(h)));
        }
        let any_resident_match = resident_sents
            .iter()
            .any(|s| crate::reasoning::fact_has_content_match(query, s));
        let (reasoning, turn_premise) = if raw_hits.is_empty() && !any_resident_match {
            (
                crate::reasoning::reason_over_pack(query, &[]),
                crate::reasoning::IntrinsicPremise {
                    mode: crate::reasoning::EpistemicMode::Silent,
                    premise_text: String::new(),
                    known_facts: Vec::new(),
                    unknown_boundary: None,
                },
            )
        } else {
            let conf = crate::pack::assess_hit_confidence(tokenizer, query, &eval_scored);
            let mut all_slots = resident_sents.clone();
            for ts in crate::serialize::split_pack_tokens_into_slots(tokenizer, &tail_packed.tokens)
            {
                if !all_slots.contains(&ts) {
                    all_slots.push(ts);
                }
            }
            let r = crate::reasoning::reason_over_pack(query, &all_slots);
            let tp = crate::reasoning::render_intrinsic_premise(query, &all_slots, &conf, &r);
            (r, tp)
        };

        let fit_tail_within_budget =
            |mut sents: Vec<String>, required_tail: Option<String>| -> (Vec<TokenId>, String) {
                if tail_budget == 0 {
                    return (Vec::new(), String::new());
                }
                let build = |s: &[String], req: &Option<String>| -> (Vec<TokenId>, String) {
                    let mut combined = s.to_vec();
                    if let Some(r) = req {
                        combined.push(r.clone());
                    }
                    let txt = crate::reasoning::join_premise_sentences(&combined);
                    let toks = if txt.is_empty() {
                        Vec::new()
                    } else {
                        tokenizer.encode_text(&txt)
                    };
                    (toks, txt)
                };
                loop {
                    let (toks, txt) = build(&sents, &required_tail);
                    if toks.len() <= tail_budget {
                        return (toks, txt);
                    }
                    if sents.pop().is_none() {
                        let truncated: Vec<TokenId> = toks.into_iter().take(tail_budget).collect();
                        let dec = tokenizer.decode(&truncated);
                        return (truncated, dec);
                    }
                }
            };

        let (fleeting_tail_tokens, fleeting_tail_text) = match turn_premise.mode {
            crate::reasoning::EpistemicMode::Silent => (Vec::new(), String::new()),
            crate::reasoning::EpistemicMode::KnownUnknownBoundary => {
                let known_tail: Vec<String> = turn_premise
                    .known_facts
                    .iter()
                    .filter(|s| !resident_sents.contains(s))
                    .cloned()
                    .collect();
                fit_tail_within_budget(known_tail, turn_premise.unknown_boundary.clone())
            }
            crate::reasoning::EpistemicMode::Intrinsic => {
                let known_tail: Vec<String> = turn_premise
                    .known_facts
                    .iter()
                    .filter(|s| !resident_sents.contains(s))
                    .cloned()
                    .collect();
                fit_tail_within_budget(known_tail, None)
            }
        };

        let shared_prefix_tokens = last_prefix_snapshot
            .iter()
            .zip(resident_prefix_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let prefix_reused = !last_prefix_snapshot.is_empty()
            && resident_prefix_tokens.starts_with(&last_prefix_snapshot);

        let tail_resolved: Vec<(FactId, Vec<TokenId>, String)> = tail_packed
            .hits
            .iter()
            .map(|h| {
                let ht = self.hit_tokens(h);
                let ch = crate::reasoning::clean_premise_sentence(&tokenizer.decode(&ht));
                (h.fact_id, ht, ch)
            })
            .collect();
        {
            let sess = self.sessions.entry(session_id.to_string()).or_default();
            sess.last_prefix_tokens = resident_prefix_tokens.clone();
            for k in crate::repack::extract_keys(query) {
                sess.seen_triggers.insert(k.to_ascii_lowercase());
            }
            for u in crate::reasoning::extract_content_units(query) {
                sess.seen_triggers.insert(u.to_ascii_lowercase());
            }
            if turn_premise.mode == crate::reasoning::EpistemicMode::Intrinsic {
                let mut proj_len = resident_prefix_tokens.len();
                for (fid, h_toks, clean_h) in tail_resolved {
                    if !turn_premise.known_facts.contains(&clean_h) {
                        continue;
                    }
                    sess.emitted_facts.insert(fid);
                    let cnt = sess.seen_counts.entry(fid).or_insert(0);
                    *cnt += 1;
                    if *cnt >= promotion_hits
                        && sess.resident_anchors.len() < max_anchors
                        && !sess.resident_anchors.iter().any(|(id, _)| *id == fid)
                    {
                        let dc = if proj_len == 0 { 0 } else { 1 };
                        if proj_len + dc + h_toks.len() <= resident_cap {
                            proj_len += dc + h_toks.len();
                            sess.resident_anchors.push((fid, h_toks));
                        }
                    }
                }
            }
        }

        let passthrough = turn_premise.mode == crate::reasoning::EpistemicMode::Silent;
        let full_premise_text = if passthrough {
            // Unmatched query: emit empty premise_text for clean normal LLM passthrough while
            // keeping resident_prefix_tokens intact in session state for future domain turns.
            String::new()
        } else if resident_prefix_text.is_empty() {
            fleeting_tail_text.clone()
        } else if fleeting_tail_text.is_empty() {
            resident_prefix_text.clone()
        } else {
            crate::reasoning::join_premise_sentences(&[
                resident_prefix_text.clone(),
                fleeting_tail_text.clone(),
            ])
        };
        let final_premise = crate::reasoning::IntrinsicPremise {
            mode: turn_premise.mode,
            premise_text: full_premise_text,
            known_facts: turn_premise.known_facts,
            unknown_boundary: turn_premise.unknown_boundary,
        };
        let best_synthesis = if turn_premise.mode == crate::reasoning::EpistemicMode::Intrinsic {
            reasoning.best_synthesis
        } else {
            None
        };

        OverlaySessionTurnResult {
            session_id: session_id.to_string(),
            passthrough,
            premise: final_premise,
            resident_prefix_tokens,
            resident_prefix_text,
            fleeting_tail_tokens,
            fleeting_tail_text,
            shared_prefix_tokens,
            prefix_reused,
            best_synthesis,
            elapsed_us: t0.elapsed().as_micros(),
        }
    }

    /// L3 Sub-Conscious Stream / Thought Delta Repack:
    /// inspects live user keystrokes or mid-generation `<think>` / code tokens, extracts
    /// **only newly appeared identifiers & entities** not yet processed in `session_id`,
    /// runs 2–3 hop + cross-script recall, and returns **only unseen delta facts** as
    /// unlabeled intrinsic prose.
    pub fn preconscious_delta_repack<T: Tokenizer>(
        &mut self,
        tokenizer: &T,
        session_id: &str,
        stream_text: &str,
        task_context: Option<&str>,
        budget_tokens: usize,
        top_k: usize,
    ) -> PreconsciousDeltaResult {
        let t0 = Instant::now();
        let resident_len = self
            .sessions
            .get(session_id)
            .map(|s| s.last_prefix_tokens.len())
            .unwrap_or(0);
        if stream_text.trim().is_empty() || budget_tokens == 0 {
            return PreconsciousDeltaResult {
                session_id: session_id.to_string(),
                triggered: false,
                novel_triggers: Vec::new(),
                delta_premise: String::new(),
                delta_slots: Vec::new(),
                delta_tokens: 0,
                resident_prefix_tokens: resident_len,
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let mut candidate_triggers: Vec<String> = Vec::new();
        for id in crate::repack::extract_anchor_identifiers(stream_text) {
            if !candidate_triggers.contains(&id) {
                candidate_triggers.push(id);
            }
        }
        for k in crate::repack::extract_keys(stream_text) {
            if k.len() >= 4
                && !candidate_triggers
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(&k))
            {
                candidate_triggers.push(k);
            }
        }
        for u in crate::reasoning::extract_content_units(stream_text) {
            if u.chars().count() >= 2
                && !candidate_triggers
                    .iter()
                    .any(|x| x.eq_ignore_ascii_case(&u))
            {
                candidate_triggers.push(u);
            }
        }

        self.ensure_session_capacity(session_id);
        let (novel_triggers, already_emitted): (Vec<String>, HashSet<FactId>) = {
            let sess = self.sessions.entry(session_id.to_string()).or_default();
            let mut novel = Vec::new();
            for tr in candidate_triggers {
                let key = tr.to_ascii_lowercase();
                if sess.seen_triggers.insert(key) {
                    novel.push(tr);
                }
            }
            let mut emitted = sess.emitted_facts.clone();
            for (aid, _) in &sess.resident_anchors {
                emitted.insert(*aid);
            }
            (novel, emitted)
        };

        if novel_triggers.is_empty() {
            return PreconsciousDeltaResult {
                session_id: session_id.to_string(),
                triggered: false,
                novel_triggers,
                delta_premise: String::new(),
                delta_slots: Vec::new(),
                delta_tokens: 0,
                resident_prefix_tokens: resident_len,
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let mut delta_q = novel_triggers.join(" ");
        if let Some(ctx) = task_context {
            if !ctx.trim().is_empty() {
                delta_q.push(' ');
                delta_q.push_str(ctx.trim());
            }
        }
        let anchors = crate::repack::extract_anchor_identifiers(stream_text);
        let (hits, _) = self.search_multihop(tokenizer, &delta_q, &anchors, None, top_k.max(16));

        let novel_phons: Vec<crate::reasoning::PhoneticToken> = novel_triggers
            .iter()
            .flat_map(|t| crate::reasoning::extract_phonetic_tokens(t))
            .collect();

        let mut unseen_decoded: Vec<(OverlayHit, Vec<TokenId>, String)> = Vec::new();
        for h in hits {
            if already_emitted.contains(&h.fact_id) {
                continue;
            }
            let toks = self.hit_tokens(&h);
            if toks.is_empty() {
                continue;
            }
            let dec = tokenizer.decode(&toks);
            unseen_decoded.push((h, toks, dec));
        }

        let mut active_bridges: Vec<String> = Vec::new();
        let mut keep = vec![false; unseen_decoded.len()];
        for (i, (_, _, dec)) in unseen_decoded.iter().enumerate() {
            let dec_low = dec.to_ascii_lowercase();
            let dec_ph = crate::reasoning::extract_phonetic_tokens(dec);
            let direct = novel_triggers
                .iter()
                .any(|nt| dec.contains(nt.as_str()) || dec_low.contains(&nt.to_ascii_lowercase()))
                || (!novel_phons.is_empty()
                    && crate::reasoning::count_cross_script_phonetic_hits(&novel_phons, &dec_ph)
                        > 0);
            if direct {
                keep[i] = true;
                for b in crate::reasoning::extract_rhs_bridge_entities(dec, &delta_q) {
                    if !active_bridges.iter().any(|x| x.eq_ignore_ascii_case(&b)) {
                        active_bridges.push(b);
                    }
                }
            }
        }
        for _hop in 0..2 {
            let mut next_b = Vec::new();
            for (i, (_, _, dec)) in unseen_decoded.iter().enumerate() {
                if keep[i] {
                    continue;
                }
                if active_bridges
                    .iter()
                    .any(|b| crate::reasoning::fact_lhs_mentions_entity(dec, b))
                {
                    keep[i] = true;
                    for nb in crate::reasoning::extract_rhs_bridge_entities(dec, &delta_q) {
                        if !active_bridges.iter().any(|x| x.eq_ignore_ascii_case(&nb))
                            && !next_b.iter().any(|x: &String| x.eq_ignore_ascii_case(&nb))
                        {
                            next_b.push(nb);
                        }
                    }
                }
            }
            if next_b.is_empty() {
                break;
            }
            active_bridges.extend(next_b);
        }

        let mut delta_slots = Vec::new();
        let mut used_tokens = 0usize;
        let mut dedup_pool: Vec<crate::text_norm::DedupSignature> = Vec::new();
        let mut newly_emitted_ids = Vec::new();

        for (i, (h, toks, dec)) in unseen_decoded.into_iter().enumerate() {
            if !keep[i] {
                continue;
            }
            let clean = crate::reasoning::clean_premise_sentence(&dec);
            if clean.is_empty() || delta_slots.contains(&clean) {
                continue;
            }
            let dc = if delta_slots.is_empty() { 0 } else { 1 };
            if used_tokens + dc + toks.len() > budget_tokens {
                continue;
            }
            let sig = crate::text_norm::DedupSignature::from_text(&clean);
            if sig.is_near_duplicate_of(&dedup_pool, crate::text_norm::DEFAULT_DEDUP_THRESHOLD) {
                continue;
            }
            dedup_pool.push(sig);
            used_tokens += dc + toks.len();
            newly_emitted_ids.push(h.fact_id);
            delta_slots.push(clean);
        }

        if !newly_emitted_ids.is_empty() {
            let sess = self.sessions.entry(session_id.to_string()).or_default();
            for fid in newly_emitted_ids {
                sess.emitted_facts.insert(fid);
                *sess.seen_counts.entry(fid).or_insert(0) += 1;
            }
        }

        let delta_premise = crate::reasoning::join_premise_sentences(&delta_slots);
        PreconsciousDeltaResult {
            session_id: session_id.to_string(),
            triggered: !delta_slots.is_empty(),
            novel_triggers,
            delta_premise,
            delta_slots,
            delta_tokens: used_tokens,
            resident_prefix_tokens: resident_len,
            elapsed_us: t0.elapsed().as_micros(),
        }
    }

    /// Multi-Wave Stigmergic Blackboard Recall across the primary `OverlayEngine` and all
    /// attached `peer_mounts`.
    pub fn stigmergic_pack<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        anchors: &[String],
        budget_tokens: usize,
        top_k: usize,
        max_waves: usize,
    ) -> OverlayStigmergyResult {
        let t0 = Instant::now();
        if query.trim().is_empty() || budget_tokens == 0 || top_k == 0 {
            return OverlayStigmergyResult {
                passthrough: true,
                waves_fired: 0,
                activated_shards: Vec::new(),
                blackboard_symbols: Vec::new(),
                intrinsic_premise: String::new(),
                slots: Vec::new(),
                total_tokens: 0,
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let total_waves = max_waves
            .min(crate::reasoning::stigmergy_max_waves_cap())
            .clamp(1, 5);
        let search_all_shards = |q: &str,
                                 anc: &[String],
                                 k: usize|
         -> Vec<(String, OverlayHit, f64, Vec<TokenId>)> {
            let q_units = crate::reasoning::extract_content_units(q);
            let q_phons = crate::reasoning::extract_phonetic_tokens(q);
            let score_adjust =
                |raw_sc: f64, mult: f64, live_docs: usize, dec: &str| -> (f64, f64) {
                    let scale_norm =
                        (3.0 / ((live_docs.max(1) as f64 + 1.0).log2().max(1.0))).clamp(1.0, 3.0);
                    let dec_low = dec.to_ascii_lowercase();
                    let u_hits = q_units
                        .iter()
                        .filter(|u| {
                            dec.contains(u.as_str()) || dec_low.contains(&u.to_ascii_lowercase())
                        })
                        .count();
                    let p_hits = if q_phons.is_empty() {
                        0
                    } else {
                        let active_phons =
                            crate::reasoning::filter_phonetic_tokens_for_lexical_matches(
                                q,
                                &q_phons,
                                &[dec.to_string()],
                            );
                        crate::reasoning::count_cross_script_phonetic_hits(
                            &active_phons,
                            &crate::reasoning::extract_phonetic_tokens(dec),
                        )
                    };
                    let boosted =
                        raw_sc * scale_norm * mult + (u_hits as f64) * 2.5 + (p_hits as f64) * 0.75;
                    let gate_sc = if live_docs <= 1 && raw_sc <= 0.0 {
                        crate::federated::singleton_gate(q_units.len(), u_hits)
                    } else {
                        raw_sc
                    };
                    (boosted, gate_sc)
                };

            let mut out = Vec::new();
            for (m_name, m_dom, m_eng) in
                std::iter::once(("primary", crate::federated::PackDomain::General, self))
                    .chain(self.peer_mounts.iter().map(|(n, d, e)| (n.as_str(), *d, e)))
            {
                let mult = crate::federated::FederatedMount::domain_multiplier(q, m_dom);
                let m_live = m_eng.stats().total_live;
                let (m_hits, _) = m_eng.search(tokenizer, q, anc, None, k);
                for mut h in m_hits {
                    let raw_sc = h.score;
                    let toks = m_eng.hit_tokens(&h);
                    let dec = tokenizer.decode(&toks);
                    let (boosted, gate_sc) = score_adjust(raw_sc, mult, m_live, &dec);
                    h.score = boosted;
                    out.push((m_name.to_owned(), h, gate_sc, toks));
                }
            }
            out.sort_by(|a, b| {
                b.1.score
                    .partial_cmp(&a.1.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            out
        };

        let wave1 = search_all_shards(query, anchors, top_k.max(16));
        let top1_scored: Vec<(f64, Vec<TokenId>)> = wave1
            .iter()
            .take(1)
            .map(|(_, _, raw_sc, toks)| (*raw_sc, toks.clone()))
            .collect();
        let top1_conf = crate::pack::assess_hit_confidence(tokenizer, query, &top1_scored);
        if wave1.is_empty()
            || top1_conf.level == crate::pack::PackConfidence::Insufficient
            || top1_conf.top_score < 1.5
            || top1_conf.query_coverage < 0.20
        {
            return OverlayStigmergyResult {
                passthrough: true,
                waves_fired: 0,
                activated_shards: Vec::new(),
                blackboard_symbols: Vec::new(),
                intrinsic_premise: String::new(),
                slots: Vec::new(),
                total_tokens: 0,
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let top_w1 = wave1[0].1.score;
        let mut seen_keys: HashSet<(String, FactId)> = HashSet::new();
        let mut activated_shards: Vec<(String, usize, f64)> = Vec::new();
        let mut coalition: Vec<(String, OverlayHit, Vec<TokenId>, String)> = Vec::new();
        let mut frontier: Vec<(String, String)> = Vec::new();

        for (sh, h, _, toks) in &wave1 {
            if frontier.len() < 6 && h.score >= top_w1 * 0.45 {
                seen_keys.insert((sh.clone(), h.fact_id));
                let dec = tokenizer.decode(toks);
                if !activated_shards.iter().any(|(n, w, _)| n == sh && *w == 1) {
                    activated_shards.push((sh.clone(), 1, h.score));
                }
                coalition.push((sh.clone(), h.clone(), toks.clone(), dec.clone()));
                frontier.push((sh.clone(), dec));
            }
        }

        let mut blackboard: Vec<String> = Vec::new();
        let mut waves_fired = 1usize;

        for wave in 2..=total_waves {
            if frontier.is_empty() {
                break;
            }
            let mut wave_syms = Vec::new();
            for (_, text) in &frontier {
                for sym in crate::federated::extract_stigmergic_blackboard_symbols(text, query) {
                    if wave_syms.len() < 6
                        && !blackboard.iter().any(|b| b.eq_ignore_ascii_case(&sym))
                    {
                        blackboard.push(sym.clone());
                        wave_syms.push(sym);
                    }
                }
            }
            if wave_syms.is_empty() {
                break;
            }

            let relay_q = wave_syms.join(" ");
            let cands = search_all_shards(&relay_q, &wave_syms, top_k.max(16));
            let root_shard = frontier.first().map(|(s, _)| s.as_str()).unwrap_or("");
            let mut wave_seen = HashSet::new();
            let mut next_frontier = Vec::new();

            for (sh, mut h, _, toks) in cands {
                if seen_keys.contains(&(sh.clone(), h.fact_id)) {
                    continue;
                }
                let dec = tokenizer.decode(&toks);
                let resonates = wave_syms
                    .iter()
                    .any(|sym| crate::federated::fact_resonates_with_blackboard_symbol(&dec, sym));
                if !resonates {
                    continue;
                }
                if !wave_seen.insert((sh.clone(), h.fact_id)) {
                    continue;
                }
                h.score = crate::federated::relay_score(h.score, top_w1, wave, sh != root_shard);
                next_frontier.push((sh, h, toks, dec));
            }

            if next_frontier.is_empty() {
                break;
            }
            waves_fired = wave;
            next_frontier.sort_by(|a, b| {
                b.1.score
                    .partial_cmp(&a.1.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            next_frontier.truncate(6);

            let mut nf_pairs = Vec::new();
            for (sh, h, toks, dec) in next_frontier {
                seen_keys.insert((sh.clone(), h.fact_id));
                if !activated_shards
                    .iter()
                    .any(|(n, w, _)| n == &sh && *w == wave)
                {
                    activated_shards.push((sh.clone(), wave, h.score));
                }
                nf_pairs.push((sh.clone(), dec.clone()));
                coalition.push((sh, h, toks, dec));
            }
            frontier = nf_pairs;
        }

        let final_scored: Vec<(f64, Vec<TokenId>)> = coalition
            .iter()
            .take(8)
            .map(|(_, h, toks, _)| (h.score, toks.clone()))
            .collect();
        let final_conf = crate::pack::assess_hit_confidence(tokenizer, query, &final_scored);
        if final_conf.level == crate::pack::PackConfidence::Insufficient {
            return OverlayStigmergyResult {
                passthrough: true,
                waves_fired,
                activated_shards: Vec::new(),
                blackboard_symbols: Vec::new(),
                intrinsic_premise: String::new(),
                slots: Vec::new(),
                total_tokens: 0,
                elapsed_us: t0.elapsed().as_micros(),
            };
        }

        let mut slots = Vec::new();
        let mut used_tokens = 0usize;
        let mut dedup_pool: Vec<crate::text_norm::DedupSignature> = Vec::new();

        for (_, _, toks, dec) in coalition {
            let clean = crate::reasoning::clean_premise_sentence(&dec);
            if clean.is_empty() || slots.contains(&clean) {
                continue;
            }
            let dc = if slots.is_empty() { 0 } else { 1 };
            if used_tokens + dc + toks.len() > budget_tokens {
                continue;
            }
            let sig = crate::text_norm::DedupSignature::from_text(&clean);
            if sig.is_near_duplicate_of(&dedup_pool, crate::text_norm::DEFAULT_DEDUP_THRESHOLD) {
                continue;
            }
            dedup_pool.push(sig);
            used_tokens += dc + toks.len();
            slots.push(clean);
        }

        let passthrough = slots.is_empty();
        let intrinsic_premise = crate::reasoning::join_premise_sentences(&slots);
        OverlayStigmergyResult {
            passthrough,
            waves_fired,
            activated_shards,
            blackboard_symbols: blackboard,
            intrinsic_premise,
            slots,
            total_tokens: used_tokens,
            elapsed_us: t0.elapsed().as_micros(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    fn make_temp_bpack(dir: &Path, facts: &[&str]) -> PathBuf {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let raws: Vec<RawFact> = facts
            .iter()
            .map(|s| RawFact {
                statement: (*s).to_string(),
                source_span: (0, s.len()),
                aliases: Vec::new(),
                title: None,
            })
            .collect();
        ingest_raw_facts(&mut store, &mut index, &tok, &raws, "base", 19000);
        let p = dir.join("base.bpack");
        write_bpack(&p, &store, &index, &tok, &BuildOptions::default()).unwrap();
        p
    }

    #[test]
    fn wal_replays_upserts_tombstones_and_memory_turns_and_auto_compacts() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_overlay_wal_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bpack_path = make_temp_bpack(&dir, &["Mercury is the closest planet to the Sun."]);
        let tomb_path = dir.join("base.btomb");
        let wal_path = dir.join("base.bwal");
        let tok = O200kTokenizer::new();

        {
            let mut eng =
                OverlayEngine::open_with_wal(&bpack_path, Some(&tomb_path), Some(&wal_path), &tok)
                    .unwrap();
            eng.upsert_fact(
                &tok,
                "Mars has two small moons.",
                "live",
                None,
                Vec::new(),
                None,
            )
            .unwrap();
            eng.append_memory_turn(&tok, "s1", "t1", 19800, "Alice: I bought a ceramic teapot.")
                .unwrap();
            assert_eq!(eng.stats().delta_facts, 1);
            assert_eq!(eng.stats().memory_turns, 1);
        }

        // Reopen after simulated crash: WAL restores both delta fact and memory turn.
        let mut eng2 =
            OverlayEngine::open_with_wal(&bpack_path, Some(&tomb_path), Some(&wal_path), &tok)
                .unwrap();
        assert_eq!(eng2.stats().delta_facts, 1);
        assert_eq!(eng2.stats().memory_turns, 1);

        // Unified hybrid pack combines knowledge + episodic memory within exact budget.
        let hp = eng2.hybrid_pack(&tok, "Mars moons ceramic teapot", None, &[], None, 64, 0.5);
        assert!(hp.total_tokens <= 64);
        assert!(!hp.knowledge_pack.hits.is_empty());
        assert!(!hp.memory_pack.hits.is_empty());

        // Auto-compaction merges delta into compacted .bpack when threshold is hit.
        let compact_path = dir.join("compacted.bpack");
        eng2.set_auto_compact(2, compact_path.clone());
        eng2.upsert_fact(
            &tok,
            "Jupiter is a gas giant.",
            "live",
            None,
            Vec::new(),
            None,
        )
        .unwrap();
        assert_eq!(eng2.stats().delta_facts, 0);
        assert!(eng2.stats().base_facts >= 3);
        assert!(compact_path.exists());

        // Regression check (Issue #1): drop eng2 and reopen compacted .bpack with same WAL;
        // saved memory turns must survive compaction + restart without loss or duplication.
        drop(eng2);
        let mut eng3 =
            OverlayEngine::open_with_wal(&compact_path, Some(&tomb_path), Some(&wal_path), &tok)
                .unwrap();
        assert_eq!(eng3.stats().delta_facts, 0);
        assert_eq!(eng3.stats().memory_turns, 1);
        let hp3 = eng3.hybrid_pack(&tok, "ceramic teapot", None, &[], None, 64, 0.5);
        assert_eq!(hp3.memory_pack.hits.len(), 1);
        assert_eq!(hp3.memory_pack.hits[0].turn_id, "t1");

        // Repeat compaction and reopening: turn must still be restored exactly once.
        eng3.compact_to_path(&tok, &compact_path).unwrap();
        drop(eng3);
        let eng4 =
            OverlayEngine::open_with_wal(&compact_path, Some(&tomb_path), Some(&wal_path), &tok)
                .unwrap();
        assert_eq!(eng4.stats().memory_turns, 1);
        let hp4 = eng4.hybrid_pack(&tok, "ceramic teapot", None, &[], None, 64, 0.5);
        assert_eq!(hp4.memory_pack.hits.len(), 1);
        assert_eq!(hp4.memory_pack.hits[0].turn_id, "t1");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cross_layer_auto_supersession_tombstones_older_base_fact() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_overlay_super_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bpack_path = make_temp_bpack(&dir, &["Alice works at Acme Corp in Tokyo."]);
        let tok = O200kTokenizer::new();
        let mut eng = OverlayEngine::open(&bpack_path, None).unwrap();
        assert_eq!(eng.stats().base_dead, 0);

        let (inserted, superseded) = eng
            .upsert_fact_auto_supersede(
                &tok,
                "Alice works at Globex Corp in Osaka.",
                "live",
                None,
                Vec::new(),
            )
            .unwrap();
        assert_eq!(inserted.len(), 1);
        assert_eq!(superseded.len(), 1);
        assert_eq!(eng.stats().base_dead, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn u2_async_double_buffer_compaction_preserves_concurrent_writes() {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!("babelea_u2_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let base_path = dir.join("base.bpack");
        let out_path = dir.join("compacted.bpack");

        let mut st = Store::new();
        let mut ix = Index::new();
        crate::ingest::ingest(
            &mut st,
            &mut ix,
            &babelea_core::atomize::SentenceAtomizer,
            tok.as_ref(),
            "Base fact alpha.",
            "base",
            10,
        );
        write_bpack(&base_path, &st, &ix, tok.as_ref(), &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open(&base_path, None).unwrap();
        eng.upsert_fact(tok.as_ref(), "Delta fact beta.", "live", None, vec![], None)
            .unwrap();
        assert_eq!(eng.stats().delta_facts, 1);

        assert!(eng
            .start_async_compaction(std::sync::Arc::clone(&tok), out_path.clone())
            .unwrap());
        assert!(eng.is_compacting());

        // Write a concurrent fact while background compaction is running.
        eng.upsert_fact(
            tok.as_ref(),
            "Concurrent fact gamma.",
            "live",
            None,
            vec![],
            None,
        )
        .unwrap();

        let stats = eng
            .wait_compaction()
            .unwrap()
            .expect("compaction should complete");
        assert!(!eng.is_compacting());
        assert_eq!(stats.base_live, 2, "base + beta should be compacted");
        assert_eq!(
            stats.delta_facts, 1,
            "concurrent gamma must be preserved in delta"
        );

        // Also verify WAL durability across async compaction + restart (memory turns + concurrent delta).
        let wal_path = dir.join("async.bwal");
        let tomb_path = dir.join("async.btomb");
        let out_path2 = dir.join("compacted2.bpack");
        let mut weng = OverlayEngine::open_with_wal(
            &out_path,
            Some(&tomb_path),
            Some(&wal_path),
            tok.as_ref(),
        )
        .unwrap();
        weng.append_memory_turn(
            tok.as_ref(),
            "s1",
            "t1",
            19810,
            "Bob: Keep the porcelain mug.",
        )
        .unwrap();
        weng.upsert_fact(
            tok.as_ref(),
            "Delta fact delta.",
            "live",
            None,
            vec![],
            None,
        )
        .unwrap();
        assert!(weng
            .start_async_compaction(std::sync::Arc::clone(&tok), out_path2.clone())
            .unwrap());
        weng.upsert_fact(
            tok.as_ref(),
            "Concurrent fact epsilon.",
            "live",
            None,
            vec![],
            None,
        )
        .unwrap();
        weng.wait_compaction().unwrap();
        drop(weng);

        let reopened = OverlayEngine::open_with_wal(
            &out_path2,
            Some(&tomb_path),
            Some(&wal_path),
            tok.as_ref(),
        )
        .unwrap();
        assert_eq!(reopened.stats().memory_turns, 1);
        assert_eq!(reopened.stats().delta_facts, 1);
        let mp = reopened.memory_pack(
            tok.as_ref(),
            "porcelain mug",
            None,
            &MemoryConfig::default(),
        );
        assert_eq!(mp.hits.len(), 1);
        assert_eq!(mp.hits[0].turn_id, "t1");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_agent_shared_store_live_sync_and_compaction_prevent_lost_updates() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_shared_sync_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("shared.bpack");
        let tp = dir.join("shared.btomb");
        let wp = dir.join("shared.bwal");

        // Resident Agent A (e.g. Hermes `babelea serve`) and ephemeral Agent B (e.g. Claude Code `babelea hook`)
        let mut agent_a =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        let mut agent_b =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();

        agent_a
            .upsert_fact(
                &tok,
                "Auth token lifetime is 900 seconds.",
                "auth",
                None,
                vec![],
                None,
            )
            .unwrap();
        agent_a
            .append_memory_turn(
                &tok,
                "hermes",
                "ha1",
                20010,
                "User: Deploy target is Tokyo.",
            )
            .unwrap();

        // Agent B writes externally without Agent A restarting
        agent_b
            .upsert_fact(
                &tok,
                "Redis pool max_connections is 64.",
                "redis",
                None,
                vec![],
                None,
            )
            .unwrap();
        agent_b
            .append_memory_turn(
                &tok,
                "claude",
                "cc1",
                20010,
                "User: Use cargo nextest locally.",
            )
            .unwrap();

        // Agent A syncs and sees Agent B's knowledge + turn immediately, then compacts
        assert!(agent_a.sync_external_changes(&tok).unwrap());
        assert_eq!(agent_a.stats().delta_facts, 2);
        assert_eq!(agent_a.stats().memory_turns, 2);
        agent_a.compact_to_path(&tok, &bp).unwrap();
        assert_eq!(agent_a.stats().base_live, 2);
        assert_eq!(agent_a.stats().memory_turns, 2);

        // Agent B syncs after Agent A's external compaction and retains all facts & turns
        assert!(agent_b.sync_external_changes(&tok).unwrap());
        assert_eq!(agent_b.stats().base_live, 2);
        assert_eq!(agent_b.stats().delta_facts, 0);
        assert_eq!(agent_b.stats().memory_turns, 2);
        let (hits, _) = agent_b.search(&tok, "Auth token lifetime", &[], None, 4);
        assert!(!hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn custom_facet_bits_survive_delta_flush_and_repeated_compaction() {
        let tok = O200kTokenizer::new();
        let dir =
            std::env::temp_dir().join(format!("babelea_custom_facets_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let opts = BuildOptions {
            pack_facets: HashMap::from([("tier:critical".into(), 17), ("tier:empty".into(), 29)]),
        };
        for flush in [false, true] {
            let path = dir.join(format!("{flush}.bpack"));
            write_bpack(&path, &Store::new(), &Index::new(), &tok, &opts).unwrap();
            let mut engine = OverlayEngine::open(&path, None).unwrap();
            assert_eq!(engine.facet_mask_for_pack("tier:empty"), Some(1 << 29));
            engine
                .upsert_fact(&tok, "Critical row.", "tier:critical", None, vec![], None)
                .unwrap();
            let dead = engine
                .upsert_fact(&tok, "Temporary row.", "a.py", None, vec![], None)
                .unwrap();
            if flush {
                engine.flush_delta_shard(&tok).unwrap();
                engine = OverlayEngine::open(&path, None).unwrap();
                assert!(engine.shards().len() > 1);
            }
            engine.tombstone_fact(dead[0]).unwrap();
            for _ in 0..2 {
                engine.compact_to_path(&tok, &path).unwrap();
                engine = OverlayEngine::open(&path, None).unwrap();
                assert_eq!(engine.facet_mask_for_pack("tier:critical"), Some(1 << 17));
                assert_eq!(engine.facet_mask_for_pack("tier:empty"), Some(1 << 29));
                assert_eq!(engine.facet_mask_for_pack("a.py"), None);
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn partitioned_compaction_prunes_dead_sources_but_keeps_named_facets() {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!("babelea_live_facets_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = Bpack::open(&make_temp_bpack(&dir, &["Deleted row."])).unwrap();
        let path = dir.join("merged.bpack");
        let opts = BuildOptions {
            pack_facets: HashMap::from([("user".to_owned(), 17)]),
        };
        merge_bpacks_with_tokenizer(&[(&input, None)], &path, Some(tok.as_ref()), &opts).unwrap();
        let mut engine = OverlayEngine::open(&path, None).unwrap();
        engine
            .tombstone_fact(input.fact_meta(0).unwrap().fact_id_hash)
            .unwrap();
        for file in ["a.py", "b.py"] {
            engine
                .upsert_fact(
                    tok.as_ref(),
                    &format!("Live row for {file}."),
                    file,
                    None,
                    vec![],
                    None,
                )
                .unwrap();
        }
        engine.set_lsm_config(LsmConfig {
            max_shard_facts: 1,
            ..Default::default()
        });
        assert!(engine
            .start_async_compaction(tok.clone(), path.clone())
            .unwrap());
        engine.wait_compaction().unwrap().unwrap();
        let mut reopened = OverlayEngine::open(&path, None).unwrap();
        assert_eq!(reopened.shards().len(), 2);
        for sh in reopened.shards() {
            assert_eq!(sh.bpack.facet_mask_for_pack("user"), Some(1 << 17));
            assert_eq!(sh.bpack.facet_mask_for_pack("a.py"), Some(1));
            assert_eq!(sh.bpack.facet_mask_for_pack("b.py"), Some(2));
            assert_eq!(sh.bpack.facet_mask_for_pack("base"), None);
        }
        reopened.compact_to_path(tok.as_ref(), &path).unwrap();
        assert_eq!(reopened.facet_mask_for_pack("user"), Some(1 << 17));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn compaction_preserves_recorded_at_aliases_and_over_64_distinct_packs() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_lossless_compact_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("many.bpack");

        let mut store = Store::new();
        let mut index = Index::new();
        for idx in 0..70usize {
            let pack_name = format!("src/mod_{idx:03}.rs");
            ingest_raw_facts(
                &mut store,
                &mut index,
                &tok,
                &[RawFact {
                    statement: format!("SymbolHandler{idx} processes batch queue {idx}."),
                    source_span: (0, 32),
                    aliases: if idx == 68 {
                        vec![("SymbolHandler68".to_string(), "キュー処理68".to_string())]
                    } else {
                        Vec::new()
                    },
                    title: Some(pack_name.clone()),
                }],
                &pack_name,
                19_000 + (idx as Day),
            );
        }
        write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open(&bp, None).unwrap();
        eng.compact_to_path(&tok, &bp).unwrap();

        // Verify all 70 distinct pack names, exact recorded_at dates, and alias survival
        let mut seen_packs = HashSet::new();
        let mut found_68 = false;
        for d in 0..eng.base().num_facts() {
            let pname = eng.base().fact_pack_name(d).unwrap().to_string();
            if pname == "src/mod_068.rs" {
                assert_eq!(eng.base().fact_recorded_day(d), Some(19_068));
                assert!(!eng.base().fact_alias_token_seqs(d).is_empty());
                found_68 = true;
            }
            seen_packs.insert(pname);
        }
        assert_eq!(seen_packs.len(), 70);
        assert!(found_68);

        let (alias_hits, _) = eng.search(&tok, "キュー処理68", &[], None, 4);
        assert!(!alias_hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tiered_merge_terminates_when_tail_level_saturates_at_u8_max() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_tier_sat_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = make_temp_bpack(
            &dir,
            &[
                "Base shard fact zero.",
                "Base shard fact one.",
                "Base shard fact two.",
                "Base shard fact three.",
                "Base shard fact four.",
                "Base shard fact five.",
                "Base shard fact six.",
                "Base shard fact seven.",
                "Base shard fact eight.",
                "Base shard fact nine.",
            ],
        );

        let mut eng = OverlayEngine::open(&bp, None).unwrap();
        // Start with a high fanout so flushing 3 shards does not trigger a merge yet.
        eng.set_lsm_config(LsmConfig {
            tier_merge_fanout: 8,
            size_tier_ratio: 1,
            max_shard_facts: 2,
        });

        for i in 0..3usize {
            eng.upsert_fact(
                &tok,
                &format!("Saturated shard {i} first fact."),
                "sat",
                None,
                vec![],
                None,
            )
            .unwrap();
            eng.upsert_fact(
                &tok,
                &format!("Saturated shard {i} second fact."),
                "sat",
                None,
                vec![],
                None,
            )
            .unwrap();
            eng.flush_delta_shard(&tok).unwrap();
        }
        assert_eq!(eng.shards.len(), 4);

        // Force all trailing shards to saturated level u8::MAX (255), with
        // combined_live (6) > max_shard_facts * (fanout - 1) (2 * 1 = 2).
        for sh in &mut eng.shards[1..] {
            sh.level = u8::MAX;
        }
        eng.set_lsm_config(LsmConfig {
            tier_merge_fanout: 2,
            size_tier_ratio: 1,
            max_shard_facts: 2,
        });

        let shard_id_before = eng.next_shard_id;
        let retired = eng
            .maybe_merge_tiered_shards_locked(&tok, &bp, &BuildOptions::default())
            .unwrap();
        for f in retired {
            let _ = std::fs::remove_file(f);
        }

        // Must terminate after a single pass without infinite loop or runaway shard creation.
        assert_eq!(eng.shards.len(), 4);
        assert!(eng.shards[1..].iter().all(|s| s.level == u8::MAX));
        assert_eq!(eng.next_shard_id - shard_id_before, 3);
        assert_eq!(eng.stats().base_live, 16);

        let (hits, _) = eng.search(&tok, "Saturated shard 2 second fact", &[], None, 4);
        assert!(!hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tiered_merge_terminates_when_partitioning_does_not_reduce_shard_count() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_tier_nonshrink_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = make_temp_bpack(
            &dir,
            &[
                "Anchor fact A.",
                "Anchor fact B.",
                "Anchor fact C.",
                "Anchor fact D.",
                "Anchor fact E.",
                "Anchor fact F.",
            ],
        );

        let mut eng = OverlayEngine::open(&bp, None).unwrap();
        eng.set_lsm_config(LsmConfig {
            tier_merge_fanout: 2,
            size_tier_ratio: 1,
            max_shard_facts: 1,
        });

        // Two flushes of 2 facts each trigger a merge of 2 L1 shards -> 4 L2 shards
        // (shard count increases rather than decreases). Must break immediately after L2
        // instead of cascading through L3..L255.
        for i in 0..2usize {
            eng.upsert_fact(
                &tok,
                &format!("Nonshrinking batch {i} item alpha."),
                "ns",
                None,
                vec![],
                None,
            )
            .unwrap();
            eng.upsert_fact(
                &tok,
                &format!("Nonshrinking batch {i} item beta."),
                "ns",
                None,
                vec![],
                None,
            )
            .unwrap();
            eng.flush_delta_shard(&tok).unwrap();
        }

        assert!(eng.shards[1..].iter().all(|s| s.level <= 2));
        assert_eq!(eng.stats().base_live, 10);

        let (hits, _) = eng.search(&tok, "Nonshrinking batch 1 item beta", &[], None, 4);
        assert!(!hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flush_memory_shard_waits_for_pending_compaction_without_data_loss() {
        check_flush(true);
    }

    #[test]
    fn flush_delta_shard_waits_for_pending_compaction_without_data_loss() {
        check_flush(false);
    }

    fn check_flush(memory: bool) {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue55_{memory}_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let base_path = dir.join("base.bpack");
        let tomb_path = dir.join("base.btomb");
        let wal_path = dir.join("base.bwal");

        let mut st = Store::new();
        let mut ix = Index::new();
        crate::ingest::ingest(
            &mut st,
            &mut ix,
            &babelea_core::atomize::SentenceAtomizer,
            tok.as_ref(),
            "Base fact alpha.",
            "base",
            10,
        );
        write_bpack(&base_path, &st, &ix, tok.as_ref(), &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open_with_wal(
            &base_path,
            Some(&tomb_path),
            Some(&wal_path),
            tok.as_ref(),
        )
        .unwrap();
        eng.append_memory_turn(
            tok.as_ref(),
            "s1",
            "t1",
            19810,
            "Bob: Keep the porcelain mug.",
        )
        .unwrap();
        eng.upsert_fact(tok.as_ref(), "Delta fact beta.", "live", None, vec![], None)
            .unwrap();

        assert!(eng
            .start_async_compaction(std::sync::Arc::clone(&tok), base_path.clone())
            .unwrap());
        assert!(eng.is_compacting());

        // Preserve both original write orders while the compactor owns its snapshot.
        let write_turn = |eng: &mut OverlayEngine| {
            eng.append_memory_turn(
                tok.as_ref(),
                "s1",
                "t2",
                19811,
                "Alice: Hide the emerald compass in the oak drawer.",
            )
            .unwrap();
        };
        let write_fact = |eng: &mut OverlayEngine, text: &str| {
            eng.upsert_fact(tok.as_ref(), text, "live", None, vec![], None)
                .unwrap();
        };
        if memory {
            write_turn(&mut eng);
            write_fact(&mut eng, "Concurrent fact gamma.");
            eng.flush_memory_shard(tok.as_ref()).unwrap();
        } else {
            write_fact(&mut eng, "Concurrent delta obsidian lantern.");
            write_turn(&mut eng);
            eng.flush_delta_shard(tok.as_ref()).unwrap();
        }
        assert!(!eng.is_compacting());
        assert!(eng.wait_compaction().unwrap().is_none());
        drop(eng);

        let reopened = OverlayEngine::open_with_wal(
            &base_path,
            Some(&tomb_path),
            Some(&wal_path),
            tok.as_ref(),
        )
        .unwrap();
        assert_eq!(reopened.stats().memory_turns, 2);
        let mp1 = reopened.memory_pack(
            tok.as_ref(),
            "porcelain mug",
            None,
            &MemoryConfig::default(),
        );
        assert!(
            mp1.hits.iter().any(|h| h.turn_id == "t1"),
            "pre-compaction turn t1 lost"
        );
        let mp2 = reopened.memory_pack(
            tok.as_ref(),
            "emerald compass",
            None,
            &MemoryConfig::default(),
        );
        assert!(
            mp2.hits.iter().any(|h| h.turn_id == "t2"),
            "concurrent turn t2 lost"
        );
        let (hits_beta, _) = reopened.search(tok.as_ref(), "Delta fact beta", &[], None, 4);
        assert!(!hits_beta.is_empty(), "pre-compaction fact beta lost");
        let (hits_gamma, _) = reopened.search(
            tok.as_ref(),
            if memory {
                "Concurrent fact gamma"
            } else {
                "obsidian lantern"
            },
            &[],
            None,
            4,
        );
        assert!(!hits_gamma.is_empty(), "concurrent fact lost");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tombstone_fact_reloads_shards_after_sibling_compaction_without_corrupting_btomb() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue53_compact_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("base.bpack");
        let tp = dir.join("base.btomb");
        let wp = dir.join("base.bwal");

        let mut store = Store::new();
        let mut index = Index::new();
        let a_ids = ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[RawFact {
                statement: "Alpha service listens on port 8080.".to_string(),
                source_span: (0, 35),
                aliases: Vec::new(),
                title: Some("alpha.rs".to_string()),
            }],
            "alpha",
            20_000,
        );
        let b_ids = ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[RawFact {
                statement: "Beta worker drains Redis queue.".to_string(),
                source_span: (0, 31),
                aliases: Vec::new(),
                title: Some("beta.rs".to_string()),
            }],
            "beta",
            20_000,
        );
        write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

        let mut agent_a = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        let mut agent_b = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();

        // Sibling B tombstones Alpha (dense_id=0), upserts Gamma, and compacts so Beta shifts to dense_id=0.
        assert!(agent_b.tombstone_fact(a_ids[0]).unwrap());
        let c_ids = agent_b
            .upsert_fact(
                &tok,
                "Gamma scheduler runs hourly.",
                "gamma",
                Some("gamma.rs"),
                vec![],
                None,
            )
            .unwrap();
        agent_b.compact_to_path(&tok, &bp).unwrap();
        assert_eq!(agent_b.stats().base_live, 2);

        // Stale Agent A calls tombstone_fact on old Alpha id: must reload gen-2 shards and NOT kill Beta!
        let _ = agent_a.tombstone_fact(a_ids[0]).unwrap();
        assert!(
            agent_a.is_fact_alive(b_ids[0]),
            "Beta must remain alive after stale Alpha tombstone"
        );
        assert!(agent_a.is_fact_alive(c_ids[0]), "Gamma must remain alive");

        // Agent A now tombstones Gamma (which only exists in gen-2): must succeed and preserve Beta.
        assert!(agent_a.tombstone_fact(c_ids[0]).unwrap());

        let reopened = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        assert!(
            reopened.is_fact_alive(b_ids[0]),
            "Beta must survive on disk"
        );
        assert!(
            !reopened.is_fact_alive(c_ids[0]),
            "Gamma must be tombstoned on disk"
        );
        assert_eq!(reopened.stats().base_live, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tombstone_fact_preserves_delete_for_sibling_wal_and_l1_shard() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue53_sibling_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("base.bpack");
        let tp = dir.join("base.btomb");
        let wp = dir.join("base.bwal");

        let mut store = Store::new();
        let mut index = Index::new();
        let base_ids = ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[RawFact {
                statement: "Seed anchor fact stays live.".to_string(),
                source_span: (0, 28),
                aliases: Vec::new(),
                title: Some("seed.rs".to_string()),
            }],
            "seed",
            20_000,
        );
        write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

        let mut agent_a = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        let mut agent_b = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();

        // 1) Sibling B appends a fact to .bwal (L0); Agent A deletes it without prior sync.
        let wal_ids = agent_b
            .upsert_fact(
                &tok,
                "Ephemeral sibling WAL fact.",
                "wal",
                Some("wal.rs"),
                vec![],
                None,
            )
            .unwrap();
        let _ = agent_a.tombstone_fact(wal_ids[0]).unwrap();
        assert!(agent_b.sync_external_changes(&tok).unwrap());
        assert!(
            !agent_b.is_fact_alive(wal_ids[0]),
            "sibling WAL delete must not be lost"
        );

        // 2) Sibling B flushes a new L1 shard; Agent A deletes it without prior sync.
        let l1_ids = agent_b
            .upsert_fact(
                &tok,
                "Flushed L1 shard fact.",
                "l1",
                Some("l1.rs"),
                vec![],
                None,
            )
            .unwrap();
        agent_b.flush_delta_shard(&tok).unwrap();
        assert!(agent_a.tombstone_fact(l1_ids[0]).unwrap());

        // 3) Synced API deletes a fresh sibling WAL fact and returns true accurately.
        let synced_ids = agent_b
            .upsert_fact(
                &tok,
                "Synced delete target fact.",
                "sync",
                Some("sync.rs"),
                vec![],
                None,
            )
            .unwrap();
        assert!(agent_a.tombstone_fact_synced(&tok, synced_ids[0]).unwrap());

        let reopened = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        assert!(reopened.is_fact_alive(base_ids[0]));
        assert!(!reopened.is_fact_alive(wal_ids[0]));
        assert!(!reopened.is_fact_alive(l1_ids[0]));
        assert!(!reopened.is_fact_alive(synced_ids[0]));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tombstone_fact_skips_redundant_btomb_and_wal_writes_on_already_dead_fact() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue53_redundant_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("base.bpack");
        let tp = dir.join("base.btomb");
        let wp = dir.join("base.bwal");

        let mut store = Store::new();
        let mut index = Index::new();
        let base_ids = ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[RawFact {
                statement: "Deprecated endpoint v1 removed.".to_string(),
                source_span: (0, 31),
                aliases: Vec::new(),
                title: Some("api.rs".to_string()),
            }],
            "api",
            20_000,
        );
        write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        assert!(eng.tombstone_fact(base_ids[0]).unwrap());

        let wal_len_after_first = std::fs::metadata(&wp).unwrap().len();
        let tomb_sig_after_first = file_signature(&tp);

        // Second tombstone on the already-dead fact must return false and avoid writing .btomb/.bwal.
        assert!(!eng.tombstone_fact(base_ids[0]).unwrap());
        assert_eq!(
            std::fs::metadata(&wp).unwrap().len(),
            wal_len_after_first,
            "must not append duplicate WAL_TAG_TOMBSTONE for already-dead fact"
        );
        assert_eq!(
            file_signature(&tp),
            tomb_sig_after_first,
            "must not rewrite .btomb for already-dead fact"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn anchor_changed_creates_clean_tombstone_without_applying_stale_dense_ids() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue56_anchor_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let base_path = make_temp_bpack(
            &dir,
            &[
                "Alpha cobalt prism is deprecated.",
                "Beta sapphire lighthouse remains active.",
            ],
        );
        let old_tomb_path = dir.join("base.btomb");
        let wal_path = dir.join("base.bwal");
        let compact_path = dir.join("compacted.bpack");
        let tok = O200kTokenizer::new();

        let mut eng =
            OverlayEngine::open_with_wal(&base_path, Some(&old_tomb_path), Some(&wal_path), &tok)
                .unwrap();

        // Tombstone dense_id 0 ("Alpha cobalt prism") in base.btomb.
        let alpha_id = (0..eng.base().num_facts())
            .find(|&d| {
                tok.decode(&eng.base().fact_tokens(d))
                    .contains("Alpha cobalt prism")
            })
            .map(|d| eng.base().fact_meta_v2(d).unwrap().fact_id_hash)
            .unwrap();
        assert!(eng.tombstone_fact(alpha_id).unwrap());
        assert!(old_tomb_path.exists());

        // Migrate to a new anchor path via auto-compact (anchor_changed = true).
        eng.set_auto_compact(1, compact_path.clone());
        eng.upsert_fact(
            &tok,
            "Gamma emerald observatory was added.",
            "live",
            None,
            Vec::new(),
            None,
        )
        .unwrap();
        drop(eng);

        // New anchor must have its own clean .btomb and must not apply old_tomb_path's dead dense_id 0.
        let new_tomb_path = compact_path.with_extension("btomb");
        assert!(new_tomb_path.exists());
        assert_eq!(
            Tombstone::load_from_path(&new_tomb_path)
                .unwrap()
                .dead_count(),
            0
        );

        let reopened = OverlayEngine::open(&compact_path, None).unwrap();
        let (alpha_hits, _) = reopened.search(&tok, "Alpha cobalt prism", &[], None, 4);
        assert!(
            alpha_hits.is_empty(),
            "tombstoned alpha fact should be excluded from compacted base"
        );
        let (beta_hits, _) = reopened.search(&tok, "Beta sapphire lighthouse", &[], None, 4);
        assert!(
            !beta_hits.is_empty(),
            "surviving beta fact must not be killed by stale dense_id 0 tombstone"
        );
        let (gamma_hits, _) = reopened.search(&tok, "Gamma emerald observatory", &[], None, 4);
        assert!(!gamma_hits.is_empty(), "new gamma fact must be present");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn persist_manifest_preserves_non_default_s0_tombstone_preventing_zombie_resurrection() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue56_manifest_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let base_path = make_temp_bpack(
            &dir,
            &[
                "Zombie crimson relic must stay dead.",
                "Living jade lantern stays visible.",
            ],
        );
        let tok = O200kTokenizer::new();

        // Open without an explicit primary tombstone_path (None).
        let mut eng = OverlayEngine::open(&base_path, None).unwrap();
        let zombie_id = (0..eng.base().num_facts())
            .find(|&d| {
                tok.decode(&eng.base().fact_tokens(d))
                    .contains("Zombie crimson relic")
            })
            .map(|d| eng.base().fact_meta_v2(d).unwrap().fact_id_hash)
            .unwrap();
        assert!(eng.tombstone_fact(zombie_id).unwrap());

        // Trigger persist_manifest_locked with shards.len() == 1 and empty mem_shards.
        eng.flush_memory_shard(&tok).unwrap();
        drop(eng);

        assert!(
            manifest_path_for(&base_path).exists(),
            ".bmanifest must be preserved so .s0.btomb is loaded on reopen"
        );

        let reopened = OverlayEngine::open(&base_path, None).unwrap();
        let (zombie_hits, _) = reopened.search(&tok, "Zombie crimson relic", &[], None, 4);
        assert!(
            zombie_hits.is_empty(),
            "tombstoned fact must not resurrect after reopen"
        );
        let (living_hits, _) = reopened.search(&tok, "Living jade lantern", &[], None, 4);
        assert!(
            !living_hits.is_empty(),
            "non-tombstoned fact must remain searchable"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_short_header_under_8_bytes_truncates_to_zero_and_recovers_writes() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_wal_short_hdr_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = make_temp_bpack(&dir, &["Base fact for short WAL header test."]);
        let wp = dir.join("short.bwal");

        // Simulate crash mid-header leaving 3 bytes (< 8B).
        std::fs::write(&wp, b"BWA").unwrap();
        assert_eq!(std::fs::metadata(&wp).unwrap().len(), 3);

        let mut eng = OverlayEngine::open_with_wal(&bp, None, Some(&wp), &tok).unwrap();
        assert_eq!(std::fs::metadata(&wp).unwrap().len(), 0);
        assert_eq!(eng.wal_read_offset, 0);

        eng.upsert_fact(
            &tok,
            "Recovered fact written after short header truncation.",
            "live",
            None,
            vec![],
            None,
        )
        .unwrap();
        drop(eng);

        let reopened = OverlayEngine::open_with_wal(&bp, None, Some(&wp), &tok).unwrap();
        assert_eq!(reopened.stats().delta_facts, 1);
        let (hits, _) = reopened.search(&tok, "short header truncation", &[], None, 4);
        assert!(!hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_corrupt_magic_returns_invalid_data() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_wal_bad_magic_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = make_temp_bpack(&dir, &["Base fact for corrupt WAL magic test."]);
        let wp = dir.join("corrupt.bwal");

        std::fs::write(&wp, b"BADMAGIC1234").unwrap();
        let err = match OverlayEngine::open_with_wal(&bp, None, Some(&wp), &tok) {
            Ok(_) => panic!("expected InvalidData for corrupt WAL magic"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_external_changes_truncates_torn_wal_tail_on_incremental_and_full_reload() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_wal_torn_sync_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("shared.bpack");
        let tp = dir.join("shared.btomb");
        let wp = dir.join("shared.bwal");

        let mut agent_a =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        let mut agent_b =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();

        // Incremental replay path: valid record from A + torn trailing bytes.
        agent_a
            .upsert_fact(
                &tok,
                "Incremental valid fact alpha.",
                "wal",
                None,
                vec![],
                None,
            )
            .unwrap();
        let valid_len_1 = std::fs::metadata(&wp).unwrap().len();
        {
            let mut f = OpenOptions::new().append(true).open(&wp).unwrap();
            f.write_all(&[WAL_TAG_UPSERT, 0xFF, 0x00, 0x00, 0x00, 0xDE, 0xAD])
                .unwrap();
            f.sync_data().unwrap();
        }
        assert!(std::fs::metadata(&wp).unwrap().len() > valid_len_1);

        assert!(agent_b.sync_external_changes(&tok).unwrap());
        assert_eq!(std::fs::metadata(&wp).unwrap().len(), valid_len_1);
        assert_eq!(agent_b.wal_read_offset, valid_len_1);

        // Subsequent append after torn-tail truncation must survive restart.
        agent_b
            .upsert_fact(
                &tok,
                "Post-truncation fact beta.",
                "wal",
                None,
                vec![],
                None,
            )
            .unwrap();
        let reopened_inc = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        assert_eq!(reopened_inc.stats().delta_facts, 2);

        // Full reload path: A compacts (rotates WAL/bpack), writes a new fact, then torn tail appears.
        agent_a.sync_external_changes(&tok).unwrap();
        agent_a.compact_to_path(&tok, &bp).unwrap();
        agent_a
            .upsert_fact(
                &tok,
                "Post-compact valid fact gamma.",
                "wal",
                None,
                vec![],
                None,
            )
            .unwrap();
        let valid_len_2 = std::fs::metadata(&wp).unwrap().len();
        {
            let mut f = OpenOptions::new().append(true).open(&wp).unwrap();
            f.write_all(&[WAL_TAG_UPSERT, 0x20, 0x00, 0x00, 0x00, 0xBA, 0xAD])
                .unwrap();
            f.sync_data().unwrap();
        }
        assert!(std::fs::metadata(&wp).unwrap().len() > valid_len_2);

        assert!(agent_b.sync_external_changes(&tok).unwrap());
        assert_eq!(std::fs::metadata(&wp).unwrap().len(), valid_len_2);
        assert_eq!(agent_b.wal_read_offset, valid_len_2);

        agent_b
            .upsert_fact(
                &tok,
                "Post-full-reload fact delta.",
                "wal",
                None,
                vec![],
                None,
            )
            .unwrap();
        let reopened_full = OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
        assert_eq!(reopened_full.stats().base_live, 2);
        assert_eq!(reopened_full.stats().delta_facts, 2);
        let (hits, _) = reopened_full.search(&tok, "Post-full-reload fact delta", &[], None, 4);
        assert!(!hits.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_compaction_syncs_external_changes_on_start() {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue52_sync_start_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("shared.bpack");
        let tp = dir.join("shared.btomb");
        let wp = dir.join("shared.bwal");

        let mut agent_a =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), tok.as_ref())
                .unwrap();
        let mut agent_b =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), tok.as_ref())
                .unwrap();

        agent_a
            .upsert_fact(
                tok.as_ref(),
                "Agent A initial fact alpha.",
                "a",
                None,
                vec![],
                None,
            )
            .unwrap();
        agent_b
            .upsert_fact(
                tok.as_ref(),
                "Agent B external fact cobalt.",
                "b",
                None,
                vec![],
                None,
            )
            .unwrap();
        agent_b
            .append_memory_turn(
                tok.as_ref(),
                "s_b",
                "tb1",
                20020,
                "User: Remember obsidian key.",
            )
            .unwrap();

        // Agent A starts async compaction without a manual sync_external_changes call.
        assert!(agent_a
            .start_async_compaction(std::sync::Arc::clone(&tok), bp.clone())
            .unwrap());
        let stats = agent_a.wait_compaction().unwrap().expect(
            "compaction should commit when no concurrent external write occurred after start",
        );
        assert_eq!(
            stats.base_live, 2,
            "external Agent B fact must be synced before snapshot"
        );
        assert_eq!(
            stats.memory_turns, 1,
            "external Agent B turn must be synced before snapshot"
        );

        let (hits, _) = agent_a.search(tok.as_ref(), "external fact cobalt", &[], None, 4);
        assert!(!hits.is_empty());
        let mp = agent_a.memory_pack(tok.as_ref(), "obsidian key", None, &MemoryConfig::default());
        assert_eq!(mp.hits.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_compaction_discards_stale_output_on_external_flush_or_tombstone() {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue52_conflict_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("shared.bpack");
        let tp = dir.join("shared.btomb");
        let wp = dir.join("shared.bwal");

        let mut agent_a =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), tok.as_ref())
                .unwrap();
        let base_ids = agent_a
            .upsert_fact(
                tok.as_ref(),
                "Base fact quartz stays or dies.",
                "base",
                None,
                vec![],
                None,
            )
            .unwrap();
        agent_a.compact_to_path(tok.as_ref(), &bp).unwrap();

        let mut agent_b =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), tok.as_ref())
                .unwrap();

        // Sub-case A: external compaction + WAL rotation while Agent A's async compaction is in flight.
        agent_a
            .upsert_fact(
                tok.as_ref(),
                "Agent A delta fact amber.",
                "a",
                None,
                vec![],
                None,
            )
            .unwrap();
        assert!(agent_a
            .start_async_compaction(std::sync::Arc::clone(&tok), bp.clone())
            .unwrap());

        agent_b
            .upsert_fact(
                tok.as_ref(),
                "Agent B concurrent flush fact emerald.",
                "b",
                None,
                vec![],
                None,
            )
            .unwrap();
        agent_b.compact_to_path(tok.as_ref(), &bp).unwrap();

        let res_a = agent_a.wait_compaction().unwrap();
        assert!(
            res_a.is_none(),
            "stale async compaction must be discarded on external compaction/WAL rotation"
        );
        assert!(!agent_a.is_compacting());
        // No staged .async. temp files should be left behind.
        for entry in std::fs::read_dir(&dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(!name.contains(".async."), "staged temp file leaked: {name}");
        }
        assert!(agent_a.sync_external_changes(tok.as_ref()).unwrap());
        let (hits_b, _) =
            agent_a.search(tok.as_ref(), "concurrent flush fact emerald", &[], None, 4);
        assert!(
            !hits_b.is_empty(),
            "Agent B's compacted fact must not be overwritten"
        );

        // Sub-case B: external .btomb update while Agent A's async compaction is in flight.
        agent_a
            .upsert_fact(
                tok.as_ref(),
                "Agent A delta fact topaz.",
                "a",
                None,
                vec![],
                None,
            )
            .unwrap();
        assert!(agent_a
            .start_async_compaction(std::sync::Arc::clone(&tok), bp.clone())
            .unwrap());

        assert!(agent_b.tombstone_fact(base_ids[0]).unwrap());

        let res_b = agent_a.wait_compaction().unwrap();
        assert!(
            res_b.is_none(),
            "stale async compaction must be discarded when external .btomb changed"
        );
        assert!(!agent_a.is_compacting());
        assert!(agent_a.sync_external_changes(tok.as_ref()).unwrap());
        let (hits_dead, _) = agent_a.search(tok.as_ref(), "Base fact quartz", &[], None, 4);
        assert!(
            hits_dead.iter().all(|h| h.fact_id != base_ids[0]),
            "external tombstone must not be clobbered"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn async_compaction_retains_pending_on_rename_failure_and_retires_old_manifest_shards() {
        let tok = std::sync::Arc::new(O200kTokenizer::new());
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue52_retry_retire_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("multi.bpack");
        let tp = dir.join("multi.btomb");
        let wp = dir.join("multi.bwal");

        let mut eng =
            OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), tok.as_ref())
                .unwrap();
        eng.lsm_config.max_shard_facts = 2;
        for i in 0..5 {
            eng.upsert_fact(
                tok.as_ref(),
                &format!("Partitioned fact item {i} with distinct token alpha{i}."),
                "part",
                None,
                vec![],
                None,
            )
            .unwrap();
        }
        eng.compact_to_path(tok.as_ref(), &bp).unwrap();
        let mpath = manifest_path_for(&bp);
        assert!(
            mpath.exists(),
            "multi-shard compaction should write .bmanifest"
        );
        let old_m = Bmanifest::load_from_path(&mpath).unwrap();
        assert!(
            old_m.entries.len() > 1,
            "expected multiple shards in manifest"
        );
        let old_extra_paths: Vec<PathBuf> = old_m
            .entries
            .iter()
            .skip(1)
            .map(|e| dir.join(&e.bpack_rel))
            .collect();
        for p in &old_extra_paths {
            assert!(
                p.exists(),
                "extra shard must exist before async consolidation"
            );
        }

        // Now raise max_shard_facts so async compaction consolidates into 1 shard and retires old manifest shards.
        eng.lsm_config.max_shard_facts = 100;
        assert!(eng
            .start_async_compaction(std::sync::Arc::clone(&tok), bp.clone())
            .unwrap());

        // Wait until background thread finishes staging.
        loop {
            let done = eng
                .pending_compaction
                .as_ref()
                .and_then(|p| p.job.as_ref())
                .is_some_and(|j| match j {
                    CompactionJob::Running(h) => h.is_finished(),
                    CompactionJob::Ready(_) => true,
                });
            if done {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        // Simulate a transient rename failure by moving the staged anchor file aside temporarily.
        let staged_anchor = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("multi.bpack.async.") && n.ends_with(".tmp"))
            })
            .expect("staged anchor temp file should exist");
        let hidden_staged = dir.join("staged_backup.tmp");
        std::fs::rename(&staged_anchor, &hidden_staged).unwrap();

        let err = eng.wait_compaction();
        assert!(err.is_err(), "rename failure must return Err");
        assert!(
            eng.is_compacting(),
            "pending_compaction must NOT be consumed when rename fails"
        );

        // Restore staged file and retry wait_compaction: should succeed cleanly and retire old manifest shards.
        std::fs::rename(&hidden_staged, &staged_anchor).unwrap();
        let stats = eng
            .wait_compaction()
            .unwrap()
            .expect("retry after transient failure should succeed");
        assert!(!eng.is_compacting());
        assert_eq!(stats.base_live, 5);
        assert!(
            !mpath.exists(),
            "single-shard consolidation should remove .bmanifest"
        );
        for p in &old_extra_paths {
            assert!(!p.exists(), "old manifest shard {:?} must be retired", p);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn issue_57_has_nonassertive_ja_ending_edge_cases() {
        // Assertive adjectives ending in らしい must NOT be treated as non-assertive hearsay.
        assert!(!has_nonassertive_ja_ending("この仕様は新しいです。"));
        assert!(!has_nonassertive_ja_ending("この現象は珍しい。"));
        assert!(!has_nonassertive_ja_ending("この機能は素晴らしい。"));
        assert!(!has_nonassertive_ja_ending(
            "本番環境は東京リージョンに配置されている。"
        ));

        // Non-assertive negative / conjectural / quoted endings must be detected.
        assert!(has_nonassertive_ja_ending("東京じゃなかった。"));
        assert!(has_nonassertive_ja_ending("東京じゃなさそうです。"));
        assert!(has_nonassertive_ja_ending("東京ではありませんでした。"));
        assert!(has_nonassertive_ja_ending("東京じゃありませんでした。"));
        assert!(has_nonassertive_ja_ending("「東京ではない。」"));
        assert!(has_nonassertive_ja_ending("「移転したらしい」"));
    }

    #[test]
    fn pack_and_overlay_preserve_explicit_coverage_queries() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_coverage_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("base.bpack");
        let mut store = Store::new();
        let mut index = Index::new();
        for stmt in [
            "Widget::verify covers Widget::run.",
            "Widget::verify covers Widget::stop.",
            "Widget is defined in widget at line 1 as a struct.",
            "Widget::verify is defined in widget at line 2 as a test.",
        ] {
            crate::ingest::ingest(
                &mut store,
                &mut index,
                &babelea_core::atomize::SentenceAtomizer,
                &tok,
                stmt,
                "code",
                10,
            );
        }
        write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();
        let engine = OverlayEngine::open(&bp, None).unwrap();
        let pack = &engine.shards[0].bpack;
        for (query, expected) in [("Widget", 1), ("Widget coverage", 2)] {
            let (hits, _) = crate::reasoning::search_bpack_extended(
                pack, &tok, None, query, None, None, 8, false,
            );
            let (overlay, _) = engine.search(&tok, query, &[], None, 8);
            for texts in [
                hits.iter()
                    .map(|h| tok.decode(&pack.fact_tokens(h.dense_id)))
                    .collect::<Vec<_>>(),
                overlay.iter().map(|h| engine.hit_text(&tok, h)).collect(),
            ] {
                assert_eq!(
                    texts.iter().filter(|s| s.contains(" covers ")).count(),
                    expected,
                    "{texts:?}"
                );
                if expected == 1 {
                    assert!(texts[0].contains("as a struct."), "{texts:?}");
                }
            }
        }
        drop(engine);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn issue_57_search_l0_delta_single_anchor_boost_and_superseded_shadowing() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue57_search_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("base.bpack");

        let mut st = Store::new();
        let mut ix = Index::new();
        let base_ids = crate::ingest::ingest(
            &mut st,
            &mut ix,
            &babelea_core::atomize::SentenceAtomizer,
            &tok,
            "Legacy gateway routes traffic to alpha-node.",
            "net",
            10,
        );
        write_bpack(&bp, &st, &ix, &tok, &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open(&bp, None).unwrap();
        // Verify OverlayEngine::open acquired the store lock (creating `<bp>.lock`).
        assert!(
            PathBuf::from(format!("{}.lock", bp.display())).exists(),
            "OverlayEngine::open must acquire StoreLockGuard"
        );

        // 1) L0 delta anchor boost must be applied only once (+4.0 per matched anchor).
        eng.upsert_fact(
            &tok,
            "Primary cache cluster uses Valkey sentinel.",
            "cache",
            None,
            vec![],
            None,
        )
        .unwrap();
        let (no_anc, _) = eng.search(&tok, "Valkey sentinel", &[], None, 4);
        let (with_anc, _) = eng.search(&tok, "Valkey sentinel", &["Primary".to_string()], None, 4);
        let sc_no = no_anc
            .iter()
            .find(|h| matches!(h.source, OverlaySource::Delta))
            .unwrap()
            .score;
        let sc_yes = with_anc
            .iter()
            .find(|h| matches!(h.source, OverlaySource::Delta))
            .unwrap()
            .score;
        let diff = sc_yes - sc_no;
        assert!(
            (diff - 4.0).abs() < 1e-6,
            "expected single +4.0 anchor boost on L0 delta, got diff={diff} (no={sc_no}, yes={sc_yes})"
        );

        // 2) An L0 delta record marked `superseded_by` must shadow an older un-tombstoned shard copy.
        let mut shadowed = st.get(base_ids[0]).unwrap().clone();
        shadowed.superseded_by = Some(999_999);
        eng.delta_store.insert(shadowed);
        let (hits, _) = eng.search(&tok, "Legacy gateway alpha-node", &[], None, 8);
        assert!(
            hits.iter().all(|h| h.fact_id != base_ids[0]),
            "L0 superseded_by must shadow older shard hit"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn issue_57_session_turn_preserves_resident_anchors_and_no_empty_token_leak() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue57_sess_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("sess.bpack");

        let mut eng = OverlayEngine::open_or_create_with_wal(&bp, None, None, &tok).unwrap();
        let ids1 = eng
            .upsert_fact(
                &tok,
                "Billing service runs on port 8443.",
                "billing",
                None,
                vec![],
                None,
            )
            .unwrap();
        let ids2 = eng
            .upsert_fact(
                &tok,
                "Auth service validates JWT tokens.",
                "auth",
                None,
                vec![],
                None,
            )
            .unwrap();

        assert!(eng.pin_session_anchor("s1", ids1[0]));
        assert!(eng.pin_session_anchor("s1", ids2[0]));

        // Low-budget turn cannot fit both resident anchors, but must NOT permanently delete them.
        let _low = eng.session_turn(&tok, "s1", "billing port", 4, 0.5, 8);
        assert_eq!(
            eng.sessions.get("s1").unwrap().resident_anchors.len(),
            2,
            "low-budget turn must preserve all alive resident_anchors"
        );

        let full = eng.session_turn(&tok, "s1", "billing port", 256, 0.5, 8);
        assert!(full.resident_prefix_text.contains("8443"));
        assert!(full.resident_prefix_text.contains("JWT"));

        // Preconscious delta repack must not charge used_tokens for empty cleaned sentences.
        let _ = eng.upsert_fact(&tok, "[CURRENT 2026-12-01]", "meta", None, vec![], None);
        let pre = eng.preconscious_delta_repack(&tok, "s_empty", "2026-12-01", None, 64, 8);
        if pre.delta_slots.is_empty() {
            assert_eq!(
                pre.delta_tokens, 0,
                "empty cleaned slot must not charge delta_tokens"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn issue_82_overlay_stigmergic_wave1_blocks_attr_trap_u4_trap_and_weak_single_word_boost() {
        let dir = std::env::temp_dir().join(format!(
            "babelea_overlay_issue82_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tok = O200kTokenizer::new();

        let p_primary = make_temp_bpack(
            &dir,
            &[
                "青い折りたたみ傘の在庫は stock_umbrella_01 で管理されている。",
                "赤いレインコートは雨天用ギアである。",
                "黒いバックパックは防水仕様である。",
                "決済APIの担当者は高橋であり、handle_checkout を保守している。",
                "認証APIの担当者は佐藤である。",
                "通知APIの担当者は鈴木である。",
                "共通設定は cfg_loader_01 を呼び出す。",
                "共通設定のバックアップ手順。",
                "共通設定の履歴ログ。",
                "共通設定の監視アラート。",
            ],
        );

        let peer_dir = dir.join("peer");
        std::fs::create_dir_all(&peer_dir).unwrap();
        let p_peer = make_temp_bpack(
            &peer_dir,
            &[
                "stock_umbrella_01 connects to warehouse-east-03 with 42 units.",
                "fn handle_checkout calls charge_stripe_gateway.",
                "fn cfg_loader_01 loads default_timeout_ms from disk.",
            ],
        );

        let mut eng = OverlayEngine::open(&p_primary, None).unwrap();
        eng.add_peer_mount(
            "downstream",
            crate::federated::PackDomain::Code,
            OverlayEngine::open(&p_peer, None).unwrap(),
        );

        let price_trap = eng.stigmergic_pack(
            &tok,
            "青い折りたたみ傘の値段はいくらですか？",
            &[],
            200,
            12,
            3,
        );
        assert!(price_trap.passthrough, "price attr_trap must passthrough");
        assert_eq!(
            price_trap.waves_fired, 0,
            "price attr_trap must not fire waves"
        );
        assert!(price_trap.slots.is_empty());

        let poss_trap = eng.stigmergic_pack(
            &tok,
            "決済APIの担当者の自宅住所はどこですか？",
            &[],
            200,
            12,
            3,
        );
        assert!(poss_trap.passthrough, "U4 possessive trap must passthrough");
        assert_eq!(
            poss_trap.waves_fired, 0,
            "U4 possessive trap must not fire waves"
        );
        assert!(poss_trap.slots.is_empty());

        let weak_single = eng.stigmergic_pack(&tok, "設定 ランチ 音楽", &[], 200, 12, 3);
        assert!(
            weak_single.passthrough,
            "weak single-word match with raw_sc < 1.5 must passthrough, got: {:?}",
            weak_single.slots
        );
        assert_eq!(
            weak_single.waves_fired, 0,
            "weak single-word match must not fire waves"
        );
        assert!(weak_single.slots.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn issue_84_overlay_suppresses_phonetic_fallback_on_exact_lexical_match_and_dedups_delta() {
        let tok = O200kTokenizer::new();
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue84_phon_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let bp = dir.join("base.bpack");

        let mut store = Store::new();
        let mut index = Index::new();
        for stmt in [
            "Stripe billing webhook verifies signatures before dispatch.",
            "カメラのストラップを新しいものに交換しました。",
            "EDINET提出書類の全角数字を正規化します。",
            "アイデンティティ管理システムを更新しました。",
        ] {
            ingest_raw_facts(
                &mut store,
                &mut index,
                &tok,
                &[RawFact {
                    statement: stmt.to_string(),
                    source_span: (0, stmt.len()),
                    aliases: Vec::new(),
                    title: None,
                }],
                "docs",
                20_100,
            );
        }
        write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

        let mut eng = OverlayEngine::open(&bp, None).unwrap();

        // 1) Exact lexical match for "Stripe" must suppress cross-script phonetic fallback to "ストラップ".
        let (hits_stripe, _) = eng.search(&tok, "Stripe billing webhook", &[], None, 10);
        assert!(
            hits_stripe
                .iter()
                .any(|h| eng.hit_text(&tok, h).contains("Stripe billing webhook")),
            "exact English match must be returned"
        );
        assert!(
            !hits_stripe
                .iter()
                .any(|h| eng.hit_text(&tok, h).contains("ストラップ")),
            "phonetic fallback must be suppressed when Stripe has an exact lexical match"
        );

        // 2) Lowercase "edinet" must not phonetically drag in "アイデンティティ".
        let (hits_edinet, _) = eng.search(&tok, "edinet 全角数字", &[], None, 10);
        assert!(
            !hits_edinet
                .iter()
                .any(|h| eng.hit_text(&tok, h).contains("アイデンティティ")),
            "lowercase edinet must not match アイデンティティ"
        );

        // 3) L0 delta_store cross-script phonetic scoring must not double-count a single target skeleton.
        eng.upsert_fact(
            &tok,
            "バックアップを毎晩実行します。",
            "ops",
            None,
            vec![],
            None,
        )
        .unwrap();
        let (h_single, _) = eng.search(&tok, "backup", &[], None, 5);
        let (h_multi, _) = eng.search(&tok, "backup backups", &[], None, 5);
        let sc_single = h_single
            .iter()
            .find(|h| eng.hit_text(&tok, h).contains("バックアップ"))
            .map(|h| h.score)
            .unwrap();
        let sc_multi = h_multi
            .iter()
            .find(|h| eng.hit_text(&tok, h).contains("バックアップ"))
            .map(|h| h.score)
            .unwrap();
        assert!(
            (sc_single - sc_multi).abs() < 1e-9,
            "L0 delta phonetic hit must not double-count same target skeleton: single={sc_single} vs multi={sc_multi}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
