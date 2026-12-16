//! Phase 7B (Sub-Issue #29): Sub-10µs Model-Free Draft Continuation Tree Builder.
//!
//! Implements a zero-model, lossless speculative decoding draft tree generator
//! inspired by REST (`arXiv:2311.08252`) and SAM-Decoding (`arXiv:2411.10666`),
//! operating directly over pre-tokenized BPE [`TokenId`] sequences from active
//! evidence facts and `.bpack` `u24` `TokenArena` blocks (`Bpack::fact_tokens_into`).
//!
//! Given the trailing suffix (`2..=8` BPE tokens) of the active generation prefix,
//! [`build_continuation_draft_tree`] locates the longest matching suffix in `< 10µs`
//! with zero heap allocations and constructs a flat parent-indexed
//! [`ContinuationDraftTree`] (`max_depth <= 16`, `max_branch <= 4`) ready for
//! single-pass parallel tree-attention verification.

use crate::bpack::Bpack;
use crate::fact::{FactId, TokenId};
use crate::store::Store;

/// Minimum suffix match window in BPE tokens.
pub const MIN_SUFFIX_TOKENS: usize = 2;
/// Maximum suffix match window in BPE tokens.
pub const MAX_SUFFIX_TOKENS: usize = 8;
/// Hard ceiling on continuation tree depth.
pub const MAX_DRAFT_DEPTH: usize = 16;
/// Hard ceiling on outgoing branches per tree node.
pub const MAX_DRAFT_BRANCH: usize = 4;
/// Fixed stack capacity of [`ContinuationDraftTree`] (supports 128-bit causal attention masks).
pub const MAX_TREE_NODES: usize = 128;

const ARENA_SENTINEL: TokenId = u32::MAX;
const NO_POS: u32 = u32::MAX;
const HASH_BITS: u32 = 12;
const HASH_BUCKETS: usize = 1 << HASH_BITS; // 4,096 buckets (16 KiB L1-resident table)
const HASH_MASK: usize = HASH_BUCKETS - 1;
const MAX_CHAIN_PROBES: usize = 128;
const MAX_MATCH_CANDIDATES: usize = 32;
const MAX_FALLBACK_CANDIDATES: usize = 8;

/// Configuration for [`build_continuation_draft_tree`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftTreeConfig {
    /// Minimum suffix length required to trigger a draft continuation (`2..=8`).
    pub min_suffix_len: usize,
    /// Maximum suffix length matched against indexed evidence (`min_suffix_len..=8`).
    pub max_suffix_len: usize,
    /// Maximum continuation depth emitted into the tree (`1..=16`).
    pub max_depth: usize,
    /// Maximum branching factor at the root and every internal node (`1..=4`).
    pub max_branch: usize,
    /// Maximum total candidate nodes emitted in a single draft tree (`1..=128`).
    pub max_nodes: usize,
}

impl Default for DraftTreeConfig {
    fn default() -> Self {
        Self {
            min_suffix_len: MIN_SUFFIX_TOKENS,
            max_suffix_len: MAX_SUFFIX_TOKENS,
            max_depth: MAX_DRAFT_DEPTH,
            max_branch: MAX_DRAFT_BRANCH,
            max_nodes: 64,
        }
    }
}

impl DraftTreeConfig {
    pub fn with_suffix_window(mut self, min_len: usize, max_len: usize) -> Self {
        let lo = min_len.clamp(MIN_SUFFIX_TOKENS, MAX_SUFFIX_TOKENS);
        let hi = max_len.clamp(lo, MAX_SUFFIX_TOKENS);
        self.min_suffix_len = lo;
        self.max_suffix_len = hi;
        self
    }

    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth.clamp(1, MAX_DRAFT_DEPTH);
        self
    }

    pub fn with_max_branch(mut self, max_branch: usize) -> Self {
        self.max_branch = max_branch.clamp(1, MAX_DRAFT_BRANCH);
        self
    }

    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes.clamp(1, MAX_TREE_NODES);
        self
    }

    #[inline]
    fn sanitized(self) -> Self {
        let min_s = self.min_suffix_len.clamp(MIN_SUFFIX_TOKENS, MAX_SUFFIX_TOKENS);
        let max_s = self.max_suffix_len.clamp(min_s, MAX_SUFFIX_TOKENS);
        Self {
            min_suffix_len: min_s,
            max_suffix_len: max_s,
            max_depth: self.max_depth.clamp(1, MAX_DRAFT_DEPTH),
            max_branch: self.max_branch.clamp(1, MAX_DRAFT_BRANCH),
            max_nodes: self.max_nodes.clamp(1, MAX_TREE_NODES),
        }
    }
}

/// One candidate BPE token node inside a flat [`ContinuationDraftTree`].
///
/// Nodes are topologically ordered (`parent < index as i16`), enabling single-pass
/// parallel tree-attention mask construction without pointer chasing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftNode {
    /// Candidate BPE token ID at this tree position.
    pub token: TokenId,
    /// Parent node index in [`ContinuationDraftTree::nodes`], or `-1` for depth-1 root children.
    pub parent: i16,
    /// 1-based continuation depth (`1..=max_depth`).
    pub depth: u8,
    /// Number of matching evidence occurrences supporting this prefix path.
    pub support_count: u16,
    /// 0-based ordinal of the primary supporting evidence fact in [`DraftTreeArena`].
    pub source_fact_ord: u16,
}

/// Zero-heap-churn flat draft continuation tree ready for parallel tree-attention verification.
#[derive(Clone, Debug)]
pub struct ContinuationDraftTree {
    nodes: [DraftNode; MAX_TREE_NODES],
    len: u16,
    matched_suffix_len: u8,
    max_depth_reached: u8,
}

impl Default for ContinuationDraftTree {
    fn default() -> Self {
        Self::empty()
    }
}

impl ContinuationDraftTree {
    /// Construct an empty stack-resident draft tree with zero heap allocations.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            nodes: [DraftNode {
                token: 0,
                parent: -1,
                depth: 0,
                support_count: 0,
                source_fact_ord: 0,
            }; MAX_TREE_NODES],
            len: 0,
            matched_suffix_len: 0,
            max_depth_reached: 0,
        }
    }

    /// Reset the tree in O(1) time without zeroing unused capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.matched_suffix_len = 0;
        self.max_depth_reached = 0;
    }

    /// Active slice of topologically ordered draft nodes.
    #[inline]
    pub fn nodes(&self) -> &[DraftNode] {
        &self.nodes[..self.len as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Length (`2..=8`, or `0` when empty) of the longest prefix suffix matched in the arena.
    #[inline]
    pub fn matched_suffix_len(&self) -> usize {
        self.matched_suffix_len as usize
    }

    /// Maximum continuation depth present among emitted nodes.
    #[inline]
    pub fn max_depth_reached(&self) -> usize {
        self.max_depth_reached as usize
    }

    /// Iterate `(node_index, &DraftNode)` for direct children of `parent_idx` (`-1` for root).
    pub fn children_of(&self, parent_idx: i16) -> impl Iterator<Item = (usize, &DraftNode)> {
        self.nodes()
            .iter()
            .enumerate()
            .filter(move |(_, n)| n.parent == parent_idx)
    }

    /// Build a 128-bit causal ancestor bitmask for `node_idx` in parallel tree attention:
    /// bit `j` is `1` iff node `j` lies on the root-to-`node_idx` path (inclusive).
    #[inline]
    pub fn attention_ancestor_mask(&self, node_idx: usize) -> u128 {
        if node_idx >= self.len() {
            return 0;
        }
        let mut mask = 0u128;
        let mut cur = node_idx as i16;
        while cur >= 0 {
            let idx = cur as usize;
            mask |= 1u128 << idx;
            cur = self.nodes[idx].parent;
        }
        mask
    }

    /// Lossless greedy tree-verification oracle: walks the draft tree matching
    /// `oracle_continuation` step-by-step from `parent = -1` and returns the number
    /// of consecutively accepted draft tokens (`0..=max_depth`).
    pub fn verify_greedy_continuation(&self, oracle_continuation: &[TokenId]) -> usize {
        let active = self.nodes();
        if active.is_empty() || oracle_continuation.is_empty() {
            return 0;
        }
        let mut cur_parent: i16 = -1;
        let mut accepted = 0usize;
        for &target_tok in oracle_continuation {
            let mut next_parent: Option<i16> = None;
            for (idx, node) in active.iter().enumerate() {
                if node.parent == cur_parent && node.token == target_tok {
                    next_parent = Some(idx as i16);
                    break;
                }
            }
            match next_parent {
                Some(p) => {
                    cur_parent = p;
                    accepted += 1;
                }
                None => break,
            }
        }
        accepted
    }
}

#[inline]
fn hash_bigram(t0: TokenId, t1: TokenId) -> usize {
    let combined = ((t0 as u64) << 32) | (t1 as u64);
    let mixed = combined.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((mixed >> (64 - HASH_BITS)) as usize) & HASH_MASK
}

/// Pre-indexed contiguous BPE token arena for `< 10µs` longest-suffix continuation lookup.
#[derive(Clone, Debug)]
pub struct DraftTreeArena {
    tokens: Vec<TokenId>,
    fact_ord_by_pos: Vec<u16>,
    prev_pos: Vec<u32>,
    head: Vec<u32>,
    dirty_buckets: Vec<u16>,
    fact_count: u16,
    scratch: Vec<TokenId>,
}

impl Default for DraftTreeArena {
    fn default() -> Self {
        Self::new()
    }
}

impl DraftTreeArena {
    pub fn new() -> Self {
        Self::with_capacity(32, 1024)
    }

    pub fn with_capacity(expected_facts: usize, expected_tokens: usize) -> Self {
        let cap = expected_tokens.saturating_add(expected_facts).max(64);
        Self {
            tokens: Vec::with_capacity(cap),
            fact_ord_by_pos: Vec::with_capacity(cap),
            prev_pos: Vec::with_capacity(cap),
            head: vec![NO_POS; HASH_BUCKETS],
            dirty_buckets: Vec::with_capacity(256),
            fact_count: 0,
            scratch: Vec::with_capacity(128),
        }
    }

    /// O(used_buckets) zero-deallocation reset for per-turn reuse.
    pub fn clear(&mut self) {
        for &b in &self.dirty_buckets {
            self.head[b as usize] = NO_POS;
        }
        self.dirty_buckets.clear();
        self.tokens.clear();
        self.fact_ord_by_pos.clear();
        self.prev_pos.clear();
        self.fact_count = 0;
    }

    #[inline]
    pub fn num_facts(&self) -> usize {
        self.fact_count as usize
    }

    #[inline]
    pub fn num_tokens(&self) -> usize {
        self.tokens
            .iter()
            .filter(|&&t| t != ARENA_SENTINEL)
            .count()
    }

    /// Append a pre-encoded BPE token block into the arena and index all internal 2-token bigrams.
    pub fn push_fact_tokens(&mut self, block: &[TokenId]) -> Option<u16> {
        if block.is_empty() || self.fact_count == u16::MAX {
            return None;
        }
        if self.tokens.len().saturating_add(block.len() + 2) >= (u32::MAX as usize) {
            return None;
        }
        let ord = self.fact_count;
        self.fact_count += 1;

        if !self.tokens.is_empty() {
            self.tokens.push(ARENA_SENTINEL);
            self.fact_ord_by_pos.push(ord);
            self.prev_pos.push(NO_POS);
        }

        let start = self.tokens.len();
        for &tok in block {
            let safe_tok = if tok == ARENA_SENTINEL {
                ARENA_SENTINEL - 1
            } else {
                tok
            };
            self.tokens.push(safe_tok);
            self.fact_ord_by_pos.push(ord);
            self.prev_pos.push(NO_POS);
        }
        let end = self.tokens.len();

        // Index every bigram `(tokens[i - 1], tokens[i])` that has at least 1 continuation token
        // (`i + 1 < end`) within the same fact block. Iterate in reverse so earlier occurrences
        // in higher-priority facts sit nearer the head of the hash chain.
        if end.saturating_sub(start) >= 3 {
            for i in ((start + 1)..(end - 1)).rev() {
                let bucket = hash_bigram(self.tokens[i - 1], self.tokens[i]);
                let prev = self.head[bucket];
                if prev == NO_POS {
                    self.dirty_buckets.push(bucket as u16);
                }
                self.prev_pos[i] = prev;
                self.head[bucket] = i as u32;
            }
        }
        Some(ord)
    }

    /// Build an arena from arbitrary pre-tokenized slices.
    pub fn from_token_slices<S: AsRef<[TokenId]>>(slices: &[S]) -> Self {
        let total: usize = slices.iter().map(|s| s.as_ref().len()).sum();
        let mut arena = Self::with_capacity(slices.len(), total);
        for s in slices {
            arena.push_fact_tokens(s.as_ref());
        }
        arena
    }

    /// Index active evidence facts from an in-memory [`Store`].
    pub fn extend_from_store(&mut self, store: &Store, fact_ids: &[FactId]) {
        for &id in fact_ids {
            if let Some(fact) = store.get(id) {
                self.push_fact_tokens(&fact.block.tokens);
            }
        }
    }

    /// Build an arena directly from active [`Store`] facts.
    pub fn from_store_facts(store: &Store, fact_ids: &[FactId]) -> Self {
        let mut arena = Self::with_capacity(fact_ids.len(), fact_ids.len() * 32);
        arena.extend_from_store(store, fact_ids);
        arena
    }

    /// Zero-allocation read & indexing directly from `.bpack` `TokenArena` (`u24` or `u32`)
    /// via [`Bpack::fact_tokens_into`].
    pub fn extend_from_bpack(&mut self, bpack: &Bpack, dense_ids: &[u32]) {
        let mut buf = std::mem::take(&mut self.scratch);
        for &dense_id in dense_ids {
            bpack.fact_tokens_into(dense_id, &mut buf);
            if !buf.is_empty() {
                self.push_fact_tokens(&buf);
            }
        }
        buf.clear();
        self.scratch = buf;
    }

    /// Build an arena directly from `.bpack` dense fact IDs.
    pub fn from_bpack(bpack: &Bpack, dense_ids: &[u32]) -> Self {
        let mut arena = Self::with_capacity(dense_ids.len(), dense_ids.len() * 32);
        arena.extend_from_bpack(bpack, dense_ids);
        arena
    }
}

#[derive(Clone, Copy, Default)]
struct MatchHit {
    cont_pos: u32,
    fact_ord: u16,
    first_tok: TokenId,
    freq: u16,
}

#[inline]
fn insert_continuation_path(
    arena_tokens: &[TokenId],
    cfg: &DraftTreeConfig,
    hit: MatchHit,
    out: &mut ContinuationDraftTree,
    first_child: &mut [i16; MAX_TREE_NODES + 1],
    next_sibling: &mut [i16; MAX_TREE_NODES],
    child_count: &mut [u8; MAX_TREE_NODES + 1],
) {
    let root_slot = MAX_TREE_NODES;
    let mut cur_parent: i16 = -1;
    let start = hit.cont_pos as usize;
    let limit = (start + cfg.max_depth).min(arena_tokens.len());

    for (step, &tok) in arena_tokens[start..limit].iter().enumerate() {
        if tok == ARENA_SENTINEL {
            break;
        }
        let p_slot = if cur_parent < 0 {
            root_slot
        } else {
            cur_parent as usize
        };

        let mut child_idx = first_child[p_slot];
        let mut matched_idx: Option<usize> = None;
        while child_idx >= 0 {
            let ci = child_idx as usize;
            if out.nodes[ci].token == tok {
                matched_idx = Some(ci);
                break;
            }
            child_idx = next_sibling[ci];
        }

        if let Some(ci) = matched_idx {
            out.nodes[ci].support_count = out.nodes[ci].support_count.saturating_add(1);
            cur_parent = ci as i16;
            continue;
        }

        if (child_count[p_slot] as usize) >= cfg.max_branch || (out.len as usize) >= cfg.max_nodes {
            break;
        }

        let new_idx = out.len as usize;
        let depth = (step + 1) as u8;
        out.nodes[new_idx] = DraftNode {
            token: tok,
            parent: cur_parent,
            depth,
            support_count: 1,
            source_fact_ord: hit.fact_ord,
        };
        if first_child[p_slot] < 0 {
            first_child[p_slot] = new_idx as i16;
        } else {
            let mut tail = first_child[p_slot] as usize;
            while next_sibling[tail] >= 0 {
                tail = next_sibling[tail] as usize;
            }
            next_sibling[tail] = new_idx as i16;
        }
        child_count[p_slot] += 1;
        out.len += 1;
        if depth > out.max_depth_reached {
            out.max_depth_reached = depth;
        }
        cur_parent = new_idx as i16;
    }
}

/// Build a zero-heap-churn [`ContinuationDraftTree`] matching the longest suffix (`2..=8` BPE tokens)
/// of `prefix_tokens` against `arena` in `< 10µs`.
#[inline]
pub fn build_continuation_draft_tree(
    arena: &DraftTreeArena,
    prefix_tokens: &[TokenId],
    cfg: &DraftTreeConfig,
) -> ContinuationDraftTree {
    let mut tree = ContinuationDraftTree::empty();
    build_continuation_draft_tree_into(arena, prefix_tokens, cfg, &mut tree);
    tree
}

/// In-place variant of [`build_continuation_draft_tree`] reusing an existing [`ContinuationDraftTree`].
pub fn build_continuation_draft_tree_into(
    arena: &DraftTreeArena,
    prefix_tokens: &[TokenId],
    raw_cfg: &DraftTreeConfig,
    out: &mut ContinuationDraftTree,
) {
    out.clear();
    let cfg = raw_cfg.sanitized();
    let plen = prefix_tokens.len();
    if plen < cfg.min_suffix_len || arena.tokens.len() < 3 {
        return;
    }

    let t_last = prefix_tokens[plen - 1];
    let t_prev = prefix_tokens[plen - 2];
    if t_last == ARENA_SENTINEL || t_prev == ARENA_SENTINEL {
        return;
    }

    let bucket = hash_bigram(t_prev, t_last);
    let mut cur = arena.head[bucket];
    if cur == NO_POS {
        return;
    }

    let max_window = cfg.max_suffix_len.min(plen);
    let mut best_len: usize = 0;
    let mut primary = [MatchHit::default(); MAX_MATCH_CANDIDATES];
    let mut primary_len: usize = 0;
    let mut fallback = [MatchHit::default(); MAX_FALLBACK_CANDIDATES];
    let mut fallback_len: usize = 0;

    let mut probes = 0usize;
    while cur != NO_POS && probes < MAX_CHAIN_PROBES {
        probes += 1;
        let pos = cur as usize;
        cur = arena.prev_pos[pos];

        if arena.tokens[pos] != t_last || arena.tokens[pos - 1] != t_prev {
            continue;
        }
        let cont_pos = pos + 1;
        if cont_pos >= arena.tokens.len() {
            continue;
        }
        let first_tok = arena.tokens[cont_pos];
        if first_tok == ARENA_SENTINEL {
            continue;
        }

        // Extend suffix backward up to `max_window`, stopping cleanly at block sentinels.
        let mut m = 2usize;
        while m < max_window && pos >= m {
            let at = arena.tokens[pos - m];
            if at == ARENA_SENTINEL || at != prefix_tokens[plen - 1 - m] {
                break;
            }
            m += 1;
        }

        if m < cfg.min_suffix_len {
            continue;
        }

        let hit = MatchHit {
            cont_pos: cont_pos as u32,
            fact_ord: arena.fact_ord_by_pos[pos],
            first_tok,
            freq: 1,
        };

        if m > best_len {
            if best_len >= cfg.min_suffix_len {
                let copy_n = primary_len.min(MAX_FALLBACK_CANDIDATES);
                fallback[..copy_n].copy_from_slice(&primary[..copy_n]);
                fallback_len = copy_n;
            }
            best_len = m;
            primary[0] = hit;
            primary_len = 1;
        } else if m == best_len {
            if primary_len < MAX_MATCH_CANDIDATES {
                primary[primary_len] = hit;
                primary_len += 1;
            }
        } else if fallback_len < MAX_FALLBACK_CANDIDATES {
            fallback[fallback_len] = hit;
            fallback_len += 1;
        }
    }

    if primary_len == 0 {
        return;
    }

    out.matched_suffix_len = best_len as u8;

    for i in 0..primary_len {
        let tok = primary[i].first_tok;
        let mut count = 0u16;
        for item in &primary[..primary_len] {
            if item.first_tok == tok {
                count = count.saturating_add(1);
            }
        }
        primary[i].freq = count;
    }
    for i in 1..primary_len {
        let key = primary[i];
        let mut j = i;
        while j > 0
            && (primary[j - 1].freq < key.freq
                || (primary[j - 1].freq == key.freq && primary[j - 1].fact_ord > key.fact_ord))
        {
            primary[j] = primary[j - 1];
            j -= 1;
        }
        primary[j] = key;
    }

    let mut first_child = [-1i16; MAX_TREE_NODES + 1];
    let mut next_sibling = [-1i16; MAX_TREE_NODES];
    let mut child_count = [0u8; MAX_TREE_NODES + 1];
    let root_slot = MAX_TREE_NODES;

    for hit in &primary[..primary_len] {
        insert_continuation_path(
            &arena.tokens,
            &cfg,
            *hit,
            out,
            &mut first_child,
            &mut next_sibling,
            &mut child_count,
        );
        if (out.len as usize) >= cfg.max_nodes {
            break;
        }
    }

    if (child_count[root_slot] as usize) < cfg.max_branch && (out.len as usize) < cfg.max_nodes {
        for hit in &fallback[..fallback_len] {
            insert_continuation_path(
                &arena.tokens,
                &cfg,
                *hit,
                out,
                &mut first_child,
                &mut next_sibling,
                &mut child_count,
            );
            if (out.len as usize) >= cfg.max_nodes {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{O200kTokenizer, Tokenizer};

    #[test]
    fn continuation_tree_matches_longest_suffix_and_respects_bounds() {
        let tok = O200kTokenizer::new();
        let f1 = tok.encode_text(
            "According to arXiv:2411.10666, SAM-Decoding achieves 2.3x lossless speedup.",
        );
        let f2 = tok.encode_text(
            "According to arXiv:2311.08252, REST builds retrieval draft trees without weights.",
        );
        let arena = DraftTreeArena::from_token_slices(&[f1.as_slice(), f2.as_slice()]);

        let prefix = tok.encode_text("In our benchmark, According to arXiv:");
        let cfg = DraftTreeConfig::default().with_max_depth(12).with_max_branch(4);
        let tree = build_continuation_draft_tree(&arena, &prefix, &cfg);

        assert!(!tree.is_empty());
        assert!(tree.matched_suffix_len() >= 2);
        assert!(tree.max_depth_reached() <= 12);

        let root_branches: Vec<_> = tree.children_of(-1).collect();
        assert!(root_branches.len() >= 2 && root_branches.len() <= 4);

        let prefix_in_f1 = tok.encode_text("According to arXiv:");
        let oracle_tail = &f1[prefix_in_f1.len()..];
        let accepted = tree.verify_greedy_continuation(oracle_tail);
        assert!(accepted >= 6, "expected >= 6 accepted tokens, got {accepted}");
    }
}
