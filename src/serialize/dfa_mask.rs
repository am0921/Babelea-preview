//! Phase 7B (Sub-Issue #30): Sub-15µs 25,000-Byte BPE Allowed-Vocab Bitmask DFA.
//!
//! Implements [`VocabBitmask200k`] (`[u64; 3125]` = 25,000 bytes covering all 200,000
//! `o200k_base` token IDs) and [`GroundedDecodingDfa`] (`arXiv:2509.25252v3`),
//! pre-indexing active evidence BPE token transitions, valid span IDs (`#s...`),
//! and grounded numeric/unit/date & technical identifier token sequences so
//! [`GroundedDecodingDfa::compute_allowed_vocab_bitmask`] populates the 25,000-byte
//! allowed vocabulary mask in `< 15µs` with `0.0%` ungrounded span IDs, numbers,
//! or identifiers in constrained slots.

use crate::bpack::Bpack;
use crate::fact::{FactId, TokenId};
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};

/// Number of `u64` words required to cover all 200,000 `o200k_base` token IDs (`3125 * 64 = 200,000`).
pub const VOCAB_200K_WORDS: usize = 3_125;
/// Exact vocabulary capacity covered by [`VocabBitmask200k`].
pub const VOCAB_200K_SIZE: usize = 200_000;
/// Exact byte footprint of [`VocabBitmask200k`] (`3125 * 8 = 25,000` bytes).
pub const VOCAB_200K_BYTES: usize = 25_000;

const ARENA_SENTINEL: TokenId = u32::MAX;
const NO_POS: u32 = u32::MAX;
const HASH_BITS: u32 = 11;
const HASH_BUCKETS: usize = 1 << HASH_BITS; // 2,048 buckets
const HASH_MASK: usize = HASH_BUCKETS - 1;
const MAX_CHAIN_PROBES: usize = 128;

/// Fixed 25,000-byte bitmask (`[u64; 3125]`) covering all 200,000 `o200k_base` BPE token IDs.
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabBitmask200k {
    pub words: [u64; VOCAB_200K_WORDS],
}

impl Default for VocabBitmask200k {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl VocabBitmask200k {
    /// Zeroed bitmask (`0` tokens allowed).
    #[inline]
    pub const fn new_empty() -> Self {
        Self {
            words: [0u64; VOCAB_200K_WORDS],
        }
    }

    /// Saturated bitmask (`200,000` tokens allowed).
    #[inline]
    pub const fn new_all_allowed() -> Self {
        Self {
            words: [u64::MAX; VOCAB_200K_WORDS],
        }
    }

    /// Clear all 200,000 bits in `< 0.5µs`.
    #[inline]
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Allow all 200,000 bits in `< 0.5µs`.
    #[inline]
    pub fn allow_all(&mut self) {
        self.words.fill(u64::MAX);
    }

    /// Set the bit for `token` if `token < 200,000`.
    #[inline]
    pub fn allow(&mut self, token: TokenId) {
        let idx = token as usize;
        if idx < VOCAB_200K_SIZE {
            self.words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    /// Clear the bit for `token` if `token < 200,000`.
    #[inline]
    pub fn disallow(&mut self, token: TokenId) {
        let idx = token as usize;
        if idx < VOCAB_200K_SIZE {
            self.words[idx >> 6] &= !(1u64 << (idx & 63));
        }
    }

    /// O(1) membership test for `token`.
    #[inline]
    pub fn is_allowed(&self, token: TokenId) -> bool {
        let idx = token as usize;
        if idx >= VOCAB_200K_SIZE {
            return false;
        }
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Hardware-popcnt total number of allowed tokens.
    #[inline]
    pub fn count_allowed(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    #[inline]
    pub const fn byte_len(&self) -> usize {
        VOCAB_200K_BYTES
    }

    #[inline]
    pub fn bitor_assign(&mut self, other: &Self) {
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= src;
        }
    }

    #[inline]
    pub fn bitand_assign(&mut self, other: &Self) {
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst &= src;
        }
    }
}

/// Constrained decoding DFA slot states (`arXiv:2509.25252v3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DfaState {
    /// Unconstrained prose generation outside factual slots (pack delimiter suppressed).
    FreeProse,
    /// Constrained span citation tag slot (`[#s0]`, `#s12`, etc.).
    SpanTagCitation,
    /// Verbatim source excerpt quote slot (`"..."` / `「...」`).
    VerbatimQuote,
    /// Grounded numeric/unit/date literal or technical identifier slot.
    GroundedNumericOrIdentifier,
}

pub use DfaState::{FreeProse, GroundedNumericOrIdentifier, SpanTagCitation, VerbatimQuote};

/// Input descriptor for one active evidence span indexed into [`GroundedDecodingDfa`].
#[derive(Clone, Debug)]
pub struct GroundedSpanInput {
    /// Canonical span identifier (e.g. `"#s0"` or `"s0"`, normalized to `"#s0"`).
    pub span_id: String,
    /// Pre-encoded BPE token sequence of the verbatim evidence span.
    pub tokens: Vec<TokenId>,
    /// Decoded or `.bsrc` verbatim UTF-8 text of the span.
    pub verbatim_text: String,
}

impl GroundedSpanInput {
    pub fn new(
        span_id: impl Into<String>,
        tokens: Vec<TokenId>,
        verbatim_text: impl Into<String>,
    ) -> Self {
        Self {
            span_id: normalize_span_id(&span_id.into()),
            tokens,
            verbatim_text: verbatim_text.into(),
        }
    }
}

/// Normalize `"0"`, `"s0"`, or `"#s0"` into canonical `"#s0"` format.
pub fn normalize_span_id(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_start_matches(['[', '('])
        .trim_end_matches([']', ')'])
        .trim();
    if let Some(rest) = trimmed.strip_prefix("#s") {
        format!("#s{rest}")
    } else if let Some(rest) = trimmed.strip_prefix('s') {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            format!("#s{rest}")
        } else {
            format!("#s{trimmed}")
        }
    } else if let Some(rest) = trimmed.strip_prefix('#') {
        if rest.starts_with('s') {
            format!("#{rest}")
        } else {
            format!("#s{rest}")
        }
    } else {
        format!("#s{trimmed}")
    }
}

#[derive(Clone, Copy, Debug)]
struct FlatTrieNode {
    edge_start: u32,
    edge_len: u16,
    is_terminal: bool,
}

/// Contiguous CSR-packed token trie for O(depth * log(branch)) bitmask emission.
#[derive(Clone, Debug)]
struct FlatTokenTrie {
    nodes: Vec<FlatTrieNode>,
    edges: Vec<(TokenId, u32)>,
    max_depth: usize,
}

impl FlatTokenTrie {
    fn build(sequences: &[Vec<TokenId>]) -> Self {
        #[derive(Default)]
        struct BuildNode {
            children: Vec<(TokenId, u32)>,
            is_terminal: bool,
        }

        let mut build_nodes = vec![BuildNode::default()];
        let mut max_depth = 0usize;

        for seq in sequences {
            if seq.is_empty() {
                continue;
            }
            if seq.len() > max_depth {
                max_depth = seq.len();
            }
            let mut cur = 0usize;
            for &tok in seq {
                if tok as usize >= VOCAB_200K_SIZE {
                    continue;
                }
                let next = match build_nodes[cur]
                    .children
                    .iter()
                    .find(|&&(t, _)| t == tok)
                    .map(|&(_, child)| child as usize)
                {
                    Some(existing) => existing,
                    None => {
                        let id = build_nodes.len();
                        build_nodes.push(BuildNode::default());
                        build_nodes[cur].children.push((tok, id as u32));
                        id
                    }
                };
                cur = next;
            }
            if cur != 0 {
                build_nodes[cur].is_terminal = true;
            }
        }

        let total_edges: usize = build_nodes.iter().map(|n| n.children.len()).sum();
        let mut nodes = Vec::with_capacity(build_nodes.len());
        let mut edges = Vec::with_capacity(total_edges);

        for mut bn in build_nodes {
            bn.children.sort_unstable_by_key(|&(tok, _)| tok);
            let edge_start = edges.len() as u32;
            let edge_len = bn.children.len().min(u16::MAX as usize) as u16;
            edges.extend_from_slice(&bn.children[..edge_len as usize]);
            nodes.push(FlatTrieNode {
                edge_start,
                edge_len,
                is_terminal: bn.is_terminal,
            });
        }

        Self {
            nodes,
            edges,
            max_depth,
        }
    }

    #[inline]
    fn step(&self, node_idx: usize, tok: TokenId) -> Option<usize> {
        let node = self.nodes.get(node_idx)?;
        let start = node.edge_start as usize;
        let slice = &self.edges[start..start + node.edge_len as usize];
        slice
            .binary_search_by_key(&tok, |&(t, _)| t)
            .ok()
            .map(|pos| slice[pos].1 as usize)
    }

    #[inline]
    fn allow_children_of(&self, node_idx: usize, out_mask: &mut VocabBitmask200k) -> usize {
        let Some(node) = self.nodes.get(node_idx) else {
            return 0;
        };
        let start = node.edge_start as usize;
        let slice = &self.edges[start..start + node.edge_len as usize];
        for &(tok, _) in slice {
            out_mask.allow(tok);
        }
        slice.len()
    }

    #[inline]
    fn match_longest_suffix(&self, recent_tokens: &[TokenId]) -> Option<(usize, usize)> {
        if recent_tokens.is_empty() || self.max_depth == 0 || self.nodes.len() <= 1 {
            return None;
        }
        let rlen = recent_tokens.len();
        let max_k = self.max_depth.min(rlen);
        let mut best_continuable: Option<(usize, usize)> = None;
        let mut best_any: Option<(usize, usize)> = None;

        for k in (1..=max_k).rev() {
            let suffix = &recent_tokens[rlen - k..];
            let mut cur = 0usize;
            let mut ok = true;
            for &tok in suffix {
                match self.step(cur, tok) {
                    Some(nxt) => cur = nxt,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && cur != 0 {
                if best_any.is_none() {
                    best_any = Some((cur, k));
                }
                if self.nodes[cur].edge_len > 0 {
                    best_continuable = Some((cur, k));
                    break;
                }
            }
        }
        best_continuable.or(best_any)
    }
}

#[inline]
fn hash_bigram(t0: TokenId, t1: TokenId) -> usize {
    let combined = ((t0 as u64) << 32) | (t1 as u64);
    let mixed = combined.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((mixed >> (64 - HASH_BITS)) as usize) & HASH_MASK
}

fn normalize_unit_suffix(raw_unit: &str) -> String {
    let trimmed = raw_unit.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_lowercase();
    match lower.as_str() {
        "µs" | "μs" | "us" | "microsecond" | "microseconds" => "us".to_string(),
        "ms" | "millisecond" | "milliseconds" => "ms".to_string(),
        "ns" | "nanosecond" | "nanoseconds" => "ns".to_string(),
        "s" | "sec" | "secs" | "second" | "seconds" | "秒" => "s".to_string(),
        "min" | "mins" | "minute" | "minutes" | "分" => "min".to_string(),
        "h" | "hr" | "hrs" | "hour" | "hours" | "時間" => "h".to_string(),
        "b" | "byte" | "bytes" => "bytes".to_string(),
        "kb" => "kb".to_string(),
        "kib" => "kib".to_string(),
        "mb" => "mb".to_string(),
        "mib" => "mib".to_string(),
        "gb" => "gb".to_string(),
        "gib" => "gib".to_string(),
        "tok" | "toks" | "token" | "tokens" => "tokens".to_string(),
        "%" | "percent" => "%".to_string(),
        "x" | "倍" => "x".to_string(),
        "円" | "jpy" | "yen" => "jpy".to_string(),
        "$" | "usd" | "dollar" | "dollars" => "usd".to_string(),
        _ => lower,
    }
}

fn is_standalone_unit_word(word: &str) -> bool {
    let clean =
        word.trim_matches(|c: char| !c.is_alphanumeric() && c != '%' && c != 'µ' && c != 'μ');
    if clean.is_empty() {
        return false;
    }
    matches!(
        clean.to_lowercase().as_str(),
        "us" | "µs"
            | "μs"
            | "microsecond"
            | "microseconds"
            | "ms"
            | "millisecond"
            | "milliseconds"
            | "ns"
            | "nanosecond"
            | "nanoseconds"
            | "sec"
            | "secs"
            | "second"
            | "seconds"
            | "minute"
            | "minutes"
            | "hour"
            | "hours"
            | "byte"
            | "bytes"
            | "kb"
            | "kib"
            | "mb"
            | "mib"
            | "gb"
            | "gib"
            | "token"
            | "tokens"
            | "percent"
            | "usd"
            | "dollars"
            | "dollar"
            | "jpy"
            | "yen"
    )
}

/// Extract canonicalized numeric, unit, percentage, and date literals from `text`
/// (excluding `#s<ID>` span tags and digits embedded inside alphanumeric identifiers).
pub fn extract_numeric_literals_with_keys(text: &str) -> Vec<(String, String)> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out: Vec<(String, String)> = Vec::new();
    let mut i = 0usize;

    while i < len {
        if bytes[i] == b'#' && i + 1 < len && (bytes[i + 1] == b's' || bytes[i + 1] == b'S') {
            i += 2;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'_' | b'<' | b'>' | b'!' | b'?'))
            {
                i += 1;
            }
            continue;
        }

        let mut prefix_currency = "";
        let start = i;
        if bytes[i] == b'$' && i + 1 < len && bytes[i + 1].is_ascii_digit() {
            prefix_currency = "usd";
            i += 1;
        } else if text[i..].starts_with('¥') || text[i..].starts_with('￥') {
            let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
            if i + ch_len < len && bytes[i + ch_len].is_ascii_digit() {
                prefix_currency = "jpy";
                i += ch_len;
            }
        }

        if i < len && bytes[i].is_ascii_digit() {
            let preceded_by_ident = start > 0
                && (bytes[start - 1].is_ascii_alphabetic()
                    || bytes[start - 1] == b'_'
                    || (start >= 2
                        && matches!(bytes[start - 1], b'-' | b':' | b'.')
                        && bytes[start - 2].is_ascii_alphabetic()));
            if preceded_by_ident {
                i += 1;
                continue;
            }

            let num_start = i;
            while i < len {
                let b = bytes[i];
                if b.is_ascii_digit()
                    || (matches!(b, b',' | b'.' | b'-' | b'/' | b':')
                        && i + 1 < len
                        && bytes[i + 1].is_ascii_digit())
                {
                    i += 1;
                } else {
                    break;
                }
            }
            let num_raw = &text[num_start..i];
            let num_clean: String = num_raw.chars().filter(|&c| c != ',').collect();

            let unit_start = i;
            if i < len && bytes[i] == b'%' {
                i += 1;
            } else {
                for ch in text[i..].chars() {
                    if ch.is_ascii_alphabetic()
                        || matches!(
                            ch,
                            'µ' | 'μ' | '秒' | '分' | '日' | '年' | '月' | '円' | '倍' | '件'
                        )
                    {
                        i += ch.len_utf8();
                        if text[unit_start..i] == *"時" && text[i..].starts_with('間') {
                            i += '間'.len_utf8();
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
            let inline_unit = &text[unit_start..i];

            let (raw_surface, unit_norm) = if !inline_unit.is_empty() {
                (&text[start..i], normalize_unit_suffix(inline_unit))
            } else {
                let mut ws = i;
                while ws < len && bytes[ws] == b' ' {
                    ws += 1;
                }
                let word_start = ws;
                while ws < len && (bytes[ws].is_ascii_alphabetic() || bytes[ws] == b'%') {
                    ws += 1;
                }
                let next_word = &text[word_start..ws];
                if ws > i && is_standalone_unit_word(next_word) {
                    i = ws;
                    (&text[start..i], normalize_unit_suffix(next_word))
                } else {
                    (&text[start..i], prefix_currency.to_string())
                }
            };

            let canonical = if unit_norm.is_empty() {
                num_clean
            } else {
                format!("{num_clean}{unit_norm}")
            };
            out.push((raw_surface.to_string(), canonical));
            continue;
        }

        let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
    }

    out
}

/// Extract canonical normalized numeric/unit/date keys from `text`.
pub fn extract_numeric_literals(text: &str) -> Vec<String> {
    let mut keys = Vec::new();
    for (_, k) in extract_numeric_literals_with_keys(text) {
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    keys
}

/// Extract technical identifiers (CamelCase, SCREAMING_SNAKE / UPPER acronyms,
/// snake_case / `::` paths, and alphanumeric model/version identifiers like
/// `SHA-256`, `v0.2.0`, `arXiv:2509.25252v3`, `o200k_base`, `VocabBitmask200k`)
/// while excluding citation span tags (`#s0`) and ordinary prose words.
pub fn extract_technical_identifiers(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        if bytes[i] == b'#' && i + 1 < len && (bytes[i + 1] == b's' || bytes[i + 1] == b'S') {
            i += 2;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'_' | b'<' | b'>' | b'!' | b'?'))
            {
                i += 1;
            }
            continue;
        }

        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < len {
                let b = bytes[i];
                if b.is_ascii_alphanumeric() || b == b'_' {
                    i += 1;
                } else if b == b':' && i + 1 < len && bytes[i + 1] == b':' {
                    if i + 2 < len && (bytes[i + 2].is_ascii_alphabetic() || bytes[i + 2] == b'_') {
                        i += 2;
                    } else {
                        break;
                    }
                } else if matches!(b, b':' | b'-' | b'.')
                    && i + 1 < len
                    && bytes[i + 1].is_ascii_alphanumeric()
                {
                    let prefix = &text[start..i];
                    let allow_punct = if b == b':' {
                        prefix.eq_ignore_ascii_case("arxiv")
                            || prefix.chars().all(|c| c.is_ascii_uppercase())
                    } else if b == b'.' {
                        bytes[i + 1].is_ascii_digit()
                    } else {
                        bytes[i + 1].is_ascii_digit()
                            || prefix.chars().any(|c| c.is_ascii_digit())
                    };
                    if allow_punct {
                        i += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            let candidate = text[start..i].trim_end_matches(['.', ':', '-']);
            if is_technical_identifier(candidate) && !out.iter().any(|x| x == candidate) {
                out.push(candidate.to_string());
            }
            continue;
        }

        let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
    }

    out
}

/// True iff `token` exhibits structural code/spec identifier morphology rather than plain prose.
pub fn is_technical_identifier(token: &str) -> bool {
    if token.len() < 2 || token.starts_with("#s") {
        return false;
    }
    if token.contains('_') || token.contains("::") {
        return token.chars().any(|c| c.is_ascii_alphabetic());
    }

    let has_digit = token.chars().any(|c| c.is_ascii_digit());
    let has_lower = token.chars().any(|c| c.is_ascii_lowercase());
    let upper_count = token.chars().filter(|c| c.is_ascii_uppercase()).count();
    let has_internal_upper = token
        .char_indices()
        .any(|(idx, c)| idx > 0 && c.is_ascii_uppercase());

    if has_lower && has_internal_upper {
        return true;
    }
    if !has_lower
        && upper_count >= 2
        && token.chars().all(|c| c.is_ascii_uppercase() || c == '-')
    {
        return true;
    }
    if has_digit && token.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return true;
    }
    false
}

fn push_indexed_block(
    block: &[TokenId],
    delimiter_token: TokenId,
    evidence_tokens: &mut Vec<TokenId>,
    prev_pos: &mut Vec<u32>,
    head: &mut [u32],
    vocab_set: &mut HashSet<TokenId>,
    unigram_map: &mut HashMap<TokenId, HashSet<TokenId>>,
) {
    if block.is_empty() {
        return;
    }
    if !evidence_tokens.is_empty() {
        evidence_tokens.push(ARENA_SENTINEL);
        prev_pos.push(NO_POS);
    }
    let start = evidence_tokens.len();
    for &t in block {
        let safe_t = if t == ARENA_SENTINEL {
            ARENA_SENTINEL - 1
        } else {
            t
        };
        evidence_tokens.push(safe_t);
        prev_pos.push(NO_POS);
        if (safe_t as usize) < VOCAB_200K_SIZE && safe_t != delimiter_token {
            vocab_set.insert(safe_t);
        }
    }
    let end = evidence_tokens.len();
    for i in start..end {
        let t0 = evidence_tokens[i];
        let entry = unigram_map.entry(t0).or_default();
        if i + 1 < end {
            entry.insert(evidence_tokens[i + 1]);
        }
    }
    if end.saturating_sub(start) >= 3 {
        for i in ((start + 1)..(end - 1)).rev() {
            let b = hash_bigram(evidence_tokens[i - 1], evidence_tokens[i]);
            prev_pos[i] = head[b];
            head[b] = i as u32;
        }
    }
}

/// Pre-indexed sub-15µs allowed-vocabulary bitmask DFA over active evidence spans.
#[derive(Clone, Debug)]
pub struct GroundedDecodingDfa {
    delimiter_token: TokenId,
    span_ids: Vec<String>,
    span_id_set: HashSet<String>,
    span_trie: FlatTokenTrie,
    citation_marker_tokens: Vec<TokenId>,
    citation_close_tokens: Vec<TokenId>,

    literal_trie: FlatTokenTrie,
    slot_exit_tokens: Vec<TokenId>,

    evidence_tokens: Vec<TokenId>,
    prev_pos: Vec<u32>,
    head: Vec<u32>,
    evidence_vocab: Vec<TokenId>,
    unigram_followers: HashMap<TokenId, Vec<TokenId>>,
    quote_open_tokens: Vec<TokenId>,
    quote_close_tokens: Vec<TokenId>,

    global_numbers: HashSet<String>,
    global_raw_numbers: HashSet<String>,
    global_identifiers: HashSet<String>,
    per_span_numbers: HashMap<String, HashSet<String>>,
    per_span_raw_numbers: HashMap<String, HashSet<String>>,
    per_span_identifiers: HashMap<String, HashSet<String>>,
}

impl GroundedDecodingDfa {
    /// Build a [`GroundedDecodingDfa`] from active [`GroundedSpanInput`] items.
    pub fn build<T: Tokenizer>(tokenizer: &T, spans: &[GroundedSpanInput]) -> Self {
        let delimiter_token = tokenizer.delimiter();

        let mut span_ids = Vec::with_capacity(spans.len());
        let mut span_id_set = HashSet::with_capacity(spans.len());
        let mut span_seqs: Vec<Vec<TokenId>> = Vec::new();

        let mut literal_seqs: Vec<Vec<TokenId>> = Vec::new();
        let mut global_numbers = HashSet::new();
        let mut global_raw_numbers = HashSet::new();
        let mut global_identifiers = HashSet::new();
        let mut per_span_numbers: HashMap<String, HashSet<String>> = HashMap::new();
        let mut per_span_raw_numbers: HashMap<String, HashSet<String>> = HashMap::new();
        let mut per_span_identifiers: HashMap<String, HashSet<String>> = HashMap::new();

        let total_toks: usize = spans.iter().map(|s| s.tokens.len() * 2 + 4).sum();
        let mut evidence_tokens = Vec::with_capacity(total_toks.max(64));
        let mut prev_pos = Vec::with_capacity(total_toks.max(64));
        let mut head = vec![NO_POS; HASH_BUCKETS];
        let mut vocab_set = HashSet::new();
        let mut unigram_map: HashMap<TokenId, HashSet<TokenId>> = HashMap::new();

        for span in spans {
            let sid = normalize_span_id(&span.span_id);
            if span_id_set.insert(sid.clone()) {
                span_ids.push(sid.clone());
                for surface in [
                    sid.clone(),
                    format!(" {sid}"),
                    format!("[{sid}]"),
                    format!(" [{sid}]"),
                    format!("({sid})"),
                    format!(" ({sid})"),
                ] {
                    let enc = tokenizer.encode_text(&surface);
                    if !enc.is_empty() {
                        span_seqs.push(enc);
                    }
                }
            }

            push_indexed_block(
                &span.tokens,
                delimiter_token,
                &mut evidence_tokens,
                &mut prev_pos,
                &mut head,
                &mut vocab_set,
                &mut unigram_map,
            );

            // Index quote-initial space-stripped 3-word bridges at mid-sentence word boundaries
            // so quotes opening directly after `"` (without leading space) seamlessly bridge into `span.tokens`.
            for (sp_idx, _) in span.verbatim_text.match_indices(' ') {
                let tail = span.verbatim_text[sp_idx + 1..].trim_start_matches(' ');
                if tail.is_empty() {
                    continue;
                }
                let mut spaces_seen = 0usize;
                let mut bridge_end = tail.len();
                for (bi, ch) in tail.char_indices() {
                    if ch == ' ' {
                        spaces_seen += 1;
                        if spaces_seen == 3 {
                            bridge_end = bi;
                            break;
                        }
                    }
                }
                let bridge_toks = tokenizer.encode_text(&tail[..bridge_end]);
                push_indexed_block(
                    &bridge_toks,
                    delimiter_token,
                    &mut evidence_tokens,
                    &mut prev_pos,
                    &mut head,
                    &mut vocab_set,
                    &mut unigram_map,
                );
            }

            let span_num_entry = per_span_numbers.entry(sid.clone()).or_default();
            let span_raw_num_entry = per_span_raw_numbers.entry(sid.clone()).or_default();
            for (raw_surf, norm_key) in extract_numeric_literals_with_keys(&span.verbatim_text) {
                let bare_digits: String = raw_surf
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || matches!(c, ',' | '.' | '-' | '/'))
                    .filter(|&c| c != ',')
                    .collect();
                if !bare_digits.is_empty() {
                    global_raw_numbers.insert(bare_digits.clone());
                    span_raw_num_entry.insert(bare_digits);
                }
                global_numbers.insert(norm_key.clone());
                span_num_entry.insert(norm_key);

                let clean_no_comma: String = raw_surf.chars().filter(|&c| c != ',').collect();
                for form in [
                    raw_surf.clone(),
                    format!(" {raw_surf}"),
                    clean_no_comma.clone(),
                    format!(" {clean_no_comma}"),
                ] {
                    let enc = tokenizer.encode_text(&form);
                    if !enc.is_empty() {
                        literal_seqs.push(enc);
                    }
                }
            }

            let span_id_entry = per_span_identifiers.entry(sid).or_default();
            for ident in extract_technical_identifiers(&span.verbatim_text) {
                global_identifiers.insert(ident.clone());
                span_id_entry.insert(ident.clone());
                for form in [ident.clone(), format!(" {ident}")] {
                    let enc = tokenizer.encode_text(&form);
                    if !enc.is_empty() {
                        literal_seqs.push(enc);
                    }
                }
                if ident.contains("::") {
                    for part in ident.split("::") {
                        if is_technical_identifier(part) {
                            global_identifiers.insert(part.to_string());
                            span_id_entry.insert(part.to_string());
                            for form in [part.to_string(), format!(" {part}")] {
                                let enc = tokenizer.encode_text(&form);
                                if !enc.is_empty() {
                                    literal_seqs.push(enc);
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut evidence_vocab: Vec<TokenId> = vocab_set.into_iter().collect();
        evidence_vocab.sort_unstable();

        let unigram_followers: HashMap<TokenId, Vec<TokenId>> = unigram_map
            .into_iter()
            .map(|(k, set)| {
                let mut v: Vec<TokenId> = set.into_iter().collect();
                v.sort_unstable();
                (k, v)
            })
            .collect();

        let collect_first_tokens = |surfaces: &[&str]| -> Vec<TokenId> {
            let mut toks = Vec::new();
            for s in surfaces {
                for t in tokenizer.encode_text(s) {
                    if (t as usize) < VOCAB_200K_SIZE
                        && t != delimiter_token
                        && !toks.contains(&t)
                    {
                        toks.push(t);
                    }
                }
            }
            toks
        };

        let citation_marker_tokens =
            collect_first_tokens(&["#", " #", "#s", " #s", "[#", " [#", "[#s", " [#s"]);
        let citation_close_tokens =
            collect_first_tokens(&["]", "].", "],", "] ", ")", ").", ", "]);
        let slot_exit_tokens = collect_first_tokens(&[" ", ".", ",", ";", ":", ")", "]", "\n"]);
        let quote_open_tokens = collect_first_tokens(&["\"", " \"", "「", "『"]);
        let quote_close_tokens = collect_first_tokens(&["\"", "\".", "\",", "」", "』"]);

        Self {
            delimiter_token,
            span_ids,
            span_id_set,
            span_trie: FlatTokenTrie::build(&span_seqs),
            citation_marker_tokens,
            citation_close_tokens,
            literal_trie: FlatTokenTrie::build(&literal_seqs),
            slot_exit_tokens,
            evidence_tokens,
            prev_pos,
            head,
            evidence_vocab,
            unigram_followers,
            quote_open_tokens,
            quote_close_tokens,
            global_numbers,
            global_raw_numbers,
            global_identifiers,
            per_span_numbers,
            per_span_raw_numbers,
            per_span_identifiers,
        }
    }

    /// Build directly from active [`Store`] facts (`#s0`, `#s1`, ... in `fact_ids` order).
    pub fn from_store_facts<T: Tokenizer>(
        tokenizer: &T,
        store: &Store,
        fact_ids: &[FactId],
    ) -> Self {
        let mut inputs = Vec::with_capacity(fact_ids.len());
        for (idx, &fid) in fact_ids.iter().enumerate() {
            if let Some(fact) = store.get(fid) {
                let text = tokenizer.decode(&fact.block.tokens);
                inputs.push(GroundedSpanInput::new(
                    format!("#s{idx}"),
                    fact.block.tokens.clone(),
                    text,
                ));
            }
        }
        Self::build(tokenizer, &inputs)
    }

    /// Build directly from `.bpack` `TokenArena` dense IDs via [`Bpack::fact_tokens_into`].
    pub fn from_bpack<T: Tokenizer>(tokenizer: &T, bpack: &Bpack, dense_ids: &[u32]) -> Self {
        let mut inputs = Vec::with_capacity(dense_ids.len());
        let mut scratch = Vec::with_capacity(128);
        for (idx, &dense_id) in dense_ids.iter().enumerate() {
            bpack.fact_tokens_into(dense_id, &mut scratch);
            if !scratch.is_empty() {
                let text = tokenizer.decode(&scratch);
                inputs.push(GroundedSpanInput::new(
                    format!("#s{idx}"),
                    scratch.clone(),
                    text,
                ));
            }
        }
        Self::build(tokenizer, &inputs)
    }

    #[inline]
    pub fn valid_span_ids(&self) -> &[String] {
        &self.span_ids
    }

    #[inline]
    pub fn contains_span_id(&self, span_id: &str) -> bool {
        self.span_id_set.contains(&normalize_span_id(span_id))
    }

    pub fn is_number_grounded_in_span(&self, span_id: &str, norm_num: &str) -> bool {
        let sid = normalize_span_id(span_id);
        if self
            .per_span_numbers
            .get(&sid)
            .is_some_and(|set| set.contains(norm_num))
        {
            return true;
        }
        let claim_is_unitless = norm_num
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '/' | ':'));
        claim_is_unitless
            && self
                .per_span_raw_numbers
                .get(&sid)
                .is_some_and(|set| set.contains(norm_num))
    }

    pub fn is_number_grounded_globally(&self, norm_num: &str) -> bool {
        if self.global_numbers.contains(norm_num) {
            return true;
        }
        let claim_is_unitless = norm_num
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '/' | ':'));
        claim_is_unitless && self.global_raw_numbers.contains(norm_num)
    }

    pub fn is_identifier_grounded_in_span(&self, span_id: &str, ident: &str) -> bool {
        let sid = normalize_span_id(span_id);
        self.per_span_identifiers
            .get(&sid)
            .is_some_and(|set| set.contains(ident))
    }

    #[inline]
    pub fn is_identifier_grounded_globally(&self, ident: &str) -> bool {
        self.global_identifiers.contains(ident)
    }

    /// Step-by-step verification helper: returns `true` iff every token in `candidate_tokens`
    /// is permitted consecutively by [`Self::compute_allowed_vocab_bitmask`] in `state`
    /// starting from `initial_recent`.
    pub fn accepts_token_sequence(
        &self,
        state: DfaState,
        initial_recent: &[TokenId],
        candidate_tokens: &[TokenId],
    ) -> bool {
        if candidate_tokens.is_empty() {
            return false;
        }
        let mut mask = VocabBitmask200k::new_empty();
        let mut history = Vec::with_capacity(initial_recent.len() + candidate_tokens.len());
        history.extend_from_slice(initial_recent);
        for &tok in candidate_tokens {
            self.compute_allowed_vocab_bitmask(state, &history, &mut mask);
            if !mask.is_allowed(tok) {
                return false;
            }
            history.push(tok);
        }
        true
    }

    /// Compute the 25,000-byte allowed BPE vocabulary bitmask for `(state, recent_tokens)` in `< 15µs`.
    pub fn compute_allowed_vocab_bitmask(
        &self,
        state: DfaState,
        recent_tokens: &[TokenId],
        out_mask: &mut VocabBitmask200k,
    ) {
        match state {
            DfaState::FreeProse => {
                out_mask.allow_all();
                out_mask.disallow(self.delimiter_token);
            }
            DfaState::SpanTagCitation => {
                out_mask.clear();
                if self.span_ids.is_empty() {
                    return;
                }
                if let Some((node_idx, _matched_len)) =
                    self.span_trie.match_longest_suffix(recent_tokens)
                {
                    let added = self.span_trie.allow_children_of(node_idx, out_mask);
                    if self.span_trie.nodes[node_idx].is_terminal || added == 0 {
                        for &t in &self.citation_close_tokens {
                            out_mask.allow(t);
                        }
                    }
                } else {
                    let tail_window = &recent_tokens[recent_tokens.len().saturating_sub(4)..];
                    let has_dangling_marker = tail_window
                        .iter()
                        .any(|t| self.citation_marker_tokens.contains(t));
                    if !has_dangling_marker {
                        self.span_trie.allow_children_of(0, out_mask);
                    }
                }
            }
            DfaState::VerbatimQuote => {
                out_mask.clear();
                if self.evidence_vocab.is_empty() {
                    return;
                }
                if recent_tokens.is_empty()
                    || recent_tokens
                        .last()
                        .is_some_and(|t| self.quote_open_tokens.contains(t))
                {
                    for &t in &self.evidence_vocab {
                        out_mask.allow(t);
                    }
                    return;
                }

                let lookback = &recent_tokens[recent_tokens.len().saturating_sub(16)..];
                let (quote_slice, saw_opener) = match lookback
                    .iter()
                    .rposition(|t| self.quote_open_tokens.contains(t))
                {
                    Some(idx) => (&lookback[idx + 1..], true),
                    None => (&lookback[lookback.len().saturating_sub(8)..], false),
                };

                if quote_slice.is_empty() {
                    for &t in &self.evidence_vocab {
                        out_mask.allow(t);
                    }
                    return;
                }

                if quote_slice.len() == 1 {
                    let t0 = quote_slice[0];
                    if let Some(followers) = self.unigram_followers.get(&t0) {
                        for &nxt in followers {
                            out_mask.allow(nxt);
                        }
                        for &close_t in &self.quote_close_tokens {
                            out_mask.allow(close_t);
                        }
                    }
                    return;
                }

                let qlen = quote_slice.len();
                let required_min = if saw_opener { qlen.min(4) } else { 2 };
                let t_last = quote_slice[qlen - 1];
                let t_prev = quote_slice[qlen - 2];
                let bucket = hash_bigram(t_prev, t_last);
                let mut cur = self.head[bucket];
                let mut probes = 0usize;
                let mut best_match = 0usize;
                let mut best_followers: [TokenId; 32] = [0; 32];
                let mut best_f_len = 0usize;

                while cur != NO_POS && probes < MAX_CHAIN_PROBES {
                    probes += 1;
                    let pos = cur as usize;
                    cur = self.prev_pos[pos];
                    if self.evidence_tokens[pos] != t_last
                        || self.evidence_tokens[pos - 1] != t_prev
                    {
                        continue;
                    }
                    let mut m = 2usize;
                    while m < qlen && pos >= m {
                        let at = self.evidence_tokens[pos - m];
                        if at == ARENA_SENTINEL || at != quote_slice[qlen - 1 - m] {
                            break;
                        }
                        m += 1;
                    }
                    if m < required_min {
                        continue;
                    }
                    let nxt_pos = pos + 1;
                    if nxt_pos >= self.evidence_tokens.len() {
                        continue;
                    }
                    let nxt_tok = self.evidence_tokens[nxt_pos];
                    if m > best_match {
                        best_match = m;
                        best_f_len = 0;
                        if nxt_tok != ARENA_SENTINEL && (nxt_tok as usize) < VOCAB_200K_SIZE {
                            best_followers[0] = nxt_tok;
                            best_f_len = 1;
                        }
                    } else if m == best_match
                        && nxt_tok != ARENA_SENTINEL
                        && (nxt_tok as usize) < VOCAB_200K_SIZE
                        && best_f_len < best_followers.len()
                        && !best_followers[..best_f_len].contains(&nxt_tok)
                    {
                        best_followers[best_f_len] = nxt_tok;
                        best_f_len += 1;
                    }
                }

                if best_match >= required_min {
                    for &tok in &best_followers[..best_f_len] {
                        out_mask.allow(tok);
                    }
                    for &close_t in &self.quote_close_tokens {
                        out_mask.allow(close_t);
                    }
                } else if !saw_opener {
                    if let Some(followers) = self.unigram_followers.get(&t_last) {
                        for &nxt in followers {
                            out_mask.allow(nxt);
                        }
                        for &close_t in &self.quote_close_tokens {
                            out_mask.allow(close_t);
                        }
                    }
                }
            }
            DfaState::GroundedNumericOrIdentifier => {
                out_mask.clear();
                if self.literal_trie.nodes.len() <= 1 {
                    return;
                }
                if let Some((node_idx, _matched_len)) =
                    self.literal_trie.match_longest_suffix(recent_tokens)
                {
                    let added = self.literal_trie.allow_children_of(node_idx, out_mask);
                    if self.literal_trie.nodes[node_idx].is_terminal || added == 0 {
                        for &t in &self.slot_exit_tokens {
                            out_mask.allow(t);
                        }
                    }
                } else {
                    self.literal_trie.allow_children_of(0, out_mask);
                }
            }
        }
        out_mask.disallow(self.delimiter_token);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn vocab_bitmask_200k_layout_is_exact_25000_bytes() {
        assert_eq!(std::mem::size_of::<VocabBitmask200k>(), 25_000);
        let mut mask = VocabBitmask200k::new_empty();
        assert_eq!(mask.count_allowed(), 0);
        mask.allow(0);
        mask.allow(199_999);
        mask.allow(200_000);
        assert!(mask.is_allowed(0));
        assert!(mask.is_allowed(199_999));
        assert!(!mask.is_allowed(200_000));
        assert_eq!(mask.count_allowed(), 2);
    }

    #[test]
    fn dfa_blocks_ungrounded_spans_numbers_and_identifiers() {
        let tok = O200kTokenizer::new();
        let text = "Struct VocabBitmask200k enforces max_connections = 4096 in 15µs.";
        let spans = vec![GroundedSpanInput::new("#s0", tok.encode_text(text), text)];
        let dfa = GroundedDecodingDfa::build(&tok, &spans);
        let mut mask = VocabBitmask200k::new_empty();

        let cite_prefix = tok.encode_text("Reference [#s");
        dfa.compute_allowed_vocab_bitmask(DfaState::SpanTagCitation, &cite_prefix, &mut mask);
        assert!(mask.is_allowed(tok.encode_text("0")[0]));
        assert!(!mask.is_allowed(tok.encode_text("1")[0]));
        assert!(!mask.is_allowed(tok.encode_text("99")[0]));

        let num_prefix = tok.encode_text("Limit is");
        assert!(dfa.accepts_token_sequence(
            DfaState::GroundedNumericOrIdentifier,
            &num_prefix,
            &tok.encode_text(" 4096")
        ));
        assert!(!dfa.accepts_token_sequence(
            DfaState::GroundedNumericOrIdentifier,
            &num_prefix,
            &tok.encode_text(" 4097")
        ));
        assert!(!dfa.accepts_token_sequence(
            DfaState::GroundedNumericOrIdentifier,
            &num_prefix,
            &tok.encode_text(" 8192")
        ));
    }
}
