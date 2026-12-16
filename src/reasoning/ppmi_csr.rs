//! Bounded compaction-time Positive PMI co-occurrence sketch and `TAG_PPMI_CSR = 16`
//! zero-allocation PRF association CSR for Babelea Sigma Phase 5B (Sub-Issue #16).
//!
//! Accumulates intra-span, adjacent-sentence, and parenthetical bilingual/acronym
//! co-occurrences (e.g. `自己回帰 (Autoregressive)`, `状態空間モデル (SSM)`) across
//! 24-bit lexical term IDs and [`ConceptId`]s within a strictly bounded flat open-addressed
//! Misra-Gries decay table (`<= 16 MiB`), emitting Top-16 quantized Positive PMI rows
//! (`(assoc_id_u24, weight_q8)`, max 64 bytes/term) with streaming merge (`merge_ppmi_sketches`)
//! and $O(1)$ zero-allocation query expansion (`expand_query_terms`).

use crate::reasoning::concept_csr::{ConceptId, ConceptPivotFst, CONCEPT_ID_MAX};
use crate::text_norm::{is_hiragana, is_jp_stop_bigram, is_kanji, is_katakana, is_stopword, light_stem};
use std::collections::BTreeMap;
use std::fmt;
use std::mem::size_of;

/// `.bpack` Sigma section tag for the quantized Top-16 Positive PMI association CSR.
pub const TAG_PPMI_CSR: u32 = 16;

/// Hard upper bound (`16 MiB`) on [`BoundedPpmiSketch`] heap footprint.
pub const MAX_PPMI_SKETCH_BYTES: usize = 16 * 1024 * 1024;

/// Minimum allowed sketch memory budget (`16 KiB`).
pub const MIN_PPMI_SKETCH_BYTES: usize = 16 * 1024;

/// Default sketch memory budget (`4 MiB`, configurable up to `16 MiB`).
pub const DEFAULT_PPMI_SKETCH_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of associated entries emitted per term in `TAG_PPMI_CSR`.
pub const PPMI_TOP_K: usize = 16;

/// Maximum serialized association row footprint per term (`16 * 4 = 64` bytes).
pub const MAX_PPMI_ROW_BYTES: usize = PPMI_TOP_K * 4;

/// Bit 23 (`0x0080_0000`) distinguishes [`ConceptId`] pivots from lexical/phrase IDs
/// inside the shared 24-bit `assoc_id_u24` namespace (`0x0000_0001..=0x00FF_FFFF`).
pub const ASSOC_CONCEPT_BIT_U24: u32 = 0x0080_0000;

const ASSOC_PAYLOAD_MASK_U23: u32 = 0x007F_FFFF;
const PPMI_MAGIC: [u8; 4] = *b"BPPM";
const PPMI_VERSION: u32 = 1;
const EMPTY_HASH_SLOT: u32 = u32::MAX;

/// Fixed-point Q4 co-occurrence increment for terms appearing inside the same span.
const INTRA_SPAN_WEIGHT_Q4: u32 = 16;

/// Fixed-point Q4 co-occurrence increment across adjacent sentence boundaries (`0.5x`).
const ADJACENT_SPAN_WEIGHT_Q4: u32 = 8;

/// Amplified fixed-point Q4 increment (`6.0x`) for explicit parenthetical appositions
/// (`自己回帰 (Autoregressive)`, `State Space Model (SSM)`).
const PARENTHETICAL_APPOSITION_WEIGHT_Q4: u32 = 96;

/// Upper PPMI saturation ceiling mapped to `weight_q8 = 255`.
const MAX_PPMI_LOG_CEILING: f64 = 8.0;

/// Quantized 4-byte Positive PMI association entry (`24-bit ID + 8-bit quantized weight`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PpmiAssocEntry {
    pub assoc_id_u24: u32,
    pub weight_q8: u8,
}

impl PpmiAssocEntry {
    #[inline]
    pub const fn new(assoc_id_u24: u32, weight_q8: u8) -> Self {
        Self {
            assoc_id_u24: assoc_id_u24 & CONCEPT_ID_MAX,
            weight_q8,
        }
    }

    /// Encodes this entry into its exact 4-byte wire representation `[id_lo, id_mid, id_hi, weight_q8]`.
    #[inline]
    pub const fn to_wire_bytes(self) -> [u8; 4] {
        let id = self.assoc_id_u24 & CONCEPT_ID_MAX;
        [
            id as u8,
            (id >> 8) as u8,
            (id >> 16) as u8,
            self.weight_q8,
        ]
    }

    /// Decodes a 4-byte wire representation into a [`PpmiAssocEntry`].
    #[inline]
    pub const fn from_wire_bytes(b: [u8; 4]) -> Self {
        let id = (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16);
        Self {
            assoc_id_u24: id,
            weight_q8: b[3],
        }
    }

    /// Dequantizes `weight_q8` (`1..=255`) back to an approximate Positive PMI score in `(0.0, 8.0]`.
    #[inline]
    pub fn ppmi_f32(self) -> f32 {
        (self.weight_q8 as f32 / 255.0) * (MAX_PPMI_LOG_CEILING as f32)
    }

    /// Returns `true` iff this 24-bit association ID encodes a [`ConceptId`].
    #[inline]
    pub const fn is_concept(self) -> bool {
        (self.assoc_id_u24 & ASSOC_CONCEPT_BIT_U24) != 0
    }
}

/// Deserialization error for `TAG_PPMI_CSR = 16`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PpmiCsrError {
    InvalidMagic,
    UnsupportedVersion(u32),
    UnexpectedTag(u32),
    TruncatedInput,
    ChecksumMismatch,
    RowExceedsTop16(u8),
    CorruptDictionary(&'static str),
}

impl fmt::Display for PpmiCsrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid PPMI CSR magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported PPMI CSR version {v}"),
            Self::UnexpectedTag(t) => write!(f, "unexpected section tag {t} (expected {TAG_PPMI_CSR})"),
            Self::TruncatedInput => write!(f, "truncated PPMI CSR binary payload"),
            Self::ChecksumMismatch => write!(f, "PPMI CSR checksum mismatch"),
            Self::RowExceedsTop16(n) => write!(f, "PPMI row length {n} exceeds Top-16 (64B) limit"),
            Self::CorruptDictionary(msg) => write!(f, "corrupt PPMI CSR dictionary: {msg}"),
        }
    }
}

impl std::error::Error for PpmiCsrError {}

// ============================================================================
// 24-bit Unified Association ID Helpers (Lexical / BPE / Phrase / ConceptId)
// ============================================================================

/// Hashes a normalized surface term or phrase into a non-zero 23-bit lexical association ID
/// (`0x00_0001..=0x7F_FFFF`, with bit 23 = `0`).
#[inline]
pub fn term_assoc_id_u24(normalized_term: &str) -> u32 {
    let h = fnv1a64(normalized_term.as_bytes());
    let folded = ((h ^ (h >> 23) ^ (h >> 46)) as u32) & ASSOC_PAYLOAD_MASK_U23;
    if folded == 0 {
        1
    } else {
        folded
    }
}

/// Maps a raw BPE `TokenId` (`u32`) into a non-zero 23-bit lexical association ID (`bit 23 = 0`)
/// without decoding tokens back to UTF-8 strings (zero re-tokenization during K-way merge).
#[inline]
pub fn bpe_token_assoc_id_u24(token_id: u32) -> u32 {
    let mut x = token_id.wrapping_mul(0x9E37_79B9);
    x ^= x >> 15;
    let folded = x & ASSOC_PAYLOAD_MASK_U23;
    if folded == 0 {
        1
    } else {
        folded
    }
}

/// Maps a [`ConceptId`] into the upper half of the 24-bit association namespace (`bit 23 = 1`).
#[inline]
pub const fn concept_assoc_id_u24(concept_id: ConceptId) -> u32 {
    ASSOC_CONCEPT_BIT_U24 | (concept_id.raw() & ASSOC_PAYLOAD_MASK_U23)
}

/// Extracts high-information 24-bit lexical, CJK compound, acronym, and optional [`ConceptId`]
/// association IDs from `text` in a single pass.
pub fn extract_ppmi_term_ids(text: &str, fst: Option<&ConceptPivotFst>) -> Vec<u32> {
    let mut ids = Vec::new();
    collect_lexical_term_ids(text, false, &mut ids);
    if let Some(concept_fst) = fst {
        for m in concept_fst.resolve_text_concepts(text) {
            push_unique_u24(&mut ids, concept_assoc_id_u24(m.concept_id));
        }
    }
    ids
}

fn collect_lexical_term_ids(text: &str, preserve_short_acronyms: bool, out: &mut Vec<u32>) {
    let mut idx = 0usize;
    while idx < text.len() {
        let ch = text[idx..].chars().next().unwrap();
        if ch.is_ascii_alphanumeric() {
            let start = idx;
            let mut end = idx + 1;
            while end < text.len() && text.as_bytes()[end].is_ascii_alphanumeric() {
                end += 1;
            }
            let raw = &text[start..end];
            let is_upper_acr = raw.len() >= 2
                && raw.len() <= 8
                && raw.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                && raw.bytes().any(|b| b.is_ascii_uppercase());
            let low = raw.to_ascii_lowercase();
            if is_upper_acr || (preserve_short_acronyms && low.len() == 2 && !is_stopword(&low)) {
                push_unique_u24(out, term_assoc_id_u24(&low));
            } else if low.len() >= 3 && !is_stopword(&low) && !low.bytes().all(|b| b.is_ascii_digit()) {
                let stem = light_stem(&low);
                if stem.len() >= 2 {
                    push_unique_u24(out, term_assoc_id_u24(&stem));
                }
            }
            idx = end;
        } else if is_kanji(ch) || is_katakana(ch) {
            let is_kata = is_katakana(ch);
            let start = idx;
            let mut end = idx + ch.len_utf8();
            let mut chars = vec![ch];
            while end < text.len() {
                let nc = text[end..].chars().next().unwrap();
                let same = if is_kata {
                    is_katakana(nc)
                } else {
                    is_kanji(nc)
                };
                if same {
                    chars.push(nc);
                    end += nc.len_utf8();
                } else {
                    break;
                }
            }
            let whole = &text[start..end];
            if (2..=10).contains(&chars.len()) && !is_jp_stop_bigram(whole) {
                push_unique_u24(out, term_assoc_id_u24(whole));
            }
            if chars.len() >= 3 {
                for w in chars.windows(2) {
                    let mut bg = String::with_capacity(6);
                    bg.push(w[0]);
                    bg.push(w[1]);
                    if !is_jp_stop_bigram(&bg) {
                        push_unique_u24(out, term_assoc_id_u24(&bg));
                    }
                }
            }
            idx = end;
        } else if ch.is_alphabetic() && !is_hiragana(ch) {
            let start = idx;
            let mut end = idx + ch.len_utf8();
            while end < text.len() {
                let nc = text[end..].chars().next().unwrap();
                if nc.is_alphabetic() && !is_kanji(nc) && !is_katakana(nc) && !is_hiragana(nc) {
                    end += nc.len_utf8();
                } else {
                    break;
                }
            }
            let low = text[start..end].to_lowercase();
            if low.chars().count() >= 2 && !is_stopword(&low) {
                push_unique_u24(out, term_assoc_id_u24(&low));
            }
            idx = end;
        } else {
            idx += ch.len_utf8();
        }
    }
}

/// Discovers bilingual parenthetical appositions (`自己回帰 (Autoregressive)`,
/// `自己回帰（Autoregressive）`) and inline acronym definitions (`State Space Model (SSM)`,
/// `状態空間モデル (SSM)`), returning `(head_ids, gloss_ids)` pairs for high-salience binding.
pub fn extract_parenthetical_pairs(text: &str) -> Vec<(Vec<u32>, Vec<u32>)> {
    let mut pairs = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let (open_byte, ch) = chars[i];
        let close_target = match ch {
            '(' => Some(')'),
            '（' => Some('）'),
            '【' => Some('】'),
            _ => None,
        };
        let Some(close_ch) = close_target else {
            i += 1;
            continue;
        };
        let mut close_idx = None;
        for (j, &(_, c)) in chars.iter().enumerate().skip(i + 1) {
            if c == close_ch {
                close_idx = Some(j);
                break;
            }
            if matches!(c, '(' | '（' | '【' | '\n') || j - i > 64 {
                break;
            }
        }
        let Some(cj) = close_idx else {
            i += 1;
            continue;
        };
        let inner_start = open_byte + ch.len_utf8();
        let inner_end = chars[cj].0;
        let inner = text[inner_start..inner_end].trim();
        if !inner.is_empty() {
            let head_slice = extract_appositive_head_before(&text[..open_byte], inner);
            if !head_slice.is_empty() {
                let mut head_ids = Vec::new();
                collect_lexical_term_ids(head_slice, true, &mut head_ids);
                // If the head is a multi-word phrase for an acronym (e.g. "State Space Model" -> "SSM"),
                // also emit the joined multi-word phrase ID if needed alongside its content stems.
                let mut gloss_ids = Vec::new();
                collect_lexical_term_ids(inner, true, &mut gloss_ids);
                if !head_ids.is_empty() && !gloss_ids.is_empty() {
                    pairs.push((head_ids, gloss_ids));
                }
            }
        }
        i = cj + 1;
    }
    pairs
}

fn extract_appositive_head_before<'a>(prefix: &'a str, inner: &str) -> &'a str {
    let trimmed = prefix.trim_end();
    if trimmed.is_empty() {
        return "";
    }
    let is_ascii_acr = inner.len() >= 2
        && inner.len() <= 6
        && inner.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        && inner.bytes().any(|b| b.is_ascii_uppercase());

    // Check if the trailing characters of `trimmed` are CJK/Katakana: take the trailing contiguous
    // Kanji+Katakana span (up to 12 chars), stopping at Japanese particles/punctuation.
    if let Some(last_c) = trimmed.chars().next_back() {
        if is_kanji(last_c) || is_katakana(last_c) {
            let mut start_byte = trimmed.len();
            let mut count = 0usize;
            for (b_idx, c) in trimmed.char_indices().rev() {
                if (is_kanji(c) || is_katakana(c)) && count < 12 {
                    start_byte = b_idx;
                    count += 1;
                } else {
                    break;
                }
            }
            return &trimmed[start_byte..];
        }
    }

    // Otherwise take up to N trailing whitespace-separated words (matching acronym length if acronym, else up to 3 words).
    let max_words = if is_ascii_acr {
        inner.len().clamp(2, 6)
    } else {
        3
    };
    let mut word_count = 0usize;
    let mut start_byte = 0usize;
    let mut in_word = false;
    for (b_idx, c) in trimmed.char_indices().rev() {
        if c.is_alphanumeric() || c == '-' {
            in_word = true;
            start_byte = b_idx;
        } else if c.is_whitespace() {
            if in_word {
                word_count += 1;
                in_word = false;
                if word_count >= max_words {
                    start_byte = b_idx + c.len_utf8();
                    break;
                }
            }
        } else {
            // Stop at punctuation/clause delimiters.
            start_byte = b_idx + c.len_utf8();
            break;
        }
    }
    trimmed[start_byte..].trim()
}

#[inline]
fn push_unique_u24(vec: &mut Vec<u32>, val: u32) {
    let v = val & CONCEPT_ID_MAX;
    if v != 0 && !vec.contains(&v) {
        vec.push(v);
    }
}

// ============================================================================
// `BoundedPpmiSketch`: Strictly Capped (`<= 16 MiB`) Open-Addressed Decay Table
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct UnigramSlot {
    id_u24: u32, // 0 = empty
    count_q4: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CoocSlot {
    pair_key: u64, // 0 = empty; canonical undirected ((min_u24 as u64) << 24) | (max_u24 as u64)
    weight_q4: u32,
    _reserved: u32,
}

/// Strictly memory-capped (`<= 16 MiB`) streaming co-occurrence sketch using flat
/// open-addressed linear-probing tables with Misra-Gries / exponential halving decay
/// on table saturation (zero dynamic rehashing or unbounded heap allocations).
#[derive(Clone, Debug)]
pub struct BoundedPpmiSketch {
    max_budget_bytes: usize,
    unigrams: Vec<UnigramSlot>,
    unigram_used: usize,
    coocs: Vec<CoocSlot>,
    cooc_used: usize,
    total_mass_q4: u64,
    decay_generations: u32,
}

impl Default for BoundedPpmiSketch {
    fn default() -> Self {
        Self::new(DEFAULT_PPMI_SKETCH_BYTES)
    }
}

impl BoundedPpmiSketch {
    /// Creates a new [`BoundedPpmiSketch`] whose total memory usage is strictly capped at
    /// `budget_bytes` (clamped into `MIN_PPMI_SKETCH_BYTES..=MAX_PPMI_SKETCH_BYTES`, i.e. `<= 16 MiB`).
    pub fn new(budget_bytes: usize) -> Self {
        let clamped = budget_bytes.clamp(MIN_PPMI_SKETCH_BYTES, MAX_PPMI_SKETCH_BYTES);
        let overhead = size_of::<Self>();
        let usable = clamped.saturating_sub(overhead);

        // Allocate ~20% to flat unigram table (8B/slot) and ~80% to flat pair table (16B/slot),
        // rounding down to powers of two so total footprint NEVER exceeds `clamped`.
        let uni_budget = usable / 5;
        let uni_slots_raw = (uni_budget / size_of::<UnigramSlot>()).max(64);
        let uni_cap = prev_power_of_two(uni_slots_raw);
        let uni_bytes = uni_cap * size_of::<UnigramSlot>();

        let cooc_budget = usable.saturating_sub(uni_bytes);
        let cooc_slots_raw = (cooc_budget / size_of::<CoocSlot>()).max(64);
        let cooc_cap = prev_power_of_two(cooc_slots_raw);

        let mut unigrams = Vec::new();
        unigrams.reserve_exact(uni_cap);
        unigrams.resize(uni_cap, UnigramSlot::default());

        let mut coocs = Vec::new();
        coocs.reserve_exact(cooc_cap);
        coocs.resize(cooc_cap, CoocSlot::default());

        let sketch = Self {
            max_budget_bytes: clamped,
            unigrams,
            unigram_used: 0,
            coocs,
            cooc_used: 0,
            total_mass_q4: 0,
            decay_generations: 0,
        };
        debug_assert!(sketch.memory_usage_bytes() <= clamped);
        sketch
    }

    /// Returns the configured memory ceiling in bytes (`<= 16 MiB`).
    #[inline]
    pub fn max_budget_bytes(&self) -> usize {
        self.max_budget_bytes
    }

    /// Returns the exact current struct + backing table allocation in bytes.
    #[inline]
    pub fn memory_usage_bytes(&self) -> usize {
        size_of::<Self>()
            + self.unigrams.capacity() * size_of::<UnigramSlot>()
            + self.coocs.capacity() * size_of::<CoocSlot>()
    }

    /// Returns the number of active unigram keys in the sketch.
    #[inline]
    pub fn active_unigrams(&self) -> usize {
        self.unigram_used
    }

    /// Returns the number of active co-occurrence pairs in the sketch.
    #[inline]
    pub fn active_pairs(&self) -> usize {
        self.cooc_used
    }

    /// Returns the number of Misra-Gries / halving decay sweeps triggered under heavy load.
    #[inline]
    pub fn decay_generations(&self) -> u32 {
        self.decay_generations
    }

    /// Observes pre-extracted 24-bit IDs within a single span (zero BPE re-encoding).
    pub fn observe_id_span(&mut self, ids_u24: &[u32]) {
        self.observe_weighted_clique(ids_u24, INTRA_SPAN_WEIGHT_Q4);
    }

    /// Observes cross-boundary co-occurrences between two adjacent sentence spans (`0.5x` weight).
    pub fn observe_adjacent_id_spans(&mut self, prev_ids_u24: &[u32], curr_ids_u24: &[u32]) {
        let cap_prev = prev_ids_u24.len().min(24);
        let cap_curr = curr_ids_u24.len().min(24);
        for &a_raw in &prev_ids_u24[..cap_prev] {
            let a = a_raw & CONCEPT_ID_MAX;
            if a == 0 {
                continue;
            }
            for &b_raw in &curr_ids_u24[..cap_curr] {
                let b = b_raw & CONCEPT_ID_MAX;
                if b == 0 || a == b {
                    continue;
                }
                self.add_unigram(a, ADJACENT_SPAN_WEIGHT_Q4 / 2);
                self.add_unigram(b, ADJACENT_SPAN_WEIGHT_Q4 / 2);
                self.add_pair(a, b, ADJACENT_SPAN_WEIGHT_Q4);
            }
        }
    }

    /// Observes a single UTF-8 text span, accumulating intra-span lexical & [`ConceptId`]
    /// co-occurrences AND automatically boosting bilingual parenthetical / acronym appositions.
    pub fn observe_text_span(&mut self, text: &str, fst: Option<&ConceptPivotFst>) -> Vec<u32> {
        let ids = extract_ppmi_term_ids(text, fst);
        self.observe_id_span(&ids);

        for (heads, glosses) in extract_parenthetical_pairs(text) {
            for &h in &heads {
                self.add_unigram(h, INTRA_SPAN_WEIGHT_Q4);
            }
            for &g in &glosses {
                self.add_unigram(g, INTRA_SPAN_WEIGHT_Q4);
            }
            for &h in &heads {
                for &g in &glosses {
                    if h != 0 && g != 0 && h != g {
                        self.add_pair(h, g, PARENTHETICAL_APPOSITION_WEIGHT_Q4);
                    }
                }
            }
        }
        ids
    }

    /// Observes an ordered sequence of adjacent sentences/spans from a document, capturing
    /// intra-span, adjacent-sentence, and parenthetical co-occurrences in one pass.
    pub fn observe_document_spans<S: AsRef<str>>(
        &mut self,
        spans: &[S],
        fst: Option<&ConceptPivotFst>,
    ) {
        let mut prev_ids: Vec<u32> = Vec::new();
        for span in spans {
            let cur_ids = self.observe_text_span(span.as_ref(), fst);
            if !prev_ids.is_empty() && !cur_ids.is_empty() {
                self.observe_adjacent_id_spans(&prev_ids, &cur_ids);
            }
            prev_ids = cur_ids;
        }
    }

    fn observe_weighted_clique(&mut self, ids_u24: &[u32], weight_q4: u32) {
        // Bound per-span clique degree to 32 unique IDs to guarantee O(1) per-span worst-case time.
        let mut uniq = [0u32; 32];
        let mut n = 0usize;
        for &raw in ids_u24 {
            let id = raw & CONCEPT_ID_MAX;
            if id == 0 {
                continue;
            }
            if !uniq[..n].contains(&id) {
                uniq[n] = id;
                n += 1;
                if n == uniq.len() {
                    break;
                }
            }
        }
        if n == 0 {
            return;
        }
        for &id in &uniq[..n] {
            self.add_unigram(id, weight_q4);
        }
        for i in 0..n {
            for j in (i + 1)..n {
                self.add_pair(uniq[i], uniq[j], weight_q4);
            }
        }
    }

    #[inline]
    fn add_unigram(&mut self, id_u24: u32, delta_q4: u32) {
        if id_u24 == 0 || delta_q4 == 0 {
            return;
        }
        if self.unigram_used * 4 >= self.unigrams.len() * 3 {
            self.decay_unigrams_in_place();
        }
        let mask = self.unigrams.len() - 1;
        let mut idx = (mix_u32(id_u24) as usize) & mask;
        for _ in 0..self.unigrams.len() {
            let slot = &mut self.unigrams[idx];
            if slot.id_u24 == id_u24 {
                slot.count_q4 = slot.count_q4.saturating_add(delta_q4);
                self.total_mass_q4 = self.total_mass_q4.saturating_add(delta_q4 as u64);
                return;
            }
            if slot.id_u24 == 0 {
                slot.id_u24 = id_u24;
                slot.count_q4 = delta_q4;
                self.unigram_used += 1;
                self.total_mass_q4 = self.total_mass_q4.saturating_add(delta_q4 as u64);
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn lookup_unigram(&self, id_u24: u32) -> u32 {
        let mask = self.unigrams.len() - 1;
        let mut idx = (mix_u32(id_u24) as usize) & mask;
        for _ in 0..self.unigrams.len() {
            let slot = self.unigrams[idx];
            if slot.id_u24 == id_u24 {
                return slot.count_q4;
            }
            if slot.id_u24 == 0 {
                return 0;
            }
            idx = (idx + 1) & mask;
        }
        0
    }

    #[inline]
    fn add_pair(&mut self, a_u24: u32, b_u24: u32, delta_q4: u32) {
        if a_u24 == 0 || b_u24 == 0 || a_u24 == b_u24 || delta_q4 == 0 {
            return;
        }
        if self.cooc_used * 4 >= self.coocs.len() * 3 {
            self.decay_coocs_in_place();
        }
        let (lo, hi) = if a_u24 < b_u24 {
            (a_u24 as u64, b_u24 as u64)
        } else {
            (b_u24 as u64, a_u24 as u64)
        };
        let key = (lo << 24) | hi;
        self.insert_raw_pair_key(key, delta_q4);
    }

    #[inline]
    fn insert_raw_pair_key(&mut self, key: u64, delta_q4: u32) {
        let mask = self.coocs.len() - 1;
        let mut idx = (mix_u64(key) as usize) & mask;
        for _ in 0..self.coocs.len() {
            let slot = &mut self.coocs[idx];
            if slot.pair_key == key {
                slot.weight_q4 = slot.weight_q4.saturating_add(delta_q4);
                return;
            }
            if slot.pair_key == 0 {
                slot.pair_key = key;
                slot.weight_q4 = delta_q4;
                self.cooc_used += 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Misra-Gries / decayed-heavy-hitter compaction in-place with zero new heap buffer:
    /// decrements low-weight noise and re-clusters surviving open-addressed chains in $O(M)$ time.
    fn decay_unigrams_in_place(&mut self) {
        self.decay_generations = self.decay_generations.saturating_add(1);
        let cap = self.unigrams.len();
        let mask = cap - 1;
        let mut new_total = 0u64;
        for slot in &mut self.unigrams {
            if slot.id_u24 != 0 {
                // Misra-Gries step: subtract minimum quantum (INTRA_SPAN_WEIGHT_Q4 / 2 = 8) and halve.
                let next = slot.count_q4.saturating_sub(8) >> 1;
                if next == 0 {
                    slot.id_u24 = 0;
                    slot.count_q4 = 0;
                } else {
                    slot.count_q4 = next;
                    new_total += next as u64;
                }
            }
        }
        self.total_mass_q4 = new_total.max(16);
        self.unigram_used = recluster_unigrams(&mut self.unigrams, mask);
    }

    fn decay_coocs_in_place(&mut self) {
        self.decay_generations = self.decay_generations.saturating_add(1);
        let cap = self.coocs.len();
        let mask = cap - 1;
        for slot in &mut self.coocs {
            if slot.pair_key != 0 {
                let next = slot.weight_q4.saturating_sub(8) >> 1;
                if next == 0 {
                    slot.pair_key = 0;
                    slot.weight_q4 = 0;
                } else {
                    slot.weight_q4 = next;
                }
            }
        }
        self.cooc_used = recluster_coocs(&mut self.coocs, mask);
    }

    /// Finalizes the bounded sketch into a quantized Top-16 Positive PMI [`PpmiCsrIndex`]
    /// (`TAG_PPMI_CSR = 16`, max 64 bytes/term).
    pub fn build_csr(&self) -> PpmiCsrIndex {
        let mut rows: BTreeMap<u32, Vec<PpmiAssocEntry>> = BTreeMap::new();
        if self.cooc_used == 0 || self.total_mass_q4 == 0 {
            return PpmiCsrIndex::from_sorted_rows(&rows);
        }

        // Smooth total corpus mass so low-frequency terms yield calibrated Positive PMI.
        let total_n = (self.total_mass_q4 as f64).max(64.0) * 2.0;
        let smooth_k = 8.0f64;

        for slot in &self.coocs {
            if slot.pair_key == 0 || slot.weight_q4 == 0 {
                continue;
            }
            let a = ((slot.pair_key >> 24) & (CONCEPT_ID_MAX as u64)) as u32;
            let b = (slot.pair_key & (CONCEPT_ID_MAX as u64)) as u32;
            if a == 0 || b == 0 || a == b {
                continue;
            }
            let ca = (self.lookup_unigram(a) as f64) + smooth_k;
            let cb = (self.lookup_unigram(b) as f64) + smooth_k;
            let cab = slot.weight_q4 as f64;

            let ratio = (cab * total_n) / (ca * cb);
            if ratio <= 1.0 {
                continue;
            }
            let ppmi = ratio.ln();
            if ppmi <= 0.05 {
                continue;
            }
            let q8 = quantize_ppmi_q8(ppmi);
            if q8 == 0 {
                continue;
            }
            rows.entry(a).or_default().push(PpmiAssocEntry::new(b, q8));
            rows.entry(b).or_default().push(PpmiAssocEntry::new(a, q8));
        }

        for list in rows.values_mut() {
            list.sort_by(|x, y| {
                y.weight_q8
                    .cmp(&x.weight_q8)
                    .then_with(|| x.assoc_id_u24.cmp(&y.assoc_id_u24))
            });
            list.dedup_by_key(|e| e.assoc_id_u24);
            if list.len() > PPMI_TOP_K {
                list.truncate(PPMI_TOP_K);
            }
        }

        PpmiCsrIndex::from_sorted_rows(&rows)
    }
}

/// Streaming merge combiner (`merge_ppmi_sketches`) aggregating multiple shard-level
/// [`BoundedPpmiSketch`]es into a single bounded sketch (`<= budget_bytes <= 16 MiB`)
/// with zero document re-tokenization.
pub fn merge_ppmi_sketches(
    sketches: &[&BoundedPpmiSketch],
    budget_bytes: usize,
) -> BoundedPpmiSketch {
    let mut merged = BoundedPpmiSketch::new(budget_bytes);
    for sk in sketches {
        for u in &sk.unigrams {
            if u.id_u24 != 0 && u.count_q4 != 0 {
                merged.add_unigram(u.id_u24, u.count_q4);
            }
        }
        for c in &sk.coocs {
            if c.pair_key != 0 && c.weight_q4 != 0 {
                if merged.cooc_used * 4 >= merged.coocs.len() * 3 {
                    merged.decay_coocs_in_place();
                }
                merged.insert_raw_pair_key(c.pair_key, c.weight_q4);
            }
        }
    }
    merged
}

fn recluster_unigrams(slots: &mut [UnigramSlot], mask: usize) -> usize {
    let cap = slots.len();
    let mut used = 0usize;
    for s in slots.iter() {
        if s.id_u24 != 0 {
            used += 1;
        }
    }
    for i in 0..cap {
        if slots[i].id_u24 == 0 {
            continue;
        }
        let ideal = (mix_u32(slots[i].id_u24) as usize) & mask;
        if ideal == i {
            continue;
        }
        let item = slots[i];
        slots[i] = UnigramSlot::default();
        let mut dst = ideal;
        loop {
            if slots[dst].id_u24 == 0 {
                slots[dst] = item;
                break;
            }
            dst = (dst + 1) & mask;
        }
    }
    used
}

fn recluster_coocs(slots: &mut [CoocSlot], mask: usize) -> usize {
    let cap = slots.len();
    let mut used = 0usize;
    for s in slots.iter() {
        if s.pair_key != 0 {
            used += 1;
        }
    }
    for i in 0..cap {
        if slots[i].pair_key == 0 {
            continue;
        }
        let ideal = (mix_u64(slots[i].pair_key) as usize) & mask;
        if ideal == i {
            continue;
        }
        let item = slots[i];
        slots[i] = CoocSlot::default();
        let mut dst = ideal;
        loop {
            if slots[dst].pair_key == 0 {
                slots[dst] = item;
                break;
            }
            dst = (dst + 1) & mask;
        }
    }
    used
}

#[inline]
fn quantize_ppmi_q8(ppmi: f64) -> u8 {
    if !ppmi.is_finite() || ppmi <= 0.0 {
        return 0;
    }
    let scaled = ((ppmi.min(MAX_PPMI_LOG_CEILING) / MAX_PPMI_LOG_CEILING) * 255.0).round();
    (scaled as u32).clamp(1, 255) as u8
}

// ============================================================================
// `TAG_PPMI_CSR = 16` Compact CSR & O(1) Zero-Allocation PRF Query Expansion
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PpmiDictEntry {
    term_id_u24: u32,
    row_offset: u32,
    row_len: u8,
}

/// Compact quantized Top-16 Positive PMI CSR (`TAG_PPMI_CSR = 16`, max 64 bytes/term)
/// with $O(1)$ open-addressed lookup directory and zero-allocation PRF query expansion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PpmiCsrIndex {
    dict: Vec<PpmiDictEntry>,
    entries: Vec<PpmiAssocEntry>,
    hash_dir: Vec<u32>, // power-of-two open-addressed table mapping term_id_u24 -> dict index
}

impl PpmiCsrIndex {
    fn from_sorted_rows(rows: &BTreeMap<u32, Vec<PpmiAssocEntry>>) -> Self {
        let mut dict = Vec::with_capacity(rows.len());
        let mut entries = Vec::with_capacity(rows.len() * 4);

        for (&term_id, list) in rows {
            if term_id == 0 || list.is_empty() {
                continue;
            }
            let row_offset = entries.len() as u32;
            let take_n = list.len().min(PPMI_TOP_K);
            entries.extend_from_slice(&list[..take_n]);
            dict.push(PpmiDictEntry {
                term_id_u24: term_id & CONCEPT_ID_MAX,
                row_offset,
                row_len: take_n as u8,
            });
        }

        let hash_dir = build_hash_dir(&dict);
        Self {
            dict,
            entries,
            hash_dir,
        }
    }

    /// Returns the number of indexed head terms with non-empty PPMI rows.
    #[inline]
    pub fn num_terms(&self) -> usize {
        self.dict.len()
    }

    /// Returns the total number of 4-byte quantized PPMI association entries across all rows.
    #[inline]
    pub fn num_entries(&self) -> usize {
        self.entries.len()
    }

    /// $O(1)$ zero-allocation lookup returning the Top-16 (`<= 16`, max 64 bytes) quantized
    /// Positive PMI neighbors for `term_id_u24`.
    #[inline]
    pub fn associations_for(&self, term_id_u24: u32) -> &[PpmiAssocEntry] {
        let key = term_id_u24 & CONCEPT_ID_MAX;
        if key == 0 || self.hash_dir.is_empty() {
            return &[];
        }
        let mask = self.hash_dir.len() - 1;
        let mut slot = (mix_u32(key) as usize) & mask;
        for _ in 0..self.hash_dir.len() {
            let d_idx = self.hash_dir[slot];
            if d_idx == EMPTY_HASH_SLOT {
                return &[];
            }
            let d = self.dict[d_idx as usize];
            if d.term_id_u24 == key {
                let start = d.row_offset as usize;
                let end = start + (d.row_len as usize);
                return &self.entries[start..end];
            }
            slot = (slot + 1) & mask;
        }
        &[]
    }

    /// $O(1)$ **zero-allocation** Pseudo-Relevance Feedback (PRF) query expansion:
    /// expands `query_ids_u24` into `out_buf` without allocating any heap memory,
    /// deduplicating targets, filtering out input query terms, and sorting `out_buf[..n]`
    /// in descending `weight_q8` order. Returns the number of expansion entries written.
    pub fn expand_query_terms(
        &self,
        query_ids_u24: &[u32],
        out_buf: &mut [PpmiAssocEntry],
    ) -> usize {
        if query_ids_u24.is_empty() || out_buf.is_empty() || self.dict.is_empty() {
            return 0;
        }
        let mut written = 0usize;

        for &raw_q in query_ids_u24 {
            let qid = raw_q & CONCEPT_ID_MAX;
            if qid == 0 {
                continue;
            }
            let row = self.associations_for(qid);
            for &cand in row {
                // Do not echo terms already present in the input query.
                if query_ids_u24
                    .iter()
                    .any(|&inp| (inp & CONCEPT_ID_MAX) == cand.assoc_id_u24)
                {
                    continue;
                }
                // Check if `cand.assoc_id_u24` is already present in `out_buf[..written]`.
                let mut merged_existing = false;
                for existing in &mut out_buf[..written] {
                    if existing.assoc_id_u24 == cand.assoc_id_u24 {
                        // Combine multi-anchor resonance using damped saturating boost.
                        let boosted = (existing.weight_q8.max(cand.weight_q8))
                            .saturating_add(existing.weight_q8.min(cand.weight_q8) / 4);
                        existing.weight_q8 = boosted;
                        merged_existing = true;
                        break;
                    }
                }
                if !merged_existing {
                    if written < out_buf.len() {
                        out_buf[written] = cand;
                        written += 1;
                    } else {
                        // Evict minimum-weight entry in `out_buf` if `cand` is strictly stronger.
                        let mut min_idx = 0usize;
                        for k in 1..written {
                            if out_buf[k].weight_q8 < out_buf[min_idx].weight_q8 {
                                min_idx = k;
                            }
                        }
                        if cand.weight_q8 > out_buf[min_idx].weight_q8 {
                            out_buf[min_idx] = cand;
                        }
                    }
                }
            }
        }

        // In-place insertion sort over `out_buf[..written]` (zero allocation, typically <= 32 items).
        for i in 1..written {
            let key = out_buf[i];
            let mut j = i;
            while j > 0
                && (out_buf[j - 1].weight_q8 < key.weight_q8
                    || (out_buf[j - 1].weight_q8 == key.weight_q8
                        && out_buf[j - 1].assoc_id_u24 > key.assoc_id_u24))
            {
                out_buf[j] = out_buf[j - 1];
                j -= 1;
            }
            out_buf[j] = key;
        }
        written
    }

    /// Serializes `TAG_PPMI_CSR = 16` into its compact binary CSR wire representation
    /// (8B dictionary entries + 4B quantized association entries, max 64B per term, + 8B checksum).
    pub fn to_bytes(&self) -> Vec<u8> {
        let total_len = 20 + (self.dict.len() * 8) + (self.entries.len() * 4) + 8;
        let mut buf = Vec::with_capacity(total_len);
        buf.extend_from_slice(&PPMI_MAGIC);
        buf.extend_from_slice(&PPMI_VERSION.to_le_bytes());
        buf.extend_from_slice(&TAG_PPMI_CSR.to_le_bytes());
        buf.extend_from_slice(&(self.dict.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());

        for d in &self.dict {
            let packed_id_len = (d.term_id_u24 & CONCEPT_ID_MAX) | ((d.row_len as u32) << 24);
            buf.extend_from_slice(&packed_id_len.to_le_bytes());
            buf.extend_from_slice(&d.row_offset.to_le_bytes());
        }
        for e in &self.entries {
            buf.extend_from_slice(&e.to_wire_bytes());
        }

        let checksum = fnv1a64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    /// Deserializes and validates a `TAG_PPMI_CSR = 16` index from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PpmiCsrError> {
        if bytes.len() < 28 {
            return Err(PpmiCsrError::TruncatedInput);
        }
        if bytes[0..4] != PPMI_MAGIC {
            return Err(PpmiCsrError::InvalidMagic);
        }
        let version = read_u32_le(bytes, 4);
        if version != PPMI_VERSION {
            return Err(PpmiCsrError::UnsupportedVersion(version));
        }
        let tag = read_u32_le(bytes, 8);
        if tag != TAG_PPMI_CSR {
            return Err(PpmiCsrError::UnexpectedTag(tag));
        }
        let num_terms = read_u32_le(bytes, 12) as usize;
        let num_entries = read_u32_le(bytes, 16) as usize;

        let dict_bytes = num_terms
            .checked_mul(8)
            .ok_or(PpmiCsrError::TruncatedInput)?;
        let entry_bytes = num_entries
            .checked_mul(4)
            .ok_or(PpmiCsrError::TruncatedInput)?;
        let expected_len = 20usize
            .checked_add(dict_bytes)
            .and_then(|v| v.checked_add(entry_bytes))
            .and_then(|v| v.checked_add(8))
            .ok_or(PpmiCsrError::TruncatedInput)?;
        if bytes.len() != expected_len {
            return Err(PpmiCsrError::TruncatedInput);
        }

        let stored_checksum = read_u64_le(bytes, expected_len - 8);
        if stored_checksum != fnv1a64(&bytes[..expected_len - 8]) {
            return Err(PpmiCsrError::ChecksumMismatch);
        }

        let mut pos = 20usize;
        let mut dict = Vec::with_capacity(num_terms);
        let mut prev_term = 0u32;
        for i in 0..num_terms {
            let packed = read_u32_le(bytes, pos);
            let row_offset = read_u32_le(bytes, pos + 4);
            pos += 8;
            let term_id_u24 = packed & CONCEPT_ID_MAX;
            let row_len = (packed >> 24) as u8;
            if term_id_u24 == 0 {
                return Err(PpmiCsrError::CorruptDictionary("zero term_id_u24"));
            }
            if i > 0 && term_id_u24 <= prev_term {
                return Err(PpmiCsrError::CorruptDictionary("unsorted dictionary keys"));
            }
            prev_term = term_id_u24;
            if (row_len as usize) > PPMI_TOP_K {
                return Err(PpmiCsrError::RowExceedsTop16(row_len));
            }
            let end = (row_offset as usize)
                .checked_add(row_len as usize)
                .ok_or(PpmiCsrError::CorruptDictionary("row offset overflow"))?;
            if end > num_entries {
                return Err(PpmiCsrError::CorruptDictionary("row slice exceeds entries arena"));
            }
            dict.push(PpmiDictEntry {
                term_id_u24,
                row_offset,
                row_len,
            });
        }

        let mut entries = Vec::with_capacity(num_entries);
        for _ in 0..num_entries {
            let wire = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
            entries.push(PpmiAssocEntry::from_wire_bytes(wire));
            pos += 4;
        }

        let hash_dir = build_hash_dir(&dict);
        Ok(Self {
            dict,
            entries,
            hash_dir,
        })
    }
}

fn build_hash_dir(dict: &[PpmiDictEntry]) -> Vec<u32> {
    if dict.is_empty() {
        return Vec::new();
    }
    let cap = (dict.len() * 2).next_power_of_two().max(8);
    let mask = cap - 1;
    let mut dir = vec![EMPTY_HASH_SLOT; cap];
    for (idx, d) in dict.iter().enumerate() {
        let mut slot = (mix_u32(d.term_id_u24) as usize) & mask;
        loop {
            if dir[slot] == EMPTY_HASH_SLOT {
                dir[slot] = idx as u32;
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    dir
}

#[inline]
fn prev_power_of_two(n: usize) -> usize {
    if n <= 1 {
        1
    } else {
        1usize << (usize::BITS - 1 - n.leading_zeros())
    }
}

#[inline]
const fn mix_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

#[inline]
const fn mix_u64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    x
}

#[inline]
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sketch_strictly_honors_memory_budget_under_heavy_stream() {
        let budget = 64 * 1024; // 64 KiB strict budget to force Misra-Gries decay sweeps
        let mut sketch = BoundedPpmiSketch::new(budget);
        assert!(sketch.memory_usage_bytes() <= budget);

        for i in 1..=8_000u32 {
            sketch.observe_id_span(&[i, i + 1, (i * 7) & 0x7F_FFFF]);
        }
        // Plant a recurring true signal after heavy noise.
        for _ in 0..80 {
            sketch.observe_id_span(&[0x12_3456, 0x65_4321]);
        }

        assert!(sketch.memory_usage_bytes() <= budget);
        assert!(sketch.decay_generations() > 0);
        let csr = sketch.build_csr();
        let row = csr.associations_for(0x12_3456);
        assert!(
            row.iter().any(|e| e.assoc_id_u24 == 0x65_4321),
            "recurring heavy-hitter pair must survive Misra-Gries decay: {row:?}"
        );
    }

    #[test]
    fn discovers_bilingual_parenthetical_and_acronym_pairs() {
        let fst = ConceptPivotFst::builtin();
        let mut sketch = BoundedPpmiSketch::new(256 * 1024);
        sketch.observe_document_spans(
            &[
                "自己回帰 (Autoregressive) 生成器の推論最適化を実装する。",
                "状態空間モデル（SSM）は長文脈でも線形計算量を維持する。",
                "データベースの暗号化設定を更新した。",
                "サーバーのバックアップスケジュールを確認した。",
            ],
            Some(&fst),
        );
        let csr = sketch.build_csr();

        let q_en = extract_ppmi_term_ids("Autoregressive", None);
        let target_ja = term_assoc_id_u24("自己回帰");
        let mut prf_buf = [PpmiAssocEntry::default(); 16];
        let n = csr.expand_query_terms(&q_en, &mut prf_buf);
        assert!(
            prf_buf[..n].iter().any(|e| e.assoc_id_u24 == target_ja),
            "monolingual 'Autoregressive' query must expand to '自己回帰' via PPMI CSR"
        );

        let q_acr = extract_ppmi_term_ids("SSM", None);
        let target_ssm_ja = term_assoc_id_u24("状態空間");
        let n_acr = csr.expand_query_terms(&q_acr, &mut prf_buf);
        assert!(
            prf_buf[..n_acr].iter().any(|e| e.assoc_id_u24 == target_ssm_ja),
            "acronym 'SSM' query must expand to '状態空間' via PPMI CSR"
        );
    }
}
