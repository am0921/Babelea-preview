//! Linear-time $O(|\text{HTML}|)$ zero-dependency state-machine HTML body extractor and
//! write-time State-Transition Surprise Gate $G(x \mid M)$ with 3-way LSM routing
//! (`AdmitActiveL0`, `ArchiveCold`, `SkipNearDuplicate`).

use crate::bpack::{Bpack, Tombstone};
use crate::entities::extract_entities_with_spans;
use crate::fact::{fnv1a, Day, Entity};
use crate::reasoning::compute_fact_content_bloom40;
use crate::resolve::find_dates;
use crate::text_norm::{DedupSignature, DEFAULT_DEDUP_THRESHOLD};
use crate::tokenizer::{NaiveTokenizer, Tokenizer};
use std::collections::{BTreeMap, BTreeSet};

/// Maximum lookahead bytes when scanning an `&...;` HTML character reference (bounds worst-case
/// runtime strictly to $O(|\text{HTML}|)$ even on inputs packed with unterminated `&` bytes).
const MAX_ENTITY_LOOKAHEAD: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SuppressedContainer {
    Nav,
    Footer,
    Aside,
    Svg,
    Noscript,
    Template,
}

#[derive(Default)]
struct BlockAccumulator {
    buf: String,
    last_was_space: bool,
    text_bytes: usize,
    tag_bytes: usize,
    anchor_text_bytes: usize,
    punct_count: usize,
    is_heading: bool,
}

impl BlockAccumulator {
    fn reset(&mut self) {
        self.buf.clear();
        self.last_was_space = false;
        self.text_bytes = 0;
        self.tag_bytes = 0;
        self.anchor_text_bytes = 0;
        self.punct_count = 0;
        self.is_heading = false;
    }

    fn push_char(&mut self, ch: char, in_anchor: bool) {
        if ch.is_whitespace() || ch == '\u{00a0}' {
            if !self.buf.is_empty() && !self.last_was_space {
                self.buf.push(' ');
                self.last_was_space = true;
            }
            return;
        }
        if ch.is_control() {
            return;
        }
        let ulen = ch.len_utf8();
        self.buf.push(ch);
        self.last_was_space = false;
        self.text_bytes += ulen;
        if in_anchor {
            self.anchor_text_bytes += ulen;
        }
        if is_prose_punctuation(ch) {
            self.punct_count += 1;
        }
    }

    fn push_text_slice(&mut self, s: &str, in_anchor: bool) {
        for ch in s.chars() {
            self.push_char(ch, in_anchor);
        }
    }

    fn flush_into(&mut self, out_blocks: &mut Vec<String>, saw_html_markup: bool) {
        let trimmed = self.buf.trim();
        if trimmed.is_empty() || self.text_bytes == 0 {
            self.reset();
            return;
        }

        if !self.is_boilerplate(saw_html_markup) {
            out_blocks.push(trimmed.to_string());
        }
        self.reset();
    }

    fn is_boilerplate(&self, saw_html_markup: bool) -> bool {
        if !saw_html_markup {
            return false;
        }

        let tb = self.text_bytes;
        let mb = self.tag_bytes;
        let total = (tb + mb).max(1);
        let text_to_tag_density = (tb as f64) / (total as f64);
        let anchor_ratio = (self.anchor_text_bytes as f64) / (tb.max(1) as f64);
        let punct_density = (self.punct_count as f64) / (tb.max(1) as f64);

        // 1. Link-heavy menu / breadcrumb clusters lacking prose punctuation.
        if anchor_ratio > 0.65 && self.punct_count == 0 {
            return true;
        }
        if anchor_ratio > 0.80 && punct_density < 0.015 {
            return true;
        }

        // 2. Tag-soup / UI widget blocks with low text-to-tag byte density.
        if !self.is_heading && mb > 0 {
            if text_to_tag_density < 0.16 {
                return true;
            }
            if text_to_tag_density < 0.30 && self.punct_count == 0 {
                return true;
            }
        }

        // 3. Short zero-punctuation UI chrome labels (buttons, cookie toggles, menu tabs).
        !self.is_heading && self.punct_count == 0 && tb < 24 && mb >= tb
    }
}

#[inline]
fn is_prose_punctuation(ch: char) -> bool {
    matches!(
        ch,
        '.' | ',' | ';' | ':' | '!' | '?' | '。' | '、' | '！' | '？' | '；' | '：'
    )
}

/// Extract clean prose body paragraphs from `raw` HTML in strict $O(|\text{HTML}|)$ linear time
/// with zero regexes, zero external dependencies, and zero panic risk on arbitrary UTF-8 or
/// malformed markup.
///
/// Strips `<!-- ... -->` comments, `<script>`, `<style>`, `<nav>`, `<footer>`, `<aside>`, `<svg>`,
/// `<noscript>`, and `<template>` subtrees, decodes named and numeric HTML entities (`&amp;`,
/// `&lt;`, `&gt;`, `&quot;`, `&#...;`, `&#x...;`), and filters boilerplate menus/widgets using
/// text-to-tag byte density and punctuation density.
pub fn extract_clean_body_from_html(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }

    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let mut saw_html_markup = false;
    let mut suppressed_stack: Vec<SuppressedContainer> = Vec::new();
    let mut anchor_depth: usize = 0;
    let mut pending_wrapper_tag_bytes: usize = 0;
    let mut block = BlockAccumulator::default();
    let mut out_blocks: Vec<String> = Vec::new();

    while i < len {
        let b = bytes[i];
        if b == b'<' {
            // Comment `<!-- ... -->`
            if i + 4 <= len && &bytes[i..i + 4] == b"<!--" {
                saw_html_markup = true;
                i += 4;
                while i + 3 <= len && &bytes[i..i + 3] != b"-->" {
                    i += 1;
                }
                i = if i + 3 <= len { i + 3 } else { len };
                continue;
            }

            // CDATA `<![CDATA[ ... ]]>`
            if i + 9 <= len && bytes[i..i + 9].eq_ignore_ascii_case(b"<![cdata[") {
                saw_html_markup = true;
                let start = i + 9;
                let mut cur = start;
                while cur + 3 <= len && &bytes[cur..cur + 3] != b"]]>" {
                    cur += 1;
                }
                if suppressed_stack.is_empty() {
                    block.push_text_slice(&raw[start..cur], anchor_depth > 0);
                }
                i = if cur + 3 <= len { cur + 3 } else { len };
                continue;
            }

            // Declaration `<!DOCTYPE ...>` or processing instruction `<?...?>`
            if i + 2 <= len && (bytes[i + 1] == b'!' || bytes[i + 1] == b'?') {
                saw_html_markup = true;
                i = scan_tag_end(bytes, i + 2);
                continue;
            }

            // Verify real HTML tag start (`<tag` or `</tag`), preserving literal `<` in math/prose.
            let is_closing =
                i + 2 < len && bytes[i + 1] == b'/' && bytes[i + 2].is_ascii_alphabetic();
            let is_opening = i + 1 < len && bytes[i + 1].is_ascii_alphabetic();
            if !is_closing && !is_opening {
                if suppressed_stack.is_empty() {
                    block.push_char('<', anchor_depth > 0);
                }
                i += 1;
                continue;
            }

            saw_html_markup = true;
            let tag_start = i;
            let name_start = if is_closing { i + 2 } else { i + 1 };
            let mut name_end = name_start;
            while name_end < len
                && (bytes[name_end].is_ascii_alphanumeric()
                    || bytes[name_end] == b'-'
                    || bytes[name_end] == b':')
            {
                name_end += 1;
            }

            let mut lower_name_buf = [0u8; 16];
            let name_len = (name_end - name_start).min(lower_name_buf.len());
            for k in 0..name_len {
                lower_name_buf[k] = bytes[name_start + k].to_ascii_lowercase();
            }
            let tag_name = std::str::from_utf8(&lower_name_buf[..name_len]).unwrap_or("");

            let tag_end = scan_tag_end(bytes, name_end);
            let tag_byte_len = tag_end - tag_start;
            let self_closing = !is_closing
                && (is_void_html_element(tag_name)
                    || ends_with_self_close(bytes, name_end, tag_end));

            // Raw-text elements `<script>` and `<style>` close strictly at matching `</script>` / `</style>`.
            if !is_closing && !self_closing && (tag_name == "script" || tag_name == "style") {
                i = skip_raw_text_element(bytes, tag_end, tag_name.as_bytes());
                continue;
            }

            if let Some(sup_kind) = classify_suppressed_container(tag_name) {
                if is_closing {
                    if let Some(pos) = suppressed_stack.iter().rposition(|&k| k == sup_kind) {
                        suppressed_stack.truncate(pos);
                    }
                } else if !self_closing {
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    pending_wrapper_tag_bytes = 0;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                    suppressed_stack.push(sup_kind);
                }
                i = tag_end;
                continue;
            }

            if !suppressed_stack.is_empty() {
                i = tag_end;
                continue;
            }

            if tag_name == "a" {
                block.tag_bytes += tag_byte_len;
                if is_closing {
                    anchor_depth = anchor_depth.saturating_sub(1);
                } else if !self_closing {
                    anchor_depth += 1;
                }
            } else if is_heading_element(tag_name) {
                if is_closing {
                    block.flush_into(&mut out_blocks, saw_html_markup);
                } else {
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    pending_wrapper_tag_bytes = 0;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                    block.is_heading = true;
                }
            } else if is_block_element(tag_name) {
                if is_closing {
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    pending_wrapper_tag_bytes = 0;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                } else {
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                    // Only penalize heavily attributed block wrappers (e.g. `class="cta-banner"`),
                    // keeping bare `<p>` / `<div>` wrappers neutral.
                    pending_wrapper_tag_bytes = tag_byte_len.saturating_sub(8);
                }
            } else {
                block.tag_bytes += tag_byte_len;
            }

            i = tag_end;
            continue;
        }

        if b == b'&' {
            if suppressed_stack.is_empty() {
                if let Some((decoded_ch, consumed)) = decode_html_entity(&bytes[i..]) {
                    block.push_char(decoded_ch, anchor_depth > 0);
                    i += consumed;
                    continue;
                }
                block.push_char('&', anchor_depth > 0);
            }
            i += 1;
            continue;
        }

        // Fast contiguous slice scan up to next `<` or `&` (both ASCII, so `i..run_end` is always
        // a valid UTF-8 boundary).
        let run_start = i;
        i += 1;
        while i < len && bytes[i] != b'<' && bytes[i] != b'&' {
            i += 1;
        }
        if suppressed_stack.is_empty() {
            if pending_wrapper_tag_bytes > 0 {
                block.tag_bytes += pending_wrapper_tag_bytes;
                pending_wrapper_tag_bytes = 0;
            }
            block.push_text_slice(&raw[run_start..i], anchor_depth > 0);
        }
    }

    block.tag_bytes += pending_wrapper_tag_bytes;
    block.flush_into(&mut out_blocks, saw_html_markup);
    out_blocks.join("\n")
}

#[inline]
fn scan_tag_end(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    let mut quote: u8 = 0;
    while pos < len {
        let c = bytes[pos];
        if quote != 0 {
            if c == quote {
                quote = 0;
            }
        } else if c == b'"' || c == b'\'' {
            quote = c;
        } else if c == b'>' {
            return pos + 1;
        }
        pos += 1;
    }
    len
}

#[inline]
fn ends_with_self_close(bytes: &[u8], attr_start: usize, tag_end: usize) -> bool {
    if tag_end == 0 || tag_end <= attr_start || bytes.get(tag_end - 1) != Some(&b'>') {
        return false;
    }
    let mut k = tag_end - 1;
    while k > attr_start && bytes[k - 1].is_ascii_whitespace() {
        k -= 1;
    }
    k > attr_start && bytes[k - 1] == b'/'
}

fn skip_raw_text_element(bytes: &[u8], mut pos: usize, tag_lower: &[u8]) -> usize {
    let len = bytes.len();
    let tlen = tag_lower.len();
    while pos < len {
        if bytes[pos] == b'<'
            && pos + 2 + tlen <= len
            && bytes[pos + 1] == b'/'
            && bytes[pos + 2..pos + 2 + tlen].eq_ignore_ascii_case(tag_lower)
        {
            let after = pos + 2 + tlen;
            if after < len && (bytes[after] == b'>' || bytes[after].is_ascii_whitespace()) {
                return scan_tag_end(bytes, after);
            }
        }
        pos += 1;
    }
    len
}

#[inline]
fn classify_suppressed_container(tag_name: &str) -> Option<SuppressedContainer> {
    match tag_name {
        "nav" => Some(SuppressedContainer::Nav),
        "footer" => Some(SuppressedContainer::Footer),
        "aside" => Some(SuppressedContainer::Aside),
        "svg" => Some(SuppressedContainer::Svg),
        "noscript" => Some(SuppressedContainer::Noscript),
        "template" => Some(SuppressedContainer::Template),
        _ => None,
    }
}

#[inline]
fn is_heading_element(tag_name: &str) -> bool {
    matches!(tag_name, "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "title")
}

#[inline]
fn is_void_html_element(tag_name: &str) -> bool {
    matches!(
        tag_name,
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

#[inline]
fn is_block_element(tag_name: &str) -> bool {
    matches!(
        tag_name,
        "article"
            | "blockquote"
            | "br"
            | "dd"
            | "div"
            | "dl"
            | "dt"
            | "figcaption"
            | "figure"
            | "form"
            | "header"
            | "hr"
            | "li"
            | "main"
            | "ol"
            | "p"
            | "pre"
            | "section"
            | "table"
            | "tbody"
            | "td"
            | "th"
            | "thead"
            | "tr"
            | "ul"
    )
}

fn decode_html_entity(slice: &[u8]) -> Option<(char, usize)> {
    let max_scan = slice.len().min(MAX_ENTITY_LOOKAHEAD);
    if max_scan < 3 || slice[0] != b'&' {
        return None;
    }
    let semi = slice[1..max_scan].iter().position(|&b| b == b';')? + 1;
    let body = &slice[1..semi];
    if body.is_empty() {
        return None;
    }

    let decoded = if body[0] == b'#' {
        let num_body = &body[1..];
        if num_body.is_empty() {
            return None;
        }
        let code = if num_body[0] == b'x' || num_body[0] == b'X' {
            let hex = std::str::from_utf8(&num_body[1..]).ok()?;
            if hex.is_empty() {
                return None;
            }
            u32::from_str_radix(hex, 16).ok()?
        } else {
            let dec = std::str::from_utf8(num_body).ok()?;
            dec.parse::<u32>().ok()?
        };
        if code == 0 {
            return None;
        }
        char::from_u32(code)?
    } else if body.eq_ignore_ascii_case(b"amp") {
        '&'
    } else if body.eq_ignore_ascii_case(b"lt") {
        '<'
    } else if body.eq_ignore_ascii_case(b"gt") {
        '>'
    } else if body.eq_ignore_ascii_case(b"quot") {
        '"'
    } else if body.eq_ignore_ascii_case(b"apos") {
        '\''
    } else if body.eq_ignore_ascii_case(b"nbsp") {
        ' '
    } else if body.eq_ignore_ascii_case(b"ndash") {
        '\u{2013}'
    } else if body.eq_ignore_ascii_case(b"mdash") {
        '\u{2014}'
    } else if body.eq_ignore_ascii_case(b"copy") {
        '\u{00a9}'
    } else if body.eq_ignore_ascii_case(b"reg") {
        '\u{00ae}'
    } else {
        return None;
    };

    Some((decoded, semi + 1))
}

/// 3-way LSM write-time routing decision emitted by [`evaluate_surprise_gate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GateDecision {
    /// High-novelty or genuine state-transition update admitted to active `L0Staging`.
    AdmitActiveL0,
    /// Non-duplicate low-novelty / low-reliability background fact evicted to `ColdArchive`.
    ArchiveCold,
    /// Conflict-checked near-duplicate dropped before WAL / shard allocation.
    SkipNearDuplicate,
}

/// Hyperparameters controlling the composite State-Transition Surprise Gate $G(x \mid M)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurpriseGateConfig {
    /// Stem-overlap ratio threshold for [`DedupSignature`] near-duplicate suppression.
    pub dedup_threshold: f64,
    /// Minimum combined (40-bit Bloom + content-stem + entity) novelty for non-transition admission.
    pub min_active_novelty: f64,
    /// Minimum source reliability in `[0.0, 1.0]` required for non-transition active admission.
    pub min_active_reliability: f64,
    /// Minimum source reliability in `[0.0, 1.0]` required when a state transition is detected.
    pub min_transition_reliability: f64,
    /// Composite score threshold $G(x \mid M) \ge \tau_{\text{active}}$ for `AdmitActiveL0`.
    pub active_score_threshold: f64,
    /// Weight $w_{\text{nov}}$ on 40-bit Bloom + lexical novelty.
    pub weight_novelty: f64,
    /// Weight $w_{\text{trans}}$ on subject-predicate state-transition indicator.
    pub weight_transition: f64,
    /// Weight $w_{\text{rel}}$ on source reliability prior.
    pub weight_reliability: f64,
}

impl Default for SurpriseGateConfig {
    fn default() -> Self {
        Self {
            dedup_threshold: DEFAULT_DEDUP_THRESHOLD,
            min_active_novelty: 0.36,
            min_active_reliability: 0.35,
            min_transition_reliability: 0.15,
            active_score_threshold: 0.45,
            weight_novelty: 0.55,
            weight_transition: 0.65,
            weight_reliability: 0.30,
        }
    }
}

/// Diagnostic breakdown returned by [`evaluate_surprise_gate_detailed`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurpriseEvaluation {
    pub decision: GateDecision,
    pub surprise_score: f64,
    pub bloom_novelty: f64,
    pub stem_novelty: f64,
    pub state_transition: bool,
}

/// Stored state snapshot for one neighborhood fact inside [`SurpriseNeighborhood`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NeighborhoodFactRecord {
    pub subject: Option<String>,
    pub predicate_slot: Option<String>,
    pub sig: DedupSignature,
    pub dates: BTreeSet<Day>,
    pub bloom40: u64,
}

/// 3-hop local neighborhood memory context $M$ combining 40-bit content-feature Bloom masks,
/// lexical stems, distinct entity/identifier keys, conflict-safe [`DedupSignature`]s, and
/// `(subject, predicate)` state slots.
#[derive(Clone, Debug, Default)]
pub struct SurpriseNeighborhood {
    pub union_bloom40: u64,
    pub known_stems: BTreeSet<String>,
    pub known_entities: BTreeSet<String>,
    pub signatures: Vec<DedupSignature>,
    pub records: Vec<NeighborhoodFactRecord>,
    pub state_slots: BTreeMap<(String, String), Vec<usize>>,
}

impl SurpriseNeighborhood {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build a [`SurpriseNeighborhood`] from a slice of known neighborhood statements.
    pub fn from_statements<S: AsRef<str>>(statements: &[S]) -> Self {
        let mut out = Self::new();
        for stmt in statements {
            out.insert_statement(stmt.as_ref());
        }
        out
    }

    /// Construct a 3-hop neighborhood memory context directly from an immutable `.bpack` v2 shard
    /// via `collect_relation_neighborhood_dense_ids(..., 3, ...)` and 40-bit `fact_content_bloom40`.
    pub fn from_bpack_3hop<T: Tokenizer>(
        bpack: &Bpack,
        seed_entities: &[&str],
        tombstone: Option<&Tombstone>,
        tokenizer: &T,
    ) -> Self {
        let seed_hashes: Vec<u64> = seed_entities
            .iter()
            .map(|e| fnv1a(e.trim().to_lowercase().as_bytes()))
            .collect();
        let dense_ids = bpack.collect_relation_neighborhood_dense_ids(&seed_hashes, 3, tombstone);
        let mut out = Self::new();
        for d in dense_ids {
            let b40 = bpack.fact_content_bloom40(d);
            out.union_bloom40 |= b40;
            let toks = bpack.fact_tokens(d);
            if !toks.is_empty() {
                let text = tokenizer.decode(&toks);
                out.insert_statement(&text);
                if let Some(last) = out.records.last_mut() {
                    if last.bloom40 == 0 && b40 != 0 {
                        last.bloom40 = b40;
                    }
                }
            }
        }
        out
    }

    /// Insert one known statement into the neighborhood memory context $M$.
    pub fn insert_statement(&mut self, statement: &str) {
        let trimmed = statement.trim();
        if trimmed.is_empty() {
            return;
        }
        let sig = DedupSignature::from_text(trimmed);
        let bloom40 = compute_fact_content_bloom40(trimmed);
        let dates = extract_day_set(trimmed);
        let (subject, predicate_slot, ent_keys) = extract_slot_and_entity_keys(trimmed);

        self.union_bloom40 |= bloom40;
        for st in &sig.stems {
            self.known_stems.insert(st.clone());
        }
        for ek in ent_keys {
            self.known_entities.insert(ek);
        }
        self.signatures.push(sig.clone());

        let idx = self.records.len();
        if let (Some(ref s), Some(ref p)) = (&subject, &predicate_slot) {
            self.state_slots
                .entry((s.clone(), p.clone()))
                .or_default()
                .push(idx);
        }
        self.records.push(NeighborhoodFactRecord {
            subject,
            predicate_slot,
            sig,
            dates,
            bloom40,
        });
    }
}

/// Evaluate the composite write-time State-Transition Surprise Gate $G(x \mid M)$ and return its
/// 3-way [`GateDecision`].
pub fn evaluate_surprise_gate(
    candidate: &str,
    neighborhood: &SurpriseNeighborhood,
    source_reliability: f64,
    cfg: &SurpriseGateConfig,
) -> GateDecision {
    evaluate_surprise_gate_detailed(candidate, neighborhood, source_reliability, cfg).decision
}

/// Evaluate the composite write-time State-Transition Surprise Gate $G(x \mid M)$ and return both
/// the 3-way [`GateDecision`] and diagnostic novelty/transition components.
pub fn evaluate_surprise_gate_detailed(
    candidate: &str,
    neighborhood: &SurpriseNeighborhood,
    source_reliability: f64,
    cfg: &SurpriseGateConfig,
) -> SurpriseEvaluation {
    let trimmed = candidate.trim();
    if trimmed.is_empty() {
        return SurpriseEvaluation {
            decision: GateDecision::SkipNearDuplicate,
            surprise_score: 0.0,
            bloom_novelty: 0.0,
            stem_novelty: 0.0,
            state_transition: false,
        };
    }

    let cand_sig = DedupSignature::from_text(trimmed);
    let cand_dates = extract_day_set(trimmed);

    // 1. Conflict-aware near-duplicate suppression (guarding digits, negations, AND resolved dates).
    if is_near_duplicate_with_dates(
        &cand_sig,
        &cand_dates,
        &neighborhood.records,
        cfg.dedup_threshold,
    ) {
        return SurpriseEvaluation {
            decision: GateDecision::SkipNearDuplicate,
            surprise_score: 0.0,
            bloom_novelty: 0.0,
            stem_novelty: 0.0,
            state_transition: false,
        };
    }

    // 2. State-transition detection on matching (subject, predicate) or shared-subject frame.
    let (cand_subj, cand_pred, cand_entities) = extract_slot_and_entity_keys(trimmed);
    let state_transition =
        detect_state_transition(&cand_subj, &cand_pred, &cand_sig, &cand_dates, neighborhood);

    // 3. Per-fact 40-bit Bloom novelty + lexical stem novelty + unseen entity surface novelty.
    let cand_bloom40 = compute_fact_content_bloom40(trimmed);
    let (bloom_novelty, stem_novelty, entity_novelty, has_novel_entity) =
        if neighborhood.records.is_empty() && neighborhood.union_bloom40 == 0 {
            (1.0, 1.0, 1.0, true)
        } else {
            let b_nov = compute_bloom40_novelty(cand_bloom40, neighborhood);
            let s_nov = if cand_sig.stems.is_empty() {
                0.0
            } else {
                let unseen = cand_sig
                    .stems
                    .iter()
                    .filter(|s| !neighborhood.known_stems.contains(*s))
                    .count();
                (unseen as f64) / (cand_sig.stems.len() as f64)
            };
            let unseen_ents = cand_entities
                .iter()
                .filter(|e| !neighborhood.known_entities.contains(*e))
                .count();
            let e_nov = if cand_entities.is_empty() {
                s_nov
            } else {
                (unseen_ents as f64) / (cand_entities.len() as f64)
            };
            (b_nov, s_nov, e_nov, unseen_ents > 0)
        };

    let base_novelty = 0.35 * bloom_novelty + 0.40 * stem_novelty + 0.25 * entity_novelty;
    let combined_novelty = if has_novel_entity {
        base_novelty.max(0.45 * entity_novelty + 0.35 * bloom_novelty)
    } else {
        base_novelty
    };

    let rel = source_reliability.clamp(0.0, 1.0);
    let trans_val = if state_transition { 1.0 } else { 0.0 };
    let surprise_score = cfg.weight_novelty * combined_novelty
        + cfg.weight_transition * trans_val
        + cfg.weight_reliability * rel;

    let admit_active = (state_transition && rel >= cfg.min_transition_reliability)
        || (rel >= cfg.min_active_reliability
            && combined_novelty >= cfg.min_active_novelty
            && surprise_score >= cfg.active_score_threshold);
    let decision = if admit_active {
        GateDecision::AdmitActiveL0
    } else {
        GateDecision::ArchiveCold
    };

    SurpriseEvaluation {
        decision,
        surprise_score,
        bloom_novelty,
        stem_novelty,
        state_transition,
    }
}

fn compute_bloom40_novelty(cand_bloom40: u64, neighborhood: &SurpriseNeighborhood) -> f64 {
    if cand_bloom40 == 0 {
        return 0.0;
    }
    // O(1) fast path: zero bits overlap with the entire 3-hop neighborhood union mask.
    if (cand_bloom40 & neighborhood.union_bloom40) == 0 {
        return 1.0;
    }
    let denom = cand_bloom40.count_ones() as f64;
    if neighborhood.records.is_empty() {
        let unseen = (cand_bloom40 & !neighborhood.union_bloom40).count_ones() as f64;
        return unseen / denom;
    }
    let mut max_overlap = 0u32;
    for rec in &neighborhood.records {
        let ov = (cand_bloom40 & rec.bloom40).count_ones();
        if ov > max_overlap {
            max_overlap = ov;
        }
    }
    (1.0 - (max_overlap as f64 / denom)).clamp(0.0, 1.0)
}

fn is_near_duplicate_with_dates(
    cand_sig: &DedupSignature,
    cand_dates: &BTreeSet<Day>,
    records: &[NeighborhoodFactRecord],
    threshold: f64,
) -> bool {
    let thresh = threshold.clamp(0.5, 1.0);
    for rec in records {
        if (!cand_sig.digits.is_empty() || !rec.sig.digits.is_empty())
            && cand_sig.digits != rec.sig.digits
        {
            continue;
        }
        if (!cand_dates.is_empty() || !rec.dates.is_empty()) && cand_dates != &rec.dates {
            continue;
        }
        if cand_sig.negations != rec.sig.negations {
            continue;
        }
        if cand_sig.stems.is_empty() || rec.sig.stems.is_empty() {
            if cand_sig.stems == rec.sig.stems {
                return true;
            }
            continue;
        }
        let inter = cand_sig.stems.intersection(&rec.sig.stems).count();
        let denom = cand_sig.stems.len().min(rec.sig.stems.len()).max(1);
        if (inter as f64) / (denom as f64) >= thresh {
            return true;
        }
    }
    false
}

fn detect_state_transition(
    cand_subj: &Option<String>,
    cand_pred: &Option<String>,
    cand_sig: &DedupSignature,
    cand_dates: &BTreeSet<Day>,
    neighborhood: &SurpriseNeighborhood,
) -> bool {
    if let (Some(ref s), Some(ref p)) = (cand_subj, cand_pred) {
        if let Some(indices) = neighborhood.state_slots.get(&(s.clone(), p.clone())) {
            for &idx in indices {
                let rec = &neighborhood.records[idx];
                let new_digit = !cand_sig.digits.is_subset(&rec.sig.digits);
                let new_date = !cand_dates.is_subset(&rec.dates);
                let new_stem = !cand_sig.stems.is_subset(&rec.sig.stems);
                if new_digit || new_date || cand_sig.negations != rec.sig.negations || new_stem {
                    return true;
                }
            }
        }
    }

    // Fallback: shared subject + overlapping predicate stems introducing a genuinely new numeric
    // value, new date, or flipped negation polarity (never firing on lossy subset restatements).
    if let Some(ref s) = cand_subj {
        for rec in &neighborhood.records {
            if rec.subject.as_ref() != Some(s) {
                continue;
            }
            let has_new_value = !cand_sig.digits.is_subset(&rec.sig.digits)
                || !cand_dates.is_subset(&rec.dates)
                || cand_sig.negations != rec.sig.negations;
            if !has_new_value || cand_sig.stems.is_empty() || rec.sig.stems.is_empty() {
                continue;
            }
            let inter = cand_sig.stems.intersection(&rec.sig.stems).count();
            let denom = cand_sig.stems.len().min(rec.sig.stems.len()).max(1);
            if (inter as f64) / (denom as f64) >= 0.50 {
                return true;
            }
        }
    }

    false
}

fn extract_day_set(statement: &str) -> BTreeSet<Day> {
    find_dates(statement, 0).into_iter().map(|d| d.day).collect()
}

fn extract_slot_and_entity_keys(
    statement: &str,
) -> (Option<String>, Option<String>, BTreeSet<String>) {
    let ent_pairs = extract_entities_with_spans(statement, &NaiveTokenizer);
    let entities: Vec<Entity> = ent_pairs.iter().map(|(e, _)| e.clone()).collect();
    let entity_spans: Vec<(usize, usize)> = ent_pairs.into_iter().map(|(_, sp)| sp).collect();
    let dates = find_dates(statement, 0);
    let date_spans: Vec<(usize, usize)> = dates.iter().map(|d| (d.start, d.end)).collect();

    let mut ent_keys = BTreeSet::new();
    for e in &entities {
        let k = e
            .surface
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase();
        if !k.is_empty() && !k.chars().all(|c| c.is_ascii_digit()) {
            ent_keys.insert(k);
        }
    }
    // Also capture compound alphanumeric identifiers (e.g. `Observatory1`, `KeplerSigma1`, `v0.3`)
    for raw_tok in statement.split_whitespace() {
        let clean = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
        let has_alpha = clean.chars().any(|c| c.is_alphabetic());
        let has_digit_or_inner_upper = clean.chars().any(|c| c.is_ascii_digit())
            || clean.chars().skip(1).any(|c| c.is_uppercase());
        if has_alpha && has_digit_or_inner_upper {
            ent_keys.insert(clean.to_lowercase());
        }
    }

    let subj = super::subject_key(statement, &entities)
        .map(|s| s.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
        .filter(|s| !s.is_empty());

    let pred = super::predicate_signature(statement, &entity_spans, &date_spans)
        .map(|p| {
            p.split_whitespace()
                .filter(|&tok| {
                    !tok.chars()
                        .all(|c| c.is_ascii_digit() || c == '.' || c == '-' || c == ',')
                        && !matches!(
                            tok,
                            "not" | "no" | "never" | "none" | "neither" | "nor" | "without" | "cannot"
                        )
                })
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|p| !p.is_empty());

    (subj, pred, ent_keys)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_extractor_strips_scripts_nav_comments_entities_and_boilerplate() {
        let html = r#"
        <!DOCTYPE html>
        <html>
          <head>
            <title>Babelea &amp; Sigma Architecture</title>
            <style>.nav { display: flex; } body { color: #111; }</style>
            <script>if (window.a < 10 && window.b > 2) { console.log("<div>fake</div>"); }</script>
          </head>
          <body>
            <!-- top navigation bar -->
            <nav><a href="/">Home</a> | <a href="/login">Login</a> | <a href="/pricing">Pricing</a></nav>
            <div class="cta-cookie-banner-widget" data-track="cookie-accept-123">Accept Cookies</div>
            <div class="links"><a href="/1">Docs</a> <a href="/2">Blog</a> <a href="/3">Terms</a> <a href="/4">Privacy</a></div>
            <main>
              <article>
                <h1>Babelea &quot;Sigma&quot; Release &#x3A3;</h1>
                <p>Babelea v0.3 introduces a Biba integrity trust lattice &amp; linear-time HTML extraction in &#50;&#48;&#50;&#54;.</p>
                <p>Query latency stays &lt; 2.5 ms across 64 shards &gt; baseline.</p>
              </article>
              <aside>Related links and sponsored sidebar banner</aside>
            </main>
            <svg viewBox="0 0 10 10"><text>Invisible Icon Text</text></svg>
            <footer>Copyright &copy; 2026 Example Corp. All rights reserved.</footer>
          </body>
        </html>
        "#;

        let clean = extract_clean_body_from_html(html);
        assert!(clean.contains("Babelea \"Sigma\" Release \u{03a3}"));
        assert!(clean.contains(
            "Babelea v0.3 introduces a Biba integrity trust lattice & linear-time HTML extraction in 2026."
        ));
        assert!(clean.contains("Query latency stays < 2.5 ms across 64 shards > baseline."));
        assert!(!clean.contains("console.log"));
        assert!(!clean.contains("display: flex"));
        assert!(!clean.contains("Pricing"));
        assert!(!clean.contains("Accept Cookies"));
        assert!(!clean.contains("Privacy"));
        assert!(!clean.contains("sponsored sidebar"));
        assert!(!clean.contains("Invisible Icon Text"));
        assert!(!clean.contains("All rights reserved"));
    }

    #[test]
    fn surprise_gate_routes_novel_updates_cold_and_duplicates() {
        let cfg = SurpriseGateConfig::default();
        let mut nb = SurpriseNeighborhood::from_statements(&[
            "Tokyo Metro operates nine subway lines in central Tokyo.",
            "ServerCluster7 p99 latency is 18.5 ms since 2025-06-01.",
            "FeatureFlagBeta is enabled in production.",
        ]);

        // Exact or near-duplicate -> SkipNearDuplicate
        assert_eq!(
            evaluate_surprise_gate(
                "Tokyo Metro operates nine subway lines in central Tokyo.",
                &nb,
                0.9,
                &cfg,
            ),
            GateDecision::SkipNearDuplicate
        );

        // Numeric update -> AdmitActiveL0
        let num_eval = evaluate_surprise_gate_detailed(
            "ServerCluster7 p99 latency is 9.2 ms since 2026-12-01.",
            &nb,
            0.8,
            &cfg,
        );
        assert!(num_eval.state_transition);
        assert_eq!(num_eval.decision, GateDecision::AdmitActiveL0);

        // Negation polarity flip -> AdmitActiveL0
        let neg_eval = evaluate_surprise_gate_detailed(
            "FeatureFlagBeta is not enabled in production.",
            &nb,
            0.8,
            &cfg,
        );
        assert!(neg_eval.state_transition);
        assert_eq!(neg_eval.decision, GateDecision::AdmitActiveL0);

        // Low-novelty recombination / low-reliability filler -> ArchiveCold
        nb.insert_statement("Central Tokyo subway lines connect Shibuya and Shinjuku stations.");
        assert_eq!(
            evaluate_surprise_gate(
                "Tokyo subway stations connect production lines.",
                &nb,
                0.25,
                &cfg,
            ),
            GateDecision::ArchiveCold
        );
    }
}
