//! Scope-Coupled Discontiguous Verbatim Projection (Phase 5A, Sub-Issue #13).
//!
//! Projects long conditional or technical sentences (`> 120` tokens) into up to three
//! unmodified `.bsrc` byte intervals `(H, G, C)`:
//! - `H`: Parent section/Markdown heading anchor slice (`SpanScopeRecord::heading_span`)
//! - `G`: Mandatory negation / conditional / temporal-bound guard slice (`SpanScopeRecord::guard_span`),
//!   **never** dropped when `SCOPE_NEGATED | SCOPE_CONDITIONAL | SCOPE_TEMPORAL_BOUND` is active
//! - `C`: Query-centered core evidence slice inside the fact span
//!
//! Adjacent or overlapping slices separated by `gap <= 12` bytes are merged into a single
//! contiguous `.bsrc` slice, while disjoint slices (`gap > 12` bytes) are joined by
//! [`DISCONTIGUOUS_JOINER`] (`" … "`). Zero LLM calls or generative rewrites occur: every
//! emitted segment is guaranteed to be a 100% verbatim substring of `.bsrc` within `max_tokens`.

use crate::atomize::span_scope::{
    extract_span_scope, scan_guard_triggers, SpanScopeRecord, MANDATORY_GUARD_FLAGS,
    SCOPE_CONDITIONAL, SCOPE_NEGATED,
};
use crate::bpack::BsrcStore;
use crate::fact::TokenId;
use crate::tokenizer::Tokenizer;

/// Maximum byte gap (`<= 12` bytes) between two `.bsrc` slices that triggers contiguous merging.
pub const MAX_CONTIGUOUS_MERGE_GAP_BYTES: usize = 12;

/// Single-ellipsis joiner separating disjoint verbatim `.bsrc` slices (`gap > 12` bytes).
pub const DISCONTIGUOUS_JOINER: &str = " … ";

/// Merge sorted/unsorted non-empty `.bsrc` byte intervals whenever `next.0 <= cur.1 + 12`,
/// returning strictly disjoint verbatim `.bsrc` intervals in ascending document order.
pub fn merge_adjacent_bsrc_intervals(
    full_bsrc: &str,
    raw_intervals: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    let mut valid: Vec<(usize, usize)> = raw_intervals
        .iter()
        .copied()
        .filter(|&(s, e)| {
            s < e
                && e <= full_bsrc.len()
                && full_bsrc.is_char_boundary(s)
                && full_bsrc.is_char_boundary(e)
        })
        .collect();
    if valid.is_empty() {
        return Vec::new();
    }
    valid.sort_unstable_by_key(|&(s, e)| (s, e));

    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(valid.len());
    let mut cur = valid[0];
    for &(ns, ne) in &valid[1..] {
        if ns <= cur.1.saturating_add(MAX_CONTIGUOUS_MERGE_GAP_BYTES) {
            cur.1 = cur.1.max(ne);
        } else {
            merged.push(cur);
            cur = (ns, ne);
        }
    }
    merged.push(cur);
    merged
}

/// Render merged `.bsrc` intervals by joining disjoint slices with [`DISCONTIGUOUS_JOINER`].
pub fn render_bsrc_intervals(full_bsrc: &str, intervals: &[(usize, usize)]) -> String {
    let merged = merge_adjacent_bsrc_intervals(full_bsrc, intervals);
    if merged.is_empty() {
        return String::new();
    }
    if merged.len() == 1 {
        let (s, e) = merged[0];
        return full_bsrc[s..e].to_string();
    }
    let total_bytes: usize = merged.iter().map(|&(s, e)| e - s).sum::<usize>()
        + (merged.len() - 1) * DISCONTIGUOUS_JOINER.len();
    let mut out = String::with_capacity(total_bytes);
    for (idx, &(s, e)) in merged.iter().enumerate() {
        if idx > 0 {
            out.push_str(DISCONTIGUOUS_JOINER);
        }
        out.push_str(&full_bsrc[s..e]);
    }
    out
}

#[inline]
fn snap_left_word_boundary(
    text: &str,
    min_bound: usize,
    max_bound: usize,
    mut pos: usize,
) -> usize {
    pos = pos.clamp(min_bound, max_bound);
    while pos < max_bound && !text.is_char_boundary(pos) {
        pos += 1;
    }
    let bytes = text.as_bytes();
    if pos > min_bound
        && pos < max_bound
        && bytes[pos].is_ascii_alphanumeric()
        && bytes[pos - 1].is_ascii_alphanumeric()
    {
        let mut right = pos;
        while right < max_bound && bytes[right].is_ascii_alphanumeric() {
            right += 1;
        }
        while right < max_bound && bytes[right].is_ascii_whitespace() {
            right += 1;
        }
        if right < max_bound && text.is_char_boundary(right) {
            pos = right;
        } else {
            while pos > min_bound && bytes[pos - 1].is_ascii_alphanumeric() {
                pos -= 1;
            }
        }
    }
    while pos < max_bound {
        let ch = text[pos..max_bound].chars().next().unwrap();
        if ch.is_whitespace() {
            pos += ch.len_utf8();
        } else {
            break;
        }
    }
    pos
}

#[inline]
fn snap_right_word_boundary(
    text: &str,
    min_bound: usize,
    max_bound: usize,
    mut pos: usize,
) -> usize {
    pos = pos.clamp(min_bound, max_bound);
    while pos > min_bound && !text.is_char_boundary(pos) {
        pos -= 1;
    }
    let bytes = text.as_bytes();
    if pos > min_bound
        && pos < max_bound
        && bytes[pos - 1].is_ascii_alphanumeric()
        && bytes[pos].is_ascii_alphanumeric()
    {
        let mut left = pos;
        while left > min_bound && bytes[left - 1].is_ascii_alphanumeric() {
            left -= 1;
        }
        if left > min_bound && text.is_char_boundary(left) {
            pos = left;
        } else {
            while pos < max_bound && bytes[pos].is_ascii_alphanumeric() {
                pos += 1;
            }
        }
    }
    while pos > min_bound {
        let ch = text[min_bound..pos].chars().next_back().unwrap();
        if ch.is_whitespace() {
            pos -= ch.len_utf8();
        } else {
            break;
        }
    }
    pos
}

/// Shrink an oversized guard span `(gs, ge)` inward around its highest-priority mandatory trigger
/// so that `tokenizer.encode_text(&full_bsrc[s..e]).len() <= budget` while keeping the trigger intact.
fn fit_guard_within_budget<T: Tokenizer>(
    full_bsrc: &str,
    guard_span: (usize, usize),
    tokenizer: &T,
    budget: usize,
) -> Option<(usize, usize)> {
    let (gs, ge) = guard_span;
    if tokenizer.encode_text(&full_bsrc[gs..ge]).len() <= budget {
        return Some((gs, ge));
    }
    let guard_str = &full_bsrc[gs..ge];
    let (_, triggers) = scan_guard_triggers(guard_str);
    // Prioritize NEGATED > CONDITIONAL > TEMPORAL_BOUND triggers.
    let (trig_rel_s, trig_rel_e) = triggers
        .iter()
        .find(|&&(_, _, bit)| (bit & SCOPE_NEGATED) != 0)
        .or_else(|| {
            triggers
                .iter()
                .find(|&&(_, _, bit)| (bit & SCOPE_CONDITIONAL) != 0)
        })
        .or_else(|| {
            triggers
                .iter()
                .find(|&&(_, _, bit)| (bit & MANDATORY_GUARD_FLAGS) != 0)
        })
        .or_else(|| triggers.first())
        .map(|&(s, e, _)| (s, e))
        .unwrap_or((
            0,
            guard_str
                .chars()
                .next()
                .map_or(guard_str.len(), char::len_utf8),
        ));

    let core_s = gs + trig_rel_s;
    let core_e = gs + trig_rel_e;
    if tokenizer.encode_text(&full_bsrc[core_s..core_e]).len() > budget {
        return None;
    }

    let max_rad = (core_s - gs).max(ge - core_e);
    let mut lo = 0usize;
    let mut hi = max_rad;
    let mut best = (core_s, core_e);

    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand_s = snap_left_word_boundary(full_bsrc, gs, core_s, core_s.saturating_sub(mid));
        let cand_e = snap_right_word_boundary(full_bsrc, core_e, ge, (core_e + mid).min(ge));
        let toks = tokenizer.encode_text(&full_bsrc[cand_s..cand_e]).len();
        if toks <= budget {
            best = (cand_s, cand_e);
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    Some(best)
}

/// Trim a heading slice `(hs, he)` from the right on word/UTF-8 boundaries to fit `max_h_tokens`.
fn fit_heading_within_cap<T: Tokenizer>(
    full_bsrc: &str,
    h_span: (usize, usize),
    tokenizer: &T,
    max_h_tokens: usize,
) -> Option<(usize, usize)> {
    if max_h_tokens == 0 {
        return None;
    }
    let (hs, he) = h_span;
    if tokenizer.encode_text(&full_bsrc[hs..he]).len() <= max_h_tokens {
        return Some((hs, he));
    }
    let mut lo = 1usize;
    let mut hi = he - hs;
    let mut best: Option<(usize, usize)> = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand_e = snap_right_word_boundary(full_bsrc, hs, he, hs + mid);
        if cand_e > hs && tokenizer.encode_text(&full_bsrc[hs..cand_e]).len() <= max_h_tokens {
            best = Some((hs, cand_e));
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    best
}

#[inline]
fn intervals_contained(inner: (usize, usize), outer: Option<(usize, usize)>) -> bool {
    outer.is_some_and(|(os, oe)| os <= inner.0 && inner.1 <= oe)
}

/// Locate the highest-signal query-centered core seed span `(seed_s, seed_e)` inside `span`
/// (preferring regions outside `guard_span` so `C` complements `G`).
fn select_query_core_seed<T: Tokenizer>(
    full_bsrc: &str,
    span: (usize, usize),
    guard_span: Option<(usize, usize)>,
    query_tokens: &[TokenId],
    tokenizer: &T,
) -> Option<(usize, usize)> {
    let (s_start, s_end) = span;
    let stmt = &full_bsrc[s_start..s_end];
    let delim = tokenizer.delimiter();

    let clean_q: Vec<TokenId> = query_tokens
        .iter()
        .copied()
        .filter(|&qt| qt != delim)
        .collect();

    // Collect `(abs_start, abs_end, phrase_id, weight)` matches inside `[s_start, s_end]`.
    let mut hits: Vec<(usize, usize, usize, f64)> = Vec::new();
    let mut phrase_id = 0usize;

    // Channel A: decode 1..=5 contiguous token n-grams so multi-token UTF-8 Kanji (split mid-scalar
    // by byte-level BPE) and numeric+unit expressions (`70.2MPa`, `648.5 C`, `4.18 ms`) reconstruct
    // cleanly without `U+FFFD` replacement artifacts and receive superlinear phrase specificity!
    let max_ngram = 5.min(clean_q.len());
    for n in 1..=max_ngram {
        for win in clean_q.windows(n) {
            let decoded = tokenizer.decode(win);
            if decoded.contains('\u{FFFD}')
                || decoded.starts_with("<tok:")
                || decoded.contains("<delimiter>")
            {
                continue;
            }
            for sub in decoded.split_whitespace() {
                let trimmed = sub.trim_matches(|c: char| matches!(c, ',' | ';' | ':' | '(' | ')'));
                if trimmed.is_empty() {
                    continue;
                }
                let char_cnt = trimmed.chars().count();
                if char_cnt == 1
                    && trimmed.is_ascii()
                    && !trimmed.chars().all(|c| c.is_ascii_digit())
                {
                    continue;
                }
                // Superlinear length + digit bonus prioritizes exact numeric/identifier targets.
                let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
                let digit_mult = if has_digit { 1.8 } else { 1.0 };
                let weight = (char_cnt as f64).powf(1.35) * digit_mult;
                let pid = phrase_id;
                phrase_id += 1;

                for (rel_pos, _) in stmt.match_indices(trimmed) {
                    let abs_s = s_start + rel_pos;
                    let abs_e = abs_s + trimmed.len();
                    if !intervals_contained((abs_s, abs_e), guard_span) {
                        hits.push((abs_s, abs_e, pid, weight));
                    }
                }
            }
            // Also match exact multi-word phrase with internal space (e.g. `"648.5 C"`, `"4.18 ms"`).
            let whole = decoded.trim();
            if whole.contains(' ') && whole.len() >= 3 {
                let has_digit = whole.chars().any(|c| c.is_ascii_digit());
                let digit_mult = if has_digit { 2.2 } else { 1.2 };
                let weight = (whole.chars().count() as f64).powf(1.4) * digit_mult;
                let pid = phrase_id;
                phrase_id += 1;
                for (rel_pos, _) in stmt.match_indices(whole) {
                    let abs_s = s_start + rel_pos;
                    let abs_e = abs_s + whole.len();
                    if !intervals_contained((abs_s, abs_e), guard_span) {
                        hits.push((abs_s, abs_e, pid, weight));
                    }
                }
            }
        }
    }

    // Channel B: whole-word re-encoding match (supports non-invertible `NaiveTokenizer`).
    let mut word_start: Option<usize> = None;
    for (rel_idx, ch) in stmt.char_indices() {
        if ch.is_whitespace() || matches!(ch, ',' | ';' | ':' | '(' | ')' | '.' | '。' | '、') {
            if let Some(ws) = word_start.take() {
                if ws < rel_idx {
                    let abs_s = s_start + ws;
                    let abs_e = s_start + rel_idx;
                    if !intervals_contained((abs_s, abs_e), guard_span) {
                        let w_toks = tokenizer.encode_text(&stmt[ws..rel_idx]);
                        for &qt in &clean_q {
                            if w_toks.contains(&qt) {
                                let pid = phrase_id;
                                phrase_id += 1;
                                let w = ((rel_idx - ws) as f64).sqrt().max(1.5);
                                hits.push((abs_s, abs_e, pid, w));
                            }
                        }
                    }
                }
            }
        } else if word_start.is_none() {
            word_start = Some(rel_idx);
        }
    }
    if let Some(ws) = word_start.take() {
        let abs_s = s_start + ws;
        let abs_e = s_end;
        if !intervals_contained((abs_s, abs_e), guard_span) {
            let w_toks = tokenizer.encode_text(&stmt[ws..]);
            for &qt in &clean_q {
                if w_toks.contains(&qt) {
                    let pid = phrase_id;
                    phrase_id += 1;
                    let w = ((stmt.len() - ws) as f64).sqrt().max(1.5);
                    hits.push((abs_s, abs_e, pid, w));
                }
            }
        }
    }

    if !hits.is_empty() {
        hits.sort_unstable_by_key(|&(s, e, p, _)| (s, e, p));
        // Find the 56-byte tight core cluster outside `guard_span` maximizing matched specificity.
        let mut best_cluster: Option<(f64, usize, usize)> = None;
        for i in 0..hits.len() {
            let win_s = hits[i].0;
            let win_limit = (win_s + 56).min(s_end);
            let mut score = 0.0f64;
            let mut cluster_e = hits[i].1;
            let mut last_covered_end = 0usize;
            for &(hs, he, _pid, w) in &hits[i..] {
                if hs > win_limit {
                    break;
                }
                if let Some((gs, ge)) = guard_span {
                    if win_s < gs && he > ge {
                        continue;
                    }
                }
                if he <= win_limit + 16 {
                    // Discount overlapping sub-ngrams covering the same byte range so we don't
                    // over-expand into unrelated neighboring words while rewarding distinct spans.
                    if he > last_covered_end {
                        score += w;
                        last_covered_end = he;
                    } else {
                        score += w * 0.1;
                    }
                    cluster_e = cluster_e.max(he);
                }
            }
            if best_cluster.is_none_or(|b| score > b.0) {
                best_cluster = Some((score, win_s, cluster_e));
            }
        }
        if let Some((_, cs, ce)) = best_cluster {
            let (bound_lo, bound_hi) = non_guard_envelope(span, guard_span, cs, ce);
            let ws = expand_to_full_word_left(full_bsrc, bound_lo, cs);
            let we = expand_to_full_word_right(full_bsrc, bound_hi, ce);
            if ws < we {
                return Some((ws, we));
            }
        }
    }

    // Fallback when no query tokens match outside `G`: pick the start of the primary non-guard region.
    let (region_s, region_e) = match guard_span {
        Some((gs, ge)) => {
            let left_len = gs.saturating_sub(s_start);
            let right_len = s_end.saturating_sub(ge);
            if left_len >= right_len && left_len > 0 {
                (s_start, gs)
            } else if right_len > 0 {
                (ge, s_end)
            } else {
                return None;
            }
        }
        None => (s_start, s_end),
    };
    let clean_s = snap_left_word_boundary(full_bsrc, region_s, region_e, region_s);
    if clean_s >= region_e {
        return None;
    }
    let seed_end_target = (clean_s + 24).min(region_e);
    let mut clean_e = expand_to_full_word_right(full_bsrc, region_e, seed_end_target);
    if clean_e <= clean_s {
        let ch = full_bsrc[clean_s..region_e].chars().next()?;
        clean_e = clean_s + ch.len_utf8();
    }
    Some((clean_s, clean_e))
}

#[inline]
fn non_guard_envelope(
    span: (usize, usize),
    guard_span: Option<(usize, usize)>,
    cs: usize,
    ce: usize,
) -> (usize, usize) {
    if let Some((gs, ge)) = guard_span {
        if ce <= gs {
            return (span.0, gs);
        }
        if cs >= ge {
            return (ge, span.1);
        }
    }
    span
}

#[inline]
fn expand_to_full_word_left(text: &str, min_bound: usize, mut pos: usize) -> usize {
    let bytes = text.as_bytes();
    while pos > min_bound && bytes[pos - 1].is_ascii_alphanumeric() {
        pos -= 1;
    }
    while pos < text.len() && !text.is_char_boundary(pos) {
        pos += 1;
    }
    pos.max(min_bound)
}

#[inline]
fn expand_to_full_word_right(text: &str, max_bound: usize, mut pos: usize) -> usize {
    pos = pos.min(max_bound);
    while pos < max_bound && !text.is_char_boundary(pos) {
        pos += 1;
    }
    let bytes = text.as_bytes();
    while pos < max_bound && bytes[pos].is_ascii_alphanumeric() {
        pos += 1;
    }
    pos.min(max_bound)
}

/// Binary-search maximum symmetric byte expansion of `core_seed` within `core_bounds` such that
/// the rendered `(opt_h, opt_g, core)` projection encodes to `<= max_tokens` tokens.
fn expand_core_to_budget<T: Tokenizer>(
    full_bsrc: &str,
    opt_h: Option<(usize, usize)>,
    opt_g: Option<(usize, usize)>,
    core_seed: (usize, usize),
    core_bounds: (usize, usize),
    tokenizer: &T,
    max_tokens: usize,
) -> Option<String> {
    let assemble = |c_span: (usize, usize)| -> String {
        let mut parts = Vec::with_capacity(3);
        if let Some(h) = opt_h {
            parts.push(h);
        }
        if let Some(g) = opt_g {
            parts.push(g);
        }
        parts.push(c_span);
        render_bsrc_intervals(full_bsrc, &parts)
    };

    let seed_rendered = assemble(core_seed);
    if seed_rendered.is_empty() || tokenizer.encode_text(&seed_rendered).len() > max_tokens {
        return None;
    }

    let (b_lo, b_hi) = core_bounds;
    let max_rad = core_seed
        .0
        .saturating_sub(b_lo)
        .max(b_hi.saturating_sub(core_seed.1));
    let mut lo = 0usize;
    let mut hi = max_rad;
    let mut best = seed_rendered;

    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand_s = snap_left_word_boundary(
            full_bsrc,
            b_lo,
            core_seed.0,
            core_seed.0.saturating_sub(mid),
        );
        let cand_e = snap_right_word_boundary(
            full_bsrc,
            core_seed.1,
            b_hi,
            (core_seed.1 + mid).min(b_hi),
        );
        let cand_str = assemble((cand_s, cand_e));
        let tok_len = tokenizer.encode_text(&cand_str).len();
        if tok_len <= max_tokens {
            best = cand_str;
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    Some(best)
}

/// Project a `.bsrc` fact span into a discontiguous verbatim `(H, G, C)` excerpt within `max_tokens`.
///
/// Guarantees:
/// 1. Every segment separated by `" … "` is a 100% unmodified UTF-8 substring of `bsrc.as_str()`.
/// 2. Adjacent slices (`gap <= 12` bytes) merge seamlessly into one contiguous `.bsrc` slice.
/// 3. Mandatory guard clauses (`SCOPE_NEGATED | SCOPE_CONDITIONAL | SCOPE_TEMPORAL_BOUND`) are
///    never dropped (`0.0%` guard drop rate).
/// 4. `tokenizer.encode_text(&result).len() <= max_tokens`.
pub fn project_discontiguous_verbatim<T: Tokenizer>(
    bsrc: &BsrcStore,
    span: (usize, usize),
    scope: &SpanScopeRecord,
    query_tokens: &[TokenId],
    tokenizer: &T,
    max_tokens: usize,
) -> Option<String> {
    if max_tokens == 0 {
        return None;
    }
    let stmt = bsrc.excerpt(span)?;
    let full_bsrc = bsrc.as_str();

    let raw_h = scope
        .heading_span(span.0)
        .filter(|&hs| bsrc.excerpt(hs).is_some());

    // Fast path: if `[H] + full span` (or `full span` when no `H`) already fits in `max_tokens`,
    // emit the unmodified full span directly.
    if let Some(hs) = raw_h {
        let full_with_h = render_bsrc_intervals(full_bsrc, &[hs, span]);
        if !full_with_h.is_empty() && tokenizer.encode_text(&full_with_h).len() <= max_tokens {
            return Some(full_with_h);
        }
    } else if tokenizer.encode_text(stmt).len() <= max_tokens {
        return Some(stmt.to_string());
    }

    // 1. Resolve Mandatory Guard `G` (never dropped when NEGATED | CONDITIONAL | TEMPORAL_BOUND).
    let mandatory = scope.has_mandatory_guard_flag();
    let raw_g = scope
        .guard_span(span)
        .filter(|&gs| bsrc.excerpt(gs).is_some())
        .or_else(|| {
            if mandatory {
                extract_span_scope(full_bsrc, span, None)
                    .guard_span(span)
                    .filter(|&gs| bsrc.excerpt(gs).is_some())
            } else {
                None
            }
        });

    let opt_g = match raw_g {
        Some(gs) => {
            // Allocate ~40% of tight budgets (`35..50` tokens -> `14..20` tokens) to `G` so
            // both `H` and the queried core value `C` fit comfortably alongside `G`.
            let g_target_cap = if max_tokens >= 25 {
                ((max_tokens * 2) / 5).max(10)
            } else {
                max_tokens
            };
            match fit_guard_within_budget(full_bsrc, gs, tokenizer, g_target_cap)
                .or_else(|| fit_guard_within_budget(full_bsrc, gs, tokenizer, max_tokens))
            {
                Some(fitted_g) => Some(fitted_g),
                None if mandatory => return None,
                None => None,
            }
        }
        None => {
            if mandatory {
                if tokenizer.encode_text(stmt).len() <= max_tokens {
                    return Some(stmt.to_string());
                }
                return None;
            }
            None
        }
    };

    // 2. Cap Header `H` to ~18% of `max_tokens` (`3..8` tokens) so `G` and `C` get prime budget.
    let h_cap = (max_tokens / 6).clamp(3, 8);
    let opt_h = raw_h.and_then(|hs| fit_heading_within_cap(full_bsrc, hs, tokenizer, h_cap));

    // 3. Locate query-centered Core `C` seed outside `opt_g`.
    let opt_core_seed = select_query_core_seed(full_bsrc, span, opt_g, query_tokens, tokenizer);

    // 4. Try full `(H, G, C)` projection first, expanding `C` via binary search up to `max_tokens`.
    if let Some(core_seed) = opt_core_seed {
        let core_bounds = non_guard_envelope(span, opt_g, core_seed.0, core_seed.1);
        if opt_h.is_some() {
            if let Some(projected) = expand_core_to_budget(
                full_bsrc,
                opt_h,
                opt_g,
                core_seed,
                core_bounds,
                tokenizer,
                max_tokens,
            ) {
                return Some(projected);
            }
        }
        // If `H + G + C` was too tight for `max_tokens`, keep full `(G, C)` (never dropping `G` or `core_seed`!).
        if let Some(projected) = expand_core_to_budget(
            full_bsrc,
            None,
            opt_g,
            core_seed,
            core_bounds,
            tokenizer,
            max_tokens,
        ) {
            return Some(projected);
        }

        // Only if even `(G, core_seed)` exceeded `max_tokens`, shrink `core_seed` to its trailing
        // or leading word and retry.
        let min_e = {
            let ch = full_bsrc[core_seed.0..core_seed.1].chars().next()?;
            expand_to_full_word_right(full_bsrc, core_seed.1, core_seed.0 + ch.len_utf8())
        };
        let min_seed = (core_seed.0, min_e);
        if min_seed != core_seed {
            if let Some(projected) = expand_core_to_budget(
                full_bsrc,
                None,
                opt_g,
                min_seed,
                core_bounds,
                tokenizer,
                max_tokens,
            ) {
                return Some(projected);
            }
        }
    }

    // 5. Fallback when budget can only hold `(H, G)` or `G` alone.
    if let Some(g) = opt_g {
        if let Some(h) = opt_h {
            let hg = render_bsrc_intervals(full_bsrc, &[h, g]);
            if tokenizer.encode_text(&hg).len() <= max_tokens {
                return Some(hg);
            }
        }
        let g_only = full_bsrc[g.0..g.1].to_string();
        if tokenizer.encode_text(&g_only).len() <= max_tokens {
            return Some(g_only);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn adjacent_intervals_within_12_bytes_merge_contiguously() {
        let src = "Alpha guard, beta core, and distant omega value.";
        let omega_s = src.find("omega").unwrap();
        let rendered = render_bsrc_intervals(src, &[(0, 11), (13, 22), (omega_s, src.len())]);
        assert_eq!(rendered, "Alpha guard, beta core … omega value.");
        for seg in rendered.split(DISCONTIGUOUS_JOINER) {
            assert!(src.contains(seg), "non-verbatim segment: {seg:?}");
        }
    }

    #[test]
    fn never_drops_negation_guard_under_tight_budget() {
        let tok = O200kTokenizer::new();
        let doc = concat!(
            "## Cryogenic Pump Interlock Specification\n",
            "Unless manual maintenance bypass key K-99 is inserted prior to cooldown phase 2, ",
            "the auxiliary helium compressor must never exceed 18.4 MPa while continuous background ",
            "vibration diagnostics, acoustic Fourier telemetry buffers, bearing temperature histograms, ",
            "rotor harmonic envelopes, seal differential monitors, oil viscosity estimators, ",
            "redundant PLC heartbeat watchdogs, magnetic flux phase comparators, cryogenic solenoid current limiters, ",
            "manifold pressure relief transducers, vacuum jacket pirani gauges, turbo-expander tachometer counters, ",
            "helium purity mass-spectrometer samplers, and secondary SCADA telemetry concentrators stream 100 Hz packets to archive storage node S-14, ",
            "whereas steady-state outlet flow stabilizes at 412.6 L/min under nominal cryogenic load."
        );

        let dir = std::env::temp_dir().join(format!("babelea_vproj_unit_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bsrc_path = dir.join("unit.bsrc");
        BsrcStore::write(&bsrc_path, doc).unwrap();
        let bsrc = BsrcStore::open(&bsrc_path).unwrap();

        let stmt_s = doc.find("Unless manual").unwrap();
        let span = (stmt_s, doc.len());
        assert!(tok.encode_text(&doc[span.0..span.1]).len() > 125);

        let scope = extract_span_scope(doc, span, None);
        let q_toks = tok.encode_text("steady-state outlet flow L/min");
        let proj = project_discontiguous_verbatim(&bsrc, span, &scope, &q_toks, &tok, 45).unwrap();

        let tok_len = tok.encode_text(&proj).len();
        assert!(tok_len <= 45, "exceeded 45 tokens: {tok_len} ({proj})");
        assert!(
            proj.contains("412.6 L/min"),
            "missing queried core value: {proj}"
        );
        assert!(
            proj.contains("never") || proj.contains("Unless"),
            "mandatory guard dropped: {proj}"
        );
        for seg in proj.split(DISCONTIGUOUS_JOINER) {
            assert!(
                bsrc.as_str().contains(seg),
                "segment is not 100% verbatim .bsrc substring: {seg:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
