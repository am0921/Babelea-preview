//! Canonical serialization of a pack into a token sequence.
//!
//! A given pack always serializes to the same token sequence: fact
//! blocks in pack order, joined by the delimiter token. The delimiter
//! is supplied by the tokenizer binding (`Tokenizer::delimiter`), not
//! defined here — only the binding can guarantee it never occurs
//! inside a block. Because each block was tokenized independently,
//! serialization is pure concatenation — no re-tokenization, no
//! boundary merges.

use crate::fact::{Fact, TokenId};
use crate::pack::Pack;
use crate::store::Store;
use crate::tokenizer::Tokenizer;

/// Serialize a pack to the exact token sequence handed to the reader,
/// joining fact blocks with `delimiter` (the tokenizer binding's
/// declared delimiter token). No title prefixes: see
/// [`serialize_with_titles`] for the titled form.
pub fn serialize(store: &Store, pack: &Pack, delimiter: TokenId) -> Vec<TokenId> {
    let mut out = Vec::with_capacity(pack.total_tokens);
    for id in &pack.facts {
        if let Some(fact) = store.get(*id) {
            if !out.is_empty() {
                out.push(delimiter);
            }
            out.extend_from_slice(&fact.block.tokens);
        }
    }
    out
}

/// Serialize with each titled fact prefixed by its source title
/// (`"Title: statement"`; cycle 16 opt-in, cycle 17 fact-field
/// default, SPEC §12.16/§12.17). A prose sentence often does not
/// name the entity it is about, and the title was previously an
/// index-only alias surface the reader never saw. Measured
/// reader-side at equal pack (title tokens uncharged): EM
/// 0.170 -> 0.210, F1 0.366 -> 0.400 on HotpotQA/allam-2-7b;
/// charged to the 250-token budget the titled pack still won
/// (EM 0.210, F1 0.402). Facts without a title field (typed
/// surfaces) serialize bare, so this is the default form
/// whenever `PackConfig::serialize_fact_titles` is on — which
/// is the default; `pack` charges the prefix tokens to the
/// budget for exactly the facts this function prefixes.
/// Whether redundant title prefixes are skipped (cycle 17):
/// on by default; `BABELEA_TITLE_SKIP_REDUNDANT=0` disables it
/// for same-binary before/after measurement.
fn title_skip_redundant() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !std::env::var("BABELEA_TITLE_SKIP_REDUNDANT").is_ok_and(|v| v == "0"))
}

/// The title prefix a fact serializes with, if any: `"<title>: "`
/// when the fact carries a title that its statement does not
/// already name. Redundancy rule (cycle 17, SPEC §12.17): for an
/// ASCII title, every title word (split on non-alphanumeric,
/// lowercased) already occurs as a word of the statement — the
/// reader already sees the name, and charging the prefix again
/// displaces evidence (title charging cost both-covered
/// 42 -> 29/100 at 250 on HotpotQA; skipping redundant prefixes
/// recovers part of it). A non-ASCII title is redundant only
/// when the statement contains it verbatim. `pack` charges
/// exactly the prefixes this function returns, so cost and
/// serialization cannot drift.
pub fn title_prefix<T: Tokenizer>(fact: &Fact, tokenizer: &T) -> Option<String> {
    let title = fact.source.title.as_ref()?;
    if title_skip_redundant() {
        let statement = tokenizer.decode(&fact.block.tokens);
        let redundant = if title.is_ascii() {
            let words: std::collections::HashSet<String> = statement
                .to_lowercase()
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(|w| w.to_string())
                .collect();
            let title_words: Vec<String> = title
                .to_lowercase()
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(|w| w.to_string())
                .collect();
            !title_words.is_empty() && title_words.iter().all(|w| words.contains(w))
        } else {
            statement.contains(title.as_str())
        };
        if redundant {
            return None;
        }
    }
    Some(format!("{title}: "))
}

/// Whether repeated title prefixes within one pack are
/// serialized once (cycle 20, SPEC §12.20): the first fact
/// carrying a title keeps its `"<title>: "` prefix, later
/// facts with the same title serialize bare. Scale-gated on
/// `retrieve::store_scale_ramp` (on at ramp >= 0.5, i.e.
/// roughly 46k stored facts): dedupe alone moved HotpotQA
/// small both-covered 20/46/64 -> 18/48/64 (mixed, -2 at
/// the tight budget, where per-fact titles are also the
/// form the cycle-16/17 reader measured), while on the
/// large corpus, on top of the cycle-20 gamma/saturation
/// rules, it moved titled both-covered 13/32/50 ->
/// 14/32/52 — the title prefix's coverage cost grows with
/// scale (§12.19), and dedupe is the partial form of
/// dropping it that keeps the name in the pack once.
/// `BABELEA_TITLE_DEDUPE=1/0` forces it on/off for
/// same-binary remeasurement; `pack` charges exactly the
/// prefixes this function emits, so cost and serialization
/// cannot drift either way.
pub fn title_dedupe_enabled(store_len: usize) -> bool {
    use std::sync::OnceLock;
    static FORCED: OnceLock<Option<bool>> = OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("BABELEA_TITLE_DEDUPE") {
        Ok(v) if v == "1" => Some(true),
        Ok(v) if v == "0" => Some(false),
        _ => None,
    });
    forced.unwrap_or(crate::retrieve::store_scale_ramp(store_len) >= 0.5)
}

pub fn serialize_with_titles<T: Tokenizer>(
    store: &Store,
    pack: &Pack,
    delimiter: TokenId,
    tokenizer: &T,
) -> Vec<TokenId> {
    let mut out = Vec::with_capacity(pack.total_tokens);
    let mut seen_titles: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for id in &pack.facts {
        if let Some(fact) = store.get(*id) {
            if !out.is_empty() {
                out.push(delimiter);
            }
            if let Some(prefix) = title_prefix(fact, tokenizer) {
                let title = fact.source.title.as_deref().unwrap_or("");
                if !title_dedupe_enabled(store.len()) || seen_titles.insert(title) {
                    out.extend(tokenizer.encode_text(&prefix));
                }
            }
            out.extend_from_slice(&fact.block.tokens);
        }
    }
    out
}

// ============================================================================
// U5: Temporal State-Transition Chain Serialization
// ============================================================================

/// Format a Unix epoch [`crate::fact::Day`] as `YYYY-MM-DD` (Howard Hinnant's
/// civil-from-days algorithm, zero external dependencies).
pub fn format_day(day: crate::fact::Day) -> String {
    let z = day + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}")
}

/// Format a single current/past state transition pair into canonical text.
pub fn format_transition_pair(
    current_day: Option<crate::fact::Day>,
    current_text: &str,
    past_day: Option<crate::fact::Day>,
    past_text: &str,
) -> String {
    let cur_tag = match current_day {
        Some(d) => format!("[CURRENT {}]", format_day(d)),
        None => "[CURRENT]".to_string(),
    };
    let past_tag = match past_day {
        Some(d) => format!("[PAST {}]", format_day(d)),
        None => "[PAST]".to_string(),
    };
    format!("{cur_tag} {current_text} (supersedes {past_tag} {past_text})")
}

/// Serialize a pack with temporal state-transition chains (U5):
/// whenever a packed fact supersedes a prior fact in `store` (via `fact.supersedes`),
/// emit `[CURRENT YYYY-MM-DD] <new> (supersedes [PAST YYYY-MM-DD] <old>)` so small
/// readers can read both current state and historical transition without confusion.
pub fn serialize_transition_chains<T: Tokenizer>(
    store: &Store,
    pack: &Pack,
    delimiter: TokenId,
    tokenizer: &T,
) -> Vec<TokenId> {
    serialize_transition_chains_within_budget(store, pack, delimiter, tokenizer, usize::MAX)
}

/// Budget-bounded variant of [`serialize_transition_chains`]: emits `[CURRENT ...]`
/// transition pairs when they fit within `budget_tokens`, falling back to the raw
/// fact tokens (or stopping) so the serialized output never exceeds `budget_tokens`.
pub fn serialize_transition_chains_within_budget<T: Tokenizer>(
    store: &Store,
    pack: &Pack,
    delimiter: TokenId,
    tokenizer: &T,
    budget_tokens: usize,
) -> Vec<TokenId> {
    let mut out = Vec::with_capacity(pack.total_tokens.min(budget_tokens));
    for id in &pack.facts {
        let Some(fact) = store.get(*id) else {
            continue;
        };
        let delim_cost = usize::from(!out.is_empty());
        let piece: Vec<TokenId> = if let Some(prev_id) = fact.supersedes {
            if let Some(prev) = store.get(prev_id) {
                let cur_text = tokenizer.decode(&fact.block.tokens);
                let past_text = tokenizer.decode(&prev.block.tokens);
                let cur_day = fact.valid_from.or(Some(fact.recorded_at));
                let past_day = prev.valid_from.or(Some(prev.recorded_at));
                let formatted = format_transition_pair(cur_day, &cur_text, past_day, &past_text);
                let encoded = tokenizer.encode_text(&formatted);
                if out.len() + delim_cost + encoded.len() <= budget_tokens {
                    encoded
                } else {
                    fact.block.tokens.clone()
                }
            } else {
                fact.block.tokens.clone()
            }
        } else {
            fact.block.tokens.clone()
        };
        if out.len() + delim_cost + piece.len() > budget_tokens {
            continue;
        }
        if delim_cost == 1 {
            out.push(delimiter);
        }
        out.extend_from_slice(&piece);
    }
    out
}

/// Splits a serialized pack token sequence on `tokenizer.delimiter()` in exact token space
/// and decodes each fact block independently into non-shared reader slots.
pub fn split_pack_tokens_into_slots<T: Tokenizer>(
    tokenizer: &T,
    packed_tokens: &[TokenId],
) -> Vec<String> {
    if packed_tokens.is_empty() {
        return Vec::new();
    }
    let delim = tokenizer.delimiter();
    packed_tokens
        .split(|&t| t == delim)
        .filter(|seg| !seg.is_empty())
        .map(|seg| tokenizer.decode(seg))
        .filter(|s| !s.trim().is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomize::SentenceAtomizer;
    use crate::index::Index;
    use crate::ingest::ingest;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn u5_format_day_and_transition_chain_serialization() {
        assert_eq!(format_day(0), "1970-01-01");
        assert_eq!(format_day(20_583), "2026-05-10");

        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let old_id = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice lives in Osaka.",
            "p",
            20_000,
        )[0];
        let new_id = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice lives in Tokyo.",
            "p",
            20_583,
        )[0];
        // Ensure explicit supersession link is formatted as transition pair.
        let mut new_fact = store.get(new_id).unwrap().clone();
        new_fact.supersedes = Some(old_id);
        store.insert(new_fact);

        let pack = Pack {
            facts: vec![new_id],
            total_tokens: 16,
        };
        let toks = serialize_transition_chains(&store, &pack, tok.delimiter(), &tok);
        let text = tok.decode(&toks);
        assert!(text.contains("[CURRENT 2026-05-10]"), "got: {text}");
        assert!(text.contains("supersedes [PAST"), "got: {text}");
        assert!(text.contains("Osaka"), "got: {text}");
    }
}

pub mod evidence_frame;
pub mod span_lexicon;
pub mod subclaim_repair;
