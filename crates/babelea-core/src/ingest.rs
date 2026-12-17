//! Write-time pipeline: atomize -> normalize -> resolve -> supersede
//! -> index -> derive (located-in propagation, SPEC §9.5; see
//! [`crate::derive`]).
//!
//! All heavy processing happens here, at ingest. Text exists only at
//! this boundary; everything past it is token space.
//!
//! Per raw fact, ingest:
//! 1. normalizes the statement (see [`crate::normalize`]),
//! 2. tokenizes it independently into a token block,
//! 3. resolves validity: a trailing explicit validity clause (see
//!    [`parse_validity_clause`]) sets `valid_from`/`valid_to`;
//!    otherwise the first date expression resolves to `valid_from`
//!    (see [`crate::resolve`]),
//! 4. types its entities (see [`crate::entities`]),
//! 5. derives a subject key and auto-supersedes older facts.
//!
//! Automatic supersession (draft rule): a new fact supersedes an
//! existing active fact when subject, predicate signature, and kind
//! match, both facts have a `valid_from`, and the new `valid_from` is
//! not older than the old one. Facts without a resolved date never
//! auto-supersede. Exceptions, when both facts carry a source-stated
//! validity interval (an explicit validity clause): disjoint
//! intervals never supersede — the two facts are both true at
//! different times — and a bounded interval contained in the old
//! fact's span is an exception within it, not a successor. Which of
//! them leads a pack is a packing decision (see
//! `pack::PackConfig`), not a supersession.
//!
//! Subject key (draft rule): the surface of the fact's first entity in
//! text order; if the fact has no entities, the first
//! whitespace-delimited token of the normalized statement.
//!
//! Predicate signature (draft rule): the statement with every entity
//! span and date span removed, lowercased, split into words, each
//! word trimmed of non-alphanumeric edges, empties dropped, joined
//! by single spaces ("Albert Einstein was born on 1879-03-14." ->
//! "was born on"; "... died on 1955-04-18." -> "died on"). It is the
//! statement's frame: what is being asserted about the subject, with
//! the values abstracted away. Supersession is a relation between
//! successive values of *one* assertion, so facts whose frames
//! differ never supersede each other, whatever their dates.

use crate::entities::extract_entities_with_spans;
use crate::fact::{
    fact_id_for_source, Day, Entity, Fact, FactId, FactKind, RelationEdge, RelationKind, SourceRef,
    TokenId,
};
use crate::index::Index;
use crate::normalize::normalize_statement;
use crate::resolve::{days_from_civil, scan_dates};
use crate::store::Store;
use crate::tokenizer::Tokenizer;

/// A raw atomic fact at the ingest boundary, still in text form.
pub struct RawFact {
    pub statement: String,
    /// Byte span in the source text this fact was atomized from.
    pub source_span: (usize, usize),
    /// Write-time alias registrations: (entity surface as it appears
    /// in the statement, alias text) pairs. An alias is another
    /// surface form of the same entity — for the production library,
    /// the entity's Japanese label and aliases from Wikidata
    /// (SPEC §11.6). Alias tokens join the fact's index surface, and
    /// the matching entity's token ids, so a query written in the
    /// alias's language hits this fact although the statement itself
    /// is in another language. Aliases never enter the fact's block:
    /// the stored statement, its id, and its token cost are
    /// unchanged. Empty for ordinary atomizer output.
    pub aliases: Vec<(String, String)>,
    /// Human title of the source this fact was atomized from
    /// (cycle 17; see `fact::SourceRef::title`). Set by
    /// `ingest_with_title` for prose ingest; `None` for ordinary
    /// atomizer output and typed surfaces.
    pub title: Option<String>,
}

/// Splits source text into atomic, self-contained facts.
///
/// Implementations may use an LLM offline; the rest of the pipeline is
/// deterministic. One claim per fact, no pronouns or context-dependent
/// references.
pub trait Atomizer {
    fn atomize(&self, source: &str) -> Vec<RawFact>;
}

/// Whether an alias registration key is a property id (`P` followed
/// by digits) rather than an entity surface — the sidecar
/// convention of SPEC §11.7, where property registrations carry the
/// relation's labels in the alias language.
fn is_property_id(surface: &str) -> bool {
    surface.len() > 1
        && surface.starts_with('P')
        && surface[1..].chars().all(|c| c.is_ascii_digit())
}

/// Derive the subject key for a fact (draft rule, see module docs).
pub fn subject_key(statement: &str, entities: &[Entity]) -> Option<String> {
    if let Some(e) = entities.first() {
        return Some(e.surface.clone());
    }
    statement.split_whitespace().next().map(|s| s.to_string())
}

/// Derive the predicate signature for a fact (draft rule, see module
/// docs): the statement's frame words, with entity and date spans
/// removed. Returns `None` when nothing but entities, dates, and
/// punctuation remains.
pub fn predicate_signature(
    statement: &str,
    entity_spans: &[(usize, usize)],
    date_spans: &[(usize, usize)],
) -> Option<String> {
    // Merge all removed spans (they may overlap: a date is also an
    // entity), then take the complement text.
    let mut spans: Vec<(usize, usize)> = entity_spans
        .iter()
        .chain(date_spans.iter())
        .copied()
        .collect();
    spans.sort_unstable();
    let mut frame = String::new();
    let mut cursor = 0usize;
    for (start, end) in spans {
        if start > cursor {
            frame.push_str(&statement[cursor..start]);
            frame.push(' ');
        }
        cursor = cursor.max(end);
    }
    if cursor < statement.len() {
        frame.push_str(&statement[cursor..]);
    }
    let words: Vec<String> = frame
        .to_lowercase()
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        None
    } else {
        Some(words.join(" "))
    }
}

/// Type a statement's relation edge (SPEC §9.2), deterministically:
/// the statement, minus its trailing validity clause and final
/// period, must consist of `<subject><frame><object>` for one
/// frame of the closed set ([`RelationKind::frame`]). When the
/// ingest boundary registered predicate ids, one of them must be
/// the frame's property — a frame phrase occurring inside another
/// relation's value ("X is a village located in Y", P31) is not
/// this fact's relation. An object starting with a digit is a date
/// ("was born in 1879"), not a place. Anything else is untyped and
/// never participates in derivation.
pub fn parse_relation(
    statement: &str,
    clause: Option<&ValidityClause>,
    predicate_ids: &[String],
) -> Option<RelationEdge> {
    let mut core = statement.trim_end();
    if let Some(c) = clause {
        core = core[..c.span.0].trim_end();
    }
    let core = core.strip_suffix('.').unwrap_or(core);
    // Place-valued frames first, in their original order: a
    // statement typed before cycle 6 keeps its type. The
    // composition frames (§9.6) only type statements no
    // place-valued frame claimed.
    for kind in [
        RelationKind::LocatedIn,
        RelationKind::BornIn,
        RelationKind::DiedIn,
        RelationKind::HeadquarteredIn,
        RelationKind::CitizenOf,
        RelationKind::CreatedBy,
    ] {
        let Some(pos) = core.find(kind.frame()) else {
            continue;
        };
        if !predicate_ids.is_empty()
            && !predicate_ids
                .iter()
                .any(|id| kind.property_ids().contains(&id.as_str()))
        {
            continue;
        }
        let subject = core[..pos].trim();
        let object = core[pos + kind.frame().len()..].trim();
        if subject.is_empty()
            || object.is_empty()
            || object.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            return None;
        }
        return Some(RelationEdge {
            kind,
            subject: subject.to_string(),
            object: object.to_string(),
            label: None,
        });
    }
    // Inverted composition forms (§9.6): "The capital of
    // <country> is <city>" asserts Capital { country, city };
    // "The country of origin of <thing> is <country>" asserts
    // CountryOfOrigin { thing, country }. The origin subject is
    // a work or concept whose name may itself contain " is ", so
    // it splits at the last separator; a country name containing
    // " is " does not occur, so capital splits at the first.
    for (kind, prefix, last) in [
        (RelationKind::Capital, "The capital of ", false),
        (
            RelationKind::CountryOfOrigin,
            "The country of origin of ",
            true,
        ),
    ] {
        let Some(rest) = core.strip_prefix(prefix) else {
            continue;
        };
        if !predicate_ids.is_empty()
            && !predicate_ids
                .iter()
                .any(|id| kind.property_ids().contains(&id.as_str()))
        {
            continue;
        }
        let split = if last {
            rest.rsplit_once(" is ")
        } else {
            rest.split_once(" is ")
        };
        let Some((subject, object)) = split else {
            continue;
        };
        let (subject, object) = (subject.trim(), object.trim());
        if subject.is_empty()
            || object.is_empty()
            || object.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            return None;
        }
        return Some(RelationEdge {
            kind,
            subject: subject.to_string(),
            object: object.to_string(),
            label: None,
        });
    }
    // Emergence algebra frames (cycle 18, §12.18), typed only
    // after every earlier frame had its chance, so no previously
    // typed statement changes type. `BABELEA_EMERGE=0` restores
    // cycle-17 typing exactly. Kinds without a property mapping
    // never type a statement that carries predicate ids.
    if !crate::derive::emergence_enabled() {
        return None;
    }
    for kind in [
        RelationKind::SubclassOf,
        RelationKind::PartOf,
        RelationKind::DependsOn,
        RelationKind::Requires,
        RelationKind::Before,
    ] {
        let Some(pos) = core.find(kind.frame()) else {
            continue;
        };
        if !predicate_ids.is_empty()
            && !predicate_ids
                .iter()
                .any(|id| kind.property_ids().contains(&id.as_str()))
        {
            continue;
        }
        let subject = core[..pos].trim();
        let object = core[pos + kind.frame().len()..].trim();
        if subject.is_empty()
            || object.is_empty()
            || object.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            return None;
        }
        return Some(RelationEdge {
            kind,
            subject: subject.to_string(),
            object: object.to_string(),
            label: None,
        });
    }
    if !predicate_ids.is_empty() {
        return None;
    }
    // Universal / negative class inclusion: "Every A is a B",
    // "No A is a B" (also "is an").
    for (kind, prefix) in [
        (RelationKind::UniversalIsA, "Every "),
        (RelationKind::NoIsA, "No "),
    ] {
        let Some(rest) = core.strip_prefix(prefix) else {
            continue;
        };
        let split = [" is an ", " is a "]
            .iter()
            .filter_map(|sep| rest.find(sep).map(|pos| (pos, sep.len())))
            .min_by_key(|(pos, _)| *pos);
        let Some((pos, sep_len)) = split else {
            continue;
        };
        let subject = rest[..pos].trim();
        let object = rest[pos + sep_len..].trim();
        if subject.is_empty() || object.is_empty() {
            return None;
        }
        return Some(RelationEdge {
            kind,
            subject: subject.to_string(),
            object: object.to_string(),
            label: None,
        });
    }
    // Availability status: "X is unavailable" — the object is
    // empty; the edge exists so Requires/DependsOn can compose
    // with it (§12.18).
    if let Some(subject) = core.strip_suffix(" is unavailable") {
        let subject = subject.trim();
        if !subject.is_empty() {
            return Some(RelationEdge {
                kind: RelationKind::Unavailable,
                subject: subject.to_string(),
                object: String::new(),
                label: None,
            });
        }
        return None;
    }
    // Comparative: "X is <adj>er than Y", one adjective word
    // ending in -er. Closed-class -er words that are not
    // comparatives ("other than") never type.
    if let Some(pos) = core.find(" is ") {
        let rest = &core[pos + 4..];
        if let Some((adj, object)) = rest.split_once(" than ") {
            let subject = core[..pos].trim();
            let object = object.trim();
            if !subject.is_empty()
                && !object.is_empty()
                && !object.chars().next().is_some_and(|c| c.is_ascii_digit())
                && adj.len() >= 4
                && adj.ends_with("er")
                && adj.chars().all(|c| c.is_ascii_lowercase())
                && !matches!(adj, "other" | "either" | "neither" | "whether" | "rather")
            {
                return Some(RelationEdge {
                    kind: RelationKind::Comparative,
                    subject: subject.to_string(),
                    object: object.to_string(),
                    label: Some(adj.to_string()),
                });
            }
        }
    }
    None
}

/// An explicit validity interval stated by the source, carried by a
/// trailing parenthesized clause in the statement text:
///
/// - `(from <date> to <date>)` — bounded interval,
/// - `(from <date>)` — open-ended from a start,
/// - `(until <date>)` — open-started until an end,
/// - `(on <date>)` — a point in time (the date's whole period).
///
/// Clause dates are written at the precision the source states them:
/// `YYYY` (the whole year), `YYYY-MM` (the whole month), or a full
/// date, which [`crate::normalize`] has already rewritten to the
/// canonical `YYYY, Mon D` form by the time this runs. A start date
/// resolves to the first day of its period, an end date to the last
/// day. This is the channel through which structured sources place
/// temporal qualifiers (Wikidata P580/P582/P585, see SPEC §11.6):
/// the converter renders them into the statement, and ingest places
/// them into `Fact` validity — no reader-side or model judgment is
/// involved at either end.
///
/// The parse is all-or-nothing: the parenthesized tail must consist
/// of exactly one of the forms above, with every date parsing
/// completely. A parenthetical that merely starts with "from" (a
/// label remark, say) is not a clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidityClause {
    pub valid_from: Option<Day>,
    pub valid_to: Option<Day>,
    /// Byte span of the clause in the statement, parentheses included.
    pub span: (usize, usize),
}

/// Parse one clause date at the precision it is written. Returns
/// (first day, last day) of the stated period.
fn parse_clause_date(text: &str) -> Option<(Day, Day)> {
    let t = text.trim();
    // Full date, in normalize's canonical form "YYYY, Mon D".
    if let Some((year_s, rest)) = t.split_once(", ") {
        let year: i64 = year_s.parse().ok()?;
        if !(1..=9999).contains(&year) {
            return None;
        }
        let (mon_s, day_s) = rest.split_once(' ')?;
        let month = crate::resolve::month_from_name(mon_s)?;
        let day: u32 = day_s.parse().ok()?;
        let d = crate::resolve::valid_ymd(year, month, day)?;
        return Some((d, d));
    }
    // "YYYY-MM" (month precision) or "YYYY" (year precision).
    let (year, month) = match t.split_once('-') {
        Some((y, m)) => {
            let month: u32 = m.parse().ok()?;
            if !(1..=12).contains(&month) {
                return None;
            }
            (y.parse::<i64>().ok()?, Some(month))
        }
        None => (t.parse::<i64>().ok()?, None),
    };
    if !(1..=9999).contains(&year) {
        return None;
    }
    match month {
        None => Some((days_from_civil(year, 1, 1), days_from_civil(year, 12, 31))),
        Some(m) => {
            let first = days_from_civil(year, m, 1);
            let next = if m == 12 {
                days_from_civil(year + 1, 1, 1)
            } else {
                days_from_civil(year, m + 1, 1)
            };
            Some((first, next - 1))
        }
    }
}

/// Extract the trailing validity clause of a statement, if it has
/// one (see [`ValidityClause`] for the forms).
pub fn parse_validity_clause(statement: &str) -> Option<ValidityClause> {
    let core = statement
        .trim_end()
        .strip_suffix('.')
        .unwrap_or(statement.trim_end());
    if !core.ends_with(')') {
        return None;
    }
    let open = core.rfind('(')?;
    let inner = core[open + 1..core.len() - 1].trim();
    let (valid_from, valid_to) = if let Some(rest) = inner.strip_prefix("from ") {
        match rest.split_once(" to ") {
            Some((a, b)) => {
                let (a_first, _) = parse_clause_date(a)?;
                let (_, b_last) = parse_clause_date(b)?;
                (Some(a_first), Some(b_last))
            }
            None => {
                let (first, _) = parse_clause_date(rest)?;
                (Some(first), None)
            }
        }
    } else if let Some(rest) = inner.strip_prefix("until ") {
        let (_, last) = parse_clause_date(rest)?;
        (None, Some(last))
    } else {
        let rest = inner.strip_prefix("on ")?;
        let (first, last) = parse_clause_date(rest)?;
        (Some(first), Some(last))
    };
    if valid_from
        .zip(valid_to)
        .map(|(f, t)| f > t)
        .unwrap_or(false)
    {
        return None;
    }
    Some(ValidityClause {
        valid_from,
        valid_to,
        span: (open, core.len()),
    })
}

/// Whether two validity intervals are disjoint (share no day).
/// A missing start is unbounded below, a missing end unbounded above.
fn intervals_disjoint(
    a_from: Option<Day>,
    a_to: Option<Day>,
    b_from: Option<Day>,
    b_to: Option<Day>,
) -> bool {
    if let (Some(f), Some(t)) = (a_from, b_to) {
        if f > t {
            return true;
        }
    }
    if let (Some(f), Some(t)) = (b_from, a_to) {
        if f > t {
            return true;
        }
    }
    false
}

/// Whether the inner interval is a bounded exception inside the
/// outer one: it starts no earlier than the outer, and it *ends* —
/// at or before the outer's end — where the outer continues. A
/// wartime capital inside an open-ended "capital since 1789" span
/// is an exception of this shape, not a successor to it, so it must
/// not supersede the outer fact. An inner interval with no end is
/// not an exception: it is a new open span, and ordinary
/// succession applies (a later "capital from 1999" does supersede
/// "capital from 1990"). Identical intervals are not exceptions
/// either — a restated value for the same period supersedes.
fn interval_contains_exception(
    outer_from: Option<Day>,
    outer_to: Option<Day>,
    inner_from: Option<Day>,
    inner_to: Option<Day>,
) -> bool {
    let Some(inner_to) = inner_to else {
        return false;
    };
    let from_ok = match (outer_from, inner_from) {
        (None, _) => true,
        (Some(o), Some(i)) => o <= i,
        (Some(_), None) => false,
    };
    let to_ok = match outer_to {
        None => true,
        Some(o) => inner_to <= o,
    };
    from_ok && to_ok && !(outer_from == inner_from && outer_to == Some(inner_to))
}

/// Remove one whole patch (batch) from the store and index: every
/// fact whose source pack equals `pack` is deleted, and supersession
/// links from surviving facts into the removed set are cleared (a
/// fact whose superseder was removed becomes active again). This is
/// the production library's update operation (SPEC §11): applying a
/// new patch replaces the previous one — patches never accumulate.
/// Derived facts are reconciled in the same operation (SPEC
/// §9.3): conclusions whose premises were removed are retracted,
/// and conclusions a removed direct fact was blocking are
/// materialized, so the patched store matches a fresh store of
/// the surviving patches. `recorded_at` is the day derivation's
/// current-conclusion gate is evaluated against. Returns the
/// number of facts removed.
/// Canonical supersession predicate shared by forward ingest, reverse-order
/// ingest, and reactivated-fact reconciliation in [`remove_patch`].
fn should_supersede_fact(newer: &Fact, older: &Fact, allow_same_day: bool) -> bool {
    if newer.id == older.id
        || newer.subject.is_none()
        || newer.subject != older.subject
        || newer.predicate != older.predicate
        || newer.kind != older.kind
    {
        return false;
    }
    let (Some(new_vf), Some(old_vf)) = (newer.valid_from, older.valid_from) else {
        return false;
    };
    let date_ok = if allow_same_day {
        old_vf <= new_vf
    } else {
        old_vf < new_vf
    };
    if !date_ok {
        return false;
    }
    if (newer.validity_explicit || older.validity_explicit)
        && (intervals_disjoint(
            newer.valid_from,
            newer.valid_to,
            older.valid_from,
            older.valid_to,
        ) || interval_contains_exception(
            older.valid_from,
            older.valid_to,
            newer.valid_from,
            newer.valid_to,
        ))
    {
        return false;
    }
    if crate::derive::derivation_enabled() {
        if let (Some(new_rel), Some(old_rel)) = (&newer.relation, &older.relation) {
            if new_rel.kind.is_multi_valued()
                && new_rel.kind == old_rel.kind
                && new_rel.object != old_rel.object
            {
                return false;
            }
        }
    }
    true
}

pub fn remove_patch<T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    pack: &str,
    tokenizer: &T,
    recorded_at: Day,
) -> usize {
    // Only delete direct (non-derived) facts owned by `pack`; derived facts are
    // reconciled by well-founded provenance grounding in `retract_derived` so
    // conclusions with surviving provenance from other patches are preserved.
    let ids: Vec<FactId> = store
        .pack_fact_ids(pack)
        .into_iter()
        .filter(|&id| {
            store
                .get(id)
                .map(|f| f.derived_from.is_empty())
                .unwrap_or(false)
        })
        .collect();
    let mut removed_from: std::collections::HashMap<FactId, Option<Day>> =
        std::collections::HashMap::new();
    for id in ids {
        if let Some(fact) = store.remove(id) {
            index.remove(&fact);
            removed_from.insert(id, fact.valid_from);
        }
    }
    let removed = removed_from.len();
    if removed > 0 {
        let reactivated = store.clear_dangling_links(&removed_from);
        let mut dead: std::collections::HashSet<FactId> = removed_from.keys().copied().collect();

        // Re-evaluate supersession for facts reactivated by removing an intermediate
        // patch: if a surviving newer fact already covers a reactivated fact, re-link
        // supersession immediately so the old fact does not coexist or re-derive.
        for rid in reactivated {
            let Some(rfact) = store.get(rid).cloned() else {
                continue;
            };
            if rfact.superseded_by.is_some() {
                continue;
            }
            let Some(subj) = rfact.subject.as_deref() else {
                continue;
            };
            let candidates =
                store.supersession_candidates(subj, rfact.predicate.as_deref(), rfact.kind);
            let superseder = candidates
                .iter()
                .filter_map(|&cid| store.get(cid))
                .filter(|other| {
                    should_supersede_fact(other, &rfact, false)
                        || (should_supersede_fact(other, &rfact, true)
                            && (other.recorded_at > rfact.recorded_at
                                || (other.recorded_at == rfact.recorded_at && other.id > rfact.id)))
                })
                .min_by_key(|other| (other.valid_from, other.id))
                .map(|other| other.id);

            if let Some(sup_id) = superseder {
                store.apply_supersession(sup_id, rid);
                dead.insert(rid);
            } else {
                let mut older_ids: Vec<FactId> = candidates
                    .iter()
                    .filter_map(|&cid| store.get(cid))
                    .filter(|other| should_supersede_fact(&rfact, other, false))
                    .map(|other| other.id)
                    .collect();
                older_ids.sort_unstable();
                for old_id in older_ids {
                    store.apply_supersession(rid, old_id);
                    dead.insert(old_id);
                }
            }
        }

        // Derived facts whose premises were removed or re-superseded are
        // retracted (SPEC §9.3), and any newly unblocked derivations are
        // materialized.
        crate::derive::retract_derived(store, index, &dead);
        crate::derive::derive_all(store, index, tokenizer, recorded_at);
    }
    removed
}

fn code_source(name: &str) -> bool {
    let path = name
        .rsplit_once(':')
        .filter(|(_, line)| !line.is_empty() && line.bytes().all(|b| b.is_ascii_digit()))
        .map_or(name, |(path, _)| path);
    matches!(
        path.rsplit_once('.').map(|(_, ext)| ext),
        Some(
            "rs" | "py"
                | "ts"
                | "tsx"
                | "js"
                | "jsx"
                | "go"
                | "lean"
                | "c"
                | "cc"
                | "cpp"
                | "h"
                | "hpp"
                | "java"
                | "kt"
                | "rb"
                | "sh"
        )
    )
}

/// Ingest one source text into the store and index. `recorded_at` is
/// the base day relative dates resolve against, and the facts' record
/// time. Returns the ids of the facts created, in atomization order.
pub fn ingest<A: Atomizer, T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    atomizer: &A,
    tokenizer: &T,
    source_text: &str,
    source_pack: &str,
    recorded_at: Day,
) -> Vec<FactId> {
    let raws = atomizer.atomize(source_text);
    ingest_raw_facts(store, index, tokenizer, &raws, source_pack, recorded_at)
}

/// Ingest one source text with alias registrations (see
/// [`RawFact::aliases`]): the aliases are attached to every raw fact
/// the atomizer produces from the text. This is the production
/// library's per-statement path — one statement per line, with the
/// Japanese labels of its subject and value entities as aliases.
#[allow(clippy::too_many_arguments)]
pub fn ingest_with_aliases<A: Atomizer, T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    atomizer: &A,
    tokenizer: &T,
    source_text: &str,
    aliases: &[(String, String)],
    source_pack: &str,
    recorded_at: Day,
) -> Vec<FactId> {
    let mut raws = atomizer.atomize(source_text);
    for raw in &mut raws {
        raw.aliases = aliases.to_vec();
    }
    ingest_raw_facts(store, index, tokenizer, &raws, source_pack, recorded_at)
}

/// A short-lived tokenizer for one ingestion batch, which may span several
/// files. Only exact free-text surfaces are cached, never whole fact blocks.
pub struct IngestBatch<'a, T> {
    tokenizer: &'a T,
    surfaces: std::cell::RefCell<std::collections::HashMap<String, Vec<TokenId>>>,
}

impl<'a, T: Tokenizer> IngestBatch<'a, T> {
    pub fn new(tokenizer: &'a T) -> Self {
        Self {
            tokenizer,
            surfaces: Default::default(),
        }
    }

    pub fn ingest(
        &self,
        store: &mut Store,
        index: &mut Index,
        raws: &[RawFact],
        source_pack: &str,
        recorded_at: Day,
    ) -> Vec<FactId> {
        ingest_batch(store, index, self, raws, source_pack, recorded_at)
    }
}

impl<T: Tokenizer> Tokenizer for IngestBatch<'_, T> {
    fn id(&self) -> &str {
        self.tokenizer.id()
    }
    fn delimiter(&self) -> TokenId {
        self.tokenizer.delimiter()
    }
    fn decode(&self, ids: &[TokenId]) -> String {
        self.tokenizer.decode(ids)
    }
    fn encode_fact(&self, text: &str) -> crate::fact::TokenBlock {
        self.tokenizer.encode_fact(text)
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        if text.len() > 96 {
            return self.tokenizer.encode_text(text);
        }
        let mut cache = self.surfaces.borrow_mut();
        if let Some(tokens) = cache.get(text) {
            return tokens.clone();
        }
        let tokens = self.tokenizer.encode_text(text);
        if cache.len() < 65_536 {
            cache.insert(text.into(), tokens.clone());
        }
        tokens
    }
}

/// Ingest already-atomized raw facts. The shared body of [`ingest`]
/// and [`ingest_with_aliases`].
pub fn ingest_raw_facts<T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    tokenizer: &T,
    raws: &[RawFact],
    source_pack: &str,
    recorded_at: Day,
) -> Vec<FactId> {
    IngestBatch::new(tokenizer).ingest(store, index, raws, source_pack, recorded_at)
}

fn ingest_batch<T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    tokenizer: &T,
    raws: &[RawFact],
    source_pack: &str,
    recorded_at: Day,
) -> Vec<FactId> {
    let mut ids = Vec::new();
    for raw in raws {
        let code = raw.title.as_deref().is_some_and(code_source) || code_source(source_pack);
        let base = (!code).then_some(recorded_at);
        let statement = normalize_statement(&raw.statement, base);
        if statement.trim().is_empty() {
            continue;
        }
        let block = tokenizer.encode_fact(&statement);
        let id = fact_id_for_source(&block, source_pack, raw.title.as_deref());
        let with_spans = extract_entities_with_spans(&statement, tokenizer);
        let entity_spans: Vec<(usize, usize)> = with_spans.iter().map(|(_, span)| *span).collect();
        let mut entities: Vec<Entity> = with_spans.into_iter().map(|(e, _)| e).collect();
        // Alias registration (SPEC §11.6): tokenize each alias text
        // once, here at write time. The tokens join the fact's index
        // surface below, and the token ids of the entity whose
        // surface the alias names — so the gate's entity route
        // (retrieve::gate_evidence) also recognises an alias-only
        // hit as an entity hit. Matching is by exact entity surface,
        // with one fallback (cycle 4): entity extraction splits
        // names at function words ("Statue of Liberty" -> "Statue",
        // "Liberty"), so a registration naming the whole name
        // matched no entity and its alias sequence was lost to
        // whole-alias gate evidence （自由の女神像は誰が作った？
        // packed empty although its gold facts were the top
        // seeds). When no exact match exists, the alias attaches
        // to the longest extracted entity whose surface is a
        // word-boundary prefix of the registered surface — the
        // registration itself asserts that entity is in the fact,
        // extraction granularity notwithstanding. An alias matching
        // neither still contributes its tokens to the index
        // surface.
        let mut alias_tokens: Vec<TokenId> = Vec::new();
        let mut predicate_token_seqs: Vec<Vec<TokenId>> = Vec::new();
        let mut predicate_ids: Vec<String> = Vec::new();
        for (surface, alias_text) in &raw.aliases {
            let toks = tokenizer.encode_text(alias_text);
            // A registration keyed by property id (P<digits>, the
            // §11.7 sidecar convention) names the fact's relation,
            // not an entity: keep its token sequence as predicate
            // evidence for the gate, in addition to joining the
            // index surface below like every alias. The id itself
            // is kept too (cycle 4): interrogative-to-property
            // matching keys on the id, and a one-character label
            // （国 for P17) still registers its id although its
            // token sequence is a fragment and is not kept.
            if is_property_id(surface) {
                if !predicate_ids.contains(surface) {
                    predicate_ids.push(surface.clone());
                }
                if alias_text.chars().count() >= 2
                    && !toks.is_empty()
                    && !predicate_token_seqs.contains(&toks)
                {
                    predicate_token_seqs.push(toks.clone());
                }
            }
            let attach = entities
                .iter()
                .position(|e| &e.surface == surface)
                .or_else(|| {
                    entities
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| {
                            surface.len() > e.surface.len()
                                && surface.starts_with(e.surface.as_str())
                                && surface[e.surface.len()..].starts_with([' ', '\''])
                        })
                        .max_by_key(|(_, e)| e.surface.len())
                        .map(|(i, _)| i)
                });
            if let Some(e) = attach.and_then(|i| entities.get_mut(i)) {
                for &t in &toks {
                    if !e.token_ids.contains(&t) {
                        e.token_ids.push(t);
                    }
                }
                if !toks.is_empty() && !e.alias_token_seqs.contains(&toks) {
                    e.alias_token_seqs.push(toks.clone());
                }
            }
            for &t in &toks {
                if !alias_tokens.contains(&t) {
                    alias_tokens.push(t);
                }
            }
        }
        let date_matches = scan_dates(&statement, base);
        // Validity: an explicit clause stated by the source wins
        // over the statement-date rule. Its span joins the spans the
        // predicate signature abstracts away, so two values of one
        // assertion that differ only in their stated period still
        // share a signature.
        let clause = parse_validity_clause(&statement);
        let (valid_from, valid_to, validity_explicit) = match &clause {
            Some(c) => (c.valid_from, c.valid_to, true),
            None => (date_matches.first().map(|m| m.day), None, false),
        };
        let mut date_spans: Vec<(usize, usize)> =
            date_matches.iter().map(|m| (m.start, m.end)).collect();
        if let Some(c) = &clause {
            date_spans.push(c.span);
        }
        let subject = subject_key(&statement, &entities);
        let predicate = predicate_signature(&statement, &entity_spans, &date_spans);
        let kind = FactKind::Assertion;
        // Typed relation edge (SPEC §9.2), parsed before
        // supersession because the supersession rule treats
        // relation-typed facts specially (below).
        let relation = parse_relation(&statement, clause.as_ref(), &predicate_ids);

        // Auto-supersession candidates among facts already stored:
        // same subject, same predicate signature, same kind, and not
        // newer than the incoming fact. Exceptions, when both
        // facts carry a source-stated validity interval: disjoint
        // intervals never supersede each other — both are true, at
        // different times (a historical capital and the current
        // one) — and a bounded interval contained in the old fact's
        // span is an exception within it, not a successor to it
        // (a wartime capital does not supersede the open-ended
        // capital fact whose span contains it). Packing, not
        // supersession, decides which of them leads for a given
        // reference day.
        // Candidates come from the store's supersession index
        // (active facts bucketed by subject + predicate signature
        // + kind), not from a scan of every active fact: the bucket
        // is exactly the set of facts the filter below could ever
        // accept, and the filter itself is unchanged.

        // Index surface: the block's own tokens plus the alias
        // tokens registered above. The block itself is untouched —
        // aliases cost no budget and never appear in a pack.
        let mut surface_tokens = block.tokens.clone();
        for &t in &alias_tokens {
            if !surface_tokens.contains(&t) {
                surface_tokens.push(t);
            }
        }
        let mut folded_tokens: Vec<TokenId> = Vec::new();
        if crate::retrieve::surface_fold_enabled() {
            // Case-folded word forms of the statement and alias
            // texts (cycle 16; see retrieve::folded_word_tokens).
            // Entity words are excluded from statement folding:
            // entity evidence already has its own calibrated
            // route (anchor weighting with parity), and folding
            // entity names additionally gives every mentioning
            // fact a plain-score match that compresses the gold
            // band against its template band (measured cycle 16:
            // production related precision 0.987 with entity
            // folding, 0.991 without, HotpotQA both-covered
            // 31 -> 33/100). Alias texts fold whole: a registered
            // alias is an index surface, not statement evidence.
            let exclude: std::collections::HashSet<String> = entities
                .iter()
                .flat_map(|e| {
                    e.surface
                        .split(|c: char| !c.is_alphanumeric())
                        .filter(|w| !w.is_empty())
                        .map(|w| w.to_lowercase())
                        .collect::<Vec<_>>()
                })
                .collect();
            let mut folded =
                crate::retrieve::folded_word_tokens_excluding(tokenizer, &statement, &exclude);
            for (_, alias_text) in &raw.aliases {
                for t in crate::retrieve::folded_word_tokens(tokenizer, alias_text) {
                    if !folded.contains(&t) {
                        folded.push(t);
                    }
                }
            }
            for t in folded {
                if !surface_tokens.contains(&t) {
                    surface_tokens.push(t);
                    folded_tokens.push(t);
                }
            }
        }

        // Word-channel identity (cycle 17): statement, title,
        // and alias texts.
        let mut fact_word_hashes = crate::fact::word_hashes(&statement);
        if let Some(title) = &raw.title {
            for h in crate::fact::word_hashes(title) {
                if !fact_word_hashes.contains(&h) {
                    fact_word_hashes.push(h);
                }
            }
        }
        for (_, alias_text) in &raw.aliases {
            for h in crate::fact::word_hashes(alias_text) {
                if !fact_word_hashes.contains(&h) {
                    fact_word_hashes.push(h);
                }
            }
        }
        let fact = Fact {
            id,
            surface_tokens,
            folded_tokens,
            word_hashes: fact_word_hashes,
            block,
            entities,
            kind,
            valid_from,
            valid_to,
            validity_explicit,
            recorded_at,
            supersedes: store.get(id).and_then(|f| f.supersedes),
            superseded_by: None,
            subject,
            predicate,
            predicate_token_seqs,
            predicate_ids,
            source: SourceRef {
                pack: source_pack.to_string(),
                span: raw.source_span,
                title: raw.title.clone(),
            },
            relation,
            derived_from: Vec::new(),
            derivation_depth: 0,
        };
        // Index registration is per distinct fact: a statement that
        // collapses onto an already-stored fact id (exact duplicate,
        // or the same fact arriving in a later patch) replaces the
        // old index entry cleanly so metadata updates (title/aliases/
        // word hashes) stay in sync with the store without double counting.
        let mut old_ids: Vec<FactId> = Vec::new();
        let mut superseder_id: Option<FactId> = None;
        if let (Some(subj), Some(_)) = (fact.subject.as_deref(), fact.valid_from) {
            let candidates =
                store.supersession_candidates(subj, fact.predicate.as_deref(), fact.kind);
            superseder_id = candidates
                .iter()
                .filter_map(|&cid| store.get(cid))
                .filter(|f| should_supersede_fact(f, &fact, false))
                .min_by_key(|f| (f.valid_from, f.id))
                .map(|f| f.id);
            if superseder_id.is_none() {
                old_ids = candidates
                    .iter()
                    .filter_map(|&cid| store.get(cid))
                    .filter(|f| should_supersede_fact(&fact, f, true))
                    .map(|f| f.id)
                    .collect();
                old_ids.sort_unstable();
            }
        }
        // A direct premise replaces the derived copy and its dependent
        // paths. derive_from below will rebuild paths using the direct ID.
        let derived_id = crate::fact::fact_id_for(&fact.block);
        if superseder_id.is_none()
            && store
                .get(derived_id)
                .is_some_and(|d| !d.derived_from.is_empty() && d.block == fact.block)
        {
            if let Some(d) = store.remove(derived_id) {
                index.remove(&d);
            }
            crate::derive::retract_derived(
                store,
                index,
                &std::collections::HashSet::from([derived_id]),
            );
        }
        if let Some(existing) = store.get(id).cloned() {
            index.remove(&existing);
        }
        index.add(&fact);
        store.insert(fact);
        if let Some(sup_id) = superseder_id {
            // Reverse-order date ingestion: an already-stored newer fact
            // supersedes the incoming older fact immediately.
            store.apply_supersession(sup_id, id);
        } else {
            for old_id in &old_ids {
                store.apply_supersession(id, *old_id);
            }
            // Write-time derivation (SPEC §9.3): conclusions through a
            // premise this fact just superseded are retracted, then
            // this fact's own conclusions are materialized — in the
            // same ingest step, so no query ever sees a derived fact
            // standing on a dead premise.
            if !old_ids.is_empty() {
                let dead: std::collections::HashSet<FactId> = old_ids.iter().copied().collect();
                crate::derive::retract_derived(store, index, &dead);
            }
            crate::derive::derive_from(store, index, tokenizer, id, recorded_at);
        }
        ids.push(id);
    }
    ids
}

pub mod html_clean;

#[test]
fn code_facts_are_calendar_invariant() {
    use crate::tokenizer::NaiveTokenizer;
    let ingest_one = |title: Option<&str>, pack: &str, day| {
        let mut store = Store::new();
        let raw = RawFact {
            statement:
                "mentions today tomorrow yesterday 今日 明日 昨日 3 days ago in 2 days １２３４５"
                    .into(),
            title: title.map(str::to_owned),
            aliases: vec![],
            source_span: (0, 0),
        };
        let id = ingest_raw_facts(
            &mut store,
            &mut Index::new(),
            &NaiveTokenizer,
            &[raw],
            pack,
            day,
        )[0];
        let fact = store.get(id).unwrap();
        (id, fact.valid_from, fact.block.tokens.clone())
    };
    for (title, pack) in [
        (Some("src/main.rs:42"), "repo"),
        (None, "src/X.lean"),
        (Some("name"), "app.tsx:1"),
    ] {
        let result = ingest_one(title, pack, 0);
        assert_eq!(result, ingest_one(title, pack, 100));
        assert_eq!(result.1, None);
        assert_eq!(
            result.2,
            NaiveTokenizer.encode_text(
                "mentions today tomorrow yesterday 今日 明日 昨日 3 days ago in 2 days 12,345"
            )
        );
    }
    for title in [None, Some("notes.md"), Some("test.rs:abc")] {
        assert_ne!(
            ingest_one(title, "chat", 0).0,
            ingest_one(title, "chat", 100).0
        );
    }
}

#[test]
fn surface_cache_has_exact_byte_and_entry_bounds() {
    let tok = crate::tokenizer::NaiveTokenizer;
    let batch = IngestBatch::new(&tok);
    let key = "語".repeat(32);
    assert_eq!(batch.encode_text(&key), tok.encode_text(&key));
    batch.encode_text(&key);
    batch.encode_text(&format!("{key}a"));
    assert_eq!(batch.surfaces.borrow().len(), 1);
    for n in 0..65_537 {
        batch.encode_text(&n.to_string());
    }
    assert_eq!(batch.surfaces.borrow().len(), 65_536);
    assert_eq!(batch.encode_text("overflow"), tok.encode_text("overflow"));
    assert!(IngestBatch::new(&tok).surfaces.borrow().is_empty());
}
