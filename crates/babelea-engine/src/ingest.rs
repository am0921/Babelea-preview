//! Text ingestion and trust-aware manifest management.
use crate::{
    fact::{Day, FactId},
    index::Index,
    store::Store,
    tokenizer::Tokenizer,
};
pub use babelea_core::ingest::{
    html_clean, ingest, ingest_raw_facts, ingest_with_aliases, parse_validity_clause, remove_patch,
    Atomizer, RawFact, ValidityClause,
};
pub(crate) use babelea_core::ingest::{parse_relation, predicate_signature, subject_key};
pub mod biba_manifest;

/// Ingest one titled prose source (cycle 17, SPEC §12.17): every
/// fact atomized from `source_text` carries `title` as its
/// `SourceRef::title`, and the title is also registered as an
/// alias surface for each fact (the cycle-15/16 HotpotQA ingest
/// shape, now by construction instead of by bench convention).
/// Pack serialization then prefixes each packed fact with its
/// title, charged to the budget, unless the pack config opts out
/// (`PackConfig::serialize_fact_titles`). `source_pack` remains
/// the batch id used by patch replacement; it need not equal the
/// title.
#[allow(clippy::too_many_arguments)]
pub fn ingest_with_title<A: Atomizer, T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    atomizer: &A,
    tokenizer: &T,
    source_text: &str,
    title: &str,
    source_pack: &str,
    recorded_at: Day,
) -> Vec<FactId> {
    let mut raws = atomizer.atomize(source_text);
    for raw in &mut raws {
        raw.aliases = vec![(title.to_string(), title.to_string())];
        raw.title = Some(title.to_string());
    }
    ingest_raw_facts(store, index, tokenizer, &raws, source_pack, recorded_at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolve::days_from_civil;
    use crate::tokenizer::NaiveTokenizer;
    use babelea_core::{
        atomize::SentenceAtomizer, entities::extract_entities_with_spans, fact::FactKind,
        resolve::find_dates,
    };

    #[test]
    fn ingest_fills_entities_and_valid_from() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let ids = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith joined the lab on 2026-12-01.",
            "pack-x",
            base,
        );
        assert_eq!(ids.len(), 1);
        let f = store.get(ids[0]).unwrap();
        assert_eq!(f.valid_from, Some(days_from_civil(2026, 12, 1)));
        assert!(!f.entities.is_empty());
        assert_eq!(f.subject.as_deref(), Some("Alice Smith"));
    }

    #[test]
    fn auto_supersession_on_same_subject_and_kind() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let first = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2026-01-05.",
            "pack-a",
            base,
        )[0];
        let second = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2026-06-01.",
            "pack-b",
            base,
        )[0];
        assert_eq!(
            store.get(first).unwrap().superseded_by,
            Some(second),
            "older fact on the same subject must be superseded"
        );
        assert_eq!(store.get(second).unwrap().supersedes, Some(first));
        // The old fact's validity ends where the new one begins.
        assert_eq!(
            store.get(first).unwrap().valid_to,
            Some(days_from_civil(2026, 6, 1))
        );
    }

    #[test]
    fn auto_supersession_with_one_word_sentence_initial_name() {
        // Regression: a one-word sentence-initial name must surface
        // as the subject entity, so two dated facts about the same
        // person share a subject key and supersede. (Previously the
        // name was missed and each fact keyed on its city instead.)
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let first = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Aria works in Kyoto since 2026-01-05.",
            "pack-a",
            base,
        )[0];
        let second = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Aria works in Osaka since 2026-06-01.",
            "pack-b",
            base,
        )[0];
        assert_eq!(store.get(first).unwrap().subject.as_deref(), Some("Aria"));
        assert_eq!(store.get(second).unwrap().subject.as_deref(), Some("Aria"));
        assert_eq!(store.get(first).unwrap().superseded_by, Some(second));
    }

    #[test]
    fn predicate_signature_distinguishes_frames() {
        let tok = NaiveTokenizer;
        let sig = |s: &str| {
            let spans: Vec<(usize, usize)> = extract_entities_with_spans(s, &tok)
                .iter()
                .map(|(_, sp)| *sp)
                .collect();
            let dates: Vec<(usize, usize)> =
                find_dates(s, 0).iter().map(|m| (m.start, m.end)).collect();
            predicate_signature(s, &spans, &dates)
        };
        assert_eq!(
            sig("Albert Einstein was born on 1879-03-14.").as_deref(),
            Some("was born on")
        );
        assert_eq!(
            sig("Albert Einstein died on 1955-04-18.").as_deref(),
            Some("died on")
        );
        // Same frame, different values and dates: one signature.
        assert_eq!(
            sig("Alice Smith works in Kyoto since 2026-01-05.").as_deref(),
            Some("works in since")
        );
        assert_eq!(
            sig("Alice Smith works in Osaka since 2026-06-01.").as_deref(),
            Some("works in since")
        );
    }

    #[test]
    fn no_supersession_across_predicates() {
        // Regression (production batch 1, SPEC §11.4): the birth-date
        // fact was superseded by the same subject's death-date fact
        // because the supersession key contained no predicate, and
        // the birth date vanished from every pack.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let born = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Albert Einstein was born on 1879-03-14.",
            "pack-a",
            base,
        )[0];
        let died = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Albert Einstein died on 1955-04-18.",
            "pack-b",
            base,
        )[0];
        assert_eq!(store.get(born).unwrap().superseded_by, None);
        assert_eq!(store.get(died).unwrap().supersedes, None);
        assert_eq!(
            store.get(born).unwrap().predicate.as_deref(),
            Some("was born on")
        );
        assert_eq!(
            store.get(died).unwrap().predicate.as_deref(),
            Some("died on")
        );
    }

    #[test]
    fn supersession_same_predicate_newer_date_still_fires() {
        // Legitimate supersession is unchanged: same subject, same
        // predicate, newer valid_from replaces the older value.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let first = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Albert Einstein was born on 1879-03-14.",
            "pack-a",
            base,
        )[0];
        let second = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Albert Einstein was born on 1880-01-01.",
            "pack-b",
            base,
        )[0];
        assert_eq!(store.get(first).unwrap().superseded_by, Some(second));
        assert_eq!(store.get(second).unwrap().supersedes, Some(first));
    }

    #[test]
    fn remove_patch_deletes_batch_and_cleans_index() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let a = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith likes tea.",
            "patch-a",
            0,
        )[0];
        let b = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Bob Jones likes coffee.",
            "patch-b",
            0,
        )[0];
        assert_eq!(store.len(), 2);
        let removed = remove_patch(&mut store, &mut index, "patch-a", &tok, 0);
        assert_eq!(removed, 1);
        assert!(store.get(a).is_none());
        assert!(store.get(b).is_some());
        assert_eq!(index.doc_count, 1);
        // The removed fact's tokens no longer produce candidates.
        let q = tok.encode_text("tea");
        assert!(crate::retrieve::retrieve(&index, &store, &q, 8).is_empty());
        // Removing an absent patch is a no-op.
        assert_eq!(remove_patch(&mut store, &mut index, "patch-a", &tok, 0), 0);
    }

    #[test]
    fn remove_patch_clears_cross_patch_supersession_links() {
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        // Case 1: remove the superseded (old) patch — the surviving
        // fact's `supersedes` link must not dangle.
        let mut store = Store::new();
        let mut index = Index::new();
        let old = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2026-01-05.",
            "patch-a",
            base,
        )[0];
        let new = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2026-06-01.",
            "patch-b",
            base,
        )[0];
        assert_eq!(store.get(old).unwrap().superseded_by, Some(new));
        remove_patch(&mut store, &mut index, "patch-a", &tok, 0);
        let survivor = store.get(new).unwrap();
        assert_eq!(survivor.supersedes, None);
        assert_eq!(survivor.superseded_by, None);

        // Case 2: remove the superseding (new) patch — the old fact
        // becomes active again, with its validity end cleared.
        let mut store = Store::new();
        let mut index = Index::new();
        let old = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2026-01-05.",
            "patch-a",
            base,
        )[0];
        let _new = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2026-06-01.",
            "patch-b",
            base,
        )[0];
        assert!(store.get(old).unwrap().superseded_by.is_some());
        remove_patch(&mut store, &mut index, "patch-b", &tok, base);
        let restored = store.get(old).unwrap();
        assert_eq!(restored.superseded_by, None);
        assert_eq!(restored.valid_to, None);
    }

    #[test]
    fn validity_clause_parses_all_forms() {
        // Inputs are post-normalization text: full dates appear in
        // the canonical "YYYY, Mon D" form.
        let c = parse_validity_clause(
            "The capital of France is Vichy (from 1940, Jul 10 to 1944, Aug 25).",
        )
        .unwrap();
        assert_eq!(c.valid_from, Some(days_from_civil(1940, 7, 10)));
        assert_eq!(c.valid_to, Some(days_from_civil(1944, 8, 25)));
        // Year precision: the whole year, start to its first day,
        // end to its last.
        let c =
            parse_validity_clause("The capital of France is Vichy (from 1940 to 1944).").unwrap();
        assert_eq!(c.valid_from, Some(days_from_civil(1940, 1, 1)));
        assert_eq!(c.valid_to, Some(days_from_civil(1944, 12, 31)));
        // Month precision.
        let c = parse_validity_clause("X is Y (from 1940-07 to 1944-08).").unwrap();
        assert_eq!(c.valid_from, Some(days_from_civil(1940, 7, 1)));
        assert_eq!(c.valid_to, Some(days_from_civil(1944, 8, 31)));
        // Open-ended, open-started, and point forms.
        let c = parse_validity_clause("X is Y (from 1945).").unwrap();
        assert_eq!(c.valid_from, Some(days_from_civil(1945, 1, 1)));
        assert_eq!(c.valid_to, None);
        let c = parse_validity_clause("X is Y (until 1944).").unwrap();
        assert_eq!(c.valid_from, None);
        assert_eq!(c.valid_to, Some(days_from_civil(1944, 12, 31)));
        let c = parse_validity_clause("X is Y (on 1889, May 6).").unwrap();
        assert_eq!(c.valid_from, Some(days_from_civil(1889, 5, 6)));
        assert_eq!(c.valid_to, Some(days_from_civil(1889, 5, 6)));
        // Not clauses: label parentheticals and plain statements.
        assert_eq!(parse_validity_clause("X is a Y (from the film)."), None);
        assert_eq!(parse_validity_clause("X is a Y (US state)."), None);
        assert_eq!(parse_validity_clause("X is a Y."), None);
        assert_eq!(parse_validity_clause("X is Y (from 1940 to 1939)."), None);
    }

    #[test]
    fn validity_clause_sets_interval_and_stays_out_of_signature() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let id = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris (from 1945).",
            "pack-a",
            base,
        )[0];
        let f = store.get(id).unwrap();
        assert_eq!(f.valid_from, Some(days_from_civil(1945, 1, 1)));
        assert_eq!(f.valid_to, None);
        assert!(f.validity_explicit);
        // The clause's words are not part of the assertion's frame.
        assert_eq!(f.predicate.as_deref(), Some("the capital of is"));
    }

    #[test]
    fn disjoint_explicit_intervals_never_supersede() {
        // The production capital case (SPEC §11.6): a historical
        // capital and the current one are both true at different
        // times. Neither may supersede the other.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let vichy = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Vichy (from 1940 to 1944).",
            "pack-a",
            base,
        )[0];
        let paris = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris (from 1945).",
            "pack-a",
            base,
        )[0];
        assert_eq!(store.get(vichy).unwrap().superseded_by, None);
        assert_eq!(store.get(paris).unwrap().superseded_by, None);
        assert_eq!(
            store.get(vichy).unwrap().valid_to,
            Some(days_from_civil(1944, 12, 31))
        );
        assert_eq!(store.active_facts().count(), 2);
    }

    #[test]
    fn contained_exception_does_not_supersede_open_span() {
        // The production Paris case (SPEC §11.6): the current
        // capital's claim is open-ended from 1789; a bounded wartime
        // capital inside that span is an exception, not a
        // successor, and must not supersede it.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let paris = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris (from 1789-10-05).",
            "pack-a",
            base,
        )[0];
        let algiers = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Algiers (from 1942 to 1944).",
            "pack-a",
            base,
        )[0];
        assert_eq!(store.get(paris).unwrap().superseded_by, None);
        assert_eq!(store.get(algiers).unwrap().superseded_by, None);
        // But an open-ended successor still supersedes an
        // open-ended predecessor (ordinary succession).
        let paris58 = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris (from 1958).",
            "pack-a",
            base,
        )[0];
        assert_eq!(store.get(paris).unwrap().superseded_by, Some(paris58));
        // The bounded exception is untouched by that succession.
        assert_eq!(store.get(algiers).unwrap().superseded_by, None);
    }

    #[test]
    fn overlapping_explicit_intervals_still_supersede() {
        // The guard is only about disjoint intervals: overlapping
        // explicit intervals keep the ordinary succession rule, and
        // supersession does not overwrite the explicit end.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let kyoto = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto (from 2020 to 2030).",
            "pack-a",
            base,
        )[0];
        let osaka = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka (from 2025).",
            "pack-a",
            base,
        )[0];
        assert_eq!(store.get(kyoto).unwrap().superseded_by, Some(osaka));
        assert_eq!(
            store.get(kyoto).unwrap().valid_to,
            Some(days_from_civil(2030, 12, 31)),
            "the explicit end stated by the source survives supersession"
        );
    }

    #[test]
    fn remove_patch_restores_explicit_valid_to() {
        // Removing the superseding patch reactivates the old fact;
        // its source-stated interval end must come back with it,
        // not the open end a supersession-cleared fact gets.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let kyoto = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto (from 2020 to 2030).",
            "patch-a",
            base,
        )[0];
        let _osaka = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka (from 2025).",
            "patch-b",
            base,
        )[0];
        assert!(store.get(kyoto).unwrap().superseded_by.is_some());
        remove_patch(&mut store, &mut index, "patch-b", &tok, base);
        let restored = store.get(kyoto).unwrap();
        assert_eq!(restored.superseded_by, None);
        assert_eq!(
            restored.valid_to,
            Some(days_from_civil(2030, 12, 31)),
            "the explicit end is the source's, not the supersession's"
        );
    }

    #[test]
    fn no_auto_supersession_without_dates() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let a = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith likes tea.",
            "pack-a",
            0,
        )[0];
        let b = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith likes coffee.",
            "pack-b",
            0,
        )[0];
        assert_eq!(store.get(a).unwrap().superseded_by, None);
        assert_eq!(store.get(b).unwrap().superseded_by, None);
    }

    #[test]
    fn older_update_does_not_supersede_newer_fact() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let newer = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2026-06-01.",
            "pack-a",
            base,
        )[0];
        let _older = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2026-01-05.",
            "pack-b",
            base,
        )[0];
        assert_eq!(store.get(newer).unwrap().superseded_by, None);
    }

    #[test]
    fn supersession_candidates_track_activity() {
        // The candidate index must mirror the active set exactly:
        // superseded facts leave it, and a fact whose superseder
        // is removed with its patch rejoins it.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let kyoto = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2026-01-05.",
            "patch-a",
            base,
        )[0];
        let f = store.get(kyoto).unwrap();
        let cands = store.supersession_candidates(
            f.subject.as_deref().unwrap(),
            f.predicate.as_deref(),
            f.kind,
        );
        assert_eq!(cands, vec![kyoto]);

        let osaka = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2026-06-01.",
            "patch-b",
            base,
        )[0];
        let f = store.get(osaka).unwrap();
        let cands = store.supersession_candidates(
            f.subject.as_deref().unwrap(),
            f.predicate.as_deref(),
            f.kind,
        );
        assert_eq!(cands, vec![osaka], "the superseded fact leaves the bucket");

        remove_patch(&mut store, &mut index, "patch-b", &tok, base);
        let f = store.get(kyoto).unwrap();
        let cands = store.supersession_candidates(
            f.subject.as_deref().unwrap(),
            f.predicate.as_deref(),
            f.kind,
        );
        assert_eq!(cands, vec![kyoto], "reactivation rejoins the bucket");

        // A different predicate or subject never shares a bucket.
        assert!(store
            .supersession_candidates("Alice Smith", Some("died on"), FactKind::Assertion)
            .is_empty());
        assert!(store
            .supersession_candidates("Bob Jones", Some("works in since"), FactKind::Assertion)
            .is_empty());
    }

    #[test]
    fn aliases_join_index_surface_and_entity_tokens() {
        // Write-time alias registration (SPEC §11.6): the alias's
        // tokens are retrievable and land in the named entity's
        // token ids, while the fact's block (and therefore its id
        // and budget cost) is untouched.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        // Fillers: with a one-fact store the alias token's surprisal
        // is log2(1/1) = 0 and retrieval filters it out; the token
        // must be rare in a larger store, as it is in production.
        for i in 0..10 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("filler{i} mentions topic{i} and subject{i}"),
                "filler",
                0,
            );
        }
        let aliases = vec![
            ("Odisha".to_string(), "オディシャ".to_string()),
            ("Bhubaneswar".to_string(), "ブバネーシュワル".to_string()),
        ];
        let id = ingest_with_aliases(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of Odisha is Bhubaneswar.",
            &aliases,
            "pack-a",
            0,
        )[0];
        let f = store.get(id).unwrap();
        let alias_tok = tok.encode_text("オディシャ")[0];
        assert!(f.surface_tokens.contains(&alias_tok));
        assert!(!f.block.tokens.contains(&alias_tok));
        let odisha = f
            .entities
            .iter()
            .find(|e| e.surface == "Odisha")
            .expect("Odisha entity extracted");
        assert!(odisha.token_ids.contains(&alias_tok));
        // Retrieval by the alias alone finds the fact.
        let q = tok.encode_text("オディシャ");
        let hits = crate::retrieve::retrieve(&index, &store, &q, 8);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, id);
        // The same statement without aliases is not found that way.
        let mut store2 = Store::new();
        let mut index2 = Index::new();
        ingest(
            &mut store2,
            &mut index2,
            &SentenceAtomizer,
            &tok,
            "The capital of Odisha is Bhubaneswar.",
            "pack-a",
            0,
        );
        assert!(crate::retrieve::retrieve(&index2, &store2, &q, 8).is_empty());
    }

    #[test]
    fn japanese_query_packs_english_fact_only_with_aliases_o200k() {
        // Regression (production library, SPEC §11.6): the UI query
        // 「オディシャ州の首都は？」 against the English fact "The
        // capital of Odisha is Bhubaneswar." produced an empty pack
        // — no shared tokens at all. With the entity's Japanese
        // label registered as an alias at write time, the same query
        // packs the fact under the default gate.
        use crate::pack::{pack, PackConfig};
        use crate::tokenizer::O200kTokenizer;
        let tok = O200kTokenizer::new();
        let build = |with_aliases: bool| {
            let mut store = Store::new();
            let mut index = Index::new();
            // Fillers make generic English words genuinely generic,
            // as in the pack gate tests.
            for i in 0..40 {
                ingest(
                    &mut store,
                    &mut index,
                    &SentenceAtomizer,
                    &tok,
                    &format!(
                        "the topic{i} and the summary{i} cover the agenda{i} and the minutes{i}"
                    ),
                    "filler",
                    0,
                );
            }
            let aliases = vec![
                ("Odisha".to_string(), "オディシャ".to_string()),
                ("Bhubaneswar".to_string(), "ブバネーシュワル".to_string()),
            ];
            let id = if with_aliases {
                ingest_with_aliases(
                    &mut store,
                    &mut index,
                    &SentenceAtomizer,
                    &tok,
                    "The capital of Odisha is Bhubaneswar.",
                    &aliases,
                    "wikidata",
                    0,
                )[0]
            } else {
                ingest(
                    &mut store,
                    &mut index,
                    &SentenceAtomizer,
                    &tok,
                    "The capital of Odisha is Bhubaneswar.",
                    "wikidata",
                    0,
                )[0]
            };
            (store, index, id)
        };
        let q = tok.encode_text("オディシャ州の首都は？");

        let (store, index, _) = build(false);
        let scored = crate::retrieve::retrieve(&index, &store, &q, 64);
        let p = pack(&store, &index, &tok, &q, &scored, &PackConfig::default());
        assert!(
            p.facts.is_empty(),
            "without aliases the Japanese query must not pack the English fact"
        );

        let (store, index, id) = build(true);
        let scored = crate::retrieve::retrieve(&index, &store, &q, 64);
        let p = pack(&store, &index, &tok, &q, &scored, &PackConfig::default());
        assert_eq!(p.facts, vec![id]);
    }

    #[test]
    fn remove_patch_middle_patch_re_supersedes_reactivated_old_fact() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2025, 1, 1);

        let id1 = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2020-01-01.",
            "patch-1",
            base,
        )[0];
        let id2 = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2022-01-01.",
            "patch-2",
            base,
        )[0];
        let id3 = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Tokyo since 2024-01-01.",
            "patch-3",
            base,
        )[0];
        assert_eq!(store.get(id1).unwrap().superseded_by, Some(id2));
        assert_eq!(store.get(id2).unwrap().superseded_by, Some(id3));

        // Removing middle patch-2 must re-supersede reactivated id1 under surviving id3.
        let removed = remove_patch(&mut store, &mut index, "patch-2", &tok, base);
        assert_eq!(removed, 1);
        assert_eq!(store.get(id1).unwrap().superseded_by, Some(id3));
        assert_eq!(
            store.get(id1).unwrap().valid_to,
            Some(days_from_civil(2024, 1, 1))
        );
        assert_eq!(store.get(id3).unwrap().superseded_by, None);
        assert_eq!(store.active_facts().count(), 1);
    }

    #[test]
    fn remove_patch_preserves_multi_patch_derived_fact_with_surviving_provenance() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = crate::tokenizer::O200kTokenizer::new();
        let base = days_from_civil(2025, 1, 1);

        // Two distinct derivation paths for "Alice Smith was born in Japan."
        // Path 1: patch-a ("Alice Smith was born in Shibuya.") + patch-a ("Shibuya is located in Japan.")
        // Path 2: patch-b ("Shibuya is located in Tokyo.") + patch-b ("Tokyo is located in Japan.")
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith was born in Shibuya.",
            "patch-base",
            base,
        );
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Shibuya is located in Japan.",
            "patch-a",
            base,
        );
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Shibuya is located in Tokyo. Tokyo is located in Japan.",
            "patch-b",
            base,
        );

        let has_derived = |s: &Store| {
            s.active_facts().any(|f| {
                !f.derived_from.is_empty()
                    && tok.decode(&f.block.tokens) == "Alice Smith was born in Japan."
            })
        };
        assert!(has_derived(&store));

        // Removing patch-a must NOT directly delete the derived fact even if its
        // `source.pack` was "patch-a", because patch-b still grounds it.
        remove_patch(&mut store, &mut index, "patch-a", &tok, base);
        assert!(
            has_derived(&store),
            "derived fact grounded by surviving patch-b must remain active after removing patch-a"
        );
    }

    #[test]
    fn identical_statements_across_packs_and_titles_do_not_collide() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2025, 1, 1);

        let a = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Water boils at 100 degrees Celsius.",
            "pack-a",
            base,
        )[0];
        let b = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Water boils at 100 degrees Celsius.",
            "pack-b",
            base,
        )[0];
        assert_ne!(
            a, b,
            "distinct packs must not collide on identical statements"
        );
        assert_eq!(store.len(), 2);

        remove_patch(&mut store, &mut index, "pack-b", &tok, base);
        assert!(store.get(a).is_some());
        assert!(store.get(b).is_none());

        let t1 = ingest_with_title(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "It was founded in 1998.",
            "Company Alpha",
            "pack-shared",
            base,
        )[0];
        let t2 = ingest_with_title(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "It was founded in 1998.",
            "Company Beta",
            "pack-shared",
            base,
        )[0];
        assert_ne!(t1, t2, "distinct article titles must not collide");
        assert_eq!(
            store.get(t1).unwrap().source.title.as_deref(),
            Some("Company Alpha")
        );
        assert_eq!(
            store.get(t2).unwrap().source.title.as_deref(),
            Some("Company Beta")
        );
    }

    #[test]
    fn reverse_order_date_ingestion_supersedes_older_incoming_fact() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2025, 1, 1);

        let newer = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Tokyo since 2024-01-01.",
            "patch-new",
            base,
        )[0];
        let older = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2020-01-01.",
            "patch-old",
            base,
        )[0];

        assert_eq!(store.get(older).unwrap().superseded_by, Some(newer));
        assert_eq!(
            store.get(older).unwrap().valid_to,
            Some(days_from_civil(2024, 1, 1))
        );
        assert_eq!(store.get(newer).unwrap().superseded_by, None);
        assert_eq!(store.active_facts().count(), 1);
    }

    #[test]
    fn explicit_closed_interval_guard_protects_against_implicit_newer_fact() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2025, 1, 1);

        // Explicit closed interval [2020, 2022]
        let hist = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto (from 2020 to 2022).",
            "patch-hist",
            base,
        )[0];
        // Implicit statement-date fact (2024, validity_explicit = false)
        let curr = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Tokyo on 2024-01-01.",
            "patch-curr",
            base,
        )[0];

        assert!(store.get(hist).unwrap().validity_explicit);
        assert!(!store.get(curr).unwrap().validity_explicit);
        assert_eq!(
            store.get(hist).unwrap().superseded_by,
            None,
            "disjoint explicit closed interval must not be superseded by implicit newer fact"
        );
        assert_eq!(store.get(curr).unwrap().superseded_by, None);
    }
}
