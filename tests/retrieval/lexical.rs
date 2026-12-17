use babelea::bpack::{
    compile_to_bytes, search_multi_shard_block_max_wand, Bpack, BuildOptions, FacetFilter,
};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::pack::{assess_hit_confidence, pack, PackConfidence, PackConfig};
use babelea::reasoning::{clean_premise_sentence, search_bpack_extended};
use babelea::retrieve::candidates_for_query;
use babelea::store::Store;
use babelea::tokenizer::{O200kTokenizer as Tok, Tokenizer};
use std::io::Write;
use std::time::Instant;

fn service(i: usize) -> String {
    let names = [
        "Nova", "Vega", "Apollo", "Mercury", "Orion", "Pegasus", "Atlas", "Saturn",
    ];
    if i < names.len() {
        return names[i].into();
    }
    let mut name = String::from("Sora");
    for divisor in [1, 26, 676] {
        name.push((b'a' + (i / divisor % 26) as u8) as char);
    }
    name
}

fn forms(name: &str) -> Vec<String> {
    let mut queries = vec![
        format!("{name} request timeout"),
        format!("{name} timeout"),
        name.into(),
        format!(" {name} request timeout"),
        format!("timeout {name}"),
        format!("request timeout for {name}"),
        format!("What is the timeout for {name}?"),
        format!("What is the default request timeout for {name}?"),
        format!("{name} request timeout "),
        format!("({name}) request timeout"),
        format!("\"{name}\" request timeout"),
        format!("\n{name}　request timeout"),
        format!("  {name} request timeout  "),
    ];
    queries.extend(queries.clone().iter().map(|q| q.to_lowercase()));
    queries
}

fn docs(n: usize, mixed: bool, initial: bool) -> Vec<String> {
    let mut docs: Vec<_> = (0..n)
        .map(|i| {
            let name = service(i);
            let time = 30 + 5 * i;
            if initial {
                format!("{name} has a default request timeout of {time} seconds.")
            } else {
                format!("The default request timeout for {name} is {time} seconds.")
            }
        })
        .collect();
    if mixed {
        docs.extend((0..64).map(|i| format!("Botanical sample {i} grows on a shaded hillside.")));
    }
    docs
}

fn build(tok: &Tok, texts: &[String]) -> (Store, Index, Vec<u64>, OverlayEngine) {
    let raw: Vec<_> = texts
        .iter()
        .map(|text| RawFact {
            statement: text.clone(),
            source_span: (0, text.len()),
            aliases: vec![],
            title: None,
        })
        .collect();
    let (mut store, mut index) = (Store::new(), Index::new());
    let ids = ingest_raw_facts(&mut store, &mut index, tok, &raw, "services", 20454);
    assert_eq!(ids.len(), texts.len());
    let pack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .unwrap();
    (store, index, ids, OverlayEngine::from_bpack(pack))
}

fn assert_overlay(tok: &Tok, engine: &OverlayEngine, q: &str, expected: Option<&str>) {
    let hits = engine.search(tok, q, &[], None, 16).0;
    assert_eq!(
        hits.first().map(|h| engine.hit_text(tok, h)).as_deref(),
        expected,
        "overlay {q:?}"
    );
    let stig = engine.stigmergic_pack(tok, q, &[], 500, 16, 1);
    assert_eq!(stig.passthrough, expected.is_none(), "stig {q:?}");
    assert_eq!(
        stig.slots.first(),
        expected.map(clean_premise_sentence).as_ref(),
        "stig {q:?}"
    );
}

fn assert_run(tok: &Tok, store: &Store, index: &Index, q: &str, expected: Option<u64>) {
    let hits = candidates_for_query(store, index, tok, q, &[], 64).0;
    assert_eq!(hits.first().map(|h| h.0), expected, "candidates {q:?}");
    let p = pack(
        store,
        index,
        tok,
        &tok.encode_text(q),
        &hits,
        &PackConfig::default(),
    );
    assert_eq!(p.facts.first().copied(), expected, "run {q:?}");
}

#[test]
fn case_boundaries_and_lsm_lifecycle() {
    let tok = Tok::new();
    for initial in [false, true] {
        for reverse in [false, true] {
            let mut rows = docs(8, false, initial);
            if reverse {
                rows.reverse();
            }
            let (store, index, ids, base) = build(&tok, &rows);
            let dir = std::env::temp_dir().join(format!(
                "babelea-lexical-{}-{initial}-{reverse}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("base.bpack");
            let merged = dir.join("merged.bpack");
            let mut engine =
                OverlayEngine::open_or_create_with_wal(&path, None, None, &tok).unwrap();
            for row in &rows {
                engine
                    .upsert_fact(&tok, row, "services", None, vec![], None)
                    .unwrap();
            }
            for i in 0..8 {
                let j = if reverse { 7 - i } else { i };
                for q in forms(&service(i)) {
                    let h =
                        search_bpack_extended(base.base(), &tok, None, &q, None, None, 16, false).0;
                    assert_eq!(h[0].fact_id, ids[j], "single {q:?}");
                    let scored = [(h[0].score, base.base().fact_tokens(h[0].dense_id))];
                    assert_ne!(
                        assess_hit_confidence(&tok, &q, &scored).level,
                        PackConfidence::Insufficient,
                        "pipe {q:?}"
                    );
                    assert_run(&tok, &store, &index, &q, Some(ids[j]));
                }
            }
            let check = |engine: &OverlayEngine| {
                for i in 0..8 {
                    let j = if reverse { 7 - i } else { i };
                    for q in forms(&service(i)) {
                        assert_overlay(&tok, engine, &q, Some(&rows[j]));
                    }
                }
                assert_overlay(&tok, engine, "Pluto request timeout", None);
            };
            check(&engine);
            engine.flush_delta_shard(&tok).unwrap();
            check(&engine);
            engine.compact_to_path(&tok, &merged).unwrap();
            check(&engine);
            drop(engine);
            check(&OverlayEngine::open(&merged, None).unwrap());
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}

#[test]
fn entity_recall_abstention_and_resident_latency() {
    let tok = Tok::new();
    for n in [8, 32, 128, 1024] {
        for mixed in [false, true] {
            let rows = docs(n, mixed, false);
            let (store, index, ids, engine) = build(&tok, &rows);
            let mut times = Vec::new();
            for i in 0..n {
                let q = format!("{} request timeout", service(i));
                let start = Instant::now();
                let (h, stats) =
                    search_bpack_extended(engine.base(), &tok, None, &q, None, None, 16, false);
                times.push(start.elapsed().as_nanos());
                assert_eq!(
                    h.first().map(|h| h.fact_id),
                    Some(ids[i]),
                    "{n} {mixed} {q}"
                );
                if n == 1024 {
                    assert_eq!(stats.docs_scored, 1);
                    assert!(stats.blocks_decoded < 8, "{stats:?}");
                }
                assert_overlay(&tok, &engine, &q, Some(&rows[i]));
                assert_run(&tok, &store, &index, &q, Some(ids[i]));
            }
            for name in ["Pluto", "ghost_api", "Proxy404", "MissingGateway"] {
                for q in forms(name) {
                    assert!(
                        search_bpack_extended(engine.base(), &tok, None, &q, None, None, 16, false)
                            .0
                            .is_empty(),
                        "{n} {mixed} {q}"
                    );
                    assert_overlay(&tok, &engine, &q, None);
                    assert_run(&tok, &store, &index, &q, None);
                }
            }
            if n == 1024 {
                times.sort_unstable();
                let p95 = times[(times.len() * 95).div_ceil(100) - 1];
                writeln!(
                    std::io::stderr(),
                    "lexical n={n} mixed={mixed} P95={:.2} us",
                    p95 as f64 / 1000.
                )
                .unwrap();
                if !cfg!(debug_assertions) {
                    assert!(p95 < 100_000, "resident retrieval P95 was {p95} ns");
                }
            }
        }
    }
}

#[test]
fn one_vote_per_group_visibility_and_zero_surprisal() {
    let tok = Tok::new();
    let rows: Vec<String> = [
        "Nova routes Nova traffic.",
        "Project Nova routes traffic.",
        "Other routes traffic.",
        "Legacy routes traffic.",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let (_, _, ids, mut engine) = build(&tok, &rows);
    for q in ["Nova", "Nova Nova", "Nova nova (Nova)"] {
        let hits = engine.search(&tok, q, &[], None, 8).0;
        assert_eq!(hits.len(), 2);
        assert!(hits.iter().all(|h| h.score == 2.0), "{hits:?}");
    }
    let pack = engine.base();
    let q = tok.encode_text(" routes");
    assert!(pack.search_block_max_wand(&q, None, None, 8).0.is_empty());
    assert!(
        search_multi_shard_block_max_wand(&[(pack, None), (pack, None)], &q, None, 8)
            .0
            .is_empty()
    );
    assert!(engine.search(&tok, "routes", &[], None, 8).0.is_empty());
    assert!(engine
        .search_with_trust_mask(&tok, "Nova", &[], None, 0, 8)
        .0
        .is_empty());
    assert!(engine
        .search(&tok, "Nova", &[], FacetFilter::Named("missing"), 8)
        .0
        .is_empty());
    engine.tombstone_fact(ids[0]).unwrap();
    let hits = engine.search(&tok, "Nova", &[], None, 8).0;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].fact_id, ids[1]);
    assert_eq!(hits[0].score, 2.0 * 3f64.log2());
}

#[test]
fn whole_identifiers_and_code_questions() {
    let tok = Tok::new();
    let rows: Vec<String> = [
        "Go func trimSpace(s string) string",
        "Rust fn trim_space(s: str)",
        "Other trim space code.",
        "More prose.",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let (store, index, ids, engine) = build(&tok, &rows);
    for q in ["Where is trimSpace defined?", "Where is trimspace defined?"] {
        assert_run(&tok, &store, &index, q, Some(ids[0]));
        assert_eq!(engine.search(&tok, q, &[], None, 8).0[0].fact_id, ids[0]);
    }
    let hits = engine.search(&tok, "trim_space", &[], None, 8).0;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].fact_id, ids[1]);
    assert!(engine
        .search(&tok, "space_trim code", &[], None, 8)
        .0
        .is_empty());
}

#[test]
fn verification_tiers_separate_reports_reviews_and_receipts() {
    use babelea::research::{Action, CheckOutcome, ClaimRevision, EvidenceLedger, Outcome};
    let task = ClaimRevision::task("tier", Default::default()).unwrap();
    let mut ledger = EvidenceLedger::default();
    let tier = |ledger: &EvidenceLedger| {
        ledger
            .state_json(&task)
            .get("verification_tier")
            .unwrap()
            .as_str()
            .unwrap()
            .to_owned()
    };
    assert_eq!(tier(&ledger), "unverified");
    ledger
        .record(task.clone(), Outcome::FormallyChecked, Default::default())
        .unwrap();
    assert_eq!(tier(&ledger), "self_reported_only");
    let proposal = ledger
        .record_action(
            task.clone(),
            "alpha:alice:proposer".parse().unwrap(),
            Action::Propose {
                require_review: true,
                context_sha256: [1; 32],
                subject_sha256: [2; 32],
                answers: Default::default(),
                note: String::new(),
            },
        )
        .unwrap()
        .epoch;
    assert_eq!(tier(&ledger), "self_reported_only");
    let review = Action::Accept { proposal };
    let receipt = Action::Check {
        proposal,
        context_sha256: [1; 32],
        subject_sha256: [2; 32],
        plan_sha256: [3; 32],
        result_sha256: [4; 32],
        outcome: CheckOutcome::Reproduced,
    };
    let auditor = "beta:bob:auditor";
    let verifier = "host:runner:verifier";
    let mut reviewed = ledger.clone();
    reviewed
        .record_action(task.clone(), auditor.parse().unwrap(), review.clone())
        .unwrap();
    assert_eq!(tier(&reviewed), "peer_reviewed_only");
    ledger
        .record_action(task.clone(), verifier.parse().unwrap(), receipt)
        .unwrap();
    assert_eq!(tier(&ledger), "host_verifier_checked");
    ledger
        .record_action(task.clone(), auditor.parse().unwrap(), review)
        .unwrap();
    assert_eq!(tier(&ledger), "dual_model_audited");
    for outcome in [CheckOutcome::Refuted, CheckOutcome::FormalPass] {
        ledger
            .record_action(
                task.clone(),
                verifier.parse().unwrap(),
                Action::Check {
                    proposal,
                    context_sha256: [1; 32],
                    subject_sha256: [2; 32],
                    plan_sha256: [3; 32],
                    result_sha256: [5; 32],
                    outcome,
                },
            )
            .unwrap();
        assert_eq!(tier(&ledger), "unverified");
    }
}

#[test]
fn shard_and_delta_share_one_live_frequency() {
    let tok = Tok::new();
    let rows: Vec<String> = [
        "Nova sees Nova.",
        "Another service.",
        "Third service.",
        "Fourth service.",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let (_, _, ids, mut engine) = build(&tok, &rows);
    let score = |engine: &OverlayEngine| {
        let h = engine.search(&tok, "Nova nova", &[], None, 8).0;
        assert_eq!(h.len(), 1);
        assert_eq!(h[0].fact_id, ids[0]);
        assert_eq!(h[0].score, 4.0);
    };
    score(&engine);
    engine
        .upsert_fact(&tok, &rows[0], "services", None, vec![], None)
        .unwrap();
    score(&engine);
    let new = engine
        .upsert_fact(&tok, "Also Nova.", "other", None, vec![], None)
        .unwrap()[0];
    let hits = engine.search(&tok, "Nova", &[], None, 8).0;
    assert_eq!(hits.len(), 2);
    assert!(hits.iter().all(|h| h.score == 2.0 * (5f64 / 2.).log2()));
    let faceted = engine
        .search(&tok, "Nova", &[], FacetFilter::Named("other"), 8)
        .0;
    assert_eq!(faceted.len(), 1);
    assert_eq!(faceted[0].fact_id, new);
    assert_eq!(faceted[0].score, 2.0 * 5f64.log2());
    assert!(engine
        .search_with_trust_mask(&tok, "Nova", &[], None, 0, 8)
        .0
        .is_empty());
}

#[test]
fn mixed_channels_and_equal_frequency_nonidentical_cohorts() {
    let tok = Tok::new();
    let rows: Vec<String> = [
        "Nova request timeout",
        "Another Nova request timeout",
        "Vega request delay",
        "Atlas timeout delay",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let (store, mut index, ids, _) = build(&tok, &rows);
    // Leave the first fact on the word channel alone, the second on BPE alone.
    for list in index.postings.values_mut() {
        list.retain(|&id| id != ids[0]);
    }
    for list in index.word_postings.values_mut() {
        list.retain(|&id| id != ids[1]);
    }
    let pack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        &tok,
        &BuildOptions::default(),
    ))
    .unwrap();
    let hits = search_bpack_extended(&pack, &tok, None, "nova Nova", None, None, 8, false).0;
    assert_eq!(hits.len(), 2);
    assert!(hits
        .iter()
        .all(|h| h.score == 2.0 && ids[..2].contains(&h.fact_id)));
    let (_, _, _, engine) = build(&tok, &rows);
    assert!(!engine
        .search(&tok, "find request timeout", &[], None, 8)
        .0
        .is_empty());
}

#[test]
fn live_and_mapped_share_phonetic_fallback() {
    let tok = Tok::new();
    let rows: Vec<String> = [
        "The server manages sessions.",
        "キャッシュ は 応答 を短縮する。",
        "Independent observation.",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let (_, _, ids, engine) = build(&tok, &rows);
    let (_, _, _, mut live) = build(&tok, &[]);
    for row in &rows {
        live.upsert_fact(&tok, row, "services", None, vec![], None)
            .unwrap();
    }
    for (q, expected) in [("サーバー", ids[0]), ("cache", ids[1])] {
        for e in [&engine, &live] {
            let h = e.search(&tok, q, &[], None, 4).0;
            assert_eq!(h.first().map(|h| h.fact_id), Some(expected));
        }
    }
}

#[test]
fn phonetic_groups_share_documents_independently_of_query_order() {
    let tok = Tok::new();
    let rows = vec![
        "キャッシュ と サーバー。".to_owned(),
        "キャッシュ を保存する。".to_owned(),
        "Independent observation.".to_owned(),
        "Another observation.".to_owned(),
    ];
    let (_, _, ids, mapped) = build(&tok, &rows);
    let (_, _, _, mut live) = build(&tok, &[]);
    for row in &rows {
        live.upsert_fact(&tok, row, "services", None, vec![], None)
            .unwrap();
    }
    for engine in [&mapped, &live] {
        let scores = |q| {
            engine
                .search(&tok, q, &[], None, 4)
                .0
                .into_iter()
                .map(|h| (h.fact_id, h.score))
                .collect::<Vec<_>>()
        };
        let forward = scores("cache server");
        assert_eq!(forward, scores("server cache"));
        assert_eq!(forward[0].0, ids[0]);
        assert_eq!(forward[0].1, scores("cache")[0].1 + scores("server")[0].1);
    }
}

#[test]
fn phonetic_aliases_count_as_one_key_and_share_coverage_in_either_order() {
    let tok = Tok::new();
    for second in ["Independent observation.", "バックアップ を保存する。"] {
        let rows = [
            "バックアップ を毎晩実行する。",
            second,
            "Red mountain.",
            "Blue sky.",
            "Green forest.",
        ]
        .map(String::from);
        let (_, _, _, mapped) = build(&tok, &rows);
        let (_, _, _, mut live) = build(&tok, &[]);
        for row in &rows {
            live.upsert_fact(&tok, row, "services", None, vec![], None)
                .unwrap();
        }
        for engine in [&mapped, &live] {
            let scores = |q| {
                engine
                    .search(&tok, q, &[], None, 5)
                    .0
                    .into_iter()
                    .map(|h| (h.fact_id, h.score))
                    .collect::<Vec<_>>()
            };
            let single = scores("backup");
            assert_eq!(
                single.len(),
                if second.starts_with("バックアップ") {
                    2
                } else {
                    1
                }
            );
            assert_eq!(scores("backup backups"), single);
            assert_eq!(scores("backups backup"), single);
            // With df=2, lowercase backup is not a key, while Backups is named.
            let named = scores("Backups");
            assert_eq!(named.len(), single.len());
            assert_eq!(scores("backup Backups"), named);
            assert_eq!(scores("Backups backup"), named);
        }
    }
}

#[test]
fn explicit_anchor_wins_beyond_first_pool_of_ties() {
    let tok = Tok::new();
    let mut rows: Vec<_> = (0..96)
        .map(|i| format!("Shared route marker{i:03}."))
        .collect();
    rows.push("Different subject.".into());
    let (_, _, ids, mapped) = build(&tok, &rows);
    let (_, _, _, mut live) = build(&tok, &[]);
    for row in &rows {
        live.upsert_fact(&tok, row, "services", None, vec![], None)
            .unwrap();
    }
    let i = (0..96).max_by_key(|&i| ids[i]).unwrap();
    let anchor = format!("marker{i:03}");
    for engine in [&mapped, &live] {
        let plain = engine.search(&tok, "route", &[], None, 1).0;
        let hits = engine
            .search(&tok, "route", std::slice::from_ref(&anchor), None, 1)
            .0;
        assert_ne!(plain[0].fact_id, ids[i]);
        assert_eq!(hits[0].fact_id, ids[i]);
        assert!(hits[0].anchor_matched);
        assert_eq!(hits[0].score, plain[0].score + 4.0);
    }
}

#[test]
fn pack_rejects_lone_generic_word_and_ubiquitous_identifier() {
    let tok = Tok::new();
    let mut rows: Vec<_> = (0..12)
        .map(|i| format!("The common_path handles case {i}."))
        .collect();
    rows.push("The common_path delivers a public good.".into());
    let (store, index, _, _) = build(&tok, &rows);
    for q in ["good", "common_path"] {
        let hits = candidates_for_query(&store, &index, &tok, q, &[], 64).0;
        assert!(!hits.is_empty());
        assert!(pack(
            &store,
            &index,
            &tok,
            &tok.encode_text(q),
            &hits,
            &PackConfig::default()
        )
        .facts
        .is_empty());
    }
}

#[test]
fn single_live_document_and_search_counters() {
    let tok = Tok::new();
    let (_, _, ids, one) = build(&tok, &["Orion.".to_owned()]);
    let (_, _, _, empty) = build(&tok, &[]);
    let q = tok.encode_text("Orion");
    let (hits, stats) = one.base().search_block_max_wand(&q, None, None, 1);
    assert_eq!(hits[0].fact_id, ids[0]);
    assert_eq!(stats.blocks_decoded, q.len());
    let (hits, stats) =
        search_multi_shard_block_max_wand(&[(one.base(), None), (empty.base(), None)], &q, None, 1);
    assert_eq!(hits[0].fact_id, ids[0]);
    assert_eq!(stats.stats.blocks_decoded, q.len());

    // A facet exclusion after a dictionary hit is neither a Bloom nor a theta prune.
    let (hits, stats) = one.search(&tok, "Orion", &[], FacetFilter::Named("missing"), 1);
    assert!(hits.is_empty());
    assert_eq!(stats.shards_evaluated, 1);
    assert_eq!(stats.shards_bloom_pruned, 0);
    assert_eq!(stats.shards_theta_pruned, 0);
}

#[test]
fn leading_query_verbs_are_optional_unless_explicitly_anchored() {
    let tok = Tok::new();
    let rows = vec![
        "Widget is defined here.".to_owned(),
        "Widget runs here.".to_owned(),
        "Widget stops here.".to_owned(),
        "Other subject.".to_owned(),
    ];
    let (_, _, _, engine) = build(&tok, &rows);
    for verb in [
        "Find", "Show", "List", "Get", "Search", "Locate", "Check", "Explain", "Describe", "Tell",
    ] {
        let q = format!("{verb} Widget test");
        assert_eq!(engine.search(&tok, &q, &[], None, 8).0.len(), 3, "{q}");
        assert!(
            engine
                .search(&tok, &q, &[verb.into()], None, 8)
                .0
                .is_empty(),
            "{q}"
        );
    }
}

fn mapped_and_live(tok: &Tok, rows: &[String]) -> (Vec<u64>, OverlayEngine, OverlayEngine) {
    let (_, _, ids, mapped) = build(tok, rows);
    let (_, _, _, mut live) = build(tok, &[]);
    for row in rows {
        live.upsert_fact(tok, row, "services", None, vec![], None)
            .unwrap();
    }
    (ids, mapped, live)
}

#[test]
fn hyphenated_identifiers_require_a_whole_match_in_one_fact() {
    let tok = Tok::new();
    let rows = [
        "Orion-42 service uses port 7771.",
        "Orion-43 service uses port 8882.",
        "Nimbus-42 service uses port 9993.",
        "Encoding UTF-8 and digest SHA-256 ship in v2-rc1.",
        "Heavy tail, real time, single pass and cross script.",
        "Nimbus-432, OtherNimbus-43 and Nimbus-43-beta are distinct.",
        "Nimbus and 43 also occur separately.",
        "Release Helix‐42 and Quill‑35.",
    ]
    .map(String::from);
    let (ids, mapped, live) = mapped_and_live(&tok, &rows);
    for engine in [&mapped, &live] {
        for (q, i) in [
            ("Nimbus-42", 2),
            (" nimbus-42 ", 2),
            ("(NIMBUS-42)", 2),
            ("UTF-8", 3),
            ("sha-256", 3),
            ("v2-rc1", 3),
            ("heavy-tail", 4),
            ("real-time", 4),
            ("single-pass", 4),
            ("cross-script", 4),
            ("helix‐42", 7),
            ("quill‑35", 7),
        ] {
            let hits = engine.search(&tok, q, &[], None, 8).0;
            assert_eq!(
                hits.iter().map(|h| h.fact_id).collect::<Vec<_>>(),
                [ids[i]],
                "{q}"
            );
        }
        for q in [
            "Nimbus-43",
            "nimbus-43 service port",
            "UTF-256",
            "SHA-8",
            "Nimbus-43 port 7771",
            "UTF-256 7771",
        ] {
            assert!(engine.search(&tok, q, &[], None, 8).0.is_empty(), "{q}");
        }
    }
}

#[test]
fn ascii_case_and_boundaries_inside_mixed_script_names() {
    let tok = Tok::new();
    let rows = [
        "東京API service uses port 3333.",
        "A capital city.",
        "東京Capital.",
        "東京API2.",
        "東京APIs.",
        "東京API_v2.",
    ]
    .map(String::from);
    let (ids, mapped, live) = mapped_and_live(&tok, &rows);
    for engine in [&mapped, &live] {
        for q in ["東京API", "東京api", "東京Api", "API", "api"] {
            let hits = engine.search(&tok, q, &[], None, 8).0;
            assert_eq!(
                hits.iter().map(|h| h.fact_id).collect::<Vec<_>>(),
                [ids[0]],
                "{q}"
            );
        }
        assert!(engine
            .search(&tok, "東京", &[], None, 8)
            .0
            .iter()
            .any(|h| h.fact_id == ids[0]));
    }
}

#[test]
fn signed_numbers_and_mixed_identifiers_require_exact_ascii_edges() {
    let tok = Tok::new();
    let rows = [
        "Offset -5.",
        "Offset +5.",
        "Offset 5.",
        "foo-5.",
        "新東京APIサービス.",
        "API東京.",
        "XAPI東京.",
    ]
    .map(String::from);
    let (ids, mapped, live) = mapped_and_live(&tok, &rows);
    for engine in [&mapped, &live] {
        for (q, expected) in [("-5", 0), ("foo-5", 3), ("東京API", 4), ("API東京", 5)] {
            let hits = engine.search(&tok, q, &[], None, 8).0;
            assert_eq!(
                hits.iter().map(|h| h.fact_id).collect::<Vec<_>>(),
                [ids[expected]],
                "{q}"
            );
        }
    }
}

#[test]
fn runtime_phonetic_weight_controls_live_and_mapped_votes() {
    // The runtime override is process-wide. Keep it out of other test threads.
    if std::env::var_os("BABELEA_TEST_PHONETIC_CHILD").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "lexical::runtime_phonetic_weight_controls_live_and_mapped_votes",
            ])
            .env("BABELEA_TEST_PHONETIC_CHILD", "1")
            .env_remove("BABELEA_PHONETIC_WEIGHT")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let tok = Tok::new();
    let rows = [
        "バックアップ を毎晩実行する。",
        "Blue sky.",
        "Green forest.",
        "Red mountain.",
    ]
    .map(String::from);
    let (ids, mapped, live) = mapped_and_live(&tok, &rows);
    for weight in [None, Some(0.0), Some(0.25), Some(1.0), Some(2.0)] {
        if let Some(w) = weight {
            babelea::reasoning::set_runtime_phonetic_weight(w);
        }
        for engine in [&mapped, &live] {
            for query in ["backup", "backup backups"] {
                let hits = engine.search(&tok, query, &[], None, 1).0;
                if weight == Some(0.0) {
                    assert!(hits.is_empty());
                } else {
                    assert_eq!(hits[0].fact_id, ids[0]);
                    assert_eq!(hits[0].score, 4.0 * weight.unwrap_or(0.75));
                }
            }
        }
    }
}
