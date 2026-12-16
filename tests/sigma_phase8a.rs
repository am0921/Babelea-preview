//! Babelea Σ — Phase 8A Integration Test Suite (Parent Epic #7: Sub-Issues #33, #34, #35).

use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions, Tombstone};
use babelea::fact::{fact_id_for, FactId, TokenBlock, TokenId};
use babelea::federated::epistemic_diff::{
    diff_bpacks, diff_bpacks_with_tokenizer, EpistemicDiffEngine, EpistemicSidecarMap,
    FactEpistemicSidecar, RetractionKind, ShiftKind, TrustTier, TypedEpistemicRecord,
};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::store::Store;
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Counting wrapper around any [`Tokenizer`] verifying minimal BPE decode / zero BPE re-encode invariants.
struct CountingTokenizer<'a, T: Tokenizer> {
    inner: &'a T,
    encode_fact_calls: AtomicUsize,
    encode_text_calls: AtomicUsize,
    decode_calls: AtomicUsize,
}

impl<'a, T: Tokenizer> CountingTokenizer<'a, T> {
    fn new(inner: &'a T) -> Self {
        Self {
            inner,
            encode_fact_calls: AtomicUsize::new(0),
            encode_text_calls: AtomicUsize::new(0),
            decode_calls: AtomicUsize::new(0),
        }
    }

    fn total_encodes(&self) -> usize {
        self.encode_fact_calls.load(Ordering::SeqCst)
            + self.encode_text_calls.load(Ordering::SeqCst)
    }

    fn total_decodes(&self) -> usize {
        self.decode_calls.load(Ordering::SeqCst)
    }
}

impl<T: Tokenizer> Tokenizer for CountingTokenizer<'_, T> {
    fn id(&self) -> &str {
        self.inner.id()
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        self.encode_fact_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.encode_fact(text)
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        self.encode_text_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.encode_text(text)
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        self.decode_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.decode(tokens)
    }

    fn delimiter(&self) -> TokenId {
        self.inner.delimiter()
    }
}

fn compile_snapshot(
    tok: &O200kTokenizer,
    pack_name: &str,
    day: i64,
    items: &[(&str, Option<&str>)],
) -> Bpack {
    let mut store = Store::new();
    let mut index = Index::new();
    let raws: Vec<RawFact> = items
        .iter()
        .map(|(stmt, title)| RawFact {
            statement: (*stmt).to_string(),
            source_span: (0, stmt.len()),
            aliases: Vec::new(),
            title: title.map(str::to_string),
        })
        .collect();
    ingest_raw_facts(&mut store, &mut index, tok, &raws, pack_name, day);
    let bytes = compile_to_bytes(&store, &index, tok, &BuildOptions::default());
    Bpack::from_bytes(bytes).expect("valid .bpack v2")
}

fn find_dense_id_by_fact_id(pack: &Bpack, target: FactId) -> Option<u32> {
    (0..pack.num_facts()).find(|&d| pack.fact_meta_v2(d).is_some_and(|m| m.fact_id_hash == target))
}

#[test]
fn issue_33_streaming_diff_classifies_all_five_epistemic_categories_with_minimal_bpe_decodes() {
    let tok = O200kTokenizer::new();

    // Build 60 unchanged background facts + 1 fact to tombstone + 1 fact to shift (14.82 MPa -> 12.0 MPa)
    // + 1 fact that stays live and receives trust promotion (L0 -> L1).
    let mut old_items: Vec<(String, Option<String>)> = (0..60)
        .map(|k| {
            (
                format!("Background invariant subsystem_{k:03} operates nominally in rack_{k:03}."),
                None,
            )
        })
        .collect();
    let retract_stmt = "Legacy valve_bypass_09 is manually latched open.";
    let old_pressure_stmt = "Main manifold relief threshold is 14.82 MPa.";
    let promoted_stmt = "Primary bus frequency target is 400 Hz.";
    old_items.push((retract_stmt.to_string(), None));
    old_items.push((
        old_pressure_stmt.to_string(),
        Some("spec/manifold_relief".to_string()),
    ));
    old_items.push((promoted_stmt.to_string(), None));

    let old_refs: Vec<(&str, Option<&str>)> = old_items
        .iter()
        .map(|(s, t)| (s.as_str(), t.as_deref()))
        .collect();
    let old_pack = compile_snapshot(&tok, "eng_v1", 20500, &old_refs);

    // New snapshot: keeps all 60 unchanged facts + keeps `retract_stmt` physically present but tombstoned
    // + replaces `14.82 MPa` with `12.0 MPa` + keeps `promoted_stmt` + adds 1 clean fact + adds 2 MUC conflicting facts.
    let mut new_items: Vec<(String, Option<String>)> = (0..60)
        .map(|k| {
            (
                format!("Background invariant subsystem_{k:03} operates nominally in rack_{k:03}."),
                None,
            )
        })
        .collect();
    let new_pressure_stmt = "Main manifold relief threshold is 12.0 MPa.";
    let added_clean_stmt = "Auxiliary cryo pump stage_3 engages below 77 K.";
    let muc_a_stmt = "Chamber-7 purge interlock is not enabled.";
    let muc_b_stmt = "Chamber-7 purge interlock is enabled.";

    new_items.push((retract_stmt.to_string(), None));
    new_items.push((
        new_pressure_stmt.to_string(),
        Some("spec/manifold_relief".to_string()),
    ));
    new_items.push((promoted_stmt.to_string(), None));
    new_items.push((added_clean_stmt.to_string(), None));
    new_items.push((muc_a_stmt.to_string(), None));
    new_items.push((muc_b_stmt.to_string(), None));

    let new_refs: Vec<(&str, Option<&str>)> = new_items
        .iter()
        .map(|(s, t)| (s.as_str(), t.as_deref()))
        .collect();
    let new_pack = compile_snapshot(&tok, "eng_v1", 20501, &new_refs);

    // Tombstone `retract_stmt` in `new_tomb`.
    let retract_id =
        babelea::fact::fact_id_for_source(&tok.encode_fact(retract_stmt), "eng_v1", None);
    let retract_dense = find_dense_id_by_fact_id(&new_pack, retract_id)
        .or_else(|| {
            let plain_id = fact_id_for(&tok.encode_fact(retract_stmt));
            find_dense_id_by_fact_id(&new_pack, plain_id)
        })
        .expect("retract_stmt present in new_pack");
    let mut new_tomb = Tombstone::new(new_pack.num_facts());
    new_tomb.mark_dead(retract_dense);

    // Attach trust promotion sidecar on `promoted_stmt` (`L0` 1-domain -> `L1` 2-domain bloom).
    let promoted_id = (0..old_pack.num_facts())
        .find_map(|d| {
            let toks = old_pack.fact_tokens(d);
            (toks == tok.encode_text(promoted_stmt))
                .then(|| old_pack.fact_meta_v2(d).unwrap().fact_id_hash)
        })
        .expect("promoted_stmt id");

    let mut old_sc = EpistemicSidecarMap::new();
    old_sc.insert(
        promoted_id,
        FactEpistemicSidecar {
            trust_tier: TrustTier::L0,
            origin_domain_bloom: 0b0001,
            ..Default::default()
        },
    );
    let mut new_sc = EpistemicSidecarMap::new();
    new_sc.insert(
        promoted_id,
        FactEpistemicSidecar {
            trust_tier: TrustTier::L0,
            origin_domain_bloom: 0b0011, // popcnt == 2 -> auto-promotes L0 -> L1
            ..Default::default()
        },
    );

    let counting = CountingTokenizer::new(&tok);
    let engine = EpistemicDiffEngine::with_sidecars(Some(&old_sc), Some(&new_sc));
    let report = engine.diff_bpacks_with_tokenizer(
        &old_pack,
        None,
        &new_pack,
        Some(&new_tomb),
        Some(&counting),
    );

    // Zero BPE re-encodes, and ONLY changed items decoded (60 unchanged items incur 0 decodes!).
    assert_eq!(counting.total_encodes(), 0, "diff must perform 0 BPE encodes");
    assert_eq!(report.stats.unchanged_live_facts, 61);
    assert_eq!(counting.total_decodes(), report.stats.bpe_decodes_performed);
    assert!(
        counting.total_decodes() <= 8,
        "expected minimal decodes on changed items only, got {}",
        counting.total_decodes()
    );

    // (1) AddedFacts: `added_clean_stmt` + 2 MUC conflicting newly added facts = 3
    assert_eq!(report.added_facts.len(), 3);
    assert!(report
        .added_facts
        .iter()
        .any(|a| a.decoded_text.as_deref() == Some(added_clean_stmt)));

    // (2) RetractedFacts: `retract_stmt` tombstoned
    assert_eq!(report.retracted_facts.len(), 1);
    assert_eq!(report.retracted_facts[0].reason, RetractionKind::Tombstoned);
    assert_eq!(
        report.retracted_facts[0].decoded_text.as_deref(),
        Some(retract_stmt)
    );

    // (3) ValueAndTemporalShifts: `14.82 MPa -> 12.0 MPa`
    assert_eq!(report.value_and_temporal_shifts.len(), 1);
    let shift = &report.value_and_temporal_shifts[0];
    assert_eq!(shift.shift_kind, ShiftKind::NumericValue);
    assert_eq!(shift.delta_summary(), "14.82 MPa -> 12.0 MPa");

    // (4) TrustPromotions: `L0 -> L1`
    assert_eq!(report.trust_promotions.len(), 1);
    assert_eq!(report.trust_promotions[0].old_tier, TrustTier::L0);
    assert_eq!(report.trust_promotions[0].new_tier, TrustTier::L1);

    // (5) ContradictionCandidates: `Chamber-7 purge interlock is not enabled` vs `... is enabled`
    assert_eq!(report.contradiction_candidates.len(), 1);

    // Verify deterministic Markdown and JSON outputs.
    let md1 = report.to_markdown();
    let md2 = report.to_markdown();
    assert_eq!(md1, md2);
    assert!(md1.contains("14.82 MPa -> 12.0 MPa"));
    assert!(md1.contains("L0 -> L1"));
    assert!(md1.contains("negation_polarity_conflict"));

    let js1 = report.to_json();
    let js2 = report.to_json();
    assert_eq!(js1, js2);
    assert!(js1.contains("\"bpe_decodes_performed\":"));
    assert!(js1.contains("\"14.82 MPa -> 12.0 MPa\""));
}

#[test]
fn issue_33_zero_tokenizer_binary_diff_and_surviving_peer_muc_probe_decode_zero_unchanged_facts() {
    let tok = O200kTokenizer::new();
    let old_pack = compile_snapshot(
        &tok,
        "bin",
        20000,
        &[
            ("Reactor vessel jacket pressure limit is 14.82 MPa.", None),
            ("Invariant baseline fact alpha remains unchanged.", None),
        ],
    );
    let new_pack = compile_snapshot(
        &tok,
        "bin",
        20001,
        &[
            ("Reactor vessel jacket pressure limit is 12.0 MPa.", None),
            ("Invariant baseline fact alpha remains unchanged.", None),
        ],
    );

    // 1. Pure binary `diff_bpacks` (no Tokenizer!) detects shift with 0 BPE decodes.
    let bin_report = diff_bpacks(&old_pack, None, &new_pack, None);
    assert_eq!(bin_report.stats.bpe_decodes_performed, 0);
    assert_eq!(bin_report.stats.unchanged_live_facts, 1);
    assert_eq!(bin_report.value_and_temporal_shifts.len(), 1);

    // 2. `diff_bpacks_with_tokenizer` convenience helper decodes only the 2 shifted items.
    let counting_shift = CountingTokenizer::new(&tok);
    let tok_report = diff_bpacks_with_tokenizer(&old_pack, None, &new_pack, None, &counting_shift);
    assert_eq!(counting_shift.total_decodes(), 2);
    assert_eq!(
        tok_report.value_and_temporal_shifts[0].delta_summary(),
        "14.82 MPa -> 12.0 MPa"
    );

    // 3. Surviving-peer contradiction probe: `14.82 MPa` stays live AND `12.0 MPa` is added alongside it
    // (using distinct titles so ingest doesn't auto-supersede one). Unchanged surviving facts still incur 0 BPE decodes!
    let base_coexist = compile_snapshot(
        &tok,
        "coex",
        20000,
        &[(
            "Turbine casing thermal ceiling is 14.82 MPa.",
            Some("manual_rev_a"),
        )],
    );
    let next_coexist = compile_snapshot(
        &tok,
        "coex",
        20001,
        &[
            (
                "Turbine casing thermal ceiling is 14.82 MPa.",
                Some("manual_rev_a"),
            ),
            (
                "Turbine casing thermal ceiling is 12.0 MPa.",
                Some("manual_rev_b"),
            ),
        ],
    );
    let counting_muc = CountingTokenizer::new(&tok);
    let muc_report =
        diff_bpacks_with_tokenizer(&base_coexist, None, &next_coexist, None, &counting_muc);
    assert_eq!(muc_report.stats.unchanged_live_facts, 1);
    assert_eq!(
        counting_muc.total_decodes(),
        1,
        "only the 1 newly added fact should be decoded; surviving peer stays at 0 decodes!"
    );
    assert_eq!(muc_report.contradiction_candidates.len(), 1);

    // 4. Typed-record streaming diff: verify temporal shift (`valid_from_day..valid_to_day`) on same FactId
    // across 20,000 records with 0 decodes on 19,999 unchanged items.
    let mut r_old = Vec::with_capacity(20_000);
    let mut r_new = Vec::with_capacity(20_000);
    for id in 1..=20_000u64 {
        let mut rec_o = TypedEpistemicRecord::new_live(id, id as u32, vec![10, 20, id as u32]);
        rec_o.valid_from_day = Some(20_000);
        rec_o.valid_to_day = Some(20_100);

        let mut rec_n = rec_o.clone();
        if id == 7777 {
            rec_n.valid_to_day = Some(20_365);
        }
        r_old.push(rec_o);
        r_new.push(rec_n);
    }

    let counting = CountingTokenizer::new(&tok);
    let typed_rep =
        EpistemicDiffEngine::new().diff_typed_records(&r_old, &r_new, Some(&counting));
    assert_eq!(typed_rep.stats.unchanged_live_facts, 19_999);
    assert_eq!(typed_rep.value_and_temporal_shifts.len(), 1);
    assert_eq!(
        typed_rep.value_and_temporal_shifts[0].shift_kind,
        ShiftKind::TemporalValidity
    );
    assert!(counting.total_decodes() <= 1);
}
