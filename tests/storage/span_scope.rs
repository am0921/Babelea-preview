use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{Bpack, BuildOptions};
use babelea::index::Index;
use babelea::ingest::ingest;
use babelea::store::Store;
use babelea::tokenizer::O200kTokenizer;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "babelea_sigma_5a_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn issue_12_tag_span_scope_16b_multilingual_guards_and_kway_merge_compat() {
    use babelea::atomize::span_scope::{
        decode_scope_record_at, decode_scope_section, encode_scope_section,
        extract_span_scopes_batch, remap_raw_scope_sections_for_merge,
        remap_scope_records_for_merge, SpanScopeRecord, MAX_GUARD_SPAN_BYTES, SCOPE_CONDITIONAL,
        SCOPE_DEPRECATED, SCOPE_NEGATED, SCOPE_TEMPORAL_BOUND, TAG_SPAN_SCOPE,
    };

    assert_eq!(TAG_SPAN_SCOPE, 15);
    assert_eq!(std::mem::size_of::<SpanScopeRecord>(), 16);

    let doc = concat!(
        "## Reactor-7 Thermal Interlock Policy\n",
        "Unless emergency maintenance override is engaged prior to 2027-01, operators must never bypass sensor T-409.\n",
        "### 日本語運用規定\n",
        "ただし緊急冷却モードを除く通常運転時は2026年以前のプロトコルを使用してはならない。\n",
        "Legacy v1 telemetry frames are deprecated except when replaying historical archives."
    );

    let s0_start = doc.find("Unless emergency").unwrap();
    let s0_end = doc[s0_start..].find('\n').unwrap() + s0_start;
    let s1_start = doc.find("ただし緊急").unwrap();
    let s1_end = doc[s1_start..].find('\n').unwrap() + s1_start;
    let s2_start = doc.find("Legacy v1").unwrap();
    let s2_end = doc.len();

    let spans = [(s0_start, s0_end), (s1_start, s1_end), (s2_start, s2_end)];
    let records = extract_span_scopes_batch(doc, &spans, None);
    assert_eq!(records.len(), 3);

    // Record 0: EN conditional + temporal + negated under "Reactor-7 Thermal Interlock Policy".
    let r0 = records[0];
    assert_ne!(r0.scope_flags & SCOPE_CONDITIONAL, 0);
    assert_ne!(r0.scope_flags & SCOPE_TEMPORAL_BOUND, 0);
    assert_ne!(r0.scope_flags & SCOPE_NEGATED, 0);
    let h0 = r0.heading_span(s0_start).unwrap();
    assert_eq!(&doc[h0.0..h0.1], "Reactor-7 Thermal Interlock Policy");
    let g0 = r0.guard_span(spans[0]).unwrap();
    assert!(doc.is_char_boundary(g0.0) && doc.is_char_boundary(g0.1));
    assert!(!doc[g0.0..g0.1].is_empty());
    assert!(
        g0.1 - g0.0 <= MAX_GUARD_SPAN_BYTES,
        "guard span exceeded 96B: {}",
        g0.1 - g0.0
    );

    // Record 1: JA conditional (`ただし`, `除く`) + temporal (`以前`) + negated (`してはならない`) under "日本語運用規定".
    // Because `"ただし"` (byte 0) through `"してはならない"` (byte 118) spans 118B > 96B in one unpunctuated
    // clause, `guard_span` MUST return `None` (never violating the <= 96B contract) while signaling
    // `requires_full_span_guard_fallback()` and preserving all mandatory scope_flags!
    let r1 = records[1];
    assert_ne!(r1.scope_flags & SCOPE_CONDITIONAL, 0);
    assert_ne!(r1.scope_flags & SCOPE_TEMPORAL_BOUND, 0);
    assert_ne!(r1.scope_flags & SCOPE_NEGATED, 0);
    let h1 = r1.heading_span(s1_start).unwrap();
    assert_eq!(&doc[h1.0..h1.1], "日本語運用規定");
    assert_eq!(r1.guard_span(spans[1]), None);
    assert!(r1.requires_full_span_guard_fallback());
    let fb1 = r1.effective_guard_or_full_span(spans[1]).unwrap();
    assert_eq!(fb1, spans[1]);
    assert!(doc.is_char_boundary(fb1.0) && doc.is_char_boundary(fb1.1));

    // Record 2: Deprecated + conditional (`except when`).
    let r2 = records[2];
    assert_ne!(r2.scope_flags & SCOPE_DEPRECATED, 0);
    assert_ne!(r2.scope_flags & SCOPE_CONDITIONAL, 0);

    // Legacy v1/v2 backward compatibility: empty TAG_SPAN_SCOPE slice decodes cleanly.
    assert!(decode_scope_section(&[]).unwrap().is_empty());
    assert_eq!(decode_scope_record_at(&[], 0), None);

    // K-way merge permutation across Shard 0 (has TAG_SPAN_SCOPE) and Shard 1 (legacy v2 without TAG_SPAN_SCOPE):
    let shard0_bytes = encode_scope_section(&records);
    let shard1_bytes: &[u8] = &[];
    let merge_plan = [
        (0usize, 2u32),
        (1usize, 0u32),
        (0usize, 0u32),
        (0usize, 1u32),
    ];

    let remapped_structs = remap_scope_records_for_merge(&[&records, &[]], &merge_plan);
    let remapped_raw =
        remap_raw_scope_sections_for_merge(&[&shard0_bytes, shard1_bytes], &merge_plan);
    assert_eq!(encode_scope_section(&remapped_structs), remapped_raw);
    assert_eq!(
        remapped_structs,
        vec![r2, SpanScopeRecord::default(), r0, r1]
    );
}

#[test]
fn issue_12_bpack_write_open_and_merge_persists_and_remaps_tag_span_scope() {
    use babelea::atomize::span_scope::{
        SpanScopeRecord, MAX_GUARD_SPAN_BYTES, SCOPE_CONDITIONAL, SCOPE_DEPRECATED, SCOPE_NEGATED,
        SCOPE_TEMPORAL_BOUND, SPAN_SCOPE_RECORD_BYTES,
    };
    use babelea::bpack::{
        merge_bpacks, write_bpack, write_bpack_v1, write_bpack_with_source, BpackView, Tombstone,
    };

    let tok = O200kTokenizer::new();
    let doc_a = concat!(
        "## Reactor-7 Thermal Interlock Policy\n",
        "Unless emergency maintenance override is engaged prior to 2027-01, operators must never bypass sensor T-409.\n",
        "Legacy v1 telemetry frames are deprecated except when replaying historical archives."
    );

    let mut store_a = Store::new();
    let mut index_a = Index::new();
    ingest(
        &mut store_a,
        &mut index_a,
        &SentenceAtomizer,
        &tok,
        doc_a,
        "pack-a",
        20_810,
    );

    let tmp = TempDir::new("issue12_bpack_tag15");
    let p_export = tmp.0.join("export_v2.bpack");
    let p_with_src = tmp.0.join("with_src_v2.bpack");
    let p_v1 = tmp.0.join("legacy_v1.bpack");
    let p_merged = tmp.0.join("merged_v2.bpack");

    // 1. Standard `write_bpack` (`babelea export` path) writes TAG_SPAN_SCOPE (tag 15) automatically.
    write_bpack(
        &p_export,
        &store_a,
        &index_a,
        &tok,
        &BuildOptions::default(),
    )
    .unwrap();
    write_bpack_with_source(
        &p_with_src,
        &store_a,
        &index_a,
        &tok,
        &BuildOptions::default(),
        doc_a,
    )
    .unwrap();

    // Sanity check the best of five opens under shared CI load. The fallback
    // reads the file synchronously instead of mapping it.
    let limit_us = if cfg!(all(unix, target_pointer_width = "64")) {
        500
    } else {
        5_000
    };
    let mut best_open_us = u128::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        let opened = BpackView::open(&p_export).unwrap();
        let us = t0.elapsed().as_micros();
        assert!(opened.has_span_scope());
        if us < best_open_us {
            best_open_us = us;
        }
    }
    assert!(
        best_open_us < limit_us,
        "expected BpackView open below {limit_us} us, got {best_open_us} us"
    );

    let pack_export = Bpack::open(&p_export).unwrap();
    let pack_src = Bpack::open(&p_with_src).unwrap();
    pack_export.verify_integrity().unwrap();
    pack_src.verify_integrity().unwrap();
    assert!(pack_export.has_span_scope());
    assert_eq!(
        pack_export.raw_span_scope_slice().len(),
        pack_export.num_facts() as usize * SPAN_SCOPE_RECORD_BYTES
    );

    // Find the conditional/negated interlock fact and verify both `write_bpack` and `write_bpack_with_source`
    // persisted its parent heading + <= 96B guard span + scope flags in TAG_SPAN_SCOPE.
    let mut interlock_dense = None;
    let mut deprec_dense = None;
    for d in 0..pack_export.num_facts() {
        let excerpt = pack_export.verbatim_excerpt(d, doc_a).unwrap();
        let rec_exp = pack_export.fact_span_scope(d).unwrap();
        let rec_src = pack_src.fact_span_scope(d).unwrap();
        assert_eq!(rec_exp, rec_src);
        if let Some(g) = rec_exp.guard_span(pack_export.fact_span(d).unwrap()) {
            assert!(g.1 - g.0 <= MAX_GUARD_SPAN_BYTES);
        }
        if excerpt.starts_with("Unless emergency") {
            interlock_dense = Some((d, rec_exp));
            assert_ne!(
                rec_exp.scope_flags & (SCOPE_CONDITIONAL | SCOPE_TEMPORAL_BOUND | SCOPE_NEGATED),
                0
            );
            let f_span = pack_export.fact_span(d).unwrap();
            let h_span = rec_exp.heading_span(f_span.0).unwrap();
            assert_eq!(
                &doc_a[h_span.0..h_span.1],
                "Reactor-7 Thermal Interlock Policy"
            );
        } else if excerpt.starts_with("Legacy v1") {
            deprec_dense = Some((d, rec_exp));
            assert_ne!(
                rec_exp.scope_flags & (SCOPE_DEPRECATED | SCOPE_CONDITIONAL),
                0
            );
        }
    }
    let (interlock_d, interlock_rec) = interlock_dense.expect("interlock fact present");
    let (deprec_d, _deprec_rec) = deprec_dense.expect("deprecated fact present");

    // 2. Legacy v1 shard lacks TAG_SPAN_SCOPE; merging (v1 + tombstoned v2) must remap surviving
    // TAG_SPAN_SCOPE records accurately and fill SpanScopeRecord::default() for the legacy v1 fact.
    let mut store_v1 = Store::new();
    let mut index_v1 = Index::new();
    ingest(
        &mut store_v1,
        &mut index_v1,
        &SentenceAtomizer,
        &tok,
        "Plain baseline coolant flow settles at 120 L/min.",
        "pack-legacy-v1",
        20_811,
    );
    write_bpack_v1(&p_v1, &store_v1, &index_v1, &tok, &BuildOptions::default()).unwrap();
    let pack_v1 = Bpack::open(&p_v1).unwrap();
    assert!(!pack_v1.has_span_scope());
    assert_eq!(pack_v1.fact_span_scope(0), None);
    assert_eq!(
        pack_v1.fact_span_scope_or_default(0),
        SpanScopeRecord::default()
    );

    let mut tomb_a = Tombstone::new(pack_export.num_facts());
    tomb_a.mark_dead(deprec_d);

    merge_bpacks(
        &[(&pack_v1, None), (&pack_export, Some(&tomb_a))],
        &p_merged,
        &BuildOptions::default(),
    )
    .unwrap();

    let merged = Bpack::open(&p_merged).unwrap();
    merged.verify_integrity().unwrap();
    assert!(merged.has_span_scope());
    assert_eq!(
        merged.raw_span_scope_slice().len(),
        merged.num_facts() as usize * SPAN_SCOPE_RECORD_BYTES
    );
    assert_eq!(
        merged.num_facts(),
        pack_v1.num_facts() + pack_export.num_facts() - 1
    );

    let interlock_fact_id = pack_export.fact_meta_v2(interlock_d).unwrap().fact_id_hash;
    let v1_fact_id = pack_v1.fact_meta_v2(0).unwrap().fact_id_hash;
    let mut saw_interlock = false;
    let mut saw_v1 = false;
    for md in 0..merged.num_facts() {
        let fh = merged.fact_meta_v2(md).unwrap().fact_id_hash;
        let m_rec = merged.fact_span_scope(md).unwrap();
        if fh == interlock_fact_id {
            assert_eq!(m_rec, interlock_rec);
            saw_interlock = true;
        } else if fh == v1_fact_id {
            assert_eq!(m_rec, SpanScopeRecord::default());
            saw_v1 = true;
        }
    }
    assert!(saw_interlock && saw_v1);
}
