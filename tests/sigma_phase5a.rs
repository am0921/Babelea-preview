//! Integration tests for Babelea Σ Phase 5A (Parent Epic #1: Sub-Issues #10..#13).

use babelea::atomize::bfmi::{
    crc64_ecma, BfmiError, BfmiIndex, BFMI_HEADER_LEN, BFMI_MAGIC, DEFAULT_ISA_SAMPLE_RATE,
    DEFAULT_SA_SAMPLE_RATE,
};
use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{write_bpack, Bpack, BsrcStore, BuildOptions};
use babelea::fact::fnv1a;
use babelea::index::Index;
use babelea::ingest::{ingest, Atomizer};
use babelea::store::Store;
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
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
fn issue_10_bfmi_mmap_roundtrip_cross_bpe_recall_and_isa_reconstruction() {
    let tok = O200kTokenizer::new();
    // Standard non-reflected CRC-64/ECMA-182 known test vector check.
    assert_eq!(crc64_ecma(b"123456789"), 0x6C40_DF5F_0B49_7347);

    // Includes BPE-boundary-straddling substrings (`ERR_0x7F3A_TIMEOUT`, CamelCase,
    // Japanese compound nouns, chemical formulas, and embedded version literals).
    let corpus = concat!(
        "Reactor-7 coolant valve telemetry raised ERR_0x7F3A_TIMEOUT during startup. ",
        "次世代非同期ランタイムはゼロコピーmmap検索でBPE境界横断クエリを高速解決する。",
        "Cathode synthesis combines LiFePO4 nanocrystals with C6H12O6 carbon precursor. ",
        "Sub-module WatchdogTimerV2 retries ERR_0x7F3A_TIMEOUT up to 3 times before trip."
    );

    let raw_facts = SentenceAtomizer.atomize(corpus);
    assert_eq!(raw_facts.len(), 4);

    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        corpus,
        "phase5a-pack",
        20_800,
    );

    let tmp = TempDir::new("issue10_mmap");
    let bpack_path = tmp.0.join("shard.bpack");
    let bsrc_path = tmp.0.join("shard.bsrc");
    let bfmi_path = tmp.0.join("shard.bfmi");

    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    BsrcStore::write(&bsrc_path, corpus).unwrap();

    let pack = Bpack::open(&bpack_path).unwrap();
    let bsrc = BsrcStore::open(&bsrc_path).unwrap();
    let spans: Vec<(usize, usize)> = (0..pack.num_facts())
        .map(|d| pack.fact_span(d).unwrap_or((0, 0)))
        .collect();

    let written = BfmiIndex::write_to_path(&bfmi_path, bsrc.as_str(), &spans).unwrap();
    assert!(written > BFMI_HEADER_LEN);

    // Verify on-disk .bfmi header & payload CRCs against independent bitwise ECMA-182 calculation.
    let raw_bfmi_bytes = std::fs::read(&bfmi_path).unwrap();
    let bitwise_ecma182 = |data: &[u8]| -> u64 {
        let mut crc = 0u64;
        for &b in data {
            crc ^= (b as u64) << 56;
            for _ in 0..8 {
                if (crc & (1u64 << 63)) != 0 {
                    crc = (crc << 1) ^ 0x42F0_E1EB_A9EA_3693;
                } else {
                    crc <<= 1;
                }
            }
        }
        crc
    };
    let disk_pay_crc = u64::from_le_bytes(raw_bfmi_bytes[48..56].try_into().unwrap());
    let disk_hdr_crc = u64::from_le_bytes(raw_bfmi_bytes[56..64].try_into().unwrap());
    assert_eq!(disk_pay_crc, bitwise_ecma182(&raw_bfmi_bytes[64..]));
    assert_eq!(disk_hdr_crc, bitwise_ecma182(&raw_bfmi_bytes[0..56]));

    let bfmi = BfmiIndex::open(&bfmi_path).unwrap();
    assert_eq!(bfmi.header().magic, BFMI_MAGIC);
    assert_eq!(bfmi.header().sa_sample_rate, DEFAULT_SA_SAMPLE_RATE);
    assert_eq!(bfmi.header().isa_sample_rate, DEFAULT_ISA_SAMPLE_RATE);
    assert_eq!(bfmi.bsrc_text_len(), corpus.len() as u64);
    assert_eq!(bfmi.bsrc_fnv1a(), fnv1a(corpus.as_bytes()));
    assert!(bfmi.verify_bsrc(&bsrc).is_ok());

    // BPE-straddling substring queries achieve 100% exact count + locate + dense_id recall.
    let probes = [
        "0x7F3A_TIME",
        "ゼロコピーmmap検索",
        "FePO4 nanocrystals with C6H12",
        "chdogTimerV2",
        "ERR_0x7F3A_TIMEOUT",
    ];
    for probe in probes {
        let expected_positions: Vec<usize> =
            corpus.match_indices(probe).map(|(pos, _)| pos).collect();
        assert!(!expected_positions.is_empty(), "probe missing: {probe}");
        assert_eq!(bfmi.count(probe.as_bytes()), expected_positions.len());
        assert_eq!(bfmi.locate(probe.as_bytes(), 64), expected_positions);

        let dense_ids_fast = bfmi.locate_fact_dense_ids(probe, 16);
        let dense_ids = bfmi.locate_fact_dense_ids_in_bsrc(&bsrc, probe, 16).unwrap();
        assert_eq!(dense_ids_fast, dense_ids);

        let mut expected_dense: Vec<u32> = Vec::new();
        for pos in &expected_positions {
            for (d, &(s, e)) in spans.iter().enumerate() {
                if s <= *pos && *pos + probe.len() <= e && !expected_dense.contains(&(d as u32)) {
                    expected_dense.push(d as u32);
                }
            }
        }
        let mut got_sorted = dense_ids.clone();
        got_sorted.sort_unstable();
        expected_dense.sort_unstable();
        assert_eq!(got_sorted, expected_dense, "dense_id mismatch for {probe}");
    }

    // Verify sampled ISA reconstructs arbitrary UTF-8 ranges across 64-byte ISA sample boundaries.
    let reconstructed = bfmi.reconstruct_slice(0, corpus.len()).unwrap();
    assert_eq!(reconstructed, corpus.as_bytes());
}

#[test]
fn issue_10_bfmi_intra_fact_repetition_never_starves_distinct_fact_hits() {
    // Fact 0 repeats `"timeout at "` 24 times (`"timeout at ..."` sorts lexicographically BEFORE
    // `"timeout while ..."` in Fact 1, occupying the first 24 rows of the `"timeout"` BWT interval).
    let fact0 = format!("{}final.", "timeout at ".repeat(24));
    let fact1 = "Secondary node hit timeout while draining connections.";
    let corpus = format!("{fact0} {fact1}");
    let spans = [(0, fact0.len()), (fact0.len() + 1, corpus.len())];

    let tmp = TempDir::new("issue10_rep");
    let bsrc_path = tmp.0.join("rep.bsrc");
    BsrcStore::write(&bsrc_path, &corpus).unwrap();
    let bsrc = BsrcStore::open(&bsrc_path).unwrap();

    let bfmi = BfmiIndex::from_bytes(BfmiIndex::compile_to_bytes(&corpus, &spans)).unwrap();
    assert_eq!(bfmi.count(b"timeout"), 25);

    // Requesting `max_hits = 2` distinct facts must return BOTH Fact 0 and Fact 1!
    let mut fast_hits = bfmi.locate_fact_dense_ids("timeout", 2);
    let mut verified_hits = bfmi
        .locate_fact_dense_ids_in_bsrc(&bsrc, "timeout", 2)
        .unwrap();
    assert_eq!(fast_hits, verified_hits);
    fast_hits.sort_unstable();
    verified_hits.sort_unstable();
    assert_eq!(fast_hits, vec![0, 1]);

    // Meanwhile `locate_interval_dense_ids` preserves its explicit `max_row_probes` cap.
    let (sp, ep) = bfmi.search_interval(b"timeout");
    assert_eq!(ep - sp, 25);
    let capped_4_rows = bfmi.locate_interval_dense_ids(sp, ep, "timeout".len(), 4);
    assert_eq!(capped_4_rows, vec![0]);
    let full_25_rows = bfmi.locate_interval_dense_ids(sp, ep, "timeout".len(), 25);
    assert_eq!(full_25_rows, vec![0, 1]);
}

#[test]
fn issue_10_bfmi_detects_bsrc_fnv1a_mismatch_and_allows_wand_fallback() {
    let tok = O200kTokenizer::new();
    let v1_source = "Primary database endpoint db-prod-01 listens on port 5432.";
    let v2_source = concat!(
        "Primary database endpoint db-prod-02 listens on port 6432. ",
        "Secondary cache node redis-01 listens on port 6379."
    );

    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        v2_source,
        "db-pack",
        20_801,
    );

    let tmp = TempDir::new("issue10_mismatch");
    let bpack_path = tmp.0.join("db.bpack");
    let bsrc_path = tmp.0.join("db.bsrc");

    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    BsrcStore::write(&bsrc_path, v2_source).unwrap();

    // Stale .bfmi compiled from v1_source paired with updated v2 .bsrc/.bpack:
    let stale_bfmi = BfmiIndex::from_bytes(BfmiIndex::compile_to_bytes(
        v1_source,
        &[(0, v1_source.len())],
    ))
    .unwrap();
    let live_bsrc = BsrcStore::open(&bsrc_path).unwrap();
    let live_pack = Bpack::open(&bpack_path).unwrap();

    let err = stale_bfmi
        .locate_fact_dense_ids_in_bsrc(&live_bsrc, "db-prod", 8)
        .expect_err("must detect stale .bfmi vs updated .bsrc");
    assert!(matches!(err, BfmiError::BsrcGenerationMismatch { .. }));

    // Graceful fallback to token-space Block-Max WAND succeeds without panic.
    let q_tokens = tok.encode_text("Primary database endpoint port 6432");
    let (wand_hits, _) = live_pack.search_block_max_wand(&q_tokens, None, None, 4);
    assert!(!wand_hits.is_empty());
    let top_excerpt = live_pack
        .verbatim_excerpt(wand_hits[0].dense_id, live_bsrc.as_str())
        .unwrap();
    assert!(top_excerpt.contains("db-prod-02") && top_excerpt.contains("6432"));
}
