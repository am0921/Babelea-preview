//! Shard trust, manifest compatibility, and HTML extraction.

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::fact::{fnv1a, FactId};
use babelea::index::Index;
use babelea::ingest::biba_manifest::{
    domain_bloom64_mask, domain_bloom64_might_contain, evaluate_biba_write,
    search_trusted_shards_block_max_wand, shard_matches_trust_mask, BibaConflictTracker,
    BibaResolution, BmanifestV3, BmanifestV3Entry, TrustTier, BMAN_V1_MAGIC, BMAN_V3_MAGIC,
    TRUST_MASK_ACTIVE_ALL, TRUST_MASK_ALL, TRUST_MASK_COLD_ARCHIVE, TRUST_MASK_L0_STAGING,
    TRUST_MASK_L1_CORROBORATED, TRUST_MASK_L2_VERIFIED, TRUST_MASK_L3_AXIOM,
    TRUST_MASK_VERIFIED_DEFAULT,
};
use babelea::ingest::ingest;
use babelea::overlay::{Bmanifest, BmanifestEntry, BmemManifestEntry};
use babelea::resolve::days_from_civil;
use babelea::store::Store;
use babelea::tokenizer::{NaiveTokenizer, Tokenizer};

fn build_raw_bman_v1(entries: &[(u64, u8, &str, &str)]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&BMAN_V1_MAGIC);
    buf.extend_from_slice(&11u64.to_le_bytes()); // generation
    buf.extend_from_slice(&99u64.to_le_bytes()); // next_shard_id
    buf.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes()); // reserved in v1
    for &(sid, level, bpack_rel, btomb_rel) in entries {
        buf.extend_from_slice(&sid.to_le_bytes());
        buf.push(level);
        buf.extend_from_slice(&(bpack_rel.len() as u32).to_le_bytes());
        buf.extend_from_slice(bpack_rel.as_bytes());
        buf.extend_from_slice(&(btomb_rel.len() as u32).to_le_bytes());
        buf.extend_from_slice(btomb_rel.as_bytes());
    }
    let crc = fnv1a(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());
    buf
}

#[test]
fn issue18_bman_v1_and_v2_backward_compat_defaults_to_l2_verified() {
    // 1. Decode legacy BMAN v1 raw buffer -> must default every shard to L2Verified.
    let v1_bytes = build_raw_bman_v1(&[
        (1, 2, "wiki.s00000001.bpack", "wiki.s00000001.btomb"),
        (2, 1, "wiki.s00000002.bpack", ""),
    ]);
    let decoded_v1 = BmanifestV3::decode(&v1_bytes).expect("decode legacy BMAN v1");
    assert_eq!(decoded_v1.generation, 11);
    assert_eq!(decoded_v1.next_shard_id, 99);
    assert_eq!(decoded_v1.entries.len(), 2);
    assert!(decoded_v1.mem_entries.is_empty());
    for entry in &decoded_v1.entries {
        assert_eq!(entry.trust_tier, TrustTier::L2Verified);
        assert_eq!(entry.origin_domain_bloom, 0);
    }

    // 2. Decode real BMAN v2 buffer produced by overlay::Bmanifest::encode() -> must default to L2Verified.
    let legacy_v2 = Bmanifest {
        generation: 25,
        next_shard_id: 104,
        entries: vec![
            BmanifestEntry {
                shard_id: 101,
                level: 2,
                bpack_rel: "core.s00000065.bpack".to_string(),
                btomb_rel: "core.s00000065.btomb".to_string(),
            },
            BmanifestEntry {
                shard_id: 102,
                level: 1,
                bpack_rel: "core.s00000066.bpack".to_string(),
                btomb_rel: String::new(),
            },
        ],
        next_mem_shard_id: 12,
        mem_entries: vec![BmemManifestEntry {
            mem_shard_id: 11,
            level: 2,
            bmem_rel: "core.m0000000b.bmem".to_string(),
        }],
    };
    let v2_bytes = legacy_v2.encode().expect("encode real BMAN v2");
    let decoded_v2 = BmanifestV3::decode(&v2_bytes).expect("decode BMAN v2 in BmanifestV3");
    assert_eq!(decoded_v2.generation, 25);
    assert_eq!(decoded_v2.next_shard_id, 104);
    assert_eq!(decoded_v2.next_mem_shard_id, 12);
    assert_eq!(decoded_v2.mem_entries, legacy_v2.mem_entries);
    assert_eq!(decoded_v2.entries.len(), 2);
    for entry in &decoded_v2.entries {
        assert_eq!(entry.trust_tier, TrustTier::L2Verified);
        assert_eq!(entry.origin_domain_bloom, 0);
    }
    assert_eq!(decoded_v2.to_legacy_bmanifest(), legacy_v2);
}

#[test]
fn issue18_bman_v3_all_five_tiers_and_security_guards() {
    let bloom = domain_bloom64_mask(0x1234_5678) | domain_bloom64_mask(0x9abc_def0);
    let v3 = BmanifestV3 {
        generation: 3,
        next_shard_id: 10,
        entries: vec![
            BmanifestV3Entry {
                shard_id: 1,
                level: 0,
                trust_tier: TrustTier::ColdArchive,
                origin_domain_bloom: bloom,
                bpack_rel: "s.s00000001.bpack".to_string(),
                btomb_rel: String::new(),
            },
            BmanifestV3Entry {
                shard_id: 2,
                level: 1,
                trust_tier: TrustTier::L0Staging,
                origin_domain_bloom: bloom,
                bpack_rel: "s.s00000002.bpack".to_string(),
                btomb_rel: "s.s00000002.btomb".to_string(),
            },
            BmanifestV3Entry {
                shard_id: 3,
                level: 1,
                trust_tier: TrustTier::L1Corroborated,
                origin_domain_bloom: bloom,
                bpack_rel: "s.s00000003.bpack".to_string(),
                btomb_rel: String::new(),
            },
            BmanifestV3Entry {
                shard_id: 4,
                level: 2,
                trust_tier: TrustTier::L2Verified,
                origin_domain_bloom: 0,
                bpack_rel: "s.s00000004.bpack".to_string(),
                btomb_rel: String::new(),
            },
            BmanifestV3Entry {
                shard_id: 5,
                level: 3,
                trust_tier: TrustTier::L3Axiom,
                origin_domain_bloom: 0,
                bpack_rel: "s.s00000005.bpack".to_string(),
                btomb_rel: String::new(),
            },
        ],
        next_mem_shard_id: 1,
        mem_entries: Vec::new(),
    };

    let bytes = v3.encode().expect("encode BMAN v3");
    assert_eq!(&bytes[..8], &BMAN_V3_MAGIC);
    let roundtrip = BmanifestV3::decode(&bytes).expect("decode BMAN v3");
    let mut normalized = v3.clone();
    normalized.entries[0].level = 1;
    assert_eq!(roundtrip, normalized);
    assert!(domain_bloom64_might_contain(
        roundtrip.entries[1].origin_domain_bloom,
        0x1234_5678
    ));
    assert!(domain_bloom64_might_contain(
        roundtrip.entries[1].origin_domain_bloom,
        0x9abc_def0
    ));

    // Reject path traversal filenames on encode.
    let mut bad = v3.clone();
    bad.entries[0].bpack_rel = "../escape.bpack".to_string();
    assert!(bad.encode().is_err());
}

#[test]
fn issue18_biba_lattice_matrix_and_zero_false_deletion_of_l2_verified() {
    // Exhaustive Biba non-overwrite invariant across all 5x5 tier combinations:
    let tiers = [
        TrustTier::ColdArchive,
        TrustTier::L0Staging,
        TrustTier::L1Corroborated,
        TrustTier::L2Verified,
        TrustTier::L3Axiom,
    ];
    for &incoming in &tiers {
        for &existing in &tiers {
            let res = evaluate_biba_write(incoming, existing);
            if incoming == TrustTier::ColdArchive {
                assert_eq!(res, BibaResolution::Retain);
            } else if incoming < existing {
                assert_eq!(
                    res,
                    BibaResolution::DisputedFork,
                    "lower tier {incoming:?} must NEVER supersede higher tier {existing:?}"
                );
            } else if incoming == TrustTier::L0Staging && existing == TrustTier::L0Staging {
                assert_eq!(res, BibaResolution::DisputedFork);
            } else {
                assert_eq!(res, BibaResolution::Supersede);
            }
        }
    }

    // Stress 200 L2Verified facts + 200 conflicting L0Staging facts:
    // L2Verified false-deletion rate MUST be strictly 0.0% (0 tombstoned out of 200).
    let mut tracker = BibaConflictTracker::new();
    for i in 0..200u64 {
        let l2_stmt = format!("ServiceNode{i} operates in Tokyo since 2024-01-01.");
        let fid: FactId = 10_000 + i;
        let res = tracker.apply_write(fid, TrustTier::L2Verified, &l2_stmt);
        assert_eq!(res, BibaResolution::Supersede);
    }
    assert_eq!(tracker.live_count_at_tier(TrustTier::L2Verified), 200);

    for i in 0..200u64 {
        let l0_conflict = format!("ServiceNode{i} operates in Osaka since 2026-06-01.");
        let fid: FactId = 20_000 + i;
        let res = tracker.apply_write(fid, TrustTier::L0Staging, &l0_conflict);
        assert_eq!(res, BibaResolution::DisputedFork);
    }

    // Also feed ColdArchive conflicts -> Retained without forks or tombstones.
    for i in 0..50u64 {
        let cold_conflict = format!("ServiceNode{i} operates in Sapporo since 2026-09-01.");
        let fid: FactId = 30_000 + i;
        let res = tracker.apply_write(fid, TrustTier::ColdArchive, &cold_conflict);
        assert_eq!(res, BibaResolution::Retain);
    }

    assert_eq!(
        tracker.tombstoned_count_at_tier(TrustTier::L2Verified),
        0,
        "0.0% false deletion required on L2Verified facts under L0Staging conflicts"
    );
    assert_eq!(tracker.live_count_at_tier(TrustTier::L2Verified), 200);
    assert_eq!(tracker.live_count_at_tier(TrustTier::L0Staging), 200);
    assert_eq!(tracker.disputed_forks().len(), 200);

    // Conversely, an L2Verified update DOES supersede a prior L2Verified fact.
    let upgrade_id: FactId = 99_999;
    let res_upgrade = tracker.apply_write(
        upgrade_id,
        TrustTier::L2Verified,
        "ServiceNode0 operates in Kyoto since 2026-12-01.",
    );
    assert_eq!(res_upgrade, BibaResolution::Supersede);
    assert!(tracker.get(10_000).unwrap().tombstoned);
    assert!(!tracker.get(upgrade_id).unwrap().tombstoned);
}

#[test]
fn issue18_allowed_trust_mask_filters_multi_shard_block_max_wand() {
    let tok = NaiveTokenizer;
    let day = days_from_civil(2026, 12, 16);

    let make_bpack = |stmt: &str, pack_name: &str| -> Bpack {
        let mut store = Store::new();
        let mut index = Index::new();
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            stmt,
            pack_name,
            day,
        );
        // Keep the routing vocabulary informative under every trust mask.
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Maintenance schedule.",
            pack_name,
            day,
        );
        let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
        Bpack::from_bytes(bytes).expect("open bpack")
    };

    let cold_pack = make_bpack("QuantumRouter routing table uses Sapporogateway.", "cold");
    let l0_pack = make_bpack("QuantumRouter routing table uses Osakagateway.", "l0");
    let l2_pack = make_bpack("QuantumRouter routing table uses Tokyogateway.", "l2");

    let shards = [
        (TrustTier::ColdArchive, &cold_pack, None),
        (TrustTier::L0Staging, &l0_pack, None),
        (TrustTier::L2Verified, &l2_pack, None),
    ];

    assert!(!shard_matches_trust_mask(
        TrustTier::ColdArchive,
        TRUST_MASK_VERIFIED_DEFAULT
    ));
    assert!(!shard_matches_trust_mask(
        TrustTier::L0Staging,
        TRUST_MASK_VERIFIED_DEFAULT
    ));
    assert!(shard_matches_trust_mask(
        TrustTier::L1Corroborated,
        TRUST_MASK_VERIFIED_DEFAULT
    ));
    assert!(shard_matches_trust_mask(
        TrustTier::L2Verified,
        TRUST_MASK_VERIFIED_DEFAULT
    ));
    assert!(shard_matches_trust_mask(
        TrustTier::L3Axiom,
        TRUST_MASK_VERIFIED_DEFAULT
    ));
    assert_eq!(
        TRUST_MASK_ALL,
        TRUST_MASK_COLD_ARCHIVE
            | TRUST_MASK_L0_STAGING
            | TRUST_MASK_L1_CORROBORATED
            | TRUST_MASK_L2_VERIFIED
            | TRUST_MASK_L3_AXIOM
    );

    let q = tok.encode_text("QuantumRouter routing table");

    // Default verified mask returns ONLY shard_idx == 2 (L2Verified).
    let (verified_hits, _) =
        search_trusted_shards_block_max_wand(&shards, TRUST_MASK_VERIFIED_DEFAULT, &q, None, 10);
    assert_eq!(verified_hits.len(), 1);
    assert_eq!(verified_hits[0].shard_idx, 2);

    // Active mask returns L0Staging (1) and L2Verified (2), excluding ColdArchive (0).
    let (active_hits, _) =
        search_trusted_shards_block_max_wand(&shards, TRUST_MASK_ACTIVE_ALL, &q, None, 10);
    assert_eq!(active_hits.len(), 2);
    assert!(active_hits
        .iter()
        .all(|h| h.shard_idx == 1 || h.shard_idx == 2));

    // Full diagnostic mask returns all 3 shards.
    let (all_hits, _) = search_trusted_shards_block_max_wand(&shards, TRUST_MASK_ALL, &q, None, 10);
    assert_eq!(all_hits.len(), 3);
}

#[test]
fn issue18_overlay_engine_opens_saves_and_filters_bman_v3_alongside_v1_v2() {
    use babelea::bpack::write_bpack;
    use babelea::overlay::{manifest_path_for, OverlayEngine};
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let day = days_from_civil(2026, 12, 16);
    let dir = std::env::temp_dir().join(format!(
        "babelea_issue18_overlay_v3_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let write_shard = |path: &std::path::Path, stmt: &str, pack: &str| {
        let mut store = Store::new();
        let mut index = Index::new();
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            stmt,
            pack,
            day,
        );
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Maintenance schedule.",
            pack,
            day,
        );
        write_bpack(path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    };

    let anchor_bp = dir.join("kb.bpack");
    let s1_bp = dir.join("kb.s00000001.bpack");
    let s2_bp = dir.join("kb.s00000002.bpack");
    let s3_bp = dir.join("kb.s00000003.bpack");
    let wal_path = dir.join("kb.bwal");
    let mpath = manifest_path_for(&anchor_bp);

    write_shard(
        &anchor_bp,
        "AtlasCore cluster primary region is TokyoAxiom.",
        "axiom",
    );
    write_shard(
        &s1_bp,
        "AtlasCore cluster replica region is OsakaCorroborated.",
        "l1",
    );
    write_shard(
        &s2_bp,
        "AtlasCore cluster staging region is NagoyaStaging.",
        "l0",
    );
    write_shard(
        &s3_bp,
        "AtlasCore cluster archive region is SapporoCold.",
        "cold",
    );

    let bloom_l1 = domain_bloom64_mask(0x1111_2222) | domain_bloom64_mask(0x3333_4444);
    let bloom_l0 = domain_bloom64_mask(0x5555_6666);
    let bloom_cold = domain_bloom64_mask(0x7777_8888);

    // 1) Legacy BMAN v1 and BMAN v2 on-disk manifests open identically in OverlayEngine.
    let v1_raw = build_raw_bman_v1(&[(0, 2, "kb.bpack", ""), (1, 1, "kb.s00000001.bpack", "")]);
    std::fs::write(&mpath, &v1_raw).unwrap();
    let eng_v1 = OverlayEngine::open(&anchor_bp, None).unwrap();
    assert_eq!(
        eng_v1.shard_trust_tiers(),
        vec![TrustTier::L2Verified, TrustTier::L2Verified]
    );
    assert_eq!(eng_v1.shard_origin_domain_blooms(), vec![0, 0]);
    let (v1_hits, _) = eng_v1.search(&tok, "AtlasCore cluster region", &[], None, 10);
    assert_eq!(v1_hits.len(), 2);
    drop(eng_v1);

    let v2_manifest = Bmanifest {
        generation: 4,
        next_shard_id: 2,
        entries: vec![
            BmanifestEntry {
                shard_id: 0,
                level: 2,
                bpack_rel: "kb.bpack".to_string(),
                btomb_rel: String::new(),
            },
            BmanifestEntry {
                shard_id: 1,
                level: 1,
                bpack_rel: "kb.s00000001.bpack".to_string(),
                btomb_rel: String::new(),
            },
        ],
        next_mem_shard_id: 1,
        mem_entries: Vec::new(),
    };
    v2_manifest.save_atomic(&mpath).unwrap();
    let eng_v2 = OverlayEngine::open(&anchor_bp, None).unwrap();
    assert_eq!(
        eng_v2.shard_trust_tiers(),
        vec![TrustTier::L2Verified, TrustTier::L2Verified]
    );
    let (v2_hits, _) = eng_v2.search(&tok, "AtlasCore cluster region", &[], None, 10);
    assert_eq!(v2_hits.len(), 2);
    drop(eng_v2);

    // 2) Write BMAN v3 manifest with all trust tiers & Bloom masks, then open via OverlayEngine.
    let v3_manifest = BmanifestV3 {
        generation: 9,
        next_shard_id: 10,
        entries: vec![
            BmanifestV3Entry {
                shard_id: 0,
                level: 3,
                trust_tier: TrustTier::L3Axiom,
                origin_domain_bloom: 0,
                bpack_rel: "kb.bpack".to_string(),
                btomb_rel: String::new(),
            },
            BmanifestV3Entry {
                shard_id: 1,
                level: 1,
                trust_tier: TrustTier::L1Corroborated,
                origin_domain_bloom: bloom_l1,
                bpack_rel: "kb.s00000001.bpack".to_string(),
                btomb_rel: String::new(),
            },
            BmanifestV3Entry {
                shard_id: 2,
                level: 1,
                trust_tier: TrustTier::L0Staging,
                origin_domain_bloom: bloom_l0,
                bpack_rel: "kb.s00000002.bpack".to_string(),
                btomb_rel: String::new(),
            },
            BmanifestV3Entry {
                shard_id: 3,
                level: 0,
                trust_tier: TrustTier::ColdArchive,
                origin_domain_bloom: bloom_cold,
                bpack_rel: "kb.s00000003.bpack".to_string(),
                btomb_rel: String::new(),
            },
        ],
        next_mem_shard_id: 1,
        mem_entries: Vec::new(),
    };
    v3_manifest.save_atomic(&mpath).unwrap();

    // Legacy Bmanifest::load_from_path also seamlessly decodes BMAN v3.
    let compat_loaded = Bmanifest::load_from_path(&mpath).expect("Bmanifest::decode on BMAN v3");
    assert_eq!(compat_loaded.entries.len(), 4);

    let mut eng = OverlayEngine::open_with_wal(&anchor_bp, None, Some(&wal_path), &tok)
        .expect("OverlayEngine::open_with_wal must load BMAN v3 seamlessly");
    assert_eq!(
        eng.shard_trust_tiers(),
        vec![
            TrustTier::L3Axiom,
            TrustTier::L1Corroborated,
            TrustTier::L0Staging,
            TrustTier::ColdArchive,
        ]
    );
    assert_eq!(
        eng.shard_origin_domain_blooms(),
        vec![0, bloom_l1, bloom_l0, bloom_cold]
    );

    // Default search (TRUST_MASK_VERIFIED_DEFAULT) includes ONLY L3Axiom + L1Corroborated.
    let (def_hits, _) = eng.search(&tok, "AtlasCore cluster region", &[], None, 10);
    let def_texts: Vec<String> = def_hits.iter().map(|h| eng.hit_text(&tok, h)).collect();
    assert_eq!(def_texts.len(), 2);
    assert!(def_texts.iter().any(|t| t.contains("TokyoAxiom")));
    assert!(def_texts.iter().any(|t| t.contains("OsakaCorroborated")));
    assert!(!def_texts.iter().any(|t| t.contains("NagoyaStaging")));
    assert!(!def_texts.iter().any(|t| t.contains("SapporoCold")));

    // Active mask includes L0Staging while still excluding ColdArchive.
    let (act_hits, _) = eng.search_with_trust_mask(
        &tok,
        "AtlasCore cluster region",
        &[],
        None,
        TRUST_MASK_ACTIVE_ALL,
        10,
    );
    assert_eq!(act_hits.len(), 3);

    // Full diagnostic mask includes all 4 shards.
    let (all_hits, _) = eng.search_with_trust_mask(
        &tok,
        "AtlasCore cluster region",
        &[],
        None,
        TRUST_MASK_ALL,
        10,
    );
    assert_eq!(all_hits.len(), 4);

    // Flush a new L2Verified delta shard via auto-compact and verify BMAN v3 persists all tiers & Blooms.
    eng.set_auto_compact(1, anchor_bp.clone());
    eng.upsert_fact(
        &tok,
        "AtlasCore cluster edge region is FukuokaVerified.",
        "l2",
        None,
        Vec::new(),
        None,
    )
    .unwrap();
    drop(eng);

    let raw_saved = std::fs::read(&mpath).unwrap();
    assert_eq!(&raw_saved[..8], &BMAN_V3_MAGIC);

    let reopened = OverlayEngine::open(&anchor_bp, None).unwrap();
    assert_eq!(
        reopened.shard_trust_tiers(),
        vec![
            TrustTier::L3Axiom,
            TrustTier::L1Corroborated,
            TrustTier::L0Staging,
            TrustTier::ColdArchive,
            TrustTier::L2Verified,
        ]
    );
    assert_eq!(
        reopened.shard_origin_domain_blooms(),
        vec![0, bloom_l1, bloom_l0, bloom_cold, 0]
    );
    let (re_hits, _) = reopened.search(&tok, "AtlasCore cluster region", &[], None, 10);
    assert_eq!(re_hits.len(), 3); // L3Axiom + L1Corroborated + L2Verified

    // Also verify ColdArchive duplicate statement never pollutes BibaConflictTracker.
    let mut tracker = BibaConflictTracker::new();
    assert_eq!(
        tracker.apply_write(1, TrustTier::L2Verified, "NodeX runs in Tokyo."),
        BibaResolution::Supersede
    );
    assert_eq!(
        tracker.apply_write(2, TrustTier::ColdArchive, "NodeX runs in Tokyo."),
        BibaResolution::Retain
    );
    assert_eq!(tracker.live_count_at_tier(TrustTier::ColdArchive), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn issue19_html_extractor_linear_time_malformed_utf8_and_boilerplate_density() {
    let html = concat!(
        "<!DOCTYPE html><html><head><style>.menu{color:red}</style>",
        "<script>const x = '<footer>fake</footer>'; if (a < b && c > d) {}</script></head>",
        "<body><!-- multi-line\ncomment -->",
        "<nav><ul><li><a href='/a'>Home</a></li><li><a href='/b'>Sign In</a></li></ul></nav>",
        "<div class='sidebar-links'><a href='/1'>One</a> <a href='/2'>Two</a> <a href='/3'>Three</a></div>",
        "<article>",
        "<h1>東京メトロ &#x306E; 運行統計 2026</h1>",
        "<p>銀座線の1日平均輸送人員は 950,000 人に達し、前年比 &gt; 12% 増加しました。</p>",
        "<p>System throughput reached &quot;140k ops/s&quot; &amp; tail latency stayed &lt; 2 ms in &#50;&#48;&#50;&#54;.</p>",
        "</article>",
        "<aside><p>Advertisement banner &amp; related widgets</p></aside>",
        "<svg width='16' height='16'><path d='M0 0'/><desc>icon</desc></svg>",
        "<footer>Privacy Policy | Terms of Use</footer>",
        "<!-- unclosed trailing tag test: <div attr=\"unterminated"
    );

    let extracted = extract_clean_body_from_html(html);
    assert!(extracted.contains("東京メトロ の 運行統計 2026"));
    assert!(extracted
        .contains("銀座線の1日平均輸送人員は 950,000 人に達し、前年比 > 12% 増加しました。"));
    assert!(extracted.contains(
        "System throughput reached \"140k ops/s\" & tail latency stayed < 2 ms in 2026."
    ));
    assert!(!extracted.contains("Sign In"));
    assert!(!extracted.contains("One Two Three"));
    assert!(!extracted.contains("Advertisement banner"));
    assert!(!extracted.contains("Privacy Policy"));
    assert!(!extracted.contains("const x"));

    // Adversarial O(N) check: 40,000 bare '&' characters without ';' must finish in milliseconds.
    let adversarial = format!("<p>{}. Valid trailing sentence.</p>", "&a".repeat(40_000));
    let start = std::time::Instant::now();
    let adv_out = extract_clean_body_from_html(&adversarial);
    assert!(adv_out.ends_with("Valid trailing sentence."));
    assert!(
        start.elapsed().as_millis() < 500,
        "HTML entity scan must remain strictly linear O(N)"
    );
}

#[test]
fn issue19_unclosed_cdata_multibyte_utf8_and_unmatched_closing_tags_stay_linear_o_n() {
    // 1) Unclosed CDATA ending in 2/3/4-byte UTF-8 characters (and partial `]` / `]]`) MUST NOT panic.
    for sample in [
        "<p><![CDATA[あ",
        "<p><![CDATA[あ]",
        "<p><![CDATA[あ]]",
        "<article><p><![CDATA[東京メトロの運行状況は正常です。🚀",
        "<article><p>Valid sentence before unclosed tag.</p><!-- 閉じていないコメント あ",
        "<article><p>Valid sentence before script.</p><script>const s = 'あ",
        "<article><p>Valid sentence before attr.</p><div title=\"あ",
    ] {
        let out = extract_clean_body_from_html(sample);
        if sample.contains("東京メトロ") {
            assert!(out.contains("東京メトロの運行状況は正常です。🚀"));
        }
    }
    assert_eq!(extract_clean_body_from_html("<![CDATA[あ"), "あ");
    assert_eq!(extract_clean_body_from_html("<![CDATA[あ]"), "あ]");
    assert_eq!(extract_clean_body_from_html("<![CDATA[あ]]"), "あ]]");
    assert_eq!(extract_clean_body_from_html("<![CDATA[あ]]>"), "あ");

    // 2) 10,000 nested <nav> tags + 10,000 unmatched </footer>/</aside>/</svg> closing tags MUST run in O(N).
    let mut adv_html = String::with_capacity(260_000);
    adv_html.push_str("<article><p>Leading body paragraph stays intact.</p>");
    for _ in 0..10_000 {
        adv_html.push_str("<nav>");
    }
    for idx in 0..10_000 {
        match idx % 3 {
            0 => adv_html.push_str("</footer>"),
            1 => adv_html.push_str("</aside>"),
            _ => adv_html.push_str("</svg>"),
        }
    }
    for _ in 0..10_000 {
        adv_html.push_str("</nav>");
    }
    adv_html.push_str("<p>Trailing body paragraph after 30000 tags stays intact.</p></article>");

    let t0 = std::time::Instant::now();
    let extracted = extract_clean_body_from_html(&adv_html);
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(extracted.contains("Leading body paragraph stays intact."));
    assert!(extracted.contains("Trailing body paragraph after 30000 tags stays intact."));
    assert!(
        elapsed_ms < 250,
        "10k nested + 10k unmatched closing tags must complete in linear O(N) time (< 250 ms), took {elapsed_ms} ms"
    );
}

use babelea::ingest::html_clean::extract_clean_body_from_html;
