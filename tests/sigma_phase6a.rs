//! Integration tests for Babelea Sigma Phase 6A (Parent Epic #3):
//! - Sub-Issue #18: `BMAN v3` Biba trust-lattice shard manifest & non-overwrite resolution.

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
    assert_eq!(roundtrip, v3);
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
    let (all_hits, _) =
        search_trusted_shards_block_max_wand(&shards, TRUST_MASK_ALL, &q, None, 10);
    assert_eq!(all_hits.len(), 3);
}
