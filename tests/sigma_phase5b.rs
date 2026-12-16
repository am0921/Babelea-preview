//! Integration test suite for Babelea Sigma Phase 5B (Parent Epic #2):
//! - Sub-Issue #14: `TAG_CONCEPT_CSR = 17` Double-Array Concept-Pivot FST & Block-Max WAND CSR

use babelea::reasoning::concept_csr::{
    bloom40_may_contain_any_concept, bloom40_may_contain_concept, concepts,
    fold_concept_into_shard_bloom64k, fold_concepts_into_bloom40,
    pack_fact_meta_v2_bloom_and_span, shard_bloom64k_may_contain_any,
    shard_bloom64k_may_contain_concept, ConceptCsrError, ConceptCsrIndex, ConceptId, ConceptMatch,
    ConceptPivotFst, CONCEPT_ID_MAX, MAX_CONCEPT_PIVOT_DECAY, MIN_CONCEPT_PIVOT_DECAY,
    SHARD_BLOOM_64K_BYTES, TAG_CONCEPT_CSR,
};
use std::time::Instant;

#[test]
fn issue_14_tag_constant_and_24bit_concept_id_contract() {
    assert_eq!(TAG_CONCEPT_CSR, 17);
    assert_eq!(CONCEPT_ID_MAX, 0x00FF_FFFF);
    assert!(ConceptId::new(0x00FF_FFFF).is_some());
    assert!(ConceptId::new(0x0100_0000).is_none());
    assert_eq!(ConceptId::new_masked(0xAB12_3456), ConceptId(0x12_3456));
}

#[test]
fn issue_14_multilingual_fst_resolves_9_languages_under_50us_per_query() {
    let fst = ConceptPivotFst::builtin();
    let queries = [
        "database encryption authentication latency",
        "データベースの暗号化と認証レイテンシの監査",
        "数据库加密与身份验证延迟备份",
        "Datenbank Verschlüsselung und Authentifizierung Latenz",
        "chiffrement de base de données et authentification latence",
        "cifrado de base de datos y autenticación latencia",
        "데이터베이스 암호화 및 인증 지연 백업",
        "шифрование базы данных и аутентификация задержка",
        "تشفير قاعدة البيانات والمصادقة وتأخير النسخ الاحتياطي",
    ];

    for q in &queries {
        let resolved = fst.resolve_text_concepts(q);
        let ids: Vec<ConceptId> = resolved.iter().map(|m| m.concept_id).collect();
        assert!(ids.contains(&concepts::DATABASE), "missing DATABASE in {q}: {ids:?}");
        assert!(ids.contains(&concepts::ENCRYPTION), "missing ENCRYPTION in {q}: {ids:?}");
        assert!(
            ids.contains(&concepts::AUTHENTICATION),
            "missing AUTHENTICATION in {q}: {ids:?}"
        );
        assert!(ids.contains(&concepts::LATENCY), "missing LATENCY in {q}: {ids:?}");
        for m in &resolved {
            assert!(
                (MIN_CONCEPT_PIVOT_DECAY..=MAX_CONCEPT_PIVOT_DECAY).contains(&m.decay_alpha),
                "pivot decay {} outside [0.55, 0.75]",
                m.decay_alpha
            );
        }
    }

    // Verify Arabic proclitic compound (`وقاعدة البيانات`) & Unicode NBSP/newline multi-word resolution.
    assert!(fst
        .resolve_text_concepts("وقاعدة\u{00A0}البيانات")
        .iter()
        .any(|m| m.concept_id == concepts::DATABASE));
    assert!(fst
        .resolve_text_concepts("base de\u{00A0}\n données")
        .iter()
        .any(|m| m.concept_id == concepts::DATABASE));

    // Verify < 50 µs average query lookup latency across 1,000 multilingual queries.
    let iterations = 1_000usize;
    let start = Instant::now();
    let mut total_pivots = 0usize;
    for i in 0..iterations {
        let q = queries[i % queries.len()];
        total_pivots += fst.resolve_text_concepts(q).len();
    }
    let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0;
    let avg_us = elapsed_us / (iterations as f64);
    assert!(total_pivots >= iterations * 4);
    assert!(
        avg_us < 50.0,
        "expected < 50 µs/query FST resolution, got {avg_us:.2} µs/query"
    );
}

#[test]
fn issue_14_cross_lingual_csr_retrieves_verbatim_original_bsrc_spans() {
    let fst = ConceptPivotFst::builtin();
    let mut bsrc = String::new();
    let raw_facts: &[(u64, &str)] = &[
        (
            101,
            "本番データベースの暗号化鍵は90日ごとに自動ローテーションされる。",
        ),
        (
            102,
            "核心数据库的备份快照每天凌晨两点同步至冷存储。",
        ),
        (
            103,
            "Die Authentifizierung erfordert ein gültiges Sitzungs-Token vor Ablauf der Frist.",
        ),
        (
            104,
            "Le chiffrement et la réplication du serveur réduisent la latence réseau.",
        ),
        (
            105,
            "El presupuesto anual del contrato incluye auditoría y recuperación ante fallos.",
        ),
        (
            106,
            "인증 토큰 만료 시간은 보안 설정에서 15분으로 제한됩니다.",
        ),
        (
            107,
            "Шифрование резервной копии базы данных выполняется алгоритмом AES-256.",
        ),
        (
            108,
            "يتطلب عقد الخادم مصادقة المفتاح وتشفير قاعدة البيانات.",
        ),
    ];

    let mut csr = ConceptCsrIndex::new();
    for &(fid, stmt) in raw_facts {
        let span_start = bsrc.len() as u64;
        bsrc.push_str(stmt);
        let span_len = stmt.len() as u32;
        bsrc.push('\n');
        csr.add_fact(fid, stmt, span_start, span_len, &fst);
    }
    csr.finalize();

    // 1. English query -> hits Japanese, Russian, Arabic database+encryption+key facts verbatim!
    let hits_en = csr.search("database encryption key", &fst, 4);
    assert!(!hits_en.is_empty());
    let hit_ids: Vec<u64> = hits_en.iter().map(|h| h.fact_id).collect();
    assert!(
        hit_ids.contains(&101) && hit_ids.contains(&108),
        "expected JA(101) and AR(108) hits for EN query, got {hit_ids:?}"
    );
    for h in &hits_en {
        let orig = raw_facts.iter().find(|(id, _)| *id == h.fact_id).unwrap().1;
        assert_eq!(
            csr.extract_bsrc_span(&bsrc, h),
            Some(orig),
            "must preserve 100% original-language .bsrc span without translation loss"
        );
    }

    // 2. Japanese query -> hits Chinese backup+database+storage fact (102)!
    let hits_ja_zh = csr.search("データベースのバックアップとストレージ同期", &fst, 3);
    assert_eq!(hits_ja_zh[0].fact_id, 102);
    assert_eq!(
        csr.extract_bsrc_span(&bsrc, &hits_ja_zh[0]),
        Some("核心数据库的备份快照每天凌晨两点同步至冷存储。")
    );

    // 3. English query -> hits German/Korean authentication+token+expiration facts (103, 106)!
    let hits_auth = csr.search("authentication token expiration", &fst, 3);
    let auth_ids: Vec<u64> = hits_auth.iter().map(|h| h.fact_id).collect();
    assert!(
        auth_ids.contains(&103) && auth_ids.contains(&106),
        "expected DE(103) & KO(106) hits, got {auth_ids:?}"
    );

    // 4. Binary CSR serialization roundtrip preserves exact hits and scores.
    let encoded = csr.to_bytes();
    let decoded = ConceptCsrIndex::from_bytes(&encoded).expect("valid TAG_CONCEPT_CSR bytes");
    let hits_roundtrip = decoded.search("database encryption key", &fst, 4);
    assert_eq!(hits_en, hits_roundtrip);

    // Corrupted tag or checksum must fail cleanly without panicking.
    let mut bad_tag = encoded.clone();
    bad_tag[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        ConceptCsrIndex::from_bytes(&bad_tag),
        Err(ConceptCsrError::UnexpectedTag(99))
    );
}

#[test]
fn issue_14_block_max_wand_skips_blocks_and_bloom_filters_have_zero_false_negatives() {
    let fst = ConceptPivotFst::builtin();
    let mut csr = ConceptCsrIndex::new();

    // Insert 420 low-scoring single-concept background facts (> 3 blocks of 128 postings)
    // padded with extra tokens so their document length makes per-doc BM25 lower,
    // plus 2 high-scoring multi-concept target facts in the final block.
    for i in 0..420u64 {
        csr.add_fact(
            1_000 + i,
            "server alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu",
            0,
            10,
            &fst,
        );
    }
    csr.add_fact(
        9_001,
        "サーバーの暗号化とデータベース認証",
        0,
        10,
        &fst,
    );
    csr.add_fact(
        9_002,
        "数据库服务器加密认证",
        0,
        10,
        &fst,
    );
    csr.finalize();

    let q = fst.resolve_text_concepts("server database encryption authentication");
    let (hits, stats) = csr.search_concepts(&q, 2);
    assert_eq!(hits.len(), 2);
    assert!(hits.iter().any(|h| h.fact_id == 9_001));
    assert!(hits.iter().any(|h| h.fact_id == 9_002));
    assert!(stats.shard_bloom_checked && stats.shard_bloom_passed);
    assert!(
        stats.blocks_skipped > 0,
        "expected Block-Max WAND to skip non-competitive 128-doc blocks, got stats={stats:?}"
    );

    // Verify 40-bit FactMetaV2 Bloom & 64-Kbit Shard Bloom zero-false-negative invariant.
    let sample_concepts = [
        concepts::DATABASE,
        concepts::ENCRYPTION,
        concepts::DEADLINE,
        ConceptId(0x7F_ABCD),
    ];
    let bloom40 = fold_concepts_into_bloom40(0, &sample_concepts);
    assert_eq!(bloom40 >> 40, 0, "bloom40 must fit strictly in 40 bits");
    let packed_v2 = pack_fact_meta_v2_bloom_and_span(bloom40, 512);
    assert_eq!(packed_v2 >> 24, bloom40);
    assert_eq!((packed_v2 & 0x00FF_FFFF) as u32, 512);

    let mut shard_bloom = vec![0u8; SHARD_BLOOM_64K_BYTES];
    for &cid in &sample_concepts {
        assert!(bloom40_may_contain_concept(bloom40, cid));
        fold_concept_into_shard_bloom64k(&mut shard_bloom, cid);
        assert!(shard_bloom64k_may_contain_concept(&shard_bloom, cid));
    }
    assert!(bloom40_may_contain_any_concept(bloom40, &[concepts::DEADLINE]));
    assert!(shard_bloom64k_may_contain_any(&shard_bloom, &[concepts::ENCRYPTION]));

    // Uninserted concept must fail shard Bloom test cleanly.
    let unindexed = ConceptId(0x55_4433);
    assert!(!shard_bloom64k_may_contain_concept(&shard_bloom, unindexed));
    let (_, miss_stats) = csr.search_concepts(&[ConceptMatch::new(unindexed, 0.70)], 5);
    assert!(miss_stats.shard_bloom_checked && !miss_stats.shard_bloom_passed);
}
