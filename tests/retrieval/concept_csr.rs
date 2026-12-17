//! Concept dictionary and indexed retrieval regressions.

use babelea::reasoning::concept_csr::{
    bloom40_may_contain_any_concept, bloom40_may_contain_concept, concepts,
    fold_concept_into_shard_bloom64k, fold_concepts_into_bloom40, pack_fact_meta_v2_bloom_and_span,
    shard_bloom64k_may_contain_any, shard_bloom64k_may_contain_concept, ConceptId, ConceptPivotFst,
    CONCEPT_ID_MAX, MAX_CONCEPT_PIVOT_DECAY, MIN_CONCEPT_PIVOT_DECAY, SHARD_BLOOM_64K_BYTES,
};
use std::time::Instant;

#[test]
fn issue_14_24bit_concept_id_contract() {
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
        assert!(
            ids.contains(&concepts::DATABASE),
            "missing DATABASE in {q}: {ids:?}"
        );
        assert!(
            ids.contains(&concepts::ENCRYPTION),
            "missing ENCRYPTION in {q}: {ids:?}"
        );
        assert!(
            ids.contains(&concepts::AUTHENTICATION),
            "missing AUTHENTICATION in {q}: {ids:?}"
        );
        assert!(
            ids.contains(&concepts::LATENCY),
            "missing LATENCY in {q}: {ids:?}"
        );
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
fn issue_14_bloom_filters_have_zero_false_negatives() {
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
    assert!(bloom40_may_contain_any_concept(
        bloom40,
        &[concepts::DEADLINE]
    ));
    assert!(shard_bloom64k_may_contain_any(
        &shard_bloom,
        &[concepts::ENCRYPTION]
    ));

    // Uninserted concept must fail shard Bloom test cleanly.
    let unindexed = ConceptId(0x55_4433);
    assert!(!shard_bloom64k_may_contain_concept(&shard_bloom, unindexed));
}
