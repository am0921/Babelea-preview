//! Integration tests for Babelea Sigma Phase 8B:
//! - Sub-Issue #36: Pure-Rust zero-dependency `no_std + alloc`-compatible `.bvocab` BPE codec (`BvocabCodec` & `BvocabView<'a>`)
//! - Sub-Issue #37: Hardware-adaptive AVX2 / NEON / WASM128 bit-parallel SIMD kernels (`simd_kernels`)

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::fact::fnv1a;
use babelea::index::Index;
use babelea::ingest::ingest;
use babelea::store::Store;
use babelea::tokenizer::bvocab::{
    BvocabCodec, BvocabError, BvocabView, PreTokenizerMode, BVOCAB_MAGIC,
};
use babelea::tokenizer::{O200kTokenizer, PluggableBpeTokenizer, Tokenizer, O200K_DELIMITER};

fn extract_o200k_rank_entries() -> Vec<(Vec<u8>, u32)> {
    let bpe = tiktoken_rs::o200k_base().expect("load o200k_base");
    let all_ranks: Vec<u32> = (0u32..199_998u32).collect();
    let entries: Vec<(Vec<u8>, u32)> = bpe
        ._decode_native_and_split(all_ranks)
        .enumerate()
        .map(|(rank, bytes)| (bytes, rank as u32))
        .collect();
    assert_eq!(entries.len(), 199_998);
    entries
}

fn extract_cl100k_rank_entries() -> Vec<(Vec<u8>, u32)> {
    let bpe = tiktoken_rs::cl100k_base().expect("load cl100k_base");
    let all_ranks: Vec<u32> = (0u32..100_256u32).collect();
    let entries: Vec<(Vec<u8>, u32)> = bpe
        ._decode_native_and_split(all_ranks)
        .enumerate()
        .map(|(rank, bytes)| (bytes, rank as u32))
        .collect();
    assert_eq!(entries.len(), 100_256);
    entries
}

fn restamp_bvocab_checksums(bin: &mut [u8]) {
    let hdr_crc = fnv1a(&bin[0..48]);
    let pay_crc = fnv1a(&bin[64..]);
    bin[48..56].copy_from_slice(&hdr_crc.to_le_bytes());
    bin[56..64].copy_from_slice(&pay_crc.to_le_bytes());
}

fn compile_single_fact_pack<T: Tokenizer>(tok: &T, fact: &str) -> Bpack {
    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        fact,
        "phase8b-audit",
        20_000,
    );
    let bytes = compile_to_bytes(&store, &index, tok, &BuildOptions::default());
    Bpack::from_bytes(bytes).expect("valid compiled .bpack")
}

#[test]
fn bvocab_o200k_exact_encode_and_decode_parity_across_ascii_japanese_code_and_numbers() {
    let entries = extract_o200k_rank_entries();
    let reference = O200kTokenizer::new();
    let codec = BvocabCodec::from_rank_entries(&entries, O200K_DELIMITER);

    assert_eq!(codec.vocab_size(), 199_998);
    assert_eq!(codec.delimiter(), O200K_DELIMITER);
    assert_eq!(codec.id(), reference.id());
    // All 199,998 - 256 = 199,742 multi-byte tokens in o200k_base have canonical binary merge rules.
    assert_eq!(codec.merge_rules().len(), 199_998 - 256);

    let bin = codec.to_bvocab_bytes();
    assert_eq!(&bin[0..8], &BVOCAB_MAGIC);
    let view = BvocabView::from_bytes(&bin).expect("valid zero-copy BvocabView");
    assert_eq!(view.num_pieces(), 199_998);
    assert_eq!(view.num_merges(), 199_998 - 256);
    assert_eq!(view.id(), reference.id());

    // Verify bidirectional .bpack verify_tokenizer compatibility with genuine O200kTokenizer
    let ref_pack = compile_single_fact_pack(&reference, "Babelea Sigma Phase 8B pack parity.");
    assert!(ref_pack.verify_tokenizer(&codec));
    assert!(ref_pack.verify_tokenizer(&view));
    let codec_pack = compile_single_fact_pack(&codec, "Babelea Sigma Phase 8B pack parity.");
    assert!(codec_pack.verify_tokenizer(&reference));

    // Swapping 'a' and 'b' inside the 199,998-entry vocabulary MUST revoke o200k_base:1 identity!
    let mut tampered_o200k = entries.clone();
    let idx_a = tampered_o200k.iter().position(|(p, _)| p == b"a").unwrap();
    let idx_b = tampered_o200k.iter().position(|(p, _)| p == b"b").unwrap();
    let rank_a = tampered_o200k[idx_a].1;
    tampered_o200k[idx_a].1 = tampered_o200k[idx_b].1;
    tampered_o200k[idx_b].1 = rank_a;
    let tampered_codec = BvocabCodec::try_from_rank_entries(&tampered_o200k, O200K_DELIMITER).unwrap();
    assert_ne!(tampered_codec.id(), reference.id());
    assert!(!ref_pack.verify_tokenizer(&tampered_codec));

    // Changing pre-tokenizer mode on genuine o200k vocabulary MUST also revoke o200k_base:1 identity!
    let o200k_raw = codec.clone().with_pre_tokenizer(PreTokenizerMode::RawBytes);
    assert_ne!(o200k_raw.id(), reference.id());
    assert!(!ref_pack.verify_tokenizer(&o200k_raw));

    let corpus: &[&str] = &[
        "",
        "!",
        " ",
        "   ",
        "   trailing_space   ",
        "\n",
        "\r\n\r\n  indented\n\nnext",
        "Hello, World! Don't worry—we're testing THEY'RE, I'M, YOU'LL, IT'S, WE'VE, HE'D.",
        "Literal special token <|endoftext|> and <|endofprompt|> inside ordinary fact text!",
        "Babelea Σ: deterministic token-space knowledge layer one level above RAG (v0.2.0).",
        // UTF-8 Japanese (Hiragana, Katakana, Kanji, mixed technical Japanese/English, fullwidth digits, combining marks)
        "本日は2026年12月16日です。Babelea Σ（シグマ）の純Rust製 .bvocab BPEエンコーダを検証します。",
        "東京特許許可局局長、オーケストレーターとイラストレーターの音韻スケルトン照合（EDINET・０１２３４５６７８９）。",
        "濁点結合文字テスト: か\u{3099}き\u{3099}く\u{3099}け\u{3099}こ\u{3099} vs がぎぐげご・半角ｶﾀｶﾅ・全角スペース\u{3000}区切り！",
        "日本語とEnglishの混在文章:あA、Aあ、漢字ABC漢字、カタカナ12345abc!",
        // Source code (Rust, Python, SQL, URLs, paths, JSON)
        "pub fn rank_popcnt_64b(block: &[u8; 64], byte_limit: usize) -> u32 {\n    block[..byte_limit.min(64)].iter().map(|b| b.count_ones()).sum()\n}\r\n",
        "SELECT fact_id, score FROM bpack_postings WHERE doc_id >= 199999 AND tag IN ('BVOC', 'BPACK') ORDER BY score DESC LIMIT 32;",
        "https://github.com/deshihito/Babelea-preview/pulls?q=is%3Apr+is%3Aopen+///path//to///file\r\n",
        "{\"magic\":\"BVOC\\u0000\\u0001\\u0000\\u0000\",\"ranks\":[0,1,255,199997],\"ok\":true}",
        // Numbers (1..20+ digits, floats, scientific notation, dates, hex, negative, currency)
        "0 1 12 123 1234 12345 123456 1234567 12345678901234567890",
        "-3.141592653589793e-12 + 0xdead_beef_cafe_babe / 2026-12-16T16:22:04+09:00 ($19,999.95)",
        // Multilingual & Unicode edge cases (Titlecase Lt, Modifier Lm, Emoji ZWJ, Accents)
        "ǅenan ǈubljana café naïve résumé 🚀🔥🦀👨‍👩‍👧‍👦 café\u{0301}",
    ];

    for &sample in corpus {
        let expected_ids = reference.encode_text(sample);
        let codec_ids = codec.encode_text(sample);
        let view_ids = view.encode_text(sample);

        assert_eq!(
            codec_ids, expected_ids,
            "BvocabCodec token ID mismatch on sample: {sample:?}"
        );
        assert_eq!(
            view_ids, expected_ids,
            "BvocabView zero-copy token ID mismatch on sample: {sample:?}"
        );
        assert!(
            !codec_ids.contains(&codec.delimiter()),
            "delimiter leaked into encoded tokens for {sample:?}"
        );

        let expected_decoded = reference.decode(&expected_ids);
        assert_eq!(codec.decode_tokens(&codec_ids), expected_decoded);
        assert_eq!(codec.decode(&codec_ids), expected_decoded);
        assert_eq!(view.decode_tokens(&view_ids), expected_decoded);
        assert_eq!(view.decode(&view_ids), expected_decoded);
        assert_eq!(expected_decoded, sample);
    }

    // Verify pack delimiter rendering parity (`<|endoftext|>`)
    let mut packed = codec.encode_fact("first atomic fact").tokens;
    packed.push(codec.delimiter());
    packed.extend(codec.encode_fact("second atomic fact").tokens);
    assert_eq!(codec.decode(&packed), reference.decode(&packed));
    assert_eq!(view.decode(&packed), "first atomic fact<|endoftext|>second atomic fact");
}

#[test]
fn bvocab_cl100k_mode_parity_and_sparse_high_ranks_and_corruption_guards() {
    // 1. Verify Cl100k pre-tokenizer mode against PluggableBpeTokenizer::cl100k_base
    let cl_entries = extract_cl100k_rank_entries();
    let cl_ref = PluggableBpeTokenizer::cl100k_base().unwrap();
    let cl_codec = BvocabCodec::from_rank_entries(&cl_entries, cl_ref.delimiter())
        .with_id("cl100k_base:bvocab-1")
        .with_pre_tokenizer(PreTokenizerMode::Cl100k);
    assert_eq!(cl_codec.id(), "cl100k_base:bvocab-1");
    let cl_bytes = cl_codec.to_bvocab_bytes();
    let cl_view = BvocabView::from_bytes(&cl_bytes).unwrap();

    for sample in [
        "Babelea cl100k_base parity check: 2026-12-16!",
        "日本語とEnglishの混在コード: fn main() { println!(\"1234567\"); }\n",
        "We're verifying contractions: don't, I'll, they've, it's.",
    ] {
        let expected = cl_ref.encode_text(sample);
        assert_eq!(cl_codec.encode_text(sample), expected, "cl100k mismatch on {sample:?}");
        assert_eq!(cl_view.encode_text(sample), expected);
        assert_eq!(cl_view.decode_tokens(&expected), sample);
    }

    // 2. Verify sparse high ranks (> 1_048_576) exercises sparse binary-search decode table
    let mut sparse_entries: Vec<(Vec<u8>, u32)> =
        (0u32..=255u32).map(|b| (vec![b as u8], b * 10_000 + 7)).collect();
    sparse_entries.push(("Σ".as_bytes().to_vec(), 5_000_000));
    let sparse_codec = BvocabCodec::try_from_rank_entries(&sparse_entries, u32::MAX).unwrap();
    let sparse_bin = sparse_codec.to_bvocab_bytes();
    let sparse_reloaded = BvocabCodec::from_bvocab_bytes(&sparse_bin).unwrap();
    let ids = sparse_reloaded.encode_text("Babelea Σ!");
    assert!(ids.contains(&5_000_000));
    assert_eq!(sparse_reloaded.decode_tokens(&ids), "Babelea Σ!");

    // 3. Verify corruption & malformed inputs return typed BvocabError
    assert!(matches!(
        BvocabView::from_bytes(&sparse_bin[..32]),
        Err(BvocabError::Truncated)
    ));
    let mut bad_magic = sparse_bin.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        BvocabView::from_bytes(&bad_magic),
        Err(BvocabError::InvalidMagic)
    ));
    let mut bad_payload = sparse_bin;
    let mid = bad_payload.len() / 2;
    bad_payload[mid] ^= 0x04;
    assert!(matches!(
        BvocabView::from_bytes(&bad_payload),
        Err(BvocabError::PayloadChecksumMismatch { .. })
    ));
}

#[test]
fn bvocab_adversarial_content_bound_tokenizer_id_byte_coverage_and_decode_table_guards() {
    let base_entries: Vec<(Vec<u8>, u32)> = (0u32..=255u32).map(|b| (vec![b as u8], b)).collect();
    let mut swapped_entries = base_entries.clone();
    swapped_entries[b'a' as usize].1 = b'b' as u32;
    swapped_entries[b'b' as usize].1 = b'a' as u32;

    let codec_a = BvocabCodec::try_from_rank_entries(&base_entries, 500).unwrap();
    let codec_swapped = BvocabCodec::try_from_rank_entries(&swapped_entries, 500).unwrap();
    let codec_delim = BvocabCodec::try_from_rank_entries(&base_entries, 501).unwrap();
    let codec_cl100k = codec_a.clone().with_pre_tokenizer(PreTokenizerMode::Cl100k);
    let codec_raw = codec_a.clone().with_pre_tokenizer(PreTokenizerMode::RawBytes);

    assert_ne!(codec_a.id(), codec_swapped.id());
    assert_ne!(codec_a.id(), codec_delim.id());
    assert_ne!(codec_a.id(), codec_cl100k.id());
    assert_ne!(codec_a.id(), codec_raw.id());
    assert_ne!(codec_cl100k.id(), codec_raw.id());

    let pack_a = compile_single_fact_pack(&codec_a, "alpha beta fact");
    assert!(pack_a.verify_tokenizer(&codec_a));
    assert!(!pack_a.verify_tokenizer(&codec_swapped));
    assert!(!pack_a.verify_tokenizer(&codec_delim));
    assert!(!pack_a.verify_tokenizer(&codec_cl100k));
    assert!(!pack_a.verify_tokenizer(&codec_raw));

    let reloaded_a = BvocabCodec::from_bvocab_bytes(&codec_a.to_bvocab_bytes()).unwrap();
    assert_eq!(reloaded_a.id(), codec_a.id());
    let reloaded_raw = reloaded_a.with_pre_tokenizer(PreTokenizerMode::RawBytes);
    assert_eq!(reloaded_raw.id(), codec_raw.id());
    assert!(!pack_a.verify_tokenizer(&reloaded_raw));

    let ascii_entries: Vec<(Vec<u8>, u32)> =
        (0u32..=127u32).map(|b| (vec![b as u8], b)).collect();
    assert_eq!(
        BvocabCodec::try_from_rank_entries(&ascii_entries, 999).unwrap_err(),
        BvocabError::IncompleteByteCoverage(0x80)
    );
    for missing in [0x00u8, 0x41, 0x7F, 0xC3, 0xFF] {
        let incomplete: Vec<(Vec<u8>, u32)> = (0u32..=255u32)
            .filter(|&b| b as u8 != missing)
            .map(|b| (vec![b as u8], b))
            .collect();
        assert_eq!(
            BvocabCodec::try_from_rank_entries(&incomplete, 999).unwrap_err(),
            BvocabError::IncompleteByteCoverage(missing)
        );
    }

    let partial = BvocabCodec::try_from_partial_rank_entries(&ascii_entries, 999).unwrap();
    assert_eq!(
        partial.try_encode_text("caf").unwrap(),
        vec![b'c' as u32, b'a' as u32, b'f' as u32]
    );
    assert_eq!(
        partial.try_encode_text("café").unwrap_err(),
        BvocabError::UnencodableByte(0xC3)
    );

    let valid_dense_bin = codec_a.to_bvocab_bytes();
    let id_len = u16::from_le_bytes([valid_dense_bin[28], valid_dense_bin[29]]) as usize;
    let delim_len = u16::from_le_bytes([valid_dense_bin[30], valid_dense_bin[31]]) as usize;
    let meta_padded = (id_len + delim_len + 3) & !3;
    let num_pieces = 256usize;
    let blob_padded = (256 + 3) & !3;
    let dense_decode_off =
        64 + meta_padded + 257 * 4 + (num_pieces + 1) * 4 + num_pieces * 4 + blob_padded;

    {
        let mut crafted = valid_dense_bin.clone();
        crafted[dense_decode_off..dense_decode_off + 4].copy_from_slice(&9999u32.to_le_bytes());
        restamp_bvocab_checksums(&mut crafted);
        assert!(matches!(
            BvocabView::from_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
        assert!(matches!(
            BvocabCodec::from_bvocab_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
    }

    {
        let mut crafted = valid_dense_bin.clone();
        crafted[dense_decode_off..dense_decode_off + 4].copy_from_slice(&1u32.to_le_bytes());
        restamp_bvocab_checksums(&mut crafted);
        assert!(matches!(
            BvocabView::from_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
    }

    {
        let mut crafted = valid_dense_bin.clone();
        let off = dense_decode_off + 42 * 4;
        crafted[off..off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        restamp_bvocab_checksums(&mut crafted);
        assert!(matches!(
            BvocabView::from_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
    }

    let mut sparse_entries: Vec<(Vec<u8>, u32)> =
        (0u32..=255u32).map(|b| (vec![b as u8], b * 10_000 + 3)).collect();
    sparse_entries.push((b"ab".to_vec(), 4_000_000));
    let sparse_codec = BvocabCodec::try_from_rank_entries(&sparse_entries, u32::MAX).unwrap();
    let valid_sparse_bin = sparse_codec.to_bvocab_bytes();
    let s_id_len = u16::from_le_bytes([valid_sparse_bin[28], valid_sparse_bin[29]]) as usize;
    let s_delim_len = u16::from_le_bytes([valid_sparse_bin[30], valid_sparse_bin[31]]) as usize;
    let s_meta_padded = (s_id_len + s_delim_len + 3) & !3;
    let s_num_pieces = 257usize;
    let s_blob_len = u32::from_le_bytes(valid_sparse_bin[36..40].try_into().unwrap()) as usize;
    let s_blob_padded = (s_blob_len + 3) & !3;
    let sparse_decode_off = 64
        + s_meta_padded
        + 257 * 4
        + (s_num_pieces + 1) * 4
        + s_num_pieces * 4
        + s_blob_padded;

    {
        let mut crafted = valid_sparse_bin.clone();
        crafted[sparse_decode_off + 4..sparse_decode_off + 8]
            .copy_from_slice(&500u32.to_le_bytes());
        restamp_bvocab_checksums(&mut crafted);
        assert!(matches!(
            BvocabCodec::from_bvocab_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
    }

    {
        let mut crafted = valid_sparse_bin.clone();
        let mut p0 = [0u8; 8];
        let mut p1 = [0u8; 8];
        p0.copy_from_slice(&crafted[sparse_decode_off..sparse_decode_off + 8]);
        p1.copy_from_slice(&crafted[sparse_decode_off + 8..sparse_decode_off + 16]);
        crafted[sparse_decode_off..sparse_decode_off + 8].copy_from_slice(&p1);
        crafted[sparse_decode_off + 8..sparse_decode_off + 16].copy_from_slice(&p0);
        restamp_bvocab_checksums(&mut crafted);
        assert!(matches!(
            BvocabCodec::from_bvocab_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
    }

    {
        let mut crafted = valid_dense_bin;
        crafted[12..16].copy_from_slice(&0x10u32.to_le_bytes());
        restamp_bvocab_checksums(&mut crafted);
        assert_eq!(
            BvocabView::from_bytes(&crafted).unwrap_err(),
            BvocabError::UnsupportedFlags(0x10)
        );
    }
}

// ============================================================================
// Sub-Issue #37: Exhaustive SIMD == Scalar Bit-Exact Equivalence Tests (1,000+ Cases)
// ============================================================================

use babelea::tokenizer::simd_kernels::{
    active_simd_backend, batch_bloom40_marginal_gains, batch_bloom40_marginal_gains_scalar,
    batch_rank_popcnt_64b, batch_rank_popcnt_64b_scalar, gallop_skip_u32, gallop_skip_u32_scalar,
    rank_bit_512, rank_bit_512_scalar, rank_popcnt_64b, rank_popcnt_64b_scalar, BLOOM40_MASK,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[test]
fn simd_rank_popcnt_64b_and_batch_wavelet_bitplane_equivalence_over_1500_cases() {
    let _backend = active_simd_backend();
    let mut rng = SplitMix64(0x2026_1216_0037_0001);

    let mut patterns: Vec<[u8; 64]> = Vec::with_capacity(32);
    patterns.push([0x00; 64]);
    patterns.push([0xFF; 64]);
    patterns.push([0xAA; 64]);
    patterns.push([0x55; 64]);
    patterns.push([0x80; 64]);
    patterns.push([0x01; 64]);
    for _ in 0..26 {
        let mut blk = [0u8; 64];
        for chunk in blk.chunks_exact_mut(8) {
            chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
        patterns.push(blk);
    }

    let mut cases_checked = 0usize;
    for blk in &patterns {
        for byte_limit in 0..=80 {
            let got = rank_popcnt_64b(blk, byte_limit);
            let exp = rank_popcnt_64b_scalar(blk, byte_limit);
            assert_eq!(
                got, exp,
                "rank_popcnt_64b mismatch at byte_limit={byte_limit}"
            );
            cases_checked += 1;
        }
        for bit_limit in (0..=528).step_by(3) {
            assert_eq!(
                rank_bit_512(blk, bit_limit),
                rank_bit_512_scalar(blk, bit_limit),
                "rank_bit_512 mismatch at bit_limit={bit_limit}"
            );
            cases_checked += 1;
        }
    }

    let limits: Vec<usize> = (0..patterns.len()).map(|i| (i * 7) % 70).collect();
    for len in 0..=patterns.len() {
        let mut got = vec![0u32; len];
        let mut exp = vec![0u32; len];
        batch_rank_popcnt_64b(&patterns[..len], &limits[..len], &mut got);
        batch_rank_popcnt_64b_scalar(&patterns[..len], &limits[..len], &mut exp);
        assert_eq!(got, exp, "batch_rank_popcnt_64b mismatch at batch len={len}");
        cases_checked += 1;
    }
    assert!(cases_checked >= 5_000);
}

#[test]
fn simd_batch_bloom40_marginal_gains_equivalence_across_lengths_and_alignments() {
    let mut rng = SplitMix64(0x2026_1216_0037_0002);
    let mut arena = vec![0u64; 320];
    for slot in &mut arena {
        *slot = rng.next_u64();
    }

    let masks: &[u64] = &[
        0,
        1,
        1u64 << 39,
        BLOOM40_MASK,
        u64::MAX,
        0xDEAD_BEEF_CAFE_BABE,
        0x0000_00AA_55AA_55AA,
        0xFFFF_FF80_0000_0001,
    ];

    let mut total_cases = 0usize;
    let mut got_buf = [0xEEu8; 320];
    let mut exp_buf = [0xEEu8; 320];

    for &mask in masks {
        for align in 0..8usize {
            for len in 0..=137usize {
                let cands = &arena[align..align + len];
                let got = &mut got_buf[align..align + len];
                let exp = &mut exp_buf[align..align + len];
                got.fill(0xCC);
                exp.fill(0xCC);

                batch_bloom40_marginal_gains(mask, cands, got);
                batch_bloom40_marginal_gains_scalar(mask, cands, exp);

                assert_eq!(
                    got, exp,
                    "bloom40 mismatch at mask=0x{mask:016x}, align={align}, len={len}"
                );
                assert!(got.iter().all(|&v| v <= 40));
                total_cases += 1;
            }
        }
    }
    assert!(total_cases >= 8_000);
}

#[test]
fn simd_gallop_skip_u32_equivalence_across_1000_plus_lengths_alignments_and_unsigned_edges() {
    let mut rng = SplitMix64(0x2026_1216_0037_0003);

    let boundary_docs: &[u32] = &[
        0,
        0,
        1,
        2,
        15,
        16,
        17,
        255,
        0x7FFF_FFFE,
        0x7FFF_FFFF,
        0x7FFF_FFFF,
        0x8000_0000,
        0x8000_0000,
        0x8000_0001,
        0xFFFF_FFFE,
        u32::MAX,
    ];
    let probe_targets: &[u32] = &[
        0,
        1,
        2,
        3,
        15,
        16,
        17,
        18,
        0x7FFF_FFFE,
        0x7FFF_FFFF,
        0x8000_0000,
        0x8000_0001,
        0x8000_0002,
        0xFFFF_FFFE,
        u32::MAX,
    ];
    for start in 0..=boundary_docs.len() {
        for end in start..=boundary_docs.len() {
            let sub = &boundary_docs[start..end];
            for &t in probe_targets {
                let got = gallop_skip_u32(sub, t);
                let exp = gallop_skip_u32_scalar(sub, t);
                let std_pp = sub.partition_point(|&d| d < t);
                assert_eq!(got, exp, "boundary mismatch on sub={sub:?}, target=0x{t:08x}");
                assert_eq!(got, std_pp);
            }
        }
    }

    let mut arena = vec![0u32; 600];
    let mut acc = 0u64;
    for slot in &mut arena {
        let delta = match rng.next_u64() & 7 {
            0 => 0,
            1..=4 => (rng.next_u64() % 37) + 1,
            _ => (rng.next_u64() % 14_000_000) + 1,
        };
        acc = (acc + delta).min(u32::MAX as u64);
        *slot = acc as u32;
    }

    let mut total_queries = 0usize;
    for align in 0..8usize {
        for len in [
            0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 95,
            127, 128, 129, 191, 255, 256, 257, 384, 511, 512, 513,
        ] {
            let slice = &arena[align..align + len];
            for k in 0..16usize {
                let target = if len == 0 {
                    (k as u32) * 100
                } else if k == 0 {
                    slice[0].saturating_sub(1)
                } else if k == 15 {
                    slice[len - 1].saturating_add(1)
                } else {
                    let idx = ((rng.next_u64() as usize) % len).min(len - 1);
                    match k & 3 {
                        0 => slice[idx],
                        1 => slice[idx].saturating_sub(1),
                        2 => slice[idx].saturating_add(1),
                        _ => rng.next_u64() as u32,
                    }
                };
                let got = gallop_skip_u32(slice, target);
                let exp = gallop_skip_u32_scalar(slice, target);
                assert_eq!(
                    got, exp,
                    "gallop_skip_u32 mismatch at align={align}, len={len}, target={target}"
                );
                total_queries += 1;
            }
        }
    }
    assert!(total_queries >= 4_000);
}

#[test]
fn simd_adversarial_mismatched_buffers_usize_max_limits_and_uniform_duplicate_runs() {
    // 1. usize::MAX byte_limit / bit_limit clamping without overflow
    let ones = [0xFFu8; 64];
    assert_eq!(rank_popcnt_64b(&ones, usize::MAX), 512);
    assert_eq!(rank_bit_512(&ones, usize::MAX), 512);
    assert_eq!(rank_popcnt_64b(&ones, 0), 0);
    assert_eq!(rank_bit_512(&ones, 0), 0);

    // 2. Mismatched input/output slice lengths in batch_rank_popcnt_64b & batch_bloom40_marginal_gains
    //    must clamp safely to `min(len)` and NEVER overwrite trailing sentinel slots!
    let blocks = [[0xAAu8; 64]; 9];
    let short_limits = [8usize, 16, 64];
    let mut rank_out = [0xDEAD_BEEFu32; 7];
    let mut rank_exp = [0xDEAD_BEEFu32; 7];
    batch_rank_popcnt_64b(&blocks, &short_limits, &mut rank_out);
    batch_rank_popcnt_64b_scalar(&blocks, &short_limits, &mut rank_exp);
    assert_eq!(rank_out, rank_exp);
    assert_eq!(&rank_out[3..], &[0xDEAD_BEEF; 4]);

    let cands = [u64::MAX; 19];
    let mut bloom_out = [0x7Eu8; 25];
    let mut bloom_exp = [0x7Eu8; 25];
    batch_bloom40_marginal_gains(u64::MAX, &cands, &mut bloom_out);
    batch_bloom40_marginal_gains_scalar(u64::MAX, &cands, &mut bloom_exp);
    assert_eq!(bloom_out, bloom_exp);
    assert!(bloom_out[..19].iter().all(|&c| c == 40));
    assert!(bloom_out[19..].iter().all(|&c| c == 0x7E));

    // Shorter out_counts than candidates (exercises exact AVX2 8-wide + 4-wide + 3-tail cutoff)
    let mut short_out = [0x5Au8; 15];
    batch_bloom40_marginal_gains(0, &cands, &mut short_out);
    assert!(short_out.iter().all(|&c| c == 0));

    // 3. Uniform duplicate runs at unsigned boundaries in gallop_skip_u32
    for &val in &[0u32, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 73] {
            let run = vec![val; len];
            for &t in &[0u32, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
                assert_eq!(
                    gallop_skip_u32(&run, t),
                    run.partition_point(|&x| x < t),
                    "uniform run failed for val={val}, len={len}, target={t}"
                );
            }
        }
    }
}
