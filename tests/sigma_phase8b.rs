//! Integration tests for Babelea Sigma Phase 8B:
//! - Sub-Issue #36: Pure-Rust zero-dependency `no_std + alloc`-compatible `.bvocab` BPE codec (`BvocabCodec` & `BvocabView<'a>`)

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

#[test]
fn bvocab_o200k_exact_encode_and_decode_parity_across_ascii_japanese_code_and_numbers() {
    let entries = extract_o200k_rank_entries();
    let reference = O200kTokenizer::new();
    let codec = BvocabCodec::from_rank_entries(&entries, O200K_DELIMITER);

    assert_eq!(codec.vocab_size(), 199_998);
    assert_eq!(codec.delimiter(), O200K_DELIMITER);
    // All 199,998 - 256 = 199,742 multi-byte tokens in o200k_base have canonical binary merge rules.
    assert_eq!(codec.merge_rules().len(), 199_998 - 256);

    let bin = codec.to_bvocab_bytes();
    assert_eq!(&bin[0..8], &BVOCAB_MAGIC);
    let view = BvocabView::from_bytes(&bin).expect("valid zero-copy BvocabView");
    assert_eq!(view.num_pieces(), 199_998);
    assert_eq!(view.num_merges(), 199_998 - 256);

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
        // Test every byte_limit 0..=80 (32 * 81 = 2,592 cases)
        for byte_limit in 0..=80 {
            let got = rank_popcnt_64b(blk, byte_limit);
            let exp = rank_popcnt_64b_scalar(blk, byte_limit);
            assert_eq!(
                got, exp,
                "rank_popcnt_64b mismatch at byte_limit={byte_limit}"
            );
            cases_checked += 1;
        }
        // Test sub-byte Wavelet Matrix bit_limit 0..=528
        for bit_limit in (0..=528).step_by(3) {
            assert_eq!(
                rank_bit_512(blk, bit_limit),
                rank_bit_512_scalar(blk, bit_limit),
                "rank_bit_512 mismatch at bit_limit={bit_limit}"
            );
            cases_checked += 1;
        }
    }

    // Batch bitplane Wavelet Matrix sweep across varying batch lengths 0..=64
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
    // Oversized backing buffer so we slice across unaligned offsets 0..=15
    let mut arena = vec![0u64; 320];
    for slot in &mut arena {
        // Deliberately include arbitrary noisy bits in upper 24 bits (40..64) to verify 40-bit masking
        *slot = rng.next_u64();
    }

    let masks: &[u64] = &[
        0,
        1,
        1u64 << 39,
        BLOOM40_MASK,
        u64::MAX, // upper 24 bits set: must still clamp to 40-bit Bloom domain (max count <= 40)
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

    // 1. Unsigned 32-bit MSB sign-bit boundary regression array (0x7FFF_FFFF -> 0x8000_0000 -> u32::MAX)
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

    // 2. Exhaustive lengths (0..=265) and alignments (0..8) with duplicates + full u32 spectrum
    let mut arena = vec![0u32; 600];
    let mut acc = 0u64;
    for slot in &mut arena {
        // Step spans full 32-bit unsigned space including >= 0x8000_0000 and occasional 0-step duplicates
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
            // Probe below min, exact hits, mid-gaps, and above max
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

// ============================================================================
// Sub-Issue #38: 4KiB PagedCacheBacking, <300KB wasm32 Budget & FNV-1a Tests
// ============================================================================

use babelea::tokenizer::paged_backing::{
    as_corrupt_page_error, compute_page_fnv1a_list, PageFetcher, PagedCacheBacking,
    VirtualByteFetcher, DEFAULT_WASM32_CACHE_PAGES, PAGE_SIZE,
};
use std::borrow::Cow;
use std::io;

#[test]
fn paged_backing_4mib_virtual_bpack_bsrc_fetches_only_touched_4kib_pages_under_300kb_budget() {
    // 4 MiB + 1,337 bytes = 4,195,641 bytes = 1,025 4KiB pages (1,024 full + 1 partial 1,337B tail page)
    let total_len = 4 * 1024 * 1024 + 1337;
    let mut virtual_image = vec![0u8; total_len];
    for (idx, b) in virtual_image.iter_mut().enumerate() {
        *b = ((idx.wrapping_mul(73) ^ (idx >> 9)) & 0xFF) as u8;
    }

    // Stamp realistic virtual .bpack v2 header + section directory in page 0
    let fact_meta_off: usize = PAGE_SIZE * 128 - 28; // straddles pages 127 and 128 (64B record)
    let postings_off: usize = PAGE_SIZE * 512 + 64; // inside page 512
    let bsrc_span_off: usize = PAGE_SIZE * 900 - 45; // straddles pages 899, 900, 901
    let verbatim_text = "Babelea Σ Phase 8B: 4KiB PagedCacheBacking オンデマンド省メモリ検証 (wasm32 < 300KB) — ".repeat(60);
    let bsrc_span_len = verbatim_text.len();
    assert!(bsrc_span_len > PAGE_SIZE && bsrc_span_len < PAGE_SIZE * 2);

    virtual_image[0..8].copy_from_slice(b"BPACK\x00\x02\x00");
    virtual_image[8..16].copy_from_slice(&(fact_meta_off as u64).to_le_bytes());
    virtual_image[16..24].copy_from_slice(&(postings_off as u64).to_le_bytes());
    virtual_image[24..32].copy_from_slice(&(bsrc_span_off as u64).to_le_bytes());
    virtual_image[32..40].copy_from_slice(&(bsrc_span_len as u64).to_le_bytes());

    let mut expected_meta = [0u8; 64];
    for (i, slot) in expected_meta.iter_mut().enumerate() {
        *slot = (0xA0 + i as u8) ^ 0x3C;
    }
    virtual_image[fact_meta_off..fact_meta_off + 64].copy_from_slice(&expected_meta);

    let expected_posting_hdr = [0xDE, 0xAD, 0xBE, 0xEF, 0x42, 0x00, 0x10, 0x20, 0x99, 0x88, 0x77, 0x66];
    virtual_image[postings_off..postings_off + 12].copy_from_slice(&expected_posting_hdr);
    virtual_image[bsrc_span_off..bsrc_span_off + bsrc_span_len]
        .copy_from_slice(verbatim_text.as_bytes());
    virtual_image[total_len - 8..total_len].copy_from_slice(b"BSRC_END");

    let page_hashes = compute_page_fnv1a_list(&virtual_image);
    assert_eq!(page_hashes.len(), 1025);

    let backing = PagedCacheBacking::with_wasm32_budget(
        VirtualByteFetcher::new(virtual_image.clone()),
        page_hashes,
    )
    .expect("construct wasm32-budget PagedCacheBacking");

    // Verify strict < 300KB wasm32 cache memory budget
    assert_eq!(backing.max_pages(), DEFAULT_WASM32_CACHE_PAGES);
    assert!(
        backing.max_cache_bytes() < 300 * 1024,
        "max_cache_bytes={} exceeded 300KB",
        backing.max_cache_bytes()
    );
    assert_eq!(backing.pages_fetched(), 0);

    // Zero-length read must touch 0 pages
    let empty = backing.read_range(PAGE_SIZE * 300, 0).unwrap();
    assert!(empty.is_empty());
    assert_eq!(backing.pages_fetched(), 0);

    // 1. Cold-open header & section directory (touches page 0 -> 1 page)
    let hdr = backing.read_range(0, 64).unwrap();
    assert_eq!(&hdr[0..8], b"BPACK\x00\x02\x00");
    let parsed_meta_off = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
    let parsed_post_off = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
    let parsed_bsrc_off = u64::from_le_bytes(hdr[24..32].try_into().unwrap()) as usize;
    let parsed_bsrc_len = u64::from_le_bytes(hdr[32..40].try_into().unwrap()) as usize;
    assert_eq!(backing.pages_fetched(), 1);

    // 2. Read 12B BlockSkipEntry in page 512 (+1 = 2 pages)
    let post = backing.read_range(parsed_post_off, 12).unwrap();
    assert_eq!(&post[..], &expected_posting_hdr);
    assert_eq!(backing.pages_fetched(), 2);

    // 3. Read 64B FactMetaV2 straddling 4KiB boundary between pages 127 & 128 (+2 = 4 pages)
    let meta = backing.read_range(parsed_meta_off, 64).unwrap();
    assert_eq!(&meta[..], &expected_meta);
    assert_eq!(backing.pages_fetched(), 4);

    // 4. Promote 3-page cross-boundary .bsrc verbatim UTF-8 span (pages 899, 900, 901 -> +3 = 7 pages)
    let bsrc_bytes = backing.read_range(parsed_bsrc_off, parsed_bsrc_len).unwrap();
    assert_eq!(std::str::from_utf8(&bsrc_bytes).unwrap(), verbatim_text);
    assert_eq!(backing.pages_fetched(), 7);

    // 5. Read final partial tail page 1024 (+1 = 8 pages total out of 1,025 pages!)
    let tail = backing.read_range(total_len - 8, 8).unwrap();
    assert_eq!(&tail[..], b"BSRC_END");
    assert_eq!(backing.pages_fetched(), 8);
    assert!(backing.resident_cache_bytes() <= 8 * PAGE_SIZE);
    assert!(backing.resident_cache_bytes() < 300 * 1024);

    // 6. Repeat full query sequence: must incur ZERO new physical page fetches!
    let hits_before = backing.cache_hits();
    assert_eq!(&backing.read_range(0, 64).unwrap()[0..8], b"BPACK\x00\x02\x00");
    assert_eq!(&backing.read_range(parsed_meta_off, 64).unwrap()[..], &expected_meta);
    assert_eq!(
        std::str::from_utf8(&backing.read_range(parsed_bsrc_off, parsed_bsrc_len).unwrap())
            .unwrap(),
        verbatim_text
    );
    assert_eq!(backing.pages_fetched(), 8);
    assert!(backing.cache_hits() >= hits_before + 6);
    assert_eq!(
        backing.fetcher().fetch_history(),
        vec![0, 512, 127, 128, 899, 900, 901, 1024]
    );
}

#[test]
fn paged_backing_bounded_clock_eviction_cross_boundary_sweeps_and_single_bit_flip_errors() {
    let total_len = PAGE_SIZE * 24 + 777;
    let raw: Vec<u8> = (0..total_len)
        .map(|i| ((i.wrapping_mul(197) + 17) & 0xFF) as u8)
        .collect();
    let hashes = compute_page_fnv1a_list(&raw);

    // Small 4-page Clock cache (16 KiB) exercising continuous eviction and cross-4KiB stitching
    let mut backing = PagedCacheBacking::new(
        VirtualByteFetcher::new(raw.clone()),
        4,
        Some(hashes.clone()),
    )
    .unwrap();

    let spans: &[(usize, usize)] = &[
        (0, 1),
        (0, PAGE_SIZE),
        (1, PAGE_SIZE - 1),
        (PAGE_SIZE - 1, 2),                 // 2-byte straddle across page 0..1
        (PAGE_SIZE * 2 - 17, PAGE_SIZE + 39), // 3-page straddle across pages 1..=3
        (PAGE_SIZE * 5, PAGE_SIZE * 3),     // exact 3-page aligned read (exceeds 4-page cache with prior)
        (PAGE_SIZE * 10 - 1, PAGE_SIZE * 4 + 2), // 6-page span! Larger than cache capacity (4 pages)!
        (PAGE_SIZE * 23 + 500, PAGE_SIZE - 500 + 777), // straddles page 23 into partial tail page 24
        (total_len, 0),                     // empty slice at exact EOF
    ];

    for &(off, len) in spans {
        let got = backing.read_range(off, len).unwrap();
        assert_eq!(&got[..], &raw[off..off + len], "mismatch on span ({off}, {len})");
        assert!(backing.resident_pages() <= 4);
        assert!(backing.resident_cache_bytes() <= 4 * PAGE_SIZE);
    }
    assert!(backing.cache_evictions() > 0);

    // Verify read_range_mut zero-copy Borrowed vs cross-page Owned
    {
        let single = backing.read_range_mut(PAGE_SIZE * 3 + 12, 100).unwrap();
        assert!(matches!(single, Cow::Borrowed(_)));
        assert_eq!(&single[..], &raw[PAGE_SIZE * 3 + 12..PAGE_SIZE * 3 + 112]);
    }
    {
        let cross = backing.read_range_mut(PAGE_SIZE * 4 - 8, 24).unwrap();
        assert!(matches!(cross, Cow::Owned(_)));
        assert_eq!(&cross[..], &raw[PAGE_SIZE * 4 - 8..PAGE_SIZE * 4 + 16]);
    }

    // Out-of-bounds and usize::MAX overflow guards
    assert_eq!(
        backing.read_range(total_len + 1, 1).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        backing.read_range(total_len - 4, 5).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        backing.read_range(16, usize::MAX).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );

    // Exhaustive single-bit flip detection across all 8 bit positions (0..8), interior & tail pages
    for bit in 0u8..8u8 {
        for &corrupt_offset in &[
            PAGE_SIZE * 7,                   // first byte of page 7
            PAGE_SIZE * 14 + 2047,           // midpoint of page 14
            PAGE_SIZE * 19 + PAGE_SIZE - 1,  // last byte of page 19
            PAGE_SIZE * 24 + 776,            // final byte of partial tail page 24
        ] {
            let expected_page = corrupt_offset / PAGE_SIZE;
            let mut fetcher = VirtualByteFetcher::new(raw.clone());
            fetcher.flip_bit(corrupt_offset, bit);
            let verifier =
                PagedCacheBacking::new(fetcher, 4, Some(hashes.clone())).unwrap();

            // Read a cross-boundary range that touches `expected_page`
            let probe_start = corrupt_offset.saturating_sub(32);
            let probe_len = (total_len - probe_start).min(64);
            let err = verifier.read_range(probe_start, probe_len).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            let cpe = as_corrupt_page_error(&err).expect("must wrap CorruptPageError");
            assert_eq!(cpe.page_index, expected_page);
            assert_eq!(cpe.expected_fnv1a, hashes[expected_page]);
            assert_ne!(cpe.actual_fnv1a, cpe.expected_fnv1a);
            assert!(
                !verifier.is_page_resident(expected_page),
                "corrupt page {expected_page} must never enter resident cache"
            );
        }
    }
}

#[test]
fn phase8b_end_to_end_paged_bvocab_simd_bloom40_and_wand_gallop_pipeline() {
    // Build a compact pure-Rust .bvocab codec, embed it alongside sorted posting skip IDs and
    // 40-bit content Bloom masks inside a multi-megabyte virtual pack, and query only touched 4KiB pages.
    let mut entries: Vec<(Vec<u8>, u32)> = (0u32..=255u32).map(|b| (vec![b as u8], b)).collect();
    entries.push((b"Babelea".to_vec(), 256));
    entries.push((b" Sigma".to_vec(), 257));
    entries.push((b" Paged".to_vec(), 258));
    let codec = BvocabCodec::try_from_rank_entries(&entries, 999)
        .unwrap()
        .with_id("sigma-e2e:1");
    let bvocab_bytes = codec.to_bvocab_bytes();

    let total_len = 2 * 1024 * 1024; // 2 MiB = 512 x 4KiB pages
    let mut image = vec![0u8; total_len];

    // Place .bvocab across page boundary at page 40 (offset 40 * 4096 - 300)
    let vocab_off = PAGE_SIZE * 40 - 300;
    image[vocab_off..vocab_off + bvocab_bytes.len()].copy_from_slice(&bvocab_bytes);

    // Place 64 sorted u32 WAND block last_doc IDs + 64 u64 40-bit Bloom masks at page 300
    let skip_off = PAGE_SIZE * 300 + 128;
    for k in 0u32..64u32 {
        let doc_id = (k + 1) * 128 - 1;
        let off = skip_off + (k as usize) * 4;
        image[off..off + 4].copy_from_slice(&doc_id.to_le_bytes());
    }
    let bloom_off = skip_off + 64 * 4;
    for k in 0u64..64u64 {
        let b40 = ((1u64 << (k % 40)) | (1u64 << ((k * 7 + 3) % 40))) & BLOOM40_MASK;
        let off = bloom_off + (k as usize) * 8;
        image[off..off + 8].copy_from_slice(&b40.to_le_bytes());
    }

    let hashes = compute_page_fnv1a_list(&image);
    let backing = PagedCacheBacking::with_wasm32_budget(VirtualByteFetcher::new(image), hashes)
        .expect("valid 2MiB PagedCacheBacking");

    // 1. Fetch & mount zero-copy BvocabView from cross-page slice
    let vocab_slice = backing.read_range(vocab_off, bvocab_bytes.len()).unwrap();
    let view = BvocabView::from_bytes(&vocab_slice).unwrap();
    let q_tokens = view.encode_text("Babelea Sigma Paged");
    assert_eq!(q_tokens, vec![256, 257, 258]);
    assert_eq!(view.decode_tokens(&q_tokens), "Babelea Sigma Paged");

    // 2. Fetch WAND skip list & Bloom40 block from page 300 and run SIMD kernels
    let skip_bytes = backing.read_range(skip_off, 64 * 4 + 64 * 8).unwrap();
    let skip_ids: Vec<u32> = skip_bytes[..64 * 4]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let blooms: Vec<u64> = skip_bytes[64 * 4..]
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let block_idx = gallop_skip_u32(&skip_ids, 2000);
    assert_eq!(block_idx, 15); // (15 + 1) * 128 - 1 = 2047 >= 2000, while block 14 ends at 1919

    let mut gains = vec![0u8; blooms.len()];
    batch_bloom40_marginal_gains((1u64 << 15) | (1u64 << 28), &blooms, &mut gains);
    assert_eq!(gains[15], 2);

    // Only touched the handful of pages holding .bvocab and page 300 out of 512 total pages!
    assert!(backing.pages_fetched() <= 4);
    assert!(backing.resident_cache_bytes() < 300 * 1024);
    assert_eq!(backing.total_pages(), 512);
    let _ = PageFetcher::total_len(backing.fetcher());
}
