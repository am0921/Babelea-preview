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
