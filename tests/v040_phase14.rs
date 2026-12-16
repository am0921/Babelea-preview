//! Phase 14 (v0.4.0) Integration Tests:
//! - Sub-Issue #94: C-ABI / FFI zero-alloc draft tree & 25 KB vocab bitmask DFA.

use babelea::ffi::{
    babelea_dfa_handle_free, babelea_dfa_handle_new, babelea_dfa_vocab_mask,
    babelea_draft_handle_clear, babelea_draft_handle_free, babelea_draft_handle_new,
    babelea_draft_handle_push_fact, babelea_draft_propose, BabeleaDraftConfig, BabeleaDraftNode,
    BabeleaSpanInput, BABELEA_DFA_FREE_PROSE, BABELEA_DFA_GROUNDED_NUMERIC_OR_IDENTIFIER,
    BABELEA_DFA_SPAN_TAG_CITATION, BABELEA_DFA_VERBATIM_QUOTE, BABELEA_ERR_BUFFER_TOO_SMALL,
    BABELEA_ERR_INVALID_LEN, BABELEA_ERR_INVALID_STATE, BABELEA_ERR_NULL_PTR,
    BABELEA_MAX_TREE_NODES, BABELEA_OK, BABELEA_VOCAB_200K_WORDS,
};
use babelea::tokenizer::{O200kTokenizer, Tokenizer, O200K_DELIMITER};
use std::ptr;
use std::time::Instant;

#[inline]
fn bit_is_set(words: &[u64; BABELEA_VOCAB_200K_WORDS], token: u32) -> bool {
    let idx = token as usize;
    idx < 200_000 && ((words[idx >> 6] & (1u64 << (idx & 63))) != 0)
}

#[test]
fn ffi_draft_propose_roundtrip_and_clear() {
    let tok = O200kTokenizer::new();
    let f1 = tok.encode_text(
        "According to arXiv:2411.10666, SAM-Decoding achieves 2.3x lossless speedup.",
    );
    let f2 = tok.encode_text(
        "According to arXiv:2311.08252, REST builds retrieval draft trees without weights.",
    );
    let prefix = tok.encode_text("In our benchmark, According to arXiv:");

    let handle = babelea_draft_handle_new();
    assert!(!handle.is_null());

    unsafe {
        assert_eq!(
            babelea_draft_handle_push_fact(handle, f1.as_ptr(), f1.len()),
            BABELEA_OK
        );
        assert_eq!(
            babelea_draft_handle_push_fact(handle, f2.as_ptr(), f2.len()),
            BABELEA_OK
        );

        let cfg = BabeleaDraftConfig {
            min_suffix_len: 2,
            max_suffix_len: 8,
            max_depth: 12,
            max_branch: 4,
            max_nodes: 64,
        };
        let mut out_nodes = [BabeleaDraftNode::default(); BABELEA_MAX_TREE_NODES];
        let mut written = 0usize;

        let rc = babelea_draft_propose(
            handle,
            prefix.as_ptr(),
            prefix.len(),
            &cfg,
            out_nodes.as_mut_ptr(),
            out_nodes.len(),
            &mut written,
        );
        assert_eq!(rc, BABELEA_OK);
        assert!(written >= 6, "expected >= 6 draft nodes, got {written}");
        assert!(out_nodes[0].parent == -1 && out_nodes[0].depth == 1);

        // Default config via NULL cfg pointer must also succeed.
        let mut written_default = 0usize;
        let rc_def = babelea_draft_propose(
            handle,
            prefix.as_ptr(),
            prefix.len(),
            ptr::null(),
            out_nodes.as_mut_ptr(),
            out_nodes.len(),
            &mut written_default,
        );
        assert_eq!(rc_def, BABELEA_OK);
        assert!(written_default >= 6);

        // Buffer too small must fail closed and write 0 to out_written.
        let mut tiny = [BabeleaDraftNode::default(); 2];
        let mut tiny_written = 99usize;
        let rc_small = babelea_draft_propose(
            handle,
            prefix.as_ptr(),
            prefix.len(),
            &cfg,
            tiny.as_mut_ptr(),
            tiny.len(),
            &mut tiny_written,
        );
        assert_eq!(rc_small, BABELEA_ERR_BUFFER_TOO_SMALL);
        assert_eq!(tiny_written, 0);

        // Clear handle and verify empty proposal.
        assert_eq!(babelea_draft_handle_clear(handle), BABELEA_OK);
        let mut cleared_written = 42usize;
        assert_eq!(
            babelea_draft_propose(
                handle,
                prefix.as_ptr(),
                prefix.len(),
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                &mut cleared_written,
            ),
            BABELEA_OK
        );
        assert_eq!(cleared_written, 0);

        babelea_draft_handle_free(handle);
    }
}

#[test]
fn ffi_fail_closed_null_pointer_and_bounds_guards() {
    let dummy_tokens = [10u32, 20, 30];
    let mut out_nodes = [BabeleaDraftNode::default(); 16];
    let mut written = 123usize;
    let mut mask_words = [0u64; BABELEA_VOCAB_200K_WORDS];

    unsafe {
        // Freeing null pointers must be safe no-ops.
        babelea_draft_handle_free(ptr::null_mut());
        babelea_dfa_handle_free(ptr::null_mut());

        // Draft handle null/zero checks.
        assert_eq!(babelea_draft_handle_clear(ptr::null_mut()), BABELEA_ERR_NULL_PTR);
        assert_eq!(
            babelea_draft_handle_push_fact(ptr::null_mut(), dummy_tokens.as_ptr(), 3),
            BABELEA_ERR_NULL_PTR
        );

        let draft = babelea_draft_handle_new();
        assert!(!draft.is_null());
        assert_eq!(
            babelea_draft_handle_push_fact(draft, ptr::null(), 3),
            BABELEA_ERR_NULL_PTR
        );
        assert_eq!(
            babelea_draft_handle_push_fact(draft, dummy_tokens.as_ptr(), 0),
            BABELEA_ERR_INVALID_LEN
        );
        assert_eq!(
            babelea_draft_propose(
                ptr::null(),
                dummy_tokens.as_ptr(),
                3,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_NULL_PTR
        );
        assert_eq!(written, 0);
        assert_eq!(
            babelea_draft_propose(
                draft,
                ptr::null(),
                3,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_NULL_PTR
        );
        assert_eq!(
            babelea_draft_propose(
                draft,
                dummy_tokens.as_ptr(),
                0,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            ),
            BABELEA_ERR_INVALID_LEN
        );
        assert_eq!(
            babelea_draft_propose(
                draft,
                dummy_tokens.as_ptr(),
                3,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                0,
                &mut written,
            ),
            BABELEA_ERR_INVALID_LEN
        );
        assert_eq!(
            babelea_draft_propose(
                draft,
                dummy_tokens.as_ptr(),
                3,
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                ptr::null_mut(),
            ),
            BABELEA_ERR_NULL_PTR
        );
        babelea_draft_handle_free(draft);

        // DFA handle null/invalid checks.
        assert!(babelea_dfa_handle_new(ptr::null(), 1).is_null());
        let bad_utf8: [u8; 2] = [0xFF, 0xFE];
        let bad_span = BabeleaSpanInput {
            span_id_ptr: bad_utf8.as_ptr(),
            span_id_len: bad_utf8.len(),
            tokens_ptr: dummy_tokens.as_ptr(),
            tokens_len: dummy_tokens.len(),
            verbatim_ptr: b"hello".as_ptr(),
            verbatim_len: 5,
        };
        assert!(babelea_dfa_handle_new(&bad_span, 1).is_null());
        assert!(babelea_dfa_handle_new(&bad_span, 0).is_null());

        assert_eq!(
            babelea_dfa_vocab_mask(
                ptr::null(),
                BABELEA_DFA_FREE_PROSE,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_ERR_NULL_PTR
        );

        let tok = O200kTokenizer::new();
        let text = "Latency is 0.21 us in Babelea v0.4.0.";
        let toks = tok.encode_text(text);
        let good_span = BabeleaSpanInput {
            span_id_ptr: b"#s0".as_ptr(),
            span_id_len: 3,
            tokens_ptr: toks.as_ptr(),
            tokens_len: toks.len(),
            verbatim_ptr: text.as_ptr(),
            verbatim_len: text.len(),
        };
        let dfa = babelea_dfa_handle_new(&good_span, 1);
        assert!(!dfa.is_null());

        // Null output mask pointer
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_FREE_PROSE,
                ptr::null(),
                0,
                ptr::null_mut(),
                BABELEA_VOCAB_200K_WORDS,
            ),
            BABELEA_ERR_NULL_PTR
        );
        // Null recent_tokens with non-zero length
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_FREE_PROSE,
                ptr::null(),
                2,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_ERR_NULL_PTR
        );
        // Output buffer too small (< 3125 words)
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_FREE_PROSE,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                BABELEA_VOCAB_200K_WORDS - 1,
            ),
            BABELEA_ERR_BUFFER_TOO_SMALL
        );
        // Invalid state discriminant
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                99,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_ERR_INVALID_STATE
        );

        babelea_dfa_handle_free(dfa);
    }
}

#[test]
fn ffi_dfa_vocab_mask_and_sub_15us_roundtrip_latency() {
    let tok = O200kTokenizer::new();
    let s0_text = "Babelea v0.4.0 achieves 0.21 us draft lookup and 0.14 us DFA masking.";
    let s1_text = "According to arXiv:2411.10666, SAM-Decoding achieves 2.3x lossless speedup.";
    let s0_toks = tok.encode_text(s0_text);
    let s1_toks = tok.encode_text(s1_text);

    let spans = [
        BabeleaSpanInput {
            span_id_ptr: b"#s0".as_ptr(),
            span_id_len: 3,
            tokens_ptr: s0_toks.as_ptr(),
            tokens_len: s0_toks.len(),
            verbatim_ptr: s0_text.as_ptr(),
            verbatim_len: s0_text.len(),
        },
        BabeleaSpanInput {
            span_id_ptr: b"#s1".as_ptr(),
            span_id_len: 3,
            tokens_ptr: s1_toks.as_ptr(),
            tokens_len: s1_toks.len(),
            verbatim_ptr: s1_text.as_ptr(),
            verbatim_len: s1_text.len(),
        },
    ];

    let draft = babelea_draft_handle_new();
    assert!(!draft.is_null());

    unsafe {
        assert_eq!(
            babelea_draft_handle_push_fact(draft, s0_toks.as_ptr(), s0_toks.len()),
            BABELEA_OK
        );
        assert_eq!(
            babelea_draft_handle_push_fact(draft, s1_toks.as_ptr(), s1_toks.len()),
            BABELEA_OK
        );

        let dfa = babelea_dfa_handle_new(spans.as_ptr(), spans.len());
        assert!(!dfa.is_null());

        let mut mask_words = [0u64; BABELEA_VOCAB_200K_WORDS];
        let mut out_nodes = [BabeleaDraftNode::default(); BABELEA_MAX_TREE_NODES];
        let mut written = 0usize;

        // 1. FreeProse: delimiter token must be suppressed, regular tokens allowed.
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_FREE_PROSE,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_OK
        );
        assert!(!bit_is_set(&mask_words, O200K_DELIMITER));
        assert!(bit_is_set(&mask_words, s0_toks[0]));

        // 2. SpanTagCitation: valid span start token allowed, random prose suppressed.
        let cite_start = tok.encode_text("#s0")[0];
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_SPAN_TAG_CITATION,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_OK
        );
        assert!(bit_is_set(&mask_words, cite_start));
        assert!(!bit_is_set(&mask_words, O200K_DELIMITER));

        // 3. VerbatimQuote & GroundedNumericOrIdentifier must succeed cleanly.
        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_VERBATIM_QUOTE,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_OK
        );
        assert!(bit_is_set(&mask_words, s0_toks[0]));

        assert_eq!(
            babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_GROUNDED_NUMERIC_OR_IDENTIFIER,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            ),
            BABELEA_OK
        );
        let num_start = tok.encode_text("0.21")[0];
        assert!(bit_is_set(&mask_words, num_start));

        // 4. Latency check: combined draft_propose + dfa_vocab_mask roundtrip.
        let prefix = tok.encode_text("According to arXiv:");
        // Warm up caches.
        for _ in 0..32 {
            assert_eq!(
                babelea_draft_propose(
                    draft,
                    prefix.as_ptr(),
                    prefix.len(),
                    ptr::null(),
                    out_nodes.as_mut_ptr(),
                    out_nodes.len(),
                    &mut written,
                ),
                BABELEA_OK
            );
            assert_eq!(
                babelea_dfa_vocab_mask(
                    dfa,
                    BABELEA_DFA_SPAN_TAG_CITATION,
                    ptr::null(),
                    0,
                    mask_words.as_mut_ptr(),
                    mask_words.len(),
                ),
                BABELEA_OK
            );
        }

        const ITERS: u32 = 2_000;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let rc1 = babelea_draft_propose(
                draft,
                prefix.as_ptr(),
                prefix.len(),
                ptr::null(),
                out_nodes.as_mut_ptr(),
                out_nodes.len(),
                &mut written,
            );
            let rc2 = babelea_dfa_vocab_mask(
                dfa,
                BABELEA_DFA_SPAN_TAG_CITATION,
                ptr::null(),
                0,
                mask_words.as_mut_ptr(),
                mask_words.len(),
            );
            debug_assert_eq!(rc1, BABELEA_OK);
            debug_assert_eq!(rc2, BABELEA_OK);
        }
        let elapsed = t0.elapsed();
        let avg_us = elapsed.as_secs_f64() * 1_000_000.0 / (ITERS as f64);
        assert!(written > 0);
        // Release / optimized builds must stay well below 15 us per combined FFI roundtrip.
        #[cfg(not(debug_assertions))]
        assert!(
            avg_us < 15.0,
            "FFI combined roundtrip latency {avg_us:.2} us exceeded 15 us budget"
        );
        // Even in unoptimized debug builds, verify sane upper bound so regressions are caught.
        #[cfg(debug_assertions)]
        assert!(
            avg_us < 250.0,
            "FFI debug roundtrip latency {avg_us:.2} us unexpectedly high"
        );

        babelea_dfa_handle_free(dfa);
        babelea_draft_handle_free(draft);
    }
}

// ============================================================================
// Sub-Issue #95: WASM32-compatible 4KiB Paged Edge `.bpack` & `.bproof` Tests
// ============================================================================

#[test]
fn edge_paged_bpack_view_matches_full_bpack_within_300kb_budget() {
    use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions, PagedBpackEdgeView};
    use babelea::index::Index;
    use babelea::atomize::SentenceAtomizer;
    use babelea::ingest::ingest;
    use babelea::store::Store;
    use babelea::tokenizer::paged_backing::{
        as_corrupt_page_error, compute_page_fnv1a_list, VirtualByteFetcher,
        DEFAULT_WASM32_CACHE_PAGES, PAGE_SIZE,
    };

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    for i in 0..80 {
        let doc = format!(
            "Babelea edge shard fact #{i} records deterministic latency of {i}.21 us on wasm32 page {i}."
        );
        let _ = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, &doc, "edge", 20_804);
    }

    let bpack_bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let full = Bpack::from_bytes(bpack_bytes.clone()).expect("full Bpack::from_bytes");
    let page_hashes = compute_page_fnv1a_list(&bpack_bytes);

    let edge = PagedBpackEdgeView::open_with_wasm32_budget(
        VirtualByteFetcher::new(bpack_bytes.clone()),
        page_hashes,
    )
    .expect("PagedBpackEdgeView::open_with_wasm32_budget");

    assert_eq!(edge.num_facts(), full.num_facts());
    assert!(edge.num_facts() >= 80);
    // Cold open should fetch only the header/directory page(s), staying far under 300 KB.
    assert!(edge.pages_fetched() <= 2);
    assert!(edge.resident_cache_bytes() < 300 * 1024);
    assert_eq!(
        edge.backing().max_cache_bytes(),
        DEFAULT_WASM32_CACHE_PAGES * PAGE_SIZE
    );

    // Verify exact parity of FactMetaV2, contains_fact_id, and fact_tokens_into.
    let mut edge_toks = Vec::new();
    let mut full_toks = Vec::new();
    for dense_id in [0u32, edge.num_facts() / 2, edge.num_facts() - 1] {
        let m_edge = edge
            .fact_meta_v2(dense_id)
            .expect("edge fact_meta_v2")
            .expect("meta exists");
        let m_full = full.fact_meta_v2(dense_id).expect("full meta exists");
        assert_eq!(m_edge, m_full);
        assert!(edge
            .contains_fact_id(m_full.fact_id_hash)
            .expect("edge contains_fact_id"));

        assert!(edge
            .fact_tokens_into(dense_id, &mut edge_toks)
            .expect("edge fact_tokens_into"));
        full.fact_tokens_into(dense_id, &mut full_toks);
        assert_eq!(edge_toks, full_toks);
        assert!(!edge_toks.is_empty());
    }
    assert!(!edge
        .contains_fact_id(0xDEAD_BEEF_CAFE_BABEu64)
        .expect("missing fact id"));

    // Verify shard Bloom filter query via paged reads matches full Bpack.
    assert!(full.bloom_might_match_tokens(&edge_toks));
    assert!(edge
        .bloom_might_match_tokens(&edge_toks)
        .expect("edge bloom check"));
    assert!(edge.resident_cache_bytes() < 300 * 1024);

    // Inject a single-bit flip in the last page (if > 1 page) and verify fail-closed FNV-1a rejection.
    let total_pages = bpack_bytes.len().div_ceil(PAGE_SIZE);
    if total_pages >= 2 {
        let corrupt_page = total_pages - 1;
        let corrupt_off = corrupt_page * PAGE_SIZE;
        // Evict/reopen with corrupted final page so fetch hits FNV-1a verification.
        let mut corrupt_fetcher = VirtualByteFetcher::new(bpack_bytes.clone());
        corrupt_fetcher.flip_bit(corrupt_off, 0);
        let hashes = compute_page_fnv1a_list(&bpack_bytes);
        let corrupt_view = PagedBpackEdgeView::open_with_wasm32_budget(corrupt_fetcher, hashes)
            .expect("header page 0 is untouched");
        let err = corrupt_view
            .backing()
            .read_range(corrupt_off, 1)
            .expect_err("bit-flipped page must fail FNV-1a verification");
        let cpe = as_corrupt_page_error(&err).expect("downcast CorruptPageError");
        assert_eq!(cpe.page_index, corrupt_page);
    }
}

#[test]
fn edge_paged_bproof_excerpt_verification_without_filesystem() {
    use babelea::serve::bproof::{
        verify_bproof_excerpt_pages, BproofCertificate, BproofIssueParams, BproofSpanInput,
        BproofVerifyContext, BsrcMerkleTree,
    };
    use babelea::tokenizer::paged_backing::{
        compute_page_fnv1a_list, PagedCacheBacking, VirtualByteFetcher, PAGE_SIZE,
    };

    // Build a multi-page (32 KiB = 8 pages) virtual `.bsrc` image.
    let mut source = vec![b'A'; PAGE_SIZE * 8];
    let needle = b"Babelea Phase 14 WASM32 edge proof excerpt verified on page 5.";
    let span_start = PAGE_SIZE * 5 + 64;
    let span_end = span_start + needle.len();
    source[span_start..span_end].copy_from_slice(needle);

    let merkle = BsrcMerkleTree::build(&source);
    let cert = BproofCertificate::issue(
        &merkle,
        BproofIssueParams::default(),
        &[BproofSpanInput {
            fact_id: 42,
            byte_start: span_start,
            byte_len: needle.len(),
            trust_tier: 2,
        }],
    )
    .expect("issue BproofCertificate");

    let cert_bytes = cert.to_bytes();
    let parsed_cert = BproofCertificate::from_bytes(&cert_bytes).expect("parse BproofCertificate");

    // Edge client fetches ONLY page 5 via 4KiB PagedCacheBacking (< 300 KB budget, FNV-1a verified).
    let hashes = compute_page_fnv1a_list(&source);
    let backing = PagedCacheBacking::with_wasm32_budget(VirtualByteFetcher::new(source), hashes)
        .expect("PagedCacheBacking::with_wasm32_budget");
    let fetched = backing
        .fetch_verified_pages(&[5])
        .expect("fetch only page 5");
    assert_eq!(backing.pages_fetched(), 1);
    assert!(backing.resident_cache_bytes() <= PAGE_SIZE);

    let excerpt_refs: Vec<(u32, &[u8])> = fetched
        .iter()
        .map(|(idx, data)| (*idx, data.as_slice()))
        .collect();
    let ctx = BproofVerifyContext {
        expected_merkle_root: Some(merkle.root()),
        ..BproofVerifyContext::default()
    };
    let report = verify_bproof_excerpt_pages(&parsed_cert, &excerpt_refs, &ctx);
    assert!(
        report.valid,
        "edge paged bproof verification failed: {:?}",
        report.reject_reason
    );
}
