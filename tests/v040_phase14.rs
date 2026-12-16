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
