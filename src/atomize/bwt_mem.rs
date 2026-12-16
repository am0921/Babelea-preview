//! Tokenizer-Free Backward Maximal Exact Match (`BwtMem`) empirical Shannon
//! surprisal kernel over [`BfmiIndex`] (Phase 5A, Sub-Issue #11).
//!
//! Given an arbitrary UTF-8 query `q`, extracts all maximal exact matching UTF-8
//! substrings `q[i..j]` against `.bfmi` with zero dictionary or BPE boundary rules,
//! pruning every non-maximal contained match via monotone right-endpoint galloping.
//! Each MEM carries its inclusive BWT interval `[sp, ep]`, exact corpus frequency
//! `c = ep - sp + 1`, and empirical Shannon surprisal:
//!
//! $$\text{char\_len}(q[i..j])^\gamma \cdot \max\!\left(0.0,\; \log_2\!\left(\frac{N_{\text{bytes}}}{c}\right) - \tau\right)$$

use crate::atomize::bfmi::BfmiIndex;
use crate::bpack::BpackHit;
use std::collections::HashMap;

/// Hyperparameters for empirical Shannon surprisal scoring and `dense_id` ranking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BwtMemConfig {
    /// Superlinear character-length exponent $\gamma$ rewarding contiguous multi-character MEMs.
    pub gamma: f64,
    /// Minimum information threshold $\tau$ (in bits) discounting high-frequency stop fragments.
    pub tau: f64,
    /// Maximum BWT interval width `c = ep - sp + 1` probed during `locate` ranking.
    pub max_locate_freq: usize,
}

impl Default for BwtMemConfig {
    fn default() -> Self {
        Self {
            gamma: 1.35,
            tau: 2.0,
            max_locate_freq: 256,
        }
    }
}

/// One Maximal Exact Match (`q[byte_range.0..byte_range.1]`) extracted from `.bfmi`.
#[derive(Clone, Debug, PartialEq)]
pub struct BwtMem {
    /// Byte span `(i, j)` inside the UTF-8 query string `q` (`q.is_char_boundary(i) && q.is_char_boundary(j)`).
    pub byte_range: (usize, usize),
    /// Number of Unicode scalar values in `q[i..j]`.
    pub char_len: usize,
    /// Inclusive BWT start row (`sp <= ep`).
    pub sp: usize,
    /// Inclusive BWT end row (`c = ep - sp + 1`).
    pub ep: usize,
    /// Exact corpus occurrence frequency `c = ep - sp + 1`.
    pub corpus_freq: usize,
    /// Empirical Shannon surprisal contribution of this MEM.
    pub surprisal: f64,
}

impl BwtMem {
    /// Matched UTF-8 slice `&query[i..j]`.
    #[inline]
    pub fn as_str<'a>(&self, query: &'a str) -> &'a str {
        &query[self.byte_range.0..self.byte_range.1]
    }

    /// Byte length `j - i` of the matched substring.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_range.1 - self.byte_range.0
    }
}

/// Ranked `.bpack` `dense_id` hit scored by the tokenizer-free BWT-MEM surprisal kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BwtMemHit {
    pub dense_id: u32,
    pub score: f64,
    pub matched_mems: usize,
    pub matched_chars: usize,
}

#[inline]
fn backward_step_utf8_char(
    bfmi: &BfmiIndex,
    mut sp: usize,
    mut ep: usize,
    char_bytes: &[u8],
) -> (usize, usize) {
    for &b in char_bytes.iter().rev() {
        (sp, ep) = bfmi.backward_step(sp, ep, b);
        if sp >= ep {
            return (0, 0);
        }
    }
    (sp, ep)
}

#[inline]
fn substring_occurs(
    bfmi: &BfmiIndex,
    q_bytes: &[u8],
    char_bounds: &[usize],
    c_start: usize,
    c_end: usize,
) -> bool {
    let slice = &q_bytes[char_bounds[c_start]..char_bounds[c_end]];
    let (sp, ep) = bfmi.search_interval(slice);
    sp < ep
}

/// Compute empirical Shannon surprisal $\text{char\_len}^\gamma \cdot \max(0.0, \log_2(N_{\text{bytes}} / c) - \tau)$.
#[inline]
pub fn empirical_shannon_surprisal(
    char_len: usize,
    n_bytes: u64,
    corpus_freq: usize,
    gamma: f64,
    tau: f64,
) -> f64 {
    if char_len == 0 || n_bytes == 0 || corpus_freq == 0 {
        return 0.0;
    }
    let info_bits = ((n_bytes as f64) / (corpus_freq as f64)).log2() - tau;
    if info_bits <= 0.0 {
        0.0
    } else {
        (char_len as f64).powf(gamma) * info_bits
    }
}

/// Extract all UTF-8 character-aligned Maximal Exact Matches (`BwtMem`) of `query`
/// against `bfmi` in query-left-to-right order, pruning all non-maximal contained matches.
pub fn extract_bwt_mems(bfmi: &BfmiIndex, query: &str, cfg: &BwtMemConfig) -> Vec<BwtMem> {
    if query.is_empty() || bfmi.bsrc_text_len() == 0 {
        return Vec::new();
    }

    let q_bytes = query.as_bytes();
    let mut char_bounds: Vec<usize> = query.char_indices().map(|(i, _)| i).collect();
    char_bounds.push(query.len());
    let num_chars = char_bounds.len() - 1;
    let n_bytes = bfmi.bsrc_text_len();

    let mut rev_mems: Vec<BwtMem> = Vec::new();
    let mut r = num_chars;

    while r > 0 {
        let (mut sp, mut ep) = bfmi.full_interval();
        let mut l = r;

        while l > 0 {
            let ch_bytes = &q_bytes[char_bounds[l - 1]..char_bounds[l]];
            let (nsp, nep) = backward_step_utf8_char(bfmi, sp, ep, ch_bytes);
            if nsp >= nep {
                break;
            }
            sp = nsp;
            ep = nep;
            l -= 1;
        }

        if l == r {
            // Even single character `r - 1` does not occur in corpus; skip across it.
            r -= 1;
            continue;
        }

        let char_len = r - l;
        let corpus_freq = ep - sp;
        let surprisal =
            empirical_shannon_surprisal(char_len, n_bytes, corpus_freq, cfg.gamma, cfg.tau);
        rev_mems.push(BwtMem {
            byte_range: (char_bounds[l], char_bounds[r]),
            char_len,
            sp,
            ep: ep - 1,
            corpus_freq,
            surprisal,
        });

        if l == 0 {
            // Reached start of query; every suffix ending `< r` is strictly contained in `q[0..r]`.
            break;
        }

        // Gallop + binary search for the largest `r_next < r` where `q[char(l - 1) .. char(r_next)]`
        // occurs in `bfmi`, skipping all intermediate non-maximal contained right endpoints.
        let pivot = l - 1;
        if !substring_occurs(bfmi, q_bytes, &char_bounds, pivot, pivot + 1) {
            // Character at `l - 1` is absent from corpus; jump directly before it.
            r = pivot;
            continue;
        }

        let max_r_excl = r; // strictly `< r`
        let mut step = 1usize;
        let mut ok_hi = pivot + 1;
        let mut fail_lo = max_r_excl;

        while pivot.saturating_add(step) < max_r_excl {
            let probe = pivot + step;
            if probe > ok_hi && substring_occurs(bfmi, q_bytes, &char_bounds, pivot, probe) {
                ok_hi = probe;
            } else if probe > ok_hi {
                fail_lo = probe;
                break;
            }
            step = step.saturating_mul(2);
        }

        // Binary search exact right boundary in `[ok_hi, fail_lo)`.
        let mut lo = ok_hi;
        let mut hi = fail_lo;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if substring_occurs(bfmi, q_bytes, &char_bounds, pivot, mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        r = lo;
    }

    rev_mems.reverse();
    rev_mems
}

/// Total empirical Shannon surprisal of `query` across all extracted MEMs.
pub fn query_bwt_mem_surprisal(bfmi: &BfmiIndex, query: &str, cfg: &BwtMemConfig) -> f64 {
    extract_bwt_mems(bfmi, query, cfg)
        .iter()
        .map(|m| m.surprisal)
        .sum()
}

/// Rank `.bpack` `dense_id`s for arbitrary UTF-8 `query` using tokenizer-free BWT-MEM
/// empirical Shannon surprisal over `bfmi`.
pub fn rank_dense_ids_bwt_mem(
    bfmi: &BfmiIndex,
    query: &str,
    cfg: &BwtMemConfig,
    top_k: usize,
) -> Vec<BwtMemHit> {
    if query.is_empty() || top_k == 0 {
        return Vec::new();
    }
    let mems = extract_bwt_mems(bfmi, query, cfg);
    if mems.is_empty() {
        return Vec::new();
    }

    // (accumulated_score, matched_mems, matched_chars)
    let mut acc: HashMap<u32, (f64, usize, usize)> = HashMap::new();
    for mem in &mems {
        if mem.surprisal <= 0.0 || mem.corpus_freq > cfg.max_locate_freq {
            continue;
        }
        // Reject pure-whitespace MEMs when attributing document evidence so accidental
        // multi-space runs do not outrank lexical content.
        if mem.as_str(query).chars().all(char::is_whitespace) {
            continue;
        }
        let dense_ids = bfmi.locate_interval_dense_ids(
            mem.sp,
            mem.ep + 1,
            mem.byte_len(),
            cfg.max_locate_freq,
        );
        for dense_id in dense_ids {
            let entry = acc.entry(dense_id).or_insert((0.0, 0, 0));
            entry.0 += mem.surprisal;
            entry.1 += 1;
            entry.2 += mem.char_len;
        }
    }

    let mut hits: Vec<BwtMemHit> = acc
        .into_iter()
        .map(|(dense_id, (score, matched_mems, matched_chars))| BwtMemHit {
            dense_id,
            score,
            matched_mems,
            matched_chars,
        })
        .collect();

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.matched_chars.cmp(&a.matched_chars))
            .then_with(|| a.dense_id.cmp(&b.dense_id))
    });
    if hits.len() > top_k {
        hits.truncate(top_k);
    }
    hits
}

/// Fuse token-space Block-Max WAND hits with tokenizer-free BWT-MEM surprisal hits
/// (`fused_score = wand_norm + mem_weight * mem_norm`), returning `(dense_id, score)` pairs.
pub fn fuse_wand_and_bwt_mem_hits(
    wand_hits: &[BpackHit],
    mem_hits: &[BwtMemHit],
    mem_weight: f64,
    top_k: usize,
) -> Vec<(u32, f64)> {
    if top_k == 0 {
        return Vec::new();
    }
    let max_wand = wand_hits
        .iter()
        .map(|h| h.score)
        .fold(0.0f64, f64::max)
        .max(1e-9);
    let max_mem = mem_hits
        .iter()
        .map(|h| h.score)
        .fold(0.0f64, f64::max)
        .max(1e-9);

    let mut combined: HashMap<u32, f64> = HashMap::new();
    for h in wand_hits {
        if h.score.is_finite() && h.score > 0.0 {
            *combined.entry(h.dense_id).or_insert(0.0) += h.score / max_wand;
        }
    }
    let w = if mem_weight.is_finite() && mem_weight > 0.0 {
        mem_weight
    } else {
        0.0
    };
    for m in mem_hits {
        if m.score.is_finite() && m.score > 0.0 {
            *combined.entry(m.dense_id).or_insert(0.0) += w * (m.score / max_mem);
        }
    }

    let mut out: Vec<(u32, f64)> = combined.into_iter().collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if out.len() > top_k {
        out.truncate(top_k);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force $O(|Q|^3)$ oracle enumerating all maximal exact UTF-8 substrings of `q` in `corpus`.
    fn brute_force_mems(corpus: &str, q: &str) -> Vec<(usize, usize, usize)> {
        let mut bounds: Vec<usize> = q.char_indices().map(|(i, _)| i).collect();
        bounds.push(q.len());
        let m = bounds.len() - 1;
        let mut all_matching = Vec::new();
        for a in 0..m {
            for b in (a + 1)..=m {
                let sub = &q[bounds[a]..bounds[b]];
                let freq = corpus.matches(sub).count(); // non-overlapping count? No, BWT counts overlapping too!
                let _ = freq;
                // Count all (possibly overlapping) byte occurrences in corpus:
                let mut c = 0usize;
                let mut start = 0usize;
                while let Some(pos) = corpus[start..].find(sub) {
                    c += 1;
                    start += pos + 1;
                    while start < corpus.len() && !corpus.is_char_boundary(start) {
                        start += 1;
                    }
                }
                if c > 0 {
                    all_matching.push((a, b, bounds[a], bounds[b], c));
                }
            }
        }
        let mut maximal = Vec::new();
        for &(a, b, bi, bj, c) in &all_matching {
            let contained = all_matching
                .iter()
                .any(|&(a2, b2, _, _, _)| a2 <= a && b <= b2 && (a2 < a || b < b2));
            if !contained {
                maximal.push((bi, bj, c));
            }
        }
        maximal
    }

    #[test]
    fn mem_extraction_matches_bruteforce_oracle_with_zero_contained_substrings() {
        let corpus = "abcde bcdf xbcdy aaaaaaaaa東京特許許可局 LiFePO4_v2";
        let bfmi = BfmiIndex::from_bytes(BfmiIndex::compile_to_bytes(
            corpus,
            &[(0, corpus.len())],
        ))
        .unwrap();
        let cfg = BwtMemConfig::default();

        let queries = [
            "xbcde",
            "baaaaaaaa",
            "東京特許庁と許可局",
            "ZZZ_LiFePO4_v3",
            "unseen",
            corpus,
        ];
        for q in queries {
            let got: Vec<(usize, usize, usize)> = extract_bwt_mems(&bfmi, q, &cfg)
                .into_iter()
                .map(|m| {
                    assert_eq!(m.corpus_freq, m.ep - m.sp + 1);
                    (m.byte_range.0, m.byte_range.1, m.corpus_freq)
                })
                .collect();
            let expected = brute_force_mems(corpus, q);
            assert_eq!(got, expected, "MEM mismatch on query {q:?}");
        }
    }
}
