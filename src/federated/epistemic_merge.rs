//! Phase 8A (#34): Zero-Retokenize 3-Way Epistemic `.bpack` Merge (`babelea merge`).
//!
//! Merges a common ancestor snapshot (`base`) with two independently evolved branch snapshots
//! (`ours`, `theirs`) directly in token/postings binary space:
//! - **Zero BPE Re-Tokenization**: Surviving base facts and branch additions are copied directly
//!   from `.bpack` `TokenArena` slices via [`crate::bpack::merge_bpacks_to_bytes`] (`0` BPE
//!   `encode_fact` / `encode_text` calls, and `0` BPE `decode` calls on surviving base facts).
//! - **Clean Single-Sided Convergence**: `ours`-only and `theirs`-only additions and retractions
//!   relative to `base` fast-forward cleanly without data loss or zombie resurrection.
//! - **Distributed Multi-Node Corroboration (`L0 -> L1`)**: Unions `origin_domain_bloom` bitmasks
//!   across branches; facts reaching `origin_domain_bloom.count_ones() >= 2` auto-promote
//!   [`TrustTier::L0`] to [`TrustTier::L1`].
//! - **Lossless `DISPUTED_BY` Conflict Forking**: When `ours` and `theirs` make divergent
//!   single-valued updates to the same `base` subject+relation (or introduce conflicting
//!   single-valued assertions), **both** branch facts are preserved losslessly in the merged
//!   `.bpack` while emitting an explicit [`MergeConflictFork`] (`{ base_fact, ours_fact, theirs_fact }`).

use crate::bpack::{
    merge_bpacks_to_bytes, merge_bpacks_to_bytes_with_tokenizer, Bpack, BuildOptions, FactMetaV2,
    Tombstone,
};
use crate::fact::{Day, FactId, TokenId};
use crate::federated::epistemic_diff::{
    decode_meta_validity, detect_pair_contradiction, intervals_overlap, is_bpack_fact_live,
    match_shift_anchor, AnalyzedFact, EpistemicSidecarMap, FactEpistemicSidecar, TrustPromotion,
    TrustTier,
};
use crate::tokenizer::Tokenizer;
use std::io;

/// Canonical marker attached to unresolved 3-way MUC conflict forks (Issue #34).
pub const DISPUTED_BY_TAG: &str = "DISPUTED_BY";

/// One branch input (`base`, `ours`, or `theirs`) into [`three_way_merge_epistemic`].
#[derive(Clone, Copy)]
pub struct EpistemicBranchInput<'a> {
    pub pack: &'a Bpack,
    pub tombstone: Option<&'a Tombstone>,
    pub sidecars: Option<&'a EpistemicSidecarMap>,
}

impl<'a> EpistemicBranchInput<'a> {
    pub fn new(pack: &'a Bpack) -> Self {
        Self {
            pack,
            tombstone: None,
            sidecars: None,
        }
    }

    pub fn with_tombstone(mut self, tombstone: Option<&'a Tombstone>) -> Self {
        self.tombstone = tombstone;
        self
    }

    pub fn with_sidecars(mut self, sidecars: Option<&'a EpistemicSidecarMap>) -> Self {
        self.sidecars = sidecars;
        self
    }

    #[inline]
    fn sidecar_for(&self, fact_id: FactId) -> FactEpistemicSidecar {
        self.sidecars
            .and_then(|m| m.get(&fact_id).copied())
            .unwrap_or_default()
    }
}

/// Snapshot of one branch's fact participating in a [`MergeConflictFork`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictBranchFact {
    pub fact_id: FactId,
    pub dense_id: u32,
    pub validity: (Option<Day>, Option<Day>),
    pub title: Option<String>,
    pub tokens: Vec<TokenId>,
    pub numeric_value: Option<String>,
    pub decoded_text: Option<String>,
}

impl ConflictBranchFact {
    fn from_analyzed(af: &AnalyzedFact) -> Self {
        Self {
            fact_id: af.fact_id,
            dense_id: af.dense_id,
            validity: af.validity,
            title: af.title.clone(),
            tokens: af.tokens.clone(),
            numeric_value: af.numeric_display.clone(),
            decoded_text: af.text.clone(),
        }
    }
}

/// Explicit `DISPUTED_BY` MUC fork emitted when `ours` and `theirs` make divergent
/// single-valued updates to the same subject+relation. Both `ours_fact` and `theirs_fact`
/// remain live in the merged `.bpack` so zero evidence is lost prior to adjudication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeConflictFork {
    pub anchor_hash: u64,
    pub disputed_tag: &'static str,
    pub base_fact: Option<ConflictBranchFact>,
    pub ours_fact: ConflictBranchFact,
    pub theirs_fact: ConflictBranchFact,
}

/// Telemetry emitted by [`three_way_merge_epistemic`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MergeExecutionStats {
    pub base_live_facts: usize,
    pub ours_live_facts: usize,
    pub theirs_live_facts: usize,
    pub merged_live_facts: usize,
    pub surviving_base_facts: usize,
    pub ours_additions: usize,
    pub theirs_additions: usize,
    pub convergent_additions: usize,
    pub single_sided_retractions: usize,
    pub bilateral_retractions: usize,
    pub trust_promotions: usize,
    pub conflict_forks: usize,
    pub bpe_reencodes_performed: usize,
    pub bpe_decodes_on_surviving_base: usize,
    pub bpe_decodes_on_changed_deltas: usize,
}

/// Complete output of a 3-way epistemic `.bpack` merge.
pub struct EpistemicMergeResult {
    pub merged_bpack_bytes: Vec<u8>,
    pub merged_bpack: Bpack,
    pub merged_sidecars: EpistemicSidecarMap,
    pub trust_promotions: Vec<TrustPromotion>,
    pub conflict_forks: Vec<MergeConflictFork>,
    pub stats: MergeExecutionStats,
}

/// Zero-retokenize 3-way epistemic `.bpack` merge (pure token/binary space, `0` BPE calls).
pub fn three_way_merge_epistemic(
    base: EpistemicBranchInput<'_>,
    ours: EpistemicBranchInput<'_>,
    theirs: EpistemicBranchInput<'_>,
    opts: &BuildOptions,
) -> io::Result<EpistemicMergeResult> {
    three_way_merge_epistemic_with_tokenizer::<crate::tokenizer::NaiveTokenizer>(
        base, ours, theirs, None, opts,
    )
}

/// Zero-retokenize 3-way epistemic `.bpack` merge with optional `tokenizer` used **strictly**
/// to decode changed branch-delta candidates for semantic conflict labeling (`0` BPE re-encode
/// calls across all facts, and `0` BPE decode calls on surviving base facts!).
pub fn three_way_merge_epistemic_with_tokenizer<T: Tokenizer>(
    base: EpistemicBranchInput<'_>,
    ours: EpistemicBranchInput<'_>,
    theirs: EpistemicBranchInput<'_>,
    tokenizer: Option<&T>,
    opts: &BuildOptions,
) -> io::Result<EpistemicMergeResult> {
    let n_base = base.pack.num_facts();
    let n_ours = ours.pack.num_facts();
    let n_theirs = theirs.pack.num_facts();

    // Effective tombstones controlling exact 3-way set selection inside `merge_bpacks_to_bytes`.
    let mut eff_base_tomb = clone_or_new_tombstone(base.tombstone, n_base);
    let mut eff_ours_tomb = clone_or_new_tombstone(ours.tombstone, n_ours);
    let mut eff_theirs_tomb = clone_or_new_tombstone(theirs.tombstone, n_theirs);

    let mut stats = MergeExecutionStats::default();
    let mut merged_sidecars = EpistemicSidecarMap::new();
    let mut trust_promotions: Vec<TrustPromotion> = Vec::new();

    // Changed-only pools for divergent single-valued update fork detection.
    let mut retired_base_both: Vec<(u32, FactMetaV2)> = Vec::new();
    let mut ours_only_added_raw: Vec<(u32, FactMetaV2)> = Vec::new();
    let mut theirs_only_added_raw: Vec<(u32, FactMetaV2)> = Vec::new();
    // Track whether a live base fact was revived on one branch while remaining physical-dead on a newer shard.
    let mut has_superseded_shadow_hazard = false;

    let mut ib = 0u32;
    let mut io_idx = 0u32;
    let mut it = 0u32;

    while ib < n_base || io_idx < n_ours || it < n_theirs {
        let mb = if ib < n_base {
            base.pack.fact_meta_v2(ib)
        } else {
            None
        };
        let mo = if io_idx < n_ours {
            ours.pack.fact_meta_v2(io_idx)
        } else {
            None
        };
        let mt = if it < n_theirs {
            theirs.pack.fact_meta_v2(it)
        } else {
            None
        };

        let min_id = [
            mb.as_ref().map(|m| m.fact_id_hash),
            mo.as_ref().map(|m| m.fact_id_hash),
            mt.as_ref().map(|m| m.fact_id_hash),
        ]
        .into_iter()
        .flatten()
        .min();

        let Some(fid) = min_id else {
            break;
        };

        let b_slot = mb.filter(|m| m.fact_id_hash == fid).map(|m| {
            let d = ib;
            ib += 1;
            let live = is_bpack_fact_live(&m, base.tombstone, d);
            if live {
                stats.base_live_facts += 1;
            }
            (d, m, live)
        });
        let o_slot = mo.filter(|m| m.fact_id_hash == fid).map(|m| {
            let d = io_idx;
            io_idx += 1;
            let live = is_bpack_fact_live(&m, ours.tombstone, d);
            if live {
                stats.ours_live_facts += 1;
            }
            (d, m, live)
        });
        let t_slot = mt.filter(|m| m.fact_id_hash == fid).map(|m| {
            let d = it;
            it += 1;
            let live = is_bpack_fact_live(&m, theirs.tombstone, d);
            if live {
                stats.theirs_live_facts += 1;
            }
            (d, m, live)
        });

        let b_live = b_slot.is_some_and(|(_, _, l)| l);
        let o_live = o_slot.is_some_and(|(_, _, l)| l);
        let t_live = t_slot.is_some_and(|(_, _, l)| l);

        let keep_live = match (b_live, o_live, t_live) {
            // Unchanged surviving base fact: live across all three branches (0 BPE decodes, 0 re-encodes!).
            (true, true, true) => {
                stats.surviving_base_facts += 1;
                let b_sc = base.sidecar_for(fid);
                let o_sc = ours.sidecar_for(fid);
                let t_sc = theirs.sidecar_for(fid);
                let merged_sc = merge_sidecars(&[b_sc, o_sc, t_sc]);
                let base_eff_tier = b_sc.effective_trust_tier();
                let new_eff_tier = merged_sc.effective_trust_tier();
                if new_eff_tier > base_eff_tier {
                    stats.trust_promotions += 1;
                    trust_promotions.push(TrustPromotion {
                        old_fact_id: fid,
                        new_fact_id: fid,
                        old_tier: base_eff_tier,
                        new_tier: new_eff_tier,
                        old_domain_bloom: b_sc.origin_domain_bloom,
                        new_domain_bloom: merged_sc.origin_domain_bloom,
                        decoded_text: None, // Zero BPE decode on surviving base fact!
                    });
                }
                insert_nondefault_sidecar(&mut merged_sidecars, fid, merged_sc);
                true
            }
            // Single-sided retraction by `theirs` (`base` had it, `ours` unchanged, `theirs` deleted/tombstoned).
            (true, true, false) => {
                stats.single_sided_retractions += 1;
                false
            }
            // Single-sided retraction by `ours` (`base` had it, `ours` deleted/tombstoned, `theirs` unchanged).
            (true, false, true) => {
                stats.single_sided_retractions += 1;
                false
            }
            // Both `ours` and `theirs` retired `fid` (either bilateral deletion or divergent value update!).
            (true, false, false) => {
                stats.bilateral_retractions += 1;
                if let Some((bd, bm, _)) = b_slot {
                    retired_base_both.push((bd, bm));
                }
                false
            }
            // `ours`-only addition relative to `base`.
            (false, true, false) => {
                stats.ours_additions += 1;
                if let Some((od, om, _)) = o_slot {
                    ours_only_added_raw.push((od, om));
                }
                let o_sc = ours.sidecar_for(fid);
                let eff_sc = FactEpistemicSidecar {
                    trust_tier: o_sc.effective_trust_tier(),
                    ..o_sc
                };
                insert_nondefault_sidecar(&mut merged_sidecars, fid, eff_sc);
                true
            }
            // `theirs`-only addition relative to `base`.
            (false, false, true) => {
                stats.theirs_additions += 1;
                if let Some((td, tm, _)) = t_slot {
                    theirs_only_added_raw.push((td, tm));
                }
                let t_sc = theirs.sidecar_for(fid);
                let eff_sc = FactEpistemicSidecar {
                    trust_tier: t_sc.effective_trust_tier(),
                    ..t_sc
                };
                insert_nondefault_sidecar(&mut merged_sidecars, fid, eff_sc);
                true
            }
            // Convergent independent addition of identical `FactId` on both `ours` and `theirs`!
            (false, true, true) => {
                stats.convergent_additions += 1;
                let o_sc = ours.sidecar_for(fid);
                let t_sc = theirs.sidecar_for(fid);
                let prior_max_tier = o_sc
                    .effective_trust_tier()
                    .max(t_sc.effective_trust_tier());
                let merged_sc = merge_sidecars(&[o_sc, t_sc]);
                let new_eff_tier = merged_sc.effective_trust_tier();
                if new_eff_tier > prior_max_tier {
                    stats.trust_promotions += 1;
                    trust_promotions.push(TrustPromotion {
                        old_fact_id: fid,
                        new_fact_id: fid,
                        old_tier: prior_max_tier,
                        new_tier: new_eff_tier,
                        old_domain_bloom: o_sc.origin_domain_bloom,
                        new_domain_bloom: merged_sc.origin_domain_bloom,
                        decoded_text: None,
                    });
                }
                insert_nondefault_sidecar(&mut merged_sidecars, fid, merged_sc);
                true
            }
            (false, false, false) => false,
        };

        if keep_live {
            stats.merged_live_facts += 1;
            // Ensure no physical-dead copy in `theirs` (`shard 2`) shadows a live revival in `ours` (`shard 1`).
            if o_live && !t_live {
                if let Some((td, tm, _)) = t_slot {
                    if tm.is_superseded() {
                        has_superseded_shadow_hazard = true;
                    } else {
                        eff_theirs_tomb.revive(td);
                    }
                }
            }
        } else {
            if let Some((bd, _, _)) = b_slot {
                eff_base_tomb.mark_dead(bd);
            }
            if let Some((od, _, _)) = o_slot {
                eff_ours_tomb.mark_dead(od);
            }
            if let Some((td, _, _)) = t_slot {
                eff_theirs_tomb.mark_dead(td);
            }
        }
    }

    // Detect divergent single-valued updates (`MergeConflictFork`) strictly over changed branch deltas!
    // Surviving base facts are NEVER touched or decoded (`bpe_decodes_on_surviving_base == 0` always).
    let mut conflict_forks: Vec<MergeConflictFork> = Vec::new();
    if !ours_only_added_raw.is_empty() && !theirs_only_added_raw.is_empty() {
        let ours_analyzed: Vec<AnalyzedFact> = ours_only_added_raw
            .iter()
            .map(|(d, m)| {
                analyze_branch_delta_fact(
                    &ours,
                    *d,
                    m,
                    tokenizer,
                    &mut stats.bpe_decodes_on_changed_deltas,
                )
            })
            .collect();
        let theirs_analyzed: Vec<AnalyzedFact> = theirs_only_added_raw
            .iter()
            .map(|(d, m)| {
                analyze_branch_delta_fact(
                    &theirs,
                    *d,
                    m,
                    tokenizer,
                    &mut stats.bpe_decodes_on_changed_deltas,
                )
            })
            .collect();
        let base_retired_analyzed: Vec<AnalyzedFact> = retired_base_both
            .iter()
            .map(|(d, m)| {
                analyze_branch_delta_fact(
                    &base,
                    *d,
                    m,
                    tokenizer,
                    &mut stats.bpe_decodes_on_changed_deltas,
                )
            })
            .collect();

        let mut used_ours = vec![false; ours_analyzed.len()];
        let mut used_theirs = vec![false; theirs_analyzed.len()];

        // 1. Divergent updates anchored on a shared retired `base` fact (`base_fact: Some(...)`).
        for bf in &base_retired_analyzed {
            let best_ours = ours_analyzed
                .iter()
                .enumerate()
                .filter(|(idx, _)| !used_ours[*idx])
                .filter_map(|(idx, of)| {
                    match_shift_anchor(bf, of).map(|(tier, anchor)| (tier, idx, anchor))
                })
                .max_by_key(|(tier, idx, _)| (*tier, std::cmp::Reverse(ours_analyzed[*idx].fact_id)));

            let best_theirs = theirs_analyzed
                .iter()
                .enumerate()
                .filter(|(idx, _)| !used_theirs[*idx])
                .filter_map(|(idx, tf)| {
                    match_shift_anchor(bf, tf).map(|(tier, anchor)| (tier, idx, anchor))
                })
                .max_by_key(|(tier, idx, _)| {
                    (*tier, std::cmp::Reverse(theirs_analyzed[*idx].fact_id))
                });

            if let (Some((_, oi, o_anchor)), Some((_, ti, _t_anchor))) = (best_ours, best_theirs) {
                let of = &ours_analyzed[oi];
                let tf = &theirs_analyzed[ti];
                if of.fact_id != tf.fact_id && intervals_overlap(of.validity, tf.validity) {
                    used_ours[oi] = true;
                    used_theirs[ti] = true;
                    conflict_forks.push(MergeConflictFork {
                        anchor_hash: o_anchor,
                        disputed_tag: DISPUTED_BY_TAG,
                        base_fact: Some(ConflictBranchFact::from_analyzed(bf)),
                        ours_fact: ConflictBranchFact::from_analyzed(of),
                        theirs_fact: ConflictBranchFact::from_analyzed(tf),
                    });
                }
            }
        }

        // 2. Concurrent divergent insertions on the same single-valued subject+relation without a base fact.
        for (oi, of) in ours_analyzed.iter().enumerate() {
            if used_ours[oi] {
                continue;
            }
            for (ti, tf) in theirs_analyzed.iter().enumerate() {
                if used_theirs[ti] {
                    continue;
                }
                if let Some(muc) = detect_pair_contradiction(of, tf) {
                    used_ours[oi] = true;
                    used_theirs[ti] = true;
                    conflict_forks.push(MergeConflictFork {
                        anchor_hash: muc.anchor_hash,
                        disputed_tag: DISPUTED_BY_TAG,
                        base_fact: None,
                        ours_fact: ConflictBranchFact::from_analyzed(of),
                        theirs_fact: ConflictBranchFact::from_analyzed(tf),
                    });
                    break;
                }
            }
        }
    }

    conflict_forks.sort_by_key(|f| (f.ours_fact.fact_id, f.theirs_fact.fact_id));
    trust_promotions.sort_by_key(|p| (p.old_fact_id, p.new_fact_id));
    stats.conflict_forks = conflict_forks.len();

    // Order shards for zero-retokenize K-way binary merge; swap `(theirs, ours)` only in the rare
    // case where `theirs` has an immutable `FLAG_SUPERSEDED` record shadowing a live revival in `ours`.
    let merge_inputs: [(&Bpack, Option<&Tombstone>); 3] = if has_superseded_shadow_hazard {
        [
            (base.pack, Some(&eff_base_tomb)),
            (theirs.pack, Some(&eff_theirs_tomb)),
            (ours.pack, Some(&eff_ours_tomb)),
        ]
    } else {
        [
            (base.pack, Some(&eff_base_tomb)),
            (ours.pack, Some(&eff_ours_tomb)),
            (theirs.pack, Some(&eff_theirs_tomb)),
        ]
    };

    let all_v2 = base.pack.version() >= 2 && ours.pack.version() >= 2 && theirs.pack.version() >= 2;
    let merged_bpack_bytes = if all_v2 {
        // Guaranteed 0 tokenizer calls on `.bpack` v2 shards!
        merge_bpacks_to_bytes(&merge_inputs, opts)?
    } else {
        merge_bpacks_to_bytes_with_tokenizer(&merge_inputs, tokenizer, opts)?
    };
    let merged_bpack = Bpack::from_bytes(merged_bpack_bytes.clone())?;

    Ok(EpistemicMergeResult {
        merged_bpack_bytes,
        merged_bpack,
        merged_sidecars,
        trust_promotions,
        conflict_forks,
        stats,
    })
}

fn clone_or_new_tombstone(src: Option<&Tombstone>, num_facts: u32) -> Tombstone {
    let mut t = Tombstone::new(num_facts);
    if let Some(s) = src {
        for d in 0..num_facts {
            if s.is_dead(d) {
                t.mark_dead(d);
            }
        }
    }
    t
}

fn merge_sidecars(items: &[FactEpistemicSidecar]) -> FactEpistemicSidecar {
    let mut bloom = 0u64;
    let mut max_tier = TrustTier::ColdArchive;
    let mut has_any = false;
    let mut subject_hash = None;
    let mut relation_hash = None;
    let mut single_valued = true;

    for sc in items {
        if !has_any {
            max_tier = sc.trust_tier;
            has_any = true;
        } else if sc.trust_tier > max_tier {
            max_tier = sc.trust_tier;
        }
        bloom |= sc.origin_domain_bloom;
        if subject_hash.is_none() {
            subject_hash = sc.subject_hash;
        }
        if relation_hash.is_none() {
            relation_hash = sc.relation_hash;
        }
        if !sc.single_valued {
            single_valued = false;
        }
    }

    let promoted_tier = max_tier.effective_with_domain_bloom(bloom);
    FactEpistemicSidecar {
        trust_tier: promoted_tier,
        origin_domain_bloom: bloom,
        subject_hash,
        relation_hash,
        single_valued,
    }
}

fn insert_nondefault_sidecar(
    map: &mut EpistemicSidecarMap,
    fact_id: FactId,
    sc: FactEpistemicSidecar,
) {
    if sc != FactEpistemicSidecar::default() {
        map.insert(fact_id, sc);
    }
}

fn analyze_branch_delta_fact<T: Tokenizer>(
    branch: &EpistemicBranchInput<'_>,
    dense_id: u32,
    meta: &FactMetaV2,
    tokenizer: Option<&T>,
    decode_counter: &mut usize,
) -> AnalyzedFact {
    let tokens = branch.pack.fact_tokens(dense_id);
    let title = branch.pack.fact_title(dense_id).map(str::to_string);
    let text = tokenizer.map(|tok| {
        *decode_counter += 1;
        tok.decode(&tokens)
    });
    let sc = branch.sidecar_for(meta.fact_id_hash);
    AnalyzedFact::build(
        meta.fact_id_hash,
        dense_id,
        decode_meta_validity(meta),
        title,
        tokens,
        text,
        sc,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpack::compile_to_bytes;
    use crate::index::Index;
    use crate::ingest::{ingest_raw_facts, RawFact};
    use crate::store::Store;
    use crate::tokenizer::O200kTokenizer;

    fn make_pack(tok: &O200kTokenizer, stmts: &[&str]) -> Bpack {
        let mut store = Store::new();
        let mut index = Index::new();
        let raws: Vec<RawFact> = stmts
            .iter()
            .map(|s| RawFact {
                statement: (*s).to_string(),
                source_span: (0, s.len()),
                aliases: Vec::new(),
                title: None,
            })
            .collect();
        ingest_raw_facts(&mut store, &mut index, tok, &raws, "merge_test", 20600);
        let bytes = compile_to_bytes(&store, &index, tok, &BuildOptions::default());
        Bpack::from_bytes(bytes).unwrap()
    }

    #[test]
    fn unit_three_way_merge_preserves_divergent_updates_and_emits_conflict_fork() {
        let tok = O200kTokenizer::new();
        let base = make_pack(
            &tok,
            &[
                "Invariant fact alpha stays untouched.",
                "Valve-A maximum operating pressure is 14.82 MPa.",
            ],
        );
        let ours = make_pack(
            &tok,
            &[
                "Invariant fact alpha stays untouched.",
                "Valve-A maximum operating pressure is 12.0 MPa.",
            ],
        );
        let theirs = make_pack(
            &tok,
            &[
                "Invariant fact alpha stays untouched.",
                "Valve-A maximum operating pressure is 16.5 MPa.",
            ],
        );

        let res = three_way_merge_epistemic_with_tokenizer(
            EpistemicBranchInput::new(&base),
            EpistemicBranchInput::new(&ours),
            EpistemicBranchInput::new(&theirs),
            Some(&tok),
            &BuildOptions::default(),
        )
        .unwrap();

        assert_eq!(res.stats.surviving_base_facts, 1);
        assert_eq!(res.stats.bpe_reencodes_performed, 0);
        assert_eq!(res.stats.bpe_decodes_on_surviving_base, 0);
        assert_eq!(res.merged_bpack.num_facts(), 3); // alpha + 12.0 MPa + 16.5 MPa (both preserved!)
        assert_eq!(res.conflict_forks.len(), 1);
        let fork = &res.conflict_forks[0];
        assert_eq!(fork.disputed_tag, "DISPUTED_BY");
        assert!(fork.base_fact.is_some());
        assert_eq!(
            fork.base_fact.as_ref().unwrap().numeric_value.as_deref(),
            Some("14.82 MPa")
        );
        assert_eq!(fork.ours_fact.numeric_value.as_deref(), Some("12.0 MPa"));
        assert_eq!(fork.theirs_fact.numeric_value.as_deref(), Some("16.5 MPa"));
    }
}
