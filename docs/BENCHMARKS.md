# Wave K2 benchmarks

The main improvement on templated facts came from grouping equivalent query forms. Rejecting a missing entity required a second change. On unrelated questions, that rejection rule still made mistakes.

## Reproduction and scope (R-05)

The independent Wave K lab measured pre-K2 commit `e8c8dde54168754f2446112cd6e32be522656ad9` and experimental scorers on 17 December 2026. **A and B are exhaustive prototypes.** These results do not measure the final K2 binary. The correlated fixtures measure regressions, and their accuracy should not be extrapolated to production.

The separate `research_lab/daytime_waveK` bundle is required for exact replay. It is outside this repository. Use a disposable copy of the bundle with a clean reference checkout at the path configured in its scripts, cached locked dependencies, Python 3, macOS `time` and `ps`, and Lean 4.36.0 for host probes. The reference machine used Apple M5, macOS 27.0.1, native release Rust 1.99.1 and tiktoken-rs 0.7.0 (`o200k_base`).

```sh
cd research_lab/daytime_waveK
bash reproduce.sh
```

The script builds a disposable mirror, runs the fixtures from `data.py` and frozen `code.tsv`, and validates the results. A separate replay matched quality and token costs across 401,302 observations. Select exact dataset names in `metrics.csv` because aggregate and subgroup rows overlap. Use `scale.csv` and `cold.csv` for resident and fresh-process measurements.

### Methods

All methods receive the same normalized facts. The tables compare BM25 with direct search, before downstream packing or confidence checks.

- **Pure BM25** uses lowercase word frequencies, distinct query terms, intact underscores, `k1=1.2`, `b=0.75` and `ln(1+(N−df+0.5)/(df+0.5))`. No stemming, stoplist or score threshold.
- **Stock** uses pre-K2 Block-Max WAND. On eight services, `Nova request timeout` ranked Apollo first. A leading space moved Nova to first place.
- **A, disjunctive lexical groups**, unions word postings and verified boundary and case variants of BPE sequences. Each distinct content word contributes `log2(N/df)` once per fact using the union document frequency. Nonpositive scores drop out.
- **B, A plus entity and identifier specificity**, doubles key contributions, scales partial key coverage by 0.2 and rejects zero key coverage or missing shaped identifiers. It also rejects missing names or ASCII terms against broad matches without distinctive support. These heuristics cannot prove an entity mismatch.

### Seven collections

| Dataset | Facts | Present | Absent | Construction |
|---|---:|---:|---:|---|
| service | 8–1,024 services per store | 11,904 | 1,664 | Timeout templates with pure, mixed, reversed and name-first layouts |
| code | 24 | 76 | 0 | Six OSS signatures each from Rust, Python, TypeScript and Go. Bare, qualified, lowercase prose and four split names |
| xscript | 10 | 20 | 0 | EN/JA technical text with six Katakana/ASCII pairs and four Kanji/English co-mentions |
| math | 24 | 48 | 0 | Eight assumptions × three symbols with a shared conclusion |
| spec | 16 | 32 | 0 | Eight policies with legacy v1 and active v2 mentioning v1 |
| ml | 64 | 64 | 0 | Four models × two learning rates × four seeds × two metrics |
| ood | 10 | 10 | 20 | Answerable controls plus unsupported questions with and without vocabulary overlap |

### Direct retrieval results

Each present query has one gold fact. R1 and R5 are Recall@1 and Recall@5. MRR uses reciprocal rank through the 16-result limit and zero for a miss. Binary nDCG@5 uses `1/log2(rank+1)` through fifth place. **Wrong present** counts incorrect nonempty top results, including wrong versions or seeds, over all present queries. **Wrong absent** counts any return on absent queries. With abstention as the positive decision, FPR counts withheld present queries and FNR equals wrong absent. Empty results and the pipe insufficient-evidence sentinel count as abstentions. Rates are percentages, MRR and nDCG are fractions, and — marks an empty denominator.

**Tok90** is the smallest uniform prefix budget reaching 90% recall, including one delimiter between fact blocks. A missing gold costs infinity. NA means the threshold is unreachable. R128 and R500 measure fixed-budget recall at 128 and 500 tokens, skipping blocks that do not fit. Native packing paths rerun at each budget.

| Dataset | Method | R1 | R5 | MRR | nDCG@5 | Wrong present | FPR | Wrong absent / FNR | Tok90 | R128 | R500 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| service | BM25 | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | 92.31 | 14 | 100.00 | 100.00 |
| service | Stock | 84.74 | 87.50 | 0.8632 | 0.8612 | 13.43 | 1.83 | 86.54 | 97 | 90.75 | 92.79 |
| service | A | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | 46.15 | 14 | 100.00 | 100.00 |
| service | B | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | 0.00 | 14 | 100.00 | 100.00 |
| code | BM25 | 73.68 | 94.74 | 0.8421 | 0.8697 | 21.05 | 5.26 | — | 69 | 94.74 | 94.74 |
| code | Stock | 90.79 | 96.05 | 0.9342 | 0.9411 | 5.26 | 3.95 | — | 66 | 96.05 | 96.05 |
| code | A | 97.37 | 97.37 | 0.9737 | 0.9737 | 0.00 | 2.63 | — | 66 | 97.37 | 97.37 |
| code | B | 97.37 | 97.37 | 0.9737 | 0.9737 | 0.00 | 2.63 | — | 66 | 97.37 | 97.37 |
| xscript | BM25 | 70.00 | 70.00 | 0.7000 | 0.7000 | 0.00 | 30.00 | — | NA | 70.00 | 70.00 |
| xscript | Stock | 70.00 | 70.00 | 0.7000 | 0.7000 | 0.00 | 30.00 | — | NA | 70.00 | 70.00 |
| xscript | A | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | — | 12 | 100.00 | 100.00 |
| xscript | B | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | — | 12 | 100.00 | 100.00 |
| math | BM25 | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | — | 16 | 100.00 | 100.00 |
| math | Stock | 56.25 | 81.25 | 0.6699 | 0.6843 | 43.75 | 0.00 | — | 118 | 93.75 | 100.00 |
| math | A | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | — | 16 | 100.00 | 100.00 |
| math | B | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | — | 16 | 100.00 | 100.00 |
| spec | BM25 | 75.00 | 100.00 | 0.8750 | 0.9077 | 25.00 | 0.00 | — | 28 | 100.00 | 100.00 |
| spec | Stock | 53.13 | 81.25 | 0.6846 | 0.7024 | 46.88 | 0.00 | — | 135 | 87.50 | 100.00 |
| spec | A | 75.00 | 100.00 | 0.8750 | 0.9077 | 25.00 | 0.00 | — | 28 | 100.00 | 100.00 |
| spec | B | 75.00 | 100.00 | 0.8750 | 0.9077 | 25.00 | 0.00 | — | 28 | 100.00 | 100.00 |
| ml | BM25 | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | — | 22 | 100.00 | 100.00 |
| ml | Stock | 43.75 | 100.00 | 0.6471 | 0.7356 | 56.25 | 0.00 | — | 88 | 100.00 | 100.00 |
| ml | A | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | — | 22 | 100.00 | 100.00 |
| ml | B | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | — | 22 | 100.00 | 100.00 |
| ood | BM25 | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | 80.00 | 11 | 100.00 | 100.00 |
| ood | Stock | 90.00 | 100.00 | 0.9500 | 0.9631 | 10.00 | 0.00 | 55.00 | 11 | 100.00 | 100.00 |
| ood | A | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | 75.00 | 11 | 100.00 | 100.00 |
| ood | B | 100.00 | 100.00 | 1.0000 | 1.0000 | 0.00 | 0.00 | 65.00 | 11 | 100.00 | 100.00 |

Peak RSS covers the entire method process, including tokenizer, fixtures and pack handles. Small differences do not establish relative allocation costs.

| Method | Peak RSS (bytes) | Service P50 / P95 / P99 (µs) |
|---|---:|---:|
| BM25 | 74,153,984 | 8.8 / 102 / 187 |
| Stock | 72,351,744 | 4.5 / 17.5 / 27.5 |
| A | 74,661,888 | 31.1 / 280 / 348 |
| B | 72,761,344 | 33.5 / 262 / 328 |

Nearest-rank latency includes encoding and ID mapping and excludes ingest, opening the pack, startup and metrics. At 1,024 mixed services, P95 grew from 27.7 µs for Stock to 366.4 µs for B. Exhaustively materializing common postings remains expensive.

### Service templates by entity presence

The canonical fact is `The default request timeout for Nova is 30 seconds.` Thirteen query forms vary word order, punctuation and whitespace, each repeated in lowercase. Up to 32 names receive all 26 forms at each size, evenly spaced in larger stores. Pure stores also test each remaining name once. Mixed stores add 64 unrelated botanical facts. The aggregate above also includes reversed and name-first present controls.

**Present entities.** BM25, A and B each achieved 100% R1 with zero wrong top results and zero false abstentions in every row below. Stock percentages follow.

| Services | Store | Present | R1 | R5 | MRR | Wrong present | FPR |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | pure | 208 | 31.25 | 63.94 | 0.4529 | 57.21 | 11.54 |
| 8 | mixed | 208 | 31.25 | 63.94 | 0.4529 | 57.21 | 11.54 |
| 32 | pure | 832 | 78.97 | 80.05 | 0.8013 | 18.03 | 3.00 |
| 32 | mixed | 832 | 78.97 | 80.05 | 0.8013 | 18.03 | 3.00 |
| 128 | pure | 928 | 91.27 | 91.49 | 0.9155 | 8.08 | 0.65 |
| 128 | mixed | 832 | 92.07 | 92.07 | 0.9226 | 7.21 | 0.72 |
| 1024 | pure | 1824 | 90.35 | 91.50 | 0.9119 | 9.48 | 0.16 |
| 1024 | mixed | 832 | 92.79 | 92.79 | 0.9317 | 6.85 | 0.36 |

**Absent entities.** Eight missing names × 26 forms give 208 queries per row. Cells show wrong absent / abstention FNR (%).

| Services | Store | BM25 | Stock | A | B |
|---:|---|---:|---:|---:|---:|
| 8 | pure | 92.31 | 84.62 | 0.00 | 0.00 |
| 8 | mixed | 92.31 | 84.62 | 92.31 | 0.00 |
| 32 | pure | 92.31 | 86.54 | 0.00 | 0.00 |
| 32 | mixed | 92.31 | 86.54 | 92.31 | 0.00 |
| 128 | pure | 92.31 | 86.54 | 0.00 | 0.00 |
| 128 | mixed | 92.31 | 86.54 | 92.31 | 0.00 |
| 1024 | pure | 92.31 | 88.46 | 0.00 | 0.00 |
| 1024 | mixed | 92.31 | 88.46 | 92.31 | 0.00 |

Shared terms have zero weight in pure stores under A. Adding unrelated facts makes them informative enough to return the wrong service on 192/208 mixed negatives at each size. Soft penalties left this error unchanged. B's veto removed it on this grid.

### Failure boundaries

- B missed `trim space` and `create source file`. The code set measures declaration lookup only. Cross-script success on the shard also depends on the search path. The B run path missed all six standalone transliterations.
- BM25 also solved math and ML. Stock already reached 100% R5 on ML. All experiment keys were explicit.
- B found all 16 explicitly active or v2 policies, but only 4/8 historical and 4/8 implicit-current queries. Without validity dates or explicit supersession metadata, a v2 reference to v1 can look like a v1 answer. Preserve a historical lookup path.
- In the separate gated pipe and stigmergy tests, Stock, A and B answered 11, 15 and 13 of 20 OOD negatives respectively. A stricter development rule reduced this to 3/20 but lost 12/76 previously correct code queries, all lowercase Go or TypeScript names in prose. This tradeoff ruled out universal strict abstention. Even B returned evidence for `pluto timeout` with only two services in a diverse store.

## Research Mode scale and resident projection (R-07)

Each cell used a separate process, one assumption and one dependent theorem per document, and round-robin Inconclusive ledger events. Build excludes parsing, ledger creation and persistence. After two warmups each distribution used 41 rotating unique names, 11 broad `finite` searches, 101 two-root compositions or 101 batches of 32 cached vacuity checks. Searches used default explore settings. Each fresh CLI cell checked the target in 11 stock processes with a warm OS page cache. Its P95 is the maximum.

| Occurrences | Events | Build ms | RSS before → after projection KiB | `project_us` (µs) | Unique P50/P95 µs | Broad P50/P95 ms | Compose P50/P95 µs | Vacuous P50/P95 µs | CLI P50/P95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 1,000 | 5.76 | 67,696 → 67,696 | 60 | 56 / 209 | 1.30 / 1.95 | 4.25 / 4.54 | .012 / .042 | 54 / 71 |
| 1,000 | 20,000 | 5.53 | 66,480 → 72,880 | 445 | 188 / 233 | 3.35 / 4.03 | 4.29 / 4.92 | .010 / .034 | 113 / 115 |
| 10,000 | 1,000 | 65.95 | 110,160 → 110,160 | 56 | 298 / 433 | 10.13 / 10.86 | 4.21 / 5.42 | .035 / .061 | 119 / 148 |
| 10,000 | 20,000 | 66.75 | 113,504 → 119,904 | 1,071 | 304 / 514 | 10.25 / 10.79 | 4.46 / 4.96 | .039 / .069 | 190 / 211 |
| 50,000 | 1,000 | 357.53 | 308,608 → 308,608 | 98 | 2,221 / 3,264 | 82.37 / 98.27 | 4.13 / 4.67 | .516 / .690 | 433 / 449 |
| 50,000 | 20,000 | 332.85 | 313,504 → 319,888 | 1,792 | 2,252 / 2,786 | 72.42 / 73.06 | 3.96 / 4.21 | .512 / .650 | 487 / 527 |

The second projection reused the first in all cells. Mask payloads were 2,000, 20,000 and 100,000 bytes respectively. RSS includes allocator effects and ledger pages touched during projection. At 50,000 occurrences and 20,000 events the process peaked at 419,201,024 bytes. Broad searches and fresh starts dominate these shallow graph operations. Deep graphs and novel constraints remain unmeasured.

### Structural limits

| Dimension | Maximum |
|---|---:|
| Documents per import | 4,096 |
| Input per import | 64 MiB |
| Occurrences per import | 250,000 |
| Edges per import | 1,000,000 |
| Compose roots | 32 |
| Compose closure nodes | 512 |
| Occurrences per joint revision | 128 |

These are enforcement limits. The largest timed corpus contained 50,000 occurrences.
