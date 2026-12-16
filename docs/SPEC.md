# Babelea Architecture & Specification

**Babelea** is a deterministic token-space knowledge and cognitive memory layer written in Rust 2021 (`0` neural weights, `0` LLM calls inside the engine, sole crate dependency `tiktoken-rs`).

Babelea shifts fact atomization, calendar date resolution, entity typing, contradiction supersession, and relational closure from query time to **write time**, then serves exact-budget, KV-cache-preserving unlabeled memory state from a resident engine.

## 1. Design Principles

1. **Write-Time Resolution**: Ambiguity, relative dates (`yesterday`, `昨日`, `last week`), numeric grouping, bi-temporal validity intervals, and contradiction supersession are resolved deterministically during ingestion.
2. **Token-Space Exactness**: Facts are stored directly as pre-encoded BPE `TokenBlock` instances (`o200k_base` or `PluggableBpeTokenizer` `.tiktoken` / `cl100k_base`), so every packed context strictly satisfies `total_tokens <= budget_tokens` without character-ratio heuristics.
3. **Intrinsic Pre-Existing Memory (`L1 + L2 + L3`)**: Matched knowledge is rendered as unlabeled declarative world-state prose (`EpistemicMode::Intrinsic`) rather than quoted RAG snippets, while unmatched queries cleanly pass through (`passthrough: true`, `0` injected tokens, `abstain: false`) without adding any memory tokens.
4. **Replaceable Reader Models**: Because multi-hop entity chaining, cross-script phonological bridging, date/sum arithmetic, and `U4` missing-attribute detection execute deterministically before generation, off-the-shelf reader models operate reliably without retrieval RL.

## 2. Write-Time Pipeline (`atomize` -> `normalize` -> `entities` -> `resolve` -> `derive`)

- **Atomization (`crates/babelea-core/src/atomize.rs`, `crates/babelea-engine/src/code.rs`)**: Splits prose (English & Japanese) into self-contained statements, or extracts symbol signatures, docstrings, imports, and caller-to-callee graph edges from **Rust, Python, TypeScript/JavaScript, and Go** files.
- **Normalization & Calendar Resolution (`crates/babelea-core/src/normalize.rs`, `crates/babelea-core/src/resolve.rs`)**: Folds full-width forms, normalizes numbers, and resolves absolute and relative EN/JA date expressions against a reference `Day` into canonical dates and `[valid_from, valid_to]` intervals.
- **Entity Typing & Auto-Supersession (`crates/babelea-core/src/entities.rs`, `crates/babelea-core/src/ingest.rs`)**: Extracts typed entities (`Person`, `Organization`, `Place`, `Date`, `Number`, `Other` — including qualified `module::symbol` code paths) and predicate signatures, linking older facts via `superseded_by` and excluding them from active packs whenever a newer statement updates an active single-valued `(subject, predicate_frame)` with overlapping validity.
- **Write-Time Relational Derivation (`crates/babelea-core/src/derive.rs`)**: Computes bounded transitive `located-in` / `subclass-of` / `part-of` / `depends-on` closures and retracts derived conclusions automatically via well-founded reachability when any premise is superseded or removed.

## 3. Binary `.bpack` Format (`v1` / `v2`) & 3-Tier Multi-Shard LSM `OverlayEngine`

- **`.bpack` (`crates/babelea-core/src/bpack.rs`)**: Little-endian, 64-byte-header, `mmap`-backed (`MADV_RANDOM`) immutable container supporting `.bpack` v2 generation alongside full `.bpack` v1 read compatibility:
  - Tokenizer verification hash, $O(1)$ header-and-directory FNV-1a verification on `mmap` open, and 64-bit payload integrity verification (`Bpack::verify_integrity`).
  - 64-byte cache-line-aligned `FactMetaV2` records (`48-bit` token offsets, `32-bit` `source_pack_id`, `64-bit` `.bsrc` byte offsets, and `40-bit` zero-false-negative content-feature Bloom masks), packed `u24` (3-byte) `TokenArena` storage for vocabularies up to `16,777,216` tokens, 64-bit facet bitmasks, and CSR bidirectional relation edges.
  - 128-doc blocked postings lists with contiguous `BlockSkipEntry` tables queried via $O(\log B)$ galloping/binary **Block-Max WAND** exact top-$K$ pruning.
  - Write-time precompiled cross-script Katakana ↔ ASCII phonetic skeleton CSR postings (`TAG_PHONETIC_INDEX`), per-shard 64-Kbit 2-hash token-and-phonetic Bloom filters (`TAG_SHARD_BLOOM`), and optional `.bsrc` verbatim span sidecar for sub-span promotion.
- **3-Tier LSM `OverlayEngine` (`crates/babelea-engine/src/overlay.rs`), `.bmanifest` & Shared-Theta Multi-Shard WAND**: Coordinates an in-memory `L0` delta, minor `L1` `mmap` shards, and size-tiered/partitioned `L2+` `mmap` base shards:
  - `.bmanifest` CRC-verified, path-confined shard directory tracking `L1`/`L2+` `.bpack` shards and per-shard `.btomb` tombstone bitsets across live multi-process `sync_external_changes`.
  - `.bwal` CRC-verified write-ahead log replaying uncompacted `upsert_fact`, `tombstone_fact`, and `append_memory_turn` mutations on startup.
  - Before committing an asynchronous snapshot, the engine checks the expected WAL end and store signatures under the lock. If a sibling changed the store, it discards staged files. A WAL-backed engine rebuilds its live buffers in log order before returning from completion. A discarded compaction returns `Ok(None)`.
  - Deleting a mapped relation triggers a bounded support check over live base premises across shards and L0. Each composition checks both validity intervals on the later recording day. An in-memory mask hides unsupported conclusions and directly asserted duplicates from search, statistics and compaction. Only explicit deletions go into `.btomb`. When a reversible tokenizer is available, the check also verifies entity surfaces and comparative labels.
  - Fast $O(|\Delta|)$ `L0 -> L1` shard flushes (`flush_delta_shard`, `--auto-compact`) and cascading logarithmic Size-Tiered Merges (`LsmConfig`) normally leaving multi-GB `L2` base shards untouched, plus size-capped partitioned `L2` consolidation (`merge_bpacks_partitioned_with_tokenizer`, `compact_to_path`, and $O(S)$-snapshot `start_async_compaction`) merging `.bpack` v2 sections directly in token space. To retire a relation tombstone, a tiered merge includes all shards and regenerates conclusions from surviving premises. This step decodes relation statements. If trust tiers differ, the engine retains the affected shard and its tombstone until full compaction.
  - `search_multi_shard_block_max_wand` combining $O(|Q|)$ `TAG_SHARD_BLOOM` shard pruning, exact Unified Global IDF across shards, and newest-to-oldest Shared-Theta upper-bound shard and block pruning.

## 4. Pre-Existing Cognitive State & Clean No-Match Passthrough

- **Content-Grounded Noise Elimination (`QueryContentMatcher`)**: Eliminates raw BPE particle/stopword/punctuation-only WAND matches (e.g., Japanese `の`, `は`, `。` or partial Katakana bigram collisions such as `ログイン` vs `ログ`) at the search root.
- **L1 Epistemic Premise & `U4` `KnownUnknownBoundary` (`render_intrinsic_premise`)**:
  - `EpistemicMode::Silent` (`passthrough: true`): Babelea returns `""` (`0` tokens, `abstain: false`) whenever Babelea includes no grounded match, leaving the prompt unchanged (`attach_memory_or_passthrough`).
  - `EpistemicMode::Intrinsic`: Strips structural/bi-temporal markers (`[CURRENT ...]`, `(supersedes ...)`, `<|endoftext|>`) into unlabeled declarative sentences.
  - `EpistemicMode::KnownUnknownBoundary`: On entity-matched missing-attribute traps (e.g., intermediate entity exists in memory, terminal possessed attribute does not), emits verified intermediate facts alongside an explicit natural memory-boundary sentence.
- **L2 Monotonic Append-Only Resident KV (`SessionPacker`, `OverlayEngine::session_turn`)**: Splits the token budget into an append-only `resident_prefix` (retaining promoted anchors byte-identically across topic switches to support prefix cache reuse until superseded/tombstoned) and a recency-decayed `fleeting_tail`, while preserving `resident_prefix` internally and setting `premise_text` to `""` (`passthrough: true`) on unmatched turns.
- **L3 Sub-Conscious Stream Delta Repack (`OverlayEngine::preconscious_delta_repack`)**: Monitors streaming partial input or `<think>` / code tokens, triggering recall strictly on newly surfaced session identifiers and returning only unseen 2–3 hop delta facts.

## 5. Cross-Script Phonetic, Multi-Hop & Stigmergic Reasoning

- **Zero-Dictionary Katakana ↔ ASCII Metaphone Matching (`crates/babelea-core/src/reasoning.rs`)**: Projects Katakana loanwords and English tokens into consonant skeletons (`キャッシュ ↔ cache`, `データベース ↔ database`, `レートリミット ↔ rate limit`, `ログイン ↔ login`) indexed in $O(1)$ via `PhoneticBpackIndex`.
- **2–3 Hop Directional Entity Chasing & Symbolic Micro-Operators**: Expands `RHS(S_1) -> LHS(S_2) [-> LHS(S_3)]` chains across `.bpack` / `OverlayEngine`. It evaluates chronological `latest`/`earliest`, exact day-span deltas, comma-aware unit-aligned sums, distinct counts, coordinated `AとB` / `A and B` pairing, and dimension-generic All-but-the-Top (`k = 2`) Whitened `SpanMaxSim`.
- **Multi-Wave Stigmergic Blackboard (`crates/babelea-engine/src/federated.rs`)**: `FederatedMount::pack_stigmergic` and `OverlayEngine::stigmergic_pack` post Wave-1 recalled callees, structured identifiers, and RHS entities onto a shared blackboard to wake dormant peer `.bpack` shards (`Memory -> Code -> Knowledge`) across up to 5 waves.

## 6. Pure-IR `MemoryIndex`, `.bmem` v3 `mmap` LSM Shards & Evaluation Summary

`MemoryIndex` (`crates/babelea-engine/src/memory.rs`) stores and indexes conversational turns using a 4-pass morphological stemmer, `CamelCase` splitter, CJK script-boundary bigrams, cross-script phonetic postings, lightweight common abbreviation normalization, BM25 + Per-Facet RRF, role-aware RM3 pseudo-relevance feedback, 1-hop/2-hop rare-stem expansion, and submodular saturation packing:
- **`.bmem` v3 `mmap` Shards (`MappedMemoryPack`, with `.bmem` v2 read compatibility)**: Provides $O(1)$ header-and-directory FNV-1a verification on `mmap` open, fixed-width 48-byte `TurnMetaV3` random access, pre-encoded 3-byte `u24` BPE `TokenArena` excerpts (`0` candidate-turn BPE re-encodings at query time), 64-Kbit 2-hash stem-and-phonetic Shard Bloom pruning, and zero-re-stem K-way binary merge (`merge_bmem_shards`).
- **Zero-WAL-Bloat LSM Integration (`OverlayEngine`)**: `flush_memory_shard`, `set_auto_flush_memory`, `flush_delta_shard`, `compact_to_path`, and `start_async_compaction` flush live `L0` turns into `L1`/`L2+` `.bmem` v3 `mmap` shards tracked by `.bmanifest` (`BMAN v3`, with legacy v1/v2 support), shrinking `.bwal` back to its 8-byte header after flush while querying shards sparsely via `retrieve_and_pack_multi_shard`.

Evaluated under `o200k_base` at an exact **500-token budget** (`max_excerpt_tokens = 8`, `0` neural weights, `0` hardcoded domain thesaurus):

| Benchmark | Questions | TURN | MEAN | SESSION |
|---|---:|---:|---:|---:|
| **LoCoMo** | `1,978` | **88.1%** | **91.6%** | **96.4%** |
| **LongMemEval-S** | `479` | **96.9%** | **97.9%** | **98.2%** |

## 7. Unified MCP server

`babelea serve <file.bpack> [--actor FAMILY:PRINCIPAL:ROLE]` speaks newline-delimited JSON-RPC 2.0 on stdio (MCP `2024-11-05`). `tools/list` advertises these 29 tools. The catalog is the same for every actor. Individual operations require the appropriate pack, sidecars, repository or actor.

| Tool | Contract |
|---|---|
| `babelea_query` | Retrieve ranked facts from the resident base and delta |
| `babelea_reason` | Retrieve and apply multi-hop, date and numeric reasoning |
| `babelea_repack` | Repack at a checkpoint, turn boundary or error |
| `babelea_upsert` | Insert a delta fact and optionally supersede prior facts |
| `babelea_tombstone` | Mark a fact dead or remove a live delta fact |
| `babelea_compact` | Consolidate live facts into the bound pack |
| `babelea_memory_append` | Append an episodic turn |
| `babelea_memory_pack` | Retrieve budgeted conversational turns |
| `babelea_hybrid_pack` | Allocate one budget across facts and conversation |
| `babelea_neveremem_ingest` | Distill notes into the bound Markdown repository |
| `babelea_neveremem_inject` | Retrieve core, grounded and pinned repository memories |
| `babelea_neveremem_decay` | Apply lifecycle rules and rebuild repository indexes |
| `babelea_session_turn` | Update the resident prefix and turn-specific tail |
| `babelea_preconscious` | Track streaming identifiers and emit unseen recall |
| `babelea_stigmergy` | Relay queries across mounted shards |
| `babelea_stats` | Report store, tombstone and memory counts |
| `babelea_codex_locate` | Locate spans by query, symbol or exact fact ID |
| `babelea_what_if` | Evaluate a spec mutation or proposed signature change |
| `babelea_verify_claims` | Audit draft claims against retrieved or supplied spans |
| `babelea_epistemic_diff` | Compare sibling snapshots and their tombstones |
| `babelea_issue_proof` | Issue a source inclusion certificate |
| `babelea_verify_proof` | Check a certificate against live evidence or inspect a detached proof |
| `babelea_sigma_capabilities` | Report protocol capabilities |
| `babelea_research_query` | Pack research occurrences with prerequisites and evidence |
| `babelea_research_record_witness` | Append a proposal, audit, withdrawal or report under the bound identity |
| `babelea_research_inspect_claim` | Return source, dependencies, state and event history |
| `babelea_research_compose` | Check cross-paper assumptions and isolate conflicting source groups |
| `babelea_research_diff` | Compare research packs and list scoped revisions that need new checks |
| `babelea_research_frontier` | Rank checks, retries and resolutions and trace threatened dependents |

Use decimal strings for 64-bit identifiers in JSON. Tool responses serialize fact IDs this way to preserve precision in JavaScript. Research occurrence IDs accept unsigned integers, decimal strings and `0x` or `0X` hex strings.

`--actor` overrides `BABELEA_RESEARCH_ACTOR` at process startup. With neither, the anonymous reporter can append observations only. Clients cannot pass an actor in tool arguments. A proposer and an auditor should have separate, host-controlled transports. Acceptance requires a different family and principal (case insensitive). Only the trusted host can submit a verifier receipt via `research-check`. Protect the CLI and ledger at the OS boundary. This role check applies to research evidence, not general memory operations. See the [research contracts](RESEARCH.md) for fields and transitions.

## 8. Source integrity, reasoning and research

### 8.1 Hashes, trust and source inclusion

- `crates/babelea-core/src/crypto.rs` implements streaming SHA-256. Runtime feature detection selects x86-64 SHA-NI with SSSE3 and SSE4.1, AArch64 SHA2 with NEON, or the portable scalar implementation. All produce the same digest.
- `crates/babelea-engine/src/ingest/biba_manifest.rs` implements `BmanifestV3`. Each pack entry records a shard ID, storage level, relative pack and tombstone paths, a Biba trust tier and an origin-domain Bloom mask. Trust runs from `ColdArchive` through `L0Staging`, `L1Corroborated`, `L2Verified` and `L3Axiom`. The verified mask includes L1–L3. Legacy BMAN v1/v2 entries default to L2. Storage level and trust tier are independent. Conflicting lower-integrity facts can be retained as disputed alternatives.
- `crates/babelea-engine/src/bproof.rs` builds a domain-separated SHA-256 Merkle tree over 4 KiB `.bsrc` pages. A `BproofCertificate` contains a **64-byte header**, **16 bytes per span descriptor** and **32 bytes per Merkle sibling hash**. The header carries version, generation, day, modality, risk threshold, trust floor, constraint flag, span and page counts and the root. Verification checks inclusion against source bytes. Engine verification also checks current fact bindings and policy. Inline evidence yields a detached certificate. Inclusion alone cannot establish truth or authenticate an untrusted root.

### 8.2 Extraction and grounded answers

`crates/babelea-core/src/ingest/html_clean.rs` extracts body text, skips navigation, hidden duplicates and controls, and preserves scientific TeX from MathJax, KaTeX and ar5iv. Offsets into extracted text do not refer to raw HTML.

Under `crates/babelea-core/src/serialize/`, `span_lexicon` indexes grounded tokens, numeric literals, technical identifiers and citation IDs. `EvidenceFrame` applies time, supersession, trust and conflict policy before serializing evidence. `SubClaimRepair` checks cited clauses for numeric, unit, identifier and polarity drift. It can prune unsupported clauses or substitute source text. This is a grounding check, separate from formal verification.

### 8.3 Counterfactuals and snapshots

`crates/babelea-engine/src/code/what_if.rs` combines caller edges, indexed specifications and decision records to estimate the impact of a proposed change. `unsat_engine` checks bounded neighborhoods for incompatible value ranges with overlapping validity and infeasible difference constraints. `muc_trace` reduces conflicts to inclusion-minimal sets and links them to source spans.

`crates/babelea-engine/src/federated/epistemic_diff.rs` compares sorted snapshots with tombstones, classifying additions, retractions, value or time shifts, trust promotions and contradiction candidates. `epistemic_merge` compares base, ours and theirs, selecting live records by ID and retaining divergent alternatives for conflicting single-valued slots. `babelea diff` and `babelea merge` expose the two operations. Only diff has an MCP tool.

### 8.4 Research Mode v2

`crates/babelea-research/src/research/` compiles a separate, source-preserving corpus. `ResearchDocIR` records document hashes, roles, local UTF-8 byte spans, uncertainty flags and dependencies. `.bpack` v2 binds each fact ID to an occurrence. `.bsrc` contains extracted documents. The little-endian `.bres` v1 sidecar binds both files by SHA-256, stores graph and index data and is published last with a digest trailer. `MathRelIndex` normalizes typed comparisons and symbols. `ColdStartIndex` uses 24-band MinHash LSH to attenuate copies at ranking time.

`EvidenceLedger` v3 chains canonical JSON Lines with a previous digest, epoch, scoped revision, actor and event. Proposals and checks bind `context_sha256` to the revision and its mandatory dependency closure. Legacy v1 rows remain historical observations. `governance` distinguishes independent review, checker evidence and refutation. The packer enforces prerequisite closure, live tombstones and the rendered BPE budget. `resident` reuses verified generations and refreshes the ledger and deletion state as files change.

`compose` reasons over ordered real scalars with exact decimal literals, explicit symbol aliases and categorical scope constraints. It returns `unsat` with a source-group MUC, `sat_fragment` or `unknown`. `frontier` analyzes a mandatory dependency DAG and scores each available action by checked dependents restored and open dependents made ready. It separately reports descendants threatened by challenges or refutations. See the [English](RESEARCH.md) and [Japanese](RESEARCH.ja.md) guides for executable examples.
