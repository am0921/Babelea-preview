# Changelog

All notable changes to Babelea will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Wave A — core and Sigma

- Unified memory, code and research tools in `babelea serve`. Removed unused preview modules and the experimental Sigma benchmark.
- Hardened binary decoding, atomic writes, path handling, tombstone replay, compaction, trust checks and RPC validation. Added deterministic core property tests.
- Consolidated scientific HTML extraction, source-grounded claim repair and SHA-256 with hardware acceleration. Strengthened live Merkle evidence checks and tombstone-aware snapshot diff and merge.

### Wave B — Research Mode v2

- Added scoped, hash-chained proposals, independent challenges and reviews, and host-only verifier receipts. V1 ledger history remains readable.
- Added claim inspection, cross-paper assumption composition with minimal conflict cores, and a dependency frontier for checks, retries and threatened results.
- Added resident research caching, live tombstone handling and property tests for ledger replay, solver results and graph analysis.

### Wave C — delivery and integrations

- Added change-aware CI with a single `ci-gate` check, a dependency guard, Rust 1.85 validation, release tests on three platforms and debug property tests on Linux. Formatted the Rust tree and synchronized CLI help documentation.
- Added version-checked tag releases with SHA-256 checksums and manual build previews. Moved Scorecard to weekly or manual runs and grouped monthly Actions updates.
- Added a configurable Hermes RPC deadline and response-ID checks. Limited retries to known read-only queries and prevented overlapping sync workers after a drain timeout.
- Updated the English and Japanese research walkthroughs, unified MCP catalog, installation URLs and Codex agent routing examples.

### Wave D

- Bound proposals and checks to the full prerequisite graph with `context_sha256`. Added `research-diff` and `babelea_research_diff` to identify revisions that need rechecking.
- Hid superseded turns from retrieval and neighbor selection. Unified greedy packing, added a one-hop cross-shard bridge probe and accelerated out-of-vocabulary matching with a 64-bit trigram bound (16.8× in the OOV benchmark).
- Added extraction of affirmative conjunctions of inline inequalities and intervals. Conditional claims and negated assumptions no longer produce unconditional constraints.
- Fixed CI across three runner targets, detected hard-linked output conflicts on Windows and revalidated mapped `BsrcStore` text after external writes on Linux.

### Wave E

- Preserved WAL order when sibling writes overlap asynchronous compaction. Discarding an uncommitted snapshot now replays the log under the store lock, including unnamed memory turns exactly once.
- Retracted unsupported derived facts after premise deletion in the live delta and mapped shards. Alternate live derivations keep a conclusion visible.
- Added grouped theorem and assumption labels, bounded citation syntax, and conservative recognition of zero-argument TeX notation. Research HTML now preserves headings and proof boundaries and distinguishes document links, citations and claim references.
- Grouped integration tests into six Cargo targets and added stateful overlay and cross-format research properties.

### Wave F

- Ranked fully scored overlay hits before decoding candidates for content checks. Reused decoded text and token buffers across search and budget packing.
- **Breaking change** — `.btomb` v2 checksums the fact count and bitmap. Readers reject unchecked v1 files, invalid padding and length mismatches. Rebuild old sidecars from trusted deletion records before upgrading. Removing them can restore deleted facts. `.bsrc` now rejects trailing bytes.
- Linked labels and safe preamble notation across directly imported LaTeX files. Proof contexts track the declarations each member uses. Fixed labels on single-sentence premise lemmas and recognized six formatting controls.
- Added sidecar corruption, multi-shard retrieval and project revision tests. Adjusted the storage timing check for mapped and synchronous file opens on shared runners.

## [0.2.0] - 2026-12-16

### Added
- `babelea eval-smoke` CLI subcommand for pre-upgrade quality gating (PR #60).
- Hermes plugin toggles: `prefetch_mode`, `stigmergy_max_waves`, and `recall_mounts` (PR #48), plus runtime kill-switches for the phonetic bridge and Stigmergy max waves (PR #46).

### Fixed
- Destructive-change audit sweep (PRs #39-#117, issues #33-#85): storage/WAL/compaction durability (torn-tail truncation, async compaction synchronization, shard merge and tombstone correctness), MCP/serve/CLI input validation and fail-closed facet filters, phonetic and stigmergic search gating (confidence gates, skeleton deduplication, superseded-fact filtering), entity extraction and deduplication normalization, UTF-8 boundary panics in code parsers, and quadratic lookup paths.
- Windows and 32-bit Unix portability: `StoreLockGuard` hardening, 64-bit `off_t` mmap FFI, Unicode paths, and an MSRV 1.85 CI job with hardened CI/Scorecard workflows (PR #115).

## [0.1.1] - 2026-12-15

### Changed
- **Breaking (MCP JSON-RPC wire format, `src/serve.rs`)**: Emit 64-bit `fact_id` values (and `fact_id` arrays such as `fact_ids` and `superseded_ids`) as V8-safe decimal strings instead of JSON integers in MCP tool responses to prevent IEEE-754 53-bit precision loss in JavaScript/TypeScript clients. Tool request arguments (`babelea_tombstone`, etc.) continue to accept both unsigned 64-bit JSON integers and decimal strings.

### Security
- **MCP path confinement (`src/serve.rs`)**: Refuse unbound `repo_dir` and `out_path` filesystem access in `babelea_neveremem_*` and `babelea_compact`, canonicalize non-existent paths via longest existing ancestor, and reject symlink targets in Neveremem writes and index verification.
- **JSON-RPC / JSON parser hardening (`src/serve.rs`)**: Enforce nesting depth cap (`MAX_JSON_DEPTH = 128`), stdio line-length cap (`MAX_RPC_LINE_BYTES = 16 MiB`), UTF-16 surrogate pair validation, unescaped control-character rejection, trailing-token rejection, finite number checks, and $O(N)$ UTF-8 string parsing.
- **Memory safety & binary parsing (`src/bpack.rs`, `src/memory.rs`)**: Remove `unsafe from_utf8_unchecked` in `BsrcStore::as_str`, harden Unix `mmap`/`munmap` FFI types for 32-bit/64-bit targets, bound heap/vec pre-allocations against crafted `.bpack`/`.bmem` headers, and fix `BlockCursor` overflow/bounds checks.

### Fixed
- **Overlay / WAL / Compaction (`src/overlay.rs`, `src/bpack.rs`)**:
  - Atomic write (`temp -> sync_all -> rename`) across `.bpack`, `.btomb`, `.bsrc`, `.bmem`, and Neveremem files.
  - Truncate torn trailing WAL records on reopen, handle `EINTR` on Unix `flock`, add cross-platform lockfile support for non-Unix targets, align tombstones with resized `.bpack` files, and eliminate `ensure_bpack_exists` TOCTOU races.
  - Fix async compaction races: preserve concurrent `refresh_file_facts` re-inserts, preserve WAL-only tombstones and sibling-agent WAL frames on checkpoint, and guard `finish_compaction` rename under `StoreLockGuard`.
  - Fix `merge_bpacks` facet bit collision across shards, LSM tombstone/superseded shadowing across shards, v1->v2 alias `content_bloom40` preservation, and `superseded_by` filtering in `RelationCsr` and `OverlayEngine`.
  - Bound `OverlayEngine::sessions` map size and enforce exact `tail_budget` in `session_turn`.
- **CLI & Hermes integration (`src/main.rs`, `integrations/hermes/*`)**:
  - Add `--version`/`-V` and `--help`/`-h` (top-level and per-subcommand), expand `~` on all CLI paths and `--mount` RHS, handle `BrokenPipe` cleanly in `pipe`, populate cross-file known symbols and atomize non-AST files in `sync`, support Claude Code `Stop`/`PreCompact` (`transcript_path`, `last_assistant_message`, content-block arrays) in `hook`, and enforce strict combined token budget in `hook prefetch`.
  - Emit V8-safe decimal string `fact_id` values in MCP responses and include JSON Schema `items` on all array properties.
  - Harden Hermes `MemoryProvider`: log `babelea serve` stderr to `serve.log`, expand `~` on mount paths, fix locking/re-init/retry safety, respect `auto_compact == 0`, enforce combined recall budget, archive full transcripts with content-block support and per-message deduplication in `on_pre_compress`, propagate UTC `day`/`query_day`, expose `fact_ids` in `babelea_recall`, validate `fact_id` in `babelea_forget`, and return proper non-zero exit codes in `cli.py`.
- **Neveremem (`src/neveremem.rs`)**:
  - Escape all JSON control characters in `index.json`, sanitize frontmatter scalars and `INDEX.md` bullets, use collision-safe archive filenames, support `budget_tokens == 0`, fix ASCII sentence splitting and spacing in `core_fused`, and reactivate confirmed entries.
- **Core Pipeline (`src/repack.rs`, `src/pack.rs`, `src/serialize.rs`, `src/tokenizer.rs`, `src/code.rs`, `src/normalize.rs`, `src/resolve.rs`, `src/derive.rs`, `src/text_norm.rs`, `src/retrieve.rs`, `src/federated.rs`, `src/ingest.rs`, `src/index.rs`)**:
  - Charge title prefix tokens in `retain_anchor_bands`, guard empty `lens` slices, and add `serialize_transition_chains_within_budget`.
  - Fix lossy multi-byte UTF-8 BPE decoding in `O200kTokenizer` and `PluggableBpeTokenizer`, rank overflow, and Base64 validation.
  - Fix UTF-8 char truncation, `unsafe impl` parsing, Python/TS/Go comment & string tracking, and scoped single-line call-graph extraction in `code.rs`.
  - Validate calendar dates in `parse_iso_day`, protect ISO-8601 timestamps and word boundaries in `resolve.rs`/`normalize.rs`, use calendar-exact month/year shifts, and improve Unicode Latin & `々` handling plus symmetric numeric contrast in `text_norm.rs`.
  - Prevent cyclic derivation provenance and upgrade `retract_derived` to well-founded grounding.
  - Prevent `FederatedMount` Mutex poisoning on worker panic, propagate fallback panics, and avoid unnecessary `merge_scratch` cloning.
  - Deduplicate `word_hashes` in `Index` and keep `Index` synced on duplicate `FactId` re-ingest.
- **Additional Fixes & Performance (PRs #13, #14, #25, #30, #31, #32)**:
  - Cache per-fact title token costs and prune dominated candidates in greedy `pack::pack` (PR #13).
  - Preserve existing facts on tentative/negative Japanese endings during automatic supersession (PR #14).
  - Scan Neveremem frontmatter closing `---` lines in source order across mixed LF/CRLF files (Issue #5 / PR #25).
  - Reject non-hex signed `\uXXXX` escapes, enforce strict `u64`/decimal-string MCP `fact_id` validation, and seed `retract_derived` only with referenced base facts (PR #25).
  - Fix macOS `MAP_PRIVATE` BsrcStore test and decouple `Bpack::open` O(1) validation from non-Unix `Backing::Owned` fallback for Windows CI parity (Issues #26, #27 / PRs #30, #31).
- **OSS Quality & Supply Chain**: Add 3-OS GitHub Actions CI (Node 24 native actions), OpenSSF Scorecard workflow (Issue #29 / PR #32), `CONTRIBUTING.md`, `SECURITY.md`, clean `clippy -D warnings`, clean `rustdoc -D warnings`, and updated docs.

## [0.1.0] - 2026-04-01

### Added
- Initial release of Babelea deterministic token-space knowledge and cognitive memory engine.
