<p align="center">
  <img src="assets/babelea-icon.svg" alt="Babelea" width="128" height="128" />
</p>

<h1 align="center">Babelea Preview (+ Autonomous Research Mode)</h1>

<p align="center">
  <strong>Next-generation RAG &amp; Autonomous Research Engine for LLM agents</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://github.com/am0921/Babelea-preview/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-GitHub_Actions-blue.svg" alt="CI" /></a>
</p>

<p align="center"><strong>English</strong> | <a href="README.ja.md">日本語</a></p>

---

This [preview](https://github.com/am0921/Babelea-preview) builds on [deshihito/Babelea-preview](https://github.com/deshihito/Babelea-preview) and [Babelea](https://github.com/Babelea/Babelea). It combines local memory, code search and **Research Mode v2** in one Rust library, CLI and MCP server.

- Pack facts, conversation turns and source spans under a BPE token budget. The engine runs locally without an embedding service. Its only direct crate dependency is `tiktoken-rs`.
- Use Sigma to trace callers, check constraints, audit citations and compare or merge knowledge snapshots. A `BproofCertificate` has a **64-byte header** plus span records and Merkle inclusion proofs over **4 KiB source pages**. SHA-256 uses x86 SHA-NI or ARMv8 SHA2 when available.
- Retrieve papers with their assumptions, compare formulas across LaTeX and Unicode, and record independent reviews and host checks in a SHA-256 hash chain. [Research Mode v2](docs/RESEARCH.md) explains the formats and trust boundary.

## Installation

```bash
cargo install --locked --git https://github.com/am0921/Babelea-preview   # CLI / MCP server
cargo add babelea --git https://github.com/am0921/Babelea-preview   # Rust library
```

Rust 1.85 or later. Installation builds from source.
For upstream preview: `https://github.com/deshihito/Babelea-preview` · For mainline stable: `cargo install babelea`

## How to use it

### Research Mode v2

In a fresh directory, create two short papers with independent assumptions.

```bash
mkdir -p papers
printf '%s\n' 'Assumption: x < 1.' 'Theorem: The upper estimate holds.' > papers/a.md
printf '%s\n' 'Assumption: y >= 1.' 'Theorem: The lower estimate holds.' > papers/b.md
babelea research-ingest papers library.bpack --pack papers
babelea research-query library.bpack 'upper lower estimate' --mode explore --budget 600
```

Copy the `occ=` IDs from your results if the files differ. Equating `x` and `y` makes the assumptions incompatible. `research-compose` returns `unsat` and a minimal unsatisfiable core (MUC). `research-frontier` ranks the next checks in the dependency DAG and flags threatened claims.

```bash
A=1295378571427301373
B=13384681966737912375
babelea research-compose library.bpack --roots "$A,$B" \
  --aliases '[[{"binder_occ":"5167241828083978516","symbol":"x"},{"binder_occ":"8736179444090374606","symbol":"y"}]]'
babelea research-frontier library.bpack --targets "$A,$B" --limit 5
babelea research-inspect-claim library.bpack --occ "$A"
```

The following transcript assumes a fresh ledger and no concurrent appends. Set `SUBJECT` and `REVISED` to the SHA-256 digests of the original and revised work (64 hex digits). In a shared ledger, substitute the actual returned epochs for 1, 2 and 3. Give each model its own process.

```bash
babelea research-witness library.jsonl --occ "$A" --actor alpha:alice:proposer \
  --action propose --subject-sha256 "$SUBJECT"
babelea research-witness library.jsonl --occ "$A" --actor beta:bob:auditor \
  --action challenge --proposal 1 --objection 'Justify the strict upper bound.'
babelea research-witness library.jsonl --occ "$A" --actor alpha:alice:proposer \
  --action propose --subject-sha256 "$REVISED" --answers 2 --note 'Added the strict-bound case.'
babelea research-witness library.jsonl --occ "$A" --actor beta:bob:auditor \
  --action accept --proposal 3
```

Acceptance marks the revision `reviewed`. Only the trusted host runs the external checker and records its result. Set `PLAN` to the check plan digest, `RESULT_FILE` to the captured artifact and `OUTCOME` to the observed result, such as `formal_pass` for a verified proof or `refuted` for a confirmed counterexample.

```bash
babelea research-check library.jsonl --occ "$A" --actor host:runner:verifier \
  --proposal 3 --subject-sha256 "$REVISED" --plan-sha256 "$PLAN" \
  --artifact-file "$RESULT_FILE" --outcome "$OUTCOME"
babelea research-query library.bpack 'upper estimate' --mode proof --ledger library.jsonl
```

### Wave L · Swarm Harness

`research-query` marks uncertain claims inline, for example `[Claim occ=17] [unproved_hole challenged]`. Explore and ML lower the rank of stalled or refuted branches before selecting the top results. Coordinate workers with `babelea swarm run.bswarm --json -` or MCP `babelea_swarm` (`plan`, `get`, `report`, `seal`). [Lean-Orange V2](docs/RESEARCH.md#wave-l--swarm-harness) spreads work across basins and seals reports in ticket order. Pass `--swarm run.bswarm --ticket <HEX>` to `research-query` to see which approaches to avoid.

### Compare research revisions

Research Mode has eight CLI subcommands. Use the read-only `research-diff` after rebuilding your sources under a new pack name.

```bash
babelea research-ingest papers updated.bpack --pack papers
babelea research-diff --old library.bpack --new updated.bpack --ledger library.jsonl --json
```

Check `recheck_queue` for proposals with missing occurrences or changed prerequisites. Pass `--pack updated.bpack` when proposing and checking against the updated pack with the original ledger. In MCP, call `babelea_research_diff` with sibling filenames in `old_bpack_path`, `new_bpack_path` and optional `ledger_path`. See [Getting started](docs/GETTING_STARTED.md) for an example.

### Try standard memory from the CLI

```bash
echo "Prod moved to Tokyo region in December." > notes.txt
echo "The staging environment runs in Osaka." >> notes.txt

# Compile notes into a memory file
babelea export notes.txt knowledge.bpack --pack notes

# Ask
babelea query-pack knowledge.bpack "What region is prod in?" --budget 256 --show-pack
# -> Prod moved to Tokyo region in December.
```

### Unified MCP server

`babelea serve` advertises [30 tools](docs/SPEC.md#7-unified-mcp-server), including the six `babelea_research_*` tools. The optional `--actor family:principal:role` binds the server process. Omit it and leave `BABELEA_RESEARCH_ACTOR` unset for report-only witness access.

```json
{
  "mcpServers": {
    "babelea": {
      "command": "babelea",
      "args": ["serve", "/abs/path/to/library.bpack", "--actor", "alpha:alice:proposer"]
    }
  }
}
```

Call `babelea_research_query` with the following arguments. Launch a separate server for the auditor using `beta:bob:auditor`.

```json
{"query":"upper estimate","mode":"explore","budget_tokens":600,"top_k":32}
```

Inspect a source with `babelea_research_inspect_claim` and submit proposals or reviews through `babelea_research_record_witness`. The [research guide](docs/RESEARCH.md) includes JSON requests for `babelea_research_compose` and `babelea_research_frontier`. Verifier receipts stay on the host CLI.

Ready-made setups and `AGENTS.md` routing templates for Codex, T3 Code, Claude Code, and Hermes Agent are in [`integrations/`](integrations/README.md) and [`integrations/codex/AGENTS.example.md`](integrations/codex/AGENTS.example.md).

### As project knowledge

```bash
babelea sync ./src project_code.bpack
babelea query-pack project_code.bpack "Which worker handles batch jobs?" --budget 256 --show-pack
```

### As a Rust library

```rust
use babelea::memory::{MemoryConfig, MemoryIndex};
use babelea::tokenizer::O200kTokenizer;

let tok = O200kTokenizer::new();
let mut mem = MemoryIndex::new();
mem.add_turn(&tok, "s1", "t1", 19800, "Alice: I started learning pottery last week.");
mem.add_turn(&tok, "s2", "t2", 19807, "Bob: How is the ceramic mug coming along?");

let pack = mem.retrieve_and_pack(&tok, "What hobby did Alice pick up?", &MemoryConfig::default());
assert!(pack.total_tokens <= 500);
```

## Benchmarks

| Benchmark | TURN | MEAN | SESSION |
|---|---:|---:|---:|
| LoCoMo (1,978 questions) | 88.1% | 91.6% | 96.4% |
| LongMemEval-S (479 questions) | 96.9% | 97.9% | 98.2% |

These are historical memory retrieval results. Run `babelea bench library.bpack --iters 10` to time a local pack.

[Wave K2 measurements](docs/BENCHMARKS.md) cover seven retrieval collections, abstention errors, and Research Mode latency and memory by corpus size.

## Fork relationship and scope

`am0921/Babelea-preview` (`0.3.0-am0921`, `publish = false`) is an independent research and engineering fork focused on deterministic retrieval, polyglot code intelligence, Research Mode v2 and multi-agent swarm coordination. We removed unused WASM, FFI, BVocab, SigmaBench and CSR components. We do not guarantee binary or API compatibility with upstream or other forks. We adopt changes only after measuring their effects and costs.

## Storage wire formats and compatibility

| File | Current format | Compatibility |
|---|---|---|
| `.bpack` | v2 | Keep the search index with its matching source. |
| `.bsrc` | Digest-bound | Use source bytes from the same pack generation. |
| `.btomb` | v2 | v1 fails closed with `unsupported legacy .btomb v1 sidecar`. Rebuild from source. Deleting the sidecar can resurrect tombstoned facts. |
| `.bmanifest` | v3 | Binary ingest manifest. |
| `.bmem` | v3 | Memory pack. |
| `.bsync` | Text | Code sync manifest. Use a separate path from `.bmanifest`. |
| Ledger (`.jsonl`) | v3 | Hash-chained events. v1 entries count only as observations. |

## Docs

- [Research Mode Guide (EN)](docs/RESEARCH.md) · [自動研究ガイド (日本語)](docs/RESEARCH.ja.md) — autonomous research workflow, `.bres` sidecar, `EvidenceLedger`, and Research Mode v2 MCP tools
- [Specification](docs/SPEC.md) — binary formats, write-time pipeline, Sigma, and Research contracts
- [Integrations](integrations/README.md) · [Codex / Research `AGENTS.md`](integrations/codex/AGENTS.example.md) — Codex CLI, T3 Code, Claude Code, Hermes Agent, and MCP setup
- [Upstream Preview (`deshihito/Babelea-preview`)](https://github.com/deshihito/Babelea-preview) · [Mainline Babelea](https://github.com/Babelea/Babelea)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

[MIT](LICENSE)
