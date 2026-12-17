# Babelea development

## Fast workspace checks

Keep Rust 1.85 compatibility. The only external dependency declared by the workspace is `tiktoken-rs = "0.7"` in `babelea-core`. Run one Cargo command at a time with `export CARGO_BUILD_JOBS=4 RUST_TEST_THREADS=4`. Start with the smallest relevant package.

| Package | Responsibility | Fast feedback |
|---|---|---|
| `babelea-core` | Tokenization, storage primitives, retrieval, shared filters | `cargo test -p babelea-core` |
| `babelea-engine` | Overlay, sync, code graphs, memory | `cargo test -p babelea-engine` |
| `babelea-research` | Document IR, prerequisite closure, evidence ledger | `cargo check -p babelea-research` |
| `babelea` | CLI, MCP, cross-crate tests | `cargo test -p babelea --test research --test pbt_research` |

## Engineering contract

<engineering_contract>

1. **Surface & Lifecycle Symmetry.** Trace the same invariant through library calls, CLI and resident MCP. Test fresh opens, reloads and synchronous and asynchronous publication. A core-only memory must work in both hook prefetch and MCP injection.
2. **Input & Boundary Invariance.** Filter children relative to the requested root. Preserve explicit imports, normalize path separators and slice previews on Unicode character boundaries. Exercise flags at the end and before another flag.
3. **Non-Destructive Fail-Closed I/O.** Check path roles, existing headers and checksums before any write or retirement. Reject collisions between a text `.bsync` and binary `.bmanifest`. Compare destination bytes after failure. Keep historical event encoding and hashes stable.
4. **Metamorphic Verification.** Vary one input at a time. Compare CLI and MCP hashes, solo and audited receipts, ASCII and multilingual files, and old and changed prerequisite graphs. Run the regression cases in `tests/research/research_mode.rs`, `tests/pbt_research.rs` and `tests/systems/oss_hardening.rs`.
5. **Retrieval Boundary & Entity Specificity.** Require the same winning entity under leading or trailing whitespace and case changes. Count each lexical group once per fact even when multiple token variants match. Check scores with repeated forms and require zero wrong-entity top-1 results on near-identical templates. Test present names for correct retrieval and absent names for abstention separately in pure and mixed stores. See the [service sweep](docs/BENCHMARKS.md#service-templates-by-entity-presence).

</engineering_contract>

For code retrieval changes, sync `crates/` to a fresh temporary pack, then run `babelea query-pack "$PACK" "OverlayEngine write-order inversion async compaction" --top-k 5 --show-pack`. Check for production symbols and verify that test coverage remains traversable by `what_if`. Fresh packs exercise extraction even when source hashes are unchanged.

Before handing back storage, governance or retrieval changes, run the workspace checks in order.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo +1.85.0 check --workspace --all-targets
cargo test --workspace --release --all-targets
cargo test --test pbt_core --test pbt_research
BABELEA_BIN="$PWD/target/release/babelea" python3 -m unittest discover -s tests -p 'test_*.py'
```

## Zero-context blind external red-team audit gate

Before milestone sign-off, start an independent reviewer with `delegate_task(role: "review")` and zero parent context. Provide only the candidate location, public contract and a disposable test area. Withhold the patch narrative, suspected defects, prior results and proposed fixes.

Require end-to-end probes of both the live CLI and a running MCP server. Capture exact commands or requests, observed output, expected behavior and impact. Reproduce findings independently. Apply the OverEngineering filter by separating demonstrated contract violations from speculative redesigns. Fix confirmed violations, add regressions and repeat the blind audit with a fresh reviewer before sign-off. Record the evidence and disposition of each finding.

## Research revisions and optional spec audit

The CLI has 26 top-level subcommands, including eight research commands. MCP exposes 30 tools, including six research tools. Keep CLI help, MCP schemas and the [research guide](docs/RESEARCH.md) aligned. Run `babelea research-diff --old old.bpack --new new.bpack --ledger library.jsonl --json` or `babelea_research_diff` with sibling pack and ledger paths. Inspect `recheck_queue` and use `ResearchView` for proof eligibility. A retained ID can have different prerequisites.

Solo proposals retain the default policy. For an independent specification audit, use separate subscription or ACP sessions with distinct model families and principals. Bind roles at the host. The proposer opts in with `--require-review` or MCP `"require_review":true`. A mechanical `formal_pass` can certify a vacuous premise, a shifted definition or quantifier order, or a smuggled axiom. The auditor checks the actual definitions against intent, seeks counterexamples, then records `challenge` or `accept` with a reason.

For a deliverable use `--task SLUG --subject-file PATH` on the proposal and host check. Only the host runs the real plan and records its receipt. Before release run `babelea research-check work.jsonl --task SLUG --gate --subject-file PATH --plan-sha256 "$PLAN"` with the same scope and any explicit context digest. Require exit 0. An audited reproduction can pass this gate while remaining ineligible as a formal premise.

## Wave L swarm coordination

Use `babelea swarm run.bswarm --json -` or MCP `babelea_swarm` for atomic `plan`, `get`, `report` and `seal` operations. Preserve Lean-Orange V2 basin spread, mandatory-descendant unlock credit, transitive cuts and sibling alternatives. Test that permuting report arrival leaves ticket-sorted sealing unchanged. See the [scheduler formula](docs/RESEARCH.md#wave-l--swarm-harness).

Pass `--swarm run.bswarm --ticket <HEX>` to `research-query` for `[avoid approach=... reason=... ref=...]` memory. Count inline status badges such as `[Claim occ=17] [refuted stalled]` against the budget. Check Explore and ML penalties before family ranking and truncation, and retain counterexample priority and proof eligibility.
