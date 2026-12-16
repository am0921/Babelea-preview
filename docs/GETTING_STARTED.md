# Getting started with research packs

Build the CLI with Rust 1.85 or later using `cargo install --locked --path .`. Run the example in an empty directory.

```bash
mkdir papers
printf '%s\n' 'Assume $0 < x < 1$. The sequence converges.' > papers/limit.tex
babelea research-ingest papers original.bpack
babelea research-query original.bpack 'sequence converges'
printf '%s\n' 'An independent estimate holds.' > papers/other.tex
babelea research-ingest papers updated.bpack
babelea research-diff --old original.bpack --new updated.bpack --json
```

The report should list `other.tex` in `added_documents` and keep the original occurrences. Store each pack with its own `.bsrc` and `.bres` sidecars. To compare proof history, add `--ledger original.jsonl` to the last command.

Use `babelea serve updated.bpack` for MCP. The server advertises 29 tools, including six research tools. Call `babelea_research_diff` with the following arguments when the ledger is available.

```json
{"old_bpack_path":"original.bpack","new_bpack_path":"updated.bpack","ledger_path":"original.jsonl"}
```

A change to a mandatory prerequisite can invalidate a check even if the theorem keeps its occurrence ID. Inspect each revision in `recheck_queue` and use `--pack updated.bpack` for the new proposal and host check. The comparison itself never appends evidence. The [research guide](RESEARCH.md) covers all eight research subcommands, including the separate proposer, auditor and verifier roles.
