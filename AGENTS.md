# Babelea development

Keep Rust 1.85 compatibility and the single direct dependency on `tiktoken-rs`. Run formatting, Clippy, rustdoc, release tests and both debug property suites when changing retrieval or storage.

## Research revisions

The CLI has 25 top-level subcommands, including eight research commands. MCP exposes 29 tools, including six research tools. Keep the CLI help, tool schemas and [research guide](docs/RESEARCH.md) in sync.

Use `babelea research-diff --old old.bpack --new new.bpack --ledger library.jsonl --json` or `babelea_research_diff` with sibling `old_bpack_path`, `new_bpack_path` and `ledger_path` values. Both compare snapshots without appending evidence. Review `recheck_queue` and use `ResearchView` for proof eligibility. A retained occurrence ID alone cannot establish that the prerequisites match the checked revision.
