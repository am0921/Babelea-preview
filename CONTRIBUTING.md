# Contributing to Babelea

Thank you for your interest in contributing to **Babelea**!

## Design Principles

Babelea is intentionally lightweight and deterministic:

- **Zero neural weights, zero LLM calls** inside the core engine.
- **Minimal dependencies**: keep `Cargo.toml` lean (`tiktoken-rs` is currently the only external crate dependency) and keep the Hermes Python integration 100% stdlib-only.
- **Exact token-budget invariants**: packing and serialization routines must never silently exceed `budget_tokens`.
- **Safe binary parsing & atomic persistence**: untrusted `.bpack` / `.bmem` / `.btomb` / `.bwal` inputs and JSON-RPC messages must return clean errors rather than panicking or invoking UB, and file writes should be atomic (`temp -> fsync -> rename`).

## Development Workflow

The root `babelea` package provides the public API, CLI and RPC server. Both
`babelea-engine` (storage, code and memory) and `babelea-research` (research
indexing and governance) depend only on `babelea-core`. Shared formats,
tokenization and fact ingestion primitives live in core.

### Prerequisites

- Rust 1.85+ (Edition 2021)
- Python 3.10+ (for `integrations/hermes` verification)

### Local Verification

Before opening a pull request, please verify all checks pass locally:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --locked --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --locked --no-deps
cargo test --workspace --locked --release --all-targets
cargo test --locked --test pbt_core --test pbt_research
cargo build --locked --release --bin babelea
python3 -m py_compile integrations/hermes/__init__.py integrations/hermes/cli.py
BABELEA_BIN="$PWD/target/release/babelea" python3 -m unittest discover -s tests -p "test_*.py" -v
```

The integration targets are `storage`, `systems`, `retrieval`, `research`, `pbt_core` and `pbt_research`. To run one module, use a filter such as `cargo test --locked --test storage -- bpack::`.

CI also runs `cargo check --workspace --locked --all-targets` on Rust 1.85. Only `ci-gate` needs to be required for branch protection or the merge queue. A documentation-only change still runs the dependency guard and reports this check.

### Releases

A manual Release workflow run builds archives and `SHA256SUMS.txt` without publishing. Pushing a tag matching the package version (for example, `v0.2.0` for `0.2.0`) also publishes the Linux x86-64, macOS arm64 and Windows x86-64 archives. The release job rejects version mismatches before compilation.

### Pull Requests

1. Branch off `main` with a descriptive branch name (e.g., `fix/...` or `feat/...`).
2. Add targeted regression tests for bug fixes and new behaviors.
3. Keep commits focused and update `README.md` / `docs/SPEC.md` when user-facing CLI flags, MCP tools, or format details change.
