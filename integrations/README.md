# Agent Integrations (Hermes Agent, Claude Code, Codex CLI, Cursor, MCP)

Babelea operates as a local memory service across your personal and coding agents, and Babelea automatically initializes an empty `.bpack` via `babelea serve` and `babelea hook` on first run with no manual export step.

## 1. Hermes Agent (`MemoryProvider` Plugin — Automatic Pre-Turn Recall & Capture)

The [`integrations/hermes/README.md`](hermes/README.md) guide covers setup and configuration.

```bash
cargo install --locked --git https://github.com/am0921/Babelea-preview
hermes plugins install am0921/Babelea-preview#integrations/hermes --enable
hermes config set memory.provider babelea
```

## 2. Claude Code (`UserPromptSubmit` / `Stop` / `PreCompact` Hooks + MCP)

Copy the hook and MCP entries from [`integrations/claude-code/settings.example.json`](claude-code/settings.example.json) into `~/.claude/settings.json` (replacing `~` with your home directory path if your shell disables tilde expansion in JSON commands):

- **`UserPromptSubmit` (`babelea hook prefetch`)**: Injects unlabeled pre-existing memory before each turn when matched, and outputs **0 bytes** on unmatched prompts so normal coding behavior is untouched.
- **`Stop` & `PreCompact` (`babelea hook ingest`)**: Captures durable facts and episodic turns automatically with bi-temporal auto-supersession.

## 3. Codex CLI / Cursor / Cline / Windsurf / Goose (Standard stdio MCP)

Use the same paths in each client for shared memory. For Hermes, set `store_dir` to the corresponding directory. Keep compiled research packs separate from writable memory.

```json
{
  "mcpServers": {
    "babelea": {
      "command": "babelea",
      "args": [
        "serve",
        "/path/to/.babelea/memory.bpack",
        "--tombstone",
        "/path/to/.babelea/memory.btomb",
        "--wal",
        "/path/to/.babelea/memory.bwal",
        "--auto-compact",
        "2048",
        "--mem-repo",
        "/path/to/.babelea/mem_repo"
      ]
    }
  }
}
```

## 4. Dual-model research with Codex CLI or T3 Code

Compile the corpus once with `babelea research-ingest ./papers /absolute/path/library.bpack`. Keep the generated `.bsrc` and `.bres` beside it. Each agent gets a separate stdio server pointing at that pack and its shared `library.jsonl`. Use the [routing template](codex/AGENTS.example.md) for agent instructions.

For the proposer, put this entry in its Codex configuration.

```toml
[mcp_servers.babelea]
command = "babelea"
args = ["serve", "/absolute/path/library.bpack", "--actor", "alpha:alice:proposer"]
```

For the auditor, use a separate configuration and process.

```toml
[mcp_servers.babelea]
command = "babelea"
args = ["serve", "/absolute/path/library.bpack", "--actor", "beta:bob:auditor"]
```

For a JSON MCP client use the `mcpServers` structure in section 3, replacing `args` with the corresponding array above. Replace the sample family and principal with real, distinct identities. Give each agent access only to its own server. With neither `--actor` nor `BABELEA_RESEARCH_ACTOR`, witness submissions are limited to observations.

1. Query and inspect a claim, then have the proposer submit its subject digest using `babelea_research_record_witness`.
2. The auditor challenges a specific proposal epoch or accepts it. A challenge needs a fresh proposal answering all pending epochs before acceptance.
3. The host runs the external verifier and records the actual result via `babelea research-check`. Keep the CLI, direct ledger writes and other agents' connections out of model reach. The actor flag does not limit ordinary memory writes.
4. Reread the claim, check composition and use the frontier to schedule work. Follow the [Research Mode v2 guide](../docs/RESEARCH.md) or [日本語版](../docs/RESEARCH.ja.md) for exact arguments.
