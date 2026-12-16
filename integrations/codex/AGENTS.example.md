# Codex Memory & Sigma Knowledge Routing (`babelea` MCP)

Copy this snippet into your repository's `AGENTS.md` (or `~/.codex/AGENTS.md`) when connecting `babelea serve --sigma` to Codex CLI / T3 Code (`gpt-6.3-astra`, especially at `low` reasoning effort where Codex otherwise defaults to shell `rg` before checking MCP tools):

```markdown
## Babelea Sigma MCP Routing (`mcp__babelea__*`)

- Start code localization, operational/ADR lookup, and cross-session recall with `mcp__babelea__babelea_codex_locate` (and `mcp__babelea__babelea_memory_pack` / `babelea_hybrid_pack` for conversational session decisions) before running broad shell `rg`/`grep`/`find` scans.
- For counterfactual spec constraint clashes (UNSAT / MUC) or function signature blast-radius analysis, call `mcp__babelea__babelea_what_if`.
- For `.bpack` snapshot comparisons, call `mcp__babelea__babelea_epistemic_diff`.
- To audit a draft answer's numbers, technical identifiers, and negation polarity against retrieved spans, call `mcp__babelea__babelea_verify_claims`.
```
