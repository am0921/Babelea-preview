# Babelea routing for Codex CLI and T3 Code

Copy either or both sections into `AGENTS.md`. They assume the unified `babelea serve` server is named `babelea`. If the client prefixes tool names, use its advertised name, for example `mcp__babelea__babelea_codex_locate`. See [configuration](../README.md) for isolated proposer and auditor processes.

```markdown
## Code/Ops Sigma Routing

- Start a code or operations lookup with `babelea_codex_locate` using `symbol`, `query` or `fact_id`. Check the cited files against the working tree before editing. Use targeted repository search when the index is stale or incomplete.
- For prior decisions, use `babelea_memory_pack` for conversations or `babelea_hybrid_pack` for facts and turns. Treat missing evidence as an open question.
- Before changing a constraint or API, call `babelea_what_if` with `spec_mutation` or the pair `symbol` and `new_signature`. Inspect conflicting spans, callers and decision records. Run the relevant project tests.
- Compare knowledge snapshots with `babelea_epistemic_diff` using `old_bpack_path` and optionally `new_bpack_path` in the bound pack directory.
- Check a draft with `babelea_verify_claims` using `draft_response` and `spans` or `query`. Resolve unsupported numbers, identifiers and negations against the original source. Use `babelea_issue_proof` and `babelea_verify_proof` when source inclusion is required.
```

```markdown
## Autonomous Dual-Model Research Loop

- Use only your host-assigned MCP connection. Never impersonate another actor, edit the ledger directly, run the host verifier command or supply an actor in tool arguments.
- Call `babelea_research_query` in `explore` mode, then `counterexample` or `ml` as relevant. Preserve occurrence IDs as strings. Call `babelea_research_inspect_claim` to read verbatim evidence, prerequisites, uncertainty, tombstones, state and history.
- Keep the same `scope` for a revision. Pass the latest `snapshot` on dependent calls. If stale, inspect again before deciding whether to write. If a reply is lost, check the ledger before resubmitting.
- After re-ingestion use `babelea_research_diff` with `old_bpack_path`, `new_bpack_path` and `ledger_path`. Review `recheck_queue` before reusing evidence.
- Use `babelea_research_compose` with `roots` and justified `aliases`. Investigate `core_occ_ids` on `unsat`. Record unsupported or unmapped assumptions. Do not infer proof from `sat_fragment` or `unknown`.
- Proposer only. Call `babelea_research_record_witness` with `action` set to `propose`, `occ_id` and the actual `subject_sha256`. For a revision, include every pending epoch in `answers` and explain each fix in `note`.
- Auditor only. Independently examine the current submission. Use `babelea_research_record_witness` with `occ_id`, `proposal` and `action` set to `challenge` with an `objection`, or `accept` after review. Require a fresh answer after any objection. Acceptance only establishes `reviewed`.
- Report observations with `action` set to `report` and `outcome` set to `env_fail`, `inconclusive` or `counterexample_candidate`. Leave formal and empirical receipts to the trusted host.
- Call `babelea_research_frontier` with `targets` and known `requires` edges. Examine `threatened` before relying on downstream results. Use `restored` and `newly_ready` to prioritize work. After a host receipt, recheck `proof_eligible` and query in `proof` mode before using a premise. State the assumptions and cite the occurrence IDs.
```
