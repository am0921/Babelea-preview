# Research Mode v2

**English** · [日本語](RESEARCH.ja.md) · [MCP catalog](SPEC.md#7-unified-mcp-server)

Research Mode keeps each occurrence attached to its exact source and prerequisites. A proposer develops a result, a second model audits it, and a host records evidence from a separate verifier. A review and a successful machine check have different effects on the ledger.

## 1. Explore two papers

Start in an empty directory. Both papers use the same threshold but introduce separate variables.

```bash
mkdir -p papers
printf '%s\n' 'Assumption: x < 1.' 'Theorem: The upper estimate holds.' > papers/a.md
printf '%s\n' 'Assumption: y >= 1.' 'Theorem: The lower estimate holds.' > papers/b.md
babelea research-ingest papers library.bpack --pack papers
babelea research-query library.bpack 'upper lower estimate' --mode explore --budget 600
```

Use the `occ=` IDs in the rendered text. The following IDs assume the exact file names and bytes above. First inspect both sources. Only supply the alias if the two variables really denote the same quantity.

```bash
A=1295378571427301373
B=13384681966737912375
babelea research-compose library.bpack --roots "$A,$B" \
  --aliases '[[{"binder_occ":"5167241828083978516","symbol":"x"},{"binder_occ":"8736179444090374606","symbol":"y"}]]'
babelea research-frontier library.bpack --targets "$A,$B" --limit 5
babelea research-inspect-claim library.bpack --occ "$A"
```

With the alias, `x < 1` and `1 ≤ y` conflict. The minimal unsatisfiable core (MUC) is the pair of assumption IDs. Omit `--aliases` and the solver returns `sat_fragment` for the two independent variables. Use `research-frontier` to pick the next check and `research-inspect-claim` to review evidence before proposing a result.

## 2. CLI contract

```text
babelea research-ingest INPUT PACK [--pack NAME]
babelea research-query PACK [--] QUERY [--ledger FILE] [--scope SCOPE] [--mode MODE] [--budget N] [--top-k N] [--swarm run.bswarm --ticket HEX]
babelea research-inspect-claim PACK --occ IDS [--ledger FILE] [--scope SCOPE]
babelea research-witness LEDGER [--expected-head HEX] [--pack PACK] (--occ IDS | --task SLUG) [--context-sha256 HEX] [--scope SCOPE] [--actor ACTOR] [--action ACTION] [ACTION_FLAGS]
babelea research-check LEDGER [--expected-head HEX] [--pack PACK] (--occ IDS | --task SLUG) [--context-sha256 HEX] [--scope SCOPE] [--actor FAMILY:PRINCIPAL:verifier] --proposal EPOCH (--subject-sha256 HEX | --subject-file PATH) --plan-sha256 HEX (--result-sha256 HEX | --artifact-file PATH) --outcome OUTCOME
babelea research-check LEDGER [--expected-head HEX] (--occ IDS | --task SLUG) [--scope SCOPE] --gate [--pack PACK] [--context-sha256 HEX] [--subject-sha256 HEX | --subject-file PATH] [--plan-sha256 HEX]
babelea research-compose PACK [--ledger FILE] [--scope SCOPE] [--roots IDS] [--aliases JSON] [--confirmed-atoms JSON] [--scopes JSON] [--json JSON|-]
babelea research-diff --old OLD.bpack --new NEW.bpack [--ledger FILE] [--json]
babelea research-frontier PACK [--ledger FILE] [--scope SCOPE] [--targets IDS] [--requires JSON] [--limit N] [--json JSON|-]
```

`PACK` is a `.bpack`. Ingestion defaults to pack name `research`. Single-pack read commands use the sibling `<stem>.jsonl` unless `--ledger` overrides it. A missing ledger is empty. Pass `--ledger` to include evidence in `research-diff`. Both append commands take the ledger path directly, create it as needed and print the event plus `state`.

Pass `--expected-head HEX` to `research-witness` or `research-check` (including `--gate`) to require a specific ledger snapshot. Use the last trusted event’s 64-digit `sha256`, or 64 zeros for an empty ledger. A malformed or stale head fails without appending. Keep the trusted digest separately to detect rollback.

For `--occ`, `research-witness --action propose` and `research-check` open `--pack PACK` or the ledger’s sibling `<stem>.bpack` to bind `context_sha256` to the current prerequisites. The other witness actions (`report`, `challenge`, `accept` and `withdraw`) open the pack when specified or when the sibling exists. Without a pack, `state` reflects ledger history alone and cannot verify current prerequisites.

- `IDS` contains comma-separated unsigned 64-bit IDs in decimal or `0x`/`0X` hex. A revision combines 1–128 IDs (sorted and deduplicated) with an exact `Scope`. Joint evidence cannot certify each member individually. In JSON, use decimal strings to avoid rounding above 2⁵³−1.
- `SCOPE` accepts `run.dtype=fp32,run.seed=42` or the equivalent array below. The engine sorts up to 128 distinct `(slot, dimension)` keys. Ordinary keys and values use 1–64 ASCII letters, digits, underscores, dots or hyphens. Free text without assignment syntax becomes one exact `legacy.text` value. Omission means an empty scope. Query prose never sets the revision scope.
- Both graph commands accept an object via `--json OBJECT`, `--json -` or piped stdin (4 MiB limit) with only `--ledger` and/or `--scope` flags. Use the MCP graph fields below, pass the ledger via `--ledger` and supply each field once. CLI `--roots`, `--targets` and `--answers` also accept JSON arrays.

```json
[{"slot":"run","dimension":"dtype","value":"fp32"},{"slot":"run","dimension":"seed","value":"42"}]
```

### Retrieval and inspection

`research-query` defaults to `explore`, 512 BPE tokens and `top_k=32`. It prints the rendered string without appending a newline. The budget includes labels, IDs, evidence, separators and mandatory prerequisites. A bundle that cannot fit is omitted.

| Mode | What the agent sees |
|---|---|
| `explore` | Candidate claims, conjectures and evidence with less weight on repeated paraphrases |
| `counterexample` | Higher priority for negative evidence and counterexamples |
| `ml` | Emphasis on experiments, reproductions and retryable environment failures |
| `proof` | Eligible roots and their supporting closure under the selected scope |

The proof filter requires a live, unambiguous single-occurrence revision with a current proposal, `formal_pass`, no pending challenge and any required review. Non-hypothesis prerequisites must also qualify. Live, unambiguous hypotheses may be included as conditions if unblocked. A single-occurrence refutation conflicts with the same scope or an unscoped revision. An unscoped query checks all scopes. `OCR_AMBIGUOUS`, `UNRESOLVED_REF`, `PROOF_LOCAL`, `TRUNCATED_SPAN` and `MACRO_UNEXPANDED` block use as a premise.

### Wave L · Swarm Harness

`research-query` adds a second bracket only when a status applies, for example `[Claim occ=17] [unproved_hole challenged stalled]`. Labels count toward the token budget. Their order is `unproved_hole untrusted_axiom unresolved_ref vacuous stale challenged refuted stalled`. A stalled claim has at least two inconclusive reports, pending challenges or failed checks since the last valid formal or reproduction check for that occurrence and scope.

Before family ranking and `--top-k`, `explore` and `ml` divide the score by `(1 + min(stalls, 5))²` and by another 16 if the claim or a mandatory prerequisite is refuted. Such branches lose the ML evidence boost. Use `counterexample` to prioritize negative evidence. Proof eligibility is unchanged.

Send a JSON request on stdin to `babelea swarm run.bswarm --json -` or use MCP `babelea_swarm`. Workers share one atomic `.bswarm` file. Use `plan` to assign tickets, `get` to inspect the wave, `report` to submit results and `seal` to apply them in ticket order, independent of arrival order.

Lean-Orange V2 favors the least occupied basin in each wave, then ranks branches by `(1 + min(g_eff, 31) + 8*prev_progress) / ((1 + p_branch) * (1 + p_basin)^2)`. Only branches in the current plan or research frontier compete. The progress bonus applies only in the wave immediately after a progress report is sealed. Changing the subject or plan digest resets that branch’s history. Changing the context digest resets the entire run’s scheduling history. Effective gain includes credit for unlocking mandatory descendants. Cuts propagate through mandatory dependencies while independent sibling approaches remain available.

Add `--swarm run.bswarm --ticket <HEX>` to `research-query` to recall failed approaches as `[avoid approach=... reason=... ref=...]`. In MCP, pass both `swarm_path` and `swarm_ticket` to `babelea_research_query`. The snapshot must be a regular file beside the bound pack. Up to two complete warnings can use at most one fifth of the token budget, capped at 96 tokens combined.

## 3. Heterogeneous governance

Launch these in separate processes, each connected only to the corresponding agent.

```bash
babelea serve library.bpack --actor alpha:alice:proposer
babelea serve library.bpack --actor beta:bob:auditor
```

The host binds `Actor { family, principal, role }` using `--actor FAMILY:PRINCIPAL:ROLE`. `serve` and `research-witness` fall back to `BABELEA_RESEARCH_ACTOR`, then `anonymous:anonymous:reporter`. MCP request arguments cannot select an actor or submit a `check`. Keep the agents away from the verifier CLI, writable ledger files and each other's transports. Actor labels are host assertions. They do not authenticate a model or restrict unrelated memory tools.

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

The host must actually run and audit the check. `research-check` records a receipt and can hash a file. It never executes the plan. The default actor is `host:runner:verifier`, independent of the environment. Subject, plan and result digests must be nonzero. A receipt must match the active proposal epoch, subject and revision.

| `--action` / MCP `action` | Role and CLI arguments | Effect |
|---|---|---|
| `propose` | proposer, `(--subject-sha256 HEX \| --subject-file PATH) [--require-review] [--answers IDS] [--note TEXT]` | Starts a new proposal. Answer the exact pending epoch set with a nonblank explanation if any are open. Prior acceptance and positive checks reset. |
| `challenge` | auditor, `--proposal EPOCH --objection TEXT` | A nonempty objection clears acceptance and positive checks. Up to 128 pending epochs. |
| `accept` | auditor, `--proposal EPOCH [--note TEXT]` | Requires a fresh proposal after all objections. Both family and principal must differ from the author's, ignoring case. Clears pending objections and sets `reviewed`. |
| `withdraw` | original proposer, `--proposal EPOCH [--note TEXT]` | Removes the active proposal and its positive checks. History and unresolved objections remain. |
| `report` (default) | any actor, `--outcome env_fail\|inconclusive\|counterexample_candidate [--note TEXT] [--artifact-sha256 HEX]` | Observation only. `env_fail` marks retryable work. |

Review is optional until requested or required by a challenge or failed check. An unchallenged proposal can receive a formal pass without prior acceptance. Notes and objections are limited to 4 KiB each.

| Host receipt outcome | State change |
|---|---|
| `formal_pass` | Records a formal pass. After a challenge or failed check, resolve objections and obtain review first |
| `reproduced` | Records empirical reproduction under this scope, without granting formal eligibility |
| `check_failed` | Blocks the revision like a challenge. Answer this event's epoch, obtain a fresh review and rerun the check |
| `refuted` | Marks a persistent refutation and clears positive evidence for this revision |
| `env_fail` | Enables retry without declaring a counterexample |

### Optional dual-model spec audit for deliverables

A checker establishes the statement it receives. A `formal_pass` can still hide vacuous premises, a change from “for every input” to “for some input”, an altered definition or an extra axiom that assumes the conclusion. In separate subscription or ACP sessions, assign a different model family and principal to audit whether the definitions match the intent (Def ≈ Intent). Ask for a witness that satisfies the premises, check quantifier order and inspect every axiom. Record a challenge for a mismatch. On acceptance, explain the checks in `--note`. Acceptance and withdrawal notes enter the SHA-256 chain. Omitting the note or leaving review off preserves the original v3 encoding.

Solo mode keeps the existing proof rules. Opt in per proposal with `--require-review` or MCP `"require_review":true`. A fresh proposal may record a formal pass before review, but it stays ineligible until independent acceptance. A challenge or failed check continues to require review on later proposals. `spec_audited` requires acceptance and either a formal pass or reproduction, with no refutation or open challenges. A solo pass can be proof-eligible with `spec_audited:false`. An audited reproduction can pass a deliverable gate without establishing a theorem.

For a design or artifact use `--task` instead of `--occ`. The trimmed slug (1–256 UTF-8 bytes) and scope identify the revision. No sibling pack is opened. The context defaults to the subject digest. To bind an external specification, repeat `--context-sha256 HEX` on proposal, check and gate. Both CLI commands stream `--subject-file` or accept `--subject-sha256`. MCP takes the digest directly. The server still confines `ledger_path` to its bound directory. Task snapshots use an all-zero shard digest and the actual ledger head.

This example assumes an empty ledger, a reviewed `design.md`, and a host that has run the plan with digest `$PLAN` and captured a successful reproduction in `result.log`. Use the actual proposal epoch and observed outcome.

```bash
babelea research-witness work.jsonl --task parser-v2 --actor alpha:alice:proposer \
  --action propose --require-review --subject-file design.md
babelea research-witness work.jsonl --task parser-v2 --actor beta:bob:auditor \
  --action accept --proposal 1 --note 'Checked definitions, quantifiers and nonempty inputs.'
babelea research-check work.jsonl --task parser-v2 --proposal 1 --subject-file design.md \
  --plan-sha256 "$PLAN" --artifact-file result.log --outcome reproduced
babelea research-check work.jsonl --task parser-v2 --gate --subject-file design.md \
  --plan-sha256 "$PLAN"
```

The read-only `--gate` prints JSON with `ok`, `proposal`, `reviewed`, `formal`, `reproduced`, `spec_audited`, `stale_context` and `reason`. It exits 0 only for an audited current proposal with matching context and any requested subject and plan. Plan matching uses the latest passing check on that proposal. Other cases exit 1 and append nothing. Always supply the intended file and plan for release. For `--occ`, the host recomputes the prerequisite closure from `--pack` or the sibling pack. Use proof mode separately to verify premise eligibility.

The occurrence gate rejects tombstoned or uncertain nodes anywhere in the mandatory closure (`tombstoned`, `uncertain_occurrence`). Mandatory claims outside the audited roots need current formal support. Refutation, an open challenge, missing required review or missing proof blocks release (`unsupported_prerequisites`). An audited reproduction can still satisfy the root check.

### Trust boundary and process isolation (R-04)

```text
Proposer MCP    babelea serve library.bpack --actor family:alice:proposer
                 | propose / withdraw
                 v
             [ ledger ] <--- accept / challenge --- Independent auditor MCP
                 ^           babelea serve library.bpack --actor family2:bob:auditor
                 | receipt
Host-only CLI   babelea research-check library.jsonl --actor host:runner:verifier ...
                 ^
                 | result + artifact
Isolated host   Lean 4 kernel + axiom policy
```

**What the record establishes.** The hash chain exposes broken links and inconsistent event hashes. Receipts bind prerequisites (`context_sha256`), subject bytes (`subject_sha256`) and the verification plan (`plan_sha256`). MCP binds `actor` at server startup and parses requests with `allow_check = false`. Neither client can issue a verifier receipt through MCP.

**What requires a trusted host.** Give the auditor a different family and principal. Isolate the two processes and transports. Restrict ledger writes to the controlled services and host, and deny agents direct filesystem writes and access to the verifier CLI. A single CLI user who can choose every actor can impersonate every role. Hashes alone cannot authenticate actors or establish that verification ran.

Truncating the ledger to a valid prefix preserves the chain and can hide a later challenge. Supply the independently protected checkpoint via `--expected-head HEX` on witness, receipt and gate calls. Reading the pin from the ledger under examination defeats rollback detection. Legitimate concurrent appends also invalidate the pin. Review the intervening events before advancing the checkpoint.

### External Lean 4 kernel verification (R-08)

1. In an isolated Lake project, pin the target declaration, toolchain, complete import closure, command flags and permitted axioms. Hash the plan containing these inputs with SHA-256 to obtain `PLAN`. For this example include `#print axioms MyProject.target` at the end of `Proof.lean` before proposing task `lean-proof`. Compare the file digest with the proposed `subject_sha256` before and after execution. Stop if it changes.
2. Run the following on the host. Capture the actual version, exit status, stdout and stderr in `check.log`.

```sh
lake env lean --version
lake env lean -DwarningAsError=true Proof.lean
```

3. Set `OUTCOME=env_fail` for an unavailable toolchain. Use `OUTCOME=check_failed` for type errors, warnings, `sorryAx`, unapproved custom axioms or an unverifiable axiom report. Only a successful kernel check and a verified target-specific axiom list within policy justify `OUTCOME=formal_pass`. Untrusted source can print misleading output, so a substring match alone is unsafe.
4. Record the receipt with the proposal epoch and protected pre-append head. Review the append, advance the checkpoint and use the new head with the same subject and plan for the release gate.

```sh
babelea research-check work.jsonl --task lean-proof --proposal "$EPOCH" \
  --actor host:runner:verifier --expected-head "$HEAD_BEFORE" \
  --subject-file Proof.lean --plan-sha256 "$PLAN" \
  --artifact-file check.log --outcome "$OUTCOME"
```

Lexical triage can block obvious problems early. Only the external checker can establish what the elaborated proof depends on. In the lab, Lean accepted a false statement derived from a custom axiom and the host rejected it. A failed check alone supplies no counterexample. Keep Lean execution and independent review of the intended statement outside the server.

## 4. Unified MCP contract

Occurrence operations use the bound pack. Task witnesses need no research sidecars. The comparison tool can also open a sibling pack. Read `result.structuredContent`. These examples are separate newline-delimited requests. The third appends an observation.

```jsonl
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_research_query","arguments":{"query":"upper estimate","mode":"explore","budget_tokens":600}}}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_research_inspect_claim","arguments":{"occ_id":"1295378571427301373"}}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_research_record_witness","arguments":{"occ_id":"1295378571427301373","action":"report","outcome":"inconclusive","note":"Awaiting the checker."}}}
```

The five single-pack tools accept optional `scope`, `ledger_path` and `snapshot`. The ledger must be a sibling `.jsonl` or `.bledger` in the bound directory, default `<stem>.jsonl`. Echo the returned `snapshot` object containing `shard_sha256` and `ledger_head_sha256` to detect stale requests. Refresh after each append. Snapshot matching does not freeze tombstones.

- `babelea_research_query` requires a nonblank `query`. Optional `mode`, `budget_tokens` and `top_k` use CLI defaults. MCP caps the two integers at 131072 and 4096. Returns `rendered`, `total_tokens`, `ledger_epoch` and `snapshot`. Only `rendered` counts toward the budget.
- `babelea_research_record_witness` takes exactly one of `task`, `occ_id` or `occ_ids` (1–128). Use the action table above with flat snake_case fields `require_review`, `context_sha256`, `subject_sha256`, `answers` (epoch array), `note`, `proposal` (epoch string), `objection`, `outcome` and `artifact_sha256` as applicable. Omit unrelated fields. Returns the event, revision `state` and new `snapshot`.
- `babelea_research_inspect_claim` takes either `occ_id` or `occ_ids`. Returns `occ_id`, `doc_id`, `source_sha256`, `extracted_sha256`, `extractor_id`, `structure_version`, `scope_path`, `role`, `text`, `byte_span`, `uncertainty_flags`, `dependencies` (each `kind` and `to_occ`), `scope`, `tombstoned`, `proof_eligible`, `state`, `ledger_epoch`, `events` and `snapshot`. History covers all events touching that occurrence. The top-level eligibility accounts for prerequisites.

The append response includes `state` with nullable `proposal`, `author` and `subject_sha256`, the `pending` epoch array, `last_epoch` and boolean flags `require_review`, `reviewed`, `spec_audited`, `formal`, `reproduced`, `refuted`, `retryable` and `proof_eligible`. The proposal digest appears as `context_sha256`. If `stale_context` is true, earlier approvals and checks remain in history and cannot support the current claim.

### `research-diff` / `babelea_research_diff`

Pass `old_bpack_path` and optionally `new_bpack_path` (defaulting to the bound pack). Both packs and their sidecars must be siblings in the bound directory. The read-only report lists added, removed and retained document and occurrence IDs. `retained_but_context_drifted` identifies unchanged occurrence IDs with changed prerequisites. Supply `ledger_path` to classify active proposals into `preserved_revisions` and `invalidated_revisions`. The latter also appear in `recheck_queue`. A preserved context still requires review of live challenges, refutations and tombstones.

Occurrence proposals and host checks load the ledger’s sibling `.bpack` by default. Pass `--pack PACK` if their names differ. Ledger v3 requires `context_sha256` on each proposal and check. The digest binds sorted root IDs, canonical scope and the transitive mandatory graph. Adding an independent paper leaves it unchanged. Keep v2 ledgers separately and submit fresh proposals and checks to a new ledger.

### `research-compose` / `babelea_research_compose`

```json
{
  "roots": ["1295378571427301373", "13384681966737912375"],
  "aliases": [[
    {"binder_occ":"5167241828083978516","symbol":"x"},
    {"binder_occ":"8736179444090374606","symbol":"y"}
  ]],
  "confirmed_atoms": [{
    "occ_id":"5167241828083978516",
    "lhs":{"symbol":{"binder_occ":"5167241828083978516","symbol":"x"}},
    "op":"lt", "rhs":{"decimal":"1"}
  }],
  "scopes": [{
    "occ_id":"5167241828083978516",
    "binding":{"slot":"run","dimension":"dtype","value":"fp32"}
  }]
}
```

`roots` requires 2–32 distinct IDs. The mandatory closure is limited to 512 occurrences and 128 constraint source groups. All other graph fields are optional.

- `aliases` contains up to 512 disjoint groups of 2–512 known `{binder_occ,symbol}` pairs. Equal spelling alone never joins papers.
- `confirmed_atoms` adds up to 2048 hypothetical rows over dense reals. Each `occ_id` and binder belongs to the closure. `op` is `lt`, `le`, `eq` or `ne`. Each operand holds a bound symbol or a signed decimal string with up to 18 integer and 12 fractional digits, without exponents.
- `scopes` adds up to 512 occurrence-specific categorical bindings. Different values for the same slot and dimension conflict. Singular `scope` selects ledger evidence.

The result includes `status`, `snapshot`, `closure`, `active_atoms`, `active_scopes`, `unmapped`, `open_occ_ids`, `unsupported` and `core_occ_ids`. `unsat` gives an inclusion-minimal conflict by source occurrence, even if other constraints are unsupported. Otherwise missing rows or unsupported constraints yield `unknown`. `sat_fragment` means only that the supported fragment is consistent. None of these outcomes certifies a theorem.

An assumption or case may join complete inline inequalities and intervals, for example `Assume $0 < x ≤ 1$ and $y ∈ [2, 3)$.` Unsupported math or connectors invalidate automatic extraction for the entire occurrence. A qualifying subject phrase leaves a `prose_qualifier` obligation open. A conditional such as `For $x > 0$, $y > 0$.` contributes no unconditional constraints. A referenced lemma still needs its own check.

### Contradictory premises

Inspection reports `vacuous` and `vacuous_core`. Only live standing assumptions and case clauses in the `Requires` and `CaseOf` closure contribute constraints. The target's conclusion is excluded. A scalar can inherit its binding from a directly required standing assumption in the same document and lexical scope. Write categorical conditions explicitly, for example `Assume run.dtype=fp16.` or `Case @run/dtype/fp32.` The check uses exact decimals through 12 fractional digits over dense reals.

A proven contradiction gives an inclusion-minimal set of occurrence IDs. Frontier lists affected IDs in `vacuous` and omits their check actions. A formal receipt cannot make such a claim proof-eligible. The occurrence gate exits 1 with `ok: false` and reason `vacuous_premises` if any target has contradictory premises. The ledger retains the original evidence. A false flag and empty core can mean the checker abstained due to ambiguity, unsupported prose, cycles, or the 512-occurrence and 128-group limits. They do not establish consistency.

### `research-frontier` / `babelea_research_frontier`

```json
{
  "targets":["13384681966737912375"],
  "requires":[{"claim":"13384681966737912375","premise":"1295378571427301373"}],
  "limit":5
}
```

All fields are optional. `targets` selects claims and their ancestors (empty selects all). `requires` adds conjunctive edges from claim to premise alongside `Requires`, `CaseOf`, `ExceptionTo` and `Defines`. Unknown IDs or cycles anywhere invalidate the request. `limit` selects 1–100 actions, default 20.

Resolved citations and table labels are informational. Table cells are omitted from `actions` and `unsupported`. Each `actions` entry gives `doc_id`, `role`, `scope_path`, `preview` (up to 120 Unicode characters), `occ_id`, `action` (`check`, `retry` or `resolve`), `restored` (already checked dependents recovered by this one action) and `newly_ready` (other dependents that become ready to check). Rank by their sum, then restored count, challenge, retry and occurrence ID. A shared prerequisite counts once along a diamond. `threatened` lists `{occ_id,reason}` with `refuted_dependency` and/or `challenged_dependency` in the reason array. A threatened conclusion needs reassessment. The response also includes `unsupported` IDs and `snapshot`.

### Lean 4 structural triage

Ingest the project directory to resolve cross-file references. `research-lean/1` indexes declaration headers, tracks namespace and section scopes, and keeps examples proof-local. It scans bodies and interpolated expressions for holes (`sorry`, `admit`, `sorryAx`, bit 32) and trust boundaries (axioms, constants, opaque declarations, `extern`, `implemented_by`, `native_decide`, bit 64). These flags propagate through resolved `Requires` edges and block proof eligibility. Referenced Lean files contribute their full source digests to `context_sha256`, so a proof-only edit can invalidate a receipt.

The scan is lexical. Missing files, imports, open namespaces, macros, implicit dependencies and local syntax can change what Lean resolves. For formal certification, run `lean` on the actual project, inspect `#print axioms` for the target, review external implementations, and have the host record the verified plan and result with `research-check`. This command records evidence. It does not run the kernel.

## 5. Storage and resident execution

- The adapter visits sorted UTF-8 files, skipping symlinks, hidden children and build or vendor directories before LaTeX discovery. Explicit files and hidden ancestors remain eligible. It supports `.md`, `.markdown`, `.tex`, `.latex`, `.txt`, `.html`, `.htm` and `.lean`. Import limits are 4096 documents, 64 MiB, 250000 occurrences and 1000000 edges. Scientific HTML extraction keeps KaTeX, MathJax and ar5iv TeX annotations while suppressing duplicate visual trees. Archive raw HTML separately. The adapter has no PDF layout engine or arbitrary TeX macro evaluator.
- The `tex-comments/2` and `research-html/2` extractors preserve theorem, assumption and proof boundaries. A leading label names the group of hypotheses or theorem conclusions. Affirmative references such as `By \Cref{lem:1}` and ar5iv links such as “By Lemma 1” require the whole group when the target is a theorem, assumption or definition. Bare `By \ref{...}` remains informational. Citations, page references, remarks and examples do not establish prerequisites. A missing HTML fragment still raises `UNRESOLVED_REF`.
- For a LaTeX project, import the directory containing one top-level `.tex` driver with `\begin{document}`. Put each direct `\input{section}` or `\include{section.tex}` on its own line. The adapter resolves labels and `% babelea:requires` across body files while keeping each file’s ID and extracted byte spans. Duplicate labels remain unresolved. Multiple drivers, nested, repeated, missing or out-of-tree imports trigger independent parsing.
- The adapter shares only verified zero-argument preamble notation. Local `.sty` files count toward import limits and supply metadata only. No TeX runs. Changes to a declaration affect proof contexts in files that use it and their dependents. Keep the previous snapshot and check `research-diff` after re-ingestion.
- Rebuild `.bpack` v2, `.bsrc` and `.bres` v1 together. `FactId` equals `occ_id`. `.bsrc` joins extracted UTF-8 documents with two line breaks. `ResearchDocIR` uses local half-open byte spans while the pack uses global offsets. `.bres` starts with `BRES 01 00 00 00`, binds pack and corpus digests, stores structure, dependency edges, copy sketches and typed postings, and ends with SHA-256. It is published last.
- `MathRelIndex` matches reversed comparisons and equivalent LaTeX and Unicode symbols such as `ρ₂` and `\rho_{2}`. `ColdStartIndex` uses 24-band MinHash LSH and protected conditions to down-rank echoes while preserving individual occurrences.
- `EvidenceLedger` v3 appends canonical JSON Lines under a store lock. Each entry has `version`, `epoch`, `previous`, `revision` (`occ_ids` and `scope`), `actor`, `event` and `sha256`. Historical v1 entries remain readable as observations. They cannot supply verifier receipts. Protect the ledger and its trusted head independently.
- The resident MCP process reuses a verified generation, refreshes changed sidecars, tracks live `.btomb` and overlay deletions and reloads ledger changes. Tombstoned occurrences remain inspectable but cannot support a proof. On a local Apple Silicon release build, 100 warm stdio calls on the two-paper example had median round trips of about 0.16 ms for query and 0.10 ms for inspection. These sub-millisecond measurements exclude startup and depend on corpus size, hardware and workload.

## Development checks

See the [engineering contract](../AGENTS.md). In this four-crate workspace, check the IR with `cargo check -p babelea-research`, test the shared primitives and engine with `cargo test -p babelea-core` and `cargo test -p babelea-engine`, then run `cargo test -p babelea --test research --test pbt_research`. Compare CLI and resident behavior before and after reload, vary input boundaries, verify rejected writes preserve bytes and compare equivalent runs with one changed input.
