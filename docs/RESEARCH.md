# Research mode

Research mode preserves individual occurrences and their prerequisites. The adapter accepts UTF-8 Markdown, plain text, LaTeX and HTML. It walks directories in sorted relative-path order, skipping symlinks. For HTML the extracted text is the output of the existing body cleaner. All offsets refer to the extracted UTF-8 bytes. Keep the original HTML separately.

## CLI

```sh
babelea research-ingest papers library.bpack --pack papers
babelea research-query library.bpack 'spectral bounds q<p' --mode explore --budget 395 --top-k 32
```

Copy the decimal ID following `occ=` from a result into `OCC`. For example, after an external verifier produced a result, record it and query the updated ledger.

```sh
babelea research-witness library.jsonl --occ "$OCC" --outcome formal --artifact "$SHA256" --verifier "$CHECKER"
babelea research-query library.bpack 'spectral bounds q<p' --ledger library.jsonl --mode proof
```

The CLI reads a ledger only when given `--ledger`. A missing file means an empty ledger. A witness command creates the file on its first append. Optional arguments include `--scope` and `--note`. The `--occ` option accepts decimal and hexadecimal IDs (0x or 0X prefix). Multiple comma-separated IDs describe a joint revision. Joint evidence never certifies each member separately. Witnesses are caller assertions. Run and audit the verifier separately.

- `explore` includes unverified candidates.
- `proof` requires an active formal record on the exact single occurrence. An explicit scope must appear in the question or in a required assumption. A conflicting counterexample, unresolved reference or uncertain extraction prevents premise use. Environment failures are separate evidence.
- `counterexample` prioritizes counterexamples.
- `ml` prioritizes experiment results, reproductions and retryable failures.

Retrieval uses English stems, CamelCase parts and CJK terms. Mathematical identifiers remain searchable when an operator or bound differs. Exact typed relations receive a ranking bonus. Once the answer covers all requested terms and relations, the packer skips additional lexical matches without evidence or a matching relation.

A related lead is a separate occurrence retrieved by name, reference or formula. Its evidence stays attached to its own occurrence. A name match does not establish applicability. The packer counts the final string, including labels, IDs, separators and witness text. It skips bundles that cannot fit. The CLI adds no trailing newline. An empty answer can mean no matching claim, no eligible premise or insufficient budget.

## Sigma MCP

Start `babelea serve library.bpack --sigma` or set `BABELEA_SIGMA_MCP=1`. The three research tools operate on the bound base pack. The `occ_id` field and each member of `occ_ids` accept unsigned 64-bit integers, decimal strings and hexadecimal strings prefixed with `0x` or `0X`. Prefer strings when the client may round large JSON integers. Responses use decimal strings. The optional `ledger_path` must be a sibling `.jsonl` or `.bledger` file. The MCP default is `library.jsonl` for this example.

- `babelea_research_query` takes `query`, optional `mode`, `budget_tokens` and `top_k`. The token limit applies to the returned `rendered` string. Transport JSON is separate.
- `babelea_research_record_witness` takes `outcome` and either a single `occ_id` or a nonempty `occ_ids` array (up to 4096 IDs in one joint revision), with optional `scope`, `artifact`, `verifier` and `note`.
- `babelea_research_inspect_claim` takes `occ_id` and returns source identifiers, verbatim text, local span, role, scope path, uncertainty flags, dependencies and event history.

## On disk

All three compiled files share one stem. Rebuild them together if an input or adapter changes.

- `.bpack` uses the existing v2 compiler. Fact IDs are occurrence IDs. The token block is encoded from the original span. No text normalization, derivation, content deduplication or supersession runs. Inputs exceeding the per-fact storage limits fail ingestion.
- `.bsrc` uses the existing source store with two line breaks between extracted documents. The pack records global byte spans. Each document in the IR uses local half-open byte spans.
- `.bres` uses the eight-byte magic `BRES 01 00 00 00` followed by the pack and extracted-corpus SHA-256 hashes. Integers are little-endian. Counts and byte lengths use 32 bits. Document records hold source and extraction hashes, IDs, structure version, extracted byte length, occurrences and edges. Each occurrence stores its 64-bit representative ID and 16-byte copy sketch. The first eight sketch bytes are the SHA-256 prefix of the protected fields, including condition kinds, names, symbols and relations. This hash uses little-endian 64-bit counts and byte lengths. The remaining eight bytes encode four MinHash samples. A saturation counter and typed math postings follow. The final SHA-256 covers the entire preceding sidecar. The writer publishes this file last. A reader rejects mismatched generations. Each rename is atomic individually. Interrupted publication can require re-ingestion.
- The event ledger uses canonical UTF-8 JSON Lines. Each line records the schema version, epoch, previous digest, revision digest, sorted decimal occurrence IDs, scope, outcome and witness fields. SHA-256 covers the canonical object without its own digest field. Epochs begin at 1. A process lock serializes validation and append. The chain detects corruption and interior deletions. Detecting a rollback to an earlier valid prefix requires an independently retained head digest.

The outcomes are `formal`, `reproduced`, `counterexample`, `env_fail`, `inconclusive` and `revoke`. Revocation retires prior evidence for the same ID set and scope. The dense projection combines active flags for retrieval. Only a full revision check can authorize a premise.

## Limits

The built-in adapter uses structural and lexical rules. It does not execute TeX macros, reconstruct PDF layouts, resolve arbitrary aliases, prove mathematical equivalence or verify artifacts. Cold-start grouping affects ranking only. Editorial headings remain in source identities. Grouping checks protected fields including dependency and inline conditions. It normalizes numbered attributions and recognizes short English reporting clauses and trailing evaluation phrases. In an attributed report, a generic postscript such as `under default schedules` can count as editorial context. Direct conditions and specific schedules stay protected. Bounded MinHash buckets select candidates using three-token shingles. Each candidate is compared with a fixed representative. Two recognized reports must share the same core text. Other pairs require at least 0.80 shingle Jaccard similarity. Re-ingest existing packs to rebuild their copy families. Substantial paraphrases and crowded buckets can leave duplicates in different families. Protected fields are extracted heuristically from prose. In the Rust API, reuse the loaded index and ledger across queries to reuse postings and the dense projection. CLI invocations and MCP calls reopen the compiled files.
