//! Babelea — a knowledge layer one level above RAG.
//!
//! Pipeline stages, core types, and contracts from SPEC.md (v0.2).
//! Write time: sentence atomization, normalization, date resolution,
//! rule-based entity typing, and automatic supersession. Query time:
//! deterministic surprisal retrieval, bridge expansion, submodular
//! packing, and canonical serialization, all in token space. The
//! reader is a replaceable component behind the [`reader::Reader`]
//! trait.

pub use babelea_core::{
    atomize, bpack, crypto, derive, entities, fact, index, normalize, pack, pbt, reader, reasoning,
    repack, resolve, retrieve, serialize, store, swarm, text_norm, tokenizer,
};
pub use babelea_engine::{code, federated, ingest, memory, neveremem, overlay};
pub use babelea_research::research;
pub mod serve;
pub mod tune;

use fact::TokenId;
use index::Index;
use pack::{pack as run_pack, Pack, PackConfig};
use reader::Reader;
use retrieve::candidates_for_query;
use serialize::{serialize, serialize_with_titles};
use store::Store;
use tokenizer::Tokenizer;

/// End-to-end query: retrieve -> bridge-expand -> pack -> serialize ->
/// reader. The store snapshot is pinned at entry; if the store changes
/// mid-query the answer is still computed against the pinned version's
/// data, because facts are read through values already selected.
pub fn answer_query<R: Reader, T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    reader: &R,
    query_text: &str,
    cfg: &PackConfig,
) -> String {
    let _snapshot = store.snapshot();
    let query_tokens: Vec<TokenId> = tokenizer.encode_text(query_text);

    // Anchor-weighted seeds plus specificity-scored bridge facts
    // (SPEC §12.5), the shared candidate pipeline.
    let (scored, _seeds) = candidates_for_query(store, index, tokenizer, query_text, &[], 64);

    let packed: Pack = run_pack(store, index, tokenizer, &query_tokens, &scored, cfg);
    let tokens = if cfg.serialize_fact_titles {
        serialize_with_titles(store, &packed, tokenizer.delimiter(), tokenizer)
    } else {
        serialize(store, &packed, tokenizer.delimiter())
    };
    reader.answer(&query_tokens, &tokens)
}

/// Materialize frontier tasks outside the swarm lock. MCP supplies a resolver
/// that also confines each implicit research sidecar to the bound directory.
pub fn swarm_request(
    path: &std::path::Path,
    request: serve::JsonVal,
    resolve: impl Fn(&str, &str) -> Result<std::path::PathBuf, String>,
) -> Result<serve::JsonVal, String> {
    swarm_request_in(path, request, None, resolve)
}

fn swarm_request_in(
    path: &std::path::Path,
    mut request: serve::JsonVal,
    bound_dir: Option<&std::path::Path>,
    resolve: impl Fn(&str, &str) -> Result<std::path::PathBuf, String>,
) -> Result<serve::JsonVal, String> {
    use babelea_core::json::{field, obj, string, JsonVal as J};
    use crypto::{hash256, hex_encode_32};
    use research::{ClaimRevision, EvidenceLedger, ResearchIndex, Scope};
    if !path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("bswarm"))
    {
        return Err("expected .bswarm sidecar".into());
    }
    if let Some(seed) = request.get("research") {
        if string(&request, "op")? != "plan" {
            return Err("research is only available on plan".into());
        }
        let mut args = seed.as_obj().ok_or("invalid research request")?.clone();
        let pack = resolve(string(seed, "pack")?, "bpack")?;
        args.remove("pack");
        for ext in ["bres", "bsrc", "btomb"] {
            resolve(
                pack.with_extension(ext)
                    .to_str()
                    .ok_or("invalid pack path")?,
                ext,
            )?;
        }
        let ledger = match args.remove("ledger") {
            Some(J::Str(s)) => resolve(
                &s,
                if s.ends_with(".bledger") {
                    "bledger"
                } else {
                    "jsonl"
                },
            )?,
            Some(_) => return Err("invalid ledger path".into()),
            None => resolve(
                pack.with_extension("jsonl")
                    .to_str()
                    .ok_or("invalid ledger path")?,
                "jsonl",
            )?,
        };
        if args
            .keys()
            .any(|k| !matches!(k.as_str(), "targets" | "requires" | "limit"))
        {
            return Err("invalid research field".into());
        }
        let scope: Scope = field(&request, "scope")?
            .as_arr()
            .ok_or("invalid scope")?
            .iter()
            .map(|v| v.as_str().ok_or("invalid scope"))
            .collect::<Result<Vec<_>, _>>()?
            .join(",")
            .parse()?;
        let index = ResearchIndex::open(&pack)?;
        let ledger = EvidenceLedger::open(&ledger)?;
        let mut input = J::Obj(args);
        let frontier = index.view(&ledger, scope.clone()).swarm_frontier(&input)?;
        // Changing the agenda size does not invalidate completed work.
        if let J::Obj(fields) = &mut input {
            fields.remove("limit");
        }
        let J::Obj(fields) = &mut request else {
            unreachable!()
        };
        fields.remove("research");
        let J::Arr(tasks) = fields
            .entry("tasks".into())
            .or_insert_with(|| J::Arr(vec![]))
        else {
            return Err("invalid tasks".into());
        };
        let hash = |value: J| J::Str(hex_encode_32(&hash256(value.to_json_string().as_bytes())));
        let input_hash = hash(input);
        for action in field(&frontier, "actions")?
            .as_arr()
            .ok_or("invalid frontier")?
        {
            let number = |k| {
                field(action, k)?
                    .as_u64()
                    .ok_or_else(|| format!("invalid {k}"))
            };
            let id = number("occ_id")?;
            let revision = ClaimRevision::scoped(vec![id], scope.clone())?;
            let subject = index
                .context_sha256(&revision)
                .ok_or("missing occurrence context")?;
            let basin = hash(J::Arr(vec![
                field(action, "doc_id")?.clone(),
                field(action, "scope_path")?.clone(),
            ]));
            let plan = hash(J::Arr(vec![
                input_hash.clone(),
                field(action, "action")?.clone(),
                J::UInt(id),
            ]));
            tasks.push(obj(vec![
                ("task", J::Str(format!("occ:{id}"))),
                ("approach", J::Str("default".into())),
                ("basin", basin),
                ("subject_sha256", J::Str(hex_encode_32(&subject))),
                ("plan_sha256", plan),
                (
                    "gain",
                    J::UInt(number("restored")?.saturating_add(number("newly_ready")?)),
                ),
            ]));
        }
    }
    swarm::execute_in(path, &request, bound_dir)
}

/// Render whole evidence slots with a separately costed warning prefix.
/// Re-tokenize the final text because decoded pack delimiters and BPE boundary
/// merges can change its cost. Keep the longest fitting prefix of ranked slots.
pub fn swarm_context<T: Tokenizer>(
    tok: &T,
    prefix: &str,
    slots: &mut Vec<String>,
    budget: usize,
) -> String {
    if budget == 0 || tok.encode_text(prefix).len() > budget {
        slots.clear();
        return String::new();
    }
    let render = |n| format!("{prefix}{}", slots[..n].join("\n"));
    let all = render(slots.len());
    if tok.encode_text(&all).len() <= budget {
        return all;
    }
    let (mut lo, mut hi) = (0, slots.len());
    while lo + 1 < hi {
        let mid = (lo + hi) / 2;
        if tok.encode_text(&render(mid)).len() <= budget {
            lo = mid
        } else {
            hi = mid
        }
    }
    let text = render(lo);
    slots.truncate(lo);
    text
}

/// Retain complete research bundles when warning and evidence token boundaries interact.
pub fn research_query<T: Tokenizer>(
    view: &research::ResearchView<'_>,
    query: &str,
    mut options: research::QueryOptions,
    tok: &T,
    hints: Option<&swarm::Hints>,
) -> String {
    let Some(hints) = hints else {
        return view.query(query, options, tok);
    };
    let budget = options.budget_tokens;
    if budget == 0 {
        return String::new();
    }
    let (prefix, remaining) = hints.reserve(tok, budget);
    options.budget_tokens = remaining;
    // Repack complete bundles if a BPE boundary across the newline adds
    // tokens. Keep the costed warning prefix even if no bundle will fit.
    for _ in 0..2 {
        let evidence = view.query(query, options, tok);
        let combined = format!("{prefix}{evidence}");
        let used = tok.encode_text(&combined).len();
        if used <= budget {
            return combined;
        }
        options.budget_tokens = options.budget_tokens.saturating_sub(used - budget);
    }
    prefix
}
