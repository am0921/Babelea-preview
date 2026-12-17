//! Cached counterfactual workspaces across primary and peer mounts.
use crate::code::{
    what_if::{symbol_key, CounterfactualWorkspace, DecisionMemoryRecord, SpecConstraintRecord},
    Symbol,
};
use crate::{fact::FactId, overlay::OverlayEngine, tokenizer::Tokenizer};
use std::collections::BTreeMap;

pub fn definition_ids<'a>(engine: &'a OverlayEngine, name: &str) -> &'a [FactId] {
    engine
        .workspace_cache
        .as_ref()
        .and_then(|c| c.definitions.get(&symbol_key(name)))
        .map_or(&[], Vec::as_slice)
}

pub fn definition(text: &str) -> Option<(&str, &str, usize, &'static str)> {
    let (qual, rhs) = text
        .trim()
        .trim_end_matches('.')
        .split_once(" is defined in ")?;
    let (loc, kind) = rhs.rsplit_once(" as a ")?;
    let (file, line) = loc.rsplit_once(" at line ")?;
    let kind = [
        "function",
        "method",
        "struct",
        "enum",
        "trait",
        "type",
        "constant",
        "static",
        "module",
        "test",
        "macro",
        "union",
        "class",
        "interface",
    ]
    .into_iter()
    .find(|s| *s == kind)?;
    Some((qual, file, line.parse().ok()?, kind))
}

#[derive(PartialEq, Eq)]
struct WorkspaceVersion {
    generation: u64,
    delta: u64,
    mask: u8,
    turns: usize,
    shards: Vec<(u64, u64, u64, usize)>,
}
impl WorkspaceVersion {
    fn of(eng: &OverlayEngine) -> Self {
        Self {
            generation: eng.manifest_generation(),
            delta: eng.delta_store().version(),
            mask: eng.allowed_trust_mask(),
            turns: eng.total_memory_turns(),
            shards: eng
                .shards()
                .iter()
                .map(|s| {
                    (
                        s.shard_id,
                        s.bpack.header().checksum,
                        s.bpack.header().pad,
                        s.tombstone.dead_count(),
                    )
                })
                .collect(),
        }
    }
}
pub(crate) struct WorkspaceCache {
    versions: Vec<WorkspaceVersion>,
    tokenizer: String,
    workspace: std::sync::Arc<CounterfactualWorkspace>,
    next_id: u32,
    definitions: BTreeMap<String, Vec<FactId>>,
}

// Defer edges until every mounted symbol is available. A caller and
// its callee need not be stored in the same shard or mount.
#[derive(Default)]
struct PendingSymbols {
    edges: Vec<(String, String)>,
    mentions: Vec<(String, String)>,
    definitions: BTreeMap<String, Vec<FactId>>,
}
pub fn cached_workspace<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
) -> (std::sync::Arc<CounterfactualWorkspace>, u32) {
    let versions = std::iter::once(WorkspaceVersion::of(engine))
        .chain(
            engine
                .peer_mounts()
                .iter()
                .map(|(_, _, e)| WorkspaceVersion::of(e)),
        )
        .collect::<Vec<_>>();
    if let Some(hit) = engine
        .workspace_cache
        .as_ref()
        .filter(|c| c.versions == versions && c.tokenizer == tokenizer.id())
    {
        return (std::sync::Arc::clone(&hit.workspace), hit.next_id);
    }
    let mut ws = CounterfactualWorkspace::new();
    let mut next_id = 1;
    let mut pending = PendingSymbols::default();
    populate_what_if_workspace_from_engine(
        &mut ws,
        "primary",
        engine,
        tokenizer,
        &mut next_id,
        &mut pending,
    );
    for (name, _, peer) in engine.peer_mounts() {
        populate_what_if_workspace_from_engine(
            &mut ws,
            name,
            peer,
            tokenizer,
            &mut next_id,
            &mut pending,
        );
    }
    for (caller, callee) in pending.edges {
        ws.add_call_edge_names(&caller, &callee);
    }
    for (name, words) in pending.mentions {
        ws.add_mentions(&name, &words);
    }
    let workspace = std::sync::Arc::new(ws);
    engine.workspace_cache = Some(WorkspaceCache {
        versions,
        definitions: pending.definitions,
        tokenizer: tokenizer.id().to_string(),
        workspace: std::sync::Arc::clone(&workspace),
        next_id,
    });
    (workspace, next_id)
}

fn populate_what_if_workspace_from_engine<T: Tokenizer>(
    ws: &mut CounterfactualWorkspace,
    shard_label: &str,
    eng: &OverlayEngine,
    tokenizer: &T,
    next_spec_id: &mut u32,
    pending: &mut PendingSymbols,
) {
    let mut docs = BTreeMap::new();
    let mut pending_sigs: BTreeMap<String, String> = BTreeMap::new();
    let mut pending_specs: Vec<(String, (usize, usize), String)> = Vec::new();
    let mut discovered_syms: BTreeMap<String, Symbol> = BTreeMap::new();

    let mut process_fact = |id: FactId,
                            stmt_raw: String,
                            title: Option<String>,
                            span: (usize, usize)| {
        let stmt = stmt_raw.trim().trim_end_matches('.');
        if stmt.is_empty() {
            return;
        }
        if let Some((qual, file, line, kind)) = definition(stmt) {
            let key = symbol_key(qual);
            let mut suffix = key.as_str();
            loop {
                pending
                    .definitions
                    .entry(suffix.into())
                    .or_default()
                    .push(id);
                let Some((_, tail)) = suffix.split_once("::") else {
                    break;
                };
                suffix = tail;
            }
            discovered_syms.insert(
                qual.into(),
                Symbol {
                    qualified: qual.into(),
                    name: qual.rsplit([':', '.']).next().unwrap_or(qual).into(),
                    file: file.into(),
                    line,
                    kind,
                    signature: String::new(),
                    doc: None,
                    is_test: kind == "test",
                },
            );
            return;
        }
        // Parse `<qualified> is a <kind> defined in <file>[:<line>]`
        if let Some((lhs, rhs)) = stmt.split_once(" defined in ") {
            if let Some((qual_raw, kind_raw)) = lhs.split_once(" is a ") {
                let qual = qual_raw.trim().to_string();
                let name = qual.rsplit([':', '.']).next().unwrap_or(&qual).to_string();
                let kind: &'static str = match kind_raw.trim() {
                    "function" => "function",
                    "method" => "method",
                    "struct" => "struct",
                    "enum" => "enum",
                    "trait" => "trait",
                    "type" => "type",
                    "constant" => "constant",
                    "static" => "static",
                    "module" => "module",
                    _ => "function",
                };
                let rhs_trim = rhs.trim();
                let (file_part, line_no) = match rhs_trim.rsplit_once(':') {
                    Some((fp, lp)) if lp.chars().all(|c| c.is_ascii_digit()) && !lp.is_empty() => {
                        (fp.to_string(), lp.parse::<usize>().unwrap_or(1))
                    }
                    _ => (
                        title.clone().unwrap_or_else(|| rhs_trim.to_string()),
                        1usize,
                    ),
                };
                discovered_syms.entry(qual.clone()).or_insert(Symbol {
                    qualified: qual,
                    name,
                    kind,
                    file: file_part,
                    line: line_no,
                    signature: String::new(),
                    doc: None,
                    is_test: kind_raw.contains("test"),
                });
                return;
            }
        }
        // Parse `<qualified> is located at <file>:<line> (<sig>)`
        if let Some((qual_raw, rhs_raw)) = stmt.split_once(" is located at ") {
            let qual = qual_raw.trim().to_string();
            let loc_part = rhs_raw
                .split_once(" (")
                .map(|(l, _)| l)
                .unwrap_or(rhs_raw)
                .trim();
            if let Some((fp, lp)) = loc_part.rsplit_once(':') {
                if let Ok(line_no) = lp.parse::<usize>() {
                    let name = qual.rsplit([':', '.']).next().unwrap_or(&qual).to_string();
                    let entry = discovered_syms.entry(qual.clone()).or_insert(Symbol {
                        qualified: qual,
                        name,
                        kind: "function",
                        file: fp.to_string(),
                        line: line_no,
                        signature: String::new(),
                        doc: None,
                        is_test: false,
                    });
                    entry.file = fp.to_string();
                    entry.line = line_no;
                }
            }
            return;
        }
        if let Some((qual_raw, sig_raw)) = stmt.split_once(" signature: ") {
            pending_sigs.insert(qual_raw.trim().to_string(), sig_raw.trim().to_string());
            return;
        }
        if let Some((qual, doc)) = stmt.split_once(" purpose: ") {
            docs.insert(qual.to_owned(), doc.to_owned());
            return;
        }
        if let Some((caller, callee)) = stmt.split_once(" calls ") {
            pending
                .edges
                .push((caller.trim().to_string(), callee.trim().to_string()));
            return;
        }
        if let Some((caller, callee)) = stmt.split_once(" depends on ") {
            pending
                .edges
                .push((caller.trim().to_string(), callee.trim().to_string()));
            return;
        }
        if let Some((test_fn, target)) = stmt.split_once(" covers ") {
            pending
                .edges
                .push((test_fn.trim().to_string(), target.trim().to_string()));
            return;
        }
        if let Some((qual_raw, words)) = stmt.split_once(" mentions ") {
            pending
                .mentions
                .push((qual_raw.trim().to_string(), words.trim().to_string()));
            return;
        }
        let doc_title = title.unwrap_or_else(|| shard_label.to_string());
        pending_specs.push((doc_title, span, stmt_raw));
    };

    for sh in eng.shards() {
        if sh.trust_tier.bit_mask() & eng.allowed_trust_mask() == 0 {
            continue;
        }
        let n = sh.bpack.num_facts();
        for d in 0..n {
            let Some(meta) = sh.bpack.fact_meta_v2(d) else {
                continue;
            };
            if sh.visible_tombstone().is_dead(d) || meta.is_superseded() {
                continue;
            }
            let toks = sh.bpack.fact_tokens(d);
            if toks.is_empty() {
                continue;
            }
            let stmt = tokenizer.decode(&toks);
            let title = sh.bpack.fact_title(d).map(str::to_string);
            let span = sh.bpack.fact_span(d).unwrap_or((0, 0));
            process_fact(meta.fact_id_hash, stmt, title, span);
        }
    }
    for f in eng
        .delta_store()
        .active_facts()
        .filter(|_| eng.allowed_trust_mask() & crate::overlay::LOCAL_WRITE_TIER.bit_mask() != 0)
    {
        let stmt = tokenizer.decode(&f.block.tokens);
        process_fact(f.id, stmt, f.source.title.clone(), f.source.span);
    }

    for (qual, mut sym) in discovered_syms {
        if let Some(sig) = pending_sigs.remove(&qual) {
            sym.signature = sig;
        }
        sym.doc = docs.remove(&qual);
        ws.add_symbol(sym);
    }
    for (qual, sig) in pending_sigs {
        let name = qual.rsplit([':', '.']).next().unwrap_or(&qual).to_string();
        ws.add_symbol(Symbol {
            qualified: qual,
            name,
            kind: "function",
            file: shard_label.to_string(),
            line: 1,
            signature: sig,
            doc: None,
            is_test: false,
        });
    }
    for (doc_title, span, stmt_raw) in pending_specs {
        let did = *next_spec_id;
        let rec = SpecConstraintRecord::from_statement(did, doc_title, span, stmt_raw, Vec::new());
        if !rec.atoms.is_empty() {
            *next_spec_id = next_spec_id.saturating_add(1);
            ws.add_spec_record(rec);
        }
    }

    for msh in eng.memory_shards() {
        for idx in 0..msh.bmem.num_turns() {
            if let Some((day, sid, tid, txt)) = msh.bmem.turn_view(idx) {
                ws.add_decision_record(DecisionMemoryRecord {
                    session_id: sid.to_string(),
                    turn_id: tid.to_string(),
                    day,
                    verbatim_text: txt.to_string(),
                    linked_subjects: Vec::new(),
                    linked_symbols: Vec::new(),
                });
            }
        }
    }
    for idx in 0..eng.memory().len() {
        if let Some((day, sid, tid, txt)) = eng.memory().turn_view(idx) {
            ws.add_decision_record(DecisionMemoryRecord {
                session_id: sid.to_string(),
                turn_id: tid.to_string(),
                day,
                verbatim_text: txt.to_string(),
                linked_subjects: Vec::new(),
                linked_symbols: Vec::new(),
            });
        }
    }
}
