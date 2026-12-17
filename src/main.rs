//! Babelea CLI.
//!
//! Subcommands:
//! - `babelea --version | -V`
//! - `babelea --help | -h`
//! - `babelea init <out.bpack>`
//! - `babelea run <file> <query> [--budget N] [--show-pack]`
//! - `babelea export <input.bfacts|input.txt> <out.bpack> [--pack NAME]`
//! - `babelea inspect <file.bpack>`
//! - `babelea swarm <run.bswarm> [--json JSON|-]`
//! - `babelea query-pack <file.bpack> <query> [--swarm FILE.bswarm --ticket HEX] [--top-k N] [--budget N] [--facet NAME] [--tombstone FILE] [--dedup] [--multihop] [--reason] [--profile FILE] [--show-pack]`
//! - `babelea serve <file.bpack> [--actor FAMILY:PRINCIPAL:ROLE] [--tombstone FILE] [--wal FILE] [--auto-compact N] [--mem-repo DIR] [--mount [domain:]name=FILE] [--no-phonetic] [--phonetic-weight F] [--stigmergy-max-waves N]`
//! - `babelea research-ingest <file_or_dir> <out.bpack> [--pack NAME]`
//! - `babelea research-query <file.bpack> <query> [--swarm FILE.bswarm --ticket HEX] [--ledger FILE] [--scope SCOPE] [--mode proof|explore|counterexample|ml] [--budget N] [--top-k N]`
//! - `babelea research-witness <ledger.jsonl> [--expected-head HEX] [--pack FILE.bpack] (--occ ID[,ID...] | --task SLUG) [--context-sha256 HEX] [--scope SCOPE] [--actor FAMILY:PRINCIPAL:ROLE] [--action propose|challenge|accept|withdraw|report] [--subject-sha256 HEX | --subject-file PATH] [--require-review] [--answers E1,E2] [--proposal EPOCH] [--objection TEXT] [--note TEXT] [--artifact-sha256 HEX] [--outcome env_fail|inconclusive|counterexample_candidate]`
//! - `babelea research-check <ledger.jsonl> [--expected-head HEX] [--pack FILE.bpack] (--occ ID[,ID...] | --task SLUG) [--context-sha256 HEX] [--scope SCOPE] [--actor FAMILY:PRINCIPAL:verifier] --proposal EPOCH (--subject-sha256 HEX | --subject-file PATH) --plan-sha256 HEX (--result-sha256 HEX | --artifact-file PATH) --outcome formal_pass|reproduced|check_failed|refuted|env_fail`
//! - `babelea research-diff --old OLD.bpack --new NEW.bpack [--ledger FILE] [--json]`
//! - `babelea research-inspect-claim <file.bpack> --occ ID[,ID...] [--ledger FILE] [--scope SCOPE]`
//! - `babelea research-compose <file.bpack> [--ledger FILE] [--scope SCOPE] [--roots ID,ID] [--aliases JSON] [--confirmed-atoms JSON] [--scopes JSON] [--json JSON|-]`
//! - `babelea research-frontier <file.bpack> [--ledger FILE] [--scope SCOPE] [--targets ID,ID] [--requires JSON] [--limit N] [--json JSON|-]`
//! - `babelea diff <old.bpack> <new.bpack>`
//! - `babelea merge <base.bpack> <ours.bpack> <theirs.bpack> <out.bpack>`
//! - `babelea eval-smoke <file.bpack> <cases.jsonl> [--mount [domain:]name=FILE] [--budget N] [--top-k N]`
//! - `babelea hook prefetch <file.bpack> [<query>] [--swarm FILE.bswarm --ticket HEX] [--wal FILE] [--tombstone FILE] [--mem-repo DIR] [--mount [domain:]name=FILE] [--session S] [--budget N]`
//! - `babelea hook ingest <file.bpack> [<text>] [--wal FILE] [--tombstone FILE] [--mem-repo DIR] [--session S] [--pack NAME] [--auto-compact N]`
//! - `babelea pipe <file.bpack> [--budget N] [--top-k N] [--bsrc FILE] [--gate] [--dedup] [--multihop] [--reason] [--emit-slots] [--profile FILE]`
//! - `babelea sync <dir> <file.bpack> [--manifest FILE.bsync]`
//! - `babelea tune <file.bpack> --queries <bench.jsonl> [--budget N] [--rounds R] [-o|--out tuning.json]`
//! - `babelea bench [<file.bpack>...] [--synthetic N] [--queries FILE] [--iters N] [--budget N] [--top-k N] [--profile FILE]`
//! - `babelea mem-ingest <repo_dir> [<input_file_or_text>] [--today YYYY-MM-DD] [--subject S] [--core] [--pin]`
//! - `babelea mem-decay <repo_dir> [--today YYYY-MM-DD]`
//! - `babelea mem-index <repo_dir>`

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{
    write_bpack, write_bpack_with_source, Bpack, BsrcStore, BuildOptions, FacetFilter, Tombstone,
};
use babelea::code::{
    atomize_source_auto, call_edges_to_raw_facts, extract_call_edges, SyncManifest,
};
use babelea::fact::{Day, TokenId};
use babelea::index::Index;
use babelea::ingest::Atomizer;
use babelea::ingest::{ingest, ingest_raw_facts, RawFact};
use babelea::neveremem::{
    apply_deterministic_decay, build_repository_index, ingest_raw_text_to_repo,
    inject_within_budget_with_tokenizer, load_memory_repo, refresh_repository_index_after_decay,
    IngestOptions,
};
use babelea::normalize::canonical_iso_date;
use babelea::overlay::{OverlayEngine, OverlaySource};
use babelea::pack::{
    assess_hit_confidence, gate_pack_text, pack, PackConfig, INSUFFICIENT_EVIDENCE_SENTINEL,
};
use babelea::reasoning::{
    extract_phonetic_tokens, reason_over_pack, search_bpack_extended, PackReasoningResult,
    PhoneticBpackIndex,
};
use babelea::retrieve::candidates_for_query;
use babelea::serialize::{serialize, split_pack_tokens_into_slots};
use babelea::serve::{parse_json, serve_stdio};
use babelea::store::Store;
use babelea::swarm::Hints;
use babelea::text_norm::{DedupSignature, DEFAULT_DEDUP_THRESHOLD};
use babelea::tokenizer::{NaiveTokenizer, O200kTokenizer, Tokenizer};
use babelea::tune::{
    build_synthetic_bpack, load_qa_tune_jsonl, pack_bpack_with_profile, run_bpack_benchmark,
    tune_bpack_profile, BpackTuningProfile,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn today() -> Day {
    (SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
        / 86_400) as Day
}

fn expand_tilde_path(raw: &str) -> String {
    if raw == "~" {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return Path::new(&home).to_string_lossy().into_owned();
        }
    } else if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return Path::new(&home).join(rest).to_string_lossy().into_owned();
        }
    }
    raw.to_string()
}

fn unescape_tsv(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn is_html_file_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".html") || lower.ends_with(".htm")
}

fn maybe_extract_html_for_path(path: &str, raw: String) -> String {
    if is_html_file_path(path) {
        babelea::ingest::html_clean::extract_clean_body_from_html(&raw)
    } else {
        raw
    }
}

fn run<T: Tokenizer>(tok: &T, path: &str, query: &str, budget: usize, show_pack: bool, note: &str) {
    let raw_text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        std::process::exit(1);
    });
    let text = maybe_extract_html_for_path(path, raw_text);
    let mut store = Store::new();
    let mut index = Index::new();
    let ids = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        &text,
        path,
        today(),
    );

    let query_tokens = tok.encode_text(query);
    let (scored, _seeds) = candidates_for_query(&store, &index, tok, query, &[], 64);
    let cfg = PackConfig {
        budget_tokens: budget,
        ..PackConfig::default()
    };
    let packed = pack(&store, &index, tok, &query_tokens, &scored, &cfg);
    let tokens = serialize(&store, &packed, tok.delimiter());

    println!("tokenizer: {}{}", tok.id(), note);
    println!("facts: {}", ids.len());
    println!("pack facts: {}", packed.facts.len());
    println!("pack tokens: {} (budget {})", tokens.len(), budget);
    if show_pack {
        println!("pack text:");
        println!("{}", tok.decode(&tokens));
    }
}

fn export_pack<T: Tokenizer>(
    tok: &T,
    input_path: &str,
    out_path: &str,
    default_pack: &str,
    note: &str,
) {
    let t0 = Instant::now();
    babelea_core::fs_lock::require_distinct_paths(&[Path::new(input_path), Path::new(out_path)])
        .unwrap_or_else(|e| {
            eprintln!("invalid export paths: {e}");
            std::process::exit(1);
        });
    let raw_text = std::fs::read_to_string(input_path).unwrap_or_else(|e| {
        eprintln!("cannot read {input_path}: {e}");
        std::process::exit(1);
    });
    let text = maybe_extract_html_for_path(input_path, raw_text);
    let mut store = Store::new();
    let mut index = Index::new();
    let rec_day = today();

    let fact_table = input_path.ends_with(".bfacts") || input_path.ends_with(".tsv");
    if fact_table {
        let mut by_pack: BTreeMap<String, Vec<RawFact>> = BTreeMap::new();
        for (line_no, line) in text.lines().enumerate() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 5 {
                eprintln!(
                    "warning: skipping malformed line {} (<5 columns)",
                    line_no + 1
                );
                continue;
            }
            let pack_name = if cols[0].is_empty() {
                default_pack.to_string()
            } else {
                unescape_tsv(cols[0])
            };
            let title = if cols[1].is_empty() {
                None
            } else {
                Some(unescape_tsv(cols[1]))
            };
            let span_start = cols[2].parse::<usize>().unwrap_or(0);
            let span_end = cols[3].parse::<usize>().unwrap_or(0);
            let statement = unescape_tsv(cols[4]);
            let mut aliases = Vec::new();
            if cols.len() >= 6 && !cols[5].is_empty() {
                for pair in cols[5].split("||") {
                    if let Some((surf, alias)) = pair.split_once("::") {
                        let s = unescape_tsv(surf);
                        let a = unescape_tsv(alias);
                        if !s.is_empty() && !a.is_empty() {
                            aliases.push((s, a));
                        }
                    }
                }
            }
            by_pack.entry(pack_name).or_default().push(RawFact {
                statement,
                source_span: (span_start, span_end),
                aliases,
                title,
            });
        }
        for (pack_name, raws) in by_pack {
            ingest_raw_facts(&mut store, &mut index, tok, &raws, &pack_name, rec_day);
        }
    } else {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            tok,
            &text,
            default_pack,
            rec_day,
        );
    }

    let opts = BuildOptions::default();
    let written = if fact_table {
        write_bpack(Path::new(out_path), &store, &index, tok, &opts)
    } else {
        write_bpack_with_source(Path::new(out_path), &store, &index, tok, &opts, &text)
    }
    .unwrap_or_else(|e| {
        eprintln!("cannot write {out_path}: {e}");
        std::process::exit(1);
    });

    println!("tokenizer: {}{}", tok.id(), note);
    println!("facts compiled: {}", store.len());
    println!("output: {} ({} bytes)", out_path, written);
    println!("elapsed_ms: {:.2}", t0.elapsed().as_secs_f64() * 1000.0);
}

fn inspect_pack(path: &str) {
    let t0 = Instant::now();
    let pack = open_snapshot(path);
    let h = pack.header();
    println!("file: {path}");
    println!("open_us: {}", t0.elapsed().as_micros());
    println!("version: {}", h.version);
    println!("tokenizer_hash: 0x{:016x}", h.tokenizer_hash);
    println!("num_facts: {}", h.num_facts);
    println!("num_entities: {}", h.num_entities);
    println!("doc_count: {}", h.doc_count);
    println!("checksum: 0x{:016x}", h.checksum);
    println!("facets ({}):", pack.facet_names().len());
    for (bit, name) in pack.facet_names() {
        println!("  bit {bit:2} (0x{:016x}): {name}", 1u64 << (*bit & 63));
    }
}

enum QueryStore {
    Single(Box<Bpack>, Option<Tombstone>),
    Overlay(Box<OverlayEngine>),
}

struct QueryResult {
    tokens: Vec<TokenId>,
    count: usize,
    packed: usize,
    stats: babelea::bpack::SearchStats,
    scored: Vec<(f64, Vec<TokenId>)>,
}

impl QueryStore {
    fn open<T: Tokenizer>(tok: &T, path: &str, tomb: Option<&str>, profile: Option<&str>) -> Self {
        let open = || -> std::io::Result<Self> {
            let anchor = Path::new(path);
            if OverlayEngine::has_overlay(anchor)? {
                let overlay =
                    OverlayEngine::open_read_only_with_tomb(anchor, tok, tomb.map(Path::new))?;
                return if profile.is_some() {
                    Ok(Self::Single(Box::new(overlay.snapshot(tok)?), None))
                } else {
                    Ok(Self::Overlay(Box::new(overlay)))
                };
            }
            let pack = Bpack::open_verified(anchor)?;
            let tomb = if let Some(tp) = tomb {
                let bitmap = Tombstone::load_from_path(Path::new(tp))?;
                if bitmap.num_facts != pack.num_facts() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "tombstone fact count mismatch",
                    ));
                }
                Some(bitmap)
            } else {
                Tombstone::for_pack(anchor, &pack)?
            };
            Ok(Self::Single(Box::new(pack), tomb))
        };
        open().unwrap_or_else(|e| {
            eprintln!("cannot open {path}: {e}");
            std::process::exit(1);
        })
    }

    fn base(&self) -> &Bpack {
        match self {
            Self::Single(pack, _) => pack,
            Self::Overlay(engine) => engine.base(),
        }
    }

    fn facet(&self, name: &str) -> Option<u64> {
        match self {
            Self::Single(pack, _) => pack.facet_mask_for_pack(name),
            Self::Overlay(engine) => engine.facet_mask_for_pack(name),
        }
    }

    fn phonetic_index<T: Tokenizer>(&self, tok: &T) -> Option<PhoneticBpackIndex> {
        match self {
            Self::Single(pack, _) if !pack.has_phonetic_index() => {
                Some(PhoneticBpackIndex::build(pack, tok))
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search<T: Tokenizer>(
        &self,
        tok: &T,
        query: &str,
        top_k: usize,
        budget: usize,
        facet: FacetFilter<'_>,
        dedup: bool,
        multihop: bool,
        phon: Option<&PhoneticBpackIndex>,
        bsrc: Option<&BsrcStore>,
        hints: Option<&Hints>,
    ) -> QueryResult {
        match self {
            Self::Single(pack, tomb) => {
                let (hits, stats) = search_bpack_extended(
                    pack,
                    tok,
                    phon,
                    query,
                    facet,
                    tomb.as_ref(),
                    top_k,
                    multihop,
                );
                let (selected, tokens) = if bsrc.is_some() {
                    (
                        Vec::new(),
                        pack.pack_with_verbatim_promotion(tok, &hits, budget, bsrc, 1),
                    )
                } else if dedup {
                    pack_hits_with_dedup(pack, tok, &hits, budget)
                } else {
                    pack.pack_tokens_within_budget(&hits, tok.delimiter(), budget)
                };
                let scored = hits
                    .iter()
                    .take(8)
                    .map(|h| (h.score, pack.fact_tokens(h.dense_id)))
                    .collect();
                QueryResult {
                    tokens,
                    count: hits.len(),
                    packed: selected.len(),
                    stats,
                    scored,
                }
            }
            Self::Overlay(engine) => {
                let (hits, stats) =
                    engine.search_exploration(tok, query, &[], facet, top_k, multihop, hints);
                let mut packed = if dedup {
                    engine.pack_hits_dedup(tok, &hits, budget, 0.0, DEFAULT_DEDUP_THRESHOLD, stats)
                } else {
                    engine.pack_hits(tok, &hits, budget, 0.0, stats)
                };
                // A supplied source file describes only the anchor, never a delta or L1 shard.
                if let Some(src) = bsrc {
                    let mut offset = 0;
                    for hit in &packed.hits {
                        let len = engine.hit_tokens(hit).len();
                        if let OverlaySource::Base { dense_id } = hit.source {
                            if let Some(text) =
                                engine.base().checked_excerpt(tok, dense_id, src.as_str())
                            {
                                let promoted = tok.encode_text(text);
                                if !promoted.is_empty()
                                    && packed.tokens.len() - len + promoted.len() <= budget
                                {
                                    packed.tokens.splice(offset..offset + len, promoted);
                                    break;
                                }
                            }
                        }
                        offset += len + 1;
                    }
                }
                let scored = hits
                    .iter()
                    .take(8)
                    .map(|h| (h.score, engine.hit_tokens(h)))
                    .collect();
                QueryResult {
                    tokens: packed.tokens,
                    count: hits.len(),
                    packed: packed.hits.len(),
                    stats: stats.base_stats,
                    scored,
                }
            }
        }
    }
}

fn pack_hits_with_dedup<T: Tokenizer>(
    pack: &Bpack,
    tok: &T,
    hits: &[babelea::bpack::BpackHit],
    budget: usize,
) -> (Vec<u32>, Vec<TokenId>) {
    let delim = tok.delimiter();
    let mut selected = Vec::new();
    let mut out_tokens = Vec::new();
    let mut dedup_pool: Vec<DedupSignature> = Vec::new();
    for h in hits {
        let toks = pack.fact_tokens(h.dense_id);
        if toks.is_empty() {
            continue;
        }
        let delim_cost = if selected.is_empty() { 0 } else { 1 };
        if out_tokens.len() + delim_cost + toks.len() > budget {
            continue;
        }
        let decoded = tok.decode(&toks);
        let sig = DedupSignature::from_text(&decoded);
        if sig.is_near_duplicate_of(&dedup_pool, DEFAULT_DEDUP_THRESHOLD) {
            continue;
        }
        dedup_pool.push(sig);
        if delim_cost == 1 {
            out_tokens.push(delim);
        }
        out_tokens.extend_from_slice(&toks);
        selected.push(h.dense_id);
    }
    (selected, out_tokens)
}

#[allow(clippy::too_many_arguments)]
fn query_pack<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    query: &str,
    top_k: usize,
    budget: usize,
    facet: Option<&str>,
    tomb_path: Option<&str>,
    dedup: bool,
    multihop: bool,
    reason: bool,
    profile_path: Option<&str>,
    show_pack: bool,
    note: &str,
    hints: Option<&Hints>,
) {
    let t_open = Instant::now();
    let store = if hints.is_some() {
        let engine = OverlayEngine::open_read_only_with_tomb(
            Path::new(pack_path),
            tok,
            tomb_path.map(Path::new),
        )
        .unwrap_or_else(|e| swarm_error(e));
        QueryStore::Overlay(Box::new(engine))
    } else {
        QueryStore::open(tok, pack_path, tomb_path, profile_path)
    };
    let (prefix, evidence_budget) =
        hints.map_or_else(|| (String::new(), budget), |h| h.reserve(tok, budget));
    let open_us = t_open.elapsed().as_micros();

    if !store.base().verify_tokenizer(tok) {
        eprintln!(
            "warning: tokenizer '{}' does not match pack header hash",
            tok.id()
        );
    }

    let facet_filter = facet.map_or(FacetFilter::All, |name| {
        store.facet(name).unwrap_or_else(|| {
            eprintln!("unknown facet '{name}'");
            std::process::exit(2);
        });
        FacetFilter::Named(name)
    });
    let profile = profile_path.map(|pp| {
        BpackTuningProfile::load_json(Path::new(pp)).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    });

    let t_q = Instant::now();
    let (hits_len, packed_count, packed_tokens, stats_opt) =
        if let (Some(prof), QueryStore::Single(pack, tomb)) = (&profile, &store) {
            let out = pack_bpack_with_profile(
                pack,
                tok,
                query,
                evidence_budget,
                facet_filter,
                tomb.as_ref(),
                None,
                prof,
                false,
            );
            let slot_cnt = split_pack_tokens_into_slots(tok, &out.tokens).len();
            (out.hit_count, slot_cnt, out.tokens, None)
        } else {
            let need_phon = !extract_phonetic_tokens(query).is_empty() || multihop || reason;
            let phon_idx = need_phon.then(|| store.phonetic_index(tok)).flatten();
            let result = store.search(
                tok,
                query,
                top_k.min(4096),
                evidence_budget,
                facet_filter,
                dedup,
                multihop || reason,
                phon_idx.as_ref(),
                None,
                hints,
            );
            (
                result.count,
                result.packed,
                result.tokens,
                Some(result.stats),
            )
        };
    let query_us = t_q.elapsed().as_micros();

    println!("tokenizer: {}{}", tok.id(), note);
    println!("mmap_open_us: {open_us}");
    println!("query_us: {query_us}");
    if let Some(stats) = stats_opt {
        println!(
            "wand_stats: docs_scored={} blocks_skipped={} blocks_decoded={}",
            stats.docs_scored, stats.blocks_skipped, stats.blocks_decoded
        );
    }
    let mut slots = if reason || hints.is_some() {
        split_pack_tokens_into_slots(tok, &packed_tokens)
    } else {
        Vec::new()
    };
    let context = hints.map(|_| babelea::swarm_context(tok, &prefix, &mut slots, budget));
    let count = if hints.is_some() {
        slots.len()
    } else {
        packed_count
    };
    println!("hits: {hits_len}, packed: {count}");
    let cost = context
        .as_ref()
        .map_or(packed_tokens.len(), |text| tok.encode_text(text).len());
    println!("pack_tokens: {} (budget {})", cost, budget);
    if reason {
        if slots.is_empty() {
            println!("passthrough: true");
            println!("reasoning_abstain: false");
        } else {
            let r = reason_over_pack(query, &slots);
            println!("passthrough: false");
            println!("reasoning_abstain: {}", r.abstain);
            if let Some(ar) = r.abstain_reason {
                println!("abstain_reason: {ar}");
            }
            if let Some(syn) = r.best_synthesis {
                println!("synthesized: {syn}");
            }
        }
    }
    if show_pack {
        println!("pack text:");
        if let Some(text) = context {
            print!("{text}")
        } else {
            println!("{}", tok.decode(&packed_tokens));
        }
    }
}

fn parse_mount_spec(spec: &str) -> (String, babelea::federated::PackDomain, String) {
    use babelea::federated::PackDomain;
    let Some((lhs, path)) = spec.split_once('=') else {
        eprintln!("invalid --mount '{spec}' (expected [domain:]name=path.bpack)");
        std::process::exit(2);
    };
    if lhs.rsplit(':').next().unwrap_or("").trim().is_empty()
        || path.trim().is_empty()
        || spec.len() > 4096
    {
        eprintln!("invalid --mount name or path");
        std::process::exit(2);
    }
    let expanded = expand_tilde_path(path);
    if let Some((dom_s, name)) = lhs.split_once(':') {
        let dom = match dom_s.to_ascii_lowercase().as_str() {
            "code" => PackDomain::Code,
            "memory" | "mem" => PackDomain::Memory,
            "knowledge" | "know" => PackDomain::Knowledge,
            _ => PackDomain::General,
        };
        (name.to_string(), dom, expanded)
    } else {
        (lhs.to_string(), PackDomain::General, expanded)
    }
}

fn add_peer_mounts<T: Tokenizer>(engine: &mut OverlayEngine, tok: &T, mounts: &[String]) {
    for spec in mounts {
        let (name, domain, path) = parse_mount_spec(spec);
        let peer = OverlayEngine::open_read_only(Path::new(&path), tok).unwrap_or_else(|e| {
            eprintln!("cannot open --mount {name}={path}: {e}");
            std::process::exit(1);
        });
        engine.add_peer_mount(name, domain, peer);
    }
}

fn eval_smoke_pack<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    cases_path: &str,
    peer_mounts: &[String],
    budget_tokens: usize,
    top_k: usize,
) {
    let mut engine = OverlayEngine::open_read_only(Path::new(pack_path), tok).unwrap_or_else(|e| {
        eprintln!("error: failed to open {pack_path}: {e}");
        std::process::exit(1);
    });
    add_peer_mounts(&mut engine, tok, peer_mounts);

    let raw = std::fs::read_to_string(cases_path).unwrap_or_else(|e| {
        eprintln!("error: failed to read cases file {cases_path}: {e}");
        std::process::exit(1);
    });

    let mut total = 0usize;
    let mut passed = 0usize;
    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        total += 1;
        let val = match babelea::serve::parse_json(trimmed) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("FAIL line {}: invalid JSON: {e}", line_idx + 1);
                continue;
            }
        };
        let Some(query) = val.get("query").and_then(|v| v.as_str()) else {
            eprintln!("FAIL line {}: missing string field 'query'", line_idx + 1);
            continue;
        };
        let mode = match val.get("mode") {
            None if peer_mounts.is_empty() => "query",
            None => "stigmergy",
            Some(value) => match value.as_str() {
                Some(mode) => mode,
                None => {
                    eprintln!("FAIL line {} ({query:?}): unsupported mode (expected 'query' or 'stigmergy')", line_idx + 1);
                    continue;
                }
            },
        };
        let expect_top = val.get("expect_top_contains").and_then(|v| v.as_str());
        let forbid_top = val.get("forbid_top_contains").and_then(|v| v.as_str());
        let expect_pt = val.get("expect_passthrough").and_then(|v| v.as_bool());
        if expect_top.is_none() && forbid_top.is_none() && expect_pt.is_none() {
            eprintln!(
                "FAIL line {} ({query:?}): no assertion fields specified (set expect_top_contains, forbid_top_contains, or expect_passthrough)",
                line_idx + 1
            );
            continue;
        }
        let max_waves = val.get("max_waves").and_then(|v| v.as_usize()).unwrap_or(3);

        let (passthrough, top_text) = match mode {
            "stigmergy" => {
                let res = engine.stigmergic_pack(tok, query, &[], budget_tokens, top_k, max_waves);
                let top = res
                    .slots
                    .first()
                    .cloned()
                    .unwrap_or_else(|| res.intrinsic_premise.clone());
                (res.passthrough, top)
            }
            "query" => {
                let (hits, _) = engine.search(tok, query, &[], None, top_k);
                let top = hits
                    .first()
                    .map(|h| engine.hit_text(tok, h))
                    .unwrap_or_default();
                (hits.is_empty(), top)
            }
            other => {
                eprintln!(
                    "FAIL line {} ({query:?}): unsupported mode {other:?} (expected 'query' or 'stigmergy')",
                    line_idx + 1
                );
                continue;
            }
        };

        let mut errs: Vec<String> = Vec::new();
        if let Some(exp_pt) = expect_pt {
            if passthrough != exp_pt {
                errs.push(format!(
                    "expected passthrough={exp_pt}, got passthrough={passthrough} (top={top_text:?})"
                ));
            }
        }
        if let Some(needle) = expect_top {
            if !top_text.contains(needle) {
                errs.push(format!(
                    "expected top to contain {needle:?}, got {top_text:?}"
                ));
            }
        }
        if let Some(needle) = forbid_top {
            if top_text.contains(needle) {
                errs.push(format!(
                    "forbidden substring {needle:?} found in top {top_text:?}"
                ));
            }
        }

        if errs.is_empty() {
            passed += 1;
        } else {
            eprintln!(
                "FAIL line {} ({query:?}): {}",
                line_idx + 1,
                errs.join("; ")
            );
        }
    }

    if total == 0 {
        eprintln!("error: no smoke cases found in {cases_path}");
        std::process::exit(1);
    }
    if passed == total {
        println!("eval-smoke: PASS ({passed}/{total})");
    } else {
        eprintln!("eval-smoke: FAIL ({passed}/{total})");
        std::process::exit(1);
    }
}

fn open_cli_store<T: Tokenizer>(
    tok: &T,
    pack: &str,
    tomb: Option<&str>,
    wal: Option<&str>,
    repo: Option<&str>,
) -> std::io::Result<OverlayEngine> {
    let (pack, tomb, wal) = (Path::new(pack), tomb.map(Path::new), wal.map(Path::new));
    if let Some(dir) = repo {
        OverlayEngine::validate_paths(pack, tomb, wal, Some(Path::new(dir)))?;
    }
    OverlayEngine::open_or_create_with_wal(pack, tomb, wal, tok)
}

#[allow(clippy::too_many_arguments)]
fn serve_pack<T: Tokenizer>(
    actor: Option<babelea::research::ledger::Actor>,
    tok: &T,
    pack_path: &str,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    auto_compact: Option<usize>,
    mem_repo: Option<&str>,
    peer_mounts: &[String],
) {
    let mut engine =
        open_cli_store(tok, pack_path, tomb_path, wal_path, mem_repo).unwrap_or_else(|e| {
            eprintln!("cannot open or initialize {pack_path}: {e}");
            std::process::exit(1);
        });
    if let Some(identity) = actor {
        engine.bind_research_actor(identity);
    }
    if let Some(threshold) = auto_compact {
        engine.set_auto_compact(threshold, Path::new(pack_path).to_path_buf());
    }
    if let Some(mr) = mem_repo {
        engine.set_mem_repo(Path::new(mr).to_path_buf());
    }
    add_peer_mounts(&mut engine, tok, peer_mounts);

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    if let Err(e) = serve_stdio(&mut engine, tok, stdin.lock(), stdout.lock()) {
        eprintln!("serve error: {e}");
        std::process::exit(1);
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[allow(clippy::too_many_arguments)]
fn format_pipe_jsonl_record(
    id_str: &str,
    query: &str,
    final_text: &str,
    token_len: usize,
    hits_len: usize,
    passthrough: bool,
    confidence: &str,
    coverage: f64,
    latency_us: u128,
    slots: Option<&[String]>,
    reasoning: Option<&PackReasoningResult>,
) -> String {
    let mut rec = format!(
        "{{\"id\":{},\"query\":{},\"passthrough\":{},\"pack\":{},\"tokens\":{},\"hits\":{},\"confidence\":{},\"coverage\":{:.3},\"latency_us\":{}",
        json_escape(id_str),
        json_escape(query),
        passthrough,
        json_escape(final_text),
        token_len,
        hits_len,
        json_escape(confidence),
        coverage,
        latency_us
    );
    if let Some(sl) = slots {
        rec.push_str(",\"slots\":[");
        for (i, item) in sl.iter().enumerate() {
            if i > 0 {
                rec.push(',');
            }
            rec.push_str(&json_escape(item));
        }
        rec.push(']');
    }
    if let Some(r) = reasoning {
        let eff_abstain = if passthrough {
            false
        } else {
            r.abstain || confidence == "insufficient"
        };
        rec.push_str(&format!(",\"abstain\":{eff_abstain}"));
        if !eff_abstain {
            rec.push_str(",\"abstain_reason\":null");
        } else {
            match r.abstain_reason {
                Some(ar) => rec.push_str(&format!(",\"abstain_reason\":{}", json_escape(ar))),
                None if confidence == "insufficient" => {
                    rec.push_str(",\"abstain_reason\":\"insufficient_pack_confidence\"");
                }
                None => rec.push_str(",\"abstain_reason\":null"),
            }
        }
        match &r.best_synthesis {
            Some(syn) if !eff_abstain && !passthrough => {
                rec.push_str(&format!(",\"synthesized\":{}", json_escape(syn)));
            }
            _ => rec.push_str(",\"synthesized\":null"),
        }
    }
    rec.push('}');
    rec
}

/// U7 + PR #6 backport: High-throughput single-process JSONL batch stream (`babelea pipe`)
/// with native `"query"` passthrough, optional `--emit-slots`, `--dedup`, and `--profile`.
#[allow(clippy::too_many_arguments)]
fn pipe_pack<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    default_budget: usize,
    default_top_k: usize,
    bsrc_path: Option<&str>,
    gate_insufficient: bool,
    dedup: bool,
    default_multihop: bool,
    default_reason: bool,
    emit_slots: bool,
    profile_path: Option<&str>,
) {
    use std::io::Write;
    let store = QueryStore::open(tok, pack_path, None, profile_path);
    let bsrc = bsrc_path.map(|p| {
        BsrcStore::open(Path::new(p))
            .and_then(|src| {
                match &store {
                    QueryStore::Single(pack, _) => {
                        pack.verify_source(tok, src.as_str(), Some(Path::new(pack_path)))?
                    }
                    QueryStore::Overlay(engine) => engine.verify_source(tok, src.as_str())?,
                }
                Ok(src)
            })
            .unwrap_or_else(|e| {
                eprintln!("cannot open .bsrc {p}: {e}");
                std::process::exit(1);
            })
    });
    let profile = profile_path.map(|pp| {
        BpackTuningProfile::load_json(Path::new(pp)).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    });
    let default_top_k = profile.as_ref().map_or(default_top_k, |p| p.top_k);
    let phon_idx = store.phonetic_index(tok);

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    let mut input = stdin.lock();
    let mut buf = Vec::new();
    for line_idx in 0usize.. {
        let line_res = match babelea::serve::read_bounded_rpc_line(&mut input, &mut buf) {
            Ok(Some(line)) => line,
            Ok(None) => break,
            Err(e) => {
                eprintln!("pipe read error: {e}");
                std::process::exit(1);
            }
        };
        let Ok(line) = line_res else {
            let _ = writeln!(out, r#"{{"error":"invalid or oversized input line"}}"#);
            let _ = out.flush();
            continue;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (id_str, query, budget, top_k, facet_name, line_multihop, line_reason) = if trimmed
            .starts_with('{')
        {
            match parse_json(trimmed) {
                Ok(v) => {
                    let id = v
                        .get("id")
                        .and_then(|x| {
                            x.as_str()
                                .map(str::to_string)
                                .or_else(|| x.as_u64().map(|n| n.to_string()))
                        })
                        .unwrap_or_else(|| line_idx.to_string());
                    let q = v
                        .get("query")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string();
                    if id.len() > 4096
                        || q.len() > 4096
                        || v.get("facet")
                            .and_then(|f| f.as_str())
                            .is_some_and(|f| f.len() > 4096)
                    {
                        let _ = writeln!(out, r#"{{"error":"pipe metadata exceeds 4096 bytes"}}"#);
                        let _ = out.flush();
                        continue;
                    }
                    let b = v
                        .get("budget")
                        .and_then(|x| x.as_usize())
                        .unwrap_or(default_budget);
                    let k = v
                        .get("top_k")
                        .and_then(|x| x.as_usize())
                        .unwrap_or(default_top_k);
                    let fm = match v.get("facet") {
                        None | Some(babelea::serve::JsonVal::Null) => None,
                        Some(babelea::serve::JsonVal::Str(f)) if f.is_empty() => None,
                        Some(babelea::serve::JsonVal::Str(f)) => Some(f.clone()),
                        Some(_) => Some(String::new()),
                    };
                    let r = v
                        .get("reason")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(default_reason);
                    let mh = v
                        .get("multihop")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(default_multihop || r);
                    (id, q, b, k, fm, mh, r)
                }
                Err(_) => {
                    let _ = writeln!(out, r#"{{"error":"invalid pipe JSON"}}"#);
                    let _ = out.flush();
                    continue;
                }
            }
        } else {
            (
                line_idx.to_string(),
                trimmed.to_string(),
                default_budget,
                default_top_k,
                None,
                default_multihop || default_reason,
                default_reason,
            )
        };

        let t0 = Instant::now();

        let budget = budget.min(131_072);
        let top_k = top_k.min(4096);
        let facet_filter = match facet_name.as_deref() {
            None => FacetFilter::All,
            Some("") => FacetFilter::Mask(0),
            Some(name) => FacetFilter::Named(name),
        };
        let (packed_tokens, final_text, hits_len, conf_str, coverage, gated) =
            if let (Some(prof), QueryStore::Single(pack, tomb)) = (&profile, &store) {
                let mut eff_prof = prof.clone();
                eff_prof.top_k = top_k;
                let res = pack_bpack_with_profile(
                    pack,
                    tok,
                    &query,
                    budget,
                    facet_filter,
                    tomb.as_ref(),
                    bsrc.as_ref(),
                    &eff_prof,
                    gate_insufficient,
                );
                let c_str = res.confidence.level.as_str();
                let cov = res.confidence.query_coverage;
                (
                    res.tokens,
                    res.text,
                    res.hit_count,
                    c_str,
                    cov,
                    gate_insufficient && res.gated,
                )
            } else {
                let result = store.search(
                    tok,
                    &query,
                    top_k,
                    budget,
                    facet_filter,
                    dedup,
                    line_multihop,
                    phon_idx.as_ref(),
                    bsrc.as_ref(),
                    None,
                );
                let packed_tokens = result.tokens;
                let conf = assess_hit_confidence(tok, &query, &result.scored);
                let raw_text = tok.decode(&packed_tokens);
                let is_gated =
                    gate_insufficient && conf.level == babelea::pack::PackConfidence::Insufficient;
                let final_text = if gate_insufficient {
                    gate_pack_text(&conf, &raw_text)
                } else {
                    raw_text
                };
                (
                    packed_tokens,
                    final_text,
                    result.count,
                    conf.level.as_str(),
                    conf.query_coverage,
                    is_gated,
                )
            };
        let latency_us = t0.elapsed().as_micros();

        let raw_slots = if emit_slots || line_reason {
            split_pack_tokens_into_slots(tok, &packed_tokens)
        } else {
            Vec::new()
        };
        let reasoning_opt = if line_reason {
            Some(reason_over_pack(&query, &raw_slots))
        } else {
            None
        };
        let eff_gated =
            gated || (gate_insufficient && reasoning_opt.as_ref().is_some_and(|r| r.abstain));
        let eff_final_text = if eff_gated {
            INSUFFICIENT_EVIDENCE_SENTINEL.to_string()
        } else {
            final_text
        };
        let slot_vec = if emit_slots {
            if eff_gated {
                Some(Vec::new())
            } else {
                Some(raw_slots)
            }
        } else {
            None
        };

        let passthrough = !eff_gated && packed_tokens.is_empty();
        let rec = format_pipe_jsonl_record(
            &id_str,
            &query,
            &eff_final_text,
            packed_tokens.len(),
            hits_len,
            passthrough,
            conf_str,
            coverage,
            latency_us,
            slot_vec.as_deref(),
            reasoning_opt.as_ref(),
        );
        if let Err(e) = writeln!(out, "{rec}").and_then(|_| out.flush()) {
            if e.kind() == std::io::ErrorKind::BrokenPipe {
                break;
            }
            eprintln!("pipe write error: {e}");
            std::process::exit(1);
        }
    }
}

fn collect_file_symbols_for_sync(
    rel: &str,
    content: &str,
    out: &mut std::collections::HashSet<String>,
) {
    if !rel.ends_with(".rs") {
        return;
    }
    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        let name = trimmed.find("fn ").map(|pos| {
            trimmed[pos + 3..]
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect::<String>()
        });
        if let Some(ident) = name {
            if ident.len() >= 2 {
                out.insert(ident);
            }
        }
    }
}

/// U8: Incremental directory sync with cross-language AST + Call-Graph extraction (`babelea sync`).
fn build_synced_file_raw_facts(
    rel: &str,
    content: &str,
    known: &std::collections::HashSet<String>,
) -> Vec<RawFact> {
    if is_html_file_path(rel) {
        let cleaned = babelea::ingest::html_clean::extract_clean_body_from_html(content);
        let mut html_raws = SentenceAtomizer.atomize(&cleaned);
        for raw in &mut html_raws {
            if raw.title.is_none() {
                raw.title = Some(rel.to_string());
            }
        }
        return html_raws;
    }
    let mut edges = extract_call_edges(rel, content, known);
    let mut raws = if rel.ends_with(".rs") {
        let cf = babelea::code::atomize_rust(
            &[(rel.to_string(), content.to_string())],
            babelea::code::CodeFactOptions::default(),
        );
        // Drop only redundant edges. The Rust scanner resolves one file
        // at a time, so external test targets still need the fallback.
        let covered: std::collections::HashSet<_> = cf
            .raws
            .iter()
            .filter_map(|raw| {
                let (caller, target) = raw.statement.strip_suffix('.')?.split_once(" covers ")?;
                Some((caller.rsplit("::").next()?, target.rsplit("::").next()?))
            })
            .collect();
        edges.retain(|e| !covered.contains(&(e.caller.as_str(), e.callee.as_str())));
        let mut out = cf.raws;
        for sym in cf.symbols.into_iter().filter(|sym| !sym.is_test) {
            out.push(sym.location_fact());
        }
        out
    } else {
        atomize_source_auto(rel, content)
    };
    raws.extend(call_edges_to_raw_facts(&edges));
    if raws.is_empty() {
        raws = SentenceAtomizer.atomize(content);
    }
    for raw in &mut raws {
        if raw.title.is_none() {
            raw.title = Some(rel.to_string());
        }
    }
    raws
}

// Refresh writes tombstones and WAL records before compaction. Run the entire
// operation in a private sibling directory until the .bsync write succeeds.
struct SyncStage {
    dir: PathBuf,
    tracked: Vec<PathBuf>,
}

impl Drop for SyncStage {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl SyncStage {
    fn new(
        pack: &Path,
        cold: bool,
        old: Option<&babelea::ingest::biba_manifest::BmanifestV3>,
    ) -> std::io::Result<Self> {
        use babelea::overlay::{bmem_path_for, manifest_path_for};
        use std::fs;
        let dir = babelea_core::fs_lock::anchor_parent_dir(pack);
        let mut stage = loop {
            let path = dir.join(format!(
                ".sync-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            match fs::create_dir(&path) {
                Ok(()) => {
                    break Self {
                        dir: path,
                        tracked: Vec::new(),
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        };
        if cold {
            return Ok(stage);
        }
        let pack = dir.join(pack.file_name().ok_or(std::io::ErrorKind::InvalidInput)?);
        let wal = pack.with_extension("bwal");
        let mut paths = std::collections::BTreeSet::from([
            pack.clone(),
            manifest_path_for(&pack),
            pack.with_extension("btomb"),
            wal.clone(),
            bmem_path_for(&pack),
        ]);
        if let Some(old) = old {
            for sh in &old.entries {
                paths.insert(dir.join(&sh.bpack_rel));
                if !sh.btomb_rel.is_empty() {
                    paths.insert(dir.join(&sh.btomb_rel));
                }
            }
            paths.extend(old.mem_entries.iter().map(|m| dir.join(&m.bmem_rel)));
        }
        for path in paths {
            match path.symlink_metadata() {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
                Ok(meta) if !meta.is_file() => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("invalid sync input {}", path.display()),
                    ))
                }
                _ => {}
            }
            let target = stage.dir.join(path.file_name().unwrap());
            // Only the WAL is modified in place. All other writes replace inodes.
            if path == wal || fs::hard_link(&path, &target).is_err() {
                if target.try_exists()? {
                    return Err(std::io::ErrorKind::AlreadyExists.into());
                }
                fs::copy(&path, target)?;
            }
            stage.tracked.push(path);
        }
        Ok(stage)
    }

    fn publish(
        &mut self,
        destination: &Path,
        manifest: &Path,
        save_manifest: impl FnOnce() -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        use std::{fs, io};
        let parent = babelea_core::fs_lock::anchor_parent_dir(destination);
        let mut lock = destination.file_name().unwrap().to_owned();
        lock.push(".lock");
        // Snapshot the surviving names before rename consumes the staged files.
        let mut outputs = BTreeMap::new();
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            if entry.file_name() != lock {
                outputs.insert(parent.join(entry.file_name()), entry.path());
            }
        }
        let retired = self.tracked.iter().filter(|p| !outputs.contains_key(*p));
        let backup = self.dir.join("backup");
        fs::create_dir(&backup)?;
        let mut originals = Vec::new();
        for (i, path) in std::iter::once(manifest)
            .chain(outputs.keys().chain(retired.clone()).map(PathBuf::as_path))
            .enumerate()
        {
            if i != 0 {
                babelea_core::fs_lock::require_distinct_paths(&[manifest, path])?;
            }
            let saved = backup.join(i.to_string());
            match path.symlink_metadata() {
                Ok(meta) if meta.is_file() => {
                    if fs::hard_link(path, &saved).is_err() {
                        fs::copy(path, &saved)?;
                    }
                    originals.push((path, Some(saved)));
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => originals.push((path, None)),
                Err(e) => return Err(e),
                Ok(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid sync destination {}", path.display()),
                    ))
                }
            }
        }

        // The manifest writer can fail on directory sync after replacing the file.
        let mut changed = 1;
        let publish = (|| {
            save_manifest().map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!("cannot save manifest {}: {e}", manifest.display()),
                )
            })?;
            for (dst, src) in &outputs {
                fs::rename(src, dst)?;
                changed += 1;
            }
            for path in retired {
                fs::remove_file(path)?;
                changed += 1;
            }
            #[cfg(unix)]
            fs::File::open(&parent)?.sync_all()?;
            Ok::<_, io::Error>(())
        })();
        if let Err(error) = publish {
            let mut failure = None;
            for (path, saved) in originals[..changed].iter().rev() {
                let restore = match saved {
                    Some(saved) => fs::rename(saved, path).or_else(|e| {
                        // A custom .bsync can live on a different filesystem.
                        if e.kind() == io::ErrorKind::CrossesDevices {
                            babelea::overlay::write_atomic_bytes(path, &fs::read(saved)?)
                        } else {
                            Err(e)
                        }
                    }),
                    None => fs::remove_file(path).or_else(|e| {
                        if e.kind() == io::ErrorKind::NotFound {
                            Ok(())
                        } else {
                            Err(e)
                        }
                    }),
                };
                if let Err(e) = restore {
                    failure = Some(e);
                }
            }
            if let Some(e) = failure {
                // Retain recovery files when the filesystem also refuses rollback.
                self.dir.clear();
                return Err(io::Error::new(
                    e.kind(),
                    format!(
                        "{error}; rollback failed: {e}; backups in {}",
                        backup.display()
                    ),
                ));
            }
            return Err(error);
        }
        Ok(())
    }
}

fn sync_dir_inner<T: Tokenizer>(
    tok: &T,
    dir_path: &str,
    pack_path: &str,
    manifest_path: &str,
) -> Result<(usize, usize, usize, usize), String> {
    let _suppress_derive = babelea::derive::suppress_derivation();
    let root = Path::new(dir_path);
    let manifest_p = Path::new(manifest_path);
    let pack_p = Path::new(pack_path);
    babelea_core::fs_lock::require_distinct_paths(&[pack_p, manifest_p])
        .map_err(|e| e.to_string())?;
    OverlayEngine::validate_paths(pack_p, None, None, None).map_err(|e| e.to_string())?;
    let _lock =
        babelea::overlay::StoreLockGuard::acquire(Some(pack_p)).map_err(|e| e.to_string())?;
    if pack_p
        .with_extension("bres")
        .try_exists()
        .map_err(|e| e.to_string())?
    {
        return Err("cannot sync a research pack".into());
    }
    let (old_manifest, old_symbols) = SyncManifest::load_with_symbols(manifest_p)
        .map_err(|e| format!("cannot load manifest {manifest_path}: {e}"))?;
    let storage_manifest = babelea::overlay::manifest_path_for(pack_p);
    let storage = if storage_manifest.try_exists().map_err(|e| e.to_string())? {
        Some(
            babelea::ingest::biba_manifest::BmanifestV3::load_from_path(&storage_manifest)
                .map_err(|e| format!("cannot load {}: {e}", storage_manifest.display()))?,
        )
    } else {
        None
    };
    let (diff, mut new_manifest) = old_manifest
        .diff_directory(root)
        .map_err(|e| format!("cannot scan {dir_path}: {e}"))?;

    let rec_day = today();

    let cold = !pack_p.try_exists().map_err(|e| e.to_string())?;
    let sidecar = BsrcStore::for_pack(pack_p).map_err(|e| e.to_string())?;
    let source = sidecar.as_ref().map(BsrcStore::as_str);
    let identity = |pack_p: &Path| -> Result<_, String> {
        let pack =
            Bpack::open_verified(pack_p).map_err(|e| format!("cannot open {pack_path}: {e}"))?;
        if pack.is_research() {
            return Err("cannot sync a research pack".into());
        }
        Ok((babelea::crypto::hash256(pack.as_bytes()), pack.num_facts()))
    };
    if let (false, Some(expected)) = (cold, old_manifest.destination) {
        if identity(pack_p)? != expected {
            return Err("destination pack does not match .bsync checksum or fact count".into());
        }
    }
    let unchanged = old_manifest.destination.is_some()
        && diff.added.is_empty()
        && diff.modified.is_empty()
        && diff.deleted.is_empty()
        && !babelea::code::PolyglotIndex::needs_upgrade(&new_manifest, old_symbols.as_ref());
    if !cold && unchanged && manifest_p.try_exists().map_err(|e| e.to_string())? {
        let bound = if let Some(text) = source {
            let pack = Bpack::open_verified(pack_p).map_err(|e| e.to_string())?;
            if !pack.source_digest_matches(text) {
                return Err("mismatched .bsrc source".into());
            }
            pack.has_source_digest()
        } else {
            true
        };
        if bound {
            return Ok((0, 0, 0, new_manifest.files.len()));
        }
    }
    // Complete and validate the scan before mutating any overlay state.
    let mut known = std::collections::HashSet::new();
    let mut sources = std::collections::BTreeMap::new();
    for (rel, &hash) in &new_manifest.files {
        let full = root.join(rel);
        let content = std::fs::read_to_string(&full)
            .map_err(|e| format!("cannot read {}: {e}", full.display()))?;
        if babelea::fact::fnv1a(content.as_bytes()) != hash {
            return Err(format!("file changed during sync: {rel}"));
        }
        collect_file_symbols_for_sync(rel, &content, &mut known);
        sources.insert(rel, content);
    }
    // A source sidecar is optional. When supplied, map file-local spans into
    // the exact concatenation of scanned files in deterministic path order.
    let mut offsets = BTreeMap::new();
    if let Some(text) = source {
        let mut offset = 0;
        for (rel, content) in &sources {
            offsets.insert(rel.as_str(), offset);
            let end = offset + content.len();
            if text.get(offset..end) != Some(content.as_str()) {
                return Err(format!("mismatched .bsrc source for {rel}"));
            }
            offset = end;
        }
        if offset != text.len() {
            return Err("trailing .bsrc bytes".into());
        }
    }
    let polyglot = babelea::code::PolyglotIndex::from_sources(
        sources
            .iter()
            .map(|(&file, src)| (file.as_str(), src.as_str())),
    );
    known.extend(polyglot.inventory());
    SyncManifest::validate_symbols(&known).map_err(|e| e.to_string())?;
    let file_facts = |rel: &str, content: &str| {
        let mut facts = polyglot
            .facts(rel)
            .unwrap_or_else(|| build_synced_file_raw_facts(rel, content, &known));
        if let Some(&offset) = offsets.get(rel) {
            for fact in &mut facts {
                let (a, b) = fact.source_span;
                if a < b {
                    fact.source_span = (offset + a, offset + b);
                }
            }
        }
        facts
    };
    let destination = pack_p;
    let mut stage = SyncStage::new(destination, cold, storage.as_ref())
        .map_err(|e| format!("cannot stage {pack_path}: {e}"))?;
    let staged = stage
        .dir
        .join(destination.file_name().ok_or("invalid pack filename")?);
    let pack_p = staged.as_path();
    if cold {
        let batch = babelea::ingest::IngestBatch::new(tok);
        let mut store = Store::new();
        let mut index = Index::new();
        for (rel, content) in sources {
            let raws = file_facts(rel, &content);
            batch.ingest(&mut store, &mut index, &raws, rel, rec_day);
        }
        let opts = BuildOptions::default();
        if let Some(text) = source {
            write_bpack_with_source(pack_p, &store, &index, tok, &opts, text)
        } else {
            write_bpack(pack_p, &store, &index, tok, &opts)
        }
        .map_err(|e| format!("cannot write {pack_path}: {e}"))?;
    } else if !unchanged || source.is_some() {
        let changed = old_symbols.as_ref().map(|prior| {
            prior
                .symmetric_difference(&known)
                .cloned()
                .collect::<std::collections::HashSet<_>>()
        });
        let auto_tomb = pack_p.with_extension("btomb");
        let auto_wal = pack_p.with_extension("bwal");
        let tomb_opt = if auto_tomb.exists() {
            Some(auto_tomb.as_path())
        } else {
            None
        };
        let wal_opt = if auto_wal.exists() {
            Some(auto_wal.as_path())
        } else {
            None
        };
        let mut eng = OverlayEngine::open_with_wal(pack_p, tomb_opt, wal_opt, tok)
            .map_err(|e| format!("cannot open {pack_path}: {e}"))?;
        for rel in &diff.deleted {
            eng.refresh_file_raw_facts(tok, rel, rel, &[])
                .map_err(|e| format!("cannot remove facts for {rel}: {e}"))?;
        }
        for (rel, content) in sources {
            // A second method with the same name can also remove an edge.
            // Re-resolve all indexed callers when the inventory changes.
            if source.is_none()
                && old_manifest.files.get(rel) == new_manifest.files.get(rel)
                && changed.as_ref().is_some_and(|names| {
                    if polyglot.contains(rel) {
                        return names.is_empty();
                    }
                    names.is_empty()
                        || !content
                            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                            .any(|w| names.contains(w))
                        || !extract_call_edges(rel, &content, names)
                            .iter()
                            .any(|edge| names.contains(&edge.callee))
                })
            {
                continue;
            }
            let raws = file_facts(rel, &content);
            eng.refresh_file_raw_facts(tok, rel, rel, &raws)
                .map_err(|e| format!("cannot refresh facts for {rel}: {e}"))?;
        }
        eng.compact_to_path_with_source(tok, pack_p, source)
            .map_err(|e| format!("cannot compact {pack_path}: {e}"))?;
    }

    new_manifest.destination = Some(identity(pack_p)?);
    stage
        .publish(destination, manifest_p, || {
            new_manifest.save_with_symbols(manifest_p, Some(&known))
        })
        .map_err(|e| format!("cannot publish {pack_path}: {e}"))?;
    Ok((
        diff.added.len(),
        diff.modified.len(),
        diff.deleted.len(),
        new_manifest.files.len(),
    ))
}

fn sync_dir<T: Tokenizer>(tok: &T, dir_path: &str, pack_path: &str, manifest_path: &str) {
    let t0 = Instant::now();
    let (added, modified, deleted, total_files) =
        sync_dir_inner(tok, dir_path, pack_path, manifest_path).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        });
    println!(
        "sync complete: added={added} modified={modified} deleted={deleted} total_files={total_files} elapsed_ms={:.2}",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

fn run_tune_cmd<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    queries_path: &str,
    budget: usize,
    rounds: usize,
    out_path: Option<&str>,
) {
    let t0 = Instant::now();
    let pack = OverlayEngine::open_snapshot(Path::new(pack_path), tok).unwrap_or_else(|e| {
        eprintln!("cannot open {pack_path}: {e}");
        std::process::exit(1);
    });
    let cases = load_qa_tune_jsonl(Path::new(queries_path)).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    let rep = tune_bpack_profile(
        &pack,
        tok,
        &cases,
        budget,
        BpackTuningProfile::default(),
        rounds,
    );
    if let Some(op) = out_path {
        rep.best_profile
            .save_json(Path::new(op))
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            });
        println!("saved_profile: {op}");
    }
    println!(
        "tune_complete: cases={} initial_score={:.4} final_score={:.4} elapsed_ms={:.2}",
        rep.cases,
        rep.initial_score,
        rep.final_score,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    print!("{}", rep.best_profile.to_json_pretty());
}

fn load_bench_queries(path: &Path) -> Vec<String> {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read {}: {e}", path.display());
        std::process::exit(1);
    });
    let mut out = Vec::new();
    for (i, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if path.extension().is_some_and(|ext| ext == "jsonl") || t.starts_with('{') {
            let query = parse_json(t).ok().and_then(|v| {
                v.get("query")?
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            });
            let Some(q) = query else {
                eprintln!(
                    "invalid benchmark query at {}:{} (expected JSON object with nonempty query)",
                    path.display(),
                    i + 1
                );
                std::process::exit(1);
            };
            out.push(q);
        } else {
            out.push(t.to_owned());
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_bench_cmd<T: Tokenizer + Sync>(
    tok: &T,
    pack_paths: &[String],
    synthetic_facts: Option<usize>,
    queries_path: Option<&str>,
    iters: usize,
    budget: usize,
    top_k: usize,
    profile_path: Option<&str>,
) {
    let packs: Vec<Bpack> = if !pack_paths.is_empty() {
        pack_paths
            .iter()
            .map(|p| {
                OverlayEngine::open_snapshot(Path::new(p), tok).unwrap_or_else(|e| {
                    eprintln!("cannot open {p}: {e}");
                    std::process::exit(1);
                })
            })
            .collect()
    } else {
        let n = synthetic_facts.unwrap_or(1_000);
        vec![build_synthetic_bpack(tok, n)]
    };

    let queries = queries_path
        .map(|p| load_bench_queries(Path::new(p)))
        .unwrap_or_default();
    let profile = profile_path.map(|pp| {
        BpackTuningProfile::load_json(Path::new(pp)).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    });
    if profile.is_some() && packs.len() > 1 {
        let ignored = ignored_profile_flags("bench", false, false, false, true);
        if !ignored.is_empty() {
            eprintln!(
                "warning: bench with {} shards ignores: {}",
                packs.len(),
                ignored.join(", ")
            );
        }
    }

    let rep = run_bpack_benchmark(packs, tok, &queries, iters, budget, top_k, profile.as_ref());
    println!(
        "babelea bench: shards={} total_facts={} queries={} budget={} top_k={}",
        rep.shards, rep.total_facts, rep.queries_executed, rep.budget_tokens, rep.top_k
    );
    println!(
        "throughput: {:.1} queries/sec (elapsed {:.2} ms)",
        rep.qps, rep.elapsed_ms
    );
    println!(
        "latency_us: mean={:.1} p50={} p95={} p99={}",
        rep.mean_us, rep.p50_us, rep.p95_us, rep.p99_us
    );
    println!(
        "efficiency: avg_packed_tokens={:.1} wand_block_skip={:.1}%",
        rep.avg_packed_tokens,
        rep.wand_skip_ratio * 100.0
    );
}

fn extract_text_from_json_content(val: &babelea::serve::JsonVal) -> Option<String> {
    if let Some(s) = val.as_str() {
        let t = s.trim();
        return if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        };
    }
    if let Some(arr) = val.as_arr() {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                if !s.trim().is_empty() {
                    parts.push(s.trim().to_string());
                }
            } else if item.get("type").and_then(|x| x.as_str()) == Some("text")
                || item.get("text").is_some()
            {
                if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    if !t.trim().is_empty() {
                        parts.push(t.trim().to_string());
                    }
                }
            }
        }
        if !parts.is_empty() {
            return Some(parts.join("\n"));
        }
    }
    None
}

const MAX_TRANSCRIPT_BYTES: u64 = 16 * 1024 * 1024;

fn read_stdin_text() -> Result<String, String> {
    use std::io::Read;
    let mut buf = String::new();
    std::io::stdin()
        .take(MAX_TRANSCRIPT_BYTES + 1)
        .read_to_string(&mut buf)
        .map_err(|e| e.to_string())?;
    if buf.len() as u64 > MAX_TRANSCRIPT_BYTES {
        return Err("input exceeds 16 MiB".into());
    }
    Ok(buf)
}

fn checked_transcript_path(path: &Path) -> Option<std::path::PathBuf> {
    use std::path::{Component, PathBuf};

    let absolute = std::path::absolute(path).ok()?;
    let mut parent = PathBuf::new();
    for component in absolute.parent()?.components() {
        match component {
            Component::CurDir => continue,
            Component::ParentDir => {
                parent.pop();
                continue;
            }
            Component::Prefix(_) | Component::RootDir => {
                parent.push(component);
                continue;
            }
            Component::Normal(_) => parent.push(component),
        }
        let meta = parent.symlink_metadata().ok()?;
        // Allow only the standard system aliases, with their exact targets.
        #[cfg(target_os = "macos")]
        if meta.is_symlink() && (parent == Path::new("/tmp") || parent == Path::new("/var")) {
            let expected = Path::new("/private").join(parent.file_name()?);
            if parent.canonicalize().ok()? != expected {
                return None;
            }
            parent = expected;
            continue;
        }
        if !meta.is_dir() {
            return None;
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if meta.file_attributes() & 0x400 != 0 {
                return None; // FILE_ATTRIBUTE_REPARSE_POINT, including junctions
            }
        }
    }
    let canonical = parent.canonicalize().ok()?;
    #[cfg(unix)]
    if canonical != parent {
        return None;
    }
    Some(canonical.join(absolute.file_name()?))
}

fn read_transcript(path: &str) -> Option<String> {
    use std::io::Read;
    let expanded = expand_tilde_path(path);
    let path = Path::new(&expanded);
    if !matches!(path.extension()?.to_str()?, "json" | "jsonl") {
        return None;
    }
    let path = checked_transcript_path(path)?;
    let meta = path.symlink_metadata().ok()?;
    if !meta.is_file() || meta.len() > MAX_TRANSCRIPT_BYTES {
        return None;
    }
    let file = std::fs::File::open(path).ok()?;
    let opened = file.metadata().ok()?;
    if !opened.is_file() || opened.len() > MAX_TRANSCRIPT_BYTES {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (opened.dev(), opened.ino()) != (meta.dev(), meta.ino()) {
            return None;
        }
    }
    let mut raw = String::new();
    file.take(MAX_TRANSCRIPT_BYTES)
        .read_to_string(&mut raw)
        .ok()?;
    Some(raw)
}

#[derive(Default)]
struct HookPayload {
    text: String,
    session_id: Option<String>,
    // None denotes plain text, whose author explicitly requested fact ingestion.
    user_messages: Option<Vec<String>>,
}

impl HookPayload {
    fn push(&mut self, text: String, user: bool) {
        if !self.text.is_empty() {
            self.text.push('\n');
        }
        self.text.push_str(&text);
        if user {
            self.user_messages.get_or_insert_default().push(text);
        }
    }

    fn push_message(&mut self, value: &babelea::serve::JsonVal) {
        let msg = value.get("message").unwrap_or(value);
        let role = msg
            .get("role")
            .or_else(|| value.get("role"))
            .or_else(|| value.get("type"));
        if let Some(text) = msg
            .get("content")
            .or_else(|| msg.get("text"))
            .or_else(|| value.get("text"))
            .and_then(extract_text_from_json_content)
        {
            self.push(text, role.and_then(|v| v.as_str()) == Some("user"));
        }
    }

    fn facts(&self) -> Vec<RawFact> {
        let Some(messages) = &self.user_messages else {
            return SentenceAtomizer.atomize(&self.text);
        };
        let mut facts = Vec::new();
        for message in messages {
            let mut fence = None;
            for line in message.lines() {
                if let Some(marker) = ["```", "~~~"].into_iter().find(|m| line.contains(m)) {
                    if fence.is_none() && line.matches(marker).count() == 1 {
                        fence = Some(marker);
                    } else if fence == Some(marker) {
                        fence = None;
                    }
                    continue;
                }
                if fence.is_none() {
                    facts.extend(SentenceAtomizer.atomize(line).into_iter().filter(|r| {
                        r.statement.trim().chars().count() <= 500
                            && !r.statement.contains(['?', '？'])
                    }));
                }
            }
        }
        facts
    }
}

fn extract_hook_payload(raw_stdin: &str) -> Result<HookPayload, String> {
    let trimmed = raw_stdin.trim();
    if !trimmed.starts_with('{') {
        return Ok(HookPayload {
            text: trimmed.to_string(),
            ..Default::default()
        });
    }
    let v = parse_json(trimmed).map_err(|e| format!("invalid hook JSON: {e}"))?;
    let metadata = |key: &str| {
        v.get(key)
            .map(|field| {
                field
                    .as_str()
                    .filter(|s| s.len() <= 4096 && !s.contains('\0'))
                    .ok_or_else(|| format!("invalid hook {key}"))
            })
            .transpose()
    };
    let mut payload = HookPayload {
        session_id: metadata("session_id")?
            .or(metadata("sessionId")?)
            .map(str::to_string),
        user_messages: Some(Vec::new()),
        ..Default::default()
    };
    if let Some(messages) = v.get("messages") {
        let messages = messages.as_arr().ok_or("invalid hook messages")?;
        for message in messages.iter().rev().take(6).rev() {
            payload.push_message(message);
        }
    }
    let role = v.get("role").and_then(|v| v.as_str());
    if payload.text.is_empty() {
        for key in ["prompt", "user_prompt", "user", "query"] {
            if let Some(text) = v.get(key).and_then(extract_text_from_json_content) {
                payload.push(text, role.is_none() || role == Some("user"));
                break;
            }
        }
    }
    if payload.text.is_empty() {
        if let Some(path) = metadata("transcript_path")? {
            let raw = read_transcript(path).ok_or("cannot read bounded hook transcript")?;
            let lines: Vec<_> = raw
                .lines()
                .rev()
                .filter(|line| !line.trim().is_empty())
                .take(16)
                .collect();
            for line in lines.into_iter().rev() {
                let message =
                    parse_json(line).map_err(|e| format!("invalid transcript JSON: {e}"))?;
                payload.push_message(&message);
            }
        } else if let Some(text) = v.get("message").and_then(extract_text_from_json_content) {
            payload.push(text, role == Some("user"));
        } else {
            payload.push_message(&v);
        }
    }
    for key in [
        "response",
        "assistant_response",
        "assistant",
        "output",
        "last_assistant_message",
    ] {
        if let Some(text) = v.get(key).and_then(extract_text_from_json_content) {
            if !payload.text.ends_with(&text) {
                payload.push(text, false);
            }
            break;
        }
    }
    Ok(payload)
}

fn hook_input(explicit: Option<&str>) -> Result<HookPayload, String> {
    match explicit {
        Some(text) => Ok(HookPayload {
            text: text.trim().to_string(),
            ..Default::default()
        }),
        None => extract_hook_payload(&read_stdin_text()?),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_hook_prefetch<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    explicit_query: Option<&str>,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    mem_repo: Option<&str>,
    peer_mounts: &[String],
    session_id_opt: Option<&str>,
    budget: usize,
    hints: Option<&Hints>,
) {
    let payload = hook_input(explicit_query).unwrap_or_else(|e| {
        eprintln!("hook prefetch: {e}");
        std::process::exit(1);
    });
    let query = payload.text;
    if peer_mounts.is_empty() && (query.is_empty() || budget == 0) {
        return;
    }
    let session_id = session_id_opt
        .or(payload.session_id.as_deref())
        .unwrap_or("agent-hook");

    let mut engine =
        open_cli_store(tok, pack_path, tomb_path, wal_path, mem_repo).unwrap_or_else(|e| {
            eprintln!("cannot open {pack_path}: {e}");
            std::process::exit(1);
        });
    add_peer_mounts(&mut engine, tok, peer_mounts);
    if query.is_empty() || budget == 0 {
        return;
    }

    let total_budget = budget;
    let (prefix, budget) =
        hints.map_or_else(|| (String::new(), budget), |h| h.reserve(tok, budget));
    let mut out_parts: Vec<String> = Vec::new();
    let nv_budget = if mem_repo.is_some() { budget / 3 } else { 0 };
    let mut nv_used = 0usize;

    if let Some(mr) = mem_repo {
        let mr_path = Path::new(mr);
        if nv_budget > 0
            && mr_path.try_exists().unwrap_or_else(|e| {
                eprintln!("cannot inspect memory repo {mr}: {e}");
                std::process::exit(1);
            })
        {
            let entries = load_memory_repo(mr_path).unwrap_or_else(|e| {
                eprintln!("cannot load memory repo {mr}: {e}");
                std::process::exit(1);
            });
            let inj =
                inject_within_budget_with_tokenizer(tok, &entries, &query, nv_budget, None, None);
            let grounded: Vec<String> = inj
                .items
                .iter()
                .filter(|it| babelea::reasoning::fact_has_content_match(&query, it))
                .map(|it| babelea::reasoning::clean_premise_sentence(it))
                .filter(|it| !it.is_empty())
                .collect();
            if inj.core_matches(&query) {
                let cf = babelea::reasoning::clean_premise_sentence(&inj.core_fused);
                if !cf.is_empty() {
                    out_parts.push(cf);
                }
            }
            if !grounded.is_empty() {
                out_parts.push(babelea::reasoning::join_premise_sentences(&grounded));
            }
            if !out_parts.is_empty() {
                nv_used = tok.encode_text(&out_parts.join(" ")).len();
            }
        }
    }

    let pack_budget = budget.saturating_sub(nv_used);
    if pack_budget > 0 {
        if !peer_mounts.is_empty() {
            let stig =
                engine.stigmergic_pack_with_hints(tok, &query, &[], pack_budget, 24, 3, hints);
            if !stig.passthrough && !stig.intrinsic_premise.trim().is_empty() {
                if hints.is_some() {
                    out_parts.extend(stig.slots)
                } else {
                    out_parts.push(stig.intrinsic_premise.trim().to_string());
                }
            }
        } else if hints.is_some() {
            // Ticket-scoped evidence must not reuse an unfiltered session.
            let (hits, stats) =
                engine.search_exploration(tok, &query, &[], FacetFilter::All, 24, false, hints);
            let packed = engine.pack_hits(tok, &hits, pack_budget, 0., stats);
            out_parts.extend(packed.hits.iter().map(|h| engine.hit_text(tok, h)));
        } else {
            let turn = engine.session_turn(tok, session_id, &query, pack_budget, 0.55, 24);
            if !turn.passthrough && !turn.premise.premise_text.trim().is_empty() {
                out_parts.push(turn.premise.premise_text.trim().to_string());
            }
        }
    }

    if hints.is_some() {
        let context = babelea::swarm_context(tok, &prefix, &mut out_parts, total_budget);
        print!("{context}");
    } else if !out_parts.is_empty() {
        println!("{}", out_parts.join(" "));
    }
}

#[allow(clippy::too_many_arguments)]
fn run_hook_ingest_inner<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    explicit_text: Option<&str>,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    mem_repo: Option<&str>,
    session_id_opt: Option<&str>,
    pack_name: &str,
    auto_compact: Option<usize>,
) -> Result<(), String> {
    let payload = hook_input(explicit_text)?;
    let raw_text = payload.text.as_str();
    if raw_text.is_empty() {
        return Ok(());
    }
    let session_id = session_id_opt
        .or(payload.session_id.as_deref())
        .unwrap_or("agent-hook");
    if session_id.len() > 4096 || pack_name.len() > 4096 {
        return Err("hook metadata exceeds 4096 bytes".into());
    }

    let pack_p = Path::new(pack_path);
    let mut engine = open_cli_store(tok, pack_path, tomb_path, wal_path, mem_repo)
        .map_err(|e| format!("cannot open {pack_path}: {e}"))?;
    engine.require_generic_store().map_err(|e| e.to_string())?;
    if let Some(threshold) = auto_compact {
        engine.set_auto_compact(threshold, pack_p.to_path_buf());
    }

    let rec_day = today();
    let turn_id = format!(
        "t{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    );
    engine
        .append_memory_turn(tok, session_id, &turn_id, rec_day, raw_text)
        .map_err(|e| format!("cannot append memory turn to {pack_path}: {e}"))?;

    for raw in payload.facts() {
        let st = raw.statement.trim();
        if st.chars().count() >= 6 && !st.ends_with('?') && !st.ends_with('？') {
            engine
                .upsert_fact_auto_supersede(tok, st, pack_name, None, Vec::new())
                .map_err(|e| format!("cannot upsert fact into {pack_path}: {e}"))?;
        }
    }

    if wal_path.is_none() {
        engine
            .compact_to_path(tok, pack_p)
            .map_err(|e| format!("cannot persist {pack_path}: {e}"))?;
    }

    if let Some(mr) = mem_repo {
        let opts = IngestOptions {
            today_iso: canonical_iso_date(rec_day),
            subject_override: None,
            salience_override: None,
            audience: None,
            force_core: false,
            pin: false,
        };
        ingest_raw_text_to_repo(Path::new(mr), raw_text, &opts)
            .map_err(|e| format!("cannot ingest into memory repo {mr}: {e}"))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_hook_ingest<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    explicit_text: Option<&str>,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    mem_repo: Option<&str>,
    session_id_opt: Option<&str>,
    pack_name: &str,
    auto_compact: Option<usize>,
) {
    if let Err(e) = run_hook_ingest_inner(
        tok,
        pack_path,
        explicit_text,
        tomb_path,
        wal_path,
        mem_repo,
        session_id_opt,
        pack_name,
        auto_compact,
    ) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

const USAGE_TEXT: &str = "usage:\n  \
     babelea --version | -V\n  \
     babelea --help | -h\n  \
     babelea init <out.bpack>\n  \
     babelea run <file> <query> [--budget N] [--show-pack]\n  \
     babelea export <input.bfacts|input.txt> <out.bpack> [--pack NAME]\n  \
     babelea inspect <file.bpack>\n  \
     babelea swarm <run.bswarm> [--json JSON|-]\n  \
     babelea query-pack <file.bpack> <query> [--swarm FILE.bswarm --ticket HEX] [--top-k N] [--budget N] [--facet NAME] [--tombstone FILE] [--dedup] [--multihop] [--reason] [--profile FILE] [--show-pack]\n  \
     babelea serve <file.bpack> [--actor FAMILY:PRINCIPAL:ROLE] [--tombstone FILE] [--wal FILE] [--auto-compact N] [--mem-repo DIR] [--mount [domain:]name=FILE] [--no-phonetic] [--phonetic-weight F] [--stigmergy-max-waves N]\n  \
     babelea research-ingest <file_or_dir> <out.bpack> [--pack NAME]\n  \
     babelea research-query <file.bpack> <query> [--swarm FILE.bswarm --ticket HEX] [--ledger FILE] [--scope SCOPE] [--mode proof|explore|counterexample|ml] [--budget N] [--top-k N]\n  \
     babelea research-witness <ledger.jsonl> [--expected-head HEX] [--pack FILE.bpack] (--occ ID[,ID...] | --task SLUG) [--context-sha256 HEX] [--scope SCOPE] [--actor FAMILY:PRINCIPAL:ROLE] [--action propose|challenge|accept|withdraw|report] [--subject-sha256 HEX | --subject-file PATH] [--require-review] [--answers E1,E2] [--proposal EPOCH] [--objection TEXT] [--note TEXT] [--artifact-sha256 HEX] [--outcome env_fail|inconclusive|counterexample_candidate]\n  \
     Omit --action for an observational report. Only research-check can certify proof. Serve and witness also read BABELEA_RESEARCH_ACTOR.\n  \
     babelea research-check <ledger.jsonl> [--expected-head HEX] (--occ ID[,ID...] | --task SLUG) [--scope SCOPE] --gate [--pack FILE.bpack] [--context-sha256 HEX] [--subject-sha256 HEX | --subject-file PATH] [--plan-sha256 HEX]\n  \
     babelea research-check <ledger.jsonl> [--expected-head HEX] [--pack FILE.bpack] (--occ ID[,ID...] | --task SLUG) [--context-sha256 HEX] [--scope SCOPE] [--actor FAMILY:PRINCIPAL:verifier] --proposal EPOCH (--subject-sha256 HEX | --subject-file PATH) --plan-sha256 HEX (--result-sha256 HEX | --artifact-file PATH) --outcome formal_pass|reproduced|check_failed|refuted|env_fail\n  \
     babelea research-diff --old OLD.bpack --new NEW.bpack [--ledger FILE] [--json]\n  \
     babelea research-inspect-claim <file.bpack> --occ ID[,ID...] [--ledger FILE] [--scope SCOPE]\n  \
     babelea research-compose <file.bpack> [--ledger FILE] [--scope SCOPE] [--roots ID,ID] [--aliases JSON] [--confirmed-atoms JSON] [--scopes JSON] [--json JSON|-]\n  \
     babelea research-frontier <file.bpack> [--ledger FILE] [--scope SCOPE] [--targets ID,ID] [--requires JSON] [--limit N] [--json JSON|-]\n  \
     SCOPE accepts slot.dimension=value,... or JSON assignments. Plain text is one exact condition. Graph commands also accept JSON on stdin.\n  \
     babelea diff <old.bpack> <new.bpack>\n  \
     babelea merge <base.bpack> <ours.bpack> <theirs.bpack> <out.bpack>\n  \
     babelea eval-smoke <file.bpack> <cases.jsonl> [--mount [domain:]name=FILE] [--budget N] [--top-k N]\n  \
     babelea hook prefetch <file.bpack> [<query>] [--swarm FILE.bswarm --ticket HEX] [--wal FILE] [--tombstone FILE] [--mem-repo DIR] [--mount [domain:]name=FILE] [--session S] [--budget N]\n  \
     babelea hook ingest <file.bpack> [<text>] [--wal FILE] [--tombstone FILE] [--mem-repo DIR] [--session S] [--pack NAME] [--auto-compact N]\n  \
     babelea pipe <file.bpack> [--budget N] [--top-k N] [--bsrc FILE] [--gate] [--dedup] [--multihop] [--reason] [--emit-slots] [--profile FILE]\n  \
     babelea sync <dir> <file.bpack> [--manifest FILE.bsync]\n  \
     babelea tune <file.bpack> --queries <bench.jsonl> [--budget N] [--rounds R] [-o|--out tuning.json]\n  \
     babelea bench [<file.bpack>...] [--synthetic N] [--queries FILE] [--iters N] [--budget N] [--top-k N] [--profile FILE]\n  \
     babelea mem-ingest <repo_dir> [<input_file_or_text>] [--today YYYY-MM-DD] [--subject S] [--core] [--pin]\n  \
     babelea mem-decay <repo_dir> [--today YYYY-MM-DD]\n  \
     babelea mem-index <repo_dir>";

fn usage() -> ! {
    eprintln!("{USAGE_TEXT}");
    std::process::exit(2);
}

fn require_flag_value(args: &[String], i: usize) -> &str {
    let Some(val) = args.get(i + 1) else {
        usage();
    };
    if val.starts_with('-') {
        usage();
    }
    val.as_str()
}

fn validate_positional_arg(arg: &str) -> Result<&str, String> {
    if arg.is_empty() || arg.starts_with('-') {
        Err(format!(
            "invalid positional argument '{arg}': expected a value, not a flag"
        ))
    } else {
        Ok(arg)
    }
}

fn require_positional(args: &[String], idx: usize) -> &str {
    let Some(val) = args.get(idx) else {
        usage();
    };
    match validate_positional_arg(val) {
        Ok(s) => s,
        Err(msg) => {
            eprintln!("error: {msg}");
            usage();
        }
    }
}

fn hook_mismatched_flags(
    sub: &str,
    used_mount: bool,
    used_budget: bool,
    used_pack: bool,
    used_auto_compact: bool,
) -> Vec<&'static str> {
    let mut mismatched = Vec::new();
    match sub {
        "prefetch" => {
            if used_pack {
                mismatched.push("--pack");
            }
            if used_auto_compact {
                mismatched.push("--auto-compact");
            }
        }
        "ingest" => {
            if used_mount {
                mismatched.push("--mount");
            }
            if used_budget {
                mismatched.push("--budget");
            }
        }
        _ => {}
    }
    mismatched
}

fn ignored_profile_flags(
    cmd: &str,
    top_k_explicit: bool,
    dedup: bool,
    multihop: bool,
    multi_shard: bool,
) -> Vec<&'static str> {
    let mut ignored = Vec::new();
    match cmd {
        "query-pack" => {
            if top_k_explicit {
                ignored.push("--top-k");
            }
            if dedup {
                ignored.push("--dedup");
            }
            if multihop {
                ignored.push("--multihop");
            }
        }
        "pipe" => {
            if dedup {
                ignored.push("--dedup");
            }
            if multihop {
                ignored.push("--multihop");
            }
        }
        "bench" if multi_shard => {
            ignored.push("--profile");
        }
        _ => {}
    }
    ignored
}

fn research_cli(args: &[String]) -> Result<bool, String> {
    use babelea::{
        research::{
            ingest,
            ledger::{Action, Actor, Scope},
            parse_occ_id, ClaimRevision, EvidenceLedger, QueryOptions, ResearchIndex,
        },
        serve::JsonVal as J,
    };
    let cmd = args[0].as_str();
    let (start, allowed): (_, &[_]) = match cmd {
        "research-diff" => (1, &["--old", "--new", "--ledger", "--json"]),
        "research-ingest" => (3, &["--pack"]),
        "research-query" => (
            3,
            &[
                "--ledger", "--mode", "--budget", "--top-k", "--scope", "--swarm", "--ticket",
            ],
        ),
        "research-inspect-claim" => (2, &["--ledger", "--occ", "--scope", "--json"]),
        "research-compose" => (
            2,
            &[
                "--ledger",
                "--roots",
                "--aliases",
                "--confirmed-atoms",
                "--scopes",
                "--scope",
                "--json",
            ],
        ),
        "research-frontier" => (
            2,
            &[
                "--ledger",
                "--targets",
                "--requires",
                "--limit",
                "--scope",
                "--json",
            ],
        ),
        "research-witness" => (
            2,
            &[
                "--pack",
                "--occ",
                "--task",
                "--expected-head",
                "--subject-file",
                "--context-sha256",
                "--json",
                "--scope",
                "--action",
                "--require-review",
                "--actor",
                "--proposal",
                "--answers",
                "--subject-sha256",
                "--outcome",
                "--artifact-sha256",
                "--artifact",
                "--note",
                "--objection",
            ],
        ),
        "research-check" => (
            2,
            &[
                "--pack",
                "--occ",
                "--task",
                "--expected-head",
                "--subject-file",
                "--context-sha256",
                "--json",
                "--scope",
                "--actor",
                "--proposal",
                "--subject-sha256",
                "--plan-sha256",
                "--result-sha256",
                "--gate",
                "--artifact-file",
                "--outcome",
            ],
        ),
        _ => return Err("invalid research command".into()),
    };
    let literal = cmd == "research-query" && args.get(2).is_some_and(|q| q == "--");
    let mut cursor = start + usize::from(literal);
    if args.len() < cursor
        || (start > 1 && args[1].starts_with("--"))
        || (!literal && start == 3 && args[2].starts_with("--"))
    {
        return Err(format!("missing positional argument for {cmd}"));
    }
    let mut flags = BTreeMap::new();
    while cursor < args.len() {
        let key = args[cursor].as_str();
        if !allowed.contains(&key) {
            return Err(format!("unknown option {key}"));
        }
        cursor += 1;
        if matches!(key, "--gate" | "--require-review")
            || key == "--json"
                && (!matches!(cmd, "research-compose" | "research-frontier")
                    || args.get(cursor).is_none_or(|next| next.starts_with("--")))
        {
            if flags.insert(key, "").is_some() {
                return Err(format!("duplicate option {key}"));
            }
            continue;
        }
        let value = args
            .get(cursor)
            .filter(|v| !v.starts_with("--"))
            .ok_or_else(|| format!("missing value for {key}"))?;
        if flags.insert(key, value.as_str()).is_some() {
            return Err(format!("duplicate option {key}"));
        }
        cursor += 1;
    }
    if cmd == "research-diff" {
        let index = |flag: &str| {
            ResearchIndex::open(Path::new(&expand_tilde_path(
                flags.get(flag).ok_or_else(|| format!("missing {flag}"))?,
            )))
        };
        let old = index("--old")?;
        let new = index("--new")?;
        let ledger = flags
            .get("--ledger")
            .map(|p| EvidenceLedger::open(Path::new(&expand_tilde_path(p))))
            .transpose()?
            .unwrap_or_default();
        println!(
            "{}",
            babelea::research::research_diff(&old, &new, &ledger).to_json_string()
        );
        return Ok(true);
    }
    let first = expand_tilde_path(&args[1]);
    let path = Path::new(&first);
    let value = |key: &str| flags.get(key).copied().unwrap_or("");
    let ledger_path = flags
        .get("--ledger")
        .map(|p| std::path::PathBuf::from(expand_tilde_path(p)))
        .unwrap_or_else(|| path.with_extension("jsonl"));
    let ids = |s: &str| {
        s.split(',')
            .map(|v| parse_occ_id(v.trim()).ok_or("invalid or missing occurrence ID"))
            .collect::<Result<Vec<_>, _>>()
    };
    let list = |s: &str| -> Result<J, String> {
        if s.starts_with('[') {
            return parse_json(s);
        }
        Ok(J::Arr(
            ids(s)?.into_iter().map(|n| J::Str(n.to_string())).collect(),
        ))
    };
    let scope: Scope = value("--scope").parse()?;
    match cmd {
        "research-ingest" => {
            let idx = ingest(
                path,
                Path::new(&expand_tilde_path(&args[2])),
                flags.get("--pack").copied().unwrap_or("research"),
                &O200kTokenizer::new(),
            )?;
            println!(
                "{} documents, {} occurrences",
                idx.docs.len(),
                idx.cold.families.len()
            );
        }
        "research-query" => {
            let idx = ResearchIndex::open(path)?;
            let ledger = EvidenceLedger::open(&ledger_path)?;
            let mut options = QueryOptions::default();
            if let Some(v) = flags.get("--mode") {
                options.mode = v.parse()?
            }
            if let Some(v) = flags.get("--budget") {
                options.budget_tokens = v.parse().map_err(|_| "invalid --budget")?
            }
            if let Some(v) = flags.get("--top-k") {
                options.top_k = v.parse().map_err(|_| "invalid --top-k")?
            }
            let hints = SwarmFlags {
                path: flags.get("--swarm").copied(),
                ticket: flags.get("--ticket").copied(),
            }
            .try_load()?;
            // No unmeasured newline after the packed string.
            print!(
                "{}",
                babelea::research_query(
                    &idx.view(&ledger, scope),
                    &args[2 + usize::from(literal)],
                    options,
                    &O200kTokenizer::new(),
                    hints.as_ref(),
                )
            );
        }
        "research-witness" | "research-check" => {
            let check = cmd == "research-check";
            let expected_head = flags
                .get("--expected-head")
                .map(|raw| {
                    babelea::crypto::hex_decode_32(raw).map_err(|_| "invalid --expected-head")
                })
                .transpose()?;
            let task = flags.contains_key("--task");
            let revision = match (flags.get("--task"), flags.get("--occ")) {
                (Some(slug), None) => ClaimRevision::task(slug, scope)?,
                (None, Some(raw)) => ClaimRevision::scoped(ids(raw)?, scope)?,
                _ => return Err("supply exactly one of --task or --occ".into()),
            };
            let gate = flags.contains_key("--gate");
            if gate
                && flags.keys().any(|k| {
                    matches!(
                        *k,
                        "--actor"
                            | "--proposal"
                            | "--outcome"
                            | "--result-sha256"
                            | "--artifact-file"
                    )
                })
            {
                return Err("receipt options are invalid with --gate".into());
            }
            let actor: Actor = match flags.get("--actor") {
                Some(raw) => raw.parse()?,
                None if check => "host:runner:verifier".parse()?,
                None => std::env::var("BABELEA_RESEARCH_ACTOR")
                    .ok()
                    .map(|s| s.parse())
                    .transpose()?
                    .unwrap_or_else(Actor::anonymous),
            };
            let mut event = BTreeMap::new();
            let kind = if check {
                "check"
            } else {
                flags.get("--action").copied().unwrap_or("report")
            };
            event.insert("kind".into(), J::Str(kind.into()));
            for (&key, &raw) in &flags {
                let (name, v) = match key {
                    "--pack" | "--occ" | "--task" | "--actor" | "--scope" | "--action"
                    | "--expected-head" | "--gate" | "--json" => continue,
                    "--require-review" => ("require_review".into(), J::Bool(true)),
                    "--answers" => ("answers".to_owned(), list(raw)?),
                    "--artifact" => ("artifact_sha256".into(), J::Str(raw.into())),
                    "--artifact-file" | "--subject-file" => {
                        use std::io::Read;
                        let mut f = std::fs::File::open(expand_tilde_path(raw))
                            .map_err(|e| e.to_string())?;
                        let mut sha = babelea::crypto::Hasher256::new();
                        let mut buf = [0; 65536];
                        loop {
                            let n = f.read(&mut buf).map_err(|e| e.to_string())?;
                            if n == 0 {
                                break;
                            }
                            sha.update(&buf[..n]);
                        }
                        (
                            if key == "--subject-file" {
                                "subject_sha256"
                            } else {
                                "result_sha256"
                            }
                            .into(),
                            J::Str(babelea::crypto::hex_encode_32(&sha.finalize())),
                        )
                    }
                    _ => (key[2..].replace('-', "_"), J::Str(raw.into())),
                };
                if event.insert(name, v).is_some() {
                    return Err("duplicate event field".into());
                }
            }
            let pack = flags
                .get("--pack")
                .map(|v| std::path::PathBuf::from(expand_tilde_path(v)))
                .unwrap_or_else(|| path.with_extension("bpack"));
            let index = if flags.contains_key("--pack")
                || !task
                    && (check
                        || kind == "propose"
                        || pack.try_exists().map_err(|e| e.to_string())?)
            {
                Some(ResearchIndex::open(&pack)?)
            } else {
                None
            };
            // Explicit packs are validated above. Task identities never
            // denote graph occurrences, even when a pack is bound.
            let index = index.filter(|_| !task);
            if index
                .as_ref()
                .is_some_and(|idx| revision.occ_ids.iter().any(|&id| idx.lookup(id).is_none()))
            {
                return Err("unknown occurrence".into());
            }
            if gate {
                let digest = |key: &str| {
                    event
                        .get(key)
                        .map(|v| {
                            babelea::crypto::hex_decode_32(v.as_str().unwrap_or(""))
                                .map_err(|_| format!("invalid {key}"))
                        })
                        .transpose()
                };
                let ledger = EvidenceLedger::open(path)?;
                if expected_head.is_some_and(|head| head != ledger.head()) {
                    return Err("stale ledger snapshot".into());
                }
                let context = digest("context_sha256")?;
                let subject = digest("subject_sha256")?;
                let plan = digest("plan_sha256")?;
                let verdict = if let Some(idx) = index {
                    idx.view(&ledger, revision.scope.clone())
                        .gate(&revision, context, subject, plan)
                } else {
                    ledger.gate(
                        &revision,
                        context.or(ledger.state(&revision).subject_sha256),
                        subject,
                        plan,
                    )
                };
                println!("{}", verdict.to_json_string());
                return Ok(verdict.get("ok") == Some(&J::Bool(true)));
            }
            let action = match &index {
                Some(idx) => idx.parse_action(&revision, J::Obj(event), check)?,
                None if task => Action::parse_task(J::Obj(event), check)?,
                None => Action::parse(&J::Obj(event), false)?,
            };
            let mut ledger = EvidenceLedger::default();
            let event =
                ledger.append_action(path, revision.clone(), actor, action, expected_head)?;
            let J::Obj(mut saved) = event.json() else {
                unreachable!()
            };
            let state = match index {
                Some(idx) => idx
                    .view(&ledger, revision.scope.clone())
                    .inspect_state(&revision),
                None => ledger.state_json(&revision),
            };
            saved.insert("state".into(), state);
            println!("{}", J::Obj(saved).to_json_string());
        }
        _ => {
            let idx = ResearchIndex::open(path)?;
            let ledger = EvidenceLedger::open(&ledger_path)?;
            if cmd == "research-inspect-claim" {
                println!(
                    "{}",
                    idx.view(&ledger, scope)
                        .inspect_revision(&ids(value("--occ"))?)?
                        .to_json_string()
                );
                return Ok(true);
            }
            let mut input = BTreeMap::new();
            use std::io::IsTerminal;
            let stdin = !std::io::stdin().is_terminal()
                && flags.keys().all(|k| matches!(*k, "--ledger" | "--scope"));
            if flags.contains_key("--json") || stdin {
                use std::io::Read;
                let mut data = value("--json").to_owned();
                if stdin || data == "-" {
                    data.clear();
                    std::io::stdin()
                        .take(4_194_305)
                        .read_to_string(&mut data)
                        .map_err(|e| e.to_string())?;
                    if data.len() > 4_194_304 {
                        return Err("research request too large".into());
                    }
                }
                if !data.trim().is_empty() {
                    let J::Obj(fields) = parse_json(&data)? else {
                        return Err("expected JSON request object".into());
                    };
                    input = fields;
                }
            }
            for (&key, &raw) in &flags {
                let v = match key {
                    "--ledger" | "--json" | "--scope" => continue,
                    "--targets" | "--roots" => list(raw)?,
                    _ => parse_json(raw)?,
                };
                if input.insert(key[2..].replace('-', "_"), v).is_some() {
                    return Err("duplicate request field".into());
                }
            }
            let scope = match input.remove("scope") {
                Some(_) if flags.contains_key("--scope") => return Err("duplicate scope".into()),
                Some(v) => Scope::parse(Some(&v))?,
                None => scope,
            };
            let view = idx.view(&ledger, scope);
            if input
                .remove("snapshot")
                .is_some_and(|s| s != view.snapshot())
            {
                return Err("stale research snapshot".into());
            }
            let result = if cmd == "research-compose" {
                view.compose(&J::Obj(input))?
            } else {
                view.frontier(&J::Obj(input))?
            };
            println!("{}", result.to_json_string());
        }
    }
    Ok(true)
}

fn open_snapshot(path: &str) -> Bpack {
    let p = Path::new(path);
    let open = || {
        if !OverlayEngine::has_overlay(p)? {
            return Bpack::open_verified(p);
        }
        if Bpack::open(p)?.verify_tokenizer(&NaiveTokenizer) {
            OverlayEngine::open_snapshot(p, &NaiveTokenizer)
        } else {
            OverlayEngine::open_snapshot(p, &O200kTokenizer::new())
        }
    };
    open().unwrap_or_else(|e| {
        eprintln!("cannot open {path}: {e}");
        std::process::exit(1)
    })
}

fn today_arg(value: &str) -> String {
    if value.len() != 10 || babelea::normalize::parse_iso_day(value).is_none() {
        eprintln!("invalid --today date '{value}' (expected YYYY-MM-DD)");
        std::process::exit(2)
    }
    value.to_owned()
}

fn swarm_error(error: impl std::fmt::Display) -> ! {
    eprintln!("swarm: {error}");
    std::process::exit(1)
}

fn swarm_cli(args: &[String]) -> Result<(), String> {
    use std::io::Read;
    let path = expand_tilde_path(require_positional(args, 1));
    let input = match &args[2..] {
        [] => "-",
        [flag, value] if flag == "--json" => value.as_str(),
        _ => usage(),
    };
    let mut buf = String::new();
    let limit = babelea::swarm::MAX_BYTES;
    let input = if input == "-" {
        std::io::stdin()
            .take(limit as u64 + 1)
            .read_to_string(&mut buf)
            .map_err(|e| e.to_string())?;
        &buf
    } else {
        input
    };
    if input.len() > limit {
        return Err("swarm request too large".into());
    }
    let result = babelea::swarm_request(Path::new(&path), parse_json(input)?, |raw, _| {
        Ok(expand_tilde_path(raw).into())
    })?;
    println!("{}", result.to_json_string());
    Ok(())
}

#[derive(Default)]
struct SwarmFlags<'a> {
    path: Option<&'a str>,
    ticket: Option<&'a str>,
}
impl<'a> SwarmFlags<'a> {
    fn read(&mut self, args: &'a [String], i: usize) {
        let slot = if args[i] == "--swarm" {
            &mut self.path
        } else {
            &mut self.ticket
        };
        if slot.replace(require_flag_value(args, i)).is_some() {
            usage()
        }
    }
    fn load(self) -> Option<Hints> {
        self.try_load().unwrap_or_else(|e| swarm_error(e))
    }
    fn try_load(self) -> Result<Option<Hints>, String> {
        match (self.path, self.ticket) {
            (None, None) => Ok(None),
            (Some(path), Some(ticket)) => {
                Hints::load(Path::new(&expand_tilde_path(path)), ticket).map(Some)
            }
            _ => Err("--swarm and --ticket must be supplied together".into()),
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!(
            "babelea {} (bpack=v2, btomb=v2, bmanifest=v3, bmem=v3, ledger=v3)",
            env!("CARGO_PKG_VERSION")
        );
        return;
    }
    if matches!(args[0].as_str(), "-h" | "--help" | "help")
        || args[1..].iter().any(|a| a == "-h" || a == "--help")
    {
        println!("{USAGE_TEXT}");
        return;
    }
    match args[0].as_str() {
        "swarm" => swarm_cli(&args).unwrap_or_else(|e| swarm_error(e)),
        "research-ingest"
        | "research-query"
        | "research-witness"
        | "research-check"
        | "research-diff"
        | "research-inspect-claim"
        | "research-compose"
        | "research-frontier" => match research_cli(&args) {
            Ok(true) => {}
            Ok(false) => std::process::exit(1),
            Err(e) => {
                if args[0] == "research-check" && args.iter().any(|a| a == "--gate") {
                    use babelea::serve::JsonVal as J;
                    let verdict = J::Obj(BTreeMap::from([
                        ("ok".into(), J::Bool(false)),
                        ("proposal".into(), J::Null),
                        ("reviewed".into(), J::Bool(false)),
                        ("formal".into(), J::Bool(false)),
                        ("reproduced".into(), J::Bool(false)),
                        ("spec_audited".into(), J::Bool(false)),
                        ("stale_context".into(), J::Bool(true)),
                        ("reason".into(), J::Str(e.clone())),
                    ]));
                    println!("{}", verdict.to_json_string());
                }
                eprintln!("{}: {e}", args[0]);
                std::process::exit(1);
            }
        },
        "init" => {
            if args.len() != 2 {
                usage();
            }
            let expanded = expand_tilde_path(require_positional(&args, 1));
            let out_path = Path::new(&expanded);
            let created = match O200kTokenizer::try_new() {
                Some(tok) => OverlayEngine::ensure_bpack_exists(out_path, &tok),
                None => OverlayEngine::ensure_bpack_exists(out_path, &NaiveTokenizer),
            }
            .unwrap_or_else(|e| {
                eprintln!("cannot initialize {expanded}: {e}");
                std::process::exit(1);
            });
            println!(
                "babelea init: {} ({})",
                expanded,
                if created { "created" } else { "already_exists" }
            );
        }
        "hook" => {
            if args.len() < 3 {
                usage();
            }
            let sub = require_positional(&args, 1);
            if !matches!(sub, "prefetch" | "ingest") {
                eprintln!(
                    "error: unknown hook subcommand '{sub}' (expected 'prefetch' or 'ingest')"
                );
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 2));
            let mut positional: Option<String> = None;
            let mut tomb: Option<String> = None;
            let mut wal: Option<String> = None;
            let mut mem_repo: Option<String> = None;
            let mut mounts: Vec<String> = Vec::new();
            let mut session: Option<String> = None;
            let mut pack_name = "agent".to_string();
            let mut budget = 256usize;
            let mut auto_compact: Option<usize> = None;
            let mut used_budget = false;
            let mut used_pack = false;
            let mut swarm = SwarmFlags::default();
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--swarm" | "--ticket" if sub == "prefetch" => {
                        swarm.read(&args, i);
                        i += 2;
                    }
                    "--tombstone" => {
                        tomb = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--wal" => {
                        wal = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--mem-repo" => {
                        mem_repo = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--mount" => {
                        mounts.push(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--session" => {
                        session = Some(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--pack" => {
                        pack_name = require_flag_value(&args, i).to_string();
                        used_pack = true;
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        used_budget = true;
                        i += 2;
                    }
                    "--sigma" => i += 1, // accepted for compatibility
                    "--auto-compact" => {
                        auto_compact = Some(
                            require_flag_value(&args, i)
                                .parse()
                                .unwrap_or_else(|_| usage()),
                        );
                        i += 2;
                    }
                    s if !s.starts_with('-') && positional.is_none() => {
                        positional = Some(s.to_string());
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let mismatched = hook_mismatched_flags(
                sub,
                !mounts.is_empty(),
                used_budget,
                used_pack,
                auto_compact.is_some(),
            );
            if !mismatched.is_empty() {
                eprintln!(
                    "warning: 'hook {sub}' ignores unsupported flags: {}",
                    mismatched.join(", ")
                );
            }
            let hints = swarm.load();
            match sub {
                "prefetch" => match O200kTokenizer::try_new() {
                    Some(tok) => run_hook_prefetch(
                        &tok,
                        &pack_path,
                        positional.as_deref(),
                        tomb.as_deref(),
                        wal.as_deref(),
                        mem_repo.as_deref(),
                        &mounts,
                        session.as_deref(),
                        budget,
                        hints.as_ref(),
                    ),
                    None => run_hook_prefetch(
                        &NaiveTokenizer,
                        &pack_path,
                        positional.as_deref(),
                        tomb.as_deref(),
                        wal.as_deref(),
                        mem_repo.as_deref(),
                        &mounts,
                        session.as_deref(),
                        budget,
                        hints.as_ref(),
                    ),
                },
                "ingest" => match O200kTokenizer::try_new() {
                    Some(tok) => run_hook_ingest(
                        &tok,
                        &pack_path,
                        positional.as_deref(),
                        tomb.as_deref(),
                        wal.as_deref(),
                        mem_repo.as_deref(),
                        session.as_deref(),
                        &pack_name,
                        auto_compact,
                    ),
                    None => run_hook_ingest(
                        &NaiveTokenizer,
                        &pack_path,
                        positional.as_deref(),
                        tomb.as_deref(),
                        wal.as_deref(),
                        mem_repo.as_deref(),
                        session.as_deref(),
                        &pack_name,
                        auto_compact,
                    ),
                },
                _ => usage(),
            }
        }
        "inspect" => {
            if args.len() != 2 {
                usage();
            }
            inspect_pack(&expand_tilde_path(require_positional(&args, 1)));
        }
        "export" => {
            if args.len() < 3 {
                usage();
            }
            let input_path = expand_tilde_path(require_positional(&args, 1));
            let out_path = expand_tilde_path(require_positional(&args, 2));
            let mut default_pack = input_path.clone();
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--pack" {
                    default_pack = require_flag_value(&args, i).to_string();
                    i += 2;
                } else {
                    usage();
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => export_pack(&tok, &input_path, &out_path, &default_pack, ""),
                None => {
                    eprintln!("warning: o200k_base failed to load; falling back to NaiveTokenizer");
                    export_pack(
                        &NaiveTokenizer,
                        &input_path,
                        &out_path,
                        &default_pack,
                        " (fallback)",
                    );
                }
            }
        }
        "query-pack" => {
            if args.len() < 3 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let qi = if args[2] == "--" { 3 } else { 2 };
            let query = args
                .get(qi)
                .filter(|q| !q.is_empty() && (qi == 3 || !q.starts_with("--")))
                .unwrap_or_else(|| usage())
                .clone();
            let mut top_k = 32usize;
            let mut top_k_explicit = false;
            let mut budget = 500usize;
            let mut facet: Option<String> = None;
            let mut tomb: Option<String> = None;
            let mut dedup = false;
            let mut multihop = false;
            let mut reason = false;
            let mut profile: Option<String> = None;
            let mut show_pack = false;
            let mut swarm = SwarmFlags::default();
            let mut i = qi + 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--swarm" | "--ticket" => {
                        swarm.read(&args, i);
                        i += 2;
                    }
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        top_k_explicit = true;
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--facet" => {
                        facet = Some(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--tombstone" => {
                        tomb = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--dedup" => {
                        dedup = true;
                        i += 1;
                    }
                    "--multihop" => {
                        multihop = true;
                        i += 1;
                    }
                    "--reason" => {
                        reason = true;
                        i += 1;
                    }
                    "--profile" => {
                        profile = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--show-pack" => {
                        show_pack = true;
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let hints = swarm.load();
            if profile.is_some() && hints.is_some() {
                swarm_error("tuning profiles cannot apply swarm hints")
            }
            if profile.is_some() {
                let ignored =
                    ignored_profile_flags("query-pack", top_k_explicit, dedup, multihop, false);
                if !ignored.is_empty() {
                    eprintln!(
                        "warning: query-pack with --profile ignores: {}",
                        ignored.join(", ")
                    );
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => query_pack(
                    &tok,
                    &pack_path,
                    &query,
                    top_k,
                    budget,
                    facet.as_deref(),
                    tomb.as_deref(),
                    dedup,
                    multihop,
                    reason,
                    profile.as_deref(),
                    show_pack,
                    "",
                    hints.as_ref(),
                ),
                None => {
                    eprintln!("warning: o200k_base failed to load; falling back to NaiveTokenizer");
                    query_pack(
                        &NaiveTokenizer,
                        &pack_path,
                        &query,
                        top_k,
                        budget,
                        facet.as_deref(),
                        tomb.as_deref(),
                        dedup,
                        multihop,
                        reason,
                        profile.as_deref(),
                        show_pack,
                        " (fallback)",
                        hints.as_ref(),
                    );
                }
            }
        }
        "eval-smoke" => {
            if args.len() < 3 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let cases_path = expand_tilde_path(require_positional(&args, 2));
            let mut peer_mounts: Vec<String> = Vec::new();
            let mut budget_tokens: usize = 256;
            let mut top_k: usize = 24;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--mount" => {
                        peer_mounts.push(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--budget" => {
                        budget_tokens = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => eval_smoke_pack(
                    &tok,
                    &pack_path,
                    &cases_path,
                    &peer_mounts,
                    budget_tokens,
                    top_k,
                ),
                None => eval_smoke_pack(
                    &NaiveTokenizer,
                    &pack_path,
                    &cases_path,
                    &peer_mounts,
                    budget_tokens,
                    top_k,
                ),
            }
        }
        "serve" => {
            if args.len() < 2 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let mut actor = None;
            let mut tomb: Option<String> = None;
            let mut wal: Option<String> = None;
            let mut auto_compact: Option<usize> = None;
            let mut mem_repo: Option<String> = None;
            let mut peer_mounts: Vec<String> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--actor" if actor.is_none() => {
                        actor = Some(require_flag_value(&args, i).to_owned());
                        i += 2;
                    }
                    "--tombstone" => {
                        tomb = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--wal" => {
                        wal = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--sigma" => i += 1, // accepted for compatibility
                    "--auto-compact" => {
                        auto_compact = Some(
                            require_flag_value(&args, i)
                                .parse()
                                .unwrap_or_else(|_| usage()),
                        );
                        i += 2;
                    }
                    "--mem-repo" => {
                        mem_repo = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--mount" => {
                        peer_mounts.push(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--no-phonetic" => {
                        babelea::reasoning::set_runtime_phonetic_disabled(true);
                        i += 1;
                    }
                    "--phonetic-weight" => {
                        let w: f64 = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        babelea::reasoning::set_runtime_phonetic_weight(w);
                        i += 2;
                    }
                    "--stigmergy-max-waves" => {
                        let n: usize = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        babelea::reasoning::set_runtime_stigmergy_max_waves_cap(n);
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            let actor = actor
                .or_else(|| std::env::var("BABELEA_RESEARCH_ACTOR").ok())
                .map(|raw| raw.parse())
                .transpose()
                .unwrap_or_else(|e| {
                    eprintln!("invalid research actor: {e}");
                    std::process::exit(1)
                });
            match O200kTokenizer::try_new() {
                Some(tok) => serve_pack(
                    actor,
                    &tok,
                    &pack_path,
                    tomb.as_deref(),
                    wal.as_deref(),
                    auto_compact,
                    mem_repo.as_deref(),
                    &peer_mounts,
                ),
                None => {
                    eprintln!("warning: o200k_base failed to load; falling back to NaiveTokenizer");
                    serve_pack(
                        actor,
                        &NaiveTokenizer,
                        &pack_path,
                        tomb.as_deref(),
                        wal.as_deref(),
                        auto_compact,
                        mem_repo.as_deref(),
                        &peer_mounts,
                    );
                }
            }
        }
        "pipe" => {
            if args.len() < 2 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let mut budget = 500usize;
            let mut top_k = 32usize;
            let mut bsrc: Option<String> = None;
            let mut gate = false;
            let mut dedup = false;
            let mut multihop = false;
            let mut reason = false;
            let mut emit_slots = false;
            let mut profile: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--bsrc" => {
                        bsrc = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--gate" => {
                        gate = true;
                        i += 1;
                    }
                    "--dedup" => {
                        dedup = true;
                        i += 1;
                    }
                    "--multihop" => {
                        multihop = true;
                        i += 1;
                    }
                    "--reason" => {
                        reason = true;
                        i += 1;
                    }
                    "--emit-slots" => {
                        emit_slots = true;
                        i += 1;
                    }
                    "--profile" => {
                        profile = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            if profile.is_some() {
                let ignored = ignored_profile_flags("pipe", false, dedup, multihop, false);
                if !ignored.is_empty() {
                    eprintln!(
                        "warning: pipe with --profile ignores: {}",
                        ignored.join(", ")
                    );
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => pipe_pack(
                    &tok,
                    &pack_path,
                    budget,
                    top_k,
                    bsrc.as_deref(),
                    gate,
                    dedup,
                    multihop,
                    reason,
                    emit_slots,
                    profile.as_deref(),
                ),
                None => pipe_pack(
                    &NaiveTokenizer,
                    &pack_path,
                    budget,
                    top_k,
                    bsrc.as_deref(),
                    gate,
                    dedup,
                    multihop,
                    reason,
                    emit_slots,
                    profile.as_deref(),
                ),
            }
        }
        "sync" => {
            if args.len() < 3 {
                usage();
            }
            let dir_path = expand_tilde_path(require_positional(&args, 1));
            let pack_path = expand_tilde_path(require_positional(&args, 2));
            let mut manifest = format!("{pack_path}.bsync");
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--manifest" {
                    manifest = expand_tilde_path(require_flag_value(&args, i));
                    i += 2;
                } else {
                    usage();
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => sync_dir(&tok, &dir_path, &pack_path, &manifest),
                None => sync_dir(&NaiveTokenizer, &dir_path, &pack_path, &manifest),
            }
        }
        "tune" => {
            if args.len() < 4 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let mut queries_path: Option<String> = None;
            let mut budget = 500usize;
            let mut rounds = 3usize;
            let mut out_path: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--queries" | "--qa" => {
                        queries_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--rounds" => {
                        rounds = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "-o" | "--out" => {
                        out_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            let Some(qp) = queries_path else {
                usage();
            };
            match O200kTokenizer::try_new() {
                Some(tok) => {
                    run_tune_cmd(&tok, &pack_path, &qp, budget, rounds, out_path.as_deref())
                }
                None => run_tune_cmd(
                    &NaiveTokenizer,
                    &pack_path,
                    &qp,
                    budget,
                    rounds,
                    out_path.as_deref(),
                ),
            }
        }
        "bench" => {
            let mut pack_paths: Vec<String> = Vec::new();
            let mut synthetic_facts: Option<usize> = None;
            let mut queries_path: Option<String> = None;
            let mut iters = 200usize;
            let mut budget = 500usize;
            let mut top_k = 32usize;
            let mut profile: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--synthetic" => {
                        synthetic_facts = Some(
                            require_flag_value(&args, i)
                                .parse()
                                .unwrap_or_else(|_| usage()),
                        );
                        i += 2;
                    }
                    "--queries" => {
                        queries_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--iters" => {
                        iters = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--profile" => {
                        profile = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    arg if !arg.starts_with('-') => {
                        pack_paths.push(expand_tilde_path(arg));
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => run_bench_cmd(
                    &tok,
                    &pack_paths,
                    synthetic_facts,
                    queries_path.as_deref(),
                    iters,
                    budget,
                    top_k,
                    profile.as_deref(),
                ),
                None => run_bench_cmd(
                    &NaiveTokenizer,
                    &pack_paths,
                    synthetic_facts,
                    queries_path.as_deref(),
                    iters,
                    budget,
                    top_k,
                    profile.as_deref(),
                ),
            }
        }
        "mem-ingest" => {
            if args.len() < 2 {
                usage();
            }
            let repo_dir = expand_tilde_path(require_positional(&args, 1));
            let mut raw_arg: Option<String> = None;
            let mut opts = IngestOptions {
                today_iso: canonical_iso_date(today()),
                ..IngestOptions::default()
            };
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--today" => {
                        opts.today_iso = today_arg(require_flag_value(&args, i));
                        i += 2;
                    }
                    "--subject" => {
                        opts.subject_override = Some(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--core" => {
                        opts.force_core = true;
                        i += 1;
                    }
                    "--pin" => {
                        opts.pin = true;
                        i += 1;
                    }
                    arg if !arg.starts_with('-') && raw_arg.is_none() => {
                        raw_arg = Some(arg.to_string());
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let raw_text = match raw_arg {
                Some(a) => {
                    let expanded = expand_tilde_path(&a);
                    if Path::new(&expanded).is_file() {
                        std::fs::read_to_string(&expanded).unwrap_or_else(|e| {
                            eprintln!("cannot read {expanded}: {e}");
                            std::process::exit(1);
                        })
                    } else {
                        a
                    }
                }
                None => read_stdin_text().unwrap_or_else(|e| {
                    eprintln!("mem-ingest: {e}");
                    std::process::exit(1)
                }),
            };
            let rep = ingest_raw_text_to_repo(Path::new(&repo_dir), &raw_text, &opts)
                .unwrap_or_else(|e| {
                    eprintln!("mem-ingest error: {e}");
                    std::process::exit(1);
                });
            println!(
                "mem-ingest complete: created={} updated={} superseded={} total_active={}",
                rep.created_ids.len(),
                rep.updated_ids.len(),
                rep.superseded_ids.len(),
                rep.total_active
            );
        }
        "mem-decay" => {
            if args.len() < 2 {
                usage();
            }
            let repo_dir = expand_tilde_path(require_positional(&args, 1));
            let mut today_iso = canonical_iso_date(today());
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--today" {
                    today_iso = today_arg(require_flag_value(&args, i));
                    i += 2;
                } else {
                    usage();
                }
            }
            let repo_p = Path::new(&repo_dir);
            let (updated, archived) =
                apply_deterministic_decay(repo_p, &today_iso).unwrap_or_else(|e| {
                    eprintln!("mem-decay error: {e}");
                    std::process::exit(1);
                });
            let active = refresh_repository_index_after_decay(repo_p, updated, archived)
                .unwrap_or_else(|e| {
                    eprintln!("mem-decay error: {e}");
                    std::process::exit(1);
                });
            println!(
                "mem-decay complete: updated={updated} archived={archived} total_active={active}"
            );
        }
        "mem-index" => {
            if args.len() != 2 {
                usage();
            }
            let repo_dir = expand_tilde_path(require_positional(&args, 1));
            let count = build_repository_index(Path::new(&repo_dir)).unwrap_or_else(|e| {
                eprintln!("mem-index error: {e}");
                std::process::exit(1);
            });
            println!("mem-index complete: active_entries={count}");
        }
        "diff" => {
            if args.len() != 3 {
                usage();
            }
            let old_p = expand_tilde_path(require_positional(&args, 1));
            let new_p = expand_tilde_path(require_positional(&args, 2));
            let old_bp = open_snapshot(&old_p);
            let new_bp = open_snapshot(&new_p);
            let rep = match O200kTokenizer::try_new() {
                Some(tok) => babelea::federated::epistemic_diff::diff_bpacks_with_tokenizer(
                    &old_bp, None, &new_bp, None, &tok,
                ),
                None => babelea::federated::epistemic_diff::diff_bpacks_with_tokenizer(
                    &old_bp,
                    None,
                    &new_bp,
                    None,
                    &NaiveTokenizer,
                ),
            };
            println!(
                "babelea diff: added={} retracted={} shifts={} promotions={} contradictions={} bpe_decodes={}",
                rep.added_facts.len(),
                rep.retracted_facts.len(),
                rep.value_and_temporal_shifts.len(),
                rep.trust_promotions.len(),
                rep.contradiction_candidates.len(),
                rep.stats.bpe_decodes_performed
            );
            for s in &rep.value_and_temporal_shifts {
                println!(
                    "  [shift {:?}] {} -> {}",
                    s.shift_kind,
                    s.old_text.as_deref().unwrap_or("<undecoded>"),
                    s.new_text.as_deref().unwrap_or("<undecoded>")
                );
            }
            for a in &rep.added_facts {
                println!(
                    "  [+] {}",
                    a.decoded_text.as_deref().unwrap_or("<undecoded>")
                );
            }
            for r in &rep.retracted_facts {
                println!(
                    "  [- {:?}] {}",
                    r.reason,
                    r.decoded_text.as_deref().unwrap_or("<undecoded>")
                );
            }
        }
        "merge" => {
            if args.len() != 5 {
                usage();
            }
            let base_p = expand_tilde_path(require_positional(&args, 1));
            let ours_p = expand_tilde_path(require_positional(&args, 2));
            let theirs_p = expand_tilde_path(require_positional(&args, 3));
            let out_p = expand_tilde_path(require_positional(&args, 4));
            use babelea::federated::epistemic_merge::EpistemicBranchInput;
            let base_bp = open_snapshot(&base_p);
            let ours_bp = open_snapshot(&ours_p);
            let theirs_bp = open_snapshot(&theirs_p);
            let base_in = EpistemicBranchInput::new(&base_bp);
            let ours_in = EpistemicBranchInput::new(&ours_bp);
            let theirs_in = EpistemicBranchInput::new(&theirs_bp);
            let res = match O200kTokenizer::try_new() {
                Some(tok) => {
                    babelea::federated::epistemic_merge::three_way_merge_epistemic_with_tokenizer(
                        base_in,
                        ours_in,
                        theirs_in,
                        Some(&tok),
                        &BuildOptions::default(),
                    )
                }
                None => babelea::federated::epistemic_merge::three_way_merge_epistemic(
                    base_in,
                    ours_in,
                    theirs_in,
                    &BuildOptions::default(),
                ),
            }
            .unwrap_or_else(|e| {
                eprintln!("merge error: {e}");
                std::process::exit(1);
            });
            babelea::bpack::write_atomic_bytes(Path::new(&out_p), res.merged_bpack.as_bytes())
                .unwrap_or_else(|e| {
                    eprintln!("cannot write {out_p}: {e}");
                    std::process::exit(1);
                });
            println!(
                "babelea merge: facts={} conflicts={} promotions={} bpe_encodes=0 out={out_p}",
                res.merged_bpack.num_facts(),
                res.conflict_forks.len(),
                res.trust_promotions.len()
            );
        }
        "run" => {
            if args.len() < 3 {
                usage();
            }
            let path = expand_tilde_path(require_positional(&args, 1));
            let qi = if args[2] == "--" { 3 } else { 2 };
            let query = args
                .get(qi)
                .filter(|q| !q.is_empty() && (qi == 3 || !q.starts_with("--")))
                .unwrap_or_else(|| usage())
                .clone();
            let mut budget = 500usize;
            let mut show_pack = false;
            let mut i = qi + 1;
            while i < args.len() {
                if args[i] == "--budget" {
                    budget = require_flag_value(&args, i)
                        .parse()
                        .unwrap_or_else(|_| usage());
                    i += 2;
                } else if args[i] == "--show-pack" {
                    show_pack = true;
                    i += 1;
                } else {
                    usage();
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => run(&tok, &path, &query, budget, show_pack, ""),
                None => {
                    eprintln!("warning: o200k_base failed to load; falling back to NaiveTokenizer");
                    run(
                        &NaiveTokenizer,
                        &path,
                        &query,
                        budget,
                        show_pack,
                        " (fallback)",
                    );
                }
            }
        }
        _ => usage(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipe_jsonl_record_includes_query_and_optional_slots() {
        let rec = format_pipe_jsonl_record(
            "q1",
            "Where is the umbrella?",
            "Blue umbrella in stand.",
            6,
            1,
            false,
            "grounded",
            0.75,
            42,
            Some(&["Blue umbrella in stand.".to_string()]),
            None,
        );
        let parsed = parse_json(&rec).unwrap();
        assert_eq!(parsed.get("id").and_then(|v| v.as_str()), Some("q1"));
        assert_eq!(
            parsed.get("query").and_then(|v| v.as_str()),
            Some("Where is the umbrella?")
        );
        assert_eq!(
            parsed.get("pack").and_then(|v| v.as_str()),
            Some("Blue umbrella in stand.")
        );
        assert!(parsed.get("slots").is_some());
    }

    #[test]
    fn pipe_jsonl_record_clears_synthesized_on_passthrough() {
        let r = PackReasoningResult {
            abstain: false,
            abstain_reason: None,
            cross_script_phonetic_hits: 0,
            multihop_chains: Vec::new(),
            symbolic_candidates: Vec::new(),
            coordinated_pair: None,
            best_synthesis: Some("leaked synthesis".to_string()),
        };
        let rec = format_pipe_jsonl_record(
            "q2",
            "unmatched",
            "",
            0,
            0,
            true,
            "insufficient",
            0.0,
            10,
            None,
            Some(&r),
        );
        let parsed = parse_json(&rec).unwrap();
        assert_eq!(
            parsed.get("passthrough").and_then(|v| v.as_bool()),
            Some(true)
        );
        assert_eq!(parsed.get("abstain").and_then(|v| v.as_bool()), Some(false));
        assert_eq!(
            parsed.get("synthesized"),
            Some(&babelea::serve::JsonVal::Null)
        );
    }

    #[test]
    fn validate_positional_arg_rejects_flags_and_empty() {
        assert_eq!(validate_positional_arg("pack.bpack").unwrap(), "pack.bpack");
        assert!(validate_positional_arg("").is_err());
        assert!(validate_positional_arg("-").is_err());
        assert!(validate_positional_arg("--budget").is_err());
    }

    #[test]
    fn hook_mismatched_flags_detects_cross_subcommand_flags() {
        assert_eq!(
            hook_mismatched_flags("prefetch", true, true, true, true),
            vec!["--pack", "--auto-compact"]
        );
        assert_eq!(
            hook_mismatched_flags("ingest", true, true, true, true),
            vec!["--mount", "--budget"]
        );
        assert!(hook_mismatched_flags("prefetch", true, true, false, false).is_empty());
        assert!(hook_mismatched_flags("ingest", false, false, true, true).is_empty());
    }

    #[test]
    fn ignored_profile_flags_reports_overridden_options() {
        assert_eq!(
            ignored_profile_flags("query-pack", true, true, true, false),
            vec!["--top-k", "--dedup", "--multihop"]
        );
        assert_eq!(
            ignored_profile_flags("pipe", true, true, true, false),
            vec!["--dedup", "--multihop"]
        );
        assert_eq!(
            ignored_profile_flags("bench", false, false, false, true),
            vec!["--profile"]
        );
        assert!(ignored_profile_flags("bench", false, false, false, false).is_empty());
    }

    fn temp_test_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue76_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn hook_reads_only_bounded_regular_transcript_files() {
        let dir = temp_test_dir("bounded_hook");
        let read = |name: &str| read_transcript(dir.join(name).to_str().unwrap());
        let raw = r#"{"message":{"content":"permitted"}}"#;
        for name in ["log.json", "log.jsonl", "secret.txt"] {
            std::fs::write(dir.join(name), raw).unwrap();
        }
        assert_eq!(read("log.json").as_deref(), Some(raw));
        assert_eq!(read("log.jsonl").as_deref(), Some(raw));
        assert_eq!(read("secret.txt"), None);
        std::fs::create_dir(dir.join("dir.json")).unwrap();
        assert_eq!(read("dir.json"), None);
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(dir.join("log.json"), dir.join("link.json")).unwrap();
            assert_eq!(read("link.json"), None);
            std::fs::create_dir_all(dir.join("real/nested")).unwrap();
            std::fs::write(dir.join("real/nested/log.jsonl"), raw).unwrap();
            symlink(dir.join("real"), dir.join("alias")).unwrap();
            assert_eq!(read("real/nested/log.jsonl").as_deref(), Some(raw));
            assert_eq!(read("alias/nested/log.jsonl"), None);
            assert_eq!(read("alias/../log.json"), None);
            let transcript = dir.join("alias/nested/log.jsonl");
            let envelope = format!(r#"{{"transcript_path":"{}"}}"#, transcript.display());
            assert!(extract_hook_payload(&envelope).is_err());
        }
        std::fs::OpenOptions::new()
            .write(true)
            .open(dir.join("log.json"))
            .unwrap()
            .set_len(MAX_TRANSCRIPT_BYTES + 1)
            .unwrap();
        assert_eq!(read("log.json"), None);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn research_rejects_dangling_and_unknown_flags_before_open() {
        let run = |args: &[&str]| {
            research_cli(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap_err()
        };
        let basic = ["research-query", "nonexistent.bpack", "-274"];
        assert!(run(&[&basic[..], &["--budget"]].concat()).contains("missing value"));
        assert!(
            run(&[&basic[..], &["--budget", "--mode", "proof"]].concat()).contains("missing value")
        );
        assert!(run(&[&basic[..], &["--unknown"]].concat()).contains("unknown option"));
        assert!(run(&[
            "research-query",
            "nonexistent.bpack",
            "--",
            "--budget",
            "--mode"
        ])
        .contains("missing value"));
    }

    #[test]
    fn hook_ingest_persists_facts_and_turns_without_wal() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("hook_no_wal");
        let pack_p = dir.join("mem.bpack");
        let pack_str = pack_p.to_str().unwrap();

        run_hook_ingest_inner(
            &tok,
            pack_str,
            Some("Alice works at Acme Corp in Osaka."),
            None,
            None,
            None,
            Some("sess-1"),
            "agent",
            Some(100), // not reached; must still persist when --wal is omitted
        )
        .expect("hook ingest without --wal should succeed");

        let reopened = OverlayEngine::open_with_wal(&pack_p, None, None, &tok).unwrap();
        let (hits, _) = reopened.search(&tok, "Alice Acme Osaka", &[], None, 8);
        assert!(
            !hits.is_empty(),
            "fact ingested without --wal must be persisted in .bpack"
        );
        assert!(
            reopened.total_memory_turns() >= 1,
            "memory turn ingested without --wal must be persisted in .bmem"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hook_ingest_surfaces_write_errors() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("hook_err");
        let pack_p = dir.join("mem.bpack");
        let pack_str = pack_p.to_str().unwrap();
        // Passing a directory path as --wal causes WAL append to fail with IsADirectory.
        let bad_wal = dir.join("wal_is_dir");
        std::fs::create_dir_all(&bad_wal).unwrap();

        let res = run_hook_ingest_inner(
            &tok,
            pack_str,
            Some("Bob manages the Kyoto datacenter."),
            None,
            Some(bad_wal.to_str().unwrap()),
            None,
            Some("sess-err"),
            "agent",
            None,
        );
        assert!(
            res.is_err(),
            "hook ingest must surface WAL write errors instead of ignoring them"
        );

        // Passing a regular file as --mem-repo must also return Err.
        let bad_repo = dir.join("not_a_dir");
        std::fs::write(&bad_repo, "file").unwrap();
        let res_repo = run_hook_ingest_inner(
            &tok,
            pack_str,
            Some("Bob manages the Kyoto datacenter."),
            None,
            None,
            Some(bad_repo.to_str().unwrap()),
            Some("sess-err2"),
            "agent",
            None,
        );
        assert!(
            res_repo.is_err(),
            "hook ingest must surface mem-repo errors instead of ignoring them"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn polyglot_sync_reopens_qualified_coverage_and_matches_cold_after_rename_and_delete() {
        use babelea::serve::{parse_json, sigma_rpc::handle_sigma_rpc_method, JsonVal};
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("polyglot_sync");
        let root = dir.join("src");
        std::fs::create_dir_all(&root).unwrap();
        let source = root.join("猫 model.py");
        std::fs::write(
            &source,
            "class Store:\n    def load_item(self): pass\n    def refresh(self): self.load_item()",
        )
        .unwrap();
        std::fs::write(root.join("test_api.py"), "def test_read(): store.refresh()").unwrap();
        let sync = |name: &str| {
            let pack = dir.join(name);
            sync_dir_inner(
                &tok,
                root.to_str().unwrap(),
                pack.to_str().unwrap(),
                pack.with_extension("bsync").to_str().unwrap(),
            )
            .unwrap();
            pack
        };
        let pack = sync("live.bpack");
        {
            let mut engine = OverlayEngine::open(&pack, None).unwrap();
            let mut rpc = |method: &str, json: &str| {
                handle_sigma_rpc_method(&mut engine, &tok, method, &parse_json(json).unwrap())
                    .unwrap()
            };
            for name in [
                "猫 model.Store.load_item",
                "Store::load_item",
                "Store.load_item",
                "load_item",
            ] {
                let result = rpc("babelea_codex_locate", &format!(r#"{{"symbol":"{name}"}}"#));
                let rows = result.get("file_locations").unwrap().as_arr().unwrap();
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0].get("line"), Some(&JsonVal::UInt(2)));
            }
            let result = rpc(
                "babelea_what_if",
                r#"{"symbol":"Store.load_item","new_signature":"def load_item(self, key)"}"#,
            );
            assert_eq!(
                result.get("signature_breaking_change"),
                Some(&JsonVal::Bool(true))
            );
            assert!(
                result
                    .get("affected_symbols")
                    .unwrap()
                    .as_arr()
                    .unwrap()
                    .iter()
                    .any(|r| {
                        r.get("qualified").and_then(JsonVal::as_str) == Some("test_api::test_read")
                            && r.get("hop_distance") == Some(&JsonVal::UInt(2))
                    }),
                "{result:?}"
            );
        }
        let renamed = root.join("renamed.py");
        std::fs::rename(&source, &renamed).unwrap();
        for stage in ["moved.bpack", "deleted.bpack"] {
            if stage == "deleted.bpack" {
                std::fs::remove_file(&renamed).unwrap();
            }
            let live = std::fs::read(sync("live.bpack")).unwrap();
            let cold = std::fs::read(sync(stage)).unwrap();
            assert!(live == cold, "{stage}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sync_preserves_external_test_targets_without_duplicate_local_edges() {
        let facts = build_synced_file_raw_facts(
            "src/sample.rs",
            "fn local() {}\n#[test]\nfn exercise() { local(); external(); }",
            &std::collections::HashSet::from(["external".to_owned()]),
        );
        let has = |line: &str| facts.iter().any(|r| r.statement == line);
        assert!(has("sample::exercise covers sample::local."));
        assert!(!facts
            .iter()
            .any(|r| r.statement.starts_with("sample::exercise is located at ")));
        assert!(!has("exercise depends on local"));
        assert!(has("exercise depends on external"));
        assert!(has(
            "sample::exercise is defined in src/sample.rs at line 3 as a test."
        ));
    }

    #[test]
    fn sync_dir_preserves_aliases_and_title_on_incremental_update() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("sync_meta");
        let src_dir = dir.join("repo");
        std::fs::create_dir_all(src_dir.join("src")).unwrap();
        let file_p = src_dir.join("src/alpha.rs");
        std::fs::write(
            &file_p,
            "pub fn compute_total_price(x: usize) -> usize { x + 1 }
",
        )
        .unwrap();

        let pack_p = dir.join("repo.bpack");
        let manifest_p = dir.join("repo.bsync");

        sync_dir_inner(
            &tok,
            src_dir.to_str().unwrap(),
            pack_p.to_str().unwrap(),
            manifest_p.to_str().unwrap(),
        )
        .expect("initial sync should succeed");

        // Modify src/alpha.rs to trigger incremental refresh_file_raw_facts path.
        std::fs::write(
            &file_p,
            "pub fn compute_total_price(x: usize) -> usize { x + 1 }
             pub fn render_invoice_summary(y: usize) -> usize { compute_total_price(y) }
",
        )
        .unwrap();

        sync_dir_inner(
            &tok,
            src_dir.to_str().unwrap(),
            pack_p.to_str().unwrap(),
            manifest_p.to_str().unwrap(),
        )
        .expect("incremental sync should succeed");

        let bp = Bpack::open(&pack_p).unwrap();
        assert!(bp.num_facts() > 0);
        let mut saw_title = false;
        for d in 0..bp.num_facts() {
            if bp.fact_title(d).map(|t| t.replace('\\', "/")).as_deref() == Some("src/alpha.rs") {
                saw_title = true;
            }
        }
        assert!(
            saw_title,
            "incremental sync must preserve fact title for src/alpha.rs"
        );

        // Search using spaced alias tokens generated by atomize_rust ("render invoice summary")
        // which do not appear verbatim in the snake_case statement.
        let reopened = OverlayEngine::open_with_wal(&pack_p, None, None, &tok).unwrap();
        let (hits, _) = reopened.search(&tok, "render invoice summary", &[], None, 8);
        assert!(
            hits.iter().any(|h| reopened
                .hit_text(&tok, h)
                .contains("render_invoice_summary")),
            "incremental sync must preserve aliases so spaced alias queries match"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_stage_rolls_back_partial_publication_and_retires_only_removed_inputs() {
        use std::fs;
        let dir = temp_test_dir("sync_rollback");
        let pack = dir.join("store.bpack");
        let wal = pack.with_extension("bwal");
        let bitmap = pack.with_extension("btomb");
        let manifest = pack.with_extension("bsync");
        let retired = pack.with_extension("bmanifest");
        for path in [&pack, &manifest, &wal, &retired] {
            fs::write(path, b"original").unwrap();
        }
        for fail in [true, false] {
            let mut stage = SyncStage::new(&pack, false, None).unwrap();
            let staged_wal = stage.dir.join("store.bwal");
            fs::remove_file(stage.dir.join("store.bmanifest")).unwrap();
            for name in ["store.bpack", "store.btomb", "store.bwal"] {
                babelea::overlay::write_atomic_bytes(&stage.dir.join(name), b"new").unwrap();
            }
            let result = stage.publish(&pack, &manifest, || {
                babelea::overlay::write_atomic_bytes(&manifest, b"new")?;
                if fail {
                    // Lose the final staged output after the backups have been taken.
                    fs::remove_file(&staged_wal)?;
                }
                Ok(())
            });
            assert_eq!(result.is_err(), fail);
            for path in [&pack, &manifest, &wal] {
                assert_eq!(
                    fs::read(path).unwrap(),
                    if fail { &b"original"[..] } else { b"new" }
                );
            }
            assert_eq!(bitmap.exists(), !fail);
            assert_eq!(retired.exists(), fail);
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sync_dir_fails_on_unreadable_file_without_updating_manifest() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("sync_err");
        let src_dir = dir.join("repo");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::write(
            src_dir.join("ok.txt"),
            "Osaka is in Kansai.
",
        )
        .unwrap();

        let pack_p = dir.join("repo.bpack");
        let manifest_p = dir.join("repo.bsync");

        sync_dir_inner(
            &tok,
            src_dir.to_str().unwrap(),
            pack_p.to_str().unwrap(),
            manifest_p.to_str().unwrap(),
        )
        .expect("initial sync should succeed");
        let manifest_before = std::fs::read_to_string(&manifest_p).unwrap();

        // Add an invalid UTF-8 .txt file so fs::read in diff_directory succeeds
        // but fs::read_to_string in sync_dir_inner fails.
        std::fs::write(src_dir.join("bad.txt"), [0xffu8, 0xfe, 0xfd]).unwrap();

        let res = sync_dir_inner(
            &tok,
            src_dir.to_str().unwrap(),
            pack_p.to_str().unwrap(),
            manifest_p.to_str().unwrap(),
        );
        assert!(
            res.is_err(),
            "sync must return an error when a file cannot be read as UTF-8"
        );
        let manifest_after = std::fs::read_to_string(&manifest_p).unwrap();
        assert_eq!(
            manifest_before, manifest_after,
            "manifest must not be updated when sync fails"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
