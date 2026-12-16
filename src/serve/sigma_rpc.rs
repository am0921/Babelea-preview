//! Phase 9 (`#40`): Babelea Sigma JSON-RPC methods, `SigmaFeatureToggles`,
//! and optional `Babelea-Minidora` L3 `AssociativeCoprocessor` integration trait.
//!
//! Preserves 100% compatibility with the 16 existing MCP tools in `src/serve.rs`
//! and enforces strict bound-directory path confinement (including symlink rejection
//! on both explicit and default sidecar paths) plus atomic `.bproof` writes.

use super::bproof::{
    check_fact_bitemporal_window, hex_decode, hex_decode_32, hex_encode, hex_encode_32,
    lookup_engine_fact_span, verify_bproof_offline, BproofCertificate, BproofIssueParams,
    BproofSpanInput, BproofVerifyContext, BsrcMerkleTree, BPROOF_HEADER_BYTES, BPROOF_PAGE_SIZE,
    BPROOF_SPAN_BYTES, TRUST_TIER_L1_CORROBORATED, TRUST_TIER_L3_SOVEREIGN,
};
use super::{
    current_utc_day, normalize_for_compare, obj, parse_fact_id_val, parse_optional_day_arg,
    str_list, tool_schema, JsonVal, MAX_BUDGET_TOKENS, MAX_TOP_K,
};
use crate::bpack::{Bpack, BsrcStore, Tombstone};
use crate::code::what_if::{
    analyze_counterfactual_what_if_with_tokenizer, CounterfactualWorkspace, DecisionMemoryRecord,
    HypotheticalChange, SpecConstraintRecord, WhatIfConfig,
};
use crate::code::{atomize_rust, CodeFactOptions, Symbol};
use crate::fact::FactId;
use crate::federated::epistemic_diff::diff_bpacks_with_tokenizer;
use crate::ingest::biba_manifest::TrustTier as BibaTrustTier;
use crate::overlay::OverlayEngine;
use crate::reasoning::concept_csr::expand_cross_lingual_query_anchors;
use crate::reasoning::reason_over_pack;
use crate::repack::modal_packer::{classify_query_modality, QueryModality};
use crate::serialize::evidence_frame::{
    serialize_evidence_frame, EvidenceCandidate, EvidenceFrame, FrameStatus,
    TrustTier as FrameTrustTier,
};
use crate::serialize::subclaim_repair::{RepairMode, SubClaimRepair};
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

static EXPOSE_SIGMA_MCP_TOOLS: AtomicBool = AtomicBool::new(false);

/// Enable or disable exposing Sigma tools in MCP `tools/list` responses (`--sigma` / `BABELEA_SIGMA_MCP=1`).
pub fn set_expose_sigma_mcp_tools(enabled: bool) {
    EXPOSE_SIGMA_MCP_TOOLS.store(enabled, Ordering::Relaxed);
}

/// Whether MCP `tools/list` should advertise the Sigma tool schemas in addition to the 16 baseline tools.
pub fn expose_sigma_mcp_tools() -> bool {
    if EXPOSE_SIGMA_MCP_TOOLS.load(Ordering::Relaxed) {
        return true;
    }
    std::env::var("BABELEA_SIGMA_MCP")
        .ok()
        .and_then(|v| parse_env_bool(&v))
        .unwrap_or(false)
}

/// Reference L3-resident memory footprint (`7.55 MiB`) of `Babelea-Minidora`.
pub const MINIDORA_L3_FOOTPRINT_BYTES: usize = 7_916_748;

/// Default deterministic seed for `babelea_sigma_bench` when `seed` is omitted.
pub const DEFAULT_SIGMA_BENCH_SEED: u64 = 0x516A_2026;

/// Maximum batch size for `spans`, `fact_ids`, `revoked_fact_ids`, and `live_trust_tiers` in RPC calls.
pub const MAX_RPC_PROOF_BATCH: usize = 4096;

const BSRC_FILE_MAGIC: [u8; 8] = *b"BSRC\x00\x01\x00\x00";

// ---------------------------------------------------------------------------
// Optional Babelea-Minidora L3 AssociativeCoprocessor trait
// ---------------------------------------------------------------------------

/// One associative seed hint suggested by an attached [`AssociativeCoprocessor`].
#[derive(Clone, Debug, PartialEq)]
pub struct AssociativeSeedHint {
    pub surface: String,
    pub boost_weight: f64,
    pub surprise_score: f64,
}

/// Pluggable hook for an L3-resident associative memory coprocessor (such as
/// `Babelea-Minidora` 7.55 MiB zero-dependency associative memory) providing
/// sub-microsecond seed hints and surprise scoring without coupling core crates.
pub trait AssociativeCoprocessor: Send + Sync {
    /// Human-readable coprocessor identifier (e.g. `"null"` or `"babelea-minidora-l3"`).
    fn name(&self) -> &'static str;

    /// Whether an active associative memory instance is attached.
    fn is_attached(&self) -> bool;

    /// Resident memory footprint in bytes (`0` for [`NullCoprocessor`]).
    fn resident_bytes(&self) -> usize;

    /// Suggest up to `max_hints` associative anchor phrases for `query`.
    fn suggest_seeds(&self, query: &str, max_hints: usize) -> Vec<AssociativeSeedHint>;

    /// Compute an associative surprise score in `[0.0, 1.0]` for `span_text`.
    fn score_surprise(&self, span_text: &str) -> f64;

    /// Optional plastic feedback hook after an accepted retrieval turn.
    fn observe_feedback(&mut self, _query: &str, _accepted_spans: &[String]) {}
}

/// Zero-overhead default when no external `Babelea-Minidora` L3 coprocessor is attached.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NullCoprocessor;

impl AssociativeCoprocessor for NullCoprocessor {
    #[inline]
    fn name(&self) -> &'static str {
        "null"
    }

    #[inline]
    fn is_attached(&self) -> bool {
        false
    }

    #[inline]
    fn resident_bytes(&self) -> usize {
        0
    }

    #[inline]
    fn suggest_seeds(&self, _query: &str, _max_hints: usize) -> Vec<AssociativeSeedHint> {
        Vec::new()
    }

    #[inline]
    fn score_surprise(&self, _span_text: &str) -> f64 {
        0.0
    }
}

/// Deterministic in-memory L3 associative adapter modeling `Babelea-Minidora`
/// cue-to-seed associations and novelty/surprise scoring for embedded harnesses.
#[derive(Clone, Debug)]
pub struct L3AssociativeAdapter {
    associations: BTreeMap<String, Vec<AssociativeSeedHint>>,
    familiar_terms: BTreeMap<String, f64>,
    footprint_bytes: usize,
}

impl Default for L3AssociativeAdapter {
    fn default() -> Self {
        Self::new(MINIDORA_L3_FOOTPRINT_BYTES)
    }
}

impl L3AssociativeAdapter {
    pub fn new(footprint_bytes: usize) -> Self {
        Self {
            associations: BTreeMap::new(),
            familiar_terms: BTreeMap::new(),
            footprint_bytes,
        }
    }

    pub fn register_association(
        &mut self,
        cue: &str,
        seed_surface: &str,
        boost_weight: f64,
        surprise_score: f64,
    ) {
        let key = cue.trim().to_ascii_lowercase();
        if key.is_empty() || seed_surface.trim().is_empty() {
            return;
        }
        self.associations
            .entry(key)
            .or_default()
            .push(AssociativeSeedHint {
                surface: seed_surface.trim().to_string(),
                boost_weight: boost_weight.clamp(0.0, 16.0),
                surprise_score: surprise_score.clamp(0.0, 1.0),
            });
    }

    pub fn register_familiarity(&mut self, token: &str, familiarity: f64) {
        let key = token.trim().to_ascii_lowercase();
        if !key.is_empty() {
            self.familiar_terms
                .insert(key, familiarity.clamp(0.0, 1.0));
        }
    }
}

impl AssociativeCoprocessor for L3AssociativeAdapter {
    fn name(&self) -> &'static str {
        "babelea-minidora-l3"
    }

    fn is_attached(&self) -> bool {
        true
    }

    fn resident_bytes(&self) -> usize {
        self.footprint_bytes
    }

    fn suggest_seeds(&self, query: &str, max_hints: usize) -> Vec<AssociativeSeedHint> {
        if max_hints == 0 {
            return Vec::new();
        }
        let lowered = query.to_ascii_lowercase();
        let mut out = Vec::new();
        for (cue, hints) in &self.associations {
            if lowered.contains(cue.as_str()) {
                for h in hints {
                    if !out
                        .iter()
                        .any(|existing: &AssociativeSeedHint| existing.surface == h.surface)
                    {
                        out.push(h.clone());
                        if out.len() >= max_hints {
                            return out;
                        }
                    }
                }
            }
        }
        out
    }

    fn score_surprise(&self, span_text: &str) -> f64 {
        let mut total = 0usize;
        let mut novel_sum = 0.0f64;
        for word in span_text.split(|c: char| !c.is_alphanumeric()) {
            if word.len() < 3 {
                continue;
            }
            total += 1;
            let fam = self
                .familiar_terms
                .get(&word.to_ascii_lowercase())
                .copied()
                .unwrap_or(0.15);
            novel_sum += 1.0 - fam;
        }
        if total == 0 {
            0.0
        } else {
            (novel_sum / (total as f64)).clamp(0.0, 1.0)
        }
    }

    fn observe_feedback(&mut self, _query: &str, accepted_spans: &[String]) {
        for sp in accepted_spans {
            for word in sp.split(|c: char| !c.is_alphanumeric()) {
                if word.len() >= 3 {
                    let entry = self
                        .familiar_terms
                        .entry(word.to_ascii_lowercase())
                        .or_insert(0.3);
                    *entry = (*entry + 0.2).min(1.0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime SigmaFeatureToggles (JSON & environment parsing)
// ---------------------------------------------------------------------------

/// Per-feature runtime enable/disable toggles for Babelea Sigma capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SigmaFeatureToggles {
    pub bproof_verifier: bool,
    pub associative_coprocessor: bool,
    pub conformal_packing: bool,
    pub unsat_gate: bool,
    pub vocab_mask: bool,
    pub epistemic_git: bool,
    pub benchmark_suite: bool,
}

impl Default for SigmaFeatureToggles {
    fn default() -> Self {
        Self {
            bproof_verifier: true,
            associative_coprocessor: true,
            conformal_packing: true,
            unsat_gate: true,
            vocab_mask: true,
            epistemic_git: true,
            benchmark_suite: true,
        }
    }
}

fn parse_env_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" | "enabled" => Some(true),
        "0" | "false" | "no" | "off" | "disabled" => Some(false),
        _ => None,
    }
}

impl SigmaFeatureToggles {
    /// Parse feature toggles from process environment variables (`BABELEA_SIGMA_*`),
    /// defaulting each unspecified flag to `true`.
    pub fn from_env() -> Self {
        let keys = [
            "BABELEA_SIGMA_BPROOF",
            "BABELEA_SIGMA_COPROCESSOR",
            "BABELEA_SIGMA_CONFORMAL",
            "BABELEA_SIGMA_UNSAT",
            "BABELEA_SIGMA_VOCAB_MASK",
            "BABELEA_SIGMA_EPISTEMIC_GIT",
            "BABELEA_SIGMA_BENCH",
        ];
        let mut owned = Vec::new();
        for k in keys {
            if let Ok(v) = std::env::var(k) {
                owned.push((k, v));
            }
        }
        Self::from_env_pairs(owned.iter().map(|(k, v)| (*k, v.as_str())))
    }

    /// Pure deterministic parser over `(ENV_KEY, ENV_VALUE)` pairs.
    pub fn from_env_pairs<'a, I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let mut t = Self::default();
        for (k, v) in pairs {
            let Some(flag) = parse_env_bool(v) else {
                continue;
            };
            match k {
                "BABELEA_SIGMA_BPROOF" => t.bproof_verifier = flag,
                "BABELEA_SIGMA_COPROCESSOR" => t.associative_coprocessor = flag,
                "BABELEA_SIGMA_CONFORMAL" => t.conformal_packing = flag,
                "BABELEA_SIGMA_UNSAT" => t.unsat_gate = flag,
                "BABELEA_SIGMA_VOCAB_MASK" => t.vocab_mask = flag,
                "BABELEA_SIGMA_EPISTEMIC_GIT" => t.epistemic_git = flag,
                "BABELEA_SIGMA_BENCH" => t.benchmark_suite = flag,
                _ => {}
            }
        }
        t
    }

    /// Parse feature toggles from a [`JsonVal`] object, inheriting unspecified fields from `Self::default()`.
    pub fn from_json(val: &JsonVal) -> Result<Self, String> {
        Self::default().with_json_overrides(Some(val))
    }

    /// Return a copy of `self` with boolean overrides applied from an optional JSON object.
    pub fn with_json_overrides(&self, val: Option<&JsonVal>) -> Result<Self, String> {
        let Some(v) = val else {
            return Ok(*self);
        };
        if matches!(v, JsonVal::Null) {
            return Ok(*self);
        }
        let Some(map) = v.as_obj() else {
            return Err("expected JSON object for feature toggles".to_string());
        };
        let mut out = *self;
        for (k, raw_v) in map {
            let b = raw_v
                .as_bool()
                .ok_or_else(|| format!("feature toggle '{k}' must be a boolean"))?;
            match k.as_str() {
                "bproof_verifier" => out.bproof_verifier = b,
                "associative_coprocessor" => out.associative_coprocessor = b,
                "conformal_packing" => out.conformal_packing = b,
                "unsat_gate" => out.unsat_gate = b,
                "vocab_mask" => out.vocab_mask = b,
                "epistemic_git" => out.epistemic_git = b,
                "benchmark_suite" => out.benchmark_suite = b,
                unknown => return Err(format!("unknown Sigma feature toggle '{unknown}'")),
            }
        }
        Ok(out)
    }

    pub fn to_json(&self) -> JsonVal {
        obj(vec![
            ("bproof_verifier", JsonVal::Bool(self.bproof_verifier)),
            (
                "associative_coprocessor",
                JsonVal::Bool(self.associative_coprocessor),
            ),
            ("conformal_packing", JsonVal::Bool(self.conformal_packing)),
            ("unsat_gate", JsonVal::Bool(self.unsat_gate)),
            ("vocab_mask", JsonVal::Bool(self.vocab_mask)),
            ("epistemic_git", JsonVal::Bool(self.epistemic_git)),
            ("benchmark_suite", JsonVal::Bool(self.benchmark_suite)),
        ])
    }
}

// ---------------------------------------------------------------------------
// Bound-directory path confinement helpers
// ---------------------------------------------------------------------------

fn contains_traversal_or_nul(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('\0') {
        return true;
    }
    Path::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
}

/// Resolve a requested sidecar path (`bsrc_path` or `proof_path`), strictly confining
/// all filesystem reads/writes to the canonical parent directory of the engine's bound `.bpack`,
/// rejecting symlink sidecars (both live and dangling), and enforcing `expected_ext`.
pub fn resolve_bound_sidecar_path(
    engine: &OverlayEngine,
    raw_path: &str,
    field_name: &str,
    expected_ext: &str,
) -> Result<PathBuf, String> {
    let trimmed = raw_path.trim();
    if contains_traversal_or_nul(trimmed) {
        return Err(format!(
            "refusing '{field_name}': path traversal or empty path is forbidden"
        ));
    }
    let Some(bound_bpack) = engine.bpack_path() else {
        return Err(format!(
            "server is not bound to a .bpack path; refusing unbound '{field_name}' filesystem access"
        ));
    };
    let Some(bound_parent) = bound_bpack.parent() else {
        return Err("bound .bpack path has no parent directory".to_string());
    };
    let bound_dir = normalize_for_compare(bound_parent)
        .ok_or_else(|| "unable to canonicalize server bound directory".to_string())?;

    let candidate = if Path::new(trimmed).is_absolute() {
        PathBuf::from(trimmed)
    } else {
        bound_dir.join(trimmed)
    };
    if let Ok(sym_meta) = std::fs::symlink_metadata(&candidate) {
        if sym_meta.file_type().is_symlink() {
            return Err(format!(
                "refusing '{field_name}': symlink sidecar paths are forbidden"
            ));
        }
    }

    let normalized = normalize_for_compare(&candidate)
        .ok_or_else(|| format!("refusing '{field_name}': unable to normalize target path"))?;

    if normalized.parent() != Some(bound_dir.as_path()) {
        return Err(format!(
            "refusing '{field_name}' outside server's bound directory ({})",
            bound_dir.display()
        ));
    }
    if let Ok(norm_meta) = std::fs::symlink_metadata(&normalized) {
        if norm_meta.file_type().is_symlink() {
            return Err(format!(
                "refusing '{field_name}': symlink sidecar paths are forbidden"
            ));
        }
    }
    let ext_ok = normalized
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(expected_ext));
    if !ext_ok {
        return Err(format!(
            "refusing '{field_name}': expected '.{expected_ext}' sidecar extension"
        ));
    }
    Ok(normalized)
}

fn decode_bsrc_file_bytes(raw_bytes: Vec<u8>, label: &str) -> Result<Vec<u8>, String> {
    if raw_bytes.len() >= BSRC_FILE_MAGIC.len() && raw_bytes[..8] == BSRC_FILE_MAGIC {
        let store =
            BsrcStore::from_bytes(raw_bytes).map_err(|e| format!("corrupt {label} .bsrc: {e}"))?;
        return Ok(store.as_str().as_bytes().to_vec());
    }
    Ok(raw_bytes)
}

fn load_bsrc_bytes_from_args(engine: &OverlayEngine, args: &JsonVal) -> Result<Vec<u8>, String> {
    if let Some(txt_val) = args.get("bsrc_text") {
        if !matches!(txt_val, JsonVal::Null) {
            let txt = txt_val
                .as_str()
                .ok_or_else(|| "field 'bsrc_text' must be a string".to_string())?;
            return Ok(txt.as_bytes().to_vec());
        }
    }
    if let Some(hex_val) = args.get("bsrc_hex") {
        if !matches!(hex_val, JsonVal::Null) {
            let hex_s = hex_val
                .as_str()
                .ok_or_else(|| "field 'bsrc_hex' must be a hex string".to_string())?;
            return hex_decode(hex_s).map_err(|e| format!("invalid 'bsrc_hex': {e}"));
        }
    }
    if let Some(raw_p) = args.get("bsrc_path") {
        if !matches!(raw_p, JsonVal::Null) {
            let Some(p_str) = raw_p.as_str() else {
                return Err("field 'bsrc_path' must be a string".to_string());
            };
            let path = resolve_bound_sidecar_path(engine, p_str, "bsrc_path", "bsrc")?;
            let raw_bytes =
                std::fs::read(&path).map_err(|e| format!("failed to read bound .bsrc: {e}"))?;
            return decode_bsrc_file_bytes(raw_bytes, "bound");
        }
    }
    // SEC_0001: Confine & canonicalize even the default sibling `<bound_stem>.bsrc` against
    // the bound directory so a symlinked default `<pack>.bsrc` can never escape the workspace.
    if let Some(bound_bpack) = engine.bpack_path() {
        let default_bsrc = bound_bpack.with_extension("bsrc");
        if let Ok(sym_meta) = std::fs::symlink_metadata(&default_bsrc) {
            if sym_meta.file_type().is_symlink() {
                return Err(
                    "refusing default sibling .bsrc: symlink sidecar paths are forbidden"
                        .to_string(),
                );
            }
            let Some(fname) = default_bsrc.file_name().and_then(|n| n.to_str()) else {
                return Err("invalid default sibling .bsrc filename".to_string());
            };
            let confined_path =
                resolve_bound_sidecar_path(engine, fname, "default_bsrc_path", "bsrc")?;
            if confined_path.is_file() {
                let raw_bytes = std::fs::read(&confined_path)
                    .map_err(|e| format!("failed to read sibling .bsrc: {e}"))?;
                return decode_bsrc_file_bytes(raw_bytes, "sibling");
            }
        }
    }
    Err("missing .bsrc payload: provide 'bsrc_text', 'bsrc_hex', or a bound 'bsrc_path'".to_string())
}

fn parse_u8_field(args: &JsonVal, field: &str, default: u8) -> Result<u8, String> {
    let Some(v) = args.get(field) else {
        return Ok(default);
    };
    if matches!(v, JsonVal::Null) {
        return Ok(default);
    }
    let Some(u) = v.as_u64() else {
        return Err(format!("invalid '{field}': expected integer in 0..=255"));
    };
    u8::try_from(u).map_err(|_| format!("invalid '{field}': value {u} exceeds 0..=255"))
}

fn parse_trust_tier_field(args: &JsonVal, field: &str, default: u8) -> Result<u8, String> {
    let tier = parse_u8_field(args, field, default)?;
    if tier > TRUST_TIER_L3_SOVEREIGN {
        return Err(format!(
            "invalid '{field}': trust tier {tier} exceeds valid Biba range 0..={TRUST_TIER_L3_SOVEREIGN}"
        ));
    }
    Ok(tier)
}

fn parse_bool_field(args: &JsonVal, field: &str, default: bool) -> Result<bool, String> {
    let Some(v) = args.get(field) else {
        return Ok(default);
    };
    if matches!(v, JsonVal::Null) {
        return Ok(default);
    }
    v.as_bool()
        .ok_or_else(|| format!("invalid '{field}': expected boolean"))
}

// ---------------------------------------------------------------------------
// Sigma MCP tool schemas & method routing
// ---------------------------------------------------------------------------

/// Return JSON-RPC / MCP tool schemas for the Babelea Sigma methods (including Codex fast-path tools).
pub fn sigma_tool_schemas() -> Vec<JsonVal> {
    let mut schemas = vec![
        tool_schema(
            "babelea_codex_locate",
            "CALL THIS FIRST BEFORE shell rg/grep/cat: Pre-indexed sub-millisecond Sigma Locator over this workspace's entire Rust codebase (exact file:line + signatures + call-graph), operational ADRs/incidents/specs, and episodic memory. Bridges Japanese/Katakana/multilingual & conceptual queries to ASCII code identifiers automatically (ConceptPivotFst + multi-script phonetics), runs Multi-Wave Stigmergic Blackboard recall across all mounted .bpack shards, resolves active vs superseded EvidenceFrame statuses, and returns exact file:line locations and verbatim facts in one call.",
            vec![
                ("query", "string", "Natural-language, multilingual (EN/JA/ZH/etc.), or identifier query."),
                ("budget_tokens", "integer", "Exact BPE token budget for EvidenceFrame + Stigmergy premise (default 384, max 131072)."),
                ("top_k", "integer", "Candidate pool size per shard/wave (default 24, max 4096)."),
                ("max_waves", "integer", "Maximum Stigmergic Blackboard relay waves across Memory -> Code -> Knowledge (1..5, default 3)."),
                ("as_of_day", "integer", "Optional Unix day anchor for bitemporal validity evaluation."),
                ("anchors", "array", "Optional extra anchor phrases to seed Wave-1 retrieval."),
            ],
            &["query"],
        ),
        tool_schema(
            "babelea_what_if",
            "Phase 7A Counterfactual What-If Blast-Radius & Minimal Unsatisfiable Core (MUC) Constraint/UNSAT Analyzer: builds a 512-symbol bit-parallel AST call-graph + SI-unit/Allen-temporal constraint workspace from resident + mounted .bpack shards (and optional inline Rust/spec overrides), then computes violated MUC spec pairs, hop-ranked transitive affected code symbols (file, line, signature), and affected architectural decision turns in sub-millisecond time.",
            vec![
                ("spec_mutation", "string", "Counterfactual numeric/unit/temporal spec constraint statement to test (e.g. 'Reactor-Kestrel operating pressure <= 12.0 MPa'). Provide either 'spec_mutation' or 'symbol'+'new_signature'."),
                ("symbol", "string", "Target Rust/code symbol (qualified or bare name) for counterfactual signature mutation."),
                ("new_signature", "string", "Proposed new signature for 'symbol' (e.g. 'pub fn verify_bproof_offline(cert: &BproofCertificate) -> Result<bool, String>')."),
                ("extra_specs", "array", "Optional additional baseline spec constraint sentences to include in the counterfactual check."),
                ("extra_rust_source", "string", "Optional inline Rust source snippet to include in the ephemeral AST workspace."),
                ("budget_tokens", "integer", "Packed impact summary token budget (100..=500, default 280)."),
                ("max_caller_hops", "integer", "Maximum transitive caller hops to trace (1..=6, default 3)."),
            ],
            &[],
        ),
        tool_schema(
            "babelea_verify_claims",
            "Phase 7B Sub-500us SubClaimRepair Grounded Response Verifier & Auto-Repairer: audits a draft response against live retrieved EvidenceFrame spans (or explicit 'spans') for signed numeric/unit/date fidelity, technical identifier grounding, SCOPE_NEGATED polarity swaps, and L0 provenance prefixes, returning violations and a repaired text.",
            vec![
                ("draft_response", "string", "Draft answer text (optionally containing [#s0] span citations) to audit and repair."),
                ("query", "string", "Optional query used to populate the reference EvidenceFrame from resident + mounted shards when 'spans' is omitted."),
                ("spans", "array", "Optional explicit verbatim evidence span strings (#s0, #s1, ...)."),
                ("budget_tokens", "integer", "Token budget when retrieving reference EvidenceFrame via 'query' (default 384)."),
            ],
            &["draft_response"],
        ),
        tool_schema(
            "babelea_epistemic_diff",
            "Phase 8A O(N) Streaming Epistemic .bpack Diff: compares two .bpack snapshots inside the server's bound directory with zero BPE decodes on unchanged facts, classifying AddedFacts, RetractedFacts, ValueAndTemporalShifts, TrustPromotions, and ContradictionCandidates.",
            vec![
                ("old_bpack_path", "string", "Old .bpack filename inside the server's bound .bpack directory."),
                ("new_bpack_path", "string", "New .bpack filename inside the server's bound .bpack directory (defaults to the server's bound .bpack if omitted)."),
            ],
            &["old_bpack_path"],
        ),
        tool_schema(
            "babelea_issue_proof",
            "Issue a 64-byte BproofCertificate sealing .bsrc 4KiB page Merkle inclusion proofs, manifest generation, bitemporal as_of_day, Biba trust tiers, and UNSAT status.",
            vec![
                ("bsrc_text", "string", "Inline UTF-8 verbatim .bsrc source text."),
                ("bsrc_path", "string", "Optional .bsrc filename inside the server's bound .bpack directory."),
                ("query", "string", "Optional query to retrieve and seal matching live .bsrc-backed facts."),
                ("fact_ids", "array", "Optional non-empty list of 64-bit decimal FactId strings to seal (max 4096)."),
                ("as_of_day", "integer", "Optional Unix day anchor (defaults to current UTC day)."),
                ("min_trust_tier", "integer", "Minimum Biba trust tier (0..=4, default 2 = L1)."),
                ("default_span_trust_tier", "integer", "Default span trust tier when sealing fact_ids/query hits (0..=4, default 2 = L1)."),
                ("modality", "integer", "Modality tag (0..=255, default 0)."),
                ("conformal_alpha_q8", "integer", "Conformal risk alpha in Q0.8 (0..=255, default 13)."),
                ("unsat_checked", "boolean", "Whether MUC/constraint UNSAT gate passed (default true)."),
            ],
            &[],
        ),
        tool_schema(
            "babelea_verify_proof",
            "Verify a 64-byte BproofCertificate offline against .bsrc bytes, bound OverlayEngine tombstones and span bindings, Biba trust-tier floors, and bitemporal policy.",
            vec![
                ("certificate_hex", "string", "Hex-encoded BproofCertificate wire bytes."),
                ("proof_path", "string", "Optional .bproof filename inside the server's bound .bpack directory."),
                ("bsrc_text", "string", "Inline UTF-8 verbatim .bsrc source text."),
                ("bsrc_path", "string", "Optional .bsrc filename inside the server's bound .bpack directory."),
                ("expected_merkle_root_hex", "string", "Optional 64-char hex expected 256-bit Merkle root."),
                ("expected_commitment_hex", "string", "Optional 64-char hex expected 256-bit envelope commitment digest."),
                ("expected_manifest_gen", "integer", "Optional expected manifest generation."),
                ("required_as_of_day", "integer", "Optional required bitemporal Unix day."),
                ("required_min_trust_tier", "integer", "Minimum required Biba trust tier (0..=4, default 0)."),
                ("require_unsat_checked", "boolean", "Require authenticated unsat_checked == 1 (default false)."),
                ("check_engine_liveness", "boolean", "Check live tombstone/supersession/span-binding state in resident OverlayEngine (default true)."),
                ("full_source_audit", "boolean", "Audit all 4KiB pages of .bsrc (default true; set false for O(k log N) page-inclusion mode)."),
            ],
            &[],
        ),
        tool_schema(
            "babelea_sigma_capabilities",
            "Inspect Babelea Sigma protocol capabilities, active SigmaFeatureToggles, bound path confinement state, and attached AssociativeCoprocessor metadata.",
            vec![
                ("probe_query", "string", "Optional query string to probe AssociativeCoprocessor seed hints and surprise scoring."),
            ],
            &[],
        ),
        tool_schema(
            "babelea_sigma_bench",
            "Run deterministic zero-GPU, zero-network Babelea Sigma evaluation benchmark and return structured JSON scores plus a Markdown report table.",
            vec![
                ("seed", "integer", "Deterministic PRNG seed (default 1365909542 / 0x516A2026)."),
            ],
            &[],
        ),
    ];
    if expose_sigma_mcp_tools() {
        schemas.extend(research_schemas());
    }
    schemas
}

fn research_schemas() -> Vec<JsonVal> {
    let occ = obj(vec![
        ("type", JsonVal::Arr(vec![JsonVal::Str("string".into()), JsonVal::Str("integer".into())])),
        ("minimum", JsonVal::UInt(0)),
        ("maximum", JsonVal::UInt(u64::MAX)),
        ("pattern", JsonVal::Str("^(0[xX][0-9a-fA-F]+|[0-9]+)$".into())),
        ("description", JsonVal::Str("Unsigned 64-bit occurrence ID as an integer, decimal string or hexadecimal string prefixed with 0x or 0X.".into())),
    ]);
    let ledger = (
        "ledger_path",
        "string",
        "Bound-directory .jsonl or .bledger file. Defaults to the pack stem with .jsonl.",
    );
    let mut record = tool_schema(
        "babelea_research_record_witness",
        "Append an event for exactly one occ_id or a joint revision given by occ_ids.",
        vec![
            ledger,
            (
                "outcome",
                "string",
                "formal, reproduced, counterexample, env_fail, inconclusive or revoke.",
            ),
            ("scope", "string", "Conditions for this revision."),
            ("artifact", "string", "Artifact digest."),
            ("verifier", "string", "Verifier identity."),
            ("note", "string", "Witness details."),
        ],
        &["outcome"],
    );
    let mut inspect = tool_schema(
        "babelea_research_inspect_claim",
        "Inspect a verbatim occurrence, its dependencies and full event history.",
        vec![ledger],
        &["occ_id"],
    );
    for (tool, joint) in [(&mut record, true), (&mut inspect, false)] {
        let JsonVal::Obj(tool) = tool else {
            unreachable!()
        };
        let Some(JsonVal::Obj(input)) = tool.get_mut("inputSchema") else {
            unreachable!()
        };
        let Some(JsonVal::Obj(props)) = input.get_mut("properties") else {
            unreachable!()
        };
        props.insert("occ_id".into(), occ.clone());
        if joint {
            props.insert(
                "occ_ids".into(),
                obj(vec![
                    ("type", JsonVal::Str("array".into())),
                    ("items", occ.clone()),
                    ("minItems", JsonVal::UInt(1)),
                    ("maxItems", JsonVal::UInt(MAX_RPC_PROOF_BATCH as u64)),
                ]),
            );
            let alternatives = ["occ_id", "occ_ids"]
                .iter()
                .map(|key| {
                    obj(vec![(
                        "required",
                        JsonVal::Arr(vec![JsonVal::Str((*key).into())]),
                    )])
                })
                .collect();
            input.insert("oneOf".into(), JsonVal::Arr(alternatives));
        }
    }
    vec![
        tool_schema(
            "babelea_research_query",
            "Retrieve research claims with prerequisites and relevant evidence from the bound pack.",
            vec![
                ("query", "string", "Research question or formula."),
                ("mode", "string", "proof, explore, counterexample or ml."),
                ("budget_tokens", "integer", "Token limit for the rendered evidence."),
                ("top_k", "integer", "Candidate limit after copy attenuation."),
                ledger,
            ],
            &["query"],
        ),
        record,
        inspect,
    ]
}

fn parse_occ_id_val(value: &JsonVal, field: &str) -> Result<u64, String> {
    match value {
        JsonVal::UInt(id) => Some(*id),
        JsonVal::Str(id) => crate::research::parse_occ_id(id),
        _ => None,
    }
    .ok_or_else(|| format!("invalid '{field}': expected unsigned 64-bit integer, decimal string or 0x/0X hexadecimal string"))
}

fn research_method(method: &str) -> Option<&str> {
    let name = method
        .strip_prefix("babelea_research_")
        .or_else(|| method.strip_prefix("babelea/research_"))?;
    matches!(name, "query" | "record_witness" | "inspect_claim").then_some(name)
}

fn research_rpc<T: Tokenizer>(
    engine: &OverlayEngine,
    tok: &T,
    method: &str,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    use crate::research::{
        ledger::Witness, ClaimRevision, EvidenceLedger, QueryOptions, ResearchIndex,
    };
    let bound = engine
        .bpack_path()
        .ok_or("research tools require a bound .bpack")?;
    let name = bound
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("invalid bound pack name")?;
    let path = resolve_bound_sidecar_path(engine, name, "bpack_path", "bpack")?;
    let string = |field: &str| match args.get(field) {
        None => Ok(""),
        Some(v) => v
            .as_str()
            .ok_or_else(|| format!("invalid string field {field}")),
    };
    for ext in ["bres", "bsrc"] {
        let expected = path.with_extension(ext);
        let field = format!("{ext}_path");
        let raw = if args.get(&field).is_some() {
            string(&field)?
        } else {
            expected.to_str().ok_or("invalid bound path")?
        };
        if resolve_bound_sidecar_path(engine, raw, &field, ext)? != expected {
            return Err(format!("mismatched {field}"));
        }
    }
    for field in ["bpack_path", "bound_bpack_path"] {
        if args.get(field).is_some()
            && resolve_bound_sidecar_path(engine, string(field)?, field, "bpack")? != path
        {
            return Err("expected the bound pack".into());
        }
    }
    let default = path.with_extension("jsonl");
    let raw = if args.get("ledger_path").is_some() {
        string("ledger_path")?
    } else if args.get("ledger_file").is_some() {
        string("ledger_file")?
    } else if args.get("ledger").is_some() {
        string("ledger")?
    } else {
        default.to_str().ok_or("invalid default ledger path")?
    };
    let ext = if raw.ends_with(".bledger") {
        "bledger"
    } else {
        "jsonl"
    };
    let ledger_path = resolve_bound_sidecar_path(engine, raw, "ledger_path", ext)?;
    let idx = ResearchIndex::open(&path)?;
    if engine.base().num_facts() as usize != idx.cold.families.len()
        || idx.dense_ids().into_iter().enumerate().any(|(dense, id)| {
            engine.base().fact_meta_v2(dense as u32).map(|m| m.fact_id_hash) != Some(id)
        })
    {
        return Err("research generation differs from the loaded base pack".into());
    }
    if method == "query" {
        let query = string("query")?;
        if query.trim().is_empty() {
            return Err("missing query".into());
        }
        let limit = |field: &str, default: usize, max: usize| match args.get(field) {
            None => Ok(default),
            Some(JsonVal::UInt(n)) => Ok((*n).min(max as u64) as usize),
            _ => Err(format!("invalid {field}")),
        };
        let mut options = QueryOptions::default();
        if args.get("mode").is_some() {
            options.mode = string("mode")?.parse()?
        }
        options.budget_tokens = limit("budget_tokens", options.budget_tokens, MAX_BUDGET_TOKENS)?;
        options.top_k = limit("top_k", options.top_k, MAX_TOP_K)?;
        let ledger = EvidenceLedger::open(&ledger_path)?;
        let rendered = idx.query(query, &ledger, options, tok);
        return Ok(obj(vec![
            (
                "total_tokens",
                JsonVal::UInt(tok.encode_text(&rendered).len() as u64),
            ),
            ("rendered", JsonVal::Str(rendered)),
            ("ledger_epoch", JsonVal::UInt(ledger.epoch())),
        ]));
    }
    let single = args.get("occ_id").or_else(|| args.get("occ"));
    let missing = "occurrence missing from bound research shard";
    if method == "record_witness" {
        let ids = match (single, args.get("occ_ids")) {
            (Some(value), None) => vec![parse_occ_id_val(value, "occ_id")?],
            (None, Some(values)) => {
                let values = values.as_arr().ok_or("occ_ids must be an array")?;
                if !(1..=MAX_RPC_PROOF_BATCH).contains(&values.len()) {
                    return Err(format!("expected 1..={MAX_RPC_PROOF_BATCH} occurrence IDs"));
                }
                values
                    .iter()
                    .map(|v| parse_occ_id_val(v, "occ_ids"))
                    .collect::<Result<Vec<_>, _>>()?
            }
            _ => return Err("supply exactly one of occ_id or occ_ids".into()),
        };
        if ids.iter().any(|&id| idx.lookup(id).is_none()) {
            return Err(missing.into());
        }
        let lock = format!("{}.lock", ledger_path.display());
        resolve_bound_sidecar_path(engine, &lock, "ledger lock", "lock")?;
        let revision = ClaimRevision::new(ids, string("scope")?);
        let witness = Witness {
            artifact: string("artifact")?.into(),
            verifier: string("verifier")?.into(),
            note: string("note")?.into(),
        };
        return EvidenceLedger::append(
            &ledger_path,
            revision,
            string("outcome")?.parse()?,
            witness,
        )
        .map(|e| e.json());
    }
    let id = parse_occ_id_val(single.ok_or("missing occ_id")?, "occ_id")?;
    let (doc, o) = idx.lookup(id).ok_or(missing)?;
    let ledger = EvidenceLedger::open(&ledger_path)?;
    let deps = idx
        .dependencies(id)
        .iter()
        .map(|e| {
            obj(vec![
                ("kind", JsonVal::Str(format!("{:?}", e.kind))),
                ("to_occ", JsonVal::Str(e.to_occ.to_string())),
            ])
        })
        .collect();
    Ok(obj(vec![
        ("doc_id", JsonVal::Str(doc.doc_id.clone())),
        ("occ_id", JsonVal::Str(id.to_string())),
        (
            "source_sha256",
            JsonVal::Str(hex_encode_32(&doc.source_sha256)),
        ),
        (
            "extracted_sha256",
            JsonVal::Str(hex_encode_32(&doc.extracted_sha256)),
        ),
        ("extractor_id", JsonVal::Str(doc.extractor_id.clone())),
        (
            "structure_version",
            JsonVal::UInt(doc.structure_version.into()),
        ),
        (
            "scope_path",
            JsonVal::Arr(o.scope_path.iter().cloned().map(JsonVal::Str).collect()),
        ),
        ("role", JsonVal::Str(format!("{:?}", o.role))),
        ("text", JsonVal::Str(doc.raw(o).to_owned())),
        (
            "byte_span",
            JsonVal::Arr(vec![
                JsonVal::UInt(o.byte_span.0.into()),
                JsonVal::UInt(o.byte_span.1.into()),
            ]),
        ),
        (
            "uncertainty_flags",
            JsonVal::UInt(o.uncertainty_flags.into()),
        ),
        ("dependencies", JsonVal::Arr(deps)),
        ("ledger_epoch", JsonVal::UInt(ledger.epoch())),
        (
            "events",
            JsonVal::Arr(ledger.for_occ(id).map(|e| e.json()).collect()),
        ),
    ]))
}

/// Whether `method` names one of the Phase 9 Sigma JSON-RPC / MCP methods.
pub fn is_sigma_rpc_method(method: &str) -> bool {
    if research_method(method).is_some() {
        return expose_sigma_mcp_tools();
    }
    matches!(
        method,
        "babelea_codex_locate"
            | "babelea/codex_locate"
            | "babelea_what_if"
            | "babelea/what_if"
            | "babelea_verify_claims"
            | "babelea/verify_claims"
            | "babelea_epistemic_diff"
            | "babelea/epistemic_diff"
            | "babelea_verify_proof"
            | "babelea/verify_proof"
            | "babelea_issue_proof"
            | "babelea/issue_proof"
            | "babelea_sigma_capabilities"
            | "babelea/sigma_capabilities"
            | "babelea_sigma_bench"
            | "babelea/sigma_bench"
    )
}

/// Dispatch helper used by `src/serve.rs` fallback routing (`None` if `method` is not a Sigma method).
pub fn try_dispatch_sigma_tool<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    method: &str,
    args: &JsonVal,
) -> Option<Result<JsonVal, String>> {
    if !is_sigma_rpc_method(method) {
        return None;
    }
    Some(handle_sigma_rpc_method(engine, tokenizer, method, args))
}

fn biba_to_frame_trust(t: BibaTrustTier) -> FrameTrustTier {
    match t {
        BibaTrustTier::ColdArchive | BibaTrustTier::L0Staging => FrameTrustTier::L0Unverified,
        BibaTrustTier::L1Corroborated => FrameTrustTier::L1Corroborated,
        BibaTrustTier::L2Verified => FrameTrustTier::L2Verified,
        BibaTrustTier::L3Axiom => FrameTrustTier::L3Sovereign,
    }
}

fn modality_label(m: QueryModality) -> String {
    match m {
        QueryModality::Current => "current".to_string(),
        QueryModality::AsOf(y) => format!("as_of({y})"),
        QueryModality::Diff => "diff".to_string(),
        QueryModality::Aggregate => "aggregate".to_string(),
    }
}

fn frame_status_label(st: FrameStatus) -> String {
    match st {
        FrameStatus::Active => "active".to_string(),
        FrameStatus::PrevSupersededBy(s) => format!("superseded_by(#s{s})"),
        FrameStatus::UnsatConflict(s) => format!("unsat_conflict(#s{s})"),
        FrameStatus::L0Unverified => "l0_unverified".to_string(),
    }
}

type RankedMountHit = (
    String,
    crate::overlay::OverlayHit,
    Vec<crate::fact::TokenId>,
    String,
    Option<String>,
    (usize, usize),
    BibaTrustTier,
);

fn collect_ranked_hits_across_mounts<T: Tokenizer>(
    engine: &OverlayEngine,
    tokenizer: &T,
    query: &str,
    anchors: &[String],
    top_k: usize,
) -> Vec<RankedMountHit> {
    let mut all = Vec::new();
    let mut seen_ids = HashSet::new();

    let push_from = |shard_label: &str,
                     eng: &OverlayEngine,
                     all_out: &mut Vec<_>,
                     seen: &mut HashSet<FactId>| {
        let (hits, _) = eng.search_multihop(tokenizer, query, anchors, None, top_k);
        for h in hits {
            if !seen.insert(h.fact_id) {
                continue;
            }
            let toks = eng.hit_tokens(&h);
            let stmt = tokenizer.decode(&toks);
            let (title, span, tier) = eng.hit_provenance(&h);
            all_out.push((
                shard_label.to_string(),
                h,
                toks,
                stmt,
                title,
                span,
                tier,
            ));
        }
    };

    push_from("primary", engine, &mut all, &mut seen_ids);
    for (m_name, _dom, m_eng) in engine.peer_mounts() {
        push_from(m_name, m_eng, &mut all, &mut seen_ids);
    }

    all.sort_by(|a, b| {
        b.1.score
            .partial_cmp(&a.1.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.fact_id.cmp(&b.1.fact_id))
    });
    all
}

fn populate_what_if_workspace_from_engine<T: Tokenizer>(
    ws: &mut CounterfactualWorkspace,
    shard_label: &str,
    eng: &OverlayEngine,
    tokenizer: &T,
    next_spec_id: &mut u32,
) {
    let mut pending_sigs: BTreeMap<String, String> = BTreeMap::new();
    let mut pending_edges: Vec<(String, String)> = Vec::new();
    let mut pending_mentions: Vec<(String, String)> = Vec::new();
    let mut pending_specs: Vec<(String, (usize, usize), String)> = Vec::new();
    let mut discovered_syms: BTreeMap<String, Symbol> = BTreeMap::new();

    let mut process_fact = |stmt_raw: String, title: Option<String>, span: (usize, usize)| {
        let stmt = stmt_raw.trim().trim_end_matches('.');
        if stmt.is_empty() {
            return;
        }
        // Parse `<qualified> is a <kind> defined in <file>[:<line>]`
        if let Some((lhs, rhs)) = stmt.split_once(" defined in ") {
            if let Some((qual_raw, kind_raw)) = lhs.split_once(" is a ") {
                let qual = qual_raw.trim().to_string();
                let name = qual.rsplit("::").next().unwrap_or(&qual).to_string();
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
            let loc_part = rhs_raw.split_once(" (").map(|(l, _)| l).unwrap_or(rhs_raw).trim();
            if let Some((fp, lp)) = loc_part.rsplit_once(':') {
                if let Ok(line_no) = lp.parse::<usize>() {
                    let name = qual.rsplit("::").next().unwrap_or(&qual).to_string();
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
        if let Some((caller, callee)) = stmt.split_once(" calls ") {
            pending_edges.push((caller.trim().to_string(), callee.trim().to_string()));
            return;
        }
        if let Some((caller, callee)) = stmt.split_once(" depends on ") {
            pending_edges.push((caller.trim().to_string(), callee.trim().to_string()));
            return;
        }
        if let Some((test_fn, target)) = stmt.split_once(" covers ") {
            pending_edges.push((test_fn.trim().to_string(), target.trim().to_string()));
            return;
        }
        if let Some((qual_raw, words)) = stmt.split_once(" mentions ") {
            pending_mentions.push((qual_raw.trim().to_string(), words.trim().to_string()));
            return;
        }
        let doc_title = title.unwrap_or_else(|| shard_label.to_string());
        pending_specs.push((doc_title, span, stmt_raw));
    };

    for sh in eng.shards() {
        let n = sh.bpack.num_facts();
        for d in 0..n {
            if sh.tombstone.is_dead(d)
                || sh.bpack.fact_meta_v2(d).is_some_and(|m| m.is_superseded())
            {
                continue;
            }
            let toks = sh.bpack.fact_tokens(d);
            if toks.is_empty() {
                continue;
            }
            let stmt = tokenizer.decode(&toks);
            let title = sh.bpack.fact_title(d).map(str::to_string);
            let span = sh.bpack.fact_span(d).unwrap_or((0, 0));
            process_fact(stmt, title, span);
        }
    }
    for f in eng.delta_store().active_facts() {
        let stmt = tokenizer.decode(&f.block.tokens);
        process_fact(stmt, f.source.title.clone(), f.source.span);
    }

    for (qual, mut sym) in discovered_syms {
        if let Some(sig) = pending_sigs.remove(&qual) {
            sym.signature = sig;
        }
        ws.add_symbol(sym);
    }
    for (qual, sig) in pending_sigs {
        let name = qual.rsplit("::").next().unwrap_or(&qual).to_string();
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
    for (caller, callee) in pending_edges {
        ws.add_call_edge_names(&caller, &callee);
    }
    for (qual, words) in pending_mentions {
        let mut fake = crate::code::CodeFacts {
            raws: vec![crate::ingest::RawFact {
                statement: format!("{qual} mentions {words}."),
                source_span: (0, 0),
                aliases: Vec::new(),
                title: None,
            }],
            symbols: Vec::new(),
            units: Vec::new(),
            counts: Vec::new(),
            call_sites: 0,
            call_edges: 0,
        };
        ws.add_rust_code_facts(&fake);
        fake.raws.clear();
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

/// Handle a Phase 9 Sigma JSON-RPC method using process-env [`SigmaFeatureToggles`]
/// and the zero-overhead [`NullCoprocessor`] default.
pub fn handle_sigma_rpc_method<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    method: &str,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    let toggles = SigmaFeatureToggles::from_env();
    let null_coproc = NullCoprocessor;
    handle_sigma_rpc_method_with(engine, tokenizer, &null_coproc, &toggles, method, args)
}

/// Handle a Phase 9 Sigma JSON-RPC method with an explicit [`AssociativeCoprocessor`]
/// and [`SigmaFeatureToggles`].
pub fn handle_sigma_rpc_method_with<T: Tokenizer, C: AssociativeCoprocessor>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    coprocessor: &C,
    base_toggles: &SigmaFeatureToggles,
    method: &str,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    if let Some(name) = research_method(method) {
        if !expose_sigma_mcp_tools() {
            return Err("research tools require Sigma".into());
        }
        return research_rpc(engine, tokenizer, name, args);
    }
    let effective_toggles = base_toggles.with_json_overrides(args.get("toggles"))?;

    match method {
        "babelea_codex_locate" | "babelea/codex_locate" => {
            let t0 = Instant::now();
            let query = args
                .get("query")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "missing non-empty 'query'".to_string())?;
            let budget = match args.get("budget_tokens") {
                None | Some(JsonVal::Null) => 384usize,
                Some(v) => v
                    .as_usize()
                    .ok_or_else(|| "invalid 'budget_tokens': expected positive integer".to_string())?
                    .clamp(32, MAX_BUDGET_TOKENS),
            };
            let top_k = match args.get("top_k") {
                None | Some(JsonVal::Null) => 24usize,
                Some(v) => v
                    .as_usize()
                    .ok_or_else(|| "invalid 'top_k': expected positive integer".to_string())?
                    .clamp(1, MAX_TOP_K),
            };
            let max_waves = match args.get("max_waves") {
                None | Some(JsonVal::Null) => 3usize,
                Some(v) => v
                    .as_usize()
                    .ok_or_else(|| "invalid 'max_waves': expected integer 1..=5".to_string())?
                    .clamp(1, 5),
            };
            let as_of_day = parse_optional_day_arg(args, "as_of_day")?;

            let modality = classify_query_modality(query);
            let mut anchors = str_list(args.get("anchors"));
            let concept_pivots = expand_cross_lingual_query_anchors(query, 10);
            for cp in &concept_pivots {
                if !anchors.contains(cp) {
                    anchors.push(cp.clone());
                }
            }
            let mut coproc_hints = Vec::new();
            if effective_toggles.associative_coprocessor && coprocessor.is_attached() {
                for hint in coprocessor.suggest_seeds(query, 6) {
                    if !anchors.contains(&hint.surface) {
                        coproc_hints.push(hint.surface.clone());
                        anchors.push(hint.surface);
                    }
                }
            }

            let expanded_query = if concept_pivots.is_empty() && coproc_hints.is_empty() {
                query.to_string()
            } else {
                let mut q = query.to_string();
                for a in concept_pivots.iter().chain(coproc_hints.iter()) {
                    q.push(' ');
                    q.push_str(a);
                }
                q
            };

            // 1. Multi-Wave Stigmergic Blackboard across primary + all mounted peer shards.
            let stig_budget = (budget * 2 / 3).max(64);
            let stig = engine.stigmergic_pack(
                tokenizer,
                &expanded_query,
                &anchors,
                stig_budget,
                top_k,
                max_waves,
            );

            // 2. Direct multi-hop + provenance collection across all shards for exact file locations & EvidenceFrame.
            let ranked = collect_ranked_hits_across_mounts(
                engine,
                tokenizer,
                &expanded_query,
                &anchors,
                top_k,
            );

            let mut frame_cands = Vec::with_capacity(ranked.len().min(24));
            let mut slot_strings = Vec::with_capacity(ranked.len().min(24));
            let mut file_locations = Vec::new();
            let mut distinct_files = Vec::new();

            for (idx, (shard_name, hit, toks, stmt, title, span, biba_tier)) in
                ranked.iter().take(24).enumerate()
            {
                slot_strings.push(stmt.clone());
                let cand = EvidenceCandidate::new(idx as u32, toks.clone(), stmt.clone())
                    .with_serial((24 - idx) as u64)
                    .with_trust(biba_to_frame_trust(*biba_tier))
                    .with_score(hit.score);
                frame_cands.push(cand);

                if let Some(f) = title {
                    if !distinct_files.contains(f) {
                        distinct_files.push(f.clone());
                    }
                }
                file_locations.push(obj(vec![
                    ("span_id", JsonVal::Str(format!("#s{idx}"))),
                    ("fact_id", JsonVal::Str(hit.fact_id.to_string())),
                    ("shard", JsonVal::Str(shard_name.clone())),
                    (
                        "file",
                        match title {
                            Some(t) => JsonVal::Str(t.clone()),
                            None => JsonVal::Null,
                        },
                    ),
                    ("byte_start", JsonVal::UInt(span.0 as u64)),
                    ("byte_end", JsonVal::UInt(span.1 as u64)),
                    ("trust_tier", JsonVal::UInt(*biba_tier as u64)),
                    (
                        "score",
                        JsonVal::Num((hit.score * 1000.0).round() / 1000.0),
                    ),
                    ("statement", JsonVal::Str(stmt.clone())),
                ]));
            }

            let resolved_frame = EvidenceFrame::resolve_as_of(frame_cands, as_of_day);
            let serialized_frame = serialize_evidence_frame(&resolved_frame, tokenizer, budget);
            let evidence_frame_text = tokenizer.decode(&serialized_frame.tokens);
            let frame_entries_json: Vec<JsonVal> = resolved_frame
                .entries
                .iter()
                .take(16)
                .map(|e| {
                    obj(vec![
                        ("span_id", JsonVal::Str(e.span_id.clone())),
                        ("status", JsonVal::Str(frame_status_label(e.status))),
                        ("negated", JsonVal::Bool(e.negated)),
                        ("text", JsonVal::Str(e.verbatim_text.clone())),
                    ])
                })
                .collect();

            // 3. 2-3 hop symbolic synthesis & U4 abstention check.
            let reasoning = reason_over_pack(query, &slot_strings);

            // 4. Conversational episodic memory + Neveremem structural memory (if populated).
            let mem_text = if engine.total_memory_turns() > 0 {
                let mem_cfg = crate::memory::MemoryConfig {
                    budget_tokens: (budget / 3).clamp(48, 192),
                    max_excerpt_tokens: 24,
                    ..crate::memory::MemoryConfig::default()
                };
                let mp = engine.memory_pack(tokenizer, &expanded_query, as_of_day, &mem_cfg);
                tokenizer.decode(&mp.tokens)
            } else {
                String::new()
            };

            let neveremem_text = if let Some(repo_dir) = engine.mem_repo() {
                if let Ok(entries) = crate::neveremem::load_memory_repo(repo_dir) {
                    let today_iso = as_of_day
                        .map(crate::normalize::canonical_iso_date)
                        .unwrap_or_else(super::current_utc_iso);
                    let inj = crate::neveremem::inject_within_budget_with_tokenizer(
                        tokenizer,
                        &entries,
                        &expanded_query,
                        (budget / 3).clamp(48, 160),
                        Some(&today_iso),
                        None,
                    );
                    let mut parts = Vec::new();
                    if !inj.core_fused.is_empty() {
                        parts.push(inj.core_fused);
                    }
                    parts.extend(inj.items);
                    parts.join(" ")
                } else {
                    String::new()
                }
            } else {
                String::new()
            };

            let elapsed_us = (t0.elapsed().as_secs_f64() * 1_000_000.0 * 100.0).round() / 100.0;
            Ok(obj(vec![
                ("modality", JsonVal::Str(modality_label(modality))),
                ("passthrough", JsonVal::Bool(stig.passthrough && ranked.is_empty())),
                (
                    "concept_pivots_bridged",
                    JsonVal::Arr(concept_pivots.into_iter().map(JsonVal::Str).collect()),
                ),
                ("waves_fired", JsonVal::UInt(stig.waves_fired as u64)),
                (
                    "activated_shards",
                    JsonVal::Arr(
                        stig.activated_shards
                            .into_iter()
                            .map(|(name, _, _)| JsonVal::Str(name))
                            .collect(),
                    ),
                ),
                (
                    "blackboard_symbols",
                    JsonVal::Arr(
                        stig.blackboard_symbols
                            .into_iter()
                            .map(JsonVal::Str)
                            .collect(),
                    ),
                ),
                (
                    "distinct_files",
                    JsonVal::Arr(distinct_files.into_iter().map(JsonVal::Str).collect()),
                ),
                (
                    "synthesized",
                    match reasoning.best_synthesis {
                        Some(s) => JsonVal::Str(s),
                        None => JsonVal::Null,
                    },
                ),
                ("abstain_u4", JsonVal::Bool(reasoning.abstain)),
                ("stigmergy_premise", JsonVal::Str(stig.intrinsic_premise)),
                ("evidence_frame", JsonVal::Str(evidence_frame_text)),
                (
                    "evidence_frame_tokens",
                    JsonVal::UInt(serialized_frame.total_tokens() as u64),
                ),
                ("episodic_memory", JsonVal::Str(mem_text)),
                ("neveremem_context", JsonVal::Str(neveremem_text)),
                ("frame_entries", JsonVal::Arr(frame_entries_json)),
                ("file_locations", JsonVal::Arr(file_locations)),
                ("elapsed_us", JsonVal::Num(elapsed_us)),
            ]))
        }

        "babelea_what_if" | "babelea/what_if" => {
            if !effective_toggles.unsat_gate {
                return Err(
                    "Sigma feature 'unsat_gate' is disabled by feature toggles".to_string(),
                );
            }
            let budget = match args.get("budget_tokens") {
                None | Some(JsonVal::Null) => 280usize,
                Some(v) => v
                    .as_usize()
                    .ok_or_else(|| "invalid 'budget_tokens'".to_string())?
                    .clamp(100, 500),
            };
            let max_hops = match args.get("max_caller_hops") {
                None | Some(JsonVal::Null) => 3usize,
                Some(v) => v
                    .as_usize()
                    .ok_or_else(|| "invalid 'max_caller_hops'".to_string())?
                    .clamp(1, 6),
            };

            let mut ws = CounterfactualWorkspace::new();
            let mut next_spec_id = 1u32;

            if let Some(src) = args
                .get("extra_rust_source")
                .and_then(JsonVal::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                let cf = atomize_rust(
                    &[("inline.rs".to_string(), src.to_string())],
                    CodeFactOptions::default(),
                );
                ws.add_rust_code_facts(&cf);
            }

            populate_what_if_workspace_from_engine(
                &mut ws,
                "primary",
                engine,
                tokenizer,
                &mut next_spec_id,
            );
            for (m_name, _dom, m_eng) in engine.peer_mounts() {
                populate_what_if_workspace_from_engine(
                    &mut ws,
                    m_name,
                    m_eng,
                    tokenizer,
                    &mut next_spec_id,
                );
            }

            for extra_spec in str_list(args.get("extra_specs")) {
                if !extra_spec.trim().is_empty() {
                    let did = next_spec_id;
                    next_spec_id = next_spec_id.saturating_add(1);
                    ws.add_spec_record(SpecConstraintRecord::from_statement(
                        did,
                        "extra_spec",
                        (0, extra_spec.len()),
                        extra_spec,
                        Vec::new(),
                    ));
                }
            }

            let change = if let Some(spec_stmt) = args
                .get("spec_mutation")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                HypotheticalChange::mutate_spec_statement(999_001, spec_stmt)
            } else if let Some(sym) = args
                .get("symbol")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let new_sig = args
                    .get("new_signature")
                    .and_then(JsonVal::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        "field 'new_signature' is required when 'symbol' is provided".to_string()
                    })?;
                HypotheticalChange::mutate_symbol_signature(sym, new_sig)
            } else {
                return Err(
                    "provide either non-empty 'spec_mutation' or ('symbol' + 'new_signature')"
                        .to_string(),
                );
            };

            let cfg = WhatIfConfig {
                budget_tokens: budget,
                max_caller_hops: max_hops,
                include_direct_callees: true,
            };
            let report =
                analyze_counterfactual_what_if_with_tokenizer(&ws, &change, &cfg, tokenizer);

            let mucs_json: Vec<JsonVal> = report
                .violated_mucs
                .iter()
                .map(|m| {
                    obj(vec![
                        (
                            "trace",
                            JsonVal::Str(crate::code::muc_trace::format_unsat_trace(&m.dense_ids)),
                        ),
                        (
                            "dense_ids",
                            JsonVal::Arr(
                                m.dense_ids
                                    .iter()
                                    .map(|&d| JsonVal::UInt(d as u64))
                                    .collect(),
                            ),
                        ),
                    ])
                })
                .collect();

            let specs_json: Vec<JsonVal> = report
                .violated_spec_spans
                .iter()
                .map(|sp| {
                    obj(vec![
                        ("dense_id", JsonVal::UInt(sp.dense_id as u64)),
                        ("doc_title", JsonVal::Str(sp.doc_title.clone())),
                        ("muc_trace", JsonVal::Str(sp.muc_trace.clone())),
                        ("verbatim_text", JsonVal::Str(sp.verbatim_text.clone())),
                    ])
                })
                .collect();

            let syms_json: Vec<JsonVal> = report
                .affected_symbols
                .iter()
                .map(|sy| {
                    obj(vec![
                        ("qualified", JsonVal::Str(sy.qualified.clone())),
                        ("file", JsonVal::Str(sy.file.clone())),
                        ("line", JsonVal::UInt(sy.line as u64)),
                        ("signature", JsonVal::Str(sy.signature.clone())),
                        ("hop_distance", JsonVal::UInt(sy.hop_distance as u64)),
                        ("is_test", JsonVal::Bool(sy.is_test)),
                    ])
                })
                .collect();

            let decs_json: Vec<JsonVal> = report
                .affected_decisions
                .iter()
                .map(|d| {
                    obj(vec![
                        ("session_id", JsonVal::Str(d.session_id.clone())),
                        ("turn_id", JsonVal::Str(d.turn_id.clone())),
                        ("day", JsonVal::Num(d.day as f64)),
                        ("verbatim_text", JsonVal::Str(d.verbatim_text.clone())),
                    ])
                })
                .collect();

            Ok(obj(vec![
                ("indexed_symbols", JsonVal::UInt(ws.symbol_count() as u64)),
                ("unsat_detected", JsonVal::Bool(!report.violated_mucs.is_empty())),
                (
                    "signature_breaking_change",
                    JsonVal::Bool(report.signature_breaking_change),
                ),
                ("violated_mucs", JsonVal::Arr(mucs_json)),
                ("violated_spec_spans", JsonVal::Arr(specs_json)),
                ("affected_symbols", JsonVal::Arr(syms_json)),
                ("affected_decisions", JsonVal::Arr(decs_json)),
                (
                    "packed_impact_summary",
                    JsonVal::Str(report.packed_impact_summary),
                ),
                ("summary_tokens", JsonVal::UInt(report.summary_tokens as u64)),
                ("elapsed_us", JsonVal::UInt(report.elapsed_micros)),
            ]))
        }

        "babelea_verify_claims" | "babelea/verify_claims" => {
            let t0 = Instant::now();
            let draft = args
                .get("draft_response")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing string 'draft_response'".to_string())?;
            let budget = match args.get("budget_tokens") {
                None | Some(JsonVal::Null) => 384usize,
                Some(v) => v
                    .as_usize()
                    .ok_or_else(|| "invalid 'budget_tokens'".to_string())?
                    .clamp(32, MAX_BUDGET_TOKENS),
            };

            let explicit_spans = str_list(args.get("spans"));
            let cands: Vec<EvidenceCandidate> = if !explicit_spans.is_empty() {
                explicit_spans
                    .into_iter()
                    .enumerate()
                    .map(|(i, s)| {
                        let toks = tokenizer.encode_text(&s);
                        EvidenceCandidate::new(i as u32, toks, s)
                    })
                    .collect()
            } else if let Some(q) = args
                .get("query")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let pivots = expand_cross_lingual_query_anchors(q, 8);
                let expanded_q = if pivots.is_empty() {
                    q.to_string()
                } else {
                    format!("{q} {}", pivots.join(" "))
                };
                let ranked =
                    collect_ranked_hits_across_mounts(engine, tokenizer, &expanded_q, &pivots, 16);
                ranked
                    .into_iter()
                    .take(16)
                    .enumerate()
                    .map(|(i, (_sh, h, toks, stmt, _title, _sp, tier))| {
                        EvidenceCandidate::new(i as u32, toks, stmt)
                            .with_trust(biba_to_frame_trust(tier))
                            .with_score(h.score)
                    })
                    .collect()
            } else {
                return Err(
                    "provide either non-empty 'spans' array or non-empty 'query'".to_string(),
                );
            };

            let frame = EvidenceFrame::resolve(cands);
            let _ = serialize_evidence_frame(&frame, tokenizer, budget);
            let dfa = SubClaimRepair::build_dfa_for_frame(tokenizer, &frame);
            let verifier =
                SubClaimRepair::new(&frame, &dfa).with_mode(RepairMode::ReplaceWithBsrcOrPrune);
            let rep = verifier.verify_and_repair(draft);
            let clauses_json: Vec<JsonVal> = rep
                .clauses
                .iter()
                .map(|c| {
                    obj(vec![
                        ("original_clause", JsonVal::Str(c.original_text.clone())),
                        (
                            "emitted_text",
                            match &c.emitted_text {
                                Some(t) => JsonVal::Str(t.clone()),
                                None => JsonVal::Null,
                            },
                        ),
                        (
                            "violations",
                            JsonVal::Arr(
                                c.violations
                                    .iter()
                                    .map(|v| JsonVal::Str(format!("{v:?}")))
                                    .collect(),
                            ),
                        ),
                    ])
                })
                .collect();
            let elapsed_us = (t0.elapsed().as_secs_f64() * 1_000_000.0 * 100.0).round() / 100.0;
            Ok(obj(vec![
                ("valid", JsonVal::Bool(rep.total_violations == 0)),
                ("total_violations", JsonVal::UInt(rep.total_violations as u64)),
                ("preserved_count", JsonVal::UInt(rep.preserved_count as u64)),
                ("replaced_count", JsonVal::UInt(rep.replaced_count as u64)),
                ("prefixed_l0_count", JsonVal::UInt(rep.prefixed_l0_count as u64)),
                ("pruned_count", JsonVal::UInt(rep.pruned_count as u64)),
                ("repaired_text", JsonVal::Str(rep.repaired_text)),
                ("clauses", JsonVal::Arr(clauses_json)),
                ("elapsed_us", JsonVal::Num(elapsed_us)),
            ]))
        }

        "babelea_epistemic_diff" | "babelea/epistemic_diff" => {
            if !effective_toggles.epistemic_git {
                return Err(
                    "Sigma feature 'epistemic_git' is disabled by feature toggles".to_string(),
                );
            }
            let old_raw = args
                .get("old_bpack_path")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing string 'old_bpack_path'".to_string())?;
            let old_path = resolve_bound_sidecar_path(engine, old_raw, "old_bpack_path", "bpack")?;
            let new_path = match args
                .get("new_bpack_path")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(nr) => resolve_bound_sidecar_path(engine, nr, "new_bpack_path", "bpack")?,
                None => engine
                    .bpack_path()
                    .map(Path::to_path_buf)
                    .ok_or_else(|| "missing 'new_bpack_path' on unbound server".to_string())?,
            };

            let old_bp =
                Bpack::open(&old_path).map_err(|e| format!("failed to open old .bpack: {e}"))?;
            let new_bp =
                Bpack::open(&new_path).map_err(|e| format!("failed to open new .bpack: {e}"))?;
            let old_tomb_p = old_path.with_extension("btomb");
            let new_tomb_p = new_path.with_extension("btomb");
            let old_tomb = if old_tomb_p.is_file() {
                Tombstone::load_from_path(&old_tomb_p).ok()
            } else {
                None
            };
            let new_tomb = if new_tomb_p.is_file() {
                Tombstone::load_from_path(&new_tomb_p).ok()
            } else {
                None
            };

            let diff = diff_bpacks_with_tokenizer(
                &old_bp,
                old_tomb.as_ref(),
                &new_bp,
                new_tomb.as_ref(),
                tokenizer,
            );
            let added_json: Vec<JsonVal> = diff
                .added_facts
                .iter()
                .map(|a| {
                    obj(vec![
                        ("fact_id", JsonVal::Str(a.fact_id.to_string())),
                        (
                            "text",
                            JsonVal::Str(a.decoded_text.clone().unwrap_or_default()),
                        ),
                    ])
                })
                .collect();
            let retracted_json: Vec<JsonVal> = diff
                .retracted_facts
                .iter()
                .map(|r| {
                    obj(vec![
                        ("fact_id", JsonVal::Str(r.fact_id.to_string())),
                        ("kind", JsonVal::Str(format!("{:?}", r.reason))),
                        (
                            "text",
                            JsonVal::Str(r.decoded_text.clone().unwrap_or_default()),
                        ),
                    ])
                })
                .collect();
            let shifts_json: Vec<JsonVal> = diff
                .value_and_temporal_shifts
                .iter()
                .map(|s| {
                    obj(vec![
                        ("old_fact_id", JsonVal::Str(s.old_fact_id.to_string())),
                        ("new_fact_id", JsonVal::Str(s.new_fact_id.to_string())),
                        ("kind", JsonVal::Str(format!("{:?}", s.shift_kind))),
                        (
                            "old_text",
                            JsonVal::Str(s.old_text.clone().unwrap_or_default()),
                        ),
                        (
                            "new_text",
                            JsonVal::Str(s.new_text.clone().unwrap_or_default()),
                        ),
                    ])
                })
                .collect();
            let contradictions_json: Vec<JsonVal> = diff
                .contradiction_candidates
                .iter()
                .map(|c| {
                    obj(vec![
                        ("fact_a", JsonVal::Str(c.left_fact_id.to_string())),
                        ("fact_b", JsonVal::Str(c.right_fact_id.to_string())),
                        ("kind", JsonVal::Str(format!("{:?}", c.kind))),
                        (
                            "text_a",
                            JsonVal::Str(c.left_text.clone().unwrap_or_default()),
                        ),
                        (
                            "text_b",
                            JsonVal::Str(c.right_text.clone().unwrap_or_default()),
                        ),
                    ])
                })
                .collect();

            Ok(obj(vec![
                ("added_count", JsonVal::UInt(diff.added_facts.len() as u64)),
                (
                    "retracted_count",
                    JsonVal::UInt(diff.retracted_facts.len() as u64),
                ),
                (
                    "shifts_count",
                    JsonVal::UInt(diff.value_and_temporal_shifts.len() as u64),
                ),
                (
                    "trust_promotions_count",
                    JsonVal::UInt(diff.trust_promotions.len() as u64),
                ),
                (
                    "contradictions_count",
                    JsonVal::UInt(diff.contradiction_candidates.len() as u64),
                ),
                (
                    "bpe_decodes",
                    JsonVal::UInt(diff.stats.bpe_decodes_performed as u64),
                ),
                ("added_facts", JsonVal::Arr(added_json)),
                ("retracted_facts", JsonVal::Arr(retracted_json)),
                ("value_and_temporal_shifts", JsonVal::Arr(shifts_json)),
                ("contradiction_candidates", JsonVal::Arr(contradictions_json)),
            ]))
        }

        "babelea_issue_proof" | "babelea/issue_proof" => {
            if !effective_toggles.bproof_verifier {
                return Err(
                    "Sigma feature 'bproof_verifier' is disabled by feature toggles".to_string(),
                );
            }
            let bsrc_bytes = load_bsrc_bytes_from_args(engine, args)?;
            let tree = BsrcMerkleTree::build(&bsrc_bytes);

            let day64 =
                parse_optional_day_arg(args, "as_of_day")?.unwrap_or_else(current_utc_day);
            let as_of_day = i32::try_from(day64)
                .map_err(|_| format!("'as_of_day' {day64} exceeds i32 bounds"))?;
            let min_trust_tier =
                parse_trust_tier_field(args, "min_trust_tier", TRUST_TIER_L1_CORROBORATED)?;
            let default_span_tier =
                parse_trust_tier_field(args, "default_span_trust_tier", min_trust_tier)?;
            let modality = parse_u8_field(args, "modality", 0)?;
            let conformal_alpha_q8 = if effective_toggles.conformal_packing {
                parse_u8_field(args, "conformal_alpha_q8", 13)?
            } else {
                0
            };
            let unsat_checked = if effective_toggles.unsat_gate {
                parse_bool_field(args, "unsat_checked", true)?
            } else {
                false
            };
            let manifest_gen = match args.get("manifest_gen") {
                None | Some(JsonVal::Null) => engine.manifest_generation(),
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| "invalid 'manifest_gen': expected unsigned integer".to_string())?,
            };
            let bind_engine_spans = parse_bool_field(args, "check_engine_liveness", true)?;

            let params = BproofIssueParams {
                manifest_gen,
                as_of_day,
                modality,
                conformal_alpha_q8,
                min_trust_tier,
                unsat_checked,
            };

            let mut coproc_hints_used: Vec<String> = Vec::new();
            let cert = if let Some(spans_val) =
                args.get("spans").filter(|v| !matches!(v, JsonVal::Null))
            {
                let spans_arr = spans_val
                    .as_arr()
                    .ok_or_else(|| "field 'spans' must be an array".to_string())?;
                if spans_arr.is_empty() {
                    return Err("field 'spans' must not be empty".to_string());
                }
                if spans_arr.len() > MAX_RPC_PROOF_BATCH {
                    return Err(format!(
                        "'spans' length {} exceeds maximum batch size {MAX_RPC_PROOF_BATCH}",
                        spans_arr.len()
                    ));
                }
                let mut inputs = Vec::with_capacity(spans_arr.len());
                for item in spans_arr {
                    let fid_val = item
                        .get("fact_id")
                        .ok_or_else(|| "each span entry requires 'fact_id'".to_string())?;
                    let fact_id = parse_fact_id_val(fid_val, "fact_id")?;
                    let byte_start = item
                        .get("byte_start")
                        .and_then(JsonVal::as_usize)
                        .ok_or_else(|| "each span entry requires integer 'byte_start'".to_string())?;
                    let byte_len = item
                        .get("byte_len")
                        .and_then(JsonVal::as_usize)
                        .ok_or_else(|| "each span entry requires integer 'byte_len'".to_string())?;
                    if byte_len == 0 {
                        return Err(format!(
                            "span for fact_id {fact_id} has zero 'byte_len'; empty spans are forbidden"
                        ));
                    }
                    let trust_tier =
                        parse_trust_tier_field(item, "trust_tier", default_span_tier)?;
                    if bind_engine_spans {
                        if !engine.is_fact_alive(fact_id) {
                            return Err(format!(
                                "fact_id {fact_id} not found or already revoked in engine"
                            ));
                        }
                        let (eng_s, eng_e) =
                            lookup_engine_fact_span(engine, fact_id).ok_or_else(|| {
                                format!(
                                    "fact_id {fact_id} has no verbatim .bsrc provenance span"
                                )
                            })?;
                        if eng_s != byte_start || (eng_e - eng_s) != byte_len {
                            return Err(format!(
                                "span ({byte_start}..+{byte_len}) does not match engine provenance span ({eng_s}..{eng_e}) for fact_id {fact_id}"
                            ));
                        }
                        if !check_fact_bitemporal_window(engine, fact_id, as_of_day) {
                            return Err(format!(
                                "fact_id {fact_id} is outside bitemporal validity window at as_of_day {as_of_day}"
                            ));
                        }
                    }
                    inputs.push(BproofSpanInput {
                        fact_id,
                        byte_start,
                        byte_len,
                        trust_tier,
                    });
                }
                BproofCertificate::issue(&tree, params, &inputs).map_err(|e| e.to_string())?
            } else if let Some(fid_val) = args
                .get("fact_ids")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let fid_arr = fid_val
                    .as_arr()
                    .ok_or_else(|| "field 'fact_ids' must be an array".to_string())?;
                if fid_arr.is_empty() {
                    return Err("field 'fact_ids' must not be empty".to_string());
                }
                if fid_arr.len() > MAX_RPC_PROOF_BATCH {
                    return Err(format!(
                        "'fact_ids' length {} exceeds maximum batch size {MAX_RPC_PROOF_BATCH}",
                        fid_arr.len()
                    ));
                }
                let mut fact_tiers = Vec::with_capacity(fid_arr.len());
                for fv in fid_arr {
                    let fid = parse_fact_id_val(fv, "fact_id")?;
                    fact_tiers.push((fid, default_span_tier));
                }
                BproofCertificate::issue_from_engine(engine, &tree, params, &fact_tiers)
                    .map_err(|e| e.to_string())?
            } else if let Some(q_val) =
                args.get("query").filter(|v| !matches!(v, JsonVal::Null))
            {
                let query = q_val
                    .as_str()
                    .ok_or_else(|| "field 'query' must be a string".to_string())?;
                if query.trim().is_empty() {
                    return Err("field 'query' must not be empty".to_string());
                }
                let top_k = match args.get("top_k") {
                    None | Some(JsonVal::Null) => 16,
                    Some(v) => v
                        .as_usize()
                        .ok_or_else(|| "invalid 'top_k': expected positive integer".to_string())?
                        .clamp(1, MAX_TOP_K),
                };
                let budget = match args.get("budget_tokens") {
                    None | Some(JsonVal::Null) => 256,
                    Some(v) => v
                        .as_usize()
                        .ok_or_else(|| {
                            "invalid 'budget_tokens': expected positive integer".to_string()
                        })?
                        .clamp(1, MAX_BUDGET_TOKENS),
                };
                let mut anchors = str_list(args.get("anchors"));
                if effective_toggles.associative_coprocessor && coprocessor.is_attached() {
                    for hint in coprocessor.suggest_seeds(query, 8) {
                        if !anchors.contains(&hint.surface) {
                            coproc_hints_used.push(hint.surface.clone());
                            anchors.push(hint.surface);
                        }
                    }
                }
                let effective_query = if coproc_hints_used.is_empty() {
                    query.to_string()
                } else {
                    format!("{query} {}", coproc_hints_used.join(" "))
                };
                let (hits, stats) =
                    engine.search(tokenizer, &effective_query, &anchors, None, top_k);
                let eligible_hits: Vec<_> = hits
                    .into_iter()
                    .filter(|h| {
                        check_fact_bitemporal_window(engine, h.fact_id, as_of_day)
                            && lookup_engine_fact_span(engine, h.fact_id)
                                .is_some_and(|(s, e)| e > s && e <= bsrc_bytes.len())
                    })
                    .collect();
                let packed = engine.pack_hits(tokenizer, &eligible_hits, budget, 0.0, stats);
                if packed.hits.is_empty() {
                    return Err(format!(
                        "no .bsrc-backed live facts matched query within as_of_day {as_of_day} validity window; refusing to issue empty proof"
                    ));
                }
                let fact_tiers: Vec<(FactId, u8)> = packed
                    .hits
                    .iter()
                    .map(|h| (h.fact_id, default_span_tier))
                    .collect();
                BproofCertificate::issue_from_engine(engine, &tree, params, &fact_tiers)
                    .map_err(|e| e.to_string())?
            } else {
                return Err(
                    "missing proof target: provide non-empty 'fact_ids', 'query', or 'spans'"
                        .to_string(),
                );
            };

            let wire_bytes = cert.to_bytes();
            let commitment_hex = hex_encode_32(&cert.commitment_digest());
            if let Some(out_raw) = args
                .get("out_proof_path")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let Some(out_s) = out_raw.as_str() else {
                    return Err("field 'out_proof_path' must be a string".to_string());
                };
                let out_path =
                    resolve_bound_sidecar_path(engine, out_s, "out_proof_path", "bproof")?;
                crate::bpack::write_atomic_bytes(&out_path, &wire_bytes)
                    .map_err(|e| format!("failed to write bound .bproof: {e}"))?;
            }

            Ok(obj(vec![
                ("certificate_hex", JsonVal::Str(hex_encode(&wire_bytes))),
                ("commitment_digest_hex", JsonVal::Str(commitment_hex)),
                ("header_bytes", JsonVal::UInt(BPROOF_HEADER_BYTES as u64)),
                ("total_bytes", JsonVal::UInt(wire_bytes.len() as u64)),
                (
                    "bsrc_merkle_root_hex",
                    JsonVal::Str(hex_encode_32(&cert.header.bsrc_merkle_root)),
                ),
                ("bsrc_num_pages", JsonVal::UInt(cert.header.bsrc_num_pages as u64)),
                ("manifest_gen", JsonVal::UInt(cert.header.manifest_gen)),
                ("as_of_day", JsonVal::Num(cert.header.as_of_day as f64)),
                ("min_trust_tier", JsonVal::UInt(cert.header.min_trust_tier as u64)),
                ("unsat_checked", JsonVal::Bool(cert.header.unsat_checked != 0)),
                ("num_spans", JsonVal::UInt(cert.header.num_spans as u64)),
                (
                    "coprocessor_hints_used",
                    JsonVal::Arr(coproc_hints_used.into_iter().map(JsonVal::Str).collect()),
                ),
            ]))
        }

        "babelea_verify_proof" | "babelea/verify_proof" => {
            if !effective_toggles.bproof_verifier {
                return Err(
                    "Sigma feature 'bproof_verifier' is disabled by feature toggles".to_string(),
                );
            }
            let cert_bytes = if let Some(cert_val) = args
                .get("certificate_hex")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let hex_s = cert_val
                    .as_str()
                    .ok_or_else(|| "field 'certificate_hex' must be a hex string".to_string())?;
                hex_decode(hex_s).map_err(|e| format!("invalid 'certificate_hex': {e}"))?
            } else if let Some(raw_p) = args
                .get("proof_path")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let Some(p_str) = raw_p.as_str() else {
                    return Err("field 'proof_path' must be a string".to_string());
                };
                let path = resolve_bound_sidecar_path(engine, p_str, "proof_path", "bproof")?;
                std::fs::read(&path).map_err(|e| format!("failed to read bound .bproof: {e}"))?
            } else {
                return Err(
                    "missing proof certificate: provide 'certificate_hex' or bound 'proof_path'"
                        .to_string(),
                );
            };

            let cert = BproofCertificate::from_bytes(&cert_bytes)
                .map_err(|e| format!("malformed BproofCertificate: {e}"))?;
            let bsrc_bytes = load_bsrc_bytes_from_args(engine, args)?;

            let expected_merkle_root = match args.get("expected_merkle_root_hex") {
                None | Some(JsonVal::Null) => None,
                Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
                Some(JsonVal::Str(s)) => Some(
                    hex_decode_32(s)
                        .map_err(|e| format!("invalid 'expected_merkle_root_hex': {e}"))?,
                ),
                Some(_) => {
                    return Err("'expected_merkle_root_hex' must be a hex string".to_string())
                }
            };
            let expected_commitment_digest = match args.get("expected_commitment_hex") {
                None | Some(JsonVal::Null) => None,
                Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
                Some(JsonVal::Str(s)) => Some(
                    hex_decode_32(s)
                        .map_err(|e| format!("invalid 'expected_commitment_hex': {e}"))?,
                ),
                Some(_) => {
                    return Err("'expected_commitment_hex' must be a hex string".to_string())
                }
            };

            let expected_manifest_gen = match args.get("expected_manifest_gen") {
                None | Some(JsonVal::Null) => None,
                Some(v) => Some(
                    v.as_u64()
                        .ok_or_else(|| "invalid 'expected_manifest_gen'".to_string())?,
                ),
            };
            let required_as_of_day = match parse_optional_day_arg(args, "required_as_of_day")? {
                Some(d) => Some(
                    i32::try_from(d)
                        .map_err(|_| format!("'required_as_of_day' {d} exceeds i32 bounds"))?,
                ),
                None => None,
            };
            let required_min_trust_tier =
                parse_trust_tier_field(args, "required_min_trust_tier", 0)?;
            let require_unsat_checked =
                parse_bool_field(args, "require_unsat_checked", false)?;
            let max_conformal_alpha_q8 = match args.get("max_conformal_alpha_q8") {
                None | Some(JsonVal::Null) => None,
                Some(_) => Some(parse_u8_field(args, "max_conformal_alpha_q8", 255)?),
            };
            let check_liveness = parse_bool_field(args, "check_engine_liveness", true)?;
            let enforce_bitemporal_window =
                parse_bool_field(args, "enforce_bitemporal_window", check_liveness)?;
            let full_source_audit = parse_bool_field(args, "full_source_audit", true)?;

            let mut revoked_ids = Vec::new();
            if let Some(rev_val) = args
                .get("revoked_fact_ids")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let arr = rev_val
                    .as_arr()
                    .ok_or_else(|| "field 'revoked_fact_ids' must be an array".to_string())?;
                if arr.len() > MAX_RPC_PROOF_BATCH {
                    return Err(format!(
                        "'revoked_fact_ids' length {} exceeds maximum list size {MAX_RPC_PROOF_BATCH}",
                        arr.len()
                    ));
                }
                revoked_ids.reserve(arr.len());
                for item in arr {
                    revoked_ids.push(parse_fact_id_val(item, "revoked_fact_ids")?);
                }
            }

            let mut live_tiers = Vec::new();
            if let Some(tiers_val) = args
                .get("live_trust_tiers")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let map = tiers_val
                    .as_obj()
                    .ok_or_else(|| "field 'live_trust_tiers' must be a JSON object".to_string())?;
                if map.len() > MAX_RPC_PROOF_BATCH {
                    return Err(format!(
                        "'live_trust_tiers' length {} exceeds maximum map size {MAX_RPC_PROOF_BATCH}",
                        map.len()
                    ));
                }
                live_tiers.reserve(map.len());
                for (k, v) in map {
                    let fid: u64 = k
                        .parse()
                        .map_err(|_| format!("invalid FactId key '{k}' in 'live_trust_tiers'"))?;
                    let tier_u64 = v.as_u64().ok_or_else(|| {
                        format!("invalid tier for FactId '{k}' in 'live_trust_tiers'")
                    })?;
                    let tier = u8::try_from(tier_u64)
                        .map_err(|_| format!("trust tier {tier_u64} exceeds u8"))?;
                    if tier > TRUST_TIER_L3_SOVEREIGN {
                        return Err(format!(
                            "trust tier {tier} for FactId '{k}' exceeds valid Biba range 0..={TRUST_TIER_L3_SOVEREIGN}"
                        ));
                    }
                    live_tiers.push((fid, tier));
                }
            }

            let verify_ctx = BproofVerifyContext {
                expected_merkle_root,
                expected_commitment_digest,
                expected_manifest_gen,
                required_as_of_day,
                required_min_trust_tier,
                require_unsat_checked,
                max_conformal_alpha_q8,
                engine: if check_liveness { Some(engine) } else { None },
                revoked_fact_ids: &revoked_ids,
                live_trust_tiers: &live_tiers,
                expected_fact_spans: &[],
                enforce_bitemporal_window,
                full_source_audit,
            };

            let report = verify_bproof_offline(&cert, &bsrc_bytes, &verify_ctx);
            let elapsed_us = (report.elapsed_us() * 1000.0).round() / 1000.0;
            Ok(obj(vec![
                ("valid", JsonVal::Bool(report.valid)),
                (
                    "failure_code",
                    match &report.reject_reason {
                        Some(r) => JsonVal::Str(r.code().to_string()),
                        None => JsonVal::Null,
                    },
                ),
                ("verified_spans", JsonVal::UInt(report.verified_spans as u64)),
                ("elapsed_ns", JsonVal::UInt(report.elapsed_ns)),
                ("elapsed_us", JsonVal::Num(elapsed_us)),
                ("within_100us_sla", JsonVal::Bool(report.elapsed_us() < 100.0)),
                ("manifest_gen", JsonVal::UInt(cert.header.manifest_gen)),
                ("as_of_day", JsonVal::Num(cert.header.as_of_day as f64)),
                (
                    "bsrc_merkle_root_hex",
                    JsonVal::Str(hex_encode_32(&cert.header.bsrc_merkle_root)),
                ),
                (
                    "commitment_digest_hex",
                    JsonVal::Str(hex_encode_32(&cert.commitment_digest())),
                ),
            ]))
        }

        "babelea_sigma_capabilities" | "babelea/sigma_capabilities" => {
            let coproc_active =
                effective_toggles.associative_coprocessor && coprocessor.is_attached();
            let (probe_hints, probe_surprise) =
                if let Some(q) = args.get("probe_query").and_then(JsonVal::as_str) {
                    if coproc_active {
                        let hints = coprocessor
                            .suggest_seeds(q, 8)
                            .into_iter()
                            .map(|h| {
                                obj(vec![
                                    ("surface", JsonVal::Str(h.surface)),
                                    (
                                        "boost_weight",
                                        JsonVal::Num((h.boost_weight * 1000.0).round() / 1000.0),
                                    ),
                                    (
                                        "surprise_score",
                                        JsonVal::Num((h.surprise_score * 1000.0).round() / 1000.0),
                                    ),
                                ])
                            })
                            .collect();
                        let surp = (coprocessor.score_surprise(q) * 1000.0).round() / 1000.0;
                        (hints, JsonVal::Num(surp))
                    } else {
                        (Vec::new(), JsonVal::Num(0.0))
                    }
                } else {
                    (Vec::new(), JsonVal::Null)
                };

            Ok(obj(vec![
                ("sigma_phase", JsonVal::UInt(9)),
                ("protocol", JsonVal::Str("babelea-sigma/1.0".to_string())),
                ("bproof_header_bytes", JsonVal::UInt(BPROOF_HEADER_BYTES as u64)),
                ("bproof_span_bytes", JsonVal::UInt(BPROOF_SPAN_BYTES as u64)),
                ("bproof_page_bytes", JsonVal::UInt(BPROOF_PAGE_SIZE as u64)),
                ("bound_bpack", JsonVal::Bool(engine.bpack_path().is_some())),
                ("bound_mem_repo", JsonVal::Bool(engine.mem_repo().is_some())),
                ("feature_toggles", effective_toggles.to_json()),
                (
                    "coprocessor",
                    obj(vec![
                        ("name", JsonVal::Str(coprocessor.name().to_string())),
                        ("attached", JsonVal::Bool(coprocessor.is_attached())),
                        ("active", JsonVal::Bool(coproc_active)),
                        (
                            "resident_bytes",
                            JsonVal::UInt(coprocessor.resident_bytes() as u64),
                        ),
                        ("probe_hints", JsonVal::Arr(probe_hints)),
                        ("probe_surprise", probe_surprise),
                    ]),
                ),
                (
                    "methods",
                    JsonVal::Arr(
                        [
                            "babelea_codex_locate",
                            "babelea_what_if",
                            "babelea_verify_claims",
                            "babelea_epistemic_diff",
                            "babelea_issue_proof",
                            "babelea_verify_proof",
                            "babelea_sigma_capabilities",
                            "babelea_sigma_bench",
                        ]
                        .into_iter()
                        .map(|m| JsonVal::Str(m.to_string()))
                        .collect(),
                    ),
                ),
            ]))
        }

        "babelea_sigma_bench" | "babelea/sigma_bench" => {
            if !effective_toggles.benchmark_suite {
                return Err(
                    "Sigma feature 'benchmark_suite' is disabled by feature toggles".to_string(),
                );
            }
            let seed = match args.get("seed") {
                None | Some(JsonVal::Null) => DEFAULT_SIGMA_BENCH_SEED,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| "invalid 'seed': expected unsigned 64-bit integer".to_string())?,
            };
            Ok(super::sigma_bench::run_sigma_benchmark_suite(seed).to_json())
        }

        other => Err(format!("unknown Sigma RPC method '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_coprocessor_is_zero_overhead_and_toggles_parse_env_and_json() {
        let null_c = NullCoprocessor;
        assert_eq!(null_c.name(), "null");
        assert!(!null_c.is_attached());
        assert_eq!(null_c.resident_bytes(), 0);
        assert!(null_c.suggest_seeds("reactor pressure", 4).is_empty());
        assert_eq!(null_c.score_surprise("reactor pressure"), 0.0);

        let toggles = SigmaFeatureToggles::from_env_pairs([
            ("BABELEA_SIGMA_VOCAB_MASK", "false"),
            ("BABELEA_SIGMA_BENCH", "0"),
            ("BABELEA_SIGMA_BPROOF", "true"),
        ]);
        assert!(toggles.bproof_verifier);
        assert!(!toggles.vocab_mask);
        assert!(!toggles.benchmark_suite);

        let override_json =
            super::super::parse_json(r#"{"vocab_mask":true,"unsat_gate":false}"#).unwrap();
        let merged = toggles.with_json_overrides(Some(&override_json)).unwrap();
        assert!(merged.vocab_mask);
        assert!(!merged.unsat_gate);
    }
}
