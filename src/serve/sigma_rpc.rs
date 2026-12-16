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
use crate::bpack::{Bpack, Tombstone};
use crate::code::what_if::{
    analyze_counterfactual_what_if_with_tokenizer, CounterfactualWorkspace, DecisionMemoryRecord,
    HypotheticalChange, SpecConstraintRecord, WhatIfConfig,
};
use crate::code::{atomize_rust, CodeFactOptions, Symbol};
use crate::fact::FactId;
use crate::federated::epistemic_diff::diff_bpacks_with_tokenizer;
use crate::ingest::biba_manifest::TrustTier as BibaTrustTier;
use crate::overlay::{OverlayEngine, OverlayHit, OverlaySource};
use crate::reasoning::concept_csr::expand_cross_lingual_query_anchors;
use crate::reasoning::reason_over_pack;
use crate::repack::modality::{classify_query_modality, QueryModality};
use crate::serialize::evidence_frame::{
    serialize_evidence_frame, EvidenceCandidate, EvidenceFrame, FrameStatus,
    TrustTier as FrameTrustTier,
};
use crate::serialize::subclaim_repair::{RepairMode, SubClaimRepair};
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

/// Maximum batch size for `spans`, `fact_ids`, `revoked_fact_ids`, and `live_trust_tiers` in RPC calls.
pub const MAX_RPC_PROOF_BATCH: usize = 4096;

// ---------------------------------------------------------------------------
// Runtime SigmaFeatureToggles (JSON & environment parsing)
// ---------------------------------------------------------------------------

/// Per-feature runtime enable/disable toggles for Babelea Sigma capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SigmaFeatureToggles {
    pub bproof_verifier: bool,
    pub conformal_packing: bool,
    pub unsat_gate: bool,
    pub epistemic_git: bool,
}

impl Default for SigmaFeatureToggles {
    fn default() -> Self {
        Self {
            bproof_verifier: true,
            conformal_packing: true,
            unsat_gate: true,
            epistemic_git: true,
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
            "BABELEA_SIGMA_CONFORMAL",
            "BABELEA_SIGMA_UNSAT",
            "BABELEA_SIGMA_EPISTEMIC_GIT",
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
                "BABELEA_SIGMA_CONFORMAL" => t.conformal_packing = flag,
                "BABELEA_SIGMA_UNSAT" => t.unsat_gate = flag,
                "BABELEA_SIGMA_EPISTEMIC_GIT" => t.epistemic_git = flag,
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
                "bproof_verifier" => out.bproof_verifier &= b,
                "conformal_packing" => out.conformal_packing &= b,
                "unsat_gate" => out.unsat_gate &= b,
                "epistemic_git" => out.epistemic_git &= b,
                unknown => return Err(format!("unknown Sigma feature toggle '{unknown}'")),
            }
        }
        Ok(out)
    }

    pub fn to_json(&self) -> JsonVal {
        obj(vec![
            ("bproof_verifier", JsonVal::Bool(self.bproof_verifier)),
            ("conformal_packing", JsonVal::Bool(self.conformal_packing)),
            ("unsat_gate", JsonVal::Bool(self.unsat_gate)),
            ("epistemic_git", JsonVal::Bool(self.epistemic_git)),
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

fn request_tree(
    engine: &OverlayEngine,
    args: &JsonVal,
    bound: bool,
) -> Result<std::sync::Arc<BsrcMerkleTree>, String> {
    let text = args
        .get("bsrc_text")
        .filter(|v| !matches!(v, JsonVal::Null));
    let hex = args.get("bsrc_hex").filter(|v| !matches!(v, JsonVal::Null));
    if !bound {
        if args.get("bsrc_path").is_some() {
            return Err("detached proofs require inline bytes".into());
        }
        let tree = match (text, hex) {
            (Some(JsonVal::Str(s)), None) => BsrcMerkleTree::build(s.as_bytes()),
            (None, Some(JsonVal::Str(s))) => {
                BsrcMerkleTree::build(&hex_decode(s).map_err(|e| e.to_string())?)
            }
            _ => return Err("detached proofs require either bsrc_text or bsrc_hex".into()),
        };
        return Ok(std::sync::Arc::new(tree));
    }
    if text.is_some() || hex.is_some() {
        return Err(
            "engine proofs require the bound .bsrc; use explicit detached mode for inline text"
                .into(),
        );
    }
    if let Some(raw) = args
        .get("bsrc_path")
        .filter(|v| !matches!(v, JsonVal::Null))
    {
        let path = resolve_bound_sidecar_path(
            engine,
            raw.as_str().ok_or("expected string bsrc_path")?,
            "bsrc_path",
            "bsrc",
        )?;
        if normalize_for_compare(&path)
            != engine
                .bpack_path()
                .and_then(|p| normalize_for_compare(&p.with_extension("bsrc")))
        {
            return Err("source path differs from the bound .bsrc".into());
        }
    }
    engine
        .proof_tree()
        .map_err(|e| format!("{e}; symlink sidecars are forbidden"))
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
            "Look up indexed code and evidence by query, symbol or exact fact ID across mounted packs.",
            vec![
                ("query", "string", "Natural-language or identifier query."),
                ("symbol","string","Qualified or bare symbol."),
                ("fact_id","string","Exact decimal or hexadecimal fact ID."),
                ("budget_tokens", "integer", "Exact BPE token budget for EvidenceFrame + Stigmergy premise (default 384, max 131072)."),
                ("top_k", "integer", "Candidate pool size per shard/wave (default 24, max 4096)."),
                ("max_waves", "integer", "Maximum Stigmergic Blackboard relay waves across Memory -> Code -> Knowledge (1..5, default 3)."),
                ("as_of_day", "integer", "Optional Unix day anchor for bitemporal validity evaluation."),
                ("anchors", "array", "Optional extra anchor phrases to seed Wave-1 retrieval."),
            ],
            &[],
        ),
        tool_schema(
            "babelea_what_if",
            "Check proposed constraint or signature changes against indexed specifications, callers and decision records.",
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
            "Check draft claims against supplied or retrieved spans and return violations and repairs.",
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
            "Compare two packs and their tombstones for additions, removals, shifts, promotions and contradictions.",
            vec![
                ("old_bpack_path", "string", "Old .bpack filename inside the server's bound .bpack directory."),
                ("new_bpack_path", "string", "New .bpack filename inside the server's bound .bpack directory (defaults to the server's bound .bpack if omitted)."),
            ],
            &["old_bpack_path"],
        ),
        tool_schema(
            "babelea_issue_proof",
            "Issue a certificate binding source spans, trust tiers and optional constraint checks to a Merkle root.",
            vec![
                ("bsrc_text", "string", "Inline UTF-8 source text for a detached proof."),
                ("bsrc_hex", "string", "Hex-encoded source bytes for a detached proof."),
                ("bsrc_path", "string", "Optional .bsrc filename inside the server's bound .bpack directory."),
                ("query", "string", "Optional query to retrieve and seal matching live .bsrc-backed facts."),
                ("fact_ids", "array", "Optional non-empty list of 64-bit decimal FactId strings to seal (max 4096)."),
                ("spans", "array", "Explicit fact IDs and byte ranges. Required for detached proofs."),
                ("out_proof_path", "string", "Optional .bproof filename in the bound directory."),
                ("as_of_day", "integer", "Optional Unix day anchor (defaults to current UTC day)."),
                ("min_trust_tier", "integer", "Minimum Biba trust tier (0..=4, default 2 = L1)."),
                ("default_span_trust_tier", "integer", "Default tier for detached spans only. Engine proofs use authenticated shard tiers."),
                ("check_engine_liveness","boolean","Use the bound engine by default. Set false with inline source and explicit spans for a detached proof."),
                ("modality", "integer", "Modality tag (0..=255, default 0)."),
                ("conformal_alpha_q8", "integer", "Conformal risk alpha in Q0.8 (0..=255, default 13)."),
                ("unsat_checked", "boolean", "Request constraint extraction and a satisfiability check (default false)."),
            ],
            &[],
        ),
        tool_schema(
            "babelea_verify_proof",
            "Verify source inclusion, live fact bindings, trust and temporal policy, or inspect a detached proof.",
            vec![
                ("certificate_hex", "string", "Hex-encoded BproofCertificate wire bytes."),
                ("proof_path", "string", "Optional .bproof filename inside the server's bound .bpack directory."),
                ("bsrc_text", "string", "Inline UTF-8 source text for a detached proof."),
                ("bsrc_hex", "string", "Hex-encoded source bytes for a detached proof."),
                ("bsrc_path", "string", "Optional .bsrc filename inside the server's bound .bpack directory."),
                ("expected_merkle_root_hex", "string", "Optional 64-char hex expected 256-bit Merkle root."),
                ("expected_commitment_hex", "string", "Optional 64-char hex expected 256-bit envelope commitment digest."),
                ("expected_manifest_gen", "integer", "Optional expected manifest generation."),
                ("required_as_of_day", "integer", "Optional required bitemporal Unix day."),
                ("required_min_trust_tier", "integer", "Minimum required Biba trust tier (0..=4, default 0)."),
                ("require_unsat_checked", "boolean", "Require authenticated unsat_checked == 1 (default false)."),
                ("check_engine_liveness", "boolean", "Check live tombstone/supersession/span-binding state in resident OverlayEngine (default true)."),
                ("full_source_audit", "boolean", "Rehash every source page. Engine proofs reuse the verified tree by default."),
            ],
            &[],
        ),
        tool_schema(
            "babelea_sigma_capabilities",
            "Inspect protocol capabilities.",
            vec![],
            &[],
        ),
    ];
    schemas.extend(research_schemas());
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
        "Append a host-bound proposal, audit, withdrawal or observational report. Anonymous callers may only report. Machine checks are host CLI only.",
        vec![
            ledger,
            ("action", "string", "propose, challenge, accept, withdraw or report (default)."),
            ("subject_sha256", "string", "SHA-256 of the proposed subject."),
            ("answers", "array", "Exact pending challenge epochs."),
            ("proposal", "string", "Target proposal epoch."),
            ("objection", "string", "Challenge text."),
            ("outcome", "string", "Reports allow env_fail, inconclusive or counterexample_candidate."),
            ("artifact_sha256", "string", "Optional report artifact digest."),
            ("note", "string", "Report details or proposal response."),
        ],
        &[],
    );
    let mut inspect = tool_schema(
        "babelea_research_inspect_claim",
        "Inspect a verbatim occurrence, its dependencies and full event history.",
        vec![ledger],
        &[],
    );
    for tool in [&mut record, &mut inspect] {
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
        props.insert(
            "occ_ids".into(),
            obj(vec![
                ("type", JsonVal::Str("array".into())),
                ("items", occ.clone()),
                ("minItems", JsonVal::UInt(1)),
                ("maxItems", JsonVal::UInt(128)),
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
    let mut tools = vec![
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
        tool_schema(
            "babelea_research_compose",
            "Check the dense-real fragment of mandatory guards and return an inclusion-minimal conflict core.",
            vec![
                ledger,
                ("roots", "array", "2..32 distinct root occurrence IDs."),
                ("aliases", "array", "Groups of equivalent bound symbols."),
                ("confirmed_atoms", "array", "Hypothetical real constraints with source occurrence IDs."),
                ("scopes", "array", "Typed experimental conditions by source occurrence."),
            ],
            &["roots"],
        ),
        tool_schema(
            "babelea_research_frontier",
            "Rank checks, retries and challenge resolutions over mandatory dependencies.",
            vec![
                ledger,
                ("targets", "array", "Optional target occurrence IDs."),
                ("requires", "array", "Explicit conjunctive prerequisite edges."),
                ("limit", "integer", "1..100 actions."),
            ],
            &[],
        ),
    ];
    let object = |fields: Vec<(&str, JsonVal)>| {
        let required = fields
            .iter()
            .map(|(k, _)| JsonVal::Str((*k).into()))
            .collect();
        obj(vec![
            ("type", JsonVal::Str("object".into())),
            ("properties", obj(fields)),
            ("required", JsonVal::Arr(required)),
            ("additionalProperties", JsonVal::Bool(false)),
        ])
    };
    let text = obj(vec![("type", JsonVal::Str("string".into()))]);
    let binding = object(vec![
        ("slot", text.clone()),
        ("dimension", text.clone()),
        ("value", text.clone()),
    ]);
    let symbol = object(vec![("binder_occ", occ.clone()), ("symbol", text.clone())]);
    let scalar = obj(vec![(
        "oneOf",
        JsonVal::Arr(vec![
            object(vec![("decimal", text.clone())]),
            object(vec![("symbol", symbol.clone())]),
        ]),
    )]);
    let atom = object(vec![
        ("occ_id", occ.clone()),
        ("lhs", scalar.clone()),
        (
            "op",
            obj(vec![(
                "enum",
                JsonVal::Arr(
                    ["lt", "le", "eq", "ne"]
                        .into_iter()
                        .map(|s| JsonVal::Str(s.into()))
                        .collect(),
                ),
            )]),
        ),
        ("rhs", scalar),
    ]);
    for tool in &mut tools {
        let JsonVal::Obj(t) = tool else {
            unreachable!()
        };
        let Some(JsonVal::Obj(input)) = t.get_mut("inputSchema") else {
            unreachable!()
        };
        let Some(JsonVal::Obj(props)) = input.get_mut("properties") else {
            unreachable!()
        };
        props.insert(
            "snapshot".into(),
            object(vec![
                ("shard_sha256", text.clone()),
                ("ledger_head_sha256", text.clone()),
            ]),
        );
        props.insert(
            "scope".into(),
            obj(vec![
                (
                    "type",
                    JsonVal::Arr(vec![
                        JsonVal::Str("string".into()),
                        JsonVal::Str("array".into()),
                    ]),
                ),
                ("items", binding.clone()),
                (
                    "description",
                    JsonVal::Str(
                        "Explicit slot.dimension=value assignments or an array of bindings.".into(),
                    ),
                ),
            ]),
        );
        for field in [
            "aliases",
            "confirmed_atoms",
            "scopes",
            "requires",
            "roots",
            "targets",
            "answers",
        ] {
            if let Some(JsonVal::Obj(prop)) = props.get_mut(field) {
                prop.insert(
                    "items".into(),
                    match field {
                        "roots" | "targets" | "answers" => occ.clone(),
                        "aliases" => obj(vec![
                            ("type", JsonVal::Str("array".into())),
                            ("items", symbol.clone()),
                        ]),
                        "scopes" => {
                            object(vec![("occ_id", occ.clone()), ("binding", binding.clone())])
                        }
                        "confirmed_atoms" => atom.clone(),
                        "requires" => {
                            object(vec![("claim", occ.clone()), ("premise", occ.clone())])
                        }
                        _ => unreachable!(),
                    },
                );
            }
        }
    }
    tools.push(tool_schema(
        "babelea_research_diff",
        "Compare two research packs in the bound directory and list revisions needing recheck.",
        vec![
            ("old_bpack_path", "string", "Earlier .bpack filename."),
            (
                "new_bpack_path",
                "string",
                "Current .bpack filename. Defaults to the bound pack.",
            ),
            (
                "ledger_path",
                "string",
                "Optional .jsonl or .bledger file containing proof history.",
            ),
        ],
        &["old_bpack_path"],
    ));
    tools
}

fn parse_occ_id_val(value: &JsonVal, field: &str) -> Result<u64, String> {
    match value {
        JsonVal::UInt(id) => Some(*id),
        JsonVal::Str(id) => crate::research::parse_occ_id(id),
        _ => None,
    }
    .ok_or_else(|| format!("invalid '{field}': expected unsigned 64-bit integer, decimal string or 0x/0X hexadecimal string"))
}

pub(super) fn research_method(method: &str) -> Option<&str> {
    let name = method
        .strip_prefix("babelea_research_")
        .or_else(|| method.strip_prefix("babelea/research_"))?;
    matches!(
        name,
        "query" | "record_witness" | "inspect_claim" | "compose" | "frontier" | "diff"
    )
    .then_some(name)
}

fn research_rpc<T: Tokenizer>(
    engine: &OverlayEngine,
    tok: &T,
    method: &str,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    use crate::research::{
        ledger::{Actor, Scope},
        ClaimRevision, QueryOptions,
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
    if method == "diff" {
        use crate::research::{research_diff, EvidenceLedger, ResearchIndex};
        let fields = args.as_obj().ok_or("expected arguments")?;
        if fields.keys().any(|k| {
            !matches!(
                k.as_str(),
                "old_bpack_path"
                    | "new_bpack_path"
                    | "old"
                    | "new"
                    | "ledger_path"
                    | "ledger"
                    | "toggles"
            )
        }) {
            return Err("unexpected research diff field".into());
        }
        let read_path =
            |key: &str, alias: &str| match (fields.contains_key(key), fields.contains_key(alias)) {
                (true, true) => Err(format!("duplicate {key}")),
                (true, false) => string(key).map(Some),
                (false, true) => string(alias).map(Some),
                _ => Ok(None),
            };
        let open = |raw: &str| {
            let pack = resolve_bound_sidecar_path(engine, raw, "bpack_path", "bpack")?;
            for ext in ["bres", "bsrc", "btomb"] {
                let side = pack.with_extension(ext);
                resolve_bound_sidecar_path(
                    engine,
                    side.to_str().ok_or("invalid sidecar path")?,
                    ext,
                    ext,
                )?;
            }
            ResearchIndex::open(&pack)
        };
        let old = open(read_path("old_bpack_path", "old")?.ok_or("missing old_bpack_path")?)?;
        let new = open(read_path("new_bpack_path", "new")?.unwrap_or(name))?;
        let ledger = match read_path("ledger_path", "ledger")? {
            Some(raw) => {
                let ext = if raw.ends_with(".bledger") {
                    "bledger"
                } else {
                    "jsonl"
                };
                EvidenceLedger::open(&resolve_bound_sidecar_path(
                    engine,
                    raw,
                    "ledger_path",
                    ext,
                )?)?
            }
            None => EvidenceLedger::default(),
        };
        return Ok(research_diff(&old, &new, &ledger));
    }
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
    let mut cache = engine
        .research
        .lock()
        .map_err(|_| "research cache unavailable")?;
    let idx = cache.index(&path, engine)?;
    let ledger = &mut cache.ledger;
    let mut fields = args.as_obj().ok_or("expected arguments")?.clone();
    for key in [
        "bsrc_path",
        "bres_path",
        "bpack_path",
        "bound_bpack_path",
        "ledger_path",
        "ledger_file",
        "ledger",
        "toggles",
    ] {
        fields.remove(key);
    }
    if let Some(revision) = fields.remove("revision") {
        if !matches!(method, "record_witness" | "inspect_claim") {
            return Err("unexpected revision".into());
        }
        for (key, v) in revision.as_obj().ok_or("invalid revision")? {
            if !matches!(key.as_str(), "scope" | "occ_ids")
                || fields.insert(key.clone(), v.clone()).is_some()
            {
                return Err("invalid revision field".into());
            }
        }
    }
    let scope = Scope::parse(fields.remove("scope").as_ref())?;
    let expected = fields.remove("snapshot");
    if method != "record_witness" || expected.is_some() {
        ledger.reload(&ledger_path)?
    }
    let view = idx
        .view(ledger, scope.clone())
        .with_overlay(engine.tombstone());
    if expected.as_ref().is_some_and(|v| *v != view.snapshot()) {
        return Err("stale research snapshot".into());
    }
    match method {
        "compose" => return view.compose(&JsonVal::Obj(fields)),
        "frontier" => return view.frontier(&JsonVal::Obj(fields)),
        _ => {}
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
        if fields
            .keys()
            .any(|k| !matches!(k.as_str(), "query" | "mode" | "budget_tokens" | "top_k"))
        {
            return Err("unknown query field".into());
        }
        let rendered = view.query(query, options, tok);
        return Ok(obj(vec![
            (
                "total_tokens",
                JsonVal::UInt(tok.encode_text(&rendered).len() as u64),
            ),
            ("snapshot", view.snapshot()),
            ("rendered", JsonVal::Str(rendered)),
            ("ledger_epoch", JsonVal::UInt(ledger.epoch())),
        ]));
    }
    let values = match (
        fields.remove("occ_id"),
        fields.remove("occ"),
        fields.remove("occ_ids"),
    ) {
        (Some(v), None, None) | (None, Some(v), None) => vec![parse_occ_id_val(&v, "occ_id")?],
        (None, None, Some(JsonVal::Arr(a))) if (1..=128).contains(&a.len()) => a
            .iter()
            .map(|v| parse_occ_id_val(v, "occ_ids"))
            .collect::<Result<_, _>>()?,
        _ => return Err("supply occ_id or 1..=128 occ_ids".into()),
    };
    if values.iter().any(|&id| idx.lookup(id).is_none()) {
        return Err("unknown occurrence".into());
    }
    if method == "inspect_claim" {
        if !fields.is_empty() {
            return Err("unexpected inspect field".into());
        }
        return view.inspect_revision(&values);
    }
    let nested = if matches!(fields.get("action"), Some(JsonVal::Obj(_))) {
        fields.remove("action")
    } else {
        fields.remove("event")
    };
    let input = if let Some(event) = nested {
        if !fields.is_empty() {
            return Err("mixed event formats".into());
        }
        event
    } else {
        let kind = fields
            .remove("action")
            .unwrap_or_else(|| JsonVal::Str("report".into()));
        if fields.insert("kind".into(), kind).is_some() {
            return Err("supply action or event.kind".into());
        }
        JsonVal::Obj(fields)
    };

    let actor = engine
        .research_actor
        .clone()
        .unwrap_or_else(Actor::anonymous);
    let revision = ClaimRevision::scoped(values, scope.clone())?;
    let event = idx.parse_action(&revision, input, false)?;
    let expected_head = expected.map(|_| ledger.head());
    let saved =
        ledger.append_action(&ledger_path, revision.clone(), actor, event, expected_head)?;
    let JsonVal::Obj(mut out) = saved.json() else {
        unreachable!()
    };
    out.insert(
        "state".into(),
        idx.view(ledger, scope.clone())
            .with_overlay(engine.tombstone())
            .inspect_state(&revision),
    );
    out.insert("snapshot".into(), idx.view(ledger, scope).snapshot());
    Ok(JsonVal::Obj(out))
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

fn evidence_candidate(
    engine: &OverlayEngine,
    idx: usize,
    row: &RankedMountHit,
) -> EvidenceCandidate {
    let (mount, hit, tokens, text, _, _, tier) = row;
    let eng = if mount == "primary" {
        engine
    } else {
        engine
            .peer_mounts()
            .iter()
            .find(|(n, _, _)| n == mount)
            .map(|(_, _, e)| e)
            .unwrap_or(engine)
    };
    let mut cand = EvidenceCandidate::new(idx as u32, tokens.clone(), text.clone())
        .with_trust(biba_to_frame_trust(*tier))
        .with_score(hit.score);
    if matches!(hit.source, OverlaySource::Delta) {
        if let Some(f) = eng.delta_store().get(hit.fact_id) {
            cand.serial = eng
                .shards()
                .iter()
                .map(|sh| sh.shard_id)
                .max()
                .unwrap_or(0)
                .saturating_add(1);
            cand.timestamp_day = Some(f.recorded_at);
            cand.subject = f.subject.clone();
            cand.predicate = f.predicate.clone();
            cand = cand.with_validity_interval(f.valid_from, f.valid_to, f.validity_explicit);
        }
    } else if let Some((si, d)) = eng.find_shard_location(hit.fact_id) {
        let sh = &eng.shards()[si];
        cand.serial = sh.shard_id;
        cand.timestamp_day = sh.bpack.fact_recorded_day(d);
        if let Some(meta) = sh.bpack.fact_meta(d) {
            cand = cand.with_validity_interval(
                meta.valid_from_day(),
                meta.valid_to_day(),
                meta.kind_flags & crate::bpack::FLAG_EXPLICIT_VALIDITY != 0,
            );
        }
        if let Some((subject, predicate)) =
            crate::ingest::biba_manifest::BibaConflictTracker::slot_key_for_statement(text)
        {
            cand = cand.with_slot(subject, predicate);
        }
    }
    cand
}

fn direct_hit(eng: &OverlayEngine, id: FactId) -> Option<OverlayHit> {
    let (source, tier) = if eng.delta_store().get(id).is_some() {
        (OverlaySource::Delta, crate::overlay::LOCAL_WRITE_TIER)
    } else {
        let (idx, dense_id) = eng.find_shard_location(id)?;
        (
            OverlaySource::Shard {
                shard_idx: idx.try_into().ok()?,
                dense_id,
            },
            eng.shards()[idx].trust_tier,
        )
    };
    (eng.is_fact_alive(id) && tier.bit_mask() & eng.allowed_trust_mask() != 0).then_some(
        OverlayHit {
            source,
            fact_id: id,
            score: 1.0,
            anchor_matched: true,
        },
    )
}

fn collect_ranked_hits_across_mounts<T: Tokenizer>(
    engine: &OverlayEngine,
    tokenizer: &T,
    query: &str,
    anchors: &[String],
    top_k: usize,
    direct: Option<&[FactId]>,
) -> Vec<RankedMountHit> {
    let mut all = Vec::new();
    let mut seen_ids = HashSet::new();

    let push_from = |shard_label: &str,
                     eng: &OverlayEngine,
                     all_out: &mut Vec<_>,
                     seen: &mut HashSet<FactId>| {
        let hits = if let Some(ids) = direct {
            ids.iter()
                .filter_map(|&id| direct_hit(eng, id))
                .take(top_k)
                .collect()
        } else {
            eng.search_multihop(tokenizer, query, anchors, None, top_k)
                .0
        };
        for h in hits {
            if !seen.insert(h.fact_id) {
                continue;
            }
            let toks = eng.hit_tokens(&h);
            let stmt = tokenizer.decode(&toks);
            let (title, span, tier) = eng.hit_provenance(&h);
            all_out.push((shard_label.to_string(), h, toks, stmt, title, span, tier));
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

fn definition(text: &str) -> Option<(&str, &str, usize, &'static str)> {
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
fn cached_workspace<T: Tokenizer>(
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
            pending.definitions.entry(qual.into()).or_default().push(id);
            if let Some((_, bare)) = qual.rsplit_once("::") {
                pending.definitions.entry(bare.into()).or_default().push(id);
            }
            discovered_syms.insert(
                qual.into(),
                Symbol {
                    qualified: qual.into(),
                    name: qual.rsplit("::").next().unwrap_or(qual).into(),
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
            let loc_part = rhs_raw
                .split_once(" (")
                .map(|(l, _)| l)
                .unwrap_or(rhs_raw)
                .trim();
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

/// Handle a Sigma JSON-RPC method using process-env [`SigmaFeatureToggles`]
pub fn handle_sigma_rpc_method<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    method: &str,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    if args.as_obj().is_none() {
        return Err("expected object arguments".into());
    }
    let toggles = SigmaFeatureToggles::from_env();
    let effective_toggles = toggles.with_json_overrides(args.get("toggles"))?;
    if let Some(name) = research_method(method) {
        engine
            .sync_external_changes(tokenizer)
            .map_err(|e| e.to_string())?;
        return research_rpc(engine, tokenizer, name, args);
    }
    match method {
        "babelea_codex_locate" | "babelea/codex_locate" => {
            let t0 = Instant::now();
            let direct = args
                .get("fact_id")
                .map(|v| parse_fact_id_val(v, "fact_id"))
                .transpose()?;
            let symbol = args
                .get("symbol")
                .map(|v| {
                    v.as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or("invalid symbol")
                })
                .transpose()?;
            if symbol.is_some() && direct.is_some() {
                return Err("choose either symbol or fact_id".into());
            }
            let query = args
                .get("symbol")
                .or_else(|| args.get("query"))
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .or_else(|| direct.map(|_| ""))
                .ok_or_else(|| "missing non-empty 'query'".to_string())?;
            let budget = match args.get("budget_tokens") {
                None | Some(JsonVal::Null) => 384usize,
                Some(v) => v
                    .as_usize()
                    .ok_or_else(|| {
                        "invalid 'budget_tokens': expected positive integer".to_string()
                    })?
                    .min(MAX_BUDGET_TOKENS),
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

            let expanded_query = if concept_pivots.is_empty() {
                query.to_string()
            } else {
                let mut q = query.to_string();
                for a in concept_pivots.iter() {
                    q.push(' ');
                    q.push_str(a);
                }
                q
            };

            // 1. Multi-Wave Stigmergic Blackboard across primary + all mounted peer shards.
            let stig_budget = if direct.is_some() || symbol.is_some() {
                0
            } else {
                budget * 2 / 3
            };
            let mut stig = engine.stigmergic_pack(
                tokenizer,
                &expanded_query,
                &anchors,
                stig_budget,
                top_k,
                max_waves,
            );

            // 2. Direct multi-hop + provenance collection across all shards for exact file locations & EvidenceFrame.
            let ids = if let Some(name) = symbol {
                cached_workspace(engine, tokenizer);
                Some(
                    engine
                        .workspace_cache
                        .as_ref()
                        .and_then(|c| c.definitions.get(name))
                        .map_or(&[][..], Vec::as_slice),
                )
            } else {
                direct.as_ref().map(std::slice::from_ref)
            };
            let ranked = collect_ranked_hits_across_mounts(
                engine,
                tokenizer,
                &expanded_query,
                &anchors,
                top_k,
                ids,
            );

            let mut frame_cands = Vec::with_capacity(ranked.len().min(24));
            let mut slot_strings = Vec::with_capacity(ranked.len().min(24));
            let mut file_locations = Vec::new();
            let mut distinct_files = Vec::new();

            for (idx, (shard_name, hit, _toks, stmt, title, span, biba_tier)) in
                ranked.iter().take(24).enumerate()
            {
                slot_strings.push(stmt.clone());
                frame_cands.push(evidence_candidate(engine, idx, &ranked[idx]));
                let location = definition(stmt);
                let title = location
                    .map(|(_, file, _, _)| file.to_string())
                    .or_else(|| title.clone());
                if let Some(f) = &title {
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
                    (
                        "line",
                        location
                            .map_or(JsonVal::Null, |(_, _, line, _)| JsonVal::UInt(line as u64)),
                    ),
                    (
                        "symbol",
                        location.map_or(JsonVal::Null, |(s, _, _, _)| JsonVal::Str(s.into())),
                    ),
                    (
                        "kind",
                        location.map_or(JsonVal::Null, |(_, _, _, k)| JsonVal::Str(k.into())),
                    ),
                    ("byte_start", JsonVal::UInt(span.0 as u64)),
                    ("byte_end", JsonVal::UInt(span.1 as u64)),
                    ("trust_tier", JsonVal::UInt(*biba_tier as u64)),
                    ("score", JsonVal::Num((hit.score * 1000.0).round() / 1000.0)),
                    ("statement", JsonVal::Str(stmt.clone())),
                ]));
            }

            let resolved_frame = EvidenceFrame::resolve_as_of(frame_cands, as_of_day);
            let mut stig_tokens = tokenizer.encode_text(&stig.intrinsic_premise).len();
            if stig_tokens > budget {
                stig.intrinsic_premise.clear();
                stig_tokens = 0;
            }
            let remaining = budget - stig_tokens;
            let mut frame_budget = remaining;
            let (evidence_frame_text, frame_tokens) = loop {
                if frame_budget == 0 {
                    break (String::new(), 0);
                }
                let frame = serialize_evidence_frame(&resolved_frame, tokenizer, frame_budget);
                let text = tokenizer.decode(&frame.tokens);
                let used = tokenizer.encode_text(&text).len();
                if used <= remaining {
                    break (text, used);
                }
                frame_budget = frame_budget.saturating_sub(used - remaining);
            };
            let frame_entries_json: Vec<JsonVal> = resolved_frame
                .entries
                .iter()
                .take(16)
                .map(|e| {
                    obj(vec![
                        ("span_id", JsonVal::Str(e.span_id.clone())),
                        ("status", JsonVal::Str(frame_status_label(e.status))),
                        ("negated", JsonVal::Bool(e.negated)),
                        ("serial", JsonVal::UInt(e.serial)),
                        (
                            "recorded_at",
                            e.timestamp_day
                                .map_or(JsonVal::Null, |d| JsonVal::Num(d as f64)),
                        ),
                        (
                            "valid_from",
                            e.valid_from
                                .map_or(JsonVal::Null, |d| JsonVal::Num(d as f64)),
                        ),
                        (
                            "valid_to",
                            e.valid_to.map_or(JsonVal::Null, |d| JsonVal::Num(d as f64)),
                        ),
                        ("validity_explicit", JsonVal::Bool(e.validity_explicit)),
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
                (
                    "passthrough",
                    JsonVal::Bool(stig.passthrough && ranked.is_empty()),
                ),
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
                ("stigmergy_tokens", JsonVal::UInt(stig_tokens as u64)),
                (
                    "total_tokens",
                    JsonVal::UInt((stig_tokens + frame_tokens) as u64),
                ),
                ("stigmergy_premise", JsonVal::Str(stig.intrinsic_premise)),
                ("evidence_frame", JsonVal::Str(evidence_frame_text)),
                ("evidence_frame_tokens", JsonVal::UInt(frame_tokens as u64)),
                ("episodic_memory", JsonVal::Str(mem_text)),
                ("neveremem_context", JsonVal::Str(neveremem_text)),
                ("frame_entries", JsonVal::Arr(frame_entries_json)),
                ("file_locations", JsonVal::Arr(file_locations)),
                ("elapsed_us", JsonVal::Num(elapsed_us)),
            ]))
        }

        "babelea_what_if" | "babelea/what_if" => {
            if !effective_toggles.unsat_gate {
                return Err("Sigma feature 'unsat_gate' is disabled by feature toggles".to_string());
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

            if args.get("spec_mutation").is_some()
                && (args.get("symbol").is_some() || args.get("new_signature").is_some())
            {
                return Err("choose either a specification or a signature change".into());
            }
            let change = if let Some(spec_stmt) = args
                .get("spec_mutation")
                .and_then(JsonVal::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let change = HypotheticalChange::mutate_spec_statement(999_001, spec_stmt);
                if matches!(&change, HypotheticalChange::MutateSpecValue { explicit_atoms, .. } if explicit_atoms.is_empty())
                {
                    return Err("spec_mutation contains no supported constraint".into());
                }
                change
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

            if args
                .get("extra_rust_source")
                .is_some_and(|v| v.as_str().is_none())
                || args.get("extra_specs").is_some_and(|v| {
                    v.as_arr()
                        .is_none_or(|xs| xs.iter().any(|s| s.as_str().is_none()))
                })
            {
                return Err("expected source string and array of spec strings".into());
            }
            let (mut ws, mut next_spec_id) = cached_workspace(engine, tokenizer);
            if let Some(src) = args
                .get("extra_rust_source")
                .and_then(JsonVal::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                let cf = atomize_rust(
                    &[("inline.rs".to_string(), src.to_string())],
                    CodeFactOptions::default(),
                );
                std::sync::Arc::make_mut(&mut ws).add_rust_code_facts(&cf);
            }

            for extra_spec in str_list(args.get("extra_specs")) {
                if !extra_spec.trim().is_empty() {
                    let did = next_spec_id;
                    next_spec_id = next_spec_id.saturating_add(1);
                    std::sync::Arc::make_mut(&mut ws).add_spec_record(
                        SpecConstraintRecord::from_statement(
                            did,
                            "extra_spec",
                            (0, extra_spec.len()),
                            extra_spec,
                            Vec::new(),
                        ),
                    );
                }
            }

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
                (
                    "unsat_detected",
                    JsonVal::Bool(!report.violated_mucs.is_empty()),
                ),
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
                (
                    "summary_tokens",
                    JsonVal::UInt(report.summary_tokens as u64),
                ),
                ("elapsed_us", JsonVal::UInt(report.elapsed_micros)),
            ]))
        }

        "babelea_verify_claims" | "babelea/verify_claims" => {
            let t0 = Instant::now();
            let draft = args
                .get("draft_response")
                .and_then(JsonVal::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "missing string 'draft_response'".to_string())?;
            let budget = match args.get("budget_tokens") {
                None | Some(JsonVal::Null) => 384usize,
                Some(v) => v
                    .as_usize()
                    .ok_or_else(|| "invalid 'budget_tokens'".to_string())?
                    .min(MAX_BUDGET_TOKENS),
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
                let ranked = collect_ranked_hits_across_mounts(
                    engine,
                    tokenizer,
                    &expanded_q,
                    &pivots,
                    16,
                    None,
                );
                ranked
                    .into_iter()
                    .take(16)
                    .enumerate()
                    .map(|(i, row)| evidence_candidate(engine, i, &row))
                    .collect()
            } else {
                return Err(
                    "provide either non-empty 'spans' array or non-empty 'query'".to_string(),
                );
            };

            let frame = EvidenceFrame::resolve(cands);
            let _ = serialize_evidence_frame(&frame, tokenizer, budget);
            let lexicon = SubClaimRepair::build_lexicon_for_frame(tokenizer, &frame);
            let verifier =
                SubClaimRepair::new(&frame, &lexicon).with_mode(RepairMode::ReplaceWithBsrcOrPrune);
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
                (
                    "valid",
                    JsonVal::Bool(!rep.clauses.is_empty() && rep.total_violations == 0),
                ),
                (
                    "total_violations",
                    JsonVal::UInt(rep.total_violations as u64),
                ),
                ("preserved_count", JsonVal::UInt(rep.preserved_count as u64)),
                ("replaced_count", JsonVal::UInt(rep.replaced_count as u64)),
                (
                    "prefixed_l0_count",
                    JsonVal::UInt(rep.prefixed_l0_count as u64),
                ),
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
            let old_tomb = Tombstone::for_pack(&old_path, &old_bp).map_err(|e| e.to_string())?;
            let new_tomb = Tombstone::for_pack(&new_path, &new_bp).map_err(|e| e.to_string())?;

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
                (
                    "contradiction_candidates",
                    JsonVal::Arr(contradictions_json),
                ),
            ]))
        }

        "babelea_issue_proof" | "babelea/issue_proof" => {
            if !effective_toggles.bproof_verifier {
                return Err(
                    "Sigma feature 'bproof_verifier' is disabled by feature toggles".to_string(),
                );
            }
            let bind_engine_spans = parse_bool_field(args, "check_engine_liveness", true)?;
            if !bind_engine_spans && args.get("spans").and_then(JsonVal::as_arr).is_none() {
                return Err("detached proofs require explicit spans".into());
            }
            let tree = request_tree(engine, args, bind_engine_spans)?;

            let day64 = parse_optional_day_arg(args, "as_of_day")?.unwrap_or_else(current_utc_day);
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
                parse_bool_field(args, "unsat_checked", false)?
            } else {
                false
            };
            let manifest_gen = match args.get("manifest_gen") {
                None | Some(JsonVal::Null) => engine.manifest_generation(),
                Some(v) => v.as_u64().ok_or_else(|| {
                    "invalid 'manifest_gen': expected unsigned integer".to_string()
                })?,
            };
            if bind_engine_spans && manifest_gen != engine.manifest_generation() {
                return Err("manifest generation mismatch".into());
            }

            let params = BproofIssueParams {
                manifest_gen,
                as_of_day,
                modality,
                conformal_alpha_q8,
                min_trust_tier,
                unsat_checked,
            };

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
                        .ok_or_else(|| {
                            "each span entry requires integer 'byte_start'".to_string()
                        })?;
                    let byte_len = item
                        .get("byte_len")
                        .and_then(JsonVal::as_usize)
                        .ok_or_else(|| "each span entry requires integer 'byte_len'".to_string())?;
                    if byte_len == 0 {
                        return Err(format!(
                            "span for fact_id {fact_id} has zero 'byte_len'; empty spans are forbidden"
                        ));
                    }
                    let trust_tier = parse_trust_tier_field(item, "trust_tier", default_span_tier)?;
                    if bind_engine_spans {
                        if !engine.is_fact_alive(fact_id) {
                            return Err(format!(
                                "fact_id {fact_id} not found or already revoked in engine"
                            ));
                        }
                        let (eng_s, eng_e) =
                            lookup_engine_fact_span(engine, fact_id).ok_or_else(|| {
                                format!("fact_id {fact_id} has no verbatim .bsrc provenance span")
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
                if bind_engine_spans {
                    let ids: Vec<_> = inputs.iter().map(|s| (s.fact_id, s.trust_tier)).collect();
                    BproofCertificate::issue_from_engine(engine, &tree, params, &ids)
                } else {
                    BproofCertificate::issue(&tree, params, &inputs)
                }
                .map_err(|e| e.to_string())?
            } else if let Some(fid_val) =
                args.get("fact_ids").filter(|v| !matches!(v, JsonVal::Null))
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
            } else if let Some(q_val) = args.get("query").filter(|v| !matches!(v, JsonVal::Null)) {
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
                let anchors = str_list(args.get("anchors"));
                let effective_query = query.to_string();
                let (hits, stats) =
                    engine.search(tokenizer, &effective_query, &anchors, None, top_k);
                let eligible_hits: Vec<_> = hits
                    .into_iter()
                    .filter(|h| {
                        check_fact_bitemporal_window(engine, h.fact_id, as_of_day)
                            && lookup_engine_fact_span(engine, h.fact_id)
                                .is_some_and(|(s, e)| e > s && e <= tree.source_len())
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
                (
                    "proof_mode",
                    JsonVal::Str(
                        if bind_engine_spans {
                            "engine"
                        } else {
                            "detached"
                        }
                        .into(),
                    ),
                ),
                ("engine_backed", JsonVal::Bool(bind_engine_spans)),
                ("certificate_hex", JsonVal::Str(hex_encode(&wire_bytes))),
                ("commitment_digest_hex", JsonVal::Str(commitment_hex)),
                ("header_bytes", JsonVal::UInt(BPROOF_HEADER_BYTES as u64)),
                ("total_bytes", JsonVal::UInt(wire_bytes.len() as u64)),
                (
                    "bsrc_merkle_root_hex",
                    JsonVal::Str(hex_encode_32(&cert.header.bsrc_merkle_root)),
                ),
                (
                    "bsrc_num_pages",
                    JsonVal::UInt(cert.header.bsrc_num_pages as u64),
                ),
                ("manifest_gen", JsonVal::UInt(cert.header.manifest_gen)),
                ("as_of_day", JsonVal::Num(cert.header.as_of_day as f64)),
                (
                    "min_trust_tier",
                    JsonVal::UInt(cert.header.min_trust_tier as u64),
                ),
                (
                    "unsat_checked",
                    JsonVal::Bool(cert.header.unsat_checked != 0),
                ),
                ("num_spans", JsonVal::UInt(cert.header.num_spans as u64)),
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
                Some(_) => return Err("'expected_commitment_hex' must be a hex string".to_string()),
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
            let require_unsat_checked = parse_bool_field(args, "require_unsat_checked", false)?;
            let max_conformal_alpha_q8 = match args.get("max_conformal_alpha_q8") {
                None | Some(JsonVal::Null) => None,
                Some(_) => Some(parse_u8_field(args, "max_conformal_alpha_q8", 255)?),
            };
            let check_liveness = parse_bool_field(args, "check_engine_liveness", true)?;
            let enforce_bitemporal_window =
                parse_bool_field(args, "enforce_bitemporal_window", check_liveness)?;
            let full_source_audit = parse_bool_field(args, "full_source_audit", !check_liveness)?;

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

            let tree = request_tree(engine, args, check_liveness)?;
            let report = verify_bproof_offline(&cert, tree.bytes(), &verify_ctx);
            let elapsed_us = (report.elapsed_us() * 1000.0).round() / 1000.0;
            Ok(obj(vec![
                (
                    "proof_mode",
                    JsonVal::Str(if check_liveness { "engine" } else { "detached" }.into()),
                ),
                ("engine_backed", JsonVal::Bool(check_liveness)),
                ("valid", JsonVal::Bool(report.valid)),
                (
                    "failure_code",
                    match &report.reject_reason {
                        Some(r) => JsonVal::Str(r.code().to_string()),
                        None => JsonVal::Null,
                    },
                ),
                (
                    "verified_spans",
                    JsonVal::UInt(report.verified_spans as u64),
                ),
                ("elapsed_ns", JsonVal::UInt(report.elapsed_ns)),
                ("elapsed_us", JsonVal::Num(elapsed_us)),
                (
                    "within_100us_sla",
                    JsonVal::Bool(report.elapsed_us() < 100.0),
                ),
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

        "babelea_sigma_capabilities" | "babelea/sigma_capabilities" => Ok(obj(vec![
            ("sigma_phase", JsonVal::UInt(9)),
            ("protocol", JsonVal::Str("babelea-sigma/1.0".to_string())),
            (
                "bproof_header_bytes",
                JsonVal::UInt(BPROOF_HEADER_BYTES as u64),
            ),
            ("bproof_span_bytes", JsonVal::UInt(BPROOF_SPAN_BYTES as u64)),
            ("bproof_page_bytes", JsonVal::UInt(BPROOF_PAGE_SIZE as u64)),
            ("bound_bpack", JsonVal::Bool(engine.bpack_path().is_some())),
            ("bound_mem_repo", JsonVal::Bool(engine.mem_repo().is_some())),
            ("feature_toggles", effective_toggles.to_json()),
            (
                "methods",
                JsonVal::Arr(
                    super::tool_registry()
                        .iter()
                        .filter(|s| super::tool_enabled(s, &effective_toggles))
                        .filter_map(|s| s.get("name").cloned())
                        .collect(),
                ),
            ),
        ])),

        other => Err(format!("unknown Sigma RPC method '{other}'")),
    }
}
