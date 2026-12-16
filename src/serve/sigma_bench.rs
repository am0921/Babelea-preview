//! Phase 9 (`#41`): Deterministic, procedural (contamination-free), zero-GPU,
//! zero-network 7-Dimensional Babelea Sigma Benchmark Suite (`sigma-bench`).
//!
//! Evaluates end-to-end across [`Bpack`] + [`BsrcStore`] + [`OverlayEngine`] + [`BproofCertificate`]:
//! 1. Budget 100 / 250 / 500 Token Answer-in-Context & Scope Survival
//! 2. Multilingual & Synthetic-DSL Exact Recall (EN / JA / ZH / Code)
//! 3. Temporal Update & Contradiction Detection Accuracy
//! 4. Prefix Stability & Multi-Turn Delta Efficiency
//! 5. Multi-Source Independence & Summary-Drift Immunity
//! 6. Snapshot Diff & Merge Determinism
//! 7. Sub-100µs `Bproof` Offline Audit Latency & Tamper Rejection (`100%`)

use super::bproof::{
    hash256, hex_encode_32, verify_bproof_offline, BproofCertificate, BproofIssueParams,
    BproofRejectReason, BproofVerifyContext, BsrcMerkleTree, TRUST_TIER_COLD_ARCHIVE,
    TRUST_TIER_L1_CORROBORATED, TRUST_TIER_L2_VERIFIED,
};
use super::{obj, JsonVal};
use crate::bpack::{
    compile_to_bytes, merge_bpacks_to_bytes, Bpack, BsrcStore, BuildOptions, Tombstone,
};
use crate::fact::{fnv1a, FactId};
use crate::index::Index;
use crate::ingest::{ingest_raw_facts, RawFact};
use crate::overlay::OverlayEngine;
use crate::store::Store;
use crate::text_norm::DEFAULT_DEDUP_THRESHOLD;
use crate::tokenizer::{O200kTokenizer, Tokenizer};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use std::time::Instant;

const BSRC_WIRE_MAGIC: [u8; 8] = *b"BSRC\x00\x01\x00\x00";

static SHARED_BENCH_TOKENIZER: OnceLock<O200kTokenizer> = OnceLock::new();

fn bench_tokenizer() -> &'static O200kTokenizer {
    SHARED_BENCH_TOKENIZER.get_or_init(O200kTokenizer::new)
}

// ---------------------------------------------------------------------------
// SplitMix64 procedural contamination-free generator
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ProceduralRng {
    state: u64,
}

impl ProceduralRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn range_u32(&mut self, lo: u32, hi_inclusive: u32) -> u32 {
        let span = (hi_inclusive - lo + 1) as u64;
        lo + ((self.next_u64() % span) as u32)
    }

    /// Synthesize a novel, contamination-free ASCII technical entity identifier.
    fn synth_entity(&mut self, idx: usize) -> String {
        const PREFIXES: [&str; 8] = [
            "Kestrel", "Vortex", "Zephyr", "Chronos", "Helios", "Aegis", "Quasar", "Stratos",
        ];
        const CORES: [&str; 8] = [
            "Mesh", "Vault", "Core", "Relay", "Fabric", "Node", "Gate", "Pulse",
        ];
        let p = PREFIXES[(self.next_u64() as usize) % PREFIXES.len()];
        let c = CORES[(self.next_u64() as usize) % CORES.len()];
        let tag = self.range_u32(100, 999);
        format!("{p}{c}{idx}x{tag}")
    }

    /// Synthesize a deterministic `( ASCII_Phonetic_Name, Katakana_Name )` pair for cross-script JA evaluation.
    fn synth_en_katakana_pair(&mut self, idx: usize) -> (String, String) {
        const PAIRS: [(&str, &str); 6] = [
            ("Kestrel", "ケストレル"),
            ("Zephyr", "ゼファー"),
            ("Helios", "ヘリオス"),
            ("Stratos", "ストラトス"),
            ("Vortex", "ボルテックス"),
            ("Chronos", "クロノス"),
        ];
        let (en, ja) = PAIRS[(idx + (self.next_u64() as usize)) % PAIRS.len()];
        let code = self.range_u32(11, 89);
        (format!("{en}{code}"), format!("{ja}{code}"))
    }
}

/// Build an in-memory [`BsrcStore`] directly from UTF-8 source text without touching the filesystem.
fn build_in_memory_bsrc(source_text: &str) -> BsrcStore {
    let payload = source_text.as_bytes();
    let crc = fnv1a(payload);
    let mut wire = Vec::with_capacity(24 + payload.len());
    wire.extend_from_slice(&BSRC_WIRE_MAGIC);
    wire.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    wire.extend_from_slice(&crc.to_le_bytes());
    wire.extend_from_slice(payload);
    BsrcStore::from_bytes(wire).expect("valid in-memory BsrcStore")
}

#[inline]
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

// ---------------------------------------------------------------------------
// Public report types
// ---------------------------------------------------------------------------

/// Result of one dimension in the 7-Dimensional Babelea Sigma Benchmark Suite.
#[derive(Clone, Debug, PartialEq)]
pub struct SigmaDimensionScore {
    pub id: u8,
    pub key: &'static str,
    pub title: &'static str,
    pub score: f64,
    pub target_threshold: f64,
    pub passed: bool,
    pub elapsed_us: f64,
    pub primary_metric_label: &'static str,
    pub primary_metric_display: String,
    pub details: BTreeMap<String, JsonVal>,
}

impl SigmaDimensionScore {
    pub fn to_json(&self) -> JsonVal {
        obj(vec![
            ("id", JsonVal::UInt(self.id as u64)),
            ("key", JsonVal::Str(self.key.to_string())),
            ("title", JsonVal::Str(self.title.to_string())),
            ("score", JsonVal::Num(round4(self.score))),
            (
                "target_threshold",
                JsonVal::Num(round4(self.target_threshold)),
            ),
            ("passed", JsonVal::Bool(self.passed)),
            ("elapsed_us", JsonVal::Num(round3(self.elapsed_us))),
            (
                "primary_metric_label",
                JsonVal::Str(self.primary_metric_label.to_string()),
            ),
            (
                "primary_metric_display",
                JsonVal::Str(self.primary_metric_display.clone()),
            ),
            ("details", JsonVal::Obj(self.details.clone())),
        ])
    }
}

/// Complete report emitted by [`run_sigma_benchmark_suite`].
#[derive(Clone, Debug, PartialEq)]
pub struct SigmaBenchReport {
    pub seed: u64,
    pub corpus_digest_hex: String,
    pub dimensions: Vec<SigmaDimensionScore>,
    pub overall_score: f64,
    pub bproof_median_verify_us: f64,
    pub bproof_tamper_rejection_rate: f64,
    pub total_elapsed_ms: f64,
    pub all_passed: bool,
}

impl SigmaBenchReport {
    /// Emit structured [`JsonVal`] representation suitable for JSON-RPC / automated CI gates.
    pub fn to_json(&self) -> JsonVal {
        let dims_json: Vec<JsonVal> = self.dimensions.iter().map(|d| d.to_json()).collect();
        obj(vec![
            ("seed", JsonVal::UInt(self.seed)),
            (
                "corpus_digest_hex",
                JsonVal::Str(self.corpus_digest_hex.clone()),
            ),
            (
                "num_dimensions",
                JsonVal::UInt(self.dimensions.len() as u64),
            ),
            ("overall_score", JsonVal::Num(round4(self.overall_score))),
            (
                "bproof_median_verify_us",
                JsonVal::Num(round3(self.bproof_median_verify_us)),
            ),
            (
                "bproof_tamper_rejection_rate",
                JsonVal::Num(round4(self.bproof_tamper_rejection_rate)),
            ),
            (
                "total_elapsed_ms",
                JsonVal::Num(round3(self.total_elapsed_ms)),
            ),
            ("all_passed", JsonVal::Bool(self.all_passed)),
            ("dimensions", JsonVal::Arr(dims_json)),
            ("markdown_table", JsonVal::Str(self.to_markdown_table())),
        ])
    }

    /// Render a publication-ready Markdown score table across all 7 dimensions.
    pub fn to_markdown_table(&self) -> String {
        let mut md = String::with_capacity(1536);
        md.push_str(&format!(
            "### Babelea Sigma 7D Benchmark Report (seed: `0x{:016x}`, corpus: `{}`)\n\n",
            self.seed,
            &self.corpus_digest_hex[..16]
        ));
        md.push_str(
            "| # | Dimension | Score | Threshold | Primary Metric | Latency (us) | Status |\n",
        );
        md.push_str(
            "| --- | --- | --- | --- | --- | --- | --- |\n",
        );
        for d in &self.dimensions {
            md.push_str(&format!(
                "| {} | {} | {:.1}% | {:.1}% | {}: {} | {:.1} | {} |\n",
                d.id,
                d.title,
                d.score * 100.0,
                d.target_threshold * 100.0,
                d.primary_metric_label,
                d.primary_metric_display,
                d.elapsed_us,
                if d.passed { "PASS" } else { "FAIL" }
            ));
        }
        md.push_str(&format!(
            "\n**Overall 7D Score**: `{:.2}%` | **Bproof Median Audit**: `{:.2} us` | **Tamper Rejection**: `{:.1}%` | **Suite Result**: `{}`\n",
            self.overall_score * 100.0,
            self.bproof_median_verify_us,
            self.bproof_tamper_rejection_rate * 100.0,
            if self.all_passed { "ALL 7 PASSED" } else { "FAILED" }
        ));
        md
    }
}

fn detail_map(pairs: Vec<(&str, JsonVal)>) -> BTreeMap<String, JsonVal> {
    let mut m = BTreeMap::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    m
}

// ---------------------------------------------------------------------------
// Dimension 1: Budget 100 / 250 / 500 Token Answer-in-Context & Scope Survival
// ---------------------------------------------------------------------------

fn eval_dim1_budget_and_scope<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut source_buf = String::with_capacity(8192);
    let mut raws = Vec::new();
    let mut targets: Vec<(String, String, String, String)> = Vec::new(); // (entity, scope_env, answer_val, wrong_val)

    for i in 0..10 {
        let ent = rng.synth_entity(i);
        let prod_port = rng.range_u32(7100, 7999).to_string();
        let stage_port = rng.range_u32(8100, 8999).to_string();
        let s_prod = format!(
            "{ent} production ingress listens on port {prod_port} with strict mTLS scope."
        );
        let start1 = source_buf.len();
        source_buf.push_str(&s_prod);
        source_buf.push('\n');
        raws.push(RawFact {
            statement: s_prod,
            source_span: (start1, start1 + source_buf[start1..].trim_end().len()),
            aliases: vec![],
            title: Some(format!("{ent}:prod")),
        });

        let s_stage = format!(
            "{ent} staging sandbox listens on port {stage_port} for synthetic replay checks."
        );
        let start2 = source_buf.len();
        source_buf.push_str(&s_stage);
        source_buf.push('\n');
        raws.push(RawFact {
            statement: s_stage,
            source_span: (start2, start2 + source_buf[start2..].trim_end().len()),
            aliases: vec![],
            title: Some(format!("{ent}:staging")),
        });

        targets.push((ent, "production ingress".to_string(), prod_port, stage_port));
    }

    // Add 24 shared-vocabulary distractors to stress tight 100-token budgets.
    for d in 0..24 {
        let noise_port = rng.range_u32(9100, 9899);
        let stmt = format!(
            "BackgroundMonitor{d} diagnostic telemetry probe reports auxiliary port {noise_port} under nominal load."
        );
        let st = source_buf.len();
        source_buf.push_str(&stmt);
        source_buf.push('\n');
        raws.push(RawFact {
            statement: stmt,
            source_span: (st, st + source_buf[st..].trim_end().len()),
            aliases: vec![],
            title: Some(format!("bg:{d}")),
        });
    }

    digest_acc.extend_from_slice(source_buf.as_bytes());
    let bsrc = build_in_memory_bsrc(&source_buf);
    ingest_raw_facts(&mut store, &mut index, tok, &raws, "dim1", 20_800);
    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim1 bpack");
    let engine = OverlayEngine::from_bpack(bpack);

    let budgets = [100usize, 250usize, 500usize];
    let mut hits_by_budget = [0usize; 3];
    let mut scope_survived = 0usize;
    let mut budget_compliant = 0usize;
    let total_trials = targets.len() * budgets.len();
    let mut verbatim_promotions_ok = 0usize;

    for (ent, scope, gold_port, _other_port) in &targets {
        let q = format!("{ent} {scope} port");
        let (hits, stats) = engine.search(tok, &q, std::slice::from_ref(ent), None, 16);
        for (b_idx, &budget) in budgets.iter().enumerate() {
            let packed = engine.pack_hits_dedup(
                tok,
                &hits,
                budget,
                0.0,
                DEFAULT_DEDUP_THRESHOLD,
                stats,
            );
            if packed.total_tokens <= budget {
                budget_compliant += 1;
            }
            if packed.text.contains(gold_port.as_str()) {
                hits_by_budget[b_idx] += 1;
                if packed.text.contains(ent.as_str()) && packed.text.contains("production") {
                    scope_survived += 1;
                }
            }
        }
        let wand_q = tok.encode_text(&q);
        let (bhits, _) = engine.base().search_block_max_wand(&wand_q, None, None, 8);
        let promoted = engine
            .base()
            .pack_with_verbatim_promotion(tok, &bhits, 100, Some(&bsrc), 1);
        let promoted_txt = tok.decode(&promoted);
        if promoted.len() <= 100 && promoted_txt.contains(gold_port.as_str()) {
            verbatim_promotions_ok += 1;
        }
    }

    let r100 = (hits_by_budget[0] as f64) / (targets.len() as f64);
    let r250 = (hits_by_budget[1] as f64) / (targets.len() as f64);
    let r500 = (hits_by_budget[2] as f64) / (targets.len() as f64);
    let scope_rate = (scope_survived as f64) / (total_trials as f64);
    let compliance_rate = (budget_compliant as f64) / (total_trials as f64);
    let verbatim_rate = (verbatim_promotions_ok as f64) / (targets.len() as f64);
    let score = (r100 + r250 + r500 + scope_rate + compliance_rate + verbatim_rate) / 6.0;
    let threshold = 0.90;

    SigmaDimensionScore {
        id: 1,
        key: "budget_answer_and_scope_survival",
        title: "Budget 100/250/500 Tok Answer & Scope Survival",
        score,
        target_threshold: threshold,
        passed: score >= threshold && compliance_rate == 1.0,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "100/250/500-Tok Recall",
        primary_metric_display: format!(
            "{:.0}%/{:.0}%/{:.0}%",
            r100 * 100.0,
            r250 * 100.0,
            r500 * 100.0
        ),
        details: detail_map(vec![
            ("budget_100_recall", JsonVal::Num(round4(r100))),
            ("budget_250_recall", JsonVal::Num(round4(r250))),
            ("budget_500_recall", JsonVal::Num(round4(r500))),
            ("scope_survival_rate", JsonVal::Num(round4(scope_rate))),
            (
                "strict_budget_compliance",
                JsonVal::Num(round4(compliance_rate)),
            ),
            ("bsrc_verbatim_100tok_rate", JsonVal::Num(round4(verbatim_rate))),
        ]),
    }
}

// ---------------------------------------------------------------------------
// Dimension 2: Multilingual & Synthetic-DSL Exact Recall (EN / JA / ZH / Code)
// ---------------------------------------------------------------------------

fn eval_dim2_multilingual_and_dsl<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut raws = Vec::new();

    // (query, expected_token_substring, modality_idx: 0=EN, 1=JA, 2=ZH, 3=DSL/Code)
    let mut probes: Vec<(String, String, usize)> = Vec::new();

    for i in 0..4 {
        // 0: English technical prose
        let en_ent = rng.synth_entity(100 + i);
        let en_val = format!("{}ms", rng.range_u32(12, 95));
        let en_stmt = format!("{en_ent} consensus heartbeat timeout is {en_val} under quorum.");
        raws.push(RawFact {
            statement: en_stmt.clone(),
            source_span: (0, en_stmt.len()),
            aliases: vec![],
            title: Some(format!("en:{i}")),
        });
        probes.push((format!("{en_ent} heartbeat timeout"), en_val, 0));

        // 1: Japanese (Kanji + Katakana + cross-script ASCII->Katakana phonetic recall)
        let (ascii_name, kata_name) = rng.synth_en_katakana_pair(i);
        let ja_val = format!("{}MPa", rng.range_u32(14, 48));
        let ja_stmt = format!("{kata_name}冷却系の定格圧力上限は{ja_val}に設定されている。");
        raws.push(RawFact {
            statement: ja_stmt.clone(),
            source_span: (0, ja_stmt.len()),
            aliases: vec![(kata_name.clone(), ascii_name.clone())],
            title: Some(format!("ja:{i}")),
        });
        let ja_query = if i % 2 == 0 {
            format!("{kata_name} 定格圧力上限")
        } else {
            format!("{ascii_name} 定格圧力上限")
        };
        probes.push((ja_query, ja_val, 1));

        // 2: Chinese (ZH) technical specification
        let zh_tag = rng.range_u32(200, 999);
        let zh_ent = format!("星枢引擎{zh_tag}");
        let zh_val = format!("{}节点", rng.range_u32(5, 29));
        let zh_stmt = format!("{zh_ent}分布式仲裁集群的最小法定人数为{zh_val}。");
        raws.push(RawFact {
            statement: zh_stmt.clone(),
            source_span: (0, zh_stmt.len()),
            aliases: vec![],
            title: Some(format!("zh:{i}")),
        });
        probes.push((format!("{zh_ent} 仲裁集群 法定人数"), zh_val, 2));

        // 3: Synthetic DSL & Rust Code symbol contract
        let fn_tag = rng.range_u32(300, 999);
        let fn_name = format!("verify_sigma_frame_{i}_{fn_tag}");
        let err_code = format!("E_SIGMA_{}", rng.range_u32(4000, 4999));
        let dsl_stmt = format!(
            "rule {fn_name}(hdr: BproofHeader, tier >= 2) -> Result<Frame, {err_code}> in src/kernel_{i}.rs"
        );
        raws.push(RawFact {
            statement: dsl_stmt.clone(),
            source_span: (0, dsl_stmt.len()),
            aliases: vec![],
            title: Some(format!("dsl:{i}")),
        });
        probes.push((format!("{fn_name} BproofHeader"), err_code, 3));
    }

    // Multilingual distractors
    for d in 0..16 {
        let s = format!(
            "Auxiliary telemetry shard {d} 補助ログ記録および系统状态快照 idle_tick_{d}."
        );
        raws.push(RawFact {
            statement: s.clone(),
            source_span: (0, s.len()),
            aliases: vec![],
            title: None,
        });
    }

    for r in &raws {
        digest_acc.extend_from_slice(r.statement.as_bytes());
    }
    ingest_raw_facts(&mut store, &mut index, tok, &raws, "dim2", 20_800);
    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim2 bpack");
    let engine = OverlayEngine::from_bpack(bpack);

    let mut per_mod_hits = [0usize; 4];
    let mut per_mod_tot = [0usize; 4];

    for (q, expected_val, m_idx) in &probes {
        per_mod_tot[*m_idx] += 1;
        let (hits, stats) = engine.search(tok, q, &[], None, 12);
        let packed = engine.pack_hits(tok, &hits, 180, 0.0, stats);
        if packed.text.contains(expected_val.as_str()) {
            per_mod_hits[*m_idx] += 1;
        }
    }

    let en_r = (per_mod_hits[0] as f64) / (per_mod_tot[0] as f64);
    let ja_r = (per_mod_hits[1] as f64) / (per_mod_tot[1] as f64);
    let zh_r = (per_mod_hits[2] as f64) / (per_mod_tot[2] as f64);
    let dsl_r = (per_mod_hits[3] as f64) / (per_mod_tot[3] as f64);
    let score = (en_r + ja_r + zh_r + dsl_r) / 4.0;
    let threshold = 0.90;

    SigmaDimensionScore {
        id: 2,
        key: "multilingual_and_synthetic_dsl_recall",
        title: "Multilingual & Synthetic-DSL Exact Recall (EN/JA/ZH/Code)",
        score,
        target_threshold: threshold,
        passed: score >= threshold,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "EN/JA/ZH/DSL",
        primary_metric_display: format!(
            "{:.0}%/{:.0}%/{:.0}%/{:.0}%",
            en_r * 100.0,
            ja_r * 100.0,
            zh_r * 100.0,
            dsl_r * 100.0
        ),
        details: detail_map(vec![
            ("en_exact_recall", JsonVal::Num(round4(en_r))),
            ("ja_exact_recall", JsonVal::Num(round4(ja_r))),
            ("zh_exact_recall", JsonVal::Num(round4(zh_r))),
            ("synthetic_dsl_code_recall", JsonVal::Num(round4(dsl_r))),
        ]),
    }
}

// ---------------------------------------------------------------------------
// Dimension 3: Temporal Update & Contradiction Detection Accuracy
// ---------------------------------------------------------------------------

fn eval_dim3_temporal_and_contradiction<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut source_buf = String::with_capacity(4096);
    let mut raws = Vec::new();
    let mut updates: Vec<(String, u32, u32, usize, usize)> = Vec::new();

    for i in 0..8 {
        let ent = rng.synth_entity(200 + i);
        let old_limit = rng.range_u32(100, 299);
        let new_limit = rng.range_u32(400, 699);
        let old_stmt = format!("{ent} rate limit is {old_limit} req/s on 2026-03-10.");
        let st = source_buf.len();
        source_buf.push_str(&old_stmt);
        source_buf.push('\n');
        raws.push(RawFact {
            statement: old_stmt.clone(),
            source_span: (st, st + old_stmt.len()),
            aliases: vec![],
            title: Some(format!("rate:{i}")),
        });
        updates.push((ent, old_limit, new_limit, st, old_stmt.len()));
    }

    digest_acc.extend_from_slice(source_buf.as_bytes());
    let base_ids = ingest_raw_facts(&mut store, &mut index, tok, &raws, "policy", 20_522);
    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim3 bpack");
    let mut engine = OverlayEngine::from_bpack(bpack);
    let tree = BsrcMerkleTree::build(source_buf.as_bytes());

    // Issue certificates sealing the pre-update facts BEFORE supersession.
    let mut pre_update_certs = Vec::with_capacity(updates.len());
    for (i, &fid) in base_ids.iter().enumerate() {
        let cert = BproofCertificate::issue_from_engine(
            &engine,
            &tree,
            BproofIssueParams {
                manifest_gen: engine.manifest_generation(),
                as_of_day: 20_525,
                min_trust_tier: TRUST_TIER_L1_CORROBORATED,
                ..BproofIssueParams::default()
            },
            &[(fid, TRUST_TIER_L1_CORROBORATED)],
        )
        .unwrap_or_else(|e| panic!("pre-update cert {i}: {e}"));
        pre_update_certs.push(cert);
    }

    // Apply temporal supersession updates into live OverlayEngine delta.
    let mut active_recall_ok = 0usize;
    let mut stale_contradiction_caught = 0usize;

    for (i, (ent, old_v, new_v, _, _)) in updates.iter().enumerate() {
        let new_stmt = format!("{ent} rate limit is {new_v} req/s on 2026-11-20.");
        let (_new_ids, superseded) = engine
            .upsert_fact_auto_supersede(tok, &new_stmt, "policy", None, Vec::new())
            .expect("temporal upsert");

        let q = format!("{ent} rate limit");
        let (hits, stats) = engine.search(tok, &q, std::slice::from_ref(ent), None, 8);
        let packed = engine.pack_hits(tok, &hits, 128, 0.0, stats);
        let has_new = packed.text.contains(&new_v.to_string());
        let leaked_old = packed.text.contains(&format!(" {old_v} "));
        if has_new && !leaked_old && !superseded.is_empty() {
            active_recall_ok += 1;
        }

        // Auditing the stale pre-update certificate against the live engine must reject it as revoked!
        let ctx = BproofVerifyContext {
            engine: Some(&engine),
            required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            ..BproofVerifyContext::default()
        };
        let audit = verify_bproof_offline(&pre_update_certs[i], source_buf.as_bytes(), &ctx);
        if !audit.valid
            && matches!(
                audit.reject_reason,
                Some(BproofRejectReason::FactRevoked { .. })
            )
        {
            stale_contradiction_caught += 1;
        }
    }

    let sup_acc = (active_recall_ok as f64) / (updates.len() as f64);
    let contra_acc = (stale_contradiction_caught as f64) / (updates.len() as f64);
    let score = 0.5 * sup_acc + 0.5 * contra_acc;
    let threshold = 0.95;

    SigmaDimensionScore {
        id: 3,
        key: "temporal_update_and_contradiction_accuracy",
        title: "Temporal Update & Contradiction Detection Accuracy",
        score,
        target_threshold: threshold,
        passed: score >= threshold,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "Supersede / Revoke",
        primary_metric_display: format!("{:.0}% / {:.0}%", sup_acc * 100.0, contra_acc * 100.0),
        details: detail_map(vec![
            ("temporal_supersession_accuracy", JsonVal::Num(round4(sup_acc))),
            (
                "stale_proof_contradiction_rejection",
                JsonVal::Num(round4(contra_acc)),
            ),
        ]),
    }
}

// ---------------------------------------------------------------------------
// Dimension 4: Prefix Stability & Multi-Turn Delta Efficiency
// ---------------------------------------------------------------------------

fn eval_dim4_prefix_stability_and_delta<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut raws = Vec::new();
    let mut entities = Vec::new();

    for i in 0..8 {
        let ent = rng.synth_entity(300 + i);
        let cap = rng.range_u32(64, 512);
        let stmt = format!(
            "{ent} persistent KV ring buffer capacity is {cap} MiB with zero-copy pinning."
        );
        digest_acc.extend_from_slice(stmt.as_bytes());
        raws.push(RawFact {
            statement: stmt.clone(),
            source_span: (0, stmt.len()),
            aliases: vec![],
            title: Some(format!("kv:{i}")),
        });
        entities.push(ent);
    }

    let dim4_ids = ingest_raw_facts(&mut store, &mut index, tok, &raws, "session", 20_800);
    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim4 bpack");
    let mut engine = OverlayEngine::from_bpack(bpack);
    engine.pin_session_anchor("sigma-bench-sess", dim4_ids[0]);

    let mut prev_prefix: Vec<u32> = Vec::new();
    let mut monotonic_turns = 0usize;
    let turn_schedule = [0usize, 1, 1, 2, 3, 2];
    let total_turns = turn_schedule.len();

    for (turn_idx, &ent_idx) in turn_schedule.iter().enumerate() {
        let ent = &entities[ent_idx];
        let q = format!("Inspect {ent} persistent KV ring buffer capacity");
        let res = engine.session_turn(tok, "sigma-bench-sess", &q, 384, 0.65, 16);
        if turn_idx == 0 {
            if !res.resident_prefix_tokens.is_empty() {
                monotonic_turns += 1;
            }
        } else {
            let is_monotonic_prefix = res.resident_prefix_tokens.len() >= prev_prefix.len()
                && res.resident_prefix_tokens[..prev_prefix.len()] == prev_prefix[..];
            if is_monotonic_prefix && res.prefix_reused {
                monotonic_turns += 1;
            }
        }
        prev_prefix = res.resident_prefix_tokens;
    }

    // Multi-turn preconscious delta efficiency: unseen entity fires compact delta; immediate repeat emits 0 redundant tokens.
    let unseen_ent = &entities[6];
    let first_delta = engine.preconscious_delta_repack(
        tok,
        "sigma-bench-pre",
        &format!("Checking {unseen_ent} ring buffer"),
        None,
        128,
        12,
    );
    let repeat_delta = engine.preconscious_delta_repack(
        tok,
        "sigma-bench-pre",
        &format!("Checking {unseen_ent} ring buffer"),
        None,
        128,
        12,
    );
    let delta_eff = if first_delta.triggered
        && first_delta.delta_tokens > 0
        && first_delta.delta_tokens <= 128
        && !repeat_delta.triggered
        && repeat_delta.delta_tokens == 0
    {
        1.0
    } else {
        0.0
    };

    let prefix_rate = (monotonic_turns as f64) / (total_turns as f64);
    let score = 0.65 * prefix_rate + 0.35 * delta_eff;
    let threshold = 0.95;

    SigmaDimensionScore {
        id: 4,
        key: "prefix_stability_and_delta_efficiency",
        title: "Prefix Stability & Multi-Turn Delta Efficiency",
        score,
        target_threshold: threshold,
        passed: score >= threshold,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "KV Monotonic / Repeat-0",
        primary_metric_display: format!("{:.0}% / {:.0}%", prefix_rate * 100.0, delta_eff * 100.0),
        details: detail_map(vec![
            (
                "monotonic_prefix_stability",
                JsonVal::Num(round4(prefix_rate)),
            ),
            ("zero_redundant_repeat_delta", JsonVal::Num(round4(delta_eff))),
            (
                "final_resident_prefix_tokens",
                JsonVal::UInt(prev_prefix.len() as u64),
            ),
            (
                "first_novel_delta_tokens",
                JsonVal::UInt(first_delta.delta_tokens as u64),
            ),
        ]),
    }
}

// ---------------------------------------------------------------------------
// Dimension 5: Multi-Source Independence & Summary-Drift Immunity
// ---------------------------------------------------------------------------

fn eval_dim5_multisource_and_drift_immunity<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut source_buf = String::with_capacity(4096);
    let mut raws = Vec::new();
    let mut cases: Vec<(String, String, String, String)> = Vec::new(); // (entity, exact_verbatim_clause, v_source_a, v_source_b)

    for i in 0..6 {
        let ent = rng.synth_entity(400 + i);
        let whole = rng.range_u32(11, 89);
        let dec = rng.range_u32(101, 997);
        let exact_val = format!("{whole}.{dec}");
        let alt_val = format!("{}.{}", whole + 3, dec);

        // Source A carries an exact high-precision verbatim clause in .bsrc;
        // Source B carries an independent conflicting measurement;
        // Source A's duplicate paraphrase must be deduped while Source B's distinct number MUST survive dedup!
        let verbatim_a = format!(
            "{ent} primary sensor calibration constant is {exact_val} mV/K [calibrated: ISO-17025-LabA]."
        );
        let st_a = source_buf.len();
        source_buf.push_str(&verbatim_a);
        source_buf.push('\n');

        let compact_a = format!("{ent} primary sensor calibration constant is {exact_val} mV/K.");
        let conflict_b = format!("{ent} primary sensor calibration constant is {alt_val} mV/K.");

        raws.push(RawFact {
            statement: compact_a,
            source_span: (st_a, st_a + verbatim_a.len()),
            aliases: vec![],
            title: Some(format!("labA:{i}")),
        });
        raws.push(RawFact {
            statement: conflict_b,
            source_span: (0, 0),
            aliases: vec![],
            title: Some(format!("labB:{i}")),
        });
        cases.push((ent, "[calibrated: ISO-17025-LabA]".to_string(), exact_val, alt_val));
    }

    digest_acc.extend_from_slice(source_buf.as_bytes());
    let bsrc = build_in_memory_bsrc(&source_buf);
    ingest_raw_facts(&mut store, &mut index, tok, &raws, "sensors", 20_800);
    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim5 bpack");
    let engine = OverlayEngine::from_bpack(bpack);

    let mut conflict_preserved = 0usize;
    let mut drift_immune_verbatim = 0usize;

    for (ent, exact_tag, val_a, val_b) in &cases {
        let q = format!("{ent} sensor calibration constant");
        let (hits, stats) = engine.search(tok, &q, std::slice::from_ref(ent), None, 12);
        // Conflict-safe DedupSignature must preserve BOTH independent numeric readings (val_a and val_b).
        let dedup_pack =
            engine.pack_hits_dedup(tok, &hits, 250, 0.0, DEFAULT_DEDUP_THRESHOLD, stats);
        if dedup_pack.text.contains(val_a.as_str()) && dedup_pack.text.contains(val_b.as_str()) {
            conflict_preserved += 1;
        }

        // Verbatim promotion from .bsrc recovers exact provenance qualifier + unrounded decimals (0% summary drift).
        let q_toks = tok.encode_text(&q);
        let (bhits, _) = engine.base().search_block_max_wand(&q_toks, None, None, 8);
        let promoted = engine
            .base()
            .pack_with_verbatim_promotion(tok, &bhits, 250, Some(&bsrc), 2);
        let promoted_txt = tok.decode(&promoted);
        if promoted_txt.contains(val_a.as_str()) && promoted_txt.contains(exact_tag.as_str()) {
            drift_immune_verbatim += 1;
        }
    }

    let indep_rate = (conflict_preserved as f64) / (cases.len() as f64);
    let drift_immunity = (drift_immune_verbatim as f64) / (cases.len() as f64);
    let score = 0.5 * indep_rate + 0.5 * drift_immunity;
    let threshold = 0.95;

    SigmaDimensionScore {
        id: 5,
        key: "multisource_independence_and_drift_immunity",
        title: "Multi-Source Independence & Summary-Drift Immunity",
        score,
        target_threshold: threshold,
        passed: score >= threshold,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "Conflict-Safe / Zero-Drift",
        primary_metric_display: format!(
            "{:.0}% / {:.0}%",
            indep_rate * 100.0,
            drift_immunity * 100.0
        ),
        details: detail_map(vec![
            (
                "independent_numeric_conflict_survival",
                JsonVal::Num(round4(indep_rate)),
            ),
            (
                "verbatim_summary_drift_immunity",
                JsonVal::Num(round4(drift_immunity)),
            ),
        ]),
    }
}

// ---------------------------------------------------------------------------
// Dimension 6: Snapshot Diff & Merge Determinism
// ---------------------------------------------------------------------------

fn compute_snapshot_diff(
    snap_a: &Bpack,
    tomb_a: Option<&Tombstone>,
    snap_b: &Bpack,
    tomb_b: Option<&Tombstone>,
) -> (BTreeSet<FactId>, BTreeSet<FactId>, BTreeSet<FactId>) {
    let live_ids = |bp: &Bpack, tb: Option<&Tombstone>| -> BTreeSet<FactId> {
        let mut s = BTreeSet::new();
        for d in 0..bp.num_facts() {
            if tb.is_some_and(|t| t.is_dead(d)) {
                continue;
            }
            if let Some(m) = bp.fact_meta(d) {
                if !m.is_superseded() {
                    s.insert(m.fact_id_hash);
                }
            }
        }
        s
    };
    let set_a = live_ids(snap_a, tomb_a);
    let set_b = live_ids(snap_b, tomb_b);
    let added: BTreeSet<FactId> = set_b.difference(&set_a).copied().collect();
    let removed: BTreeSet<FactId> = set_a.difference(&set_b).copied().collect();
    let unchanged: BTreeSet<FactId> = set_a.intersection(&set_b).copied().collect();
    (added, removed, unchanged)
}

fn eval_dim6_snapshot_diff_and_merge<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store_a = Store::new();
    let mut idx_a = Index::new();
    let mut store_b = Store::new();
    let mut idx_b = Index::new();

    let mut shared_raws = Vec::new();
    let mut branch_b_only = Vec::new();
    for i in 0..8 {
        let ent = rng.synth_entity(500 + i);
        let v = rng.range_u32(10, 99);
        let stmt = format!("{ent} invariant epoch counter is {v}.");
        digest_acc.extend_from_slice(stmt.as_bytes());
        shared_raws.push(RawFact {
            statement: stmt.clone(),
            source_span: (0, stmt.len()),
            aliases: vec![],
            title: Some(format!("shared:{i}")),
        });
    }
    for i in 0..4 {
        let ent = rng.synth_entity(550 + i);
        let v = rng.range_u32(100, 999);
        let stmt = format!("{ent} newly merged capability vector is {v}.");
        digest_acc.extend_from_slice(stmt.as_bytes());
        branch_b_only.push(RawFact {
            statement: stmt.clone(),
            source_span: (0, stmt.len()),
            aliases: vec![],
            title: Some(format!("branchB:{i}")),
        });
    }

    let ids_a = ingest_raw_facts(&mut store_a, &mut idx_a, tok, &shared_raws, "git", 20_800);
    let _ = ingest_raw_facts(&mut store_b, &mut idx_b, tok, &shared_raws, "git", 20_800);
    let ids_b_new =
        ingest_raw_facts(&mut store_b, &mut idx_b, tok, &branch_b_only, "git", 20_801);

    let pack_a = Bpack::from_bytes(compile_to_bytes(
        &store_a,
        &idx_a,
        tok,
        &BuildOptions::default(),
    ))
    .expect("pack_a");
    let pack_b = Bpack::from_bytes(compile_to_bytes(
        &store_b,
        &idx_b,
        tok,
        &BuildOptions::default(),
    ))
    .expect("pack_b");

    // Tombstone 2 shared facts in snapshot B to simulate deletion + addition diff.
    let mut tomb_b = Tombstone::new(pack_b.num_facts());
    let mut killed = 0usize;
    for d in 0..pack_b.num_facts() {
        if let Some(m) = pack_b.fact_meta(d) {
            if m.fact_id_hash == ids_a[0] || m.fact_id_hash == ids_a[1] {
                tomb_b.mark_dead(d);
                killed += 1;
            }
        }
    }

    let (added, removed, unchanged) = compute_snapshot_diff(&pack_a, None, &pack_b, Some(&tomb_b));
    let diff_exact = killed == 2
        && added.len() == ids_b_new.len()
        && removed.len() == 2
        && unchanged.len() == (ids_a.len() - 2);

    // Zero-retokenize binary merge determinism: two independent merge executions must yield identical SHA-256 digests.
    let mut tomb_a_for_merge = Tombstone::new(pack_a.num_facts());
    for d in 0..pack_a.num_facts() {
        if let Some(m) = pack_a.fact_meta(d) {
            if m.fact_id_hash == ids_a[0] || m.fact_id_hash == ids_a[1] {
                tomb_a_for_merge.mark_dead(d);
            }
        }
    }
    let merge_inputs = [
        (&pack_a, Some(&tomb_a_for_merge)),
        (&pack_b, Some(&tomb_b)),
    ];
    let merged_bytes_1 =
        merge_bpacks_to_bytes(&merge_inputs, &BuildOptions::default()).expect("merge 1");
    let merged_bytes_2 =
        merge_bpacks_to_bytes(&merge_inputs, &BuildOptions::default()).expect("merge 2");
    let h1 = hash256(&merged_bytes_1);
    let h2 = hash256(&merged_bytes_2);
    let merged_pack = Bpack::from_bytes(merged_bytes_1).expect("merged bpack");
    let merge_deterministic = h1 == h2
        && merged_pack.verify_integrity().is_ok()
        && merged_pack.num_facts() as usize == (ids_a.len() - 2 + ids_b_new.len());

    let score = 0.5 * f64::from(u8::from(diff_exact))
        + 0.5 * f64::from(u8::from(merge_deterministic));

    SigmaDimensionScore {
        id: 6,
        key: "snapshot_diff_and_merge_determinism",
        title: "Snapshot Diff & Merge Determinism",
        score,
        target_threshold: 1.0,
        passed: score == 1.0,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "Bit-Exact Digest",
        primary_metric_display: format!(
            "{} (+{} / -{})",
            if merge_deterministic { "MATCH" } else { "DRIFT" },
            added.len(),
            removed.len()
        ),
        details: detail_map(vec![
            ("diff_added", JsonVal::UInt(added.len() as u64)),
            ("diff_removed", JsonVal::UInt(removed.len() as u64)),
            ("diff_unchanged", JsonVal::UInt(unchanged.len() as u64)),
            ("diff_exact", JsonVal::Bool(diff_exact)),
            ("merge_bit_identical", JsonVal::Bool(merge_deterministic)),
            ("merged_bpack_sha256", JsonVal::Str(hex_encode_32(&h1))),
        ]),
    }
}

// ---------------------------------------------------------------------------
// Dimension 7: < 100µs Bproof Offline Audit Latency & Tamper Rejection (100%)
// ---------------------------------------------------------------------------

fn eval_dim7_bproof_audit_and_tamper<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> (SigmaDimensionScore, f64, f64) {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut source_buf = String::with_capacity(20_000);
    let mut raws = Vec::new();
    let mut span_coords = Vec::new();

    // Build a > 18 KiB (5-page) procedural .bsrc corpus with 10 facts spread across pages.
    for i in 0..10 {
        let ent = rng.synth_entity(600 + i);
        let checksum_val = rng.range_u32(10_000, 99_999);
        let stmt = format!(
            "{ent} sovereign page-sealed invariant value is {checksum_val} on 2026-12-16."
        );
        let st = source_buf.len();
        source_buf.push_str(&stmt);
        source_buf.push('\n');
        raws.push(RawFact {
            statement: stmt.clone(),
            source_span: (st, st + stmt.len()),
            aliases: vec![],
            title: Some(format!("proof:{i}")),
        });
        span_coords.push((st, stmt.len()));
        // Pad ~1.8 KiB between facts so spans distribute across multiple 4 KiB pages.
        for p in 0..24 {
            source_buf.push_str(&format!(
                "PagePaddingBlock-{i}-{p}: deterministic verifiable sidecar filler bytes.\n"
            ));
        }
    }

    digest_acc.extend_from_slice(source_buf.as_bytes());
    let bsrc = build_in_memory_bsrc(&source_buf);
    let bsrc_bytes = bsrc.as_str().as_bytes();
    let tree = BsrcMerkleTree::from_bsrc_store(&bsrc);

    let fact_ids = ingest_raw_facts(&mut store, &mut index, tok, &raws, "bproof", 20_804);
    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim7 bpack");
    let mut engine = OverlayEngine::from_bpack(bpack);

    // Issue a 64B-header BproofCertificate sealing 2 spans on Page 0 for sub-100us SLA audit,
    // plus a multi-page certificate for 30 adversarial tamper trials.
    let sla_cert = BproofCertificate::issue_from_engine(
        &engine,
        &tree,
        BproofIssueParams {
            manifest_gen: engine.manifest_generation(),
            as_of_day: 20_804,
            modality: 1,
            conformal_alpha_q8: 13,
            min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            unsat_checked: true,
        },
        &[
            (fact_ids[0], TRUST_TIER_L2_VERIFIED),
            (fact_ids[1], TRUST_TIER_L1_CORROBORATED),
        ],
    )
    .expect("sla_cert");

    let valid_ctx = BproofVerifyContext {
        expected_merkle_root: Some(tree.root()),
        expected_manifest_gen: Some(engine.manifest_generation()),
        required_as_of_day: Some(20_804),
        required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
        require_unsat_checked: true,
        max_conformal_alpha_q8: Some(25),
        engine: Some(&engine),
        revoked_fact_ids: &[],
        live_trust_tiers: &[],
        enforce_bitemporal_window: true,
    };

    let _warm = verify_bproof_offline(&sla_cert, bsrc_bytes, &valid_ctx);
    let mut samples_ns = Vec::with_capacity(21);
    let mut valid_passes = 0usize;
    for _ in 0..21 {
        let rep = verify_bproof_offline(&sla_cert, bsrc_bytes, &valid_ctx);
        if rep.valid {
            valid_passes += 1;
        }
        samples_ns.push(rep.elapsed_ns);
    }
    samples_ns.sort_unstable();
    let median_us = (samples_ns[samples_ns.len() / 2] as f64) / 1_000.0;

    // 30 adversarial tamper trials:
    // - 10 random 1-byte .bsrc modifications across distinct pages/spans
    // - 10 trust-tier demotion / policy mismatch attacks
    // - 10 fact revocation / tombstone attacks
    let mut tamper_rejected = 0usize;
    let total_tamper_trials = 30usize;

    for i in 0..10 {
        let cert_i = BproofCertificate::issue_from_engine(
            &engine,
            &tree,
            BproofIssueParams {
                min_trust_tier: TRUST_TIER_L1_CORROBORATED,
                ..BproofIssueParams::default()
            },
            &[(fact_ids[i], TRUST_TIER_L1_CORROBORATED)],
        )
        .expect("cert_i");

        // (A) 1-byte .bsrc bit-flip inside span i
        let (st, len) = span_coords[i];
        let mut tampered_bsrc = bsrc_bytes.to_vec();
        let flip_idx = st + ((rng.next_u64() as usize) % len);
        tampered_bsrc[flip_idx] ^= 0x01;
        let rep_byte =
            verify_bproof_offline(&cert_i, &tampered_bsrc, &BproofVerifyContext::default());
        if !rep_byte.valid
            && matches!(
                rep_byte.reject_reason,
                Some(BproofRejectReason::MerkleProofFailed { .. })
            )
        {
            tamper_rejected += 1;
        }

        // (B) Live trust-tier demotion to ColdArchive
        let demoted = [(fact_ids[i], TRUST_TIER_COLD_ARCHIVE)];
        let tier_ctx = BproofVerifyContext {
            required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            live_trust_tiers: &demoted,
            ..BproofVerifyContext::default()
        };
        let rep_tier = verify_bproof_offline(&cert_i, bsrc_bytes, &tier_ctx);
        if !rep_tier.valid
            && matches!(
                rep_tier.reject_reason,
                Some(BproofRejectReason::TrustTierMismatch { .. })
            )
        {
            tamper_rejected += 1;
        }

        // (C) Tombstone revocation in OverlayEngine (.btomb)
        let _ = engine.tombstone_fact(fact_ids[i]);
        let tomb_ctx = BproofVerifyContext {
            engine: Some(&engine),
            required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            ..BproofVerifyContext::default()
        };
        let rep_tomb = verify_bproof_offline(&cert_i, bsrc_bytes, &tomb_ctx);
        if !rep_tomb.valid
            && rep_tomb.reject_reason
                == Some(BproofRejectReason::FactRevoked {
                    fact_id: fact_ids[i],
                })
        {
            tamper_rejected += 1;
        }
    }

    let valid_rate = (valid_passes as f64) / 21.0;
    let rejection_rate = (tamper_rejected as f64) / (total_tamper_trials as f64);
    let sla_ok = median_us < 100.0;
    let score = if sla_ok {
        0.5 * valid_rate + 0.5 * rejection_rate
    } else {
        0.5 * rejection_rate
    };

    let dim = SigmaDimensionScore {
        id: 7,
        key: "bproof_offline_audit_and_tamper_rejection",
        title: "Sub-100us Bproof Offline Audit & Tamper Rejection",
        score,
        target_threshold: 1.0,
        passed: valid_rate == 1.0 && rejection_rate == 1.0 && sla_ok,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "Median Audit / Reject",
        primary_metric_display: format!("{median_us:.2} us / {:.1}%", rejection_rate * 100.0),
        details: detail_map(vec![
            ("median_verify_us", JsonVal::Num(round3(median_us))),
            ("within_100us_sla", JsonVal::Bool(sla_ok)),
            (
                "tamper_trials_total",
                JsonVal::UInt(total_tamper_trials as u64),
            ),
            (
                "tamper_trials_rejected",
                JsonVal::UInt(tamper_rejected as u64),
            ),
            (
                "tamper_rejection_rate",
                JsonVal::Num(round4(rejection_rate)),
            ),
            ("bsrc_pages", JsonVal::UInt(tree.num_pages() as u64)),
        ]),
    };

    (dim, median_us, rejection_rate)
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Execute the complete deterministic, zero-GPU, zero-network 7-Dimensional
/// Babelea Sigma Benchmark Suite using the shared `o200k_base` BPE tokenizer.
pub fn run_sigma_benchmark_suite(seed: u64) -> SigmaBenchReport {
    run_sigma_benchmark_suite_with_tokenizer(seed, bench_tokenizer())
}

/// Execute the 7-Dimensional Babelea Sigma Benchmark Suite with an explicit [`Tokenizer`].
pub fn run_sigma_benchmark_suite_with_tokenizer<T: Tokenizer>(
    seed: u64,
    tokenizer: &T,
) -> SigmaBenchReport {
    let suite_start = Instant::now();
    let mut rng = ProceduralRng::new(seed);
    let mut digest_acc = Vec::with_capacity(32_768);
    digest_acc.extend_from_slice(&seed.to_le_bytes());

    let d1 = eval_dim1_budget_and_scope(&mut rng, tokenizer, &mut digest_acc);
    let d2 = eval_dim2_multilingual_and_dsl(&mut rng, tokenizer, &mut digest_acc);
    let d3 = eval_dim3_temporal_and_contradiction(&mut rng, tokenizer, &mut digest_acc);
    let d4 = eval_dim4_prefix_stability_and_delta(&mut rng, tokenizer, &mut digest_acc);
    let d5 = eval_dim5_multisource_and_drift_immunity(&mut rng, tokenizer, &mut digest_acc);
    let d6 = eval_dim6_snapshot_diff_and_merge(&mut rng, tokenizer, &mut digest_acc);
    let (d7, median_verify_us, tamper_rejection_rate) =
        eval_dim7_bproof_audit_and_tamper(&mut rng, tokenizer, &mut digest_acc);

    let dimensions = vec![d1, d2, d3, d4, d5, d6, d7];
    let overall_score =
        dimensions.iter().map(|d| d.score).sum::<f64>() / (dimensions.len() as f64);
    let all_passed = dimensions.iter().all(|d| d.passed);
    let corpus_digest_hex = hex_encode_32(&hash256(&digest_acc));
    let total_elapsed_ms = (suite_start.elapsed().as_nanos() as f64) / 1_000_000.0;

    SigmaBenchReport {
        seed,
        corpus_digest_hex,
        dimensions,
        overall_score,
        bproof_median_verify_us: median_verify_us,
        bproof_tamper_rejection_rate: tamper_rejection_rate,
        total_elapsed_ms,
        all_passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_procedural_rng_produces_distinct_reproducible_corpora() {
        let mut r1 = ProceduralRng::new(42);
        let mut r2 = ProceduralRng::new(42);
        let mut r3 = ProceduralRng::new(43);
        let e1 = r1.synth_entity(0);
        let e2 = r2.synth_entity(0);
        let e3 = r3.synth_entity(0);
        assert_eq!(e1, e2);
        assert_ne!(e1, e3);
    }
}
