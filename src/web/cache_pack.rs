//! Local `.bpack` + `.bsrc` TTL cache, strict token-budget packing, `unresponsive_engines`
//! diagnostic reporting, and `Bproof` cryptographic URL/span proof generation for web search.

use crate::bpack::{write_bpack_with_source, Bpack, BsrcStore, BuildOptions};
use crate::fact::FactId;
use crate::index::Index;
use crate::ingest::biba_manifest::TrustTier;
use crate::ingest::{ingest_raw_facts, RawFact};
use crate::serve::bproof::{
    hash256, hex_encode_32, verify_bproof_offline, BproofCertificate, BproofError,
    BproofIssueParams, BproofSpanInput, BproofVerifyContext, BproofVerifyReport, BsrcMerkleTree,
    TRUST_TIER_L0_UNTRUSTED, TRUST_TIER_L1_CORROBORATED,
};
use crate::serve::{parse_json, JsonVal};
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use crate::web::quarantine::{QuarantineConfig, QuarantinedClaim, WebQuarantinePipeline};
use crate::web::rustxng_client::{
    RustXngClient, RustXngError, RustXngResult, RustXngSearchRequest, RustXngSearchResponse,
    RustXngUnresponsiveEngine,
};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Default TTL for cached `.bpack` + `.bsrc` web search entries (15 minutes).
pub const DEFAULT_WEB_CACHE_TTL_SECS: u64 = 900;

/// Default strict token budget for packed web search context.
pub const DEFAULT_WEB_BUDGET_TOKENS: usize = 500;

/// Errors returned by [`WebCachePacker`].
#[derive(Debug)]
pub enum WebCacheError {
    /// Upstream RustXNG HTTP client error.
    Client(RustXngError),
    /// Filesystem or `.bpack` / `.bsrc` I/O error.
    Io(io::Error),
    /// `Bproof` issuance or encoding error.
    Bproof(BproofError),
    /// Corrupted or invalid cache metadata.
    Metadata(String),
}

impl fmt::Display for WebCacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Client(e) => write!(f, "web search client error: {e}"),
            Self::Io(e) => write!(f, "web cache I/O error: {e}"),
            Self::Bproof(e) => write!(f, "web Bproof error: {e}"),
            Self::Metadata(msg) => write!(f, "web cache metadata error: {msg}"),
        }
    }
}

impl std::error::Error for WebCacheError {}

impl From<RustXngError> for WebCacheError {
    fn from(e: RustXngError) -> Self {
        Self::Client(e)
    }
}

impl From<io::Error> for WebCacheError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<BproofError> for WebCacheError {
    fn from(e: BproofError) -> Self {
        Self::Bproof(e)
    }
}

/// Configuration for [`WebCachePacker`].
#[derive(Clone, Debug)]
pub struct WebCacheConfig {
    /// Directory where `<key>.bpack`, `<key>.bsrc`, `<key>.bproof`, and `<key>.meta.json` are stored.
    pub cache_dir: PathBuf,
    /// Cache entry time-to-live in seconds.
    pub ttl_secs: u64,
    /// Strict maximum token budget for the packed output text.
    pub budget_tokens: usize,
    /// Phase 6A quarantine pipeline configuration.
    pub quarantine: QuarantineConfig,
    /// Bitemporal `as_of_day` stamped onto `Bproof` certificates (days since Unix epoch).
    pub as_of_day: i32,
    /// Whether directive-flagged prompt-injection claims may enter the packed output (default `false`).
    pub include_quarantined_directives: bool,
}

impl Default for WebCacheConfig {
    fn default() -> Self {
        Self {
            cache_dir: std::env::temp_dir().join("babelea_web_cache"),
            ttl_secs: DEFAULT_WEB_CACHE_TTL_SECS,
            budget_tokens: DEFAULT_WEB_BUDGET_TOKENS,
            quarantine: QuarantineConfig::default(),
            as_of_day: 20_804, // 2026-12-16
            include_quarantined_directives: false,
        }
    }
}

/// One packed, URL-attributed claim included in a [`WebSearchPackedResult`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedWebSpan {
    pub fact_id: FactId,
    pub url: String,
    pub title: String,
    pub statement: String,
    pub trust_tier: TrustTier,
    /// Byte start offset inside the `.bsrc` verbatim source text covering `[URL: <url>]\n<statement>`.
    pub bsrc_byte_start: usize,
    /// Byte length inside the `.bsrc` verbatim source text.
    pub bsrc_byte_len: usize,
    pub tokens: usize,
}

/// Complete output of a cached, quarantined, budget-packed, and `Bproof`-certified web search.
#[derive(Clone, Debug)]
pub struct WebSearchPackedResult {
    pub query: String,
    pub cache_key: String,
    pub cache_hit: bool,
    pub bpack_path: PathBuf,
    pub bsrc_path: PathBuf,
    pub bproof_path: PathBuf,
    pub packed_text: String,
    pub used_tokens: usize,
    pub budget_tokens: usize,
    pub packed_spans: Vec<PackedWebSpan>,
    pub total_quarantined_claims: usize,
    pub promoted_l1_count: usize,
    pub quarantined_injection_count: usize,
    pub unresponsive_engines: Vec<RustXngUnresponsiveEngine>,
    pub bproof: Option<BproofCertificate>,
    pub bsrc_merkle_root_hex: Option<String>,
}

#[derive(Clone, Debug)]
struct CachedClaimRecord {
    fact_id: FactId,
    url: String,
    title: String,
    statement: String,
    tier: TrustTier,
    bsrc_byte_start: usize,
    bsrc_byte_len: usize,
    quarantined_directive: bool,
}

#[derive(Clone, Debug)]
struct CacheMetaFile {
    query: String,
    created_epoch_secs: u64,
    ttl_secs: u64,
    promoted_l1_count: usize,
    quarantined_injection_count: usize,
    unresponsive_engines: Vec<RustXngUnresponsiveEngine>,
    claims: Vec<CachedClaimRecord>,
}

/// Compute a deterministic, filesystem-safe cache key for `req`.
pub fn cache_key_for_request(req: &RustXngSearchRequest) -> String {
    let mut domains: Vec<String> = req
        .include_domains
        .iter()
        .map(|d| d.trim().to_ascii_lowercase())
        .filter(|d| !d.is_empty())
        .collect();
    domains.sort();
    domains.dedup();

    let canonical = format!(
        "q={}|max={}|dom={}|cat={}|lang={}|page={}",
        req.query.trim().to_ascii_lowercase(),
        req.max_results
            .map(|v| v.to_string())
            .unwrap_or_default(),
        domains.join(","),
        req.categories.as_deref().unwrap_or("").trim().to_ascii_lowercase(),
        req.language.as_deref().unwrap_or("").trim().to_ascii_lowercase(),
        req.pageno.map(|v| v.to_string()).unwrap_or_default(),
    );
    let digest = hash256(canonical.as_bytes());
    hex_encode_32(&digest)[..32].to_string()
}

/// Current Unix epoch timestamp in seconds.
pub fn current_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Verify a [`WebSearchPackedResult`]'s [`BproofCertificate`] offline against its persisted `.bsrc`.
pub fn verify_packed_bproof(
    result: &WebSearchPackedResult,
) -> Result<BproofVerifyReport, WebCacheError> {
    let Some(ref cert) = result.bproof else {
        return Err(WebCacheError::Bproof(BproofError::EmptySpanBatch));
    };
    let bsrc = BsrcStore::open(&result.bsrc_path)?;
    let expected_spans: Vec<(FactId, u32, u16)> = result
        .packed_spans
        .iter()
        .map(|sp| (sp.fact_id, sp.bsrc_byte_start as u32, sp.bsrc_byte_len as u16))
        .collect();
    let commitment = cert.commitment_digest();
    let ctx = BproofVerifyContext {
        expected_merkle_root: Some(cert.header.bsrc_merkle_root),
        expected_commitment_digest: Some(commitment),
        expected_fact_spans: &expected_spans,
        required_min_trust_tier: TRUST_TIER_L0_UNTRUSTED,
        full_source_audit: true,
        ..BproofVerifyContext::default()
    };
    Ok(verify_bproof_offline(cert, bsrc.as_str().as_bytes(), &ctx))
}

/// Persists quarantined web search results into `.bpack` + `.bsrc` with TTL caching,
/// strict token-budget packing, and `Bproof` cryptographic provenance certificates.
#[derive(Clone, Debug)]
pub struct WebCachePacker {
    config: WebCacheConfig,
}

impl WebCachePacker {
    /// Create a new [`WebCachePacker`] with `config`.
    pub fn new(config: WebCacheConfig) -> Self {
        Self { config }
    }

    /// Return the active [`WebCacheConfig`].
    pub fn config(&self) -> &WebCacheConfig {
        &self.config
    }

    /// Execute a cached, quarantined, budget-packed search against `client` using the current wall clock.
    pub fn search_cached<T: Tokenizer>(
        &self,
        client: &RustXngClient,
        req: &RustXngSearchRequest,
        tokenizer: &T,
    ) -> Result<WebSearchPackedResult, WebCacheError> {
        self.search_cached_at(client, req, tokenizer, current_epoch_secs())
    }

    /// Execute a cached search with an explicit `now_epoch_secs` timestamp (ideal for deterministic TTL tests).
    pub fn search_cached_at<T: Tokenizer>(
        &self,
        client: &RustXngClient,
        req: &RustXngSearchRequest,
        tokenizer: &T,
        now_epoch_secs: u64,
    ) -> Result<WebSearchPackedResult, WebCacheError> {
        self.execute_with_fetcher(req, tokenizer, now_epoch_secs, || client.search(req))
    }

    /// Provider-agnostic cache + quarantine + `.bpack`/`.bsrc` + `Bproof` execution entry point.
    ///
    /// On a fresh TTL cache hit, `fetch_fn` is never invoked (0 upstream calls).
    pub fn execute_with_fetcher<T, F>(
        &self,
        req: &RustXngSearchRequest,
        tokenizer: &T,
        now_epoch_secs: u64,
        fetch_fn: F,
    ) -> Result<WebSearchPackedResult, WebCacheError>
    where
        T: Tokenizer,
        F: FnOnce() -> Result<RustXngSearchResponse, RustXngError>,
    {
        self.execute_with_fetcher_mode(req, tokenizer, now_epoch_secs, false, fetch_fn)
    }

    /// Provider-agnostic cache execution with explicit `force_refresh` control (`web-sync` mode).
    pub fn execute_with_fetcher_mode<T, F>(
        &self,
        req: &RustXngSearchRequest,
        tokenizer: &T,
        now_epoch_secs: u64,
        force_refresh: bool,
        fetch_fn: F,
    ) -> Result<WebSearchPackedResult, WebCacheError>
    where
        T: Tokenizer,
        F: FnOnce() -> Result<RustXngSearchResponse, RustXngError>,
    {
        fs::create_dir_all(&self.config.cache_dir)?;
        let key = cache_key_for_request(req);
        let bpack_path = self.config.cache_dir.join(format!("{key}.bpack"));
        let bsrc_path = self.config.cache_dir.join(format!("{key}.bsrc"));
        let bproof_path = self.config.cache_dir.join(format!("{key}.bproof"));
        let meta_path = self.config.cache_dir.join(format!("{key}.meta.json"));

        // 1. Check warm TTL cache unless force_refresh is requested.
        if !force_refresh
            && self.config.ttl_secs > 0
            && bpack_path.exists()
            && bsrc_path.exists()
            && meta_path.exists()
        {
            if let Ok(meta) = load_cache_meta(&meta_path) {
                let age = now_epoch_secs.saturating_sub(meta.created_epoch_secs);
                let effective_ttl = self.config.ttl_secs.min(meta.ttl_secs);
                if age < effective_ttl {
                    // Validate .bpack and .bsrc integrity on cache hit.
                    let _bpack = Bpack::open(&bpack_path)?;
                    let bsrc = BsrcStore::open(&bsrc_path)?;
                    return self.build_packed_output(
                        &key,
                        true,
                        bpack_path,
                        bsrc_path,
                        bproof_path,
                        &meta,
                        bsrc.as_str(),
                        tokenizer,
                    );
                }
            }
        }

        // 2. Cache miss or TTL expired: fetch from provider and run Phase 6A quarantine.
        let resp = fetch_fn()?;
        let mut pipeline = WebQuarantinePipeline::new(self.config.quarantine.clone());
        let report = pipeline.ingest_hits(&resp.results);

        // 3. Build verbatim .bsrc source payload and ingest into .bpack v2 shard.
        let (source_text, cached_claims, raw_facts) =
            build_bsrc_and_raw_facts(&report.claims, &resp.results);

        let mut store = Store::new();
        let mut index = Index::new();
        if !raw_facts.is_empty() {
            ingest_raw_facts(
                &mut store,
                &mut index,
                tokenizer,
                &raw_facts,
                &format!("web:{key}"),
                self.config.as_of_day as i64,
            );
        }

        write_bpack_with_source(
            &bpack_path,
            &store,
            &index,
            tokenizer,
            &BuildOptions::default(),
            &source_text,
        )?;
        BsrcStore::write(&bsrc_path, &source_text)?;

        let meta = CacheMetaFile {
            query: req.query.clone(),
            created_epoch_secs: now_epoch_secs,
            ttl_secs: self.config.ttl_secs,
            promoted_l1_count: report.promoted_l1_count,
            quarantined_injection_count: report.quarantined_injection_count,
            unresponsive_engines: resp.unresponsive_engines,
            claims: cached_claims,
        };
        save_cache_meta(&meta_path, &meta)?;

        let result = self.build_packed_output(
            &key,
            false,
            bpack_path,
            bsrc_path,
            bproof_path.clone(),
            &meta,
            &source_text,
            tokenizer,
        )?;

        if let Some(ref cert) = result.bproof {
            fs::write(&bproof_path, cert.to_bytes())?;
        }

        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_packed_output<T: Tokenizer>(
        &self,
        key: &str,
        cache_hit: bool,
        bpack_path: PathBuf,
        bsrc_path: PathBuf,
        bproof_path: PathBuf,
        meta: &CacheMetaFile,
        source_text: &str,
        tokenizer: &T,
    ) -> Result<WebSearchPackedResult, WebCacheError> {
        let (packed_text, used_tokens, packed_spans) = pack_claims_within_budget(
            &meta.query,
            &meta.claims,
            self.config.budget_tokens,
            self.config.include_quarantined_directives,
            tokenizer,
        );

        let (bproof, bsrc_merkle_root_hex) = if !packed_spans.is_empty() && !source_text.is_empty()
        {
            let tree = BsrcMerkleTree::build(source_text.as_bytes());
            let root_hex = hex_encode_32(&tree.root());
            let mut min_tier = TRUST_TIER_L1_CORROBORATED;
            let mut span_inputs = Vec::with_capacity(packed_spans.len());
            for sp in &packed_spans {
                let tier_u8 = trust_tier_to_bproof_u8(sp.trust_tier);
                if tier_u8 < min_tier {
                    min_tier = tier_u8;
                }
                span_inputs.push(BproofSpanInput {
                    fact_id: sp.fact_id,
                    byte_start: sp.bsrc_byte_start,
                    byte_len: sp.bsrc_byte_len,
                    trust_tier: tier_u8,
                });
            }
            let params = BproofIssueParams {
                manifest_gen: 1,
                as_of_day: self.config.as_of_day,
                modality: 0,
                conformal_alpha_q8: 13,
                min_trust_tier: min_tier,
                unsat_checked: true,
            };
            let cert = BproofCertificate::issue(&tree, params, &span_inputs)?;
            (Some(cert), Some(root_hex))
        } else {
            (None, None)
        };

        Ok(WebSearchPackedResult {
            query: meta.query.clone(),
            cache_key: key.to_string(),
            cache_hit,
            bpack_path,
            bsrc_path,
            bproof_path,
            packed_text,
            used_tokens,
            budget_tokens: self.config.budget_tokens,
            packed_spans,
            total_quarantined_claims: meta.claims.len(),
            promoted_l1_count: meta.promoted_l1_count,
            quarantined_injection_count: meta.quarantined_injection_count,
            unresponsive_engines: meta.unresponsive_engines.clone(),
            bproof,
            bsrc_merkle_root_hex,
        })
    }
}

fn trust_tier_to_bproof_u8(tier: TrustTier) -> u8 {
    match tier {
        TrustTier::L1Corroborated => TRUST_TIER_L1_CORROBORATED,
        _ => TRUST_TIER_L0_UNTRUSTED,
    }
}

fn build_bsrc_and_raw_facts(
    claims: &[QuarantinedClaim],
    _raw_hits: &[RustXngResult],
) -> (String, Vec<CachedClaimRecord>, Vec<RawFact>) {
    let mut source_text = String::new();
    let mut records = Vec::with_capacity(claims.len());
    let mut raw_facts = Vec::with_capacity(claims.len());

    for claim in claims {
        let start = source_text.len();
        let entry = format!("[URL: {}]\n{}", claim.source_url, claim.statement);
        // BproofSpanDescriptor stores byte_len in u16 (max 65535 bytes per span).
        let capped_entry = truncate_utf8_bytes(&entry, u16::MAX as usize);
        source_text.push_str(capped_entry);
        let end = source_text.len();
        source_text.push_str("\n\n");

        let byte_len = end.saturating_sub(start);
        if byte_len == 0 {
            continue;
        }

        records.push(CachedClaimRecord {
            fact_id: claim.fact_id,
            url: claim.source_url.clone(),
            title: claim.source_title.clone(),
            statement: claim.statement.clone(),
            tier: claim.tier,
            bsrc_byte_start: start,
            bsrc_byte_len: byte_len,
            quarantined_directive: claim.quarantined_directive,
        });

        raw_facts.push(RawFact {
            statement: claim.statement.clone(),
            source_span: (start, end),
            aliases: Vec::new(),
            title: if claim.source_title.is_empty() {
                Some(claim.source_url.clone())
            } else {
                Some(claim.source_title.clone())
            },
        });
    }

    (source_text, records, raw_facts)
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn pack_claims_within_budget<T: Tokenizer>(
    query: &str,
    claims: &[CachedClaimRecord],
    budget_tokens: usize,
    include_quarantined_directives: bool,
    tokenizer: &T,
) -> (String, usize, Vec<PackedWebSpan>) {
    if budget_tokens == 0 || claims.is_empty() {
        return (String::new(), 0, Vec::new());
    }

    let query_words: Vec<String> = query
        .to_ascii_lowercase()
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        .filter(|w| !w.is_empty())
        .collect();

    let mut indices: Vec<usize> = claims
        .iter()
        .enumerate()
        .filter(|(_, c)| include_quarantined_directives || !c.quarantined_directive)
        .map(|(idx, _)| idx)
        .collect();

    indices.sort_by(|&a, &b| {
        let ca = &claims[a];
        let cb = &claims[b];
        let tier_ord = cb.tier.as_u8().cmp(&ca.tier.as_u8());
        if tier_ord != std::cmp::Ordering::Equal {
            return tier_ord;
        }
        let ov_a = query_overlap_score(&query_words, &ca.statement);
        let ov_b = query_overlap_score(&query_words, &cb.statement);
        ov_b.cmp(&ov_a).then_with(|| a.cmp(&b))
    });

    let mut packed_text = String::new();
    let mut packed_spans = Vec::new();
    let mut used_tokens = 0usize;

    for idx in indices {
        let claim = &claims[idx];
        let tier_label = match claim.tier {
            TrustTier::L1Corroborated => "L1",
            _ => "L0",
        };
        let line = format!("[{tier_label}] {} (source: {})", claim.statement, claim.url);
        let candidate = if packed_text.is_empty() {
            line.clone()
        } else {
            format!("{packed_text}\n{line}")
        };
        let cand_tokens = tokenizer.encode_text(&candidate).len();
        if cand_tokens <= budget_tokens {
            let line_tokens = cand_tokens.saturating_sub(used_tokens);
            packed_text = candidate;
            used_tokens = cand_tokens;
            packed_spans.push(PackedWebSpan {
                fact_id: claim.fact_id,
                url: claim.url.clone(),
                title: claim.title.clone(),
                statement: claim.statement.clone(),
                trust_tier: claim.tier,
                bsrc_byte_start: claim.bsrc_byte_start,
                bsrc_byte_len: claim.bsrc_byte_len,
                tokens: line_tokens,
            });
            continue;
        }

        // If nothing has been packed yet and the first claim is longer than budget_tokens,
        // binary-search a clean UTF-8 prefix that fits strictly within budget_tokens.
        if packed_spans.is_empty() {
            if let Some((fitted, tok_len)) = fit_line_prefix_to_budget(&line, budget_tokens, tokenizer)
            {
                packed_text = fitted;
                used_tokens = tok_len;
                packed_spans.push(PackedWebSpan {
                    fact_id: claim.fact_id,
                    url: claim.url.clone(),
                    title: claim.title.clone(),
                    statement: claim.statement.clone(),
                    trust_tier: claim.tier,
                    bsrc_byte_start: claim.bsrc_byte_start,
                    bsrc_byte_len: claim.bsrc_byte_len,
                    tokens: tok_len,
                });
            }
            break;
        }
    }

    (packed_text, used_tokens, packed_spans)
}

fn fit_line_prefix_to_budget<T: Tokenizer>(
    line: &str,
    budget_tokens: usize,
    tokenizer: &T,
) -> Option<(String, usize)> {
    let char_offsets: Vec<usize> = line.char_indices().map(|(i, _)| i).collect();
    if char_offsets.is_empty() {
        return None;
    }
    let mut lo = 1usize;
    let mut hi = char_offsets.len();
    let mut best: Option<(String, usize)> = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let end_byte = if mid == char_offsets.len() {
            line.len()
        } else {
            char_offsets[mid]
        };
        let slice = line[..end_byte].trim_end();
        let toks = tokenizer.encode_text(slice).len();
        if toks <= budget_tokens {
            if !slice.is_empty() {
                best = Some((slice.to_string(), toks));
            }
            lo = mid + 1;
        } else {
            if mid == 1 {
                break;
            }
            hi = mid - 1;
        }
    }
    best
}

fn query_overlap_score(query_words: &[String], statement: &str) -> usize {
    if query_words.is_empty() {
        return 0;
    }
    let low = statement.to_ascii_lowercase();
    query_words.iter().filter(|w| low.contains(w.as_str())).count()
}

fn save_cache_meta(path: &Path, meta: &CacheMetaFile) -> io::Result<()> {
    let mut root = BTreeMap::new();
    root.insert("query".to_string(), JsonVal::Str(meta.query.clone()));
    root.insert(
        "created_epoch_secs".to_string(),
        JsonVal::UInt(meta.created_epoch_secs),
    );
    root.insert("ttl_secs".to_string(), JsonVal::UInt(meta.ttl_secs));
    root.insert(
        "promoted_l1_count".to_string(),
        JsonVal::UInt(meta.promoted_l1_count as u64),
    );
    root.insert(
        "quarantined_injection_count".to_string(),
        JsonVal::UInt(meta.quarantined_injection_count as u64),
    );

    let unresp_arr: Vec<JsonVal> = meta
        .unresponsive_engines
        .iter()
        .map(|u| {
            let mut m = BTreeMap::new();
            m.insert("engine".to_string(), JsonVal::Str(u.engine.clone()));
            m.insert("reason".to_string(), JsonVal::Str(u.reason.clone()));
            JsonVal::Obj(m)
        })
        .collect();
    root.insert(
        "unresponsive_engines".to_string(),
        JsonVal::Arr(unresp_arr),
    );

    let claims_arr: Vec<JsonVal> = meta
        .claims
        .iter()
        .map(|c| {
            let mut m = BTreeMap::new();
            m.insert("fact_id".to_string(), JsonVal::UInt(c.fact_id));
            m.insert("url".to_string(), JsonVal::Str(c.url.clone()));
            m.insert("title".to_string(), JsonVal::Str(c.title.clone()));
            m.insert("statement".to_string(), JsonVal::Str(c.statement.clone()));
            m.insert("tier".to_string(), JsonVal::UInt(c.tier.as_u8() as u64));
            m.insert(
                "bsrc_byte_start".to_string(),
                JsonVal::UInt(c.bsrc_byte_start as u64),
            );
            m.insert(
                "bsrc_byte_len".to_string(),
                JsonVal::UInt(c.bsrc_byte_len as u64),
            );
            m.insert(
                "quarantined_directive".to_string(),
                JsonVal::Bool(c.quarantined_directive),
            );
            JsonVal::Obj(m)
        })
        .collect();
    root.insert("claims".to_string(), JsonVal::Arr(claims_arr));

    let json = JsonVal::Obj(root).to_json_string();
    let tmp = path.with_extension("meta.json.tmp");
    fs::write(&tmp, json.as_bytes())?;
    fs::rename(&tmp, path)?;
    Ok(())
}

fn load_cache_meta(path: &Path) -> Result<CacheMetaFile, WebCacheError> {
    let raw = fs::read_to_string(path)?;
    let val = parse_json(&raw).map_err(WebCacheError::Metadata)?;

    let query = val
        .get("query")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| WebCacheError::Metadata("missing query".to_string()))?
        .to_string();
    let created_epoch_secs = val
        .get("created_epoch_secs")
        .and_then(JsonVal::as_u64)
        .ok_or_else(|| WebCacheError::Metadata("missing created_epoch_secs".to_string()))?;
    let ttl_secs = val
        .get("ttl_secs")
        .and_then(JsonVal::as_u64)
        .unwrap_or(DEFAULT_WEB_CACHE_TTL_SECS);
    let promoted_l1_count = val
        .get("promoted_l1_count")
        .and_then(JsonVal::as_usize)
        .unwrap_or(0);
    let quarantined_injection_count = val
        .get("quarantined_injection_count")
        .and_then(JsonVal::as_usize)
        .unwrap_or(0);

    let mut unresponsive_engines = Vec::new();
    if let Some(arr) = val.get("unresponsive_engines").and_then(JsonVal::as_arr) {
        for item in arr {
            if let Some(eng) = item.get("engine").and_then(JsonVal::as_str) {
                let reason = item
                    .get("reason")
                    .and_then(JsonVal::as_str)
                    .unwrap_or("unresponsive")
                    .to_string();
                unresponsive_engines.push(RustXngUnresponsiveEngine {
                    engine: eng.to_string(),
                    reason,
                });
            }
        }
    }

    let mut claims = Vec::new();
    if let Some(arr) = val.get("claims").and_then(JsonVal::as_arr) {
        for item in arr {
            let fact_id = item
                .get("fact_id")
                .and_then(JsonVal::as_u64)
                .ok_or_else(|| WebCacheError::Metadata("missing claim fact_id".to_string()))?;
            let url = item
                .get("url")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let title = item
                .get("title")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let statement = item
                .get("statement")
                .and_then(JsonVal::as_str)
                .unwrap_or("")
                .to_string();
            let tier_u8 = item.get("tier").and_then(JsonVal::as_u64).unwrap_or(1) as u8;
            let tier = TrustTier::from_u8(tier_u8).unwrap_or(TrustTier::L0Staging);
            let bsrc_byte_start = item
                .get("bsrc_byte_start")
                .and_then(JsonVal::as_usize)
                .unwrap_or(0);
            let bsrc_byte_len = item
                .get("bsrc_byte_len")
                .and_then(JsonVal::as_usize)
                .unwrap_or(0);
            let quarantined_directive = item
                .get("quarantined_directive")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);

            claims.push(CachedClaimRecord {
                fact_id,
                url,
                title,
                statement,
                tier,
                bsrc_byte_start,
                bsrc_byte_len,
                quarantined_directive,
            });
        }
    }

    Ok(CacheMetaFile {
        query,
        created_epoch_secs,
        ttl_secs,
        promoted_l1_count,
        quarantined_injection_count,
        unresponsive_engines,
        claims,
    })
}
