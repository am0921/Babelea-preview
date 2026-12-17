//! BRES v1: little-endian, length-delimited records. The final SHA-256
//! commits to the pack, extracted text and all sidecar sections.
use super::cold_start::{copy_key, named_anchors, ColdStartIndex};
use super::ir::{
    DependencyEdge, DependencyKind, Occurrence, OccurrenceRole, ResearchDocIR, STRUCTURE_VERSION,
};
use super::math_rel::{extract_relations, MathRelIndex, MathRelOp, MathRelation};
use super::packer::terms;
use crate::bpack::{compile_to_bytes_with_source, write_atomic_bytes, BsrcStore, BuildOptions};
use crate::crypto::hash256;
use crate::fact::{word_hashes, Fact, FactKind, SourceRef};
use crate::index::Index;
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Component, Path, PathBuf};

const MAGIC: &[u8; 8] = b"BRES\x01\0\0\0";
#[derive(Debug)]
pub struct ResearchIndex {
    pub(super) tombstone: Option<crate::bpack::Tombstone>,
    pub docs: Vec<ResearchDocIR>,
    pub math: MathRelIndex,
    pub cold: ColdStartIndex,
    pub shard_digest: [u8; 32],
    pub(super) guards: HashMap<u64, super::compose::Guard>,
    pub(super) dense: Vec<u64>,
    pub(super) locations: HashMap<u64, (usize, usize, usize)>,
    pub(super) deps: HashMap<u64, Vec<DependencyEdge>>,
    pub(super) reverse: HashMap<u64, Vec<u64>>,
    pub(super) words: HashMap<String, Vec<u64>>,
    pub(super) names: HashMap<String, Vec<u64>>,
}
impl ResearchIndex {
    pub fn build(mut docs: Vec<ResearchDocIR>) -> Result<Self, String> {
        docs.sort_by(|a, b| a.doc_id.cmp(&b.doc_id));
        let mut idx = Self::assemble(docs)?;
        let mut keys = Vec::new();
        // A long shared guard can otherwise expand once per dependent.
        let mut remaining_guards = 128 * 1024 * 1024usize;
        for d in &idx.docs {
            for o in &d.occurrences {
                let id = o.occ_id;
                let text = d.text(o);
                for r in extract_relations(&text) {
                    idx.math.insert(id, r)
                }
                let guards = idx
                    .dependencies(id)
                    .iter()
                    .filter(|edge| edge.kind.is_prerequisite())
                    .map(|edge| {
                        let (doc, guard) = idx.lookup(edge.to_occ).unwrap();
                        remaining_guards = remaining_guards
                            .checked_sub(doc.raw(guard).len())
                            .ok_or("expanded research guards exceed 128 MiB")?;
                        Ok::<_, String>(format!("{}:{}", edge.kind as u8, doc.text(guard)))
                    })
                    .collect::<Result<_, _>>()?;
                keys.push((id, copy_key(o, &text, guards)));
            }
        }
        idx.cold = ColdStartIndex::build(keys);
        idx.prime_guards();
        Ok(idx)
    }

    fn assemble(docs: Vec<ResearchDocIR>) -> Result<Self, String> {
        let mut idx = Self {
            tombstone: None,
            docs,
            math: MathRelIndex::default(),
            cold: ColdStartIndex::default(),
            shard_digest: [0; 32],
            guards: HashMap::new(),
            dense: Vec::new(),
            locations: HashMap::new(),
            deps: HashMap::new(),
            reverse: HashMap::new(),
            words: HashMap::new(),
            names: HashMap::new(),
        };
        for (i, d) in idx.docs.iter().enumerate() {
            if d.doc_id.is_empty()
                || (i > 0 && idx.docs[i - 1].doc_id >= d.doc_id)
                || d.structure_version != STRUCTURE_VERSION
                || d.extracted_sha256 != hash256(d.extracted.as_bytes())
            {
                return Err("invalid or duplicate research document".into());
            }
            for (j, o) in d.occurrences.iter().enumerate() {
                let (a, b) = o.byte_span;
                if a >= b
                    || d.extracted.get(a as usize..b as usize).is_none()
                    || o.identity(d) != Some(o.occ_id)
                    || idx.locations.insert(o.occ_id, (i, j, 0)).is_some()
                {
                    return Err("invalid research occurrence or ID collision".into());
                }
                idx.guards
                    .insert(o.occ_id, super::compose::Guard::parse(d, o));
                let text = d.text(o);
                for w in terms(&text) {
                    idx.words.entry(w).or_default().push(o.occ_id)
                }
                for name in named_anchors(&text) {
                    idx.names.entry(name).or_default().push(o.occ_id)
                }
            }
        }
        for d in &idx.docs {
            for &edge in &d.edges {
                if !idx.locations.contains_key(&edge.to_occ)
                    || !idx.locations.contains_key(&edge.from_occ)
                {
                    return Err("dangling research edge".into());
                }
                idx.deps.entry(edge.from_occ).or_default().push(edge);
                idx.reverse
                    .entry(edge.to_occ)
                    .or_default()
                    .push(edge.from_occ);
            }
        }
        idx.dense.extend(idx.locations.keys().copied());
        idx.dense.sort_unstable();
        for (i, n) in idx.dense.iter().enumerate() {
            idx.locations.get_mut(n).unwrap().2 = i;
        }
        // Logical identity is identical before and after a save/open cycle.
        // The BRES trailer separately authenticates the exact file generation.
        let mut h = crate::crypto::Hasher256::new();
        h.update(MAGIC);
        for d in &idx.docs {
            h.update(&super::digest(&[
                d.doc_id.as_bytes(),
                &d.source_sha256,
                &d.extracted_sha256,
                &d.structure_version.to_le_bytes(),
                d.extractor_id.as_bytes(),
            ]));
            h.update(&(d.occurrences.len() as u64).to_le_bytes());
            for o in &d.occurrences {
                h.update(&o.occ_id.to_le_bytes());
                h.update(&o.uncertainty_flags.to_le_bytes());
            }
            h.update(&(d.edges.len() as u64).to_le_bytes());
            for e in &d.edges {
                h.update(&e.from_occ.to_le_bytes());
                h.update(&e.to_occ.to_le_bytes());
                h.update(&[e.kind as u8]);
            }
        }
        idx.shard_digest = h.finalize();
        Ok(idx)
    }
    pub fn dense_ids(&self) -> Vec<u64> {
        self.dense.clone()
    }
    pub fn lookup(&self, id: u64) -> Option<(&ResearchDocIR, &Occurrence)> {
        let &(i, j, _) = self.locations.get(&id)?;
        Some((&self.docs[i], &self.docs[i].occurrences[j]))
    }
    pub fn dependencies(&self, id: u64) -> &[DependencyEdge] {
        self.deps.get(&id).map(Vec::as_slice).unwrap_or_default()
    }
    pub(super) fn text(&self, id: u64) -> String {
        let (d, o) = self.lookup(id).unwrap();
        d.text(o)
    }

    pub fn save<T: Tokenizer>(&self, path: &Path, pack: &str, tok: &T) -> Result<(), String> {
        if path.extension().and_then(|e| e.to_str()) != Some("bpack") {
            return Err("expected an output .bpack".into());
        }
        let mut source = String::new();
        let mut store = Store::new();
        let mut index = Index::new();
        for (i, d) in self.docs.iter().enumerate() {
            if i > 0 {
                source.push_str("\n\n")
            }
            let base = source.len();
            source.push_str(&d.extracted);
            for o in &d.occurrences {
                let raw = d.raw(o);
                let block = tok.encode_fact(raw);
                if block.len() > u16::MAX as usize || raw.len() > 0xff_ffff {
                    return Err("occurrence exceeds bpack span or token limit".into());
                }
                let fact = Fact {
                    id: o.occ_id,
                    surface_tokens: block.tokens.clone(),
                    block,
                    kind: FactKind::Assertion,
                    source: SourceRef {
                        pack: pack.into(),
                        span: (base + o.byte_span.0 as usize, base + o.byte_span.1 as usize),
                        title: None,
                    },
                    entities: vec![],
                    valid_from: None,
                    valid_to: None,
                    validity_explicit: false,
                    recorded_at: 0,
                    supersedes: None,
                    superseded_by: None,
                    subject: None,
                    predicate: None,
                    folded_tokens: vec![],
                    predicate_token_seqs: vec![],
                    predicate_ids: vec![],
                    relation: None,
                    derived_from: vec![],
                    word_hashes: word_hashes(raw),
                    derivation_depth: 0,
                };
                index.add(&fact);
                store.insert(fact);
            }
        }
        let bytes =
            compile_to_bytes_with_source(&store, &index, tok, &BuildOptions::default(), &source);
        let mut buf = Vec::from(MAGIC.as_slice());
        buf.extend(hash256(&bytes));
        buf.extend(hash256(source.as_bytes()));
        put_len(&mut buf, self.docs.len())?;
        for d in &self.docs {
            put_str(&mut buf, &d.doc_id)?;
            buf.extend(d.source_sha256);
            buf.extend(d.extracted_sha256);
            put_str(&mut buf, &d.extractor_id)?;
            buf.extend(d.structure_version.to_le_bytes());
            put_len(&mut buf, d.extracted.len())?;
            put_len(&mut buf, d.occurrences.len())?;
            for o in &d.occurrences {
                buf.extend(o.occ_id.to_le_bytes());
                buf.extend(o.byte_span.0.to_le_bytes());
                buf.extend(o.byte_span.1.to_le_bytes());
                buf.push(o.role as u8);
                buf.extend(o.uncertainty_flags.to_le_bytes());
                put_len(&mut buf, o.scope_path.len())?;
                for name in &o.scope_path {
                    put_str(&mut buf, name)?
                }
                buf.extend(self.cold.family(o.occ_id).to_le_bytes());
                buf.extend(self.cold.sketches[&o.occ_id]);
            }
            put_len(&mut buf, d.edges.len())?;
            for edge in &d.edges {
                buf.extend(edge.from_occ.to_le_bytes());
                buf.extend(edge.to_occ.to_le_bytes());
                buf.push(edge.kind as u8);
            }
        }
        buf.extend(self.cold.saturated_bands.to_le_bytes());
        put_len(&mut buf, self.math.postings.len())?;
        for (r, ids) in &self.math.postings {
            put_str(&mut buf, &r.lhs)?;
            buf.push(r.op as u8);
            put_str(&mut buf, &r.rhs)?;
            buf.push(u8::from(r.negated));
            put_len(&mut buf, ids.len())?;
            for id in ids {
                buf.extend(id.to_le_bytes())
            }
        }
        buf.extend(hash256(&buf));
        // The sidecar is the commit record. An interrupted or mixed generation
        // cannot pass both digest checks below.
        let _lock =
            crate::fs_lock::StoreLockGuard::acquire(Some(path)).map_err(|e| e.to_string())?;
        BsrcStore::write(&path.with_extension("bsrc"), &source).map_err(|e| e.to_string())?;
        write_atomic_bytes(path, &bytes).map_err(|e| e.to_string())?;
        write_atomic_bytes(&path.with_extension("bres"), &buf).map_err(|e| e.to_string())
    }

    pub fn open(path: &Path) -> Result<Self, String> {
        let _lock =
            crate::fs_lock::StoreLockGuard::acquire(Some(path)).map_err(|e| e.to_string())?;
        Self::open_locked(path)
    }
    pub(super) fn load_tomb(&mut self, path: &Path) -> Result<(), String> {
        let count = self
            .locations
            .len()
            .try_into()
            .map_err(|_| "too many research occurrences")?;
        self.tombstone =
            crate::bpack::Tombstone::for_count(path, count).map_err(|e| e.to_string())?;
        Ok(())
    }
    pub(super) fn open_locked(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path.with_extension("bres")).map_err(|e| e.to_string())?;
        let (body, trailer) = bytes.split_at(bytes.len().checked_sub(32).ok_or("truncated .bres")?);
        let digest = hash256(body);
        if digest != trailer {
            return Err("research sidecar checksum mismatch".into());
        }
        let mut r = Reader(body);
        if r.array::<8>()? != *MAGIC {
            return Err("unsupported .bres version".into());
        }
        let pack = crate::bpack::Bpack::open(path).map_err(|e| e.to_string())?;
        if r.array::<32>()? != hash256(pack.as_bytes()) {
            return Err("research shard mismatch".into());
        }
        let source = BsrcStore::open(&path.with_extension("bsrc")).map_err(|e| e.to_string())?;
        let text = source.as_str();
        if r.array::<32>()? != hash256(text.as_bytes()) {
            return Err("research source mismatch".into());
        }
        let mut offset = 0usize;
        let mut docs = vec![];
        let mut cold = ColdStartIndex::default();
        for i in 0..r.len()? {
            let doc_id = r.string()?;
            let source_sha256 = r.array()?;
            let extracted_sha256 = r.array()?;
            let extractor_id = r.string()?;
            let structure_version = u32::from_le_bytes(r.array()?);
            if i > 0 {
                offset += 2
            }
            let end = offset
                .checked_add(r.len()?)
                .ok_or("document length overflow")?;
            let extracted = text.get(offset..end).ok_or("bad document span")?.to_owned();
            offset = end;
            let mut occurrences = vec![];
            for _ in 0..r.len()? {
                use OccurrenceRole::*;
                let occ_id = r.id()?;
                let byte_span = (
                    u32::from_le_bytes(r.array()?),
                    u32::from_le_bytes(r.array()?),
                );
                let role = r.tag(&[
                    Claim,
                    StandingAssumption,
                    Definition,
                    CaseClause,
                    ProofStep,
                    TableCell,
                    ExperimentResult,
                ])?;
                let uncertainty_flags = u16::from_le_bytes(r.array()?);
                let mut scope_path = vec![];
                for _ in 0..r.len()? {
                    scope_path.push(r.string()?)
                }
                cold.families.insert(occ_id, r.id()?);
                cold.sketches.insert(occ_id, r.array()?);
                occurrences.push(Occurrence {
                    occ_id,
                    role,
                    byte_span,
                    uncertainty_flags,
                    scope_path,
                });
            }
            let mut edges = vec![];
            for _ in 0..r.len()? {
                use DependencyKind::*;
                edges.push(DependencyEdge {
                    from_occ: r.id()?,
                    to_occ: r.id()?,
                    kind: r.tag(&[
                        Requires,
                        Defines,
                        CaseOf,
                        ExceptionTo,
                        ProofLocal,
                        RefersTo,
                        TableCondition,
                    ])?,
                });
            }
            docs.push(ResearchDocIR {
                doc_id,
                source_sha256,
                extracted_sha256,
                extractor_id,
                structure_version,
                extracted,
                occurrences,
                edges,
            });
        }
        // Derive postings from source. A recomputed outer checksum cannot
        // authorize a forged posting or a different copy-family assignment.
        if docs.windows(2).any(|d| d[0].doc_id >= d[1].doc_id) {
            return Err("unsorted research documents".into());
        }
        let mut idx = Self::build(docs)?;
        cold.saturated_bands = r.id()?;
        if cold
            .families
            .values()
            .any(|id| !idx.locations.contains_key(id) || cold.family(*id) != *id)
        {
            return Err("invalid representative".into());
        }
        if idx.cold != cold {
            return Err("research family postings mismatch".into());
        }
        let mut math = MathRelIndex::default();
        for _ in 0..r.len()? {
            use MathRelOp::*;
            let relation = MathRelation {
                lhs: r.string()?,
                op: r.tag(&[Lt, Le, Eq, Ne, In, NotIn, Subset, SubsetEq])?,
                rhs: r.string()?,
                negated: r.tag(&[false, true])?,
            };
            let mut ids = vec![];
            for _ in 0..r.len()? {
                let id = r.id()?;
                if !idx.locations.contains_key(&id) {
                    return Err("invalid math posting".into());
                }
                ids.push(id);
            }
            if math.postings.insert(relation, ids).is_some() {
                return Err("duplicate math posting".into());
            }
        }
        if math != idx.math {
            return Err("research math postings mismatch".into());
        }
        if pack.num_facts() as usize != idx.dense.len()
            || idx
                .dense
                .iter()
                .enumerate()
                .any(|(i, &id)| pack.fact_meta_v2(i as u32).map(|m| m.fact_id_hash) != Some(id))
        {
            return Err("research dense ID mismatch".into());
        }
        idx.load_tomb(path)?;
        if !r.0.is_empty() || offset != text.len() {
            return Err("unexpected trailing research data".into());
        }
        Ok(idx)
    }
}

fn put_len(buf: &mut Vec<u8>, n: usize) -> Result<(), String> {
    buf.extend(
        u32::try_from(n)
            .map_err(|_| "research record too large")?
            .to_le_bytes(),
    );
    Ok(())
}
fn put_str(buf: &mut Vec<u8>, s: &str) -> Result<(), String> {
    put_len(buf, s.len())?;
    buf.extend(s.as_bytes());
    Ok(())
}
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (v, rest) = self.0.split_at_checked(n).ok_or("truncated .bres record")?;
        self.0 = rest;
        Ok(v)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    fn len(&mut self) -> Result<usize, String> {
        Ok(u32::from_le_bytes(self.array()?) as usize)
    }
    fn id(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn tag<T: Copy>(&mut self, tags: &[T]) -> Result<T, String> {
        tags.get(self.take(1)?[0] as usize)
            .copied()
            .ok_or("invalid .bres enum".into())
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.len()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|e| e.to_string())
    }
}

fn files(root: &Path, input: &Path, out: &mut BTreeSet<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(input).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let typ = entry.file_type().map_err(|e| e.to_string())?;
        if babelea_core::skip_repository_entry(&entry.file_name(), typ.is_dir()) {
            continue;
        }
        let path = entry.path();
        if typ.is_dir() {
            files(root, &path, out)?
        } else if typ.is_file()
            && path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                matches!(
                    e.to_ascii_lowercase().as_str(),
                    "lean" | "md" | "markdown" | "tex" | "latex" | "sty" | "txt" | "html" | "htm"
                )
            })
        {
            let id = path.strip_prefix(root).unwrap_or(&path).to_string_lossy();
            super::ir::check_limit(&id, "documents", out.len() as u64 + 1, 4096)?;
            out.insert(path);
        }
    }
    Ok(())
}

// Canonical paths alone cannot distinguish a new output from another hard link.
#[cfg(unix)]
fn same_file_identity(a: &Path, b: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    let key = |p: &Path| p.metadata().map(|m| (m.dev(), m.ino())).ok();
    key(b).is_some_and(|id| key(a) == Some(id))
}

#[cfg(windows)]
fn same_file_identity(a: &Path, b: &Path) -> bool {
    use std::os::windows::io::{AsRawHandle, RawHandle};

    #[repr(C)]
    #[derive(Default)]
    struct FileInfo {
        attributes: u32,
        times: [[u32; 2]; 3],
        volume_serial: u32,
        size: [u32; 2],
        links: u32,
        index_high: u32,
        index_low: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(handle: RawHandle, info: *mut FileInfo) -> i32;
    }
    let key = |p: &Path| {
        let file = fs::File::open(p).ok()?;
        let mut info = FileInfo::default();
        // SAFETY: file owns the handle throughout the call. FileInfo matches
        // BY_HANDLE_FILE_INFORMATION, including three pairs of FILETIME DWORDs.
        let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
        (ok != 0).then_some((info.volume_serial, info.index_high, info.index_low))
    };
    key(b).is_some_and(|id| key(a) == Some(id))
}

#[cfg(not(any(unix, windows)))]
fn same_file_identity(_: &Path, _: &Path) -> bool {
    false
}

// The writer creates missing directories. Resolve the existing prefix first
// so that ".." in the remaining path can lead back to an input or a hard link.
fn normalized_output(path: &Path) -> std::io::Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    let mut prefix = absolute.as_path();
    let mut resolved = loop {
        match prefix.canonicalize() {
            Ok(path) => break path,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                prefix = prefix.parent().ok_or(e)?;
            }
            Err(e) => return Err(e),
        }
    };
    for component in absolute.strip_prefix(prefix).unwrap().components() {
        if component == Component::ParentDir {
            resolved.pop();
        } else {
            resolved.push(component);
            // After backing out of a missing directory, an existing symlink
            // may change which directory a subsequent ".." reaches.
            if resolved.try_exists()? {
                resolved = resolved.canonicalize()?;
            }
        }
    }
    Ok(resolved)
}

pub fn ingest<T: Tokenizer>(
    input: &Path,
    path: &Path,
    pack: &str,
    tok: &T,
) -> Result<ResearchIndex, String> {
    let mut paths = BTreeSet::new();
    let directory = input.is_dir();
    let root = if directory {
        files(input, input, &mut paths)?;
        input
    } else {
        paths.insert(input.to_path_buf());
        input.parent().unwrap_or(Path::new(""))
    };
    let canonical_root = directory
        .then(|| root.canonicalize())
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut inputs = BTreeMap::new();
    let mut outputs = [
        path.to_owned(),
        path.with_extension("bsrc"),
        path.with_extension("bres"),
        path.with_extension("btomb"),
    ];
    for output in &mut outputs {
        *output = normalized_output(output).map_err(|e| e.to_string())?;
    }
    const MAX_BYTES: u64 = 64 * 1024 * 1024;
    let mut used = 0u64;
    for file in paths {
        // Document IDs are hashed and matched against literal TeX import names.
        let id = file
            .strip_prefix(root)
            .map_err(|e| e.to_string())?
            .components()
            .map(|part| match part {
                Component::Normal(name) => name.to_str(),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .ok_or("invalid document path")?
            .join("/");
        let src = file.canonicalize().map_err(|e| e.to_string())?;
        let meta = src.metadata().map_err(|e| e.to_string())?;
        if !meta.is_file()
            || canonical_root
                .as_ref()
                .is_some_and(|root| !src.starts_with(root))
        {
            return Err("expected regular research document inside import root".into());
        }
        for output in &outputs {
            if output == &src || same_file_identity(&src, output) {
                return Err("source and output overlap".into());
            }
        }
        use std::io::Read;
        super::ir::check_limit(
            &id,
            "input_bytes",
            used.saturating_add(meta.len()),
            MAX_BYTES,
        )?;
        let mut source = String::new();
        fs::File::open(&src)
            .and_then(|f| f.take(MAX_BYTES - used + 1).read_to_string(&mut source))
            .map_err(|e| format!("{id}: {e}"))?;
        used += source.len() as u64;
        super::ir::check_limit(&id, "input_bytes", used, MAX_BYTES)?;
        inputs.insert(id, source);
    }
    let docs = super::ir::project_docs(inputs)?;
    if docs.is_empty() {
        return Err("no supported research files".into());
    }
    let idx = ResearchIndex::build(docs)?;
    idx.save(path, pack, tok)?;
    Ok(idx)
}
