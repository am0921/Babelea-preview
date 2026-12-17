//! Local wave barrier. Only seal changes scheduling history. Tickets fence attempts,
//! they are not credentials. Snapshot checksums detect damage, not rollback.
use crate::{
    crypto::{hash256, hex_encode_32, Hasher256},
    fs_lock::{write_atomic_bytes, StoreLockGuard},
    json::{field, obj, parse_json, string, JsonVal as J},
    tokenizer::Tokenizer,
};
use std::{
    cmp::Reverse,
    collections::{BTreeMap as Map, BTreeSet as Set},
    fs::File,
    io::Read,
    path::Path,
};

pub const MAX_BYTES: usize = 8 << 20;
pub const MAX_BRANCHES: usize = 4096;
const MAX_ABANDONED: usize = 1024;
type Result<T> = std::result::Result<T, String>;
type Key = (String, String);
type Object = Map<String, J>;

fn sha(bytes: &[u8]) -> String {
    hex_encode_32(&hash256(bytes))
}
fn strings(it: impl IntoIterator<Item = String>) -> J {
    J::Arr(it.into_iter().map(J::Str).collect())
}
fn array<'a>(v: &'a J, k: &str) -> Result<&'a [J]> {
    field(v, k)?.as_arr().ok_or_else(|| format!("invalid {k}"))
}
fn number(v: &J, k: &str) -> Result<u64> {
    match field(v, k)? {
        J::UInt(n) => Ok(*n),
        _ => Err(format!("invalid {k}")),
    }
}
fn valid_hex(s: &str, n: usize) -> bool {
    s.len() == n
        && s.bytes()
            .all(|c| c.is_ascii_digit() || matches!(c, b'a'..=b'f'))
}
fn digest<'a>(v: &'a J, k: &str) -> Result<&'a str> {
    string(v, k).and_then(|s| {
        if valid_hex(s, 64) {
            Ok(s)
        } else {
            Err(format!("invalid {k}"))
        }
    })
}
fn label(s: &str) -> Result<String> {
    if s.trim().is_empty()
        || s.len() > 64
        || s.contains(['[', ']'])
        || s.chars().any(char::is_control)
    {
        return Err("invalid swarm label".into());
    }
    Ok(s.into())
}
fn key(v: &J) -> Result<Key> {
    Ok((label(string(v, "task")?)?, label(string(v, "approach")?)?))
}
fn unique(v: &J, k: &str) -> Result<Set<String>> {
    let a = array(v, k)?;
    let mut names = Set::new();
    for value in a {
        let s = label(value.as_str().ok_or("expected string")?)?;
        if !names.insert(s) {
            return Err(format!("duplicate {k}"));
        }
    }
    Ok(names)
}
fn closed(v: &J, keys: &[&str]) -> Result<()> {
    for k in v.as_obj().ok_or("expected object")?.keys() {
        if !keys.contains(&k.as_str()) {
            return Err(format!("unexpected field {k}"));
        }
    }
    Ok(())
}
#[derive(Default, Clone, Copy)]
struct Pressure {
    s: u64,
    t: u64,
}
impl Pressure {
    fn read(v: &J) -> Result<Self> {
        let s = number(v, "s")?;
        if s > 5 {
            return Err("invalid pressure".into());
        }
        Ok(Self {
            s,
            t: number(v, "t")?,
        })
    }
    fn json(self) -> J {
        obj(vec![("s", J::UInt(self.s)), ("t", J::UInt(self.t))])
    }
    fn at(self, w: u64) -> u64 {
        self.s
            .saturating_sub(w.saturating_sub(1).saturating_sub(self.t) / 3)
    }
    fn stall(&mut self, w: u64) {
        self.s = (self.at(w) + 1).min(5);
        self.t = w;
    }
}

#[derive(Default)]
struct History {
    pressure: Pressure,
    last: u64,
    last_progress_wave: u64,
    completed: bool,
    exhausted: Option<(u64, String, String)>,
}
struct Branch {
    spec: J,
    basin: String,
    gain: u64,
    parents: Vec<Key>,
    locks: Vec<String>,
    anchors: Vec<(String, u64, String)>,
    history: History,
}
impl Branch {
    fn parse(v: &J) -> Result<Self> {
        closed(
            v,
            &[
                "task",
                "approach",
                "basin",
                "subject_sha256",
                "plan_sha256",
                "parents",
                "locks",
                "gain",
                "anchors",
            ],
        )?;
        let basin = label(string(v, "basin")?)?;
        digest(v, "subject_sha256")?;
        digest(v, "plan_sha256")?;
        let gain = if v.get("gain").is_some() {
            number(v, "gain")?
        } else {
            0
        };
        let mut spec = v.as_obj().unwrap().clone();
        for k in ["parents", "locks", "anchors"] {
            let J::Arr(items) = spec.entry(k.into()).or_insert_with(|| J::Arr(vec![])) else {
                return Err(format!("invalid {k}"));
            };
            if items.len() > 16 {
                return Err(format!("too many {k}"));
            }
            items.sort_by_cached_key(J::to_json_string);
        }
        spec.insert("gain".into(), J::UInt(gain));
        let spec = J::Obj(spec);
        let mut parents = vec![];
        for p in array(&spec, "parents")? {
            closed(p, &["task", "approach"])?;
            parents.push(key(p)?);
        }
        let locks = unique(&spec, "locks")?.into_iter().collect();
        let mut anchors = vec![];
        for a in array(&spec, "anchors")? {
            closed(a, &["mount", "fact_id", "content_sha256"])?;
            let mount = if a.get("mount").is_some() {
                label(string(a, "mount")?)?
            } else {
                "primary".into()
            };
            let id = match field(a, "fact_id")? {
                J::UInt(n) => *n,
                J::Str(s) if s.bytes().all(|c| c.is_ascii_digit()) => {
                    s.parse().map_err(|_| "invalid fact_id")?
                }
                _ => return Err("invalid fact_id".into()),
            };
            anchors.push((mount, id, digest(a, "content_sha256")?.into()));
        }
        Ok(Self {
            spec,
            basin,
            gain,
            parents,
            locks,
            anchors,
            history: History::default(),
        })
    }
    fn json(&self) -> J {
        let h = &self.history;
        let exhausted = h.exhausted.as_ref().map_or(J::Null, |(w, r, a)| {
            obj(vec![
                ("wave", J::UInt(*w)),
                ("reason", J::Str(r.clone())),
                ("artifact_ref", J::Str(a.clone())),
            ])
        });
        obj(vec![
            ("spec", self.spec.clone()),
            ("pressure", h.pressure.json()),
            ("last_assigned_wave", J::UInt(h.last)),
            ("last_progress_wave", J::UInt(h.last_progress_wave)),
            ("completed", J::Bool(h.completed)),
            ("exhausted", exhausted),
        ])
    }
}

type Registry = Map<Key, Branch>;
struct Graph {
    cut: Vec<Option<&'static str>>,
    unlock: Vec<u64>,
}
// Kahn order avoids recursion on long chains. Reverse bitset unions count
// distinct live descendants even when multiple paths meet at a diamond.
fn graph(reg: &Registry, current: Option<&Set<Key>>) -> Result<Graph> {
    let eligible: Vec<_> = reg
        .keys()
        .map(|k| current.is_none_or(|set| set.contains(k)))
        .collect();
    let n = reg.len();
    let indices: Map<_, _> = reg.keys().enumerate().map(|(i, k)| (k, i)).collect();
    let mut children = vec![vec![]; n];
    let mut remaining = vec![0; n];
    let mut cut = vec![None; n];
    let mut blocked = vec![false; n];
    for (i, b) in reg.values().enumerate() {
        if b.history.completed {
            cut[i] = Some("completed")
        }
        if b.history.exhausted.is_some() {
            blocked[i] = true;
            cut[i] = Some("exhausted")
        }
        for p in &b.parents {
            children[*indices.get(p).ok_or("unknown mandatory parent")?].push(i);
            remaining[i] += 1;
        }
    }
    let mut order: Vec<_> = (0..n).filter(|&i| remaining[i] == 0).collect();
    for pos in 0..n {
        let i = *order.get(pos).ok_or("cycle in mandatory parents")?;
        for &j in &children[i] {
            // A completed intermediate keeps its status but cannot clear a mandatory cut.
            if blocked[i] {
                blocked[j] = true;
                cut[j].get_or_insert("ancestor_exhausted");
            }
            remaining[j] -= 1;
            if remaining[j] == 0 {
                order.push(j)
            }
        }
    }
    let mut reach = vec![vec![0u64; n.div_ceil(64)]; n];
    for i in order.into_iter().rev() {
        for &j in &children[i] {
            if eligible[j] && cut[j].is_none() {
                reach[i][j / 64] |= 1 << (j % 64)
            }
            for word in 0..reach[i].len() {
                reach[i][word] |= reach[j][word]
            }
        }
    }
    let unlock = reach
        .iter()
        .map(|row| row.iter().map(|x| x.count_ones() as u64).sum())
        .collect();
    Ok(Graph { cut, unlock })
}

struct State {
    run: String,
    scope: J,
    context: String,
    generation: u64,
    wave: u64,
    branches: Registry,
    basins: Map<String, Pressure>,
    manifest: Option<String>,
    active: Vec<J>,
    abandoned: Vec<String>,
    pending: Object,
    last: J,
}

// MCP supplies a resolved sibling of the bound pack. Recheck that exact
// canonical directory and the directory entry after waiting for the lock.
fn check_sidecar(path: &Path, bound_dir: &Path) -> Result<()> {
    if path.parent() != Some(bound_dir)
        || bound_dir.canonicalize().map_err(|e| e.to_string())? != bound_dir
    {
        return Err("swarm path outside bound directory".into());
    }
    match path.symlink_metadata() {
        Ok(m) if m.is_file() && !m.is_symlink() => Ok(()),
        Ok(_) => Err("expected regular swarm sidecar".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

fn open_sidecar(path: &Path, bound_dir: Option<&Path>) -> std::io::Result<File> {
    let Some(dir) = bound_dir else {
        return File::open(path);
    };
    check_sidecar(path, dir).map_err(std::io::Error::other)?;
    let mut options = File::options();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let file = options.open(path)?;
    let opened = file.metadata()?;
    if !opened.is_file() || opened.is_symlink() {
        return Err(std::io::Error::other("invalid swarm file"));
    }
    // Never consume bytes from a file substituted between validation and open.
    check_sidecar(path, dir).map_err(std::io::Error::other)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let entry = path.symlink_metadata()?;
        if (opened.dev(), opened.ino()) != (entry.dev(), entry.ino()) {
            return Err(std::io::Error::other("swarm file changed during open"));
        }
    }
    Ok(file)
}

impl State {
    fn read(path: &Path, init: Option<&J>, bound_dir: Option<&Path>) -> Result<Self> {
        let mut raw = String::new();
        match open_sidecar(path, bound_dir) {
            Ok(f) => f
                .take(MAX_BYTES as u64 + 1)
                .read_to_string(&mut raw)
                .map_err(|e| e.to_string())?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && init.is_some() => {
                let v = init.unwrap();
                return Ok(Self {
                    run: label(string(v, "run")?)?,
                    scope: field(v, "scope")?.clone(),
                    context: digest(v, "context_sha256")?.into(),
                    generation: 0,
                    wave: 0,
                    branches: Map::new(),
                    basins: Map::new(),
                    manifest: None,
                    active: vec![],
                    abandoned: vec![],
                    pending: Map::new(),
                    last: J::Null,
                });
            }
            Err(e) => return Err(e.to_string()),
        };
        if raw.len() > MAX_BYTES {
            return Err("swarm file too large".into());
        }
        let mut v = parse_json(&raw)?;
        if v.to_json_string() != raw
            || string(&v, "magic")? != "BSWARM1"
            || number(&v, "version")? != 1
        {
            return Err("invalid swarm snapshot".into());
        }
        let J::Obj(ref mut fields) = v else {
            return Err("invalid snapshot".into());
        };
        let checksum = fields.remove("payload_sha256");
        if checksum != Some(J::Str(sha(v.to_json_string().as_bytes()))) {
            return Err("swarm checksum mismatch".into());
        }
        for value in array(&v, "scope")? {
            label(value.as_str().ok_or("invalid scope")?)?;
        }
        let mut branches = Map::new();
        for row in array(&v, "branches")? {
            let spec = field(row, "spec")?;
            let mut branch = Branch::parse(spec)?;
            let flag = |k| match field(row, k)? {
                J::Bool(x) => Ok(*x),
                _ => Err("invalid branch flag".to_string()),
            };
            let exhausted = match field(row, "exhausted")? {
                J::Null => None,
                x => {
                    let a = string(x, "artifact_ref")?;
                    if !valid_hex(a, 8) {
                        return Err("invalid artifact reference".into());
                    }
                    Some((number(x, "wave")?, label(string(x, "reason")?)?, a.into()))
                }
            };
            branch.history = History {
                pressure: Pressure::read(field(row, "pressure")?)?,
                last: number(row, "last_assigned_wave")?,
                // Earlier BSWARM1 files only recorded progress at the last assignment.
                last_progress_wave: if row.get("last_progress_wave").is_some() {
                    number(row, "last_progress_wave")?
                } else if flag("prev_progress")? {
                    number(row, "last_assigned_wave")?
                } else {
                    0
                },
                completed: flag("completed")?,
                exhausted,
            };
            if branches.insert(key(spec)?, branch).is_some() || branches.len() > MAX_BRANCHES {
                return Err("invalid branch registry".into());
            }
        }
        let map = |k| field(&v, k)?.as_obj().ok_or_else(|| format!("invalid {k}"));
        let mut basins = Map::new();
        for (k, p) in map("basins")? {
            basins.insert(label(k)?, Pressure::read(p)?);
        }
        let manifest = match field(&v, "manifest_sha256")? {
            J::Null => None,
            _ => Some(digest(&v, "manifest_sha256")?.into()),
        };
        let active = array(&v, "active_tickets")?.to_vec();
        let pending = map("pending_reports")?.clone();
        let mut abandoned = Vec::new();
        let mut seen = Set::new();
        for value in array(&v, "abandoned_tickets")? {
            let id = value.as_str().ok_or("invalid ticket")?;
            if !valid_hex(id, 64) || !seen.insert(id) {
                return Err("invalid abandoned ticket".into());
            }
            abandoned.push(id.to_owned());
        }
        if active.len() > 64 {
            return Err("invalid tickets".into());
        }
        let mut roster = Set::new();
        for a in &active {
            let id = digest(a, "ticket")?;
            label(string(a, "worker")?)?;
            if !roster.insert(id) || !branches.contains_key(&key(a)?) || seen.contains(id) {
                return Err("invalid active ticket".into());
            }
        }
        for (id, report) in &pending {
            if !roster.contains(id.as_str()) {
                return Err("orphaned report".into());
            }
            validate_report(report)?;
        }
        Ok(Self {
            run: label(string(&v, "run")?)?,
            scope: field(&v, "scope")?.clone(),
            context: digest(&v, "context_sha256")?.into(),
            generation: number(&v, "generation")?,
            wave: number(&v, "wave")?,
            branches,
            basins,
            manifest,
            active,
            abandoned,
            pending,
            last: field(&v, "last_sealed")?.clone(),
        })
    }
    fn snapshot(&self) -> Result<String> {
        let mut v = obj(vec![
            ("magic", J::Str("BSWARM1".into())),
            ("version", J::UInt(1)),
            ("run", J::Str(self.run.clone())),
            ("scope", self.scope.clone()),
            ("context_sha256", J::Str(self.context.clone())),
            ("generation", J::UInt(self.generation)),
            ("wave", J::UInt(self.wave)),
            (
                "branches",
                J::Arr(self.branches.values().map(Branch::json).collect()),
            ),
            (
                "basins",
                J::Obj(
                    self.basins
                        .iter()
                        .map(|(k, p)| (k.clone(), p.json()))
                        .collect(),
                ),
            ),
            (
                "manifest_sha256",
                self.manifest.clone().map_or(J::Null, J::Str),
            ),
            ("active_tickets", J::Arr(self.active.clone())),
            ("abandoned_tickets", strings(self.abandoned.clone())),
            ("pending_reports", J::Obj(self.pending.clone())),
            ("last_sealed", self.last.clone()),
        ]);
        let hash = sha(v.to_json_string().as_bytes());
        if let J::Obj(fields) = &mut v {
            fields.insert("payload_sha256".into(), J::Str(hash));
        }
        let raw = v.to_json_string();
        if raw.len() > MAX_BYTES {
            return Err("swarm file too large".into());
        }
        Ok(raw)
    }

    fn divisor(&self, b: &Branch, w: u64) -> u64 {
        let basin = self.basins.get(&b.basin).copied().unwrap_or_default();
        (1 + b.history.pressure.at(w)) * (1 + basin.at(w)).pow(2)
    }
    fn plan(&mut self, v: &J) -> Result<J> {
        let workers = unique(v, "workers")?;
        if !(1..=64).contains(&workers.len()) {
            return Err("expected 1..=64 workers".into());
        }
        if string(v, "run")? != self.run || field(v, "scope")? != &self.scope {
            return Err("run or scope mismatch".into());
        }
        for s in array(v, "scope")? {
            label(s.as_str().ok_or("invalid scope")?)?;
        }
        let context = digest(v, "context_sha256")?;
        let mut tasks = Map::new();
        for t in array(v, "tasks")? {
            if tasks.insert(key(t)?, Branch::parse(t)?).is_some() || tasks.len() > MAX_BRANCHES {
                return Err("duplicate or excessive branches".into());
            }
        }
        let manifest = sha(J::Arr(vec![
            self.scope.clone(),
            J::Str(context.into()),
            strings(workers.clone()),
            J::Arr(tasks.values().map(|b| b.spec.clone()).collect()),
        ])
        .to_json_string()
        .as_bytes());
        let retry = self.manifest.is_some();
        if retry && self.manifest.as_ref() != Some(&manifest) {
            return Err("active wave must be sealed first".into());
        }
        let current: Set<_> = tasks.keys().cloned().collect();
        if !retry {
            if context != self.context {
                self.context = context.into();
                self.basins.clear();
                for b in self.branches.values_mut() {
                    b.history = History::default();
                }
            }
            for (k, mut b) in tasks {
                if let Some(old) = self.branches.remove(&k) {
                    if old.spec.get("subject_sha256") == b.spec.get("subject_sha256")
                        && old.spec.get("plan_sha256") == b.spec.get("plan_sha256")
                    {
                        b.history = old.history;
                    }
                }
                self.branches.insert(k, b);
            }
            if self.branches.len() > MAX_BRANCHES {
                return Err("too many branches".into());
            }
            self.wave = self.wave.checked_add(1).ok_or("wave overflow")?;
            self.manifest = Some(manifest.clone());
        }
        let Graph { cut, unlock } = graph(&self.branches, Some(&current))?;
        let mut cuts = vec![];
        let mut needs = Set::new();
        let mut available = Set::new();
        let mut pool = vec![];
        for (i, (k, b)) in self.branches.iter().enumerate() {
            if !current.contains(k) {
                continue;
            }
            if let Some(reason) = cut[i] {
                cuts.push(obj(vec![
                    ("task", J::Str(k.0.clone())),
                    ("approach", J::Str(k.1.clone())),
                    ("reason", J::Str(reason.into())),
                ]));
                if b.history.completed {
                    available.insert(&k.0);
                } else {
                    needs.insert(k.0.clone());
                }
                continue;
            }
            available.insert(&k.0);
            let momentum = b.history.last_progress_wave > 0
                && b.history.last_progress_wave.checked_add(1) == Some(self.wave);
            let num = 1 + b.gain.saturating_add(unlock[i]).min(31) + 8 * u64::from(momentum);
            pool.push((k, b, num, self.divisor(b, self.wave)));
        }
        needs.retain(|s| !available.contains(s));
        let mut occupancy = Map::<&str, u64>::new();
        let mut assignments = vec![];
        let mut idle = vec![];
        for worker in workers {
            let best = pool.iter().min_by(|(ka, a, na, da), (kb, b, nb, db)| {
                let count = |b: &Branch| occupancy.get(b.basin.as_str()).copied().unwrap_or(0);
                count(a)
                    .cmp(&count(b))
                    .then_with(|| {
                        ((*nb as u128) * (*da as u128)).cmp(&((*na as u128) * (*db as u128)))
                    })
                    .then_with(|| a.history.last.cmp(&b.history.last))
                    .then_with(|| ka.cmp(kb))
            });
            let Some(&(k, b, num, den)) = best else {
                idle.push(worker);
                continue;
            };
            let count = occupancy.entry(&b.basin).or_default();
            let mut hash = Hasher256::new();
            for s in [
                "bswarm-ticket-v1",
                &self.run,
                &self.wave.to_string(),
                &manifest,
                &worker,
                &k.0,
                &k.1,
                string(&b.spec, "subject_sha256")?,
                string(&b.spec, "plan_sha256")?,
            ] {
                hash.update(&(s.len() as u64).to_le_bytes());
                hash.update(s.as_bytes());
            }
            assignments.push(obj(vec![
                ("worker", J::Str(worker)),
                ("ticket", J::Str(hex_encode_32(&hash.finalize()))),
                ("task", J::Str(k.0.clone())),
                ("approach", J::Str(k.1.clone())),
                ("basin", J::Str(b.basin.clone())),
                ("score_num", J::UInt(num)),
                ("score_den", J::UInt(den)),
                ("basin_occupancy", J::UInt(*count)),
            ]));
            *count += 1;
            pool.retain(|(other, x, ..)| {
                other.0 != k.0 && !b.locks.iter().any(|l| x.locks.contains(l))
            });
        }
        if retry && self.active != assignments {
            return Err("inconsistent active roster".into());
        }
        self.active = assignments;
        Ok(obj(vec![
            ("assignments", J::Arr(self.active.clone())),
            ("idle_workers", strings(idle)),
            ("cut_branches", J::Arr(cuts)),
            ("needs_alternative", strings(needs)),
        ]))
    }
    fn report(&mut self, v: &J) -> Result<J> {
        let id = digest(v, "ticket")?;
        if self.abandoned.iter().any(|ticket| ticket == id) {
            return Err("abandoned ticket".into());
        }
        let a = find(&self.active, id).ok_or("inactive ticket")?;
        if v.get("worker").is_some() && string(v, "worker")? != string(a, "worker")? {
            return Err("worker mismatch".into());
        }
        validate_report(v)?;
        let report = obj(vec![
            ("outcome", field(v, "outcome")?.clone()),
            ("reason", field(v, "reason")?.clone()),
            ("artifact_sha256", field(v, "artifact_sha256")?.clone()),
        ]);
        let retry = self.pending.contains_key(id);
        if retry && self.pending[id] != report {
            return Err("conflicting report".into());
        }
        self.pending.insert(id.into(), report);
        Ok(obj(vec![
            ("ticket", J::Str(id.into())),
            ("idempotent", J::Bool(retry)),
        ]))
    }
    fn seal(&mut self, v: &J) -> Result<J> {
        let w = self.wave;
        if self.manifest.is_none() || number(v, "wave")? != w {
            return Err("no matching active wave".into());
        }
        let accept = unique(v, "accept")?;
        let abandon = unique(v, "abandon")?;
        let mut rows = vec![];
        for a in &self.active {
            rows.push((digest(a, "ticket")?, key(a)?));
        }
        rows.sort();
        if !accept.is_disjoint(&abandon)
            || accept.len() + abandon.len() != rows.len()
            || rows.iter().any(|(id, _)| {
                !abandon.contains(*id) && (!accept.contains(*id) || !self.pending.contains_key(*id))
            })
        {
            return Err("expected exact ticket partition with reports for all acceptances".into());
        }
        let mut touched = Map::<String, bool>::new();
        for (id, k) in rows {
            let b = self.branches.get_mut(&k).ok_or("unknown assignment")?;
            let h = &mut b.history;
            h.last = w;
            if abandon.contains(id) {
                continue;
            }
            let r = &self.pending[id];
            let outcome = string(r, "outcome")?;
            let success = matches!(outcome, "progress" | "completed");
            match outcome {
                "progress" | "completed" => {
                    h.pressure = Pressure::default();
                    h.completed = outcome == "completed";
                    if !h.completed {
                        h.last_progress_wave = w;
                    }
                }
                "exhausted" => {
                    h.exhausted = Some((
                        w,
                        string(r, "reason")?.into(),
                        digest(r, "artifact_sha256")?[..8].into(),
                    ))
                }
                "env_fail" | "timeout" | "release" => continue,
                _ => h.pressure.stall(w),
            }
            *touched.entry(b.basin.clone()).or_default() |= success;
        }
        for (name, success) in touched {
            let p = self.basins.entry(name).or_default();
            if success {
                *p = Pressure::default()
            } else {
                p.stall(w)
            }
        }
        self.last = obj(vec![
            ("wave", J::UInt(w)),
            ("assignments", J::Arr(std::mem::take(&mut self.active))),
            ("accept", strings(accept)),
            ("abandon", strings(abandon.clone())),
        ]);
        // Only the diagnostic needs old tickets. Inactive tickets are always fenced.
        self.abandoned.extend(abandon);
        self.abandoned
            .drain(..self.abandoned.len().saturating_sub(MAX_ABANDONED));
        self.manifest = None;
        self.pending.clear();
        Ok(self.last.clone())
    }

    fn assignment(&self, id: &str) -> Result<(&J, u64)> {
        if let Some(row) = find(&self.active, id) {
            return Ok((row, self.wave));
        }
        let row = self
            .last
            .get("assignments")
            .and_then(J::as_arr)
            .and_then(|rows| find(rows, id))
            .ok_or("unknown swarm ticket")?;
        Ok((row, number(&self.last, "wave")?))
    }
    fn warnings(&self, a: &J) -> Result<Vec<String>> {
        let task = string(a, "task")?;
        let basin = string(a, "basin")?;
        let mut rows = vec![];
        for (k, b) in &self.branches {
            if let Some((w, reason, artifact)) = &b.history.exhausted {
                if k.0 == task || b.basin == basin {
                    rows.push((k.0 != task, Reverse(*w), k, reason, artifact));
                }
            }
        }
        rows.sort();
        Ok(rows
            .into_iter()
            .take(2)
            .map(|(_, _, (_, approach), reason, artifact)| {
                format!("[avoid approach={approach} reason={reason} ref={artifact}]")
            })
            .collect())
    }
    fn get(&self, v: &J) -> Result<J> {
        let (assignments, wave) = if v.get("ticket").is_some() {
            let (row, wave) = self.assignment(digest(v, "ticket")?)?;
            (vec![row.clone()], wave)
        } else {
            (self.active.clone(), self.wave)
        };
        if v.get("wave").is_some() && number(v, "wave")? != wave {
            return Err("wave mismatch".into());
        }
        let mut warnings = vec![];
        for a in &assignments {
            for line in self.warnings(a)? {
                if !warnings.contains(&line) {
                    warnings.push(line)
                }
            }
            if warnings.len() >= 2 {
                break;
            }
        }
        warnings.truncate(2);
        Ok(obj(vec![
            ("assignments", J::Arr(assignments)),
            ("wave", J::UInt(wave)),
            (
                "pending_reports",
                J::UInt(if wave == self.wave {
                    self.pending.len() as u64
                } else {
                    0
                }),
            ),
            ("avoid", strings(warnings)),
        ]))
    }
}
fn find<'a>(rows: &'a [J], id: &str) -> Option<&'a J> {
    rows.iter().find(|a| string(a, "ticket").ok() == Some(id))
}
fn validate_report(v: &J) -> Result<()> {
    digest(v, "artifact_sha256")?;
    label(string(v, "reason")?)?;
    match string(v, "outcome")? {
        "progress" | "completed" | "ceiling" | "inconclusive" | "challenge" | "check_failed"
        | "exhausted" | "env_fail" | "timeout" | "release" => Ok(()),
        _ => Err("invalid outcome".into()),
    }
}

/// Execute one request. Mutations lock before rereading the snapshot, including
/// the first plan, so two competing creators cannot both publish wave one.
pub fn execute(path: &Path, v: &J) -> Result<J> {
    execute_in(path, v, None)
}

pub fn execute_in(path: &Path, v: &J, bound_dir: Option<&Path>) -> Result<J> {
    let op = string(v, "op")?;
    let keys: &[&str] = match op {
        "plan" => &[
            "op",
            "run",
            "scope",
            "context_sha256",
            "expected_generation",
            "workers",
            "tasks",
            "preview",
        ],
        "get" => &["op", "wave", "ticket"],
        "report" => &[
            "op",
            "worker",
            "ticket",
            "outcome",
            "reason",
            "artifact_sha256",
        ],
        "seal" => &["op", "wave", "expected_generation", "accept", "abandon"],
        _ => return Err("unknown swarm operation".into()),
    };
    closed(v, keys)?;
    let preview = match v.get("preview") {
        None => false,
        Some(J::Bool(x)) => *x,
        _ => return Err("invalid preview".into()),
    };
    if let Some(dir) = bound_dir {
        check_sidecar(path, dir)?;
    }
    let _guard = if bound_dir.is_none() && (op == "get" || preview) {
        None
    } else {
        Some(StoreLockGuard::acquire(Some(path)).map_err(|e| e.to_string())?)
    };
    let mut state = State::read(path, (op == "plan").then_some(v), bound_dir)?;
    if matches!(op, "plan" | "seal") && number(v, "expected_generation")? != state.generation {
        return Err("stale generation".into());
    }
    let active = state.manifest.is_some();
    let result = match op {
        "plan" => state.plan(v)?,
        "report" => state.report(v)?,
        "seal" => state.seal(v)?,
        _ => state.get(v)?,
    };
    let changed = match op {
        "plan" => !active,
        "report" => result.get("idempotent") == Some(&J::Bool(false)),
        "seal" => true,
        _ => false,
    };
    if preview {
        state.snapshot()?;
    } else if changed {
        state.generation = state
            .generation
            .checked_add(1)
            .ok_or("generation overflow")?;
        let snapshot = state.snapshot()?;
        if let Some(dir) = bound_dir {
            check_sidecar(path, dir)?;
        }
        write_atomic_bytes(path, snapshot.as_bytes()).map_err(|e| e.to_string())?;
    }
    let J::Obj(mut out) = result else {
        unreachable!()
    };
    out.insert("generation".into(), J::UInt(state.generation));
    out.entry("wave".to_string()).or_insert(J::UInt(state.wave));
    Ok(J::Obj(out))
}

/// Sealed, ticket-scoped hints. A missing match means ordinary ranking. A
/// matching digest with no live divisor suppresses exploration for that hit.
pub struct Hints {
    anchors: Map<u64, Map<(String, String), u64>>,
    warnings: Vec<String>,
    excluded_anchor_count: usize,
}
impl Hints {
    pub fn load(path: &Path, ticket: &str) -> Result<Self> {
        Self::load_in(path, ticket, None)
    }
    pub fn load_in(path: &Path, ticket: &str, bound_dir: Option<&Path>) -> Result<Self> {
        if !valid_hex(ticket, 64) {
            return Err("invalid swarm ticket".into());
        }
        let state = if let Some(dir) = bound_dir {
            check_sidecar(path, dir)?;
            let _guard = StoreLockGuard::acquire(Some(path)).map_err(|e| e.to_string())?;
            State::read(path, None, bound_dir)?
        } else {
            State::read(path, None, None)?
        };
        let warnings = state.warnings(state.assignment(ticket)?.0)?;
        let mut anchors = Map::new();
        let w = state
            .wave
            .saturating_add(u64::from(state.manifest.is_none()));
        for (b, cut) in state
            .branches
            .values()
            .zip(graph(&state.branches, None)?.cut)
        {
            let divisor = if cut.is_some() {
                u64::MAX
            } else {
                state.divisor(b, w)
            };
            for (mount, id, hash) in &b.anchors {
                let matches = anchors.entry(*id).or_insert_with(Map::new);
                let value = matches
                    .entry((mount.clone(), hash.clone()))
                    .or_insert(divisor);
                *value = (*value).min(divisor);
            }
        }
        let excluded_anchor_count = anchors
            .values()
            .flat_map(|links| links.values())
            .filter(|&&d| d == u64::MAX)
            .count();
        Ok(Self {
            anchors,
            warnings,
            excluded_anchor_count,
        })
    }
    pub fn candidate_limit(&self, top_k: usize) -> usize {
        top_k
            .saturating_mul(4)
            .saturating_add(self.excluded_anchor_count)
            .clamp(32, 4096)
    }
    pub fn anchored(&self, id: u64) -> bool {
        self.anchors.contains_key(&id)
    }
    pub fn divisor(&self, mount: &str, id: u64, text: &str) -> Option<f64> {
        let Some(links) = self.anchors.get(&id) else {
            return Some(1.);
        };
        match links.get(&(mount.into(), sha(text.as_bytes()))) {
            Some(&u64::MAX) => None,
            Some(&d) => Some(d as f64),
            None => Some(1.),
        }
    }
    pub fn reserve<T: Tokenizer>(&self, tok: &T, budget: usize) -> (String, usize) {
        let mut prefix = String::new();
        for line in &self.warnings {
            let candidate = format!("{prefix}{line}\n");
            if tok.encode_text(&candidate).len() <= (budget / 5).min(96) {
                prefix = candidate;
            }
        }
        let used = tok.encode_text(&prefix).len();
        (prefix, budget.saturating_sub(used))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pressure_decays_after_three_idle_waves() {
        let mut p = Pressure { s: 5, t: 3 };
        assert_eq!(p.at(6), 5);
        assert_eq!(p.at(7), 4);
        p.stall(10);
        assert_eq!(p.at(11), 4);
        assert_eq!(p.at(u64::MAX), 0);
    }
}
