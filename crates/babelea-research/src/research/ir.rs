//! Structural adapter. Spans are half-open UTF-8 byte ranges in the
//! extracted document, including any original line breaks within a claim.
use super::short_hash;
use crate::atomize::{find_inline_math_end_on_line, is_non_terminal_period};
use crate::crypto::hash256;
use crate::ingest::html_clean::research_html;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

pub const OCR_AMBIGUOUS: u16 = 1;
pub const UNRESOLVED_REF: u16 = 2;
pub const PROOF_LOCAL: u16 = 4;
pub const TRUNCATED_SPAN: u16 = 8;
pub const MACRO_UNEXPANDED: u16 = 16;
pub const UNPROVED_HOLE: u16 = 32;
pub const UNTRUSTED_AXIOM: u16 = 64;
pub const STRUCTURE_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum OccurrenceRole {
    Claim,
    StandingAssumption,
    Definition,
    CaseClause,
    ProofStep,
    TableCell,
    ExperimentResult,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DependencyKind {
    Requires,
    Defines,
    CaseOf,
    ExceptionTo,
    ProofLocal,
    RefersTo,
    TableCondition,
}
impl DependencyKind {
    pub fn is_prerequisite(self) -> bool {
        !matches!(
            self,
            Self::ProofLocal | Self::RefersTo | Self::TableCondition
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DependencyEdge {
    pub from_occ: u64,
    pub to_occ: u64,
    pub kind: DependencyKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Occurrence {
    pub occ_id: u64,
    pub byte_span: (u32, u32),
    pub role: OccurrenceRole,
    pub scope_path: Vec<String>,
    pub uncertainty_flags: u16,
}
impl Occurrence {
    /// Compute the stable ID for an external adapter after validating its
    /// byte range. The ID field itself is not part of the digest.
    pub fn identity(&self, doc: &ResearchDocIR) -> Option<u64> {
        let (start, end) = self.byte_span;
        if start >= end {
            return None;
        }
        let raw = doc.extracted.get(start as usize..end as usize)?;
        let mut path = Vec::new();
        for name in &self.scope_path {
            path.extend((name.len() as u64).to_le_bytes());
            path.extend(name.as_bytes());
        }
        Some(short_hash(&[
            doc.doc_id.as_bytes(),
            &doc.extracted_sha256,
            &doc.structure_version.to_le_bytes(),
            &self.byte_span.0.to_le_bytes(),
            &self.byte_span.1.to_le_bytes(),
            &[self.role as u8],
            &path,
            &hash256(raw.as_bytes()),
        ]))
    }
    pub fn is_local(&self) -> bool {
        self.uncertainty_flags & PROOF_LOCAL != 0 || self.role == OccurrenceRole::ProofStep
    }
    pub(super) fn is_hypothesis(&self) -> bool {
        use OccurrenceRole::*;
        matches!(self.role, StandingAssumption | Definition | CaseClause)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResearchDocIR {
    pub doc_id: String,
    pub source_sha256: [u8; 32],
    pub extracted_sha256: [u8; 32],
    pub extractor_id: String,
    pub structure_version: u32,
    pub extracted: String,
    pub occurrences: Vec<Occurrence>,
    pub edges: Vec<DependencyEdge>,
}

// Preserve source_sha256 and index spans in the extracted buffer. A directive
// on its own line binds forward, a trailing directive binds to that statement.
fn tex_source(source: &str, strip_comments: bool) -> (String, Vec<(usize, bool, String)>) {
    let mut text = String::with_capacity(source.len());
    let mut directives = vec![];
    for line in source.split_inclusive('\n') {
        let mut escaped = false;
        let cut = line.bytes().enumerate().find_map(|(i, b)| {
            let percent = b == b'%' && !escaped;
            escaped = b == b'\\' && !escaped;
            if !percent {
                return None;
            }
            let label = line[i + 1..].trim_start().strip_prefix("babelea:requires ");
            (strip_comments || label.is_some()).then_some((i, label))
        });
        if let Some((i, label)) = cut {
            let prefix = &line[..i];
            text.push_str(prefix);
            if let Some(label) = label {
                directives.push((
                    text.len(),
                    prefix.trim().is_empty(),
                    label.trim().to_owned(),
                ));
            }
            if line.ends_with('\n') {
                text.push('\n')
            }
        } else {
            text.push_str(line)
        }
    }
    (text, directives)
}
fn theorem_env(env: &str) -> bool {
    matches!(
        env,
        "theorem"
            | "lemma"
            | "proposition"
            | "corollary"
            | "claim"
            | "fact"
            | "hypothesis"
            | "property"
            | "conjecture"
    )
}
fn formal_env(env: &str) -> bool {
    theorem_env(env) || matches!(env, "assumption" | "definition" | "case")
}
fn prerequisite_noun(word: &str) -> bool {
    formal_env(word) || word == "assumptions"
}
fn explicit_requirement(prefix: &str) -> bool {
    let mut words = prefix
        .trim_end_matches([' ', '\t', '~', '\n'])
        .rsplit(|c: char| !c.is_alphabetic())
        .filter(|s| !s.is_empty());
    let mut verb = words.next().unwrap_or_default();
    if prerequisite_noun(&verb.to_ascii_lowercase()) {
        verb = words.next().unwrap_or_default()
    }
    matches!(
        verb.to_ascii_lowercase().as_str(),
        "requires" | "assuming" | "assume"
    ) && !words
        .next()
        .is_some_and(|w| matches!(w.to_ascii_lowercase().as_str(), "not" | "never" | "without"))
}
pub(super) fn check_limit(
    doc_id: &str,
    dimension: &str,
    observed: u64,
    max: u64,
) -> Result<(), String> {
    if observed > max {
        return Err(format!("research import limit exceeded: {dimension} observed={observed} max={max} doc_id={doc_id}"));
    }
    Ok(())
}

fn check_graph(doc_id: &str, occurrences: usize, dependencies: usize) -> Result<(), String> {
    check_limit(doc_id, "occurrences", occurrences as u64, 250_000)?;
    check_limit(doc_id, "dependencies", dependencies as u64, 1_000_000)
}

impl ResearchDocIR {
    pub fn parse(doc_id: &str, source: &str) -> Result<Self, String> {
        if doc_id.to_ascii_lowercase().ends_with(".lean") {
            let doc = super::lean::project(&[(doc_id, source)])?.remove(0);
            check_graph(doc_id, doc.occurrences.len(), doc.edges.len())?;
            return Ok(doc);
        }
        let (mut doc, adapter) = Self::scan(doc_id, source, None)?;
        adapter.labels.resolve(&mut doc, adapter.refs)?;
        Ok(doc)
    }

    fn scan<'a>(
        doc_id: &str,
        source: &str,
        shared: Option<&'a Notation>,
    ) -> Result<(Self, Adapter<'a>), String> {
        let ext = doc_id
            .rsplit_once('.')
            .map_or("", |(_, ext)| ext)
            .to_ascii_lowercase();
        let html = matches!(ext.as_str(), "htm" | "html");
        let tex = match ext.as_str() {
            "tex" | "latex" => true,
            "md" | "markdown" | "txt" | "htm" | "html" => false,
            _ => source.contains(r"\begin{") || source.contains(r"\ref{"),
        };
        let input = if html {
            Cow::Owned(research_html(source)?)
        } else {
            Cow::Borrowed(source)
        };
        let (mut text, mut directives) = if tex || input.contains("babelea:requires") {
            tex_source(&input, tex)
        } else {
            (input.into_owned(), vec![])
        };
        let mut adapter = Adapter::default();
        if tex {
            tex_body(
                &mut text,
                &mut directives,
                shared.is_none().then(|| adapter.notation.to_mut()),
            );
        }
        if text.len() > u32::MAX as usize || doc_id.is_empty() {
            return Err("invalid document ID or extracted length".into());
        }
        let mut doc = Self {
            doc_id: doc_id.into(),
            source_sha256: hash256(source.as_bytes()),
            extracted_sha256: hash256(text.as_bytes()),
            extractor_id: if html {
                "research-html/2"
            } else if tex || text != source {
                "tex-comments/2"
            } else {
                "utf8/1"
            }
            .into(),
            structure_version: STRUCTURE_VERSION,
            extracted: text,
            occurrences: vec![],
            edges: vec![],
        };
        if let Some(names) = shared {
            adapter.notation = Cow::Borrowed(names);
            let used: BTreeMap<_, _> = controls(&doc.extracted)
                .filter_map(|name| Some((name, names.get(name)?.as_ref()?)))
                .collect();
            if !used.is_empty() {
                let mut h = crate::crypto::Hasher256::new();
                for (name, decl) in used {
                    h.update(&hash256(name.as_bytes()));
                    h.update(&hash256(decl.as_bytes()));
                }
                doc.extractor_id.push_str("+notation/1-");
                doc.extractor_id
                    .push_str(&crate::crypto::hex_encode_32(&h.finalize()));
            }
        }
        adapter.scan(&mut doc, directives)?;
        Ok((doc, adapter))
    }
    pub fn raw(&self, o: &Occurrence) -> &str {
        &self.extracted[o.byte_span.0 as usize..o.byte_span.1 as usize]
    }
    /// Only unwrap physical lines after resolving structural boundaries.
    pub fn text(&self, o: &Occurrence) -> String {
        self.raw(o)
            .lines()
            .map(str::trim)
            .collect::<Vec<_>>()
            .join(" ")
    }
}

#[derive(Default)]
struct Scope {
    heading_level: usize,
    name: String,
    env: String,
    group: Vec<String>,
    assumptions: Vec<u64>,
    definitions: Vec<u64>,
    required_labels: Vec<Rc<str>>,
    case: Option<u64>,
    // Snapshot taken before entering the first branch at this depth.
    case_base: Option<(usize, usize, usize, Option<u64>)>,
    owner: Option<u64>,
    start: usize,
}
struct LabelBinding {
    targets: Vec<u64>,
    formal: bool,
}

enum RefIntent {
    Mention,
    Inferred,
    Directive,
}

// None marks a declaration whose meaning is unsafe or ambiguous.
type Notation = HashMap<String, Option<String>>;
type Reference = (usize, Rc<str>, RefIntent);

#[derive(Default)]
struct Labels {
    bindings: HashMap<String, LabelBinding>,
    informal: HashSet<u64>,
}

#[derive(Default)]
struct Adapter<'a> {
    notation: Cow<'a, Notation>,
    scopes: Vec<Scope>,
    last_claim: Option<u64>,
    labels: Labels,
    refs: Vec<Reference>,
    table_header: Vec<Option<u64>>,
    pending_labels: Vec<(String, bool)>,
}

fn outer_comma(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (i, c) in text.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ',' | ';' if depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}
pub(super) fn inline_condition(text: &str) -> Option<&str> {
    let lower = text.to_lowercase();
    let prefix = [
        "under ",
        "if ",
        "assuming ",
        "assume ",
        "suppose ",
        "given ",
        "when ",
        "for ",
        "provided ",
        "unless ",
        "in case ",
    ];
    if prefix.iter().any(|s| lower.starts_with(s)) {
        let n = outer_comma(text)
            .or_else(|| text.find(" then "))
            .unwrap_or(text.len());
        return Some(&text[..n]);
    }
    // Preserve byte positions even when Unicode case folding changes length.
    text.char_indices().find_map(|(i, c)| {
        if !c.is_whitespace() {
            return None;
        }
        let tail = text[i..].trim_start();
        let first = tail.split_whitespace().next()?;
        [
            "if", "unless", "under", "provided", "assuming", "whenever", "when", "given",
        ]
        .iter()
        .any(|w| first.eq_ignore_ascii_case(w))
        .then_some(tail)
    })
}

// A premise inside a theorem still constrains subsequent sentences, but as a
// claim it needs its own evidence when referenced, including from outside.
fn classify(text: &str, env: &str) -> (OccurrenceRole, bool) {
    use OccurrenceRole::*;
    let low = text.to_lowercase();
    let starts = |words: &[&str]| words.iter().any(|w| low.starts_with(w));
    if !theorem_env(env)
        && starts(&["for ", "given ", "where ", "(a"])
        && super::compose::inline_guard(text)
    {
        return (StandingAssumption, true);
    }
    if env == "assumption"
        || starts(&[
            "assume ",
            "we assume ",
            "suppose ",
            "throughout ",
            "let ",
            "assumption ",
            "assumption:",
        ])
    {
        let consequent = low.contains(" then ")
            || low.contains(",then ")
            || low.contains(" implies ")
            || outer_comma(&low).is_some_and(|i| {
                let tail = low[i + 1..].trim_start();
                !low.starts_with("throughout ")
                    && !tail.starts_with("and ")
                    && (tail.starts_with("the ")
                        || tail.starts_with("we ")
                        || tail.split_whitespace().any(|w| {
                            matches!(
                                w.trim_end_matches('.'),
                                "is" | "are"
                                    | "holds"
                                    | "falls"
                                    | "increases"
                                    | "decreases"
                                    | "converges"
                                    | "has"
                                    | "must"
                                    | "can"
                                    | "will"
                            )
                        }))
            });
        if !consequent {
            let role = if theorem_env(env) {
                Claim
            } else {
                StandingAssumption
            };
            return (role, true);
        }
    }
    let role = if theorem_env(env) {
        Claim
    } else if env == "definition"
        || starts(&[
            "definition ",
            "definition:",
            "define ",
            "we define ",
            "denote ",
            "we denote ",
        ])
    {
        Definition
    } else if starts(&["case ", "case:", "otherwise:", "except ", "unless "]) {
        CaseClause
    } else if starts(&[
        "experiment ",
        "experimental result",
        "results:",
        "we measured ",
        "we observed ",
    ]) {
        ExperimentResult
    } else {
        Claim
    };
    (role, false)
}

fn command(s: &str) -> Option<(&str, &str, usize)> {
    let n = 1 + s
        .strip_prefix('\\')?
        .bytes()
        .take_while(u8::is_ascii_alphabetic)
        .count();
    let rest = s[n..].trim_start_matches('*').trim_start();
    let arg = rest.strip_prefix('{')?;
    let mut level = 0usize;
    for (i, c) in arg.char_indices() {
        match c {
            '{' => level += 1,
            '}' if level == 0 => return Some((&s[1..n], &arg[..i], s.len() - rest.len() + i + 2)),
            '}' => level -= 1,
            _ => {}
        }
    }
    None
}

// Research sentences can continue across physical lines. Also allow
// lettered appendices, Roman numerals and LaTeX reference commands.
fn continues_after_period(text: &str, dot: usize) -> bool {
    if is_non_terminal_period(text.as_bytes(), dot) {
        return true;
    }
    let before = &text[..dot];
    let after = text[dot + 1..].trim_start();
    if after.is_empty() || after.starts_with("\\label{") {
        return false;
    }
    let mut words = before
        .rsplit(|c: char| !c.is_ascii_alphabetic() && c != '.')
        .filter(|s| !s.is_empty());
    let word = words.next().unwrap_or("").to_ascii_lowercase();
    match word.as_str() {
        "al" => words.next().is_some_and(|w| w.eq_ignore_ascii_case("et")),
        "e.g" | "i.e" | "vs" | "cf" => true,
        "fig" | "figs" | "eq" | "eqs" | "thm" | "thms" | "lem" | "lems" | "prop" | "cor"
        | "def" | "sec" | "secs" | "app" | "ref" | "refs" | "vol" | "no" => {
            after.starts_with(['(', '[', '$', '\\'])
                || after.starts_with(|c: char| c.is_ascii_digit())
                || after
                    .split(|c: char| !c.is_ascii_alphabetic())
                    .next()
                    .is_some_and(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_uppercase()))
        }
        _ => false,
    }
}

impl Labels {
    fn bind(&mut self, name: String, targets: Vec<u64>, formal: bool) {
        self.bindings
            .entry(name)
            .and_modify(|v| v.targets.clear())
            .or_insert(LabelBinding { targets, formal });
    }
}

impl Adapter<'_> {
    fn heading(&mut self, doc: &mut ResearchDocIR, level: usize, name: &str) {
        while self.scopes.len() > 1 {
            let frame = self.scopes.last().unwrap();
            if frame.heading_level > 0 && frame.heading_level < level {
                break;
            }
            if !frame.env.is_empty() {
                Self::flag_from(doc, frame.start)
            }
            self.scopes.pop();
        }
        self.scopes.push(Scope {
            heading_level: level,
            name: name.trim().into(),
            ..Scope::default()
        });
        self.last_claim = None;
        self.table_header.clear();
    }

    fn flag_from(doc: &mut ResearchDocIR, start: usize) {
        for o in &mut doc.occurrences[start..] {
            o.uncertainty_flags |= TRUNCATED_SPAN
        }
    }
    fn begin(&mut self, doc: &ResearchDocIR, env: &str) {
        self.scopes.push(Scope {
            env: env.to_owned(),
            name: format!("\\begin{{{env}}}"),
            owner: self.last_claim,
            start: doc.occurrences.len(),
            ..Scope::default()
        });
    }
    fn end(&mut self, doc: &mut ResearchDocIR, env: &str) {
        if let Some(pos) = self.scopes.iter().rposition(|f| f.env == env) {
            if self.scopes.len() != pos + 1 {
                Self::flag_from(doc, self.scopes[pos].start)
            }
            let old = self.scopes.remove(pos);
            self.scopes.truncate(pos);
            if matches!(env, "remark" | "example") {
                self.labels
                    .informal
                    .extend(doc.occurrences[old.start..].iter().map(|o| o.occ_id));
                self.last_claim = old.owner;
            }
            if !old.group.is_empty() {
                let members = &doc.occurrences[old.start..];
                let mut targets: Vec<_> = members
                    .iter()
                    .filter(|o| {
                        !o.is_local()
                            && o.scope_path.len() == pos
                            && match env {
                                "assumption" | "definition" => o.is_hypothesis(),
                                "case" => o.role == OccurrenceRole::CaseClause,
                                "remark" | "example" => true,
                                _ => {
                                    o.role == OccurrenceRole::Claim
                                        && !old.assumptions.contains(&o.occ_id)
                                }
                            }
                    })
                    .map(|o| o.occ_id)
                    .collect();
                // A single premise-shaped sentence can itself be the entire lemma.
                if targets.is_empty() && theorem_env(env) {
                    targets.extend(
                        members
                            .iter()
                            .filter(|o| {
                                !o.is_local()
                                    && o.scope_path.len() == pos
                                    && o.role == OccurrenceRole::Claim
                            })
                            .map(|o| o.occ_id),
                    );
                }
                if targets.len() > 128 {
                    Self::flag_from(doc, old.start)
                } else {
                    for label in old.group {
                        self.labels.bind(label, targets.clone(), formal_env(env))
                    }
                }
            }
            if matches!(env, "definition" | "assumption") {
                let parent = self.scopes.last_mut().unwrap();
                parent.assumptions.extend(old.assumptions);
                parent.definitions.extend(old.definitions);
            }
        }
    }

    fn emit(
        &mut self,
        doc: &mut ResearchDocIR,
        start: usize,
        end: usize,
        cell: bool,
    ) -> Result<Option<u64>, String> {
        use DependencyKind::*;
        use OccurrenceRole::*;
        let raw = &doc.extracted[start..end];
        let text = raw.trim();
        if text.is_empty() {
            return Ok(None);
        }
        let start = start + raw.len() - raw.trim_start().len();
        let mut occ = Occurrence {
            occ_id: 0,
            byte_span: (start as u32, (start + text.len()) as u32),
            role: Claim,
            scope_path: self.scopes[1..].iter().map(|s| s.name.clone()).collect(),
            uncertainty_flags: 0,
        };
        let folded = doc.text(&occ);
        let statement = folded
            .strip_prefix("- ")
            .or_else(|| folded.strip_prefix("* "))
            .unwrap_or(&folded);
        let proof = self
            .scopes
            .iter()
            .rev()
            .find(|s| s.env == "proof")
            .map(|s| s.owner);
        let informal = self
            .scopes
            .iter()
            .any(|s| matches!(s.env.as_str(), "remark" | "example"));
        let frame = self.scopes.last_mut().unwrap();
        let (role, is_premise) = if proof.is_some() {
            occ.uncertainty_flags |= PROOF_LOCAL;
            (ProofStep, false)
        } else if cell {
            (TableCell, false)
        } else if frame.env == "case" && frame.start == doc.occurrences.len() {
            (CaseClause, false)
        } else {
            classify(statement, &frame.env)
        };
        occ.role = role;
        if occ.role == CaseClause {
            let (a, d, r, parent) = *frame.case_base.get_or_insert((
                frame.assumptions.len(),
                frame.definitions.len(),
                frame.required_labels.len(),
                self.last_claim,
            ));
            frame.assumptions.truncate(a);
            frame.definitions.truncate(d);
            frame.required_labels.truncate(r);
            self.last_claim = parent;
        }
        // A prerequisite sentence can precede several conclusions. Retain
        // labels until the usual resolution pass, including forward references.
        if matches!(occ.role, Claim | ExperimentResult) {
            self.refs.extend(
                frame
                    .required_labels
                    .iter()
                    .map(|label| (doc.occurrences.len(), label.clone(), RefIntent::Inferred)),
            );
        }
        if text.contains('\u{fffd}') {
            occ.uncertainty_flags |= OCR_AMBIGUOUS
        }
        // A label inside a nested equation does not name the enclosing result.
        let formal_label = formal_env(&frame.env) && !text.contains(r"\begin{");
        for (i, _) in text.match_indices('\\') {
            let cmd = &text[i..];
            let word = cmd[1..]
                .split(|c: char| !c.is_ascii_alphabetic())
                .next()
                .unwrap();
            if let Some(decl) = self.notation.get(word) {
                if decl.is_none() {
                    occ.uncertainty_flags |= MACRO_UNEXPANDED;
                }
                continue;
            }
            match word {
                w if bibliography(w) => {
                    if citation(cmd).is_none() {
                        occ.uncertainty_flags |= UNRESOLVED_REF
                    }
                }
                "ref" | "eqref" | "autoref" | "Autoref" | "cref" | "Cref" | "cpageref"
                | "Cpageref" | "pageref" => {
                    if let Some((_, labels, n)) = command(cmd) {
                        let must = proof.is_none()
                            && !informal
                            && !matches!(word, "cpageref" | "Cpageref" | "pageref")
                            && mandatory_ref(&text[..i], word, &cmd[n..]);
                        if labels.len() > 2048 || labels.split(',').count() > 32 {
                            occ.uncertainty_flags |= UNRESOLVED_REF;
                            continue;
                        }
                        for label in labels.split(',').map(str::trim) {
                            if !key(label) {
                                occ.uncertainty_flags |= UNRESOLVED_REF;
                                continue;
                            }
                            let label = Rc::<str>::from(label);
                            let kind = if must {
                                RefIntent::Inferred
                            } else {
                                RefIntent::Mention
                            };
                            if must
                                && theorem_env(&frame.env)
                                && (is_premise || explicit_requirement(&text[..i]))
                            {
                                frame.required_labels.push(label.clone())
                            }
                            self.refs.push((doc.occurrences.len(), label, kind));
                        }
                    } else {
                        occ.uncertainty_flags |= UNRESOLVED_REF
                    }
                }
                "label" => {
                    if let Some((_, label, _)) = command(cmd) {
                        self.pending_labels.push((label.into(), formal_label))
                    }
                }
                "begin" | "end"
                    if command(cmd).is_some_and(|(_, env, _)| {
                        matches!(
                            env.trim_end_matches('*'),
                            "math"
                                | "displaymath"
                                | "equation"
                                | "align"
                                | "aligned"
                                | "split"
                                | "gather"
                                | "gathered"
                                | "multline"
                                | "cases"
                                | "array"
                                | "matrix"
                                | "pmatrix"
                                | "bmatrix"
                                | "Bmatrix"
                                | "vmatrix"
                                | "Vmatrix"
                                | "smallmatrix"
                        )
                    }) => {}
                "" if cmd.starts_with(r"\%") => {}
                w if super::math_rel::known_control(w) => {}
                _ => occ.uncertainty_flags |= MACRO_UNEXPANDED,
            }
        }
        let id = occ
            .identity(doc)
            .expect("scanner emitted a valid nonempty UTF-8 range");
        occ.occ_id = id;
        for (label, formal) in std::mem::take(&mut self.pending_labels) {
            self.labels.bind(label, vec![id], formal);
        }
        let mut link = |target, kind| {
            doc.edges.push(DependencyEdge {
                from_occ: id,
                to_occ: target,
                kind,
            })
        };
        for f in &self.scopes {
            for &target in &f.assumptions {
                link(target, Requires)
            }
            for &target in &f.definitions {
                link(target, Defines)
            }
            if let Some(case) = f.case {
                if occ.role != CaseClause {
                    link(case, CaseOf)
                }
            }
        }
        if let Some(proof) = proof {
            if let Some(owner) = proof {
                link(owner, ProofLocal)
            }
        } else {
            let frame = self.scopes.last_mut().unwrap();
            if is_premise && !matches!(frame.env.as_str(), "remark" | "example") {
                frame.assumptions.push(id);
            }
            match occ.role {
                Definition => frame.definitions.push(id),
                CaseClause => {
                    if let Some(owner) = self.last_claim {
                        let exception = ["except ", "unless "]
                            .iter()
                            .any(|s| folded.to_lowercase().starts_with(s));
                        link(owner, if exception { ExceptionTo } else { CaseOf })
                    }
                    frame.case = Some(id);
                }
                Claim | ExperimentResult => self.last_claim = Some(id),
                _ => {}
            }
        }
        check_graph(
            &doc.doc_id,
            doc.occurrences.len() + 1,
            doc.edges.len() + self.refs.len(),
        )?;
        doc.occurrences.push(occ);
        Ok(Some(id))
    }

    fn table(&mut self, doc: &mut ResearchDocIR, start: usize, end: usize) -> Result<(), String> {
        let line = &doc.extracted[start..end];
        if line.chars().all(|c| "| :-\t\r".contains(c)) {
            return Ok(());
        }
        let mut cells = vec![];
        let bars: Vec<_> = line.match_indices('|').map(|(k, _)| start + k).collect();
        for pair in bars.windows(2) {
            let cell = self.emit(doc, pair[0] + 1, pair[1], true)?;
            if let Some(id) = cell {
                for &target in self
                    .table_header
                    .get(cells.len())
                    .into_iter()
                    .chain(cells.first())
                    .flatten()
                {
                    doc.edges.push(DependencyEdge {
                        from_occ: id,
                        to_occ: target,
                        kind: DependencyKind::TableCondition,
                    });
                }
            }
            cells.push(cell);
        }
        if self.table_header.is_empty() {
            self.table_header = cells
        }
        check_graph(
            &doc.doc_id,
            doc.occurrences.len(),
            doc.edges.len() + self.refs.len(),
        )
    }
    fn scan(
        &mut self,
        doc: &mut ResearchDocIR,
        directives: Vec<(usize, bool, String)>,
    ) -> Result<(), String> {
        self.scopes.push(Scope::default());
        let mut i = 0;
        let mut start = 0;
        let mut line_start = true;
        // Only a sentence terminator makes an occurrence eligible for a
        // following label. Structural boundaries reset this association.
        let mut postfix_target = None;
        while i < doc.extracted.len() {
            check_limit(&doc.doc_id, "scopes", self.scopes.len() as u64, 128)?;
            let s = &doc.extracted[i..];
            let c = s.chars().next().unwrap();
            if line_start && !matches!(c, ' ' | '\t' | '\r') {
                line_start = false;
                let hashes = s.bytes().take_while(|b| *b == b'#').count();
                let heading =
                    (1..=6).contains(&hashes) && s[hashes..].starts_with(char::is_whitespace);
                let table = s.starts_with('|')
                    && s.lines()
                        .next()
                        .is_some_and(|line| line.trim_end().ends_with('|'));
                if !table {
                    self.table_header.clear()
                }
                let structural = [
                    "Assume ",
                    "Suppose ",
                    "Throughout ",
                    "Theorem ",
                    "Definition ",
                    "Lemma ",
                    "Proposition ",
                    "Corollary ",
                    "Case ",
                    "Proof.",
                ]
                .iter()
                .any(|prefix| s.starts_with(prefix));
                if structural
                    || heading
                    || table
                    || c == '\n'
                    || s.starts_with("- ")
                    || s.starts_with("* ")
                {
                    postfix_target = None;
                    let end = i + s.find('\n').unwrap_or(s.len());
                    self.emit(doc, start, i, false)?;
                    if heading {
                        let name = doc.extracted[i + hashes..end].to_owned();
                        self.heading(doc, hashes, &name);
                        i = end;
                    } else if table {
                        self.table(doc, i, end)?;
                        i = end
                    }
                    start = i;
                    if heading || table {
                        continue;
                    }
                }
            }
            if c == '$' {
                if let Some(end) = find_inline_math_end_on_line(doc.extracted.as_bytes(), i) {
                    i = end;
                    continue;
                }
            }
            if c == '\\' {
                if let Some(n) = citation(&doc.extracted[i..]) {
                    i += n;
                    continue;
                }
                if let Some((word, arg, n)) = command(&doc.extracted[i..]) {
                    let level = match word {
                        "section" => 1,
                        "subsection" => 2,
                        "subsubsection" => 3,
                        _ => 0,
                    };
                    let env = arg.trim_end_matches('*');
                    let marker = matches!(word, "begin" | "end")
                        && (formal_env(env) || matches!(env, "proof" | "remark" | "example"));
                    if level > 0
                        || marker
                        || word == "label" && doc.extracted[start..i].trim().is_empty()
                    {
                        let key = word.to_owned();
                        let name = if marker { env } else { arg }.to_owned();
                        self.emit(doc, start, i, false)?;
                        if key != "label" {
                            postfix_target = None;
                        }
                        if level > 0 {
                            self.heading(doc, level, &name)
                        } else if key == "begin" {
                            self.begin(doc, &name)
                        } else if key == "end" {
                            self.end(doc, &name)
                        } else if let Some(id) = postfix_target {
                            let formal = self.scopes.last().is_some_and(|f| formal_env(&f.env));
                            self.labels.bind(name, vec![id], formal);
                        } else if self.scopes.last().is_some_and(|f| {
                            !f.env.is_empty()
                                && f.env != "proof"
                                && f.start == doc.occurrences.len()
                        }) {
                            let group = &mut self.scopes.last_mut().unwrap().group;
                            if group.len() >= 16 {
                                return Err("too many group labels".into());
                            }
                            group.push(name)
                        } else {
                            self.pending_labels.push((name, false))
                        }
                        i += n;
                        if key == "begin" {
                            let rest = doc.extracted[i..].trim_start();
                            if rest.starts_with('[') {
                                let skip = note(rest).ok_or("invalid run-in title")?;
                                i = doc.extracted.len() - rest.len() + skip;
                            }
                        }
                        start = i;
                        continue;
                    }
                }
            }
            let s = &doc.extracted[i..];
            if matches!(c, 'P' | 'p' | 'Q' | 'q' | '□' | '∎')
                && (i == start
                    || doc.extracted[..i].ends_with(char::is_whitespace)
                    || matches!(c, '□' | '∎'))
            {
                if let Some(m) = ["Proof.", "Proof:", "Q.E.D.", "QED.", "QED", "□", "∎"]
                    .into_iter()
                    .find(|m| {
                        s.get(..m.len()).is_some_and(|x| x.eq_ignore_ascii_case(m))
                            && (*m != "QED" || !s[m.len()..].starts_with(char::is_alphanumeric))
                    })
                {
                    let begin = m.starts_with('P');
                    if !begin
                        || doc.extracted[start..i].trim().is_empty()
                        || doc.extracted[..i]
                            .trim_end_matches([' ', '\t'])
                            .ends_with('\n')
                    {
                        self.emit(doc, start, i, false)?;
                        postfix_target = None;
                        if begin {
                            self.begin(doc, "proof")
                        } else {
                            self.end(doc, "proof")
                        }
                        i += m.len();
                        start = i;
                        continue;
                    }
                }
            }
            i += c.len_utf8();
            if c == '\n' {
                line_start = true
            }
            if matches!(c, '.' | '?' | '!' | '。' | '．' | '！' | '？')
                && (i == doc.extracted.len()
                    || doc.extracted[i..].starts_with(char::is_whitespace)
                    || doc.extracted[i..].starts_with('\\')
                    || !c.is_ascii())
                && (c != '.' || !continues_after_period(&doc.extracted, i - 1))
            {
                postfix_target = self.emit(doc, start, i, false)?;
                start = i;
            }
        }
        self.emit(doc, start, i, false)?;
        if let Some(f) = self.scopes.iter().find(|s| !s.env.is_empty()) {
            Self::flag_from(doc, f.start)
        }
        for (pos, forward, label) in directives {
            let next = doc
                .occurrences
                .partition_point(|o| (o.byte_span.0 as usize) < pos);
            let i = if forward {
                next
            } else {
                next.checked_sub(1).ok_or("orphan requires directive")?
            };
            if i >= doc.occurrences.len() {
                return Err("orphan requires directive".into());
            }
            self.refs.push((i, label.into(), RefIntent::Directive));
        }
        check_limit(&doc.doc_id, "scopes", self.scopes.len() as u64, 128)?;
        check_graph(
            &doc.doc_id,
            doc.occurrences.len(),
            doc.edges.len() + self.refs.len(),
        )
    }
}

impl Labels {
    fn resolve(&self, doc: &mut ResearchDocIR, refs: Vec<Reference>) -> Result<(), String> {
        let occurrences = doc.occurrences.len();
        for (i, label, intent) in refs {
            let o = &mut doc.occurrences[i];
            if let Some(binding) = self
                .bindings
                .get(label.as_ref())
                .filter(|v| !v.targets.is_empty() && !v.targets.contains(&o.occ_id))
            {
                let targets = &binding.targets;
                // The label, not its spelling or the next occurrence's role,
                // tells us whether a typed reference names a formal result.
                let required = match intent {
                    RefIntent::Mention => false,
                    RefIntent::Inferred => binding.formal,
                    RefIntent::Directive => true,
                };
                let kind = if required && !targets.iter().any(|id| self.informal.contains(id)) {
                    DependencyKind::Requires
                } else {
                    DependencyKind::RefersTo
                };
                check_graph(&doc.doc_id, occurrences, doc.edges.len() + targets.len())?;
                for &target in targets {
                    doc.edges.push(DependencyEdge {
                        from_occ: o.occ_id,
                        to_occ: target,
                        kind,
                    });
                }
            } else {
                o.uncertainty_flags |= UNRESOLVED_REF
            }
        }
        let mut seen = HashSet::new();
        doc.edges
            .retain(|e| seen.insert((e.from_occ, e.to_occ, e.kind as u8)));
        Ok(())
    }
}

// TeX optional arguments close on the first ungrouped ']'. Inline
// intervals and citation notes may contain brackets of their own.
fn note(s: &str) -> Option<usize> {
    note_at(s, 0)
}
fn note_at(s: &str, depth: u8) -> Option<usize> {
    if depth > 8 || !s.starts_with('[') {
        return None;
    }
    let (mut brace, mut in_math) = (0u8, false);
    let mut i = 1;
    while i < s.len() && i < 2048 {
        let rest = &s[i..];
        if rest.starts_with("\n\n")
            || rest.starts_with("\r\n\r\n")
            || rest.starts_with(r"\begin{")
            || rest.starts_with(r"\end{")
            || (in_math && rest.starts_with(r"\label{"))
        {
            return None;
        }
        let c = rest.chars().next()?;
        match c {
            '\\' => {
                if brace == 0 && !in_math && bibliography(control(&rest[1..]).0) {
                    let n = citation_at(rest, depth + 1)?;
                    if rest[..n].contains("\n\n") {
                        return None;
                    }
                    i += n;
                } else {
                    i += 1 + rest[1..].chars().next()?.len_utf8();
                }
                continue;
            }
            '{' if brace == 16 => return None,
            '{' => brace += 1,
            '}' => brace = brace.checked_sub(1)?,
            '$' if brace == 0 => in_math = !in_math,
            ']' if brace == 0 && !in_math => return Some(i + 1),
            _ => {}
        }
        i += c.len_utf8();
    }
    None
}
pub(super) fn key(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 160
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b":-_./+*=()&@".contains(&c))
}
fn bibliography(word: &str) -> bool {
    matches!(
        word,
        "cite"
            | "citep"
            | "citet"
            | "citealp"
            | "citealt"
            | "citeauthor"
            | "citeyear"
            | "parencite"
            | "textcite"
            | "autocite"
    )
}
fn citation(s: &str) -> Option<usize> {
    citation_at(s, 0)
}
fn citation_at(s: &str, depth: u8) -> Option<usize> {
    let n = 1 + s
        .strip_prefix('\\')?
        .bytes()
        .take_while(u8::is_ascii_alphabetic)
        .count();
    if !bibliography(&s[1..n]) {
        return None;
    }
    let mut rest = s[n..].strip_prefix('*').unwrap_or(&s[n..]).trim_start();
    for _ in 0..2 {
        if rest.starts_with('[') {
            let j = note_at(rest, depth)?;
            rest = rest[j..].trim_start()
        }
    }
    let a = rest.strip_prefix('{')?;
    let end = a.find('}')?;
    let keys = &a[..end];
    (keys.len() <= 2048 && keys.split(',').all(|l| key(l.trim())))
        .then_some(s.len() - rest.len() + end + 2)
}
fn preceding_reference(s: &str) -> Option<&str> {
    let j = s.rfind('\\')?;
    let (word, _, n) = command(&s[j..])?;
    (j + n == s.len() && matches!(word, "ref" | "cref" | "autoref" | "eqref"))
        .then(|| s[..j].trim_end())
}

fn strip_item_label(p: &str) -> &str {
    let Some((label, rest)) = p.strip_prefix('(').and_then(|s| s.split_once(") ")) else {
        return p;
    };
    if (1..=4).contains(&label.len())
        && (label.bytes().all(|c| c.is_ascii_digit())
            || label.len() == 1 && label.as_bytes()[0].is_ascii_alphabetic()
            || label.bytes().all(|c| b"ivx".contains(&c)))
    {
        rest
    } else {
        p
    }
}

// Accept a short title and an item marker in either order. In particular,
// an arbitrary command ending in '}' (such as a reference) is not a title.
fn strip_run_in(p: &str) -> &str {
    let p = strip_item_label(p);
    let Some(end) = p.find("} ").or_else(|| p.find(": ")) else {
        return p;
    };
    if end > 48 {
        return p;
    }
    let head = p[..=end].trim_end_matches(':');
    let title = if let Some(group) = head.strip_suffix('}') {
        let tags = [
            r"{\bf ",
            r"{\it ",
            r"{\em ",
            r"\textbf{",
            r"\textit{",
            r"\emph{",
        ];
        let Some(text) = tags.into_iter().find_map(|tag| group.strip_prefix(tag)) else {
            return p;
        };
        text.trim_end_matches(':')
    } else {
        head
    };
    if title.is_empty()
        || !title
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, ' ' | '-'))
        || title.split_whitespace().any(|w| {
            matches!(
                w,
                "we" | "is" | "are" | "holds" | "follows" | "implies" | "requires" | "fails"
            )
        })
    {
        return p;
    }
    strip_item_label(&p[end + 2..])
}

fn mandatory_ref(prefix: &str, word: &str, suffix: &str) -> bool {
    // A bare "By \ref" stays informational. Bound the context scan even
    // when an unbroken paragraph contains thousands of commands.
    if prefix.len() > 4096 {
        return false;
    }
    let lo = prefix
        .trim()
        .replace(['~', '\u{a0}'], " ")
        .to_ascii_lowercase();
    let x = lo.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut p = x.as_str();
    let mut typed = matches!(word, "cref" | "Cref" | "autoref" | "Autoref");
    // A list can inherit its governing preposition, or introduce a new
    // one after a reference ("by ... and under Assumption ...").
    loop {
        if let Some((stem, noun)) = p.rsplit_once(' ') {
            if prerequisite_noun(noun) {
                typed = true;
                p = stem;
            }
        }
        let Some(prev) = p.strip_suffix(" and").or_else(|| p.strip_suffix(',')) else {
            break;
        };
        let Some(stem) = preceding_reference(prev.trim_end_matches(',')) else {
            return false;
        };
        p = stem;
    }
    if p.split(|c: char| !c.is_alphabetic() && c != '\'').any(|w| {
        matches!(
            w,
            "no" | "not"
                | "never"
                | "without"
                | "unless"
                | "neither"
                | "nor"
                | "cannot"
                | "don't"
                | "doesn't"
                | "unlike"
                | "instead"
                | "contrary"
                | "whether"
                | "if"
                | "avoid"
                | "avoiding"
                | "drop"
                | "dropping"
                | "relax"
                | "relaxing"
        )
    }) {
        return false;
    }
    let post = suffix
        .trim_start_matches(|c: char| c.is_whitespace() || c == '~')
        .chars()
        .take(64)
        .collect::<String>()
        .to_ascii_lowercase();
    if [
        "does not",
        "do not",
        "fails",
        "fail ",
        "is false",
        "is not",
        "never ",
        "or ",
        "not ",
        "are not",
        "doesn't",
        "don't",
        "cannot",
        "isn't",
        "is invalid",
        "is violated",
    ]
    .iter()
    .any(|x| post.starts_with(x))
    {
        return false;
    }
    let verb = p
        .rsplit_once(" and ")
        .filter(|(prev, _)| preceding_reference(prev.trim_end_matches(',')).is_some())
        .map_or_else(|| strip_run_in(p), |(_, local)| local);
    match verb {
        "under" | "given" | "assuming" | "assume" | "requires" | "we assume" => true,
        "suppose" => {
            post.starts_with("holds.")
                || post.starts_with("holds,")
                || post.starts_with("hold.")
                || post.starts_with("hold,")
        }
        "by" | "from" => typed,
        _ => verb.ends_with(" holds under") || explicit_requirement(prefix),
    }
}
fn control(s: &str) -> (&str, &str) {
    s.split_at(s.bytes().take_while(u8::is_ascii_alphabetic).count())
}

fn changes_meaning(word: &str) -> bool {
    matches!(
        word,
        "def"
            | "gdef"
            | "edef"
            | "xdef"
            | "let"
            | "futurelet"
            | "renewcommand"
            | "newcommand"
            | "providecommand"
            | "DeclareMathOperator"
            | "DeclareRobustCommand"
            | "NewDocumentCommand"
            | "RenewDocumentCommand"
            | "ProvideDocumentCommand"
            | "DeclareDocumentCommand"
            | "NewExpandableDocumentCommand"
            | "RenewExpandableDocumentCommand"
            | "ProvideExpandableDocumentCommand"
            | "DeclareExpandableDocumentCommand"
            | "csname"
            | "catcode"
            | "input"
            | "include"
    )
}

// Accept notation only. A positive grammar excludes parameter tokens,
// comparisons (including Unicode), logical negation and arbitrary controls.
fn safe_notation(mut s: &str) -> bool {
    if s.len() > 128
        || s.trim().is_empty()
        || s.split(|c: char| !c.is_alphabetic())
            .any(|word| matches!(word.to_ascii_lowercase().as_str(), "not" | "never" | "no"))
    {
        return false;
    }
    let mut letters = String::new();
    while let Some(c) = s.chars().next() {
        s = &s[c.len_utf8()..];
        match c {
            '\\' if s.starts_with([',', ';', ':', '!']) => s = &s[1..],
            '\\' => {
                let (w, rest) = control(s);
                if !super::math_rel::GREEK.contains(&w.to_ascii_lowercase().as_str())
                    && !matches!(
                        w,
                        "mathbb"
                            | "mathcal"
                            | "mathbf"
                            | "mathrm"
                            | "mathsf"
                            | "mathtt"
                            | "mathfrak"
                            | "mathscr"
                            | "boldsymbol"
                            | "bm"
                            | "operatorname"
                            | "text"
                            | "textrm"
                            | "textit"
                            | "textbf"
                            | "hat"
                            | "widehat"
                            | "tilde"
                            | "widetilde"
                            | "bar"
                            | "overline"
                            | "underline"
                            | "vec"
                            | "dot"
                            | "ddot"
                            | "varepsilon"
                            | "vartheta"
                            | "varkappa"
                            | "varpi"
                            | "varrho"
                            | "varsigma"
                            | "varphi"
                    )
                {
                    return false;
                }
                s = rest;
            }
            '{' | '}' => {}
            c if c.is_ascii_alphabetic() => letters.push(c.to_ascii_lowercase()),
            c if c.is_ascii_digit()
                || c.is_whitespace()
                || "αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ_^-+*/().,'".contains(c) =>
            {
                letters.push(' ')
            }
            _ => return false,
        }
    }
    !letters
        .split_whitespace()
        .any(|w| matches!(w, "no" | "not" | "never"))
}

fn notation_body<'a>(name: &str, after_name: &'a str) -> Option<&'a str> {
    if super::math_rel::known_control(name)
        || bibliography(name)
        || changes_meaning(name)
        || theorem_env(name)
        || matches!(
            name,
            "begin"
                | "end"
                | "label"
                | "section"
                | "subsection"
                | "subsubsection"
                | "ref"
                | "eqref"
                | "autoref"
                | "Autoref"
                | "cref"
                | "Cref"
                | "pageref"
                | "cpageref"
                | "Cpageref"
                | "no"
                | "never"
                | "proof"
                | "assumption"
                | "definition"
                | "remark"
                | "example"
        )
    {
        return None;
    }
    // A parameter count or default between the name and body is unsupported.
    let body = after_name
        .trim_start()
        .strip_prefix('}')
        .and_then(|s| s.trim_start().strip_prefix('{'))?;
    let mut depth = 0;
    for (i, c) in body.char_indices().take(129) {
        match c {
            '{' => depth += 1,
            '}' if depth == 0 => return safe_notation(&body[..i]).then_some(&body[..i]),
            '}' => depth -= 1,
            _ => {}
        }
    }
    None
}

const BEGIN: &str = r"\begin{document}";
const MAX_PREAMBLE: usize = 16_384;

// Record safe names without substituting bytes, so source spans and explicit
// requires directives retain their offsets. No TeX execution or include I/O.
fn tex_body(
    text: &mut String,
    directives: &mut [(usize, bool, String)],
    notation: Option<&mut Notation>,
) {
    let Some((pre, raw)) = text.split_once(BEGIN) else {
        return;
    };
    let offset = pre.len() + BEGIN.len();
    let body = raw
        .trim_end()
        .strip_suffix(r"\end{document}")
        .unwrap_or(raw);
    if directives
        .iter()
        .any(|(pos, _, _)| *pos < offset || *pos > offset + body.len())
    {
        return;
    }
    for (pos, _, _) in directives {
        *pos -= offset;
    }
    if let Some(notation) = notation
        .filter(|_| pre.len() <= MAX_PREAMBLE && !raw.contains(BEGIN) && !text.contains("^^"))
    {
        let dynamic = body
            .split('\\')
            .skip(1)
            .any(|s| changes_meaning(control(s).0));
        if !declarations(pre, true, notation) || dynamic {
            notation.values_mut().for_each(|v| *v = None);
        }
    }
    *text = body.into();
}

// Scan every declaration, including unsafe ones. Later definitions can only
// revoke trust. A malformed or dynamic component poisons the entire project.
fn declarations(pre: &str, preamble: bool, notation: &mut Notation) -> bool {
    let mut untrusted = pre.contains("^^");
    let mut depth = 0usize;
    let mut tail = pre;
    while let Some(c) = tail.chars().next() {
        tail = &tail[c.len_utf8()..];
        match c {
            '{' => depth += 1,
            '}' if depth == 0 => untrusted = true,
            '}' => depth -= 1,
            '\\' => {
                let (word, rest) = control(tail);
                tail = rest;
                if word.is_empty() {
                    if let Some(next) = tail.chars().next() {
                        tail = &tail[next.len_utf8()..];
                    }
                    continue;
                }
                if matches!(
                    word,
                    "expandafter" | "scantokens" | "endinput" | "makeatletter"
                ) || (preamble && depth == 0 && word.starts_with("if") && word != "iff")
                {
                    untrusted = true;
                }
                if !changes_meaning(word) {
                    continue;
                }
                if matches!(word, "input" | "include" | "catcode" | "csname") {
                    untrusted = true;
                    continue;
                }
                let arg = rest.strip_prefix('*').unwrap_or(rest).trim_start();
                let braced = arg.strip_prefix('{').map(str::trim_start);
                let Some(name_arg) = braced.unwrap_or(arg).strip_prefix('\\') else {
                    untrusted = true;
                    continue;
                };
                let (name, rest) = control(name_arg);
                if name.is_empty() || name.len() > 32 {
                    continue;
                }
                let decl = if preamble
                    && depth == 0
                    && braced.is_some()
                    && matches!(word, "newcommand" | "DeclareMathOperator")
                {
                    notation_body(name, rest).map(|body| {
                        let star = if tail.starts_with('*') { "*" } else { "" };
                        format!(r"\{word}{star}{{{body}}}")
                    })
                } else {
                    None
                };
                notation
                    .entry(name.to_owned())
                    .and_modify(|v| *v = None)
                    .or_insert(decl);
            }
            _ => {}
        }
    }
    !untrusted && depth == 0
}

#[derive(Default)]
struct Project {
    members: BTreeSet<String>,
    notation: Notation,
}

// A doubled backslash is a line break, not the start of a control word.
fn controls(mut text: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || loop {
        let (_, tail) = text.split_once('\\')?;
        let (word, rest) = control(tail);
        if !word.is_empty() {
            text = rest;
            return Some(word);
        }
        text = &rest[rest.chars().next()?.len_utf8()..];
    })
}

fn has_import(s: &str) -> bool {
    controls(s).any(|w| matches!(w, "input" | "include" | "includeonly"))
}

fn import_id(arg: &str, ext: &str) -> Option<String> {
    if !key(arg)
        || arg.contains([':', '\\'])
        || arg.rsplit('/').enumerate().any(|(i, part)| {
            part.is_empty() || babelea_core::skip_repository_entry(part.as_ref(), i != 0)
        })
    {
        return None;
    }
    let mut id = arg.to_owned();
    if !id.ends_with(ext) {
        id.push_str(ext);
    }
    Some(id)
}

// Import names are keys in the caller's bounded, already enumerated input.
// No TeX command can cause another file to be opened.
fn project_plan(inputs: &BTreeMap<String, String>) -> Option<Project> {
    let mut drivers = inputs.iter().filter_map(|(id, source)| {
        if !id.to_ascii_lowercase().ends_with(".tex") || !source.contains(BEGIN) {
            return None;
        }
        let (text, _) = tex_source(source, true);
        text.contains(BEGIN).then_some((id, text))
    });
    let (root, text) = drivers.next()?;
    let (pre, body) = text.split_once(BEGIN)?;
    if drivers.next().is_some()
        || root.contains(['/', '\\'])
        || pre.len() > MAX_PREAMBLE
        || body.contains(BEGIN)
    {
        return None;
    }
    if let Some((_, trailing)) = body.split_once(r"\end{document}") {
        if !trailing.trim().is_empty() {
            return None;
        }
    }
    let mut project = Project::default();
    project.members.insert(root.clone());
    let mut seen = project.members.clone();
    let mut trusted = true;
    let has_styles = inputs.keys().any(|id| id.ends_with(".sty"));
    for (preamble, source) in [(true, pre), (false, body)] {
        let mut local = String::new();
        let mut depth = 0usize;
        for line in source.lines() {
            let t = line.trim();
            let id = if has_import(t) {
                let (word, arg, end) = command(t)?;
                if depth != 0
                    || !matches!(word, "input" | "include")
                    || end != t.len()
                    || t[1 + word.len()..].starts_with('*')
                {
                    return None;
                }
                import_id(arg, ".tex")?
            } else if let Some(rest) = t
                .strip_prefix(r"\usepackage")
                .or_else(|| t.strip_prefix(r"\RequirePackage"))
            {
                trusted &= depth == 0;
                let rest = rest.trim_start();
                let options = rest.starts_with('[');
                let args = if options {
                    rest[note(rest)?..].trim_start()
                } else {
                    rest
                };
                let Some(list) = args.strip_prefix('{').and_then(|s| s.strip_suffix('}')) else {
                    trusted = false;
                    continue;
                };
                let mut style = None;
                for package in list.split(',') {
                    let Some(id) = import_id(package.trim(), ".sty") else {
                        trusted = false;
                        continue;
                    };
                    if inputs.contains_key(&id) {
                        trusted &= preamble && !options && !list.contains(',');
                        style = Some(id);
                    }
                }
                let Some(id) = style else { continue };
                id
            } else {
                // A literal line inside a macro body is not a direct import.
                let mut chars = line.chars();
                while let Some(c) = chars.next() {
                    match c {
                        '\\' => {
                            chars.next();
                        }
                        '{' => depth += 1,
                        '}' => depth = depth.checked_sub(1)?,
                        _ => {}
                    }
                }
                local.push_str(line);
                local.push('\n');
                continue;
            };
            if !seen.insert(id.clone()) {
                return None;
            }
            let content = tex_source(inputs.get(&id)?, true).0;
            if content.contains(BEGIN)
                || has_import(&content)
                || (preamble && content.len() > MAX_PREAMBLE)
            {
                return None;
            }
            if !preamble && id.ends_with(".tex") {
                project.members.insert(id);
            }
            // Indirect package loading cannot authorize project-wide notation.
            if has_styles
                && controls(&content).any(|w| matches!(w, "usepackage" | "RequirePackage"))
            {
                trusted = false;
            }
            trusted &= declarations(&content, preamble, &mut project.notation);
        }
        if depth != 0 {
            return None;
        }
        if has_styles && controls(&local).any(|w| matches!(w, "usepackage" | "RequirePackage")) {
            trusted = false;
        }
        trusted &= declarations(&local, preamble, &mut project.notation);
    }
    if seen.len() < 2 {
        return None;
    }
    // A redefined built-in inside a notation body (e.g. \mathbb) is unsafe too.
    let shadowed: Vec<_> = project
        .notation
        .iter()
        .filter(|(_, decl)| {
            decl.as_ref()
                .is_some_and(|s| controls(s).any(|word| project.notation.contains_key(word)))
        })
        .map(|(name, _)| name.clone())
        .collect();
    for name in shadowed {
        project.notation.insert(name, None);
    }
    if !trusted {
        project.notation.values_mut().for_each(|v| *v = None);
    }
    Some(project)
}

pub(super) fn project_docs(inputs: BTreeMap<String, String>) -> Result<Vec<ResearchDocIR>, String> {
    // storage::files filters the directory before constructing this map.
    // Explicit single-file imports must not be filtered by document ID.
    let project = project_plan(&inputs).unwrap_or_default();
    let mut labels = Labels::default();
    let mut pending = Vec::new();
    let mut docs = Vec::new();
    let (mut count, mut edges, mut refs) = (0, 0, 0);
    let lean = inputs
        .iter()
        .filter(|(id, _)| id.to_ascii_lowercase().ends_with(".lean"))
        .map(|(id, src)| (id.as_str(), src.as_str()))
        .collect::<Vec<_>>();
    for doc in super::lean::project(&lean)? {
        count += doc.occurrences.len();
        edges += doc.edges.len();
        check_graph(&doc.doc_id, count, edges)?;
        docs.push(doc);
    }
    for (id, source) in inputs {
        if id.to_ascii_lowercase().ends_with(".sty") || id.to_ascii_lowercase().ends_with(".lean") {
            continue;
        }
        let doc = if project.members.contains(&id) {
            let (doc, adapter) = ResearchDocIR::scan(&id, &source, Some(&project.notation))?;
            for (key, binding) in adapter.labels.bindings {
                labels.bind(key, binding.targets, binding.formal);
            }
            labels.informal.extend(adapter.labels.informal);
            refs += adapter.refs.len();
            pending.push((docs.len(), adapter.refs));
            doc
        } else {
            ResearchDocIR::parse(&id, &source)?
        };
        count += doc.occurrences.len();
        edges += doc.edges.len();
        check_graph(&doc.doc_id, count, edges + refs)?;
        docs.push(doc);
    }
    for (i, refs) in pending {
        edges -= docs[i].edges.len();
        labels.resolve(&mut docs[i], refs)?;
        edges += docs[i].edges.len();
        check_graph(&docs[i].doc_id, count, edges)?;
    }
    Ok(docs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_unterminated_statement_checks_import_limits() {
        let mut doc = ResearchDocIR::parse("last.md", "Final statement").unwrap();
        doc.occurrences.resize(250_000, doc.occurrences[0].clone());
        let err = Adapter::default().scan(&mut doc, vec![]).unwrap_err();
        assert_eq!(
            err,
            "research import limit exceeded: occurrences observed=250001 max=250000 doc_id=last.md"
        );
        check_graph("last.md", 250_000, 1_000_000).unwrap();
        assert_eq!(check_graph("last.md", 1, 1_000_001).unwrap_err(),
            "research import limit exceeded: dependencies observed=1000001 max=1000000 doc_id=last.md");
    }
}
