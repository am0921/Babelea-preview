//! Structural adapter. Spans are half-open UTF-8 byte ranges in the
//! extracted document, including any original line breaks within a claim.
use super::short_hash;
use crate::atomize::{find_inline_math_end_on_line, is_non_terminal_period};
use crate::crypto::hash256;
use crate::ingest::html_clean::extract_clean_body_from_html;
use std::borrow::Cow;
use std::collections::HashMap;
use std::rc::Rc;

pub const OCR_AMBIGUOUS: u16 = 1;
pub const UNRESOLVED_REF: u16 = 2;
pub const PROOF_LOCAL: u16 = 4;
pub const TRUNCATED_SPAN: u16 = 8;
pub const MACRO_UNEXPANDED: u16 = 16;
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
        "theorem" | "lemma" | "proposition" | "corollary" | "claim"
    )
}
fn mandatory_ref(prefix: &str) -> bool {
    let mut words = prefix
        .trim_end_matches([' ', '\t', '~', '\n'])
        .rsplit(|c: char| !c.is_alphabetic())
        .filter(|s| !s.is_empty());
    let mut verb = words.next().unwrap_or_default();
    if theorem_env(&verb.to_ascii_lowercase()) || verb.eq_ignore_ascii_case("assumption") {
        verb = words.next().unwrap_or_default()
    }
    matches!(
        verb.to_ascii_lowercase().as_str(),
        "requires" | "assuming" | "assume"
    ) && !words
        .next()
        .is_some_and(|w| matches!(w.to_ascii_lowercase().as_str(), "not" | "never" | "without"))
}
impl ResearchDocIR {
    pub fn parse(doc_id: &str, source: &str) -> Result<Self, String> {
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
            Cow::Owned(extract_clean_body_from_html(source))
        } else {
            Cow::Borrowed(source)
        };
        let (text, directives) = if tex || input.contains("babelea:requires") {
            tex_source(&input, tex)
        } else {
            (input.into_owned(), vec![])
        };
        if text.len() > u32::MAX as usize || doc_id.is_empty() {
            return Err("invalid document ID or extracted length".into());
        }
        let mut doc = Self {
            doc_id: doc_id.into(),
            source_sha256: hash256(source.as_bytes()),
            extracted_sha256: hash256(text.as_bytes()),
            extractor_id: if html {
                "html-body/1"
            } else if text != source {
                "tex-comments/1"
            } else {
                "utf8/1"
            }
            .into(),
            structure_version: STRUCTURE_VERSION,
            extracted: text,
            occurrences: vec![],
            edges: vec![],
        };
        Adapter::default().scan(&mut doc, directives)?;
        Ok(doc)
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
    assumptions: Vec<u64>,
    definitions: Vec<u64>,
    required_labels: Vec<Rc<str>>,
    case: Option<u64>,
    // Snapshot taken before entering the first branch at this depth.
    case_base: Option<(usize, usize, usize, Option<u64>)>,
    owner: Option<u64>,
    start: usize,
}
#[derive(Default)]
struct Adapter {
    scopes: Vec<Scope>,
    last_claim: Option<u64>,
    labels: HashMap<String, u64>,
    refs: Vec<(usize, Rc<str>, DependencyKind)>,
    table_header: Vec<Option<u64>>,
    pending_labels: Vec<String>,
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
    let role = if env == "definition"
        || starts(&[
            "definition ",
            "definition:",
            "define ",
            "we define ",
            "denote ",
            "we denote ",
        ]) {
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

impl Adapter {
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
    ) -> Option<u64> {
        use DependencyKind::*;
        use OccurrenceRole::*;
        let raw = &doc.extracted[start..end];
        let text = raw.trim();
        if text.is_empty() {
            return None;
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
        let frame = self.scopes.last_mut().unwrap();
        let (role, is_premise) = if proof.is_some() {
            occ.uncertainty_flags |= PROOF_LOCAL;
            (ProofStep, false)
        } else if cell {
            (TableCell, false)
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
                    .map(|label| (doc.occurrences.len(), label.clone(), Requires)),
            );
        }
        if text.contains('\u{fffd}') {
            occ.uncertainty_flags |= OCR_AMBIGUOUS
        }
        for (i, _) in text.match_indices('\\') {
            let cmd = &text[i..];
            let word = cmd[1..]
                .split(|c: char| !c.is_ascii_alphabetic())
                .next()
                .unwrap();
            match word {
                "ref" | "eqref" | "autoref" | "cref" | "cite" => {
                    if let Some((_, label, _)) = command(cmd) {
                        let kind = if word != "cite" && mandatory_ref(&text[..i]) {
                            Requires
                        } else {
                            RefersTo
                        };
                        let label = Rc::<str>::from(label);
                        if kind == Requires && theorem_env(&frame.env) {
                            frame.required_labels.push(label.clone());
                        }
                        self.refs.push((doc.occurrences.len(), label, kind))
                    } else {
                        occ.uncertainty_flags |= UNRESOLVED_REF
                    }
                }
                "label" => {
                    if let Some((_, label, _)) = command(cmd) {
                        self.pending_labels.push(label.into())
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
        for label in self.pending_labels.drain(..) {
            self.labels.insert(label, id);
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
            if is_premise {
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
        doc.occurrences.push(occ);
        Some(id)
    }

    fn table(&mut self, doc: &mut ResearchDocIR, start: usize, end: usize) {
        let line = &doc.extracted[start..end];
        if line.chars().all(|c| "| :-\t\r".contains(c)) {
            return;
        }
        let mut cells = vec![];
        let bars: Vec<_> = line.match_indices('|').map(|(k, _)| start + k).collect();
        for pair in bars.windows(2) {
            let cell = self.emit(doc, pair[0] + 1, pair[1], true);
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
    }
    fn scan(
        mut self,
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
            if doc.occurrences.len() > 250_000
                || doc.edges.len() + self.refs.len() > 1_000_000
                || self.scopes.len() > 128
            {
                return Err("research document exceeds structural limits".into());
            }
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
                    self.emit(doc, start, i, false);
                    if heading {
                        let name = doc.extracted[i + hashes..end].to_owned();
                        self.heading(doc, hashes, &name);
                        i = end;
                    } else if table {
                        self.table(doc, i, end);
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
                if let Some((word, arg, n)) = command(&doc.extracted[i..]) {
                    let level = match word {
                        "section" => 1,
                        "subsection" => 2,
                        "subsubsection" => 3,
                        _ => 0,
                    };
                    let env = arg.trim_end_matches('*');
                    let marker = matches!(word, "begin" | "end")
                        && (theorem_env(env)
                            || matches!(env, "proof" | "definition" | "assumption"));
                    if level > 0
                        || marker
                        || word == "label" && doc.extracted[start..i].trim().is_empty()
                    {
                        let key = word.to_owned();
                        let name = if marker { env } else { arg }.to_owned();
                        self.emit(doc, start, i, false);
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
                            self.labels.insert(name, id);
                        } else {
                            self.pending_labels.push(name)
                        }
                        i += n;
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
                        self.emit(doc, start, i, false);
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
                postfix_target = self.emit(doc, start, i, false);
                start = i;
            }
        }
        self.emit(doc, start, i, false);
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
            self.refs.push((i, label.into(), DependencyKind::Requires));
        }
        for (i, label, kind) in self.refs {
            let o = &mut doc.occurrences[i];
            if let Some(&target) = self
                .labels
                .get(label.as_ref())
                .filter(|&&id| id != o.occ_id)
            {
                doc.edges.push(DependencyEdge {
                    from_occ: o.occ_id,
                    to_occ: target,
                    kind,
                });
            } else {
                o.uncertainty_flags |= UNRESOLVED_REF
            }
        }
        Ok(())
    }
}
