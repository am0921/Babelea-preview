//! Ordered real scalars only. Numeric literals are ordered exactly, variables are dense reals.
//! id is a source occurrence. Deletion minimization operates on groups of rows with that id.
use super::{
    array, closed, field, id, ids,
    ir::{DependencyKind as D, OccurrenceRole as Role},
    ledger::Binding,
    math_rel::{extract_relations, subscripts, symbol, MathRelOp as M},
    num, string, ResearchView, J,
};
use crate::serve::obj;
use std::collections::{BTreeMap, BTreeSet};
#[derive(Copy, Clone, Debug, PartialEq, Eq, Ord, PartialOrd)]
pub enum Op {
    Lt,
    Le,
    Eq,
    Ne,
}
use Op::*;
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Term {
    N(i128),
    X(usize),
}
use Term::*;
#[derive(Copy, Clone, Debug)]
pub struct Row(pub u64, pub Term, pub Op, pub Term);
pub fn decimal(s: &str) -> Option<Term> {
    let (sign, body) = match s.strip_prefix(['-', '−']) {
        Some(body) => (-1, body),
        None => (1, s),
    };
    let (w, f) = body.split_once('.').unwrap_or((body, ""));
    if w.is_empty()
        || w.len() > 18
        || f.len() > 12
        || body.ends_with('.')
        || !w.bytes().chain(f.bytes()).all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let scaled = format!("{w}{f:0<12}").parse::<i128>().ok()?;
    Some(N(sign * scaled))
}
// Kosaraju SCC on <=. Every component must be equal. A strict or != pair
// in one component is impossible. Otherwise distinct topological ranks suffice.
fn consistent(rows: &[Row]) -> bool {
    let terms: BTreeSet<_> = rows.iter().flat_map(|r| [r.1, r.3]).collect();
    let ids: BTreeMap<_, _> = terms.into_iter().enumerate().map(|(i, t)| (t, i)).collect();
    let n = ids.len();
    let mut out = vec![vec![]; n];
    let mut rev = out.clone();
    let mut sep = vec![];
    let mut edge = |a: usize, b: usize| {
        out[a].push(b);
        rev[b].push(a)
    };
    for i in 1..ids.keys().take_while(|t| matches!(t, N(_))).count() {
        edge(i - 1, i);
        sep.push((i - 1, i))
    }
    for &Row(_, a, op, b) in rows {
        let (i, j) = (ids[&a], ids[&b]);
        if op != Ne {
            edge(i, j)
        }
        if op == Eq {
            edge(j, i)
        }
        if matches!(op, Lt | Ne) {
            sep.push((i, j))
        }
    }
    let mut seen = vec![false; n];
    let mut order = vec![];
    let mut stack = vec![];
    for i in 0..n {
        if seen[i] {
            continue;
        }
        stack.push((i, false));
        while let Some((x, exit)) = stack.pop() {
            if exit {
                order.push(x);
                continue;
            }
            if std::mem::replace(&mut seen[x], true) {
                continue;
            }
            stack.push((x, true));
            stack.extend(out[x].iter().map(|&v| (v, false)));
        }
    }
    let mut color = vec![n; n];
    let mut q = vec![];
    for &root in order.iter().rev() {
        if color[root] != n {
            continue;
        }
        q.push(root);
        while let Some(x) = q.pop() {
            if color[x] == n {
                color[x] = root;
                q.extend(&rev[x])
            }
        }
    }
    sep.iter().all(|&(i, j)| color[i] != color[j])
}
pub fn core(rows: &[Row]) -> Vec<u64> {
    if consistent(rows) {
        return vec![];
    }
    let mut active = rows.to_vec();
    for id in rows.iter().map(|r| r.0).collect::<BTreeSet<_>>() {
        let trial: Vec<_> = active.iter().copied().filter(|r| r.0 != id).collect();
        if !consistent(&trial) {
            active = trial
        }
    }
    active
        .iter()
        .map(|r| r.0)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Symbol(u64, String);
impl Symbol {
    fn parse(v: &J, closure: &BTreeSet<u64>) -> Result<Self, String> {
        closed(v, &["binder_occ", "symbol"])?;
        let binder = id(field(v, "binder_occ")?)?;
        let s = normalize(string(v, "symbol")?);
        if !closure.contains(&binder) || !valid_symbol(&s) {
            return Err("foreign or invalid symbol binding".into());
        }
        Ok(Self(binder, s))
    }
    fn json(&self) -> J {
        obj(vec![
            ("binder_occ", num(self.0)),
            ("symbol", J::Str(self.1.clone())),
        ])
    }
}
fn valid_symbol(s: &str) -> bool {
    s.len() <= 64
        && s.starts_with(char::is_alphabetic)
        && s.chars().all(|c| c.is_alphanumeric() || c == '_')
}
// Match the relation lexer for every operand, including interval bounds and
// explicit binder names. Greek names and simple indices are separate tokens.
fn normalize(s: &str) -> String {
    let s = subscripts(s.trim());
    if let Some(unsigned) = s.strip_prefix('−') {
        format!("-{unsigned}")
    } else if let Some((base, index)) = s.split_once('_') {
        format!("{}_{}", symbol(base), symbol(index))
    } else {
        symbol(&s)
    }
}
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Scalar {
    Literal(String),
    Variable(Symbol),
}
impl Scalar {
    fn parse(v: &J, closure: &BTreeSet<u64>) -> Result<Self, String> {
        if let Some(symbol) = v.get("symbol") {
            closed(v, &["symbol"])?;
            Ok(Self::Variable(Symbol::parse(symbol, closure)?))
        } else {
            closed(v, &["decimal"])?;
            let s = string(v, "decimal")?;
            decimal(s).ok_or("invalid exact decimal")?;
            Ok(Self::Literal(s.into()))
        }
    }
    fn json(&self) -> J {
        match self {
            Self::Literal(s) => obj(vec![("decimal", J::Str(s.clone()))]),
            Self::Variable(s) => obj(vec![("symbol", s.json())]),
        }
    }
}
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Atom(u64, Scalar, Op, Scalar);
impl Atom {
    fn json(&self) -> J {
        let op = match self.2 {
            Lt => "lt",
            Le => "le",
            Eq => "eq",
            Ne => "ne",
        };
        obj(vec![
            ("occ_id", num(self.0)),
            ("lhs", self.1.json()),
            ("op", J::Str(op.into())),
            ("rhs", self.3.json()),
        ])
    }
}

// The lead and every gap must be affirmative. A subject phrase may
// contribute a separate obligation even when its math is decidable.
fn affirmative(lead: &str) -> Option<bool> {
    let numbered = |s: &str| {
        let s = s.strip_suffix(':').unwrap_or(s);
        let digits = s
            .strip_prefix("(a")
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(s);
        !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
    };
    if matches!(
        lead,
        "" | "assume"
            | "assume that"
            | "suppose"
            | "suppose that"
            | "we assume"
            | "we assume that"
            | "let"
            | "for"
            | "given"
            | "where"
            | "case"
            | "case:"
            | "assumption"
            | "assumption:"
    ) || lead.starts_with("(a") && numbered(lead)
        || ["assumption ", "case "]
            .iter()
            .any(|p| lead.strip_prefix(p).is_some_and(numbered))
    {
        return Some(false);
    }
    let subject = [
        "assume ",
        "suppose ",
        "we assume ",
        "let ",
        "for ",
        "given ",
    ]
    .iter()
    .find_map(|p| lead.strip_prefix(p))?;
    let subject = [
        " with",
        " satisfies",
        " satisfy",
        " satisfying",
        " such that",
    ]
    .iter()
    .find_map(|s| subject.strip_suffix(s))
    .unwrap_or(subject);
    if !(1..=6).contains(&subject.split_whitespace().count()) {
        return None;
    }
    // Do not read a clause, negated condition or counterexample as a positive
    // subject. Match negation verbs exactly so "non-negative" remains valid.
    const EXCLUDED: &str = "not no never neither nor or either unless without only if \
        whether when most least one two three any some may might could would can cannot should \
        possibly perhaps zero none exactly that is are be was were we of to from against than \
        other outside beyond unlike negation negations negate negates negated lack lacks lacking \
        untrue wrong unlikely doubtful deny denies denied omit omits omitted drop drops dropped";
    const EXCLUDED_STEMS: &[&str] = &[
        "fail",
        "violat",
        "contradict",
        "counterexample",
        "except",
        "exist",
        "nonexist",
        "fals",
        "invalid",
        "impossib",
        "inconsisten",
        "incompatib",
        "refut",
        "reject",
        "exclud",
        "absen",
    ];
    for word in subject.split([' ', '-']) {
        if word.is_empty()
            || !word.bytes().all(|c| c.is_ascii_alphabetic())
            || EXCLUDED.split_whitespace().any(|bad| bad == word)
            || EXCLUDED_STEMS.iter().any(|stem| word.starts_with(stem))
        {
            return None;
        }
    }
    Some(true)
}

fn inline_start(s: &str) -> Option<usize> {
    s.char_indices()
        .find_map(|(i, c)| (c == '$' || s[i..].starts_with(r"\(")).then_some(i))
}

// The additional introductory words alone are ambiguous in ordinary prose.
// Recognize them as guards only with a complete inline condition.
pub(super) fn inline_guard(text: &str) -> bool {
    conjunction(0, text).is_ok()
}

fn conjunction(id: u64, text: &str) -> Result<(Vec<Atom>, bool), &'static str> {
    let text = text.trim();
    let text = text.strip_suffix('.').unwrap_or(text);
    let start = inline_start(text).ok_or("parse")?;
    let lead = text[..start]
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    let qualified = affirmative(&lead).ok_or("lead")?;
    let prepositional = matches!(lead.split(' ').next(), Some("for" | "given"));
    let mut bare_comma = false;
    let mut rest = &text[start..];
    let mut rows = vec![];
    loop {
        let (after, close) = if let Some(t) = rest.strip_prefix('$') {
            (t, "$")
        } else {
            (rest.strip_prefix(r"\(").ok_or("parse")?, r"\)")
        };
        let (body, tail) = after.split_once(close).ok_or("parse")?;
        rows.extend(formula(id, body.trim(), true)?);
        match tail.trim() {
            // A main verb can complete an implication instead of a list of guards.
            "holds" if bare_comma => return Err("trailing"),
            "holds" | "hold" if prepositional => return Err("trailing"),
            "" | "holds" | "hold" => return Ok((rows, qualified)),
            _ => {}
        }
        let next = inline_start(tail).ok_or("trailing")?;
        match tail[..next].trim() {
            "and" | ", and" | "; and" => {}
            "," if !prepositional => bare_comma = true,
            ";" if !prepositional => {}
            _ => return Err("connector"),
        }
        rest = &tail[next..];
    }
}

// Lexical matches inside prose are insufficient. Consume the entire guard,
// including interval delimiters, with the same operator vocabulary as the IR.
fn extract(id: u64, text: &str) -> Result<Vec<Atom>, &'static str> {
    let text = text.trim();
    let text = text.strip_suffix('.').unwrap_or(text);
    let body = [
        "Assume ",
        "Suppose ",
        "We assume ",
        "Case ",
        "Case: ",
        "Assumption: ",
    ]
    .iter()
    .find_map(|p| text.strip_prefix(p))
    .unwrap_or(text)
    .trim();
    let body = body
        .strip_prefix('$')
        .and_then(|t| t.strip_suffix('$'))
        .unwrap_or(body)
        .trim();
    formula(id, body, false)
}

fn formula(id: u64, body: &str, chain: bool) -> Result<Vec<Atom>, &'static str> {
    if body.split_whitespace().any(|w| {
        matches!(
            w,
            "integer" | "integers" | "complex" | "binary" | "boolean" | "ℤ" | "ℂ" | "ℕ"
        )
    }) {
        return Err("domain");
    }
    let scalar = |s: String| {
        if decimal(&s).is_some() {
            Ok(Scalar::Literal(s))
        } else if valid_symbol(&s)
            && !matches!(
                s.as_str(),
                "not" | "or" | "and" | "ℤ" | "ℂ" | "ℕ" | "ℚ" | "ℝ"
            )
            && s.split_once('_')
                .is_none_or(|(_, sub)| !sub.is_empty() && !sub.contains('_'))
        {
            Ok(Scalar::Variable(Symbol(id, s)))
        } else {
            Err("parse")
        }
    };
    if let Some((x, range)) = [" in ", "∈", r"\in"]
        .iter()
        .find_map(|op| body.split_once(op))
    {
        let range = range.trim();
        let (l, r) = range
            .strip_prefix(['[', '('])
            .and_then(|t| t.strip_suffix([']', ')']))
            .and_then(|t| t.split_once(','))
            .ok_or("domain")?;
        let x = scalar(normalize(x))?;
        if !matches!(x, Scalar::Variable(_)) {
            return Err("binding");
        }
        return Ok(vec![
            Atom(
                id,
                scalar(normalize(l))?,
                if range.starts_with('[') { Le } else { Lt },
                x.clone(),
            ),
            Atom(
                id,
                x,
                if range.ends_with(']') { Le } else { Lt },
                scalar(normalize(r))?,
            ),
        ]);
    }
    // Consume complete operands between operators. Use the relation
    // lexer’s operator vocabulary and reverse descending comparisons.
    let mut sides = vec![];
    let mut signs = vec![];
    let mut start = 0;
    for (i, _) in body.char_indices() {
        if i < start {
            continue;
        }
        let tail = &body[i..];
        let Some(sign) = [
            "<=", ">=", "!=", "==", "≤", "≥", "≠", r"\leq", r"\geq", r"\neq", r"\le", r"\ge",
            r"\lt", r"\gt", r"\ne", "<", ">", "=",
        ]
        .into_iter()
        .find(|sign| tail.starts_with(sign)) else {
            continue;
        };
        let end = i + sign.len();
        if sign.starts_with('\\') && body[end..].starts_with(|c: char| c.is_ascii_alphabetic()) {
            return Err("parse");
        }
        let (kind, reverse) = super::math_rel::operator(sign).ok_or("parse")?;
        let op = match kind {
            M::Lt => Lt,
            M::Le => Le,
            M::Eq => Eq,
            M::Ne => Ne,
            _ => return Err("domain"),
        };
        if let Some(&(first, dir)) = signs.first() {
            if !chain || dir != reverse || matches!(first, Eq | Ne) || matches!(op, Eq | Ne) {
                return Err("chain");
            }
        }
        sides.push(scalar(normalize(&body[start..i]))?);
        signs.push((op, reverse));
        start = end;
    }
    if signs.is_empty() {
        return Err("parse");
    }
    sides.push(scalar(normalize(&body[start..]))?);
    let mut rows = vec![];
    for (pair, (op, reverse)) in sides.windows(2).zip(signs) {
        let (a, b) = if reverse { (1, 0) } else { (0, 1) };
        rows.push(Atom(id, pair[a].clone(), op, pair[b].clone()));
    }
    Ok(rows)
}
impl ResearchView<'_> {
    fn mandatory(&self, roots: &BTreeSet<u64>) -> Result<Vec<u64>, String> {
        let mut stack: Vec<_> = roots.iter().map(|&n| (n, false)).collect();
        let mut ordered = vec![];
        let mut seen = BTreeSet::new();
        let mut path = BTreeSet::new();
        while let Some((n, exit)) = stack.pop() {
            if exit {
                path.remove(&n);
                ordered.push(n);
                continue;
            }
            if path.contains(&n) {
                return Err("cyclic mandatory dependency".into());
            }
            if !seen.insert(n) {
                continue;
            }
            if seen.len() > 512 {
                return Err("closure exceeds 512 occurrences".into());
            }
            self.index.lookup(n).ok_or("unknown occurrence")?;
            path.insert(n);
            stack.push((n, true));
            for e in self.index.dependencies(n) {
                if matches!(e.kind, D::Requires | D::CaseOf) {
                    stack.push((e.to_occ, false))
                }
            }
        }
        Ok(ordered)
    }
    pub fn compose(&self, request: &J) -> Result<J, String> {
        closed(request, &["roots", "aliases", "confirmed_atoms", "scopes"])?;
        let input = array(request, "roots", 32)?;
        let roots: BTreeSet<_> = input.iter().map(id).collect::<Result<_, _>>()?;
        if roots.len() < 2 || roots.len() != input.len() {
            return Err("expected 2..=32 distinct roots".into());
        }
        let ordered = self.mandatory(&roots)?;
        let closure = ordered.iter().copied().collect::<BTreeSet<_>>();
        let mut open = BTreeSet::new();
        let mut unsupported = BTreeSet::new();
        let mut atoms = BTreeSet::new();
        let mut invalid = BTreeSet::new();
        // An earlier standing assumption can bind the same name in a
        // dependent guard. A matching spelling elsewhere never joins papers.
        let mut bindings = BTreeMap::<Symbol, Symbol>::new();
        for &n in &ordered {
            let (doc, o) = self.index.lookup(n).unwrap();
            let guard = matches!(o.role, Role::StandingAssumption | Role::CaseClause);
            if (guard || !roots.contains(&n)) && !self.premise(n) {
                open.insert(n);
            }
            if self.dead(n) || o.uncertainty_flags != 0 || o.is_local() {
                invalid.insert(n);
                unsupported.insert((
                    n,
                    if self.dead(n) {
                        "tombstoned"
                    } else {
                        "uncertain"
                    },
                ));
                open.insert(n);
                continue;
            }
            for e in self.index.dependencies(n) {
                if !matches!(e.kind, D::Requires | D::CaseOf | D::ProofLocal) {
                    unsupported.insert((n, "edge"));
                }
            }
            let text = doc.text(o);
            let extracted = if guard && inline_start(&text).is_some() {
                conjunction(n, &text)
            } else {
                extract(n, &text).map(|rows| (rows, false))
            };
            let rows = match extracted {
                Ok((a, qualified)) => {
                    if qualified {
                        unsupported.insert((n, "prose_qualifier"));
                        open.insert(n);
                    }
                    a
                }
                Err(reason) => {
                    if guard
                        || !roots.contains(&n)
                        || !extract_relations(&text).is_empty()
                        || super::ir::inline_condition(&text).is_some()
                    {
                        unsupported.insert((n, reason));
                        open.insert(n);
                    }
                    continue;
                }
            };
            for mut atom in rows {
                for side in [&mut atom.1, &mut atom.3] {
                    if let Scalar::Variable(sym) = side {
                        let mut candidates = BTreeSet::new();
                        for e in self.index.dependencies(n) {
                            if e.kind != D::Requires {
                                continue;
                            }
                            let (parent, po) = self.index.lookup(e.to_occ).unwrap();
                            if parent.doc_id == doc.doc_id && po.role == Role::StandingAssumption {
                                if let Some(b) = bindings.get(&Symbol(e.to_occ, sym.1.clone())) {
                                    candidates.insert(b.clone());
                                }
                            }
                        }
                        if candidates.len() > 1 {
                            invalid.insert(n);
                            unsupported.insert((n, "binding"));
                            open.insert(n);
                        }
                        let binder = candidates.pop_first().unwrap_or_else(|| sym.clone());
                        bindings.insert(sym.clone(), binder.clone());
                        *sym = binder;
                    }
                }
                atoms.insert(atom);
            }
        }
        let source = |v: &J| -> Result<u64, String> {
            let k = id(field(v, "occ_id")?)?;
            if closure.contains(&k) {
                Ok(k)
            } else {
                Err("foreign source occurrence".into())
            }
        };
        for v in array(request, "confirmed_atoms", 2048)? {
            closed(v, &["occ_id", "lhs", "rhs", "op"])?;
            let n = source(v)?;
            let op = match string(v, "op")? {
                "lt" => Lt,
                "le" => Le,
                "eq" => Eq,
                "ne" => Ne,
                _ => return Err("invalid atom operator".into()),
            };
            let mut atom = Atom(
                n,
                Scalar::parse(field(v, "lhs")?, &closure)?,
                op,
                Scalar::parse(field(v, "rhs")?, &closure)?,
            );
            for side in [&mut atom.1, &mut atom.3] {
                if let Scalar::Variable(sym) = side {
                    if let Some(b) = bindings.get(sym) {
                        *sym = b.clone()
                    }
                }
            }
            atoms.insert(atom);
        }
        atoms.retain(|atom| {
            if invalid.contains(&atom.0) {
                return false;
            }
            if [&atom.1, &atom.3]
                .iter()
                .any(|s| matches!(s,Scalar::Variable(b) if invalid.contains(&b.0)))
            {
                unsupported.insert((atom.0, "binding"));
                open.insert(atom.0);
                return false;
            }
            true
        });
        let symbols: BTreeSet<_> = atoms
            .iter()
            .flat_map(|a| [&a.1, &a.3])
            .filter_map(|s| match s {
                Scalar::Variable(b) => Some(b.clone()),
                _ => None,
            })
            .collect();
        let mut vars = BTreeMap::new();
        for (i, group) in array(request, "aliases", 512)?.iter().enumerate() {
            let members = group
                .as_arr()
                .filter(|a| (2..=512).contains(&a.len()))
                .ok_or("invalid alias group")?;
            for value in members {
                let sym = Symbol::parse(value, &closure)?;
                let sym = bindings.get(&sym).unwrap_or(&sym);
                if !symbols.contains(sym) || vars.insert(sym.clone(), X(i)).is_some() {
                    return Err("unknown or overlapping alias".into());
                }
            }
        }
        let mut unmapped = vec![];
        for s in symbols {
            if !vars.contains_key(&s) {
                unmapped.push(s.json());
                vars.insert(s, X(vars.len()));
            }
        }
        let term = |s: &Scalar| match s {
            Scalar::Literal(s) => decimal(s).unwrap(),
            Scalar::Variable(b) => vars[b],
        };
        let mut rows = atoms
            .iter()
            .map(|a| Row(a.0, term(&a.1), a.2, term(&a.3)))
            .collect::<Vec<_>>();
        let mut scopes = BTreeSet::new();
        for v in array(request, "scopes", 512)? {
            closed(v, &["occ_id", "binding"])?;
            let n = source(v)?;
            let b = Binding::parse(field(v, "binding")?)?;
            if !invalid.contains(&n) {
                scopes.insert((n, b));
            }
        }
        // Categories live in distinct variables. Only equality within one
        // (slot, dimension) can constrain these variables.
        let mut slots = BTreeMap::new();
        let mut values = BTreeMap::new();
        for (n, b) in &scopes {
            let var = X(vars.len() + slots.len());
            let val = N(values.len() as i128);
            rows.push(Row(
                *n,
                *slots.entry((&b.slot, &b.dimension)).or_insert(var),
                Eq,
                *values.entry(&b.value).or_insert(val),
            ));
        }
        if rows.iter().map(|r| r.0).collect::<BTreeSet<_>>().len() > 128 {
            return Err("more than 128 constraint source groups".into());
        }
        let core = core(&rows);
        let status = if !core.is_empty() {
            "unsat"
        } else if !unsupported.is_empty() || rows.is_empty() {
            "unknown"
        } else {
            "sat_fragment"
        };
        Ok(obj(vec![
            ("snapshot", self.snapshot()),
            ("status", J::Str(status.into())),
            ("closure", ids(closure)),
            ("core_occ_ids", ids(core)),
            ("open_occ_ids", ids(open)),
            (
                "unsupported",
                J::Arr(
                    unsupported
                        .into_iter()
                        .map(|(n, r)| obj(vec![("occ_id", num(n)), ("reason", J::Str(r.into()))]))
                        .collect(),
                ),
            ),
            (
                "active_atoms",
                J::Arr(atoms.iter().map(Atom::json).collect()),
            ),
            (
                "active_scopes",
                J::Arr(
                    scopes
                        .into_iter()
                        .map(|(n, b)| obj(vec![("occ_id", num(n)), ("binding", b.json())]))
                        .collect(),
                ),
            ),
            ("unmapped", J::Arr(unmapped)),
        ]))
    }
}
