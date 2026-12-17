//! Lexical Lean triage. This scan does not elaborate terms or verify proofs.
use super::ir::*;
use crate::crypto::hash256;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub(super) const EXTRACTOR: &str = "research-lean/1";

// Strings are opaque except for interpolated expressions. Bound recursive
// interpolation depth, and track ordinary comment/brace nesting iteratively.
fn scan<'a>(mut s: &'a str, out: &mut Vec<&'a str>, depth: usize) -> Result<&'a str, &'static str> {
    if depth > 64 {
        return Err("interpolation nesting limit");
    }
    let mut braces = 0usize;
    let mut comments = 0usize;
    while let Some(c) = s.chars().next() {
        if s.starts_with("/-") {
            comments += 1;
            s = &s[2..];
            continue;
        }
        if comments > 0 {
            if s.starts_with("-/") {
                comments -= 1;
                s = &s[2..]
            } else {
                if c == '\n' && depth == 0 {
                    out.push("\n")
                }
                s = &s[c.len_utf8()..]
            }
            continue;
        }
        if s.starts_with("--") {
            s = &s[s.find('\n').unwrap_or(s.len())..];
            continue;
        }
        // Identifier primes are already consumed by the identifier scan.
        if c == '\'' {
            let mut chars = s[1..].chars();
            match chars.next() {
                Some('\\') => {
                    let digits = match chars.next() {
                        Some('x') => 2,
                        Some('u') => 4,
                        Some('n' | 'r' | 't' | '\\' | '\'' | '"') => 0,
                        _ => return Err("invalid character escape"),
                    };
                    for _ in 0..digits {
                        if !chars.next().is_some_and(|v| v.is_ascii_hexdigit()) {
                            return Err("invalid character escape");
                        }
                    }
                }
                None | Some('\n' | '\r' | '\'') => return Err("invalid character"),
                _ => (),
            }
            if chars.next() != Some('\'') {
                return Err("unclosed character");
            }
            s = chars.as_str();
            out.push("''");
            continue;
        }
        if c == '"' {
            let interpolate = matches!(out.last(), Some(&"s!" | &"m!" | &"f!"));
            out.push("\"\"");
            s = &s[1..];
            loop {
                let ch = s.chars().next().ok_or("unclosed string")?;
                s = &s[ch.len_utf8()..];
                match ch {
                    '"' => break,
                    '\\' => s = &s[s.chars().next().ok_or("unclosed escape")?.len_utf8()..],
                    '{' if interpolate && s.starts_with('{') => s = &s[1..],
                    '{' if interpolate => {
                        out.push("{");
                        s = scan(s, out, depth + 1)?;
                        out.push("}")
                    }
                    _ => (),
                }
            }
            continue;
        }
        if depth > 0 {
            if c == '{' {
                braces += 1
            }
            if c == '}' {
                if braces == 0 {
                    return Ok(&s[1..]);
                }
                braces -= 1
            }
        }
        if c.is_whitespace() {
            if c == '\n' && depth == 0 {
                out.push("\n")
            }
            s = &s[c.len_utf8()..];
            continue;
        }
        let ident = |v: char| v.is_alphanumeric() || "_'!?".contains(v);
        let n = if s.starts_with(":=") || s.starts_with("@[") {
            2
        } else if ident(c) {
            s.find(|v| !ident(v) && v != '.').unwrap_or(s.len())
        } else {
            c.len_utf8()
        };
        out.push(&s[..n]);
        s = &s[n..];
    }
    if comments != 0 || depth != 0 {
        return Err("unclosed comment or interpolation");
    }
    Ok(s)
}

// Only declaration parameters bind throughout the proof. A parenthesized
// expression in a result type cannot introduce such a binder.
fn references<'a>(words: &[&'a str], header: usize) -> Vec<&'a str> {
    let mut bound = BTreeSet::new();
    let mut refs = vec![];
    let mut i = 0;
    while i < header && matches!(words[i], "(" | "{" | "[" | "⦃") {
        let mut level = 1;
        let mut j = i + 1;
        let mut colon = None;
        while j < header && level > 0 {
            match words[j] {
                "(" | "{" | "[" | "⦃" => level += 1,
                ")" | "}" | "]" | "⦄" => level -= 1,
                ":" if level == 1 && colon.is_none() => colon = Some(j),
                _ => (),
            }
            j += 1;
        }
        let names_end = colon.unwrap_or(if words[i] == "[" { i + 1 } else { j - 1 });
        refs.extend(
            words[names_end..j]
                .iter()
                .copied()
                .filter(|w| !bound.contains(w)),
        );
        bound.extend(words[i + 1..names_end].iter().copied());
        i = j;
    }
    refs.extend(words[i..].iter().copied().filter(|w| !bound.contains(w)));
    refs
}
pub(super) fn project(files: &[(&str, &str)]) -> Result<Vec<ResearchDocIR>, &'static str> {
    use OccurrenceRole::*;
    let mut names = BTreeMap::<String, BTreeSet<u64>>::new();
    let mut refs = BTreeMap::new();
    let mut flags = BTreeMap::new();
    let mut docs = vec![];
    for &(path, source) in files {
        let mut doc = ResearchDocIR {
            doc_id: path.replace('\\', "/"),
            source_sha256: hash256(source.as_bytes()),
            extracted_sha256: [0; 32],
            extractor_id: EXTRACTOR.into(),
            structure_version: STRUCTURE_VERSION,
            extracted: String::new(),
            occurrences: vec![],
            edges: vec![],
        };
        let role = |w: &str| {
            Some(match w {
                "theorem" | "lemma" => Claim,
                "axiom" | "constant" | "opaque" => StandingAssumption,
                "def" | "abbrev" | "structure" | "inductive" | "class" => Definition,
                "example" => ProofStep,
                _ => return None,
            })
        };
        let mut blocks: Vec<Vec<&str>> = vec![vec![]];
        let mut toks = vec![];
        scan(source, &mut toks, 0)?;
        let modifier = |w: &str| {
            matches!(
                w,
                "private" | "protected" | "noncomputable" | "unsafe" | "partial"
            )
        };
        for line in toks.split(|s| *s == "\n").filter(|l| !l.is_empty()) {
            let first = line.iter().copied().find(|s| !modifier(s)).unwrap_or("");
            let structural = matches!(first, "namespace" | "section" | "mutual" | "end");
            if structural
                || role(first).is_some()
                || matches!(
                    first,
                    "@[" | "import" | "open" | "variable" | "#" | "instance"
                )
            {
                blocks.push(vec![]);
            }
            blocks.last_mut().unwrap().extend(line);
            // Structural commands are complete on this line, regardless of
            // whether the next command is one this lexical scan recognizes.
            // Keep a standalone attribute separate from even an unknown
            // following command. Tactics such as set_option can occur inside
            // proofs, so splitting on every command keyword would hide holes.
            if structural || (first == "@[" && line.last() == Some(&"]")) {
                blocks.push(vec![]);
            }
        }
        let mut stack: Vec<(&str, &str)> = vec![];
        let mut pending = 0;
        let mut decls = vec![];
        for block in blocks.into_iter().filter(|b| !b.is_empty()) {
            let command = &block[block.iter().take_while(|s| modifier(s)).count()..];
            if command.is_empty() {
                continue;
            }
            if command[0] != "@[" && role(command[0]).is_none() {
                pending = 0;
            }
            match command[0] {
                "namespace" | "section" | "mutual" => {
                    stack.push((command[0], command.get(1).copied().unwrap_or("_")));
                    continue;
                }
                "end" => {
                    let (_, n) = stack.pop().ok_or("unmatched end")?;
                    if command.get(1).is_some_and(|s| *s != n) {
                        return Err("wrong end");
                    }
                    continue;
                }
                _ => (),
            }
            if block[0] == "@["
                && block
                    .iter()
                    .take_while(|s| role(s).is_none())
                    .any(|s| matches!(*s, "extern" | "implemented_by"))
            {
                pending |= UNTRUSTED_AXIOM;
            }
            let Some(k) = block.iter().position(|w| role(w).is_some()) else {
                if block[0] == "@[" && block.last() != Some(&"]") {
                    pending = 0;
                }
                continue;
            };
            let b = &block[k..];
            let r = role(b[0]).unwrap();
            let name = if r == ProofStep {
                ""
            } else {
                *b.get(1).ok_or("missing name")?
            };
            let mut f = std::mem::take(&mut pending);
            if r == StandingAssumption {
                f |= UNTRUSTED_AXIOM
            }
            if r == ProofStep {
                f |= PROOF_LOCAL
            }
            let mut level = 0i32;
            let mut cut = b.len();
            for (i, &token) in b.iter().enumerate() {
                match token.rsplit('.').next().unwrap() {
                    "sorry" | "admit" | "sorryAx" => f |= UNPROVED_HOLE,
                    "native_decide" => f |= UNTRUSTED_AXIOM,
                    "(" | "{" | "[" => level += 1,
                    ")" | "}" | "]" => level -= 1,
                    ":=" | "where" | "|" if level == 0 => cut = cut.min(i),
                    _ => (),
                }
            }
            let start = doc.extracted.len();
            doc.extracted.push_str(&b[..cut].join(" "));
            let end = doc.extracted.len();
            doc.extracted.push('\n');
            let ns = stack
                .iter()
                .filter(|s| s.0 == "namespace")
                .map(|s| s.1)
                .collect::<Vec<_>>()
                .join(".");
            let skip = if r == ProofStep { 1 } else { 2 };
            if cut < skip || end > u32::MAX as usize {
                return Err("invalid Lean header");
            }
            decls.push((name, ns, references(&b[skip..], cut - skip)));
            doc.occurrences.push(Occurrence {
                occ_id: 0,
                role: r,
                uncertainty_flags: f,
                byte_span: (start as u32, end as u32),
                scope_path: stack.iter().map(|s| s.1.to_string()).collect(),
            });
        }
        if !stack.is_empty() {
            return Err("unclosed namespace or section");
        }
        doc.extracted_sha256 = hash256(doc.extracted.as_bytes());
        for (i, (name, ns, words)) in decls.into_iter().enumerate() {
            let id = doc.occurrences[i].identity(&doc).ok_or("span")?;
            doc.occurrences[i].occ_id = id;
            if !name.is_empty() {
                names.entry(name.into()).or_default().insert(id);
                if !ns.is_empty() {
                    names.entry(format!("{ns}.{name}")).or_default().insert(id);
                }
            }
            flags.insert(id, doc.occurrences[i].uncertainty_flags);
            refs.insert(id, (ns, words));
        }
        docs.push(doc);
    }
    for d in &mut docs {
        for o in &d.occurrences {
            let id = o.occ_id;
            let (ns, words) = &refs[&id];
            let mut deps = BTreeSet::new();
            for w in words {
                if let Some(ids) = names.get(&format!("{ns}.{w}")).or_else(|| names.get(*w)) {
                    if ids.len() > 1 {
                        *flags.get_mut(&id).unwrap() |= UNRESOLVED_REF
                    } else {
                        deps.extend(ids);
                    }
                }
            }
            deps.remove(&id);
            for to_occ in deps {
                d.edges.push(DependencyEdge {
                    from_occ: id,
                    to_occ,
                    kind: DependencyKind::Requires,
                });
            }
        }
    }
    // Monotone propagation terminates even on cyclic references.
    let mut callers = BTreeMap::<_, Vec<_>>::new();
    for e in docs.iter().flat_map(|d| &d.edges) {
        callers.entry(e.to_occ).or_default().push(e.from_occ);
    }
    let mut queue = flags.keys().copied().collect::<VecDeque<_>>();
    while let Some(id) = queue.pop_front() {
        let mask = flags[&id] & (UNPROVED_HOLE | UNTRUSTED_AXIOM | UNRESOLVED_REF);
        for caller in callers.get(&id).into_iter().flatten() {
            let old = flags.get_mut(caller).unwrap();
            if *old | mask != *old {
                *old |= mask;
                queue.push_back(*caller)
            }
        }
    }
    for o in docs.iter_mut().flat_map(|d| &mut d.occurrences) {
        o.uncertainty_flags = flags[&o.occ_id];
    }
    Ok(docs)
}
