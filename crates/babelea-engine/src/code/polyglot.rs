//! Structural source index shared by the library atomizers and directory sync.
//! Keep source offsets for signatures and documentation, but never scan string
//! or comment contents for declarations and calls.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
enum Language {
    Python,
    Script,
    Go,
}

impl Language {
    fn of(file: &str) -> Option<Self> {
        match file.rsplit_once('.')?.1.to_ascii_lowercase().as_str() {
            "py" => Some(Self::Python),
            "ts" | "tsx" | "js" | "jsx" => Some(Self::Script),
            "go" => Some(Self::Go),
            _ => None,
        }
    }

    fn test_file(self, file: &str) -> bool {
        let mut path = file.rsplit(['/', '\\']);
        let name = path.next().unwrap_or_default();
        let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
        if path.clone().any(|p| p == "tests") {
            return true;
        }
        match self {
            Self::Python => name.starts_with("test_") || stem.ends_with("_test"),
            Self::Script => {
                stem.ends_with(".test") || stem.ends_with(".spec") || path.any(|p| p == "__tests__")
            }
            Self::Go => stem.ends_with("_test"),
        }
    }
}

struct Token<'a> {
    text: &'a str,
    start: usize,
    line: usize,
    close: Option<usize>,
}

struct Scanner<'a> {
    lang: Language,
    file: &'a str,
    src: &'a str,
    module: String,
    tokens: Vec<Token<'a>>,
    test: bool,
}

struct Declaration {
    symbol: Symbol,
    owner: Option<String>,
    receiver: Option<String>,
    body: Range<usize>,
    start: usize,
    calls: BTreeSet<(String, bool)>,
    mentions: Vec<String>,
}

fn ident(s: &str) -> bool {
    s.starts_with(|c: char| c.is_alphabetic() || matches!(c, '_' | '$'))
}

impl<'a> Scanner<'a> {
    fn new(lang: Language, file: &'a str, src: &'a str, clean: &'a str) -> Self {
        let mut tokens: Vec<Token<'_>> = vec![];
        let mut stack: Vec<(&str, usize)> = vec![];
        let mut line = 1;
        let mut chars = clean.char_indices().peekable();
        while let Some((start, c)) = chars.next() {
            if c == '\n' {
                line += 1;
            }
            if c.is_whitespace() {
                continue;
            }
            if c.is_alphanumeric() || matches!(c, '_' | '$') {
                while chars
                    .next_if(|(_, c)| c.is_alphanumeric() || matches!(c, '_' | '$'))
                    .is_some()
                {}
            } else if c == '=' {
                chars.next_if(|(_, c)| *c == '>');
            }
            let end = chars.peek().map_or(clean.len(), |&(i, _)| i);
            let text = &clean[start..end];
            let i = tokens.len();
            match text {
                "(" => stack.push((")", i)),
                "[" => stack.push(("]", i)),
                "{" => stack.push(("}", i)),
                ")" | "]" | "}" => {
                    if let Some((expected, open)) = stack.pop() {
                        if text == expected {
                            tokens[open].close = Some(i);
                        }
                    }
                }
                _ => {}
            }
            tokens.push(Token {
                text,
                start,
                line,
                close: None,
            });
        }
        let module = file
            .rsplit_once('.')
            .map_or(file, |(p, _)| p)
            .replace(['/', '\\', '.'], "::");
        Self {
            lang,
            file,
            src,
            module,
            tokens,
            test: lang.test_file(file),
        }
    }

    fn at(&self, i: usize) -> &'a str {
        self.tokens.get(i).map_or("", |t| t.text)
    }
    fn pos(&self, i: usize) -> usize {
        self.tokens.get(i).map_or(self.src.len(), |t| t.start)
    }
    fn next(&self, i: usize) -> usize {
        self.tokens.get(i).and_then(|t| t.close).unwrap_or(i) + 1
    }
    fn new_line(&self, i: usize) -> bool {
        i == 0 || self.tokens[i].line != self.tokens[i - 1].line
    }
    fn indent(&self, i: usize) -> usize {
        self.src[..self.pos(i)]
            .rsplit('\n')
            .next()
            .unwrap_or_default()
            .len()
    }
    // Angle brackets are ambiguous in expressions. Only balance them at
    // declaration boundaries and immediately before a possible generic call.
    fn generics(&self, start: usize) -> Option<usize> {
        if self.at(start) != "<" {
            return Some(start);
        }
        let mut depth = 1;
        let mut i = start + 1;
        while i < self.tokens.len() && self.pos(i) - self.pos(start) <= 4096 {
            match self.at(i) {
                "<" => depth += 1,
                ">" => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
                ";" | "}" => return None,
                _ => {}
            }
            i = self.next(i);
        }
        None
    }

    fn doc(&self, start: usize, header_end: usize, end: usize) -> Option<String> {
        let before = &self.src[..start];
        let raw = match self.lang {
            Language::Python => {
                let mut text = self.src[header_end + 1..end].trim_start();
                while text.starts_with('#') {
                    text = text.split_once('\n')?.1.trim_start();
                }
                let quote = ["\"\"\"", "'''"]
                    .into_iter()
                    .find(|q| text.starts_with(q))?;
                let summary = text[3..].split_once(quote)?.0.trim();
                if ["def ", "class ", "async def "]
                    .iter()
                    .any(|p| summary.starts_with(p))
                {
                    return None;
                }
                summary.split("\n\n").next()?.to_string()
            }
            Language::Script => {
                let text = before.trim_end().strip_suffix("*/")?;
                let (_, comment) = text.rsplit_once("/**")?;
                if comment.contains("*/") {
                    return None;
                }
                comment
                    .lines()
                    .map(|l| l.trim().trim_start_matches('*').trim())
                    .take_while(|l| !l.starts_with('@'))
                    .collect::<Vec<_>>()
                    .join(" ")
            }
            Language::Go => {
                let mut lines = before
                    .trim_end_matches([' ', '\t'])
                    .lines()
                    .rev()
                    .map_while(|l| l.trim().strip_prefix("//"))
                    .collect::<Vec<_>>();
                lines.reverse();
                lines.join(" ")
            }
        };
        let text = collapse_ws(&raw);
        let summary = text
            .split_once(". ")
            .map_or(text.as_str(), |(first, _)| first)
            .trim_end_matches('.');
        (!summary.is_empty()).then(|| truncate(summary, 240))
    }

    fn declaration(
        &self,
        start: usize,
        name: usize,
        kind: &'static str,
        owner: Option<&str>,
        header_end: usize,
        body: Range<usize>,
    ) -> Declaration {
        let name = self.at(name);
        let path = owner.map_or_else(|| name.to_owned(), |o| format!("{o}::{name}"));
        let is_test = self.test
            || match self.lang {
                Language::Python => {
                    (kind == "class" && name.starts_with("Test")) || name.starts_with("test_")
                }
                Language::Go => {
                    kind == "function"
                        && ["Test", "Benchmark", "Fuzz", "Example"].iter().any(|p| {
                            name.strip_prefix(p)
                                .is_some_and(|rest| !rest.starts_with(char::is_lowercase))
                        })
                }
                Language::Script => false,
            };
        let offset = self.pos(start);
        let mut signature = collapse_ws(&self.src[offset..header_end]);
        if signature.len() > 4096 {
            let mut end = 4096;
            while !signature.is_char_boundary(end) {
                end -= 1;
            }
            signature.truncate(end);
        }
        let symbol = Symbol {
            qualified: format!("{}::{path}", self.module),
            name: name.into(),
            kind,
            file: self.file.into(),
            line: self.tokens[start].line,
            signature,
            doc: (!is_test)
                .then(|| self.doc(offset, header_end, self.pos(body.end)))
                .flatten(),
            is_test,
        };
        Declaration {
            symbol,
            owner: owner.map(str::to_owned),
            receiver: None,
            start,
            body,
            calls: Default::default(),
            mentions: vec![],
        }
    }

    fn python(&self) -> Vec<Declaration> {
        let mut out: Vec<Declaration> = vec![];
        let mut parents: Vec<usize> = vec![];
        for i in 0..self.tokens.len() {
            if !self.new_line(i) {
                continue;
            }
            let kw = i + usize::from(self.at(i) == "async");
            let class = self.at(kw) == "class";
            if !(class || self.at(kw) == "def") || !ident(self.at(kw + 1)) {
                continue;
            }
            let mut colon = kw + 2;
            while colon < self.tokens.len()
                && self.at(colon) != ":"
                && (!self.new_line(colon)
                    || (!class
                        && (self.at(colon - 1) == "\\"
                            || (self.at(colon) == "-" && self.at(colon + 1) == ">"))))
            {
                colon = self.next(colon);
            }
            if self.at(colon) != ":" {
                continue;
            }
            let indent = self.indent(i);
            let mut end = colon + 1;
            while end < self.tokens.len() && (!self.new_line(end) || self.indent(end) > indent) {
                end = self.next(end);
            }
            while parents.last().is_some_and(|&p| out[p].body.end <= i) {
                parents.pop();
            }
            let parent = parents.last().map(|&p| &out[p].symbol);
            let method = parent.is_some_and(|p| p.kind == "class");
            let kind = if class {
                "class"
            } else if method {
                "method"
            } else {
                "function"
            };
            let owner = parent.map(|p| &p.qualified[self.module.len() + 2..]);
            let mut decl =
                self.declaration(i, kw + 1, kind, owner, self.pos(colon), colon + 1..end);
            decl.symbol.is_test |= parent.is_some_and(|p| p.is_test);
            if method {
                let mut params = kw + 2;
                if self.at(params) == "[" {
                    params = self.next(params);
                }
                let first = self.at(params + 1);
                decl.receiver = Some(
                    if self.at(params) == "(" && ident(first) {
                        first
                    } else {
                        "self"
                    }
                    .into(),
                );
            }
            parents.push(out.len());
            out.push(decl);
        }
        out
    }

    fn expression_end(&self, mut i: usize, limit: usize) -> usize {
        let first = i;
        while i < limit && self.at(i) != ";" {
            if i != first
                && self.new_line(i)
                && !matches!(self.at(i), "." | "?" | ":" | "|" | "&")
                && !matches!(
                    self.at(i - 1),
                    "=" | "=>" | "+" | "-" | "&&" | "|" | "&" | "?" | ":"
                )
            {
                break;
            }
            i = self.next(i);
        }
        i.min(limit)
    }

    // Parse one TS/JS or Go header. Skip complete parameter, generic and
    // inline type groups before looking for a body brace or an arrow.
    fn braced(&self, start: usize, limit: usize, class: Option<&str>) -> Option<Declaration> {
        let go = self.lang == Language::Go;
        let mut i = start;
        if !go {
            while matches!(
                self.at(i),
                "export"
                    | "default"
                    | "abstract"
                    | "declare"
                    | "public"
                    | "private"
                    | "protected"
                    | "static"
                    | "async"
                    | "override"
                    | "readonly"
                    | "get"
                    | "set"
            ) && self.at(i + 1) != "("
            {
                i += 1;
            }
        }
        let keyword = self.at(i);
        let mut owner = class;
        let mut receiver = class.map(|_| "this");
        let mut binding = false;
        let mut kind = match (go, class, keyword) {
            (false, Some(_), _) => "method",
            (false, None, "class") => "class",
            (false, None, "interface") => "interface",
            (false, None, "enum") => "enum",
            (_, None, "type") => "type",
            (false, None, "function") | (true, None, "func") => "function",
            (false, None, "const" | "let" | "var") => {
                binding = true;
                "function"
            }
            _ => return None,
        };
        if class.is_none() {
            i += 1;
        }
        if go && keyword == "func" && self.at(i) == "(" {
            let close = self.tokens[i].close?;
            let mut ty = i + 1;
            if ident(self.at(ty)) && ty + 1 < close && self.at(ty + 1) != "[" {
                receiver = Some(self.at(ty));
                ty += 1;
            }
            ty += usize::from(self.at(ty) == "*");
            if !ident(self.at(ty)) {
                return None;
            }
            owner = Some(self.at(ty));
            kind = "method";
            i = close + 1;
        }
        i += usize::from(self.at(i) == "*");
        let name = i;
        if !ident(self.at(name)) {
            return None;
        }
        i += 1;
        if go && self.at(i) == "[" {
            i = self.next(i);
        }
        if go && kind == "type" {
            kind = match self.at(i) {
                "struct" => "struct",
                "interface" => "interface",
                _ => "type",
            };
        }
        if kind == "type" {
            let end = self.expression_end(i, limit);
            let last = self.tokens.get(end.checked_sub(1)?)?;
            return Some(self.declaration(
                start,
                name,
                kind,
                owner,
                last.start + last.text.len(),
                end..end,
            ));
        }
        let mut arrow = false;
        if binding || (class.is_some() && matches!(self.at(i), "=" | ":")) {
            if self.at(i) == ":" {
                while i < limit && !matches!(self.at(i), "=" | ";") {
                    // A semicolon-free property can precede a separate field initializer.
                    if class.is_some()
                        && self.new_line(i)
                        && ident(self.at(i))
                        && !matches!(self.at(i - 1), ":" | "|" | "&" | "=>")
                    {
                        return None;
                    }
                    i = self.next(i);
                }
            }
            if self.at(i) != "=" {
                return None;
            }
            i += 1;
            if self.at(i) == "async" {
                i += 1;
            }
            if self.at(i) == "function" {
                i += 1;
                if ident(self.at(i)) {
                    i += 1;
                }
            } else {
                arrow = true;
            }
        }
        if matches!(kind, "function" | "method") {
            i = self.generics(i)?;
            if self.at(i) == "(" {
                i = self.tokens[i].close? + 1;
            } else if arrow && ident(self.at(i)) && self.at(i + 1) == "=>" {
                i += 1;
            } else {
                return None;
            }
            if !go && !matches!(self.at(i), "{" | ":" | "=>") {
                return None;
            }
        }
        while i < limit {
            match self.at(i) {
                ";" | "}" => break,
                "=>" if arrow => {
                    let end = self.pos(i) + 2;
                    let body = if self.at(i + 1) == "{" {
                        i + 2..self.tokens[i + 1].close?
                    } else {
                        i + 1..self.expression_end(i + 1, limit)
                    };
                    let mut decl = self.declaration(start, name, kind, owner, end, body);
                    decl.receiver = receiver.map(str::to_owned);
                    return Some(decl);
                }
                "{" if matches!(kind, "method" | "function")
                    && matches!(self.at(i - 1), ":" | "|" | "&" | "struct" | "interface") =>
                {
                    i = self.next(i)
                }
                "{" if !arrow => {
                    let close = self.tokens[i].close?;
                    if close >= limit {
                        return None;
                    }
                    let mut decl =
                        self.declaration(start, name, kind, owner, self.pos(i), i + 1..close);
                    decl.receiver = receiver.map(str::to_owned);
                    return Some(decl);
                }
                "<" => i = self.generics(i)?,
                _ => i = self.next(i),
            }
        }
        None
    }

    fn declarations(&self) -> Vec<Declaration> {
        if self.lang == Language::Python {
            return self.python();
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.tokens.len() {
            if self.at(i) == "import" && self.at(i + 1) == "type" {
                i += 2;
                continue;
            }
            if let Some(d) = self.braced(i, self.tokens.len(), None) {
                i = d.body.end;
                if d.symbol.kind == "class" {
                    let mut j = d.body.start;
                    while j < d.body.end {
                        if let Some(m) = self.braced(j, d.body.end, Some(&d.symbol.name)) {
                            j = m.body.end;
                            if matches!(self.at(j), "}" | ";") {
                                j += 1;
                            }
                            out.push(m);
                        } else {
                            j = self.next(j);
                        }
                    }
                }
                out.push(d);
                if self.at(i) == "}" || self.at(i) == ";" {
                    i += 1;
                }
            } else {
                i = self.next(i);
            }
        }
        out.sort_by_key(|d| d.start);
        out
    }
}

/// Parsed declarations and call sites for a whole source batch. A bare
/// external call is actionable only when exactly one definition matches.
#[derive(Default)]
pub struct PolyglotIndex {
    files: BTreeMap<String, Vec<Declaration>>,
    imports: HashMap<String, Vec<String>>,
    targets: HashMap<Language, HashMap<String, Vec<String>>>,
}

impl PolyglotIndex {
    // Re-index older inventories once to recover class fields and receiver edges.
    const VERSION: &'static str = ":polyglot-v2";

    pub fn needs_upgrade(manifest: &SyncManifest, inventory: Option<&HashSet<String>>) -> bool {
        !inventory.is_some_and(|names| names.contains(Self::VERSION))
            && manifest
                .files
                .keys()
                .any(|file| Language::of(file).is_some())
    }

    pub fn from_sources<'a>(sources: impl IntoIterator<Item = (&'a str, &'a str)>) -> Self {
        let mut index = Self::default();
        for (file, src) in sources {
            index.scan(file, src);
        }
        index
    }

    fn scan(&mut self, file: &str, src: &str) {
        let Some(lang) = Language::of(file) else {
            return;
        };
        let clean = match lang {
            Language::Python => strip_python_comments_and_strings(src),
            _ => strip_c_like_comments_and_strings(src, true, lang == Language::Script),
        };
        let scanner = Scanner::new(lang, file, src, &clean);
        // Retain explicit module imports from the original Python and
        // script atomizers. Never index imports from a test file.
        if !scanner.test && lang != Language::Go {
            for (masked, original) in clean.lines().zip(src.lines()) {
                if masked.starts_with("import ")
                    || (lang == Language::Python && masked.starts_with("from "))
                {
                    self.imports
                        .entry(file.into())
                        .or_default()
                        .push(truncate(original.trim(), 1024));
                }
            }
        }
        let mut decls = scanner.declarations();
        let ranges: HashMap<_, _> = decls.iter().map(|d| (d.start, d.body.end)).collect();
        let texts: Vec<_> = decls
            .iter()
            .map(|d| &clean[scanner.pos(d.start)..scanner.pos(d.body.end)])
            .collect();
        let targets = self.targets.entry(lang).or_default();
        for (d, mentions) in decls.iter_mut().zip(mentions_top(&texts)) {
            d.mentions = mentions;
            if !matches!(d.symbol.kind, "method" | "function") {
                continue;
            }
            if !d.symbol.is_test {
                targets
                    .entry(d.symbol.name.clone())
                    .or_default()
                    .push(d.symbol.qualified.clone());
            }
            let mut i = d.body.start;
            while i < d.body.end {
                if let Some(&end) = ranges.get(&i) {
                    i = end;
                    continue;
                }
                let word = scanner.at(i);
                let next = match lang {
                    Language::Script => scanner.generics(i + 1).unwrap_or(i + 1),
                    Language::Go if scanner.at(i + 1) == "[" => scanner.next(i + 1),
                    _ => i + 1,
                };
                if ident(word) && scanner.at(next) == "(" {
                    let receiver = i >= 2
                        && scanner.at(i - 1) == "."
                        && d.receiver.as_deref() == Some(scanner.at(i - 2));
                    d.calls.insert((word.into(), receiver));
                }
                i += 1;
            }
        }
        self.files.insert(file.to_string(), decls);
    }

    pub fn inventory(&self) -> impl Iterator<Item = String> + '_ {
        let version = (!self.files.is_empty()).then(|| Self::VERSION.to_owned());
        version
            .into_iter()
            .chain(self.files.values().flatten().map(|d| {
                let s = &d.symbol;
                format!(
                    "{}:{}:{}",
                    s.file,
                    if s.is_test { "test" } else { s.kind },
                    s.qualified
                )
            }))
    }

    pub fn contains(&self, file: &str) -> bool {
        self.files.contains_key(file)
    }

    fn edges(&self, d: &Declaration) -> BTreeSet<&str> {
        let mut edges = BTreeSet::new();
        let s = &d.symbol;
        let Some(lang) = Language::of(&s.file) else {
            return edges;
        };
        let targets = &self.targets[&lang];
        for (name, receiver) in &d.calls {
            let Some(options) = targets.get(name) else {
                continue;
            };
            let mut candidates = options.iter().filter(|q| {
                if !receiver {
                    return true;
                }
                if lang == Language::Go {
                    return q.rsplit("::").nth(1) == d.owner.as_deref();
                }
                q.rsplit_once("::").map(|(p, _)| p) == s.qualified.rsplit_once("::").map(|(p, _)| p)
            });
            if let (Some(q), None) = (candidates.next(), candidates.next()) {
                if *q != s.qualified {
                    edges.insert(q.as_str());
                }
            }
        }
        edges
    }

    pub fn facts(&self, file: &str) -> Option<Vec<RawFact>> {
        let mut facts = vec![];
        for import in self.imports.get(file).into_iter().flatten() {
            facts.push(make_raw_code_fact(
                file,
                format!("{file} imports `{import}`."),
            ));
        }
        for d in self.files.get(file)? {
            let s = &d.symbol;
            let (q, line, sig) = (&s.qualified, s.line, &s.signature);
            let kind = if s.is_test { "test" } else { s.kind };
            let mut push = |statement: String| {
                let mut raw = make_raw_code_fact(file, statement);
                if !s.is_test {
                    raw.aliases = s.aliases();
                }
                facts.push(raw);
            };
            push(format!(
                "{q} is defined in {file} at line {line} as a {kind}."
            ));
            if !s.is_test {
                push(format!("{q} signature: {sig}."));
                if let Some(doc) = &s.doc {
                    push(format!("{q} purpose: {doc}."));
                }
                if !d.mentions.is_empty() {
                    push(format!("{q} mentions {}.", d.mentions.join(" ")));
                }
            }
            let verb = if s.is_test { "covers" } else { "depends on" };
            for callee in self.edges(d) {
                push(format!("{q} {verb} {callee}."));
            }
            if !s.is_test {
                facts.push(s.location_fact());
            }
        }
        Some(facts)
    }
}

pub fn atomize(files: &[(String, String)]) -> Vec<RawFact> {
    let index = PolyglotIndex::from_sources(
        files
            .iter()
            .map(|(file, src)| (file.as_str(), src.as_str())),
    );
    files
        .iter()
        .flat_map(|(file, _)| index.facts(file).unwrap_or_default())
        .collect()
}

// Preserve the standalone extractor's file-local naming convention for free
// functions. Methods need their owner even when called through a receiver.
pub(super) fn extract(file: &str, src: &str, known: &HashSet<String>) -> Vec<CallEdge> {
    let mut index = PolyglotIndex::default();
    index.scan(file, src);
    let Some(lang) = Language::of(file) else {
        return vec![];
    };
    let targets = index.targets.get_mut(&lang).unwrap();
    let mut names = known.iter().collect::<Vec<_>>();
    names.sort_unstable_by_key(|n| !n.contains([':', '.']));
    for name in names {
        let bare = name.rsplit([':', '.']).next().unwrap_or(name);
        let entry = targets.entry(bare.into()).or_default();
        if entry.is_empty() || (name != bare && !entry.contains(name)) {
            entry.push(name.clone());
        }
    }
    let module = format!(
        "{}::",
        file.rsplit_once('.')
            .unwrap()
            .0
            .replace(['/', '\\', '.'], "::")
    );
    let local = |q: &str| q.strip_prefix(&module).unwrap_or(q).to_string();
    let mut out = BTreeSet::new();
    for d in &index.files[file] {
        for callee in index.edges(d) {
            out.insert(CallEdge {
                caller: local(&d.symbol.qualified),
                callee: local(callee),
                file: file.into(),
            });
        }
    }
    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receiver_edges_are_specific_and_unknown_receivers_stay_ambiguous() {
        for (file, src) in [
            ("model.py", "class A:\n def run(self): self.load()\n def load(self): pass\nclass B:\n def load(self): pass\ndef unknown(x): x.load(); load()"),
            ("model.tsx", "class A { run() { this.load() } load() {} } class B { load() {} } function unknown(x) { x.load(); load() }"),
            ("model.py", "class A:\n @classmethod\n def run(\n  cls,\n ) \\\n  -> bool:\n  return cls.load()\n def load(self): pass\nclass B:\n def load(self): pass"),
            ("model.ts", "class A { value: number\n private readonly run: () => Promise<boolean> = async (): Promise<boolean> => { return this.load() } load() {} } class B { load() {} }"),
            ("model.js", "class A { run = () => this.load()\n load = function () {} } class B { load() {} }"),
            ("model.go", "func (a *A) run() { a.load() }\nfunc (a A) load() {}\nfunc (b B) load() {}\nfunc unknown() { x.load(); load() }"),
        ] {
            let facts = atomize_source_auto(file, src);
            let edges: Vec<_> = facts.iter().map(|r| r.statement.as_str()).filter(|s| s.contains(" depends on ")).collect();
            assert_eq!(edges, ["model::A::run depends on model::A::load."], "{file}");
        }
    }

    #[test]
    fn multiline_headers_docs_and_tests_share_the_fact_contract() {
        for (file, src, sig, tests, test_src) in [
            ("api.py", "async def fetch_data(\n key: str,\n) -> list[str]:\n    \"\"\"See #140058. Other details.\"\"\"\n    return cache_lookup(key)",
                "async def fetch_data( key: str, ) -> list[str]", "tests/check.py", "def verify(): fetch_data('hi')"),
            ("api.ts", "/** See #140058. Other details. */\nexport const fetch_data = async <T extends {x: number}>(\n key: T,\n): Promise<T> => cache_lookup(key);",
                "export const fetch_data = async <T extends {x: number}>( key: T, ): Promise<T> =>", "api.spec.jsx", "let verify = function () { fetch_data(1) }"),
            ("api.go", "// See #140058. Other details.\nfunc fetch_data(\n key string,\n) (int, error) { return cache_lookup(key) }",
                "func fetch_data( key string, ) (int, error)", "api_test.go", "func TestFetch() { fetch_data(1) }")
        ] {
            let facts = atomize(&[(file.into(), src.into()), (tests.into(),test_src.into())]);
            let get = |tail: &str| facts.iter().find(|r| r.statement == format!("api::fetch_data {tail}.")).unwrap();
            let line = if file.ends_with(".py") { 1 } else { 2 };
            let location = format!("{file}:{line}");
            let raw = get(&format!("is located at {location} ({sig})"));
            assert_eq!(raw.title.as_ref(), Some(&location));
            assert!(raw.aliases.iter().any(|(_,alias)| alias == "fetch data"));
            get(&format!("signature: {sig}"));
            get("purpose: See #140058");
            let test: Vec<_> = facts.iter().filter(|r| r.title.as_deref().is_some_and(|t| t.starts_with(tests))).collect();
            assert_eq!(test.len(),2);
            assert!(test[0].statement.ends_with("as a test."));
            assert!(test[1].statement.ends_with(" covers api::fetch_data."));
        }
    }
}
