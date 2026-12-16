//! Lexical relations. Normalization is syntactic and never decides satisfiability.
use std::borrow::Cow;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum MathRelOp {
    Lt,
    Le,
    Eq,
    Ne,
    In,
    NotIn,
    Subset,
    SubsetEq,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MathRelation {
    pub lhs: String,
    pub op: MathRelOp,
    pub rhs: String,
    pub negated: bool,
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct MathRelIndex {
    pub postings: BTreeMap<MathRelation, Vec<u64>>,
}
impl MathRelIndex {
    pub fn insert(&mut self, id: u64, relation: MathRelation) {
        let ids = self.postings.entry(relation).or_default();
        if ids.last() != Some(&id) {
            ids.push(id);
        }
    }
    pub fn lookup(&self, r: &MathRelation) -> &[u64] {
        self.postings.get(r).map(Vec::as_slice).unwrap_or_default()
    }
}

pub(super) const GREEK: [&str; 24] = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
    "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi",
    "psi", "omega",
];

pub(super) fn symbol(s: &str) -> String {
    let w = s.strip_prefix('\\').unwrap_or(s);
    if w != s && GREEK.contains(&w.to_ascii_lowercase().as_str()) {
        return w.to_owned();
    }
    if !s.is_ascii() {
        let mut chars = s.chars();
        let c = chars.next().unwrap();
        if chars.next().is_none() {
            if let Some(index) = "αβγδεζηθικλμνξοπρστυφχψω".chars().position(|x| x == c)
            {
                return GREEK[index].to_owned();
            }
            if let Some(index) = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ".chars().position(|x| x == c)
            {
                let mut word = GREEK[index].to_owned();
                word[..1].make_ascii_uppercase();
                return word;
            }
        }
    }
    match s {
        "ϵ" => "varepsilon",
        "ϑ" => "vartheta",
        "ϰ" => "varkappa",
        "ϖ" => "varpi",
        "ϱ" => "varrho",
        "ς" => "varsigma",
        "ϕ" => "varphi",
        "−" => "-",
        "×" | "·" | "\\cdot" | "\\times" => "*",
        "÷" | "\\div" => "/",
        "∞" => "\\infty",
        "∫" => "\\int",
        "¬" | "\\neg" | "\\lnot" | "\\not" => "not",
        _ => s,
    }
    .to_owned()
}

// Built-in TeX, LaTeX and common AMS math commands have fixed meanings.
// Keep this a positive list so author-defined macros still require review.
#[rustfmt::skip]
pub(super) fn known_control(word: &str) -> bool {
    GREEK.contains(&word.to_ascii_lowercase().as_str())
        || operator(&format!("\\{word}")).is_some()
        || matches!(word,
            // Greek variants, ordinary symbols and constants
            "varepsilon" | "vartheta" | "varkappa" | "varpi" | "varrho" | "varsigma" | "varphi"
            | "infty" | "partial" | "nabla" | "ell" | "hbar" | "imath" | "jmath" | "Re" | "Im"
            | "aleph" | "beth" | "wp" | "angle" | "triangle" | "square" | "Box" | "prime"
            | "dots" | "cdots" | "ldots" | "vdots" | "ddots" | "dagger" | "ddagger"
            // Logical, set and relational symbols
            | "forall" | "exists" | "nexists" | "neg" | "lnot" | "not" | "land" | "lor"
            | "wedge" | "vee" | "top" | "bot" | "perp" | "parallel" | "mid" | "nmid"
            | "implies" | "impliedby" | "iff" | "vdash" | "dashv" | "models" | "vDash"
            | "cup" | "cap" | "setminus" | "smallsetminus" | "emptyset" | "varnothing" | "ni"
            | "subsetneq" | "supsetneq" | "nsubseteq" | "nsupseteq" | "sqsubseteq" | "sqsupseteq"
            | "approx" | "simeq" | "sim" | "equiv" | "cong" | "asymp" | "propto" | "doteq"
            | "ll" | "gg" | "lesssim" | "gtrsim" | "prec" | "succ" | "preceq" | "succeq"
            | "to" | "gets" | "mapsto" | "longmapsto" | "rightarrow" | "leftarrow"
            | "Rightarrow" | "Leftarrow" | "leftrightarrow" | "Leftrightarrow" | "uparrow"
            | "downarrow" | "longrightarrow" | "longleftarrow" | "longleftrightarrow"
            | "Longrightarrow" | "Longleftarrow" | "Longleftrightarrow" | "hookrightarrow"
            | "xrightarrow" | "xleftarrow" | "nearrow" | "searrow"
            // Operators and functions
            | "times" | "cdot" | "div" | "pm" | "mp" | "circ" | "ast" | "star" | "bullet"
            | "otimes" | "oplus" | "ominus" | "odot" | "oslash" | "bigotimes" | "bigoplus"
            | "int" | "iint" | "iiint" | "oint" | "sum" | "prod" | "coprod" | "bigcup"
            | "bigcap" | "bigvee" | "bigwedge" | "lim" | "limsup" | "liminf" | "sup" | "inf"
            | "max" | "min" | "log" | "ln" | "lg" | "exp" | "sin" | "cos" | "tan" | "cot"
            | "arcsin" | "arccos" | "arctan" | "sinh" | "cosh" | "tanh" | "coth" | "sec"
            | "csc" | "ker" | "dim" | "hom" | "arg" | "det" | "Pr" | "deg" | "gcd"
            | "bmod" | "pmod" | "mod" | "sqrt" | "frac" | "dfrac" | "tfrac" | "binom"
            | "dbinom" | "tbinom" | "choose" | "over" | "limits" | "nolimits" | "substack"
            // Fonts, accents, delimiters and spacing
            | "rm" | "bf" | "em" | "it" | "notag" | "nicefrac"
            | "mathbb" | "mathcal" | "mathrm" | "mathbf" | "mathit" | "mathfrak" | "mathsf"
            | "mathtt" | "mathscr" | "boldsymbol" | "bm" | "text" | "textrm" | "textbf"
            | "textit" | "emph" | "operatorname" | "mathop" | "mathrel" | "mathbin"
            | "tilde" | "widetilde" | "hat" | "widehat" | "bar" | "vec" | "dot" | "ddot"
            | "check" | "breve" | "acute" | "grave" | "overline" | "underline" | "overbrace"
            | "underbrace" | "overrightarrow" | "overset" | "underset" | "stackrel" | "boxed"
            | "left" | "right" | "middle" | "langle" | "rangle" | "lceil" | "rceil"
            | "lfloor" | "rfloor" | "lbrace" | "rbrace" | "lvert" | "rvert" | "vert"
            | "Vert" | "lVert" | "rVert" | "big" | "Big" | "bigg" | "Bigg" | "bigl" | "bigr"
            | "Bigl" | "Bigr" | "biggl" | "biggr" | "Biggl" | "Biggr" | "quad" | "qquad"
            | "enspace" | "thinspace" | "hspace" | "displaystyle" | "textstyle" | "scriptstyle"
            | "scriptscriptstyle" | "phantom" | "hphantom" | "vphantom" | "tag" | "nonumber"
            | "" // Escaped punctuation and spacing controls
        )
}

pub(super) fn operator(s: &str) -> Option<(MathRelOp, bool)> {
    use MathRelOp::*;
    Some(match s {
        "<" | "\\lt" => (Lt, false),
        ">" | "\\gt" => (Lt, true),
        "<=" | "≤" | "\\le" | "\\leq" | "\\leqslant" => (Le, false),
        ">=" | "≥" | "\\ge" | "\\geq" | "\\geqslant" => (Le, true),
        "=" | "==" => (Eq, false),
        "!=" | "≠" | "\\ne" | "\\neq" => (Ne, false),
        "∈" | "\\in" => (In, false),
        "∉" | "\\notin" => (NotIn, false),
        "⊂" | "\\subset" => (Subset, false),
        "⊆" | "\\subseteq" => (SubsetEq, false),
        "⊃" | "\\supset" => (Subset, true),
        "⊇" | "\\supseteq" => (SubsetEq, true),
        _ => return None,
    })
}

/// Normalize simple indices consistently for both lexical and typed hits.
/// Keep grouping for expressions such as x_{i+1}.
pub(super) fn subscripts(text: &str) -> Cow<'_, str> {
    if !text.contains("_{") && !text.contains(|c| ('₀'..='₉').contains(&c)) {
        return Cow::Borrowed(text);
    }
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if ('₀'..='₉').contains(&c) {
            output.push('_');
            for d in rest.chars().take_while(|d| ('₀'..='₉').contains(d)) {
                output.push((b'0' + (d as u32 - '₀' as u32) as u8) as char);
                rest = &rest[d.len_utf8()..];
            }
            continue;
        }
        if let Some(index) = rest.strip_prefix("_{") {
            let len = index.len() - index.trim_start_matches(char::is_alphanumeric).len();
            if len > 0 && index[len..].starts_with('}') {
                output.push('_');
                output.push_str(&index[..len]);
                rest = &index[len + 1..];
                continue;
            }
        }
        output.push(c);
        rest = &rest[c.len_utf8()..];
    }
    Cow::Owned(output)
}

pub(super) fn number_len(s: &str) -> usize {
    let digits = |x: &str| x.bytes().take_while(u8::is_ascii_digit).count();
    let mut len = digits(s);
    if s[len..].starts_with('.') && digits(&s[len + 1..]) > 0 {
        len += 1 + digits(&s[len + 1..]);
    }
    if len > 0 && s[len..].starts_with(['e', 'E']) {
        let exp = len + 1 + usize::from(s[len + 1..].starts_with(['-', '+']));
        let n = digits(&s[exp..]);
        if n > 0 {
            len = exp + n
        }
    }
    len
}

#[derive(Debug)]
struct Token {
    text: String,
    adjacent: bool,
    negated: bool,
    pair: Option<usize>,
}
fn lex(mut s: &str) -> Vec<Token> {
    let mut out: Vec<Token> = vec![];
    let mut stack = Vec::new();
    let mut neg = false;
    let mut pending = false;
    while !s.trim_start().is_empty() {
        let adjacent = !s.starts_with(char::is_whitespace);
        s = s.trim_start();
        let c = s.chars().next().unwrap();
        let n = if c == '\\' {
            1 + s[1..].bytes().take_while(u8::is_ascii_alphabetic).count()
        } else if c.is_ascii_digit()
            || (c == '.' && s.as_bytes().get(1).is_some_and(u8::is_ascii_digit))
        {
            number_len(s)
        } else if c.is_ascii_alphabetic() {
            s.bytes().take_while(u8::is_ascii_alphanumeric).count()
        } else if ["<=", ">=", "==", "!="].iter().any(|op| s.starts_with(op)) {
            2
        } else {
            c.len_utf8()
        };
        let (raw, tail) = s.split_at(n);
        s = tail;
        if matches!(raw, "\\left" | "\\right" | "\\quad" | "\\qquad") {
            continue;
        }
        let text = symbol(raw);
        if adjacent
            && text.starts_with(char::is_alphabetic)
            && operator(&text).is_none()
            && out.last().is_some_and(|t| {
                t.text.starts_with(|c: char| c.is_ascii_digit())
                    && number_len(&t.text) == t.text.len()
            })
        {
            out.push(Token {
                text: "*".into(),
                adjacent: true,
                negated: neg,
                pair: None,
            });
        }
        let mut pair = None;
        if matches!(text.as_str(), "(" | "[" | "{") {
            stack.push((out.len(), neg));
            neg ^= pending;
            pending = false;
        } else if matches!(text.as_str(), ")" | "]" | "}") {
            if let Some((start, previous)) = stack.pop() {
                out[start].pair = Some(out.len());
                pair = Some(start);
                neg = previous;
            }
            pending = false;
        } else if text.eq_ignore_ascii_case("not") {
            pending = !pending;
        } else if matches!(
            text.as_str(),
            "." | "," | ";" | ":" | "and" | "or" | "but" | "then" | "!"
        ) {
            pending = false;
        } else if operator(&text).is_some() {
            out.push(Token {
                text,
                adjacent,
                negated: neg ^ pending,
                pair,
            });
            pending = false;
            continue;
        }
        out.push(Token {
            text,
            adjacent,
            negated: neg,
            pair,
        });
    }
    out
}
fn arithmetic(t: &str) -> bool {
    matches!(t, "+" | "-" | "*" | "/" | "^" | "_")
}
fn atom(t: &str) -> bool {
    operator(t).is_none()
        && !t.eq_ignore_ascii_case("not")
        && (t.starts_with(char::is_alphanumeric)
            || t.starts_with('\\')
            || t.starts_with('.') && t.len() > 1
            || matches!(t, "∅" | "ℝ" | "ℕ" | "ℤ" | "ℚ" | "ℂ"))
}
fn unary(t: &[Token], i: usize) -> bool {
    matches!(t[i].text.as_str(), "-" | "+")
        && (i == 0
            || (!atom(&t[i - 1].text) && !matches!(t[i - 1].text.as_str(), ")" | "]" | "}"))
            || (!t[i].adjacent
                && t.get(i + 1).is_some_and(|x| x.adjacent)
                && matches!(
                    t[i - 1].text.to_ascii_lowercase().as_str(),
                    "if" | "when"
                        | "for"
                        | "under"
                        | "given"
                        | "assume"
                        | "suppose"
                        | "where"
                        | "and"
                        | "or"
                        | "then"
                        | "with"
                )))
}
// Scan one expression on either side, stopping at prose, delimiters or the
// next operator. Balanced groups and function arguments are indivisible.
fn operand(t: &[Token], op: usize, back: bool) -> String {
    let mut i = if back { op } else { op + 1 };
    let mut boundary = i;
    let mut need_atom = true;
    while let Some(k) = if back {
        i.checked_sub(1)
    } else {
        (i < t.len()).then_some(i)
    } {
        if k.abs_diff(op) > 256 {
            return String::new();
        }
        let tok = &t[k];
        let s = tok.text.as_str();
        if arithmetic(s) {
            if unary(t, k) {
                if back && !need_atom {
                    boundary = k;
                    i = k;
                    if k > 0 && arithmetic(&t[k - 1].text) {
                        continue;
                    }
                    break;
                }
                if !back && need_atom {
                    i += 1;
                    continue;
                }
                break;
            }
            if need_atom {
                break;
            }
            need_atom = true;
            i = if back { k } else { k + 1 };
            continue;
        }
        let group = if back {
            matches!(s, ")" | "]" | "}")
        } else {
            matches!(s, "(" | "[" | "{")
        };
        if !need_atom {
            let call = if back {
                t[i].adjacent && matches!(t[i].text.as_str(), "(" | "[" | "{") && (atom(s) || group)
            } else {
                tok.adjacent && group
            };
            if !call {
                break;
            }
        }
        if group {
            let Some(j) = tok.pair else { break };
            if j.abs_diff(op) > 256 {
                return String::new();
            }
            i = if back { j } else { j + 1 };
        } else if atom(s) {
            i = if back { k } else { k + 1 };
        } else {
            break;
        }
        need_atom = false;
        boundary = i;
    }
    let part = if back {
        &t[boundary..op]
    } else {
        &t[op + 1..boundary]
    };
    let mut text = String::new();
    for (n, x) in part.iter().enumerate() {
        if n > 0 && atom(&part[n - 1].text) && atom(&x.text) {
            text.push(' ')
        }
        if text.len() + x.text.len() > 4096 {
            return String::new();
        }
        text.push_str(&x.text);
    }
    text
}

/// Extract all adjacent relations in reading order, including compact chains.
pub fn extract_relations(text: &str) -> Vec<MathRelation> {
    use MathRelOp::*;
    let tokens = lex(&subscripts(text));
    let mut result = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        let Some((op, reverse)) = operator(&t.text) else {
            continue;
        };
        let separated_not = i > 0 && tokens[i - 1].text == "not";
        let mut lhs = operand(&tokens, i - usize::from(separated_not), true);
        let mut rhs = operand(&tokens, i, false);
        if lhs.is_empty() || rhs.is_empty() {
            continue;
        }
        let order = |s: &str| {
            // Prefer the bare variable in assignments, keep numeric literals
            // exact, and break symmetric ties lexically.
            if s.starts_with(char::is_alphabetic)
                && s.chars().all(|c| c.is_alphanumeric() || c == '_')
            {
                0
            } else if s
                .trim_start_matches(['+', '-'])
                .starts_with(|c: char| c.is_ascii_digit() || c == '.')
            {
                2
            } else {
                1
            }
        };
        if reverse || (matches!(op, Eq | Ne) && (order(&lhs), &lhs) > (order(&rhs), &rhs)) {
            std::mem::swap(&mut lhs, &mut rhs)
        }
        result.push(MathRelation {
            lhs,
            op,
            rhs,
            negated: t.negated,
        });
    }
    result
}
