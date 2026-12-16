//! Sentence-level atomizer.
//!
//! Splits source text at sentence terminators (`。`, `．`, `.`, `!`,
//! `?`) and newlines. Consecutive terminators count as one boundary.
//! Each produced [`RawFact`] keeps the byte span of its (trimmed)
//! statement in the source, so the verbatim origin is always
//! recoverable. Empty and whitespace-only pieces are dropped.
//!
//! Draft rule: this is a purely mechanical split — one sentence is one
//! fact. Sentences containing several claims are not split further
//! (that is the LLM atomizer's job, behind the same trait).

use crate::ingest::{Atomizer, RawFact};

pub struct SentenceAtomizer;

fn is_terminator(c: char) -> bool {
    matches!(c, '。' | '．' | '.' | '!' | '?' | '！' | '？')
}

/// If `open_b` (`source.as_bytes()[open_b] == b'$'`) opens a matched inline `$...$` or `$$...$$`
/// LaTeX span on the current line (rejecting bare currency amounts such as `"$5. Next $10."`),
/// returns the byte offset immediately after the closing `$` / `$$`.
pub(crate) fn find_inline_math_end_on_line(bytes: &[u8], open_b: usize) -> Option<usize> {
    if open_b > 0 && bytes[open_b - 1] == b'\\' {
        return None;
    }
    // Search for a delimiter and the line break in one pass. Finding
    // the end of the physical line first rescans every later math span.
    let line_end = bytes.len();
    // Display-style `$$ ... $$` on a single line.
    if open_b + 2 < line_end && bytes[open_b + 1] == b'$' {
        let mut k = open_b + 2;
        while k + 1 < line_end && bytes[k] != b'\n' {
            if bytes[k] == b'$' && bytes[k + 1] == b'$' && bytes[k - 1] != b'\\' {
                return Some(k + 2);
            }
            k += 1;
        }
        return None;
    }

    // Inline `$ ... $`: TeX/KaTeX opening `$` is not followed by whitespace.
    if open_b + 1 >= line_end || bytes[open_b + 1].is_ascii_whitespace() {
        return None;
    }

    let mut k = open_b + 1;
    while k < line_end && bytes[k] != b'\n' {
        if bytes[k] == b'$' && bytes[k - 1] != b'\\' {
            // Stop at the first unescaped `$`: if it is preceded by whitespace or followed by
            // a digit/dollar (e.g. `"$5. Ticket B costs $10."`), `open_b` was currency, not TeX.
            if bytes[k - 1].is_ascii_whitespace() {
                return None;
            }
            if bytes
                .get(k + 1)
                .is_some_and(|&nx| nx.is_ascii_digit() || nx == b'$')
            {
                return None;
            }
            return Some(k + 1);
        }
        k += 1;
    }
    None
}

fn is_arxiv_archive_prefix(prefix: &[u8]) -> bool {
    const PREFIXES: &[&[u8]] = &[
        b"cs",
        b"math",
        b"stat",
        b"physics",
        b"eess",
        b"econ",
        b"q-bio",
        b"q-fin",
        b"cond-mat",
        b"astro-ph",
        b"nlin",
        b"hep-th",
        b"hep-ph",
        b"hep-ex",
        b"hep-lat",
        b"gr-qc",
        b"quant-ph",
        b"nucl-th",
        b"nucl-ex",
    ];
    PREFIXES.iter().any(|p| prefix.eq_ignore_ascii_case(p))
}

pub(crate) fn is_non_terminal_period(bytes: &[u8], dot_b: usize) -> bool {
    let prev = if dot_b > 0 {
        Some(bytes[dot_b - 1])
    } else {
        None
    };
    let next = bytes.get(dot_b + 1).copied();

    // 1. Decimal or version number (`3.5`, `v0.8.1`).
    if prev.is_some_and(|p| p.is_ascii_digit()) && next.is_some_and(|n| n.is_ascii_digit()) {
        return true;
    }

    // 2. Range notation (`0..256`, `a..b`).
    if prev.is_some_and(|p| p.is_ascii_alphanumeric())
        && next == Some(b'.')
        && bytes
            .get(dot_b + 2)
            .is_some_and(|n2| n2.is_ascii_alphanumeric())
    {
        return true;
    }

    // Extract ASCII word/hyphen token immediately before `.`.
    let mut tok_s = dot_b;
    while tok_s > 0 && (bytes[tok_s - 1].is_ascii_alphanumeric() || bytes[tok_s - 1] == b'-') {
        tok_s -= 1;
    }
    let word = &bytes[tok_s..dot_b];
    let clean_boundary =
        tok_s == 0 || (!bytes[tok_s - 1].is_ascii_alphanumeric() && bytes[tok_s - 1] != b'_');

    // 3. arXiv subject category identifier (`cs.CG`, `math.NT`, `stat.ML`, `cond-mat.str-el`).
    if clean_boundary
        && !word.is_empty()
        && bytes.get(dot_b + 1).is_some_and(u8::is_ascii_alphabetic)
        && bytes.get(dot_b + 2).is_some_and(u8::is_ascii_alphabetic)
        && is_arxiv_archive_prefix(word)
    {
        return true;
    }

    // 4. `e.g.` and `i.e.` (both first and second dot).
    if clean_boundary
        && word.len() == 1
        && (word[0].eq_ignore_ascii_case(&b'e') || word[0].eq_ignore_ascii_case(&b'i'))
    {
        let expected_second = if word[0].eq_ignore_ascii_case(&b'e') {
            b'g'
        } else {
            b'e'
        };
        if bytes
            .get(dot_b + 1)
            .is_some_and(|c| c.eq_ignore_ascii_case(&expected_second))
            && bytes.get(dot_b + 2) == Some(&b'.')
        {
            return true;
        }
    }
    if dot_b >= 3 {
        let tri = &bytes[dot_b - 3..dot_b];
        let tri_boundary = dot_b == 3 || !bytes[dot_b - 4].is_ascii_alphanumeric();
        if tri_boundary
            && (tri.eq_ignore_ascii_case(b"e.g") || tri.eq_ignore_ascii_case(b"i.e"))
            && next.is_some_and(|n| n != b'\n')
        {
            return true;
        }
    }

    // 5. `et al.`, `cf.`, `vs.`.
    if clean_boundary && next.is_some_and(|n| n == b' ' || n == b'\t' || n == b',' || n == b'(') {
        if (word.eq_ignore_ascii_case(b"cf") || word.eq_ignore_ascii_case(b"vs"))
            && next.is_some_and(|n| n == b' ' || n == b'\t')
        {
            return true;
        }
        if word.eq_ignore_ascii_case(b"al") && tok_s >= 3 {
            let before = &bytes[tok_s - 3..tok_s];
            let et_boundary = tok_s == 3 || !bytes[tok_s - 4].is_ascii_alphanumeric();
            if et_boundary
                && (before.eq_ignore_ascii_case(b"et ") || before.eq_ignore_ascii_case(b"et\t"))
            {
                return true;
            }
        }
    }

    // 6. Capitalized academic structural citations (`Thm. 1`, `Lem. 2`, `Eq. (3)`, `Fig. 4`, `No. 5`).
    if clean_boundary
        && matches!(
            word,
            b"Fig"
                | b"Figs"
                | b"Eq"
                | b"Eqs"
                | b"Thm"
                | b"Thms"
                | b"Lem"
                | b"Lems"
                | b"Prop"
                | b"Cor"
                | b"Def"
                | b"Sec"
                | b"Secs"
                | b"App"
                | b"Ref"
                | b"Refs"
                | b"Vol"
                | b"No"
        )
        && next.is_some_and(|n| n == b' ' || n == b'\t')
    {
        let mut p = dot_b + 2;
        while p < bytes.len() && (bytes[p] == b' ' || bytes[p] == b'\t') {
            p += 1;
        }
        if bytes
            .get(p)
            .is_some_and(|&nx| nx.is_ascii_digit() || matches!(nx, b'(' | b'[' | b'$'))
        {
            return true;
        }
    }

    false
}

impl SentenceAtomizer {
    fn push_fact(out: &mut Vec<RawFact>, source: &str, start: usize, end: usize) {
        let slice = &source[start..end];
        let trimmed = slice.trim();
        if trimmed.is_empty() {
            return;
        }
        let lead = slice.len() - slice.trim_start().len();
        let span_start = start + lead;
        out.push(RawFact {
            statement: trimmed.to_string(),
            source_span: (span_start, span_start + trimmed.len()),
            aliases: Vec::new(),
            title: None,
        });
    }
}

impl Atomizer for SentenceAtomizer {
    fn atomize(&self, source: &str) -> Vec<RawFact> {
        let bytes = source.as_bytes();
        let mut out = Vec::new();
        let mut sentence_start: Option<usize> = None;
        let mut math_until_byte: Option<usize> = None;
        let mut chars = source.char_indices().peekable();

        while let Some((b, c)) = chars.next() {
            if sentence_start.is_none() && !c.is_whitespace() {
                sentence_start = Some(b);
            }
            if math_until_byte.is_some_and(|end| b >= end) {
                math_until_byte = None;
            }
            if c == '\n' {
                math_until_byte = None;
                if let Some(s) = sentence_start.take() {
                    Self::push_fact(&mut out, source, s, b);
                }
                continue;
            }
            if math_until_byte.is_none() && c == '$' {
                if let Some(math_end) = find_inline_math_end_on_line(bytes, b) {
                    math_until_byte = Some(math_end);
                    continue;
                }
            }
            if math_until_byte.is_some() {
                continue;
            }

            let skip_period = c == '.' && is_non_terminal_period(bytes, b);
            if is_terminator(c) && !skip_period {
                // Consume the run of terminators as one boundary.
                let mut end = b + c.len_utf8();
                while let Some(&(nb, nc)) = chars.peek() {
                    if is_terminator(nc) {
                        chars.next();
                        end = nb + nc.len_utf8();
                    } else {
                        break;
                    }
                }
                if let Some(s) = sentence_start.take() {
                    Self::push_fact(&mut out, source, s, end);
                }
            }
        }
        if let Some(s) = sentence_start.take() {
            Self::push_fact(&mut out, source, s, source.len());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::Atomizer;

    #[test]
    fn splits_english_and_japanese_sentences() {
        let src = "Alice likes tea. Bob works hard!\nCarol studies rust";
        let facts = SentenceAtomizer.atomize(src);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(
            stmts,
            ["Alice likes tea.", "Bob works hard!", "Carol studies rust"]
        );
        // Spans slice back to exactly the statements.
        for f in &facts {
            assert_eq!(&src[f.source_span.0..f.source_span.1], f.statement);
        }

        let ja = "田中さんは行った。次は京都だ．本当か？";
        let facts = SentenceAtomizer.atomize(ja);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(stmts, ["田中さんは行った。", "次は京都だ．", "本当か？"]);
        for f in &facts {
            assert_eq!(&ja[f.source_span.0..f.source_span.1], f.statement);
        }
    }

    #[test]
    fn skips_blank_lines_and_groups_terminators() {
        let src = "\n\nFirst!!\n\n\nSecond。\n";
        let facts = SentenceAtomizer.atomize(src);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(stmts, ["First!!", "Second。"]);
    }

    #[test]
    fn empty_source_yields_nothing() {
        assert!(SentenceAtomizer.atomize("  \n \n").is_empty());
        assert!(SentenceAtomizer.atomize("").is_empty());
    }

    #[test]
    fn issue_74_splits_fullwidth_bang_question_and_preserves_decimals_versions() {
        let ja = "本当ですか？すごい！次の文です。";
        let facts = SentenceAtomizer.atomize(ja);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(stmts, ["本当ですか？", "すごい！", "次の文です。"]);
        for f in &facts {
            assert_eq!(&ja[f.source_span.0..f.source_span.1], f.statement);
        }

        let ver = "Release v0.8.1 cuts latency to 3.5 ms. Next sentence!";
        let facts2 = SentenceAtomizer.atomize(ver);
        let stmts2: Vec<&str> = facts2.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(
            stmts2,
            ["Release v0.8.1 cuts latency to 3.5 ms.", "Next sentence!"]
        );
        for f in &facts2 {
            assert_eq!(&ver[f.source_span.0..f.source_span.1], f.statement);
        }
    }

    #[test]
    fn preserves_arxiv_categories_inline_latex_and_academic_citations() {
        let paper = "Subjects: cs.CG — Computational Geometry and math.NT, cf. Smith et al. (2025) and Thm. 4.2. \
                     For any $x \\in [0, 1]. \\forall y > 0$ with $k! < 2^{O(n)}$, Eq. (7) holds, e.g. in stat.ML. \
                     Alice studies math. Bob studies physics.";
        let facts = SentenceAtomizer.atomize(paper);
        let stmts: Vec<&str> = facts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(
            stmts,
            [
                "Subjects: cs.CG — Computational Geometry and math.NT, cf. Smith et al. (2025) and Thm. 4.2.",
                "For any $x \\in [0, 1]. \\forall y > 0$ with $k! < 2^{O(n)}$, Eq. (7) holds, e.g. in stat.ML.",
                "Alice studies math.",
                "Bob studies physics.",
            ]
        );
        for f in &facts {
            assert_eq!(&paper[f.source_span.0..f.source_span.1], f.statement);
        }

        // Bare currency `$` across two sentences on the same line must still split cleanly.
        let currency = "Ticket A costs $5. Ticket B costs $10.";
        let cfacts = SentenceAtomizer.atomize(currency);
        let cstmts: Vec<&str> = cfacts.iter().map(|f| f.statement.as_str()).collect();
        assert_eq!(cstmts, ["Ticket A costs $5.", "Ticket B costs $10."]);
        for f in &cfacts {
            assert_eq!(&currency[f.source_span.0..f.source_span.1], f.statement);
        }
    }
}

pub mod span_scope;
