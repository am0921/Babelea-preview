use crate::fact::TokenId;
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};
/// Input descriptor for one active evidence span indexed into [`SpanLexicon`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroundedSpanInput {
    /// Canonical span identifier (e.g. `"#s0"` or `"s0"`, normalized to `"#s0"`).
    pub span_id: String,
    /// Pre-encoded BPE token sequence of the verbatim evidence span.
    pub tokens: Vec<TokenId>,
    /// Decoded or `.bsrc` verbatim UTF-8 text of the span.
    pub verbatim_text: String,
}

impl GroundedSpanInput {
    pub fn new(
        span_id: impl Into<String>,
        tokens: Vec<TokenId>,
        verbatim_text: impl Into<String>,
    ) -> Self {
        Self {
            span_id: normalize_span_id(&span_id.into()),
            tokens,
            verbatim_text: verbatim_text.into(),
        }
    }
}

/// Normalize `"0"`, `"s0"`, or `"#s0"` into canonical `"#s0"` format.
pub fn normalize_span_id(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_start_matches(['[', '('])
        .trim_end_matches([']', ')'])
        .trim();
    if let Some(rest) = trimmed.strip_prefix("#s") {
        format!("#s{rest}")
    } else if let Some(rest) = trimmed.strip_prefix('s') {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            format!("#s{rest}")
        } else {
            format!("#s{trimmed}")
        }
    } else if let Some(rest) = trimmed.strip_prefix('#') {
        if rest.starts_with('s') {
            format!("#{rest}")
        } else {
            format!("#s{rest}")
        }
    } else {
        format!("#s{trimmed}")
    }
}

fn normalize_unit_suffix(raw_unit: &str) -> String {
    let trimmed = raw_unit.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_lowercase();
    match lower.as_str() {
        "µs" | "μs" | "us" | "microsecond" | "microseconds" => "us".to_string(),
        "ms" | "millisecond" | "milliseconds" => "ms".to_string(),
        "ns" | "nanosecond" | "nanoseconds" => "ns".to_string(),
        "s" | "sec" | "secs" | "second" | "seconds" | "秒" => "s".to_string(),
        "min" | "mins" | "minute" | "minutes" | "分" => "min".to_string(),
        "h" | "hr" | "hrs" | "hour" | "hours" | "時間" => "h".to_string(),
        "b" | "byte" | "bytes" => "bytes".to_string(),
        "kb" => "kb".to_string(),
        "kib" => "kib".to_string(),
        "mb" => "mb".to_string(),
        "mib" => "mib".to_string(),
        "gb" => "gb".to_string(),
        "gib" => "gib".to_string(),
        "tok" | "toks" | "token" | "tokens" => "tokens".to_string(),
        "%" | "percent" => "%".to_string(),
        "x" | "倍" => "x".to_string(),
        "円" | "jpy" | "yen" => "jpy".to_string(),
        "$" | "usd" | "dollar" | "dollars" => "usd".to_string(),
        _ => lower,
    }
}

fn is_standalone_unit_word(word: &str) -> bool {
    let clean =
        word.trim_matches(|c: char| !c.is_alphanumeric() && c != '%' && c != 'µ' && c != 'μ');
    if clean.is_empty() {
        return false;
    }
    matches!(
        clean.to_lowercase().as_str(),
        "us" | "µs"
            | "μs"
            | "microsecond"
            | "microseconds"
            | "ms"
            | "millisecond"
            | "milliseconds"
            | "ns"
            | "nanosecond"
            | "nanoseconds"
            | "sec"
            | "secs"
            | "second"
            | "seconds"
            | "minute"
            | "minutes"
            | "hour"
            | "hours"
            | "byte"
            | "bytes"
            | "kb"
            | "kib"
            | "mb"
            | "mib"
            | "gb"
            | "gib"
            | "token"
            | "tokens"
            | "percent"
            | "usd"
            | "dollars"
            | "dollar"
            | "jpy"
            | "yen"
    )
}

fn parse_currency_prefix(text: &str, pos: usize) -> Option<(&'static str, usize)> {
    let bytes = text.as_bytes();
    if pos >= bytes.len() {
        return None;
    }
    if bytes[pos] == b'$' {
        Some(("usd", 1))
    } else if text[pos..].starts_with('¥') || text[pos..].starts_with('￥') {
        let clen = text[pos..].chars().next().map_or(1, char::len_utf8);
        Some(("jpy", clen))
    } else {
        None
    }
}

fn is_preceded_by_identifier(text: &str, start: usize, last_numeric_end: Option<usize>) -> bool {
    if start == 0 {
        return false;
    }
    let bytes = text.as_bytes();
    let prev = bytes[start - 1];
    if prev.is_ascii_alphabetic() || prev == b'_' {
        return true;
    }
    if start >= 2 && bytes[start - 2].is_ascii_alphabetic() {
        if prev == b'-' {
            return last_numeric_end != Some(start - 1);
        }
        if prev == b'.' {
            return true;
        }
        if prev == b':' {
            let mut w = start - 2;
            while w > 0 && bytes[w - 1].is_ascii_alphabetic() {
                w -= 1;
            }
            let prefix = &text[w..start - 1];
            return prefix.eq_ignore_ascii_case("arxiv")
                || prefix.chars().all(|c| c.is_ascii_uppercase());
        }
    }
    false
}

/// Extract canonicalized numeric, unit, percentage, and date literals from `text`
/// (preserving leading unary minus signs `-5`, `-$50`, `-20.5%` while distinguishing
/// date/range hyphens `2026-12-16`, `10-20` and excluding `#s<ID>` span tags and
/// digits embedded inside technical identifiers like `SHA-256` or `VocabBitmask200k`).
pub fn extract_numeric_literals_with_keys(text: &str) -> Vec<(String, String)> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out: Vec<(String, String)> = Vec::new();
    let mut i = 0usize;
    let mut last_numeric_end: Option<usize> = None;

    while i < len {
        if bytes[i] == b'#' && i + 1 < len && (bytes[i + 1] == b's' || bytes[i + 1] == b'S') {
            i += 2;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'_' | b'<' | b'>' | b'!' | b'?'))
            {
                i += 1;
            }
            continue;
        }

        let start = i;
        let mut is_negative = false;
        let mut prefix_currency = "";

        let can_start_unary_minus = start == 0
            || (!bytes[start - 1].is_ascii_alphanumeric()
                && !matches!(bytes[start - 1], b'_' | b')' | b']' | b'%'));

        if bytes[i] == b'-' && can_start_unary_minus {
            if i + 1 < len && bytes[i + 1].is_ascii_digit() {
                is_negative = true;
                i += 1;
            } else if let Some((curr, clen)) = parse_currency_prefix(text, i + 1) {
                if i + 1 + clen < len && bytes[i + 1 + clen].is_ascii_digit() {
                    is_negative = true;
                    prefix_currency = curr;
                    i += 1 + clen;
                }
            }
        } else if let Some((curr, clen)) = parse_currency_prefix(text, i) {
            if i + clen < len && bytes[i + clen].is_ascii_digit() {
                prefix_currency = curr;
                i += clen;
            } else if i + clen + 1 < len
                && bytes[i + clen] == b'-'
                && bytes[i + clen + 1].is_ascii_digit()
                && can_start_unary_minus
            {
                is_negative = true;
                prefix_currency = curr;
                i += clen + 1;
            }
        }

        if i < len && bytes[i].is_ascii_digit() {
            if is_preceded_by_identifier(text, start, last_numeric_end) {
                while i < len
                    && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'.' | b'-'))
                {
                    i += 1;
                }
                continue;
            }

            let num_start = i;
            while i < len {
                let b = bytes[i];
                if b.is_ascii_digit()
                    || (matches!(b, b',' | b'.' | b'-' | b'/' | b':')
                        && i + 1 < len
                        && bytes[i + 1].is_ascii_digit())
                {
                    i += 1;
                } else {
                    break;
                }
            }
            let num_raw = &text[num_start..i];
            let abs_clean: String = num_raw.chars().filter(|&c| c != ',').collect();
            let num_clean = if is_negative {
                format!("-{abs_clean}")
            } else {
                abs_clean
            };

            let unit_start = i;
            if i < len && bytes[i] == b'%' {
                i += 1;
            } else {
                for ch in text[i..].chars() {
                    if ch.is_ascii_alphabetic()
                        || matches!(
                            ch,
                            'µ' | 'μ' | '秒' | '分' | '日' | '年' | '月' | '円' | '倍' | '件'
                        )
                    {
                        i += ch.len_utf8();
                        if text[unit_start..i] == *"時" && text[i..].starts_with('間') {
                            i += '間'.len_utf8();
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
            let inline_unit = &text[unit_start..i];

            let (raw_surface, unit_norm) = if !inline_unit.is_empty() {
                (&text[start..i], normalize_unit_suffix(inline_unit))
            } else {
                let mut ws = i;
                while ws < len && bytes[ws] == b' ' {
                    ws += 1;
                }
                let word_start = ws;
                while ws < len && (bytes[ws].is_ascii_alphabetic() || bytes[ws] == b'%') {
                    ws += 1;
                }
                let next_word = &text[word_start..ws];
                if ws > i && is_standalone_unit_word(next_word) {
                    i = ws;
                    (&text[start..i], normalize_unit_suffix(next_word))
                } else {
                    (&text[start..i], prefix_currency.to_string())
                }
            };

            last_numeric_end = Some(i);
            let canonical = if unit_norm.is_empty() {
                num_clean
            } else {
                format!("{num_clean}{unit_norm}")
            };
            out.push((raw_surface.to_string(), canonical));
            continue;
        }

        let ch_len = text[start..].chars().next().map_or(1, char::len_utf8);
        i = start + ch_len;
    }

    out
}

/// Extract canonical normalized numeric/unit/date keys from `text`.
pub fn extract_numeric_literals(text: &str) -> Vec<String> {
    let mut keys = Vec::new();
    for (_, k) in extract_numeric_literals_with_keys(text) {
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    keys
}

/// Extract technical identifiers (CamelCase, SCREAMING_SNAKE / UPPER acronyms,
/// snake_case / `::` paths, and alphanumeric model/version identifiers like
/// `SHA-256`, `v0.2.0`, `arXiv:2509.25252v3`, `o200k_base`, `VocabBitmask200k`)
/// while excluding citation span tags (`#s0`) and ordinary prose words.
pub fn extract_technical_identifiers(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        if bytes[i] == b'#' && i + 1 < len && (bytes[i + 1] == b's' || bytes[i + 1] == b'S') {
            i += 2;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'_' | b'<' | b'>' | b'!' | b'?'))
            {
                i += 1;
            }
            continue;
        }

        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < len {
                let b = bytes[i];
                if b.is_ascii_alphanumeric() || b == b'_' {
                    i += 1;
                } else if b == b':' && i + 1 < len && bytes[i + 1] == b':' {
                    if i + 2 < len && (bytes[i + 2].is_ascii_alphabetic() || bytes[i + 2] == b'_') {
                        i += 2;
                    } else {
                        break;
                    }
                } else if matches!(b, b':' | b'-' | b'.')
                    && i + 1 < len
                    && bytes[i + 1].is_ascii_alphanumeric()
                {
                    let prefix = &text[start..i];
                    let allow_punct = if b == b':' {
                        prefix.eq_ignore_ascii_case("arxiv")
                            || prefix.chars().all(|c| c.is_ascii_uppercase())
                    } else if b == b'.' {
                        bytes[i + 1].is_ascii_digit()
                    } else {
                        bytes[i + 1].is_ascii_digit() || prefix.chars().any(|c| c.is_ascii_digit())
                    };
                    if allow_punct {
                        i += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            let candidate = text[start..i].trim_end_matches(['.', ':', '-']);
            if is_technical_identifier(candidate) && !out.iter().any(|x| x == candidate) {
                out.push(candidate.to_string());
            }
            continue;
        }

        let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
    }

    out
}

/// True iff `token` exhibits structural code/spec identifier morphology rather than plain prose.
pub fn is_technical_identifier(token: &str) -> bool {
    if token.len() < 2 || token.starts_with("#s") {
        return false;
    }
    if token.contains('_') || token.contains("::") {
        return token.chars().any(|c| c.is_ascii_alphabetic());
    }

    let has_digit = token.chars().any(|c| c.is_ascii_digit());
    let has_lower = token.chars().any(|c| c.is_ascii_lowercase());
    let upper_count = token.chars().filter(|c| c.is_ascii_uppercase()).count();
    let has_internal_upper = token
        .char_indices()
        .any(|(idx, c)| idx > 0 && c.is_ascii_uppercase());

    if has_lower && has_internal_upper {
        return true;
    }
    if !has_lower && upper_count >= 2 && token.chars().all(|c| c.is_ascii_uppercase() || c == '-') {
        return true;
    }
    if has_digit
        && token
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic())
    {
        return true;
    }
    false
}
fn extract_signed_bare_number(raw_surf: &str, norm_key: &str) -> String {
    let is_neg = norm_key.starts_with('-')
        || raw_surf.starts_with('-')
        || raw_surf.starts_with("$-")
        || raw_surf.starts_with("¥-")
        || raw_surf.starts_with("￥-");
    let digits_part: String = raw_surf
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit() || matches!(c, ',' | '.' | '-' | '/' | ':'))
        .filter(|&c| c != ',')
        .collect();
    if digits_part.is_empty() {
        String::new()
    } else if is_neg {
        format!("-{digits_part}")
    } else {
        digits_part
    }
}
#[derive(Clone, Debug)]
pub struct SpanLexicon {
    span_id_set: HashSet<String>,
    global_numbers: HashSet<String>,
    global_raw_numbers: HashSet<String>,
    global_identifiers: HashSet<String>,
    per_span_numbers: HashMap<String, HashSet<String>>,
    per_span_raw_numbers: HashMap<String, HashSet<String>>,
    per_span_identifiers: HashMap<String, HashSet<String>>,
}

impl SpanLexicon {
    /// Build a [`SpanLexicon`] from active [`GroundedSpanInput`] items.
    pub fn build<T: Tokenizer>(_: &T, spans: &[GroundedSpanInput]) -> Self {
        let mut span_id_set = HashSet::with_capacity(spans.len());
        let mut global_numbers = HashSet::new();
        let mut global_raw_numbers = HashSet::new();
        let mut global_identifiers = HashSet::new();
        let mut per_span_numbers: HashMap<String, HashSet<String>> = HashMap::new();
        let mut per_span_raw_numbers: HashMap<String, HashSet<String>> = HashMap::new();
        let mut per_span_identifiers: HashMap<String, HashSet<String>> = HashMap::new();
        for span in spans {
            let sid = normalize_span_id(&span.span_id);
            span_id_set.insert(sid.clone());
            let span_num_entry = per_span_numbers.entry(sid.clone()).or_default();
            let span_raw_num_entry = per_span_raw_numbers.entry(sid.clone()).or_default();
            for (raw_surf, norm_key) in extract_numeric_literals_with_keys(&span.verbatim_text) {
                let bare_digits = extract_signed_bare_number(&raw_surf, &norm_key);
                if !bare_digits.is_empty() {
                    global_raw_numbers.insert(bare_digits.clone());
                    span_raw_num_entry.insert(bare_digits);
                }
                global_numbers.insert(norm_key.clone());
                span_num_entry.insert(norm_key);
            }

            let span_id_entry = per_span_identifiers.entry(sid).or_default();
            for ident in extract_technical_identifiers(&span.verbatim_text) {
                global_identifiers.insert(ident.clone());
                span_id_entry.insert(ident.clone());
                if ident.contains("::") {
                    for part in ident.split("::") {
                        if is_technical_identifier(part) {
                            global_identifiers.insert(part.to_string());
                            span_id_entry.insert(part.to_string());
                        }
                    }
                }
            }
        }
        Self {
            span_id_set,
            global_numbers,
            global_raw_numbers,
            global_identifiers,
            per_span_numbers,
            per_span_raw_numbers,
            per_span_identifiers,
        }
    }
    #[inline]
    pub fn contains_span_id(&self, span_id: &str) -> bool {
        self.span_id_set.contains(&normalize_span_id(span_id))
    }

    pub fn is_number_grounded_in_span(&self, span_id: &str, norm_num: &str) -> bool {
        let sid = normalize_span_id(span_id);
        if self
            .per_span_numbers
            .get(&sid)
            .is_some_and(|set| set.contains(norm_num))
        {
            return true;
        }
        let claim_is_unitless = !norm_num.is_empty()
            && norm_num
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '/' | ':'));
        claim_is_unitless
            && self
                .per_span_raw_numbers
                .get(&sid)
                .is_some_and(|set| set.contains(norm_num))
    }

    pub fn is_number_grounded_globally(&self, norm_num: &str) -> bool {
        if self.global_numbers.contains(norm_num) {
            return true;
        }
        let claim_is_unitless = !norm_num.is_empty()
            && norm_num
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '/' | ':'));
        claim_is_unitless && self.global_raw_numbers.contains(norm_num)
    }

    pub fn is_identifier_grounded_in_span(&self, span_id: &str, ident: &str) -> bool {
        let sid = normalize_span_id(span_id);
        self.per_span_identifiers
            .get(&sid)
            .is_some_and(|set| set.contains(ident))
    }

    #[inline]
    pub fn is_identifier_grounded_globally(&self, ident: &str) -> bool {
        self.global_identifiers.contains(ident)
    }
}
