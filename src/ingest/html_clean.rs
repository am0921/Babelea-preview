/// Maximum lookahead bytes when scanning an `&...;` HTML character reference (bounds worst-case
/// runtime strictly to $O(|\text{HTML}|)$ even on inputs packed with unterminated `&` bytes).
const MAX_ENTITY_LOOKAHEAD: usize = 12;

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SuppressedContainer {
    Nav = 0,
    Footer = 1,
    Aside = 2,
    Svg = 3,
    Noscript = 4,
    Template = 5,
    Select = 6,
}

#[derive(Default)]
struct BlockAccumulator {
    buf: String,
    last_was_space: bool,
    pending_inline_gap: bool,
    text_bytes: usize,
    tag_bytes: usize,
    anchor_text_bytes: usize,
    punct_count: usize,
    is_heading: bool,
    contains_math: bool,
}

impl BlockAccumulator {
    fn reset(&mut self) {
        self.buf.clear();
        self.last_was_space = false;
        self.pending_inline_gap = false;
        self.text_bytes = 0;
        self.tag_bytes = 0;
        self.anchor_text_bytes = 0;
        self.punct_count = 0;
        self.is_heading = false;
        self.contains_math = false;
    }

    #[inline]
    fn request_inline_gap(&mut self) {
        if !self.buf.is_empty() && !self.last_was_space {
            self.pending_inline_gap = true;
        }
    }

    fn push_char(&mut self, ch: char, in_anchor: bool) {
        if ch.is_whitespace() || ch == '\u{00a0}' {
            self.pending_inline_gap = false;
            if !self.buf.is_empty() && !self.last_was_space {
                self.buf.push(' ');
                self.last_was_space = true;
            }
            return;
        }
        if ch.is_control() {
            return;
        }
        if self.pending_inline_gap {
            self.pending_inline_gap = false;
            if !self.buf.is_empty()
                && !self.last_was_space
                && !is_closing_or_prose_punct(ch)
                && !self
                    .buf
                    .chars()
                    .next_back()
                    .is_some_and(is_opening_bracket_char)
            {
                self.buf.push(' ');
            }
        }
        let ulen = ch.len_utf8();
        self.buf.push(ch);
        self.last_was_space = false;
        self.text_bytes += ulen;
        if in_anchor {
            self.anchor_text_bytes += ulen;
        }
        if is_prose_punctuation(ch) {
            self.punct_count += 1;
        }
    }

    fn push_text_slice(&mut self, s: &str, in_anchor: bool) {
        for ch in s.chars() {
            self.push_char(ch, in_anchor);
        }
    }

    fn flush_into(&mut self, out_blocks: &mut Vec<String>, saw_html_markup: bool) {
        let trimmed = self.buf.trim();
        if trimmed.is_empty() || self.text_bytes == 0 {
            self.reset();
            return;
        }

        if !self.is_boilerplate(saw_html_markup) {
            out_blocks.push(trimmed.to_string());
        }
        self.reset();
    }

    fn is_boilerplate(&self, saw_html_markup: bool) -> bool {
        if !saw_html_markup || self.contains_math {
            return false;
        }

        let tb = self.text_bytes;
        let mb = self.tag_bytes;
        let total = (tb + mb).max(1);
        let text_to_tag_density = (tb as f64) / (total as f64);
        let anchor_ratio = (self.anchor_text_bytes as f64) / (tb.max(1) as f64);
        let punct_density = (self.punct_count as f64) / (tb.max(1) as f64);

        // 1. Link-heavy menu / breadcrumb clusters lacking prose punctuation.
        if anchor_ratio > 0.65 && self.punct_count == 0 {
            return true;
        }
        if anchor_ratio > 0.80 && punct_density < 0.015 {
            return true;
        }

        // 2. Tag-soup / UI widget blocks with low text-to-tag byte density.
        if !self.is_heading && mb > 0 {
            if text_to_tag_density < 0.16 {
                return true;
            }
            if text_to_tag_density < 0.30 && self.punct_count == 0 {
                return true;
            }
        }

        // 3. Short zero-punctuation UI chrome labels (buttons, cookie toggles, menu tabs).
        !self.is_heading && self.punct_count == 0 && tb < 24 && mb >= tb
    }
}

#[inline]
fn is_prose_punctuation(ch: char) -> bool {
    matches!(
        ch,
        '.' | ',' | ';' | ':' | '!' | '?' | '。' | '、' | '！' | '？' | '；' | '：'
    )
}

#[inline]
fn is_closing_or_prose_punct(ch: char) -> bool {
    is_prose_punctuation(ch) || matches!(ch, ')' | ']' | '}' | '）' | '」' | '』' | '】')
}

#[inline]
fn is_opening_bracket_char(ch: char) -> bool {
    matches!(ch, '(' | '[' | '{' | '（' | '「' | '『' | '【')
}

/// Extract clean prose body paragraphs from `raw` HTML in strict $O(|\text{HTML}|)$ linear time
/// with zero regexes, zero external dependencies, and zero panic risk on arbitrary UTF-8 or
/// malformed markup.
///
/// Strips `<!-- ... -->` comments, `<script>`, `<style>`, `<nav>`, `<footer>`, `<aside>`, `<svg>`,
/// `<noscript>`, and `<template>` subtrees, decodes named and numeric HTML entities (`&amp;`,
/// `&lt;`, `&gt;`, `&quot;`, `&#...;`, `&#x...;`), and filters boilerplate menus/widgets using
/// text-to-tag byte density and punctuation density.
pub fn extract_clean_body_from_html(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }

    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let mut saw_html_markup = false;
    let mut suppressed_stack: Vec<SuppressedContainer> = Vec::new();
    let mut suppressed_counts = [0usize; 7];
    let mut aria_hidden_root = [0u8; 16];
    let mut aria_hidden_root_len: usize = 0;
    let mut aria_hidden_depth: usize = 0;
    let mut anchor_depth: usize = 0;
    let mut badge_span_depth: usize = 0;
    let mut pending_wrapper_tag_bytes: usize = 0;
    let mut block = BlockAccumulator::default();
    let mut out_blocks: Vec<String> = Vec::new();

    while i < len {
        let b = bytes[i];
        if b == b'<' {
            // Comment `<!-- ... -->`
            if i + 4 <= len && &bytes[i..i + 4] == b"<!--" {
                saw_html_markup = true;
                i += 4;
                while i + 3 <= len && &bytes[i..i + 3] != b"-->" {
                    i += 1;
                }
                i = if i + 3 <= len { i + 3 } else { len };
                continue;
            }

            // CDATA `<![CDATA[ ... ]]>`
            if i + 9 <= len && bytes[i..i + 9].eq_ignore_ascii_case(b"<![cdata[") {
                saw_html_markup = true;
                let start = i + 9;
                let mut cur = start;
                while cur + 3 <= len && &bytes[cur..cur + 3] != b"]]>" {
                    cur += 1;
                }
                let found_close = cur + 3 <= len;
                if suppressed_stack.is_empty() && aria_hidden_depth == 0 {
                    let content_end = if found_close { cur } else { len };
                    block.push_text_slice(&raw[start..content_end], anchor_depth > 0);
                }
                i = if found_close { cur + 3 } else { len };
                continue;
            }

            // Declaration `<!DOCTYPE ...>` or processing instruction `<?...?>`
            if i + 2 <= len && (bytes[i + 1] == b'!' || bytes[i + 1] == b'?') {
                saw_html_markup = true;
                i = scan_tag_end(bytes, i + 2);
                continue;
            }

            // Verify real HTML tag start (`<tag` or `</tag`), preserving literal `<` in math/prose.
            let is_closing =
                i + 2 < len && bytes[i + 1] == b'/' && bytes[i + 2].is_ascii_alphabetic();
            let is_opening = i + 1 < len && bytes[i + 1].is_ascii_alphabetic();
            if !is_closing && !is_opening {
                if suppressed_stack.is_empty() && aria_hidden_depth == 0 {
                    block.push_char('<', anchor_depth > 0);
                }
                i += 1;
                continue;
            }

            saw_html_markup = true;
            let tag_start = i;
            let name_start = if is_closing { i + 2 } else { i + 1 };
            let mut name_end = name_start;
            while name_end < len
                && (bytes[name_end].is_ascii_alphanumeric()
                    || bytes[name_end] == b'-'
                    || bytes[name_end] == b':')
            {
                name_end += 1;
            }

            let mut lower_name_buf = [0u8; 16];
            let name_len = (name_end - name_start).min(lower_name_buf.len());
            for k in 0..name_len {
                lower_name_buf[k] = bytes[name_start + k].to_ascii_lowercase();
            }
            let tag_name = std::str::from_utf8(&lower_name_buf[..name_len]).unwrap_or("");

            let tag_end = scan_tag_end(bytes, name_end);
            let tag_byte_len = tag_end - tag_start;
            let self_closing = !is_closing
                && (is_void_html_element(tag_name)
                    || ends_with_self_close(bytes, name_end, tag_end));

            // Raw-text elements `<script>` and `<style>` close strictly at matching `</script>` / `</style>`.
            if !is_closing && !self_closing && (tag_name == "script" || tag_name == "style") {
                i = skip_raw_text_element(bytes, tag_end, tag_name.as_bytes());
                continue;
            }

            if let Some(sup_kind) = classify_suppressed_container(tag_name) {
                if is_closing {
                    if suppressed_counts[sup_kind as usize] > 0 {
                        while let Some(popped) = suppressed_stack.pop() {
                            suppressed_counts[popped as usize] -= 1;
                            if popped == sup_kind {
                                break;
                            }
                        }
                    }
                } else if !self_closing {
                    aria_hidden_depth = 0;
                    badge_span_depth = 0;
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    pending_wrapper_tag_bytes = 0;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                    suppressed_counts[sup_kind as usize] += 1;
                    suppressed_stack.push(sup_kind);
                }
                i = tag_end;
                continue;
            }

            if !suppressed_stack.is_empty() {
                i = tag_end;
                continue;
            }

            // Suppress `aria-hidden="true"` visual duplicate subtrees (e.g. KaTeX `<span class="katex-html" aria-hidden="true">`).
            if aria_hidden_depth > 0 {
                if lower_name_buf[..name_len] == aria_hidden_root[..aria_hidden_root_len] {
                    if is_closing {
                        aria_hidden_depth -= 1;
                    } else if !self_closing {
                        aria_hidden_depth += 1;
                    }
                } else if is_closing && (is_heading_element(tag_name) || is_block_element(tag_name))
                {
                    // Guard against malformed unclosed inline `<span aria-hidden="true">` swallowing following blocks.
                    aria_hidden_depth = 0;
                }
                if aria_hidden_depth > 0
                    || lower_name_buf[..name_len] == aria_hidden_root[..aria_hidden_root_len]
                {
                    i = tag_end;
                    continue;
                }
            } else if !is_closing
                && !self_closing
                && has_aria_hidden_true(&bytes[name_end..tag_end])
            {
                aria_hidden_root[..name_len].copy_from_slice(&lower_name_buf[..name_len]);
                aria_hidden_root_len = name_len;
                aria_hidden_depth = 1;
                i = tag_end;
                continue;
            }

            // Canonical `<math ...>...</math>` extraction: emit `$LaTeX$` / `$$LaTeX$$` once from
            // `alttext` (ar5iv/LaTeXML) or `<annotation encoding="application/x-tex">` (KaTeX/MathJax),
            // falling back to visible MathML text tokens without tripling formulas or inflating tag bytes.
            if !is_closing && tag_name == "math" {
                let (math_tex, next_pos) = extract_math_element_text(raw, name_end, tag_end);
                if let Some(rendered_math) = math_tex {
                    if pending_wrapper_tag_bytes > 0 {
                        block.tag_bytes += pending_wrapper_tag_bytes;
                        pending_wrapper_tag_bytes = 0;
                    }
                    block.tag_bytes += 6;
                    block.contains_math = true;
                    block.push_text_slice(&rendered_math, anchor_depth > 0);
                }
                i = next_pos;
                continue;
            }

            if tag_name == "a" {
                block.tag_bytes += tag_byte_len;
                block.request_inline_gap();
                if is_closing {
                    anchor_depth = anchor_depth.saturating_sub(1);
                } else if !self_closing {
                    anchor_depth += 1;
                }
            } else if is_heading_element(tag_name) {
                badge_span_depth = 0;
                if is_closing {
                    block.flush_into(&mut out_blocks, saw_html_markup);
                } else {
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    pending_wrapper_tag_bytes = 0;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                    block.is_heading = true;
                }
            } else if is_block_element(tag_name) {
                badge_span_depth = 0;
                if is_closing {
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    pending_wrapper_tag_bytes = 0;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                } else {
                    block.tag_bytes += pending_wrapper_tag_bytes;
                    block.flush_into(&mut out_blocks, saw_html_markup);
                    // Only penalize heavily attributed block wrappers (e.g. `class="cta-banner"`),
                    // keeping bare `<p>` / `<div>` wrappers neutral.
                    pending_wrapper_tag_bytes = tag_byte_len.saturating_sub(8);
                }
            } else if is_inline_gap_element(tag_name) {
                block.tag_bytes += tag_byte_len;
                block.request_inline_gap();
            } else if tag_name == "span" {
                if is_closing {
                    if badge_span_depth > 0 {
                        badge_span_depth -= 1;
                        block.request_inline_gap();
                    }
                    block.tag_bytes += 2;
                } else {
                    let attrs = &bytes[name_end..tag_end];
                    if is_math_wrapper_attrs(attrs) {
                        block.tag_bytes += 1;
                    } else if is_badge_or_titled_attrs(attrs) {
                        block.tag_bytes += tag_byte_len.min(16);
                        block.request_inline_gap();
                        if !self_closing {
                            badge_span_depth += 1;
                        }
                    } else {
                        block.tag_bytes += tag_byte_len;
                    }
                }
            } else {
                block.tag_bytes += tag_byte_len;
            }

            i = tag_end;
            continue;
        }

        if b == b'&' {
            if suppressed_stack.is_empty() && aria_hidden_depth == 0 {
                if let Some((decoded_ch, consumed)) = decode_html_entity(&bytes[i..]) {
                    block.push_char(decoded_ch, anchor_depth > 0);
                    i += consumed;
                    continue;
                }
                block.push_char('&', anchor_depth > 0);
            }
            i += 1;
            continue;
        }

        // Fast contiguous slice scan up to next `<` or `&` (both ASCII, so `i..run_end` is always
        // a valid UTF-8 boundary).
        let run_start = i;
        i += 1;
        while i < len && bytes[i] != b'<' && bytes[i] != b'&' {
            i += 1;
        }
        if suppressed_stack.is_empty() && aria_hidden_depth == 0 {
            if pending_wrapper_tag_bytes > 0 {
                block.tag_bytes += pending_wrapper_tag_bytes;
                pending_wrapper_tag_bytes = 0;
            }
            block.push_text_slice(&raw[run_start..i], anchor_depth > 0);
        }
    }

    block.tag_bytes += pending_wrapper_tag_bytes;
    block.flush_into(&mut out_blocks, saw_html_markup);
    out_blocks.join("\n")
}

#[inline]
fn scan_tag_end(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    let mut quote: u8 = 0;
    while pos < len {
        let c = bytes[pos];
        if quote != 0 {
            if c == quote {
                quote = 0;
            }
        } else if c == b'"' || c == b'\'' {
            quote = c;
        } else if c == b'>' {
            return pos + 1;
        }
        pos += 1;
    }
    len
}

#[inline]
fn ends_with_self_close(bytes: &[u8], attr_start: usize, tag_end: usize) -> bool {
    if tag_end == 0 || tag_end <= attr_start || bytes.get(tag_end - 1) != Some(&b'>') {
        return false;
    }
    let mut k = tag_end - 1;
    while k > attr_start && bytes[k - 1].is_ascii_whitespace() {
        k -= 1;
    }
    k > attr_start && bytes[k - 1] == b'/'
}

fn skip_raw_text_element(bytes: &[u8], mut pos: usize, tag_lower: &[u8]) -> usize {
    let len = bytes.len();
    let tlen = tag_lower.len();
    while pos < len {
        if bytes[pos] == b'<'
            && pos + 2 + tlen <= len
            && bytes[pos + 1] == b'/'
            && bytes[pos + 2..pos + 2 + tlen].eq_ignore_ascii_case(tag_lower)
        {
            let after = pos + 2 + tlen;
            if after < len && (bytes[after] == b'>' || bytes[after].is_ascii_whitespace()) {
                return scan_tag_end(bytes, after);
            }
        }
        pos += 1;
    }
    len
}

#[inline]
fn classify_suppressed_container(tag_name: &str) -> Option<SuppressedContainer> {
    match tag_name {
        "nav" => Some(SuppressedContainer::Nav),
        "footer" => Some(SuppressedContainer::Footer),
        "aside" => Some(SuppressedContainer::Aside),
        "svg" => Some(SuppressedContainer::Svg),
        "noscript" => Some(SuppressedContainer::Noscript),
        "template" => Some(SuppressedContainer::Template),
        "select" => Some(SuppressedContainer::Select),
        _ => None,
    }
}

#[inline]
fn is_inline_gap_element(tag_name: &str) -> bool {
    matches!(tag_name, "button" | "option" | "label" | "time")
}

/// Extract the unquoted or quoted value of `target_attr` (ASCII lowercase) from a tag attribute
/// slice `bytes` (`&raw.as_bytes()[name_end..tag_end]`) in linear time.
fn find_html_attr_value<'a>(attr_bytes: &'a [u8], target_attr_lower: &[u8]) -> Option<&'a [u8]> {
    let n = attr_bytes.len();
    let mut p = 0usize;
    while p < n {
        while p < n
            && (attr_bytes[p].is_ascii_whitespace()
                || attr_bytes[p] == b'/'
                || attr_bytes[p] == b'>')
        {
            p += 1;
        }
        if p >= n {
            break;
        }
        let name_s = p;
        while p < n
            && !attr_bytes[p].is_ascii_whitespace()
            && attr_bytes[p] != b'='
            && attr_bytes[p] != b'>'
            && attr_bytes[p] != b'/'
        {
            p += 1;
        }
        let attr_name = &attr_bytes[name_s..p];
        while p < n && attr_bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if p < n && attr_bytes[p] == b'=' {
            p += 1;
            while p < n && attr_bytes[p].is_ascii_whitespace() {
                p += 1;
            }
            let val_slice = if p < n && (attr_bytes[p] == b'"' || attr_bytes[p] == b'\'') {
                let q = attr_bytes[p];
                p += 1;
                let vs = p;
                while p < n && attr_bytes[p] != q {
                    p += 1;
                }
                let ve = p;
                if p < n {
                    p += 1;
                }
                &attr_bytes[vs..ve]
            } else {
                let vs = p;
                while p < n
                    && !attr_bytes[p].is_ascii_whitespace()
                    && attr_bytes[p] != b'>'
                    && attr_bytes[p] != b'/'
                {
                    p += 1;
                }
                &attr_bytes[vs..p]
            };
            if attr_name.eq_ignore_ascii_case(target_attr_lower) {
                return Some(val_slice);
            }
        } else if attr_name.eq_ignore_ascii_case(target_attr_lower) {
            return Some(&[]);
        }
    }
    None
}

#[inline]
fn has_aria_hidden_true(attr_bytes: &[u8]) -> bool {
    find_html_attr_value(attr_bytes, b"aria-hidden")
        .is_some_and(|v| v.trim_ascii().eq_ignore_ascii_case(b"true"))
}

#[inline]
fn is_math_wrapper_attrs(attr_bytes: &[u8]) -> bool {
    let Some(cls) = find_html_attr_value(attr_bytes, b"class") else {
        return false;
    };
    cls.split(|b| b.is_ascii_whitespace()).any(|tok| {
        tok.eq_ignore_ascii_case(b"katex")
            || tok.eq_ignore_ascii_case(b"katex-mathml")
            || tok.eq_ignore_ascii_case(b"katex-display")
            || tok.eq_ignore_ascii_case(b"math")
            || tok.eq_ignore_ascii_case(b"math-inline")
            || tok.eq_ignore_ascii_case(b"math-display")
            || tok.eq_ignore_ascii_case(b"ltx_Math")
    })
}

#[inline]
fn is_badge_or_titled_attrs(attr_bytes: &[u8]) -> bool {
    if find_html_attr_value(attr_bytes, b"title").is_some_and(|v| !v.is_empty()) {
        return true;
    }
    let Some(cls) = find_html_attr_value(attr_bytes, b"class") else {
        return false;
    };
    cls.split(|b| b.is_ascii_whitespace()).any(|tok| {
        tok.eq_ignore_ascii_case(b"tag")
            || tok.eq_ignore_ascii_case(b"badge")
            || tok.eq_ignore_ascii_case(b"pill")
            || tok.eq_ignore_ascii_case(b"chip")
            || tok.eq_ignore_ascii_case(b"btn")
            || tok.eq_ignore_ascii_case(b"button")
    })
}

fn decode_entities_and_collapse_ws(raw_slice: &str) -> String {
    let bytes = raw_slice.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut last_space = true;
    let mut p = 0usize;
    while p < len {
        if bytes[p] == b'&' {
            if let Some((ch, consumed)) = decode_html_entity(&bytes[p..]) {
                if ch.is_whitespace() || ch == '\u{00a0}' {
                    if !last_space {
                        out.push(' ');
                        last_space = true;
                    }
                } else if !ch.is_control() {
                    out.push(ch);
                    last_space = false;
                }
                p += consumed;
                continue;
            }
        }
        let Some(ch) = raw_slice[p..].chars().next() else {
            break;
        };
        if ch.is_whitespace() || ch == '\u{00a0}' {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
        } else if !ch.is_control() {
            out.push(ch);
            last_space = false;
        }
        p += ch.len_utf8();
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Linear-time `<math ...>...</math>` extractor returning canonical `$LaTeX$` / `$$LaTeX$$`
/// (from `alttext` or `<annotation encoding="application/x-tex">`) or deduplicated MathML text,
/// along with the byte index immediately past `</math>`.
fn extract_math_element_text(
    raw: &str,
    math_attr_start: usize,
    math_open_end: usize,
) -> (Option<String>, usize) {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let math_attrs = &bytes[math_attr_start..math_open_end];
    let is_display = find_html_attr_value(math_attrs, b"display")
        .is_some_and(|v| v.trim_ascii().eq_ignore_ascii_case(b"block"))
        || find_html_attr_value(math_attrs, b"mode")
            .is_some_and(|v| v.trim_ascii().eq_ignore_ascii_case(b"display"));

    let alttext_tex = find_html_attr_value(math_attrs, b"alttext")
        .and_then(|v| std::str::from_utf8(v).ok())
        .map(decode_entities_and_collapse_ws)
        .filter(|s| !s.is_empty());

    // Scan linearly to matching `</math>`, simultaneously locating any TeX `<annotation>`
    // and collecting fallback visible MathML text outside `<annotation*>` subtrees.
    let mut depth = usize::from(!ends_with_self_close(bytes, math_attr_start, math_open_end));
    let mut pos = math_open_end;
    let mut tex_annotation: Option<String> = None;
    let mut fallback_text = String::new();
    let mut skip_annot_depth = 0usize;

    while depth > 0 && pos < len {
        if bytes[pos] == b'<' {
            if pos + 4 <= len && &bytes[pos..pos + 4] == b"<!--" {
                pos += 4;
                while pos + 3 <= len && &bytes[pos..pos + 3] != b"-->" {
                    pos += 1;
                }
                pos = if pos + 3 <= len { pos + 3 } else { len };
                continue;
            }
            let is_close =
                pos + 2 < len && bytes[pos + 1] == b'/' && bytes[pos + 2].is_ascii_alphabetic();
            let is_open = pos + 1 < len && bytes[pos + 1].is_ascii_alphabetic();
            if is_close || is_open {
                let ns = if is_close { pos + 2 } else { pos + 1 };
                let mut ne = ns;
                while ne < len
                    && (bytes[ne].is_ascii_alphanumeric() || bytes[ne] == b'-' || bytes[ne] == b':')
                {
                    ne += 1;
                }
                let local_ns = bytes[ns..ne]
                    .iter()
                    .rposition(|&c| c == b':')
                    .map_or(ns, |k| ns + k + 1);
                let local_name = &bytes[local_ns..ne];
                let te = scan_tag_end(bytes, ne);
                let self_close = !is_close && ends_with_self_close(bytes, ne, te);

                if local_name.eq_ignore_ascii_case(b"math") {
                    if is_close {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            pos = te;
                            break;
                        }
                    } else if !self_close {
                        depth += 1;
                    }
                    pos = te;
                    continue;
                }

                if local_name.eq_ignore_ascii_case(b"annotation")
                    || local_name.eq_ignore_ascii_case(b"annotation-xml")
                {
                    if is_close {
                        skip_annot_depth = skip_annot_depth.saturating_sub(1);
                        pos = te;
                        continue;
                    }
                    if local_name.eq_ignore_ascii_case(b"annotation")
                        && tex_annotation.is_none()
                        && !self_close
                    {
                        let enc = find_html_attr_value(&bytes[ne..te], b"encoding");
                        let is_tex = enc.is_some_and(|v| {
                            let vt = v.trim_ascii();
                            vt.eq_ignore_ascii_case(b"application/x-tex")
                                || vt.eq_ignore_ascii_case(b"application/x-latex")
                                || vt.eq_ignore_ascii_case(b"tex")
                                || vt.eq_ignore_ascii_case(b"latex")
                        });
                        if is_tex {
                            // Scan linearly to `</annotation>`
                            let content_s = te;
                            let mut cur = te;
                            let mut content_e = len;
                            let mut after_close = len;
                            while cur < len {
                                if bytes[cur] == b'<' && cur + 2 < len && bytes[cur + 1] == b'/' {
                                    let cns = cur + 2;
                                    let mut cne = cns;
                                    while cne < len
                                        && (bytes[cne].is_ascii_alphanumeric()
                                            || bytes[cne] == b'-'
                                            || bytes[cne] == b':')
                                    {
                                        cne += 1;
                                    }
                                    let clocal_ns = bytes[cns..cne]
                                        .iter()
                                        .rposition(|&c| c == b':')
                                        .map_or(cns, |k| cns + k + 1);
                                    if bytes[clocal_ns..cne].eq_ignore_ascii_case(b"annotation") {
                                        content_e = cur;
                                        after_close = scan_tag_end(bytes, cne);
                                        break;
                                    }
                                }
                                cur += 1;
                            }
                            let decoded =
                                decode_entities_and_collapse_ws(&raw[content_s..content_e]);
                            if !decoded.is_empty() {
                                tex_annotation = Some(decoded);
                            }
                            pos = after_close;
                            continue;
                        }
                    }
                    if !self_close {
                        skip_annot_depth += 1;
                    }
                    pos = te;
                    continue;
                }

                pos = te;
                continue;
            }
        }

        let run_s = pos;
        pos += 1;
        while pos < len && bytes[pos] != b'<' {
            pos += 1;
        }
        if skip_annot_depth == 0 && alttext_tex.is_none() && tex_annotation.is_none() {
            let piece = decode_entities_and_collapse_ws(&raw[run_s..pos]);
            if !piece.is_empty() {
                fallback_text.push_str(&piece);
            }
        }
    }

    if let Some(tex) = alttext_tex.or(tex_annotation) {
        let clean_tex = tex.trim_matches('$').trim();
        if clean_tex.is_empty() {
            return (None, pos);
        }
        let wrapped = if is_display {
            format!("$${clean_tex}$$")
        } else {
            format!("${clean_tex}$")
        };
        return (Some(wrapped), pos);
    }

    let fb = fallback_text.trim();
    if fb.is_empty() {
        (None, pos)
    } else {
        (Some(fb.to_string()), pos)
    }
}

#[inline]
fn is_heading_element(tag_name: &str) -> bool {
    matches!(tag_name, "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "title")
}

#[inline]
fn is_void_html_element(tag_name: &str) -> bool {
    matches!(
        tag_name,
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

#[inline]
fn is_block_element(tag_name: &str) -> bool {
    matches!(
        tag_name,
        "article"
            | "blockquote"
            | "br"
            | "dd"
            | "div"
            | "dl"
            | "dt"
            | "figcaption"
            | "figure"
            | "form"
            | "header"
            | "hr"
            | "li"
            | "main"
            | "ol"
            | "p"
            | "pre"
            | "section"
            | "table"
            | "tbody"
            | "td"
            | "th"
            | "thead"
            | "tr"
            | "ul"
    )
}

fn decode_html_entity(slice: &[u8]) -> Option<(char, usize)> {
    let max_scan = slice.len().min(MAX_ENTITY_LOOKAHEAD);
    if max_scan < 3 || slice[0] != b'&' {
        return None;
    }
    let semi = slice[1..max_scan].iter().position(|&b| b == b';')? + 1;
    let body = &slice[1..semi];
    if body.is_empty() {
        return None;
    }

    let decoded = if body[0] == b'#' {
        let num_body = &body[1..];
        if num_body.is_empty() {
            return None;
        }
        let code = if num_body[0] == b'x' || num_body[0] == b'X' {
            let hex = std::str::from_utf8(&num_body[1..]).ok()?;
            if hex.is_empty() {
                return None;
            }
            u32::from_str_radix(hex, 16).ok()?
        } else {
            let dec = std::str::from_utf8(num_body).ok()?;
            dec.parse::<u32>().ok()?
        };
        if code == 0 {
            return None;
        }
        char::from_u32(code)?
    } else if body.eq_ignore_ascii_case(b"amp") {
        '&'
    } else if body.eq_ignore_ascii_case(b"lt") {
        '<'
    } else if body.eq_ignore_ascii_case(b"gt") {
        '>'
    } else if body.eq_ignore_ascii_case(b"quot") {
        '"'
    } else if body.eq_ignore_ascii_case(b"apos") {
        '\''
    } else if body.eq_ignore_ascii_case(b"nbsp") {
        ' '
    } else if body.eq_ignore_ascii_case(b"ndash") {
        '\u{2013}'
    } else if body.eq_ignore_ascii_case(b"mdash") {
        '\u{2014}'
    } else if body.eq_ignore_ascii_case(b"copy") {
        '\u{00a9}'
    } else if body.eq_ignore_ascii_case(b"reg") {
        '\u{00ae}'
    } else {
        return None;
    };

    Some((decoded, semi + 1))
}
fn valid_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 160
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_:./+".contains(&c))
}

fn claim_environment(classes: &str) -> Option<&str> {
    classes
        .split_ascii_whitespace()
        .filter_map(|c| c.strip_prefix("ltx_theorem_"))
        .find(|v| {
            matches!(
                *v,
                "theorem"
                    | "lemma"
                    | "assumption"
                    | "definition"
                    | "property"
                    | "proposition"
                    | "conjecture"
                    | "claim"
                    | "hypothesis"
                    | "example"
                    | "remark"
                    | "fact"
                    | "corollary"
            )
        })
        .or_else(|| {
            classes
                .split_ascii_whitespace()
                .any(|c| c == "ltx_theorem")
                .then_some("theorem")
        })
}

fn research_attr<'a>(attrs: &'a [u8], name: &[u8]) -> &'a str {
    find_html_attr_value(attrs, name)
        .and_then(|v| std::str::from_utf8(v).ok())
        .unwrap_or("")
}

// Consume one tag at '<'. Ignore an incomplete trailing comment or tag.
// The caller still rejects any open proof or theorem at EOF.
fn research_tag(raw: &str, cursor: &mut usize) -> Option<(String, bool, usize)> {
    let bytes = raw.as_bytes();
    if let Some(comment) = raw[*cursor..].strip_prefix("<!--") {
        *cursor = comment.find("-->").map_or(raw.len(), |n| *cursor + n + 7);
        return None;
    }
    let start = *cursor + 1;
    let end = scan_tag_end(bytes, start);
    *cursor = end;
    if bytes.get(end - 1) != Some(&b'>') {
        return None;
    }
    let closing = bytes[start] == b'/';
    let name = start + usize::from(closing);
    let a = name
        + bytes[name..end]
            .iter()
            .take_while(|c| c.is_ascii_alphanumeric() || **c == b'-')
            .count();
    let tag = raw[name..a].to_ascii_lowercase();
    if tag.is_empty() {
        return None;
    }
    if !closing && matches!(tag.as_str(), "script" | "style") {
        *cursor = skip_raw_text_element(bytes, end, tag.as_bytes());
        return None;
    }
    Some((tag, closing, a))
}

// Research-only converter. Reuse the production tag/attribute, entity and MathML readers.
pub(crate) fn research_html(raw: &str) -> Result<String, String> {
    if raw.len() > 16 * 1024 * 1024 {
        return Err("oversize HTML".into());
    }
    if !raw.contains("ltx_")
        && !raw.contains("katex")
        && !(1..=6).any(|i| raw.contains(&format!("<h{i}")))
    {
        return Ok(extract_clean_body_from_html(raw));
    }
    let bytes = raw.as_bytes();
    // One pass over tags (including forward targets), skipping raw text and
    // comments exactly as in the rendering pass. Borrow ids from the input.
    let mut claim_env_ids = std::collections::HashSet::new();
    let mut other_doc_ids = std::collections::HashSet::new();
    let mut cursor = 0;
    while let Some(off) = raw[cursor..].find('<') {
        cursor += off;
        if let Some((_, false, start)) = research_tag(raw, &mut cursor) {
            let attrs = &bytes[start..cursor];
            let id = research_attr(attrs, b"id");
            if valid_id(id) {
                if claim_environment(research_attr(attrs, b"class")).is_some() {
                    claim_env_ids.insert(id);
                } else {
                    other_doc_ids.insert(id);
                }
            }
        }
    }
    struct Frame {
        tag: String,
        end: String,
        hidden: bool,
        env: bool,
        citation: bool,
    }
    // Stop at the enclosing list/table or research block. A child list
    // must never close its parent's item, or pop a theorem/proof frame.
    fn close_sibling(stack: &mut Vec<Frame>, tag: &str, out: &mut String) {
        let (siblings, barriers): (&[&str], &[&str]) = match tag {
            "p" => (&["p"], &["div", "li", "td", "th", "dt", "dd"]),
            "li" => (&["li"], &["ul", "ol", "menu"]),
            "dt" | "dd" => (&["dt", "dd"], &["dl"]),
            "td" | "th" => (&["td", "th"], &["tr", "table"]),
            "tr" => (&["tr"], &["table", "thead", "tbody", "tfoot"]),
            _ => return,
        };
        for (i, f) in stack.iter().enumerate().rev() {
            if f.env || barriers.contains(&f.tag.as_str()) {
                break;
            }
            if siblings.contains(&f.tag.as_str()) {
                out.push_str(&f.end);
                stack.truncate(i);
                break;
            }
        }
    }
    let mut stack: Vec<Frame> = vec![];
    let mut out = String::new();
    let mut p = 0;
    while p < bytes.len() {
        if stack.len() > 128 || out.len() > 16 * 1024 * 1024 {
            return Err("HTML structural limit".into());
        }
        if bytes[p] != b'<' {
            let q = p + raw[p..].find('<').unwrap_or(raw.len() - p);
            if !stack.last().is_some_and(|s| s.hidden) {
                let s = &raw[p..q];
                if (s.starts_with(char::is_whitespace) || s.starts_with("&nbsp;"))
                    && !out.ends_with([' ', '\n'])
                {
                    out.push(' ')
                }
                out.push_str(&decode_entities_and_collapse_ws(s));
                if (s.ends_with(char::is_whitespace) || s.ends_with("&nbsp;"))
                    && !out.ends_with([' ', '\n'])
                {
                    out.push(' ')
                }
            }
            p = q;
            continue;
        }
        let Some((tag, closing, a)) = research_tag(raw, &mut p) else {
            continue;
        };
        let end = p;
        if closing {
            if let Some(j) = stack.iter().rposition(|s| s.tag == tag) {
                if stack[j + 1..].iter().any(|s| s.env) {
                    return Err("unclosed research environment".into());
                }
                out.push_str(&stack[j].end);
                stack.truncate(j)
            }
            continue;
        }
        if tag == "tr" {
            close_sibling(&mut stack, "td", &mut out);
        }
        close_sibling(&mut stack, &tag, &mut out);
        let attr = |k: &[u8]| research_attr(&bytes[a..end], k);
        let classes = attr(b"class");
        let has = |s| classes.split_ascii_whitespace().any(|z| z == s);
        let citation = tag == "cite" || has("ltx_cite") || stack.last().is_some_and(|s| s.citation);
        let mut hidden = stack.last().is_some_and(|s| s.hidden)
            || matches!(
                tag.as_str(),
                "head" | "nav" | "aside" | "footer" | "noscript" | "svg" | "template" | "button"
            )
            || has("katex-html")
            || has("ltx_role_QED")
            || attr(b"aria-hidden") == "true";
        let mut finish = String::new();
        let mut env = false;
        if !hidden {
            let e = if has("ltx_proof") {
                Some("proof")
            } else {
                claim_environment(classes)
            };
            if tag == "math" {
                let (m, q) = extract_math_element_text(raw, a, end);
                if let Some(text) = m {
                    out.push_str(&text)
                } else {
                    out.push('\u{fffd}')
                }
                p = q;
                continue;
            } else if let Some(e) = e {
                env = true;
                out.push_str(&format!("\n\\begin{{{e}}}"));
                let id = attr(b"id");
                if e != "proof" && valid_id(id) {
                    out.push_str(&format!("\\label{{{id}}}"))
                }
                finish = format!("\\end{{{e}}}\n");
            } else if is_heading_element(&tag) || (has("ltx_title") && has("ltx_runin")) {
                if has("ltx_runin") || stack.iter().any(|s| s.env) || tag == "title" {
                    hidden = true
                } else {
                    out.push('\n');
                    out.push_str(&"#".repeat((tag.as_bytes()[1] - b'0') as usize));
                    out.push(' ');
                    finish = "\n".into()
                }
            } else if tag == "a" && has("ltx_ref") && !citation {
                if let Some(id) = attr(b"href").strip_prefix('#').filter(|v| valid_id(v)) {
                    // Keep ordinary internal links and citations as prose. A
                    // dangling fragment must still reach the IR resolver.
                    if !id.starts_with("bib.")
                        && (claim_env_ids.contains(id) || !other_doc_ids.contains(id))
                    {
                        // ar5iv often places the type noun inside the anchor.
                        let cmd = if claim_env_ids.contains(id) {
                            "Cref"
                        } else {
                            "ref"
                        };
                        out.push_str(&format!("\\{cmd}{{{id}}}"));
                        hidden = true;
                    }
                }
            } else if matches!(
                tag.as_str(),
                "p" | "br" | "li" | "dt" | "dd" | "td" | "th" | "tr"
            ) {
                out.push('\n');
                finish = "\n".into()
            }
        }
        let closed = is_void_html_element(&tag) || ends_with_self_close(bytes, a, end);
        if env && closed {
            return Err("empty HTML research block".into());
        }
        if !closed {
            stack.push(Frame {
                tag,
                end: finish,
                hidden,
                env,
                citation,
            })
        }
    }
    if stack.iter().any(|f| f.env) {
        return Err("open HTML research block".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_extractor_strips_scripts_nav_comments_entities_and_boilerplate() {
        let html = r#"
        <!DOCTYPE html>
        <html>
          <head>
            <title>Babelea &amp; Sigma Architecture</title>
            <style>.nav { display: flex; } body { color: #111; }</style>
            <script>if (window.a < 10 && window.b > 2) { console.log("<div>fake</div>"); }</script>
          </head>
          <body>
            <!-- top navigation bar -->
            <nav><a href="/">Home</a> | <a href="/login">Login</a> | <a href="/pricing">Pricing</a></nav>
            <div class="cta-cookie-banner-widget" data-track="cookie-accept-123">Accept Cookies</div>
            <div class="links"><a href="/1">Docs</a> <a href="/2">Blog</a> <a href="/3">Terms</a> <a href="/4">Privacy</a></div>
            <main>
              <article>
                <h1>Babelea &quot;Sigma&quot; Release &#x3A3;</h1>
                <p>Babelea v0.3 introduces a Biba integrity trust lattice &amp; linear-time HTML extraction in &#50;&#48;&#50;&#54;.</p>
                <p>Query latency stays &lt; 2.5 ms across 64 shards &gt; baseline.</p>
              </article>
              <aside>Related links and sponsored sidebar banner</aside>
            </main>
            <svg viewBox="0 0 10 10"><text>Invisible Icon Text</text></svg>
            <footer>Copyright &copy; 2026 Example Corp. All rights reserved.</footer>
          </body>
        </html>
        "#;

        let clean = extract_clean_body_from_html(html);
        assert!(clean.contains("Babelea \"Sigma\" Release \u{03a3}"));
        assert!(clean.contains(
            "Babelea v0.3 introduces a Biba integrity trust lattice & linear-time HTML extraction in 2026."
        ));
        assert!(clean.contains("Query latency stays < 2.5 ms across 64 shards > baseline."));
        assert!(!clean.contains("console.log"));
        assert!(!clean.contains("display: flex"));
        assert!(!clean.contains("Pricing"));
        assert!(!clean.contains("Accept Cookies"));
        assert!(!clean.contains("Privacy"));
        assert!(!clean.contains("sponsored sidebar"));
        assert!(!clean.contains("Invisible Icon Text"));
        assert!(!clean.contains("All rights reserved"));
    }

    #[test]
    fn html_extractor_deduplicates_katex_mathml_and_separates_adjacent_badges() {
        let html = r#"
        <article>
          <div class="meta-bar">
            <span class="tag">AI-generated<!-- --> text</span><span class="tag tag-muted" title="Human author verification">Human understanding: <!-- -->all parts</span><a href="/search?subject=cs.CG" class="tag tag-gold">cs.CG — Computational Geometry</a><a href="/search?subject=cs.CC" class="tag">cs.CC — Computational Complexity</a>
          </div>
          <select name="subject"><option value="">Select a subject</option><option value="math.NT">math.NT</option></select>
          <p>We prove that for <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>&ge;</mo><mn>3</mn></mrow><annotation encoding="application/x-tex">n \ge 3</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="mord mathnormal">n</span><span class="mrel">≥</span><span class="mord">3</span></span></span></span>, the upper bound is <span class="katex"><span class="katex-mathml"><math><semantics><mrow><msup><mn>2</mn><mrow><mi>O</mi><mo>(</mo><mi>n</mi><mo>)</mo></mrow></msup></mrow><annotation encoding="application/x-tex">2^{O(n)}</annotation></semantics></math></span><span class="katex-html" aria-hidden="true">2O(n)</span></span> and ar5iv <math alttext="\mathcal{O}(n \log n)" display="inline"><mi>O</mi><mo>(</mo><mi>n</mi><mi>log</mi><mi>n</mi><mo>)</mo></math>.</p>
        </article>
        "#;

        let clean = extract_clean_body_from_html(html);
        assert!(
            clean.contains("AI-generated text Human understanding: all parts cs.CG — Computational Geometry cs.CC — Computational Complexity"),
            "adjacent badges/tags should be cleanly space-separated, got:\n{clean}"
        );
        assert!(
            clean.contains("We prove that for $n \\ge 3$, the upper bound is $2^{O(n)}$ and ar5iv $\\mathcal{O}(n \\log n)$."),
            "KaTeX and ar5iv <math> should normalize to single $LaTeX$ spans without triple duplication, got:\n{clean}"
        );
        assert!(!clean.contains("2O(n)2^{O(n)}"));
        assert!(!clean.contains("Select a subject"));
    }
}
