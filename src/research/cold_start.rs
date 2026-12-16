//! Ranking-only copy families. Neither evidence nor identity flows through
//! this index. Only representatives enter the bounded LSH buckets.
use super::ir::{inline_condition, Occurrence, OccurrenceRole};
use super::math_rel::{extract_relations, MathRelation};
use crate::atomize::find_inline_math_end_on_line;
use crate::crypto::Hasher256;
use crate::fact::fnv1a;
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Debug, Clone, Ord, PartialOrd, Eq, PartialEq, Hash)]
pub struct CopyKey {
    pub role: OccurrenceRole,
    pub conditions: Vec<String>,
    pub text: String,
}

/// Scope names remain in the occurrence identity. Only actual dependency
/// conditions constrain the ranking family.
pub fn copy_key(o: &Occurrence, body: &str, conditions: Vec<String>) -> CopyKey {
    CopyKey {
        role: o.role,
        conditions,
        text: normalize_sources(body),
    }
}

#[rustfmt::skip]
fn source_noun(word: &str) -> bool {
    matches!(word,
        "article" | "blog" | "bulletin" | "circular" | "citation" | "comment"
        | "digest" | "dispatch" | "document" | "edition" | "entry" | "issue"
        | "letter" | "memo" | "message" | "newsletter" | "note" | "paper"
        | "post" | "preprint" | "publication" | "reference" | "report" | "review"
        | "source" | "study" | "survey" | "thread" | "update" | "volume")
}

#[rustfmt::skip]
fn measurement_unit(word: &str) -> bool {
    matches!(word,
        "s" | "ms" | "us" | "µs" | "ns" | "min" | "h" | "g" | "kg" | "mg" | "m"
        | "cm" | "mm" | "km" | "hz" | "khz" | "mhz" | "ghz" | "kb" | "gb" | "mb"
        | "tb" | "kib" | "mib" | "gib" | "w" | "kw" | "j" | "kj" | "db" | "bits"
        | "bytes" | "steps" | "epochs" | "samples" | "seconds" | "minutes" | "hours")
}

#[rustfmt::skip]
fn reporting_verb(word: &str) -> bool {
    let lower = word.to_ascii_lowercase();
    matches!(lower.strip_suffix('s').unwrap_or(&lower),
        "argue" | "assert" | "claim" | "conclude" | "describe" | "emphasize"
        | "find" | "highlight" | "indicate" | "mention" | "note" | "observe"
        | "report" | "say" | "show" | "state" | "suggest" | "write")
}

// Accept only unsigned integer serials on publication nouns. In particular,
// don't erase arbitrary alphanumeric identifiers, signed values, decimal or
// scientific literals, or numbers inside formulas.
fn source_phrase<'a>(words: &[&'a str]) -> Option<(usize, &'a str)> {
    let head = words[0].trim_end_matches([':', ',']);
    let noun = head.trim_end_matches(|c: char| c.is_ascii_digit());
    let noun = noun.strip_suffix('#').unwrap_or(noun);
    if !source_noun(&noun.to_ascii_lowercase()) {
        return None;
    }
    let attached = head.ends_with(|c: char| c.is_ascii_digit());
    let mut end = 1;
    if !attached || words.get(1).is_some_and(|w| w.starts_with('#')) {
        let serial = words
            .get(1)?
            .trim_end_matches([':', ','])
            .trim_start_matches('#');
        if serial.is_empty() || !serial.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        end += 1;
    }
    let next = words.get(end).copied().unwrap_or("");
    if reporting_verb(next) {
        end += 1;
        if words
            .get(end)
            .is_some_and(|w| w.eq_ignore_ascii_case("that"))
        {
            end += 1;
        }
    } else if !words[end - 1].ends_with([':', ',']) {
        // Without a reporting clause or punctuation, require an explicit
        // serial marker. A plain name such as "model report32" can be an ID.
        let unit = next
            .trim_end_matches(['.', ',', ';', ':'])
            .to_ascii_lowercase();
        if !words[end - 1].contains('#')
            || !next.starts_with(char::is_alphabetic)
            || measurement_unit(&unit)
        {
            return None;
        }
    }
    Some((end, noun))
}

fn normalize_sources(body: &str) -> String {
    let words: Vec<_> = body.split_whitespace().collect();
    let mut out: Vec<&str> = Vec::with_capacity(words.len());
    let mut i = 0;
    let mut math_end = 0usize;
    while i < words.len() {
        let word = words[i];
        let offset = word.as_ptr() as usize - body.as_ptr() as usize;
        // Skip already consumed interiors, including display math spanning words.
        let skip = math_end.saturating_sub(offset).min(word.len());
        for (j, _) in word[skip..].match_indices('$') {
            let pos = offset + skip + j;
            if pos >= math_end {
                math_end = find_inline_math_end_on_line(body.as_bytes(), pos).unwrap_or(pos);
            }
        }
        if offset >= math_end {
            if let Some((consumed, noun)) = source_phrase(&words[i..]) {
                // A leading source description belongs to the attribution.
                // Elsewhere retain the noun and surrounding prose.
                let leading = out.iter().all(|w| {
                    let w = w.to_ascii_lowercase();
                    source_noun(&w)
                        || matches!(
                            w.as_str(),
                            "a" | "an"
                                | "the"
                                | "community"
                                | "online"
                                | "research"
                                | "technical"
                                | "forum"
                                | "news"
                                | "weekly"
                                | "monthly"
                                | "public"
                        )
                });
                if leading && i + consumed < words.len() {
                    out.clear();
                } else {
                    out.push(noun);
                }
                i += consumed;
                continue;
            }
        }
        out.push(word);
        i += 1;
    }
    out.join(" ")
}

fn surface(text: &str) -> Vec<&str> {
    let mut out = vec![];
    let mut start = 0;
    let mut math_end = 0usize;
    for (i, c) in text.char_indices() {
        if c.is_alphanumeric() {
            continue;
        }
        if c == '$' && i >= math_end {
            math_end = find_inline_math_end_on_line(text.as_bytes(), i).unwrap_or(i);
        }
        // Keep a prose modifier whole for context checks ("with single-pass").
        // A separated minus, a-b, signed numbers and inline math stay lexical.
        if i >= math_end && matches!(c, '-' | '‐' | '‑') {
            let left = &text[start..i];
            let right = &text[i + c.len_utf8()..];
            if left != "non"
                && left.len() > 1
                && left.bytes().all(|b| b.is_ascii_lowercase())
                && right
                    .as_bytes()
                    .get(..2)
                    .is_some_and(|s| s.iter().all(u8::is_ascii_lowercase))
            {
                continue;
            }
        }
        if start < i {
            out.push(&text[start..i])
        }
        start = i + c.len_utf8();
        if !c.is_whitespace() {
            out.push(&text[i..start])
        }
    }
    if start < text.len() {
        out.push(&text[start..])
    }
    out
}

// A short reporting clause is external to the claim. Do not erase it from
// the protected fields: it can still contain an identifier or a negation.
fn reported_body(text: &str) -> Option<&str> {
    let (lead, body) = text.split_once(" that ")?;
    let mut words = lead.split_whitespace();
    let verb = words.next_back()?;
    if !(1..=7).contains(&words.clone().take(8).count()) {
        return None;
    }
    // A short prose lead ending in "that" can use an unfamiliar reporting
    // verb. Require a substantial body before interpreting that boundary.
    let prose = lead
        .chars()
        .all(|c| c.is_ascii_alphabetic() || matches!(c, ' ' | '-' | '‐' | '‑'));
    (reporting_verb(verb) || prose && body.split_whitespace().nth(9).is_some())
        .then_some(body.trim_end_matches('.'))
}

fn context_start(word: &str) -> bool {
    matches!(
        word,
        "in" | "on"
            | "at"
            | "for"
            | "during"
            | "across"
            | "over"
            | "among"
            | "throughout"
            | "under"
    )
}

// A bare preposition can introduce a scientific qualifier ("in sparse
// graphs"). Only discount short suffixes describing evaluation contexts.
#[rustfmt::skip]
fn report_core(body: &str) -> &str {
    let noun = body.split_whitespace().next_back().unwrap_or("");
    if !matches!(noun, "trials" | "runs" | "experiments" | "tests" | "testing"
        | "evaluations" | "benchmarks" | "reports" | "workloads" | "settings" | "schedules"
        | "deployments" | "simulations" | "studies" | "implementations" | "practice") {
        return body;
    }
    let mut tail = body;
    for _ in 0..5 {
        let Some((prefix, word)) = tail.rsplit_once(' ') else { break };
        if context_start(word) {
            if prefix.split_whitespace().nth(9).is_some() {
                return prefix;
            }
            break;
        }
        tail = prefix;
    }
    body
}

// For unfamiliar context nouns, allow a short postscript only at the
// point of divergence. "in sparse graphs" vs "in dense graphs" diverges
// inside the qualifier, not at the start of a new phrase.
fn same_report(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let shared = a
        .split_whitespace()
        .zip(b.split_whitespace())
        .take_while(|(x, y)| x == y)
        .count();
    shared >= 10
        && [a, b].iter().all(|text| {
            let mut rest = text.split_whitespace().skip(shared);
            rest.next().is_none_or(context_start) && rest.take(5).count() < 5
        })
}

pub(super) fn named_anchors(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_alphanumeric() && !matches!(c, '-' | '_' | '‐' | '‑'))
        .map(|w| w.trim_matches(['-', '_']))
        .filter(|w| {
            w.len() > 1
                && w.contains(char::is_alphabetic)
                && (w.contains(char::is_uppercase)
                    || w.contains(['-', '_', '‐', '‑'])
                    || w.contains(char::is_numeric))
        })
        .filter(|w| {
            !matches!(
                w.to_lowercase().as_str(),
                "the"
                    | "this"
                    | "that"
                    | "under"
                    | "assume"
                    | "let"
                    | "suppose"
                    | "with"
                    | "without"
                    | "for"
                    | "in"
                    | "if"
                    | "by"
                    | "we"
                    | "on"
                    | "and"
                    | "when"
                    | "then"
                    | "theorem"
                    | "lemma"
                    | "proposition"
                    | "corollary"
                    | "proof"
                    | "definition"
                    | "result"
                    | "experiment"
                    | "claim"
                    | "counterexample"
                    | "environment"
                    | "failure"
            )
        })
        .map(str::to_owned)
        .collect()
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Protected {
    role: OccurrenceRole,
    conditions: Vec<String>,
    symbols: Vec<String>,
    names: Vec<String>,
    relations: Vec<MathRelation>,
}
impl Protected {
    // BRES stores the first eight SHA-256 bytes. Counts and byte lengths
    // are always u64 LE, independent of Rust's Hash and pointer width.
    fn signature(&self) -> u64 {
        fn field(h: &mut Hasher256, value: &str) {
            h.update(&(value.len() as u64).to_le_bytes());
            h.update(value.as_bytes());
        }
        let mut h = Hasher256::new();
        h.update(b"protected-v1");
        h.update(&[self.role as u8]);
        for fields in [&self.conditions, &self.symbols, &self.names] {
            h.update(&(fields.len() as u64).to_le_bytes());
            for value in fields {
                field(&mut h, value);
            }
        }
        h.update(&(self.relations.len() as u64).to_le_bytes());
        for r in &self.relations {
            field(&mut h, &r.lhs);
            h.update(&[r.op as u8, u8::from(r.negated)]);
            field(&mut h, &r.rhs);
        }
        u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
    }

    fn new(key: &CopyKey, reported: Option<&str>) -> Self {
        // A default-setting postscript counts as editorial only if it was
        // separated from a long reported claim. Direct and specific
        // conditions must still go through inline_condition unchanged.
        let text = key.text.as_str();
        let text = match text.trim_end_matches('.').rsplit_once(" under default ") {
            Some((prefix, "settings" | "schedules"))
                if reported.is_some_and(|core| prefix.ends_with(core)) =>
            {
                prefix
            }
            _ => text,
        };
        let tokens = surface(text);
        let mut conditions = key.conditions.clone();
        if let Some(guard) = inline_condition(text) {
            conditions.push(guard.to_owned())
        }
        let mut symbols = vec![];
        // Keep both sides of compound names. Punctuation alone cannot
        // distinguish identifiers with a shared prefix and a new suffix.
        let mut names: Vec<_> = named_anchors(text)
            .into_iter()
            .filter(|w| {
                w.contains('_')
                    || w.contains(['-', '‐', '‑'])
                        && (w.contains(char::is_uppercase) || w.contains(char::is_numeric))
            })
            .collect();
        let mut protect_next = false;
        for (i, &word) in tokens.iter().enumerate() {
            let lower = word.to_lowercase();
            let previous = i.checked_sub(1).map(|k| tokens[k]).unwrap_or("");
            let next = tokens.get(i + 1).copied().unwrap_or("");
            let sentence_case = i == 0
                && reported.is_some()
                && word.len() > 1
                && word.as_bytes()[0].is_ascii_uppercase()
                && word.as_bytes()[1..].iter().all(u8::is_ascii_lowercase);
            if word.contains(char::is_numeric)
                || previous.ends_with(char::is_numeric) && measurement_unit(&lower)
                || !sentence_case && word.contains(char::is_uppercase)
                || word.chars().count() == 1 && word.contains(char::is_alphabetic)
                || protect_next
                || matches!(
                    next,
                    "method" | "algorithm" | "model" | "optimizer" | "estimator"
                )
            {
                names.push(word.to_owned());
            }
            protect_next = matches!(
                lower.as_str(),
                "method"
                    | "algorithm"
                    | "model"
                    | "called"
                    | "named"
                    | "using"
                    | "via"
                    | "with"
                    | "without"
            );
            if matches!(
                lower.as_str(),
                "with"
                    | "without"
                    | "not"
                    | "no"
                    | "never"
                    | "unless"
                    | "except"
                    | "none"
                    | "cannot"
                    | "only"
                    | "under"
                    | "if"
                    | "all"
                    | "any"
                    | "each"
                    | "some"
                    | "exists"
                    | "always"
                    | "neither"
                    | "nor"
                    | "non"
                    | "fails"
                    | "failed"
                    | "failure"
                    | "false"
                    | "true"
                    | "positive"
                    | "negative"
                    | "excepting"
                    | "excluding"
                    | "impossible"
                    | "absent"
                    | "lacks"
                    | "seed"
                    | "epoch"
                    | "step"
                    | "split"
                    | "precision"
            ) || "<>=+-^*/_≤≥≠−∈∉⊂⊆⊃⊇¬∀∃%".contains(word)
                || word == "."
                    && previous.ends_with(char::is_numeric)
                    && next.starts_with(char::is_numeric)
            {
                symbols.push(lower);
            }
        }
        Self {
            role: key.role,
            conditions,
            symbols,
            names,
            relations: extract_relations(text),
        }
    }
}

// Two independent minima per band. At Jaccard 0.5 the probability of
// missing every band is about 0.1%. A hit only admits a candidate.
const BANDS: usize = 24;
const BUCKET_LIMIT: usize = 64;
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct ColdStartIndex {
    pub families: BTreeMap<u64, u64>,
    /// Protected-field hash and four 16-bit MinHash samples per occurrence.
    pub sketches: BTreeMap<u64, [u8; 16]>,
    pub saturated_bands: u64,
}

type Trigrams<'a> = BTreeSet<[&'a str; 3]>;

struct Features<'a> {
    protected: Protected,
    grams: Trigrams<'a>,
    reported: Option<&'a str>,
}

impl<'a> Features<'a> {
    fn new(key: &'a CopyKey) -> Self {
        let reported = reported_body(&key.text).map(report_core);
        let protected = Protected::new(key, reported);
        let grams = surface(reported.unwrap_or(&key.text))
            .windows(3)
            .map(|w| [w[0], w[1], w[2]])
            .collect();
        Self {
            protected,
            grams,
            reported,
        }
    }

    fn matches(&self, other: &Self) -> bool {
        if self.protected != other.protected {
            return false;
        }
        // Having discounted both editorial boundaries, do not also
        // discount an interior edit to a reported claim.
        if let (Some(a), Some(b)) = (self.reported, other.reported) {
            return same_report(a, b);
        }
        let overlap = self.grams.intersection(&other.grams).count();
        overlap > 0 && 5 * overlap >= 4 * (self.grams.len() + other.grams.len() - overlap)
    }
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn bands(set: &Trigrams<'_>) -> [u32; BANDS] {
    let mut minima = [u64::MAX; BANDS * 2];
    for shingle in set {
        let hash = shingle
            .iter()
            .fold(0u64, |s, t| mix(s ^ fnv1a(t.as_bytes())));
        for (i, x) in minima.iter_mut().enumerate() {
            *x = (*x).min(mix(hash ^ mix(i as u64)));
        }
    }
    std::array::from_fn(|i| ((minima[2 * i] as u32) << 16) | minima[2 * i + 1] as u16 as u32)
}

impl ColdStartIndex {
    pub fn build(entries: impl IntoIterator<Item = (u64, CopyKey)>) -> Self {
        let mut unique: BTreeMap<CopyKey, Vec<u64>> = BTreeMap::new();
        for (id, key) in entries {
            unique.entry(key).or_default().push(id)
        }
        let mut index = Self::default();
        let mut buckets: HashMap<(u64, usize, u32), Vec<usize>> = HashMap::new();
        let mut reps: Vec<(u64, Features<'_>)> = vec![];
        for (key, ids) in &unique {
            let features = Features::new(key);
            let signature = features.protected.signature();
            let hashes = bands(&features.grams);
            let mut sketch = [0; 16];
            sketch[..8].copy_from_slice(&signature.to_le_bytes());
            sketch[8..12].copy_from_slice(&hashes[0].to_le_bytes());
            sketch[12..].copy_from_slice(&hashes[1].to_le_bytes());
            let keys = || hashes.iter().enumerate().map(|(i, h)| (signature, i, *h));
            let collisions: BTreeSet<_> = keys()
                .filter_map(|k| buckets.get(&k))
                .flatten()
                .copied()
                .collect();
            let matched = collisions
                .into_iter()
                .find(|&r| features.matches(&reps[r].1));
            let family = if let Some(r) = matched {
                reps[r].0
            } else {
                let id = *ids.iter().min().unwrap();
                if !features.grams.is_empty() {
                    for k in keys() {
                        let bucket = buckets.entry(k).or_default();
                        if bucket.len() < BUCKET_LIMIT {
                            bucket.push(reps.len())
                        } else {
                            index.saturated_bands += 1
                        }
                    }
                    reps.push((id, features));
                }
                id
            };
            for &id in ids {
                index.families.insert(id, family);
                index.sketches.insert(id, sketch);
            }
        }
        index
    }
    pub fn family(&self, id: u64) -> u64 {
        self.families.get(&id).copied().unwrap_or(id)
    }
}
