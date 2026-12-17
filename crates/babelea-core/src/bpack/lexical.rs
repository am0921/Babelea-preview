//! Text retrieval over the existing word and token channels. A posting in a
//! group is a disjunction, including across case, boundary and alias forms.
use super::*;
use crate::reasoning::{
    extract_phonetic_tokens, phonetic_skeletons_match, PhoneticBpackIndex, PhoneticToken,
};
use crate::retrieve::{is_function_word, query_anchors};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, Weak};

pub struct Shard<'a> {
    pub index: usize,
    pub pack: &'a Bpack,
    pub tombstone: Option<&'a Tombstone>,
    pub phonetic: Option<&'a PhoneticBpackIndex>,
}

#[derive(Clone, Copy)]
pub struct Delta<'a> {
    pub store: &'a Store,
    pub index: &'a Index,
    pub matches: &'a dyn Fn(FactId) -> bool,
}

pub struct Hit {
    pub id: FactId,
    pub location: Option<(usize, u32)>,
    pub score: f64,
    pub anchored: bool,
}

pub fn units(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
}

const HYPHENS: [char; 3] = ['-', '‐', '‑'];

fn joined_units(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_' && !HYPHENS.contains(&c))
        .map(|s| {
            let s = s.trim_end_matches(HYPHENS);
            if s.strip_prefix('-')
                .is_some_and(|v| v.starts_with(|c: char| c.is_ascii_digit()))
            {
                s
            } else {
                s.trim_start_matches(HYPHENS)
            }
        })
        .filter(|s| !s.is_empty())
}

fn shaped(s: &str) -> bool {
    s.contains('_')
        || (s.is_ascii()
            && (s.bytes().any(|c| c.is_ascii_digit())
                || s.bytes().skip(1).any(|c| c.is_ascii_uppercase())))
}

struct Term {
    word: String,
    hashes: Vec<u64>,
    variants: Vec<Vec<TokenId>>,
    shaped: bool,
    named: bool,
    lead: bool,
}

impl Term {
    fn matches(&self, text: &str) -> bool {
        if self.word.contains(HYPHENS) {
            joined_units(text).any(|w| w.eq_ignore_ascii_case(&self.word))
        } else if self.word.is_ascii() {
            units(text)
                .flat_map(|s| s.split(crate::text_norm::is_cjk))
                .any(|w| w.eq_ignore_ascii_case(&self.word))
        } else {
            let text = text.to_lowercase();
            let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
            text.match_indices(&self.word).any(|(i, word)| {
                !(word.starts_with(ident) && text[..i].ends_with(ident)
                    || word.ends_with(ident) && text[i + word.len()..].starts_with(ident))
            })
        }
    }

    // A word posting for one component is only a candidate for the whole identifier.
    fn compound(&self) -> bool {
        self.word.contains('_') || self.word.contains(HYPHENS)
    }

    fn confirms<T: Tokenizer>(&self, tok: &T, ids: &[TokenId]) -> bool {
        let sequence = self
            .variants
            .iter()
            .any(|v| crate::retrieve::contains_sequence(ids, v));
        (sequence || self.compound()) && self.matches(&tok.decode(ids))
    }

    fn direct(&self) -> Option<u64> {
        self.hashes.first().copied().filter(|_| !self.compound())
    }

    fn probes(&self, df: impl Fn(TokenId) -> usize) -> Vec<TokenId> {
        let mut probes = Vec::new();
        for v in &self.variants {
            if let Some(&t) = v.iter().min_by_key(|&&t| df(t)) {
                if df(t) > 0 && !probes.contains(&t) {
                    probes.push(t);
                }
            }
        }
        probes
    }
}

fn plan<T: Tokenizer>(tok: &T, query: &str, anchors: &[String]) -> Vec<Term> {
    let mut names: HashSet<String> = anchors.iter().map(|a| a.trim().to_lowercase()).collect();
    for variants in query_anchors(tok, query) {
        if let Some(seq) = variants.first() {
            names.insert(tok.decode(seq).trim().to_lowercase());
        }
    }
    let mut raw = Vec::new();
    for unit in joined_units(query) {
        if unit.contains(HYPHENS) {
            // Keep identifiers atomic, but let ordinary modifiers such as
            // "real-time" and "end-to-end" contribute individual words.
            if unit.starts_with('-')
                || (unit.split(HYPHENS).all(|s| !s.is_empty() && s.is_ascii())
                    && unit.split(HYPHENS).any(shaped))
            {
                raw.push(unit);
            } else {
                raw.extend(units(unit));
            }
            continue;
        }
        // Preserve whole Japanese expressions (including registered aliases)
        // and expose runs separated by grammatical particles.
        if unit.chars().any(crate::text_norm::is_cjk) {
            for run in unit
                .split(crate::text_norm::is_hiragana)
                .filter(|s| !s.is_empty() && *s != unit)
            {
                raw.push(run);
                if crate::reasoning::is_symbolic_calc_query(query) {
                    for (i, c) in run
                        .char_indices()
                        .filter(|(_, c)| crate::text_norm::is_kanji(*c))
                    {
                        raw.push(&run[i..i + c.len_utf8()]);
                    }
                }
            }
        }
        raw.push(unit);
    }
    let filter = raw
        .iter()
        .any(|s| !is_function_word(&s.to_ascii_lowercase()));
    let mut terms: Vec<Term> = Vec::new();
    for (i, s) in raw.into_iter().enumerate() {
        let word = s.to_lowercase();
        let explicit = anchors.iter().any(|a| a.trim().eq_ignore_ascii_case(&word));
        if !explicit && filter && is_function_word(&word) {
            continue;
        }
        let shaped = shaped(s) || s.contains(HYPHENS);
        // Query openers can also be returned by automatic entity extraction.
        // Only a caller-supplied anchor makes a leading imperative a name.
        let lead = i == 0
            && !explicit
            && (is_function_word(&word)
                || matches!(
                    word.as_str(),
                    "find"
                        | "show"
                        | "list"
                        | "get"
                        | "search"
                        | "locate"
                        | "check"
                        | "explain"
                        | "describe"
                        | "tell"
                        | "give"
                        | "display"
                        | "look"
                        | "retrieve"
                        | "identify"
                        | "summarize"
                        | "compare"
                        | "define"
                        | "please"
                ));
        let named =
            !lead && (names.contains(&word) || (s.is_ascii() && s.starts_with(char::is_uppercase)));
        let term = if let Some(i) = terms.iter().position(|t| t.word == word) {
            &mut terms[i]
        } else {
            terms.push(Term {
                hashes: crate::fact::word_hashes(&word),
                word,
                variants: Vec::new(),
                shaped,
                named,
                lead,
            });
            terms.last_mut().unwrap()
        };
        term.shaped |= shaped;
        term.named |= named;
        term.lead &= lead;
        let mut title = term.word.clone();
        if let Some(i) = title.find(|c: char| c.is_ascii_alphabetic()) {
            title[i..i + 1].make_ascii_uppercase();
        }
        let upper = term.word.to_ascii_uppercase();
        let mut forms = vec![s, &term.word, &title, &upper];
        forms.sort_unstable();
        forms.dedup();
        for form in forms {
            for seq in [tok.encode_text(form), tok.encode_text(&format!(" {form}"))] {
                if !seq.is_empty() && !term.variants.contains(&seq) {
                    term.variants.push(seq);
                }
            }
        }
    }
    terms
}

#[derive(Clone, Copy)]
struct List<'a> {
    data: &'a [u8],
    entry: PostingDictEntryV2,
    separated: bool,
}

impl Bpack {
    fn list(&self, word: bool, key: u64) -> Option<List<'_>> {
        let (dict, post) = if word {
            (TAG_WORD_DICT, TAG_WORD_POSTINGS)
        } else {
            (TAG_TOKEN_DICT, TAG_TOKEN_POSTINGS)
        };
        let entry = self.lookup_dict(dict, key)?;
        let start = usize::try_from(entry.offset).ok()?;
        let end = start.checked_add(usize::try_from(entry.byte_len).ok()?)?;
        Some(List {
            data: self.section_slice(post).get(start..end)?,
            entry,
            separated: self.has_separated_skip(),
        })
    }
}

impl<'a> List<'a> {
    fn cursor(self, stats: &mut SearchStats) -> BlockCursor<'a> {
        BlockCursor::new(
            self.data,
            self.entry.num_blocks as usize,
            self.entry.df as usize,
            self.entry.max_score(),
            1.0,
            self.separated,
            stats,
        )
    }
}

// A full word list stays compressed. Only verified token-only matches need
// additional storage. The two lists are disjoint and in dense (FactId) order.
#[derive(Default)]
struct Packed<'a> {
    word: Option<List<'a>>,
    extra: Vec<u32>,
    phonetic: Vec<u32>,
    df: usize,
}

fn packed<'a, T: Tokenizer>(
    pack: &'a Bpack,
    term: &Term,
    tok: &T,
    visible: impl Fn(u32) -> bool,
    excluded: &HashSet<u32>,
    all: bool,
    stats: &mut SearchStats,
) -> Packed<'a> {
    let word = term.direct().and_then(|h| pack.list(true, h));
    let mut extra = Vec::new();
    if word.is_none_or(|w| w.entry.df < pack.num_facts()) {
        let mut possible = Vec::new();
        let compound = term
            .hashes
            .iter()
            .filter_map(|&h| pack.list(true, h))
            .min_by_key(|l| l.entry.df)
            .filter(|_| term.compound());
        for list in term
            .probes(|t| pack.token_df(t) as usize)
            .into_iter()
            .filter_map(|t| pack.list(false, t as u64))
            .chain(compound)
        {
            // Word and BPE channels often encode exactly the same list.
            if word.is_some_and(|w| w.entry.df == list.entry.df && w.data == list.data) {
                continue;
            }
            let mut cursor = list.cursor(stats);
            while cursor.has_doc() {
                possible.push(cursor.cur_doc());
                cursor.advance_one(stats);
            }
        }
        possible.sort_unstable();
        possible.dedup();
        // Both posting layouts store the last dense ID of block zero
        // in its header. A singleton needs no payload decode for membership.
        if let Some(w) = word.filter(|w| w.entry.df == 1 && w.data.len() >= 12) {
            let only = read_u32_le(w.data, 0);
            possible.retain(|&d| d != only);
        }
        let mut direct = word
            .filter(|w| w.entry.df > 1 && !possible.is_empty())
            .map(|l| l.cursor(stats));
        for d in possible {
            if let Some(c) = &mut direct {
                c.advance_to(d, stats);
                if c.has_doc() && c.cur_doc() == d {
                    continue;
                }
            }
            if visible(d)
                && (term.confirms(tok, &pack.fact_tokens(d))
                    || pack
                        .fact_alias_token_seqs(d)
                        .iter()
                        .any(|(_, seq)| term.matches(&tok.decode(seq)))
                    || pack.fact_title(d).is_some_and(|title| term.matches(title)))
            {
                extra.push(d);
            }
        }
    }
    let mut df = extra.len();
    if let Some(w) = word {
        if all && excluded.len() < w.entry.df as usize {
            df += w.entry.df as usize;
            if !excluded.is_empty() {
                let mut dead: Vec<_> = excluded.iter().copied().collect();
                dead.sort_unstable();
                let mut cursor = w.cursor(stats);
                for d in dead {
                    cursor.advance_to(d, stats);
                    df -= usize::from(cursor.has_doc() && cursor.cur_doc() == d);
                }
            }
        } else {
            let mut cursor = w.cursor(stats);
            while cursor.has_doc() {
                df += usize::from(visible(cursor.cur_doc()));
                cursor.advance_one(stats);
            }
        }
    }
    Packed {
        word,
        extra,
        phonetic: Vec::new(),
        df,
    }
}

#[derive(Default)]
struct Live<'a> {
    word: &'a [FactId],
    extra: Vec<FactId>,
    phonetic: Vec<FactId>,
    df: usize,
}

fn live<'a, T: Tokenizer>(delta: &Delta<'a>, term: &Term, tok: &T, all: bool) -> Live<'a> {
    let Delta {
        store,
        index,
        matches,
    } = delta;
    let visible = |id| store.get(id).is_some_and(|f| f.superseded_by.is_none()) && matches(id);
    let hash = term.direct();
    let word = hash
        .and_then(|h| index.word_postings.get(&h))
        .map_or(&[][..], Vec::as_slice);
    let mut extra = Vec::new();
    if word.len() < store.len() {
        let compound = term
            .hashes
            .iter()
            .filter_map(|h| index.word_postings.get(h))
            .min_by_key(|l| l.len())
            .filter(|_| term.compound());
        for list in term
            .probes(|t| index.postings.get(&t).map_or(0, Vec::len))
            .into_iter()
            .filter_map(|t| index.postings.get(&t))
            .chain(compound)
        {
            if list == word {
                continue;
            }
            for &id in list {
                let Some(f) = store.get(id) else { continue };
                if hash.is_some_and(|h| f.word_hashes.contains(&h)) || !visible(id) {
                    continue;
                }
                if term.confirms(tok, &f.block.tokens)
                    || f.entities
                        .iter()
                        .flat_map(|e| &e.alias_token_seqs)
                        .chain(&f.predicate_token_seqs)
                        .any(|seq| term.matches(&tok.decode(seq)))
                    || f.source
                        .title
                        .as_deref()
                        .is_some_and(|title| term.matches(title))
                {
                    extra.push(id);
                }
            }
        }
        extra.sort_unstable();
        extra.dedup();
    }
    let df = extra.len()
        + if all && store.active_count == store.len() {
            word.len()
        } else {
            word.iter().filter(|&&id| visible(id)).count()
        };
    Live {
        word,
        extra,
        phonetic: Vec::new(),
        df,
    }
}

// Cache intersections of immutable ID sets, never visibility or trust.
// Weak generation handles avoid retaining old shards and L0 snapshots.
#[derive(Default)]
pub(super) struct Overlaps(Mutex<Vec<(Weak<()>, Vec<u32>)>>);

impl Overlaps {
    fn extend(
        &self,
        hidden: &mut HashSet<u32>,
        generation: &Arc<()>,
        ids: impl Iterator<Item = u32>,
    ) {
        let mut cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
        cache.retain(|(key, _)| key.strong_count() != 0);
        let key = Arc::downgrade(generation);
        if let Some((_, found)) = cache.iter().find(|(k, _)| k.ptr_eq(&key)) {
            hidden.extend(found);
        } else {
            let found = ids.collect::<Vec<_>>();
            hidden.extend(&found);
            cache.push((key, found));
        }
    }
}

// A newer copy shadows an older one even when the newer copy is deleted or
// outside the requested facet. Only permitted shards enter this calculation.
fn hidden(shards: &[Shard<'_>], delta: Option<&Delta<'_>>) -> HashSet<u32> {
    let s = &shards[0];
    let p = s.pack;
    let mut hidden = HashSet::new();
    if p.num_facts() == 0 {
        return hidden;
    }
    hidden.extend(p.superseded.get_or_init(|| {
        (0..p.num_facts())
            .filter(|&d| p.fact_meta_v2(d).is_some_and(|m| m.is_superseded()))
            .collect()
    }));
    if let Some(t) = s.tombstone {
        for (i, &word) in t.bits.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let d = (i * 64) as u32 + bits.trailing_zeros();
                if d < p.num_facts() {
                    hidden.insert(d);
                }
                bits &= bits - 1;
            }
        }
    }
    for newer in &shards[1..] {
        let other = newer.pack;
        if p.num_facts() <= other.num_facts() {
            p.overlaps.extend(
                &mut hidden,
                &other.generation,
                (0..p.num_facts()).filter(|&d| {
                    p.fact_meta_v2(d)
                        .is_some_and(|m| other.contains_fact_id(m.fact_id_hash))
                }),
            );
        } else {
            p.overlaps.extend(
                &mut hidden,
                &other.generation,
                (0..other.num_facts())
                    .filter_map(|d| p.dense_for_id(other.fact_meta_v2(d)?.fact_id_hash)),
            );
        }
    }
    if let Some(delta) = delta {
        let generation = delta.store.generation.get_or_init(Arc::default);
        if p.num_facts() as usize <= delta.store.len() {
            p.overlaps.extend(
                &mut hidden,
                generation,
                (0..p.num_facts()).filter(|&d| {
                    p.fact_meta_v2(d)
                        .is_some_and(|m| delta.store.get(m.fact_id_hash).is_some())
                }),
            );
        } else {
            p.overlaps.extend(
                &mut hidden,
                generation,
                delta.store.all_facts().filter_map(|f| p.dense_for_id(f.id)),
            );
        }
    }
    hidden
}

struct Group<'a> {
    term: Term,
    shards: Vec<Packed<'a>>,
    live: Live<'a>,
    df: usize,
    gain: f64,
    key: bool,
    phon_class: Option<usize>,
    phonetic_only: bool,
}

impl Group<'_> {
    fn drives(&self, keys: usize) -> bool {
        self.gain > 0.0 && (keys == 0 || self.key)
    }
}

#[derive(PartialEq)]
enum Match {
    Exact,
    Phonetic,
    None,
}

struct Walk<'a> {
    word: Option<BlockCursor<'a>>,
    extra: &'a [u32],
    phonetic: &'a [u32],
}

impl Walk<'_> {
    fn head(&self) -> Option<u32> {
        let word = self
            .word
            .as_ref()
            .filter(|c| c.has_doc())
            .map(BlockCursor::cur_doc);
        word.into_iter()
            .chain(self.extra.first().copied())
            .chain(self.phonetic.first().copied())
            .min()
    }

    fn take(&mut self, d: u32, advance: bool, stats: &mut SearchStats) -> Match {
        let mut exact = false;
        if let Some(c) = &mut self.word {
            c.advance_to(d, stats);
            if c.has_doc() && c.cur_doc() == d {
                // Only drivers must move to expose the next candidate.
                // Other lists can wait for a seek, avoiding block prefetch.
                if advance {
                    c.advance_one(stats);
                }
                exact = true;
            }
        }
        self.extra = &self.extra[self.extra.partition_point(|&x| x < d)..];
        if self.extra.first() == Some(&d) {
            self.extra = &self.extra[1..];
            exact = true;
        }
        self.phonetic = &self.phonetic[self.phonetic.partition_point(|&x| x < d)..];
        let mut phon = false;
        if self.phonetic.first() == Some(&d) {
            self.phonetic = &self.phonetic[1..];
            phon = true;
        }
        if exact {
            Match::Exact
        } else if phon {
            Match::Phonetic
        } else {
            Match::None
        }
    }
}

// Compare actual visible postings, not just their cardinality. The frequent
// case (identical encoded word lists) needs no block decoding.
fn same_cohort(
    a: &Group<'_>,
    b: &Group<'_>,
    shards: &[Shard<'_>],
    hidden: &[HashSet<u32>],
    delta: Option<&Delta<'_>>,
    facet: FacetFilter<'_>,
    stats: &mut SearchStats,
) -> bool {
    if a.df != b.df || a.live.df != b.live.df {
        return false;
    }
    if let Some(d) = delta {
        if a.live.word != b.live.word || a.live.extra != b.live.extra {
            let members = |list: &Live<'_>| {
                list.word
                    .iter()
                    .chain(&list.extra)
                    .copied()
                    .filter(|&id| {
                        (d.matches)(id)
                            && d.store.get(id).is_some_and(|f| f.superseded_by.is_none())
                    })
                    .collect::<HashSet<_>>()
            };
            if members(&a.live) != members(&b.live) {
                return false;
            }
        }
    }
    for (i, (left, right)) in a.shards.iter().zip(&b.shards).enumerate() {
        if left.df != right.df {
            return false;
        }
        if left.df == 0
            || (left.word.map(|l| l.data) == right.word.map(|l| l.data)
                && left.extra == right.extra)
        {
            continue;
        }
        let matches = facet.resolve(shards[i].pack);
        let mut other = Walk {
            word: right.word.map(|l| l.cursor(stats)),
            extra: &right.extra,
            phonetic: &right.phonetic,
        };
        let mut docs = Walk {
            word: left.word.map(|l| l.cursor(stats)),
            extra: &left.extra,
            phonetic: &left.phonetic,
        };
        while let Some(d) = docs.head() {
            docs.take(d, true, stats);
            if !hidden[i].contains(&d)
                && shards[i].pack.fact_meta_v2(d).is_some_and(|m| matches(&m))
                && other.take(d, false, stats) == Match::None
            {
                return false;
            }
        }
    }
    true
}

// Skeleton similarity is not transitive. Visit every member of each
// component, including tokens which bridge two otherwise disjoint groups.
fn phonetic_classes(tokens: &[Vec<PhoneticToken>]) -> (Vec<usize>, usize) {
    let mut classes = vec![usize::MAX; tokens.len()];
    let mut count = 0;
    let mut stack = Vec::new();
    for root in 0..tokens.len() {
        if classes[root] != usize::MAX {
            continue;
        }
        classes[root] = count;
        stack.push(root);
        while let Some(i) = stack.pop() {
            for (j, class) in classes.iter_mut().enumerate() {
                if *class == usize::MAX
                    && tokens[i].iter().any(|a| {
                        tokens[j].iter().any(|b| {
                            a.is_katakana == b.is_katakana
                                && phonetic_skeletons_match(&a.skeleton, &b.skeleton)
                        })
                    })
                {
                    *class = count;
                    stack.push(j);
                }
            }
        }
        count += 1;
    }
    (classes, count)
}

fn contribution(
    groups: &[Group<'_>],
    keys: usize,
    phon_best: &mut [(f64, bool)],
    phon_weight: f64,
    mut matched: impl FnMut(usize) -> Match,
) -> f64 {
    let mut score = 0.0;
    let mut covered = 0;
    phon_best.fill((0.0, false));
    for (i, group) in groups.iter().enumerate() {
        if group.gain <= 0.0 {
            continue;
        }
        match matched(i) {
            Match::None => {}
            Match::Exact => {
                score += group.gain;
                covered += usize::from(group.key);
            }
            Match::Phonetic => {
                let (best, key) =
                    &mut phon_best[group.phon_class.expect("phonetic match without tokens")];
                *best = best.max(group.gain * phon_weight);
                *key |= group.key;
            }
        }
    }
    for &(best, key) in phon_best.iter() {
        score += best;
        covered += usize::from(key);
    }
    if covered < keys {
        if covered == 0 {
            return 0.0;
        }
        score *= 0.2;
    }
    score
}

/// Search a trusted view. Dictionary df is exact on unrestricted word lists.
/// Candidate generation needs only the union of positive key lists. All
/// other lists gallop to those candidates, including across skipped blocks.
pub fn search<T: Tokenizer>(
    tok: &T,
    query: &str,
    anchors: &[String],
    shards: &[Shard<'_>],
    delta: Option<Delta<'_>>,
    facet: FacetFilter<'_>,
    limit: usize,
) -> (Vec<Hit>, MultiShardSearchStats) {
    let mut stats = MultiShardSearchStats::default();
    let hidden: Vec<_> = (0..shards.len())
        .map(|i| hidden(&shards[i..], delta.as_ref()))
        .collect();
    let n = shards
        .iter()
        .zip(&hidden)
        .map(|(s, h)| s.pack.num_facts() as usize - h.len())
        .sum::<usize>()
        + delta.as_ref().map_or(0, |d| d.store.active_count);
    if n == 0 || limit == 0 {
        return (vec![], stats);
    }
    let mut groups = Vec::new();
    let mut phon_tokens = Vec::new();
    let phon_weight = if crate::reasoning::phonetic_bridge_disabled() {
        0.0
    } else {
        crate::reasoning::phonetic_weight_or(0.75)
    };
    let all = matches!(facet, FacetFilter::All);
    let mut evaluated = vec![false; shards.len()];
    let mut terms = plan(tok, query, anchors);
    // Keep component IDs and floating-point addition order stable across permutations.
    terms.sort_unstable_by(|a, b| a.word.cmp(&b.word));
    for term in terms {
        let mut lists = Vec::new();
        for (i, (s, excluded)) in shards.iter().zip(&hidden).enumerate() {
            // The Bloom filter covers BPE, not the independent word channel.
            // Rule out each complete variant before skipping its postings.
            if !term.hashes.iter().any(|&h| s.pack.list(true, h).is_some())
                && term
                    .variants
                    .iter()
                    .all(|v| v.iter().any(|&t| !s.pack.bloom_contains_token(t)))
            {
                lists.push(Packed::default());
                continue;
            }
            evaluated[i] = true;
            let matches = facet.resolve(s.pack);
            lists.push(packed(
                s.pack,
                &term,
                tok,
                |d| {
                    !excluded.contains(&d)
                        && (all || s.pack.fact_meta_v2(d).is_some_and(|m| matches(&m)))
                },
                excluded,
                all,
                &mut stats.stats,
            ));
        }
        let mut live = delta
            .as_ref()
            .map(|d| live(d, &term, tok, all))
            .unwrap_or_default();
        let mut df = lists.iter().map(|l| l.df).sum::<usize>() + live.df;
        let phonetic_only = df == 0;
        let mut phon_class = None;
        if (df == 0 || term.shaped)
            && !term.compound()
            && !term.word.chars().any(|c| c.is_ascii_digit())
            && phon_weight > 0.0
        {
            let phon = extract_phonetic_tokens(&term.word);
            if !phon.is_empty() {
                let mut phonetic_docs = HashSet::new();
                let mut phon_df = 0usize;
                for (i, s) in shards.iter().enumerate() {
                    let p = s.pack;
                    if !p.bloom_might_match_phonetics(&phon) {
                        continue;
                    }
                    evaluated[i] = true;
                    let k = p.num_facts() as usize;
                    let hits = if let Some(idx) = s.phonetic {
                        idx.search_cross_script(p, &phon, facet, s.tombstone, k)
                    } else {
                        p.search_phonetic_cross_script(&phon, facet, s.tombstone, k)
                    };
                    for h in hits {
                        if hidden[i].contains(&h.dense_id)
                            || lists[i].extra.binary_search(&h.dense_id).is_ok()
                        {
                            continue;
                        }
                        if let Some(w) = lists[i].word {
                            let mut wc = w.cursor(&mut stats.stats);
                            wc.advance_to(h.dense_id, &mut stats.stats);
                            if wc.has_doc() && wc.cur_doc() == h.dense_id {
                                continue;
                            }
                        }
                        if phonetic_docs.insert(h.fact_id) {
                            lists[i].phonetic.push(h.dense_id);
                        }
                    }
                    lists[i].phonetic.sort_unstable();
                    phon_df += lists[i].phonetic.len();
                }
                if let Some(d) = &delta {
                    let need_kata = phon.iter().all(|q| !q.is_katakana);
                    let phons = d.store.phonetics.get_or_init(|| {
                        d.store
                            .active_facts()
                            .map(|f| (f.id, extract_phonetic_tokens(&tok.decode(&f.block.tokens))))
                            .collect()
                    });
                    for (id, tokens) in phons {
                        if need_kata && !tokens.iter().any(|t| t.is_katakana) {
                            continue;
                        }
                        if live.extra.binary_search(id).is_ok()
                            || term.direct().is_some_and(|h| {
                                d.store.get(*id).is_some_and(|f| f.word_hashes.contains(&h))
                            })
                        {
                            continue;
                        }
                        if (d.matches)(*id)
                            && crate::reasoning::count_cross_script_phonetic_hits(&phon, tokens) > 0
                            && phonetic_docs.insert(*id)
                        {
                            live.phonetic.push(*id);
                        }
                    }
                    live.phonetic.sort_unstable();
                    phon_df += live.phonetic.len();
                }
                phon_class = Some(phon_tokens.len());
                phon_tokens.push(phon);
                if df == 0 && phon_df > 0 {
                    for l in &mut lists {
                        l.df = l.phonetic.len();
                    }
                    live.df = live.phonetic.len();
                    df = phon_df;
                }
            }
        }
        let key = term.named || term.shaped || df <= n / 4;
        // Preserve useful positive evidence in a one-document knowledge base.
        let gain = if df == 0 {
            0.0
        } else {
            (n.max(2) as f64 / df as f64).log2() * if key { 2.0 } else { 1.0 }
        };
        groups.push(Group {
            term,
            shards: lists,
            live,
            df,
            gain,
            key,
            phon_class,
            phonetic_only,
        });
    }
    for (i, s) in shards.iter().enumerate() {
        if s.pack.num_facts() > 0 && !groups.is_empty() {
            if evaluated[i] {
                stats.shards_evaluated += 1;
            } else {
                stats.shards_bloom_pruned += 1;
            }
        }
    }
    let widest = groups.iter().map(|g| g.df).max().unwrap_or(0);
    let distinct = groups
        .iter()
        .any(|g| g.df == 1 || (g.df > 0 && g.df <= widest / 4));
    let named_match = groups
        .iter()
        .any(|g| g.df > 0 && (g.term.named || g.term.shaped));
    let has_missing = groups
        .iter()
        .any(|g| g.df == 0 && !g.term.lead && (!named_match || g.term.named || g.term.shaped));
    if n >= 2 && (!has_missing || distinct) {
        for g in &mut groups {
            if g.df == n && (g.term.named || g.term.shaped) {
                g.gain = 0.5;
            }
        }
    }
    let broad = std::cell::LazyCell::new(|| {
        let mut matched = groups.iter().filter(|g| g.df > 0);
        let Some(first) = matched.next() else {
            return false;
        };
        first.df >= 3
            && matched.all(|other| {
                same_cohort(
                    first,
                    other,
                    shards,
                    &hidden,
                    delta.as_ref(),
                    facet,
                    &mut stats.stats,
                )
            })
    });
    let anchored_distinct = groups.iter().any(|g| {
        (g.term.named || g.term.shaped) && (g.df == 1 || (g.df > 0 && g.df <= widest / 4))
    });
    if groups.iter().any(|g| {
        g.df == 0
            && !g.term.lead
            && ((g.term.shaped && (!anchored_distinct || g.term.word.contains(HYPHENS)))
                || (!distinct
                    && (g.term.named || (!named_match && g.term.word.is_ascii() && *broad))))
    }) {
        return (vec![], stats);
    }
    let (classes, count) = phonetic_classes(&phon_tokens);
    let mut required = vec![false; count];
    let mut keys = 0;
    for g in &mut groups {
        g.phon_class = g.phon_class.map(|i| classes[i]);
        if g.key && g.gain > 0.0 {
            if let Some(c) = g.phon_class.filter(|_| g.phonetic_only) {
                required[c] = true;
            } else {
                keys += 1;
            }
        }
    }
    keys += required.into_iter().filter(|&key| key).count();
    let mut phon_best = vec![(0.0, false); count];
    // Score explicit context anchors before any local or global top-k cut.
    let mut extras = anchors
        .iter()
        .map(|a| a.trim().to_lowercase())
        .filter(|a| {
            !a.is_empty()
                && !groups.iter().any(|g| g.term.word == *a)
                && !units(query).any(|w| w.to_lowercase() == *a)
        })
        .collect::<Vec<_>>();
    extras.sort_unstable();
    extras.dedup();
    let bonus = |tokens: &[TokenId]| {
        if extras.is_empty() {
            return 0.0;
        }
        let text = tok.decode(tokens).to_lowercase();
        4.0 * extras.iter().filter(|a| text.contains(a.as_str())).count() as f64
    };
    let max_bonus = 4.0 * extras.len() as f64;
    let max_gain = |g: &Group<'_>| {
        if g.phon_class.is_some() {
            g.gain * phon_weight.max(1.0)
        } else {
            g.gain
        }
    };
    let upper: f64 = groups.iter().map(max_gain).sum::<f64>() + max_bonus;
    let shard_has =
        |g: &Group<'_>, idx: usize| g.shards[idx].df > 0 || !g.shards[idx].phonetic.is_empty();
    let mut hits = Vec::new();
    let mut theta = 0.0;
    for (i, shard) in shards.iter().enumerate().rev() {
        if !evaluated[i] || !groups.iter().any(|g| shard_has(g, i)) {
            continue;
        }
        let bound = groups
            .iter()
            .filter(|g| shard_has(g, i))
            .map(max_gain)
            .sum::<f64>()
            + max_bonus;
        if bound < theta {
            stats.shards_evaluated -= 1;
            stats.shards_theta_pruned += 1;
            continue;
        }
        if !groups.iter().any(|g| g.drives(keys) && shard_has(g, i)) {
            continue;
        }
        let mut walks: Vec<_> = groups
            .iter()
            .map(|g| Walk {
                word: g.shards[i]
                    .word
                    .filter(|_| g.gain > 0.0)
                    .map(|l| l.cursor(&mut stats.stats)),
                extra: if g.gain > 0.0 {
                    &g.shards[i].extra
                } else {
                    &[]
                },
                phonetic: if g.gain > 0.0 {
                    &g.shards[i].phonetic
                } else {
                    &[]
                },
            })
            .collect();
        let matches = facet.resolve(shard.pack);
        let mut perfect = 0;
        while let Some(d) = walks
            .iter()
            .zip(&groups)
            .filter(|(_, g)| g.drives(keys))
            .filter_map(|(w, _)| w.head())
            .min()
        {
            let score = contribution(&groups, keys, &mut phon_best, phon_weight, |j| {
                walks[j].take(d, groups[j].drives(keys), &mut stats.stats)
            });
            if score <= 0.0 || hidden[i].contains(&d) {
                continue;
            }
            let Some(meta) = shard.pack.fact_meta_v2(d).filter(&matches) else {
                continue;
            };
            stats.stats.docs_scored += 1;
            let extra = if extras.is_empty() {
                0.0
            } else {
                bonus(&shard.pack.fact_tokens(d))
            };
            let score = score + extra;
            hits.push(Hit {
                id: meta.fact_id_hash,
                location: Some((shard.index, d)),
                score,
                anchored: keys > 0 || extra > 0.0,
            });
            // Dense IDs are sorted by FactId. Once k rows achieve the sum
            // of all group bounds, later rows cannot even win a tie.
            if score == upper {
                perfect += 1;
                if perfect == limit {
                    break;
                }
            }
        }
        if i > 0 && hits.len() >= limit {
            hits.select_nth_unstable_by(limit - 1, |a, b| {
                b.score.total_cmp(&a.score).then(a.id.cmp(&b.id))
            });
            hits.truncate(limit);
            theta = hits[limit - 1].score;
        }
    }
    if let Some(d) = delta {
        let mut ids = Vec::new();
        for g in groups.iter().filter(|g| g.drives(keys)) {
            ids.extend_from_slice(g.live.word);
            ids.extend_from_slice(&g.live.extra);
            ids.extend_from_slice(&g.live.phonetic);
        }
        ids.sort_unstable();
        ids.dedup();
        let mut perfect = 0;
        for id in ids {
            let Some(f) = d
                .store
                .get(id)
                .filter(|f| f.superseded_by.is_none() && (d.matches)(id))
            else {
                continue;
            };
            let score = contribution(&groups, keys, &mut phon_best, phon_weight, |j| {
                let g = &groups[j];
                if g.term.direct().is_some_and(|h| f.word_hashes.contains(&h))
                    || g.live.extra.binary_search(&id).is_ok()
                {
                    Match::Exact
                } else if g.live.phonetic.binary_search(&id).is_ok() {
                    Match::Phonetic
                } else {
                    Match::None
                }
            });
            if score > 0.0 {
                let extra = bonus(&f.block.tokens);
                let score = score + extra;
                hits.push(Hit {
                    id,
                    location: None,
                    score,
                    anchored: keys > 0 || extra > 0.0,
                });
                if score == upper {
                    perfect += 1;
                    if perfect == limit {
                        break;
                    }
                }
            }
        }
    }
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    hits.truncate(limit);
    (hits, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phonetic_components_include_bridges_and_late_classes() {
        let token = |s: &str| {
            vec![PhoneticToken {
                skeleton: s.into(),
                is_katakana: false,
                byte_pos: 0,
            }]
        };
        for order in [
            ["bkp", "bkpst", "bkps"],
            ["bkps", "bkp", "bkpst"],
            ["bkpst", "bkps", "bkp"],
        ] {
            let mut tokens: Vec<_> = (0..70).map(|i| token(&format!("{i:02}"))).collect();
            tokens.extend(order.map(token));
            let (classes, count) = phonetic_classes(&tokens);
            assert_eq!(count, 71);
            assert_eq!(&classes[70..], &[70, 70, 70]);
        }
    }
}
