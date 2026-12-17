//! Retrieve before truncation, then pack dependency-complete, costed bundles.
use super::cold_start::named_anchors;
use super::ir::{
    inline_condition, DependencyKind, OccurrenceRole, UNPROVED_HOLE, UNRESOLVED_REF,
    UNTRUSTED_AXIOM,
};
use super::ledger::{EvidenceEvent, EvidenceLedger, Outcome, ResearchFeatures10};
use super::math_rel::{extract_relations, number_len, operator, subscripts, symbol, MathRelation};
use super::{Action, CheckOutcome, ClaimRevision, ResearchIndex, ResearchView};
use crate::text_norm::content_stems;
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::str::FromStr;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResearchMode {
    Proof,
    #[default]
    Explore,
    Counterexample,
    MlExperiment,
}
impl FromStr for ResearchMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "proof" => Ok(Self::Proof),
            "explore" => Ok(Self::Explore),
            "counterexample" => Ok(Self::Counterexample),
            "ml" => Ok(Self::MlExperiment),
            _ => Err(format!("unknown research mode {s}")),
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct QueryOptions {
    pub mode: ResearchMode,
    pub budget_tokens: usize,
    pub top_k: usize,
}
impl Default for QueryOptions {
    fn default() -> Self {
        Self {
            mode: ResearchMode::Explore,
            budget_tokens: 512,
            top_k: 32,
        }
    }
}
#[derive(Clone, Debug)]
pub struct Candidate {
    pub occ_id: u64,
    pub score: f64,
    pub family_rank: usize,
}

/// Split math punctuation before stemming so compact expressions retain
/// single-letter identifiers. Index a subscripted symbol both whole and
/// by its base. Numeric values remain available in typed relations only.
pub(super) fn terms(s: &str) -> BTreeSet<String> {
    let normalized = subscripts(s);
    let mut rest = normalized.as_ref();
    let mut words = BTreeSet::new();
    let mut prose = String::with_capacity(rest.len());
    // An English stop word can be a variable on either side of an operator.
    // Keep these symbols out of ordinary prose postings ("a", "I", ...).
    let mut after_operator = false;
    let mut variable = None;
    while let Some(c) = rest.chars().next() {
        if c.is_whitespace() {
            prose.push(' ');
            rest = rest.trim_start();
            continue;
        }
        if c.is_ascii_digit() || c == '.' && rest.as_bytes().get(1).is_some_and(u8::is_ascii_digit)
        {
            let n = number_len(rest);
            if !rest[n..].starts_with(char::is_alphabetic) {
                rest = &rest[n..];
                prose.push(' ');
                after_operator = false;
                variable = None;
                continue;
            }
        }
        if c.is_alphanumeric() {
            let tail = rest.trim_start_matches(|ch: char| ch.is_alphanumeric() || ch == '_');
            let token = &rest[..rest.len() - tail.len()];
            variable = (token.len() == 1 && c.is_ascii_alphabetic()).then_some(token);
            if variable.is_some() && (after_operator || normalized.trim() == token) {
                words.insert(token.to_ascii_lowercase());
            }
            after_operator = false;
            if token.contains('_') && token.contains(char::is_alphabetic) {
                let parts: Vec<_> = token.split('_').map(symbol).collect();
                words.insert(parts.join("_").to_lowercase());
                prose.push_str(&parts.join(" "));
            } else {
                prose.push_str(token);
            }
            rest = tail;
        } else {
            let n = if c == '\\' {
                1 + rest[1..]
                    .bytes()
                    .take_while(u8::is_ascii_alphabetic)
                    .count()
            } else {
                c.len_utf8()
            };
            let op = &rest[..n];
            after_operator =
                operator(op).is_some() || matches!(op, "+" | "-" | "*" | "/" | "^" | "$");
            if let Some(name) = variable.take().filter(|_| after_operator) {
                words.insert(name.to_ascii_lowercase());
            }
            // Preserve contractions, hyphenated compounds and combining kana.
            prose.push(match c {
                '-' | '\'' | '’' | '\u{3099}' | '\u{309a}' => c,
                _ => ' ',
            });
            rest = &rest[if after_operator { n } else { c.len_utf8() }..];
        }
    }
    words.extend(
        content_stems(&prose)
            .into_iter()
            .filter(|w| w.contains(char::is_alphabetic))
            .map(|w| symbol(&w).to_lowercase()),
    );
    words
}

fn warning(s: &str) -> bool {
    let low = s.to_lowercase();
    [
        "counterexample",
        "counter-example",
        "refut",
        "falsif",
        "contradict",
        "environment failure",
        "environmental failure",
        "env_fail",
        "failed",
        "failure",
        "overflow",
        "underflow",
        "crash",
        "out of memory",
        "diverg",
    ]
    .iter()
    .any(|w| low.contains(w))
}
fn negative(o: Outcome) -> bool {
    matches!(
        o,
        Outcome::CounterexampleFound | Outcome::EnvFailureRetryable
    )
}

fn event_text(e: &EvidenceEvent) -> String {
    use super::ledger::ReportOutcome;
    let mut text = match &e.governance {
        None => format!("LegacyReport({:?})", e.outcome),
        Some((_, action)) => match action {
            Action::Check { outcome, .. } => format!("Check({outcome:?})"),
            Action::Report {
                outcome: ReportOutcome::EnvFail,
                ..
            } => "Report(EnvFailureRetryable)".into(),
            Action::Report { outcome, .. } => format!("Report({outcome:?})"),
            Action::Propose { .. } => format!("Proposal #{}", e.epoch),
            Action::Challenge { proposal, .. } => format!("Challenge to #{proposal}"),
            Action::Accept { proposal } | Action::AcceptWithNote { proposal, .. } => {
                format!("Accepted #{proposal}")
            }
            Action::Withdraw { proposal } | Action::WithdrawWithNote { proposal, .. } => {
                format!("Withdrawn #{proposal}")
            }
        },
    };
    if e.revision.occ_ids.len() > 1 {
        text.push_str(&format!(" joint_occ={:?}", e.revision.occ_ids));
    }
    for (key, value) in [
        ("scope", &e.revision.scope.legacy_text()),
        ("artifact", &e.witness.artifact),
        ("verifier", &e.witness.verifier),
        ("note", &e.witness.note),
    ] {
        if !value.is_empty() {
            text.push_str(&format!(" {key}={value:?}"))
        }
    }
    text
}

#[derive(Default)]
struct Matches {
    words: BTreeSet<String>,
    math: BTreeSet<MathRelation>,
}

impl Matches {
    fn requested(query: &str) -> Self {
        let numeric = |s: &str| {
            let s = s.trim_start_matches(['-', '+']);
            !s.is_empty() && number_len(s) == s.len()
        };
        Self {
            words: terms(query),
            // A purely numeric comparison does not identify a subject.
            math: extract_relations(query)
                .into_iter()
                .filter(|r| !numeric(&r.lhs) || !numeric(&r.rhs))
                .collect(),
        }
    }
}

impl ResearchIndex {
    /// Expand hits on prerequisites to the claims that consume them.
    fn dependents(&self, seed: u64) -> BTreeSet<u64> {
        let mut ids = BTreeSet::new();
        let mut pending = vec![seed];
        while let Some(id) = pending.pop() {
            if !ids.insert(id) {
                continue;
            }
            let o = self.lookup(id).unwrap().1;
            if matches!(
                o.role,
                OccurrenceRole::StandingAssumption
                    | OccurrenceRole::Definition
                    | OccurrenceRole::CaseClause
                    | OccurrenceRole::TableCell
            ) {
                pending.extend(self.reverse.get(&id).into_iter().flatten().copied())
            }
        }
        ids
    }

    pub fn rank(
        &self,
        query: &str,
        ledger: &EvidenceLedger,
        options: QueryOptions,
    ) -> Vec<Candidate> {
        self.rank_matches(
            &Matches::requested(query),
            &self.view(ledger, Default::default()),
            options,
        )
    }

    fn rank_matches(
        &self,
        requested: &Matches,
        view: &ResearchView,
        options: QueryOptions,
    ) -> Vec<Candidate> {
        if options.top_k == 0 {
            return Vec::new();
        }
        let mut matches: HashMap<u64, Matches> = HashMap::new();
        let mut operands = BTreeSet::new();
        for r in &requested.math {
            operands.extend(terms(&r.lhs));
            operands.extend(terms(&r.rhs));
            for &seed in self.math.lookup(r) {
                if view.dead(seed) {
                    continue;
                }
                for id in self.dependents(seed) {
                    matches.entry(id).or_default().math.insert(r.clone());
                }
            }
        }
        for w in &requested.words {
            for &seed in self.words.get(w).into_iter().flatten() {
                if view.dead(seed) {
                    continue;
                }
                // A variable alone is a lexical lead on its own occurrence.
                // Do not propagate it through an unmatched prerequisite.
                if operands.contains(w) {
                    matches.entry(seed).or_default().words.insert(w.clone());
                    continue;
                }
                for id in self.dependents(seed) {
                    matches.entry(id).or_default().words.insert(w.clone());
                }
            }
        }
        let projection = self.resident_projection(view.ledger);
        let exploring = matches!(
            options.mode,
            ResearchMode::Explore | ResearchMode::MlExperiment
        );
        let has_negatives = exploring
            && view.ledger.epoch() != 0
            && projection
                .epistemic_mask
                .iter()
                .any(|m| m & Outcome::CounterexampleFound as u16 != 0);
        let mut candidates = vec![];
        for (id, hits) in matches {
            let (_, o) = self.lookup(id).unwrap();
            if view.dead(id) || o.is_local() || o.role == OccurrenceRole::StandingAssumption {
                continue;
            }
            let mask = projection.epistemic_mask[self.locations[&id].2];
            if options.mode == ResearchMode::Proof
                && (mask & Outcome::FormallyChecked as u16 == 0 || !view.proof_eligible(id))
            {
                continue;
            }
            let mut score = hits.words.len() as f64 + 4.0 * hits.math.len() as f64;
            if !requested.math.is_empty() && hits.math.is_empty() {
                score *= 0.25
            }
            let preferred = match options.mode {
                ResearchMode::Counterexample => Outcome::CounterexampleFound as u16,
                ResearchMode::MlExperiment => {
                    Outcome::EnvFailureRetryable as u16 | Outcome::ReproducedUnderScope as u16
                }
                _ => 0,
            };
            let refuted = has_negatives
                && (view.refuted(id)
                    || !self.dependencies(id).is_empty()
                        && self.closure(id).is_some_and(|chain| {
                            chain.into_iter().any(|n| n != id && view.refuted(n))
                        }));
            if exploring && mask != 0 {
                let divisor = 1 + view.stall_count(id);
                score /= (divisor * divisor) as f64;
            }
            if refuted {
                score /= 16.0;
            } else if mask & preferred != 0 {
                score *= 3.0
            }
            if options.mode == ResearchMode::MlExperiment
                && matches!(
                    o.role,
                    OccurrenceRole::ExperimentResult | OccurrenceRole::TableCell
                )
            {
                score *= 1.5
            }
            if options.mode == ResearchMode::Counterexample && warning(&self.text(id)) {
                score *= 1.5
            }
            candidates.push(Candidate {
                occ_id: id,
                score,
                family_rank: 1,
            });
        }
        let order = |a: &Candidate, b: &Candidate| {
            b.score.total_cmp(&a.score).then(a.occ_id.cmp(&b.occ_id))
        };
        candidates.sort_by(order);
        let mut ranks = HashMap::new();
        for c in &mut candidates {
            let rank = ranks.entry(self.cold.family(c.occ_id)).or_insert(0);
            *rank += 1;
            c.family_rank = *rank;
            c.score /= *rank as f64;
        }
        candidates.sort_by(order);
        candidates.truncate(options.top_k);
        candidates
    }

    /// Topological order on the traversed edges. Never emit a partial or
    /// cyclic prerequisite chain, even for external adapter input.
    pub fn closure(&self, id: u64) -> Option<Vec<u64>> {
        self.checked_closure(id).ok()
    }

    pub(super) fn checked_closure(&self, id: u64) -> Result<Vec<u64>, &'static str> {
        let mut stack = vec![(id, false)];
        let mut visiting = HashSet::new();
        let mut done = HashSet::new();
        let mut output = vec![];
        while let Some((x, exit)) = stack.pop() {
            if done.contains(&x) {
                continue;
            }
            if exit {
                visiting.remove(&x);
                done.insert(x);
                output.push(x);
                continue;
            }
            if self
                .lookup(x)
                .ok_or("unsupported_prerequisites")?
                .1
                .is_local()
            {
                return Err("uncertain_occurrence");
            }
            if !visiting.insert(x) {
                return Err("unsupported_prerequisites");
            }
            stack.push((x, true));
            for edge in self.dependencies(x).iter().rev() {
                if edge.kind.is_prerequisite() {
                    stack.push((edge.to_occ, false))
                }
            }
        }
        Ok(output)
    }

    // A name or formula is a lead, never a revision equivalence. Keep the
    // other occurrence's ID, text, qualifiers and events separate.
    fn related(&self, ids: &[u64], view: &ResearchView) -> BTreeSet<u64> {
        let mut possible = BTreeSet::new();
        for &id in ids {
            for edge in self.dependencies(id) {
                if edge.kind == DependencyKind::RefersTo {
                    possible.insert(edge.to_occ);
                }
            }
            // A note may cite a theorem without repeating its symbols.
            possible.extend(
                self.reverse
                    .get(&id)
                    .into_iter()
                    .flatten()
                    .filter(|&&other| {
                        self.dependencies(other)
                            .iter()
                            .any(|e| e.to_occ == id && e.kind == DependencyKind::RefersTo)
                    })
                    .copied(),
            );
            let text = self.text(id);
            for name in named_anchors(&text) {
                possible.extend(self.names.get(&name).into_iter().flatten().copied());
            }
            for r in extract_relations(&text) {
                possible.extend(self.math.lookup(&r));
            }
        }
        possible.retain(|id| {
            let (d, o) = self.lookup(*id).unwrap();
            !ids.contains(id)
                && !o.is_local()
                && o.role != OccurrenceRole::StandingAssumption
                && (view.current(*id).any(|e| negative(e.outcome)) || warning(d.raw(o)))
        });
        possible
    }

    fn bundle(&self, c: Candidate, view: &ResearchView, mode: ResearchMode) -> Option<Bundle> {
        use OccurrenceRole::*;
        let mut ids = self.closure(c.occ_id)?;
        // Display row/column labels alongside a value without treating them
        // as proof obligations or hashing them as prerequisite arcs.
        let mut shown: HashSet<_> = ids.iter().copied().collect();
        let mut cursor = 0;
        while cursor < ids.len() {
            for edge in self.dependencies(ids[cursor]) {
                if edge.kind == DependencyKind::TableCondition
                    && shown.insert(edge.to_occ)
                    && !view.dead(edge.to_occ)
                {
                    ids.push(edge.to_occ);
                }
            }
            cursor += 1;
        }
        // Proof-mode ranking already checked this immutable view and closure.
        if ids.iter().any(|&id| view.dead(id)) {
            return None;
        }
        let direct = ids.len();
        let leads = self.related(&ids, view);
        let mut unique = shown;
        for id in leads {
            if let Some(chain) = self
                .closure(id)
                .filter(|chain| chain.iter().all(|&n| !view.dead(n)))
            {
                ids.extend(chain.into_iter().filter(|k| unique.insert(*k)))
            }
        }
        let mut lines = vec![];
        let mut info = BTreeSet::new();
        for (i, id) in ids.iter().copied().enumerate() {
            let text = self.text(id);
            let (_, o) = self.lookup(id).unwrap();
            let tag = if i >= direct {
                "Related lead"
            } else if id == c.occ_id && mode == ResearchMode::Proof {
                "Premise"
            } else {
                match o.role {
                    StandingAssumption => "Assumption",
                    Definition => "Definition",
                    CaseClause => "Case",
                    TableCell => "Cell",
                    ExperimentResult => "Result",
                    _ => "Claim",
                }
            };
            let flags = view.badges(id, o.uncertainty_flags);
            let mut line = if flags.is_empty() {
                format!("[{tag} occ={id}] {text}")
            } else {
                format!("[{tag} occ={id}] [{}] {text}", flags.join(" "))
            };
            for e in view.current(id) {
                if i >= direct && !negative(e.outcome) {
                    continue;
                }
                line.push_str("\n  ");
                line.push_str(&event_text(e));
            }
            lines.push((id, line, 0));
            if i < direct {
                info.extend(terms(&text).into_iter().map(Information::Word));
                info.extend(
                    extract_relations(&text)
                        .into_iter()
                        .map(Information::Relation),
                );
            }
        }
        let mut features = ResearchFeatures10::default();
        let id = c.occ_id;
        let (d, o) = self.lookup(id)?;
        features.set(0, if d.extractor_id.is_empty() { 0 } else { 255 });
        features.set(1, if o.uncertainty_flags == 0 { 255 } else { 64 });
        if direct > 1 || inline_condition(&self.text(id)).is_some() {
            features.set(2, 255)
        }
        features.set(
            3,
            if o.uncertainty_flags & UNRESOLVED_REF == 0 {
                255
            } else {
                0
            },
        );
        let evidence: BTreeSet<_> = view
            .current(id)
            .filter(|e| {
                matches!(
                    e.outcome,
                    Outcome::ReproducedUnderScope | Outcome::FormallyChecked
                ) && e.governance.is_some()
                    && !e.witness.verifier.is_empty()
                    && !e.witness.artifact.is_empty()
            })
            .map(|e| &e.witness.verifier)
            .collect();
        if !evidence.is_empty() {
            features.set(4, evidence.len().saturating_mul(64).min(255) as u8)
        }
        features.set(5, (c.score * 32.).min(255.) as u8);
        features.set(6, if view.premise(id) { 0 } else { 192 });
        features.set(
            7,
            if ids.len() > direct || view.current(id).any(|e| negative(e.outcome)) {
                255
            } else {
                0
            },
        );
        if view.current(id).any(|e| !e.witness.verifier.is_empty()) {
            features.set(
                9,
                if view
                    .current(id)
                    .any(|e| e.outcome == Outcome::EnvFailureRetryable)
                {
                    64
                } else {
                    255
                },
            )
        }
        Some(Bundle {
            c,
            lines,
            direct,
            info,
            features,
        })
    }

    pub fn query<T: Tokenizer>(
        &self,
        query: &str,
        ledger: &EvidenceLedger,
        options: QueryOptions,
        tok: &T,
    ) -> String {
        self.query_with_features(query, ledger, options, tok, |_, f| f)
    }

    /// Allow external feature observations, including wholly missing rows.
    /// Eligibility and required evidence are independent of this callback.
    pub fn query_with_features<T: Tokenizer>(
        &self,
        query: &str,
        ledger: &EvidenceLedger,
        options: QueryOptions,
        tok: &T,
        observe: impl Fn(u64, ResearchFeatures10) -> ResearchFeatures10,
    ) -> String {
        self.view(ledger, Default::default())
            .pack(query, options, tok, observe)
    }
}
impl ResearchView<'_> {
    fn refuted(&self, id: u64) -> bool {
        self.ledger.conflicting_refutation(id, &self.scope)
            || self.ledger.current(id).any(|e| {
                // Auditor objections and candidate reports share the negative bit.
                e.outcome == Outcome::CounterexampleFound
                    && e.revision.occ_ids.len() == 1
                    && (self.scope.is_empty()
                        || e.revision.scope.is_empty()
                        || e.revision.scope == self.scope)
                    && matches!(
                        e.governance,
                        None | Some((
                            _,
                            Action::Check {
                                outcome: CheckOutcome::Refuted,
                                ..
                            }
                        ))
                    )
            })
    }

    fn stall_count(&self, id: u64) -> usize {
        let revision = ClaimRevision {
            occ_ids: vec![id],
            scope: self.scope.clone(),
        };
        let state = self.ledger.state(&revision);
        let mut stalls = 0usize;
        let mut observations = 0usize;
        let mut context = None;
        // A later challenge can hide an earlier pass from current(). Keep
        // that boundary when the receipt still matches the live graph.
        for e in self.ledger.for_occ(id).filter(|e| e.revision == revision) {
            match &e.governance {
                Some((
                    _,
                    Action::Check {
                        outcome: CheckOutcome::FormalPass | CheckOutcome::Reproduced,
                        context_sha256,
                        ..
                    },
                )) if *context.get_or_insert_with(|| self.index.context_sha256(&revision))
                    == Some(*context_sha256) =>
                {
                    stalls = 0;
                    observations = 0;
                }
                Some((_, Action::Challenge { .. })) if state.pending.contains(&e.epoch) => {
                    stalls += 1
                }
                Some((
                    _,
                    Action::Check {
                        outcome: CheckOutcome::CheckFailed,
                        ..
                    },
                )) => stalls += 1,
                Some((_, Action::Report { .. })) if e.outcome == Outcome::Inconclusive => {
                    stalls += 1
                }
                None if e.outcome == Outcome::Inconclusive => observations += 1,
                None if e.outcome == Outcome::Revoked => observations = 0,
                _ => {}
            }
        }
        (stalls + observations).min(5)
    }

    fn badges(&self, id: u64, uncertainty: u16) -> Vec<&'static str> {
        let (state, stale) = self.revision_state(&ClaimRevision {
            occ_ids: vec![id],
            scope: self.scope.clone(),
        });
        [
            (uncertainty & UNPROVED_HOLE != 0, "unproved_hole"),
            (uncertainty & UNTRUSTED_AXIOM != 0, "untrusted_axiom"),
            (uncertainty & UNRESOLVED_REF != 0, "unresolved_ref"),
            (self.vacuous(id), "vacuous"),
            (stale, "stale"),
            (!state.pending.is_empty(), "challenged"),
            (self.refuted(id), "refuted"),
            (self.stall_count(id) >= 2, "stalled"),
        ]
        .into_iter()
        .filter_map(|(active, label)| active.then_some(label))
        .collect()
    }

    pub fn query<T: Tokenizer>(&self, query: &str, options: QueryOptions, tok: &T) -> String {
        self.pack(query, options, tok, |_, f| f)
    }
    fn pack<T: Tokenizer>(
        &self,
        query: &str,
        options: QueryOptions,
        tok: &T,
        observe: impl Fn(u64, ResearchFeatures10) -> ResearchFeatures10,
    ) -> String {
        if options.budget_tokens == 0 {
            return String::new();
        }
        let requested = Matches::requested(query);
        let mut bundles: Vec<_> = self
            .index
            .rank_matches(&requested, self, options)
            .into_iter()
            .filter_map(|c| self.index.bundle(c, self, options.mode))
            .collect();
        let formulas: BTreeSet<_> = requested
            .math
            .into_iter()
            .map(Information::Relation)
            .collect();
        let keywords: BTreeSet<_> = requested.words.into_iter().map(Information::Word).collect();
        let mut rendered = String::new();
        let mut included = HashSet::new();
        let mut seen = BTreeSet::new();
        // Estimate each distinct rendered line once. A line may be a
        // prerequisite of several candidates or a differently tagged lead.
        let mut costs = HashMap::new();
        // Short warnings stay atomic. Only oversized leads have a fallback,
        // which retains the occurrence and badges without implying a clean claim.
        const MAX_ATOMIC_LEAD: usize = 64;
        let mut warnings = HashMap::new();
        for b in &mut bundles {
            for (j, (id, line, n)) in b.lines.iter_mut().enumerate() {
                *n = *costs
                    .entry(line.as_str())
                    .or_insert_with(|| tok.encode_text(line).len());
                if j >= b.direct && *n > MAX_ATOMIC_LEAD {
                    let id = *id;
                    warnings.entry(id).or_insert_with(|| {
                        let (_, o) = self.index.lookup(id).unwrap();
                        let mut flags = self.badges(id, o.uncertainty_flags);
                        flags.push("warning");
                        let text = format!(
                            "[Related lead occ={id}] [{}] Details omitted for budget.",
                            flags.join(" ")
                        );
                        let cost = tok.encode_text(&text).len();
                        (text, cost)
                    });
                }
            }
        }
        drop(costs);
        let mut summarized = HashSet::new();
        let mut cost = 0usize;
        let mut boundaries = vec![];
        while !bundles.is_empty() {
            let covered =
                !formulas.is_empty() && formulas.is_subset(&seen) && keywords.is_subset(&seen);
            let mut best = None;
            let mut gain = 0.;
            for (i, b) in bundles.iter().enumerate() {
                if included.contains(&b.c.occ_id) {
                    continue;
                }
                // Keep lexical fallbacks until the packed answer actually
                // covers the query. Once it does, avoid padding an exact
                // answer with unrelated values of the same variable.
                if covered
                    && b.info.is_disjoint(&formulas)
                    && self.current(b.c.occ_id).next().is_none()
                {
                    continue;
                }
                let new = b.info.difference(&seen).count();
                if new == 0 && b.c.family_rank > 1 && self.current(b.c.occ_id).next().is_none() {
                    continue;
                }
                let added_cost = |compact: bool| {
                    b.lines
                        .iter()
                        .enumerate()
                        .filter(|(j, (id, _, _))| {
                            !included.contains(id) && (*j < b.direct || !summarized.contains(id))
                        })
                        .map(|(j, (id, _, n))| {
                            if compact && j >= b.direct {
                                warnings.get(id).map_or(*n, |x| x.1)
                            } else {
                                *n
                            }
                        })
                        .sum::<usize>()
                };
                let mut added = added_cost(false);
                let compact = cost.saturating_add(added) > options.budget_tokens;
                if compact {
                    if warnings.is_empty() {
                        continue;
                    }
                    added = added_cost(true);
                    if cost.saturating_add(added) > options.budget_tokens {
                        continue;
                    }
                }
                let mut features = b.features;
                features.set(8, (255 * new / b.info.len().max(1)) as u8);
                let utility = observe(b.c.occ_id, features).utility();
                let score = b.c.score * utility / (added.max(1) as f64).sqrt();
                if score > gain {
                    gain = score;
                    best = Some((i, added, compact))
                }
            }
            let Some((i, added, compact)) = best else {
                break;
            };
            let b = bundles.remove(i);
            boundaries.push(rendered.len());
            for (j, (id, line, _)) in b.lines.into_iter().enumerate() {
                if included.contains(&id) || (j >= b.direct && summarized.contains(&id)) {
                    continue;
                }
                if !rendered.is_empty() {
                    rendered.push('\n')
                }
                if let Some((warning, _)) = warnings.get(&id).filter(|_| compact && j >= b.direct) {
                    // A warning cannot satisfy a later mandatory prerequisite.
                    summarized.insert(id);
                    rendered.push_str(warning);
                } else {
                    included.insert(id);
                    rendered.push_str(&line);
                }
            }
            cost += added;
            seen.extend(b.info);
        }
        // Token boundaries can change across newlines. Verify the whole answer
        // once, then search complete bundle prefixes only if it overflowed.
        if tok.encode_text(&rendered).len() > options.budget_tokens {
            let mut lo = 0;
            let mut hi = boundaries.len();
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if tok.encode_text(&rendered[..boundaries[mid]]).len() <= options.budget_tokens {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            rendered.truncate(boundaries.get(lo).copied().unwrap_or(0));
        }
        rendered
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Information {
    Word(String),
    Relation(MathRelation),
}
struct Bundle {
    c: Candidate,
    lines: Vec<(u64, String, usize)>,
    direct: usize,
    info: BTreeSet<Information>,
    features: ResearchFeatures10,
}
