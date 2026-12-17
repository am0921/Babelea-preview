//! Exact one-action counterfactual for conjunctions of *mandatory* dependencies.
//! Does not infer necessity from text mentions or infer that a downstream claim is false.
use super::{
    array, closed, field, id, ids,
    ir::{OccurrenceRole, UNRESOLVED_REF},
    num, ResearchView, J,
};
use crate::json::obj;
use std::collections::VecDeque;
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub enum State {
    Checked,
    Open,
    Retry,
    Challenge,
    Refuted,
}
use State::*;
#[derive(Copy, Clone, PartialEq, Debug)]
enum Needs {
    Ready,
    One(usize),
    Many,
}
use Needs::*;
impl Needs {
    fn merge(self, b: Self) -> Self {
        match (self, b) {
            (Ready, x) | (x, Ready) => x,
            (One(i), One(j)) if i == j => self,
            _ => Many,
        }
    }
}
#[derive(Default, Debug, Eq, PartialEq, Clone, Copy)]
pub struct Info {
    pub blocked_by_refutation: bool,
    pub under_challenge: bool,
    pub action: bool,
    pub restored: usize,
    pub newly_ready: usize,
}
pub fn analyze(s: &[State], deps: &[Vec<usize>]) -> Result<Vec<Info>, &'static str> {
    analyze_selected(s, deps, |_| true)
}
fn analyze_selected(
    s: &[State],
    deps: &[Vec<usize>],
    include: impl Fn(usize) -> bool,
) -> Result<Vec<Info>, &'static str> {
    let n = s.len();
    if deps.len() != n {
        return Err("size");
    }
    let mut rev = vec![vec![]; n];
    let mut queue = VecDeque::new();
    let mut left = vec![0; n];
    for (i, prereqs) in deps.iter().enumerate() {
        left[i] = prereqs.len();
        if prereqs.is_empty() {
            queue.push_back(i)
        }
        for &p in prereqs {
            rev.get_mut(p).ok_or("missing dependency")?.push(i)
        }
    }
    let mut info = vec![Info::default(); n];
    let mut needs = vec![Ready; n];
    let mut seen = 0;
    while let Some(i) = queue.pop_front() {
        seen += 1;
        let mut required = Ready;
        let mut dead = false;
        let mut review = false;
        for &p in &deps[i] {
            dead |= info[p].blocked_by_refutation || s[p] == Refuted;
            review |= info[p].under_challenge || s[p] == Challenge;
            required = required.merge(needs[p]);
        }
        info[i].blocked_by_refutation = dead;
        info[i].under_challenge = review;
        if !dead && s[i] != Refuted {
            if let (One(j), true) = (required, include(i)) {
                if s[i] == Checked {
                    info[j].restored += 1
                } else {
                    info[j].newly_ready += 1
                }
            }
            if s[i] != Checked {
                info[i].action = required == Ready;
                required = required.merge(One(i));
            }
        }
        needs[i] = required;
        for &j in &rev[i] {
            left[j] -= 1;
            if left[j] == 0 {
                queue.push_back(j)
            }
        }
    }
    if seen != n {
        return Err("cycle");
    }
    Ok(info)
}
impl ResearchView<'_> {
    /// Validate the entire graph before filtering to targets and their ancestors.
    pub fn frontier(&self, request: &J) -> Result<J, String> {
        self.frontier_with_limits(request, 20, 100)
    }

    /// Include the entire branch registry before the swarm applies its own history.
    pub fn swarm_frontier(&self, request: &J) -> Result<J, String> {
        let capacity = babelea_core::swarm::MAX_BRANCHES;
        self.frontier_with_limits(request, capacity, capacity)
    }

    fn frontier_with_limits(&self, request: &J, default: usize, max: usize) -> Result<J, String> {
        closed(request, &["requires", "targets", "limit"])?;
        let limit = match request.get("limit") {
            None => default,
            Some(J::UInt(n)) if (1..=max as u64).contains(n) => *n as usize,
            _ => return Err(format!("expected limit in 1..={max}")),
        };
        let keys = &self.index.dense;
        let dense = &self.index.locations;
        let get = |v: &J| {
            dense
                .get(&id(v)?)
                .map(|entry| entry.2)
                .ok_or_else(|| "unknown frontier occurrence".to_string())
        };
        let mut deps = vec![vec![]; keys.len()];
        let mut unsupported = vec![false; keys.len()];
        let mut states = Vec::with_capacity(keys.len());
        let mut retired = vec![false; keys.len()];
        for (i, &n) in keys.iter().enumerate() {
            let (_, o) = self.index.lookup(n).unwrap();
            for edge in self.index.dependencies(n) {
                if edge.kind.is_prerequisite() {
                    deps[i].push(dense.get(&edge.to_occ).ok_or("missing dependency")?.2);
                }
            }
            let s = self.state(n);
            retired[i] = self.dead(n) || o.is_local();
            unsupported[i] = retired[i] || o.uncertainty_flags != 0;
            states.push(
                if s.refuted || self.ledger.conflicting_refutation(n, &self.scope) {
                    Refuted
                } else if !s.pending.is_empty() || s.require_review && !s.reviewed {
                    Challenge
                } else if !unsupported[i] && (o.is_hypothesis() || s.proof_eligible()) {
                    Checked
                } else if s.retryable {
                    Retry
                } else {
                    Open
                },
            );
        }
        let mut extra = std::collections::BTreeMap::<_, Vec<_>>::new();
        for edge in array(request, "requires", 1_000_000)? {
            closed(edge, &["claim", "premise"])?;
            let i = get(field(edge, "claim")?)?;
            let p = get(field(edge, "premise")?)?;
            deps[i].push(p);
            extra.entry(keys[i]).or_default().push(keys[p]);
        }
        let targets = array(request, "targets", keys.len())?;
        let mut selected = vec![targets.is_empty(); keys.len()];
        let mut queue = targets.iter().map(get).collect::<Result<Vec<_>, _>>()?;
        while let Some(i) = queue.pop() {
            if !std::mem::replace(&mut selected[i], true) {
                queue.extend(&deps[i]);
            }
        }
        // Disabled nodes are permanent blockers, but a withdrawal is not a
        // refutation. Propagate disability separately from the two threat flags.
        let mut vacuous = vec![];
        for (i, &n) in keys.iter().enumerate() {
            if selected[i] && !retired[i] && self.vacuous_with(n, &extra) {
                vacuous.push(n);
                retired[i] = true;
            }
        }
        let mut reverse = vec![vec![]; keys.len()];
        for (i, row) in deps.iter().enumerate() {
            for &p in row {
                reverse[p].push(i);
            }
            if self.index.lookup(keys[i]).unwrap().1.uncertainty_flags & UNRESOLVED_REF != 0 {
                retired[i] = true
            }
        }
        queue.extend((0..keys.len()).filter(|&i| retired[i]));
        while let Some(i) = queue.pop() {
            unsupported[i] = true;
            for &j in &reverse[i] {
                if !std::mem::replace(&mut retired[j], true) {
                    queue.push(j)
                }
            }
        }
        for (i, &n) in keys.iter().enumerate() {
            selected[i] &= self.index.lookup(n).unwrap().1.role != OccurrenceRole::TableCell;
        }
        // Count only selected, live dependents. Still detect cycles in the
        // complete input graph and preserve threats through withdrawn nodes.
        let info = analyze_selected(&states, &deps, |i| selected[i] && !retired[i])?;
        let mut agenda = vec![];
        let mut threatened = vec![];
        for (i, x) in info.iter().enumerate() {
            if !selected[i] || self.dead(keys[i]) {
                continue;
            }
            let mut reasons = vec![];
            if x.blocked_by_refutation {
                reasons.push(J::Str("refuted_dependency".into()))
            }
            if x.under_challenge {
                reasons.push(J::Str("challenged_dependency".into()))
            }
            if !reasons.is_empty() {
                threatened.push(obj(vec![
                    ("occ_id", num(keys[i])),
                    ("reason", J::Arr(reasons)),
                ]))
            }
            if x.action && !retired[i] {
                agenda.push(i)
            }
        }
        let rank = |&i: &usize| {
            let x = info[i];
            (
                std::cmp::Reverse((
                    x.restored + x.newly_ready,
                    x.restored,
                    states[i] == Challenge,
                    states[i] == Retry,
                )),
                keys[i],
            )
        };
        if agenda.len() > limit {
            agenda.select_nth_unstable_by_key(limit, rank);
            agenda.truncate(limit)
        }
        agenda.sort_unstable_by_key(rank);
        let actions = agenda
            .into_iter()
            .map(|i| {
                let x = info[i];
                let action = match states[i] {
                    Retry => "retry",
                    Challenge => "resolve",
                    _ => "check",
                };
                let (doc, o) = self.index.lookup(keys[i]).unwrap();
                obj(vec![
                    ("occ_id", num(keys[i])),
                    ("doc_id", J::Str(doc.doc_id.clone())),
                    ("role", J::Str(format!("{:?}", o.role))),
                    (
                        "scope_path",
                        J::Arr(o.scope_path.iter().cloned().map(J::Str).collect()),
                    ),
                    (
                        "preview",
                        J::Str(doc.raw(o).trim().chars().take(120).collect()),
                    ),
                    ("action", J::Str(action.into())),
                    ("restored", J::UInt(x.restored as u64)),
                    ("newly_ready", J::UInt(x.newly_ready as u64)),
                ])
            })
            .collect();
        Ok(obj(vec![
            ("actions", J::Arr(actions)),
            ("vacuous", ids(vacuous)),
            ("threatened", J::Arr(threatened)),
            (
                "unsupported",
                ids((0..keys.len())
                    .filter(|&i| selected[i] && unsupported[i])
                    .map(|i| keys[i])),
            ),
            ("snapshot", self.snapshot()),
        ]))
    }
}
