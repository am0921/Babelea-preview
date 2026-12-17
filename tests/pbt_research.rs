//! Differential properties against independent finite-order, history replay,
//! and transitive-closure oracles. The generators shrink by failure class.
use babelea::pbt;
use babelea::{
    overlay::OverlayEngine,
    research::{
        ir::{DependencyKind, OccurrenceRole},
        ledger::{Action, Actor, CheckOutcome, ReportOutcome, Role, State, Witness},
        math_rel::extract_relations,
        ClaimRevision, EvidenceLedger, Outcome, QueryOptions, ResearchDocIR, ResearchIndex,
        ResearchMode,
    },
    serve::{parse_json, sigma_rpc::handle_sigma_rpc_method, JsonVal as J},
    tokenizer::{NaiveTokenizer, O200kTokenizer, Tokenizer},
};
use std::{collections::BTreeSet, fs, path::PathBuf};
use Action::*;

mod compose_oracle {
    use super::pbt;
    use babelea::research::compose::{core, Op::*, Row, Term::*};
    // For 3 variables and constants 0 and 4 there is room for all strict order
    // types in -3..7. Independent oracle, no graph operations.
    fn brute(rows: &[Row]) -> bool {
        for a in -3..=7 {
            for b in -3..=7 {
                for c in -3..=7 {
                    let val = |t| match t {
                        N(v) => v,
                        X(i) => [a, b, c][i],
                    };
                    if rows.iter().all(|&Row(_, x, op, y)| {
                        let (x, y) = (val(x), val(y));
                        match op {
                            Lt => x < y,
                            Le => x <= y,
                            Eq => x == y,
                            Ne => x != y,
                        }
                    }) {
                        return true;
                    }
                }
            }
        }
        false
    }
    fn prop(bytes: &[u8]) -> pbt::Check {
        let terms = [X(0), X(1), X(2), N(0), N(4)];
        let mut rows: Vec<_> = bytes
            .chunks_exact(3)
            .enumerate()
            .map(|(i, b)| {
                Row(
                    (i / 2) as u64,
                    terms[b[0] as usize % 5],
                    [Lt, Le, Eq, Ne][b[1] as usize % 4],
                    terms[b[2] as usize % 5],
                )
            })
            .collect();
        let sat = brute(&rows);
        let ids = core(&rows);
        if ids.is_empty() != sat {
            return Err("SAT disagreement");
        }
        rows.reverse();
        if core(&rows) != ids {
            return Err("order instability");
        }
        if !sat {
            rows.retain(|r| ids.contains(&r.0));
            if brute(&rows) {
                return Err("invalid core");
            }
            for id in ids {
                let smaller: Vec<_> = rows.iter().copied().filter(|r| r.0 != id).collect();
                if !brute(&smaller) {
                    return Err("redundant occurrence");
                }
            }
        }
        Ok(())
    }
    #[test]
    fn exact_reals_and_group_minimality() {
        pbt::check("dense order and core", 8283, 15000, 36, prop);
    }
}
mod frontier_oracle {
    use super::pbt;
    use babelea::research::frontier::{analyze, Info, State, State::*};
    // Independent baseline: transitive closure and compare all rows before and after each possible action.
    fn slow(s: &[State], d: &[Vec<usize>]) -> Vec<Info> {
        let n = s.len();
        let mut reach = vec![vec![false; n]; n];
        for (i, row) in d.iter().enumerate() {
            for &p in row {
                reach[i][p] = true
            }
        }
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    reach[i][j] |= reach[i][k] && reach[k][j]
                }
            }
        }
        let ready = |i: usize, skip| (0..n).all(|j| j == skip || !reach[i][j] || s[j] == Checked);
        (0..n)
            .map(|i| {
                let mut a = Info {
                    action: ready(i, n) && !matches!(s[i], Checked | Refuted),
                    blocked_by_refutation: (0..n).any(|j| reach[i][j] && s[j] == Refuted),
                    under_challenge: (0..n).any(|j| reach[i][j] && s[j] == Challenge),
                    ..Info::default()
                };
                if a.action {
                    for (j, &state) in s.iter().enumerate() {
                        if state != Refuted && !ready(j, n) && ready(j, i) {
                            if state == Checked {
                                a.restored += 1
                            } else {
                                a.newly_ready += 1
                            }
                        }
                    }
                }
                a
            })
            .collect()
    }
    fn prop(b: &[u8]) -> pbt::Check {
        let n = b.len() / 2;
        let mut d = vec![vec![]; n];
        let mut s = vec![];
        for i in 0..n {
            s.push([Checked, Checked, Checked, Open, Retry, Challenge, Refuted][b[i] as usize % 7]);
            for j in 0..i {
                if b[n + i].rotate_left((j % 8) as u32) & 3 == 0 {
                    d[i].push(j)
                }
            }
        }
        let a = analyze(&s, &d).unwrap();
        if a != slow(&s, &d) {
            return Err("counterfactual disagreement");
        }
        for row in &mut d {
            row.reverse();
            row.extend_from_within(..);
        }
        if analyze(&s, &d).unwrap() != a {
            return Err("duplicate edges");
        }
        s.reverse();
        d.reverse();
        for x in d.iter_mut().flatten() {
            *x = n - 1 - *x
        }
        if analyze(&s, &d)
            .unwrap()
            .iter()
            .rev()
            .copied()
            .collect::<Vec<_>>()
            != a
        {
            return Err("id order");
        }
        Ok(())
    }
    #[test]
    fn diamond_counts() {
        pbt::check("frontier vs closure", 2082, 25000, 44, prop);
        assert!(analyze(&[Open, Open], &[vec![1], vec![0]]).is_err());
        assert!(analyze(&[Open], &[vec![1]]).is_err());
    }
}

fn actor(s: &str) -> Actor {
    s.parse().unwrap()
}
fn propose(pending: BTreeSet<u64>) -> Action {
    Propose {
        require_review: false,
        context_sha256: [4; 32],
        subject_sha256: [1; 32],
        answers: pending,
        note: "response".into(),
    }
}
fn bound(idx: &ResearchIndex, r: &ClaimRevision, mut action: Action) -> Action {
    if let Propose { context_sha256, .. } | Check { context_sha256, .. } = &mut action {
        *context_sha256 = idx.context_sha256(r).unwrap();
    }
    action
}
fn receipt(proposal: u64, outcome: CheckOutcome) -> Action {
    Check {
        proposal,
        context_sha256: [4; 32],
        subject_sha256: [1; 32],
        plan_sha256: [2; 32],
        result_sha256: [3; 32],
        outcome,
    }
}

// Rebuild from the log including a candidate, rejecting the first invalid
// transition. No reference to the production reducer or its cached state.
fn oracle(log: &[(u64, Actor, Action)]) -> Option<State> {
    let mut current = None;
    let mut blockers = BTreeSet::new();
    let mut approval = None;
    let mut checked = None;
    let mut reproduced = None;
    let mut retry = false;
    let mut ever_blocked = false;
    let mut refuted = false;
    for (i, a, e) in log {
        let active = |epoch: &u64| current.as_ref().is_some_and(|(j, _, _, _)| j == epoch);
        match e {
            Propose {
                context_sha256,
                subject_sha256,
                answers,
                note,
                require_review: false,
            } if a.role == Role::Proposer
                && *context_sha256 != [0; 32]
                && *subject_sha256 != [0; 32]
                && answers == &blockers
                && (answers.is_empty() || !note.trim().is_empty()) =>
            {
                current = Some((*i, a.clone(), *subject_sha256, *context_sha256));
                retry = false;
            }
            Challenge {
                proposal,
                objection,
            } if active(proposal) && a.role == Role::Auditor && !objection.trim().is_empty() => {
                ever_blocked = true;
                blockers.insert(*i);
                approval = None;
                checked = None;
                reproduced = None;
            }
            Accept { proposal } if active(proposal) && a.role == Role::Auditor => {
                let (_, author, _, _) = current.as_ref()?;
                if author.family == a.family
                    || author.principal == a.principal
                    || blockers.iter().any(|v| v >= proposal)
                {
                    return None;
                }
                approval = Some(*proposal);
                blockers.clear()
            }
            Withdraw { proposal } if active(proposal) && a.role == Role::Proposer => {
                if &current.as_ref()?.1 != a {
                    return None;
                }
                current = None;
                retry = false;
            }
            Check {
                proposal,
                context_sha256,
                subject_sha256,
                plan_sha256,
                result_sha256,
                outcome,
            } if active(proposal)
                && a.role == Role::Verifier
                && *plan_sha256 != [0; 32]
                && *result_sha256 != [0; 32] =>
            {
                if &current.as_ref()?.2 != subject_sha256 || &current.as_ref()?.3 != context_sha256
                {
                    return None;
                }
                retry = *outcome == CheckOutcome::EnvFail;
                match outcome {
                    CheckOutcome::FormalPass | CheckOutcome::Reproduced => {
                        if !blockers.is_empty() || ever_blocked && approval != Some(*proposal) {
                            return None;
                        }
                        if *outcome == CheckOutcome::FormalPass {
                            checked = Some(*proposal);
                        } else {
                            reproduced = Some(*proposal);
                        }
                    }
                    CheckOutcome::CheckFailed => {
                        ever_blocked = true;
                        blockers.insert(*i);
                        approval = None;
                        checked = None;
                        reproduced = None;
                    }
                    CheckOutcome::Refuted => {
                        refuted = true;
                        checked = None;
                        reproduced = None
                    }
                    CheckOutcome::EnvFail => {}
                }
            }
            Report { outcome, .. } => retry |= *outcome == ReportOutcome::EnvFail,
            _ => return None,
        }
    }
    let proposal = current.as_ref().map(|p| p.0);
    Some(State {
        proposal,
        author: current.as_ref().map(|p| p.1.clone()),
        context_sha256: current.as_ref().map(|p| p.3),
        subject_sha256: current.map(|p| p.2),
        pending: blockers,
        ever_challenged: ever_blocked,
        require_review: ever_blocked,
        reviewed: proposal.is_some() && approval == proposal,
        formal: proposal.is_some() && checked == proposal,
        reproduced: proposal.is_some() && reproduced == proposal,
        retryable: retry,
        refuted,
        last_epoch: log.last().map_or(0, |row| row.0),
    })
}
fn history(bytes: &[u8]) -> pbt::Check {
    let mut state = State::default();
    let mut log = vec![];
    for (k, &b) in bytes.iter().enumerate() {
        let epoch = k as u64 + 1;
        let proposal = state.proposal.unwrap_or(0);
        let proposer = actor(if b & 32 == 0 {
            "Astra:p:proposer"
        } else {
            "Carbon:q:proposer"
        });
        let auditor = actor(
            [
                "Astra:p:auditor",
                "Carbon:q:auditor",
                "Astra:q:auditor",
                "Carbon:p:auditor",
            ][(b >> 6) as usize],
        );
        let verifier = actor("host:check:verifier");
        let (who, mut event) = match b % 16 {
            0..=2 => (proposer, propose(state.pending.clone())),
            3 => (proposer, propose(BTreeSet::new())),
            4 => (
                auditor,
                Challenge {
                    proposal,
                    objection: "gap".into(),
                },
            ),
            5 | 6 => (auditor, Accept { proposal }),
            7 => (
                auditor,
                Accept {
                    proposal: proposal.saturating_sub(1),
                },
            ),
            8 => (proposer, Withdraw { proposal }),
            9 => (verifier, receipt(proposal, CheckOutcome::Refuted)),
            10 => (verifier, receipt(proposal, CheckOutcome::CheckFailed)),
            11 => (verifier, receipt(proposal, CheckOutcome::Reproduced)),
            12 => (verifier, receipt(proposal, CheckOutcome::EnvFail)),
            13 => (
                proposer,
                Report {
                    outcome: ReportOutcome::EnvFail,
                    note: String::new(),
                    artifact_sha256: None,
                },
            ),
            _ => (verifier, receipt(proposal, CheckOutcome::FormalPass)),
        };
        if let Check {
            context_sha256,
            subject_sha256,
            plan_sha256,
            ..
        } = &mut event
        {
            if b & 224 == 128 {
                *context_sha256 = [7; 32];
            } else if b & 96 == 96 {
                *subject_sha256 = [9; 32]
            } else if b & 224 == 32 {
                *plan_sha256 = [0; 32]
            }
        }
        let before = state.clone();
        let accepted = state.apply(epoch, &who, &event).is_ok();
        log.push((epoch, who, event));
        match oracle(&log) {
            Some(replayed) => {
                if !accepted || replayed != state {
                    return Err("history mismatch");
                }
                if state.proof_eligible() != (replayed.formal && !replayed.refuted) {
                    return Err("eligibility mismatch");
                }
                let (_, a, e) = log.last().unwrap();
                if state.apply(epoch, a, e).is_ok() {
                    return Err("duplicate epoch");
                }
            }
            None => {
                if accepted || before != state {
                    return Err("invalid transition");
                }
                log.pop();
            }
        }
    }
    Ok(())
}
#[test]
fn heterogeneous_history() {
    pbt::check("heterogeneous governance", 31803, 25000, 80, history)
}
#[test]
fn reproduction_requires_review_only_after_a_challenge() {
    let mut state = State::default();
    let writer = actor("Astra:p:proposer");
    let reviewer = actor("Carbon:q:auditor");
    let host = actor("host:runner:verifier");
    let mut proposal = propose(BTreeSet::new());
    if let Propose { require_review, .. } = &mut proposal {
        *require_review = true;
    }
    state.apply(1, &writer, &proposal).unwrap();
    let reproduced = |id| receipt(id, CheckOutcome::Reproduced);
    state.apply(2, &host, &reproduced(1)).unwrap();
    assert!(state.reproduced && !state.spec_audited());
    state
        .apply(
            3,
            &reviewer,
            &Challenge {
                proposal: 1,
                objection: "gap".into(),
            },
        )
        .unwrap();
    assert_eq!(
        state.apply(4, &host, &reproduced(1)).unwrap_err(),
        "pending challenge or review"
    );
    state
        .apply(4, &writer, &propose(BTreeSet::from([3])))
        .unwrap();
    assert_eq!(
        state.apply(5, &host, &reproduced(4)).unwrap_err(),
        "pending challenge or review"
    );
    assert!(!state.reproduced);
    state.apply(5, &reviewer, &Accept { proposal: 4 }).unwrap();
    state.apply(6, &host, &reproduced(4)).unwrap();
    assert!(state.spec_audited() && !state.proof_eligible());
}

#[test]
fn blocked_revision_requires_fresh_review_and_check() {
    use CheckOutcome::*;
    let mut s = State::default();
    let writer = actor("Astra:p:proposer");
    let reviewer = actor("Carbon:q:auditor");
    let host = actor("host:runner:verifier");
    s.apply(1, &writer, &propose(BTreeSet::new())).unwrap();
    for who in [
        "astra:q:auditor",
        "Carbon:p:auditor",
        "Astra:p:auditor",
        "Carbon:q:reporter",
    ] {
        assert!(s.apply(2, &actor(who), &Accept { proposal: 1 }).is_err())
    }
    s.apply(2, &host, &receipt(1, FormalPass)).unwrap();
    assert!(s.proof_eligible());
    s.apply(
        3,
        &reviewer,
        &Challenge {
            proposal: 1,
            objection: "gap".into(),
        },
    )
    .unwrap();
    assert!(!s.proof_eligible());
    assert!(s.apply(4, &reviewer, &Accept { proposal: 1 }).is_err());
    assert!(s.apply(4, &writer, &propose(BTreeSet::new())).is_err());
    s.apply(4, &writer, &propose(BTreeSet::from([3]))).unwrap();
    assert!(s.apply(5, &host, &receipt(4, FormalPass)).is_err());
    s.apply(5, &reviewer, &Accept { proposal: 4 }).unwrap();
    s.apply(6, &host, &receipt(4, CheckFailed)).unwrap();
    assert!(s.apply(7, &host, &receipt(4, FormalPass)).is_err());
    s.apply(7, &writer, &propose(BTreeSet::from([6]))).unwrap();
    s.apply(8, &reviewer, &Accept { proposal: 7 }).unwrap();
    assert!(!s.proof_eligible());
    s.apply(9, &host, &receipt(7, FormalPass)).unwrap();
    assert!(s.proof_eligible());
    s.apply(10, &host, &receipt(7, Refuted)).unwrap();
    s.apply(11, &writer, &Withdraw { proposal: 7 }).unwrap();
    s.apply(12, &writer, &propose(BTreeSet::new())).unwrap();
    assert!(s.apply(13, &host, &receipt(12, FormalPass)).is_err());
    s.apply(13, &reviewer, &Accept { proposal: 12 }).unwrap();
    s.apply(14, &host, &receipt(12, FormalPass)).unwrap();
    assert!(s.refuted && !s.proof_eligible());
}

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "research-v2-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn graph(texts: &[&str]) -> ResearchIndex {
    ResearchIndex::build(
        texts
            .iter()
            .enumerate()
            .map(|(i, t)| ResearchDocIR::parse(&format!("{i}.tex"), t).unwrap())
            .collect(),
    )
    .unwrap()
}
fn rpc(engine: &mut OverlayEngine, method: &str, params: &str) -> Result<J, String> {
    handle_sigma_rpc_method(
        engine,
        &NaiveTokenizer,
        &format!("babelea_research_{method}"),
        &parse_json(params).unwrap(),
    )
}
#[test]
fn actor_confinement_and_incremental_replay() {
    let tmp = Temp::new();
    let pack = tmp.0.join("pack.bpack");
    let path = pack.with_extension("jsonl");
    let index = graph(&["The estimator converges."]);
    index.save(&pack, "pack", &NaiveTokenizer).unwrap();
    let id = index.dense_ids()[0];
    let rev = ClaimRevision::new(vec![id], "fp32");
    let mut engine = OverlayEngine::open(&pack, None).unwrap();
    let call = |e: &mut OverlayEngine, a: Action| {
        rpc(
            e,
            "record_witness",
            &format!(
                r#"{{"revision":{{"occ_ids":["{id}"],"scope":"fp32"}},"event":{}}}"#,
                a.json().to_json_string()
            ),
        )
    };
    assert!(call(&mut engine, propose(BTreeSet::new())).is_err());
    assert!(rpc(
        &mut engine,
        "record_witness",
        &format!(r#"{{"occ_id":"{id}","outcome":"formal"}}"#)
    )
    .is_err());
    assert!(!path.exists());
    engine.bind_research_actor(actor("Astra:p:proposer"));
    let proposed = call(&mut engine, bound(&index, &rev, propose(BTreeSet::new()))).unwrap();
    assert_eq!(proposed.get("epoch").unwrap().as_u64(), Some(1));
    let forged = format!(
        r#"{{"occ_id":"{id}","scope":"fp32","action":"accept","proposal":"1","actor":{{"family":"Carbon","principal":"q","role":"auditor"}}}}"#
    );
    assert!(rpc(&mut engine, "record_witness", &forged).is_err());
    assert!(call(&mut engine, Accept { proposal: 1 }).is_err());
    engine.bind_research_actor(actor("Carbon:q:auditor"));
    call(&mut engine, Accept { proposal: 1 }).unwrap();
    engine.bind_research_actor(actor("host:runner:verifier"));
    let pass = bound(&index, &rev, receipt(1, CheckOutcome::FormalPass));
    assert!(call(&mut engine, pass.clone()).is_err());
    let mut writer = EvidenceLedger::open(&path).unwrap();
    assert_eq!(writer.epoch(), 2);
    writer
        .append_action(
            &path,
            rev.clone(),
            actor("host:runner:verifier"),
            pass,
            None,
        )
        .unwrap();
    let scoped = rpc(
        &mut engine,
        "query",
        r#"{"query":"estimator","scope":"fp32","mode":"proof"}"#,
    )
    .unwrap();
    assert!(scoped
        .get("rendered")
        .unwrap()
        .as_str()
        .unwrap()
        .contains("[Premise"));
    let prose = rpc(
        &mut engine,
        "query",
        r#"{"query":"estimator not fp32","mode":"proof"}"#,
    )
    .unwrap();
    assert_eq!(prose.get("rendered").unwrap().as_str(), Some(""));
    assert!(writer
        .append_action(
            &path,
            rev.clone(),
            actor("Astra:p:proposer"),
            Withdraw { proposal: 1 },
            Some([0; 32])
        )
        .is_err());
    let mut reader = EvidenceLedger::open(&path).unwrap();
    for _ in 0..12 {
        writer
            .append_action(
                &path,
                rev.clone(),
                Actor::anonymous(),
                Report {
                    outcome: ReportOutcome::Inconclusive,
                    note: "test".into(),
                    artifact_sha256: None,
                },
                None,
            )
            .unwrap();
        reader.reload(&path).unwrap();
        assert_eq!(reader.events(), writer.events());
    }
    assert_eq!(
        reader.events(),
        EvidenceLedger::open(&path).unwrap().events()
    );
    // Keep the old final row intact, mutate an earlier one and append a valid row.
    let q = r#"{"query":"estimator"}"#;
    rpc(&mut engine, "query", q).unwrap();
    EvidenceLedger::append(&path, rev, Outcome::Inconclusive, Witness::default()).unwrap();
    let bytes = fs::read_to_string(&path).unwrap();
    fs::write(&path, bytes.replacen("test", "nope", 1)).unwrap();
    assert!(rpc(&mut engine, "query", q).is_err());
    assert!(reader.reload(&path).is_err());
    assert!(EvidenceLedger::open(&path).is_err());
}
#[test]
fn ledger_replays_longer_in_place_replacements_and_rejects_corruption() {
    let tmp = Temp::new();
    let path = tmp.0.join("live.jsonl");
    let other = tmp.0.join("replacement.jsonl");
    let append = |path: &std::path::Path, id| {
        EvidenceLedger::append(
            path,
            ClaimRevision::new(vec![id], ""),
            Outcome::Inconclusive,
            Witness::default(),
        )
        .unwrap()
    };
    append(&path, 1);
    let mut reader = EvidenceLedger::open(&path).unwrap();
    let expected = [append(&other, 2), append(&other, 3)];
    fs::write(&path, fs::read(&other).unwrap()).unwrap();
    reader.reload(&path).unwrap();
    assert_eq!(reader.events(), expected);
    assert_eq!(reader.head(), expected[1].sha256);

    fs::remove_file(&other).unwrap();
    for id in 4..=6 {
        append(&other, id);
    }
    let corrupted = fs::read_to_string(&other)
        .unwrap()
        .replacen(r#""4""#, r#""7""#, 1);
    fs::write(&path, corrupted).unwrap();
    assert!(reader.reload(&path).is_err());
    assert!(reader.events().is_empty());
}

#[test]
fn observational_history_and_scope_canonicalization() {
    let mut ledger = EvidenceLedger::default();
    let rev = ClaimRevision::new(vec![10], "acc.precision=fp16,loss.scale=auto");
    let scope=parse_json(r#"[{"slot":"loss","dimension":"scale","value":"auto"},{"slot":"acc","dimension":"precision","value":"fp16"}]"#).unwrap();
    assert_eq!(
        rev.scope,
        babelea::research::ledger::Scope::parse(Some(&scope)).unwrap()
    );
    assert!("a.b=1,a.b=2"
        .parse::<babelea::research::ledger::Scope>()
        .is_err());
    ledger
        .record(rev.clone(), Outcome::FormallyChecked, Witness::default())
        .unwrap();
    assert!(!ledger.state(&rev).proof_eligible());
    let idx = graph(&["Unrelated."]);
    assert!(babelea::research::research_diff(&idx, &idx, &ledger)
        .to_json_string()
        .contains("unanchored"));
    ledger
        .record_action(
            rev.clone(),
            actor("Astra:p:proposer"),
            propose(BTreeSet::new()),
        )
        .unwrap();
    ledger
        .record_action(
            rev.clone(),
            actor("host:runner:verifier"),
            receipt(2, CheckOutcome::Refuted),
        )
        .unwrap();
    ledger
        .record(rev.clone(), Outcome::Revoked, Witness::default())
        .unwrap();
    assert!(ledger.state(&rev).refuted);
    let before = ledger.epoch();
    assert!(ledger
        .record_action(
            rev,
            Actor::anonymous(),
            Report {
                outcome: ReportOutcome::EnvFail,
                note: "a".repeat(4097),
                artifact_sha256: None
            }
        )
        .is_err());
    assert_eq!(before, ledger.epoch());
    assert!(babelea::research::ledger::ResearchFeatures10::default()
        .try_set(10, 42)
        .is_err());
}
#[test]
fn binder_isolation_exact_intervals_and_scopes() {
    let idx = graph(&[
        "Assume q < p. Assume p = 1.6. Entropy falls.",
        "Assume q in [1.6, 2). Variance falls.",
    ]);
    let ledger = EvidenceLedger::default();
    let view = idx.view(&ledger, Default::default());
    let occ = |i: usize, j: usize| idx.docs[i].occurrences[j].occ_id;
    let (a, b, x, y) = (occ(0, 2), occ(1, 1), occ(0, 0), occ(1, 0));
    let compose = |extra: &str| {
        view.compose(&parse_json(&format!(r#"{{"roots":["{a}","{b}"]{extra}}}"#)).unwrap())
            .unwrap()
    };
    let isolated = compose("");
    assert_eq!(
        isolated.get("status").unwrap().as_str(),
        Some("sat_fragment"),
        "{isolated:?}"
    );
    assert_eq!(
        isolated
            .get("active_atoms")
            .unwrap()
            .as_arr()
            .unwrap()
            .len(),
        4
    );
    let paired = compose(&format!(
        r#","aliases":[[{{"binder_occ":"{x}","symbol":"q"}},{{"binder_occ":"{y}","symbol":"q"}}]]"#
    ));
    assert_eq!(paired.get("status").unwrap().as_str(), Some("unsat"));
    assert_eq!(
        paired.get("core_occ_ids").unwrap().as_arr().unwrap().len(),
        3
    );
    let scope = |slot: &str| {
        compose(&format!(
            r#","scopes":[{{"occ_id":"{a}","binding":{{"slot":"acc","dimension":"precision","value":"fp16"}}}},{{"occ_id":"{b}","binding":{{"slot":"{slot}","dimension":"precision","value":"fp32"}}}}]"#
        ))
    };
    assert_eq!(scope("acc").get("status").unwrap().as_str(), Some("unsat"));
    assert_eq!(
        scope("weights").get("status").unwrap().as_str(),
        Some("sat_fragment")
    );
    use babelea::research::compose::decimal;
    assert_eq!(decimal("-0.00"), decimal("0"));
    assert!(decimal("1.0000000000001").is_none());
    assert!(decimal("1234567890123456789").is_none());
    let prose = graph(&[
        "Assume q < p or q > 1. Convergence follows.",
        "Variance falls.",
    ]);
    let roots = prose
        .docs
        .iter()
        .map(|d| d.occurrences.last().unwrap().occ_id.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let result = prose
        .view(&ledger, Default::default())
        .compose(&parse_json(&format!(r#"{{"roots":[{roots}]}}"#)).unwrap())
        .unwrap();
    assert_eq!(result.get("status").unwrap().as_str(), Some("unknown"));
}
#[test]
fn interval_and_binary_guards_share_normalized_operands() {
    use babelea::research::compose::decimal;
    assert_eq!(decimal("−1.25"), decimal("-1.25"));
    for guards in [
        r"Assume α ∈ [1, 2]. Assume \alpha < 1.",
        r"Assume \alpha \in [1, 2]. Assume α < 1.",
        "Assume x₁ ∈ [1, 2]. Assume x_{1} < 1.",
        r"Assume α₁ ∈ [1, 2]. Assume \alpha_{1} < 1.",
        "Assume x in [−2, −1]. Assume x > −1.",
        r"Assume x ∈ [α, 2]. Assume x < \alpha.",
    ] {
        let idx = graph(&[&format!("{guards} Entropy falls."), "Variance falls."]);
        let a = idx.docs[0].occurrences.last().unwrap().occ_id;
        let b = idx.docs[1].occurrences[0].occ_id;
        let result = idx
            .view(&EvidenceLedger::default(), Default::default())
            .compose(&parse_json(&format!(r#"{{"roots":[{a},{b}]}}"#)).unwrap())
            .unwrap();
        assert_eq!(
            result.get("status").unwrap().as_str(),
            Some("unsat"),
            "{guards}: {result:?}"
        );
        assert_eq!(
            result.get("core_occ_ids").unwrap().as_arr().unwrap().len(),
            2
        );
    }
}

#[test]
fn direct_research_rpc_refreshes_a_reingested_pack() {
    let tmp = Temp::new();
    let pack = tmp.0.join("live.bpack");
    let old = graph(&["Initial estimate holds."]);
    old.save(&pack, "live", &NaiveTokenizer).unwrap();
    let mut engine = OverlayEngine::open(&pack, None).unwrap();
    let inspect = |engine: &mut OverlayEngine, id| {
        rpc(engine, "inspect_claim", &format!(r#"{{"occ_id":"{id}"}}"#))
    };
    let original = old.dense_ids()[0];
    inspect(&mut engine, original).unwrap();
    let replacement = graph(&["Updated estimate holds. Another estimate follows."]);
    replacement.save(&pack, "live", &NaiveTokenizer).unwrap();
    let current = replacement.docs[0].occurrences[0].occ_id;
    let fresh = inspect(&mut engine, current).unwrap();
    assert_eq!(
        fresh.get("text").unwrap().as_str(),
        Some("Updated estimate holds.")
    );
    assert!(inspect(&mut engine, original).is_err());
}

#[test]
fn live_companion_and_overlay_block_all_research_paths() {
    let tmp = Temp::new();
    let pack = tmp.0.join("live.bpack");
    let path = pack.with_extension("jsonl");
    let idx = graph(&[
        r"\begin{lemma}\label{a}Convexity holds.\end{lemma}
\begin{theorem}Stability requires \ref{a}.\end{theorem}",
        "Assume z < 4. The bound holds.",
    ]);
    idx.save(&pack, "live", &NaiveTokenizer).unwrap();
    let p = idx.docs[0].occurrences[0].occ_id;
    let c = idx.docs[0].occurrences[1].occ_id;
    let z = idx.docs[1].occurrences[0].occ_id;
    assert_eq!(idx.dependencies(c)[0].kind, DependencyKind::Requires);
    let mut ledger = EvidenceLedger::default();
    for n in [p, c] {
        let rev = ClaimRevision::new(vec![n], "");
        let k = ledger
            .append_action(
                &path,
                rev.clone(),
                actor("Astra:p:proposer"),
                bound(&idx, &rev, propose(BTreeSet::new())),
                None,
            )
            .unwrap()
            .epoch;
        ledger
            .append_action(
                &path,
                rev.clone(),
                actor("host:runner:verifier"),
                bound(&idx, &rev, receipt(k, CheckOutcome::FormalPass)),
                None,
            )
            .unwrap();
    }
    let mut engine = OverlayEngine::open(&pack, None).unwrap();
    let proof = r#"{"query":"Stability","mode":"proof"}"#;
    assert!(rpc(&mut engine, "query", proof)
        .unwrap()
        .to_json_string()
        .contains("[Premise"));
    let mut tomb = babelea::bpack::Tombstone::new(idx.dense_ids().len() as u32);
    tomb.mark_dead(idx.dense_ids().iter().position(|&id| id == p).unwrap() as u32);
    tomb.save_to_path(&pack.with_extension("btomb")).unwrap();
    for query in [proof, r#"{"query":"Convexity"}"#] {
        assert_eq!(
            rpc(&mut engine, "query", query)
                .unwrap()
                .get("rendered")
                .unwrap()
                .as_str(),
            Some("")
        );
    }
    let inspect = rpc(
        &mut engine,
        "inspect_claim",
        &format!(r#"{{"occ_id":"{p}"}}"#),
    )
    .unwrap();
    assert_eq!(inspect.get("tombstoned").unwrap().as_bool(), Some(true));
    let composed = rpc(
        &mut engine,
        "compose",
        &format!(r#"{{"roots":["{c}","{z}"]}}"#),
    )
    .unwrap();
    assert!(composed
        .get("unsupported")
        .unwrap()
        .to_json_string()
        .contains("tombstoned"));
    let front = rpc(
        &mut engine,
        "frontier",
        &format!(r#"{{"targets":["{c}"]}}"#),
    )
    .unwrap();
    assert!(front.get("actions").unwrap().as_arr().unwrap().is_empty());
    let reopened = ResearchIndex::open(&pack).unwrap();
    assert!(reopened
        .query(
            "Stability",
            &ledger,
            QueryOptions {
                mode: ResearchMode::Proof,
                ..Default::default()
            },
            &NaiveTokenizer
        )
        .is_empty());
    assert!(engine.tombstone_fact(z).unwrap());
    assert_eq!(
        rpc(&mut engine, "query", r#"{"query":"bound"}"#)
            .unwrap()
            .get("rendered")
            .unwrap()
            .as_str(),
        Some("")
    );
    let side = pack.with_extension("btomb");
    let mut corrupt = tomb.to_bytes();
    corrupt[12] ^= 1;
    fs::write(side, corrupt).unwrap();
    assert!(ResearchIndex::open(&pack).is_err());
    assert!(rpc(&mut engine, "query", proof).is_err());
}
#[test]
fn theorem_prerequisites_follow_conclusions_only_in_the_same_block() {
    for env in ["theorem", "lemma", "proposition", "corollary", "claim"] {
        for prefix in ["Requires", "Assume Lemma"] {
            let idx = graph(&[&format!(
                r"\begin{{{env}}}\label{{thm:main}}
{prefix} \ref{{lem:base}}. Heavy-tailed Zeta-Mirror converges at rate $T^{{-1/3}}$.
Variance falls. \end{{{env}}}
\begin{{{env}}}See \ref{{lem:base}}. Unrelated result.\end{{{env}}}
\begin{{lemma}}\label{{lem:base}}Base estimate holds.\end{{lemma}}"
            )]);
            let occ = &idx.docs[0].occurrences;
            let base = occ.last().unwrap().occ_id;
            let requires_base = |i: usize| {
                idx.dependencies(occ[i].occ_id)
                    .iter()
                    .any(|e| e.kind == DependencyKind::Requires && e.to_occ == base)
            };
            assert!(
                requires_base(0) && requires_base(1) && requires_base(2),
                "{env} {prefix}"
            );
            assert!(!requires_base(3) && !requires_base(4));
            assert!(idx.closure(occ[1].occ_id).unwrap().contains(&base));
            let roots = format!(r#"{{"roots":[{},{}]}}"#, occ[1].occ_id, occ[4].occ_id);
            let result = idx
                .view(&EvidenceLedger::default(), Default::default())
                .compose(&parse_json(&roots).unwrap())
                .unwrap();
            assert!(result
                .get("closure")
                .unwrap()
                .as_arr()
                .unwrap()
                .contains(&J::Str(base.to_string())));
        }
    }
}

#[test]
fn prose_percentages_survive_tex_commands_and_explicit_directives() {
    let source = r"\begin{lemma}\label{base}Base estimate holds.\end{lemma}
Accuracy reaches 98% on CIFAR. See \ref{base}.
% babelea:requires base
Another bound follows.
Precision reaches 99% on CIFAR. % babelea:requires base";
    for file in ["note.md", "note.MARKDOWN", "note.txt"] {
        let doc = ResearchDocIR::parse(file, source).unwrap();
        assert!(doc.extracted.contains("98% on CIFAR."));
        assert!(doc.extracted.contains("99% on CIFAR."));
        assert!(!doc.extracted.contains("babelea:requires"));
        assert_eq!(
            doc.edges
                .iter()
                .filter(|e| e.kind == DependencyKind::Requires)
                .count(),
            2
        );
    }
    for file in ["note.tex", "note.LaTeX", "untitled"] {
        let doc =
            ResearchDocIR::parse(file, r"\begin{lemma}Visible.\end{lemma} % Hidden.").unwrap();
        assert!(!doc.extracted.contains("Hidden"));
    }
    let html = r"<p>Base estimate holds.\label{base}</p>
<p>% babelea:requires base</p><p>Accuracy reaches 98% on CIFAR.</p>";
    for file in ["note.html", "note.HTM"] {
        let doc = ResearchDocIR::parse(file, html).unwrap();
        assert!(doc.extracted.contains("98% on CIFAR."));
        assert_eq!(doc.edges[0].kind, DependencyKind::Requires);
    }
}

#[test]
fn parse_boundaries_and_strict_budget() {
    let doc = ResearchDocIR::parse(
        "x.tex",
        r"\begin{lemma}\label{base}Accuracy is 98\%.\end{lemma} % Hidden \ref{missing} and x = 55.
Requires \ref{base}.
Assuming Lemma \ref{base}, entropy falls.
See \ref{base}.
By \ref{base}, uncertainty falls.
% babelea:requires base
Another bound follows.",
    )
    .unwrap();
    assert!(!doc.extracted.contains("Hidden"));
    assert!(doc.extracted.contains(r"98\%"));
    assert_eq!(
        doc.edges
            .iter()
            .filter(|e| e.kind == DependencyKind::Requires)
            .count(),
        3,
        "{doc:?}"
    );
    assert_eq!(
        doc.edges
            .iter()
            .filter(|e| e.kind == DependencyKind::RefersTo)
            .count(),
        2
    );
    let table = ResearchDocIR::parse("t.md", "| method | score |\n|---|---|\n| | val |").unwrap();
    let edges = table
        .edges
        .iter()
        .filter(|e| e.from_occ == table.occurrences[2].occ_id)
        .collect::<Vec<_>>();
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].to_occ, table.occurrences[1].occ_id);
    assert_eq!(extract_relations("2x = 4"), extract_relations("2*x=4"));
    assert_eq!(extract_relations("2x = 4")[0].lhs, "2*x");
    let tok = O200kTokenizer::new();
    let idx = graph(&[
        "Assume q < p. Entropy falls. Entropy rises. Entropy may diverge.",
        "Entropy converges.",
    ]);
    let ledger = EvidenceLedger::default();
    pbt::check("strict BPE", 3032, 256, 4, |b| {
        let budget_tokens = b.first().copied().unwrap_or(0) as usize;
        let text = idx.query(
            "entropy",
            &ledger,
            QueryOptions {
                budget_tokens,
                ..Default::default()
            },
            &tok,
        );
        if tok.encode_text(&text).len() > budget_tokens {
            return Err("budget exceeded");
        }
        Ok(())
    });
}

#[test]
fn frontier_accepts_live_hypotheses_but_propagates_challenges_and_refutations() {
    for hypothesis in [
        "Assume independence.",
        "Define variance as V.",
        "Case x > 0.",
    ] {
        let idx = graph(&[&format!("{hypothesis} Entropy falls.")]);
        let premise = idx.docs[0].occurrences[0].occ_id;
        let claim = idx.docs[0].occurrences[1].occ_id;
        let mut ledger = EvidenceLedger::default();
        let frontier = |ledger: &EvidenceLedger| {
            idx.view(ledger, Default::default())
                .frontier(&parse_json("{}").unwrap())
                .unwrap()
        };
        let open = frontier(&ledger);
        let actions = open.get("actions").unwrap().as_arr().unwrap();
        assert_eq!(actions.len(), 1, "{hypothesis}");
        assert_eq!(actions[0].get("occ_id").unwrap().as_u64(), Some(claim));
        let record = |ledger: &mut EvidenceLedger, n, who, action| {
            let rev = ClaimRevision::new(vec![n], "");
            ledger
                .record_action(rev.clone(), actor(who), bound(&idx, &rev, action))
                .unwrap()
                .epoch
        };
        let proposer = "Astra:p:proposer";
        let verifier = "host:runner:verifier";
        let auditor = "Carbon:q:auditor";
        let proof = record(&mut ledger, claim, proposer, propose(BTreeSet::new()));
        record(
            &mut ledger,
            claim,
            verifier,
            receipt(proof, CheckOutcome::FormalPass),
        );
        assert!(idx.view(&ledger, Default::default()).proof_eligible(claim));
        assert!(!idx
            .view(&ledger, Default::default())
            .proof_eligible(premise));
        assert!(frontier(&ledger)
            .get("actions")
            .unwrap()
            .as_arr()
            .unwrap()
            .is_empty());

        let proposal = record(&mut ledger, premise, proposer, propose(BTreeSet::new()));
        let objection = record(
            &mut ledger,
            premise,
            auditor,
            Challenge {
                proposal,
                objection: "unsupported".into(),
            },
        );
        let challenged = frontier(&ledger);
        let actions = challenged.get("actions").unwrap().as_arr().unwrap();
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].get("action").unwrap().as_str(), Some("resolve"));
        assert_eq!(actions[0].get("restored").unwrap().as_u64(), Some(1));
        assert!(!idx.view(&ledger, Default::default()).proof_eligible(claim));
        let proposal = record(
            &mut ledger,
            premise,
            proposer,
            propose(BTreeSet::from([objection])),
        );
        record(&mut ledger, premise, auditor, Accept { proposal });
        assert!(idx.view(&ledger, Default::default()).proof_eligible(claim));
        assert!(frontier(&ledger)
            .get("actions")
            .unwrap()
            .as_arr()
            .unwrap()
            .is_empty());
        record(
            &mut ledger,
            premise,
            verifier,
            receipt(proposal, CheckOutcome::Refuted),
        );
        let blocked = frontier(&ledger);
        assert!(blocked.get("actions").unwrap().as_arr().unwrap().is_empty());
        let threat = &blocked.get("threatened").unwrap().as_arr().unwrap()[0];
        assert_eq!(threat.get("occ_id").unwrap().as_u64(), Some(claim));
        assert_eq!(
            threat.get("reason").unwrap().as_arr().unwrap(),
            [J::Str("refuted_dependency".into())]
        );
    }
}

#[test]
fn frontier_threats_targets_and_explicit_edges() {
    let idx = graph(&[
        r"Base estimate holds.\label{b} See \ref{b}.",
        "Second result holds.",
        "Last result holds.",
    ]);
    let base = idx.docs[0].occurrences[0].occ_id;
    let citation = idx.docs[0].occurrences[1].occ_id;
    let second = idx.docs[1].occurrences[0].occ_id;
    let last = idx.docs[2].occurrences[0].occ_id;
    let mut ledger = EvidenceLedger::default();
    let r = |n| ClaimRevision::new(vec![n], "");
    ledger
        .record_action(r(base), actor("Astra:p:proposer"), propose(BTreeSet::new()))
        .unwrap();
    ledger
        .record_action(
            r(base),
            actor("Carbon:q:auditor"),
            Challenge {
                proposal: 1,
                objection: "gap".into(),
            },
        )
        .unwrap();
    ledger
        .record_action(
            r(second),
            actor("Astra:p:proposer"),
            propose(BTreeSet::new()),
        )
        .unwrap();
    ledger
        .record_action(
            r(second),
            actor("host:runner:verifier"),
            receipt(3, CheckOutcome::Refuted),
        )
        .unwrap();
    ledger
        .record_action(
            r(citation),
            Actor::anonymous(),
            Report {
                outcome: ReportOutcome::EnvFail,
                note: String::new(),
                artifact_sha256: None,
            },
        )
        .unwrap();
    let view = idx.view(&ledger, Default::default());
    let empty = view.frontier(&parse_json("{}").unwrap()).unwrap();
    // A resolved citation is informational until explicitly required.
    assert!(empty
        .get("unsupported")
        .unwrap()
        .as_arr()
        .unwrap()
        .is_empty());
    let actions = empty.get("actions").unwrap().as_arr().unwrap();
    assert_eq!(actions[0].get("action").unwrap().as_str(), Some("resolve"));
    assert_eq!(actions[1].get("action").unwrap().as_str(), Some("retry"));
    let edge = |a, b| format!(r#"{{"claim":"{a}","premise":"{b}"}}"#);
    let run = |edges: Vec<String>| {
        view.frontier(
            &parse_json(&format!(
                r#"{{"targets":["{last}"],"requires":[{}]}}"#,
                edges.join(",")
            ))
            .unwrap(),
        )
    };
    let agenda = run(vec![
        edge(citation, base),
        edge(last, citation),
        edge(last, second),
    ])
    .unwrap();
    assert!(agenda
        .get("unsupported")
        .unwrap()
        .as_arr()
        .unwrap()
        .is_empty());
    let actions = agenda.get("actions").unwrap().as_arr().unwrap();
    assert_eq!(actions.len(), 1);
    assert_eq!(actions[0].get("newly_ready").unwrap().as_u64(), Some(1));
    let threats = agenda.get("threatened").unwrap().as_arr().unwrap();
    let threat = threats
        .iter()
        .find(|v| v.get("occ_id").unwrap().as_u64() == Some(last))
        .unwrap();
    assert_eq!(
        threat.get("reason").unwrap().as_arr().unwrap(),
        [
            J::Str("refuted_dependency".into()),
            J::Str("challenged_dependency".into())
        ]
    );
    assert!(run(vec![edge(citation, base), edge(base, citation)]).is_err());
    assert!(run(vec![edge(citation, 0)]).is_err());
    assert!(view
        .frontier(&parse_json(r#"{"limit":101}"#).unwrap())
        .is_err());
}

#[test]
fn confirmed_rows_require_exact_decimal_and_local_binders() {
    let idx = graph(&["First result.", "Second result."]);
    let ledger = EvidenceLedger::default();
    let view = idx.view(&ledger, Default::default());
    let [a, b]: [u64; 2] = idx.dense_ids().try_into().unwrap();
    let run = |bound: &str, binder| {
        view.compose(&parse_json(&format!(r#"{{
        "roots":["{a}","{b}"],
        "confirmed_atoms":[
        {{"occ_id":"{a}","lhs":{{"decimal":"{bound}"}},"op":"le","rhs":{{"symbol":{{"binder_occ":"{binder}","symbol":"x"}}}}}},
        {{"occ_id":"{b}","lhs":{{"symbol":{{"binder_occ":"{binder}","symbol":"x"}}}},"op":"lt","rhs":{{"decimal":"1.600000000001"}}}}
        ]}}"#)).unwrap())
    };
    assert_eq!(
        run("1.6", a).unwrap().get("status").unwrap().as_str(),
        Some("sat_fragment")
    );
    assert_eq!(
        run("1.600000000001", a)
            .unwrap()
            .get("status")
            .unwrap()
            .as_str(),
        Some("unsat")
    );
    assert!(run("1.6e0", a).is_err());
    assert!(run("1.6", 0).is_err());
    assert_eq!(ledger.epoch(), 0);
}
#[test]
fn bounded_challenges_and_source_overlap() {
    let mut s = State::default();
    s.apply(1, &actor("Astra:p:proposer"), &propose(BTreeSet::new()))
        .unwrap();
    let challenge = Challenge {
        proposal: 1,
        objection: "check".into(),
    };
    let who = actor("Carbon:q:auditor");
    for epoch in 2..=129 {
        s.apply(epoch, &who, &challenge).unwrap()
    }
    assert!(s.apply(130, &who, &challenge).is_err());
    assert_eq!(s.pending.len(), 128);
    let tmp = Temp::new();
    let src = tmp.0.join("source.txt");
    let out = tmp.0.join("same.bpack");
    fs::write(&src, "Preserve this source.").unwrap();
    for ext in ["bpack", "bsrc", "bres", "btomb"] {
        let alias = out.with_extension(ext);
        fs::hard_link(&src, &alias).unwrap();
        let missing = tmp.0.join("missing");
        let indirect = missing.join("nested/../../same.bpack");
        for (input, output) in [(&src, &out), (&src, &indirect), (&alias, &indirect)] {
            let err =
                babelea::research::ingest(input, output, "test", &NaiveTokenizer).unwrap_err();
            assert!(err.contains("overlap"), "{err}");
            assert!(!missing.exists());
        }
        assert_eq!(fs::read_to_string(&alias).unwrap(), "Preserve this source.");
        fs::remove_file(alias).unwrap();
    }
}

fn dependency_source(seed: u64, transitive: bool) -> String {
    let link = if transitive {
        r"\begin{assumption}\label{bridge}$p>0$.\end{assumption}
\section{D}
% babelea:requires bridge
"
    } else {
        ""
    };
    format!(
        r"\section{{A}}
\begin{{assumption}}\label{{first}}$x={seed}$.\end{{assumption}}
\section{{B}}
\begin{{assumption}}\label{{second}}$y={seed}$.\end{{assumption}}
\section{{C}}
% babelea:requires second
{link}\begin{{theorem}}Convergence holds.\end{{theorem}}"
    )
}

#[test]
fn graph_context_is_local_and_covers_every_mandatory_hop() {
    use babelea::research::research_diff;
    let mut rng = pbt::Gen(0x70bd9ea4);
    for i in 0..48 {
        let src = dependency_source(rng.next() % 1_000_000, i % 2 == 0);
        let old = graph(&[&src]);
        let added = graph(&[&src, &format!("Independent result {}.", rng.next())]);
        let o = &old.docs[0].occurrences;
        let root = o.last().unwrap().occ_id;
        let mut ledger = EvidenceLedger::default();
        let single = ClaimRevision::new(vec![root], "");
        let joint = ClaimRevision::new(vec![root, o[0].occ_id], "run.b=2,run.a=1");
        let digest = old.context_sha256(&joint).unwrap();
        let mut permuted = ClaimRevision::new(joint.occ_ids.clone(), "run.a=1,run.b=2");
        permuted.occ_ids.reverse();
        assert_eq!(old.context_sha256(&permuted), Some(digest));
        permuted.scope = Default::default();
        assert_ne!(old.context_sha256(&permuted), Some(digest));
        for r in [&single, &joint] {
            let p = ledger
                .record_action(
                    r.clone(),
                    actor("writer:p:proposer"),
                    bound(&old, r, propose(BTreeSet::new())),
                )
                .unwrap()
                .epoch;
            ledger
                .record_action(r.clone(), actor("other:q:auditor"), Accept { proposal: p })
                .unwrap();
            ledger
                .record_action(
                    r.clone(),
                    actor("host:r:verifier"),
                    bound(&old, r, receipt(p, CheckOutcome::FormalPass)),
                )
                .unwrap();
            assert_eq!(old.context_sha256(r), added.context_sha256(r));
            let state = added.view(&ledger, r.scope.clone()).inspect_state(r);
            assert_eq!(state.get("proof_eligible"), Some(&J::Bool(true)));
        }
        let count = |diff: &J, key: &str| diff.get(key).unwrap().as_arr().unwrap().len();
        let same = research_diff(&old, &added, &ledger);
        assert_eq!(count(&same, "preserved_revisions"), 2);
        assert_eq!(count(&same, "added_documents"), 1);
        assert_eq!(count(&same, "added_occurrences"), 1);
        assert_eq!(count(&same, "retained_but_context_drifted"), 0);
        for replacement in ["requires first", "comment", "requires absent"] {
            let new = graph(&[&src.replace("requires second", replacement)]);
            assert_eq!(old.dense_ids(), new.dense_ids());
            if i % 2 == 0 {
                assert_eq!(old.dependencies(root), new.dependencies(root));
            }
            let diff = research_diff(&old, &new, &ledger);
            assert_eq!(count(&diff, "invalidated_revisions"), 2);
            assert_eq!(diff.get("recheck_queue"), diff.get("invalidated_revisions"));
            assert!(diff
                .get("retained_but_context_drifted")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .any(|v| v.as_u64() == Some(root)));
            let view = new.view(&ledger, Default::default());
            assert!(!view.proof_eligible(root));
            let query = |mode| {
                view.query(
                    "convergence",
                    QueryOptions {
                        mode,
                        ..Default::default()
                    },
                    &NaiveTokenizer,
                )
            };
            assert!(query(ResearchMode::Proof).is_empty());
            if replacement != "requires absent" {
                let frontier = view.frontier(&parse_json("{}").unwrap()).unwrap();
                assert!(frontier
                    .get("actions")
                    .unwrap()
                    .as_arr()
                    .unwrap()
                    .iter()
                    .any(|v| v.get("occ_id").unwrap().as_u64() == Some(root)));
            }
            let explore = query(ResearchMode::Explore);
            assert!(!explore.contains("FormalPass") && !explore.contains("Accepted"));
            for r in [&single, &joint] {
                let inspect = new
                    .view(&ledger, r.scope.clone())
                    .inspect_revision(&r.occ_ids)
                    .unwrap();
                let state = inspect.get("state").unwrap();
                assert_eq!(state.get("stale_context"), Some(&J::Bool(true)));
                for f in ["formal", "reviewed", "proof_eligible"] {
                    assert_eq!(state.get(f), Some(&J::Bool(false)));
                }
            }
        }
        let dropped = research_diff(&old, &graph(&["Unrelated."]), &ledger);
        assert_eq!(count(&dropped, "invalidated_revisions"), 2);
        assert_eq!(count(&dropped, "removed_occurrences"), o.len());
    }
}

#[test]
fn research_diff_cli_and_mcp_are_read_only_and_reject_stale_check() {
    use std::process::Command;
    let tmp = Temp::new();
    let old = tmp.0.join("old.bpack");
    let new = tmp.0.join("new.bpack");
    let log = tmp.0.join("old.jsonl");
    let source = dependency_source(17, true);
    let index = graph(&[&source]);
    let root = index.docs[0].occurrences.last().unwrap().occ_id;
    index.save(&old, "old", &NaiveTokenizer).unwrap();
    graph(&[&source.replace("requires second", "requires first")])
        .save(&new, "new", &NaiveTokenizer)
        .unwrap();
    let mut engine = OverlayEngine::open(&old, None).unwrap();
    engine.bind_research_actor(actor("writer:p:proposer"));
    let subject = "01".repeat(32);
    let row = rpc(
        &mut engine,
        "record_witness",
        &format!(r#"{{"occ_id":"{root}","action":"propose","subject_sha256":"{subject}"}}"#),
    )
    .unwrap();
    assert!(row.get("event").unwrap().get("context_sha256").is_some());
    let check = |pack: &str| {
        Command::new(env!("CARGO_BIN_EXE_babelea"))
            .current_dir(&tmp.0)
            .args([
                "research-check",
                "old.jsonl",
                "--pack",
                pack,
                "--occ",
                &root.to_string(),
                "--subject-sha256",
                &subject,
                "--plan-sha256",
                &"02".repeat(32),
                "--result-sha256",
                &"03".repeat(32),
                "--proposal",
                "1",
                "--outcome",
                "formal_pass",
            ])
            .output()
            .unwrap()
    };
    let original = fs::read(&log).unwrap();
    assert!(!check("new.bpack").status.success());
    assert_eq!(fs::read(&log).unwrap(), original);
    assert!(check("old.bpack").status.success());
    let gate = |pack: &str, ok: bool, stale: bool| {
        let before = fs::read(&log).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_babelea"))
            .current_dir(&tmp.0)
            .args([
                "research-check",
                "old.jsonl",
                "--occ",
                &root.to_string(),
                "--gate",
                "--pack",
                pack,
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(if ok { 0 } else { 1 }));
        let verdict = parse_json(std::str::from_utf8(&output.stdout).unwrap()).unwrap();
        assert_eq!(verdict.get("stale_context"), Some(&J::Bool(stale)));
        assert_eq!(fs::read(&log).unwrap(), before);
    };
    gate("old.bpack", false, false);
    engine.bind_research_actor(actor("reviewer:q:auditor"));
    rpc(
        &mut engine,
        "record_witness",
        &format!(
            r#"{{"occ_id":"{root}","action":"accept","proposal":"1","note":"Definitions match"}}"#
        ),
    )
    .unwrap();
    gate("old.bpack", true, false);
    gate("new.bpack", false, true);
    let before = fs::read(&log).unwrap();
    let cli = Command::new(env!("CARGO_BIN_EXE_babelea"))
        .current_dir(&tmp.0)
        .args([
            "research-diff",
            "--json",
            "--ledger",
            "old.jsonl",
            "--old",
            "old.bpack",
            "--new",
            "new.bpack",
        ])
        .output()
        .unwrap();
    assert!(cli.status.success(), "{:?}", cli.stderr);
    let report = rpc(
        &mut engine,
        "diff",
        r#"{"old_bpack_path":"old.bpack","new_bpack_path":"new.bpack","ledger_path":"old.jsonl"}"#,
    )
    .unwrap();
    assert_eq!(
        parse_json(std::str::from_utf8(&cli.stdout).unwrap()).unwrap(),
        report
    );
    assert_eq!(
        report.get("recheck_queue").unwrap().as_arr().unwrap().len(),
        1
    );
    for bad in [
        r#"{"old_bpack_path":"../old.bpack"}"#,
        r#"{"old":"old.bpack","new":"../new.bpack"}"#,
        r#"{"old":"old.bpack","ledger_path":"../old.jsonl"}"#,
    ] {
        assert!(rpc(&mut engine, "diff", bad).is_err());
    }
    #[cfg(unix)]
    {
        let side = new.with_extension("bsrc");
        fs::rename(&side, tmp.0.join("copy.bsrc")).unwrap();
        std::os::unix::fs::symlink("copy.bsrc", &side).unwrap();
        assert!(rpc(&mut engine, "diff", r#"{"old":"new.bpack"}"#).is_err());
    }
    assert_eq!(fs::read(&log).unwrap(), before);
}

fn compose_guard(guard: &str) -> J {
    let idx = graph(&[guard, "Independent result."]);
    let a = idx.docs[0].occurrences[0].occ_id;
    let b = idx.docs[1].occurrences[0].occ_id;
    idx.view(&EvidenceLedger::default(), Default::default())
        .compose(&parse_json(&format!(r#"{{"roots":["{a}","{b}"]}}"#)).unwrap())
        .unwrap()
}

#[test]
fn conditional_lemma_requires_its_own_check() {
    let idx = graph(&[
        r"\begin{lemma}\label{lem:pos} For $x > 0$, $y > 0$. \end{lemma}
        \begin{theorem}Requires \ref{lem:pos}. The bound follows.\end{theorem}",
    ]);
    let occ = &idx.docs[0].occurrences;
    let lemma = occ[0].occ_id;
    let theorem = occ.last().unwrap().occ_id;
    assert!(idx
        .dependencies(theorem)
        .iter()
        .any(|edge| { edge.kind == DependencyKind::Requires && edge.to_occ == lemma }));
    let mut ledger = EvidenceLedger::default();
    let check = |ledger: &mut EvidenceLedger, id| {
        let rev = ClaimRevision::new(vec![id], "");
        let proposal = ledger
            .record_action(
                rev.clone(),
                actor("writer:p:proposer"),
                bound(&idx, &rev, propose(BTreeSet::new())),
            )
            .unwrap()
            .epoch;
        ledger
            .record_action(
                rev.clone(),
                actor("host:r:verifier"),
                bound(&idx, &rev, receipt(proposal, CheckOutcome::FormalPass)),
            )
            .unwrap();
    };
    check(&mut ledger, theorem);
    let view = idx.view(&ledger, Default::default());
    assert!(!view.proof_eligible(theorem));
    assert_eq!(occ[0].role, OccurrenceRole::Claim);
    let frontier = view.frontier(&parse_json("{}").unwrap()).unwrap();
    let actions = frontier.get("actions").unwrap().as_arr().unwrap();
    assert_eq!(actions.len(), 1);
    assert_eq!(actions[0].get("occ_id").unwrap().as_u64(), Some(lemma));
    assert_eq!(actions[0].get("restored").unwrap().as_u64(), Some(1));
    check(&mut ledger, lemma);
    assert!(idx
        .view(&ledger, Default::default())
        .proof_eligible(theorem));

    for env in ["theorem", "lemma", "proposition", "corollary", "claim"] {
        for lead in ["For", "Given", "Where", "(A1)", "Assume", "Suppose", "Let"] {
            let text = format!(r"\begin{{{env}}}{lead} $x > 0$.\end{{{env}}}");
            let doc = ResearchDocIR::parse("test.tex", &text).unwrap();
            assert_eq!(doc.occurrences[0].role, OccurrenceRole::Claim, "{text}");
        }
    }
}

#[test]
fn implications_do_not_contribute_unconditional_atoms() {
    for lead in [
        "For",
        "Given",
        "For positive inputs with",
        "Given scale parameter",
    ] {
        let text = format!("{lead} $x < 0$, $y < 0$. {lead} $x > 0$, $y > 0$.");
        let idx = graph(&[&text]);
        let occ = &idx.docs[0].occurrences;
        let (a, b) = (occ[0].occ_id, occ[1].occ_id);
        let result = idx
            .view(&EvidenceLedger::default(), Default::default())
            .compose(&parse_json(&format!(r#"{{"roots":[{a},{b}]}}"#)).unwrap())
            .unwrap();
        assert_eq!(
            result.get("status").unwrap().as_str(),
            Some("unknown"),
            "{text}"
        );
        assert!(occ.iter().all(|o| o.role == OccurrenceRole::Claim));
        for key in ["active_atoms", "core_occ_ids"] {
            assert!(
                result.get(key).unwrap().as_arr().unwrap().is_empty(),
                "{text}"
            );
        }
        for tail in ["$x=1$ holds", "$x=1$ and $y=2$ hold", "$x=1$, $y=2$ holds"] {
            let s = format!("{lead} {tail}.");
            let r = compose_guard(&s);
            assert!(
                r.get("active_atoms").unwrap().as_arr().unwrap().is_empty(),
                "{s}"
            );
        }
    }
    for s in [
        "Assume $x > 0$, $y > 0$ holds.",
        "Suppose $x=1$, $x=2$ holds.",
        "Where $x=1$, $x=2$ holds.",
        "Case $x=1$, $x=2$ and $z=3$ holds.",
    ] {
        let r = compose_guard(s);
        assert!(
            r.get("active_atoms").unwrap().as_arr().unwrap().is_empty(),
            "{s}"
        );
    }
}

#[test]
fn negative_and_embedded_subjects_cannot_produce_a_conflict_core() {
    for lead in [
        "Assume violation of",
        "Assume constraint violation with",
        "Assume failure of",
        "Suppose counterexample to",
        "Suppose a counterexample with",
        "Assume contradiction with",
        "Assume absence of",
        "Assume lack of",
        "Assume falsity of",
        "Suppose an exception satisfying",
        "Assume non-existence of",
        "Assume it is untrue that",
        "Assume it is wrong that",
        "Suppose we reject",
        "Assume we exclude",
        "Suppose we deny",
        "Suppose we refute",
        "Assume we omit",
    ] {
        let text = format!("Assume $x=2$. {lead} $x=1$.");
        let idx = graph(&[&text, "Independent result."]);
        let a = idx.docs[0].occurrences[1].occ_id;
        let b = idx.docs[1].occurrences[0].occ_id;
        let r = idx
            .view(&EvidenceLedger::default(), Default::default())
            .compose(&parse_json(&format!(r#"{{"roots":[{a},{b}]}}"#)).unwrap())
            .unwrap();
        assert_eq!(r.get("status").unwrap().as_str(), Some("unknown"), "{text}");
        assert!(r.get("core_occ_ids").unwrap().as_arr().unwrap().is_empty());
        let atoms = r.get("active_atoms").unwrap().as_arr().unwrap();
        assert_eq!(atoms.len(), 1, "{text}");
        assert_eq!(
            atoms[0].get("occ_id").unwrap().as_u64(),
            Some(idx.docs[0].occurrences[0].occ_id)
        );
    }
}

#[test]
fn affirmative_guard_conjunctions_are_atomic() {
    let count = |j: &J| j.get("active_atoms").unwrap().as_arr().unwrap().len();
    for prefix in [
        "Assume",
        "Assume that",
        "Suppose",
        "Suppose that",
        "We assume",
        "We assume that",
        "Let",
        "Where",
        "Case",
        "Case:",
        "Assumption",
        "Assumption:",
        "Assumption 1:",
        "(A1)",
    ] {
        for gap in [",", "and", ", and", ";", "; and"] {
            let s = format!(r"{prefix} $1 \ge \beta_1 > β₂ \ge 0$ {gap} \(α ∈ (−1,2]\) hold.");
            let r = compose_guard(&s);
            assert_eq!(count(&r), 5, "{s} {r:?}");
            assert_eq!(r.get("status").unwrap().as_str(), Some("sat_fragment"));
        }
    }
    for prefix in ["For", "Given"] {
        let r = compose_guard(&format!("{prefix} $x > 0$ and $y > 0$."));
        assert_eq!(count(&r), 2, "{prefix}");
        assert_eq!(r.get("status").unwrap().as_str(), Some("sat_fragment"));
    }
    for prefix in [
        "Assume centered random noise with",
        "Assume heavy-tailed noise with",
        "Assume spectral curvature with",
        "Suppose step size",
        "Suppose non-negative margin with",
        "Assume negative curvature with",
        "Suppose a time-dependent sequence satisfying",
        "We assume smooth gradients",
        "Let latent errors satisfy",
        "For convex functions such that",
        "Given scale parameter",
    ] {
        let r = compose_guard(&format!(r"{prefix} $0 < \eta \le 1$ and $α₁₂=−2$."));
        assert_eq!(count(&r), 3, "{prefix} {r:?}");
        assert_eq!(r.get("status").unwrap().as_str(), Some("unknown"));
        assert_eq!(
            r.get("unsupported").unwrap().as_arr().unwrap()[0]
                .get("reason")
                .unwrap()
                .as_str(),
            Some("prose_qualifier")
        );
        assert_eq!(r.get("open_occ_ids").unwrap().as_arr().unwrap().len(), 1);
    }
    for s in [
        "Assume at most one of $x=1$ and $x=2$.",
        "Assume either $x=1$ or $x=2$.",
        "Suppose $x=1$ fails when $y=2$.",
        "Assume $a < b > c$.",
        "Assume $x=1$ and $f(x)>0$.",
        "Let $x=1$ and $x=2$ cannot both hold.",
        "Suppose $x=2$ and $x=3$?",
        "Assume $x=1$ and $y=1.",
        "Assume $x=1$ or $x=2$.",
        "Assume $x=1$ and $a<b>c$.",
        "Assume $x=1$ and $x^2=2$.",
        r"Assume $x=1$ and \(x=2$.",
        "Assume $x=1$ and $x=2$ when needed.",
        "Assume one two three four five six seven variables $x=1$.",
    ] {
        assert_eq!(count(&compose_guard(s)), 0, "{s}");
    }
    for lead in ["Assume", "Suppose", "Let", "For", "We assume", "Given"] {
        for bad in "not no never neither nor or either unless except without only if whether when most least one two three any some exist exists fail fails failed false invalid contradict contradicts violate violates may might \
            that is are be was were we of to from against than other outside beyond unlike \
            failure violations contradictions counterexamples exceptions existence falsity invalidity \
            impossibility inconsistency incompatibility refutation rejection excluded absence \
            negation negations negate negates negated lack lacks lacking untrue wrong unlikely \
            doubtful deny denies denied omit omits omitted drop drops dropped".split_whitespace() {
            let sentence = format!("{lead} condition {bad} with $x=1$ and $x=2$.");
            assert_eq!(count(&compose_guard(&sentence)), 0, "{sentence}");
        }
    }
}

#[test]
fn ordered_real_guards_match_pinned_truth_table() {
    let mut rng = pbt::Gen(0x4318f1b7);
    for i in 0..768 {
        let mut num = || (rng.next() % 9) as i32 - 4;
        let (lo, hi, x) = (num(), num(), num());
        let (left, right) = (i & 1 == 0, i & 2 == 0);
        let condition = match i % 3 {
            0 => format!(
                r"{lo} {} \alpha_{{12}} {} {hi}",
                if left { "≤" } else { "<" },
                if right { r"\le" } else { "<" }
            ),
            1 => format!(
                r"{hi} {} α₁₂ {} {lo}",
                if right { r"\geq" } else { ">" },
                if left { "≥" } else { ">" }
            ),
            _ => format!(
                r"α_12 \in {}{lo},{hi}{}",
                if left { "[" } else { "(" },
                if right { "]" } else { ")" }
            ),
        };
        let s = format!(r"Suppose \({condition}\) and $\alpha_{{12}}={x}$.");
        let r = compose_guard(&s);
        let ok = (lo < x || lo == x && left) && (x < hi || x == hi && right);
        assert_eq!(
            r.get("status").unwrap().as_str(),
            Some(if ok { "sat_fragment" } else { "unsat" }),
            "{s} {r:?}"
        );
        assert_eq!(
            r.get("core_occ_ids").unwrap().as_arr().unwrap().len(),
            usize::from(!ok)
        );
    }
}

mod scientific_adapters {
    use super::*;
    use babelea::research::ir::{MACRO_UNEXPANDED, PROOF_LOCAL, UNRESOLVED_REF};

    fn required(doc: &ResearchDocIR, index: usize) -> Vec<usize> {
        let mut ids: Vec<_> = doc
            .edges
            .iter()
            .filter(|e| {
                e.kind == DependencyKind::Requires && e.from_occ == doc.occurrences[index].occ_id
            })
            .map(|e| {
                doc.occurrences
                    .iter()
                    .position(|o| o.occ_id == e.to_occ)
                    .unwrap()
            })
            .collect();
        ids.sort_unstable();
        ids
    }

    #[test]
    fn paired_theorem_groups_and_proof_boundaries() {
        use OccurrenceRole::*;
        let mut rng = pbt::Gen(732);
        for env in [
            "theorem",
            "lemma",
            "proposition",
            "corollary",
            "claim",
            "fact",
            "hypothesis",
            "property",
            "conjecture",
        ] {
            for _ in 0..8 {
                let n = rng.next() % 1000;
                let tex = format!(
                    r"\section{{Inputs}}
\begin{{assumption}}[Noise]\label{{a{n}}}Variance satisfies $x < {n}$. Samples are independent.\end{{assumption}}
\section{{Bounds}}
\begin{{{env}}}[Title]\label{{l{n}}}Let the space be finite. The first bound holds. The second bound holds.\end{{{env}}}
\begin{{proof}}Under \ref{{a{n}}}, the result follows.\end{{proof}}
Under \Cref{{a{n}, l{n}}}, the error vanishes."
                );
                let mathml = format!(r#"<math alttext="x &lt; {n}"><mi>x</mi></math>"#);
                let katex = format!(
                    r#"<span class="katex"><math><semantics><annotation encoding="application/x-tex">x &lt; {n}</annotation></semantics></math><span class="katex-html">Duplicate.</span></span>"#
                );
                let html = |math: &str| {
                    format!(
                        r##"<h2>Inputs</h2>
<div class="ltx_theorem_assumption" id="a{n}"><h6>Noise</h6><p>Variance satisfies {math}. Samples are independent.</p></div>
<h2>Bounds</h2><div class="ltx_theorem_{env}" id="l{n}"><h6>Title</h6><p>Let the space be finite. The first bound holds. The second bound holds.</p></div>
<div class="ltx_proof"><p>Under <a class="ltx_ref" href="#a{n}">A</a>, the result follows.</p></div>
<p>Under <a class="ltx_ref" href="#a{n}">A</a> and <a class="ltx_ref" href="#l{n}">L</a>, the error vanishes.</p>"##
                    )
                };
                for (file, text) in [
                    ("x.tex", tex),
                    ("x.html", html(&mathml)),
                    ("k.html", html(&katex)),
                ] {
                    let doc = ResearchDocIR::parse(file, &text).unwrap();
                    assert_eq!(doc.occurrences.len(), 7, "{}", doc.extracted);
                    assert!(doc.extracted.contains(&format!("x < {n}")));
                    let roles = [
                        StandingAssumption,
                        StandingAssumption,
                        Claim,
                        Claim,
                        Claim,
                        ProofStep,
                        Claim,
                    ];
                    let edges: [&[usize]; 7] = [&[], &[0], &[], &[2], &[2], &[], &[0, 1, 3, 4]];
                    for (i, o) in doc.occurrences.iter().enumerate() {
                        assert_eq!(o.role, roles[i], "{file} {env} {i}");
                        assert_eq!(o.uncertainty_flags, if i == 5 { PROOF_LOCAL } else { 0 });
                        assert_eq!(o.scope_path[0], if i < 2 { "Inputs" } else { "Bounds" });
                        assert_eq!(required(&doc, i), edges[i], "{file} {env} {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn fragment_targets_citations_and_truncated_markup() {
        let mut rng = pbt::Gen(5834);
        for tag in ["section", "figure", "table", "tr", "aside", "li", "div"] {
            for tail in ["", "<!-- unfinished", "<span title='unfinished"] {
                let n = rng.next();
                let html = format!(
                    r##"<h2>Results</h2>
<p>Under <a class="ltx_ref" href="#S.{n}">Section {n}</a>, this holds.</p>
<p>Under <a class="ltx_ref" href="#missing{n}">Broken</a>, this fails.</p>
<p>See <cite><a class="ltx_ref" href="#missing">One</a></cite>, <span class="ltx_cite"><a class="ltx_ref" href="#other">Two</a></span> and <a class="ltx_ref" href="#bib.bib{n}">Three</a>.</p>
<!-- <div id="missing{n}"></div> --><script>'<div id="missing{n}">'</script>
<{tag} id="S.{n}"></{tag}>{tail}"##
                );
                let d = ResearchDocIR::parse("paper.html", &html).unwrap();
                assert_eq!(d.extractor_id, "research-html/2");
                assert!(d.extracted.contains(&format!("Section {n}")));
                assert_eq!(
                    d.occurrences
                        .iter()
                        .map(|o| o.uncertainty_flags)
                        .collect::<Vec<_>>(),
                    [0, UNRESOLVED_REF, 0]
                );
                assert!(d.edges.is_empty());
            }
        }
        for class in ["ltx_proof", "ltx_theorem_lemma"] {
            let source = format!(r#"<div class="{class}"><p>Claim.</p><!--"#);
            assert!(ResearchDocIR::parse("x.html", &source).is_err());
        }
    }

    #[test]
    fn zero_argument_notation_fails_closed() {
        let mut rng = pbt::Gen(120);
        for _ in 0..32 {
            let name: String = (0..7)
                .map(|_| (b'A' + (rng.next() % 26) as u8) as char)
                .collect();
            let check = |declaration: &str, body: &str, rejected: bool| {
                let src = format!(
                    r"\documentclass[11pt]{{article}}\title{{A title}}\author{{Ada}}\usepackage[round]{{natbib}}
{declaration}
\begin{{document}}The notation is $\{name}$. {body}\end{{document}}"
                );
                let d = ResearchDocIR::parse("paper.tex", &src).unwrap();
                assert_eq!(d.extractor_id, "tex-comments/2");
                assert_eq!(
                    d.occurrences[0].uncertainty_flags & MACRO_UNEXPANDED != 0,
                    rejected,
                    "{src}"
                );
            };
            for cmd in [
                "newcommand",
                "newcommand*",
                "DeclareMathOperator",
                "DeclareMathOperator*",
            ] {
                let head = format!("\\{cmd}{{\\{name}}}");
                for safe in [
                    r"\mathfrak{X}",
                    r"\widehat{\boldsymbol{\theta}}",
                    r"arg\,sup",
                    r"\operatorname{Cov}\!",
                ] {
                    check(&format!("{head}{{{safe}}}"), "", false);
                }
                for bad in [
                    r"\not",
                    r"\le",
                    r"\in",
                    r"\geq",
                    r"\neg",
                    r"\approx",
                    r"\text{No}",
                    "never",
                    "not",
                    "!",
                    "≠",
                    "¬",
                    "∈",
                    "⊂",
                    "#1",
                    r"\def\x{y}",
                    r"\other",
                ] {
                    check(&format!("{head}{{{bad}}}"), "", true);
                }
                check(&format!("{head}[1]{{X}}"), "", true);
                let safe = format!("{head}{{Y}}");
                for changed in [
                    safe.clone(),
                    format!(r"\renewcommand{{\{name}}}{{Z}}"),
                    format!(r"\def\{name}{{Z}}"),
                    format!(r"\let\{name}\foo"),
                ] {
                    check(&format!("{safe}{changed}"), "", true);
                    check(&safe, &changed, true);
                }
                check(&format!("{head}{{{}}}", "x".repeat(129)), "", true);
                check(&safe, r"\csname something\endcsname", true);
            }
        }
    }

    #[test]
    fn typed_references_require_formal_targets_in_both_adapters() {
        let tex = r"\begin{theorem}By \Cref{lem:1} and under \Cref{ass:noise}, the bound holds.\end{theorem}
\begin{lemma}\label{lem:1}The map is continuous.\end{lemma}
\begin{assumption}\label{ass:noise}Noise is bounded.\end{assumption}";
        let html = r#"<div class="ltx_theorem_theorem"><p>By <a href='#Thmlem1' class='ltx_ref'><span>Lemma 1</span></a> and under Assumption <a href='#Thmass1' class='ltx_ref'>1</a>, the bound holds.</p></div>
<div class="ltx_theorem_lemma" id="Thmlem1"><p>The map is continuous.</p></div>
<div class="ltx_theorem_assumption" id="Thmass1"><p>Noise is bounded.</p></div>"#;
        for (file, source) in [("p.tex", tex), ("p.html", html)] {
            let doc = ResearchDocIR::parse(file, source).unwrap();
            assert_eq!(required(&doc, 0), [1, 2], "{}", doc.extracted);
            let root = doc.occurrences[0].occ_id;
            let lemma = doc.occurrences[1].occ_id;
            let assumption = doc.occurrences[2].occ_id;
            let idx = ResearchIndex::build(vec![doc]).unwrap();
            assert!(idx.closure(root).unwrap().contains(&lemma));
            let ledger = EvidenceLedger::default();
            let view = idx.view(&ledger, Default::default());
            let request = parse_json(&format!(r#"{{"targets":[{root}]}}"#)).unwrap();
            let frontier = view.frontier(&request).unwrap();
            let id = J::Str(lemma.to_string());
            assert!(frontier
                .get("actions")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .any(|action| action.get("occ_id") == Some(&id)));
            let request = parse_json(&format!(r#"{{"roots":[{root},{assumption}]}}"#)).unwrap();
            let composed = view.compose(&request).unwrap();
            assert!(composed
                .get("closure")
                .unwrap()
                .as_arr()
                .unwrap()
                .contains(&id));
        }
        let source = r"\section{Preliminaries}\label{sec}Setup follows.
\begin{equation}\label{eq}x=1\end{equation}.
\begin{remark}\label{rem}A comment.\end{remark}
\begin{example}\label{ex}An example.\end{example}
\begin{lemma}\label{lem}A result.\end{lemma}
\begin{theorem}By \Cref{sec,eq,rem,ex}, the bound holds.\end{theorem}
\begin{proof}By \Cref{lem}, the proof follows.\end{proof}
\begin{remark}From \autoref{lem}, the result follows.\end{remark}";
        let d = ResearchDocIR::parse("p.tex", source).unwrap();
        assert_eq!(
            d.edges
                .iter()
                .filter(|e| e.kind == DependencyKind::RefersTo)
                .count(),
            6
        );
        assert!(!d.edges.iter().any(|e| e.kind == DependencyKind::Requires));
    }

    #[test]
    fn run_in_theorem_headings_preserve_prerequisite_intent() {
        for (phrase, targets) in [
            (
                r"{\bf Main Rate:} By \Cref{l} and \Cref{r}, it holds.",
                vec![1],
            ),
            (r"\textbf{Part 1:} Under \Cref{a}, it holds.", vec![3]),
            (r"(i) By \Cref{l}, it holds.", vec![1]),
            (
                r"Main Rate: (ii) From \Cref{l} and \Cref{a}, it holds.",
                vec![1, 3],
            ),
            (r"(a) \textbf{Part 1} Given \Cref{a}, it holds.", vec![3]),
            (r"(1) Suppose \Cref{a} holds.", vec![3]),
            (r"\textbf{Main Rate}: We assume \Cref{a}.", vec![3]),
            (r"{\bf Unlike \ref{a}:} By \Cref{l}, it holds.", vec![]),
            (r"\textbf{Without noise:} Under \Cref{a}, it holds.", vec![]),
            (r"Main Rate: By \ref{l}, it holds.", vec![]),
            (r"(ii) Under \Cref{a} is not valid.", vec![]),
            (r"The result follows: By \Cref{l}, it holds.", vec![]),
            (r"See \ref{a} By \Cref{l}, it holds.", vec![]),
            (r"(note) By \Cref{l}, it holds.", vec![]),
            (
                r"An unusually long heading with more than forty eight bytes: By \Cref{l}, it holds.",
                vec![],
            ),
        ] {
            let source = format!(
                r"\begin{{theorem}}{phrase}\end{{theorem}}
\begin{{lemma}}\label{{l}}A bound.\end{{lemma}}
\begin{{remark}}\label{{r}}A comment.\end{{remark}}
\begin{{assumption}}\label{{a}}Noise is bounded.\end{{assumption}}"
            );
            let doc = ResearchDocIR::parse("p.tex", &source).unwrap();
            assert_eq!(required(&doc, 0), targets, "{phrase}");
        }
    }

    #[test]
    fn run_in_notes_stop_before_theorem_bodies() {
        for title in [
            r"Step on $z \in [0, 1)$",
            r"Step on $z \in (0, 1]$",
            r"Step \citep[see][p. 2]{Ref}",
            r"Cost \$5 {with ]} [draft",
        ] {
            let source = format!(
                r"\begin{{lemma}}[{title}]\label{{lem:1}}
Then $g(z) \in (0, 1]$ holds.
\end{{lemma}} By \Cref{{lem:1}}, the result follows."
            );
            let d = ResearchDocIR::parse("p.tex", &source).unwrap();
            assert_eq!(d.text(&d.occurrences[0]), r"Then $g(z) \in (0, 1]$ holds.");
            assert_eq!(required(&d, 1), [0]);
        }
        let broken = r"\begin{lemma}[Open $x]\label{lost}Then $z \in (0,1]$ holds.\end{lemma}";
        assert!(ResearchDocIR::parse("p.tex", broken).is_err());
        for title in ["$x", "line\n\nbreak", r"X\begin{lemma}", r"X\end{lemma}"] {
            assert!(ResearchDocIR::parse(
                "p.tex",
                &format!(r"\begin{{lemma}}[{title}]Body.\end{{lemma}}")
            )
            .is_err());
        }
    }

    #[test]
    fn implicit_html_siblings_respect_environment_boundaries() {
        for (parent, row) in [
            ("div", "<p>One."),
            ("ul", "<li>One."),
            ("dl", "<dt>Term<dd>One."),
            ("table", "<tr><th>Term<td>One."),
        ] {
            let html = format!(
                "<div class='ltx_theorem_lemma'><{parent}>{}</{parent}></div>",
                row.repeat(150)
            );
            let d = ResearchDocIR::parse("p.html", &html).unwrap();
            assert_eq!(d.extracted.matches("One.").count(), 150);
            assert!(d.extracted.contains(r"\end{lemma}"));
        }
        let d = ResearchDocIR::parse("p.html", "<h2>Test</h2><p>A<span> </span>  <i> </i>B.</p>")
            .unwrap();
        assert!(d.extracted.contains("A B."));
        let malformed = "<div><p class='ltx_theorem_lemma'>First.<p>Second.</div>";
        assert!(ResearchDocIR::parse("p.html", malformed).is_err());
    }

    #[test]
    fn redefinitions_and_nonaffirmative_contexts_fail_closed() {
        for cmd in [
            "DeclareRobustCommand",
            "NewDocumentCommand",
            "RenewDocumentCommand",
            "ProvideDocumentCommand",
            "DeclareDocumentCommand",
            "NewExpandableDocumentCommand",
            "RenewExpandableDocumentCommand",
            "ProvideExpandableDocumentCommand",
            "DeclareExpandableDocumentCommand",
        ] {
            let args = if cmd == "DeclareRobustCommand" {
                ""
            } else {
                "{}"
            };
            let source = format!(
                r"\newcommand{{\R}}{{R}}\{cmd}{{\R}}{args}{{\not}}\begin{{document}}Here $\R$ holds.\end{{document}}"
            );
            let d = ResearchDocIR::parse("p.tex", &source).unwrap();
            assert_ne!(
                d.occurrences[0].uncertainty_flags & MACRO_UNEXPANDED,
                0,
                "{cmd}"
            );
        }
        for lead in [
            "Unlike", "Instead", "Contrary", "Whether", "If", "Avoid", "Avoiding", "Drop",
            "Dropping", "Relax", "Relaxing",
        ] {
            let source = format!(
                r"\begin{{lemma}}\label{{a}}A bound.\end{{lemma}} {lead} prior work assuming Assumption~\ref{{a}}, we proceed."
            );
            let d = ResearchDocIR::parse("p.tex", &source).unwrap();
            assert_eq!(d.edges[0].kind, DependencyKind::RefersTo, "{lead}");
        }
    }

    #[test]
    fn affirmative_references_and_bounded_citations() {
        let pre = r"\section{Inputs}\begin{definition}[Terms]\label{a}Define a map. Define its domain.\end{definition}
\begin{lemma}\label{b}It is continuous.\end{lemma}
\begin{remark}\label{r}An analogy holds.\end{remark}
\begin{example}\label{e}One instance exists.\end{example}
\section{Uses}";
        for (phrase, targets) in [
            (
                r"Under Assumptions~\ref{a} and~\ref{b}, it holds.",
                vec![0, 1, 2],
            ),
            (r"Given \Cref*{a, b}, it holds.", vec![0, 1, 2]),
            (r"Suppose \Autoref{a} holds.", vec![0, 1]),
            (r"By Lemma~\ref{b}, it holds.", vec![2]),
            (r"By \Cref{b}, it holds.", vec![2]),
            (r"From \cref{b}, it holds.", vec![2]),
            (r"From \autoref{b}, it holds.", vec![2]),
            (r"By \Autoref{b}, it holds.", vec![2]),
            (
                r"By Lemma~\ref{b} and Proposition~\ref{a}, it holds.",
                vec![0, 1, 2],
            ),
            (r"By \Cref{b} and \cref{a}, it holds.", vec![0, 1, 2]),
            (
                r"Under \Cref{a} and from \Cref{b}, it holds.",
                vec![0, 1, 2],
            ),
            (r"From Proposition~\ref{b}, it holds.", vec![2]),
            (r"Under \ref{r} and \ref{e}, it holds.", vec![]),
            (r"Under \pageref{b}, it holds.", vec![]),
            (r"Assume \ref{b} is not true.", vec![]),
            (r"Suppose \ref{b} does not hold.", vec![]),
            (r"Without assuming \ref{b}, it fails.", vec![]),
            (r"Under \ref{a} or \ref{b}, it holds.", vec![]),
        ] {
            let d = ResearchDocIR::parse("x.tex", &format!("{pre}{phrase}")).unwrap();
            assert_eq!(required(&d, 5), targets, "{phrase}");
            assert_eq!(d.occurrences[5].uncertainty_flags, 0);
        }
        for cmd in [
            "cite",
            "citep",
            "citet",
            "citealp",
            "citealt",
            "citeauthor",
            "citeyear",
            "parencite",
            "textcite",
            "autocite",
        ] {
            for note in ["", "*", "[pp. 1-2]", "*[e.g.,][p.~5]"] {
                let d = ResearchDocIR::parse(
                    "x.tex",
                    &format!("Prior work \\{cmd}{note}{{A:1, B-2}}."),
                )
                .unwrap();
                assert_eq!(d.occurrences.len(), 1);
                assert_eq!(d.occurrences[0].uncertainty_flags, 0);
                assert!(d.edges.is_empty());
            }
        }
    }
}

mod tex_projects {
    use super::*;
    use babelea::research::{
        ingest,
        ir::{MACRO_UNEXPANDED, UNRESOLVED_REF},
        research_diff,
    };

    fn load(dir: &Temp) -> ResearchIndex {
        let pack = dir.0.join("out.bpack");
        let index = ingest(&dir.0, &pack, "math", &NaiveTokenizer).unwrap();
        let reopened = ResearchIndex::open(&pack).unwrap();
        assert_eq!(reopened.docs, index.docs);
        assert_eq!(reopened.shard_digest, index.shard_digest);
        reopened
    }

    fn find(idx: &ResearchIndex, name: &str, text: &str) -> u64 {
        let doc = idx.docs.iter().find(|d| d.doc_id == name).unwrap();
        doc.occurrences
            .iter()
            .find(|o| doc.raw(o).contains(text))
            .unwrap()
            .occ_id
    }

    #[test]
    fn linked_proofs_bind_only_their_used_notation_and_prerequisites() {
        let mut rng = pbt::Gen(0x0001_5941);
        for case in 0..8 {
            let dir = Temp::new();
            let write = |id: &str, text: &str| fs::write(dir.0.join(id), text).unwrap();
            let limit = rng.next() % 100_000;
            let symbol: String = (0..6)
                .map(|_| (b'A' + (rng.next() % 26) as u8) as char)
                .collect();
            let setup =
                |n| format!(r"\begin{{assumption}}\label{{ass:1}}$x>{n}$.\end{{assumption}}");
            let macros = |used, unused| {
                format!(
                    r"\newcommand{{\{symbol}}}{{\mathbb{{{used}}}}}
\newcommand{{\Unused}}{{\mathcal{{{unused}}}}}"
                )
            };
            let (setup_id, import) = if case % 4 < 2 {
                ("setup.tex", r"\input{setup.tex}")
            } else {
                fs::create_dir(dir.0.join("sections")).unwrap();
                ("sections/setup.tex", r"\input{sections/setup}")
            };
            write(setup_id, &setup(limit));
            write("macros.tex", &macros('R', 'A'));
            write("notation.sty", r"\newcommand{\Space}{\mathcal{S}}");
            write(
                "appendix.tex",
                &format!(
                    r"% another symbol \Unused
\begin{{lemma}}\label{{lem:1}}Under \Cref{{ass:1}}, $\Space\subset \{symbol}$ holds.\end{{lemma}}"
                ),
            );
            let mut imports = [import, r"\include{appendix}"];
            if case % 2 == 1 {
                imports.reverse();
            }
            write(
                "main.tex",
                &format!(
                    r"\input{{macros}}
\usepackage{{notation}}
\begin{{document}}
{}
{}
\begin{{theorem}}\label{{thm:1}}By \Cref{{lem:1}}, convergence follows.\end{{theorem}}
See \ref{{ass:1}}.
% babelea:requires lem:1
\begin{{claim}}A dependent result.\end{{claim}}
\begin{{theorem}}$x<{limit}$.\end{{theorem}}
\end{{document}}",
                    imports[0], imports[1]
                ),
            );
            let old = load(&dir);
            assert_eq!(old.docs.len(), 4);
            for doc in &old.docs {
                let src = fs::read_to_string(dir.0.join(&doc.doc_id)).unwrap();
                let solo = ResearchDocIR::parse(&doc.doc_id, &src).unwrap();
                assert_eq!(doc.extracted, solo.extracted);
                assert_eq!(doc.source_sha256, solo.source_sha256);
                assert_eq!(
                    doc.extractor_id.contains("+notation/1-"),
                    doc.doc_id == "appendix.tex"
                );
                assert!(doc
                    .occurrences
                    .iter()
                    .map(|o| (o.occ_id, o.byte_span))
                    .eq(solo.occurrences.iter().map(|o| (o.occ_id, o.byte_span))));
            }
            let a = find(&old, setup_id, "x>");
            let b = find(&old, "appendix.tex", "Under");
            let t = find(&old, "main.tex", "By");
            let other = find(&old, "main.tex", "x<");
            let mention = find(&old, "main.tex", "See");
            let explicit = find(&old, "main.tex", "dependent");
            assert_eq!(old.closure(t).unwrap(), [a, b, t]);
            assert_eq!(old.closure(explicit).unwrap(), [a, b, explicit]);
            assert_eq!(old.closure(mention).unwrap(), [mention]);
            assert_eq!(old.dependencies(mention)[0].kind, DependencyKind::RefersTo);
            assert_eq!(old.dependencies(mention)[0].to_occ, a);
            for id in [a, b, t, explicit, mention] {
                assert_eq!(old.lookup(id).unwrap().1.uncertainty_flags, 0);
            }
            let mut ledger = EvidenceLedger::default();
            let view = old.view(&ledger, Default::default());
            let frontier = view
                .frontier(&parse_json(&format!(r#"{{"targets":[{t}]}}"#)).unwrap())
                .unwrap();
            let actions = frontier.get("actions").unwrap().as_arr().unwrap();
            assert_eq!(actions.len(), 1);
            assert_eq!(actions[0].get("occ_id").unwrap().as_u64(), Some(b));
            assert_eq!(actions[0].get("newly_ready").unwrap().as_u64(), Some(1));
            let compose = view.compose(&parse_json(&format!(r#"{{"roots":[{t},{other}],"aliases":[[{{"binder_occ":{a},"symbol":"x"}},{{"binder_occ":{other},"symbol":"x"}}]]}}"#)).unwrap()).unwrap();
            assert_eq!(compose.get("status").unwrap().as_str(), Some("unsat"));
            let core: BTreeSet<_> = compose
                .get("core_occ_ids")
                .unwrap()
                .as_arr()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            assert_eq!(core, BTreeSet::from([a, other]));

            let rev = ClaimRevision::new(vec![t], "");
            for r in [&rev, &ClaimRevision::new(vec![other], "")] {
                ledger
                    .record_action(
                        r.clone(),
                        actor("writer:p:proposer"),
                        bound(&old, r, propose(BTreeSet::new())),
                    )
                    .unwrap();
            }
            let check = |drift: bool| {
                let new = load(&dir);
                assert!(new.lookup(t).is_some());
                assert_eq!(old.context_sha256(&rev) != new.context_sha256(&rev), drift);
                let diff = research_diff(&old, &new, &ledger);
                let queue = diff.get("recheck_queue").unwrap().as_arr().unwrap();
                assert_eq!(queue.len(), usize::from(drift));
                assert_eq!(
                    diff.get("preserved_revisions")
                        .unwrap()
                        .as_arr()
                        .unwrap()
                        .len(),
                    2 - queue.len()
                );
                if drift {
                    assert_eq!(
                        queue[0].get("reason").unwrap().as_str(),
                        Some("context_drift")
                    );
                    assert_eq!(
                        queue[0].get("occ_ids").unwrap().as_arr().unwrap()[0].as_u64(),
                        Some(t)
                    );
                }
            };
            write("macros.tex", &macros('R', 'B'));
            check(false);
            write("macros.tex", &macros('N', 'A'));
            check(true);
            write(
                "macros.tex",
                &format!(r"{}\renewcommand{{\{symbol}}}{{Z}}", macros('R', 'A')),
            );
            check(true);
            write("macros.tex", &macros('R', 'A'));
            write(setup_id, &setup(limit + 1));
            check(true);
        }
    }

    #[test]
    fn literal_imports_only_and_ambiguous_labels_fail_closed() {
        let dir = Temp::new();
        let write = |name: &str, text: &str| fs::write(dir.0.join(name), text).unwrap();
        let driver = r"\usepackage{local}
\input{macros}
\begin{document}
\input{result}
\include{lemma}
\end{document}";
        write("main.tex", driver);
        write("macros.tex", r"\newcommand{\RR}{\mathbb{R}}");
        write("local.sty", r"\newcommand{\DD}{\mathcal{D}}");
        write(
            "result.tex",
            r"\begin{theorem}By \Cref{lem:1}, $\RR\DD$ holds.\end{theorem}",
        );
        let lemma = r"\begin{lemma}\label{lem:1}Let $x>0$.\end{lemma}";
        write("lemma.tex", lemma);
        let old = load(&dir);
        let root = find(&old, "result.tex", "By");
        let target = find(&old, "lemma.tex", "Let");
        assert_eq!(old.closure(root).unwrap(), [target, root]);
        let flags = || load(&dir).lookup(root).unwrap().1.uncertainty_flags;
        assert_eq!(flags(), 0);
        for extra in [
            r"\input{missing}",
            r"\input{../lemma}",
            r"\input{lemma.tex}",
            r"Text \include{lemma}",
            r"\input{\file}",
            r"\input lemma",
        ] {
            write(
                "main.tex",
                &driver.replace(r"\end{document}", &format!("{extra}\n\\end{{document}}")),
            );
            assert_eq!(flags(), MACRO_UNEXPANDED | UNRESOLVED_REF, "{extra}");
        }
        write("main.tex", driver);
        write("lemma.tex", &format!("{lemma}\n\\input {{main}}"));
        assert_eq!(flags(), MACRO_UNEXPANDED | UNRESOLVED_REF);
        write("lemma.tex", lemma);
        write("other.tex", r"\begin{document}Other.\end{document}");
        assert_eq!(flags(), MACRO_UNEXPANDED | UNRESOLVED_REF);
        write("other.tex", lemma);
        assert_eq!(flags(), 0);
        write(
            "main.tex",
            &driver.replace(r"\include{lemma}", "\\include{lemma}\n\\input{other}"),
        );
        let duplicate = load(&dir);
        assert_eq!(
            duplicate.lookup(root).unwrap().1.uncertainty_flags,
            UNRESOLVED_REF
        );
        assert!(duplicate.dependencies(root).is_empty());
        write(
            "main.tex",
            &driver.replace("usepackage", "usepackage[option]"),
        );
        assert_eq!(flags(), MACRO_UNEXPANDED);
        write("main.tex", driver);
        for poison in [
            r"\def\RR{Z}",
            r"\renewcommand{\DD}{Z}",
            r"\csname RR\endcsname",
            r"\catcode",
            "^^41",
        ] {
            write("lemma.tex", &format!("{lemma}\n{poison}"));
            assert_eq!(flags(), MACRO_UNEXPANDED, "{poison}");
        }
    }

    #[test]
    fn fixed_formatting_preserves_unknown_macro_warnings() {
        for name in ["rm", "bf", "em", "it", "notag", "nicefrac"] {
            let doc = ResearchDocIR::parse(
                "f.tex",
                &format!(r"First \{name}{{x}}{{y}}. Second \{name}\Unknown."),
            )
            .unwrap();
            assert_eq!(doc.occurrences[0].uncertainty_flags, 0);
            assert_eq!(doc.occurrences[1].uncertainty_flags, MACRO_UNEXPANDED);
        }
    }
}

#[test]
fn inline_badges_are_atomic_and_costed() {
    use babelea::research::ir::{UNPROVED_HOLE, UNRESOLVED_REF, UNTRUSTED_AXIOM};
    let tok = O200kTokenizer::new();
    let mut doc = ResearchDocIR::parse("subject.tex", "Entropy contracts.").unwrap();
    let id = doc.occurrences[0].occ_id;
    let clean = ResearchIndex::build(vec![doc.clone()]).unwrap();
    let mut ledger = EvidenceLedger::default();
    let revision = ClaimRevision::new(vec![id], "");
    let check = |idx: &ResearchIndex, ledger: &EvidenceLedger, labels: &str| {
        let expected = format!("[Claim occ={id}] {labels}Entropy contracts.");
        let render = |budget_tokens| {
            idx.query(
                "entropy",
                ledger,
                QueryOptions {
                    budget_tokens,
                    ..Default::default()
                },
                &tok,
            )
        };
        let full = render(1024);
        assert_eq!(full.lines().next(), Some(expected.as_str()));
        let cost = tok.encode_text(&full).len();
        for budget in [0, 1, 16, 64, 128, 256, cost - 1, cost] {
            let text = render(budget);
            assert!(tok.encode_text(&text).len() <= budget);
            assert_eq!(text, if budget < cost { "" } else { &full });
        }
        pbt::check("badge budget", 9851, 48, 2, |b| {
            let budget = usize::from(b.first().copied().unwrap_or_default());
            let text = render(budget);
            if tok.encode_text(&text).len() > budget || !text.is_empty() && text != full {
                return Err("partial or over-budget badge");
            }
            Ok(())
        });
    };
    check(&clean, &ledger, "");
    doc.occurrences[0].uncertainty_flags = UNPROVED_HOLE;
    let hole = ResearchIndex::build(vec![doc.clone()]).unwrap();
    check(&hole, &ledger, "[unproved_hole] ");
    ledger
        .record_action(
            revision.clone(),
            actor("writer:p:proposer"),
            bound(&hole, &revision, propose(Default::default())),
        )
        .unwrap();
    ledger
        .record_action(
            revision.clone(),
            actor("other:q:auditor"),
            Challenge {
                proposal: 1,
                objection: "missing proof".into(),
            },
        )
        .unwrap();
    check(&hole, &ledger, "[unproved_hole challenged] ");
    ledger
        .record_action(
            revision.clone(),
            actor("writer:p:proposer"),
            Report {
                outcome: ReportOutcome::Inconclusive,
                note: String::new(),
                artifact_sha256: None,
            },
        )
        .unwrap();
    check(&hole, &ledger, "[unproved_hole challenged stalled] ");
    doc.occurrences[0].uncertainty_flags |= UNTRUSTED_AXIOM | UNRESOLVED_REF;
    let changed = ResearchIndex::build(vec![doc]).unwrap();
    check(
        &changed,
        &ledger,
        "[unproved_hole untrusted_axiom unresolved_ref stale challenged stalled] ",
    );
    ledger
        .record_action(
            revision.clone(),
            actor("host:runner:verifier"),
            bound(&hole, &revision, receipt(1, CheckOutcome::Refuted)),
        )
        .unwrap();
    check(
        &hole,
        &ledger,
        "[unproved_hole challenged refuted stalled] ",
    );
}

#[test]
fn exploration_penalties_precede_truncation_and_reset_on_live_checks() {
    let idx = graph(&["Entropy contraction estimate.", "Entropy rises."]);
    let id = idx.docs[0].occurrences[0].occ_id;
    let alternative = idx.docs[1].occurrences[0].occ_id;
    let revision = ClaimRevision::new(vec![id], "");
    let mut ledger = EvidenceLedger::default();
    let query = "entropy contraction estimate";
    let winner = |ledger: &EvidenceLedger, expected| {
        for mode in [ResearchMode::Explore, ResearchMode::MlExperiment] {
            let first = &idx.rank(
                query,
                ledger,
                QueryOptions {
                    mode,
                    top_k: 1,
                    ..Default::default()
                },
            )[0];
            assert_eq!(first.occ_id, expected);
        }
    };
    winner(&ledger, id);
    for _ in 0..7 {
        ledger
            .record(
                ClaimRevision::new(vec![id], "other"),
                Outcome::Inconclusive,
                Witness::default(),
            )
            .unwrap();
    }
    winner(&ledger, id);
    for n in 1..=7 {
        ledger
            .record(revision.clone(), Outcome::Inconclusive, Witness::default())
            .unwrap();
        let rows = idx.rank(query, &ledger, Default::default());
        assert_eq!(
            rows.iter().find(|c| c.occ_id == id).unwrap().score,
            3.0 / f64::from((1 + n.min(5)) * (1 + n.min(5)))
        );
    }
    winner(&ledger, alternative);
    let proposal = ledger
        .record_action(
            revision.clone(),
            actor("writer:p:proposer"),
            bound(&idx, &revision, propose(Default::default())),
        )
        .unwrap()
        .epoch;
    for outcome in [CheckOutcome::Reproduced, CheckOutcome::Refuted] {
        ledger
            .record_action(
                revision.clone(),
                actor("host:runner:verifier"),
                bound(&idx, &revision, receipt(proposal, outcome)),
            )
            .unwrap();
        winner(
            &ledger,
            if outcome == CheckOutcome::Reproduced {
                id
            } else {
                alternative
            },
        );
    }
    let options = QueryOptions {
        mode: ResearchMode::Counterexample,
        top_k: 1,
        budget_tokens: 1024,
    };
    assert_eq!(idx.rank(query, &ledger, options)[0].score, 9.0);
    let text = idx.query(query, &ledger, options, &NaiveTokenizer);
    assert!(
        text.starts_with(&format!(
            "[Claim occ={id}] [refuted] Entropy contraction estimate."
        )),
        "{text}"
    );
}

#[test]
fn failed_checks_count_once_and_refuted_prerequisites_reduce_rank() {
    let idx = graph(&[&dependency_source(21, true)]);
    let occurrences = &idx.docs[0].occurrences;
    let root = occurrences.last().unwrap().occ_id;
    let premise = occurrences[1].occ_id;
    assert!(idx.closure(root).unwrap().contains(&premise));
    let mut ledger = EvidenceLedger::default();
    let revision = ClaimRevision::new(vec![premise], "");
    ledger
        .record_action(
            revision.clone(),
            actor("writer:p:proposer"),
            bound(&idx, &revision, propose(Default::default())),
        )
        .unwrap();
    let score = |ledger: &EvidenceLedger| {
        idx.rank("convergence", ledger, Default::default())
            .into_iter()
            .find(|c| c.occ_id == root)
            .unwrap()
            .score
    };
    let original = score(&ledger);
    for (outcome, labels, divisor) in [
        (CheckOutcome::CheckFailed, "challenged", 1.0),
        (CheckOutcome::CheckFailed, "challenged stalled", 1.0),
        (CheckOutcome::Refuted, "challenged refuted stalled", 16.0),
    ] {
        ledger
            .record_action(
                revision.clone(),
                actor("host:runner:verifier"),
                bound(&idx, &revision, receipt(1, outcome)),
            )
            .unwrap();
        assert_eq!(score(&ledger), original / divisor);
        let text = idx.query(
            "convergence",
            &ledger,
            QueryOptions {
                budget_tokens: 1024,
                ..Default::default()
            },
            &NaiveTokenizer,
        );
        assert!(
            text.contains(&format!("occ={premise}] [{labels}] ")),
            "{text}"
        );
    }
}

#[test]
fn failed_checks_penalize_the_claim_as_stalls_only() {
    let idx = graph(&["Entropy contraction estimate."]);
    let id = idx.docs[0].occurrences[0].occ_id;
    let revision = ClaimRevision::new(vec![id], "");
    let mut ledger = EvidenceLedger::default();
    ledger
        .record_action(
            revision.clone(),
            actor("writer:p:proposer"),
            bound(&idx, &revision, propose(Default::default())),
        )
        .unwrap();
    for (outcome, divisor) in [
        (CheckOutcome::CheckFailed, 4.0),
        (CheckOutcome::CheckFailed, 9.0),
        (CheckOutcome::Refuted, 9.0 * 16.0),
    ] {
        ledger
            .record_action(
                revision.clone(),
                actor("host:runner:verifier"),
                bound(&idx, &revision, receipt(1, outcome)),
            )
            .unwrap();
        for mode in [ResearchMode::Explore, ResearchMode::MlExperiment] {
            let options = QueryOptions {
                mode,
                ..Default::default()
            };
            assert_eq!(
                idx.rank("entropy", &ledger, options)[0].score,
                1.0 / divisor
            );
        }
    }
}
