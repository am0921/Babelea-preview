use babelea::bpack::{Bpack, BsrcStore};
use babelea::research::{
    ir::{DependencyKind, OccurrenceRole::*, PROOF_LOCAL, UNRESOLVED_REF},
    ledger::{Action, CheckOutcome, ResearchFeatures10, Witness, CONFLICT},
    math_rel::{extract_relations as rel, MathRelOp::*},
    ClaimRevision, EvidenceLedger, Outcome, QueryOptions, ResearchDocIR, ResearchIndex,
    ResearchMode,
};
use babelea::serve::{parse_json, JsonVal};
use babelea::tokenizer::{NaiveTokenizer, O200kTokenizer, Tokenizer};
use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use super::Temp;
fn doc(id: &str, text: &str) -> ResearchDocIR {
    ResearchDocIR::parse(id, text).unwrap()
}
fn index(list: &[&str]) -> ResearchIndex {
    ResearchIndex::build(
        list.iter()
            .enumerate()
            .map(|(i, t)| doc(&format!("d{i}"), t))
            .collect(),
    )
    .unwrap()
}
fn id(idx: &ResearchIndex, i: usize) -> u64 {
    idx.docs[i].occurrences.last().unwrap().occ_id
}
fn query(idx: &ResearchIndex, q: &str) -> String {
    idx.query(
        q,
        &EvidenceLedger::default(),
        QueryOptions::default(),
        &NaiveTokenizer,
    )
}

fn propose(idx: &ResearchIndex, ledger: &mut EvidenceLedger, rev: &ClaimRevision) -> u64 {
    ledger
        .record_action(
            rev.clone(),
            "astra:writer:proposer".parse().unwrap(),
            Action::Propose {
                require_review: false,
                context_sha256: idx.context_sha256(rev).unwrap(),
                subject_sha256: [1; 32],
                answers: Default::default(),
                note: String::new(),
            },
        )
        .unwrap()
        .epoch
}

fn check(
    idx: &ResearchIndex,
    ledger: &mut EvidenceLedger,
    rev: ClaimRevision,
    outcome: CheckOutcome,
) {
    let proposal = ledger
        .state(&rev)
        .proposal
        .unwrap_or_else(|| propose(idx, ledger, &rev));
    ledger
        .record_action(
            rev.clone(),
            "host:runner:verifier".parse().unwrap(),
            Action::Check {
                context_sha256: idx.context_sha256(&rev).unwrap(),
                proposal,
                subject_sha256: [1; 32],
                plan_sha256: [2; 32],
                result_sha256: [3; 32],
                outcome,
            },
        )
        .unwrap();
}

#[test]
fn typed_math_boundaries_chains_and_polarity() {
    for (a, b) in [
        ("$x<y$", "y > x"),
        ("$$a<b<c$$", "c > b > a"),
        ("q = 1.5 < p = 1.6", "q=1.5<p=1.6"),
        ("α ≤ ω", r"\alpha \leq \omega"),
        ("γ≥β", r"beta \le gamma"),
        ("δ ≠ τ", r"\tau \ne \delta"),
        ("a ∈ b", r"a \in b"),
        ("a ∉ b", r"a \notin b"),
        ("a ⊂ b", r"b \supset a"),
        ("a⊆b", r"a \subseteq b"),
        ("x=−y", "x = -y"),
        ("2 = alpha", "α=2"),
        ("−2 < z", "z>-2"),
        ("a + b < c", "c > a+b"),
        ("a / b < c", "c>a/b"),
        ("a * b < c", "a×b<c"),
        ("not (x<y)", "not (y > x)"),
        ("h(t) <= k", r"h(t) \le k"),
    ] {
        let mut left = rel(a);
        let mut right = rel(b);
        left.sort();
        right.sort();
        assert!(!left.is_empty(), "{a}");
        assert_eq!(left, right, "{a} / {b}");
    }
    assert_eq!(rel("a<b<c"), [rel("a<b"), rel("b<c")].concat());
    assert_eq!(
        rel("q = 1.5 < p = 1.6"),
        [rel("q=1.5"), rel("1.5<p"), rel("p=1.6")].concat()
    );
    assert_eq!(rel("a ∉ b")[0].op, NotIn);
    assert_eq!(
        rel("Given a system with α = 2, the bound holds.")[0].lhs,
        "alpha"
    );
    for (a, b) in [
        (r"anot \in b", r"a \notin b"),
        (r"x<\int", r"x<\infty"),
        ("a-b<c", "a+b<c"),
        ("x=y", "x=-y"),
        ("x<y", "not (x<y)"),
        ("x<y", "x≤y"),
        ("a*b<c", "a/b<c"),
        ("a<b", "a < -b"),
        ("p=1.00000001", "p=1.0"),
    ] {
        assert_ne!(rel(a), rel(b), "{a} vs {b}")
    }
    assert_eq!(
        rel("not (x<y) and z<t")
            .iter()
            .map(|r| r.negated)
            .collect::<Vec<_>>(),
        [true, false]
    );
    assert!(rel(r"x \inside y").is_empty());
}
#[test]
fn all_compact_permutations_rank_by_typed_edges() {
    fn permute(s: &mut [char], n: usize, out: &mut Vec<String>) {
        if n == s.len() {
            out.push(s.iter().map(char::to_string).collect::<Vec<_>>().join("<"));
            return;
        }
        for i in n..s.len() {
            s.swap(i, n);
            permute(s, n + 1, out);
            s.swap(i, n)
        }
    }
    let mut p = vec![];
    permute(&mut ['a', 'b', 'c', 'd', 'e'], 0, &mut p);
    let idx = index(&p.iter().map(String::as_str).collect::<Vec<_>>());
    for s in p {
        let q = s.chars().rev().collect::<String>().replace('<', ">");
        let c = &idx.rank(
            &q,
            &EvidenceLedger::default(),
            QueryOptions {
                top_k: 1,
                ..Default::default()
            },
        )[0];
        let (d, o) = idx.lookup(c.occ_id).unwrap();
        assert_eq!(d.raw(o), s);
    }
}
#[test]
fn spans_scopes_and_suffixes_survive_structure_extraction() {
    let text = r"# First
Throughout this section the graph is finite.
## Nested
Assume alpha in (1, 2).
Under Assumption A, the estimator is consistent.
Assume x < 0, then the risk falls.
The first spectral
  gap is positive.
Proof. Suppose t < 0. The local bound follows. Q.E.D. The next theorem holds.
## Other
The sibling result follows.
\section{Risk} The bound holds.
\begin{definition}Define entropy as H.\end{definition}\begin{theorem}Assume Z>0. Entropy rises.\end{theorem}\begin{proof}Suppose y=1.\end{proof}\begin{lemma}Entropy falls.\end{lemma}
\subsection{Part}\subsubsection{Fine} The finer result stands.
\section{New} A fresh start.";
    let d = doc("paper.tex", text);
    assert_eq!(d, doc("paper.tex", text));
    let find = |s: &str| {
        d.occurrences
            .iter()
            .find(|o| d.text(o).contains(s))
            .unwrap_or_else(|| panic!("missing {s}"))
    };
    let dep = |s: &str, k| {
        d.edges
            .iter()
            .filter(|e| e.from_occ == find(s).occ_id && e.kind == k)
            .map(|e| e.to_occ)
            .collect::<Vec<_>>()
    };
    for o in &d.occurrences {
        let (a, b) = o.byte_span;
        assert_eq!(d.raw(o), &text[a as usize..b as usize]);
    }
    assert!(d.raw(find("spectral gap")).contains('\n'));
    assert_eq!(find("Assume alpha").role, StandingAssumption);
    for s in ["consistent", "risk falls", "spectral gap", "next theorem"] {
        assert_eq!(find(s).role, Claim);
        assert_eq!(
            dep(s, DependencyKind::Requires),
            [find("Throughout").occ_id, find("Assume alpha").occ_id]
        );
    }
    assert_eq!(
        dep("sibling", DependencyKind::Requires),
        [find("Throughout").occ_id]
    );
    assert!(dep("bound holds", DependencyKind::Requires).is_empty());
    assert_eq!(find("bound holds").scope_path, ["Risk"]);
    assert_eq!(find("finer").scope_path, ["Risk", "Part", "Fine"]);
    for s in ["Suppose t", "local bound", "Suppose y"] {
        assert_eq!(find(s).role, ProofStep);
        assert_ne!(find(s).uncertainty_flags & PROOF_LOCAL, 0)
    }
    assert_eq!(
        dep("Entropy rises", DependencyKind::Requires),
        [find("Z>0").occ_id]
    );
    assert!(dep("Entropy falls", DependencyKind::Requires).is_empty());
    assert_eq!(
        dep("Entropy falls", DependencyKind::Defines),
        [find("Define entropy").occ_id]
    );
    assert!(dep("fresh", DependencyKind::Defines).is_empty());
}
#[test]
fn html_tables_refs_and_proof_boundaries() {
    let d=doc("paper.HTM","<html><nav>remove</nav><body><p>The stochastic integral has finite variance for x &lt; y.</p><script>unsafe()</script></body></html>");
    assert_ne!(d.source_sha256, d.extracted_sha256);
    assert!(d.extracted.contains("x < y"));
    assert!(!d.extracted.contains("unsafe"));
    let d = doc(
        "r",
        r"\begin{lemma}\label{ok}The lemma holds.\end{lemma} See \ref{ok}. See \ref{unknown}.",
    );
    assert!(d.edges.iter().any(|e| e.kind == DependencyKind::RefersTo));
    assert_ne!(
        d.occurrences.last().unwrap().uncertainty_flags & UNRESOLVED_REF,
        0
    );
    let idx = index(&["| Method | Metric |\n| --- | --- |\n| RhoFlux | precision |\n"]);
    let result = query(&idx, "precision");
    for word in ["Metric", "RhoFlux", "precision"] {
        assert!(result.contains(word))
    }
    for end in ["QED.", "Q.E.D.", "□"] {
        let idx = index(&[&format!(
            "Proof. Suppose pressure increases. {end} Spectroscopy resolves bands."
        )]);
        assert!(query(&idx, "pressure").is_empty());
        assert!(query(&idx, "spectroscopy").contains("resolves bands"));
    }
}

#[test]
fn source_roundtrip_and_saturated_bloom_are_independent() {
    let dir = Temp::new();
    let path = dir.0.join("round.bpack");
    let tok = O200kTokenizer::new();
    let mut text = String::new();
    for k in 0..4 {
        for n in 0..128 {
            text.push_str(&format!("component{} ", n + 128 * k))
        }
        text.push_str("is sufficient.\n");
    }
    text.push_str("Assume n=100000. The spectral extremum occurs on 2024-1-2. The spectral extremum occurs on 2024-1-2.");
    let idx = index(&[&text]);
    idx.save(&path, "manual", &tok).unwrap();
    let loaded = ResearchIndex::open(&path).unwrap();
    assert_eq!(idx.shard_digest, loaded.shard_digest);
    assert_eq!(idx.docs, loaded.docs);
    assert_eq!(idx.math, loaded.math);
    assert_eq!(idx.cold, loaded.cold);
    let bp = Bpack::open(&path).unwrap();
    let src = BsrcStore::open(&path.with_extension("bsrc")).unwrap();
    assert_eq!(src.as_str(), text);
    let ids = loaded.dense_ids();
    assert_eq!(ids.len(), 7);
    let mut union = 0;
    for (dense, &oid) in ids.iter().enumerate() {
        let (d, o) = loaded.lookup(oid).unwrap();
        assert_eq!(
            bp.verbatim_excerpt(dense as u32, src.as_str()),
            Some(d.raw(o))
        );
        assert_eq!(tok.decode(&bp.fact_tokens(dense as u32)), d.raw(o));
        if d.raw(o).contains("component") {
            union |= bp.fact_content_bloom40(dense as u32)
        }
    }
    assert_eq!(union.count_ones(), 40);
    assert!(query(&loaded, "spectral").contains("2024-1-2"));
    assert!(query(&loaded, "spectral").contains("100000"));
    assert!(query(&loaded, "unrelated").is_empty());
    let bres = path.with_extension("bres");
    let mut corrupted = fs::read(&bres).unwrap();
    corrupted[50] ^= 1;
    fs::write(bres, corrupted).unwrap();
    assert!(ResearchIndex::open(&path).is_err());
}

#[test]
fn copy_attenuation_precedes_cut_and_uses_fixed_protected_fields() {
    let body="authors assert Aster-Flow without decay reaches the predicted uniform error bound for every sample on the entire distribution with constant step length and deterministic initialization at α=1.5 and q<p in fp16 arithmetic.";
    let mut docs = vec![];
    for i in 0..1024 {
        let mut s = body.to_string();
        if i % 2 == 0 {
            s = s.replace(
                "authors assert",
                &format!("authors per digest{} assert", i / 2 % 64),
            )
        }
        docs.push(doc(
            &format!("d{i}"),
            &format!("# Data {i}\nCircular{} #{i} {s}", i % 64),
        ))
    }
    for (i, variant) in [
        body.replace("without", "with"),
        body.replace("without", "not without"),
        body.replace("reaches", "never reaches"),
        body.replace("without", "unless"),
        body.replace("1.5", "1.6"),
        body.replace("fp16", "fp32"),
        body.replace("fp16", "bf16"),
        body.replace("q<p", "p<q"),
        body.replace("Aster", "Birch"),
        format!("Assume R < 0. {body}"),
        format!("Under regularity, {body}"),
        body.replace("without decay", "without clipping"),
    ]
    .into_iter()
    .enumerate()
    {
        docs.push(doc(&format!("guard{i}"), &format!("# Data\n{variant}")))
    }
    docs.push(doc("rare", "Aster-Flow fails under stress."));
    let idx = ResearchIndex::build(docs.clone()).unwrap();
    docs.reverse();
    assert_eq!(idx.cold, ResearchIndex::build(docs).unwrap().cold);
    let group = |kind: &str| {
        idx.docs
            .iter()
            .filter(|d| d.doc_id.starts_with(kind))
            .map(|d| idx.cold.family(d.occurrences.last().unwrap().occ_id))
            .collect::<BTreeSet<_>>()
    };
    assert_eq!(group("d").len(), 1);
    assert_eq!(group("guard").len(), 12);
    assert!(group("guard").is_disjoint(&group("d")));
    let ranked = idx.rank(
        "Aster-Flow predicted uniform error bound",
        &EvidenceLedger::default(),
        QueryOptions::default(),
    );
    assert!(ranked
        .iter()
        .any(|c| idx.lookup(c.occ_id).unwrap().0.doc_id == "rare"));
    let a = ranked
        .iter()
        .find(|c| c.family_rank == 1 && group("d").contains(&idx.cold.family(c.occ_id)))
        .unwrap();
    let b = ranked
        .iter()
        .find(|c| c.family_rank == 2 && group("d").contains(&idx.cold.family(c.occ_id)))
        .unwrap();
    assert_eq!(a.score, 2. * b.score);
}

#[test]
fn ledger_replay_scope_conflict_revocation_and_tampering() {
    use Outcome::*;
    let dir = Temp::new();
    let path = dir.0.join("events.jsonl");
    let scoped = ClaimRevision::new(vec![17], "μ=1");
    let alternative = ClaimRevision::new(vec![17], "μ=2");
    let group = ClaimRevision::new(vec![18, 17, 18], "μ=2");
    assert_ne!(alternative.revision_id(), group.revision_id());
    for (rev, outcome) in [
        (&scoped, FormallyChecked),
        (&scoped, ReproducedUnderScope),
        (&scoped, EnvFailureRetryable),
        (&scoped, CounterexampleFound),
        (&alternative, FormallyChecked),
        (&group, Inconclusive),
    ] {
        let before = fs::read(&path).unwrap_or_default();
        EvidenceLedger::append(
            &path,
            rev.clone(),
            outcome,
            Witness {
                note: "不可\n\"exact\"".into(),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(fs::read(&path).unwrap().starts_with(&before));
    }
    let ledger = EvidenceLedger::open(&path).unwrap();
    assert_eq!(ledger.epoch(), 6);
    assert_eq!(ledger.mask(&scoped), 1 | 2 | 4 | 8 | CONFLICT);
    assert_eq!(ledger.mask(&alternative), 1);
    let projection = ledger.project([7; 32], &[18, 17, 19]);
    assert_eq!(projection.ledger_epoch, 6);
    assert_eq!(projection.shard_digest, [7; 32]);
    assert_eq!(
        projection.epistemic_mask,
        [16, 1 | 2 | 4 | 8 | 16 | CONFLICT, 0]
    );
    EvidenceLedger::append(&path, scoped.clone(), Revoked, Witness::default()).unwrap();
    let ledger = EvidenceLedger::open(&path).unwrap();
    assert_eq!(ledger.mask(&scoped), Revoked as u16);
    assert_eq!(ledger.mask(&alternative), 1);
    assert_eq!(ledger.for_occ(17).count(), 7);
    let good = fs::read_to_string(&path).unwrap();
    for bad in [
        good.replacen("exact", "other", 1),
        good[good.find('\n').unwrap() + 1..].to_owned(),
        good.trim_end().to_owned(),
    ] {
        fs::write(&path, bad).unwrap();
        assert!(EvidenceLedger::open(&path).is_err());
        assert!(
            EvidenceLedger::append(&path, scoped.clone(), FormallyChecked, Witness::default())
                .is_err()
        );
    }
}

#[test]
fn proof_eligibility_is_exact_and_distinct_from_environment_and_copy_ranks() {
    use Outcome::*;
    let idx = index(&[
        "Fjord-Map converges if α=1.",
        "Fjord-Map converges if α=2.",
        "Fjord-Map with inertia converges if α=1.",
        "Fjord-Map converges if α=1.",
        "Fjord-Map improves loss.",
    ]);
    let mut ledger = EvidenceLedger::default();
    let proof = |l: &EvidenceLedger| {
        idx.query(
            "Fjord-Map",
            l,
            QueryOptions {
                mode: ResearchMode::Proof,
                ..Default::default()
            },
            &NaiveTokenizer,
        )
    };
    assert!(proof(&ledger).is_empty());
    for (i, outcome) in [
        (0, CheckOutcome::FormalPass),
        (0, CheckOutcome::Refuted),
        (1, CheckOutcome::FormalPass),
        (2, CheckOutcome::FormalPass),
        (4, CheckOutcome::Reproduced),
    ] {
        check(
            &idx,
            &mut ledger,
            ClaimRevision::new(vec![id(&idx, i)], ""),
            outcome,
        );
    }
    ledger
        .record(
            ClaimRevision::new(vec![id(&idx, 1)], ""),
            EnvFailureRetryable,
            Witness::default(),
        )
        .unwrap();
    let out = proof(&ledger);
    let premises = out
        .lines()
        .filter(|s| s.starts_with("[Premise "))
        .collect::<Vec<_>>();
    assert_eq!(premises.len(), 2, "{out}");
    for i in [1, 2] {
        assert!(
            premises
                .iter()
                .any(|s| s.contains(&id(&idx, i).to_string())),
            "{out}"
        )
    }
    assert!(out.contains("EnvFailureRetryable"));
    assert_eq!(ledger.mask(&ClaimRevision::new(vec![id(&idx, 3)], "")), 0);
    ledger
        .record(
            ClaimRevision::new(vec![id(&idx, 2)], ""),
            Revoked,
            Witness::default(),
        )
        .unwrap();
    assert_eq!(proof(&ledger).matches("[Premise ").count(), 2);
    let rev = ClaimRevision::new(vec![id(&idx, 2)], "");
    let proposal = ledger.state(&rev).proposal.unwrap();
    ledger
        .record_action(
            rev,
            "astra:writer:proposer".parse().unwrap(),
            Action::Withdraw { proposal },
        )
        .unwrap();
    assert_eq!(proof(&ledger).matches("[Premise ").count(), 1);
    let options = QueryOptions {
        mode: ResearchMode::Counterexample,
        top_k: 1,
        ..Default::default()
    };
    assert_eq!(
        idx.rank("Fjord-Map", &ledger, options)[0].occ_id,
        id(&idx, 0)
    );
}
#[test]
fn cold_start_relevance_and_exact_budget_with_dependency_closure() {
    let idx=ResearchIndex::build(vec![
        doc("quasars-redshift","The tropical soil sample weighs 1.5 kg."),
        doc("scope","Assume 0<r<1. Define dilation as growth. The dilation lemma gives spectral stability. Spectral curvature decreases. Proof. Suppose a private condition. QED."),
        doc("contrast","Assume monotonicity."),
    ]).unwrap();
    for q in [
        "quasars redshift",
        "1.5",
        "unknown α=1.5",
        "private condition",
        "monotonicity",
        "r>1",
    ] {
        assert!(query(&idx, q).is_empty(), "{q}")
    }
    assert!(query(&idx, "r<1").contains("spectral stability"));
    let tok = O200kTokenizer::new();
    let missing = ResearchFeatures10::default();
    assert_eq!(missing.observed, 0);
    let run = |budget_tokens| {
        idx.query_with_features(
            "spectral",
            &EvidenceLedger::default(),
            QueryOptions {
                budget_tokens,
                ..Default::default()
            },
            &tok,
            |_, _| missing,
        )
    };
    let full = run(395);
    assert!(
        full.contains("stability") && full.contains("curvature"),
        "{full}"
    );
    let cost = tok.encode_text(&full).len();
    for budget in 0..=cost + 1 {
        let text = run(budget);
        assert!(tok.encode_text(&text).len() <= budget);
        if !text.is_empty() {
            assert_eq!(text.matches("Assume 0<r<1.").count(), 1);
            assert_eq!(text.matches("Define dilation as growth.").count(), 1);
            assert!(text.contains("stability") || text.contains("curvature"));
            assert!(!text.contains("private"));
        }
        if budget == cost {
            assert_eq!(text, full)
        }
    }
}

#[test]
fn candidate_first_reverse_lookup_outside_top_k_is_all_or_nothing() {
    let idx = index(&[
        "Assume coercivity. The optimal sparse estimator uses DeltaPivot.",
        "DeltaPivot exhausted memory.",
        "DeltaPivot stopped early.",
        "An unrelated backend failed.",
        "Counterexample to DeltaPivot in mixed arithmetic.",
    ]);
    let mut ledger = EvidenceLedger::default();
    for (i, outcome, note) in [
        (1, Outcome::EnvFailureRetryable, "isolated replay"),
        (2, Outcome::CounterexampleFound, "boundary witness"),
        (3, Outcome::EnvFailureRetryable, "irrelevant"),
    ] {
        ledger
            .record(
                ClaimRevision::new(vec![id(&idx, i)], "scope"),
                outcome,
                Witness {
                    note: note.into(),
                    ..Default::default()
                },
            )
            .unwrap();
    }
    let run = |budget_tokens| {
        idx.query(
            "optimal sparse",
            &ledger,
            QueryOptions {
                budget_tokens,
                top_k: 1,
                ..Default::default()
            },
            &NaiveTokenizer,
        )
    };
    let out = run(395);
    for s in [
        "coercivity",
        "optimal sparse",
        "isolated replay",
        "boundary witness",
        "mixed arithmetic",
        "Related lead",
    ] {
        assert!(out.contains(s), "{out}")
    }
    assert!(!out.contains("irrelevant"));
    assert!(run(NaiveTokenizer.encode_text(&out).len() - 1).is_empty());
}

fn cli(args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_babelea"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}
fn rpc(pack: &str, sigma: bool, messages: &[String]) -> Vec<JsonVal> {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_babelea"));
    cmd.args(["serve", pack]).env_remove("BABELEA_SIGMA_MCP");
    if sigma {
        cmd.arg("--sigma");
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    for msg in messages {
        writeln!(input, "{msg}").unwrap()
    }
    drop(input);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|s| parse_json(s).unwrap().get("result").unwrap().clone())
        .collect()
}
#[test]
fn cli_and_rpc_tools_are_bound_with_or_without_sigma() {
    let dir = Temp::new();
    let source = dir.0.join("paper.md");
    fs::write(&source, "Assume independence. Entropy decays.").unwrap();
    let path = dir.0.join("experiment.bpack");
    let pack = path.to_str().unwrap();
    cli(&[
        "research-ingest",
        dir.0.to_str().unwrap(),
        pack,
        "--pack",
        "library",
    ]);
    let idx = ResearchIndex::open(&path).unwrap();
    let oid = id(&idx, 0).to_string();
    let ledger = dir.0.join("paper.jsonl");
    cli(&[
        "research-witness",
        ledger.to_str().unwrap(),
        "--pack",
        pack,
        "--occ",
        &oid,
        "--action",
        "propose",
        "--actor",
        "astra:writer:proposer",
        "--subject-sha256",
        &"01".repeat(32),
    ]);
    cli(&[
        "research-check",
        ledger.to_str().unwrap(),
        "--pack",
        pack,
        "--occ",
        &oid,
        "--proposal",
        "1",
        "--subject-sha256",
        &"01".repeat(32),
        "--plan-sha256",
        &"02".repeat(32),
        "--artifact-file",
        pack,
        "--outcome",
        "formal_pass",
    ]);
    let out = cli(&[
        "research-query",
        pack,
        "entropy",
        "--mode",
        "proof",
        "--ledger",
        ledger.to_str().unwrap(),
        "--top-k",
        "1",
        "--budget",
        "192",
    ]);
    assert!(out.contains("Check(FormalPass)"));
    assert!(O200kTokenizer::new().encode_text(&out).len() <= 192);
    assert!(!out.ends_with('\n'));
    let list = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#.to_string();
    let call = |name: &str, args: &str| {
        format!(
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"babelea_research_{name}","arguments":{{{args}}}}}}}"#
        )
    };
    let record = call(
        "record_witness",
        &format!(r#""occ_id":"{oid}","outcome":"env_fail","note":"retry""#),
    );
    assert_eq!(
        rpc(pack, false, std::slice::from_ref(&list)),
        rpc(pack, true, std::slice::from_ref(&list))
    );
    assert!(!path.with_extension("jsonl").exists());
    #[cfg(unix)]
    std::os::unix::fs::symlink(&ledger, dir.0.join("link.jsonl")).unwrap();
    let mut requests = vec![
        list,
        record,
        call("inspect_claim", &format!(r#""occ_id":"{oid}""#)),
        call("query", r#""query":"entropy","budget_tokens":100"#),
        call(
            "diff",
            r#""old_bpack_path":"experiment.bpack","ledger_path":"paper.jsonl""#,
        ),
        call(
            "query",
            r#""query":"entropy","ledger_path":"../escape.jsonl""#,
        ),
        call(
            "record_witness",
            &format!(r#""occ_id":"{oid}","outcome":"formal","ledger_path":"../out.jsonl""#),
        ),
    ];
    requests.push(call("diff", r#""old_bpack_path":"../escape.bpack""#));
    #[cfg(unix)]
    requests.push(call(
        "query",
        r#""query":"entropy","ledger_path":"link.jsonl""#,
    ));
    let results = rpc(pack, true, &requests);
    let names = results[0]
        .get("tools")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .map(|t| t.get("name").unwrap().as_str().unwrap())
        .collect::<Vec<_>>();
    for n in ["query", "inspect_claim", "record_witness", "diff"] {
        assert!(names.contains(&format!("babelea_research_{n}").as_str()))
    }
    for r in &results[1..5] {
        assert_eq!(r.get("isError").unwrap().as_bool(), Some(false), "{r:?}")
    }
    assert!(results[2].to_json_string().contains("retry"));
    assert!(results[3].to_json_string().contains("EnvFailureRetryable"));
    assert!(results[4].to_json_string().contains("preserved_revisions"));
    for r in &results[5..] {
        assert_eq!(r.get("isError").unwrap().as_bool(), Some(true), "{r:?}")
    }
}

#[test]
fn precise_operands_do_not_match_by_greek_name_or_decimal_alone() {
    let idx = index(&[
        "The sequence has α=2.",
        "The sequence has α=20.",
        "The sequence has α=−2.",
        "The sequence has alpha=2.5.",
    ]);
    let r = query(&idx, "$α=2$");
    assert_eq!(r.matches("[Claim ").count(), 1, "{r}");
    assert!(r.contains("α=2."));
    assert_eq!(rel("x=-y")[0].rhs, "-y");
    assert_eq!(rel("alpha -b < c"), rel("α-b<c"));
    assert_eq!(rel("a+-b<c"), rel("c > a + -b"));
    let mut ledger = EvidenceLedger::default();
    for (scope, outcome) in [
        ("α=2", CheckOutcome::FormalPass),
        ("α=20", CheckOutcome::Refuted),
    ] {
        check(
            &idx,
            &mut ledger,
            ClaimRevision::new(vec![id(&idx, 0)], scope),
            outcome,
        );
    }
    assert!(idx
        .view(&ledger, "α=2".parse().unwrap())
        .query(
            "sequence",
            QueryOptions {
                mode: ResearchMode::Proof,
                ..Default::default()
            },
            &NaiveTokenizer
        )
        .contains("Premise"));
    let proof = |q| {
        idx.query(
            q,
            &ledger,
            QueryOptions {
                mode: ResearchMode::Proof,
                ..Default::default()
            },
            &NaiveTokenizer,
        )
    };
    assert!(proof("sequence α=2").is_empty());
    assert!(proof("sequence α=20").is_empty());
    assert!(proof("sequence").is_empty());
}
#[test]
fn fixed_representative_does_not_bridge_through_a_near_copy() {
    // Each edit replaces five of thirty-six shingles. One edit passes the
    // threshold, while the two nonoverlapping edits together do not.
    let a="abstract algebra permits several different ways to represent a linear operator over finite vector spaces using orthogonal bases together with auxiliary projections onto invariant subspaces and carefully selected elements arising from the restrictions of these maps to smaller domains.";
    let b = a.replace("different", "equivalent");
    let c = b.replace("arising", "resulting");
    let abc = index(&[a, &b, &c]);
    let bc = index(&[&b, &c]);
    assert_eq!(abc.cold.family(id(&abc, 0)), abc.cold.family(id(&abc, 1)));
    assert_eq!(bc.cold.family(id(&bc, 0)), bc.cold.family(id(&bc, 1)));
    assert_ne!(abc.cold.family(id(&abc, 0)), abc.cold.family(id(&abc, 2)));
}
#[test]
fn unresolved_or_cyclic_dependencies_cannot_become_premises() {
    use babelea::research::ir::DependencyEdge;
    let mut d = doc("external", "Assume compactness. The minimizer exists.");
    let a = d.occurrences[0].occ_id;
    let b = d.occurrences[1].occ_id;
    d.edges.push(DependencyEdge {
        from_occ: a,
        to_occ: b,
        kind: DependencyKind::Requires,
    });
    let idx = ResearchIndex::build(vec![d.clone()]).unwrap();
    assert!(idx.closure(b).is_none());
    assert!(query(&idx, "minimizer").is_empty());
    d.occurrences[1].byte_span.1 = u32::MAX;
    assert!(ResearchIndex::build(vec![d]).is_err());
    let idx = index(&[r"The minimizer exists by \ref{missing}."]);
    let mut ledger = EvidenceLedger::default();
    ledger
        .record(
            ClaimRevision::new(vec![id(&idx, 0)], ""),
            Outcome::FormallyChecked,
            Witness::default(),
        )
        .unwrap();
    assert!(idx
        .query(
            "minimizer",
            &ledger,
            QueryOptions {
                mode: ResearchMode::Proof,
                ..Default::default()
            },
            &NaiveTokenizer
        )
        .is_empty());
}

#[test]
fn dense_projection_invalidates_on_mutation_and_shard_change() {
    let first = index(&["The orbit converges."]);
    let second = index(&["The orbit diverges.", "The orbit stabilizes."]);
    let mut ledger = EvidenceLedger::default();
    assert_eq!(first.resident_projection(&ledger).epistemic_mask, [0]);
    ledger
        .record(
            ClaimRevision::new(vec![id(&first, 0)], ""),
            Outcome::FormallyChecked,
            Witness::default(),
        )
        .unwrap();
    assert_eq!(first.resident_projection(&ledger).ledger_epoch, 1);
    assert_eq!(first.resident_projection(&ledger).epistemic_mask, [1]);
    assert_eq!(second.resident_projection(&ledger).epistemic_mask, [0, 0]);
    assert_eq!(
        second.resident_projection(&ledger).shard_digest,
        second.shard_digest
    );
}

#[test]
fn different_source_generations_cannot_be_mixed() {
    let dir = Temp::new();
    let path = dir.0.join("generation.bpack");
    let idx = index(&["Assume ρ>0\nTheorem about distributions."]);
    assert_eq!(idx.docs[0].occurrences.len(), 2);
    idx.save(&path, "corpus", &NaiveTokenizer).unwrap();
    let first = fs::read(path.with_extension("bres")).unwrap();
    let roundtrip = ResearchIndex::open(&path).unwrap();
    assert_eq!(idx.shard_digest, roundtrip.shard_digest);
    idx.save(&path, "corpus", &NaiveTokenizer).unwrap();
    assert_eq!(first, fs::read(path.with_extension("bres")).unwrap());
    BsrcStore::write(&path.with_extension("bsrc"), "different text").unwrap();
    assert!(ResearchIndex::open(&path).is_err());
    index(&["Unrelated generation."])
        .save(&path, "corpus", &NaiveTokenizer)
        .unwrap();
    fs::write(path.with_extension("bres"), first).unwrap();
    assert!(ResearchIndex::open(&path).is_err());
}

#[test]
fn sibling_cases_keep_disjoint_guards_and_ml_prioritizes_attempts() {
    let idx=index(&["Assume a common domain. Case one. Assume small variance. Smoothness follows. Case two. Assume finite curvature. Roughness follows."]);
    let r = query(&idx, "roughness");
    assert!(
        r.contains("common domain") && r.contains("Case two") && r.contains("finite curvature"),
        "{r}"
    );
    assert!(!r.contains("Case one") && !r.contains("small variance") && !r.contains("Smoothness"));
    let idx = index(&[
        "The posterior score improves.",
        "The posterior estimate changes.",
    ]);
    let mut ledger = EvidenceLedger::default();
    ledger
        .record(
            ClaimRevision::new(vec![id(&idx, 1)], "fp32"),
            Outcome::ReproducedUnderScope,
            Witness::default(),
        )
        .unwrap();
    let out = idx.query(
        "posterior",
        &ledger,
        QueryOptions {
            mode: ResearchMode::MlExperiment,
            top_k: 1,
            ..Default::default()
        },
        &NaiveTokenizer,
    );
    assert!(out.contains("ReproducedUnderScope") && out.contains("fp32"));
    assert!(!out.contains("improves"));
}

#[test]
fn editorial_headings_and_numbered_attributions_do_not_split_copy_families() {
    let body = "The stochastic estimator attains a uniform risk bound over all finite datasets with a deterministic initialization and a fixed learning rate.";
    let mut docs = vec![doc("original", body)];
    for i in 0..64 {
        let heading = ["Introduction", "Related Work", "Background", "Benchmarks"][i % 4];
        let attribution = match i % 5 {
            0 => format!("Community post {i} notes that "),
            1 => format!("Survey note {i} reports that "),
            2 => format!("Bulletin #{i}: "),
            3 => format!("Report{i} states that "),
            _ => String::new(),
        };
        docs.push(doc(
            &format!("paper{i}"),
            &format!("# {heading}\n## Section {}\n{attribution}{body}", 103 + i),
        ));
    }
    let idx = ResearchIndex::build(docs).unwrap();
    assert_eq!(
        idx.cold
            .families
            .values()
            .copied()
            .collect::<BTreeSet<_>>()
            .len(),
        1
    );
    let ranked = idx.rank(
        "uniform risk",
        &EvidenceLedger::default(),
        QueryOptions {
            top_k: 65,
            ..Default::default()
        },
    );
    assert_eq!(ranked.len(), 65);
    assert_eq!(ranked.last().unwrap().family_rank, 65);
    assert_eq!(ranked[0].score / 65., ranked[64].score);
}

#[test]
fn parameters_and_dependencies_remain_protected_across_headings() {
    let body = "The stochastic estimator attains a uniform risk bound over all finite datasets with a deterministic initialization and a fixed learning rate for each of the independent samples during training";
    for variant in [
        "seed #{}",
        "step {}",
        "epoch {}",
        "fp{}",
        "bf{}",
        "v{}",
        "layer_{}",
        "x = {}",
        "x+{}",
        "0.{}",
        "1e-{}",
        "{} ms",
        "post {} kg",
        "post {}.5",
        "post {}e-3",
        "post {} + z",
        "$post {}$",
        "digest_{}",
        "Method{}",
        "under rank {}",
        "model report{} is used",
        "$x + post {} notes that z$",
        "post #{} ms",
    ] {
        let first = format!("# Introduction\n{body} {}.", variant.replace("{}", "16"));
        let second = format!("# Results\n{body} {}.", variant.replace("{}", "32"));
        let idx = index(&[&first, &second]);
        assert_ne!(
            &idx.cold.sketches[&id(&idx, 0)][..8],
            &idx.cold.sketches[&id(&idx, 1)][..8],
            "{variant}"
        );
        assert_ne!(
            idx.cold.family(id(&idx, 0)),
            idx.cold.family(id(&idx, 1)),
            "{variant}"
        );
    }
    for (left, right) in [
        ("16 ms", "16 ns"),
        ("16 kg", "16 mg"),
        ("step 16", "epoch 16"),
    ] {
        let idx = index(&[&format!("{body} {left}."), &format!("{body} {right}.")]);
        assert_ne!(idx.cold.family(id(&idx, 0)), idx.cold.family(id(&idx, 1)));
    }
    for prefix in [
        "Assume compactness.",
        "Case finite.",
        "Except degenerate.",
        "Under compactness,",
    ] {
        let first = format!("# Methods\n{prefix} {body}.");
        let second = format!("# Methods\n{body}.");
        let idx = index(&[&first, &second]);
        assert_ne!(
            idx.cold.family(id(&idx, 0)),
            idx.cold.family(id(&idx, 1)),
            "{prefix}"
        );
    }
}

#[test]
fn academic_sentences_keep_math_and_bind_postfix_labels() {
    let claim = r"By Chung et al. (2024) and Lem. 2, for any $x \in [0, 1]. \forall y > 0$, we have $\lambda_2(G) > 0$.";
    let reference = r"See \ref{thm:gap} for details.";
    for gap in ["", " ", "\n  "] {
        let d = doc(
            "spectral.tex",
            &format!("\\section{{Spectral Gap}}\n{claim}{gap}\\label{{thm:gap}}\n{reference}"),
        );
        assert_eq!(d.occurrences.len(), 2, "{d:?}");
        assert_eq!(d.raw(&d.occurrences[0]), claim);
        assert_eq!(d.raw(&d.occurrences[1]), reference);
        assert!(d.occurrences.iter().all(|o| o.uncertainty_flags == 0));
        assert_eq!(d.edges.len(), 1);
        assert_eq!(d.edges[0].kind, DependencyKind::RefersTo);
        assert_eq!(d.edges[0].from_occ, d.occurrences[1].occ_id);
        assert_eq!(d.edges[0].to_occ, d.occurrences[0].occ_id);
    }
    let citations = r"In cs.CG and math.NT, cf. Prop. 3, Cor. 2, Sec. 7, App. A, Vol. 9, No. 4 and $$x. y > 0$$.";
    let d = doc("citations", &format!("{citations} Cost $5. Next $10."));
    assert_eq!(
        d.occurrences.iter().map(|o| d.raw(o)).collect::<Vec<_>>(),
        [citations, "Cost $5.", "Next $10."]
    );
    let d = doc(
        "pre.tex",
        r"Prior statement. \begin{theorem}\label{t}New result.\end{theorem} See \ref{t}.",
    );
    assert_eq!(d.edges[0].to_occ, d.occurrences[1].occ_id);
    let d = doc("self.tex", r"\label{a}See \ref{a}.");
    assert!(d.edges.is_empty());
}

#[test]
fn proof_accepts_standard_tex_but_rejects_unknown_macros() {
    use babelea::research::ir::MACRO_UNEXPANDED;
    let idx = index(&[
        r"\begin{theorem}Spectral stability for $\forall x \in \mathbb{R}, \exists y \in \mathcal{S}$ follows from $\Lambda \Omega \Theta \Gamma \Delta \Sigma \Phi \Psi \mathrm{d} \mathbf{x} \text{as} \operatorname{rank} \sqrt{x} \sum \prod \lim \sup \inf \max \min \log \ln \exp \to \rightarrow \Rightarrow \implies \iff \mapsto \approx \sim \equiv \pm \cup \cap \setminus \emptyset \partial \nabla \ell \varepsilon \varphi \tilde{x} \hat{z} \bar{y}$.\end{theorem}",
        r"Spectral stability from $\customOperation{x}$.",
    ]);
    assert_eq!(idx.docs[0].occurrences[0].uncertainty_flags, 0);
    assert_ne!(
        idx.docs[1].occurrences[0].uncertainty_flags & MACRO_UNEXPANDED,
        0
    );
    let mut ledger = EvidenceLedger::default();
    for oid in idx.dense_ids() {
        check(
            &idx,
            &mut ledger,
            ClaimRevision::new(vec![oid], ""),
            CheckOutcome::FormalPass,
        );
    }
    let out = idx.query(
        "spectral",
        &ledger,
        QueryOptions {
            mode: ResearchMode::Proof,
            budget_tokens: 2048,
            ..Default::default()
        },
        &NaiveTokenizer,
    );
    assert!(
        out.contains("[Premise ") && out.contains("operatorname"),
        "{out}"
    );
    assert!(!out.contains("customOperation"));
}

#[test]
fn multilingual_stemming_and_formula_fallback_share_one_index() {
    let idx = index(&[
        "非ユークリッド空間上の重裾ノイズ最適化問題において双対鏡像降下法が大域収束することを証明した。",
        "The solver converges globally when the gradient variance is bounded.",
        "For every Ramanujan graph, spectral parameter lambda_2 >= 0.25 holds.",
        "The ConvexOptimizer terminates after 42 iterations with tolerance 1e-3.",
    ]);
    assert!(query(&idx, "重裾ノイズ 双対鏡像降下法").contains("大域収束"));
    assert!(query(&idx, "global convergence bound").contains("solver"));
    assert!(query(&idx, "optimizer").contains("terminates"));
    for q in ["lambda_2 > 0", r"\lambda_{2} > 0", "λ_2 > 0", "λ₂", "λ"] {
        assert!(query(&idx, q).contains("Ramanujan"), "{q}");
    }
    for q in ["0.25", "42", "0 < 42", "４２", "1e-3"] {
        assert!(query(&idx, q).is_empty(), "{q}");
    }
    let idx = index(&[
        r"First $\lambda_2 > 0$.",
        "Second λ_2 ≥ 0.25.",
        "Third lambda_3 > 0.",
    ]);
    let ranked = idx.rank(
        "lambda_2 > 0",
        &EvidenceLedger::default(),
        QueryOptions::default(),
    );
    assert_eq!(ranked[0].occ_id, id(&idx, 0));
    assert!(ranked.iter().any(|c| c.occ_id == id(&idx, 1)));
    assert!(ranked[0].score > ranked[1].score);
    let aliases = idx.rank(
        r"\lambda_{2}",
        &EvidenceLedger::default(),
        QueryOptions::default(),
    );
    assert_eq!(aliases[0].score, aliases[1].score);
    assert!(aliases[..2].iter().all(|c| c.occ_id != id(&idx, 2)));
    assert_eq!(rel(r"\lambda_{2}>0"), rel("λ₂ > 0"));
}

#[test]
fn witness_without_a_pack_returns_ledger_state() {
    let dir = Temp::new();
    let path = dir.0.join("standalone.jsonl");
    let out = cli(&[
        "research-witness",
        path.to_str().unwrap(),
        "--occ",
        "42",
        "--outcome",
        "env_fail",
    ]);
    let ledger = EvidenceLedger::open(&path).unwrap();
    let state = ledger.state(&ClaimRevision::new(vec![42], ""));
    assert!(state.retryable);
    assert_eq!(parse_json(&out).unwrap().get("state"), Some(&state.json()));
}

#[test]
fn joint_witness_cli_hex_and_mcp_id_arrays_are_atomic() {
    let dir = Temp::new();
    let path = dir.0.join("evidence.bpack");
    let idx = index(&["Compactness follows. Continuity follows."]);
    idx.save(&path, "library", &O200kTokenizer::new()).unwrap();
    let ids = idx.dense_ids();
    let ledger_path = path.with_extension("jsonl");
    cli(&[
        "research-witness",
        ledger_path.to_str().unwrap(),
        "--occ",
        &format!("0x{:x}, 0X{:X},{}", ids[1], ids[0], ids[0]),
        "--outcome",
        "inconclusive",
    ]);
    let call = |input: &str| {
        format!(
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"babelea_research_record_witness","arguments":{{{input},"outcome":"inconclusive"}}}}}}"#
        )
    };
    let results = rpc(
        path.to_str().unwrap(),
        true,
        &[
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#.into(),
            call(&format!(r#""occ_ids":["{}",{}]"#, ids[1], ids[0])),
            call(r#""occ_ids":[]"#),
            call(&format!(r#""occ_ids":["{}","bad"]"#, ids[0])),
            call(&format!(r#""occ_ids":["{}","0"]"#, ids[0])),
            call(&format!(
                r#""occ_ids":["{}"],"occ_id":"{}""#,
                ids[0], ids[1]
            )),
        ],
    );
    let schema = results[0]
        .get("tools")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .find(|tool| tool.get("name").unwrap().as_str() == Some("babelea_research_record_witness"))
        .unwrap()
        .get("inputSchema")
        .unwrap();
    assert!(schema.get("properties").unwrap().get("occ_ids").is_some());
    assert!(!schema
        .get("required")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .any(|k| k.as_str() == Some("occ_id")));
    for (i, r) in results.iter().enumerate().skip(1) {
        assert_eq!(r.get("isError").unwrap().as_bool(), Some(i != 1), "{r:?}");
    }
    let ledger = EvidenceLedger::open(&ledger_path).unwrap();
    assert_eq!(ledger.epoch(), 2);
    assert!(ledger.events().iter().all(|e| e.revision.occ_ids == ids));
    assert!(idx
        .query(
            "continuity",
            &ledger,
            QueryOptions {
                mode: ResearchMode::Proof,
                ..Default::default()
            },
            &NaiveTokenizer
        )
        .is_empty());
}

#[test]
fn protected_sketch_has_a_stable_little_endian_wire_vector() {
    // Independent SHA-256 vector for protected-v1, Claim, no guard,
    // symbols ["<"], names ["x","2"], one positive (x, Lt, 2).
    let idx = index(&["# Introduction\nx<2.", "# Experiments\nx<2."]);
    for oid in idx.dense_ids() {
        assert_eq!(
            &idx.cold.sketches[&oid][..8],
            &[195, 101, 61, 26, 16, 89, 203, 117]
        );
    }
}

#[test]
fn bare_math_variables_survive_english_stopword_filtering() {
    let idx = index(&[
        r"Eigenvalue estimates for $a \geq 2$.",
        r"Index constraint $3 \le i$.",
        "I found a useful theorem.",
    ]);
    for (q, expected) in [("a > 0", "Eigenvalue"), ("i<9", "Index constraint")] {
        let out = query(&idx, q);
        assert!(out.contains(expected), "{q}: {out}");
        assert!(!out.contains("useful theorem"));
    }
}

#[test]
fn packless_task_receipts_match_mcp_and_gate_is_read_only() {
    use babelea::{overlay::OverlayEngine, serve::sigma_rpc::handle_sigma_rpc_method};
    let dir = Temp::new();
    let path = dir.0.join("work.jsonl");
    let ledger = path.to_str().unwrap();
    let artifact = dir.0.join("案.txt");
    fs::write(&artifact, "実装".repeat(15000)).unwrap();
    let file = artifact.to_str().unwrap();
    let subject =
        babelea::crypto::hex_encode_32(&babelea::crypto::hash256(&fs::read(&artifact).unwrap()));
    let writer = "alpha:writer:proposer";
    let proposal = parse_json(&cli(&[
        "research-witness",
        ledger,
        "--task",
        "  配布  ",
        "--action",
        "propose",
        "--require-review",
        "--subject-file",
        file,
        "--actor",
        writer,
    ]))
    .unwrap();
    let pack = dir.0.join("plain.bpack");
    let mut engine =
        OverlayEngine::open_or_create_with_wal(&pack, None, None, &NaiveTokenizer).unwrap();
    engine.bind_research_actor(writer.parse().unwrap());
    let record = |engine: &mut OverlayEngine, fields: &str| {
        handle_sigma_rpc_method(
            engine,
            &NaiveTokenizer,
            "babelea_research_record_witness",
            &parse_json(&format!(
                r#"{{"ledger_path":"rpc.jsonl","task":"配布",{fields}}}"#
            ))
            .unwrap(),
        )
    };
    let rpc_event = record(
        &mut engine,
        &format!(r#""action":"propose","require_review":true,"subject_sha256":"{subject}""#),
    )
    .unwrap();
    assert_eq!(rpc_event.get("sha256"), proposal.get("sha256"));
    assert_eq!(rpc_event.get("state"), proposal.get("state"));
    assert!(record(
        &mut engine,
        r#""occ_id":"1","action":"withdraw","proposal":"1""#
    )
    .is_err());
    let plan = "02".repeat(32);
    let check = |digest: &str, outcome: &str| {
        parse_json(&cli(&[
            "research-check",
            ledger,
            "--task",
            "配布",
            "--proposal",
            "1",
            "--subject-file",
            file,
            "--plan-sha256",
            digest,
            "--artifact-file",
            file,
            "--outcome",
            outcome,
        ]))
        .unwrap()
    };
    let pass = check(&plan, "formal_pass");
    let state = pass.get("state").unwrap();
    assert_eq!(state.get("formal"), Some(&JsonVal::Bool(true)));
    assert_eq!(state.get("proof_eligible"), Some(&JsonVal::Bool(false)));
    let gate = |digest: &str, ok: bool, reason: &str| {
        let before = fs::read(&path).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_babelea"))
            .args([
                "research-check",
                ledger,
                "--gate",
                "--task",
                "配布",
                "--subject-file",
                file,
                "--plan-sha256",
                digest,
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(if ok { 0 } else { 1 }));
        let verdict = parse_json(&String::from_utf8(output.stdout).unwrap()).unwrap();
        assert_eq!(verdict.get("ok"), Some(&JsonVal::Bool(ok)));
        assert_eq!(verdict.get("reason").unwrap().as_str(), Some(reason));
        assert_eq!(fs::read(&path).unwrap(), before);
    };
    gate(&plan, false, "review_required");
    let accept = parse_json(&cli(&[
        "research-witness",
        ledger,
        "--task",
        "配布",
        "--actor",
        "beta:reader:auditor",
        "--action",
        "accept",
        "--proposal",
        "1",
        "--note",
        "仕様を確認",
    ]))
    .unwrap();
    assert_eq!(
        accept.get("state").unwrap().get("proof_eligible"),
        Some(&JsonVal::Bool(true))
    );
    engine.bind_research_actor("beta:reader:auditor".parse().unwrap());
    let rpc_accept = record(
        &mut engine,
        r#""action":"accept","proposal":"1","note":"仕様を確認""#,
    )
    .unwrap();
    assert_eq!(accept.get("event"), rpc_accept.get("event"));
    gate(&plan, true, "ok");
    let newer = "03".repeat(32);
    check(&newer, "reproduced");
    gate(&plan, false, "plan_mismatch");
    gate(&newer, true, "ok");
    fs::write(&artifact, "changed").unwrap();
    gate(&newer, false, "subject_mismatch");
    cli(&[
        "research-witness",
        ledger,
        "--task",
        "配布",
        "--actor",
        writer,
        "--action",
        "withdraw",
        "--proposal",
        "1",
        "--note",
        "superseded",
    ]);
    gate(&newer, false, "no_proposal");
    let original = fs::read_to_string(&path).unwrap();
    for field in ["仕様を確認", "superseded", r#""require_review":true"#] {
        fs::write(&path, original.replace(field, "altered")).unwrap();
        assert!(EvidenceLedger::open(&path).is_err());
    }
}

#[test]
fn legacy_v3_action_hashes_and_task_bounds() {
    let rev = ClaimRevision::task("old", Default::default()).unwrap();
    assert!(ClaimRevision::task(" ", Default::default()).is_err());
    assert!(ClaimRevision::task(&"あ".repeat(86), Default::default()).is_err());
    let writer = "alpha:writer:proposer";
    let mut ledger = EvidenceLedger::default();
    for (actor, action, expected) in [
        (
            writer,
            Action::Propose {
                require_review: false,
                subject_sha256: [1; 32],
                context_sha256: [1; 32],
                answers: Default::default(),
                note: String::new(),
            },
            "d3cd9142408ec343a72146966971a3306ad576c80c344d1096fffb4b3f2cecc7",
        ),
        (
            "beta:reader:auditor",
            Action::Accept { proposal: 1 },
            "de1efdf4c526328c2346f1abf81d6697a8d0d94693506330896af4afbf8b795d",
        ),
        (
            writer,
            Action::Withdraw { proposal: 1 },
            "76b425d4b1a76f51cc8cbd82c214ddc09576a0195ae0d2cd2e3426fb02948771",
        ),
    ] {
        let e = ledger
            .record_action(rev.clone(), actor.parse().unwrap(), action)
            .unwrap();
        assert_eq!(babelea::crypto::hex_encode_32(&e.sha256), expected);
    }
}

#[test]
fn repository_children_only_and_frontier_metadata() {
    use babelea::{code::SyncManifest, research::ingest};
    let dir = Temp::new();
    let root = dir.0.join(".t3/corpus");
    for name in [
        ".git",
        ".venv",
        "target",
        "node_modules",
        "__pycache__",
        "venv",
        "build",
        "dist",
        "vendor",
    ] {
        fs::create_dir_all(root.join(name)).unwrap();
        fs::write(root.join(name).join("paper.md"), "Hidden paper.").unwrap();
        fs::write(root.join(name).join("main.tex"), r"\begin{document}").unwrap();
    }
    fs::write(root.join(".draft.md"), "Draft.").unwrap();
    let text = format!("{}.", "あ".repeat(130));
    fs::write(root.join("build.md"), &text).unwrap();
    fs::write(
        root.join("target.tex"),
        "| Method | Metric |\n| --- | --- |\n| RhoFlux | precision |\n",
    )
    .unwrap();
    let (_, sync) = SyncManifest::default().diff_directory(&root).unwrap();
    assert_eq!(sync.files.keys().collect::<Vec<_>>(), ["build.md"]);
    let pack = dir.0.join("paper.bpack");
    let idx = ingest(&root, &pack, "paper", &NaiveTokenizer).unwrap();
    assert_eq!(idx.docs.len(), 2);
    let frontier = idx
        .view(&EvidenceLedger::default(), Default::default())
        .frontier(&parse_json("{}").unwrap())
        .unwrap();
    assert_eq!(frontier.get("unsupported"), Some(&JsonVal::Arr(vec![])));
    let actions = frontier.get("actions").unwrap().as_arr().unwrap();
    assert_eq!(actions.len(), 1);
    let action = &actions[0];
    assert_eq!(action.get("doc_id").unwrap().as_str(), Some("build.md"));
    assert_eq!(
        action.get("preview").unwrap().as_str(),
        Some("あ".repeat(120).as_str())
    );
    assert!(action.get("scope_path").unwrap().as_arr().is_some());
    assert_eq!(action.get("role").unwrap().as_str(), Some("Claim"));
    for name in ["target/paper.md", ".draft.md"] {
        let single = ingest(&root.join(name), &pack, "paper", &NaiveTokenizer).unwrap();
        assert_eq!(single.docs.len(), 1);
    }
}

#[test]
fn lean_project_triage_and_context() {
    use babelea::research::{
        ingest,
        ir::{UNPROVED_HOLE as HOLE, UNTRUSTED_AXIOM as AX},
    };
    let dir = Temp::new();
    let source = dir.0.join("src");
    fs::create_dir(&source).unwrap();
    for name in ["Main", "Defs", "Adversarial", "Blind"] {
        let file = format!("{name}.lean");
        fs::copy(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/research/lean")
                .join(&file),
            source.join(&file),
        )
        .unwrap();
    }
    let path = dir.0.join("library.bpack");
    let build = || {
        ingest(&source, &path, "lean", &NaiveTokenizer).unwrap();
        ResearchIndex::open(&path).unwrap()
    };
    let idx = build();
    assert_eq!(idx.dense_ids().len(), 34);
    let mut transit = 0;
    for d in &idx.docs {
        assert_eq!(d.extractor_id, "research-lean/1");
        for o in &d.occurrences {
            let raw = d.raw(o);
            let name = raw.split_whitespace().nth(1).unwrap();
            let expected = match name {
                "lem_sorry" | "missing" | "escaped" | "washed" | "transit" | "fullyQualified"
                | "hole" | "use" | "unicode" | "project" | "interpolated" => HOLE,
                "magic" | "sealed" | "compiled" | "external" | "stub" | "collatz" | "hidden"
                | "implicitUse" => AX,
                ":" => PROOF_LOCAL,
                _ => 0,
            };
            assert_eq!(o.uncertainty_flags, expected, "{raw}");
            assert!(!raw.contains("9876") && !raw.contains(":=") && !raw.contains("where"));
            match name {
                "delta" => assert_eq!(o.scope_path, ["Lab", "Bounds"]),
                "shadow" => assert!(idx.dependencies(o.occ_id).is_empty()),
                ":" => assert!(o.is_local() && idx.closure(o.occ_id).is_none()),
                "transit" => {
                    transit = o.occ_id;
                    assert_eq!(idx.closure(transit).unwrap().len(), 3)
                }
                "magic" | "hidden" | "sealed" => assert_eq!(o.role, StandingAssumption),
                "Sized" | "Point" | "Shade" | "UnitAlias" => assert_eq!(o.role, Definition),
                _ => (),
            }
        }
    }
    let rev = ClaimRevision::new(vec![transit], "");
    let defs = source.join("Defs.lean");
    let fixed = fs::read_to_string(&defs)
        .unwrap()
        .replace("by sorry", "by trivial");
    fs::write(&defs, &fixed).unwrap();
    let repaired = build();
    assert_eq!(repaired.lookup(transit).unwrap().1.uncertainty_flags, 0);
    assert_ne!(idx.context_sha256(&rev), repaired.context_sha256(&rev));
    fs::write(&defs, fixed.replace("by trivial", "by exact True.intro")).unwrap();
    assert_ne!(build().context_sha256(&rev), repaired.context_sha256(&rev));
    let fixture = r#"axiom magic : Nat
axiom x : Nat
axiom inst : Nat
def bound (magic : Nat) {x : Nat} [inst : C] := magic + x
def splice := m!"{sorry}"
def hole := s!"{sorry}"
def safe := s!"sorry {{admit}}"
"#;
    let d = doc("src/X.lean", fixture);
    assert_eq!(d, doc(r"src\X.lean", fixture));
    assert!(d.edges.is_empty());
    assert_eq!(
        d.occurrences
            .iter()
            .map(|o| o.uncertainty_flags)
            .collect::<Vec<_>>(),
        [AX, AX, AX, 0, HOLE, HOLE, 0]
    );
    for broken in ["/-", "def x := \"", "namespace A\nend B"] {
        assert!(ResearchDocIR::parse("x.lean", broken).is_err())
    }
}

#[test]
fn lean_kernel_fixture_when_available() {
    if !Command::new("lean")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        return;
    }
    let dir = Temp::new();
    let run = |args: &[&str]| {
        let out = Command::new("lean")
            .current_dir("tests/research/lean")
            .env("LEAN_PATH", &dir.0)
            .args(args)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            out.status.success(),
            "{text} {}",
            String::from_utf8_lossy(&out.stderr)
        );
        text
    };
    run(&[
        "-o",
        dir.0.join("Defs.olean").to_str().unwrap(),
        "Defs.lean",
    ]);
    let main = run(&["Main.lean"]);
    assert!(main.contains("Lab.magic") && main.contains("sorryAx"));
    let blind = run(&["Blind.lean"]);
    assert!(blind.contains("sorryAx") && blind.contains("shadow"));
}

#[test]
fn vacuous_premises_block_formal_pass_across_surfaces() {
    use babelea::{overlay::OverlayEngine, serve::sigma_rpc::handle_sigma_rpc_method};
    let dir = Temp::new();
    let path = dir.0.join("guards.bpack");
    let idx =
        index(&["Assume $p ≤ 14.5$.\nAssume $y = 3$.\nAssume $p ≥ 15$.\nTheorem: Bound holds."]);
    let root = id(&idx, 0);
    let rev = ClaimRevision::new(vec![root], "");
    let mut ledger = EvidenceLedger::default();
    check(&idx, &mut ledger, rev.clone(), CheckOutcome::FormalPass);
    assert!(ledger.state(&rev).proof_eligible());
    let view = idx.view(&ledger, Default::default());
    assert!(!view.proof_eligible(root));
    let inspect = view.inspect_claim(root).unwrap();
    assert_eq!(inspect.get("vacuous"), Some(&JsonVal::Bool(true)));
    let core = inspect.get("vacuous_core").unwrap().as_arr().unwrap();
    assert_eq!(core.len(), 2);
    for o in idx.docs[0].occurrences.iter().step_by(2) {
        assert!(core.contains(&JsonVal::Str(o.occ_id.to_string())))
    }
    let empty = parse_json("{}").unwrap();
    let frontier = view.frontier(&empty).unwrap();
    assert_eq!(
        frontier.get("vacuous").unwrap().as_arr().unwrap(),
        &[JsonVal::Str(root.to_string())]
    );
    assert!(frontier
        .get("actions")
        .unwrap()
        .as_arr()
        .unwrap()
        .is_empty());
    idx.save(&path, "guards", &NaiveTokenizer).unwrap();
    let log = path.with_extension("jsonl");
    let bytes = ledger
        .events()
        .iter()
        .map(|e| format!("{}\n", e.json().to_json_string()))
        .collect::<String>();
    fs::write(&log, bytes).unwrap();
    let gate = Command::new(env!("CARGO_BIN_EXE_babelea"))
        .args([
            "research-check",
            log.to_str().unwrap(),
            "--gate",
            "--occ",
            &root.to_string(),
        ])
        .output()
        .unwrap();
    assert_eq!(gate.status.code(), Some(1), "{gate:?}");
    let verdict = parse_json(&String::from_utf8(gate.stdout).unwrap()).unwrap();
    assert_eq!(
        verdict.get("reason").unwrap().as_str(),
        Some("vacuous_premises")
    );
    assert_eq!(verdict.get("ok"), Some(&JsonVal::Bool(false)));
    let mut engine = OverlayEngine::open(&path, None).unwrap();
    let params = parse_json(&format!(r#"{{"occ_id":"{root}"}}"#)).unwrap();
    for (method, args, expected) in [
        ("inspect_claim", &params, &inspect),
        ("frontier", &empty, &frontier),
    ] {
        let got = handle_sigma_rpc_method(
            &mut engine,
            &NaiveTokenizer,
            &format!("babelea_research_{method}"),
            args,
        )
        .unwrap();
        assert_eq!(&got, expected);
    }
    engine
        .tombstone_fact(idx.docs[0].occurrences[0].occ_id)
        .unwrap();
    let got = handle_sigma_rpc_method(
        &mut engine,
        &NaiveTokenizer,
        "babelea_research_inspect_claim",
        &params,
    )
    .unwrap();
    assert_eq!(got.get("vacuous"), Some(&JsonVal::Bool(false)));
}

#[test]
fn guard_abstention_and_typed_cases() {
    for (source, expected) in [
        ("Assume z = 8. z = 9.", false),
        ("Assume x = 1. Assume x ≠ 1. Result.", true),
        ("Assume x > 0. Assume x < 0.000000000001. Result.", false),
        (
            "Assume x = 1. Assume x = 2. Assume something unknown. Result.",
            false,
        ),
        (
            "Assume @gpu/precision/fp16. Case @gpu/precision/fp32. Result.",
            true,
        ),
        (
            "Assume @gpu/regime/fp16. Case @gpu/precision/fp32. Result.",
            false,
        ),
        ("Assume p = 1.\n# Nested\nAssume p = 2. Result.", true),
    ] {
        let idx = index(&[source]);
        let ledger = EvidenceLedger::default();
        let view = idx.view(&ledger, Default::default());
        let info = view.inspect_claim(id(&idx, 0)).unwrap();
        assert_eq!(
            info.get("vacuous"),
            Some(&JsonVal::Bool(expected)),
            "{source} {info:?}"
        );
        assert_eq!(
            info.get("vacuous_core")
                .unwrap()
                .as_arr()
                .unwrap()
                .is_empty(),
            !expected
        );
    }
}

#[test]
fn premise_limits_and_hypothetical_edges_abstain_safely() {
    use babelea::research::ir::DependencyEdge;
    let ledger = EvidenceLedger::default();
    let mut paper = doc("guards.md", "Assume x = 1. Assume x = 2. Result.");
    let ids = paper
        .occurrences
        .iter()
        .map(|o| o.occ_id)
        .collect::<Vec<_>>();
    paper.edges.retain(|e| e.to_occ != ids[1]);
    let i = ResearchIndex::build(vec![paper]).unwrap();
    let view = i.view(&ledger, Default::default());
    assert!(!view.vacuous(ids[2]));
    let extra = parse_json(&format!(
        r#"{{"requires":[{{"claim":"{}","premise":"{}"}}]}}"#,
        ids[2], ids[1]
    ))
    .unwrap();
    assert_eq!(
        view.frontier(&extra)
            .unwrap()
            .get("vacuous")
            .unwrap()
            .as_arr()
            .unwrap(),
        &[JsonVal::Str(ids[2].to_string())]
    );
    assert!(!view.vacuous(ids[2]));
    for (n, guards, expected) in [(512, 128, true), (512, 129, false), (513, 128, false)] {
        let mut d = doc(
            "limit.md",
            &format!(
                "Assume x = 1. Assume x = 2. {}{}",
                "Assume y = 3. ".repeat(guards - 2),
                "Step. ".repeat(n - guards)
            ),
        );
        assert_eq!(d.occurrences.len(), n);
        d.edges = d
            .occurrences
            .windows(2)
            .map(|w| DependencyEdge {
                from_occ: w[1].occ_id,
                to_occ: w[0].occ_id,
                kind: DependencyKind::Requires,
            })
            .collect();
        let root = d.occurrences.last().unwrap().occ_id;
        let idx = ResearchIndex::build(vec![d]).unwrap();
        assert_eq!(
            idx.view(&ledger, Default::default()).vacuous(root),
            expected
        );
    }
}

#[test]
fn labeled_guards_and_hypothesis_chains() {
    use babelea::research::ir::DependencyEdge;
    let ledger = EvidenceLedger::default();
    let mut d = doc(
        "chain.tex",
        r"\begin{assumption}\label{ass:p_upper}
Assume $p \le 14.5$.
\end{assumption}
\section{Derived}
\begin{assumption}
Assume $y = 10$.
\end{assumption}
\begin{case}
Assume $p > 15$\label{case:lower}.
Result.
\end{case}",
    );
    assert_eq!(d.occurrences.len(), 4, "{d:?}");
    assert_eq!(d.occurrences[2].role, CaseClause);
    let ids = d.occurrences.iter().map(|o| o.occ_id).collect::<Vec<_>>();
    let edge = |a: usize, b: usize| DependencyEdge {
        from_occ: ids[a],
        to_occ: ids[b],
        kind: if b == 1 {
            DependencyKind::CaseOf
        } else {
            DependencyKind::Requires
        },
    };
    for (edges, expected) in [
        (vec![edge(3, 2), edge(2, 1), edge(1, 0)], true),
        (vec![edge(3, 2), edge(3, 0)], false),
    ] {
        d.edges = edges;
        let idx = ResearchIndex::build(vec![d.clone()]).unwrap();
        let view = idx.view(&ledger, Default::default());
        assert_eq!(view.vacuous(ids[3]), expected, "{d:?}");
        let request = parse_json(&format!(r#"{{"roots":["{}","{}"]}}"#, ids[0], ids[2])).unwrap();
        let result = view.compose(&request).unwrap();
        assert!(
            result
                .get("unsupported")
                .unwrap()
                .as_arr()
                .unwrap()
                .is_empty(),
            "{result:?}"
        );
    }
}

#[test]
fn lean_structural_commands_and_chars() {
    let d = doc(
        "Commands.lean",
        r#"noncomputable section
namespace N
mutual
def quote_char : Char := '"'
def chars' := ['a', '\n', '\\', '日']
end
universe u
end N
set_option pp.all true
end
notation "foo" => True
@[implemented_by foo]
instance : Inhabited Nat := ⟨0⟩
theorem clean : True := by trivial
theorem hole : True := by
  set_option pp.all true in
    sorry"#,
    );
    assert_eq!(d.occurrences.len(), 4);
    assert_ne!(
        d.occurrences[3].uncertainty_flags & babelea::research::ir::UNPROVED_HOLE,
        0
    );
    assert_eq!(d.occurrences[0].scope_path, ["_", "N", "_"]);
    assert!(d.occurrences[2].scope_path.is_empty());
    assert_eq!(d.occurrences[2].uncertainty_flags, 0);
}

#[test]
fn ambiguous_hypothesis_bindings_survive_intermediate_guards() {
    use babelea::research::ir::DependencyEdge;
    let mut d = doc(
        "diamond.md",
        "Assume x = 1. Assume x = 2. Assume y = 3. Assume z = 4. Assume x = 5. Result.",
    );
    let ids = d.occurrences.iter().map(|o| o.occ_id).collect::<Vec<_>>();
    d.edges = [(5, 4), (4, 3), (3, 2), (2, 0), (2, 1)]
        .into_iter()
        .map(|(a, b)| DependencyEdge {
            from_occ: ids[a],
            to_occ: ids[b],
            kind: DependencyKind::Requires,
        })
        .collect();
    let idx = ResearchIndex::build(vec![d]).unwrap();
    assert!(!idx
        .view(&EvidenceLedger::default(), Default::default())
        .vacuous(ids[5]));
}

#[test]
fn audited_reproduction_gate_checks_the_entire_graph() {
    use babelea::research::ir::{DependencyEdge, MACRO_UNEXPANDED, UNPROVED_HOLE, UNTRUSTED_AXIOM};
    let mut graph = doc("graph", "Lemma: First. Theorem: Second. Theorem: Last.");
    let ids: Vec<_> = graph.occurrences.iter().map(|o| o.occ_id).collect();
    assert_eq!(ids.len(), 3);
    graph.edges = ids
        .windows(2)
        .map(|pair| DependencyEdge {
            from_occ: pair[1],
            to_occ: pair[0],
            kind: DependencyKind::Requires,
        })
        .collect();
    let root = ClaimRevision::new(vec![ids[2]], "");
    let leaf = ClaimRevision::new(vec![ids[0]], "");
    let audited = |idx: &ResearchIndex| {
        let mut ledger = EvidenceLedger::default();
        let proposal = propose(idx, &mut ledger, &root);
        ledger
            .record_action(
                root.clone(),
                "beta:reader:auditor".parse().unwrap(),
                Action::Accept { proposal },
            )
            .unwrap();
        check(idx, &mut ledger, root.clone(), CheckOutcome::Reproduced);
        check(
            idx,
            &mut ledger,
            ClaimRevision::new(vec![ids[1]], ""),
            CheckOutcome::FormalPass,
        );
        ledger
    };
    let idx = ResearchIndex::build(vec![graph.clone()]).unwrap();
    let mut ledger = audited(&idx);
    let dir = Temp::new();
    let pack = dir.0.join("graph.bpack");
    idx.save(&pack, "graph", &NaiveTokenizer).unwrap();
    let cli = |ledger: &EvidenceLedger, reason: &str| {
        let log = pack.with_extension("jsonl");
        let lines = ledger
            .events()
            .iter()
            .map(|e| format!("{}\n", e.json().to_json_string()))
            .collect::<String>();
        fs::write(&log, &lines).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_babelea"))
            .arg("research-check")
            .arg(&log)
            .arg("--pack")
            .arg(&pack)
            .args(["--occ", &ids[2].to_string(), "--gate"])
            .output()
            .unwrap();
        let verdict = parse_json(&String::from_utf8_lossy(&out.stdout)).unwrap();
        assert_eq!(
            out.status.code(),
            Some(i32::from(reason != "ok")),
            "{out:?}"
        );
        assert_eq!(verdict.get("ok"), Some(&JsonVal::Bool(reason == "ok")));
        assert_eq!(verdict.get("reason").unwrap().as_str(), Some(reason));
        assert_eq!(fs::read_to_string(&log).unwrap(), lines);
    };
    cli(&ledger, "unsupported_prerequisites");
    let mut challenged = audited(&idx);
    let proposal = challenged
        .record_action(
            leaf.clone(),
            "astra:writer:proposer".parse().unwrap(),
            Action::Propose {
                require_review: true,
                context_sha256: idx.context_sha256(&leaf).unwrap(),
                subject_sha256: [1; 32],
                answers: Default::default(),
                note: String::new(),
            },
        )
        .unwrap()
        .epoch;
    check(
        &idx,
        &mut challenged,
        leaf.clone(),
        CheckOutcome::FormalPass,
    );
    cli(&challenged, "unsupported_prerequisites");
    challenged
        .record_action(
            leaf.clone(),
            "beta:reader:auditor".parse().unwrap(),
            Action::Challenge {
                proposal,
                objection: "Missing premise".into(),
            },
        )
        .unwrap();
    cli(&challenged, "unsupported_prerequisites");
    check(&idx, &mut ledger, leaf.clone(), CheckOutcome::FormalPass);
    cli(&ledger, "ok");
    assert!(!idx.view(&ledger, Default::default()).proof_eligible(ids[2]));
    let mut tomb = babelea::bpack::Tombstone::new(3);
    tomb.mark_dead(idx.dense_ids().iter().position(|&n| n == ids[0]).unwrap() as u32);
    tomb.save_to_path(&pack.with_extension("btomb")).unwrap();
    cli(&ledger, "tombstoned");
    fs::remove_file(pack.with_extension("btomb")).unwrap();
    check(&idx, &mut ledger, leaf.clone(), CheckOutcome::Refuted);
    cli(&ledger, "unsupported_prerequisites");

    for flag in [
        UNRESOLVED_REF,
        MACRO_UNEXPANDED,
        UNPROVED_HOLE,
        UNTRUSTED_AXIOM,
        PROOF_LOCAL,
    ] {
        for pos in [0, 2] {
            let mut uncertain = graph.clone();
            uncertain.occurrences[pos].uncertainty_flags |= flag;
            let index = ResearchIndex::build(vec![uncertain]).unwrap();
            let verdict = index
                .view(&ledger, Default::default())
                .gate(&root, None, None, None);
            assert_eq!(
                verdict.get("reason").unwrap().as_str(),
                Some("uncertain_occurrence")
            );
        }
    }
    graph.occurrences[0].uncertainty_flags |= UNPROVED_HOLE;
    let idx = ResearchIndex::build(vec![graph]).unwrap();
    idx.save(&pack, "graph", &NaiveTokenizer).unwrap();
    let mut ledger = audited(&idx);
    check(&idx, &mut ledger, leaf, CheckOutcome::FormalPass);
    cli(&ledger, "uncertain_occurrence");
}

#[test]
fn expected_head_rejects_rollback_without_modifying_the_ledger() {
    let dir = Temp::new();
    let path = dir.0.join("work.jsonl");
    let ledger = path.to_str().unwrap();
    let subject = "12".repeat(32);
    let propose = [
        "research-witness",
        ledger,
        "--task",
        "audit",
        "--action",
        "propose",
        "--actor",
        "alpha:writer:proposer",
        "--subject-sha256",
        &subject,
    ];
    let check = [
        "research-check",
        ledger,
        "--task",
        "audit",
        "--proposal",
        "1",
        "--subject-sha256",
        &subject,
        "--plan-sha256",
        &subject,
        "--result-sha256",
        &subject,
        "--outcome",
        "formal_pass",
    ];
    let gate = ["research-check", ledger, "--task", "audit", "--gate"];
    let run = |args: &[&str], head: &str| {
        Command::new(env!("CARGO_BIN_EXE_babelea"))
            .args(args)
            .args(["--expected-head", head])
            .output()
            .unwrap()
    };
    let head = || babelea::crypto::hex_encode_32(&EvidenceLedger::open(&path).unwrap().head());
    assert!(run(&propose, &"0".repeat(64)).status.success());
    let prefix = fs::read(&path).unwrap();
    assert!(run(&check, &head()).status.success());
    let committed = head();
    fs::write(&path, &prefix).unwrap();
    for args in [&propose[..], &check, &gate] {
        for (expected, reason) in [
            (committed.as_str(), "stale ledger snapshot"),
            ("zz", "invalid --expected-head"),
        ] {
            let out = run(args, expected);
            assert!(!out.status.success());
            assert!(
                String::from_utf8_lossy(&out.stderr).contains(reason),
                "{out:?}"
            );
            assert_eq!(fs::read(&path).unwrap(), prefix);
        }
    }
}

#[test]
fn import_reports_input_size_before_reading_or_writing() {
    let temp = Temp::new();
    let input = temp.0.join("big.md");
    let output = temp.0.join("out.bpack");
    fs::File::create(&input)
        .unwrap()
        .set_len(67_108_865)
        .unwrap();
    let err = babelea::research::ingest(&input, &output, "research", &NaiveTokenizer).unwrap_err();
    assert_eq!(
        err,
        "research import limit exceeded: input_bytes observed=67108865 max=67108864 doc_id=big.md"
    );
    assert!(!output.exists());
}

#[test]
fn oversized_related_lead_keeps_a_costed_warning_and_the_claim_closure() {
    let idx = index(&[
        "Assume coercivity. The optimal sparse estimator uses DeltaPivot.",
        "DeltaPivot stopped early.",
    ]);
    let mut ledger = EvidenceLedger::default();
    let lead = id(&idx, 1);
    ledger
        .record(
            ClaimRevision::new(vec![lead], ""),
            Outcome::CounterexampleFound,
            Witness {
                note: "boundary witness ".repeat(100),
                ..Default::default()
            },
        )
        .unwrap();
    let tok = O200kTokenizer::new();
    let run = |budget_tokens| {
        idx.query(
            "optimal sparse",
            &ledger,
            QueryOptions {
                budget_tokens,
                top_k: 1,
                ..Default::default()
            },
            &tok,
        )
    };
    let full = run(512);
    assert!(full.contains("boundary witness"), "{full}");
    assert_eq!(run(tok.encode_text(&full).len()), full);
    for budget in [64, 96, 128] {
        let out = run(budget);
        for required in [
            "Assume coercivity",
            "optimal sparse",
            &format!("[Related lead occ={lead}]"),
            "refuted",
            "omitted for budget",
        ] {
            assert!(out.contains(required), "{budget}: {out}");
        }
        assert!(tok.encode_text(&out).len() <= budget);
        assert!(!out.contains("boundary witness"));
    }
    assert!(run(12).is_empty());
}

#[test]
fn scoped_queries_ignore_sibling_notes_and_keep_global_refutations() {
    let idx = index(&["The sparse estimator has spectral stability."]);
    let mut ledger = EvidenceLedger::default();
    let occ = id(&idx, 0);
    let rev = ClaimRevision::new(vec![occ], "run.dtype=fp32");
    check(&idx, &mut ledger, rev.clone(), CheckOutcome::FormalPass);
    let query = |ledger: &EvidenceLedger, mode| {
        idx.view(ledger, rev.scope.clone()).query(
            "spectral stability",
            QueryOptions {
                mode,
                budget_tokens: 180,
                top_k: 1,
            },
            &NaiveTokenizer,
        )
    };
    let proof = query(&ledger, ResearchMode::Proof);
    assert!(
        proof.contains("Premise") && proof.contains("fp32"),
        "{proof}"
    );
    ledger
        .record(
            ClaimRevision::new(vec![occ], "run.dtype=fp16"),
            Outcome::Inconclusive,
            Witness {
                note: "sibling observation ".repeat(160),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(query(&ledger, ResearchMode::Proof), proof);
    for mode in [
        ResearchMode::Explore,
        ResearchMode::MlExperiment,
        ResearchMode::Counterexample,
    ] {
        let out = query(&ledger, mode);
        assert!(out.contains("fp32") && !out.contains("fp16"), "{out}");
    }
    check(
        &idx,
        &mut ledger,
        ClaimRevision::new(vec![occ], ""),
        CheckOutcome::Refuted,
    );
    assert!(query(&ledger, ResearchMode::Proof).is_empty());
    let out = query(&ledger, ResearchMode::Explore);
    assert!(
        out.contains("Check(Refuted)") && out.contains("refuted"),
        "{out}"
    );
}

#[test]
fn sibling_history_does_not_restore_suppressed_duplicates() {
    let body = "The stochastic estimator attains a uniform risk bound over all finite datasets with a deterministic initialization and a fixed learning rate.";
    let idx = index(&[body, body]);
    let mut ledger = EvidenceLedger::default();
    let opts = QueryOptions::default();
    let ranked = idx.rank("uniform risk", &ledger, opts);
    assert_eq!(ranked[1].family_rank, 2);
    let duplicate = ranked[1].occ_id;
    let query = |ledger: &EvidenceLedger| {
        let scope = ClaimRevision::new(vec![duplicate], "run.dtype=fp32").scope;
        idx.view(ledger, scope)
            .query("uniform risk", opts, &NaiveTokenizer)
    };
    let before = query(&ledger);
    assert!(!before.is_empty());
    ledger
        .record(
            ClaimRevision::new(vec![duplicate], "run.dtype=fp16"),
            Outcome::Inconclusive,
            Witness::default(),
        )
        .unwrap();
    assert_eq!(query(&ledger), before);
}
