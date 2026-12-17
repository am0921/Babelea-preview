//! Exercise the local barrier and retrieval through the same JSON contracts used by workers.
use babelea::{
    bpack::{write_bpack, BuildOptions},
    crypto::{hash256, hex_encode_32},
    index::Index,
    ingest::{ingest_raw_facts, RawFact},
    overlay::OverlayEngine,
    serve::{handle_rpc_line, obj, parse_json, JsonVal as J},
    store::Store,
    swarm::{execute, Hints},
    tokenizer::Tokenizer,
};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "babelea-swarm-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn path(&self) -> PathBuf {
        self.0.join("run.bswarm")
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn s(v: &str) -> J {
    J::Str(v.into())
}
fn hex(c: &str) -> J {
    J::Str(c.repeat(64))
}
fn list(v: &J, k: &str) -> Vec<J> {
    v.get(k).unwrap().as_arr().unwrap().to_vec()
}
fn text<'a>(v: &'a J, k: &str) -> &'a str {
    v.get(k).unwrap().as_str().unwrap()
}
fn num(v: &J, k: &str) -> u64 {
    v.get(k).unwrap().as_u64().unwrap()
}
fn with(mut v: J, k: &str, x: J) -> J {
    let J::Obj(ref mut fields) = v else { panic!() };
    fields.insert(k.into(), x);
    v
}
fn task(name: &str, approach: &str, basin: &str, gain: u64) -> J {
    obj(vec![
        ("task", s(name)),
        ("approach", s(approach)),
        ("basin", s(basin)),
        ("gain", J::UInt(gain)),
        ("subject_sha256", hex("1")),
        ("plan_sha256", hex("2")),
    ])
}
fn parent(t: &str, a: &str) -> J {
    obj(vec![("task", s(t)), ("approach", s(a))])
}
fn child(t: &str, p: &str, b: &str) -> J {
    with(task(t, "a", b, 2), "parents", J::Arr(vec![parent(p, "a")]))
}
fn plan(g: u64, n: usize, tasks: Vec<J>) -> J {
    obj(vec![
        ("op", s("plan")),
        ("run", s("trap")),
        ("scope", J::Arr(vec![])),
        ("context_sha256", hex("f")),
        ("expected_generation", J::UInt(g)),
        (
            "workers",
            J::Arr((0..n).rev().map(|i| s(&format!("w{i:02}"))).collect()),
        ),
        ("tasks", J::Arr(tasks)),
    ])
}
fn report(a: &J, outcome: &str) -> J {
    obj(vec![
        ("op", s("report")),
        ("worker", s(text(a, "worker"))),
        ("ticket", s(text(a, "ticket"))),
        ("outcome", s(outcome)),
        ("reason", s("no_gain")),
        ("artifact_sha256", hex("a")),
    ])
}
fn seal(g: u64, w: u64, accept: &[J], abandon: &[J]) -> J {
    let tickets = |rows: &[J]| J::Arr(rows.iter().map(|a| s(text(a, "ticket"))).collect());
    obj(vec![
        ("op", s("seal")),
        ("wave", J::UInt(w)),
        ("expected_generation", J::UInt(g)),
        ("accept", tickets(accept)),
        ("abandon", tickets(abandon)),
    ])
}
fn get() -> J {
    obj(vec![("op", s("get"))])
}

#[test]
fn trap_diversifies_unlocks_and_finishes() {
    let tmp = Temp::new();
    let path = tmp.path();
    let mut tasks: Vec<_> = (0..24)
        .map(|i| task(&format!("plateau-{i:02}"), "a", "flat", 24))
        .collect();
    for b in ["blue", "green", "red"] {
        let probe = format!("probe-{b}");
        tasks.push(task(&probe, "a", b, 2));
        for i in 1..=3 {
            tasks.push(child(&format!("child-{b}-{i}"), &probe, b));
        }
    }
    let first = execute(&path, &plan(0, 4, tasks.clone())).unwrap();
    let rows = list(&first, "assignments");
    assert_eq!(rows.len(), 4);
    assert_eq!(text(&rows[0], "basin"), "flat");
    assert!(rows.iter().all(|r| num(r, "basin_occupancy") == 0));
    for a in &rows {
        if text(a, "basin") != "flat" {
            assert!(text(a, "task").starts_with("probe-"));
            assert_eq!(num(a, "score_num"), 6);
        }
        let outcome = match text(a, "basin") {
            "flat" => "ceiling",
            "green" => "progress",
            _ => "exhausted",
        };
        execute(&path, &report(a, outcome)).unwrap();
    }
    execute(&path, &seal(5, 1, &rows, &[])).unwrap();
    let next = execute(&path, &plan(6, 4, tasks.clone())).unwrap();
    assert_eq!(list(&next, "needs_alternative").len(), 8);
    let rows = list(&next, "assignments");
    assert_eq!(text(&rows[0], "task"), "probe-green");
    assert_eq!(num(&rows[0], "score_num"), 14);
    assert!(rows
        .iter()
        .all(|a| matches!(text(a, "basin"), "flat" | "green")));
    execute(&path, &report(&rows[0], "completed")).unwrap();
    execute(&path, &seal(8, 2, &rows[..1], &rows[1..])).unwrap();
    let third = execute(&path, &plan(9, 4, tasks)).unwrap();
    let assigned = list(&third, "assignments");
    assert!(assigned
        .iter()
        .any(|a| text(a, "task").starts_with("child-green")));
    assert!(assigned.iter().all(|a| text(a, "task") != "probe-green"));
    assert!(!list(&third, "needs_alternative").contains(&s("probe-green")));
}

#[test]
fn order_independent_reduction_and_retries() {
    let tmp = Temp::new();
    let tasks = vec![
        task("a", "a", "one", 3),
        task("b", "a", "one", 2),
        task("c", "a", "two", 1),
        task("d", "a", "two", 1),
    ];
    let mut results = vec![];
    for order in [[0, 1, 2, 3], [3, 2, 1, 0], [1, 3, 0, 2]] {
        let path = tmp.0.join(format!("{}.bswarm", order[0]));
        let first = execute(&path, &plan(0, 4, tasks.clone())).unwrap();
        let rows = list(&first, "assignments");
        assert_eq!(
            execute(&path, &plan(1, 4, tasks.iter().rev().cloned().collect())).unwrap(),
            first
        );
        for i in order {
            let a = &rows[i];
            let r = report(
                a,
                if text(a, "task") == "b" {
                    "progress"
                } else {
                    "ceiling"
                },
            );
            let applied = execute(&path, &r).unwrap();
            let retry = execute(&path, &r).unwrap();
            assert_eq!(retry.get("idempotent"), Some(&J::Bool(true)));
            assert_eq!(num(&applied, "generation"), num(&retry, "generation"));
            assert!(execute(&path, &report(a, "timeout")).is_err());
        }
        assert_eq!(num(&execute(&path, &get()).unwrap(), "pending_reports"), 4);
        execute(&path, &seal(5, 1, &rows, &[])).unwrap();
        let snapshot = fs::read(&path).unwrap();
        let second = execute(&path, &plan(6, 4, tasks.clone())).unwrap();
        for row in list(&second, "assignments") {
            assert_eq!(
                num(&row, "score_den"),
                match text(&row, "task") {
                    "a" => 2,
                    "b" => 1,
                    _ => 8,
                }
            );
        }
        results.push((snapshot, second));
    }
    assert!(results.windows(2).all(|w| w[0] == w[1]));
}

#[test]
fn locks_sibling_survival_transitive_cuts_and_fencing() {
    let tmp = Temp::new();
    let path = tmp.path();
    let locked = |id| {
        with(
            task(id, "a", "other", 7),
            "locks",
            J::Arr(vec![s("writer")]),
        )
    };
    let tasks = vec![
        task("root", "a", "b", 31),
        task("root", "b", "b", 0),
        child("child", "root", "b"),
        child("grandchild", "child", "b"),
        locked("x"),
        locked("y"),
    ];
    let first = execute(&path, &plan(0, 2, tasks.clone())).unwrap();
    let rows = list(&first, "assignments");
    assert_eq!(text(&rows[0], "approach"), "a");
    assert_eq!(text(&rows[0], "task"), "root");
    assert!(execute(
        &path,
        &with(report(&rows[0], "progress"), "worker", s("other"))
    )
    .is_err());
    assert!(execute(&path, &seal(1, 1, &rows, &[])).is_err());
    execute(&path, &report(&rows[0], "exhausted")).unwrap();
    for invalid in [
        seal(2, 2, &rows[..1], &rows[1..]),
        seal(2, 1, &rows[..1], &rows),
        seal(2, 1, &rows[..1], &[]),
        seal(2, 1, &[], &[rows[0].clone(), rows[0].clone()]),
    ] {
        assert!(execute(&path, &invalid).is_err());
    }
    execute(&path, &seal(2, 1, &rows[..1], &rows[1..])).unwrap();
    let second = execute(&path, &plan(3, 4, tasks)).unwrap();
    assert_eq!(
        list(&second, "needs_alternative"),
        [s("child"), s("grandchild")]
    );
    assert_eq!(list(&second, "idle_workers").len(), 2);
    let alive = list(&second, "assignments");
    let sibling = alive.iter().find(|a| text(a, "task") == "root").unwrap();
    assert_eq!(text(sibling, "approach"), "b");
    assert!(execute(&path, &report(&rows[1], "progress"))
        .unwrap_err()
        .contains("abandoned"));
    let get = execute(&path, &with(get(), "ticket", s(text(sibling, "ticket")))).unwrap();
    assert_eq!(
        list(&get, "avoid"),
        [s("[avoid approach=a reason=no_gain ref=aaaaaaaa]")]
    );
}

#[test]
fn invalid_manifests_previews_and_snapshot_tamper_fail_closed() {
    let tmp = Temp::new();
    let path = tmp.path();
    let t = task("a", "a", "b", u64::MAX);
    let tasks = vec![t.clone()];
    let valid = plan(0, 1, tasks.clone());
    for bad in [
        plan(0, 0, tasks.clone()),
        plan(0, 65, tasks.clone()),
        plan(1, 1, tasks.clone()),
        plan(0, 1, vec![child("a", "b", "b"), child("b", "a", "b")]),
        plan(0, 1, vec![child("a", "unknown", "b")]),
        plan(0, 1, vec![t.clone(), t.clone()]),
        plan(
            0,
            1,
            vec![with(t.clone(), "anchors", J::Arr(vec![J::Null; 17]))],
        ),
        plan(0, 1, vec![with(t.clone(), "plan_sha256", hex("A"))]),
        with(valid.clone(), "run", s(&"a".repeat(65))),
        with(valid.clone(), "expected_generation", J::Num(0.5)),
        with(valid.clone(), "workers", J::Arr(vec![s("w"), s("w")])),
    ] {
        assert!(execute(&path, &bad).is_err());
        assert!(!path.exists());
    }
    let preview = execute(&path, &with(valid.clone(), "preview", J::Bool(true))).unwrap();
    assert!(!path.exists());
    assert_eq!(num(&preview, "generation"), 0);
    let first = execute(&path, &valid).unwrap();
    assert_eq!(first.get("assignments"), preview.get("assignments"));
    assert_eq!(num(&list(&first, "assignments")[0], "score_num"), 32);
    let before = fs::read_to_string(&path).unwrap();
    assert!(execute(&path, &valid).is_err());
    assert!(execute(&path, &plan(1, 2, tasks)).is_err());
    assert_eq!(fs::read_to_string(&path).unwrap(), before);
    for broken in [
        before.replace("trap", "trip"),
        format!("{before} "),
        "{}".into(),
        "{".into(),
    ] {
        fs::write(&path, &broken).unwrap();
        assert!(execute(&path, &get()).is_err());
        assert!(execute(&path, &valid).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), broken);
    }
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
fn cli_input(path: &Path, v: &J) -> J {
    let mut child = Command::new(env!("CARGO_BIN_EXE_babelea"))
        .arg("swarm")
        .arg(path)
        .args(["--json", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(v.to_json_string().as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    parse_json(&String::from_utf8(out.stdout).unwrap()).unwrap()
}
fn call(engine: &mut OverlayEngine, tool: &str, args: J) -> Result<J, String> {
    let req = obj(vec![
        ("jsonrpc", s("2.0")),
        ("method", s("tools/call")),
        ("id", J::UInt(1)),
        ("params", obj(vec![("name", s(tool)), ("arguments", args)])),
    ]);
    let raw = handle_rpc_line(engine, super::token_fixture(), &req.to_json_string()).unwrap();
    let value = parse_json(&raw).unwrap();
    value
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .cloned()
        .ok_or(raw)
}
fn anchor(id: u64, body: &str) -> J {
    obj(vec![
        ("fact_id", s(&id.to_string())),
        (
            "content_sha256",
            s(&hex_encode_32(&hash256(body.as_bytes()))),
        ),
    ])
}
fn pack(tmp: &Temp) -> (PathBuf, OverlayEngine) {
    let tok = super::token_fixture();
    let mut store = Store::new();
    let mut index = Index::new();
    let facts: Vec<_> = [
        "Violet compass relay uses SECRETQUARTZ for routing.",
        "Violet compass relay uses LIVECOBALT for routing.",
    ]
    .iter()
    .map(|t| RawFact {
        statement: t.to_string(),
        source_span: (0, t.len()),
        title: None,
        aliases: vec![],
    })
    .collect();
    ingest_raw_facts(&mut store, &mut index, tok, &facts, "swarm", 19000);
    let path = tmp.0.join("base.bpack");
    write_bpack(&path, &store, &index, tok, &BuildOptions::default()).unwrap();
    let engine = OverlayEngine::open(&path, Some(&path.with_extension("btomb"))).unwrap();
    (path, engine)
}

#[test]
fn cli_and_mcp_recall_warnings_after_deletion_without_leaking_dead_evidence() {
    let tmp = Temp::new();
    let path = tmp.path();
    let (base, mut engine) = pack(&tmp);
    let tok = super::token_fixture();
    let query = "Violet compass relay routing";
    let (hits, _) = engine.search(tok, query, &[], None, 2);
    assert_eq!(hits.len(), 2);
    let dead = &hits[0];
    let body = engine.hit_text(tok, dead);
    let live = engine.hit_text(tok, &hits[1]);
    let tasks = vec![
        with(
            task("route", "cache", "routing", 31),
            "anchors",
            J::Arr(vec![anchor(dead.fact_id, &body)]),
        ),
        task("route", "probe", "routing", 1),
    ];
    let first = cli_input(&path, &plan(0, 1, tasks.clone()));
    let rows = list(&first, "assignments");
    let bind = |v| with(v, "swarm_path", s("run.bswarm"));
    call(
        &mut engine,
        "babelea_swarm",
        bind(report(&rows[0], "exhausted")),
    )
    .unwrap();
    call(&mut engine, "babelea_swarm", bind(seal(2, 1, &rows, &[]))).unwrap();
    let second = call(&mut engine, "babelea_swarm", bind(plan(3, 1, tasks))).unwrap();
    let rows = list(&second, "assignments");
    let id = text(&rows[0], "ticket");
    let warning = "[avoid approach=cache reason=no_gain ref=aaaaaaaa]";
    assert_eq!(
        list(
            &parse_json(&cli(&[
                "swarm",
                path.to_str().unwrap(),
                "--json",
                &with(get(), "ticket", s(id)).to_json_string()
            ]))
            .unwrap(),
            "avoid"
        ),
        [s(warning)]
    );
    assert!(!fs::read_to_string(&path).unwrap().contains(&body));
    let args = |budget| {
        bind(obj(vec![
            ("query", s(query)),
            ("top_k", J::UInt(1)),
            ("budget_tokens", J::UInt(budget)),
            ("swarm_ticket", s(id)),
        ]))
    };
    for name in ["../run.bswarm", "base.bpack", "missing.bswarm"] {
        assert!(call(
            &mut engine,
            "babelea_query",
            with(args(256), "swarm_path", s(name))
        )
        .is_err());
        assert!(call(
            &mut engine,
            "babelea_swarm",
            with(get(), "swarm_path", s(name))
        )
        .is_err());
    }
    for deleted in [false, true] {
        if deleted {
            assert!(engine.tombstone_fact_synced(tok, dead.fact_id).unwrap());
        }
        for budget in [0, 1, 9, 64, 128, 256] {
            for (tool, key) in [
                ("babelea_query", "pack_text"),
                ("babelea_stigmergic_pack", "intrinsic_premise"),
                ("babelea_stigmergy", "intrinsic_premise"),
            ] {
                let result = call(&mut engine, tool, args(budget)).unwrap();
                let context = text(&result, key);
                assert!(!result.to_json_string().contains(&body));
                assert_eq!(
                    tok.encode_text(context).len() as u64,
                    num(&result, "total_tokens")
                );
                assert!(num(&result, "total_tokens") <= budget);
                if budget == 0 {
                    assert!(context.is_empty())
                }
                let fits =
                    tok.encode_text(&format!("{warning}\n")).len() as u64 <= (budget / 5).min(96);
                assert_eq!(context.contains(warning), fits);
                assert_eq!(context.contains("[avoid"), fits);
                if budget == 256 {
                    assert!(context.contains(warning), "{result:?}");
                    if tool == "babelea_query" {
                        assert!(context.contains(&live), "{result:?}");
                    }
                }
            }
        }
        let common = [
            base.to_str().unwrap(),
            query,
            "--swarm",
            path.to_str().unwrap(),
            "--ticket",
            id,
            "--budget",
            "128",
        ];
        let mut query_args = vec!["query-pack"];
        query_args.extend(common);
        query_args.extend(["--top-k", "1", "--show-pack"]);
        let out = cli(&query_args);
        let context = out.split_once("pack text:\n").unwrap().1.trim_end();
        assert!(
            context.contains(warning) && context.contains(&live),
            "{out}"
        );
        assert!(!context.contains(&body));
        assert!(tok.encode_text(context).len() <= 128);
        let mut hook = vec!["hook", "prefetch"];
        hook.extend(common);
        let out = cli(&hook);
        assert!(
            out.contains(warning) && out.contains(&live) && !out.contains(&body),
            "{out}"
        );
        assert!(tok.encode_text(&out).len() <= 128);
    }
}

#[test]
fn shared_anchors_use_least_live_pressure_and_require_a_digest_and_mount_match() {
    let tmp = Temp::new();
    let path = tmp.path();
    let shared = anchor(7, "shared");
    let tasks = vec![
        with(
            task("x", "a", "one", 1),
            "anchors",
            J::Arr(vec![shared.clone(), anchor(9, "dead")]),
        ),
        with(
            task("y", "b", "two", 1),
            "anchors",
            J::Arr(vec![shared.clone(), anchor(8, "slow")]),
        ),
        with(task("z", "c", "three", 1), "anchors", J::Arr(vec![shared])),
    ];
    let rows = list(
        &execute(&path, &plan(0, 3, tasks.clone())).unwrap(),
        "assignments",
    );
    for (a, outcome) in rows.iter().zip(["exhausted", "challenge", "timeout"]) {
        execute(&path, &report(a, outcome)).unwrap();
    }
    execute(&path, &seal(4, 1, &rows, &[])).unwrap();
    let h = Hints::load(&path, text(&rows[1], "ticket")).unwrap();
    assert_eq!(h.divisor("primary", 7, "shared"), Some(1.));
    assert_eq!(h.divisor("primary", 8, "slow"), Some(8.));
    assert_eq!(h.divisor("primary", 9, "dead"), None);
    assert_eq!(h.divisor("primary", 9, "changed"), Some(1.));
    assert_eq!(h.divisor("peer", 9, "dead"), Some(1.));
    let next = execute(&path, &with(plan(5, 3, tasks), "context_sha256", hex("e"))).unwrap();
    assert!(list(&next, "assignments")
        .iter()
        .all(|a| num(a, "score_den") == 1));
}

#[test]
fn research_frontier_seed_is_identical_on_cli_and_bound_mcp() {
    let tmp = Temp::new();
    let (_, mut engine) = pack(&tmp);
    let input = tmp.0.join("article.md");
    fs::write(&input, "The violet relay has a stable routing protocol.").unwrap();
    let path = tmp.0.join("article.bpack");
    let idx = babelea::research::ingest(&input, &path, "paper", super::token_fixture()).unwrap();
    let mut v = plan(0, 1, vec![]);
    if let J::Obj(map) = &mut v {
        map.remove("tasks");
    }
    let seed = |p: &str| with(v.clone(), "research", obj(vec![("pack", s(p))]));
    let cli_plan = cli_input(&tmp.path(), &seed(path.to_str().unwrap()));
    let mcp_plan = call(
        &mut engine,
        "babelea_swarm",
        with(seed("article.bpack"), "swarm_path", s("seed.bswarm")),
    )
    .unwrap();
    assert_eq!(cli_plan, mcp_plan);
    let a = &list(&mcp_plan, "assignments")[0];
    assert_eq!(
        text(a, "task"),
        format!("occ:{}", idx.docs[0].occurrences[0].occ_id)
    );
    assert_eq!(text(a, "approach"), "default");
    assert!(!fs::read_to_string(tmp.path())
        .unwrap()
        .contains("violet relay"));
    assert!(call(
        &mut engine,
        "babelea_swarm",
        with(seed("../article.bpack"), "swarm_path", s("other.bswarm"))
    )
    .is_err());

    // Recompute the frontier after a withdrawal. The historical occurrence
    // remains in the snapshot, but no worker may receive another ticket.
    let rows = list(&cli_plan, "assignments");
    execute(&tmp.path(), &seal(1, 1, &[], &rows)).unwrap();
    let mut tomb = babelea::bpack::Tombstone::new(1);
    tomb.mark_dead(0);
    tomb.save_to_path(&path.with_extension("btomb")).unwrap();
    let next = cli_input(
        &tmp.path(),
        &with(
            seed(path.to_str().unwrap()),
            "expected_generation",
            J::UInt(2),
        ),
    );
    assert!(list(&next, "assignments").is_empty());
    assert_eq!(list(&next, "idle_workers").len(), 1);
}

#[test]
fn concurrent_plans_and_reports_share_one_barrier() {
    let tmp = Temp::new();
    let path = tmp.path();
    let tasks = vec![
        task("root", "a", "b", 2),
        child("left", "root", "b"),
        child("right", "root", "b"),
        with(
            task("end", "a", "b", 2),
            "parents",
            J::Arr(vec![parent("left", "a"), parent("right", "a")]),
        ),
    ];
    let request = plan(0, 4, tasks);
    let first = std::thread::scope(|scope| {
        let a = scope.spawn(|| execute(&path, &request));
        let b = scope.spawn(|| execute(&path, &request));
        let results = [a.join().unwrap(), b.join().unwrap()];
        assert_eq!(results.iter().filter(|r| r.is_ok()).count(), 1);
        results.into_iter().find_map(Result::ok).unwrap()
    });
    let rows = list(&first, "assignments");
    assert_eq!(num(&rows[0], "score_num"), 6, "diamond counts the end once");
    std::thread::scope(|scope| {
        for a in &rows {
            for _ in 0..2 {
                let path = &path;
                scope.spawn(move || execute(path, &report(a, "release")).unwrap());
            }
        }
    });
    let status = execute(&path, &get()).unwrap();
    assert_eq!(num(&status, "generation"), 5);
    assert_eq!(num(&status, "pending_reports"), 4);
    execute(&path, &seal(5, 1, &rows, &[])).unwrap();
}

#[test]
fn warning_priority_and_budget_preserve_whole_facts() {
    let tmp = Temp::new();
    let path = tmp.path();
    let tasks = vec![
        task("main", "alpha", "other", 31),
        task("main", "beta", "same", 1),
        task("peer", "gamma", "same", 15),
        task("peer", "delta", "same", 8),
    ];
    let mut generation = 0;
    for wave in 1..=3 {
        let rows = list(
            &execute(&path, &plan(generation, 1, tasks.clone())).unwrap(),
            "assignments",
        );
        execute(&path, &report(&rows[0], "exhausted")).unwrap();
        execute(&path, &seal(generation + 2, wave, &rows, &[])).unwrap();
        generation += 3;
    }
    let rows = list(
        &execute(&path, &plan(generation, 1, tasks)).unwrap(),
        "assignments",
    );
    assert_eq!(text(&rows[0], "approach"), "beta");
    let h = Hints::load(&path, text(&rows[0], "ticket")).unwrap();
    let tok = super::token_fixture();
    let (prefix, remaining) = h.reserve(tok, 512);
    assert_eq!(prefix,"[avoid approach=alpha reason=no_gain ref=aaaaaaaa]\n[avoid approach=delta reason=no_gain ref=aaaaaaaa]\n");
    assert_eq!(tok.encode_text(&prefix).len() + remaining, 512);
    let mut slots = vec![
        "First complete observation.".to_string(),
        "overflow ".repeat(1000),
    ];
    let context = babelea::swarm_context(tok, &prefix, &mut slots, 512);
    assert_eq!(slots.len(), 1);
    assert_eq!(context, format!("{prefix}{}", slots[0]));
    assert!(babelea::swarm_context(tok, &prefix, &mut slots, 0).is_empty());
}

#[test]
fn only_current_branches_compete_and_momentum_expires_after_one_wave() {
    let tmp = Temp::new();
    let path = tmp.path();
    let first = task("prior", "a", "old", 5);
    let other = task("next", "a", "new", 0);
    let rows = list(
        &execute(&path, &plan(0, 1, vec![first.clone()])).unwrap(),
        "assignments",
    );
    execute(&path, &report(&rows[0], "progress")).unwrap();
    execute(&path, &seal(2, 1, &rows, &[])).unwrap();
    let second = execute(&path, &plan(3, 2, vec![other.clone()])).unwrap();
    let active = list(&second, "assignments");
    assert_eq!(active.len(), 1);
    assert_eq!(text(&active[0], "task"), "next");
    execute(&path, &report(&active[0], "timeout")).unwrap();
    for (row, wave) in [(&rows[0], 1), (&active[0], 2)] {
        let request = with(get(), "ticket", s(text(row, "ticket")));
        let result = execute(&path, &request).unwrap();
        assert_eq!(num(&result, "wave"), wave);
        assert_eq!(num(&result, "pending_reports"), wave - 1);
        assert_eq!(
            execute(&path, &with(request.clone(), "wave", J::UInt(wave))).unwrap(),
            result
        );
        assert!(execute(&path, &with(request, "wave", J::UInt(3 - wave))).is_err());
    }
    execute(&path, &seal(5, 2, &active, &[])).unwrap();
    let third = execute(&path, &plan(6, 2, vec![first, other])).unwrap();
    assert_eq!(num(&list(&third, "assignments")[0], "score_num"), 6);
}

#[test]
fn revised_inputs_reopen_terminal_branches_and_clear_stalls() {
    for field in ["subject_sha256", "plan_sha256", "context_sha256"] {
        let tmp = Temp::new();
        let path = tmp.path();
        let mut tasks = vec![
            task("a", "a", "x", 1),
            task("b", "a", "x", 1),
            task("c", "a", "x", 1),
        ];
        let first = execute(&path, &plan(0, 3, tasks.clone())).unwrap();
        let rows = list(&first, "assignments");
        for (row, outcome) in rows.iter().zip(["completed", "exhausted", "ceiling"]) {
            execute(&path, &report(row, outcome)).unwrap();
        }
        execute(&path, &seal(4, 1, &rows, &[])).unwrap();
        let next = if field == "context_sha256" {
            with(plan(5, 3, tasks), field, hex("d"))
        } else {
            for t in &mut tasks {
                *t = with(t.clone(), field, hex("d"));
            }
            plan(5, 3, tasks)
        };
        let second = execute(&path, &next).unwrap();
        assert_eq!(list(&second, "assignments").len(), 3);
        assert!(list(&second, "cut_branches").is_empty());
        assert!(list(&execute(&path, &get()).unwrap(), "avoid").is_empty());
        let snapshot = parse_json(&fs::read_to_string(&path).unwrap()).unwrap();
        for row in list(&snapshot, "branches") {
            assert_eq!(num(&row, "last_assigned_wave"), 0);
            assert_eq!(num(&row, "last_progress_wave"), 0);
            assert_eq!(num(row.get("pressure").unwrap(), "s"), 0);
            assert_eq!(num(row.get("pressure").unwrap(), "t"), 0);
        }
    }
}

#[test]
fn research_query_shares_whole_ticket_warnings_and_token_budget() {
    let tmp = Temp::new();
    let tok = super::token_fixture();
    let input = tmp.0.join("article.md");
    fs::write(&input, "The violet relay has a stable routing protocol.").unwrap();
    let pack = tmp.0.join("article.bpack");
    babelea::research::ingest(&input, &pack, "paper", tok).unwrap();
    let mut engine = OverlayEngine::open(&pack, Some(&pack.with_extension("btomb"))).unwrap();
    let path = tmp.path();
    let rows = list(
        &execute(
            &path,
            &plan(
                0,
                2,
                vec![
                    task("route", "cache", "x", 3),
                    task("peer", "mirror", "x", 1),
                ],
            ),
        )
        .unwrap(),
        "assignments",
    );
    for row in &rows {
        execute(&path, &report(row, "exhausted")).unwrap();
    }
    execute(&path, &seal(3, 1, &rows, &[])).unwrap();
    let next = execute(&path, &plan(4, 1, vec![task("route", "probe", "x", 1)])).unwrap();
    let rows = list(&next, "assignments");
    let ticket = text(&rows[0], "ticket");
    let query = "violet relay";
    let base = obj(vec![("query", s(query))]);
    let tool = "babelea_research_query";
    let args = with(base.clone(), "swarm_ticket", s(ticket));
    for bad in [
        args.clone(),
        with(base, "swarm_path", s("run.bswarm")),
        with(args.clone(), "swarm_path", s("../run.bswarm")),
        with(args.clone(), "swarm_path", s("article.bpack")),
    ] {
        assert!(call(&mut engine, tool, bad).is_err());
    }
    let args = with(args, "swarm_path", s("run.bswarm"));
    let warnings = [
        "[avoid approach=cache reason=no_gain ref=aaaaaaaa]\n",
        "[avoid approach=mirror reason=no_gain ref=aaaaaaaa]\n",
    ];
    for budget in [0, 1, 64, 100, 256, 512] {
        let result = call(
            &mut engine,
            tool,
            with(args.clone(), "budget_tokens", J::UInt(budget)),
        )
        .unwrap();
        let rendered = text(&result, "rendered");
        let out = cli(&[
            "research-query",
            pack.to_str().unwrap(),
            query,
            "--swarm",
            path.to_str().unwrap(),
            "--ticket",
            ticket,
            "--budget",
            &budget.to_string(),
        ]);
        assert_eq!(out, rendered);
        assert_eq!(
            tok.encode_text(rendered).len() as u64,
            num(&result, "total_tokens")
        );
        assert!(num(&result, "total_tokens") <= budget);
        let mut prefix = String::new();
        for line in warnings {
            if tok.encode_text(&format!("{prefix}{line}")).len() as u64 <= (budget / 5).min(96) {
                prefix.push_str(line);
            }
        }
        assert!(rendered.starts_with(&prefix));
        assert!(!rendered[prefix.len()..].contains("[avoid"));
        if budget == 0 {
            assert!(rendered.is_empty());
        }
        if budget >= 256 {
            assert!(rendered.contains("violet relay"), "{rendered}");
            assert_eq!(prefix, warnings.concat());
        }
    }
    for (flag, value) in [("--swarm", path.to_str().unwrap()), ("--ticket", ticket)] {
        let output = Command::new(env!("CARGO_BIN_EXE_babelea"))
            .args(["research-query", pack.to_str().unwrap(), query, flag, value])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("together"));
    }
}

#[test]
fn top_one_exploration_finds_live_alternative_after_six_cut_anchors() {
    let tmp = Temp::new();
    let path = tmp.path();
    let (_, mut engine) = pack(&tmp);
    let tok = super::token_fixture();
    for i in 0..5 {
        engine
            .upsert_fact(
                tok,
                &format!("Violet compass relay uses node{i} for routing."),
                "swarm",
                None,
                vec![],
                None,
            )
            .unwrap();
    }
    let query = "Violet compass relay routing";
    let hits = engine.search(tok, query, &[], None, 7).0;
    assert_eq!(hits.len(), 7);
    let anchors = hits[..6]
        .iter()
        .map(|hit| anchor(hit.fact_id, &engine.hit_text(tok, hit)))
        .collect();
    let first = execute(
        &path,
        &plan(
            0,
            1,
            vec![with(
                task("route", "cache", "x", 1),
                "anchors",
                J::Arr(anchors),
            )],
        ),
    )
    .unwrap();
    let rows = list(&first, "assignments");
    execute(&path, &report(&rows[0], "exhausted")).unwrap();
    execute(&path, &seal(2, 1, &rows, &[])).unwrap();
    let hints = Hints::load(&path, text(&rows[0], "ticket")).unwrap();
    assert_eq!(hints.candidate_limit(10), 46);
    assert_eq!(hints.candidate_limit(usize::MAX), 4096);
    let live = engine
        .search_exploration(
            tok,
            query,
            &[],
            babelea::bpack::FacetFilter::All,
            1,
            false,
            Some(&hints),
        )
        .0;
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].fact_id, hits[6].fact_id);
}

#[cfg(unix)]
#[test]
fn confined_swarm_rechecks_entries_after_path_resolution() {
    use babelea::{serve::sigma_rpc::resolve_bound_sidecar_path, swarm::execute_in};
    use std::os::unix::fs::symlink;
    let tmp = Temp::new();
    let outside = Temp::new();
    let (_, engine) = pack(&tmp);
    let path = resolve_bound_sidecar_path(&engine, "run.bswarm", "swarm_path", "bswarm").unwrap();
    let request = plan(0, 1, vec![task("x", "a", "b", 1)]);
    let first = execute(&outside.path(), &request).unwrap();
    let rows = list(&first, "assignments");
    let before = fs::read(outside.path()).unwrap();
    symlink(outside.path(), &path).unwrap();
    assert!(execute_in(&path, &get(), path.parent()).is_err());
    assert!(execute_in(&path, &report(&rows[0], "progress"), path.parent()).is_err());
    assert!(Hints::load_in(&path, text(&rows[0], "ticket"), path.parent()).is_err());
    assert_eq!(fs::read(outside.path()).unwrap(), before);
    assert!(path.is_symlink());
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    assert!(execute_in(&path, &request, path.parent()).is_err());
    assert!(execute_in(&outside.path(), &get(), path.parent()).is_err());
}

#[test]
fn exhausted_ancestor_cuts_through_a_completed_parent() {
    let tmp = Temp::new();
    let path = tmp.path();
    let tasks = vec![
        task("a", "a", "same", 10),
        child("b", "a", "same"),
        child("c", "b", "same"),
    ];
    let first = execute(&path, &plan(0, 2, tasks.clone())).unwrap();
    let rows = list(&first, "assignments");
    assert_eq!(text(&rows[0], "task"), "a");
    assert_eq!(text(&rows[1], "task"), "b");
    execute(&path, &report(&rows[0], "exhausted")).unwrap();
    execute(&path, &report(&rows[1], "completed")).unwrap();
    execute(&path, &seal(3, 1, &rows, &[])).unwrap();
    let next = execute(&path, &plan(4, 2, tasks)).unwrap();
    assert!(list(&next, "assignments").is_empty());
    let cuts = list(&next, "cut_branches");
    assert_eq!(text(&cuts[1], "reason"), "completed");
    assert_eq!(text(&cuts[2], "task"), "c");
    assert_eq!(text(&cuts[2], "reason"), "ancestor_exhausted");
}

#[test]
fn abandoned_ticket_history_keeps_only_recent_waves_and_fences_old_tickets() {
    let tmp = Temp::new();
    let path = tmp.path();
    let tasks: Vec<_> = (0..64)
        .map(|i| task(&format!("job{i}"), "a", "same", 1))
        .collect();
    let mut samples = vec![];
    for i in 0..17 {
        let result = execute(&path, &plan(2 * i, 64, tasks.clone())).unwrap();
        let rows = list(&result, "assignments");
        samples.push(rows[0].clone());
        execute(&path, &seal(2 * i + 1, i + 1, &[], &rows)).unwrap();
    }
    let snapshot = parse_json(&fs::read_to_string(&path).unwrap()).unwrap();
    let kept = list(&snapshot, "abandoned_tickets");
    assert_eq!(kept.len(), 1024);
    assert!(!kept.contains(&s(text(&samples[0], "ticket"))));
    assert!(execute(&path, &report(&samples[0], "completed")).is_err());
    for row in &samples[1..] {
        assert!(kept.contains(&s(text(row, "ticket"))));
    }
    assert!(
        execute(&path, &report(samples.last().unwrap(), "completed"))
            .unwrap_err()
            .contains("abandoned")
    );
}

#[test]
fn research_swarm_reaches_beyond_the_first_twenty_without_ledger_updates() {
    let tmp = Temp::new();
    let input = tmp.0.join("bulk.md");
    let pack = tmp.0.join("bulk.bpack");
    let claims: Vec<_> = (0..21)
        .map(|i| format!("Relay {i} has a stable routing protocol."))
        .collect();
    fs::write(&input, claims.join("\n\n")).unwrap();
    let idx = babelea::research::ingest(&input, &pack, "paper", super::token_fixture()).unwrap();
    let ledger = babelea::research::EvidenceLedger::default();
    let view = idx.view(&ledger, Default::default());
    assert_eq!(
        list(&view.frontier(&obj(vec![])).unwrap(), "actions").len(),
        20
    );
    let seed = obj(vec![("pack", s(pack.to_str().unwrap()))]);
    let path = tmp.path();
    let first = cli_input(&path, &with(plan(0, 20, vec![]), "research", seed.clone()));
    let rows = list(&first, "assignments");
    assert_eq!(rows.len(), 20);
    for row in &rows {
        execute(&path, &report(row, "completed")).unwrap();
    }
    execute(&path, &seal(21, 1, &rows, &[])).unwrap();
    let next = with(plan(22, 20, vec![]), "research", seed.clone());
    let preview = with(next.clone(), "preview", J::Bool(true));
    let explicit = with(
        preview.clone(),
        "research",
        with(seed, "limit", J::UInt(4096)),
    );
    assert_eq!(cli_input(&path, &preview), cli_input(&path, &explicit));
    let second = cli_input(&path, &next);
    let remaining = list(&second, "assignments");
    assert_eq!(remaining.len(), 1);
    assert!(rows
        .iter()
        .all(|r| text(r, "task") != text(&remaining[0], "task")));
    assert_eq!(list(&second, "cut_branches").len(), 20);
}
