use babelea::research::{EvidenceLedger, QueryOptions, ResearchDocIR, ResearchIndex};
use babelea::serve::{parse_json, sigma_rpc};
use babelea::tokenizer::O200kTokenizer;
use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::process::{Command, Stdio};

const CLAIM: &str = "AsterFlow reaches the predicted uniform error bound on every finite training set without single-pass clipping and maintains stable gradient estimates throughout stochastic optimization at 16 ms per step for q<p";

#[test]
fn unnumbered_reports_leave_room_for_a_counterexample_and_a_hypothesis() {
    let mut docs = vec![];
    for intro in [
        "Recent community benchmarks indicate that",
        "Empirical commentary frequently highlights that",
        "Popular optimization blogs mention that",
        "Informal online discussions reiterate that",
        "Several preliminary reports note that",
        "Independent evaluators agree that",
        "Online articles often claim that",
        "Public summaries state that",
        "Early reviews maintain that",
        "Published experiments show that",
    ] {
        for context in [
            "in single-node trials",
            "under default schedules",
            "in follow-up experiments",
            "on well-known benchmarks",
            "across real-world evaluations",
            "during routine testing",
            "during routine experimentation",
            "across widely used datasets",
        ] {
            let text = format!("{intro} {CLAIM} {context}.");
            docs.push(ResearchDocIR::parse(&format!("copy{}", docs.len()), &text).unwrap());
        }
    }
    let copies: Vec<_> = docs.iter().map(|d| d.occurrences[0].occ_id).collect();
    for (name, text) in [
        (
            "counter",
            "Counterexample to AsterFlow on sparse gradients.",
        ),
        (
            "hypothesis",
            "AsterFlow might benefit from adaptive clipping.",
        ),
    ] {
        docs.push(ResearchDocIR::parse(name, text).unwrap());
    }
    let idx = ResearchIndex::build(docs).unwrap();
    let ranked = idx.rank(
        "AsterFlow uniform error bound stable gradient estimates stochastic optimization",
        &EvidenceLedger::default(),
        QueryOptions {
            top_k: 16,
            ..Default::default()
        },
    );
    for name in ["counter", "hypothesis"] {
        assert!(
            ranked
                .iter()
                .any(|c| idx.lookup(c.occ_id).unwrap().0.doc_id == name),
            "{name}"
        );
    }
    let groups: BTreeSet<_> = copies.iter().map(|&id| idx.cold.family(id)).collect();
    assert_eq!(groups.len(), 1);
}

#[test]
fn similar_reports_keep_methods_modifiers_signs_and_guards_distinct() {
    let original = format!("Recent summaries report that {CLAIM} in single-node trials.");
    for (from, to) in [
        ("AsterFlow", "BirchFlow"),
        ("without", "with"),
        ("without single-pass", "without single-stage"),
        ("without single-pass", "without multi-pass"),
        ("reaches", "never reaches"),
        ("16 ms", "17 ms"),
        ("16 ms", "16 ns"),
        ("q<p", "p<q"),
        ("q<p", "q-p<r"),
        ("in single-node trials", "under adaptive schedules"),
        ("in single-node trials", "under bounded variance"),
        ("in single-node trials", "if clipping is disabled"),
    ] {
        let changed = original.replace(from, to);
        let idx = ResearchIndex::build(vec![
            ResearchDocIR::parse("a", &original).unwrap(),
            ResearchDocIR::parse("b", &changed).unwrap(),
        ])
        .unwrap();
        let ids = idx.dense_ids();
        assert_ne!(idx.cold.family(ids[0]), idx.cold.family(ids[1]), "{to}");
        assert_ne!(
            &idx.cold.sketches[&ids[0]][..8],
            &idx.cold.sketches[&ids[1]][..8],
            "{to}"
        );
    }
}

#[test]
fn sentence_case_and_report_boundaries_do_not_mask_scientific_edits() {
    for (first, second) in [
        (
            CLAIM.replace("AsterFlow", "Adam"),
            CLAIM.replace("AsterFlow", "Lion"),
        ),
        (
            CLAIM.replace("AsterFlow", "SGD"),
            CLAIM.replace("AsterFlow", "SAG"),
        ),
        (
            CLAIM.replace("AsterFlow", "solver-x"),
            CLAIM.replace("AsterFlow", "solver-y"),
        ),
        (
            format!("{CLAIM} under default schedules."),
            format!("{CLAIM}."),
        ),
        (
            format!("Recent reports say that {CLAIM} in sparse graphs."),
            format!("Empirical studies show that {CLAIM} in dense graphs."),
        ),
        (
            format!("Recent reports say that {CLAIM} in practice."),
            format!(
                "Recent reports say that {} in practice.",
                CLAIM.replace("reaches", "exceeds")
            ),
        ),
    ] {
        let idx = ResearchIndex::build(vec![
            ResearchDocIR::parse("a", &first).unwrap(),
            ResearchDocIR::parse("b", &second).unwrap(),
        ])
        .unwrap();
        let ids = idx.dense_ids();
        assert_ne!(idx.cold.family(ids[0]), idx.cold.family(ids[1]), "{second}");
    }
}

#[test]
fn research_schemas_advertise_the_same_id_types_for_singles_and_lists() {
    sigma_rpc::set_expose_sigma_mcp_tools(true);
    let schemas = sigma_rpc::sigma_tool_schemas();
    sigma_rpc::set_expose_sigma_mcp_tools(false);
    let props = |name| {
        schemas
            .iter()
            .find(|tool| tool.get("name").unwrap().as_str() == Some(name))
            .unwrap()
            .get("inputSchema")
            .unwrap()
            .get("properties")
            .unwrap()
    };
    let record = props("babelea_research_record_witness");
    let id = record.get("occ_id").unwrap();
    assert_eq!(id, record.get("occ_ids").unwrap().get("items").unwrap());
    assert_eq!(
        id,
        props("babelea_research_inspect_claim")
            .get("occ_id")
            .unwrap()
    );
    let types: BTreeSet<_> = id
        .get("type")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(types, BTreeSet::from(["integer", "string"]));
}

#[test]
fn research_mcp_accepts_mixed_radices_without_partial_writes() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("target/research-id-test-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let pack = dir.join("ids.bpack");
    let idx = ResearchIndex::build(vec![ResearchDocIR::parse(
        "a",
        "The bound holds. The estimate follows.",
    )
    .unwrap()])
    .unwrap();
    idx.save(&pack, "ids", &O200kTokenizer::new()).unwrap();
    let [a, b]: [u64; 2] = idx.dense_ids().try_into().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_babelea"))
        .arg("serve")
        .arg(&pack)
        .arg("--sigma")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let calls = [
        (
            "record_witness",
            format!(r#""occ_id":"0x{a:x}","outcome":"formal""#),
        ),
        (
            "record_witness",
            format!(r#""occ_ids":["0X{b:X}","0x{a:x}",{a},"{b}"],"outcome":"inconclusive""#),
        ),
        ("inspect_claim", format!(r#""occ_id":"0X{a:X}""#)),
        ("inspect_claim", format!(r#""occ_id":"0x{b:x}""#)),
        ("inspect_claim", format!(r#""occ_id":{a}"#)),
        ("inspect_claim", format!(r#""occ_id":"{a}""#)),
        (
            "record_witness",
            format!(r#""occ_ids":["0x{b:x}","0x+{a:x}"],"outcome":"formal""#),
        ),
        (
            "record_witness",
            format!(r#""occ_ids":[{a},"0x10000000000000000"],"outcome":"formal""#),
        ),
        ("inspect_claim", r#""occ_id":"0x""#.into()),
    ];
    for (i, (name, args)) in calls.iter().enumerate() {
        writeln!(input, r#"{{"jsonrpc":"2.0","id":{i},"method":"tools/call","params":{{"name":"babelea_research_{name}","arguments":{{{args}}}}}}}"#).unwrap();
    }
    drop(input);
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let ledger = EvidenceLedger::open(&pack.with_extension("jsonl")).unwrap();
    fs::remove_dir_all(dir).unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout.lines().count(), calls.len());
    for (i, line) in stdout.lines().enumerate() {
        let reply = parse_json(line).unwrap();
        let result = reply.get("result").unwrap();
        assert_eq!(
            result.get("isError").unwrap().as_bool(),
            Some(i >= 6),
            "{line}"
        );
    }
    assert_eq!(ledger.epoch(), 2);
    assert_eq!(ledger.events()[0].revision.occ_ids, [a]);
    assert_eq!(ledger.events()[1].revision.occ_ids, [a, b]);
}
