use babelea::pbt;
use babelea::{
    atomize::SentenceAtomizer,
    bpack::{
        compile_to_bytes, search_multi_shard_block_max_wand, Bpack, BsrcStore, BuildOptions,
        Tombstone,
    },
    crypto::{hash256, Hasher256},
    fact::fnv1a,
    federated::{
        epistemic_diff::diff_bpacks,
        epistemic_merge::{three_way_merge_epistemic, EpistemicBranchInput as Branch},
    },
    index::Index,
    ingest::{
        biba_manifest::{BmanifestV3, TrustTier},
        ingest, ingest_raw_facts, RawFact,
    },
    memory::{retrieve_and_pack_multi_shard, MappedMemoryPack, MemoryConfig, MemoryIndex},
    overlay::{Bmanifest, BmanifestEntry, OverlayEngine},
    serve::{
        bproof::{BproofCertificate, BproofIssueParams, BproofSpanInput, BsrcMerkleTree},
        handle_rpc_line, parse_json,
        sigma_rpc::handle_sigma_rpc_method,
    },
    store::Store,
    tokenizer::{NaiveTokenizer, O200kTokenizer, Tokenizer},
};
use std::{
    collections::BTreeSet,
    path::PathBuf,
    sync::{Arc, OnceLock},
};

fn tok() -> &'static O200kTokenizer {
    shared_tokenizer().as_ref()
}
fn shared_tokenizer() -> &'static Arc<O200kTokenizer> {
    static TOKENIZER: OnceLock<Arc<O200kTokenizer>> = OnceLock::new();
    TOKENIZER.get_or_init(|| Arc::new(O200kTokenizer::new()))
}

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "babelea-pbt-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn build(lines: &[&str]) -> (Bpack, Vec<u64>) {
    let mut store = Store::new();
    let mut index = Index::new();
    let mut start = 0;
    let mut ids = Vec::new();
    for line in lines {
        ids.extend(ingest_raw_facts(
            &mut store,
            &mut index,
            tok(),
            &[RawFact {
                statement: line.to_string(),
                source_span: (start, start + line.len()),
                title: None,
                aliases: vec![],
            }],
            "test",
            20_000,
        ));
        start += line.len() + 1;
    }
    (
        Bpack::from_bytes(compile_to_bytes(
            &store,
            &index,
            tok(),
            &BuildOptions::default(),
        ))
        .unwrap(),
        ids,
    )
}

#[test]
fn streaming_hash_and_merkle_tampering() {
    pbt::check(
        "streaming SHA-256 vs one-shot + changed source",
        172,
        10000,
        512,
        |b| {
            let mut h = Hasher256::new();
            for c in b.chunks(b.first().map_or(1, |v| *v as usize + 1)) {
                h.update(c);
                h.update(&[])
            }
            let expected = hash256(b);
            if h.finalize() != expected {
                return Err("segmentation");
            }
            let mut b = b.to_vec();
            b.push(0);
            if hash256(&b) == expected {
                return Err("changed bytes");
            }
            Ok(())
        },
    );
    pbt::check(
        "Merkle touched bytes, extra sibling and full root",
        227,
        4000,
        24,
        |b| {
            let mut rng = pbt::Gen(
                b.iter()
                    .fold(7723u64, |a, &x| a.wrapping_mul(31).wrapping_add(x as u64)),
            );
            let mut byte = || rng.next() as usize;
            let n = [1, 4095, 4096, 4097][byte() % 4] + 4096 * (byte() % 7);
            let mut data: Vec<u8> = (0..n)
                .map(|i| b.get(i % b.len().max(1)).copied().unwrap_or(0))
                .collect();
            let start = byte() % n;
            let length = 1 + byte() % (n - start);
            let tree = BsrcMerkleTree::build(&data);
            let mut proof = tree.prove_span(start, length).unwrap();
            let root = tree.root();
            if !proof.verify_against_source(&data, &root) {
                return Err("valid span");
            }
            let pos = start + byte() % length;
            data[pos] ^= 1;
            if proof.verify_against_source(&data, &root)
                || BsrcMerkleTree::build(&data).root() == root
            {
                return Err("tamper");
            }
            data[pos] ^= 1;
            proof.sibling_hashes.push(root);
            if proof.verify_against_source(&data, &root) {
                return Err("extra sibling");
            }
            if tree.prove_span(start, n - start + 1).is_ok() {
                return Err("bounds");
            }
            Ok(())
        },
    );
}

fn seal(bytes: &mut [u8], dir_end: usize, pack: bool) {
    let mut header = bytes[..48].to_vec();
    if pack {
        header.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    }
    header.extend_from_slice(&bytes[64..dir_end]);
    let payload = fnv1a(&bytes[dir_end..]);
    bytes[48..56].copy_from_slice(&fnv1a(&header).to_le_bytes());
    bytes[56..64].copy_from_slice(&payload.to_le_bytes());
}

#[test]
fn tiny_valid_checksum_cannot_claim_billions_of_facts() {
    let dir = Temp::new();
    let path = dir.0.join("tiny.bpack");
    let mut bytes = vec![0; 128];
    bytes[..8].copy_from_slice(&babelea::bpack::BPACK_MAGIC);
    bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
    bytes[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    seal(&mut bytes, 64, true);
    std::fs::write(&path, &bytes).unwrap();
    for result in [Bpack::open(&path), Bpack::from_bytes(bytes)] {
        assert_eq!(
            result.err().unwrap().kind(),
            std::io::ErrorKind::InvalidData
        );
    }
    let (bp, _) = build(&["Valid stored fact."]);
    for count in [0, 2, u32::MAX] {
        let mut bytes = bp.as_bytes().to_vec();
        bytes[24..28].copy_from_slice(&count.to_le_bytes());
        seal(
            &mut bytes,
            64 + 24 * bp.header().num_sections as usize,
            true,
        );
        assert!(Bpack::from_bytes(bytes).is_err());
    }
}

#[test]
fn bounded_binary_decoders() {
    let (bp, ids) = build(&["Blue sky above Kyoto.", "Rainfall in Tokyo."]);
    let mut mem = MemoryIndex::new();
    mem.add_turn(tok(), "s", "1", 20000, "Budget is 200 yen.");
    let manifest = Bmanifest {
        entries: vec![BmanifestEntry {
            shard_id: 1,
            level: 2,
            bpack_rel: "local.bpack".into(),
            btomb_rel: "local.btomb".into(),
        }],
        ..Default::default()
    };
    let cert = BproofCertificate::issue(
        &BsrcMerkleTree::build(b"sky"),
        BproofIssueParams::default(),
        &[BproofSpanInput {
            fact_id: ids[0],
            byte_start: 0,
            byte_len: 3,
            trust_tier: 3,
        }],
    )
    .unwrap();
    let inputs = [
        bp.as_bytes().to_vec(),
        mem.to_bytes_with_tokenizer(tok()),
        BmanifestV3::from(&manifest).encode().unwrap(),
        cert.to_bytes(),
    ];
    pbt::check("mutated checksummed wire records", 892, 4096, 40, |b| {
        let Some(&tag) = b.first() else { return Ok(()) };
        let kind = tag as usize % 4;
        let mut bytes = inputs[kind].clone();
        for chunk in b[1..].chunks_exact(3) {
            let offset = u16::from_le_bytes([chunk[0], chunk[1]]) as usize % bytes.len();
            bytes[offset] ^= chunk[2];
        }
        match tag / 4 % 4 {
            0 => bytes.truncate(b.get(1).copied().unwrap_or(0) as usize),
            1 => bytes = b.to_vec(),
            _ => match kind {
                0 => seal(
                    &mut bytes,
                    64 + 24 * bp.header().num_sections as usize,
                    true,
                ),
                1 => seal(&mut bytes, 192, false),
                2 => {
                    let n = bytes.len() - 8;
                    let sum = fnv1a(&bytes[..n]);
                    bytes[n..].copy_from_slice(&sum.to_le_bytes());
                }
                _ => {}
            },
        }
        match kind {
            0 => {
                if let Ok(pack) = Bpack::from_bytes(bytes) {
                    for i in 0..pack.num_facts() {
                        let _ = pack.fact_tokens(i);
                    }
                }
            }
            1 => {
                let _ = MemoryIndex::from_bytes(&bytes, &NaiveTokenizer);
                let _ = MappedMemoryPack::from_bytes(bytes);
            }
            2 => {
                let _ = Bmanifest::decode(&bytes);
                let _ = BmanifestV3::decode(&bytes);
            }
            _ => {
                if let Ok(c) = BproofCertificate::from_bytes(&bytes) {
                    if c.to_bytes() != bytes {
                        return Err("noncanonical proof");
                    }
                }
            }
        }
        Ok(())
    });
}

#[test]
fn ingest_permutations_and_direct_replacement() {
    let statements = [
        "Alice Smith was born in Kyoto.",
        "Kyoto is located in Japan.",
        "Japan is located in Asia.",
        "Alice Smith was born in Japan.",
        "Bob Lee works in Osaka since 2020-01-01.",
        "Bob Lee works in London since 2023-01-01.",
        "Bob Lee works in Tokyo since 2025-01-01.",
    ];
    let run = |order: &[usize]| {
        let (mut store, mut index) = (Store::new(), Index::new());
        for &i in order {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                tok(),
                statements[i],
                "facts",
                20900,
            );
        }
        store
            .active_facts()
            .map(|f| {
                (
                    tok().decode(&f.block.tokens),
                    f.derived_from.is_empty(),
                    f.id,
                )
            })
            .collect::<BTreeSet<_>>()
    };
    let expected = run(&[3, 0, 1, 2, 4, 5, 6]);
    assert!(expected
        .iter()
        .any(|(s, d, _)| s.contains("born in Asia") && !*d));
    assert_eq!(
        expected
            .iter()
            .filter(|(s, _, _)| s.contains("works in"))
            .count(),
        1
    );
    pbt::check("SPEC 9.5", 73, 128, 24, |input| {
        let mut order: Vec<_> = (0..statements.len()).collect();
        for (i, b) in input.iter().enumerate() {
            order.swap(i % 7, *b as usize % 7);
        }
        order.extend_from_within(..2);
        if run(&order) != expected {
            return Err("active facts");
        }
        Ok(())
    });
}

#[test]
fn session_neighbors_across_shards_and_live() {
    let cfg = MemoryConfig {
        session_weight: 0.0,
        bridge_weight: 0.0,
        concept_weight: 0.0,
        coverage_weight: 0.0,
        budget_tokens: 512,
        ..Default::default()
    };
    pbt::check("session neighbors", 297, 128, 12, |b| {
        let seed = usize::from(b.first().copied().unwrap_or(0)) % 7;
        let mut full = MemoryIndex::new();
        let mut live = MemoryIndex::new();
        let mut packs = Vec::new();
        for i in 0..7 {
            let text = if i == seed {
                "zephyr target"
            } else {
                "nearby note"
            };
            for m in [&mut full, &mut live] {
                m.add_turn(tok(), "a", i.to_string(), 20000, text);
                m.add_turn(tok(), "b", i.to_string(), 20000, "unrelated noise");
            }
            if i == 2 || (i < 6 && b.get(i).is_some_and(|v| v % 2 == 1)) {
                packs.push(
                    MappedMemoryPack::from_bytes(live.to_bytes_with_tokenizer(tok())).unwrap(),
                );
                live = MemoryIndex::new();
            }
        }
        let single = full.retrieve_and_pack_at(tok(), "zephyr", None, &cfg);
        let multi = retrieve_and_pack_multi_shard(
            &packs.iter().collect::<Vec<_>>(),
            &live,
            tok(),
            "zephyr",
            None,
            &cfg,
        )
        .0;
        let keys = |hits: &[babelea::memory::MemoryPackHit]| {
            hits.iter()
                .map(|h| (h.session_id.clone(), h.turn_id.clone()))
                .collect::<BTreeSet<_>>()
        };
        let want = (0usize..7)
            .filter(|&i| i.abs_diff(seed) <= 2)
            .map(|i| ("a".to_owned(), i.to_string()))
            .collect::<BTreeSet<_>>();
        if keys(&single.hits) != want {
            return Err("single session neighbors");
        }
        if keys(&multi.hits) != want {
            return Err("cross-shard session neighbors");
        }
        Ok(())
    });
}

#[test]
fn overlay_replay_compact_reopen_and_trust() {
    let (bp, _) = build(&["Ancient river under the bridge."]);
    pbt::check("overlay lifecycle", 981, 12, 8, |b| {
        let temp = Temp::new();
        let path = temp.0.join("base.bpack");
        let wal = temp.0.join("base.bwal");
        std::fs::write(&path, bp.as_bytes()).unwrap();
        let open = || OverlayEngine::open_with_wal(&path, None, Some(&wal), tok()).unwrap();
        let mut eng = open();
        let mut expected = BTreeSet::new();
        for (i, &x) in b.iter().chain([&7]).enumerate() {
            let id = eng
                .upsert_fact(
                    tok(),
                    &format!("Orchid marker {i} is {x}."),
                    "live",
                    None,
                    vec![],
                    None,
                )
                .unwrap()[0];
            if x % 3 == 0 {
                eng.tombstone_fact(id).unwrap();
            } else {
                expected.insert(id);
            }
        }
        let valid = |eng: &OverlayEngine| {
            let query = |tier: TrustTier| {
                eng.search_with_trust_mask(tok(), "Orchid", &[], None, tier.bit_mask(), 64)
                    .0
                    .into_iter()
                    .map(|h| h.fact_id)
                    .collect::<BTreeSet<_>>()
            };
            query(TrustTier::L2Verified) == expected && query(TrustTier::L0Staging).is_empty()
        };
        if !valid(&eng) {
            return Err("delta");
        }
        drop(eng);
        let mut eng = open();
        if !valid(&eng) {
            return Err("wal");
        }
        eng.flush_delta_shard(tok()).unwrap();
        if !valid(&eng) {
            return Err("flushed");
        }
        eng.compact_to_path(tok(), &path).unwrap();
        if !valid(&eng) || !valid(&open()) {
            return Err("compact/reopen");
        }
        Ok(())
    });
}

#[test]
fn merge_and_diff_laws() {
    let lines: Vec<_> = (0..12)
        .map(|i| format!("Marker {i} assigned to team {}.", i + 1))
        .collect();
    let (pack, _) = build(&lines.iter().map(String::as_str).collect::<Vec<_>>());
    let branch = || Branch::new(&pack);
    pbt::check("three-way tombstones", 481, 150, 18, |b| {
        let mut tomb = Tombstone::new(pack.num_facts());
        for &v in b {
            tomb.mark_dead(u32::from(v) % pack.num_facts());
        }
        if !diff_bpacks(&pack, Some(&tomb), &pack, Some(&tomb)).is_empty() {
            return Err("diff identity");
        }
        let masked = || branch().with_tombstone(Some(&tomb));
        let merged =
            three_way_merge_epistemic(branch(), masked(), branch(), &BuildOptions::default())
                .unwrap()
                .merged_bpack;
        if !diff_bpacks(&pack, Some(&tomb), &merged, None).is_empty() {
            return Err("unilateral tombstones");
        }
        let twice = three_way_merge_epistemic(
            branch(),
            masked(),
            Branch::new(&merged),
            &BuildOptions::default(),
        )
        .unwrap()
        .merged_bpack;
        if !diff_bpacks(&merged, None, &twice, None).is_empty() {
            return Err("idempotence");
        }
        Ok(())
    });
}

#[test]
fn bilingual_rendered_budget() {
    let phrases = [
        "Atlas cargo moves through Osaka.",
        "東京の輸送量は毎秒１２３件です。",
        "Atlas 検証 🦀 𠮷野家",
        "Atlas cost $x^2 + y^2 = r^2$.",
        "AtlasModel has latency 3ms.",
    ];
    pbt::check("rendered context", 88, 100, 12, |b| {
        let lines: Vec<_> = b
            .iter()
            .map(|v| phrases[*v as usize % phrases.len()])
            .chain([phrases[0]])
            .collect();
        let mut engine = OverlayEngine::from_bpack(build(&lines).0);
        let budget = usize::from(b.first().copied().unwrap_or(0)) % 90;
        let req = parse_json(&format!(
            r#"{{"query":"Atlas 輸送量","budget_tokens":{budget}}}"#
        ))
        .unwrap();
        let result =
            handle_sigma_rpc_method(&mut engine, tok(), "babelea_codex_locate", &req).unwrap();
        let actual: usize = ["stigmergy_premise", "evidence_frame"]
            .iter()
            .map(|k| {
                tok()
                    .encode_text(result.get(k).unwrap().as_str().unwrap())
                    .len()
            })
            .sum();
        if actual > budget || result.get("total_tokens").unwrap().as_usize() != Some(actual) {
            return Err("exceeded budget");
        }
        Ok(())
    });
}

#[test]
fn standalone_math_utf8_and_extreme_days() {
    use babelea::{
        ingest::html_clean::extract_clean_body_from_html,
        resolve::{civil_from_days, days_from_civil},
    };
    let math = extract_clean_body_from_html(r#"<math alttext="x=1"></math>"#);
    assert!(math.contains("x=1"), "{math:?}");
    for standalone in [r#"<math alttext="x=1">"#, r#"<math alttext="x=1"/>"#] {
        assert!(extract_clean_body_from_html(standalone).contains("x=1"));
    }
    let ids = tok().encode_text("𠮷");
    assert!(ids.len() > 1);
    let content = babelea::retrieve::content_query_tokens(tok(), &ids);
    assert!(ids.iter().all(|id| content.contains(id)));
    for day in [i64::MIN, i64::MAX, 0, -1] {
        let (y, m, d) = civil_from_days(day);
        assert_eq!(days_from_civil(y, m, d), day);
    }
    let dir = Temp::new();
    let src = dir.0.join("source.bsrc");
    BsrcStore::write(&src, "村").unwrap();
    let mut bytes = std::fs::read(&src).unwrap();
    *bytes.last_mut().unwrap() = 255;
    let sum = fnv1a(&bytes[24..]);
    bytes[16..24].copy_from_slice(&sum.to_le_bytes());
    assert!(BsrcStore::from_bytes(bytes).is_err());
}

#[test]
#[cfg(unix)]
fn atomic_writer_and_repository_reject_link_traversal() {
    use std::{fs, os::unix::fs::symlink};
    let dir = Temp::new();
    let victim = dir.0.join("victim");
    fs::write(&victim, "original").unwrap();
    for i in 0..512 {
        symlink(
            &victim,
            dir.0.join(format!("out.tmp.{}.{i}", std::process::id())),
        )
        .unwrap();
    }
    babelea::bpack::write_atomic_bytes(&dir.0.join("out"), b"published").unwrap();
    assert_eq!(fs::read(&victim).unwrap(), b"original");
    assert_eq!(fs::read(dir.0.join("out")).unwrap(), b"published");
    let repo = dir.0.join("repo");
    let other = dir.0.join("other");
    fs::create_dir(&other).unwrap();
    symlink(&other, &repo).unwrap();
    assert!(babelea::neveremem::load_memory_repo(&repo).is_err());
    fs::remove_file(&repo).unwrap();
    fs::create_dir(&repo).unwrap();
    for item in ["entries", "archive", "index"] {
        symlink(&other, repo.join(item)).unwrap();
        assert!(babelea::neveremem::load_memory_repo(&repo).is_err());
        fs::remove_file(repo.join(item)).unwrap();
    }
}

#[test]
fn wand_drops_zero_surprisal_and_rejects_missing_attributes() {
    let mut shards = [
        build(&["atlas ships every crate from Turin."]),
        build(&["atlas sells lemons."]),
    ];
    shards.sort_by_key(|s| s.1[0]);
    let q = tok().encode_text("atlas");
    for (a, b) in [(0, 1), (1, 0)] {
        let hits = search_multi_shard_block_max_wand(
            &[(&shards[a].0, None), (&shards[b].0, None)],
            &q,
            None,
            1,
        )
        .0;
        assert!(hits.is_empty());
    }
    let (both, _) = build(&["atlas sells lemons.", "atlas ships every crate from Turin."]);
    assert!(both.search_block_max_wand(&q, None, None, 1).0.is_empty());
    let e = OverlayEngine::from_bpack(build(&["atlas ships every crate from Turin."]).0);
    for (query, expect) in [
        ("atlas", true),
        ("Where does atlas ship every crate from?", true),
        ("atlas rainfall", false),
        ("atlas orbital velocity", false),
    ] {
        assert_eq!(
            !e.stigmergic_pack(tok(), query, &[], 128, 8, 3).passthrough,
            expect
        );
    }
}

#[test]
fn compaction_cleans_staged_files_and_corrupt_tombs_fail_closed() {
    let (pack, _) = build(&["atlas ships every crate from Turin."]);
    let dir = Temp::new();
    let path = dir.0.join("base.bpack");
    std::fs::write(&path, pack.as_bytes()).unwrap();
    let mut eng = OverlayEngine::open(&path, None).unwrap();
    eng.upsert_fact(
        tok(),
        "extra data at the delta.",
        "local",
        None,
        vec![],
        None,
    )
    .unwrap();
    eng.compact_to_path(tok(), &dir.0.join("other.bpack"))
        .unwrap();
    drop(eng);
    for f in std::fs::read_dir(&dir.0).unwrap() {
        assert!(!f.unwrap().file_name().to_string_lossy().ends_with(".tmp"));
    }
    let side = path.with_extension("btomb");
    let mut live = OverlayEngine::open(&path, Some(&side)).unwrap();
    let mut corrupt = Tombstone::new(pack.num_facts()).to_bytes();
    corrupt[12] ^= 1;
    std::fs::write(&side, &corrupt).unwrap();
    assert!(Tombstone::for_pack(&path, &pack).is_err());
    assert!(OverlayEngine::open(&path, Some(&side)).is_err());
    assert!(live.sync_external_changes(tok()).is_err());
    assert!(live
        .tombstone_fact(pack.fact_meta_v2(0).unwrap().fact_id_hash)
        .is_err());
    assert_eq!(std::fs::read(&side).unwrap(), corrupt);
    let legacy = b"BTOMB\x00\x01\x00\x01\0\0\0\x01";
    std::fs::write(&side, legacy).unwrap();
    for err in [
        Tombstone::load_from_path(&side).unwrap_err(),
        Tombstone::for_pack(&path, &pack).unwrap_err(),
    ] {
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(err.to_string(), "unsupported legacy .btomb v1 sidecar: rebuild pack from source rather than deleting .btomb so tombstoned facts are not resurrected");
    }
    assert_eq!(std::fs::read(&side).unwrap(), legacy);
    std::fs::write(path.with_extension("btomb"), b"corrupt").unwrap();
    assert!(Tombstone::for_pack(&path, &pack).is_err());
}

#[test]
fn overlay_rejects_valid_tombstones_for_a_different_fact_count() {
    let (pack, _) = build(&["A single fact."]);
    let dir = Temp::new();
    let base = dir.0.join("base.bpack");
    let side = dir.0.join("base.btomb");
    std::fs::write(&base, pack.as_bytes()).unwrap();
    let mut live = OverlayEngine::open(&base, Some(&side)).unwrap();
    let mismatch = |err: std::io::Error| {
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(err.to_string(), "tombstone fact count mismatch");
    };
    for count in [0, pack.num_facts() + 1] {
        Tombstone::new(count).save_to_path(&side).unwrap();
        mismatch(live.sync_external_changes(tok()).unwrap_err());
        mismatch(OverlayEngine::open(&base, Some(&side)).err().unwrap());
    }
    let manifest = BmanifestV3::from(&Bmanifest {
        entries: vec![BmanifestEntry {
            shard_id: 0,
            level: 2,
            bpack_rel: "base.bpack".into(),
            btomb_rel: "base.btomb".into(),
        }],
        next_shard_id: 1,
        ..Default::default()
    });
    std::fs::write(base.with_extension("bmanifest"), manifest.encode().unwrap()).unwrap();
    mismatch(OverlayEngine::open(&base, None).err().unwrap());
    let primary = dir.0.join("primary.btomb");
    Tombstone::new(pack.num_facts())
        .save_to_path(&primary)
        .unwrap();
    mismatch(OverlayEngine::open(&base, Some(&primary)).err().unwrap());
}

#[test]
fn malformed_rpc_cannot_trigger_mutations_or_restore_privileges() {
    use babelea::serve::sigma_rpc::SigmaFeatureToggles;
    let mut eng = OverlayEngine::from_bpack(build(&["atlas ships every crate from Turin."]).0);
    for bad in ["[]", "12", "null", "false", r#""x""#] {
        for tool in ["babelea_compact", "babelea_neveremem_decay"] {
            for request in [
                format!(
                    r#"{{"jsonrpc":"2.0","method":"tools/call","id":3,"params":{{"name":"{tool}","arguments":{bad}}}}}"#
                ),
                format!(r#"{{"jsonrpc":"2.0","method":"{tool}","id":3,"params":{bad}}}"#),
            ] {
                assert!(handle_rpc_line(&mut eng, tok(), &request)
                    .unwrap()
                    .contains("-32602"));
            }
        }
    }
    for id in ["[]", "{}", "true"] {
        let line = format!(r#"{{"id":{id},"method":"babelea_compact"}}"#);
        assert!(handle_rpc_line(&mut eng, tok(), &line)
            .unwrap()
            .contains("-32600"));
    }
    let t = SigmaFeatureToggles::from_env_pairs([("BABELEA_SIGMA_BPROOF", "0")]);
    let overrides = parse_json(r#"{"bproof_verifier":true,"unsat_gate":false}"#).unwrap();
    let effective = t.with_json_overrides(Some(&overrides)).unwrap();
    assert!(!effective.bproof_verifier && !effective.unsat_gate);
}

#[test]
fn engine_proofs_check_constraints_trust_and_replaced_source() {
    let statements = [
        "Reactor.max_pressure <= 5 MPa",
        "Reactor.max_pressure >= 7 MPa",
        "Nothing measurable here.",
    ];

    let (bp, ids) = build(&statements);
    let dir = Temp::new();
    let path = dir.0.join("reactor.bpack");
    let src = path.with_extension("bsrc");
    std::fs::write(&path, bp.as_bytes()).unwrap();
    BsrcStore::write(&src, &statements.join("\n")).unwrap();
    let mut eng = OverlayEngine::open(&path, None).unwrap();
    let mut issue = |ids: &[u64], options: &str| {
        let args = parse_json(&format!(
            r#"{{"fact_ids":{ids:?},"as_of_day":20804,"default_span_trust_tier":4{options}}}"#
        ))
        .unwrap();
        handle_sigma_rpc_method(&mut eng, tok(), "babelea_issue_proof", &args)
    };
    let check = r#","unsat_checked":true"#;
    assert!(!issue(&ids, "")
        .unwrap()
        .get("unsat_checked")
        .unwrap()
        .as_bool()
        .unwrap());
    for sample in [&ids[..2], &ids[2..]] {
        assert!(!issue(sample, check)
            .unwrap()
            .get("unsat_checked")
            .unwrap()
            .as_bool()
            .unwrap());
    }
    let issued = issue(&ids[..1], check).unwrap();
    assert_eq!(issued.get("unsat_checked").unwrap().as_bool(), Some(true));
    let hex = issued.get("certificate_hex").unwrap().as_str().unwrap();
    let cert = BproofCertificate::from_bytes(&babelea::crypto::hex_decode(hex).unwrap()).unwrap();
    assert_eq!(cert.spans[0].trust_tier, TrustTier::L2Verified.as_u8());
    let args = parse_json(&format!(
        r#"{{"certificate_hex":"{hex}","require_unsat_checked":true}}"#
    ))
    .unwrap();
    let mut verify = || {
        handle_sigma_rpc_method(&mut eng, tok(), "babelea_verify_proof", &args)
            .unwrap()
            .get("valid")
            .unwrap()
            .as_bool()
            .unwrap()
    };
    assert!(verify());
    BsrcStore::write(&src, &statements.join(" ")).unwrap();
    assert!(!verify());
    BsrcStore::write(&src, &statements.join("\n").replace("5 MPa", "6 MPa")).unwrap();
    assert!(eng.proof_tree().is_err());
    for (method, args) in [
        (
            "babelea_issue_proof",
            parse_json(&format!(r#"{{"fact_ids":[{}]}}"#, ids[0])).unwrap(),
        ),
        ("babelea_verify_proof", args),
    ] {
        assert!(handle_sigma_rpc_method(&mut eng, tok(), method, &args).is_err());
    }
}

#[test]
fn dynamic_graph_and_scanner_definitions_and_unsupported_claims() {
    use babelea::code::{
        what_if::{CounterfactualWorkspace, SymbolMask},
        Symbol,
    };
    let mut workspace = CounterfactualWorkspace::new();
    for i in 0..650 {
        let name = format!("node_{i}");
        assert_eq!(
            workspace.add_symbol(Symbol {
                qualified: name.clone(),
                name,
                kind: "function",
                file: "src/main.rs".into(),
                line: i + 1,
                signature: String::new(),
                doc: None,
                is_test: false
            }),
            Some(i)
        );
    }
    workspace.add_call_edge_names("node_649", "node_590");
    let mut seed = SymbolMask::default();
    seed.set(590);
    assert!(workspace
        .transitive_reachability(seed, 1, false)
        .0
        .contains(649));
    let (bp, ids) = build(&["node_590 is defined in src/main.rs at line 591 as a function."]);
    let mut eng = OverlayEngine::from_bpack(bp);
    for req in [
        r#"{"symbol":"node_590"}"#.to_string(),
        format!(r#"{{"fact_id":"{}"}}"#, ids[0]),
    ] {
        let result = handle_sigma_rpc_method(
            &mut eng,
            tok(),
            "babelea_codex_locate",
            &parse_json(&req).unwrap(),
        )
        .unwrap();
        let loc = &result.get("file_locations").unwrap().as_arr().unwrap()[0];
        assert_eq!(loc.get("file").unwrap().as_str(), Some("src/main.rs"));
        assert_eq!(loc.get("line").unwrap().as_usize(), Some(591));
    }
    let args =
        parse_json(r#"{"draft_response":"Orchids grow on Mars.","spans":["Ferns grow here."]}"#)
            .unwrap();
    let result = handle_sigma_rpc_method(&mut eng, tok(), "babelea_verify_claims", &args).unwrap();
    assert_eq!(result.get("valid").unwrap().as_bool(), Some(false));
}

#[test]
fn single_domain_bloom_cannot_corroborate_itself() {
    use babelea::{
        federated::epistemic_diff::TrustTier as Tier, ingest::biba_manifest::domain_bloom64_mask,
    };
    for h in 1..4096 {
        let bloom = domain_bloom64_mask(h);
        assert_eq!(Tier::L0.effective_with_domain_bloom(bloom), Tier::L0);
    }
}

#[test]
fn hybrid_pack_returns_unused_knowledge_tokens_to_memory() {
    let mut e = OverlayEngine::from_bpack(build(&["An unrelated river."]).0);
    for i in 0..16 {
        e.memory_mut().add_turn(
            tok(),
            "s",
            i.to_string(),
            20001,
            "Zephyr supplies advance notice for all customers.",
        );
    }
    let full = e.hybrid_pack(tok(), "zephyr", None, &[], Some(0), 48, 1.0);
    assert!(full.memory_pack.total_tokens > 12);
    for ratio in [0.0, 0.1, 0.25] {
        let split = e.hybrid_pack(tok(), "zephyr", None, &[], Some(0), 48, ratio);
        assert_eq!(split.knowledge_pack.total_tokens, 0);
        assert_eq!(split.tokens, full.tokens);
    }
}

#[test]
fn cli_and_rpc_diff_and_merge_respect_sidecars() {
    use std::{fs, process::Command};
    let dir = Temp::new();
    let (pack, _) = build(&["Atlas is owned by Kai.", "Oranges grow in Spain."]);
    for name in ["old.bpack", "new.bpack"] {
        fs::write(dir.0.join(name), pack.as_bytes()).unwrap();
    }
    let mut eng = OverlayEngine::open(&dir.0.join("old.bpack"), None).unwrap();
    let request =
        parse_json(r#"{"old_bpack_path":"old.bpack","new_bpack_path":"new.bpack"}"#).unwrap();
    let mut rpc = || handle_sigma_rpc_method(&mut eng, tok(), "babelea_epistemic_diff", &request);
    let cli = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_babelea"))
            .current_dir(&dir.0)
            .args(args)
            .output()
            .unwrap()
    };
    let mut mask = Tombstone::new(pack.num_facts());
    mask.mark_dead(0);
    let side = dir.0.join("new.btomb");
    mask.save_to_path(&side).unwrap();
    let diff = ["diff", "old.bpack", "new.bpack"];
    let merge = ["merge", "old.bpack", "new.bpack", "old.bpack", "out.bpack"];
    assert_eq!(
        rpc().unwrap().get("retracted_count").unwrap().as_usize(),
        Some(1)
    );
    let out = cli(&diff);
    assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("retracted=1"));
    assert!(cli(&merge).status.success());
    let merged = Bpack::open(&dir.0.join("out.bpack")).unwrap();
    assert!(diff_bpacks(&pack, Some(&mask), &merged, None).is_empty());
    fs::write(&side, "bad").unwrap();
    assert!(rpc().is_err());
    for args in [&diff[..], &merge[..]] {
        assert!(!cli(args).status.success());
    }
}

#[test]
fn inline_proofs_are_detached_and_cannot_validate_as_engine_evidence() {
    let (pack, ids) = build(&["Real document."]);
    let mut engine = OverlayEngine::from_bpack(pack);
    engine.bind_proof_source(b"Real document.").unwrap();
    let args = |bound| {
        parse_json(&format!(r#"{{"check_engine_liveness":{bound},"bsrc_text":"Fake document.","spans":[{{"fact_id":"{}","byte_start":0,"byte_len":14,"trust_tier":3}}]}}"#,ids[0])).unwrap()
    };
    assert!(
        handle_sigma_rpc_method(&mut engine, tok(), "babelea_issue_proof", &args(true)).is_err()
    );
    let detached =
        handle_sigma_rpc_method(&mut engine, tok(), "babelea_issue_proof", &args(false)).unwrap();
    assert_eq!(
        detached.get("proof_mode").unwrap().as_str(),
        Some("detached")
    );
    let hex = detached.get("certificate_hex").unwrap().as_str().unwrap();
    let verify = parse_json(&format!(r#"{{"certificate_hex":"{hex}"}}"#)).unwrap();
    let report =
        handle_sigma_rpc_method(&mut engine, tok(), "babelea_verify_proof", &verify).unwrap();
    assert_eq!(report.get("valid").unwrap().as_bool(), Some(false));
}

#[test]
fn tombstone_wire_matches_bits_and_rejects_every_single_bit_error() {
    let mut rng = pbt::Gen(0xb70b3e5);
    let boundaries = [0, 1, 2, 63, 64, 65, 127, 128, 129, 255, 256, 257];
    for case in 0..128 {
        let n = boundaries
            .get(case)
            .copied()
            .unwrap_or_else(|| rng.next() as u32 % 1024);
        let mut bitmap = Tombstone::new(n);
        let mut bits = vec![false; n as usize];
        for _ in 0..n * 3 {
            let i = rng.next() as u32 % n;
            bits[i as usize] = rng.next() & 1 != 0;
            if bits[i as usize] {
                bitmap.mark_dead(i);
            } else {
                bitmap.revive(i);
            }
        }
        let mut bytes = bitmap.to_bytes();
        let decoded = Tombstone::from_bytes(&bytes).unwrap();
        assert_eq!(decoded.num_facts, n);
        assert_eq!(decoded.dead_count(), bits.iter().filter(|&&b| b).count());
        assert!((0..n).map(|i| decoded.is_dead(i)).eq(bits));
        assert_eq!(decoded.to_bytes(), bytes);
        for end in 0..bytes.len() {
            assert!(Tombstone::from_bytes(&bytes[..end]).is_err());
            for bit in 0..8 {
                bytes[end] ^= 1 << bit;
                assert!(
                    Tombstone::from_bytes(&bytes).is_err(),
                    "n={n}, byte={end}, bit={bit}"
                );
                bytes[end] ^= 1 << bit;
            }
        }
        bytes.push(rng.next() as u8);
        assert!(Tombstone::from_bytes(&bytes).is_err());
    }
    assert!(Tombstone::from_bytes(b"BTOMB\0\x01\0\0\0\0\0").is_err());
}

#[test]
fn source_slices_match_str_boundaries_and_recheck_changed_pages() {
    use std::io::{Seek, SeekFrom, Write};
    let dir = Temp::new();
    let path = dir.0.join("text.bsrc");
    let mut rng = pbt::Gen(0x8f24e93ca17);
    for _ in 0..32 {
        let mut text = String::from("head");
        for _ in 0..32 {
            let code = rng.next() as u32 % 0x110000;
            text.push(char::from_u32(code).unwrap_or('λ'));
        }
        BsrcStore::write(&path, &text).unwrap();
        let store = BsrcStore::open(&path).unwrap();
        assert_eq!(store.as_str(), text);
        let mut bytes = std::fs::read(&path).unwrap();
        assert_eq!(BsrcStore::from_bytes(bytes.clone()).unwrap().as_str(), text);
        for end in 0..bytes.len() {
            assert!(BsrcStore::from_bytes(bytes[..end].to_vec()).is_err());
        }
        bytes.push(rng.next() as u8);
        assert!(BsrcStore::from_bytes(bytes).is_err());
        for i in 0..=text.len() + 1 {
            for j in i..=text.len() + 1 {
                assert_eq!(
                    store.excerpt((i, j)),
                    text.get(i..j).filter(|s| !s.is_empty())
                );
            }
        }
        assert!(store.excerpt((1, usize::MAX)).is_none());
        let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(24 + 4)).unwrap();
        f.write_all(&[0xff]).unwrap();
        assert_eq!(store.excerpt((0, 4)), Some("head"));
        #[cfg(target_os = "linux")]
        assert!(store.as_str().is_empty());
        if store.as_str().is_empty() {
            assert!(store.excerpt((4, text.len())).is_none());
        } else {
            assert_eq!(store.as_str(), text);
        }
    }
}

fn shard(index: &MemoryIndex) -> MappedMemoryPack {
    MappedMemoryPack::from_bytes(index.to_bytes_with_tokenizer(&NaiveTokenizer)).unwrap()
}

#[test]
fn identical_named_reappend_moves_to_the_tail_across_flushes() {
    let mut all = MemoryIndex::new();
    let mut tail = MemoryIndex::new();
    let append = |idx: &mut MemoryIndex| idx.add_turn(&NaiveTokenizer, "s", "key", 21000, "zephyr");
    let old = append(&mut all);
    for id in ["a", "b", "c", "d"] {
        all.add_turn(&NaiveTokenizer, "s", id, 21000, "nearby note");
    }
    let first = shard(&all);
    append(&mut all);
    append(&mut tail);
    let compacted = shard(&all);
    let empty = MemoryIndex::new();
    let cfg = MemoryConfig {
        session_weight: 0.0,
        bridge_weight: 0.0,
        concept_weight: 0.0,
        coverage_weight: 0.0,
        ..Default::default()
    };
    for (shards, live) in [
        (&[][..], &all),
        (&[&first][..], &tail),
        (&[&compacted][..], &empty),
    ] {
        let hits =
            retrieve_and_pack_multi_shard(shards, live, &NaiveTokenizer, "zephyr", None, &cfg)
                .0
                .hits;
        let ids = hits
            .iter()
            .map(|hit| hit.turn_id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ids, ["key", "d", "c"]);
    }
    assert!(all.turn_view(old).is_none());
}

#[test]
fn newest_named_owner_precedes_scoring_and_neighbors_in_each_layout() {
    use babelea::memory::merge_bmem_shards;
    pbt::check("turn corrections", 0x584370a, 64, 24, |bytes| {
        let mut all = MemoryIndex::new();
        let mut tail = MemoryIndex::new();
        let mut shards = Vec::new();
        let mut add = |sid: &str, tid: &str, text: &str, flush: bool| {
            for index in [&mut all, &mut tail] {
                index.add_turn(&NaiveTokenizer, sid, tid, 21000, text);
            }
            if flush {
                shards.push(shard(&tail));
                tail = MemoryIndex::new();
            }
        };
        add("s", "k", "obsoletequartz", true);
        add("s", "", "dailyanchor", false);
        add("other", "k", "dailyanchor", false);
        for (i, &v) in bytes.iter().enumerate() {
            if v % 3 == 0 {
                add("s", "k", "obsoletequartz", v % 2 == 0);
            } else {
                add("s", &i.to_string(), "filler", v % 5 == 0);
            }
        }
        add("s", "", "dailyanchor", false);
        add("s", "k", "latestjasper", false);
        let disk = shard(&tail);
        let mut refs: Vec<_> = shards.iter().collect();
        refs.push(&disk);
        let merged =
            MappedMemoryPack::from_bytes(merge_bmem_shards(&refs, Some(&NaiveTokenizer)).unwrap())
                .unwrap();
        let empty = MemoryIndex::new();
        let cfg = MemoryConfig {
            budget_tokens: 512,
            ..Default::default()
        };
        for (mapped, live) in [
            (&[][..], &all),
            (&refs[..refs.len() - 1], &tail),
            (&refs[..], &empty),
            (&[&merged][..], &empty),
        ] {
            let query = |q| {
                retrieve_and_pack_multi_shard(mapped, live, &NaiveTokenizer, q, None, &cfg)
                    .0
                    .hits
            };
            if !query("obsoletequartz").is_empty() {
                return Err("stale seed");
            }
            let new = query("latestjasper");
            if !new.iter().any(|h| {
                h.session_id == "s"
                    && h.turn_id == "k"
                    && h.excerpt_tokens == NaiveTokenizer.encode_text("latestjasper")
            }) {
                return Err("missing replacement");
            }
            let around = query("dailyanchor");
            if around
                .iter()
                .any(|h| h.excerpt_tokens == NaiveTokenizer.encode_text("obsoletequartz"))
            {
                return Err("stale neighbor");
            }
            if around.iter().filter(|h| h.turn_id.is_empty()).count() != 2
                || !around
                    .iter()
                    .any(|h| h.session_id == "other" && h.turn_id == "k")
            {
                return Err("name collision");
            }
        }
        Ok(())
    });
}

#[test]
fn mapped_oov_distinct_top_two_match_exact_trigram_sets() {
    use babelea::memory::content_stems;
    let cfg = MemoryConfig {
        bridge_weight: 0.,
        session_weight: 0.,
        neighbor_weight: 0.,
        neighbor2_weight: 0.,
        concept_weight: 0.,
        budget_tokens: 4096,
        ..Default::default()
    };
    let grams = |s: &str| {
        s.as_bytes()
            .windows(3)
            .map(|w| [w[0], w[1], w[2]])
            .collect::<BTreeSet<_>>()
    };
    let mut rng = pbt::Gen(0xf1324b9);
    for trial in 0..128 {
        let query: String = (0..(7 + rng.next() % 18))
            .map(|_| (b'a' + (rng.next() % 8) as u8) as char)
            .chain(['x'])
            .collect();
        let mut words = vec![format!("{query}a"), format!("{query}z")];
        if trial % 4 != 0 {
            for _ in 0..24 {
                let mut c = query.clone();
                for _ in 0..(1 + rng.next() % 6) {
                    let pos = rng.next() as usize % c.len();
                    match rng.next() % 3 {
                        0 => c.insert(pos, 'q'),
                        1 => {
                            c.remove(pos);
                        }
                        _ => c.replace_range(pos..=pos, "z"),
                    }
                }
                words.push(c);
            }
        }
        let q = grams(&query);
        let mut score = Vec::new();
        let mut idx = [MemoryIndex::new(), MemoryIndex::new(), MemoryIndex::new()];
        for (i, word) in words.iter().enumerate() {
            let stems = content_stems(word);
            let [st] = stems.as_slice() else {
                continue;
            };
            if st == &query || st.len() < 3 {
                continue;
            }
            idx[i % 3].add_turn(&NaiveTokenizer, i.to_string(), st, 20000, word);
            if i == 0 {
                idx[2].add_turn(&NaiveTokenizer, "duplicate", st, 20000, word);
            }
            let g = grams(st);
            let gap = query.len().abs_diff(st.len());
            let sim = if gap <= 5 && (st.starts_with(&query) || query.starts_with(st)) {
                0.85
            } else if gap <= 3 && st.len() >= 4 {
                q.intersection(&g).count() as f64 / q.union(&g).count() as f64
            } else {
                0.
            };
            if sim >= 0.45 {
                score.push((st.clone(), sim));
            }
        }
        score.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        score.dedup_by(|a, b| a.0 == b.0);
        let expected = score
            .into_iter()
            .take(2)
            .map(|(k, _)| k)
            .collect::<BTreeSet<_>>();
        let packs = idx.each_ref().map(shard);
        let got = retrieve_and_pack_multi_shard(
            &packs.each_ref(),
            &MemoryIndex::new(),
            &NaiveTokenizer,
            &query,
            None,
            &cfg,
        )
        .0;
        assert_eq!(
            got.hits
                .into_iter()
                .map(|h| h.turn_id)
                .collect::<BTreeSet<_>>(),
            expected,
            "{query}"
        );
    }
}

#[test]
fn rare_bridge_reaches_a_shard_without_the_query() {
    let mut live = MemoryIndex::new();
    let parts = [
        "quartz lattice",
        "lattice destination",
        "unrelated material",
    ];
    let shards = parts.map(|text| {
        let mut part = MemoryIndex::new();
        for index in [&mut part, &mut live] {
            index.add_turn(&NaiveTokenizer, text, text, 20000, text);
        }
        shard(&part)
    });
    let cfg = MemoryConfig::default();
    let target = |p: babelea::memory::MemoryPack| p.hits.iter().any(|h| h.turn_id == parts[1]);
    assert!(target(live.retrieve_and_pack(
        &NaiveTokenizer,
        "quartz",
        &cfg
    )));
    assert!(target(
        retrieve_and_pack_multi_shard(
            &shards.each_ref(),
            &MemoryIndex::new(),
            &NaiveTokenizer,
            "quartz",
            None,
            &cfg
        )
        .0
    ));
}

#[test]
fn empty_merkle_tree_has_one_verifiable_leaf() {
    let tree = BsrcMerkleTree::build(b"");
    assert_eq!(tree.num_pages(), 1);
    assert_eq!(
        tree.root(),
        babelea::serve::bproof::compute_bsrc_merkle_root(b"")
    );
    let proof = tree.prove_span(0, 0).unwrap();
    assert!(proof.verify_against_source(b"", &tree.root()));
    assert!(!proof.verify_against_source(b"x", &tree.root()));
    assert!(tree.prove_span(0, 1).is_err());
}

mod overlay_model {
    use babelea::{
        fact::{fact_id_for, fact_id_for_source},
        federated::PackDomain,
        memory::MemoryConfig,
        overlay::OverlayEngine as Engine,
        tokenizer::{O200kTokenizer, Tokenizer},
    };
    use std::{
        fs::{self, OpenOptions},
        io::Write,
        path::PathBuf,
        sync::Arc,
    };
    // A chronological, in-memory model only. No WAL, shards, ranking, tokenization or scheduling.
    const FACTS: [&str; 6] = [
        "Orchid basalt lighthouse.",
        "Orchid midnight copper.",
        "Orchid crimson meadow.",
        "Orchid silver compass.",
        "Albert Einstein was born in Ulm.",
        "Ulm is located in Germany.",
    ];
    const CONCLUSION: &str = "Albert Einstein was born in Germany.";
    const PEER: &str = "Sapphire kestrel observatory.";
    type Row = (i64, String, String, String);
    #[derive(Default, Debug)]
    struct Model {
        live: [bool; 6],
        turns: Vec<Row>,
        peer: bool,
    }
    impl Model {
        fn put(&mut self, k: usize) {
            self.live[k] = true
        }
        fn remove(&mut self, k: usize) -> bool {
            std::mem::take(&mut self.live[k])
        }
        fn append(&mut self, row: Row) {
            if !row.2.is_empty() {
                self.turns
                    .retain(|r| (r.1.as_str(), r.2.as_str()) != (row.1.as_str(), row.2.as_str()));
            }
            self.turns.push(row)
        }
        fn conclusion(&self) -> bool {
            self.live[4] && self.live[5]
        }
        fn orchid(&self) -> Vec<usize> {
            (0..4).filter(|&k| self.live[k]).collect()
        }
    }
    fn row(c: char) -> Row {
        let (sid, tid, text) = match c {
            '1' => ("s", "k", "marigold ruby"),
            '2' => ("s", "k", "marigold sapphire"),
            '3' => ("s", "", "marigold lavender"),
            '4' => ("t", "k", "marigold amber"),
            '5' => ("s", "", "marigold lilac"),
            '6' => ("s", "k", "marigold topaz"),
            _ => unreachable!(),
        };
        (21000, sid.into(), tid.into(), text.into())
    }

    type Check = Result<(), String>;
    struct Fixture {
        t: Arc<O200kTokenizer>,
        root: PathBuf,
        ids: Vec<u64>,
        derived: u64,
        peer: u64,
    }
    fn open(l: &Fixture) -> Engine {
        Engine::open_with_wal(
            &l.root.join("a.bpack"),
            Some(&l.root.join("a.btomb")),
            Some(&l.root.join("a.blog")),
            l.t.as_ref(),
        )
        .unwrap()
    }
    fn mount(l: &Fixture, e: &mut Engine) {
        e.add_peer_mount(
            "peer",
            PackDomain::Knowledge,
            Engine::open(&l.root.join("p.bpack"), None).unwrap(),
        );
    }
    fn observe(l: &Fixture, e: &Engine, m: &Model, complete: bool, check_peer: bool) -> Check {
        let t = l.t.as_ref();
        for (i, &id) in l.ids.iter().enumerate() {
            if e.is_fact_alive(id) != m.live[i] {
                return Err(format!(
                    "direct-{}",
                    if m.live[i] { "lost" } else { "resurrected" }
                ));
            }
        }
        let hits = e.search(t, "Orchid", &[], None, 64).0;
        let mut found = hits
            .iter()
            .filter_map(|h| {
                l.ids
                    .iter()
                    .position(|id| *id == h.fact_id)
                    .filter(|&k| k < 4)
            })
            .collect::<Vec<_>>();
        found.sort();
        if found != m.orchid() {
            return Err("search-live-set".into());
        }
        if e.total_memory_turns() != m.turns.len() {
            return Err("logical-turn-count".into());
        }
        let mut actual = Model::default();
        // Inspect physical rows independently of the engine's ranking.
        for sh in e.memory_shards() {
            for i in 0..sh.num_turns() {
                let (day, sid, tid, txt) = sh.bmem.turn_view(i).unwrap();
                actual.append((day, sid.into(), tid.into(), txt.into()));
            }
        }
        for i in 0..e.memory().len() {
            if let Some((day, sid, tid, txt)) = e.memory().turn_view(i) {
                actual.append((day, sid.into(), tid.into(), txt.into()));
            }
        }
        if actual.turns != m.turns {
            return Err(if actual.turns.len() > m.turns.len() {
                "turn-duplicated"
            } else if actual.turns.len() < m.turns.len() {
                "turn-lost"
            } else if actual.turns.iter().all(|r| m.turns.contains(r)) {
                "turn-order"
            } else {
                "turn-stale"
            }
            .into());
        }
        let mem = e.memory_pack(
            t,
            "marigold",
            None,
            &MemoryConfig {
                budget_tokens: 8192,
                max_excerpt_tokens: 64,
                ..Default::default()
            },
        );
        let mut seen = mem
            .hits
            .iter()
            .map(|h| {
                (
                    h.session_id.clone(),
                    h.turn_id.clone(),
                    t.decode(&h.excerpt_tokens),
                )
            })
            .collect::<Vec<_>>();
        let mut want = m
            .turns
            .iter()
            .map(|(_, s, k, txt)| (s.clone(), k.clone(), txt.clone()))
            .collect::<Vec<_>>();
        seen.sort();
        want.sort();
        if seen != want {
            return Err("memory-pack".into());
        }
        if m.peer {
            if e.peer_mounts().len() != 1
                || e.is_fact_alive(l.peer)
                || !e.peer_mounts()[0].2.is_fact_alive(l.peer)
            {
                return Err("peer-isolation".into());
            }
            if check_peer || complete {
                let p = e.stigmergic_pack(t, "Sapphire kestrel observatory", &[], 256, 8, 2);
                if !p.activated_shards.iter().any(|(s, _, _)| s == "peer") {
                    return Err("peer-recall".into());
                }
            }
        }
        let d = e.is_fact_alive(l.derived);
        if !m.conclusion()
            && e.search(t, CONCLUSION, &[], None, 64)
                .0
                .iter()
                .any(|h| h.fact_id == l.derived)
        {
            return Err("unsupported search hit".into());
        }
        if d && !m.conclusion() {
            return Err(if complete {
                "derived-stale-compacted"
            } else {
                "derived-stale"
            }
            .into());
        }
        if complete && !d && m.conclusion() {
            return Err("derived-missing-compacted".into());
        }
        Ok(())
    }
    fn run(l: &Fixture, seq: &str) -> Result<usize, (usize, String)> {
        let t = l.t.as_ref();
        if l.root.exists() {
            fs::remove_dir_all(&l.root).unwrap()
        }
        fs::create_dir_all(&l.root).unwrap();
        let base = l.root.join("a.bpack");
        let wal = l.root.join("a.blog");
        Engine::ensure_bpack_exists(&base, t).unwrap();
        let mut e = open(l);
        let mut m = Model::default();
        let mut external = false;
        for (i, c) in seq.chars().enumerate() {
            let mut complete = false;
            match c {
                'I' | 'X' => {
                    let mut other = open(l);
                    if c == 'I' {
                        other
                            .upsert_fact(t, FACTS[0], "main", None, vec![], None)
                            .unwrap();
                        m.put(0);
                    } else {
                        assert_eq!(
                            other.tombstone_fact_synced(t, l.ids[0]).unwrap(),
                            m.remove(0)
                        );
                    }
                    external = true;
                }
                'a'..='f' => {
                    let k = c as usize - 'a' as usize;
                    let ids = e
                        .upsert_fact(t, FACTS[k], "main", None, vec![], None)
                        .unwrap();
                    assert_eq!(ids[0], l.ids[k]);
                    m.put(k);
                }
                'A'..='F' => {
                    let k = c as usize - 'A' as usize;
                    let removed = if i % 2 == 0 {
                        e.tombstone_fact_synced(t, l.ids[k])
                    } else {
                        e.tombstone_fact(l.ids[k])
                    }
                    .unwrap();
                    if m.remove(k) != removed {
                        return Err((i + 1, "delete-ack".into()));
                    }
                }
                '1'..='5' | 'u' | 'v' => {
                    let r = row(if c == 'u' {
                        '6'
                    } else if c == 'v' {
                        '5'
                    } else {
                        c
                    });
                    // An exact named retry is not a new event in the chronological log.
                    let retry = !r.2.is_empty() && m.turns.contains(&r);
                    let before = retry.then(|| fs::read(&wal).unwrap());
                    if matches!(c, 'u' | 'v') {
                        let mut sibling = open(l);
                        sibling
                            .append_memory_turn(t, &r.1, &r.2, r.0, &r.3)
                            .unwrap();
                        external = true;
                    } else {
                        e.append_memory_turn(t, &r.1, &r.2, r.0, &r.3).unwrap();
                    }
                    if let Some(bytes) = before {
                        assert_eq!(fs::read(&wal).unwrap(), bytes, "retry wrote WAL");
                    } else {
                        m.append(r);
                    }
                }
                'm' => {
                    e.flush_memory_shard(t).unwrap();
                }
                'g' => {
                    e.flush_delta_shard(t).unwrap();
                }
                'k' => {
                    e.sync_external_changes(t).unwrap();
                    e.compact_to_path(t, &base).unwrap();
                    complete = true;
                }
                'r' | 'x' | 'y' => {
                    drop(e);
                    // Torn record recovery requires a committed WAL header.
                    if c != 'r' && !wal.exists() {
                        fs::write(&wal, b"BWAL\0\x01\0\0").unwrap();
                    }
                    let old = fs::metadata(&wal).map_or(0, |s| s.len());
                    if c != 'r' {
                        let mut f = OpenOptions::new()
                            .append(true)
                            .create(true)
                            .open(&wal)
                            .unwrap();
                        f.write_all(if c == 'x' {
                            &[63, 0, 0]
                        } else {
                            &[99, 0, 0, 0, 1, 2, 3]
                        })
                        .unwrap();
                    }
                    e = open(l);
                    if c != 'r' && fs::metadata(&wal).unwrap().len() != old {
                        return Err((i + 1, "torn-length".into()));
                    }
                    if m.peer {
                        mount(l, &mut e)
                    }
                }
                'p' => {
                    if !m.peer {
                        let path = l.root.join("p.bpack");
                        Engine::ensure_bpack_exists(&path, t).unwrap();
                        let mut p = Engine::open(&path, None).unwrap();
                        p.upsert_fact(t, PEER, "peer", None, vec![], None).unwrap();
                        p.compact_to_path(t, &path).unwrap();
                        mount(l, &mut e);
                        m.peer = true;
                    }
                }
                _ => panic!("unknown operation {c}"),
            }
            if external {
                e.sync_external_changes(t).unwrap();
                external = false
            }
            let result = observe(l, &e, &m, complete, c == 'p');
            if let Err(err) = result {
                return Err((i + 1, err));
            }
        }
        Ok(seq.len())
    }
    fn check_sequences(sequences: &[String]) {
        let t = super::shared_tokenizer().clone();
        let dir = super::Temp::new();
        let id = |s: &str, p: &str| fact_id_for_source(&t.encode_fact(s), p, None);
        let l = Fixture {
            root: dir.0.join("store"),
            ids: FACTS.iter().map(|s| id(s, "main")).collect(),
            derived: fact_id_for(&t.encode_fact(CONCLUSION)),
            peer: id(PEER, "peer"),
            t,
        };
        for seq in sequences {
            if let Err((step, error)) = run(&l, seq) {
                panic!("{error} after {} (sequence {seq})", &seq[..step]);
            }
        }
    }

    // I/X and u/v write through a sibling, g/m flush,
    // k compacts, r reopens, x/y tear the tail and p mounts an isolated peer.
    #[test]
    fn regression_traces() {
        check_sequences(
            &[
                "kIaAr", "kIAr", "akXar", "ku1r", "ku5gr", "efErk", "efkErk", "ekfErk",
            ]
            .map(String::from),
        );
    }

    #[test]
    fn differential_lifecycle() {
        let mut cases = Vec::new();
        const CASES_PER_ALPHABET: usize = if cfg!(debug_assertions) { 16 } else { 32 };
        let mut seed = 0xe130cafe_u64;
        for (_, alphabet) in [
            ("local", "abcdabcdABCD12345123mgkrxypk"),
            ("sibling", "abAB1234512345uvuvmgkrxypk"),
            ("relation", "efefEFefgkrrx12mp"),
        ] {
            for _ in 0..CASES_PER_ALPHABET {
                let mut seq = String::new();
                for _ in 0..24 {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seq.push(alphabet.as_bytes()[seed as usize % alphabet.len()] as char);
                }
                seq.push_str("kr");
                cases.push(seq);
            }
        }
        // Each worker has a separate directory and shares only the immutable BPE.
        std::thread::scope(|scope| {
            for chunk in cases.chunks(CASES_PER_ALPHABET / 2) {
                scope.spawn(move || check_sequences(chunk));
            }
        });
    }
}

#[test]
fn mapped_alternate_paths_revive_without_persisting_virtual_deletes() {
    use babelea::fact::fact_id_for;
    let dir = Temp::new();
    let base = dir.0.join("support.bpack");
    let tomb = dir.0.join("support.btomb");
    let wal = dir.0.join("support.bwal");
    let open =
        || OverlayEngine::open_or_create_with_wal(&base, Some(&tomb), Some(&wal), tok()).unwrap();
    let put = |e: &mut OverlayEngine, text: &str| {
        e.upsert_fact(tok(), text, "atlas", None, vec![], None)
            .unwrap()[0]
    };
    let mut e = open();
    let mut cfg = e.lsm_config();
    cfg.max_shard_facts = 2;
    e.set_lsm_config(cfg);
    put(&mut e, "Ada was born in Avon.");
    let direct = put(&mut e, "Avon is located in Albion.");
    put(&mut e, "Avon is located in Kent.");
    let second = put(&mut e, "Kent is located in Albion.");
    e.compact_to_path(tok(), &base).unwrap();
    assert!(e.num_shards() > 1);
    let id = fact_id_for(&tok().encode_fact("Ada was born in Albion."));
    assert!(e.is_fact_alive(id));
    assert!(e.tombstone_fact(direct).unwrap());
    assert!(e.is_fact_alive(id));
    let mut peer = open();
    let (hits, stats) = peer.search(tok(), "Ada Albion", &[], None, 16);
    assert!(hits.iter().any(|h| h.fact_id == id));
    let (sh, d) = peer.find_shard_location(id).unwrap();
    assert!(e.tombstone_fact_synced(tok(), second).unwrap());
    assert!(peer.sync_external_changes(tok()).unwrap());
    assert!(!peer.is_fact_alive(id));
    assert!(!peer.shards()[sh].tombstone.is_dead(d));
    assert!(!peer
        .pack_hits(tok(), &hits, 512, 0.0, stats)
        .hits
        .iter()
        .any(|h| h.fact_id == id));
    assert_eq!(peer.stats().base_live, 3);
    drop(peer);
    drop(e);
    let mut e = open();
    assert!(!e.is_fact_alive(id));
    put(&mut e, "Kent is located in Albion.");
    assert!(e.is_fact_alive(id));
    e.flush_delta_shard(tok()).unwrap();
    assert!(open().is_fact_alive(id));
    e.compact_to_path(tok(), &base).unwrap();
    assert!(e.tombstone_fact(second).unwrap());
    assert!(!e.is_fact_alive(id));
    assert!(!open().is_fact_alive(id));
}

#[test]
fn external_sidecar_alone_retracts_terminal_and_transitive_conclusions() {
    use babelea::fact::fact_id_for;
    let dir = Temp::new();
    let base = dir.0.join("side.bpack");
    let tomb = dir.0.join("side.btomb");
    let mut e = OverlayEngine::open_or_create_with_wal(&base, Some(&tomb), None, tok()).unwrap();
    let mut ids = Vec::new();
    for text in [
        "Aria is a citizen of France.",
        "The capital of France is Paris.",
        "Core depends on Parser.",
        "Parser depends on Lexer.",
        "Lexer is unavailable.",
    ] {
        ids.push(
            e.upsert_fact(tok(), text, "main", None, vec![], None)
                .unwrap()[0],
        );
    }
    e.compact_to_path(tok(), &base).unwrap();
    let derived = [
        "Aria is a citizen of France, whose capital is Paris.",
        "Core depends on Lexer.",
        "Core cannot be satisfied because Lexer is unavailable.",
    ]
    .map(|s| fact_id_for(&tok().encode_fact(s)));
    for id in derived {
        assert!(e.is_fact_alive(id));
    }
    let mut mask = Tombstone::new(e.base().num_facts());
    mask.mark_dead(e.find_base_dense_id(ids[1]).unwrap());
    mask.mark_dead(e.find_base_dense_id(ids[3]).unwrap());
    mask.save_to_path(&tomb).unwrap();
    assert!(e.sync_external_changes(tok()).unwrap());
    let reopened = OverlayEngine::open(&base, Some(&tomb)).unwrap();
    for id in derived {
        assert!(!e.is_fact_alive(id));
        assert!(!reopened.is_fact_alive(id));
    }
    assert_eq!(Tombstone::load_from_path(&tomb).unwrap().dead_count(), 2);
}

mod overlay_support {
    use super::*;
    use babelea::fact::fact_id_for;

    const BIRTH: &str = "Ada was born in Lutetia.";
    const LOCATION: &str = "Lutetia is located in RomanRealm.";
    const CONCLUSION: &str = "Ada was born in RomanRealm.";

    fn put(e: &mut OverlayEngine, text: &str) -> u64 {
        e.upsert_fact(tok(), text, "test", None, vec![], None)
            .unwrap()[0]
    }
    fn derived(text: &str) -> u64 {
        fact_id_for(&tok().encode_fact(text))
    }
    fn open(base: &std::path::Path) -> OverlayEngine {
        OverlayEngine::open_or_create_with_wal(
            base,
            Some(&base.with_extension("btomb")),
            None,
            tok(),
        )
        .unwrap()
    }
    fn flush_pair(e: &mut OverlayEngine) {
        let mut cfg = e.lsm_config();
        cfg.tier_merge_fanout = 2;
        cfg.size_tier_ratio = 1;
        e.set_lsm_config(cfg);
        for text in ["First unrelated entry.", "Second unrelated entry."] {
            put(e, text);
            e.flush_delta_shard(tok()).unwrap();
        }
    }

    #[test]
    fn partial_tier_merge_preserves_cross_shard_retraction() {
        // Split an already materialized chain so only its second premise
        // lives in the small partition eligible for a partial merge.
        let (full, ids) = build(&[BIRTH, LOCATION, "Red.", "Green.", "Blue."]);
        let mut exclude = Tombstone::new(full.num_facts());
        exclude.mark_dead(
            (0..full.num_facts())
                .find(|&d| full.fact_meta_v2(d).unwrap().fact_id_hash == ids[1])
                .unwrap(),
        );
        let large = babelea::bpack::merge_bpacks_to_bytes(
            &[(&full, Some(&exclude))],
            &BuildOptions::default(),
        )
        .unwrap();
        let (small, _) = build(&[LOCATION]);
        for tier in [TrustTier::L2Verified, TrustTier::L1Corroborated] {
            let dir = Temp::new();
            let base = dir.0.join("0.bpack");
            std::fs::write(&base, &large).unwrap();
            std::fs::write(dir.0.join("1.bpack"), small.as_bytes()).unwrap();
            let mut manifest = BmanifestV3::from(&Bmanifest {
                entries: (0..2)
                    .map(|shard_id| BmanifestEntry {
                        shard_id,
                        level: 2,
                        bpack_rel: format!("{shard_id}.bpack"),
                        btomb_rel: format!("{shard_id}.btomb"),
                    })
                    .collect(),
                next_shard_id: 2,
                ..Default::default()
            });
            let large_n = Bpack::from_bytes(large.clone()).unwrap().num_facts();
            Tombstone::new(large_n)
                .save_to_path(&dir.0.join("0.btomb"))
                .unwrap();
            Tombstone::new(small.num_facts())
                .save_to_path(&dir.0.join("1.btomb"))
                .unwrap();
            manifest.entries[0].trust_tier = tier;
            std::fs::write(base.with_extension("bmanifest"), manifest.encode().unwrap()).unwrap();
            let mut e = open(&base);
            let id = derived(CONCLUSION);
            assert_eq!(e.find_shard_location(id).unwrap().0, 0);
            assert_eq!(e.find_shard_location(ids[1]).unwrap().0, 1);
            assert!(e.tombstone_fact(ids[1]).unwrap());
            assert!(!e.is_fact_alive(id));
            flush_pair(&mut e);
            assert!(!e.is_fact_alive(id));
            assert!(!open(&base).is_fact_alive(id));
            if tier == TrustTier::L2Verified {
                assert_eq!(e.num_shards(), 1);
            } else {
                assert_eq!(
                    e.shard_trust_tiers(),
                    [tier, TrustTier::L2Verified, TrustTier::L2Verified]
                );
                assert!(dir.0.join("1.btomb").exists());
            }
            e.compact_to_path(tok(), &base).unwrap();
            assert!(!open(&base).is_fact_alive(id));
        }
    }

    #[test]
    fn tier_merge_regenerates_unblocked_conclusion() {
        let dir = Temp::new();
        let base = dir.0.join("a.bpack");
        let mut e = open(&base);
        let direct = put(&mut e, CONCLUSION);
        put(&mut e, BIRTH);
        put(&mut e, LOCATION);
        e.compact_to_path(tok(), &base).unwrap();
        assert!(!e.is_fact_alive(derived(CONCLUSION)));
        assert!(e.tombstone_fact(direct).unwrap());
        flush_pair(&mut e);
        let reopened = open(&base);
        assert!(!reopened.is_fact_alive(direct));
        assert!(reopened.is_fact_alive(derived(CONCLUSION)));
    }

    #[test]
    fn direct_assertion_cannot_revive_a_retracted_duplicate() {
        let dir = Temp::new();
        let base = dir.0.join("a.bpack");
        let mut e = open(&base);
        put(&mut e, BIRTH);
        let premise = put(&mut e, LOCATION);
        e.compact_to_path(tok(), &base).unwrap();
        assert!(e.is_fact_alive(derived(CONCLUSION)));
        assert!(e.tombstone_fact(premise).unwrap());
        let direct = put(&mut e, CONCLUSION);
        let check = |e: &OverlayEngine, count| {
            assert!(e.is_fact_alive(direct));
            assert!(!e.is_fact_alive(derived(CONCLUSION)));
            assert_eq!(e.stats().total_live, count);
        };
        check(&e, 2);
        put(&mut e, LOCATION);
        check(&e, 3);
        e.compact_to_path(tok(), &base).unwrap();
        check(&open(&base), 3);
    }

    #[test]
    fn direct_terminal_statement_blocks_a_surviving_path() {
        let dir = Temp::new();
        let base = dir.0.join("a.bpack");
        let mut e = open(&base);
        let text = "Aria is a citizen of France, whose capital is Paris.";
        put(&mut e, "Aria is a citizen of France.");
        put(&mut e, "The capital of France is Paris.");
        let unrelated = put(&mut e, LOCATION);
        e.compact_to_path(tok(), &base).unwrap();
        assert!(e.tombstone_fact(unrelated).unwrap());
        assert!(e.is_fact_alive(derived(text)));
        let direct = put(&mut e, text);
        assert!(e.is_fact_alive(direct));
        assert!(!e.is_fact_alive(derived(text)));
        e.compact_to_path(tok(), &base).unwrap();
        assert!(!open(&base).is_fact_alive(derived(text)));
    }

    #[test]
    fn expired_relation_cannot_support_a_modern_conclusion() {
        for mapped in [false, true] {
            let dir = Temp::new();
            let base = dir.0.join("a.bpack");
            let mut e = open(&base);
            let historical = "Lutetia is located in RomanRealm (until 476).";
            put(&mut e, BIRTH);
            let modern = put(&mut e, LOCATION);
            if mapped {
                put(&mut e, historical);
            }
            e.compact_to_path(tok(), &base).unwrap();
            if !mapped {
                put(&mut e, historical);
            }
            assert!(e.is_fact_alive(derived(CONCLUSION)));
            assert!(e.tombstone_fact(modern).unwrap());
            assert!(!e.is_fact_alive(derived(CONCLUSION)));
            e.compact_to_path(tok(), &base).unwrap();
            assert!(!open(&base).is_fact_alive(derived(CONCLUSION)));
        }
    }

    #[test]
    fn replay_uses_recorded_day_before_pack_name() {
        // Alphabetical order would ingest the newer birthplace first, then
        // derive against the old location on a day it was still valid.
        let dir = Temp::new();
        let base = dir.0.join("a.bpack");
        let mut store = Store::new();
        let mut index = Index::new();
        for (pack, day, text) in [
            (
                "z",
                10_000,
                "Lutetia is located in RomanRealm (until 2000).",
            ),
            ("a", 20_000, BIRTH),
            ("a", 20_000, LOCATION),
        ] {
            ingest_raw_facts(
                &mut store,
                &mut index,
                tok(),
                &[RawFact {
                    statement: text.into(),
                    source_span: (0, 0),
                    aliases: vec![],
                    title: None,
                }],
                pack,
                day,
            );
        }
        let modern = babelea::fact::fact_id_for_source(&tok().encode_fact(LOCATION), "a", None);
        std::fs::write(
            &base,
            compile_to_bytes(&store, &index, tok(), &BuildOptions::default()),
        )
        .unwrap();
        let mut e = open(&base);
        assert!(e.is_fact_alive(derived(CONCLUSION)));
        assert!(e.tombstone_fact(modern).unwrap());
        assert!(!e.is_fact_alive(derived(CONCLUSION)));
        e.compact_to_path(tok(), &base).unwrap();
        assert!(!open(&base).is_fact_alive(derived(CONCLUSION)));
    }

    #[test]
    fn unrelated_delta_delete_preserves_mapped_premise() {
        let dir = Temp::new();
        let base = dir.0.join("a.bpack");
        let mut e = open(&base);
        put(&mut e, BIRTH);
        let mapped = put(&mut e, LOCATION);
        e.compact_to_path(tok(), &base).unwrap();
        put(&mut e, "RomanRealm is located in Europe.");
        // Materialize the cross-shard conclusion before deleting an unrelated live fact.
        e.flush_delta_shard(tok()).unwrap();
        let unrelated = put(&mut e, "A separate note.");
        let conclusion = derived("Lutetia is located in Europe.");
        assert!(e.find_shard_location(mapped).is_some());
        assert!(e.find_shard_location(conclusion).is_some());
        assert!(e.tombstone_fact(unrelated).unwrap());
        assert!(e.is_fact_alive(conclusion));
        assert!(e.is_fact_alive(derived("Ada was born in Europe.")));
        assert!(e.tombstone_fact(mapped).unwrap());
        assert!(!e.is_fact_alive(conclusion));
    }
}

#[test]
fn multi_shard_ranking_and_budget_packing_match_exhaustive_selection() {
    use babelea::{
        overlay::{OverlayHit, OverlaySource},
        text_norm::DedupSignature,
    };
    let groups = [
        [
            "Orchid router monitors the gateway.",
            "Orchid router monitors the gateway daily.",
            "Stripe billing webhook.",
            "Stale Orchid secret.",
        ],
        [
            "Orchid router does not monitor the gateway.",
            "Vega router reports latency.",
            "カメラのストラップです。",
            "Orchid cache records latency.",
        ],
        [
            "Orchid router records 30 events.",
            "Orchid router records 31 events.",
            "Orchid cache never fails.",
            "Vega gateway logs.",
        ],
    ];
    let mut stale = 0;
    let mut layouts = vec![];
    for order in [[0, 1, 2], [2, 0, 1]] {
        let dir = Temp::new();
        let mut manifest = BmanifestV3::from(&Bmanifest {
            next_shard_id: 3,
            entries: (0..3)
                .map(|shard_id| BmanifestEntry {
                    shard_id,
                    level: 2,
                    bpack_rel: format!("{shard_id}.bpack"),
                    btomb_rel: format!("{shard_id}.btomb"),
                })
                .collect(),
            ..Default::default()
        });
        for (entry, i) in manifest.entries.iter_mut().zip(order) {
            let (pack, ids) = build(&groups[i]);
            std::fs::write(dir.0.join(&entry.bpack_rel), pack.as_bytes()).unwrap();
            if i == 0 {
                stale = ids[3];
                let mut tomb = Tombstone::new(pack.num_facts());
                let d = (0..pack.num_facts())
                    .find(|&d| pack.fact_meta_v2(d).unwrap().fact_id_hash == stale)
                    .unwrap();
                tomb.mark_dead(d);
                tomb.save_to_path(&dir.0.join(&entry.btomb_rel)).unwrap();
            } else {
                entry.btomb_rel.clear();
                if i == 2 {
                    entry.trust_tier = TrustTier::L1Corroborated;
                }
            }
        }
        std::fs::write(dir.0.join("0.bmanifest"), manifest.encode().unwrap()).unwrap();
        let mut engine = OverlayEngine::open(&dir.0.join("0.bpack"), None).unwrap();
        for text in [
            "Orchid cache reports latency.",
            "Orchid router records 31 events today.",
            "バックアップを毎晩実行します。",
            "Vega reports 30 events.",
        ] {
            engine
                .upsert_fact(tok(), text, "live", None, vec![], None)
                .unwrap();
        }
        layouts.push((engine, dir));
    }
    let engine = &layouts[0].0;
    let oracle = &layouts[1].0;
    let key = |h: &OverlayHit| {
        (
            h.fact_id,
            h.score.to_bits(),
            h.anchor_matched,
            h.source == OverlaySource::Delta,
        )
    };
    let mut rng = pbt::Gen(0x0f02_abcd);
    let queries = [
        "Orchid router",
        "Vega",
        "backup",
        "Stripe billing",
        "Orchid",
        "latency",
        "absentxyz",
        "オーキッド",
    ];
    let mut saw_phonetic = false;
    let mut saw_anchor = false;
    for i in 0..160 {
        let query = queries[i % queries.len()];
        let mask = [
            u8::MAX,
            TrustTier::L1Corroborated.bit_mask(),
            TrustTier::L2Verified.bit_mask(),
        ][rng.next() as usize % 3];
        let anchors = match rng.next() % 4 {
            0 => vec![],
            1 => vec![" router".into()],
            2 => vec!["Orchid".into(), " cache".into()],
            _ => vec!["absentxyz".into()],
        };
        // With anchors the mapped candidate window is at least 32, so all
        // shards fit even at k=1. Keep that same window without anchors.
        let k = if anchors.is_empty() {
            32
        } else {
            rng.next() as usize % 12
        };
        let full = oracle
            .search_with_trust_mask(tok(), query, &anchors, None, mask, 64)
            .0;
        let (mut hits, stats) = if mask == u8::MAX {
            engine.search(tok(), query, &anchors, None, k)
        } else {
            engine.search_with_trust_mask(tok(), query, &anchors, None, mask, k)
        };
        assert!(
            hits.iter().map(key).eq(full.iter().take(k).map(key)),
            "{query} {mask} {k}"
        );
        for (h, expected) in hits.iter().zip(&full) {
            assert_ne!(h.fact_id, stale);
            assert_ne!(engine.hit_provenance(h).2.bit_mask() & mask, 0);
            assert_eq!(engine.hit_tokens(h), oracle.hit_tokens(expected));
            let text = engine.hit_text(tok(), h);
            saw_anchor |= h.anchor_matched;
            saw_phonetic |= query == "backup" && text.contains("バックアップ");
            if query == "Stripe billing" {
                assert!(!text.contains("ストラップ"));
            }
        }
        hits.extend_from_within(..);
        let budget = [0, 1, 9, 16, 32, 128, rng.next() as usize % 96][rng.next() as usize % 7];
        let min_score = [0.0, 2.0, f64::INFINITY][rng.next() as usize % 3];
        for near in [None, Some(0.55), Some(1.0)] {
            let packed = if let Some(threshold) = near {
                engine.pack_hits_dedup(tok(), &hits, budget, min_score, threshold, stats)
            } else {
                engine.pack_hits(tok(), &hits, budget, min_score, stats)
            };
            // Eager selection oracle, with independent exact and fuzzy sets.
            let mut seen = BTreeSet::new();
            let mut pool = vec![];
            let mut tokens = vec![];
            let mut chosen = vec![];
            for h in &hits {
                if !h.anchor_matched && h.score < min_score {
                    continue;
                }
                let block = engine.hit_tokens(h);
                if !seen.insert(block.clone())
                    || tokens.len() + usize::from(!tokens.is_empty()) + block.len() > budget
                {
                    continue;
                }
                if let Some(threshold) = near {
                    let sig = DedupSignature::from_text(&tok().decode(&block));
                    if sig.is_near_duplicate_of(&pool, threshold) {
                        continue;
                    }
                    pool.push(sig);
                }
                if !tokens.is_empty() {
                    tokens.push(tok().delimiter());
                }
                tokens.extend(block);
                chosen.push(key(h));
            }
            assert_eq!(packed.tokens, tokens);
            assert_eq!(packed.text, tok().decode(&tokens));
            assert_eq!(packed.gated_empty, tokens.is_empty());
            assert_eq!(packed.total_tokens, tokens.len());
            assert_eq!(packed.delta_hits, chosen.iter().filter(|v| v.3).count());
            assert_eq!(packed.base_hits, chosen.len() - packed.delta_hits);
            assert_eq!(packed.hits.iter().map(key).collect::<Vec<_>>(), chosen);
        }
    }
    assert!(saw_anchor && saw_phonetic);
}

#[test]
fn verify_claims_respects_serialized_budget_and_citations() {
    let first = "Orion gateway port is 8443.";
    let second = "Orion backup port is 9443.";
    let mut engine = OverlayEngine::from_bpack(build(&[first, second]).0);
    let one = tok().encode_text("#s0 ").len() + tok().encode_text(first).len();
    for source in [
        format!(r#""spans":["{first}","{second}"]"#),
        r#""query":"Orion gateway backup port 8443""#.to_string(),
    ] {
        for (budget, draft, valid) in [
            (0, "Orion gateway port is 8443 [#s0].", false),
            (one - 1, "Orion gateway port is 8443 [#s0].", false),
            (one, "Orion gateway port is 8443 [#s0].", true),
            (one, "Orion backup port is 9443 [#s1].", false),
            (100, "Orion backup port is 9443 [#s0].", true),
            (100, "Orion backup port is 9443 [#s1].", false),
        ] {
            let args = parse_json(&format!(
                r#"{{{source},"draft_response":"{draft}","budget_tokens":{budget}}}"#
            ))
            .unwrap();
            let reply = handle_sigma_rpc_method(&mut engine, tok(), "babelea_verify_claims", &args)
                .unwrap();
            let info = format!("{source} {budget} {draft} {}", reply.to_json_string());
            assert_eq!(
                reply.get("budget_tokens").unwrap().as_usize(),
                Some(budget),
                "{info}"
            );
            let used = reply.get("used_tokens").unwrap().as_usize().unwrap();
            assert!(used <= budget, "{info}");
            let ids = reply.get("emitted_span_ids").unwrap().as_arr().unwrap();
            if budget < one {
                assert!(ids.is_empty() && used == 0, "{info}");
            } else {
                assert_eq!(ids.len(), 1, "{info}");
                assert_eq!(ids[0].as_str(), Some("#s0"), "{info}");
            }
            assert_eq!(reply.get("valid").unwrap().as_bool(), Some(valid), "{info}");
        }
    }
}

#[test]
fn only_torn_records_after_a_wal_header_can_be_repaired() {
    use std::fs;
    let dir = Temp::new();
    let path = dir.0.join("live.bpack");
    let wal = path.with_extension("bwal");
    let open = || OverlayEngine::open_or_create_with_wal(&path, None, Some(&wal), tok());
    let mut eng = open().unwrap();
    for text in ["First fact.", "Second fact."] {
        eng.upsert_fact(tok(), text, "test", None, vec![], None)
            .unwrap();
    }
    let bytes = fs::read(&wal).unwrap();
    let next = 8 + 13 + u32::from_le_bytes(bytes[9..13].try_into().unwrap()) as usize;
    for off in (0..next).chain(bytes.len() - 8..bytes.len()) {
        let mut bad = bytes.clone();
        bad[off] ^= 0x80;
        fs::write(&wal, &bad).unwrap();
        assert!(
            matches!(open(),Err(e) if e.kind()==std::io::ErrorKind::InvalidData),
            "{off}"
        );
        assert_eq!(fs::read(&wal).unwrap(), bad);
    }
    // A checksum-valid frame can still contain an undecodable pack name.
    // WAL_TAG_UPSERT_V2 prefix before `pack` len: 13 (hdr) + 4 (removed_cnt=0) + 16 (span) + 8 (day) = 41.
    let mut malformed = bytes.clone();
    malformed[41 + 4] = 0xff;
    let crc = fnv1a(&[&malformed[8..9], &malformed[13..next - 8]].concat());
    malformed[next - 8..next].copy_from_slice(&crc.to_le_bytes());
    fs::write(&wal, &malformed).unwrap();
    assert!(matches!(open(), Err(e) if e.kind() == std::io::ErrorKind::InvalidData));
    assert_eq!(fs::read(&wal).unwrap(), malformed);
    for cut in next..bytes.len() {
        fs::write(&wal, &bytes[..cut]).unwrap();
        assert_eq!(open().unwrap().stats().delta_facts, 1);
        assert_eq!(fs::read(&wal).unwrap(), bytes[..next]);
    }
}

#[test]
fn failed_writes_are_invisible_and_wal_free_reload_keeps_both_logs() {
    use std::fs;
    let dir = Temp::new();
    let path = dir.0.join("live.bpack");
    let (base, ids) = build(&["Old durable record."]);
    fs::write(&path, base.as_bytes()).unwrap();
    let wal = dir.0.join("log/writes.bwal");
    let mut eng = OverlayEngine::open_or_create_with_wal(&path, None, Some(&wal), tok()).unwrap();
    fs::remove_dir(wal.parent().unwrap()).unwrap();
    assert!(eng
        .upsert_fact(
            tok(),
            "Replacement record.",
            "test",
            None,
            vec![],
            Some(ids[0])
        )
        .is_err());
    assert!(eng
        .upsert_fact(tok(), "New record.", "test", None, vec![], None)
        .is_err());
    assert!(eng.tombstone_fact_synced(tok(), ids[0]).is_err());
    assert!(eng.is_fact_alive(ids[0]) && eng.delta_store().is_empty());
    let tomb = path.with_extension("btomb");
    fs::create_dir(&tomb).unwrap();
    assert!(eng.tombstone_fact(ids[0]).is_err());
    assert!(eng.is_fact_alive(ids[0]));
    fs::remove_dir(&tomb).unwrap();
    let custom = dir.0.join("bitmaps/base.btomb");
    let mut eng =
        OverlayEngine::open_or_create_with_wal(&path, Some(&custom), Some(&wal), tok()).unwrap();
    eng.upsert_fact(tok(), "Prior pending fact.", "test", None, vec![], None)
        .unwrap();
    let before = fs::read(&wal).unwrap();
    fs::remove_dir(custom.parent().unwrap()).unwrap();
    fs::write(custom.parent().unwrap(), b"blocked").unwrap();
    assert!(eng.tombstone_fact(ids[0]).is_err());
    assert!(eng.is_fact_alive(ids[0]));
    assert_eq!(fs::read(&wal).unwrap(), before);
    let open = || OverlayEngine::open(&path, None).unwrap();
    let mut local = open();
    let local_id = local
        .upsert_fact(tok(), "Local record.", "test", None, vec![], None)
        .unwrap()[0];
    local
        .append_memory_turn(tok(), "s", "a", 12, "Local memory")
        .unwrap();
    let mut peer = open();
    let other = peer
        .upsert_fact(tok(), "Peer record.", "test", None, vec![], None)
        .unwrap()[0];
    peer.flush_delta_shard(tok()).unwrap();
    assert!(local.sync_external_changes(tok()).unwrap());
    let snapshot = OverlayEngine::from_bpack(local.snapshot(tok()).unwrap());
    for engine in [&local, &snapshot] {
        assert!(engine.is_fact_alive(local_id) && engine.is_fact_alive(other));
    }
    assert_eq!(
        local.named_memory_turn("s", "a"),
        Some((0, 12, "Local memory"))
    );
    local.compact_to_path(tok(), &path).unwrap();
    let reopened = open();
    assert!(reopened.is_fact_alive(local_id) && reopened.is_fact_alive(other));
    assert!(reopened.named_memory_turn("s", "a").is_some());
}

#[test]
fn resident_writes_reject_changed_wal_prefix_even_with_a_valid_suffix() {
    use std::fs;
    let dir = Temp::new();
    let path = dir.0.join("live.bpack");
    let wal = path.with_extension("bwal");
    let open = || OverlayEngine::open_or_create_with_wal(&path, None, Some(&wal), tok()).unwrap();
    let mut eng = open();
    let id = eng
        .upsert_fact(tok(), "Original.", "test", None, vec![], None)
        .unwrap()[0];
    for sibling in [false, true] {
        if sibling {
            open()
                .append_memory_turn(tok(), "s", "other", 1, "Suffix")
                .unwrap();
        }
        let bytes = fs::read(&wal).unwrap();
        let mut damaged = bytes.clone();
        damaged[13] ^= 1;
        fs::write(&wal, &damaged).unwrap();
        assert!(eng
            .upsert_fact(tok(), "Next.", "test", None, vec![], None)
            .is_err());
        assert!(eng.tombstone_fact_synced(tok(), id).is_err());
        assert!(eng.tombstone_fact(id).is_err());
        assert!(eng.append_memory_turn(tok(), "s", "a", 2, "Next").is_err());
        assert!(eng.is_fact_alive(id));
        assert_eq!(eng.stats().delta_facts, 1);
        assert_eq!(eng.total_memory_turns(), 0);
        assert_eq!(fs::read(&wal).unwrap(), damaged);
        fs::write(&wal, bytes).unwrap();
    }
    assert!(eng.sync_external_changes(tok()).unwrap());
    assert_eq!(eng.total_memory_turns(), 1);
}

#[test]
fn named_updates_count_once_across_shards_wal_and_local_reload() {
    use std::fs;
    let dir = Temp::new();
    let path = dir.0.join("live.bpack");
    let wal = path.with_extension("bwal");
    let open = || OverlayEngine::open_or_create_with_wal(&path, None, Some(&wal), tok()).unwrap();
    let mut eng = open();
    eng.append_memory_turn(tok(), "s", "t", 1, "first").unwrap();
    eng.append_memory_turn(tok(), "s", "", 1, "anonymous")
        .unwrap();
    eng.flush_memory_shard(tok()).unwrap();
    let mut local = OverlayEngine::open(&path, None).unwrap();
    local
        .append_memory_turn(tok(), "s", "t", 4, "local")
        .unwrap();
    for (day, text) in [(1, "second"), (2, "second")] {
        let before = fs::read(&wal).unwrap();
        eng.append_memory_turn(tok(), "s", "t", day, text).unwrap();
        assert_ne!(fs::read(&wal).unwrap(), before);
        assert_eq!(eng.stats().memory_turns, 2);
    }
    eng.append_memory_turn(tok(), "s", "", 1, "anonymous")
        .unwrap();
    let check = || {
        let bytes = fs::read(&wal).unwrap();
        let ro = OverlayEngine::open_read_only(&path, tok()).unwrap();
        assert_eq!(fs::read(&wal).unwrap(), bytes);
        for e in [ro, open()] {
            assert_eq!(e.stats().memory_turns, 3);
            let (_, day, text) = e.named_memory_turn("s", "t").unwrap();
            assert_eq!((day, text), (2, "second"));
        }
    };
    check();
    assert_eq!(eng.flush_memory_shard(tok()).unwrap().memory_turns, 3);
    check();
    assert!(local.sync_external_changes(tok()).unwrap());
    assert_eq!(local.total_memory_turns(), 3);
    assert_eq!(local.named_memory_turn("s", "t").unwrap().2, "local");
    assert_eq!(eng.compact_to_path(tok(), &path).unwrap().memory_turns, 3);
    check();
}

#[test]
fn legacy_source_requires_a_verified_span_and_exact_document_end() {
    let dir = Temp::new();
    let (legacy, _) = build(&["First.", "Second."]);
    legacy.verify_source(tok(), "First. Second.", None).unwrap();
    assert!(legacy.verify_source(tok(), "First.XSecond.", None).is_err());
    let path = dir.0.join("legacy.bpack");
    let src = path.with_extension("bsrc");
    let text = "Verified document.";
    let (pack, _) = build(&[text]);
    std::fs::write(&path, pack.as_bytes()).unwrap();
    let mut engine = OverlayEngine::open(&path, None).unwrap();
    BsrcStore::write(&src, &format!("{text} UNINDEXED CHANGES")).unwrap();
    assert!(engine.proof_tree().is_err());
    BsrcStore::write(&src, text).unwrap();
    assert!(engine.proof_tree().is_ok());
    engine.compact_to_path(tok(), &path).unwrap();
    assert!(engine.base().has_source_digest());
    engine.compact_to_path(tok(), &path).unwrap();
    assert!(engine.base().has_source_digest());
    assert!(!engine.base().source_digest_matches("Different document."));
}

#[test]
fn sibling_memory_flush_does_not_mask_in_place_wal_corruption() {
    use std::fs;
    let dir = Temp::new();
    let path = dir.0.join("live.bpack");
    let wal = path.with_extension("bwal");
    let mut resident =
        OverlayEngine::open_or_create_with_wal(&path, None, Some(&wal), tok()).unwrap();
    let id = resident
        .upsert_fact(tok(), "Original.", "test", None, vec![], None)
        .unwrap()[0];
    let original = fs::read(&wal).unwrap();

    // Publish a new manifest without rotating the resident's WAL.
    let mut sibling = OverlayEngine::open(&path, None).unwrap();
    sibling
        .append_memory_turn(tok(), "s", "other", 1, "Sibling memory")
        .unwrap();
    sibling.flush_memory_shard(tok()).unwrap();
    let mut damaged = original.clone();
    damaged[13] ^= 1;
    fs::write(&wal, &damaged).unwrap();
    assert!(resident.tombstone_fact(id).is_err());
    assert!(resident.sync_external_changes(tok()).is_err());
    assert!(resident.is_fact_alive(id));
    assert_eq!(fs::read(&wal).unwrap(), damaged);

    fs::write(&wal, original).unwrap();
    assert!(resident.sync_external_changes(tok()).unwrap());
    assert!(resident.is_fact_alive(id));
    assert_eq!(resident.total_memory_turns(), 1);
}

#[test]
fn replayed_replacement_survives_memory_checkpoint_and_second_restart() {
    use std::fs;
    let dir = Temp::new();
    let path = dir.0.join("live.bpack");
    let (pack, ids) = build(&["Old durable record."]);
    fs::write(&path, pack.as_bytes()).unwrap();
    let wal = path.with_extension("bwal");
    let tomb = path.with_extension("btomb");
    let stale = Tombstone::new(pack.num_facts()).to_bytes();
    fs::write(&tomb, &stale).unwrap();
    let open = || OverlayEngine::open_with_wal(&path, Some(&tomb), Some(&wal), tok()).unwrap();
    let mut engine = open();
    let new = engine
        .upsert_fact(
            tok(),
            "Replacement record.",
            "test",
            None,
            vec![],
            Some(ids[0]),
        )
        .unwrap()[0];
    engine
        .append_memory_turn(tok(), "s", "t", 1, "Checkpoint")
        .unwrap();
    drop(engine);
    // Model a crash after the V2 frame was synced but before the bitmap was replaced.
    assert_eq!(fs::read(&wal).unwrap()[8], 4);
    fs::write(&tomb, &stale).unwrap();
    let mut recovered = open();
    assert!(!recovered.is_fact_alive(ids[0]));
    recovered.flush_memory_shard(tok()).unwrap();
    drop(recovered);
    let restarted = open();
    assert!(!restarted.is_fact_alive(ids[0]));
    assert!(restarted.is_fact_alive(new));
}

#[test]
fn resident_writers_require_manifest_bitmap_even_with_primary_override() {
    use std::fs;
    let dir = Temp::new();
    let path = dir.0.join("live.bpack");
    let (pack, ids) = build(&["Old record.", "Current record."]);
    fs::write(&path, pack.as_bytes()).unwrap();
    let mut resident = OverlayEngine::open(&path, None).unwrap();
    resident.tombstone_fact(ids[0]).unwrap();
    resident.flush_memory_shard(tok()).unwrap();
    let bitmap = resident.shards()[0].tombstone_path.as_ref().unwrap();
    let mut other = OverlayEngine::open(&path, Some(&dir.0.join("override.btomb"))).unwrap();
    fs::remove_file(bitmap).unwrap();
    for engine in [&mut resident, &mut other] {
        for error in [
            engine.sync_external_changes(tok()).unwrap_err(),
            engine.tombstone_fact(ids[1]).unwrap_err(),
        ] {
            assert!(
                error.to_string().contains("missing manifest tombstone"),
                "{error}"
            );
        }
        assert!(engine.is_fact_alive(ids[1]));
    }
}

#[test]
fn writable_open_and_reload_reject_corrupt_memory_payload() {
    use std::fs;
    let dir = Temp::new();
    let path = dir.0.join("live.bpack");
    let mut engine = OverlayEngine::open_or_create_with_wal(&path, None, None, tok()).unwrap();
    engine
        .append_memory_turn(tok(), "s", "t", 1, "A memory turn")
        .unwrap();
    engine.flush_memory_shard(tok()).unwrap();
    let mp = engine.memory_shards()[0].bmem_path.as_ref().unwrap();
    let mut bytes = fs::read(mp).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    babelea::overlay::write_atomic_bytes(mp, &bytes).unwrap();
    assert!(engine.sync_external_changes(tok()).is_err());
    assert!(OverlayEngine::open(&path, None).is_err());
}
