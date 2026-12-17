"""Regression tests for the stdio transport and session worker lifecycle."""

import io
import json
import random
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrations"))
from hermes import BabeleaMemoryProvider, _BabeleaRpcClient, cli  # noqa: E402


class RpcTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.client = _BabeleaRpcClient(
            "babelea", root / "test.bpack", root / "test.btomb", root / "test.bwal", root
        )
        self.addCleanup(self.client.close)

    @staticmethod
    def child(reply=""):
        child = mock.Mock()
        child.poll.return_value = None
        child.stdout.readline.return_value = reply
        return child

    def test_rpc_timeout_rejects_booleans_and_defaults_null(self):
        provider = BabeleaMemoryProvider()
        self.addCleanup(provider.shutdown)
        with (
            mock.patch("hermes.resolve_babelea_binary", return_value="babelea"),
            mock.patch("hermes.load_provider_config") as config,
            mock.patch.object(_BabeleaRpcClient, "call_tool"),
        ):
            for value in (True, False):
                config.return_value = {"rpc_timeout": value}
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "rpc_timeout"):
                    provider.initialize("test")
            config.return_value = {"rpc_timeout": None}
            provider.initialize("test")
            self.assertEqual(provider._client._rpc_timeout, 30.0)

    def test_startup_failure_closes_unpublished_client(self):
        provider = BabeleaMemoryProvider()
        with (
            mock.patch("hermes.resolve_babelea_binary", return_value="babelea"),
            mock.patch("hermes._BabeleaRpcClient") as factory,
        ):
            factory.return_value.call_tool.side_effect = RuntimeError("startup failed")
            with self.assertRaisesRegex(RuntimeError, "startup failed"):
                provider.initialize("startup", hermes_home=self.client._bpack_path.parent)
            self.assertIsNone(provider._client)
            factory.return_value.close.assert_called_once()

    def test_seeded_invalid_config_fails_before_launch(self):
        rng = random.Random(5312)
        home = self.client._bpack_path.parent
        provider = BabeleaMemoryProvider()
        fields = ["binary_path", "store_dir", "budget_tokens", "auto_compact",
                  "stigmergy_max_waves", "mounts"]
        with (
            mock.patch.dict("os.environ", HERMES_HOME=str(home), BABELEA_BIN=sys.executable),
            mock.patch("hermes.subprocess.Popen") as launch,
        ):
            for _ in range(80):
                field = rng.choice(fields)
                bad = rng.choice([True, False, 2.5, {}, {"x": 1}, [False], ["ok", None]])
                if field in fields[2:5] and rng.randrange(2):
                    bad = rng.choice([None, "0.5", "NaN", "", "1_2", "true"])
                cfg = {"other": rng.randrange(100), "budget_tokens": "256", field: bad}
                (home / "babelea.json").write_text(json.dumps(cfg))
                with self.subTest(cfg=cfg):
                    self.assertTrue(provider.is_available())
                    with self.assertRaisesRegex(ValueError, field):
                        provider.initialize("test", hermes_home=home)
            launch.assert_not_called()

    def test_cli_errors_are_json_on_stderr(self):
        home = self.client._bpack_path.parent
        for cfg in ('{"binary_path":true}', '{"store_dir":[]}', '{', '[]'):
            (home / "babelea.json").write_text(cfg)
            with (
                mock.patch.object(cli, "_active_hermes_home", return_value=home),
                mock.patch("sys.stdout", new_callable=io.StringIO) as out,
                mock.patch("sys.stderr", new_callable=io.StringIO) as err,
                self.assertRaises(SystemExit) as raised,
            ):
                cli._run_cli(mock.Mock(babelea_cmd="status"))
            self.assertNotEqual(raised.exception.code, 0)
            self.assertFalse(json.loads(err.getvalue())["ok"])
            self.assertEqual(out.getvalue(), "")

    def test_explicit_recall_shares_budget_with_grounded_items_and_mounts(self):
        provider = BabeleaMemoryProvider()
        provider._mounts = ["docs=/tmp/docs.bpack"]
        client = provider._client = mock.Mock()
        client.call_tool.side_effect = [
            {"passthrough": False, "used_tokens": 12, "core_fused": "Rust",
             "grounded_items": ["Use cargo.", "Use cargo."]},
            {"passthrough": False, "total_tokens": 13, "intrinsic_premise": "Compile."},
            {"passthrough": False, "total_tokens": 10, "intrinsic_premise": "Test."},
            {"pack_text": "Done."},
        ]
        result = json.loads(provider.handle_tool_call("babelea_recall", {"query": "Rust", "budget_tokens": 45}))
        self.assertEqual(result["intrinsic_premise"], "Compile. Test. Rust Use cargo.")
        self.assertEqual([hit["text"] for hit in result["hits"]], ["Rust", "Use cargo."])
        self.assertEqual([c.args[1]["budget_tokens"] for c in client.call_tool.call_args_list],
                         [15, 17, 20, 10])

    def test_mutations_stateful_and_unknown_tools_never_replay(self):
        for tool in (
            "babelea_upsert", "babelea_tombstone", "babelea_compact",
            "babelea_memory_append", "babelea_neveremem_ingest",
            "babelea_neveremem_decay", "babelea_research_record_witness",
            "babelea_session_turn", "babelea_preconscious", "unknown_tool",
        ):
            for failure in ("eof", "broken_pipe"):
                with self.subTest(tool=tool, failure=failure):
                    proc = self.child()
                    if failure == "broken_pipe":
                        proc.stdin.write.side_effect = BrokenPipeError
                    with mock.patch("hermes.subprocess.Popen", return_value=proc) as spawn:
                        with self.assertRaises(RuntimeError):
                            self.client.call_tool(tool, {})
                    spawn.assert_called_once()
                    proc.stdin.write.assert_called_once()
                    self.assertIsNone(self.client._proc)

    def test_read_only_query_reconnects_once_on_eof(self):
        first = self.child()
        second = self.child('{"id":1,"result":{"structuredContent":{"ok":true}}}\n')
        with mock.patch("hermes.subprocess.Popen", side_effect=[first, second]) as spawn:
            self.assertEqual(self.client.call_tool("babelea_stats", {}), {"ok": True})
        self.assertEqual(spawn.call_count, 2)
        first.stdout.close.assert_called_once()

    def test_research_diff_retries_lost_reply(self):
        second = self.child('{"id":1,"result":{"structuredContent":{"ok":true}}}\n')
        with mock.patch("hermes.subprocess.Popen", side_effect=[self.child(), second]):
            self.assertEqual(self.client.call_tool("babelea_research_diff", {}), {"ok": True})

    def test_bad_framing_resets_before_next_request(self):
        for frame in ('{"id":2}', '{}', '{"id":true}', '{"id":"1"}', '[]', '{'):
            with self.subTest(frame=frame):
                client = self.client
                bad = self.child(frame)
                # Keep the mismatch independent of the previous subtest's request ID.
                client._req_id = 0
                good = self.child('{"id":2,"result":{"structuredContent":{"ok":true}}}')
                with mock.patch("hermes.subprocess.Popen", side_effect=[bad, good]):
                    with self.assertRaisesRegex(RuntimeError, "ID mismatch|invalid"):
                        client.call_tool("babelea_stats", {})
                    self.assertIsNone(client._proc)
                    bad.stdout.close.assert_called_once()
                    self.assertEqual(client.call_tool("babelea_stats", {}), {"ok": True})
                    client.close()

    def test_partial_frame_times_out_and_releases_client(self):
        proc = subprocess.Popen(
            [sys.executable, "-c",
             "import sys,time; sys.stdin.readline(); print('{', end='', flush=True); time.sleep(10)"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        self.client._proc = proc
        self.client._rpc_timeout = 0.2
        with self.assertRaises(TimeoutError):
            self.client.call_tool("babelea_memory_append", {})
        self.assertIsNone(self.client._proc)
        proc.wait(timeout=2)
        with mock.patch("hermes.subprocess.Popen", return_value=self.child('{"id":2}')):
            self.assertEqual(self.client.call_tool("babelea_stats", {}), {})


class WorkerTests(unittest.TestCase):
    def test_turn_ids_are_unique_across_provider_restarts(self):
        with (
            tempfile.TemporaryDirectory() as home,
            mock.patch("hermes.resolve_babelea_binary", return_value="babelea"),
            mock.patch.object(_BabeleaRpcClient, "call_tool", return_value={}) as rpc,
        ):
            for _ in range(2):
                provider = BabeleaMemoryProvider()
                provider.initialize("session", hermes_home=home)
                provider._ingest_turn_sync("session", "", "A new answer")
                provider.shutdown()
            turns = [c.args[1]["turn_id"] for c in rpc.call_args_list
                     if c.args[0] == "babelea_memory_append"]
            self.assertEqual(len(set(turns)), 2)
            self.assertTrue(all(turn.endswith("-t1") for turn in turns))

    def test_ingest_invalidates_empty_prefetch_after_each_write(self):
        provider = BabeleaMemoryProvider()
        self.addCleanup(provider.shutdown)
        provider._client = mock.Mock()
        query = "What is the relay port?"
        provider._compute_recall = mock.Mock(side_effect=[("", None), ("port 8999", None)])
        provider.queue_prefetch(query)
        provider._prefetch_thread.join(timeout=2)
        self.assertEqual(provider._prefetched[2], "")

        def write(name, args):
            if name == "babelea_upsert":
                self.assertIsNone(provider._prefetched)
                provider._prefetched = ("default", query, "", None)
            return {}

        provider._client.call_tool.side_effect = write
        provider._ingest_turn_sync("default", "The relay uses port 8999.", "")
        self.assertEqual(provider._client.call_tool.call_count, 2)
        self.assertEqual(provider.prefetch(query), "port 8999")

    def test_timeout_and_explicit_mutations_invalidate_prefetch(self):
        provider = BabeleaMemoryProvider()
        self.addCleanup(provider.shutdown)
        provider._client = mock.Mock()
        cached = ("default", "question", "old answer", None)
        provider._prefetched = cached
        provider._client.call_tool.side_effect = TimeoutError("lost reply")
        with self.assertRaises(TimeoutError):
            provider._ingest_turn_sync("default", "", "An answer")
        self.assertIsNone(provider._prefetched)

        provider._client.call_tool.side_effect = None
        provider._client.call_tool.return_value = {}
        for mutate in (
            lambda: provider.handle_tool_call("babelea_remember", {"text": "A new fact."}),
            lambda: provider.handle_tool_call("babelea_forget", {"fact_id": "42"}),
            lambda: provider.on_memory_write("add", "memory", "A new fact."),
            lambda: provider.on_pre_compress([{"role": "assistant", "content": "A turn."}],
                                             require_checkpoint=True),
        ):
            provider._prefetched = cached
            mutate()
            self.assertIsNone(provider._prefetched)

    def test_seeded_prefetch_completion_order_and_switches(self):
        rng = random.Random(799)
        provider = BabeleaMemoryProvider()
        self.addCleanup(provider.shutdown)
        provider._client = mock.Mock(_rpc_timeout=1)
        for _ in range(12):
            gates = {f"query {i}": threading.Event() for i in range(4)}
            workers = []
            latest = None

            def compute(query, sid):
                gates[query].wait(timeout=3)
                return query, None

            provider._compute_recall = compute
            for query in gates:
                provider.queue_prefetch(query)
                workers.append((query, provider._prefetch_thread))
                latest = query
                if rng.randrange(3) == 0:
                    provider.on_session_switch("default", **{rng.choice(["reset", "rewound"]): True})
                    latest = None
            rng.shuffle(workers)
            for query, worker in workers:
                gates[query].set()
                worker.join(timeout=2)
                self.assertFalse(worker.is_alive())
            cached = provider._prefetched
            self.assertEqual(cached[2] if cached else None, latest)
            provider.on_session_switch("default", reset=True)

    def test_same_query_joins_the_running_prefetch(self):
        provider = BabeleaMemoryProvider()
        self.addCleanup(provider.shutdown)
        provider._client = mock.Mock()
        release = threading.Event()
        self.addCleanup(release.set)

        def compute(query, sid):
            release.wait(timeout=3)
            return "warm result", None

        provider._compute_recall = mock.Mock(side_effect=compute)
        provider.queue_prefetch("matching question")
        with provider._prefetch_lock:
            pending = provider._inflight[("default", "matching question")]
        wait = pending.result

        def join(timeout):
            release.set()
            return wait(timeout=timeout)

        with mock.patch.object(pending, "result", side_effect=join) as joined:
            self.assertEqual(provider.prefetch("matching question"), "warm result")
            joined.assert_called_once()
        provider._compute_recall.assert_called_once()
        self.assertIsNone(provider._prefetched)

    def test_prefetch_timeout_does_not_replay_session_turn(self):
        provider = BabeleaMemoryProvider()
        self.addCleanup(provider.shutdown)
        client = provider._client = mock.Mock(_rpc_timeout=0.01)
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def call(name, args):
            if name == "babelea_session_turn":
                started.set()
                release.wait(timeout=3)
                return {"passthrough": False, "premise_text": "one turn"}
            return {}

        client.call_tool.side_effect = call
        provider.queue_prefetch("test turn")
        self.assertTrue(started.wait(timeout=2))
        provider.queue_prefetch("test turn")
        self.assertEqual(provider.prefetch("test turn"), "")
        release.set()
        provider._prefetch_thread.join(timeout=2)
        self.assertEqual(provider.prefetch("test turn"), "one turn")
        self.assertEqual([c.args[0] for c in client.call_tool.call_args_list].count("babelea_session_turn"), 1)

    def test_reset_during_injection_skips_obsolete_session_mutation(self):
        provider = BabeleaMemoryProvider()
        self.addCleanup(provider.shutdown)
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        client = provider._client = mock.Mock()

        def inject(name, args):
            started.set()
            release.wait(timeout=3)
            return {}

        client.call_tool.side_effect = inject
        provider.queue_prefetch("old question")
        worker = provider._prefetch_thread
        self.assertTrue(started.wait(timeout=2))
        provider.on_session_switch("default", rewound=True)
        release.set()
        worker.join(timeout=2)
        client.call_tool.assert_called_once()
        self.assertIsNone(provider._prefetched)

    def test_checkpoint_hashes_full_message_and_bounds_caches(self):
        provider = BabeleaMemoryProvider()
        provider._client = mock.Mock()
        provider.on_pre_compress([{"role": "assistant", "content": "z" * 2000 + s}
                                  for s in ("first", "second")], require_checkpoint=True)
        calls = provider._client.call_tool.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(calls[0].args[1]["turn_id"], calls[1].args[1]["turn_id"])
        self.assertEqual(len(calls[0].args[1]["text"]), 2000)
        for i in range(4097):
            provider.on_pre_compress([{"role": "assistant", "content": str(i)}], require_checkpoint=True)
        self.assertEqual(len(provider._archived_msg_digests), 4096)
        self.assertEqual(len(provider._checkpoint_digests), 4096)

    def test_non_user_edits_retire_transcript_copies_without_pinning_replacement(self):
        for action in ("remove", "replace"):
            with self.subTest(action=action):
                provider = BabeleaMemoryProvider()
                provider._client = mock.Mock()
                rpc = provider._client.call_tool
                rpc.return_value = {}
                provider.on_memory_write(action, "memory", "Orion uses Valkey.",
                                         {"previous_content": "Orion uses Redis."})
                rpc.assert_any_call("babelea_neveremem_ingest", {
                    "text": "", "remove_core_text": "Orion uses Redis.",
                    "force_core": True, "pin": True,
                })
                if action == "replace":
                    rpc.assert_any_call("babelea_upsert", {
                        "text": "Orion uses Valkey.", "pack": "memory", "auto_supersede": True,
                    })

    def test_checkpoint_retries_failed_writes(self):
        for failed in ("babelea_neveremem_ingest", "babelea_memory_append"):
            with self.subTest(failed=failed):
                provider = BabeleaMemoryProvider()
                provider._client = mock.Mock()
                rpc = provider._client.call_tool
                messages = [{"role": "user", "content": "Orion uses Redis."}]

                def fail(name, _args):
                    if name == failed:
                        raise RuntimeError(name)

                rpc.side_effect = fail
                with self.assertRaisesRegex(RuntimeError, failed):
                    provider.on_pre_compress(messages, require_checkpoint=True)
                self.assertFalse(provider._archived_msg_digests)
                self.assertFalse(provider._checkpoint_digests)
                rpc.reset_mock(side_effect=True)
                receipt = provider.on_pre_compress(messages, require_checkpoint=True)
                self.assertEqual(provider.on_pre_compress(messages, require_checkpoint=True), receipt)
                self.assertCountEqual([c.args[0] for c in rpc.call_args_list],
                                      ["babelea_neveremem_ingest", "babelea_memory_append"])

    def test_join_timeout_keeps_one_worker_and_one_stop_marker(self):
        provider = BabeleaMemoryProvider()
        provider._client = mock.Mock()
        started, release = threading.Event(), threading.Event()
        ingested = []

        def ingest(sid, user, assistant):
            ingested.append(user)
            started.set()
            release.wait(timeout=5)

        provider._ingest_turn_sync = ingest
        self.addCleanup(provider.shutdown)
        self.addCleanup(release.set)
        provider.sync_turn("first", "")
        self.assertTrue(started.wait(timeout=2))
        worker = provider._sync_worker
        provider._drain_sync_worker(timeout=0)
        provider._drain_sync_worker(timeout=0)
        with self.assertLogs("hermes", level="WARNING"):
            provider.sync_turn("during drain", "")
        self.assertIs(worker, provider._sync_worker)
        self.assertTrue(worker.is_alive())
        self.assertTrue(provider._draining)
        self.assertEqual(provider._sync_queue.qsize(), 1)
        release.set()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        provider.sync_turn("next session", "")
        self.assertIsNot(provider._sync_worker, worker)
        provider._drain_sync_worker()
        self.assertIsNone(provider._sync_worker)
        self.assertFalse(provider._draining)
        self.assertEqual(ingested, ["first", "next session"])
