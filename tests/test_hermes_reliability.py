"""Regression tests for the stdio transport and session worker lifecycle."""

import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrations"))
from hermes import BabeleaMemoryProvider, _BabeleaRpcClient  # noqa: E402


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
