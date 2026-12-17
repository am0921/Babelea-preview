"""Babelea native MemoryProvider plugin for Nous Research's Hermes Agent.

Zero external Python dependencies (100% stdlib, satisfying Hermes's sidecar survival
contract across `hermes update`). Spawns a profile-isolated `babelea serve` stdio
daemon per provider instance (`#140058` multiplexing contract) and maps Hermes's
memory lifecycle hooks directly onto Babelea's cognitive memory engine:

- `prefetch(query)` -> `babelea_session_turn` / `babelea_stigmergy`:
  injects unlabeled pre-existing memory prose (`EpistemicMode::Intrinsic` /
  `KnownUnknownBoundary`) when matched, and returns `""` (`RecallStatus = None`)
  whenever `passthrough: true` so unrelated prompts run with 100% normal LLM behavior.
- `sync_turn(user, assistant)` -> non-blocking `spawn_context_thread` writing episodic
  turns (`babelea_memory_append`) and short user statements (`babelea_upsert`)
  with zero helper-LLM or embedding API calls.
- `on_pre_compress(messages)` -> idempotent Pre-Compress Checkpoint API v2
  (`pre_compress_checkpoint_api_version = 2`) ensuring zero fact loss on compaction.
- `on_memory_write(...)` -> mirrors built-in `MEMORY.md` / `USER.md` writes with
  bi-temporal auto-supersession (`babelea_upsert`).
"""

from __future__ import annotations

import contextvars
import dataclasses
import hashlib
import json
import logging
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict
from concurrent.futures import CancelledError, Future, TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Bind to Hermes Agent's upstream `agent.memory_provider` when running inside Hermes,
# with a clean stdlib fallback so standalone tests and CLI diagnostics work anywhere.
try:
    from agent.memory_provider import (  # type: ignore[import-not-found]
        PRE_COMPRESS_CHECKPOINT_API_VERSION,
        MemoryProvider,
        RecallStatus,
        is_trivial_prompt,
        spawn_context_thread,
    )
except ImportError:
    PRE_COMPRESS_CHECKPOINT_API_VERSION = 2

    @dataclasses.dataclass(frozen=True)
    class RecallStatus:  # type: ignore[no-redef]
        provider_label: str
        count: int
        glyph: str = "🧠"

    _TRIVIAL_RE = re.compile(
        r"^(yes|no|ok|okay|sure|thanks|thank you|y|n|yep|nope|yeah|nah|"
        r"hi|hey|hello|yo|sup|continue|go ahead|do it|proceed|got it|cool|nice|great|done|next|lgtm|k)"
        r"[\s!?.:;,\"'~()\[\]{}<>*&^%$#@!+=`]*$",
        re.IGNORECASE,
    )

    def is_trivial_prompt(text: Optional[str]) -> bool:
        stripped = (text or "").strip()
        if not stripped or stripped.startswith("/"):
            return True
        return bool(_TRIVIAL_RE.match(stripped))

    def spawn_context_thread(
        target: Callable[..., Any],
        *,
        name: str,
        daemon: bool = True,
        args: tuple = (),
        kwargs: Optional[Dict[str, Any]] = None,
    ) -> threading.Thread:
        ctx = contextvars.copy_context()
        return threading.Thread(
            target=lambda *a, **kw: ctx.run(target, *a, **kw),
            args=args,
            kwargs=kwargs or {},
            name=name,
            daemon=daemon,
        )

    class MemoryProvider(ABC):  # type: ignore[no-redef]
        pre_compress_checkpoint_api_version = 1

        @property
        @abstractmethod
        def name(self) -> str: ...

        @abstractmethod
        def is_available(self) -> bool: ...

        @abstractmethod
        def initialize(self, session_id: str, **kwargs: Any) -> None: ...

        @abstractmethod
        def get_tool_schemas(self) -> List[Dict[str, Any]]: ...


def _current_utc_day() -> int:
    return int(time.time() // 86400)


def _expand_mount_spec(spec: str) -> str:
    s = spec.strip()
    if "=" not in s:
        return s
    lhs, rhs = s.split("=", 1)
    expanded_rhs = str(Path(rhs.strip()).expanduser())
    return f"{lhs.strip()}={expanded_rhs}"


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                if item.get("type") == "text" or "text" in item:
                    txt = item.get("text")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
        return "\n".join(parts)
    return ""


def _norm_slot_text(s: str) -> str:
    return " ".join(s.strip().split())


def _is_windows() -> bool:
    return os.name == "nt"


def resolve_babelea_binary(
    configured_bin: Optional[str] = None,
    hermes_home: Optional[Path] = None,
) -> Optional[str]:
    """Locate the `babelea` executable without network I/O."""
    is_nt = _is_windows()
    exe_names = ("babelea.exe", "babelea") if is_nt else ("babelea",)
    candidates: List[Path] = []
    if isinstance(configured_bin, str) and configured_bin.strip():
        cfg_path = Path(configured_bin).expanduser()
        candidates.append(cfg_path)
        if is_nt and cfg_path.suffix.lower() != ".exe":
            candidates.append(Path(f"{cfg_path}.exe"))
    env_bin = os.environ.get("BABELEA_BIN", "").strip()
    if env_bin:
        env_path = Path(env_bin).expanduser()
        candidates.append(env_path)
        if is_nt and env_path.suffix.lower() != ".exe":
            candidates.append(Path(f"{env_path}.exe"))
    if hermes_home is not None:
        for exe in exe_names:
            candidates.append(hermes_home / "babelea" / "bin" / exe)
    for exe in exe_names:
        candidates.append(Path.home() / ".cargo" / "bin" / exe)
    for exe in exe_names:
        candidates.append(Path.home() / ".local" / "bin" / exe)

    for cand in candidates:
        if cand.is_file() and (is_nt or os.access(cand, os.X_OK)):
            return str(cand)

    for exe in exe_names:
        which_hit = shutil.which(exe)
        if which_hit:
            return which_hit
    return None


def load_provider_config(hermes_home: Path) -> Dict[str, Any]:
    cfg_path = hermes_home / "babelea.json"
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("babelea.json must contain a JSON object")
    return data


def _config_text(value: Any, key: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str) or "\x00" in value or len(value.encode("utf-8")) > 4096:
        raise ValueError(f"{key} must be a string of at most 4096 bytes")
    return value.strip()


def _integer(value: Any, key: str) -> int:
    if type(value) is int or (isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value.strip())):
        return int(value)
    raise ValueError(f"{key} must be an integer")


def _remember_digest(cache: OrderedDict, digest: str) -> None:
    cache[digest] = None
    if len(cache) > 4096:
        cache.popitem(last=False)


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    content = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


class _BabeleaRpcClient:
    """Thread-safe persistent JSON-RPC 2.0 stdio client over `babelea serve`."""

    # Only queries known to be safe after a lost reply. Session turns and
    # streaming recall also change server state. New tools default to one try.
    _RETRYABLE_READS = frozenset({
        "babelea_stats", "babelea_query", "babelea_reason", "babelea_memory_pack",
        "babelea_hybrid_pack", "babelea_neveremem_inject", "babelea_stigmergy",
        "babelea_research_query", "babelea_research_inspect_claim",
        "babelea_research_compose", "babelea_research_frontier", "babelea_research_diff",
    })

    def __init__(
        self,
        binary: str,
        bpack_path: Path,
        tomb_path: Path,
        wal_path: Path,
        mem_repo_dir: Path,
        auto_compact: int = 2048,
        mounts: Optional[List[str]] = None,
        stderr_log: Optional[Path] = None,
        rpc_timeout: float = 30.0,
    ) -> None:
        if isinstance(rpc_timeout, bool):
            raise ValueError("rpc_timeout cannot be a boolean")
        try:
            self._rpc_timeout = float(rpc_timeout)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("rpc_timeout must be a number") from exc
        if not math.isfinite(self._rpc_timeout) or not 0 < self._rpc_timeout <= threading.TIMEOUT_MAX:
            raise ValueError("rpc_timeout must be a positive finite number of seconds")
        self._binary = binary
        self._bpack_path = bpack_path
        self._tomb_path = tomb_path
        self._wal_path = wal_path
        self._mem_repo_dir = mem_repo_dir
        self._auto_compact = max(0, int(auto_compact))
        self._mounts = [_expand_mount_spec(m) for m in (mounts or []) if str(m).strip()]
        self._stderr_log = stderr_log or (bpack_path.parent / "serve.log")
        self._lock = threading.RLock()
        self._req_id = 0
        self._proc: Optional[subprocess.Popen[str]] = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self.close()  # Reap a daemon that exited between requests.
        self._bpack_path.parent.mkdir(parents=True, exist_ok=True)
        self._mem_repo_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            self._binary,
            "serve",
            str(self._bpack_path),
            "--tombstone",
            str(self._tomb_path),
            "--wal",
            str(self._wal_path),
            "--auto-compact",
            str(self._auto_compact),
            "--mem-repo",
            str(self._mem_repo_dir),
        ]
        for m in self._mounts:
            if m.strip():
                cmd.extend(["--mount", m.strip()])
        stderr_fh = None
        try:
            self._stderr_log.parent.mkdir(parents=True, exist_ok=True)
            stderr_fh = open(self._stderr_log, "a", encoding="utf-8")
        except OSError:
            stderr_fh = None
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_fh if stderr_fh is not None else subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        finally:
            if stderr_fh is not None:
                stderr_fh.close()
        return self._proc

    def _exchange(self, proc: subprocess.Popen[str], payload: str) -> str:
        # select() on pipes is not portable to Windows, and readiness for one
        # byte does not bound readline(). Cover writes and partial frames too.
        reply: queue.Queue = queue.Queue(maxsize=1)

        def exchange() -> None:
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(payload)
                proc.stdin.flush()
                reply.put(proc.stdout.readline())
            except Exception as exc:
                reply.put(exc)

        threading.Thread(target=exchange, name="babelea-rpc", daemon=True).start()
        try:
            line = reply.get(timeout=self._rpc_timeout)
        except queue.Empty:
            # A close on a pipe still held by a reader can itself block. Detach
            # this generation before killing it and reap off the caller's lock.
            self._proc = None
            proc.kill()
            threading.Thread(
                target=self._close_process, args=(proc,), name="babelea-reap", daemon=True
            ).start()
            raise TimeoutError(f"babelea RPC timed out after {self._rpc_timeout:g}s") from None
        if isinstance(line, Exception):
            raise line
        return line

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            self._req_id += 1
            req = {
                "jsonrpc": "2.0",
                "id": self._req_id,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }
            payload = json.dumps(req, ensure_ascii=False) + "\n"
            attempts = 2 if tool_name in self._RETRYABLE_READS else 1
            for attempt in range(attempts):
                proc = self._ensure_started()
                try:
                    line = self._exchange(proc, payload)
                    if not line:
                        raise EOFError("missing response")
                    resp = json.loads(line)
                except TimeoutError:
                    self.close()
                    raise
                except (OSError, EOFError) as exc:
                    self.close()
                    if attempt + 1 < attempts:
                        continue
                    raise RuntimeError(
                        f"babelea serve exited unexpectedly on {tool_name} (see {self._stderr_log})"
                    ) from exc
                except (ValueError, RecursionError) as exc:
                    self.close()
                    raise RuntimeError("invalid babelea RPC response") from exc
                if (not isinstance(resp, dict) or type(resp.get("id")) is not int
                        or resp["id"] != req["id"]):
                    self.close()
                    raise RuntimeError("babelea RPC response ID mismatch")
                break

            if "error" in resp:
                raise RuntimeError(f"babelea RPC error: {resp['error']}")
            result = resp.get("result", {})
            if result.get("isError"):
                content = result.get("content", [])
                msg = content[0].get("text", "tool error") if content else "tool error"
                raise RuntimeError(f"babelea tool error ({tool_name}): {msg}")
            sc = result.get("structuredContent")
            return sc if isinstance(sc, dict) else {}

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                proc = self._proc
                self._proc = None
                self._close_process(proc)

    @staticmethod
    def _close_process(proc: subprocess.Popen[str]) -> None:
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=3.0)
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait(timeout=1.0)
        finally:
            if proc.stdout:
                proc.stdout.close()


class BabeleaMemoryProvider(MemoryProvider):
    """Profile-isolated Babelea cognitive memory provider for Hermes Agent."""

    pre_compress_checkpoint_api_version = PRE_COMPRESS_CHECKPOINT_API_VERSION

    def __init__(self) -> None:
        self._session_id: str = "default"
        self._hermes_home: Optional[Path] = None
        self._store_dir: Optional[Path] = None
        self._agent_context: str = "primary"
        self._budget_tokens: int = 256
        self._mounts: List[str] = []
        self._prefetch_mode: str = "auto"
        self._stigmergy_max_waves: int = 3
        self._recall_mounts: bool = True
        self._client: Optional[_BabeleaRpcClient] = None
        self._sync_queue: queue.Queue[Optional[Tuple[str, str, str]]] = queue.Queue()
        self._sync_worker: Optional[threading.Thread] = None
        self._sync_lock = threading.Lock()
        self._draining = False
        self._prefetch_thread: Optional[threading.Thread] = None
        self._prefetch_lock = threading.Lock()
        self._prefetch_generation = 0
        self._inflight: Dict[Tuple[str, str], Future] = {}
        self._state_lock = threading.Lock()
        self._prefetched: Optional[Tuple[str, str, str, Optional[RecallStatus]]] = None
        self._last_recall_status: Optional[RecallStatus] = None
        self._checkpoint_digests: OrderedDict[str, None] = OrderedDict()
        self._archived_msg_digests: OrderedDict[str, None] = OrderedDict()
        self._turn_epoch = uuid.uuid4().hex[:12]
        self._turn_counter: int = 0

    @property
    def name(self) -> str:
        return "babelea"

    def is_available(self) -> bool:
        home_env = os.environ.get("HERMES_HOME", "").strip()
        home = Path(home_env).expanduser() if home_env else (Path.home() / ".hermes")
        try:
            cfg = load_provider_config(home)
            return resolve_babelea_binary(cfg.get("binary_path"), home) is not None
        except (OSError, RuntimeError, ValueError):
            return False

    def unavailable_reason(self) -> str:
        return (
            "Babelea binary not found. Install with "
            "`cargo install --locked --git https://github.com/am0921/Babelea-preview` "
            "(or set `BABELEA_BIN` / `binary_path` in `$HERMES_HOME/babelea.json`)."
        )

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        # Close any previously running daemon cleanly if re-initialized.
        if self._client is not None:
            self.shutdown()

        with self._sync_lock:
            if self._sync_worker is not None and self._sync_worker.is_alive():
                raise RuntimeError("Previous Babelea sync worker is still draining")

        raw_home = kwargs.get("hermes_home") or os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")
        self._hermes_home = Path(str(raw_home)).expanduser()
        self._session_id = session_id or "default"
        self._agent_context = str(kwargs.get("agent_context") or "primary")

        cfg = load_provider_config(self._hermes_home)
        raw_store = _config_text(cfg.get("store_dir"), "store_dir")
        configured_bin = _config_text(cfg.get("binary_path"), "binary_path")
        # Defaults strictly to `$HERMES_HOME/babelea` for per-profile isolation; users who
        # explicitly want cross-agent sharing with Claude Code / Cursor can set `store_dir`.
        self._store_dir = (
            Path(raw_store).expanduser() if raw_store else (self._hermes_home / "babelea")
        )

        def integer(key: str, default: int) -> int:
            return _integer(cfg.get(key, default), key)

        self._budget_tokens = max(0, integer("budget_tokens", 256))
        auto_compact = max(0, integer("auto_compact", 2048))
        self._stigmergy_max_waves = max(1, min(5, integer("stigmergy_max_waves", 3)))
        mounts = cfg.get("mounts", [])
        if isinstance(mounts, str):
            mounts = mounts.split(",")
        if not isinstance(mounts, list) or not all(isinstance(m, str) for m in mounts):
            raise ValueError("mounts must be a string or a list of strings")
        self._mounts = [_expand_mount_spec(_config_text(m, "mounts")) for m in mounts if m.strip()]

        mode = _config_text(cfg.get("prefetch_mode"), "prefetch_mode").lower() or "auto"
        if mode not in ("auto", "session_turn", "stigmergy"):
            raise ValueError("invalid prefetch_mode")
        self._prefetch_mode = mode
        recall = cfg.get("recall_mounts")
        if isinstance(recall, str):
            value = recall.strip().lower()
            if value not in ("0", "false", "no", "off", "", "1", "true", "yes", "on"):
                raise ValueError("recall_mounts must be boolean")
            recall = value in ("1", "true", "yes", "on")
        if recall is not None and not isinstance(recall, bool):
            raise ValueError("recall_mounts must be boolean")
        self._recall_mounts = True if recall is None else recall

        binary = resolve_babelea_binary(configured_bin, self._hermes_home)
        if not binary:
            raise RuntimeError(self.unavailable_reason())

        raw_timeout = cfg.get("rpc_timeout")
        rpc_timeout = 30.0 if raw_timeout is None else raw_timeout

        client = _BabeleaRpcClient(
            binary=binary,
            bpack_path=self._store_dir / "memory.bpack",
            tomb_path=self._store_dir / "memory.btomb",
            wal_path=self._store_dir / "memory.bwal",
            mem_repo_dir=self._store_dir / "mem_repo",
            auto_compact=auto_compact,
            mounts=self._mounts,
            stderr_log=self._store_dir / "serve.log",
            rpc_timeout=rpc_timeout,
        )
        try:
            client.call_tool("babelea_stats", {})
        except BaseException:
            client.close()
            raise
        with self._state_lock:
            self._archived_msg_digests.clear()
            self._checkpoint_digests.clear()
            self._client = client

    def system_prompt_block(self) -> str:
        # Unlabeled pre-existing memories arrive dynamically via `prefetch()`; no static prompt bloat.
        return ""

    @staticmethod
    def _inject(client: _BabeleaRpcClient, query: str, budget: int) -> Tuple[List[str], int]:
        if budget <= 0:
            return [], 0
        nv = client.call_tool("babelea_neveremem_inject", {"query": query, "budget_tokens": budget})
        if nv.get("passthrough", True):
            return [], 0
        grounded = nv.get("grounded_items")
        items = [nv.get("core_fused")]
        if isinstance(grounded, list):
            items.extend(grounded)
        parts = [s.strip() for s in items if isinstance(s, str) and s.strip()]
        if not parts:
            return [], 0
        # Reserve the full allocation if an older server omits its token count.
        used = int(nv.get("used_tokens") or budget)
        return (parts, used) if 0 < used <= budget else ([], 0)

    def _compute_recall(self, query: str, sid: str) -> Tuple[str, Optional[RecallStatus]]:
        with self._prefetch_lock:
            client = self._client
            generation = self._prefetch_generation
        if client is None or is_trivial_prompt(query) or self._budget_tokens <= 0:
            return "", None

        parts: List[str] = []
        fact_count = 0

        # Split the configured budget between neveremem (<= 1/3) and main overlay recall
        # so combined output strictly stays within `self._budget_tokens`.
        nv_parts, nv_used = self._inject(client, query, self._budget_tokens // 3)
        main_budget = self._budget_tokens - nv_used
        if main_budget > 0:
            use_stigmergy = (
                self._prefetch_mode == "stigmergy"
                or (self._prefetch_mode == "auto" and bool(self._mounts))
            )
            if use_stigmergy:
                stig = client.call_tool(
                    "babelea_stigmergy",
                    {
                        "query": query,
                        "budget_tokens": main_budget,
                        "max_waves": self._stigmergy_max_waves,
                    },
                )
                if not stig.get("passthrough", True):
                    prem = str(stig.get("intrinsic_premise") or "").strip()
                    if prem:
                        parts.append(prem)
                        slots = stig.get("slots")
                        fact_count += len(slots) if isinstance(slots, list) else 1
            else:
                # A reset or a newer warm-up may have arrived during injection.
                with self._prefetch_lock:
                    if generation != self._prefetch_generation:
                        return "", None
                turn = client.call_tool(
                    "babelea_session_turn",
                    {
                        "session_id": sid,
                        "query": query,
                        "budget_tokens": main_budget,
                    },
                )
                if not turn.get("passthrough", True):
                    prem = str(turn.get("premise_text") or "").strip()
                    if prem:
                        parts.append(prem)
                        kf = turn.get("known_facts")
                        fact_count += len(kf) if isinstance(kf, list) and kf else 1

        for item in nv_parts:
            if item not in " ".join(parts):
                parts.append(item)
                fact_count += 1

        if not parts:
            return "", None

        joined = " ".join(parts)
        return joined, RecallStatus(provider_label="babelea", count=fact_count)

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        with self._prefetch_lock:
            sid = session_id or self._session_id
            client = self._client
            self._last_recall_status = None
            if is_trivial_prompt(query) or client is None:
                return ""
            key = (sid, query)
            cached = self._prefetched
            if cached is not None and cached[:2] == key:
                self._prefetched = None
                self._last_recall_status = cached[3]
                return cached[2]
            pending = self._inflight.get(key)
            owner = pending is None
            if pending is None:
                self._prefetch_generation += 1
                pending = Future()
                self._inflight[key] = pending
            generation = self._prefetch_generation

        if owner:
            self._run_prefetch(key, pending, generation, cache=False)
        try:
            # A timed-out or failed turn may already have mutated the server.
            timeout = getattr(client, "_rpc_timeout", None)
            text, status = pending.result(timeout=timeout if isinstance(timeout, (int, float)) else 30.0)
        except (CancelledError, FutureTimeout):
            return ""

        with self._prefetch_lock:
            if generation != self._prefetch_generation:
                return ""
            if self._prefetched and self._prefetched[:2] == key:
                self._prefetched = None
            self._last_recall_status = status
            return text

    def _run_prefetch(
        self, key: Tuple[str, str], pending: Future, generation: int, *, cache: bool
    ) -> None:
        if pending.cancelled():
            return
        sid, query = key
        try:
            text, status = self._compute_recall(query, sid)
        except Exception as exc:
            logger.warning("Babelea prefetch failed: %s", exc)
            text, status = "", None
        with self._prefetch_lock:
            if self._inflight.get(key) is not pending:
                return
            del self._inflight[key]
            if cache and generation == self._prefetch_generation:
                self._prefetched = (sid, query, text, status)
            pending.set_result((text, status))

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        with self._prefetch_lock:
            sid = session_id or self._session_id
            key = (sid, query)
            if is_trivial_prompt(query) or self._client is None or key in self._inflight:
                return
            if self._prefetched and self._prefetched[:2] == key:
                return
            self._prefetched = None
            self._prefetch_generation += 1
            generation = self._prefetch_generation
            pending = Future()
            self._inflight[key] = pending

            def _warm() -> None:
                self._run_prefetch(key, pending, generation, cache=True)

            try:
                self._prefetch_thread = spawn_context_thread(_warm, name="babelea-prefetch")
                self._prefetch_thread.start()
            except Exception:
                del self._inflight[key]
                self._prefetch_thread = None
                raise

    def _invalidate_prefetch_locked(self) -> None:
        self._prefetch_generation += 1
        for pending in self._inflight.values():
            pending.cancel()
        self._inflight.clear()
        self._prefetch_thread = None
        self._prefetched = None
        self._last_recall_status = None

    def recall_status(self) -> Optional[RecallStatus]:
        with self._prefetch_lock:
            return self._last_recall_status

    def _mutate(
        self, client: _BabeleaRpcClient, name: str, args: Dict[str, Any]
    ) -> Dict[str, Any]:
        try:
            return client.call_tool(name, args)
        finally:
            # A timeout can arrive after the server committed the mutation.
            with self._prefetch_lock:
                self._invalidate_prefetch_locked()

    def _ingest_turn_sync(self, sid: str, user_content: str, assistant_content: str) -> None:
        client = self._client
        if client is None:
            return
        with self._state_lock:
            self._turn_counter += 1
            turn_num = self._turn_counter
        turn_id = f"{sid}-{self._turn_epoch}-t{turn_num}"
        u_clean = _extract_message_text(user_content)
        a_clean = _extract_message_text(assistant_content)
        combined = "\n".join(p for p in (u_clean, a_clean) if p)
        if not combined:
            return
        self._mutate(
            client,
            "babelea_memory_append",
            {
                "session_id": sid,
                "turn_id": turn_id,
                "day": _current_utc_day(),
                "text": combined[:4000],
            },
        )
        # Distill user statements into delta overlay with base+delta auto-supersession
        if u_clean and not is_trivial_prompt(u_clean) and not u_clean.endswith(("?", "？")):
            if len(u_clean) <= 500:
                self._mutate(
                    client,
                    "babelea_upsert",
                    {"text": u_clean, "pack": "hermes", "auto_supersede": True},
                )

    def _ensure_sync_worker_locked(self) -> None:
        if self._sync_worker is not None and self._sync_worker.is_alive():
            return
        q = self._sync_queue

        def _worker() -> None:
            while True:
                item = q.get()
                try:
                    if item is None:
                        return
                    sid, u_content, a_content = item
                    try:
                        self._ingest_turn_sync(sid, u_content, a_content)
                    except Exception as exc:
                        logger.warning("Babelea sync_turn failed: %s", exc)
                finally:
                    q.task_done()

        self._sync_worker = spawn_context_thread(_worker, name="babelea-sync-worker")
        self._sync_worker.start()

    def _drain_sync_worker(self, *, timeout: float = 5.0) -> None:
        with self._sync_lock:
            worker = self._sync_worker
            if worker is None or not worker.is_alive():
                self._sync_worker = None
                self._draining = False
                return
            if not self._draining:
                self._draining = True
                self._sync_queue.put(None)
        worker.join(timeout=timeout)
        with self._sync_lock:
            if self._sync_worker is worker and not worker.is_alive():
                self._sync_worker = None
                self._draining = False

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        turn_author: Optional[Dict[str, Any]] = None,
    ) -> None:
        del messages, turn_author
        if self._client is None or self._agent_context != "primary":
            return
        sid = session_id or self._session_id
        with self._sync_lock:
            if self._draining:
                if self._sync_worker is not None and self._sync_worker.is_alive():
                    logger.warning("Babelea sync_turn skipped while the previous worker drains")
                    return
                self._sync_worker = None
                self._draining = False
            self._ensure_sync_worker_locked()
            self._sync_queue.put((sid, user_content, assistant_content))

    def on_pre_compress(
        self,
        messages: List[Dict[str, Any]],
        *,
        require_checkpoint: bool = False,
    ) -> str:
        """Idempotent Pre-Compress Checkpoint API v2: durably archives transcript evidence."""
        client = self._client
        if client is None:
            if require_checkpoint:
                raise RuntimeError("Babelea client is not initialized for pre-compress checkpoint")
            return ""

        text_rows: List[Tuple[str, str]] = []
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "")
            if role not in ("user", "assistant"):
                continue
            txt = _extract_message_text(m.get("content"))
            if txt:
                text_rows.append((role, txt))

        if not text_rows:
            return "babelea-checkpoint:empty"

        payload = json.dumps(text_rows, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        with self._state_lock:
            if digest in self._checkpoint_digests:
                return f"babelea-checkpoint:{digest[:12]}"

        try:
            today_day = _current_utc_day()
            # Distill first so an ingest failure never leaves duplicate turns on retry.
            pending: Dict[str, Tuple[str, str]] = {}
            for role, txt in text_rows:
                row = f"{role}: {txt}"
                key = hashlib.sha256(row.encode("utf-8")).hexdigest()
                with self._state_lock:
                    if key not in self._archived_msg_digests:
                        pending[key] = (row[:2000], txt[:4000] if role == "user" else "")

            batch: List[str] = []
            batch_len = 0
            for _, user_text in pending.values():
                if not user_text:
                    continue
                if batch and batch_len + len(user_text) > 4000:
                    self._mutate(client, "babelea_neveremem_ingest", {"text": "\n".join(batch)})
                    batch.clear()
                    batch_len = 0
                batch.append(user_text)
                batch_len += len(user_text) + 1
            if batch:
                self._mutate(client, "babelea_neveremem_ingest", {"text": "\n".join(batch)})

            for key, (row, _) in pending.items():
                self._mutate(client, "babelea_memory_append", {
                    "session_id": self._session_id, "turn_id": f"ckpt-{key}",
                    "day": today_day, "text": row,
                })
                with self._state_lock:
                    if self._client is client:
                        _remember_digest(self._archived_msg_digests, key)
            with self._state_lock:
                if self._client is client:
                    _remember_digest(self._checkpoint_digests, digest)
            return f"babelea-checkpoint:{digest[:12]}"
        except Exception:
            if require_checkpoint:
                raise
            logger.warning("Babelea on_pre_compress best-effort checkpoint failed", exc_info=True)
            return ""

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        client = self._client
        if client is None:
            return
        prev = ""
        if isinstance(metadata, dict):
            prev = str(metadata.get("previous_content") or "").strip()
        try:
            if action == "remove" and not prev:
                prev = (content or "").strip()
            if target == "user" or (prev and action in ("remove", "replace")):
                new_text = ((content or "").strip()
                            if target == "user" and action in ("add", "replace") else "")
                args: Dict[str, Any] = {"text": new_text, "force_core": True, "pin": True}
                if prev and action in ("remove", "replace"):
                    args["remove_core_text"] = prev
                if new_text or "remove_core_text" in args:
                    self._mutate(client, "babelea_neveremem_ingest", args)
            if prev and action in ("replace", "remove"):
                q = client.call_tool("babelea_query", {"query": prev, "top_k": 4})
                for h in q.get("hits") or []:
                    if isinstance(h, dict) and str(h.get("text") or "").strip() == prev:
                        fid = h.get("fact_id")
                        if isinstance(fid, int) or (isinstance(fid, str) and fid.isdigit()):
                            self._mutate(client, "babelea_tombstone", {"fact_id": str(fid)})
            if target != "user" and action in ("add", "replace") and (content or "").strip():
                self._mutate(client, "babelea_upsert", {
                    "text": content.strip(), "pack": target or "memory", "auto_supersede": True,
                })
        except Exception as exc:
            logger.debug("Babelea on_memory_write mirror skipped: %s", exc)

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: Any,
    ) -> None:
        del parent_session_id, kwargs
        with self._prefetch_lock:
            if reset or rewound or (new_session_id and new_session_id != self._session_id):
                self._invalidate_prefetch_locked()
            self._session_id = new_session_id or self._session_id

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        del messages
        self._drain_sync_worker(timeout=5.0)

    def shutdown(self) -> None:
        self._drain_sync_worker(timeout=5.0)
        with self._prefetch_lock:
            worker = self._prefetch_thread
            self._invalidate_prefetch_locked()
            client = self._client
            self._client = None
        if worker is not None and worker.is_alive():
            worker.join(timeout=1.0)
        if client is not None:
            client.close()

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "babelea_remember",
                "description": (
                    "Store a durable fact, project decision, or user preference in Babelea with "
                    "automatic contradiction supersession and calendar date normalization."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "Atomic statement or fact to remember.",
                        },
                        "pin_core": {
                            "type": "boolean",
                            "description": "If true, pin into permanent core identity/preferences.",
                        },
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "babelea_recall",
                "description": (
                    "Search Babelea's deterministic knowledge pack and episodic conversation "
                    "history (supports Katakana<->English phonetics, 2-3 hop chains, and date/sum ops)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Question or search topic."},
                        "budget_tokens": {
                            "type": "integer",
                            "description": "Exact token budget (default 256).",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "babelea_forget",
                "description": "Tombstone an outdated fact in Babelea by its fact_id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "fact_id": {
                            "type": "string",
                            "description": "64-bit FactId (decimal string or integer) returned by babelea_recall or babelea_remember.",
                        }
                    },
                    "required": ["fact_id"],
                },
            },
        ]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs: Any) -> str:
        del kwargs
        client = self._client
        if client is None:
            return json.dumps({"error": "Babelea provider not initialized"}, ensure_ascii=False)

        if tool_name == "babelea_remember":
            text = str(args.get("text") or "").strip()
            if not text:
                return json.dumps({"error": "missing 'text'"}, ensure_ascii=False)
            pin_core = bool(args.get("pin_core", False))
            up = self._mutate(
                client,
                "babelea_upsert",
                {"text": text, "pack": "hermes", "auto_supersede": True},
            )
            nv = self._mutate(
                client,
                "babelea_neveremem_ingest",
                {"text": text, "force_core": pin_core, "pin": pin_core},
            )
            return json.dumps(
                {
                    "ok": True,
                    "fact_ids": up.get("fact_ids", []),
                    "superseded_ids": up.get("superseded_ids", []),
                    "memory_ids": nv.get("created_ids", []) + nv.get("updated_ids", []),
                },
                ensure_ascii=False,
            )

        if tool_name == "babelea_recall":
            query = str(args.get("query") or "").strip()
            raw_budget = args.get("budget_tokens")
            if raw_budget is None:
                budget = self._budget_tokens
            else:
                try:
                    budget = max(0, _integer(raw_budget, "budget_tokens"))
                except ValueError:
                    return json.dumps({"error": "invalid 'budget_tokens'"})

            if budget == 0:
                return json.dumps(
                    {
                        "passthrough": True,
                        "epistemic_mode": "silent",
                        "intrinsic_premise": "",
                        "best_synthesis": None,
                        "fact_ids": [],
                        "hits": [],
                        "episodic_pack": "",
                    },
                    ensure_ascii=False,
                )

            nv_parts, nv_used = self._inject(client, query, budget // 3)
            budget -= nv_used
            use_mounts = bool(self._mounts and self._recall_mounts and query)
            # Pre-allocate budget between primary `babelea_reason` and `babelea_stigmergy`
            # when peer mounts are active so primary hits cannot starve mounted shards.
            reason_budget = max(1, (budget + 1) // 2) if use_mounts else budget
            reason = client.call_tool(
                "babelea_reason",
                {"query": query, "budget_tokens": reason_budget},
            )
            hits: List[Dict[str, Any]] = [
                h for h in (reason.get("hits") or []) if isinstance(h, dict)
            ]
            fact_ids = [
                str(h["fact_id"])
                for h in hits
                if h.get("fact_id") is not None
            ]
            passthrough = bool(reason.get("passthrough", True))
            epistemic_mode = str(reason.get("epistemic_mode") or "silent")
            premise_parts: List[str] = []
            base_prem = str(reason.get("intrinsic_premise") or "").strip()
            if base_prem:
                premise_parts.append(base_prem)

            # When read-only peer `.bpack` packs are mounted, also search across mounted shards
            # so `babelea_recall` stays consistent with `prefetch()`.
            mounted_slots: List[str] = []
            reason_used = 0 if passthrough else max(0, int(reason.get("total_tokens") or reason_budget))
            stig_budget = max(0, budget - min(reason_budget, reason_used))
            remaining = stig_budget
            if use_mounts and stig_budget > 0:
                stig = client.call_tool(
                    "babelea_stigmergy",
                    {
                        "query": query,
                        "budget_tokens": stig_budget,
                        "max_waves": self._stigmergy_max_waves,
                    },
                )
                if not stig.get("passthrough", True):
                    remaining = max(0, stig_budget - int(stig.get("total_tokens") or stig_budget))
                    passthrough = False
                    if epistemic_mode == "silent":
                        epistemic_mode = "intrinsic"
                    stig_prem = str(stig.get("intrinsic_premise") or "").strip()
                    if stig_prem and stig_prem not in " ".join(premise_parts):
                        premise_parts.append(stig_prem)
                    existing_norm_texts = {
                        _norm_slot_text(str(h.get("text") or "")) for h in hits
                    }
                    activated = stig.get("activated_shards")
                    active_shards = [
                        str(a.get("shard") or "").strip()
                        for a in (activated if isinstance(activated, list) else [])
                        if isinstance(a, dict) and str(a.get("shard") or "").strip()
                    ]
                    mount_shards = [s for s in active_shards if s != "primary"]
                    raw_slots = stig.get("slots")
                    if isinstance(raw_slots, list):
                        for slot in raw_slots:
                            if isinstance(slot, dict):
                                s_txt = str(slot.get("text") or "").strip()
                                slot_shard = str(slot.get("shard") or "").strip()
                            else:
                                s_txt = str(slot).strip()
                                slot_shard = ""
                            if not s_txt:
                                continue
                            norm_txt = _norm_slot_text(s_txt)
                            if slot_shard:
                                source_label = "primary" if slot_shard == "primary" else slot_shard
                            elif not mount_shards:
                                source_label = "primary"
                            elif len(mount_shards) == 1:
                                source_label = mount_shards[0]
                            else:
                                source_label = "mount"

                            if source_label != "primary":
                                mounted_slots.append(s_txt)
                            if norm_txt not in existing_norm_texts:
                                hits.append({"source": source_label, "text": s_txt})
                                existing_norm_texts.add(norm_txt)

            if nv_parts:
                passthrough = False
                if epistemic_mode == "silent":
                    epistemic_mode = "intrinsic"
                seen = {_norm_slot_text(str(h.get("text") or "")) for h in hits}
                for item in nv_parts:
                    if item not in " ".join(premise_parts):
                        premise_parts.append(item)
                    norm = _norm_slot_text(item)
                    if norm not in seen:
                        hits.append({"source": "neveremem", "text": item})
                        seen.add(norm)

            ep = {}
            if remaining > 0:
                ep = client.call_tool(
                    "babelea_memory_pack",
                    {
                        "query": query,
                        "query_day": _current_utc_day(),
                        "budget_tokens": min(remaining, max(1, budget // 2)),
                    },
                )
            out_payload: Dict[str, Any] = {
                "passthrough": passthrough,
                "epistemic_mode": epistemic_mode,
                "intrinsic_premise": " ".join(premise_parts),
                "best_synthesis": reason.get("best_synthesis"),
                "fact_ids": fact_ids,
                "hits": hits,
                "episodic_pack": ep.get("pack_text", ""),
            }
            if mounted_slots:
                out_payload["mounted_slots"] = mounted_slots
            return json.dumps(out_payload, ensure_ascii=False)

        if tool_name == "babelea_forget":
            raw_fid = args.get("fact_id")
            if raw_fid is None or isinstance(raw_fid, bool):
                return json.dumps({"error": "missing or invalid 'fact_id'"}, ensure_ascii=False)
            fid_str = str(raw_fid).strip()
            if not fid_str.isdigit():
                return json.dumps(
                    {"error": f"invalid 'fact_id': {raw_fid!r}"}, ensure_ascii=False
                )
            res = self._mutate(client, "babelea_tombstone", {"fact_id": fid_str})
            return json.dumps(res, ensure_ascii=False)

        raise NotImplementedError(f"Provider {self.name} does not handle tool {tool_name}")

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return [
            {
                "key": "budget_tokens",
                "description": "Exact token budget for automatic per-turn memory prefetch",
                "type": "integer",
                "default": 256,
            },
            {
                "key": "rpc_timeout",
                "description": "Maximum seconds to wait for one babelea RPC exchange",
                "type": "integer",
                "default": 30,
            },
            {
                "key": "store_dir",
                "description": (
                    "Optional shared Babelea directory (e.g. ~/.babelea to share memory with "
                    "Claude Code / Codex / Cursor; leave blank for profile-isolated $HERMES_HOME/babelea)"
                ),
                "type": "text",
                "default": "",
            },
            {
                "key": "prefetch_mode",
                "description": "Automatic prefetch routing: 'auto' (default), 'session_turn', or 'stigmergy'",
                "type": "text",
                "default": "auto",
            },
            {
                "key": "stigmergy_max_waves",
                "description": "Maximum Stigmergy relay waves (1-5, default 3; set 1 for single-wave)",
                "type": "integer",
                "default": 3,
            },
            {
                "key": "recall_mounts",
                "description": "Include mounted read-only .bpack shards in babelea_recall tool calls",
                "type": "boolean",
                "default": True,
            },
        ]

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        home = Path(hermes_home).expanduser()
        existing = load_provider_config(home)
        for k, v in values.items():
            if v is None:
                existing.pop(k, None)
            else:
                existing[k] = v
        atomic_write_json(home / "babelea.json", existing)


def register(ctx: Any) -> None:
    """Hermes Agent memory plugin discovery entry point (`#140058`: fresh instance per load)."""
    ctx.register_memory_provider(BabeleaMemoryProvider())
