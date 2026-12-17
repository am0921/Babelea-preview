"""`hermes babelea <status|query|remember|compact>` CLI subcommands."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from . import BabeleaMemoryProvider


def _active_hermes_home() -> Path:
    try:
        from hermes_constants import get_hermes_home  # type: ignore[import-not-found]

        return Path(get_hermes_home()).expanduser()
    except ImportError:
        raw = os.environ.get("HERMES_HOME", "").strip()
        return Path(raw).expanduser() if raw else (Path.home() / ".hermes")


def _run_cli(args: Any) -> None:
    sub = getattr(args, "babelea_cmd", None)
    prov = BabeleaMemoryProvider()
    exit_code = 1
    try:
        if sub not in ("status", "remember", "query", "compact"):
            exit_code = 2
            raise ValueError("Usage: hermes babelea <status|remember|query|compact>")

        # Use the provider's validated paths for both startup and reporting.
        prov.initialize(f"cli-{sub}", hermes_home=str(_active_hermes_home()))
        client = prov._client
        if client is None or prov._store_dir is None:
            raise RuntimeError("Babelea provider did not initialize")
        if sub == "status":
            result = {
                "ok": True,
                "provider": "babelea",
                "binary": client._binary,
                "store_dir": str(prov._store_dir),
                "stats": client.call_tool("babelea_stats", {}),
            }
        elif sub == "compact":
            result = client.call_tool(
                "babelea_compact", {"out_path": str(prov._store_dir / "memory.bpack")}
            )
        elif sub == "remember":
            result = json.loads(prov.handle_tool_call(
                "babelea_remember", {"text": args.text, "pin_core": args.core}
            ))
        else:
            result = json.loads(prov.handle_tool_call("babelea_recall", {"query": args.query}))
        if "error" in result or result.get("ok") is False:
            raise RuntimeError(result.get("error") or f"{sub} failed")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as exc:
        print(
            json.dumps(
                {"ok": False, "provider": "babelea", "error": str(exc)},
                indent=2,
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        sys.exit(exit_code)
    finally:
        prov.shutdown()


def register_cli(subparser: Any) -> None:
    subs = subparser.add_subparsers(dest="babelea_cmd")
    subs.add_parser("status", help="Show Babelea store paths and live fact/memory counts")

    p_rem = subs.add_parser("remember", help="Store a durable fact in Babelea")
    p_rem.add_argument("text", help="Atomic statement to store")
    p_rem.add_argument("--core", action="store_true", help="Pin into permanent core layer")

    p_q = subs.add_parser("query", help="Test Babelea recall and passthrough for a query")
    p_q.add_argument("query", help="Query text")

    subs.add_parser("compact", help="Compact live .bwal delta facts into mmap memory.bpack")
    subparser.set_defaults(func=_run_cli)
