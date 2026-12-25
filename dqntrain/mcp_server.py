"""dqntrain MCP server: let coding agents drive pipelines over stdio.

Requires the optional ``mcp`` extra (``pip install dqntrain[mcp]``), then::

    dqntrain-mcp        # serves on stdio for MCP clients (Claude Code, etc.)

Tools (all take/return plain JSON-compatible dicts):

- ``dqntrain_status(run, repo?, local_store?)`` — manifest stage statuses.
- ``dqntrain_plan(spec_json)`` — build a pipeline from a RunSpec JSON dict
  and report its stages without loading a model or touching the store.
- ``dqntrain_run(spec_json)`` — execute the pipeline (blocking; long runs
  should be launched by the agent/human with a timeout in mind).
- ``dqntrain_list_runs(repo?, local_store?)`` — runs visible in a store.

A spec is the ``RunSpec.to_dict()`` shape: ``name``, ``base``, ``repo``
(empty = local store), ``four_bit``, ``max_seq_length``, ``store_root``,
and ``stages`` (each a ``StageSpec`` dict). ``HF_TOKEN`` env is used for
Hub-backed stores, mirroring the library itself.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .tui import build_pipeline, spec_from_dict

try:
    from mcp.server.fastmcp import FastMCP as _Server  # mcp 1.x

    _MCP = True
except ImportError:  # mcp 2.x renamed FastMCP to MCPServer
    try:
        from mcp.server.mcpserver import MCPServer as _Server

        _MCP = True
    except ImportError:  # pragma: no cover - exercised only without the extra
        _MCP = False


def _store(repo: str = "", local_store: str = ""):
    from .hub import HFStore, LocalStore

    if repo:
        return HFStore(repo)
    root = local_store or os.environ.get("DQNTRAIN_STORE", "./dqntrain-runs")
    return LocalStore(Path(root))


def _summarize_manifest(manifest) -> dict:
    if not manifest:
        return {"exists": False, "stages": []}
    stages = []
    for record in manifest.get("stages", []):
        checkpoints = record.get("checkpoints") or []
        stages.append(
            {
                "name": record.get("name"),
                "status": record.get("status"),
                "checkpoints": len(checkpoints),
                "latest_checkpoint": checkpoints[-1]["path"] if checkpoints else None,
                "config_hash": record.get("config_hash"),
            }
        )
    lock = manifest.get("lock") or {}
    return {
        "exists": True,
        "stages": stages,
        "done": sum(1 for s in stages if s["status"] == "done"),
        "lock_holder": lock.get("holder"),
        "lock_heartbeat": lock.get("heartbeat"),
    }


def status(run: str, repo: str = "", local_store: str = "") -> dict:
    """Stage statuses for one run, read from its store manifest."""
    store = _store(repo, local_store)
    return {"run": run, "store": store.describe(), **_summarize_manifest(store.read_manifest(run))}


def plan(spec_json: str) -> dict:
    """Build (but do not run) the pipeline described by a RunSpec JSON string."""
    spec = spec_from_dict(json.loads(spec_json))
    pipe = build_pipeline(spec)
    return {
        "name": pipe.name,
        "base": spec.base,
        "store": pipe.store.describe(),
        "stages": [s.to_dict() for s in spec.stages],
    }


def run_pipeline(spec_json: str) -> dict:
    """Execute the pipeline from a RunSpec JSON string (blocking)."""
    spec = spec_from_dict(json.loads(spec_json))
    pipe = build_pipeline(spec)
    pipe.run()
    return {"run": pipe.name, "store": pipe.store.describe(), **_summarize_manifest(pipe.store.read_manifest(pipe.name))}


def list_runs(repo: str = "", local_store: str = "") -> list[dict]:
    """List runs visible in a store, with per-run stage tallies."""
    store = _store(repo, local_store)
    out: list[dict] = []
    if hasattr(store, "root"):  # LocalStore: one directory per run
        root = Path(store.root)
        names = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []
    else:  # HFStore: manifests live at <run>/manifest.json in the repo
        from huggingface_hub import HfApi

        files = HfApi(token=os.environ.get("HF_TOKEN")).list_repo_files(repo)
        names = sorted({f.split("/")[0] for f in files if f.endswith("/manifest.json")})
    for name in names:
        summary = _summarize_manifest(store.read_manifest(name))
        out.append({"run": name, "exists": summary["exists"], "done": summary.get("done", 0),
                    "stages": len(summary.get("stages", []))})
    return out


def build_server():
    """Create the FastMCP server with dqntrain tools registered."""
    if not _MCP:
        raise RuntimeError("mcp package is not installed; run: pip install 'dqntrain[mcp]'")
    server = _Server("dqntrain")

    @server.tool()
    def dqntrain_status(run: str, repo: str = "", local_store: str = "") -> dict:
        """Stage statuses for one run, read from its store manifest."""
        return status(run, repo, local_store)

    @server.tool()
    def dqntrain_plan(spec_json: str) -> dict:
        """Build (do not run) the pipeline from a RunSpec JSON string; returns its stages."""
        return plan(spec_json)

    @server.tool()
    def dqntrain_run(spec_json: str) -> dict:
        """Execute the pipeline from a RunSpec JSON string. Blocking — long runs take long."""
        return run_pipeline(spec_json)

    @server.tool()
    def dqntrain_list_runs(repo: str = "", local_store: str = "") -> list[dict]:
        """List runs in a store (local root or HF repo), with stage tallies."""
        return list_runs(repo, local_store)

    @server.tool()
    def dqntrain_validate_data(spec_json: str) -> list[dict]:
        """Validate each stage dataset in a RunSpec: rows, columns, sample row."""
        from .validate import validate_spec

        return validate_spec(spec_from_dict(json.loads(spec_json)))

    @server.tool()
    def dqntrain_report(run: str, repo: str = "", local_store: str = "") -> dict:
        """Markdown + SVG progress report for one run, read from its store."""
        from .report import build_report

        markdown, svg = build_report(_store(repo, local_store), run)
        return {"run": run, "markdown": markdown, "svg": svg}

    return server


def main(argv=None):
    """Console entry point: ``dqntrain-mcp`` (stdio transport)."""
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if any(a in ("-h", "--help") for a in args):
        print("dqntrain-mcp — dqntrain MCP server (stdio)\n\nTools: dqntrain_status, dqntrain_plan,\ndqntrain_run, dqntrain_list_runs, dqntrain_validate_data, dqntrain_report\n\nEnvironment: HF_TOKEN (Hub stores), DQNTRAIN_STORE (default local store root).")
        return
    if not _MCP:
        raise SystemExit("mcp package is not installed. Install the MCP extra: pip install 'dqntrain[mcp]'")
    build_server().run()


if __name__ == "__main__":
    main()
