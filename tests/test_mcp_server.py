"""MCP server tools over a local store (no network, no model loads)."""
import json

import pytest

pytest.importorskip("mcp")

from dqntrain.hub import LocalStore
from dqntrain.state import empty_manifest
from dqntrain.tui import RunSpec, StageSpec


def _seed_store(tmp_path):
    store = LocalStore(tmp_path / "store")
    manifest = empty_manifest()
    manifest["stages"] = [
        {"name": "sft", "status": "done", "checkpoints": [{"path": "ckpt-10"}], "config_hash": "abc"},
        {"name": "grpo", "status": "running", "checkpoints": [], "config_hash": "def"},
    ]
    store.write_manifest("myrun", manifest)
    return store


def test_status_and_list_runs(tmp_path):
    from dqntrain.mcp_server import list_runs, status

    _seed_store(tmp_path)
    result = status("myrun", local_store=str(tmp_path / "store"))
    assert result["exists"] is True
    assert result["done"] == 1
    assert result["stages"][0]["latest_checkpoint"] == "ckpt-10"

    missing = status("nope", local_store=str(tmp_path / "store"))
    assert missing["exists"] is False

    runs = list_runs(local_store=str(tmp_path / "store"))
    assert runs == [{"run": "myrun", "exists": True, "done": 1, "stages": 2}]


def test_plan_builds_without_running(tmp_path):
    from dqntrain.mcp_server import plan

    spec = RunSpec(
        name="planned",
        base="Qwen/Qwen3-4B",
        store_root=str(tmp_path / "store"),
        stages=[
            StageSpec("SFT", "sft", "org/data"),
            StageSpec("Reward", "reward", "org/prefs"),
            StageSpec("Merge", "merged"),
        ],
    )
    result = plan(json.dumps(spec.to_dict()))
    assert result["name"] == "planned"
    assert [s["kind"] for s in result["stages"]] == ["SFT", "Reward", "Merge"]
    # Planning must not write anything to the store.
    assert not (tmp_path / "store" / "planned").exists()


def test_server_registers_tools():
    import asyncio

    from dqntrain.mcp_server import build_server

    async def _names():
        tools = await build_server().list_tools()
        return {t.name for t in tools}

    names = asyncio.run(_names())
    assert names == {
        "dqntrain_status",
        "dqntrain_plan",
        "dqntrain_run",
        "dqntrain_list_runs",
        "dqntrain_report",
        "dqntrain_validate_data",
    }
