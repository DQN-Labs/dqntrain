"""ExportGGUF stage (fake converter) and dataset validation."""
import json
from types import SimpleNamespace

import pytest

import dqntrain as dq
import dqntrain.stages as stages
from dqntrain.hub import LocalStore
from dqntrain.tui import RunSpec, StageSpec
from dqntrain.validate import validate_spec


def test_export_gguf_merges_converts_and_finishes(tmp_path, hfakes, monkeypatch):
    seen = {}

    def fake_run(cmd, capture_output=True, text=True):
        seen["cmd"] = cmd
        outfile = cmd[cmd.index("--outfile") + 1]
        with open(outfile, "wb") as fh:
            fh.write(b"GGUF-fake")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(stages, "_find_converter", lambda stage: "/fake/convert_hf_to_gguf.py")
    monkeypatch.setattr(stages.subprocess, "run", fake_run)

    store = LocalStore(tmp_path / "store")
    pipe = dq.Sequential(
        "exprun",
        base="base",
        store=store,
        cache_dir=str(tmp_path / "cache"),
        stages=[dq.ExportGGUF("gguf", out_dtype="q4_k_m")],
    )
    pipe.run()

    assert seen["cmd"][1] == "/fake/convert_hf_to_gguf.py"
    assert "--outtype" in seen["cmd"] and "q4_k_m" in seen["cmd"]
    gguf = tmp_path / "store" / "exprun" / "gguf" / "final" / "exprun-q4_k_m.gguf"
    assert gguf.read_bytes() == b"GGUF-fake"
    summary = pipe.store.read_manifest("exprun")
    assert summary["stages"][0]["status"] == "done"


def test_export_converter_missing_raises(monkeypatch):
    monkeypatch.setattr(stages.shutil, "which", lambda name: None)
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    with pytest.raises(RuntimeError, match="converter not found"):
        stages._find_converter(dq.ExportGGUF("gguf"))


def test_validate_spec_ok_skipped_error(datasets):
    datasets("org/data", [{"messages": [{"role": "user", "content": "hi"}]} for _ in range(3)])
    spec = RunSpec(
        name="v",
        stages=[
            StageSpec("SFT", "sft", "org/data"),
            StageSpec("Merge", "merged"),
            StageSpec("SFT", "bad", "org/missing"),
        ],
    )
    results = validate_spec(spec)
    by_name = {r["name"]: r for r in results}
    assert by_name["sft"]["status"] == "ok"
    assert by_name["sft"]["rows"] == 3
    assert by_name["merged"]["status"] == "skipped"
    assert by_name["bad"]["status"] == "error"


def test_cli_validate_exit_codes(tmp_path, datasets, capsys):
    from dqntrain.cli import main

    datasets("org/data", [{"prompt": "q", "answer": "a"}])
    spec = RunSpec(name="v", stages=[StageSpec("GRPO", "g", "org/data")])
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec.to_dict()))
    assert main(["validate", "--spec", str(path)]) == 0
    assert "ok — 1 rows" in capsys.readouterr().out

    bad = RunSpec(name="v", stages=[StageSpec("GRPO", "g", "org/missing")])
    path.write_text(json.dumps(bad.to_dict()))
    assert main(["validate", "--spec", str(path)]) == 1
