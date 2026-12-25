"""CLI + report generation over a seeded local store (no network, no models)."""
import json

from dqntrain.cli import main
from dqntrain.hub import LocalStore
from dqntrain.report import build_report, progress_svg, summarize
from dqntrain.state import empty_manifest
from dqntrain.tui import example_spec


def _seed(tmp_path):
    store = LocalStore(tmp_path / "store")
    manifest = empty_manifest()
    manifest["stages"] = [
        {"name": "sft", "status": "done", "checkpoints": [{"step": 50, "path": "sft/ckpt-50"}], "config_hash": "abc"},
        {"name": "grpo", "status": "running", "checkpoints": [], "config_hash": "def"},
    ]
    store.write_manifest("myrun", manifest)
    store.write_file("myrun", "logs/sft.jsonl", b'{"step": 50, "loss": 0.42}\n', "seed log")
    return store


def test_status_runs_and_report(tmp_path, capsys, monkeypatch):
    _seed(tmp_path)
    root = str(tmp_path / "store")

    assert main(["status", "--run", "myrun", "--store-root", root]) == 0
    out = capsys.readouterr().out
    assert "sft: done" in out

    assert main(["runs", "--store-root", root]) == 0
    assert "myrun: 1/2 stages done" in capsys.readouterr().out

    monkeypatch.chdir(tmp_path)
    assert main(["report", "--run", "myrun", "--store-root", root]) == 0
    md = (tmp_path / "myrun-report.md").read_text()
    svg = (tmp_path / "myrun-progress.svg").read_text()
    assert "| sft | done | 1 | 50 | 0.42 | `abc` |" in md
    assert "<svg" in svg and "sft" in svg and "grpo" in svg


def test_report_helpers():
    manifest = {"stages": [{"name": "a", "status": "done", "checkpoints": [{"step": 3}], "config_hash": "x"}]}
    rows = summarize(manifest)
    assert rows[0]["latest_step"] == 3
    svg = progress_svg(manifest, title="t")
    assert svg.startswith("<svg") and "#2fbf71" in svg


def test_plan_and_dry_run_cli(tmp_path, capsys):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(example_spec().to_dict()))

    assert main(["plan", "--spec", str(spec_path)]) == 0
    out = capsys.readouterr().out
    assert "sft-code (SFT)" in out

    assert main(["run", "--spec", str(spec_path), "--dry-run"]) == 0
    assert "[dry-run]" in capsys.readouterr().out


def test_doctor_runs(capsys):
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "python:" in out
    assert "hf_token_present:" in out
