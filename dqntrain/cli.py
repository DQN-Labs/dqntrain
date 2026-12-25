"""dqntrain command-line front end: run / plan / status / runs / report / doctor.

Examples:
    dqntrain run --spec run.json
    dqntrain run --spec run.json --dry-run
    dqntrain plan --spec run.json
    dqntrain status --run nexus-v1 --repo you/ckpt
    dqntrain report --run nexus-v1 --repo you/ckpt
    dqntrain doctor
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def _load_spec(path: str):
    from .tui import spec_from_dict

    try:
        data = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise SystemExit(f"error: spec file not found: {path}")
    except json.JSONDecodeError as e:
        raise SystemExit(f"error: invalid JSON in {path}: {e.msg} (line {e.lineno})")
    try:
        return spec_from_dict(data)
    except (TypeError, ValueError, KeyError) as e:
        raise SystemExit(f"error: invalid spec in {path}: {e}")


def _store(repo: str, store_root: str):
    from .hub import HFStore, LocalStore

    if repo:
        return HFStore(repo)
    return LocalStore(Path(store_root or "./dqntrain-runs"))


def _cmd_run(args) -> int:
    from .tui import build_pipeline, run_headless_dry

    spec = _load_spec(args.spec)
    if args.dry_run:
        run_headless_dry(spec)
    else:
        build_pipeline(spec).run()
    return 0


def _cmd_plan(args) -> int:
    from .tui import build_pipeline

    spec = _load_spec(args.spec)
    pipe = build_pipeline(spec)
    print(f"run: {pipe.name}")
    print(f"base: {spec.base or '-'}")
    print(f"store: {pipe.store.describe()}")
    for stage in spec.stages:
        detail = stage.data or stage.tasks or stage.push_to or "-"
        print(f"- {stage.name} ({stage.kind}) {detail}")
    return 0


def _cmd_validate(args) -> int:
    from .validate import validate_spec

    results = validate_spec(_load_spec(args.spec))
    bad = 0
    for r in results:
        if r["status"] == "ok":
            print(f"{r['name']} ({r['kind']}): ok — {r['rows']} rows, columns={r['columns']}")
        elif r["status"] == "skipped":
            print(f"{r['name']} ({r['kind']}): skipped — {r['reason']}")
        else:
            bad += 1
            print(f"{r['name']} ({r['kind']}): ERROR — {r['error']}")
    return 1 if bad else 0


def _cmd_status(args) -> int:
    from .mcp_server import status

    result = status(args.run, repo=args.repo, local_store=args.store_root)
    print(f"{result['run']} — {result['store']} — exists={result['exists']}")
    for stage in result["stages"]:
        print(
            f"- {stage['name']}: {stage['status']} "
            f"(checkpoints={stage['checkpoints']}, latest={stage['latest_checkpoint']})"
        )
    return 0


def _cmd_runs(args) -> int:
    from .mcp_server import list_runs

    for entry in list_runs(repo=args.repo, local_store=args.store_root):
        print(f"{entry['run']}: {entry['done']}/{entry['stages']} stages done")
    return 0


def _cmd_report(args) -> int:
    from .report import build_report

    store = _store(args.repo, args.store_root)
    try:
        markdown, svg = build_report(store, args.run)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / f"{args.run}-report.md"
    svg_path = out / f"{args.run}-progress.svg"
    md_path.write_text(markdown)
    svg_path.write_text(svg)
    print(md_path)
    print(svg_path)
    return 0


def _cmd_doctor(args) -> int:
    import importlib.util

    from .env import env_report

    info = env_report()
    for key, value in info.items():
        print(f"{key}: {value}")
    hf_token = bool(__import__("os").environ.get("HF_TOKEN")) or (
        Path.home() / ".cache" / "huggingface" / "token"
    ).exists()
    print(f"hf_token_present: {hf_token}")
    print(f"nvidia_smi: {shutil.which('nvidia-smi') or 'not found'}")
    print(f"rocm_smi: {shutil.which('rocm-smi') or 'not found'}")
    free_gb = shutil.disk_usage(".").free / 1e9
    print(f"disk_free_gb: {free_gb:.1f}")
    print(f"textual_extra: {'installed' if importlib.util.find_spec('textual') else 'missing (pip install dqntrain[tui])'}")
    print(f"mcp_extra: {'installed' if importlib.util.find_spec('mcp') else 'missing (pip install dqntrain[mcp])'}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dqntrain", description="dqntrain pipelines from the command line")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="execute a pipeline spec (or simulate with --dry-run)")
    p_run.add_argument("--spec", required=True, help="RunSpec JSON file")
    p_run.add_argument("--dry-run", action="store_true", help="simulate stages; load no model")
    p_run.set_defaults(func=_cmd_run)

    p_plan = sub.add_parser("plan", help="print a spec's stages without running")
    p_plan.add_argument("--spec", required=True)
    p_plan.set_defaults(func=_cmd_plan)

    p_status = sub.add_parser("status", help="stage statuses for one run")
    p_status.add_argument("--run", required=True)
    p_status.add_argument("--repo", default="", help="HF store repo (empty = local store)")
    p_status.add_argument("--store-root", default="", help="local store root override")
    p_status.set_defaults(func=_cmd_status)

    p_runs = sub.add_parser("runs", help="list runs in a store")
    p_runs.add_argument("--repo", default="")
    p_runs.add_argument("--store-root", default="")
    p_runs.set_defaults(func=_cmd_runs)

    p_report = sub.add_parser("report", help="write <run>-report.md and <run>-progress.svg")
    p_report.add_argument("--run", required=True)
    p_report.add_argument("--repo", default="")
    p_report.add_argument("--store-root", default="")
    p_report.add_argument("--out-dir", default=".")
    p_report.set_defaults(func=_cmd_report)

    p_validate = sub.add_parser("validate", help="check every stage dataset in a spec (rows, columns, sample)")
    p_validate.add_argument("--spec", required=True)
    p_validate.set_defaults(func=_cmd_validate)

    p_doctor = sub.add_parser("doctor", help="environment, credentials, GPU and extras check")
    p_doctor.set_defaults(func=_cmd_doctor)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
