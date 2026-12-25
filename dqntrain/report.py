"""Run reports rendered from a store manifest: markdown + SVG progress card.

Everything here reads only the store (manifest + per-stage JSONL logs), so
a report can be regenerated anywhere — laptop, Colab, CI — without loading
a model. The SVG mirrors the Molab/Iris Studio ``progress.svg`` idea: one
block per stage, coloured by status, chained left to right.
"""
from __future__ import annotations

import json
from xml.sax.saxutils import escape

_STATUS_COLORS = {
    "done": "#2fbf71",
    "running": "#f5b84c",
    "pending": "#56617c",
    "new": "#3a4358",
    "failed": "#e5534b",
    "error": "#e5534b",
}


def summarize(manifest) -> list[dict]:
    """Per-stage summary rows from a manifest dict (possibly None)."""
    if not manifest:
        return []
    rows = []
    for record in manifest.get("stages", []):
        checkpoints = record.get("checkpoints") or []
        rows.append(
            {
                "name": record.get("name", "?"),
                "status": record.get("status", "?"),
                "checkpoints": len(checkpoints),
                "latest_step": checkpoints[-1].get("step") if checkpoints else None,
                "config_hash": record.get("config_hash", "-"),
            }
        )
    return rows


def _last_loss(log_text: str | None) -> float | None:
    if not log_text:
        return None
    for line in reversed(log_text.strip().splitlines()):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if "loss" in record:
            return record["loss"]
        metrics = record.get("metrics") or {}
        if "loss" in metrics:
            return metrics["loss"]
    return None


def markdown_report(run: str, store_desc: str, manifest, stage_logs: dict | None = None) -> str:
    rows = summarize(manifest)
    done = sum(1 for r in rows if r["status"] == "done")
    lines = [
        f"# dqntrain report — `{run}`",
        "",
        f"- Store: `{store_desc}`",
        f"- Stages done: **{done}/{len(rows)}**",
    ]
    lock = (manifest or {}).get("lock") or {}
    if lock.get("holder"):
        lines.append(f"- Lock: `{lock.get('holder')}` (heartbeat {lock.get('heartbeat')})")
    lines += [
        "",
        "| Stage | Status | Checkpoints | Latest step | Last loss | Config hash |",
        "|---|---|---|---|---|---|",
    ]
    stage_logs = stage_logs or {}
    for row in rows:
        loss = _last_loss(stage_logs.get(row["name"]))
        lines.append(
            f"| {row['name']} | {row['status']} | {row['checkpoints']} | "
            f"{row['latest_step'] if row['latest_step'] is not None else '-'} | "
            f"{loss if loss is not None else '-'} | `{row['config_hash']}` |"
        )
    return "\n".join(lines) + "\n"


def progress_svg(manifest, title: str = "") -> str:
    """SVG progress card: one coloured block per stage, chained by arrows."""
    rows = summarize(manifest)
    per_row = 4
    block_w, block_h, gap_x, gap_y = 150, 48, 28, 36
    n_rows = max(1, (len(rows) + per_row - 1) // per_row)
    width = per_row * block_w + (per_row - 1) * gap_x + 32
    height = n_rows * block_h + (n_rows - 1) * gap_y + 64
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="monospace">',
        f'<rect width="{width}" height="{height}" rx="10" fill="#0b0e17"/>',
    ]
    if title:
        parts.append(
            f'<text x="16" y="24" fill="#9db8dd" font-size="13">{escape(title)}</text>'
        )
    for i, row in enumerate(rows):
        r, c = divmod(i, per_row)
        x = 16 + c * (block_w + gap_x)
        y = 40 + r * (block_h + gap_y)
        color = _STATUS_COLORS.get(row["status"], "#3a4358")
        parts.append(
            f'<rect x="{x}" y="{y}" width="{block_w}" height="{block_h}" rx="8" fill="#12172a" stroke="{color}" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{x + 10}" y="{y + 20}" fill="#e8f1ff" font-size="12">{escape(row["name"])}</text>'
        )
        parts.append(
            f'<text x="{x + 10}" y="{y + 38}" fill="{color}" font-size="11">{escape(row["status"])}</text>'
        )
        if c + 1 < per_row and i + 1 < len(rows):
            ax = x + block_w + 4
            ay = y + block_h // 2
            parts.append(
                f'<line x1="{ax}" y1="{ay}" x2="{ax + gap_x - 8}" y2="{ay}" stroke="#56617c" stroke-width="2"/>'
                f'<polygon points="{ax + gap_x - 8},{ay - 4} {ax + gap_x - 8},{ay + 4} {ax + gap_x},{ay}" fill="#56617c"/>'
            )
    parts.append("</svg>")
    return "".join(parts)


def build_report(store, run: str) -> tuple[str, str]:
    """(markdown, svg) for a run, read entirely from its store."""
    manifest = store.read_manifest(run)
    if manifest is None:
        raise ValueError(f"no manifest for run {run!r} in {store.describe()}")
    logs = {}
    for record in manifest.get("stages", []):
        name = record.get("name", "?")
        raw = store.read_bytes(run, f"logs/{name}.jsonl")
        logs[name] = raw.decode("utf-8", errors="ignore") if raw else None
    return (
        markdown_report(run, store.describe(), manifest, logs),
        progress_svg(manifest, title=f"{run} — {store.describe()}"),
    )
