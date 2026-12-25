"""Dataset validation for pipeline specs: catch bad data before GPU time.

``validate_spec`` runs the exact ``load_stage_data`` path (load, shuffle,
limit, filter, rename, map, required-column check) for every stage that
has a dataset, and reports rows/columns/a sample row per stage. Stages
without data (Merge, Eval, ExportGGUF) are reported as skipped.
"""
from __future__ import annotations


def validate_spec(spec, loader=None) -> list[dict]:
    """Validate every dataset in a RunSpec. Returns one dict per stage.

    ``loader`` is injectable for tests; by default the real
    ``load_stage_data`` runs (which loads datasets — HF datasets need
    network or a populated cache).
    """
    from .data import load_stage_data
    from .tui import build_stage

    load = loader or load_stage_data
    results: list[dict] = []
    for stage_spec in spec.stages:
        stage = build_stage(stage_spec)
        data = getattr(stage, "data", None)
        entry = {"name": stage.name, "kind": stage.kind}
        if data is None:
            results.append({**entry, "status": "skipped", "reason": "no dataset"})
            continue
        try:
            loaded = load(data, stage.kind)
        except Exception as exc:  # report, don't raise: validation is a report
            results.append({**entry, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            continue
        train = loaded["train"]
        sample = {}
        if len(train):
            try:
                first = next(iter(train))
            except Exception:
                first = train.rows[0] if getattr(train, "rows", None) else {}
            sample = {k: str(v)[:80] for k, v in dict(first).items()}
        results.append(
            {
                **entry,
                "status": "ok",
                "rows": len(train),
                "eval_rows": len(loaded["eval"]) if loaded.get("eval") is not None else None,
                "columns": list(train.column_names),
                "sample": sample,
            }
        )
    return results
