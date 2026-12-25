# CLI

The `dqntrain` command drives pipelines from spec JSON files — the same
`RunSpec.to_dict()` shape the TUI and MCP server use.

```bash
dqntrain run --spec run.json              # execute for real
dqntrain run --spec run.json --dry-run    # simulate: no model load, no store writes
dqntrain plan --spec run.json             # print the pipeline without running
dqntrain status --run nexus-v1 --repo you/ckpt
dqntrain runs --store-root ./dqntrain-runs
dqntrain validate --spec run.json         # check every stage dataset (rows/columns/sample)
dqntrain report --run nexus-v1 --repo you/ckpt   # writes <run>-report.md + <run>-progress.svg
dqntrain doctor                           # env, token presence, GPU tools, extras
```

`--repo` selects a Hugging Face store; without it, `--store-root`
(default `./dqntrain-runs`) is used. Store location rules match the
library, so a run started from the TUI, MCP tool, or a notebook shows up
identically in CLI status/report output.

## Reports

`dqntrain report` renders from the store manifest alone (plus per-stage
JSONL logs): a markdown table (stage, status, checkpoints, latest step,
last loss, config hash) and an SVG progress card with one coloured block
per stage. Regenerate it anywhere — laptop, Colab, CI — without loading
a model.
