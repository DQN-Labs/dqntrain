# MCP server

`dqntrain` ships an MCP (Model Context Protocol) server so coding agents
(Claude Code, Cursor, OpenCode, …) can inspect and drive pipelines
directly, instead of shelling out to scripts.

```bash
pip install "dqntrain[mcp]"
dqntrain-mcp            # stdio transport; configure it in your MCP client
```

Example client configuration (Claude Code / generic MCP client):

```json
{
  "mcpServers": {
    "dqntrain": {
      "command": "dqntrain-mcp",
      "env": { "HF_TOKEN": "...", "DQNTRAIN_STORE": "./dqntrain-runs" }
    }
  }
}
```

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `dqntrain_status` | `run`, optional `repo`, optional `local_store` | Stage statuses, checkpoint counts, lock holder/heartbeat from the store manifest |
| `dqntrain_plan` | `spec_json` | The built pipeline's stages (runs nothing, loads no model) |
| `dqntrain_run` | `spec_json` | Executes the pipeline (blocking) and returns final statuses |
| `dqntrain_validate_data` | `spec_json` | Per-stage dataset check: rows, columns, sample row |
| `dqntrain_report` | `run`, optional `repo`/`local_store` | Markdown + SVG progress report from the manifest |
| `dqntrain_list_runs` | optional `repo`, `local_store` | Runs visible in a store, with stage tallies |

A *spec* is the `RunSpec.to_dict()` JSON shape: `name`, `base`, `repo`
(empty = local store), `four_bit`, `max_seq_length`, `store_root`, and
`stages` — each stage a `StageSpec` dict (`kind`, `name`, `data`, `epochs`,
`lr`, `batch`, `grad_accum`, `save_every`, LoRA and trainer knobs). The
TUI's `/save` exports the same spec as a Python script; `dqntrain_plan`
is the safe way for an agent to validate a spec before spending GPU time.

`dqntrain_run` is synchronous and long-running by nature — launch it from
an agent with appropriate timeouts, or run training yourself and let the
agent drive status/plan/list calls.
