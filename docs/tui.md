# TUI console

`dqntrain` ships an optional terminal console, in the style of modern
coding-agent TUIs: a status bar, a streaming transcript, and a prompt
line at the bottom.

```bash
pip install "dqntrain[tui]"
dqntrain-tui            # or: python -m dqntrain.tui
```

## Working in the TUI

Type a command at the `›` prompt (or use the keyboard shortcuts):

| Command | Effect |
|---|---|
| `/run` (`ctrl+r`) | Run the pipeline for real; output streams into the transcript |
| `/dry` (`ctrl+d`) | Simulate the stages without loading a model or touching the store |
| `/add <kind> <name> <dataset> [k=v ...]` | Append a stage, e.g. `/add SFT sft-code org/data epochs=2 lr=1e-4 batch=8` |
| `/remove [name]` | Remove the last stage, or the named one |
| `/stages` (`ctrl+t`) | Stage list overlay with live statuses |
| `/config` (`ctrl+g`) | Overlay editing run name, base model, and store (empty repo = local `./dqntrain-runs`) |
| `/status` | Refresh stage statuses from the store manifest |
| `/save [file.py]` (`ctrl+s`) | Export the current spec as a runnable pipeline script |
| `/example` | Load the nexus demo pipeline (SFT → GRPO → Merge) |
| `/clear`, `/help`, `/quit` | Clear transcript / list commands / exit |

The status bar shows the run name, base model, store, and how many stages
are done. Real runs execute in a thread and stream stdout/stderr into the
transcript; stage statuses afterwards are read back from the manifest, so
what the TUI shows is always the same resumable state a wiped notebook
would resume from.
