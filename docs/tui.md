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

Behind the transcript, a slow aurora‑gradient field (violet → sky horizon
glow, echoing the DQN Labs hero) drifts behind the text, with a
gradient‑lettered **DQN TRAIN** watermark on the glow band — log lines
always render on top. Set `DQNTRAIN_TUI_NO_ANIM=1` to freeze it. Scroll
the transcript with the mouse wheel or `pageup`/`pagedown`.

## Flowchart view (`/flow` or `ctrl+f`)

The pipeline drawn as chained boxes — drop order *is* execution order (it
is a linear `Sequential` pipeline):

- **Click a box** to select it; **click it again** (or press `enter`) to
  edit its kind/name/dataset/hyperparameters (`ctrl+s` saves, `esc` cancels).
- **Drag a box** left/right to reorder stages; dropping re‑sorts the
  pipeline by box position.
- **Palette chips** (`+ SFT`, `+ DPO`, …) append a new stage.
- **Keyboard equivalents** (no mouse needed): `←/→` select,
  `shift+←/→` reorder, `enter` edit, `delete` remove, `esc` back.

Mouse dragging needs terminal mouse reporting; with `--no-mouse` (or in
Colab-like environments) the keyboard path covers everything.

## SSH, Colab, and mouse-free use

Everything is keyboard-operable: prompt commands, `ctrl+r/d/s/t/g`, `tab`
between overlay fields, `ctrl+s` to save the config overlay, `esc` to
close overlays. Mouse clicks are optional extras, never required.

```bash
dqntrain-tui --no-mouse                 # disable mouse reporting entirely
DQNTRAIN_TUI_NO_MOUSE=1 dqntrain-tui    # same, via environment
```

Over SSH without a tty (or inside a Jupyter/Colab kernel, where a full
terminal UI usually cannot run), use the headless modes — plain stdout,
no Textual needed:

```bash
dqntrain-tui --dry-run                  # simulate the example pipeline
dqntrain-tui --spec run.json --dry-run  # simulate a saved spec
dqntrain-tui --spec run.json --run      # execute it for real
```

`run.json` is the `RunSpec.to_dict()` shape (`name`, `base`, `repo`,
`four_bit`, `stages`); the TUI's `/save` command writes a Python script,
and the same spec can be dumped with `RunSpec.to_dict()` from Python.
In Colab-like environments mouse reporting is disabled automatically.
