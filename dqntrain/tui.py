"""dqntrain TUI: a Claude Code-style terminal console for pipeline runs.

Requires the optional ``tui`` extra (``pip install dqntrain[tui]``). The
spec -> pipeline builders and the command parser in this module are
importable without Textual so they can be unit-tested headless.

Layout is transcript-first: a status bar on top, the streaming log in the
middle, and a prompt line at the bottom. Type a slash command (``/help``)
or press ctrl+r/ctrl+d. Stage and run configuration live in overlay
screens (``/stages``, ``/config``) instead of a persistent form.
"""
from __future__ import annotations

import argparse
import io
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

try:  # Optional dependency; the pure builders below must work without it.
    from textual import work
    from textual.app import App, ComposeResult
    from textual.containers import Horizontal, Vertical

    try:
        from textual.containers import VerticalScroll
    except ImportError:  # textual < ~0.47 kept it in widgets
        from textual.widgets import VerticalScroll

    from textual.screen import Screen
    from textual.widgets import Button, Checkbox, DataTable, Footer, Input, Label, RichLog, Select, Static
    from textual.widget import Widget

    _TEXTUAL = True
except ImportError:  # pragma: no cover - exercised only without the extra
    _TEXTUAL = False


STAGE_KINDS = ("SFT", "DPO", "GRPO", "Reward", "Merge", "ExportGGUF", "Eval")


@dataclass
class StageSpec:
    """One pipeline stage as edited in the TUI."""

    kind: str = "SFT"
    name: str = "sft"
    data: str = ""
    epochs: float = 1.0
    lr: float = 2e-4
    batch: int = 1
    grad_accum: int = 4
    save_every: int = 50
    # GRPO / Eval / Merge extras; empty keeps the library defaults.
    reward: str = "boxed"
    tasks: str = ""
    limit: int | None = None
    push_to: str = ""
    dtype: str = "bf16"
    # LoRA + trainer knobs surfaced by the TUI (unset = library defaults).
    lora_r: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    packing: bool = False
    completion_only_loss: bool = False
    temperature: float | None = None
    top_p: float | None = None
    warmup_ratio: float | None = None
    lr_scheduler_type: str = ""
    optim: str = ""
    weight_decay: float | None = None
    logging_steps: int | None = None

    def to_dict(self):
        return {
            "kind": self.kind,
            "name": self.name,
            "data": self.data,
            "epochs": self.epochs,
            "lr": self.lr,
            "batch": self.batch,
            "grad_accum": self.grad_accum,
            "save_every": self.save_every,
            "reward": self.reward,
            "tasks": self.tasks,
            "limit": self.limit,
            "push_to": self.push_to,
            "dtype": self.dtype,
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "packing": self.packing,
            "completion_only_loss": self.completion_only_loss,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "warmup_ratio": self.warmup_ratio,
            "lr_scheduler_type": self.lr_scheduler_type,
            "optim": self.optim,
            "weight_decay": self.weight_decay,
            "logging_steps": self.logging_steps,
        }


@dataclass
class RunSpec:
    """Everything the TUI needs to build and run one pipeline."""

    name: str = "nexus-run"
    base: str = "Qwen/Qwen3-4B"
    repo: str = ""  # Empty means a local store under ./dqntrain-runs.
    four_bit: bool = False
    max_seq_length: int = 2048
    store_root: str = ""  # Local store root override (empty = env/default).
    stages: list[StageSpec] = field(default_factory=list)

    def to_dict(self):
        return {
            "name": self.name,
            "base": self.base,
            "repo": self.repo,
            "four_bit": self.four_bit,
            "max_seq_length": self.max_seq_length,
            "store_root": self.store_root,
            "stages": [s.to_dict() for s in self.stages],
        }


def example_spec() -> RunSpec:
    """The nexus-style demo pipeline from ``examples/nexus_pipeline.py``."""
    return RunSpec(
        name="nexus-demo",
        base="Qwen/Qwen2.5-0.5B-Instruct",
        stages=[
            StageSpec("SFT", "sft-code", "trl-lib/Capybara", epochs=1, lr=2e-4, batch=1, grad_accum=4, save_every=10),
            StageSpec("GRPO", "grpo-code", "trl-lib/DeepMath-103K", epochs=1, lr=5e-6, batch=1, grad_accum=4, save_every=10),
            StageSpec("Merge", "merged"),
        ],
    )


def build_stage(spec: StageSpec):
    """Turn one spec into a dqntrain stage object (no model is loaded)."""
    import dqntrain as dq
    from dqntrain.rewards import contains_reward, format_reward

    train_kwargs = dict(epochs=spec.epochs, lr=spec.lr, batch=spec.batch, grad_accum=spec.grad_accum)
    if spec.warmup_ratio is not None:
        train_kwargs["warmup_ratio"] = spec.warmup_ratio
    if spec.lr_scheduler_type:
        train_kwargs["lr_scheduler_type"] = spec.lr_scheduler_type
    if spec.optim:
        train_kwargs["optim"] = spec.optim
    if spec.weight_decay is not None:
        train_kwargs["weight_decay"] = spec.weight_decay
    if spec.logging_steps is not None:
        train_kwargs["logging_steps"] = spec.logging_steps
    if spec.kind == "SFT":
        train_kwargs["packing"] = spec.packing
        train_kwargs["completion_only_loss"] = spec.completion_only_loss
    if spec.kind == "GRPO":
        if spec.temperature is not None:
            train_kwargs["temperature"] = spec.temperature
        if spec.top_p is not None:
            train_kwargs["top_p"] = spec.top_p
    train = dq.Train(**train_kwargs)
    lora = dq.LoRA(r=spec.lora_r, alpha=spec.lora_alpha, dropout=spec.lora_dropout)
    if spec.kind == "SFT":
        return dq.SFT(spec.name, data=dq.Data(spec.data), lora=lora, train=train, save_every=spec.save_every)
    if spec.kind == "DPO":
        return dq.DPO(spec.name, data=dq.Data(spec.data), lora=lora, train=train, save_every=spec.save_every)
    if spec.kind == "Reward":
        return dq.Reward(spec.name, data=dq.Data(spec.data), lora=lora, train=train, save_every=spec.save_every)
    if spec.kind == "GRPO":
        if spec.reward == "format+boxed":
            funcs, weights = [format_reward(r"\\boxed\{.*\}"), contains_reward("\\boxed")], [0.2, 1.0]
        else:
            pattern = "\\boxed" if spec.reward in ("", "boxed") else spec.reward
            funcs, weights = [contains_reward(pattern)], None
        return dq.GRPO(
            spec.name,
            data=dq.Data(spec.data),
            reward_funcs=funcs,
            reward_weights=weights,
            lora=lora,
            train=train,
            save_every=spec.save_every,
        )
    if spec.kind == "Merge":
        return dq.Merge(spec.name, push_to=spec.push_to or None, dtype=spec.dtype)
    if spec.kind == "ExportGGUF":
        out_dtype = spec.dtype if spec.dtype not in ("", "bf16") else "q4_k_m"
        return dq.ExportGGUF(spec.name, push_to=spec.push_to or None, out_dtype=out_dtype)
    if spec.kind == "Eval":
        tasks = [t.strip() for t in spec.tasks.split(",") if t.strip()]
        return dq.Eval(spec.name, tasks=tasks, limit=spec.limit)
    raise ValueError(f"unknown stage kind: {spec.kind!r}")


def build_pipeline(spec: RunSpec, cache_dir=None):
    """Build a ``Sequential`` pipeline from a run spec (still no model load)."""
    import dqntrain as dq
    from dqntrain.hub import HFStore, LocalStore

    kwargs = {}
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    store: object = HFStore(spec.repo) if spec.repo else LocalStore(
        Path(spec.store_root or os.environ.get("DQNTRAIN_TUI_STORE", "./dqntrain-runs"))
    )
    return dq.Sequential(
        spec.name,
        base=spec.base or None,
        load=dq.Load(four_bit=spec.four_bit, max_seq_length=spec.max_seq_length),
        stages=[build_stage(s) for s in spec.stages],
        store=store,
        **kwargs,
    )


def spec_from_dict(data: dict) -> RunSpec:
    """Build a RunSpec from the JSON shape written by ``RunSpec.to_dict()``."""
    stages = []
    for raw in data.get("stages", []):
        allowed = {f for f in StageSpec.__dataclass_fields__}
        stages.append(StageSpec(**{k: v for k, v in raw.items() if k in allowed}))
    return RunSpec(
        name=data.get("name", "run"),
        base=data.get("base", ""),
        repo=data.get("repo", ""),
        four_bit=bool(data.get("four_bit", False)),
        max_seq_length=int(data.get("max_seq_length", 2048)),
        store_root=data.get("store_root", ""),
        stages=stages,
    )


def run_headless_dry(spec: RunSpec, delay: float = 0.0) -> dict[str, str]:
    """Dry run without a terminal UI (Colab kernels, plain SSH). Returns statuses."""
    statuses: dict[str, str] = {}
    simulate(spec, print, lambda n, s: statuses.__setitem__(n, s), delay=delay)
    return statuses


def order_by_positions(stages, positions, row_h: int = 7):
    """Reorder stage specs by node (row, x) — the drag-to-reorder rule."""
    return sorted(stages, key=lambda s: (positions[s.name][1] // row_h, positions[s.name][0]))


def simulate(spec: RunSpec, log, set_status, delay: float = 0.45):
    """Dry run: walk the stages, emit log lines, report statuses. Loads nothing."""
    log(f"[dry-run] {spec.name}: base={spec.base or '(none)'} store={spec.repo or 'local ./dqntrain-runs'}")
    for stage in spec.stages:
        set_status(stage.name, "running")
        detail = stage.data or stage.tasks or stage.push_to or ""
        log(f"[dry-run] running {stage.name!r} ({stage.kind}) {detail}".rstrip())
        time.sleep(delay)
        log(f"[dry-run] {stage.name!r} done (simulated, nothing was trained)")
        set_status(stage.name, "done")
    log("[dry-run] pipeline finished — nothing was trained or written to the store")


def spec_to_script(spec: RunSpec) -> str:
    """Render the run spec as a standalone dqntrain pipeline script."""
    lines = [
        '"""Generated by the dqntrain TUI. Run with: python <this file>"""',
        "import dqntrain as dq",
    ]
    if any(s.kind == "GRPO" for s in spec.stages):
        lines.append("from dqntrain.rewards import contains_reward")
    lines += [
        "",
        "pipe = dq.Sequential(",
        f"    {spec.name!r},",
        f"    repo={spec.repo!r}," if spec.repo else "    # repo omitted: set repo=... to use a Hugging Face store,",
        "    # or pass store=dq.hub.LocalStore(...) for a local one.",
        f"    base={spec.base!r},",
        f"    load=dq.Load(four_bit={spec.four_bit}, max_seq_length={spec.max_seq_length}),",
        "    stages=[",
    ]

    def _train_str(s: StageSpec) -> str:
        kw = dict(epochs=s.epochs, lr=s.lr, batch=s.batch, grad_accum=s.grad_accum)
        if s.kind == "SFT":
            kw["packing"] = s.packing
            kw["completion_only_loss"] = s.completion_only_loss
        if s.kind == "GRPO":
            if s.temperature is not None:
                kw["temperature"] = s.temperature
            if s.top_p is not None:
                kw["top_p"] = s.top_p
        if s.warmup_ratio is not None:
            kw["warmup_ratio"] = s.warmup_ratio
        if s.lr_scheduler_type:
            kw["lr_scheduler_type"] = s.lr_scheduler_type
        if s.optim:
            kw["optim"] = s.optim
        if s.weight_decay is not None:
            kw["weight_decay"] = s.weight_decay
        if s.logging_steps is not None:
            kw["logging_steps"] = s.logging_steps
        inner = ", ".join(f"{k}={v!r}" for k, v in kw.items())
        return f"dq.Train({inner})"

    for s in spec.stages:
        lora_str = f"lora=dq.LoRA(r={s.lora_r}, alpha={s.lora_alpha}, dropout={s.lora_dropout}), "
        if s.kind in ("SFT", "DPO", "Reward"):
            lines.append(
                f"        dq.{s.kind}({s.name!r}, data=dq.Data({s.data!r}), "
                f"{lora_str}train={_train_str(s)}, save_every={s.save_every}),"
            )
        elif s.kind == "GRPO":
            pattern = "\\boxed" if s.reward in ("", "boxed") else s.reward
            lines.append(
                f"        dq.GRPO({s.name!r}, data=dq.Data({s.data!r}), "
                f"reward_funcs=[contains_reward({pattern!r})], "
                f"{lora_str}train={_train_str(s)}, save_every={s.save_every}),"
            )
        elif s.kind == "Merge":
            lines.append(f"        dq.Merge({s.name!r}, push_to={s.push_to or None!r}, dtype={s.dtype!r}),")
        elif s.kind == "ExportGGUF":
            out_dtype = s.dtype if s.dtype not in ("", "bf16") else "q4_k_m"
            lines.append(f"        dq.ExportGGUF({s.name!r}, push_to={s.push_to or None!r}, out_dtype={out_dtype!r}),")
        elif s.kind == "Eval":
            tasks = [t.strip() for t in s.tasks.split(",") if t.strip()]
            lines.append(f"        dq.Eval({s.name!r}, tasks={tasks!r}, limit={s.limit!r}),")
    lines += [
        "    ],",
        ")",
        "",
        'if __name__ == "__main__":',
        "    pipe.summary()",
        "    pipe.run()",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Prompt command parser (pure, headless-testable)
# --------------------------------------------------------------------------

HELP_TEXT = """commands:
  /run                  run the pipeline for real (ctrl+r)
  /dry                  dry run: simulate stages, load nothing (ctrl+d)
  /add <kind> <name> <dataset> [k=v ...]   add a stage (epochs/lr/batch/grad_accum/save_every,
                                           lora_r/lora_alpha/lora_dropout, packing,
                                           completion_only_loss, temperature/top_p, warmup_ratio, optim)
  /mcp                  how to launch the dqntrain MCP server for agents
  /remove [name]        remove last stage, or the named one
  /flow                 flowchart canvas: click/drag stages, palette to add (ctrl+f)
  /stages               show the stage list overlay (ctrl+t)
  /config               edit run name / base / store (ctrl+g)
  /status               refresh stage statuses from the store manifest
  /save [file.py]       export the spec as a runnable script (ctrl+s)
  /example              load the nexus demo pipeline
  /clear                clear the transcript
  /help                 this message
  /quit                 exit (ctrl+q)"""

_INT_KEYS = {"batch", "grad_accum", "save_every", "limit", "lora_r", "lora_alpha", "logging_steps"}
_FLOAT_KEYS = {"epochs", "lr", "lora_dropout", "temperature", "top_p", "warmup_ratio", "weight_decay"}
_BOOL_KEYS = {"packing", "completion_only_loss"}
_STR_KEYS = {"reward", "tasks", "push_to", "dtype", "lr_scheduler_type", "optim"}


def parse_command(text: str) -> dict:
    """Parse one prompt line into an action dict. Pure and deterministic."""
    raw = text.strip()
    if not raw:
        return {"type": "noop"}
    if not raw.startswith("/"):
        return {"type": "word", "word": raw.split()[0].lower()}
    parts = raw[1:].split()
    cmd, args = parts[0].lower(), parts[1:]
    if cmd in ("run", "dry", "status", "stages", "config", "example", "clear", "help", "flow", "mcp"):
        return {"type": cmd}
    if cmd in ("quit", "exit", "q"):
        return {"type": "quit"}
    if cmd == "save":
        return {"type": "save", "path": args[0] if args else None}
    if cmd == "remove":
        return {"type": "remove", "name": args[0] if args else None}
    if cmd == "add":
        if len(args) < 3:
            return {"type": "error", "message": "usage: /add <kind> <name> <dataset> [k=v ...]"}
        kind = args[0].upper()
        if kind not in STAGE_KINDS:
            return {"type": "error", "message": f"unknown stage kind {args[0]!r} (expected one of {', '.join(STAGE_KINDS)})"}
        spec = StageSpec(kind=kind, name=args[1], data=args[2])
        for token in args[3:]:
            if "=" not in token:
                return {"type": "error", "message": f"expected k=v, got {token!r}"}
            key, value = token.split("=", 1)
            if key in _INT_KEYS:
                setattr(spec, key, int(float(value)))
            elif key in _FLOAT_KEYS:
                setattr(spec, key, float(value))
            elif key in _BOOL_KEYS:
                setattr(spec, key, value.lower() in ("1", "true", "yes"))
            elif key in _STR_KEYS:
                setattr(spec, key, value)
            else:
                return {"type": "error", "message": f"unknown option {key!r}"}
        if kind == "Eval":
            spec.tasks = spec.data
        if kind in ("Merge", "ExportGGUF"):
            spec.push_to = spec.data if spec.data != "org/dataset" else ""
        return {"type": "add", "stage": spec}
    return {"type": "error", "message": f"unknown command /{cmd} — try /help"}


# --------------------------------------------------------------------------
# Textual application (optional extra): transcript-first, prompt-driven
# --------------------------------------------------------------------------
if _TEXTUAL:

    class StagesScreen(Screen):
        """Read-only stage list overlay."""

        CSS = """
        StagesScreen { align: center middle; }
        #stages-box { width: 90; height: auto; max-height: 80%; border: round #2b3a6e; background: #0d1120; padding: 1 2; }
        #stages-title { color: #7cc4ff; text-style: bold; margin-bottom: 1; }
        #stages-table { height: auto; max-height: 24; }
        """

        def __init__(self, spec: RunSpec, statuses: dict):
            super().__init__()
            self.spec = spec
            self.statuses = statuses

        def compose(self) -> ComposeResult:
            with Vertical(id="stages-box"):
                yield Static(f"STAGES — {self.spec.name}", id="stages-title")
                table = DataTable(id="stages-table")
                table.cursor_type = "row"
                yield table
                yield Static("esc to close")

        def on_mount(self) -> None:
            table = self.query_one("#stages-table", DataTable)
            for col in ("#", "stage", "kind", "data", "status"):
                table.add_column(col, key=col)
            for i, s in enumerate(self.spec.stages, 1):
                detail = s.data or s.tasks or s.push_to or "-"
                table.add_row(str(i), s.name, s.kind, detail, self.statuses.get(s.name, "new"), key=s.name)

        def on_key(self, event) -> None:
            if event.key == "escape":
                self.app.pop_screen()

    class ConfigScreen(Screen):
        """Run settings overlay: name / base / store repo."""

        CSS = """
        ConfigScreen { align: center middle; }
        #config-box { width: 70; height: auto; border: round #2b3a6e; background: #0d1120; padding: 1 2; }
        #config-title { color: #7cc4ff; text-style: bold; margin-bottom: 1; }
        #config-box Input { margin-bottom: 1; background: #11162a; color: #e8f1ff; }
        """
        BINDINGS = [("ctrl+s", "save", "Save"), ("escape", "cancel", "Cancel")]

        def __init__(self, spec: RunSpec):
            super().__init__()
            self.spec = spec

        def compose(self) -> ComposeResult:
            with Vertical(id="config-box"):
                yield Static("RUN CONFIG", id="config-title")
                yield Label("run name")
                yield Input(value=self.spec.name, id="cfg-name")
                yield Label("base model")
                yield Input(value=self.spec.base, id="cfg-base")
                yield Label("HF store repo (empty = local ./dqntrain-runs)")
                yield Input(value=self.spec.repo, id="cfg-repo")
                yield Label("max_seq_length")
                yield Input(value=str(self.spec.max_seq_length), id="cfg-max-seq")
                yield Checkbox("load in 4-bit (four_bit)", value=self.spec.four_bit, id="cfg-four-bit")
                with Horizontal():
                    yield Button("Save", id="cfg-save", variant="primary")
                    yield Button("Cancel", id="cfg-cancel")

        def action_save(self) -> None:
            self.spec.name = self.query_one("#cfg-name", Input).value.strip() or self.spec.name
            self.spec.base = self.query_one("#cfg-base", Input).value.strip()
            self.spec.repo = self.query_one("#cfg-repo", Input).value.strip()
            try:
                self.spec.max_seq_length = int(float(self.query_one("#cfg-max-seq", Input).value or 2048))
            except ValueError:
                self.app._log("config: max_seq_length must be a number")
                return
            self.spec.four_bit = bool(self.query_one("#cfg-four-bit", Checkbox).value)
            self.app.pop_screen()
            self.app._log(f"config: run={self.spec.name!r} base={self.spec.base!r} repo={self.spec.repo or '(local)'}")
            self.app._refresh_statusbar()

        def action_cancel(self) -> None:
            self.app.pop_screen()

        def on_button_pressed(self, event: Button.Pressed) -> None:
            if event.button.id == "cfg-save":
                self.action_save()
            else:
                self.action_cancel()

    # -- flowchart canvas ---------------------------------------------------

    NODE_W = 24
    NODE_H = 5
    GAP_X = 4
    ROW_H = 7

    class FlowCanvas(Widget):
        """Draws the pipeline as chained boxes; mouse drag reorders, click edits."""

        can_focus = True

        def __init__(self, spec: RunSpec, statuses: dict, on_edit, on_reorder):
            super().__init__()
            self.spec = spec
            self.statuses = statuses
            self.on_edit = on_edit
            self.on_reorder = on_reorder
            self.positions: dict[str, tuple[int, int]] = {}
            self.selected = 0
            self._drag_name: str | None = None
            self._grab = (0, 0)
            self._moved = False
            self._was_selected = False

        # layout -----------------------------------------------------------
        def _per_row(self) -> int:
            return max(1, (self.size.width + GAP_X) // (NODE_W + GAP_X))

        def relayout(self) -> None:
            per_row = self._per_row()
            for i, stage in enumerate(self.spec.stages):
                row, col = divmod(i, per_row)
                self.positions[stage.name] = (col * (NODE_W + GAP_X), row * ROW_H)
            rows = (len(self.spec.stages) + per_row - 1) // per_row if self.spec.stages else 1
            self.styles.height = rows * ROW_H + 1
            self.refresh()

        def on_resize(self) -> None:
            self.relayout()

        def on_mount(self) -> None:
            self.relayout()

        # drawing ----------------------------------------------------------
        def _box_lines(self, stage: StageSpec, selected: bool):
            border = "bold #a78bfa" if selected else "#3d4a6b"
            body = "#e8f1ff" if selected else "#9db8dd"
            width = NODE_W
            glyph = {"done": "✓", "running": "●"}.get(self.statuses.get(stage.name, "new"), "○")
            title = f" {stage.kind} "
            top = "┌" + title + "─" * max(0, width - len(title) - 2) + "┐"
            def line(content: str):
                inner = (" " + content)[: width - 2].ljust(width - 2)
                return f"│{inner}│"
            lines = [
                top,
                line(f"{glyph} {stage.name}"),
                line(stage.data or stage.tasks or stage.push_to or "-"),
                line(f"ep {stage.epochs} · lr {stage.lr:g}"),
                "└" + "─" * (width - 2) + "┘",
            ]
            styled = []
            for idx, text in enumerate(lines):
                style = border if idx in (0, NODE_H - 1) else body
                styled.append((text, style))
            return styled

        def render_line(self, y: int):
            from rich.text import Text

            width = self.size.width or 80
            canvas = [" "] * width
            styles: list[tuple[int, int, str]] = []

            def put(x: int, text: str, style: str) -> None:
                for j, ch in enumerate(text):
                    if 0 <= x + j < width:
                        canvas[x + j] = ch
                styles.append((x, x + len(text), style))

            ordered = sorted(self.spec.stages, key=lambda s: self.positions.get(s.name, (0, 0)))
            per_row = self._per_row()
            # horizontal arrows between neighbours in the same row (mid-height only)
            for a, b in zip(ordered, ordered[1:]):
                ax, ay = self.positions[a.name]
                bx, by = self.positions[b.name]
                if ay == by and bx > ax + NODE_W and y == ay + NODE_H // 2:
                    gap = bx - (ax + NODE_W)
                    put(ax + NODE_W, "─" * max(0, gap - 1) + ("▶" if gap >= 2 else "─"), "#5f708f")
            # vertical connector after the last node of each row
            for i, stage in enumerate(ordered):
                if (i + 1) % per_row == 0 and i + 1 < len(ordered):
                    x, yy = self.positions[stage.name]
                    mid = x + NODE_W // 2
                    for cy in range(yy + NODE_H, yy + ROW_H):
                        if y == cy:
                            put(mid, "↓" if cy == yy + ROW_H - 1 else "│", "#5f708f")
            for idx, stage in enumerate(ordered):
                x, yy = self.positions[stage.name]
                if yy <= y < yy + NODE_H:
                    text, style = self._box_lines(stage, idx == self.selected)[y - yy]
                    put(x, text, style)
            from rich.segment import Segment
            from rich.style import Style
            from textual.strip import Strip

            segments: list[Segment] = []
            pos = 0
            for start, end, style in sorted(styles):
                if start > pos:
                    segments.append(Segment("".join(canvas[pos:start]), Style()))
                end = min(end, width)
                if end > start:
                    segments.append(Segment("".join(canvas[start:end]), Style.parse(style)))
                pos = max(pos, end)
            if pos < width:
                segments.append(Segment("".join(canvas[pos:]), Style()))
            return Strip(segments, width)

        # mouse: select / drag-reorder / click-again-to-edit ----------------
        def _local(self, event) -> tuple[int, int]:
            return event.x - self.region.x, event.y - self.region.y

        def _node_at(self, x: int, y: int) -> int | None:
            for i, stage in enumerate(self.spec.stages):
                nx, ny = self.positions.get(stage.name, (0, 0))
                if nx <= x < nx + NODE_W and ny <= y < ny + NODE_H:
                    return i
            return None

        def on_mouse_down(self, event) -> None:
            lx, ly = self._local(event)
            idx = self._node_at(lx, ly)
            if idx is None:
                return
            self.focus()
            self._was_selected = idx == self.selected
            self.selected = idx
            stage = self.spec.stages[idx]
            nx, ny = self.positions[stage.name]
            self._drag_name = stage.name
            self._grab = (lx - nx, ly - ny)
            self._moved = False
            self.capture_mouse()
            self.refresh()

        def on_mouse_move(self, event) -> None:
            if self._drag_name is None:
                return
            lx, ly = self._local(event)
            nx = max(0, lx - self._grab[0])
            ny = max(0, ly - self._grab[1])
            ox, oy = self.positions[self._drag_name]
            if abs(nx - ox) + abs(ny - oy) > 1:
                self._moved = True
            self.positions[self._drag_name] = (nx, ny)
            self.refresh()

        def on_mouse_up(self, event) -> None:
            if self._drag_name is None:
                return
            name, moved, was_selected = self._drag_name, self._moved, self._was_selected
            self._drag_name = None
            self.release_mouse()
            if moved:
                self.spec.stages[:] = order_by_positions(self.spec.stages, self.positions)
                self.selected = next(i for i, s in enumerate(self.spec.stages) if s.name == name)
                self.on_reorder(name)
                self.relayout()
            elif was_selected:
                self.on_edit(self.spec.stages[self.selected])
            self.refresh()

    class StageEditScreen(Screen):
        """Edit one stage's fields (opened by clicking a selected flowchart node)."""

        CSS = """
        StageEditScreen { align: center middle; }
        #edit-box { width: 64; height: auto; border: round #2b3a6e; background: #0d1120; padding: 1 2; }
        #edit-title { color: #7cc4ff; text-style: bold; margin-bottom: 1; }
        #edit-box Input, #edit-box Select { margin-bottom: 1; background: #11162a; color: #e8f1ff; }
        """
        BINDINGS = [("ctrl+s", "save", "Save"), ("escape", "cancel", "Cancel")]

        def __init__(self, stage: StageSpec):
            super().__init__()
            self.stage = stage

        def compose(self) -> ComposeResult:
            s = self.stage
            with VerticalScroll(id="edit-box"):
                yield Static(f"EDIT STAGE — {s.name}", id="edit-title")
                yield Label("kind")
                yield Select([(k, k) for k in STAGE_KINDS], value=s.kind, id="ed-kind")
                yield Label("name")
                yield Input(value=s.name, id="ed-name")
                yield Label("dataset / tasks / push-to")
                yield Input(value=s.data or s.tasks or s.push_to, id="ed-data")
                yield Label("epochs · lr · batch · grad_accum · save_every")
                yield Input(value=str(s.epochs), id="ed-epochs")
                yield Input(value=str(s.lr), id="ed-lr")
                yield Input(value=str(s.batch), id="ed-batch")
                yield Input(value=str(s.grad_accum), id="ed-grad")
                yield Input(value=str(s.save_every), id="ed-save")
                yield Label("LoRA r · alpha · dropout")
                yield Input(value=str(s.lora_r), id="ed-lora-r")
                yield Input(value=str(s.lora_alpha), id="ed-lora-alpha")
                yield Input(value=str(s.lora_dropout), id="ed-lora-dropout")
                yield Label("SFT: packing · completion_only_loss (true/false)")
                yield Input(value=str(s.packing).lower(), id="ed-packing")
                yield Input(value=str(s.completion_only_loss).lower(), id="ed-col")
                yield Label("GRPO sampling: temperature · top_p (blank = default)")
                yield Input(value="" if s.temperature is None else str(s.temperature), id="ed-temp")
                yield Input(value="" if s.top_p is None else str(s.top_p), id="ed-top-p")
                yield Label("warmup_ratio · lr_scheduler · optim · weight_decay · logging_steps")
                yield Input(value="" if s.warmup_ratio is None else str(s.warmup_ratio), id="ed-warmup")
                yield Input(value=s.lr_scheduler_type, id="ed-sched")
                yield Input(value=s.optim, id="ed-optim")
                yield Input(value="" if s.weight_decay is None else str(s.weight_decay), id="ed-wd")
                yield Input(value="" if s.logging_steps is None else str(s.logging_steps), id="ed-log-steps")
                with Horizontal():
                    yield Button("Save", id="ed-save-btn", variant="primary")
                    yield Button("Delete stage", id="ed-delete")
                    yield Button("Cancel", id="ed-cancel")

        def action_save(self) -> None:
            q = lambda sel: self.query_one(sel, Input).value.strip()  # noqa: E731
            old_name = self.stage.name
            self.stage.kind = str(self.query_one("#ed-kind", Select).value)
            self.stage.name = q("#ed-name") or old_name
            data = q("#ed-data")
            if self.stage.kind == "Eval":
                self.stage.tasks = data
            elif self.stage.kind in ("Merge", "ExportGGUF"):
                self.stage.push_to = data
            else:
                self.stage.data = data
            def _opt_float(sel):
                raw = q(sel)
                return float(raw) if raw else None

            def _opt_int(sel):
                raw = q(sel)
                return int(float(raw)) if raw else None

            try:
                self.stage.epochs = float(q("#ed-epochs") or 1)
                self.stage.lr = float(q("#ed-lr") or 2e-4)
                self.stage.batch = int(float(q("#ed-batch") or 1))
                self.stage.grad_accum = int(float(q("#ed-grad") or 1))
                self.stage.save_every = int(float(q("#ed-save") or 50))
                self.stage.lora_r = int(float(q("#ed-lora-r") or 16))
                self.stage.lora_alpha = int(float(q("#ed-lora-alpha") or 16))
                self.stage.lora_dropout = float(q("#ed-lora-dropout") or 0)
                self.stage.packing = q("#ed-packing").lower() in ("1", "true", "yes")
                self.stage.completion_only_loss = q("#ed-col").lower() in ("1", "true", "yes")
                self.stage.temperature = _opt_float("#ed-temp")
                self.stage.top_p = _opt_float("#ed-top-p")
                self.stage.warmup_ratio = _opt_float("#ed-warmup")
                self.stage.lr_scheduler_type = q("#ed-sched")
                self.stage.optim = q("#ed-optim")
                self.stage.weight_decay = _opt_float("#ed-wd")
                self.stage.logging_steps = _opt_int("#ed-log-steps")
            except ValueError:
                self.app._log("edit: numeric fields must be numbers")
                return
            if old_name != self.stage.name and old_name in self.app.statuses:
                self.app.statuses[self.stage.name] = self.app.statuses.pop(old_name)
            self.app.pop_screen()
            self.app._log(f"stage updated: {self.stage.name!r} ({self.stage.kind})")
            self.app._refresh_statusbar()
            self.app._flow_relayout()

        def action_cancel(self) -> None:
            self.app.pop_screen()

        def on_button_pressed(self, event: Button.Pressed) -> None:
            if event.button.id == "ed-save-btn":
                self.action_save()
            elif event.button.id == "ed-delete":
                self.app._remove_stage(self.stage.name)
                self.app.pop_screen()
                self.app._flow_relayout()
            else:
                self.action_cancel()

    class FlowScreen(Screen):
        """Full-screen flowchart: chained stage boxes, palette, hints."""

        CSS = """
        Screen { background: #080a10; }
        #flow-title { color: #7cc4ff; text-style: bold; padding: 0 1; }
        #flow-canvas { height: auto; margin: 1 1 0 1; }
        #palette { height: 3; padding: 0 1; }
        #pal-label { width: auto; padding-right: 1; }
        #palette Button { margin-right: 1; background: #1a2340; color: #e8f1ff; }
        #flow-hints { color: #5f708f; padding: 0 1 1 1; }
        """
        BINDINGS = [
            ("left", "select_prev", "Prev"),
            ("right", "select_next", "Next"),
            ("shift+left", "move_left", "Move left"),
            ("shift+right", "move_right", "Move right"),
            ("enter", "edit_selected", "Edit"),
            ("delete", "remove_selected", "Remove"),
            ("backspace", "remove_selected", "Remove"),
            ("escape", "close", "Back"),
        ]

        def __init__(self, spec: RunSpec, statuses: dict):
            super().__init__()
            self.spec = spec
            self.statuses = statuses

        def compose(self) -> ComposeResult:
            yield Static("FLOWCHART — drag boxes to reorder · click a selected box to edit", id="flow-title")
            yield FlowCanvas(self.spec, self.statuses, self._edit_stage, self._on_reorder)
            with Horizontal(id="palette"):
                yield Static("add:", id="pal-label")
                for kind in STAGE_KINDS:
                    yield Button(f"+ {kind}", id=f"pal-{kind.lower()}")
            yield Static(
                "←/→ select · shift+←/→ reorder · enter edit · delete remove · esc back (mouse optional)",
                id="flow-hints",
            )

        def on_mount(self) -> None:
            self.query_one(FlowCanvas).focus()

        # helpers shared with the app --------------------------------------
        def _canvas(self) -> FlowCanvas:
            return self.query_one(FlowCanvas)

        def _edit_stage(self, stage: StageSpec) -> None:
            self.app.push_screen(StageEditScreen(stage))

        def _on_reorder(self, name: str) -> None:
            order = " → ".join(s.name for s in self.spec.stages)
            self.app._log(f"reordered ({name} dropped): {order}")

        # actions ------------------------------------------------------------
        def action_close(self) -> None:
            self.app.pop_screen()

        def action_select_prev(self) -> None:
            canvas = self._canvas()
            canvas.selected = max(0, canvas.selected - 1)
            canvas.refresh()

        def action_select_next(self) -> None:
            canvas = self._canvas()
            canvas.selected = min(len(self.spec.stages) - 1, canvas.selected + 1) if self.spec.stages else 0
            canvas.refresh()

        def _swap(self, delta: int) -> None:
            canvas = self._canvas()
            i = canvas.selected
            j = i + delta
            if 0 <= j < len(self.spec.stages):
                self.spec.stages[i], self.spec.stages[j] = self.spec.stages[j], self.spec.stages[i]
                canvas.selected = j
                canvas.relayout()

        def action_move_left(self) -> None:
            self._swap(-1)

        def action_move_right(self) -> None:
            self._swap(1)

        def action_edit_selected(self) -> None:
            if self.spec.stages:
                self._edit_stage(self.spec.stages[self._canvas().selected])

        def action_remove_selected(self) -> None:
            canvas = self._canvas()
            if self.spec.stages:
                gone = self.app._remove_stage(self.spec.stages[canvas.selected].name)
                canvas.selected = max(0, min(canvas.selected, len(self.spec.stages) - 1))
                canvas.relayout()
                if gone:
                    self.app._log(f"removed stage {gone!r}")

        def on_button_pressed(self, event: Button.Pressed) -> None:
            bid = event.button.id or ""
            if not bid.startswith("pal-"):
                return
            kind = bid[4:].upper()
            base_name = kind.lower()
            name = base_name
            n = 2
            while any(s.name == name for s in self.spec.stages):
                name = f"{base_name}-{n}"
                n += 1
            stage = StageSpec(kind=kind, name=name, data="org/dataset" if kind not in ("Merge", "Eval", "ExportGGUF") else "")
            if kind == "Eval":
                stage.tasks = "gsm8k"
            self.spec.stages.append(stage)
            self.statuses[name] = "new"
            canvas = self._canvas()
            canvas.selected = len(self.spec.stages) - 1
            canvas.relayout()
            self.app._log(f"added {kind} stage {name!r} from palette")
            self.app._refresh_statusbar()

    # -- ambient transcript: aurora gradient field + watermark behind the log
    def _lerp_rgb(a, b, t: float):
        return tuple(round(x + (y - x) * t) for x, y in zip(a, b))

    def _rgb_hex(c) -> str:
        return "#%02x%02x%02x" % c

    _AURORA_STOPS = ((8, 10, 16), (38, 26, 84), (23, 64, 110))  # base → violet → sky
    _aurora_cache: dict[int, str] = {}

    def _aurora_color(p: float) -> str:
        key = int(min(1.0, max(0.0, p)) * 32)
        if key not in _aurora_cache:
            t = key / 32
            if t < 0.5:
                rgb = _lerp_rgb(_AURORA_STOPS[0], _AURORA_STOPS[1], t * 2)
            else:
                rgb = _lerp_rgb(_AURORA_STOPS[1], _AURORA_STOPS[2], (t - 0.5) * 2)
            _aurora_cache[key] = _rgb_hex(rgb)
        return _aurora_cache[key]

    class Transcript(Widget):
        """Log lines composited over a slow aurora-gradient field.

        A violet-to-sky horizon glow (echoing the DQN Labs hero) drifts
        behind the text; a gradient-lettered "DQN TRAIN" watermark sits on
        the glow band in the empty space. Log lines always render on top,
        with the field visible only in trailing space.
        """

        can_focus = True
        _CONSOLE = None  # rich Console, created lazily at first render

        def __init__(self, animate: bool = True, **kwargs):
            super().__init__(**kwargs)
            self.lines: list = []  # rich Text objects (markup already parsed)
            self._offset = 0
            self._follow = True
            self._frame = 0
            self._animate = animate and os.environ.get("DQNTRAIN_TUI_NO_ANIM") != "1"

        def on_mount(self) -> None:
            if self._animate:
                self.set_interval(0.18, self._advance)

        def _advance(self) -> None:
            self._frame += 1
            self.refresh()

        # -- log API (mirrors the RichLog calls the app makes) -------------
        def write(self, markup: str) -> None:
            from rich.text import Text

            self.lines.append(Text.from_markup(markup))
            if self._follow:
                self._offset = max(0, len(self.lines) - self.size.height)
            self.refresh()

        def clear(self) -> None:
            self.lines.clear()
            self._offset = 0
            self._follow = True
            self.refresh()

        # -- aurora field ------------------------------------------------------
        def _field_row(self, y: int, width: int):
            from rich.style import Style

            height = max(1, self.size.height)
            t = self._frame * 0.09
            cy = height * 0.42 + 2.0 * math.sin(t * 0.45)
            chars: list[str] = [" "] * width
            styles: list = []
            bgs: list[str] = []
            for x in range(width):
                wave = 0.5 + 0.5 * math.sin(x * 0.055 + t * 1.3 + 1.8 * math.sin(y * 0.22 - t * 0.6))
                horizon = math.exp(-((y - cy) ** 2) / 18.0)
                p = min(1.0, 0.08 + 0.62 * horizon * (0.35 + 0.65 * wave) + 0.10 * wave * horizon)
                bg = _aurora_color(p)
                bgs.append(bg)
                styles.append(Style.parse(f"on {bg}"))
            # watermark: single-line spaced caps with a violet→sky gradient,
            # sitting on the horizon glow band.
            word = "D Q N   T R A I N"
            if y == int(height * 0.42):
                start = max(0, (width - len(word)) // 2)
                for j, ch in enumerate(word):
                    if ch == " " or start + j >= width:
                        continue
                    frac = j / max(1, len(word) - 1)
                    fg = _rgb_hex(_lerp_rgb((196, 181, 253), (125, 211, 252), frac))
                    chars[start + j] = ch
                    styles[start + j] = Style.parse(f"{fg} on {bgs[start + j]}")
            return chars, styles

        # -- rendering ---------------------------------------------------------
        def render_line(self, y: int):
            from rich.console import Console
            from rich.segment import Segment
            from rich.style import Style
            from textual.strip import Strip

            width = self.size.width
            if width <= 0:
                return Strip([], 0)
            if Transcript._CONSOLE is None:
                Transcript._CONSOLE = Console(legacy_windows=False)
            height = max(1, self.size.height)
            if self._follow:
                self._offset = max(0, len(self.lines) - height)
            chars, styles = self._field_row(y, width)
            idx = self._offset + y
            segments: list[Segment] = []
            used = 0
            if idx < len(self.lines):
                log_text = self.lines[idx]
                plain = log_text.plain[:width]
                # Segment the plain text by the Text's own spans (no console
                # padding): boundaries are every span start/end.
                bounds = {0, len(plain)}
                for span in log_text._spans:
                    bounds.add(max(0, min(len(plain), span.start)))
                    bounds.add(max(0, min(len(plain), span.end)))
                ordered_bounds = sorted(bounds)
                for start, end in zip(ordered_bounds, ordered_bounds[1:]):
                    if end <= start:
                        continue
                    style = Style()
                    for span in log_text._spans:
                        if span.start <= start < span.end:
                            style = Style.parse(span.style) if isinstance(span.style, str) else span.style
                    # composite over the aurora field at this x so text sits on the glow
                    if start < len(styles):
                        style = style + styles[start]
                    segments.append(Segment(plain[start:end], style))
                used = sum(len(s.text) for s in segments)
            # trailing field fill after the log text
            run_start = used
            run_style = styles[used] if used < width else Style()
            for x in range(used, width):
                if styles[x] != run_style:
                    if x > run_start:
                        segments.append(Segment("".join(chars[run_start:x]), run_style))
                    run_start = x
                    run_style = styles[x]
            if run_start < width:
                segments.append(Segment("".join(chars[run_start:width]), run_style))
            return Strip(segments, width)

        # -- scrolling ---------------------------------------------------------
        def scroll_by(self, delta: int) -> None:
            height = max(1, self.size.height)
            max_offset = max(0, len(self.lines) - height)
            self._offset = min(max_offset, max(0, self._offset + delta))
            self._follow = self._offset >= max_offset
            self.refresh()

        def on_mouse_scroll_up(self) -> None:
            self.scroll_by(-3)

        def on_mouse_scroll_down(self) -> None:
            self.scroll_by(3)

    class DQNTrainApp(App):
        """Transcript-first console: status bar, streaming log, prompt line."""

        TITLE = "dqntrain"
        SUB_TITLE = "training console"
        BINDINGS = [
            ("ctrl+r", "run_pipeline", "Run"),
            ("ctrl+d", "dry_run", "Dry run"),
            ("ctrl+s", "save_script", "Save script"),
            ("ctrl+t", "show_stages", "Stages"),
            ("ctrl+g", "show_config", "Config"),
            ("ctrl+f", "show_flow", "Flow"),
            ("pageup", "scroll_up", "Scroll up"),
            ("pagedown", "scroll_down", "Scroll down"),
            ("ctrl+q", "quit", "Quit"),
        ]
        CSS = """
        Screen { background: #080a10; }
        #statusbar { height: 1; background: #0d1019; color: #8ea3c4; padding: 0 1; }
        #transcript { height: 1fr; padding: 0 1; background: #080a10; }
        #prompt-row { height: 3; border-top: solid #2b3a6e; background: #0a0d16; padding: 0 1; align: left middle; }
        #prompt-prefix { width: 3; color: #a78bfa; text-style: bold; }
        #prompt { height: 1; border: none; background: #0a0d16; color: #e8f1ff; }
        #prompt:focus { border: none; background: #0a0d16; }
        Footer { background: #0d1019; color: #5f708f; }
        DataTable { background: #0a0d16; color: #c9d6ee; }
        DataTable > .datatable--header { background: #11162a; color: #7cc4ff; text-style: bold; }
        DataTable > .datatable--cursor { background: #1b2542; color: #ffffff; }
        """

        def __init__(self, spec: RunSpec | None = None, dry_delay: float = 0.45, mouse: bool = True):
            # Textual 8 takes mouse reporting as a run() option, not a
            # constructor one; main() forwards it via app.run(mouse=...).
            super().__init__()
            self._mouse_wanted = mouse
            self.spec = spec or example_spec()
            self.dry_delay = dry_delay
            self.statuses: dict[str, str] = {s.name: "new" for s in self.spec.stages}

        def compose(self) -> ComposeResult:
            yield Static("", id="statusbar")
            yield Transcript(id="transcript")
            with Horizontal(id="prompt-row"):
                yield Static("›", id="prompt-prefix")
                yield Input(placeholder="type /help — or press ctrl+r to run", id="prompt")
            yield Footer()

        def on_mount(self) -> None:
            self._refresh_statusbar()
            self._log("dqntrain TUI ready. Type /help for commands, /dry to simulate, /run to train for real.")
            self.query_one("#prompt", Input).focus()

        # -- rendering helpers --------------------------------------------
        def _log(self, line: str) -> None:
            from rich.markup import escape

            text = escape(line)
            if line.startswith("›"):
                text = f"[bold #a78bfa]{text}[/bold #a78bfa]"
            elif line.startswith("ERROR"):
                text = f"[bold #ff7a7a]{text}[/bold #ff7a7a]"
            elif line.startswith("[dry-run]"):
                text = f"[dim]{text}[/dim]"
            elif "done" in line and "running" not in line:
                text = f"[#7ee2a8]{text}[/#7ee2a8]"
            self.query_one("#transcript", Transcript).write(text)

        def _refresh_statusbar(self) -> None:
            done = sum(1 for s in self.statuses.values() if s == "done")
            total = len(self.spec.stages)
            filled = int(done * 10 / total) if total else 0
            bar_graph = "█" * filled + "░" * (10 - filled)
            bar = self.query_one("#statusbar", Static)
            store = self.spec.repo or "./dqntrain-runs (local)"
            bar.update(
                f"[bold #e8f1ff]◆ {self.spec.name}[/bold #e8f1ff]  "
                f"[dim]{self.spec.base or '-'}[/dim]  ·  {store}  ·  "
                f"[#7ee2a8]{bar_graph}[/] {done}/{total} done"
            )

        def _set_status(self, name: str, status: str) -> None:
            self.statuses[name] = status
            self._refresh_statusbar()

        # -- prompt handling ----------------------------------------------
        def on_input_submitted(self, event: Input.Submitted) -> None:
            if event.input.id != "prompt":
                return
            text = event.value
            event.input.clear()
            if text.strip():
                self._log(f"› {text.strip()}")
            action = parse_command(text)
            kind = action["type"]
            if kind == "noop":
                return
            if kind == "error":
                self._log(action["message"])
            elif kind == "word":
                self._log(f"unknown input {action['word']!r} — type /help for commands")
            elif kind == "help":
                self._log(HELP_TEXT)
            elif kind == "quit":
                self.exit()
            elif kind == "clear":
                self.query_one("#transcript", Transcript).clear()
            elif kind == "example":
                self.spec = example_spec()
                self.statuses = {s.name: "new" for s in self.spec.stages}
                self._refresh_statusbar()
                self._log("loaded example pipeline: nexus-demo (SFT → GRPO → Merge)")
            elif kind == "add":
                stage: StageSpec = action["stage"]
                if any(s.name == stage.name for s in self.spec.stages):
                    self._log(f"stage {stage.name!r} already exists")
                else:
                    self.spec.stages.append(stage)
                    self.statuses[stage.name] = "new"
                    self._refresh_statusbar()
                    self._log(f"added {stage.kind} stage {stage.name!r} ({stage.data})")
            elif kind == "remove":
                removed = self._remove_stage(action.get("name"))
                self._log(f"removed stage {removed!r}" if removed else "nothing to remove")
            elif kind == "mcp":
                self._log("MCP server: pip install 'dqntrain[mcp]' then run `dqntrain-mcp` (stdio).")
                self._log("Tools: dqntrain_status, dqntrain_plan, dqntrain_run, dqntrain_list_runs. See docs (MCP server).")
            elif kind == "flow":
                self.action_show_flow()
            elif kind == "stages":
                self.action_show_stages()
            elif kind == "config":
                self.action_show_config()
            elif kind == "save":
                self.action_save_script(action.get("path"))
            elif kind == "dry":
                self.action_dry_run()
            elif kind == "run":
                self.action_run_pipeline()
            elif kind == "status":
                self._refresh_from_store()

        def _remove_stage(self, name: str | None) -> str | None:
            if not self.spec.stages:
                return None
            index = next((i for i, s in enumerate(self.spec.stages) if s.name == name), None)
            if index is None:
                if name is not None:
                    return None
                index = len(self.spec.stages) - 1
            gone = self.spec.stages.pop(index)
            self.statuses.pop(gone.name, None)
            self._refresh_statusbar()
            return gone.name

        # -- overlays -------------------------------------------------------
        def _flow_relayout(self) -> None:
            for screen in self.screen_stack:
                if isinstance(screen, FlowScreen):
                    screen.query_one(FlowCanvas).relayout()
                    break

        def action_show_flow(self) -> None:
            self.push_screen(FlowScreen(self.spec, self.statuses))

        def action_scroll_up(self) -> None:
            self.query_one("#transcript", Transcript).scroll_by(-10)

        def action_scroll_down(self) -> None:
            self.query_one("#transcript", Transcript).scroll_by(10)

        def action_show_stages(self) -> None:
            self.push_screen(StagesScreen(self.spec, dict(self.statuses)))

        def action_show_config(self) -> None:
            self.push_screen(ConfigScreen(self.spec))

        # -- actions --------------------------------------------------------
        def action_save_script(self, path: str | None = None) -> None:
            target = Path(path or f"{self.spec.name}.py")
            target.write_text(spec_to_script(self.spec))
            self._log(f"wrote {target} ({len(self.spec.stages)} stages)")

        def _refresh_from_store(self) -> None:
            try:
                pipe = build_pipeline(self.spec)
                manifest = pipe.store.read_manifest(pipe.name)
            except Exception as exc:
                self._log(f"status refresh failed: {exc}")
                return
            if not manifest:
                self._log(f"{pipe.name}: no manifest yet in {pipe.store.describe()}")
                return
            for record in manifest.get("stages", []):
                self.statuses[record.get("name", "?")] = record.get("status", "?")
            self._refresh_statusbar()
            done = sum(1 for s in self.statuses.values() if s == "done")
            self._log(f"status from {pipe.store.describe()}: {done}/{len(self.spec.stages)} done")

        @work(thread=True, exclusive=True)
        def _dry_worker(self, spec: RunSpec) -> None:
            def log(line: str) -> None:
                self.call_from_thread(self._log, line)

            def set_status(name: str, status: str) -> None:
                self.call_from_thread(self._set_status, name, status)

            simulate(spec, log, set_status, delay=self.dry_delay)

        def action_dry_run(self) -> None:
            self._dry_worker(self.spec)

        @work(thread=True, exclusive=True)
        def _run_worker(self, spec: RunSpec) -> None:
            import contextlib
            import sys

            app = self

            class _Writer(io.TextIOBase):
                def write(self, text: str) -> int:
                    for line in text.splitlines():
                        if line.strip():
                            app.call_from_thread(app._log, line)
                    return len(text)

                def flush(self) -> None:
                    pass

            pipe = build_pipeline(spec)
            app.call_from_thread(app._log, f"running {pipe.name} (store: {pipe.store.describe()})")
            writer = _Writer()
            try:
                with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                    pipe.run()
                app.call_from_thread(app._log, f"{pipe.name}: finished")
            except Exception as exc:
                app.call_from_thread(app._log, f"ERROR: {type(exc).__name__}: {exc}")
            finally:
                app.call_from_thread(app._refresh_from_store)

        def action_run_pipeline(self) -> None:
            self._run_worker(self.spec)


def _looks_like_colab() -> bool:
    return any(k in os.environ for k in ("COLAB_GPU", "COLAB_TPU_ADDR", "COLAB_RELEASE_TAG"))


def main(argv=None):
    """Console entry point: ``dqntrain-tui`` / ``python -m dqntrain.tui``.

    Without flags this launches the full-screen TUI. ``--dry-run`` / ``--run``
    with an optional ``--spec run.json`` execute headless (plain stdout), for
    SSH sessions without a tty and for Jupyter/Colab kernels. ``--no-mouse``
    disables mouse reporting (also auto-enabled in Colab-like environments);
    every action remains available from the keyboard.
    """
    parser = argparse.ArgumentParser(prog="dqntrain-tui", description="dqntrain training console")
    parser.add_argument("--spec", help="JSON run spec (RunSpec.to_dict shape); default: example pipeline")
    parser.add_argument("--dry-run", action="store_true", help="simulate the pipeline headless and exit")
    parser.add_argument("--run", action="store_true", help="execute the pipeline headless and exit")
    parser.add_argument("--no-mouse", action="store_true", help="disable mouse reporting (keyboard-only)")
    args = parser.parse_args(argv)

    if args.spec:
        import json

        spec = spec_from_dict(json.loads(Path(args.spec).read_text()))
    else:
        spec = example_spec()

    if args.dry_run:
        run_headless_dry(spec)
        return
    if args.run:
        build_pipeline(spec).run()
        return

    if not _TEXTUAL:
        raise SystemExit(
            "Textual is not installed. Install the TUI extra: pip install 'dqntrain[tui]' "
            "(or use --dry-run/--run headless modes, which need no extra)."
        )
    no_mouse = args.no_mouse or os.environ.get("DQNTRAIN_TUI_NO_MOUSE") == "1" or _looks_like_colab()
    if not sys.stdin.isatty():
        raise SystemExit("No tty attached: use --dry-run/--run headless modes, or run inside tmux/screen over SSH.")
    DQNTrainApp(spec=spec).run(mouse=not no_mouse)


if __name__ == "__main__":
    main()
