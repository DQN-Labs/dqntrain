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
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

try:  # Optional dependency; the pure builders below must work without it.
    from textual import work
    from textual.app import App, ComposeResult
    from textual.containers import Horizontal, Vertical
    from textual.screen import Screen
    from textual.widgets import Button, DataTable, Footer, Input, Label, RichLog, Select, Static

    _TEXTUAL = True
except ImportError:  # pragma: no cover - exercised only without the extra
    _TEXTUAL = False


STAGE_KINDS = ("SFT", "DPO", "GRPO", "Merge", "Eval")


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
        }


@dataclass
class RunSpec:
    """Everything the TUI needs to build and run one pipeline."""

    name: str = "nexus-run"
    base: str = "Qwen/Qwen3-4B"
    repo: str = ""  # Empty means a local store under ./dqntrain-runs.
    four_bit: bool = False
    stages: list[StageSpec] = field(default_factory=list)

    def to_dict(self):
        return {
            "name": self.name,
            "base": self.base,
            "repo": self.repo,
            "four_bit": self.four_bit,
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

    train = dq.Train(epochs=spec.epochs, lr=spec.lr, batch=spec.batch, grad_accum=spec.grad_accum)
    if spec.kind == "SFT":
        return dq.SFT(spec.name, data=dq.Data(spec.data), train=train, save_every=spec.save_every)
    if spec.kind == "DPO":
        return dq.DPO(spec.name, data=dq.Data(spec.data), train=train, save_every=spec.save_every)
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
            train=train,
            save_every=spec.save_every,
        )
    if spec.kind == "Merge":
        return dq.Merge(spec.name, push_to=spec.push_to or None, dtype=spec.dtype)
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
        Path(os.environ.get("DQNTRAIN_TUI_STORE", "./dqntrain-runs"))
    )
    return dq.Sequential(
        spec.name,
        base=spec.base or None,
        load=dq.Load(four_bit=spec.four_bit),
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
        stages=stages,
    )


def run_headless_dry(spec: RunSpec, delay: float = 0.0) -> dict[str, str]:
    """Dry run without a terminal UI (Colab kernels, plain SSH). Returns statuses."""
    statuses: dict[str, str] = {}
    simulate(spec, print, lambda n, s: statuses.__setitem__(n, s), delay=delay)
    return statuses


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
        f"    load=dq.Load(four_bit={spec.four_bit}),",
        "    stages=[",
    ]
    for s in spec.stages:
        if s.kind in ("SFT", "DPO"):
            lines.append(
                f"        dq.{s.kind}({s.name!r}, data=dq.Data({s.data!r}), "
                f"train=dq.Train(epochs={s.epochs}, lr={s.lr}, batch={s.batch}, grad_accum={s.grad_accum}), "
                f"save_every={s.save_every}),"
            )
        elif s.kind == "GRPO":
            pattern = "\\boxed" if s.reward in ("", "boxed") else s.reward
            lines.append(
                f"        dq.GRPO({s.name!r}, data=dq.Data({s.data!r}), "
                f"reward_funcs=[contains_reward({pattern!r})], "
                f"train=dq.Train(epochs={s.epochs}, lr={s.lr}, batch={s.batch}, grad_accum={s.grad_accum}), "
                f"save_every={s.save_every}),"
            )
        elif s.kind == "Merge":
            lines.append(f"        dq.Merge({s.name!r}, push_to={s.push_to or None!r}, dtype={s.dtype!r}),")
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
  /add <kind> <name> <dataset> [k=v ...]   add a stage (epochs/lr/batch/grad_accum/save_every)
  /remove [name]        remove last stage, or the named one
  /stages               show the stage list overlay (ctrl+t)
  /config               edit run name / base / store (ctrl+g)
  /status               refresh stage statuses from the store manifest
  /save [file.py]       export the spec as a runnable script (ctrl+s)
  /example              load the nexus demo pipeline
  /clear                clear the transcript
  /help                 this message
  /quit                 exit (ctrl+q)"""

_INT_KEYS = {"batch", "grad_accum", "save_every", "limit"}
_FLOAT_KEYS = {"epochs", "lr"}


def parse_command(text: str) -> dict:
    """Parse one prompt line into an action dict. Pure and deterministic."""
    raw = text.strip()
    if not raw:
        return {"type": "noop"}
    if not raw.startswith("/"):
        return {"type": "word", "word": raw.split()[0].lower()}
    parts = raw[1:].split()
    cmd, args = parts[0].lower(), parts[1:]
    if cmd in ("run", "dry", "status", "stages", "config", "example", "clear", "help"):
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
            elif key in ("reward", "tasks", "push_to", "dtype"):
                setattr(spec, key, value)
            else:
                return {"type": "error", "message": f"unknown option {key!r}"}
        if kind == "Eval":
            spec.tasks = spec.data
        if kind == "Merge":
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
                with Horizontal():
                    yield Button("Save", id="cfg-save", variant="primary")
                    yield Button("Cancel", id="cfg-cancel")

        def action_save(self) -> None:
            self.spec.name = self.query_one("#cfg-name", Input).value.strip() or self.spec.name
            self.spec.base = self.query_one("#cfg-base", Input).value.strip()
            self.spec.repo = self.query_one("#cfg-repo", Input).value.strip()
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
            yield RichLog(id="transcript", max_lines=1000, highlight=False, markup=True)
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
            self.query_one("#transcript", RichLog).write(text)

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
                self.query_one("#transcript", RichLog).clear()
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
