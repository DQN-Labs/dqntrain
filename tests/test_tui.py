"""Headless tests for the TUI builders, command parser, and prompt flow."""
import pytest

from dqntrain.tui import (
    StageSpec,
    build_pipeline,
    build_stage,
    example_spec,
    parse_command,
    simulate,
    spec_to_script,
)


def test_example_spec_builds_pipeline():
    pipe = build_pipeline(example_spec(), cache_dir="/tmp/dqntrain-tui-test-cache")
    assert [s.kind for s in pipe.stages] == ["SFT", "GRPO", "Merge"]
    assert pipe.stages[0].name == "sft-code"
    assert pipe.stages[1].reward_funcs  # GRPO got a reward function
    assert pipe.stages[2].push_to is None


def test_build_stage_eval_tasks():
    stage = build_stage(StageSpec("Eval", "ev", tasks="gsm8k,mmlu", limit=10))
    assert stage.tasks == ["gsm8k", "mmlu"]
    assert stage.limit == 10


def test_script_export_roundtrip_shape():
    script = spec_to_script(example_spec())
    assert "dq.SFT(" in script
    assert "dq.GRPO(" in script
    assert "contains_reward" in script
    assert "pipe.run()" in script
    compile(script, "<generated>", "exec")  # must be valid Python


def test_simulate_reports_statuses():
    spec = example_spec()
    logs, statuses = [], {}
    simulate(spec, logs.append, lambda n, s: statuses.__setitem__(n, s), delay=0)
    assert statuses == {s.name: "done" for s in spec.stages}
    assert any("[dry-run]" in line for line in logs)


def test_parse_command_variants():
    assert parse_command("")["type"] == "noop"
    assert parse_command("/dry")["type"] == "dry"
    assert parse_command("/run")["type"] == "run"
    assert parse_command("/quit")["type"] == "quit"
    assert parse_command("hello")["type"] == "word"
    assert parse_command("/bogus")["type"] == "error"

    added = parse_command("/add SFT sft2 org/data epochs=2 lr=1e-4 batch=8")
    assert added["type"] == "add"
    stage = added["stage"]
    assert (stage.kind, stage.name, stage.data) == ("SFT", "sft2", "org/data")
    assert stage.epochs == 2.0 and stage.lr == 1e-4 and stage.batch == 8

    bad = parse_command("/add")
    assert bad["type"] == "error"
    bad_kind = parse_command("/add NOPE x y/z")
    assert bad_kind["type"] == "error"


def test_spec_from_dict_roundtrip_and_headless_dry(capsys):
    from dqntrain.tui import run_headless_dry, spec_from_dict

    spec = spec_from_dict(example_spec().to_dict())
    assert [s.kind for s in spec.stages] == ["SFT", "GRPO", "Merge"]
    statuses = run_headless_dry(spec)
    assert statuses == {s.name: "done" for s in spec.stages}
    assert "[dry-run]" in capsys.readouterr().out


def test_tui_prompt_commands():
    pytest.importorskip("textual")
    from dqntrain.tui import DQNTrainApp

    async def _run():
        app = DQNTrainApp(dry_delay=0)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.press(*"/add SFT extra org/data epochs=2")
            await pilot.press("enter")
            await pilot.pause(0.3)
            assert any(s.name == "extra" for s in app.spec.stages)
            assert app.spec.stages[-1].epochs == 2.0

            await pilot.press(*"/dry")
            await pilot.press("enter")
            await pilot.pause(2.0)
            assert app.statuses["extra"] == "done"
            assert app.statuses["sft-code"] == "done"

    import asyncio

    asyncio.run(_run())


def test_parse_flow_and_order_by_positions():
    from dqntrain.tui import order_by_positions

    assert parse_command("/flow")["type"] == "flow"
    spec = example_spec()
    positions = {s.name: (0, 0) for s in spec.stages}
    positions["merged"] = (-10, 0)  # dragged furthest left
    positions["sft-code"] = (100, 0)
    ordered = order_by_positions(spec.stages, positions)
    assert [s.name for s in ordered][0] == "merged"


def test_flow_screen_keyboard_and_palette():
    pytest.importorskip("textual")
    from dqntrain.tui import DQNTrainApp

    async def _run():
        app = DQNTrainApp(dry_delay=0)
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.press(*"/flow")
            await pilot.press("enter")
            await pilot.pause(0.5)
            from dqntrain.tui import FlowScreen

            assert isinstance(app.screen, FlowScreen)
            before = len(app.spec.stages)
            await pilot.click("#pal-dpo")
            assert len(app.spec.stages) == before + 1
            await pilot.press("left")  # select 'merged'
            await pilot.press("shift+left")  # swap it before 'grpo-code'
            assert [s.name for s in app.spec.stages] == ["sft-code", "merged", "grpo-code", "dpo"]
            await pilot.press("escape")
            await pilot.pause(0.3)
            assert not isinstance(app.screen, FlowScreen)

    import asyncio

    asyncio.run(_run())


def test_build_stage_reward_and_settings():
    from dqntrain.tui import build_stage

    reward = build_stage(StageSpec("Reward", "rm", "org/prefs", epochs=2, lr=1e-5, warmup_ratio=0.1))
    assert reward.kind == "Reward"
    assert reward.train.values["warmup_ratio"] == 0.1
    assert reward.lora.values["r"] == 16

    sft = build_stage(
        StageSpec("SFT", "s", "org/d", lora_r=32, lora_alpha=64, packing=True, completion_only_loss=True)
    )
    assert sft.lora.values["r"] == 32
    assert sft.lora.values["lora_alpha"] == 64
    assert sft.train.values["packing"] is True
    assert sft.train.values["completion_only_loss"] is True

    grpo = build_stage(StageSpec("GRPO", "g", "org/d", temperature=0.9, top_p=0.95))
    assert grpo.train.values["temperature"] == 0.9
    assert grpo.train.values["top_p"] == 0.95


def test_parse_add_with_settings():
    added = parse_command("/add GRPO g org/d temperature=0.9 lora_r=32 packing=true")
    assert added["type"] == "add"
    stage = added["stage"]
    assert stage.temperature == 0.9
    assert stage.lora_r == 32
    assert stage.packing is True


def test_stage_edit_screen_opens():
    """Regression: StageEditScreen compose must not NameError (VerticalScroll import)."""
    pytest.importorskip("textual")
    from dqntrain.tui import DQNTrainApp, FlowScreen, StageEditScreen

    async def _run():
        app = DQNTrainApp(dry_delay=0)
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.press(*"/flow")
            await pilot.press("enter")
            await pilot.pause(0.5)
            assert isinstance(app.screen, FlowScreen)
            await pilot.press("enter")  # edit selected stage
            await pilot.pause(0.5)
            assert isinstance(app.screen, StageEditScreen)
            await pilot.press("escape")
            await pilot.pause(0.3)
            assert isinstance(app.screen, FlowScreen)

    import asyncio

    asyncio.run(_run())


def test_tui_mounts_without_mouse():
    pytest.importorskip("textual")
    from dqntrain.tui import DQNTrainApp

    async def _run():
        app = DQNTrainApp(mouse=False)
        assert app._mouse_wanted is False
        async with app.run_test(size=(120, 40)):
            pass  # mounts keyboard-only (SSH/Colab-safe)

    import asyncio

    asyncio.run(_run())
