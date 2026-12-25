# Configuration helpers

Each helper stores keyword arguments and applies the alias table below.
Unknown keys pass through untouched, and any helper accepts a plain dict:
`dq.Train(**my_dict)` works.

## `Data`

```python
dq.Data(
    name,
    split="train",
    subset=None,
    revision=None,
    seed=3407,
    limit=None,
    columns=None,
    filter=None,
    map=None,
    eval=None,
)
```

| Argument | Meaning |
|---|---|
| `name` | Dataset id passed to `datasets.load_dataset` |
| `split`, `subset`, `revision` | Forwarded to `load_dataset` |
| `seed` | Shuffle seed; default `3407` |
| `limit` | Keep only the first N rows after shuffling |
| `columns` | Rename map: expected name to source name |
| `filter` | Function taking one example, returning `bool` |
| `map` | Function taking one example, returning a dict merged into it |
| `eval` | A dict or `Data` with its own `name`, `split`, and `limit` |

Two important details:

- `columns` maps the **expected** column name to the **source** name:
  `columns={"prompt": "question", "answer": "solution"}` renames `question` to
  `prompt` and `solution` to `answer`. The required-column check runs after
  renaming.
- `eval` builds an explicit eval split. There is no automatic eval split
  (`test_size`) in v1; the default is no held-out split.

A string is shorthand for `Data(name)`:

```python
dpo = dq.DPO("dpo-prefs", data="org/prefs")
```

## `LoRA`

```python
dq.LoRA(r=16, alpha=16, dropout=0.0, target_modules="all-linear", **kwargs)
```

Forwarded to `peft.get_peft_model`, with `use_gradient_checkpointing=True` by
default (transformers `gradient_checkpointing_enable()`, not an Unsloth
variant). `alpha` maps to `lora_alpha` and `dropout` to `lora_dropout`. Passing
both `alpha` and `lora_alpha` raises `ValueError`.

## `Train`

```python
dq.Train(**kwargs)
```

Forwarded to the TRL config for the stage (`SFTConfig`, `DPOConfig`, or
`GRPOConfig`) after aliasing. There are no defaults; anything TRL accepts
works, including `optim`, `max_steps`, `beta`, `generations`,
`max_completion_length`, `warmup_ratio`, and so on. `save_every` on the stage
controls `save_strategy`/`save_steps`.

## `Load`

```python
dq.Load(**kwargs)
```

Forwarded to `dqntrain.backend.load_model`
(`AutoModelForCausalLM.from_pretrained`, with a vision-language fallback).
Defaults are `max_seq_length=2048` and `load_in_4bit=False` (bf16); overrides
are allowed:

```python
dq.Load(four_bit=False, max_seq_length=8192)
```

## Alias table

| Short name | Real name |
|---|---|
| `epochs` | `num_train_epochs` |
| `lr` | `learning_rate` |
| `batch` | `per_device_train_batch_size` |
| `grad_accum` | `gradient_accumulation_steps` |
| `generations` | `num_generations` |
| `alpha` | `lora_alpha` |
| `four_bit` | `load_in_4bit` |

Aliasing happens once, in `__init__`. If both the short and long name are
given, `ValueError` is raised; aliasing never silently overrides.

`dq.Train(lr=2e-4)` and `dq.Train(learning_rate=2e-4)` are equivalent and
produce the same config hash.

## Sequential

```python
dq.Sequential(
    name,
    repo=None,          # HF repo id; creates it private if missing
    base=None,          # base model name
    load=None,          # Load helper
    stages=None,        # list of stage objects, appended in order
    store=None,         # a Store instance instead of repo (e.g. LocalStore)
    full_state=True,    # save optimizer/scheduler/RNG state per checkpoint
    token=None,         # HF token; defaults to HF_TOKEN
    cache_dir=None,     # local cache root; defaults to /tmp/dqntrain-cache
)
```

## `Train` options worth knowing

Everything in `Train` is forwarded to the stage trainer's config class
(`SFTConfig` / `DPOConfig` / `GRPOConfig` / `RewardConfig`), so the full
TRL surface is available. The options that come up most:

| Option | Stages | Notes |
|---|---|---|
| `epochs`, `lr`, `batch`, `grad_accum` | all | Short aliases (see table above) |
| `max_steps` | all | Caps steps regardless of epochs; handy for smoke runs |
| `warmup_ratio`, `lr_scheduler_type`, `optim`, `weight_decay` | all | Plain `TrainingArguments` passthrough |
| `logging_steps` | all | Controls trainer log cadence (and thus checkpoint-metric logs) |
| `packing`, `completion_only_loss`, `assistant_only_loss`, `max_length` | SFT | `SFTConfig` fields |
| `beta`, `loss_type`, `max_prompt_length` | DPO | `DPOConfig` fields |
| `generations`, `max_completion_length`, `temperature`, `top_p`, `beta` | GRPO | Sampling + KL; see [Stages](stages.md) |
| `save_strategy` / `save_steps` | all | Set by the stage's `save_every`; passing your own also works (stage value wins when set) |

Unknown keys are forwarded untouched and will surface as the underlying
config's own error — dqntrain never silently drops an option.

## Environment variables

| Variable | Used by |
|---|---|
| `HF_TOKEN` | `HFStore` uploads/downloads, `Merge(push_to=...)` |
| `DQNTRAIN_CACHE` | Default local cache root for `Sequential` (`/tmp/dqntrain-cache`) |
| `DQNTRAIN_STORE` | Default local store root for the TUI/CLI when no repo is set (`./dqntrain-runs`) |
| `DQNTRAIN_TUI_NO_MOUSE` / `DQNTRAIN_TUI_NO_ANIM` | TUI: disable mouse reporting / freeze the ambient background |
