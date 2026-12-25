# Stages

Every stage takes `name` as its first positional argument. Names must be
unique within a pipeline.

| Class | Arguments | Notes |
|---|---|---|
| `SFT` | `data`, `lora=None`, `train=None`, `save_every=None`, `format="chatml"`, `callbacks=None` | Uses `SFTTrainer`. `format` is `"chatml"`, `"text"`, or `"template"` |
| `DPO` | `data`, `lora=None`, `train=None`, `save_every=None`, `callbacks=None` | Uses `DPOTrainer`. `beta` lives in `train` |
| `GRPO` | `data`, `reward_funcs`, `reward_weights=None`, `lora=None`, `train=None`, `save_every=None`, `callbacks=None` | Uses `GRPOTrainer`. `reward_funcs` is a list of callables |
| `Reward` | `data`, `lora=None`, `train=None`, `save_every=None`, `callbacks=None` | Uses `RewardTrainer` over chosen/rejected pairs |
| `Merge` | `push_to=None`, `dtype="bf16"` | Merges the LoRA into the base and dequantizes. Optional upload to a separate repo |
| `Eval` | `tasks`, `limit=None` | Runs lm-eval tasks on the current model. Saves results as JSON in the repo |
| `Custom` | `fn`, `data=None`, `save_every=None` | `fn(model, tokenizer, data, ctx)` runs user training. Returns the model for the next stage |

## LoRA defaults

`lora=None` on `SFT`, `DPO`, `GRPO`, or `Reward` does **not** mean full
fine-tuning: it means LoRA with the `LoRA()` defaults (`r=16`,
`lora_alpha=16`, `lora_dropout=0.0`, `target_modules="all-linear"`,
`use_gradient_checkpointing=True`).

Any other `peft.LoraConfig` argument passes through as a keyword, e.g.
`dq.LoRA(r=32, alpha=64, use_dora=True)`. DoRA, rank patterns, and module
selection all work unchanged — dqntrain never validates LoRA keys itself.

## Callbacks

`SFT`, `DPO`, `GRPO`, and `Reward` accept `callbacks=[...]`, a list of transformers
`TrainerCallback` objects. They run at every save, before dqntrain uploads the
checkpoint, so files a callback writes into the checkpoint folder (for example
an `eval.json`) are uploaded with it. The callback class source and instance
attributes are part of the stage hash.

## How stages chain

Each stage passes the previous stage's output to the next one: the in-memory
model when the pipeline is still running, or the previous stage's `final/`
artifact when a run restarts in a new process.

- After SFT/DPO/GRPO, `final/` is the LoRA adapter. A following training stage
  keeps training that adapter.
- After `Merge`, `final/` is a full merged model.
- A resumed stage first restores its own last checkpoint (adapter plus
  optimizer state); adapter weights from a checkpoint already include all
  earlier stages.

## SFT

```python
sft = dq.SFT("sft-code",
    data=dq.Data("org/code-instruct", columns={"messages": "conversation"}),
    lora=dq.LoRA(r=32, alpha=64),
    train=dq.Train(epochs=2, lr=2e-4, batch=4),
    save_every=200,
)
```

- `format="chatml"`: the dataset has a conversational `messages` column.
- `format="text"`: the dataset has a `text` column.
- `format="template"`: `messages` are rendered through the tokenizer's chat
  template into a `text` column before training.

Options that matter (all via `train=dq.Train(...)`, forwarded to
`SFTConfig`): `packing=True` concatenates examples into full-length
sequences (throughput win for short examples); `completion_only_loss=True`
masks prompt tokens so loss lands only on completions (needs conversational
data); `assistant_only_loss=True` goes further and masks everything except
assistant turns; `max_length` caps sequence length (default from TRL).
Because these live in the train config, they are part of the stage hash —
changing them on a done stage requires `rerun()`.

## DPO

```python
dpo = dq.DPO("dpo-prefs",
    data="org/prefs",
    train=dq.Train(epochs=1, lr=5e-6, beta=0.1),
    save_every=100,
)
```

The data needs `prompt`, `chosen`, and `rejected` columns. With PEFT the
reference model is the base with the adapter disabled.

Options that matter (via `train`, forwarded to `DPOConfig`): `beta` (the
preference temperature — the single most important DPO knob; 0.1 is the
common starting point), `loss_type` (`sigmoid` default, `ipo`, `kto_pair`,
…), `max_length` / `max_prompt_length` truncation, and `rpo_alpha` when
using RPO-style regularization. As always, a low LR (`1e-5`–`5e-6` range)
is the norm for DPO on top of an SFT adapter.

## GRPO

```python
grpo = dq.GRPO("grpo-code",
    data=dq.Data("org/code-problems", columns={"prompt": "question"}, limit=2000),
    reward_funcs=[format_reward(r"^[\s\S]*$"), contains_reward("def ")],
    reward_weights=[0.2, 1.0],
    train=dq.Train(generations=8, max_completion_length=512, lr=5e-6),
    save_every=50,
)
```

- `reward_funcs` is a list of callables following the reward
  [contract](rewards.md). Custom functions work the same as built-ins.
- `reward_weights` is forwarded to the GRPO config and is part of the config
  hash.
- Data needs a `prompt` column. All other columns are passed through to the
  reward functions as keyword arguments.

Options that matter (via `train`, forwarded to `GRPOConfig` — remember the
aliases: `generations` → `num_generations`):

- `generations` (group size per prompt; larger = stabler gradients, more
  generation cost), `max_completion_length` (hard cap per completion).
- `temperature` / `top_p` — sampling for rollouts; the exploration knobs.
- `beta` — KL penalty against the reference (usually the adapter's base);
  `0.0` disables it (common for verifiable-reward runs).
- `loss_type` (`grpo`, `bnpo`, `dr_grpo`), `scale_rewards`, `epsilon`
  (clipping), `num_iterations` (μ inner updates per batch),
  `importance_sampling_level` (`token` vs `sequence`),
  `mask_truncated_completions`.
- `reward_weights` (stage argument) weights multiple reward functions when
  they disagree in scale — e.g. exact-match at 1.0 with a small format bonus.

## Reward

```python
reward = dq.Reward("rm", data=dq.Data("org/preferences"))
```

Trains a reward model with TRL's `RewardTrainer` over `chosen`/`rejected`
pairs (the same shape as DPO data). The reward model is saved like any
other stage's final model — score candidates offline, or feed the stage
into a later GRPO run's reward functions. LoRA and train options work
exactly as in SFT/DPO (`dq.LoRA(...)`, `dq.Train(...)` passthrough).

## Merge

```python
merge = dq.Merge("merged", push_to="DQN-Labs/nexus-27b", dtype="bf16")
```

Calls `dqntrain.backend.merge_and_save` on the current model:
`merge_and_unload()` then `save_pretrained`, producing a dequantized merged
model in `final/`. `dtype` is `"bf16"`, `"fp16"`, or `"fp32"`; `"4bit"` needs
bitsandbytes and is rejected by the transformers backend. When `push_to` is set,
the merged model is uploaded to that repo; repos created this way are private.

When a run restarts mid-pipeline, adapters are loaded back with PEFT
(`PeftModel.from_pretrained(..., is_trainable=True)`) on top of the base model.

## ExportGGUF

```python
export = dq.ExportGGUF("gguf", push_to="you/model-v1-gguf", out_dtype="q4_k_m")
```

Merges the current adapter into the base (same dequantized save as
`Merge`), then runs llama.cpp's `convert_hf_to_gguf.py` on the merged
folder and finishes with the `.gguf` in the stage's `final/` artifact.
`push_to` uploads just the GGUF file(s) to a sibling Hub repo (created
private). The converter is located via, in order: the `converter=`
argument, `$LLAMA_CPP_DIR/convert_hf_to_gguf.py`, or
`convert_hf_to_gguf.py` on `PATH`; `extra_args` are forwarded verbatim.
Conversion failures raise with the converter's stderr tail attached.

Place it after `Merge` (or directly after training stages — it merges
for you). This is the step that used to be a manual notebook conversion
for every release.

## Eval

```python
eval_stage = dq.Eval("eval-arc", tasks=["arc_easy", "arc_challenge"], limit=200)
pipe.add(eval_stage)
```

Runs [lm-eval](https://github.com/EleutherAI/lm-evaluation-harness), which is
an optional dependency:

```bash
pip install "dqntrain[eval]"
```

The model is evaluated through lm-eval's `hf` backend using the base model plus
the previous stage's adapter when one exists. Results are written to
`final/results.json` in the run folder.

## Custom

```python
def my_stage(model, tokenizer, data, ctx):
    trainer = MyTrainer(model=model, train_dataset=data["train"])
    trainer.train(resume_from_checkpoint=ctx.resume_dir)   # None on a fresh start
    ctx.save(trainer.state.global_step)                    # uploads a checkpoint
    return model                                           # passed to the next stage

custom = dq.Custom("my-stage", fn=my_stage, data="org/data")
```

See [Custom stages](custom-stages.md) for the `ctx` object.
