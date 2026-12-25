# Workflows

Complete recipes built from the same stage primitives. Each assumes the
[Quickstart](quickstart.md) setup (token, `env_report()`, `summary()`
before any GPU time).

## The RLHF loop: SFT → Reward → GRPO → Merge → Eval

The canonical post-training pipeline:

```python
import dqntrain as dq
from dqntrain.rewards import exact_match_reward

sft = dq.SFT("sft",
    data=dq.Data("org/instruct", columns={"messages": "conversation"}),
    lora=dq.LoRA(r=32, alpha=64),
    train=dq.Train(epochs=2, lr=2e-4, batch=4),
    save_every=200,
)
reward = dq.Reward("rm",
    data=dq.Data("org/preferences"),  # prompt/chosen/rejected
    train=dq.Train(epochs=1, lr=1e-5, batch=8),
    save_every=100,
)
grpo = dq.GRPO("grpo",
    data=dq.Data("org/problems", columns={"prompt": "question", "answer": "solution"}, limit=4000),
    reward_funcs=[
        exact_match_reward("answer"),
        lambda completions, answer=None, **kw: [0.5] * len(completions),  # shape/format bonus
    ],
    train=dq.Train(generations=8, max_completion_length=512, lr=5e-6, beta=0.0),
    save_every=50,
)
merge = dq.Merge("merged", push_to="you/model-v1", dtype="bf16")
ev = dq.Eval("eval", tasks=["gsm8k"], limit=200)

pipe = dq.Sequential("model-v1", repo="you/ckpts", base="Qwen/Qwen3-4B",
                     load=dq.Load(four_bit=True),
                     stages=[sft, reward, grpo, merge, ev])
pipe.run()
dq.env_report()  # (call before run in real life)
```

Notes: with verifiable rewards (`beta=0.0`) GRPO needs no KL anchor;
`exact_match_reward("answer")` reads the dataset's `answer` column that
column-mapping put there. If the machine dies mid-GRPO, rerun the same
script — finished stages skip, the running one resumes from its last
checkpoint.

## Verifiable-reward math/code runs

For tasks with a checker (exact boxed answer, unit tests), skip the
Reward stage and go SFT → GRPO with predicate rewards — see
[Rewards](rewards.md) for the contract and cheap built-ins. Keep
`generations` modest (4–8) until you have per-prompt pass-rate signal in
the logs; raise `max_completion_length` only when truncations dominate.

## Distillation with a Custom stage

Teacher-generated traces become an ordinary SFT dataset; the Custom
stage is for the generation step itself:

```python
def gen_traces(model, tokenizer, data, ctx):
    # model/tokenizer/data here are the *teacher* prepared by dqntrain;
    # write rows to ctx.run_dir, then ctx.save(step) checkpoints progress.
    ...
    ctx.save(1)

distill_gen = dq.Custom("gen-traces", gen_traces, data=dq.Data("org/prompts"))
sft = dq.SFT("sft-student", data=...)  # the generated traces, as a dataset
```

In practice most teams generate traces in a separate notebook (teacher on
a big GPU) and feed the student SFT stage a Hub dataset — same result,
simpler bookkeeping. On-policy variants (teacher scoring the student's
own rollouts) fit the Custom shape too: `ctx.resume_dir` gives you the
student's last checkpoint to continue from.

## Comparing methods (manual tournaments)

A tournament is just N pipelines sharing a base and an eval:

```python
arms = {
    "sft-only": [sft_stage],
    "sft-grpo": [sft_stage, grpo_stage],
}
for arm, stages in arms.items():
    dq.Sequential(f"{run}-{arm}", repo=repo, base=base, stages=stages).run()
```

Score each arm from its `Eval` stage output (or `dqntrain report`), and
keep the winner's run name as the canonical one going forward. Because
every arm is a resumable store-backed run, an interrupted comparison
resumes per-arm instead of restarting.

## Publishing checklist

1. `Merge` with `push_to="you/model"` (created private — review, then
   flip public on the Hub when ready).
2. `dqntrain report --run <run> --repo <ckpt-repo>` for a status/loss
   summary to paste into the model card.
3. Write the model card from the report: base model, data, stages,
   eval numbers, known limits.
4. Add an `ExportGGUF` stage after `Merge` to produce the GGUF sibling
   in-pipeline (see [Stages](stages.md#exportgguf)), and link it from
   the card — most local users run GGUF.
5. Credit any grant/sponsor compute on the card.
