# Environment

## `dq.env_report()`

Prints detected versions of Python, torch, CUDA or ROCm (with the HIP version
when present), MPS when available, unsloth (optional; `None` when absent),
bitsandbytes (optional; `None` when unavailable), trl, transformers, datasets,
huggingface_hub, peft, and dqntrain. Missing required packages print a warning;
unsloth and bitsandbytes print `None`. The call never fails.

```python
import dqntrain as dq

dq.env_report()
```

```
python: 3.10.12
torch: 2.11.0
cuda: None
rocm: 7.0.51831
unsloth: None
bitsandbytes: None
trl: 1.13.0
transformers: 5.17.0
datasets: 4.8.5
huggingface_hub: 1.33.0
peft: 0.21.2
dqntrain: 0.3.1
```

## `meta.json` in every checkpoint

The same environment information is written into each checkpoint folder,
together with the stage name, step, config hash, and base model name:

```json
{
  "stage": "sft-code",
  "step": 400,
  "config_hash": "a91c3f0d2b1e",
  "base": "Qwen/Qwen3-4B",
  "python": "3.10.12",
  "torch": "2.11.0",
  "rocm": "7.0.51831",
  "unsloth": null,
  "bitsandbytes": null,
  "trl": "1.13.0",
  "transformers": "5.17.0",
  "datasets": "4.8.5",
  "huggingface_hub": "1.33.0",
  "peft": "0.21.2",
  "dqntrain": "0.3.1"
}
```

This makes every checkpoint self-describing: whoever picks up the run later
can see which environment produced it.

## Reproducibility

The config hash deliberately excludes environment versions: the same pipeline
on a machine with a different torch still hashes identically. `meta.json` is
the place to look when training results differ between machines.

## Optional extras and what they unlock

| Extra | Command | Effect when missing |
|---|---|---|
| `eval` | `pip install "dqntrain[eval]"` | `Eval` stages raise a clear `RuntimeError` naming the fix |
| `tui` | `pip install "dqntrain[tui]"` | `dqntrain-tui` prints the install hint; headless `--dry-run`/`--run` modes work without it |
| `mcp` | `pip install "dqntrain[mcp]"` | `dqntrain-mcp` prints the install hint |
| `test` | `pip install "dqntrain[test]"` | Test suite only |

## GPU notes

- **CUDA** is the primary target; `env_report()` prints the detected CUDA
  version when present. Multi-GPU training is whatever `TrainingArguments`
  supports (`ddp`, `device_map`, …) — dqntrain forwards it unchanged.
- **ROCm** works through the same PyTorch stack; `env_report()` prints the
  HIP version. Some trainers prefer fp32 master weights tricks on ROCm —
  all configurable through `Train(...)` passthrough.
- **4-bit loading** (`Load(four_bit=True)`) needs `bitsandbytes`, which is
  CUDA-oriented; on ROCm the backend falls back gracefully only if the
  library supports your device — check `env_report()` first.
- **CPU/MPS**: the pipeline logic (config hashing, resume, stores) runs
  anywhere, but training stages target GPU machines. Use `--dry-run`
  (CLI/TUI) to validate pipeline shape on a laptop.
- `dqntrain doctor` additionally reports HF token presence, `nvidia-smi` /
  `rocm-smi` availability, and free disk space.
