# Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `LockHeldError` naming another holder | A live notebook/process owns the run (lock heartbeat < 15 min) | Wait for it to finish, or confirm the holder is dead and let the lock go stale (taken over automatically after 15 min; logged to `logs/_pipeline.jsonl`) |
| `ConfigChangedError` on `run()` | A done/running stage's config hash changed (data revision, train kwargs, LoRA, reward source…) | Read the listed changed keys; if the change is intended, `pipe.rerun("<stage>")` then `run()` again |
| `DataColumnError` at `summary()`/run start | Required columns missing for the stage kind | Fix with `columns={expected: source}` mapping or fix the dataset; the error lists required/missing/found |
| `summary()` warns a function "has no source" | `filter`/`map`/reward/callback defined in a REPL or lambda without retrievable source | Hashing falls back to bytecode; pin the dataset `revision` and keep the function stable — or move it to a module so its source hashes cleanly |
| OOM during training | Batch × seq_len ×4-bit/adapters too big for the GPU | Lower `batch`, raise `grad_accum`, enable `four_bit=True` in `Load`, shorten `max_seq_length`; check `dqntrain doctor` memory/disk lines |
| `four_bit=True` errors about bitsandbytes | bitsandbytes unavailable or unsupported on this device (often ROCm/CPU) | Run `dq.env_report()`; drop `four_bit` on ROCm/CPU or install a device-appropriate bitsandbytes build |
| Checkpoint exists in repo but run restarts the stage | Orphan folder: upload finished, manifest commit didn't (crash in between) — by design ignored | Nothing to fix; the stage re-runs to the next checkpoint. Safe to delete orphans by hand |
| `Eval` stage: "pip install lm-eval" | Optional `eval` extra missing | `pip install "dqntrain[eval]"` |
| TUI won't start / garbled display over SSH | No tty, or terminal without alternate-screen/mouse support | Use `tmux`, or headless modes: `dqntrain run --spec run.json --dry-run`. Add `--no-mouse` if mouse reporting garbles the terminal |
| TUI in Colab/Jupyter kernel does nothing | Notebook kernels rarely offer a real tty | Use headless CLI (`--dry-run` / `--run` with a spec file) inside the notebook |
| HF 401/403 on uploads | Token missing, expired, or lacking write scope | Set `HF_TOKEN` with write access (or `huggingface-cli login`); `dqntrain doctor` reports token presence |
| `DuplicateStageError` | Two stages share a name in one pipeline | Rename one stage; names are the manifest keys |
| Disk fills during a run | Checkpoints + cache accumulate | `DQNTRAIN_CACHE` points at a bigger disk; successful checkpoints live in the store — local cache (`cache_dir/<run>`) can be deleted freely, `run()` rebuilds it |
