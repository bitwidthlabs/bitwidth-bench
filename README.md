# bitwidth-bench

Run the [bitwidth.ai](https://bitwidth.ai) community llama.cpp benchmark suite
(`bitwidth-suite-v0`) on your own GPU and submit the result to the leaderboard.
MIT licensed. Python 3.9+, no dependencies.

## What it does

- Checks that `llama-bench` (llama.cpp, pin: `v1.0.0`, commit `b1b770d9`) is installed.
  Other builds work, and their results go on a separate "other build" row.
- Downloads the two pinned GGUFs from Hugging Face (commit-pinned URLs) or uses
  your copies, and **refuses any file whose size or SHA-256 does not match the suite**.
- Runs the two official commands per model (pp512, pp4096, tg128, tg128 at depth 8192;
  3 repetitions, flash attention on, full offload, single GPU).
- Samples GPU power and memory once a second with `nvidia-smi` when available.
  Missing samples are recorded as null, never guessed.
- Records GPU, VRAM, driver, CUDA and the llama.cpp build reported by `llama-bench`.
- Strips hostnames, usernames, file paths, IPs and emails from everything before
  it is written or uploaded. Review the file before you submit it.

| Model | File | SHA-256 |
|---|---|---|
| `qwen3.5-9b-q4_k_m` | `Qwen3.5-9B-Q4_K_M.gguf` (5.68 GB, Apache-2.0) | `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8` |
| `qwen3.8-27b-ud-q4_k_m` | `Qwen3.8-27B-UD-Q4_K_M.gguf` (16.56 GB, Apache-2.0) | `1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529` |

Both models together take roughly 10 to 20 minutes on an RTX 3090 once the files
are on disk (estimate, not measured).

## Use

```bash
pip install .            # or: python3 -m bitwidth_bench ...
bitwidth-bench run --suite bitwidth-suite-v0 --download --out result.json
export BITWIDTH_BENCH_TOKEN=...   # create one on your bitwidth.ai account page
bitwidth-bench submit result.json
```

Options: `--model qwen3.5-9b-q4_k_m|qwen3.8-27b-ud-q4_k_m|all`, `--model-dir DIR` (default `~/.cache/bitwidth-bench/models`),
`--llama-bench PATH`, `--gpu-index N`, `--description "notes"`, `--dry-run`. `submit --dry-run` shows what would be sent.

`run --dry-run` checks the suite manifest and each model's size and sha256, prints the exact
llama-bench command lines it would run, and exits 0. It never executes llama-bench, so no model
is loaded onto the GPU, and it never downloads, writes or sends anything. A missing model or a
hash mismatch still fails with a non-zero exit. With `--from-raw`, `--dry-run` prints the result
JSON built from the saved outputs instead.

The token is read only from `BITWIDTH_BENCH_TOKEN` and is never printed or written.
The server, not the runner, sets the hardware id, trust label and submitter.

## Tests

```bash
python3 -m unittest discover -s tests
```
