# bitwidth-bench

Run the [bitwidth.ai](https://bitwidth.ai) community llama.cpp benchmark suite
(`bitwidth-suite-v0`) on your own GPU and submit the result to the leaderboard.
MIT licensed. Python 3.9+, no dependencies.

## What it does

- Checks that `llama-bench` (llama.cpp, pin: `v1.0.0`, commit `b1b770d9`) is installed.
  Other builds work, and their results go on a separate "other build" row.
- Downloads the pinned GGUFs (nine in v0) from Hugging Face (commit-pinned URLs) or uses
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
| `gpt-oss-20b-mxfp4` | `gpt-oss-20b-MXFP4.gguf` (12.11 GB, Apache-2.0) | `27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901` |
| `mistral-small-3.2-24b-instruct-2506-q4_k_m` | `Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf` (14.33 GB, Apache-2.0) | `a3cc56310807ed0d145eaf9f018ccda9ae7ad8edb41ec870aa2454b0d4700b3c` |
| `gemma-4-26b-a4b-it-ud-q4_k_m` | `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` (16.95 GB, Apache-2.0) | `f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f` |
| `qwen3.6-35b-a3b-ud-q4_k_m` | `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` (22.13 GB, Apache-2.0) | `ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61` |
| `gemma-4-31b-it-q4_k_m` | `gemma-4-31B-it-Q4_K_M.gguf` (18.32 GB, Apache-2.0) | `38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84` |
| `llama-3.1-8b-instruct-q4_k_m` | `Llama-3.1-8B-Instruct-Q4_K_M.gguf` (4.92 GB, Llama 3.1 Community License) | `b3bdbf23b47d7e6bb791c99b206deb169cd5a96362a9e3399028df2faacdc506` |
| `gemma-4-12b-it-q4_k_m` | `gemma-4-12b-it-Q4_K_M.gguf` (7.12 GB, Apache-2.0) | `0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42` |

Run one model at a time with `--model <id>`. The two Qwen models together take roughly
10 to 20 minutes on an RTX 3090 once the files are on disk (estimate, not measured); the
larger files may not fit in 24 GB of VRAM.

## Use

```bash
pip install git+https://github.com/bitwidthlabs/bitwidth-bench@v0.1.1
# or, from a local clone: pip install .
# or: python3 -m bitwidth_bench ...
bitwidth-bench run --suite bitwidth-suite-v0 --model qwen3.5-9b-q4_k_m --download --out result.json
export BITWIDTH_BENCH_TOKEN=...   # create one on your bitwidth.ai account page
bitwidth-bench submit result.json
```

Options: `--model <id from the table>|all` (`all` runs every model; prefer one id per run), `--model-dir DIR` (default `~/.cache/bitwidth-bench/models`),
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
