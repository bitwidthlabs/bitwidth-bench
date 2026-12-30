# bitwidth-bench

The [bitwidth.ai](https://bitwidth.ai) model benchmark suite. **SparkModelBench** (Enntity
Labs' pinned wrapper around Alex Ellis's RigMark and RigMark Quality) is the core of the suite
as of 1.0.0: decode, prefill to 256K, staggered C4, 12 quality tasks, 2-hop needles and
prompt-logprob fidelity, plus Bitwidth's own 512K/1M extensions and long-context decode lane
(`bitwidth-suite-v2`). The community llama.cpp runner (`bitwidth-suite-v0`, and `bitwidth-suite-v1`
with multi-stream tests) still works and its results keep their own suite version.
Our own MIT code is the runner, the ingest, the schema and the docs; the harness is a pinned
AGPL-3.0 submodule we never edit. Python 3.9+ for the runner, no dependencies.

- Why this suite: [`REPLACE-VS-IMPROVE.md`](REPLACE-VS-IMPROVE.md)
- License position (AGPL-3.0): [`docs/LICENSE-SPARK.md`](docs/LICENSE-SPARK.md)
- Leaderboard row contract: [`docs/LEADERBOARD-IMPORT.md`](docs/LEADERBOARD-IMPORT.md)
- Reporting rule (long context is the headline): [`docs/REPORTING.md`](docs/REPORTING.md)

## SparkModelBench lanes (the core suite)

```bash
git submodule update --init --recursive      # vendor/sparkmodelbench @ a90736ba + RigMark pins
bitwidth-bench spark-run --base-url http://127.0.0.1:8000 --model NAME \
    --metadata appliance.json --served-context 264192 --max-num-seqs 8 \
    --out-dir runs/qwen-256k --row runs/qwen-256k.row.json
    # long_decode + 512K/1M extension depths are on by default
    # (opt out: --no-long-decode / --no-extended-depths)
bitwidth-bench spark-ingest their-run --served-context 264192 --max-num-seqs 8 \
    --channel community --submitter their-handle --row their-run.row.json
bitwidth-bench lb-validate runs/qwen-256k.row.json
```

- `spark-run` launches the **pinned** harness (`vendor/sparkmodelbench/run.py`) as a subprocess
  and ingests their `result.json` / `CARD.md` / `SHA256SUMS` into a `bitwidth-lb.v1.1` row
  (headline block: largest measured depth ≥ 262,144). Their raw files are kept as produced; we
  never rewrite them. `--row` also writes a sibling `REPORT.md` that leads with the long-context
  table; see [`docs/REPORTING.md`](docs/REPORTING.md).
- `spark-ingest` accepts an outside submission in the same format, with provenance
  (`--channel`, `--submitter`, `--submitter-contact`, `--submitter-url`).
- **Context rule:** a real run refuses to start below **264,192** served context
  (`recommended_context()`), and a row below it fails validation. RigMark checks `depth + 8`
  for prefill and `depth + 2048` for needles against the limit, so exactly 262,144 would
  silently skip the 256K prefill depth and exactly 262,152 would skip the 256K extension
  needle depth — the gate is the recommended context (264,192), not the old 262,144 floor.
  Any depth above the served max is recorded as `unsupported` with a reason. The 512K/1M
  extension depths need more headroom again (≥ 526,336 for needles at 512K,
  ≥ 1,050,624 for needles at 1M) and are recorded `unsupported` on a server that cannot
  serve them. `--dry-run` prints the pin, the plan and the exact command, and sends
  nothing.
- Lanes: `decode,prefill,c4,quality,needles,fidelity` plus Bitwidth `long_decode` by default;
  name `concurrency` for RigMark's 1/2/4/8 sweep. `long_decode` (decode tok/s and TTFT at
  128K/256K/512K/1M) and the 512K/1M prefill + needles extension depths are **on by default**
  — long context is the headline, not an opt-in. `--no-long-decode` / `--no-extended-depths`
  opt out. Extension depths are measured with the pinned harness's own bench functions and
  merged in memory; their `result.json` is never rewritten. Depths above the served context
  are recorded `unsupported`, never dropped. The `bitwidth_extended_depths` /
  `bitwidth_long_decode_lane` flags are derived from the *measured* rows.
- `check_pin()` refuses a run when the submodule is not at the pinned sha, when the nested
  RigMark checkouts do not match their gitlinks, or when their tree is dirty.
- Rows are **not** submitted by `submit`: the leaderboard API has no v2 endpoint yet. Hand them
  to the import (see `docs/LEADERBOARD-IMPORT.md`).
- The quality lane needs Docker (`docker build -t rigmark-quality-runtime:0.4
  vendor/sparkmodelbench/upstream/rigmark-quality/quality_suite`); a lane that cannot run is
  recorded as `lane_error:<lane>`, never dropped.

## What the llama.cpp runner does

- Checks that `llama-bench` (llama.cpp, pin: `v1.0.0`, commit `b1b770d9`) is installed.
  Other builds work, and their results go on a separate "other build" row.
- Downloads the pinned GGUFs (sixteen in v0) from Hugging Face (commit-pinned URLs) or uses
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
| `qwen3.6-35b-a3b-q4_k_m` | `Qwen3.6-35B-A3B-Q4_K_M.gguf` (21.17 GB, Apache-2.0) | `4ac6a06bce551257267f49ad2226f8671a22519ccc1a4dde9d5b433d1f2a410d` |
| `qwen3.8-27b-q4_k_m` | `Qwen3.8-27B-Q4_K_M.gguf` (16.81 GB, Apache-2.0) | `e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520` |
| `qwen3.8-27b-iq4_nl` | `Qwen3.8-27B-IQ4_NL.gguf` (16.34 GB, Apache-2.0) | `466c6714b0eca21c032690c801391a3c1e8f464ef01bbf420b70840027590c38` |
| `ornith-1.5-35b-a3b-q4_k_m` | `Ornith-1.5-35B-Q4_K_M.gguf` (21.71 GB, MIT) | `42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f` |
| `gemma-4-12b-it-q8_0` | `gemma-4-12B-it-Q8_0.gguf` (12.67 GB, Apache-2.0) | `2faa985631539ea4007adfdfd73565bf99ee3c31b22f7b9fa9508ca1db993603` |
| `gemma-4-26b-a4b-it-qat-q4_0` | `gemma-4-26B-A4B-it-QAT-Q4_0.gguf` (14.44 GB, Apache-2.0) | `a586dac572e606b1f2ad0011f7465aa1dffdb0f6516c5b5809fab35857865389` |
| `minicpm-o-5_5-q4_k_m` | `MiniCPM-o-5_5-Q4_K_M.gguf` (21.17 GB, apache-2.0) | `20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b` |

Run one model at a time with `--model <id>`. The two Qwen models together take roughly
10 to 20 minutes on an RTX 3090 once the files are on disk (estimate, not measured); the
larger files may not fit in 24 GB of VRAM.

## Use

```bash
pip install "bitwidth-bench @ git+https://github.com/bitwidthlabs/bitwidth-bench@main"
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

## Multi-stream (bitwidth-suite-v1)

`bitwidth-suite-v1` runs the same four llama-bench tests as v0 (same models, pin and command
lines, so v1 rows rank on the same board), then measures **1, 2, 4, 8 and 10 concurrent streams**
through `llama-server` from the same llama.cpp pin:

```bash
bitwidth-bench run --suite bitwidth-suite-v1 --model qwen3.5-9b-q4_k_m --out result.json
```

- The runner starts `llama-server` itself on loopback (`--parallel 10 --kv-unified --kv-unified-per-slot 1024`,
  flash attention on, f16 KV, full offload), waits for it to load, and stops it afterwards. Host and port are never recorded.
  Pass `--llama-server PATH` if it is not on PATH. Build it from the pinned tree: `cmake --build build --target llama-server`.
- Every request uses a 512-token prompt (token ids from the server's `/tokenize`, with a unique prefix per request so no
  prompt is cached), generates exactly 256 tokens (`ignore_eos`, temperature 0) and streams over `/v1/completions`.
  All N requests of a round start together.
- Warmup: one round at 1 and at 10 streams. Then 5 measured rounds per level. Time to first token is topped up with
  one-token rounds to at least 20 samples per level.
- Per level: total decode tok/s (sum of per-stream rates, median of rounds, with min and max), per-stream decode tok/s
  (median and p10), end-to-end tok/s, prefill tok/s, TTFT p50/p95, inter-token latency p50/p95, and average and peak GPU power.
  A level that fails twice is recorded as failed with null values. Nothing is estimated.
- `--streams 1,2,8` runs a subset (it must include 1); the record is marked partial. `--skip-streams` runs the
  llama-bench tests only and writes a v0 record. `--save-http FILE` keeps the full timings, and
  `--from-raw ... --from-raw-http FILE` rebuilds a record from saved outputs.
- `--dry-run` also prints the llama-server command and the request plan. It never starts the server.

### Method

The multi-stream test is modeled on [llama-benchy](https://github.com/eugr/llama-benchy) and on
[sparkrun](https://sparkrun.dev/tutorials/benchmarking/), which runs llama-benchy as its default
performance benchmark. Like them, it sends N requests at once to an OpenAI-compatible server
(`--concurrency` in llama-benchy) and reports total and per-request tok/s and time to first token.
It differs in some details: it uses `/v1/completions` (llama-benchy uses `/v1/chat/completions`),
the suite shape is 512-token prompts and 256 generated tokens, and the levels are fixed at
1, 2, 4, 8 and 10 streams.

### Optional sparkrun-style shape (non-default, non-suite)

```bash
bitwidth-bench run --suite bitwidth-suite-v1 --shape sparkrun --model qwen3.5-9b-q4_k_m --out nonsuite.json
```

`--shape sparkrun` uses 2048-token prompts and 128 generated tokens, the shape in sparkrun's
benchmarking tutorial (`-b pp=2048 -b tg=128`). The default is `--shape suite` (512 and 256).
The llama-server the runner starts gets `--kv-unified-per-slot 2560` so a 2048 + 128 token request
fits in a slot. The file is labeled non-suite (`community.kind: "non-suite"`, with a note in the
description), `submit` refuses it, and the leaderboard API rejects the different shape for suite-v1
rows. `serve-bench` accepts `--shape sparkrun` too; its files are Bitwidth Labs packets anyway.

`bitwidth-bench serve-bench --base-url http://127.0.0.1:PORT --served-model NAME --runtime vLLM --out lab.json`
runs the same client against any OpenAI-compatible server (vLLM, SGLang, LM Studio, llama-server you started).
The file is a Bitwidth Labs packet for the separate Labs section, not a suite result, and `submit` refuses it.
A non-loopback `--base-url` needs `--allow-remote` (power is then not sampled).

The token is read only from `BITWIDTH_BENCH_TOKEN` and is never printed or written.
The server, not the runner, sets the hardware id, trust label and submitter.

## License and attribution

Our code (`bitwidth_bench/`, `schema/`, `tests/`, `docs/`) is MIT (`LICENSE`).

The benchmark harness is **not** ours and is **not** MIT. `vendor/sparkmodelbench` is a pinned
Git submodule of [Enntity/sparkmodelbench](https://github.com/Enntity/sparkmodelbench) at
`a90736ba4becf1ef35970f0a2232881c162776ad`, **AGPL-3.0-only**, which in turn pins Alex Ellis /
OpenFaaS Ltd's [RigMark](https://github.com/alexellis/rigmark)
(`946394fa53db83a6865f6e3ae56594e1c299fb2a`) and
[RigMark Quality](https://github.com/alexellis/rigmark-quality)
(`452be9d2a9bb19c1085b8048991f6263df9f1b5f`), both MIT. Their `LICENSE`, `NOTICE` and SPDX
headers ship unchanged; the staggered C4 lane derives from Enntity SparkGLM's
`bench/four_stream_video.py` at `b83e250`.

We do not edit or copy their files. `bitwidth_bench/spark.py` imports nothing from `vendor/`,
launches their `run.py` as a subprocess with their own CLI, and reads back the files they write.
Any change we ever need goes upstream as a PR under AGPL-3.0, and only the merged commit gets
pinned. Full obligations and compliance status: [`docs/LICENSE-SPARK.md`](docs/LICENSE-SPARK.md).

## Tests

```bash
pip install -e .[test]
python3 -m pytest tests -q
```

88 tests, all offline: no GPU, no model download, no outbound network. The suite runs on
pytest (the spark-lane tests use pytest-only fixtures); `unittest` collects only the
llama.cpp-runner tests and is not an equivalent runner. The spark lanes run
against `tests/mock_endpoint.py`, a loopback-only stdlib server that returns fixed placeholders,
so nothing produced by the suite tests can ever be mistaken for a measurement. The vendored
submodule must be checked out (`git submodule update --init --recursive`) for the pin tests.
