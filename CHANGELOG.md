# Changelog

## 0.2.0 - unreleased

- New suite `bitwidth-suite-v1`: the v0 llama-bench tests unchanged, plus 1, 2, 4, 8 and 10
  concurrent streams through `llama-server` (same llama.cpp pin). Records carry a new
  `concurrency` section and `raw.http_load`.
- `run`: `--streams`, `--skip-streams`, `--llama-server`, `--server-timeout`, `--save-http`, `--from-raw-http`.
- New `serve-bench` command: the same multi-stream test against any OpenAI-compatible server,
  written as a Bitwidth Labs packet (`submit` refuses it).
- The power sampler timestamps samples so each stream level gets its own power window.

## 0.1.1 - 2026-12-02

- Stop sending `hardware.os` in runner records. `host_facts` no longer
  includes an OS/kernel string, and the submitted hardware object omits
  `os` so first-party imports do not carry one.

## 0.1.0

- Initial runner: suite-v0 community llama.cpp benchmarks, local run,
  redaction, and token-based submit.
