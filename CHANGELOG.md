# Changelog

## 0.1.1 - 2026-12-02

- Stop sending `hardware.os` in runner records. `host_facts` no longer
  includes an OS/kernel string, and the submitted hardware object omits
  `os` so first-party imports do not carry one.

## 0.1.0

- Initial runner: suite-v0 community llama.cpp benchmarks, local run,
  redaction, and token-based submit.
