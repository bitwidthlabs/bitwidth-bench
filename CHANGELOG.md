# Changelog

## 1.1.1 - 2026-12-11

Two measurement-honesty fixes found while resuming the RTX 5090 long-context rows
(card `t_92f4c19f`). Both could put a fabricated quality number on a leaderboard row.

- **A re-measured extension file no longer strands its bundle.** `append_to_sums`
  matched an existing `SHA256SUMS` line by *path*, so re-running only the extension
  lanes beside an existing bundle left the **stale** digest in place and `ingest()`
  then correctly refused the whole bundle (`sha256 … is not listed in SHA256SUMS`).
  The fail-closed rule and the idempotence rule fought each other and the operator
  lost a genuine row. It now re-lists the path with the current digest, exactly once,
  matched on the parsed path (a sibling whose name merely ends with `rel`, or the same
  basename in a subdirectory, is untouched). This is scoped to the Bitwidth-owned file:
  a tampered `result.json` still fails `verify_sums`.
- **An all-error needles depth is a measurement error, not `0/N`.** Their
  `run_needles` counts a request that *raised* as a failed retrieval, so a depth where
  every request was rejected reported "measured 0/6" — indistinguishable from a model
  that read the context and answered nothing. On the 5090 that fabricated
  `needle_pass_at_headline: 0.0` at 512K. `measure_extended_needles` now reads their
  per-case error records and records such a depth as unsupported with the server's
  reason. A depth whose cases all returned content but no `usage` still counts as
  measured, so a server that omits `usage` is not silently disqualified.

## 1.1.0 - 2026-12-07

Long context is the default headline (Wes, 7 Dec 2026). Every report, row and
article leads with 262K minimum, plus 512K/1M where served. Short context is
secondary. Rule: [`docs/REPORTING.md`](docs/REPORTING.md).

- **Default run set.** `spark-run` now includes the Bitwidth `long_decode` lane
  and the 512K/1M prefill + needles extension depths unless you pass
  `--no-long-decode` / `--no-extended-depths`. Their `run.py` still never sees
  `long_decode`. A real run still refuses to start below `recommended_context()`
  (264,192).
- **Leaderboard schema `bitwidth-lb.v1.1`.** Four headline fields, taken from
  the largest measured depth ≥ 262,144: `headline_context`,
  `decode_tok_s_at_headline`, `ttft_s_at_headline`, `needle_pass_at_headline`.
  Default sort key is decode at headline depth. `bitwidth-lb.v1` rows already
  recorded remain valid without the block. Schema:
  [`schema/leaderboard.v1.schema.json`](schema/leaderboard.v1.schema.json).
- **REPORT.md.** `spark-run` / `spark-ingest --row` write a Bitwidth report
  whose first section is the long-context table (depth, TTFT, prefill tok/s,
  decode tok/s, needle pass). Short-context decode and multi-stream sit under
  `Secondary: short context`. Their AGPL `CARD.md` is not rewritten.
- `submit` refuses both `bitwidth-lb.v1` and `bitwidth-lb.v1.1` rows (still no
  v2 site endpoint).

## 1.0.0 - 2026-12-06

SparkModelBench becomes the core of bitwidth-bench instead of an add-on lane. Their pinned
RigMark protocol is now the measurement of record (`bitwidth-suite-v2`); our llama-bench tests
are dropped from the core suite and our multi-stream lane survives as a separately labeled
suite. Decision record: [`REPLACE-VS-IMPROVE.md`](REPLACE-VS-IMPROVE.md). License position:
[`docs/LICENSE-SPARK.md`](docs/LICENSE-SPARK.md). Row contract:
[`docs/LEADERBOARD-IMPORT.md`](docs/LEADERBOARD-IMPORT.md).

- **Vendored harness.** `vendor/sparkmodelbench` is a pinned Git submodule at
  `a90736ba4becf1ef35970f0a2232881c162776ad` (Enntity Labs, AGPL-3.0-only), with their nested
  MIT submodules pinned too: RigMark `946394fa53db83a6865f6e3ae56594e1c299fb2a`, RigMark
  Quality `452be9d2a9bb19c1085b8048991f6263df9f1b5f`. We never edit or copy their files:
  `bitwidth_bench/spark.py` launches their `run.py` as a subprocess and reads back
  `result.json` / `CARD.md` / `SHA256SUMS`. `git submodule update --init --recursive` is now
  required for the spark lanes.
- **New commands.** `spark-run` runs the pinned harness against an OpenAI-compatible endpoint
  and ingests the result into a leaderboard row (`--lanes`, `--served-context`,
  `--max-num-seqs`, `--comparison-id`, `--trial`, `--effort`, `--portable`, `--long-decode`,
  `--dry-run`). `spark-ingest` turns any SparkModelBench run directory — ours or an outside
  submission — into a row. `lb-validate` checks a row against the schema rules.
- **New lanes** (`bitwidth-suite-v2`): RigMark decode (5 workloads, medians, completion gate),
  RigMark prefill at 8K/32K/64K/128K/256K with cold and immediate-replay pairs, Enntity's
  staggered C4 field guide, all 12 RigMark Quality tasks, Enntity's seeded 2-hop needles at
  16K–128K, and prompt-logprob fidelity. RigMark's own 1/2/4/8 concurrency sweep is available
  by naming the lane.
- **Bitwidth extensions, always labeled.** Prefill at 512K and 1M, needles at 256K/512K/1M, and
  a new `long_decode` lane (decode tok/s and TTFT at 128K/256K/512K/1M, the LC-2 fold-in).
  Anything outside their `protocol.json` carries `extension: true` and a
  `bitwidth_extended_depths` / `bitwidth_long_decode_lane` comparability flag.
- **Context rule enforced.** A real `spark-run` refuses to start below 264,192 served context
  (`recommended_context()`, which includes the 256K extension needle depth: 262,144 + 2,048),
  and `validate_row` refuses to import such a row. Lengths above the served max are recorded as
  `unsupported` with a reason, never omitted or estimated. `max_num_seqs` is recorded beside the
  served context on every row (`max_num_seqs_unknown` when absent).
- **Leaderboard schema.** `schema/leaderboard.v1.schema.json` (`bitwidth-lb.v1`) accepts our
  runs and outside submissions, with provenance (channel, submitter, trust, source URL), harness
  and nested pins, SHA256SUMS verification, per-file fingerprints and a deterministic `row_id`.
  Comparability flags are kept separate from `suite_version`, so suite-v0/v1 numbers stay
  labeled with the suite they were measured under and are never silently ranked against v2.
- **Redaction.** Every free-text field of an ingested bundle goes through the same `Redactor`
  the llama.cpp runner uses. `provenance.submitter.source_url` is validated (public https, no
  credentials, no private host) rather than scrubbed.
- `submit` now refuses a `bitwidth-lb.v1` row: rows go to the leaderboard import, not to
  `/bench/submit`, which has no v2 endpoint yet.
- Deprecated for new work: `run --shape sparkrun`. It imitated a sparkrun/llama-benchy request
  shape; run `spark-run` against the real harness instead. It still works, still labels its
  output non-suite, and `submit` still refuses it, so old records stay reproducible.
- Tests: `tests/test_spark_lane.py` (40 tests) and `tests/mock_endpoint.py`, a loopback-only
  stdlib server that returns fixed placeholders, so a file produced against it can only ever be
  a test artifact. No GPU, no model download, no network.

## 0.2.0 - 2026-12-04

- New suite `bitwidth-suite-v1`: the v0 llama-bench tests unchanged, plus 1, 2, 4, 8 and 10
  concurrent streams through `llama-server` (same llama.cpp pin). Records carry a new
  `concurrency` section and `raw.http_load`.
- `run`: `--streams`, `--skip-streams`, `--llama-server`, `--server-timeout`, `--save-http`, `--from-raw-http`.
- New `serve-bench` command: the same multi-stream test against any OpenAI-compatible server,
  written as a Bitwidth Labs packet (`submit` refuses it).
- The power sampler timestamps samples so each stream level gets its own power window.
- Optional, non-default `--shape sparkrun` on `run` and `serve-bench`: the sparkrun-style request
  shape (2048-token prompts, 128 generated tokens) instead of the suite-v1 shape (512 and 256).
  The llama-server the runner starts then uses `--kv-unified-per-slot 2560`. Records made with it
  are labeled non-suite (`community.kind: "non-suite"` plus a note in the description), and
  `submit` refuses them. The official suite-v1 shape and levels (1, 2, 4, 8, 10) are unchanged.

## 0.1.1 - 2026-12-02

- Stop sending `hardware.os` in runner records. `host_facts` no longer
  includes an OS/kernel string, and the submitted hardware object omits
  `os` so first-party imports do not carry one.

## 0.1.0

- Initial runner: suite-v0 community llama.cpp benchmarks, local run,
  redaction, and token-based submit.
