# Replace or improve: SparkModelBench vs the bitwidth-bench suite

Decision record for **bitwidth-bench 1.0.0**, where SparkModelBench stops being an optional
lane and becomes the core of the suite. Written for card `t_b10f1f81` (board `benchlab`) after
Wes's directive of 5 December 2026: *"Their benchmark suite should either replace or improve
ours. Integrate it."*

Companion documents: `docs/LICENSE-SPARK.md` (AGPL-3.0 obligations and how we meet them) and
`docs/LEADERBOARD-IMPORT.md` (the `bitwidth-lb.v1` row contract, our runs and outside
submissions).

## The answer, in one line

**Both.** Their protocol replaces our llama-bench tests as the measurement of record
(new `bitwidth-suite-v2`, harness pinned at `vendor/sparkmodelbench` @ `a90736ba`); our
multi-stream lane and a new long-context decode lane improve on what they cover, and both
survive — theirs as an optional named lane, ours as a Bitwidth-labelled extension.

## Pins this decision is recorded against

| Thing | Pin | License |
|---|---|---|
| SparkModelBench (Enntity Labs) | `a90736ba4becf1ef35970f0a2232881c162776ad` | AGPL-3.0-only |
| RigMark (Alex Ellis / OpenFaaS Ltd) | `946394fa53db83a6865f6e3ae56594e1c299fb2a` | MIT |
| RigMark Quality (Alex Ellis / OpenFaaS Ltd) | `452be9d2a9bb19c1085b8048991f6263df9f1b5f` | MIT |
| llama.cpp (our suite-v0/v1 runner) | `v1.0.0` / `b1b770d90d94cad9e9ea5b993bdbc383a522fb28` | MIT |

Their protocol version is `2` (`vendor/sparkmodelbench/protocol.json`). `bitwidth-suite-v2`
means "their protocol v2 as our core suite"; the two numbers are unrelated and both are
recorded on every row (`suite_version` and `comparability.protocol_version`).

## Test by test

| # | Test | Ours (suite-v0 / v1) | Theirs (protocol v2) | Verdict |
|---|---|---|---|---|
| 1 | Short decode tok/s | `llama-bench -p 0 -n 128 -d 0` | RigMark decode: 5 code/prose/structured workloads, 8,192-token cap, temp 0, `low` reasoning effort, 5 runs, median tok/s + time-to-last-output + completion gate | **REPLACE.** Theirs is a median over repeated runs of realistic workloads with a completion gate; ours is one prompt length. |
| 2 | Long-depth decode tok/s | `llama-bench -p 0 -n 128 -d 8192` (depth 8K only) | none | **KEEP (ours, extended).** Their decode is short-prompt only. Our `long_decode` lane measures at 128K/256K/512K/1M. |
| 3 | Prefill tok/s, short | `llama-bench -p 512 -n 0` | covered inside decode/prefill sweeps | **REPLACE.** 512-token prefill is not a number anyone chooses a server on. |
| 4 | Prefill tok/s, medium | `llama-bench -p 4096 -n 0` | RigMark prefill at 8K/32K/64K/128K/256K, exact token-ID workload, 3 cold/warm pairs per depth | **REPLACE.** Strictly better: real token IDs, cold *and* immediate-replay, cached-token evidence. |
| 5 | Prefill TTFT | none | `ttft_s` per depth, cold and warm | **ADOPT (theirs).** |
| 6 | Prefill beyond 256K | none | none (their protocol stops at 256K) | **IMPROVE (ours).** Bitwidth extension depths 512K and 1M, flagged `extension: true` and `bitwidth_extended_depths`, so they are never read as a published SparkModelBench number. |
| 7 | Concurrent streams | v1: 1/2/4/8/10 closed-batch, 512-token prompt / 256-token out, 5 rounds + warmup, TTFT topped up to ≥20 samples, `/v1/completions`, total + per-stream tok/s, TTFT p50/p95, ITL p50/p95, power window per level | RigMark `concurrency`: levels 1/2/4/8, 3 rounds, 256-token out, code workload, barrier release; aggregate + per-stream decode + per-stream TTFT | **KEEP BOTH, different jobs.** See the concurrency row in "Dropped or deprecated" below. |
| 8 | Staggered arrival (prefill interrupting decode) | none | Enntity C4: four ~16K-token field-guide requests at 0/1/2/3 s, 400-token output, 1 warm-up + 3 measured rounds, per-stream start, first token, max visible gap | **ADOPT (theirs).** This is the scheduling behaviour our closed-batch test cannot see. |
| 9 | Accuracy / task quality | none | RigMark Quality: all 12 self-contained tasks, 300 s agent budget, 8,192-token cap per response, checks + conversation finish + seconds + output tokens | **ADOPT (theirs).** We had no quality lane at all. |
| 10 | Retrieval at depth | none | Enntity 2-hop needles: seeded `key → code → 8-digit value`, 16K/32K/64K/128K, 2 tables × 3 queries per depth = 24 queries, temp 0, 2,048-token cap, exact-match grading | **ADOPT (theirs), then extend.** |
| 11 | Retrieval beyond 128K | none | none | **IMPROVE (ours).** Bitwidth needle depths 256K/512K/1M (8,500/17,000/34,000 rows, same seed and grading), flagged as extensions. |
| 12 | Logit / distribution fidelity | none | Teacher-forced prompt-logprob NLL over a frozen 46-chunk corpus + one ~32K-token codebase document; `mean_nll`, `ppl`, `non_finite`; clean `supported: false` where an endpoint omits prompt logprobs | **ADOPT (theirs).** The only quantisation- and chat-template-drift check either side has. |
| 13 | GPU power / memory sampling | v0/v1: `nvidia-smi` at 1 Hz, per-stream-level windows, nulls never guessed | none | **KEEP (ours).** Not a lane they have; it stays in the llama.cpp runner. |
| 14 | Model integrity | pinned GGUF sha256 + size, refuse on mismatch | their `SHA256SUMS` per run directory | **KEEP BOTH.** We verify their `SHA256SUMS` at ingest (`raw.sha256sums.verified`) and fingerprint every file we ingest. |
| 15 | Redaction / publishability | `redact.py` strips hosts, paths, emails, IPs | free-text appliance metadata, unscrubbed | **KEEP (ours).** Every ingested field except our own fingerprints goes through the same `Redactor`. |
| 16 | Community submit + trust | `submit` to bitwidth.ai, server sets hardware id and trust | their leaderboard takes unedited bundles by PR | **KEEP (ours), plus ours.** `bitwidth-lb.v1` accepts our runs *and* outside SparkModelBench bundles with provenance. |

## Dropped or deprecated, each one named with its reason

| Our test | Status | Reason |
|---|---|---|
| `llama-bench -p 512 -n 0 -d 0` (suite-v0/v1) | **Dropped from the core suite** | Subsumed by RigMark prefill at 8K–256K with exact token IDs and cold/warm pairs. A 512-token prefill number does not discriminate between serving stacks. |
| `llama-bench -p 4096 -n 0 -d 0` (suite-v0/v1) | **Dropped from the core suite** | Same lane, better instrumented: their 8K depth covers the same regime and their TTFT is reported alongside it. |
| `llama-bench -p 0 -n 128 -d 0` (suite-v0/v1) | **Dropped from the core suite** | Replaced by RigMark decode: 5 workloads × 5 runs with medians and a completion gate, instead of one prompt length with no correctness check. |
| `llama-bench -p 0 -n 128 -d 8192` (suite-v0/v1) | **Dropped from the core suite** | Depth 8K is below the regime we now care about. Replaced by the Bitwidth `long_decode` lane at 128K/256K/512K/1M. |
| suite-v1 closed-batch 1/2/4/8/10 streams | **Kept, but no longer the core concurrency test** | Not dropped: it measures a scheduler property RigMark's barrier release does not — aggregate throughput at fixed request shape with per-level GPU power, and it is the only lane that runs to 10 streams. Demoted to an optional lane (`--lanes concurrency` runs *their* sweep; ours stays in `run --suite bitwidth-suite-v1`). Rows from the two are never ranked against each other: different levels, arrival model, round count and shape, and `concurrency_not_run` / `bitwidth_long_decode_lane` flags keep them apart. |
| `--shape sparkrun` (2048/128 non-suite shape, 0.2.0) | **Deprecated for new work** | Its purpose was to imitate a sparkrun/llama-benchy request shape. Now that the real harness is vendored, run `spark-run` instead. Left in place, still labeled non-suite and refused by `submit`, so old records stay reproducible. |
| Our own "long context" plan from LC-2 (`t_13b4f154`, archived) | **Folded in, not duplicated** | Their prefill and needles lanes already cover prefill and retrieval at depth. What was left — decode tok/s and TTFT *at* 128K/256K/512K/1M, `unsupported` above the served max, and `max_num_seqs` beside the served context — is implemented here as `long_decode` and in the row schema. |

Nothing is deleted from the repo. `core.py`, `ms_client.py`, `suite-v0.json` and `suite-v1.json`
still work and still produce `bitwidth-suite-v0`/`v1` records, so every result already on the
leaderboard stays labeled with the suite version it was measured under.

## Final suite composition (bitwidth-suite-v2 = 1.0.0)

| Lane | Source | Default | Notes |
|---|---|---|---|
| `decode` | SparkModelBench / RigMark | yes | short-prompt decode tok/s, TTLO, completion gate |
| `prefill` | SparkModelBench / RigMark | yes | 8K/32K/64K/128K/256K theirs; **512K and 1M are Bitwidth extensions** |
| `c4` | SparkModelBench (Enntity) | yes | staggered four-stream field guide |
| `quality` | RigMark Quality | yes | all 12 tasks |
| `needles` | SparkModelBench (Enntity) | yes | 16K–128K theirs; **256K/512K/1M are Bitwidth extensions** |
| `fidelity` | SparkModelBench (Enntity) | yes | prompt-logprob NLL / ppl |
| `concurrency` | RigMark | no (name it) | 1/2/4/8; our v1 closed-batch 1–10 stays a separate, separately labeled suite |
| `long_decode` | **Bitwidth** | no (flag) | decode tok/s + TTFT at 128K/256K/512K/1M; no SparkModelBench equivalent |

### Context rule (Wes, 5 December 2026)

- `MIN_SERVED_CONTEXT = 262144`. A real `spark-run` below that refuses to start (exit 2);
  `--dry-run` prints the plan instead. `validate_row` rejects any `sparkmodelbench` row whose
  recorded served context is under 262,144, so a sub-minimum number cannot be imported either.
- `recommended_context()` returns **264,192**, not 262,144. RigMark checks `depth + 8` for
  prefill and `depth + 2048` (their needles `max_tokens`) against the context limit, so a server
  at exactly 262,144 silently skips the 256K prefill depth, and our **extension** 256K needle
  depth needs the full 2,048 of headroom. Serve at or above 264,192 when the whole published
  protocol — including the extension depths — must actually run; a row that skipped a depth
  carries `prefill_skipped:<depth>` / `needles_skipped:<depth>`. `enforce_context_rule`
  refuses 262,144, 262,152 and 264,191 and allows 264,192. `long_decode` at 256K needs
  ≥ 262,272 (262,144 + 128), which 264,192 also covers.
- Every depth above the served max is recorded as `status: "unsupported"` **with a reason**,
  never left absent and never estimated.
- `max_num_seqs` is recorded next to the served context on every row. A row without it carries
  `max_num_seqs_unknown`, because a C8 number from a server capped at 4 is a queue, not a
  throughput result.

## Comparability rules

- `suite_version` is a version label only (`bitwidth-suite-v0` / `-v1` / `-v2`). It never
  encodes how clean a run was.
- How it was measured lives in `comparability.flags`: `chat_only_portable`, `effort:<x>`,
  `prefill_skipped:<depth>`, `needles_skipped:<depth>`, `fidelity_unsupported`,
  `lane_error:<lane>`, `concurrency_not_run`, `bitwidth_extended_depths`,
  `bitwidth_long_decode_lane`, `max_num_seqs_unknown`.
- Rank only within one `suite_version` **and** a matching flag set. A v0 llama-bench number, a
  published SparkModelBench number and a Bitwidth-extended long-context number may share a
  table, never a ranking.
- Anything outside their `protocol.json` is `extension: true` in the row and is labeled as ours
  in the note, so a Bitwidth 1M number can never be mistaken for their published result.

## What we did not touch

Their files. `vendor/sparkmodelbench` is a pinned submodule at `a90736ba`; `spark.py` imports
nothing from it, launches `run.py` as a subprocess with their own CLI, and reads back
`result.json` / `CARD.md` / `SHA256SUMS`. `check_pin(require_clean=True)` refuses to start a
measured run against a modified tree, and their own `run.py` refuses to run when the measured
workload files are dirty or the nested RigMark submodules do not match their gitlinks. See
`docs/LICENSE-SPARK.md`.

## Known risks and limits of this decision

1. **Their quality lane needs Docker.** RigMark Quality runs the 12 tasks in a container
   (`docker build -t rigmark-quality-runtime:0.4 upstream/rigmark-quality/quality_suite`).
   A lane error there is recorded as `lane_error:quality`, not silently dropped.
2. **Their rigmark-quality pin is a fork branch.** `452be9d2` is
   `Enntity/rigmark-quality` `fix/go-transfer-ledger-empty-account` while their upstream PR #8
   is open. If that PR merges or the branch moves, our pin and `validate_row` must move with it
   in the same commit.
3. **Fidelity depends on prompt logprobs.** vLLM and llama.cpp expose them; some hosted APIs do
   not. That is recorded as `supported: false` plus `fidelity_unsupported`, which is an outcome,
   not a failure.
4. **No v2 numbers exist yet.** This card is code and design only: no GPU run, no site deploy,
   no leaderboard rows. Until a measured v2 row exists, the existing leaderboard is still
   suite-v0/v1, and `submit` refuses `bitwidth-lb.v1` rows because the site has no v2 endpoint.
5. **Their harness is AGPL-3.0-only.** Our MIT package must never import or copy it. The rules
   and the compliance status are in `docs/LICENSE-SPARK.md`.
