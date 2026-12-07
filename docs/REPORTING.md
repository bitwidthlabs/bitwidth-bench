# Reporting rule: long context is the headline

Standing order from Wes (7 Dec 2026). Long context is **the** performance
standard, because it is how the models are used. Every AgentOS job, every
leaderboard row, every newsroom article and every social post that cites a
bitwidth-bench number leads with long context. Short-context figures are
secondary context only. They never open the report.

This file is the rule for AgentOS jobs and article writers. The machine
contract is `schema/leaderboard.v1.schema.json` (`bitwidth-lb.v1.1`) and
`bitwidth_bench.spark.render_report()`.

## What "long context" means here

| Term | Value | Role |
|---|---|---|
| Floor for a real run | 262,144 served tokens | Wes's minimum. `spark-run` refuses a live run below `recommended_context()` (264,192), which is this floor plus the RigMark output reserve so the 256K depths are not silently skipped. |
| Headline depth | largest **measured** depth ≥ 262,144 | 256K, or 512K, or 1M, whichever this endpoint actually produced a number at. Unsupported depths stay in the table with a reason; they are not the headline. |
| Long-context table | every depth ≥ 131,072 | 128K sits in the long-context table as the first rung; it is not the headline. |
| Secondary | short-prompt decode, C4, multi-stream | RigMark's short workloads and the 1/2/4/8 sweep. Label the section `Secondary: short context`. |

512K and 1M are included whenever the served max reaches them. A 256K server
records those depths as `unsupported` with the reason; it does not omit them
and it does not estimate them.

## What every report must open with

The first section is a long-context table, one row per depth:

| depth | TTFT (s) | prefill tok/s | decode tok/s | needle pass |
|---|---|---|---|---|

- **TTFT / prefill tok/s** — cold prefill at that depth. Time-to-first-token
  in seconds, and effective prefill tokens/s.
- **decode tok/s** — the Bitwidth `long_decode` lane (decode at depth). Not
  RigMark's short-prompt decode.
- **needle pass** — passed/total at that depth.

The headline line above the table is the largest measured depth ≥ 262,144,
with the three numbers `decode_tok_s_at_headline`, `ttft_s_at_headline`,
`needle_pass_at_headline`. Those four fields are on every `bitwidth-lb.v1.1`
row. A row with nothing measured at ≥ 262,144 has no headline and **must not
be published as a long-context result**.

`bitwidth-bench spark-run --row path.json` writes `REPORT.md` next to the
row. That file is the artefact jobs and writers copy from. Their AGPL
`CARD.md` is kept beside it, unmodified.

## Leaderboard sort

Default sort key: `decode_tok_s_at_headline`, descending. Rows with a null
decode at headline sink. Do not sort the public table on short-prompt decode
or on an 8K llama-bench number.

## What article writers must not do

- Lead with pp512, tg128, or any 8K / short-prompt decode number.
- Treat a 128K figure as the headline when 256K (or 512K / 1M) was measured.
- Drop 512K / 1M because "the 256K number is cleaner".
- Compare a Bitwidth extension depth to a published SparkModelBench number
  without saying it is an extension (`bitwidth_extended_depths` /
  `bitwidth_long_decode_lane` on the row).
- Publish a row whose `headline_context` is null.

Short-context decode and multi-stream may appear after the long-context
table, under the heading **Secondary: short context**, when they add
information. They are never the dek, never the lead sentence, never the
sort.

## Commands

```bash
bitwidth-bench spark-run --base-url URL --model NAME \
    --metadata appliance.json --served-context 264192 --max-num-seqs N \
    --out-dir runs/x --row runs/x.row.json
# long_decode and 512K/1M extension depths are on by default.
# Opt out with --no-long-decode / --no-extended-depths (the report will say so).

bitwidth-bench spark-ingest runs/x --served-context 264192 --row runs/x.row.json
bitwidth-bench lb-validate runs/x.row.json
```

The sibling `REPORT.md` is generated from the row. Re-run ingest to refresh
it; do not hand-edit the numbers.
