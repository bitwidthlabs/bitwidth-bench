# Leaderboard import: `bitwidth-lb.v1` / `bitwidth-lb.v1.1`

The row contract for the Bitwidth.AI model benchmark leaderboard. One schema accepts **both**
our own runs and outside submissions in SparkModelBench `result.json` format. Producers emit
`bitwidth-lb.v1.1` (headline block required). `bitwidth-lb.v1` rows already recorded remain
importable without those fields. Reporting rule: [`REPORTING.md`](REPORTING.md).

- Schema: [`schema/leaderboard.v1.schema.json`](../schema/leaderboard.v1.schema.json)
  (`$id: https://bitwidth.ai/schema/leaderboard.v1.json`, draft 2020-12)
- Producer: `bitwidth-bench spark-run` (our run) and `bitwidth-bench spark-ingest` (ours or
  somebody else's bundle)
- Checker: `bitwidth-bench lb-validate <row.json>` — the same rules the API will apply with
  `jsonschema`, hand-rolled so the runner stays dependency-free
- Harness pins and license position: [`LICENSE-SPARK.md`](LICENSE-SPARK.md)
- Why this suite: [`../REPLACE-VS-IMPROVE.md`](../REPLACE-VS-IMPROVE.md)

A row is **not** a `submit` payload. `bitwidth-bench submit` refuses any file whose `schema` is
`bitwidth-lb.v1` or `bitwidth-lb.v1.1`, because the site has no v2 endpoint yet; rows go to the
leaderboard import, not to `/bench/submit`.

## Headline block (`bitwidth-lb.v1.1`)

Long context is the headline (Wes, 7 Dec 2026). Every v1.1 row carries four fields taken from
the **largest measured depth ≥ 262,144**:

| Field | Source |
|---|---|
| `headline_context` | that depth |
| `decode_tok_s_at_headline` | `long_decode` tok/s at that depth (null if the lane did not measure it) |
| `ttft_s_at_headline` | cold prefill TTFT at that depth, else long_decode TTFT |
| `needle_pass_at_headline` | needles passed/total at that depth (0–1) |

Default **sort key** is `decode_tok_s_at_headline` descending (`spark.sort_by_headline()`). A
row with nothing measured at ≥ 262,144 has `headline_context: null` and `validate_row()`
refuses it as a v1.1 publish. Short-context decode is not a sort key.

## Two kinds of row, one table

| `kind` | Who produced it | How it gets here |
|---|---|---|
| `sparkmodelbench` | The pinned Enntity harness — our lab run, or an outside run in their format | `spark-run` (channel `lab`) or `spark-ingest` (channel `community` / `import`) |
| `bitwidth-suite` | Our own runner (suite-v0 llama-bench, suite-v1 multi-stream) | existing `run` + `submit` records, migrated into a row when the v2 board is built |

Old results keep the `suite_version` they were measured under (`bitwidth-suite-v0`,
`bitwidth-suite-v1`). `bitwidth-suite-v2` is SparkModelBench protocol v2 as our core suite.
Nothing is relabeled after the fact.

## Provenance: who stands behind a row

`provenance` is required and is the difference between a number and a claim.

| Field | Rule |
|---|---|
| `channel` | `lab` = we ran it on our hardware. `community` = somebody else submitted it. `import` = migrated from another leaderboard or a published bundle. |
| `submitter.name` | **Required** by `validate_row()` for every row, and `spark-ingest` refuses a non-`lab` channel without `--submitter`. Who stands behind this number. |
| `submitter.kind` | `lab` / `community` / `org`. |
| `submitter.contact` | Handle or email, as given to us. |
| `submitter.source_url` | Their published run, PR or recipe. Must be **https, no credentials, not loopback/private/`.local`** — `_clean_submitter()` rejects anything else rather than redacting it, because a dead link is worse than no link. |
| `trust` | `bitwidth-verified` only for rows we ran or watched run (automatic for `channel: lab`); `community` for outside rows; `unverified` reserved for imports we could not reproduce. |
| `notes` | Free text, run through the same `Redactor` as the rest of the row. |

`spark-ingest` maps `--channel`, `--submitter`, `--submitter-contact`, `--submitter-url` onto
these fields and sets `trust` from the channel.

## Harness version and integrity

`metadata.harness` is what makes a row reproducible:

```
name            "sparkmodelbench"
upstream_sha    the commit of Enntity/sparkmodelbench that actually ran (their result.json "suite")
pinned_sha      the commit we vendor as vendor/sparkmodelbench
upstream_url    https://github.com/Enntity/sparkmodelbench
license         AGPL-3.0-only
protocol_version their protocol.json version (2)
upstreams       { "rigmark": <40-hex>, "rigmark-quality": <40-hex> }
runner_version  bitwidth-bench/<version> that ingested the row
```

`validate_row()` requires `upstream_sha == PINNED_SHA` and both nested pins to equal
`NESTED_PINS`. A row produced by any other harness commit is invalid here, so a number cannot
quietly come from a modified or drifted tool.

`raw` fingerprints the inputs, not just the summary:

- `raw.result_json_sha256`, `raw.card_md_sha256`, and `raw.files[]` (`path`, `sha256`, `bytes`)
  for every file in the run directory
- `raw.sha256sums` — their own `SHA256SUMS`, **checked fail-closed** at import
  (`verify_sums()`). A bundle verifies only if `SHA256SUMS` lists at least one file, every
  listed path stays inside the run directory (no absolute paths, no `..`), every file on disk
  is listed (except `SHA256SUMS` itself), and every digest matches. `verified: false` with a `reason` and the list of `bad`
  entries is recorded, and `spark-ingest` exits 5 unless you pass `--allow-unverified-sums`.
  A tampered bundle can still be imported, but it is imported *labeled*, never silently accepted.
- `raw.retention` — keep `result.json`, `CARD.md` and `SHA256SUMS` beside the row.

`row_id` is deterministic over `kind | model id | harness sha | trial | result.json sha256`, so
re-importing the same bundle updates one row instead of creating duplicates.

## Serving facts required for comparability

`metadata.serving` records the conditions, and two of them are enforced:

- **`served_context`** — Wes's rule: a `sparkmodelbench` row must record ≥ **264,192**, or
  `validate_row()` rejects it. `spark-run` refuses to *start* a real run below that (exit 2);
  `--dry-run` prints the plan. RigMark checks `depth + 8` (prefill) and `depth + 2048`
  (their needles `max_tokens`) against the limit, so serving at exactly 262,144 silently
  skips the 256K prefill depth and exactly 262,152 skips the 256K extension needle depth —
  `recommended_context()` returns **264,192** (262,144 + 2,048) for a full-protocol run
  including our 256K extension needle depth. The 512K/1M extension depths need more
  headroom again (≥ 526,336 and ≥ 1,050,624) and are recorded `unsupported` on a server
  that cannot serve them.
- **`max_num_seqs`** — recorded beside the served context on every row. Missing →
  `max_num_seqs_unknown`, and the row is not usable for scheduling comparisons.

Also recorded when the harness gives it to us: `engine`, `image_digest`, `hardware`,
`topology`, `link_speed`, `scheduler`, `competing_traffic`, `portable`, `effort`, plus
`metadata.model.{id,repo,revision,quantisation,kv_cache_dtype,drafter}` and
`metadata.{trial,comparison_id,requested}`.

## Comparability flags are not the suite version

`suite_version` is a version label. *How* a run was measured lives in `comparability.flags`, so a
portable-mode v2 row is never ranked against a strict one:

`chat_only_portable`, `effort:<x>`, `prefill_skipped:<depth>`, `needles_skipped:<depth>`,
`fidelity_unsupported`, `lane_error:<lane>`, `concurrency_not_run`,
`bitwidth_extended_depths`, `bitwidth_long_decode_lane`, `max_num_seqs_unknown`.

`comparability.suite_version` must equal the row's `suite_version` (checked), and
`comparability.protocol_version` carries their protocol version separately.

**Rank only within one `suite_version` and a matching flag set.**

## Depths are never absent

Every planned depth appears in `measurements`, with a `status`:
`measured` | `planned` | `unsupported` | `skipped` | `error`.

- `unsupported` **requires a `reason`** (`validate_row()` fails without one). A length above the
  served max is recorded as unsupported, never omitted and never estimated.
- A `measured` prefill depth must carry `cold.ttft_s` and `warm_replay.ttft_s`.
- A `measured` needles depth must carry `passed` and `total`.
- A `measured` `long_decode` depth must carry `tokens_s`.
- Any depth outside their `protocol.json` carries `extension: true` plus a note naming it a
  Bitwidth extension: prefill 512K/1M, needles 256K/512K/1M, and the whole `long_decode` lane
  (decode tok/s + TTFT at 128K/256K/512K/1M — LC-2's fold-in, no SparkModelBench equivalent).

## Importing an outside submission

They send us a SparkModelBench run directory (or a PR against their leaderboard — same files):

```
their-run/
  result.json      required
  CARD.md          kept and fingerprinted
  SHA256SUMS       checked at import
  rigmark.json, prefill-*.json, c4-*.json, needles.json, fidelity.json, concurrency.json, quality/
```

```bash
git submodule update --init --recursive          # the pinned harness, or lb-validate won't accept the row
bitwidth-bench spark-ingest their-run \
    --served-context 264192 --max-num-seqs 8 \
    --channel community --submitter their-handle \
    --submitter-contact @them --submitter-url https://github.com/them/runs/1 \
    --description "vLLM 0.x, 256K ctx, single 5090" \
    --row their-run.row.json
bitwidth-bench lb-validate their-run.row.json
```

The raw files are kept exactly as produced; the row is derived from them. Everything free-text
in the bundle (appliance metadata, lane error strings, notes, the directory name) goes through
`Redactor`, which strips hostnames, usernames, paths, IPs and emails. `source_url` is the one
field validated rather than scrubbed, because its purpose is to be followed.

Before a row is published, a human checks: `raw.sha256sums.verified` is true, `errors` is
explained, the flags match what the submitter described, and the served context /
`max_num_seqs` are plausible for the hardware they claim.

## What the site still needs (not in this card)

1. A v2 ingest endpoint that validates against `schema/leaderboard.v1.schema.json` with
   `jsonschema` (the runner deliberately has no dependency on it) and stores the row plus the
   retained bundle.
2. Ranking that filters on `suite_version` **and** `comparability.flags`, and a UI that shows
   `extension: true` depths as Bitwidth additions rather than SparkModelBench numbers.
3. A credential check on `provenance.submitter.source_url` at import time (already enforced
   client-side by `_clean_submitter()`).
4. Nothing here has been deployed. No site change, no GPU run, no published row.
