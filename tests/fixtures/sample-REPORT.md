<!-- Synthetic fixture from tests/fixtures/spark-result.json plus a fake long_decode block. Placeholder numbers. Never submit or publish. -->

# Long-context headline — mock-model

Long context is the performance standard (Wes, 7 Dec 2026). Every report
leads with 262,144 tokens minimum, plus 512K / 1M where the endpoint served
them. Short-context decode and multi-stream sit under **Secondary: short
context**. Numbers below are from this row; they are not a substitute for
the harness CARD.md.

**Headline depth:** 512K (524288)  ·  decode 22 tok/s  ·  TTFT 0.017 s  ·  needle pass 0
**Served context:** 1,048,576  ·  **max_num_seqs:** unknown

## Long context

| depth | TTFT (s) | prefill tok/s | decode tok/s | needle pass |
|-------|----------|---------------|--------------|-------------|
| 128K (131072) | 32 | 4096 | — | 6/6 |
| 256K (262144) | 64 | 4096 | 40 | 0/6 |
| 512K (524288) ← headline | 0.017 | 31326959.847 | 22 | 0/6 |
| 1M (1048576) | unsupported | — | unsupported | unsupported |

Comparability flags: `bitwidth_extended_depths`, `bitwidth_long_decode_lane`, `max_num_seqs_unknown`, `needles_skipped:1048576`, `prefill_skipped:1048576`.

## Secondary: short context

Short-context decode (RigMark short prompts) and multi-stream numbers are
secondary. They must not lead a report, a leaderboard row, or an article.

### Decode (short prompts)

| workload | tok/s | time to last (s) |
|----------|-------|------------------|
| code | 42 | 43 |
| prose | 41.5 | 42.5 |
| structured | 43 | 5 |

### Multi-stream

| streams | aggregate tok/s | per-stream tok/s | per-stream TTFT (s) |
|---------|-----------------|------------------|---------------------|
| 1 | 81 | 86 | 0.2 |
| 2 | 125 | 69 | 0.3 |
| 4 | 190 | 54 | 0.3 |
| 8 | 185 | 51 | 2.5 |

C4 (staggered four-stream field guide) was run; see CARD.md / measurements.c4.

---

schema `bitwidth-lb.v1.1`  ·  suite `bitwidth-suite-v2`  ·  row `lb-a50a7523f5dfba7c`  ·  see docs/REPORTING.md
