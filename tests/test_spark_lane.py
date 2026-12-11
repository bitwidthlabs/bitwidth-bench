"""Tests for the SparkModelBench lane (bitwidth_bench.spark) and its CLI wiring.

No GPU, no network beyond loopback, and nothing here measures a real model: the endpoint
is tests/mock_endpoint.py and the run directory is a synthetic fixture. Numbers are
placeholders and must never be submitted or published.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bitwidth_bench import spark  # noqa: E402
from bitwidth_bench.core import BenchFailure  # noqa: E402
from mock_endpoint import MOCK_APPLIANCE, MockEndpoint  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "spark-result.json"


def make_run_dir(tmp_path: Path, doc: dict | None = None, *, card: bool = True,
                 sums: bool = True) -> Path:
    """Recreate a SparkModelBench output directory the way their run.py writes it."""
    d = tmp_path / "run"
    d.mkdir(parents=True, exist_ok=True)
    doc = doc if doc is not None else json.loads(FIXTURE.read_text())
    (d / "result.json").write_text(json.dumps(doc, indent=2) + "\n")
    if card:
        (d / "CARD.md").write_text("# mock · SparkModelBench\n\nsynthetic fixture, not a measurement\n")
    if sums:
        files = sorted(f for f in d.rglob("*") if f.is_file())
        (d / "SHA256SUMS").write_text("".join(
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(d)}\n" for f in files))
    return d


def base_doc() -> dict:
    return json.loads(FIXTURE.read_text())


# ---------------------------------------------------------------- pin


def test_pinned_sha_is_theirs_and_full_length():
    assert len(spark.PINNED_SHA) == 40 and all(c in "0123456789abcdef" for c in spark.PINNED_SHA)
    assert spark.UPSTREAM_LICENSE == "AGPL-3.0-only"
    assert spark.MIN_SERVED_CONTEXT == 262_144


def test_check_pin_reads_the_vendored_checkout():
    info = spark.check_pin()
    assert info["sha"] == spark.PINNED_SHA
    assert info["protocol_version"] == 2
    assert set(info["nested"]) == {"upstream/rigmark", "upstream/rigmark-quality"}


def test_check_pin_refuses_uninitialised(tmp_path):
    with pytest.raises(BenchFailure) as e:
        spark.check_pin(tmp_path)
    assert "submodule update" in str(e.value)


def test_check_pin_refuses_a_run_py_that_is_not_the_pinned_checkout(tmp_path):
    (tmp_path / "run.py").write_text("# not the harness")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "run.py"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t",
                    "commit", "-qm", "x"], check=True)
    with pytest.raises(BenchFailure) as e:
        spark.check_pin(tmp_path)
    assert "not the pinned" in str(e.value)


def test_check_pin_refuses_a_broken_checkout(tmp_path):
    (tmp_path / "run.py").write_text("# not the harness")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)   # no commits: HEAD unreadable
    with pytest.raises(BenchFailure) as e:
        spark.check_pin(tmp_path)
    assert "cannot read its HEAD" in str(e.value)


def test_protocol_is_read_not_copied():
    p = spark.protocol()
    assert p["prefill_depths"] == [8192, 32768, 65536, 131072, 262144]
    assert p["needles"]["seed"] == 20261202
    assert spark.BASE_PREFILL_DEPTHS == tuple(p["prefill_depths"])   # our constant matches theirs
    assert {int(x["depth"]) for x in p["needles"]["depths"]} == set(spark.BASE_NEEDLE_DEPTHS)


# ---------------------------------------------------------------- context rule + plan


def test_real_run_refuses_context_below_recommended():
    # N-D: the gate is recommended_context() = 264,192 (RigMark checks depth + 8 for
    # prefill and depth + max_tokens for needles, and the 256K extension needle depth
    # needs depth + 2048), so a server at 262,152 no longer silently drops the 256K
    # extension needle depth.
    for bad in (None, 0, 131_072, 262_143, 262_151, 264_191):
        with pytest.raises(BenchFailure) as e:
            spark.enforce_context_rule(bad)
        assert "264192" in str(e.value) or "264,192" in str(e.value)
    # exactly 264,192 is allowed
    spark.enforce_context_rule(264_192)


def test_recommended_context_includes_the_extension_needle_depth():
    # N-D: protocol.json stops at 131072 needles; the 256K extension needle depth is
    # ours, so the gate must include it: 262144 + 2048 = 264192.
    prot = spark.protocol()
    assert spark.recommended_context(prot) == 264_192
    # and at that context the plan marks every headline depth (their protocol + our
    # 256K extension needle) as runnable, not unsupported
    plan = spark.build_plan(264_192, lanes=("prefill", "needles"), prot=prot)
    assert plan["lanes"]["prefill"]["depths"]["262144"]["status"] == "planned"
    assert plan["lanes"]["needles"]["depths"]["262144"]["status"] == "planned"


def test_dry_run_may_proceed_without_context():
    spark.enforce_context_rule(None, dry_run=True)
    spark.enforce_context_rule(8192, dry_run=True)


def test_plan_extends_prefill_and_needles_to_512k_and_1m():
    plan = spark.build_plan(1_049_600, lanes=("prefill", "needles"), prot=spark.protocol())
    pre = plan["lanes"]["prefill"]["depths"]
    assert pre["524288"]["status"] == "planned" and pre["524288"]["extension"] is True
    assert pre["1048576"]["status"] == "planned"
    assert "Bitwidth extension" in pre["1048576"]["note"]
    assert pre["8192"]["extension"] is False
    nd = plan["lanes"]["needles"]["depths"]
    assert nd["262144"]["extension"] is True and nd["1048576"]["extension"] is True
    assert nd["131072"]["extension"] is False and nd["131072"]["rows"] == 4250


def test_plan_applies_their_output_reserve_at_the_top_of_the_window():
    # RigMark checks depth + 8 against the served limit, so a server at exactly 1,048,576
    # cannot take the 1M prefill depth. We record that as unsupported, never as a pass.
    plan = spark.build_plan(1_048_576, lanes=("prefill", "needles"), prot=spark.protocol())
    assert plan["lanes"]["prefill"]["depths"]["524288"]["status"] == "planned"
    top = plan["lanes"]["prefill"]["depths"]["1048576"]
    assert top["status"] == "unsupported" and "exceeds served context" in top["reason"]
    # their needles lane reserves max_tokens (2048), so 1M needles needs more than 1M served
    assert plan["lanes"]["needles"]["depths"]["1048576"]["status"] == "unsupported"
    assert plan["lanes"]["needles"]["depths"]["524288"]["status"] == "planned"


def test_plan_marks_lengths_above_served_context_unsupported():
    plan = spark.build_plan(262_144, lanes=("prefill", "needles", "long_decode"), prot=spark.protocol())
    pre = plan["lanes"]["prefill"]["depths"]
    # Their own reserve: 262144 + 8 > 262144, so a server at exactly Wes's minimum cannot
    # run the top prefill depth. Recorded as unsupported with the reason, never as a pass.
    assert pre["262144"]["status"] == "unsupported" and "exceeds served context" in pre["262144"]["reason"]
    assert pre["131072"]["status"] == "planned"
    assert pre["524288"]["status"] == "unsupported" and "exceeds served context" in pre["524288"]["reason"]
    assert plan["lanes"]["needles"]["depths"]["524288"]["status"] == "unsupported"
    ld = plan["lanes"]["long_decode"]["depths"]
    assert ld["131072"]["status"] == "planned" and ld["1048576"]["status"] == "unsupported"
    assert plan["context_rule_ok"] is True


def test_recommended_context_runs_their_whole_protocol():
    prot = spark.protocol()
    rec = spark.recommended_context(prot)
    plan = spark.build_plan(rec, lanes=("prefill", "needles"), prot=prot)
    # every depth in *their* protocol is planned at the recommended context
    for d, r in plan["lanes"]["prefill"]["depths"].items():
        if int(d) in prot["prefill_depths"]:
            assert r["status"] == "planned", f"prefill {d} not planned at {rec}"
    for d, r in plan["lanes"]["needles"]["depths"].items():
        if int(d) in spark.BASE_NEEDLE_DEPTHS:
            assert r["status"] == "planned", f"needles {d} not planned at {rec}"
    assert rec >= spark.MIN_SERVED_CONTEXT
    assert plan["recommended_context"] == rec


def test_plan_without_context_records_unknown_reason():
    plan = spark.build_plan(None, lanes=("prefill",), prot=spark.protocol())
    row = plan["lanes"]["prefill"]["depths"]["8192"]
    assert row["status"] == "unsupported" and "unknown" in row["reason"]


# ---------------------------------------------------------------- ingest


def test_ingest_produces_a_valid_row(tmp_path):
    d = make_run_dir(tmp_path)
    row = spark.ingest(d, served_context=1_048_576, max_num_seqs=4)
    assert spark.validate_row(row) == []
    assert row["schema"] == "bitwidth-lb.v1.1" and row["kind"] == "sparkmodelbench"
    assert row["headline_context"] == 524288
    assert row["ttft_s_at_headline"] == 0.017
    assert row["needle_pass_at_headline"] == 0.0
    assert row["decode_tok_s_at_headline"] is None  # long_decode not merged on this ingest
    assert row["suite_version"] == "bitwidth-suite-v2"
    assert row["metadata"]["harness"]["upstream_sha"] == spark.PINNED_SHA
    assert row["metadata"]["serving"]["max_num_seqs"] == 4
    assert row["metadata"]["serving"]["served_context"] == 1_048_576
    assert row["raw"]["sha256sums"]["verified"] is True
    assert row["raw"]["card_md_sha256"] and len(row["raw"]["files"]) >= 3
    assert row["provenance"]["channel"] == "lab" and row["provenance"]["trust"] == "bitwidth-verified"


def test_ingest_maps_skips_to_unsupported_with_reason(tmp_path):
    doc = base_doc()
    doc["lanes"]["prefill"]["524288"] = {"skip": "context limit (262144) including output reserve"}
    row = spark.ingest(make_run_dir(tmp_path, doc), served_context=264_192)
    assert row["measurements"]["prefill"]["524288"]["status"] == "unsupported"
    assert "context limit" in row["measurements"]["prefill"]["524288"]["reason"]
    assert row["measurements"]["needles"]["depths"]["1048576"]["status"] == "unsupported"
    assert row["measurements"]["prefill"]["8192"]["status"] == "measured"
    assert "prefill_skipped:524288" in row["comparability"]["flags"]
    assert "needles_skipped:1048576" in row["comparability"]["flags"]
    assert spark.validate_row(row) == []


def test_ingest_marks_extension_depths(tmp_path):
    row = spark.ingest(make_run_dir(tmp_path), served_context=1_048_576)
    assert row["measurements"]["prefill"]["8192"]["extension"] is False
    assert row["measurements"]["prefill"]["524288"]["extension"] is True
    assert row["measurements"]["needles"]["depths"]["131072"]["extension"] is False
    assert row["measurements"]["needles"]["depths"]["262144"]["extension"] is True
    # their own cold-cache evidence is carried, never invented
    assert row["measurements"]["prefill"]["8192"]["cold_cache_evidence"] == "cached_tokens=0"


def test_ingest_keeps_their_raw_files_untouched(tmp_path):
    d = make_run_dir(tmp_path)
    before = {f: (d / f).read_bytes() for f in ("result.json", "CARD.md", "SHA256SUMS")}
    spark.ingest(d, served_context=1_048_576)
    for f, blob in before.items():
        assert (d / f).read_bytes() == blob, f"{f} was modified by ingest"


def test_ingest_detects_tampered_sums(tmp_path):
    d = make_run_dir(tmp_path)
    (d / "CARD.md").write_text("# edited after the fact\n")
    row = spark.ingest(d, served_context=1_048_576)
    assert row["raw"]["sha256sums"]["verified"] is False
    assert "CARD.md" in row["raw"]["sha256sums"]["reason"]


def test_verify_sums_empty_file_fails_closed(tmp_path):
    d = make_run_dir(tmp_path)
    (d / "SHA256SUMS").write_text("")
    r = spark.verify_sums(d)
    assert r["verified"] is False
    assert any("no files" in b for b in r["bad"])


def test_verify_sums_path_escape_fails_closed(tmp_path):
    d = make_run_dir(tmp_path)
    (d / "SHA256SUMS").write_text(
        "0" * 64 + "  /etc/hostname\n" + "0" * 64 + "  ../outside.json\n")
    r = spark.verify_sums(d)
    assert r["verified"] is False
    assert any("escapes" in b for b in r["bad"])


def test_verify_sums_unlisted_file_fails_closed(tmp_path):
    d = make_run_dir(tmp_path)
    (d / "extra.json").write_text("{}\n")  # on disk but not in SHA256SUMS
    r = spark.verify_sums(d)
    assert r["verified"] is False
    assert any("not listed" in b for b in r["bad"])


def test_ingest_requires_result_json(tmp_path):
    empty = tmp_path / "nothing"
    empty.mkdir()
    with pytest.raises(BenchFailure):
        spark.ingest(empty, served_context=262_144)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "result.json").write_text('{"hello": 1}')
    with pytest.raises(BenchFailure) as e:
        spark.ingest(bad, served_context=262_144)
    assert "not a SparkModelBench result.json" in str(e.value)


def test_row_id_is_stable_and_content_bound(tmp_path):
    d = make_run_dir(tmp_path)
    a = spark.ingest(d, served_context=1_048_576)
    b = spark.ingest(d, served_context=1_048_576)
    assert a["row_id"] == b["row_id"] and a["row_id"].startswith("lb-")
    doc = base_doc()
    doc["trial"] = "different-salt"
    c = spark.ingest(make_run_dir(tmp_path / "x", doc), served_context=1_048_576)
    assert c["row_id"] != a["row_id"]


# ---------------------------------------------------------------- validation


def test_validate_rejects_outside_row_without_submitter(tmp_path):
    d = make_run_dir(tmp_path)
    row = spark.ingest(d, served_context=1_048_576, channel="community", submitter=None)
    errs = spark.validate_row(row)
    assert any("submitter" in e for e in errs)


def test_validate_rejects_below_minimum_context(tmp_path):
    d = make_run_dir(tmp_path)
    row = spark.ingest(d, served_context=131_072)
    assert any("below the required minimum 264192" in e for e in spark.validate_row(row))


def test_validate_rejects_unpinned_harness(tmp_path):
    doc = base_doc()
    doc["suite"] = "f" * 40
    row = spark.ingest(make_run_dir(tmp_path, doc), served_context=1_048_576)
    errs = spark.validate_row(row)
    assert any("not the pinned" in e for e in errs)


def test_validate_rejects_missing_upstream_pin(tmp_path):
    doc = base_doc()
    doc["upstreams"] = {}
    row = spark.ingest(make_run_dir(tmp_path, doc), served_context=1_048_576)
    assert any("rigmark pin" in e for e in spark.validate_row(row))


def test_validate_requires_reason_for_unsupported(tmp_path):
    row = spark.ingest(make_run_dir(tmp_path), served_context=1_048_576)
    row["measurements"]["prefill"]["524288"] = {"status": "unsupported"}
    assert any("without a recorded reason" in e for e in spark.validate_row(row))


def test_validate_rejects_measured_depth_without_ttft(tmp_path):
    row = spark.ingest(make_run_dir(tmp_path), served_context=1_048_576)
    row["measurements"]["prefill"]["8192"]["cold"]["ttft_s"] = None
    assert any("ttft_s" in e for e in spark.validate_row(row))


def test_validate_long_decode_needs_tokens(tmp_path):
    row = spark.ingest(make_run_dir(tmp_path), served_context=1_048_576,
                       long_decode={"131072": {"status": "measured", "extension": True}})
    assert any("long_decode" in e for e in spark.validate_row(row))
    row["measurements"]["long_decode"]["131072"]["tokens_s"] = 40.0
    assert spark.validate_row(row) == []


def test_validate_rejects_bad_schema_and_flags(tmp_path):
    row = spark.ingest(make_run_dir(tmp_path), served_context=1_048_576)
    row["schema"] = "benchlab.v1"
    row["comparability"]["flags"] = "chat_only_portable"
    row["comparability"]["suite_version"] = "bitwidth-suite-v0"
    errs = spark.validate_row(row)
    assert any("schema must be one of" in e for e in errs)
    assert any("flags must be a list" in e for e in errs)
    assert any("comparability.suite_version" in e for e in errs)


def test_comparability_flags_are_separate_from_suite_version(tmp_path):
    doc = base_doc()
    doc["portable"] = True
    doc["effort"] = "xhigh"
    doc["lanes"]["fidelity"] = {"supported": False, "reason": "no prompt logprobs"}
    doc["errors"] = {"quality": "harness blew up"}
    row = spark.ingest(make_run_dir(tmp_path, doc), served_context=1_048_576)
    f = row["comparability"]["flags"]
    assert "chat_only_portable" in f and "effort:xhigh" in f
    assert "fidelity_unsupported" in f and "lane_error:quality" in f
    # the suite version never carries any of that: it stays a plain version label
    assert row["suite_version"] == "bitwidth-suite-v2"
    assert row["comparability"]["protocol_version"] == 2


# ---------------------------------------------------------------- harness launch


def test_spark_argv_uses_their_cli_unchanged(tmp_path):
    argv = spark.spark_argv("http://127.0.0.1:9", "mock-model", tmp_path / "appliance.json", tmp_path / "out",
                            lanes=("decode", "prefill"), comparison_id="cmp", effort="low",
                            portable=True, trial="abc")
    joined = " ".join(map(str, argv))
    assert "run.py" in joined and "--base-url http://127.0.0.1:9" in joined
    assert "--lanes decode prefill" in joined and "--portable" in joined and "--trial abc" in joined
    assert "--metadata" in joined and "--out" in joined and "--comparison-id cmp" in joined


def test_run_spark_refuses_unknown_lane_and_existing_dir(tmp_path):
    with pytest.raises(BenchFailure):
        spark.run_spark(base_url="http://127.0.0.1:9", model="m", metadata=Path("a.json"),
                        out=tmp_path, lanes=("bogus",))
    (tmp_path / "exists").mkdir()
    with pytest.raises(BenchFailure) as e:
        spark.run_spark(base_url="http://127.0.0.1:9", model="m", metadata=Path("a.json"),
                        out=tmp_path / "exists")
    assert "already exists" in str(e.value)


# ---------------------------------------------------------------- our long-decode lane


def test_long_decode_records_unsupported_above_served_context():
    with MockEndpoint() as srv:
        out = spark.run_long_decode(srv.url, "mock-model", 262_144, depths=(131_072, 1_048_576))
    assert out["131072"]["status"] == "measured"
    assert out["131072"]["tokens_s"] and out["131072"]["ttft_s"] is not None
    assert out["131072"]["extension"] is True
    assert out["1048576"]["status"] == "unsupported" and "exceeds served context" in out["1048576"]["reason"]


def test_long_decode_against_mock_endpoint_is_measured():
    with MockEndpoint() as srv:
        out = spark.run_long_decode(srv.url, "mock-model", 1_048_576, depths=(131_072,), rounds=2)
    row = out["131072"]
    assert row["status"] == "measured" and row["rounds"] == 2 and len(row["runs"]) == 2
    assert row["prompt_mode"] in ("token_ids", "text")
    assert all(r["completion_tokens"] == spark.LONG_DECODE_TOKENS for r in row["runs"])


def test_long_decode_survives_a_broken_server():
    # a loopback port with nothing listening: the lane records an error, it never crashes
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead_port = s.getsockname()[1]
    out = spark.run_long_decode(f"http://127.0.0.1:{dead_port}", "mock-model",
                                1_048_576, depths=(131_072,), rounds=1, timeout_s=2)
    assert out["131072"]["status"] == "error" and out["131072"]["reason"]


# ---------------------------------------------------------------- extended depths (B2)


def test_extended_prefill_measured_and_recorded_unsupported_above_limit():
    with MockEndpoint() as srv:
        out = spark.measure_extended_prefill(srv.url, "mock-model", 1_048_576, pairs=1)
    # 512K fits under the 1M limit; 1M does not (depth + 8 > limit) and is recorded, not dropped
    assert out["524288"]["cold"]["ttft_s"] is not None
    assert out["524288"]["warm_replay"]["ttft_s"] is not None
    assert "skip" in out["1048576"] and "exceeds context limit" in out["1048576"]["skip"]


def test_extended_needles_reach_the_endpoint_when_base_url_ends_in_v1():
    """Regression (t_92f4c19f, 5090 F7 row, 2026-12-11).

    _needles._ask appends "/v1/chat/completions" itself. measure_extended_needles was
    handed the OpenAI base URL (…/v1) straight from --base-url and built /v1/v1/…, so
    every extended-needle request died instantly and the lane reported 0/6 with
    prompt_tokens_median null — a fabricated "model failed retrieval" that was really a
    routing bug. The existing test only asserted total > 0, and run_needles counts
    errored cases in total, so it passed either way.

    A depth that actually reached the model has an integer prompt_tokens_median; an
    all-error depth has null. That is the signal we assert on, for both URL shapes.
    """
    for suffix in ("", "/v1"):
        with MockEndpoint() as srv:
            out = spark.measure_extended_needles(srv.url + suffix, "mock-model", 1_048_576)
        depths = out["depths"]
        for d in ("262144", "524288"):
            assert depths[d]["prompt_tokens_median"] is not None, (
                f"base URL {srv.url + suffix!r}: extended needles at {d} never reached the "
                f"endpoint (prompt_tokens_median is null — the /v1 double-prefix bug)")


def test_extended_needles_measured_and_recorded_unsupported_above_limit():
    with MockEndpoint() as srv:
        out = spark.measure_extended_needles(srv.url, "mock-model", 1_048_576)
    depths = out["depths"]
    # 262K and 512K needles fit; 1M does not (depth + max_tokens > limit) and is recorded
    assert depths["262144"]["total"] > 0
    assert depths["524288"]["total"] > 0
    assert "skip" in depths["1048576"] and "context limit" in depths["1048576"]["skip"]


def test_extended_needles_all_error_depth_is_not_reported_as_0_over_n():
    """Regression (t_92f4c19f, 5090 F7 row, 2026-12-11): a depth whose requests ALL
    failed must be a measurement error, never a 0/6 quality score.

    Their run_needles counts a raised request as a failed retrieval, so on the 5090 the
    512K extension depth came back "measured 0/6, prompt_tokens_median null" in ~11 s.
    The real cause was that a nominal-524288-token table is ~579k tokens once the query
    is appended — 50k over the 528,896 served context — so every request was rejected
    before it reached the model. The row then published needle_pass_at_headline 0.0 for
    512K, which reads as "the model cannot retrieve at 512K" and is not what happened.

    The signal is their per-case error records: if every case at a depth carries an
    error, no answer was ever produced, so the depth is unsupported-with-reason.
    """
    import sys
    fake_cases = [
        # 262144: genuinely answered, all wrong -> a real 0/6 measurement
        {"depth": 262144, "error": None, "prompt_tokens": 289065, "content": ""},
        {"depth": 262144, "error": None, "prompt_tokens": 289065, "content": ""},
        # 524288: every request rejected by the server -> not a measurement at all
        {"depth": 524288, "error": "HTTP Error 400: request (578992 tokens) exceeds the "
                                   "available context size (528896 tokens)"},
        {"depth": 524288, "error": "HTTP Error 400: request (578992 tokens) exceeds the "
                                   "available context size (528896 tokens)"},
    ]
    fake_summary = {"passed": 0, "total": 4, "pass_rate": 0.0, "wall_s": 12.0,
                    "depths": {"262144": {"passed": 0, "total": 2, "prompt_tokens_median": 289065,
                                          "wall_s": 1.4},
                               "524288": {"passed": 0, "total": 2, "prompt_tokens_median": None,
                                          "wall_s": 0.2}}}
    mod = sys.modules.get("needles")
    if mod is None:  # import the same way measure_extended_needles does
        sys.path.insert(0, str(spark.VENDOR_DIR))
        sys.path.insert(0, str(spark.VENDOR_DIR / "upstream" / "rigmark"))
        import needles as mod  # type: ignore[import-untyped]
    saved = mod.run_needles
    try:
        mod.run_needles = lambda *a, **k: (fake_summary, {"summary": fake_summary,
                                                          "cases": fake_cases})
        out = spark.measure_extended_needles("http://example.invalid/v1", "m", 528896)
    finally:
        mod.run_needles = saved
    d = out["depths"]
    # the genuine 0/6 survives as a measurement — this is the whole point of the check
    assert "skip" not in d["262144"]
    assert d["262144"]["passed"] == 0 and d["262144"]["total"] == 2
    # the all-error depth is reclassified with the server's reason, not left as 0/6
    assert "skip" in d["524288"] and "measurement error" in d["524288"]["skip"]
    assert "exceeds the available context size" in d["524288"]["skip"]
    # and the headline counts only what was actually measured (N-B rule)
    assert out["passed"] == 0 and out["total"] == 2


def test_extended_needles_usage_less_server_is_not_disqualified():
    """A server that returns content but no `usage` has prompt_tokens_median null; that
    is still a measurement, and must not be reclassified as an error."""
    import sys
    summary = {"passed": 3, "total": 6, "pass_rate": 0.5, "wall_s": 9.0,
               "depths": {str(x): {"passed": 3, "total": 6, "prompt_tokens_median": None,
                                   "wall_s": 9.0} for x in (262144, 524288)}}
    cases = [{"depth": x, "error": None, "prompt_tokens": None, "content": "12345678"}
             for x in (262144, 524288) for _ in range(3)]
    mod = sys.modules.get("needles")
    if mod is None:
        sys.path.insert(0, str(spark.VENDOR_DIR))
        sys.path.insert(0, str(spark.VENDOR_DIR / "upstream" / "rigmark"))
        import needles as mod  # type: ignore[import-untyped]
    saved = mod.run_needles
    try:
        mod.run_needles = lambda *a, **k: (summary, {"summary": summary, "cases": cases})
        out = spark.measure_extended_needles("http://example.invalid/v1", "m", 1_048_576)
    finally:
        mod.run_needles = saved
    for x in ("262144", "524288"):
        assert "skip" not in out["depths"][x], f"{x} wrongly reclassified: {out['depths'][x]}"
    assert out["passed"] == 6 and out["total"] == 12


def test_extended_depths_flag_derived_from_measured_rows_not_plan(tmp_path):
    # a bundle that only ran their protocol depths must NOT carry the flag
    doc = base_doc()
    doc["lanes"]["prefill"] = {d: r for d, r in doc["lanes"]["prefill"].items()
                               if int(d) in spark.BASE_PREFILL_DEPTHS}
    nd = doc["lanes"]["needles"]
    nd["depths"] = {d: r for d, r in nd["depths"].items() if int(d) in spark.BASE_NEEDLE_DEPTHS}
    row = spark.ingest(make_run_dir(tmp_path, doc), served_context=1_048_576)
    assert "bitwidth_extended_depths" not in row["comparability"]["flags"]
    # the fixture (which has measured 512K prefill + 262K/512K needles) DOES carry it
    row2 = spark.ingest(make_run_dir(tmp_path / "x"), served_context=1_048_576)
    assert "bitwidth_extended_depths" in row2["comparability"]["flags"]


# ---------------------------------------------------------------- served_context trust (B4)


def test_ingest_trusts_bundle_context_limit_over_cli(tmp_path):
    # the bundle declares 1M; a CLI flag above it is rejected (the bundle is the trusted source)
    d = make_run_dir(tmp_path)
    with pytest.raises(BenchFailure) as e:
        spark.ingest(d, served_context=2_097_152)
    assert "exceeds the bundle" in str(e.value)


def test_ingest_rejects_non_positive_bundle_context_limit(tmp_path):
    doc = base_doc()
    doc["appliance"]["context_limit"] = 0
    d = make_run_dir(tmp_path, doc)
    with pytest.raises(BenchFailure) as e:
        spark.ingest(d, served_context=1_048_576)
    assert "context_limit" in str(e.value)


def test_validate_row_requires_served_context_for_sparkmodelbench(tmp_path):
    row = spark.ingest(make_run_dir(tmp_path), served_context=1_048_576)
    row["metadata"]["serving"]["served_context"] = None
    errs = spark.validate_row(row)
    assert any("served_context is required" in e for e in errs)


def test_validate_row_and_schema_agree_on_null_served_context(tmp_path):
    # B4: validate_row and the jsonschema contract must agree — null is not acceptable
    # for a sparkmodelbench row. The schema's allOf branch requires a non-null integer
    # (minimum 264192); validate_row rejects null with a named error.
    schema = json.loads((Path(__file__).resolve().parent.parent / "schema" /
                         "leaderboard.v1.schema.json").read_text())
    allOf = schema["allOf"][0]["then"]["properties"]["metadata"]["properties"]["serving"]
    assert allOf["required"] == ["served_context"]
    assert allOf["properties"]["served_context"]["type"] == "integer"
    assert allOf["properties"]["served_context"]["minimum"] == 264192
    row = spark.ingest(make_run_dir(tmp_path), served_context=1_048_576)
    row["metadata"]["serving"]["served_context"] = None
    assert any("served_context is required" in e for e in spark.validate_row(row))


# ---------------------------------------------------------------- CLI


def test_cli_dry_run_prints_plan_and_sends_nothing(tmp_path, capsys):
    from bitwidth_bench import cli

    ap = tmp_path / "appliance.json"
    ap.write_text(json.dumps(MOCK_APPLIANCE))
    code = cli.main(["spark-run", "--base-url", "http://127.0.0.1:9", "--model", "mock-model",
                     "--metadata", str(ap), "--out-dir", str(tmp_path / "never"), "--dry-run"])
    assert code == 0
    out = capsys.readouterr().out
    doc = json.loads(out)
    assert doc["harness"]["sha"] == spark.PINNED_SHA
    assert doc["plan"]["lanes"]["prefill"]["depths"]["524288"]["status"] == "planned"
    assert not (tmp_path / "never").exists()
    assert "run.py" in " ".join(doc["would_run"])


def test_cli_refuses_real_run_below_minimum_context(tmp_path, capsys):
    from bitwidth_bench import cli

    ap = tmp_path / "appliance.json"
    ap.write_text(json.dumps({**MOCK_APPLIANCE, "context_limit": 131_072}))
    code = cli.main(["spark-run", "--base-url", "http://127.0.0.1:9", "--model", "mock-model",
                     "--metadata", str(ap), "--out-dir", str(tmp_path / "nope")])
    assert code == 2
    assert "below the required minimum" in capsys.readouterr().err
    assert not (tmp_path / "nope").exists()


def test_cli_spark_ingest_writes_a_row(tmp_path, capsys):
    from bitwidth_bench import cli

    d = make_run_dir(tmp_path)
    row_path = tmp_path / "row.json"
    code = cli.main(["spark-ingest", str(d), "--served-context", "1048576", "--max-num-seqs", "4",
                     "--channel", "community", "--submitter", "someone-else", "--row", str(row_path)])
    assert code == 0, capsys.readouterr().err
    row = json.loads(row_path.read_text())
    assert row["provenance"]["submitter"]["name"] == "someone-else"
    assert row["provenance"]["channel"] == "community" and row["provenance"]["trust"] == "community"
    assert spark.validate_row(row) == []


def test_cli_community_ingest_requires_submitter(tmp_path, capsys):
    from bitwidth_bench import cli

    d = make_run_dir(tmp_path)
    code = cli.main(["spark-ingest", str(d), "--served-context", "1048576"])
    assert code == 2
    assert "--submitter is required" in capsys.readouterr().err


def test_cli_ingest_fails_closed_on_tampered_sums(tmp_path, capsys):
    from bitwidth_bench import cli

    d = make_run_dir(tmp_path)
    (d / "CARD.md").write_text("# tampered\n")
    code = cli.main(["spark-ingest", str(d), "--served-context", "1048576", "--submitter", "someone",
                     "--row", str(tmp_path / "r.json")])
    assert code == 5
    assert "SHA256SUMS did not verify" in capsys.readouterr().err
    # and it can still be imported, explicitly, with the failure recorded in the row
    code = cli.main(["spark-ingest", str(d), "--served-context", "1048576", "--submitter", "someone",
                     "--allow-unverified-sums", "--row", str(tmp_path / "r2.json")])
    assert code == 0
    assert json.loads((tmp_path / "r2.json").read_text())["raw"]["sha256sums"]["verified"] is False


def test_cli_main_catches_unexpected_errors(tmp_path, capsys, monkeypatch):
    from bitwidth_bench import cli

    def boom(*_a, **_kw):
        raise FileNotFoundError("appliance.json")

    monkeypatch.setattr(cli.spark, "check_pin", boom)
    code = cli.main(["spark-ingest", str(tmp_path), "--served-context", "1048576"])
    assert code == 2
    assert "file not found" in capsys.readouterr().err


def test_cli_lb_validate_reports_bad_rows(tmp_path, capsys):
    from bitwidth_bench import cli

    good = spark.ingest(make_run_dir(tmp_path), served_context=1_048_576)
    p = tmp_path / "good.json"
    p.write_text(json.dumps(good))
    assert cli.main(["lb-validate", str(p)]) == 0
    assert "ok (sparkmodelbench, bitwidth-suite-v2, lab)" in capsys.readouterr().out
    bad = json.loads(json.dumps(good))
    bad["metadata"]["serving"]["served_context"] = 8192
    del bad["provenance"]["submitter"]
    p2 = tmp_path / "bad.json"
    p2.write_text(json.dumps(bad))
    assert cli.main(["lb-validate", str(p2)]) == 1
    err = capsys.readouterr()
    assert "INVALID" in err.out and "submitter" in err.out


# ---------------------------------------------------------------- round-3 fixes (N-A..N-E)


def _fake_long_decode() -> dict:
    return {"262144": {"status": "measured", "extension": True, "tokens_s": 40.0, "ttft_s": 1.2,
                       "gen_tokens": 128, "rounds": 1},
            "524288": {"status": "measured", "extension": True, "tokens_s": 22.0, "ttft_s": 2.4,
                       "gen_tokens": 128, "rounds": 1},
            "1048576": {"status": "unsupported", "reason": "depth exceeds served context",
                        "extension": True}}


def _fake_ext_pre() -> dict:
    return {"524288": {"cold": {"ttft_s": 0.5, "tokens_s": 100.0, "cached_tokens": [0]},
                       "warm_replay": {"ttft_s": 0.4, "tokens_s": 120.0, "cached_tokens": [0]}}}


def _fake_ext_nd() -> dict:
    return {"passed": 4, "total": 12, "pass_rate": 0.333333, "wall_s": 30.0,
            "depths": {"262144": {"passed": 4, "total": 12, "wall_s": 30.0},
                       "524288": {"skip": "context limit (1048576) including output reserve"}}}


def test_cli_extended_depths_keeps_result_json_and_verifies(tmp_path, capsys, monkeypatch):
    """N-A: --extended-depths must not destroy the bundle's SHA256SUMS proof.

    The measured extension rows go to a separate labelled Bitwidth file, their
    result.json is untouched, the row verifies, and the bundle stays re-ingestable.
    """
    from bitwidth_bench import cli

    with MockEndpoint() as srv:
        monkeypatch.setattr(spark, "run_spark", lambda **kw: _fake_run_spark(kw, tmp_path))
        monkeypatch.setattr(spark, "run_long_decode",
                            lambda *a, **kw: _fake_long_decode())
        monkeypatch.setattr(spark, "measure_extended_prefill",
                            lambda *a, **kw: _fake_ext_pre())
        monkeypatch.setattr(spark, "measure_extended_needles",
                            lambda *a, **kw: _fake_ext_nd())
        ap = tmp_path / "appliance.json"
        ap.write_text(json.dumps(MOCK_APPLIANCE))
        out_dir = tmp_path / "run"
        row_path = tmp_path / "row.json"
        code = cli.main(["spark-run", "--base-url", srv.url, "--model", "mock-model",
                         "--metadata", str(ap), "--out-dir", str(out_dir),
                         "--served-context", "1048576", "--max-num-seqs", "4",
                         "--extended-depths", "--no-long-decode",
                         "--row", str(row_path)])
        assert code == 0, capsys.readouterr().err
        row = json.loads(row_path.read_text())
        # the bundle's own raw-file proof verifies (their result.json was not rewritten)
        assert row["raw"]["sha256sums"]["verified"] is True
        # the extension data lives in a separate labelled file, fingerprinted in the row
        ext_file = out_dir / "bitwidth-extended-depths.json"
        assert ext_file.is_file()
        assert row["raw"]["extended_depths_sha256"] == hashlib.sha256(ext_file.read_bytes()).hexdigest()
        # their result.json is byte-identical to what their run.py wrote (untouched)
        assert (out_dir / "result.json").read_text() == json.dumps(
            json.loads(FIXTURE.read_text()), indent=2) + "\n"
        # the row carries the merged extension depths and a consistent headline
        assert "524288" in row["measurements"]["prefill"]
        nd = row["measurements"]["needles"]
        assert "262144" in nd["depths"] and nd["depths"]["262144"]["extension"] is True
        assert spark.validate_row(row) == []
        assert "bitwidth_extended_depths" in row["comparability"]["flags"]
        # and the bundle stays re-ingestable: spark-ingest on the same dir must produce
        # the SAME row, not just exit 0 (R3-1: asserting only the exit code is exactly
        # the hole that let the extension rows silently drop on re-import).
        code = cli.main(["spark-ingest", str(out_dir), "--served-context", "1048576",
                         "--max-num-seqs", "4", "--channel", "community",
                         "--submitter", "someone", "--row", str(tmp_path / "row2.json")])
        assert code == 0, capsys.readouterr().err
        row2 = json.loads((tmp_path / "row2.json").read_text())
        assert row2["measurements"] == row["measurements"]
        assert row2["comparability"]["flags"] == row["comparability"]["flags"]
        assert row2["row_id"] == row["row_id"]
        assert "524288" in row2["measurements"]["prefill"]
        assert "bitwidth_extended_depths" in row2["comparability"]["flags"]


def test_ingest_refuses_tampered_extension_file(tmp_path):
    """R3-1: an extension file whose sha256 does not match SHA256SUMS is refused,
    not partially merged."""
    d = make_run_dir(tmp_path)
    ext = {"prefill": _fake_ext_pre(), "needles": _fake_ext_nd()}
    (d / "bitwidth-extended-depths.json").write_text(json.dumps(ext, indent=2) + "\n")
    spark.append_to_sums(d, "bitwidth-extended-depths.json")
    # tamper after the sums were written
    (d / "bitwidth-extended-depths.json").write_text(
        json.dumps({**ext, "note": "tampered"}, indent=2) + "\n")
    with pytest.raises(BenchFailure) as e:
        spark.ingest(d, served_context=1_048_576,
                     extended_json=d / "bitwidth-extended-depths.json")
    assert "not listed in" in str(e.value) or "refused" in str(e.value)


def test_ingest_refuses_extension_file_not_in_sums(tmp_path):
    """R3-1: an extension file with no SHA256SUMS entry at all is refused."""
    d = make_run_dir(tmp_path)
    ext = {"prefill": _fake_ext_pre(), "needles": _fake_ext_nd()}
    (d / "bitwidth-extended-depths.json").write_text(json.dumps(ext, indent=2) + "\n")
    with pytest.raises(BenchFailure) as e:
        spark.ingest(d, served_context=1_048_576,
                     extended_json=d / "bitwidth-extended-depths.json")
    assert "not listed in" in str(e.value)


def test_row_id_differs_with_and_without_extension_rows(tmp_path):
    """R3-1: a bundle with extension rows and one without can never collide."""
    d1 = make_run_dir(tmp_path / "a")
    d2 = make_run_dir(tmp_path / "b")
    ext = {"prefill": _fake_ext_pre(), "needles": _fake_ext_nd()}
    (d2 / "bitwidth-extended-depths.json").write_text(json.dumps(ext, indent=2) + "\n")
    spark.append_to_sums(d2, "bitwidth-extended-depths.json")
    row1 = spark.ingest(d1, served_context=1_048_576)
    row2 = spark.ingest(d2, served_context=1_048_576,
                        extended_json=d2 / "bitwidth-extended-depths.json")
    assert row1["row_id"] != row2["row_id"]


def test_append_to_sums_unwritable_is_clean_benchfailure(tmp_path):
    """R3-2: an unwritable SHA256SUMS must fail with a named BenchFailure, not a raw
    PermissionError traceback."""
    d = make_run_dir(tmp_path)
    (d / "bitwidth-extended-depths.json").write_text("{}\n")
    (d / "SHA256SUMS").chmod(0o444)
    try:
        with pytest.raises(BenchFailure) as e:
            spark.append_to_sums(d, "bitwidth-extended-depths.json")
        assert "SHA256SUMS" in str(e.value)
    finally:
        (d / "SHA256SUMS").chmod(0o644)


def test_append_to_sums_remeasure_replaces_stale_digest(tmp_path):
    """R3-3 (5090 F7 row): re-measuring the extension file must not strand the bundle.

    The operator re-runs only the extension lanes beside an existing bundle, so the
    Bitwidth file changes AFTER its sums line was written. Matching the existing line
    by path alone kept the OLD digest, and ingest()'s fail-closed check then refused
    the whole bundle ("sha256 … is not listed in SHA256SUMS") — the row was lost even
    though every number on disk was genuine. append_to_sums must re-list the path with
    the CURRENT digest, exactly once, and the bundle must re-ingest.
    """
    d = make_run_dir(tmp_path)
    ext = {"prefill": _fake_ext_pre(), "needles": _fake_ext_nd()}
    f = d / "bitwidth-extended-depths.json"
    f.write_text(json.dumps(ext, indent=2) + "\n")
    spark.append_to_sums(d, "bitwidth-extended-depths.json")
    row_a = spark.ingest(d, served_context=1_048_576, extended_json=f)
    assert row_a["raw"]["sha256sums"]["verified"] is True

    # re-measure: same path, different content (the 512K needles actually ran this time)
    ext2 = {"prefill": _fake_ext_pre(),
            "needles": {**_fake_ext_nd(),
                        "depths": {**_fake_ext_nd()["depths"],
                                   "524288": {"passed": 5, "total": 6, "wall_s": 118.4,
                                              "prompt_tokens_median": 545102}}}}
    f.write_text(json.dumps(ext2, indent=2) + "\n")
    spark.append_to_sums(d, "bitwidth-extended-depths.json")

    lines = [l for l in (d / "SHA256SUMS").read_text().splitlines()
             if l.strip().endswith("bitwidth-extended-depths.json")]
    assert len(lines) == 1, f"extension path listed {len(lines)} times: {lines}"
    assert lines[0].startswith(hashlib.sha256(f.read_bytes()).hexdigest())
    # the rest of the bundle's proof is intact and the whole bundle verifies
    assert spark.verify_sums(d)["verified"] is True
    row_b = spark.ingest(d, served_context=1_048_576, extended_json=f)
    assert row_b["raw"]["extended_depths_sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert row_b["raw"]["sha256sums"]["verified"] is True
    # the re-measured row is the one that lands, and it is a different row
    assert row_b["measurements"]["needles"]["depths"]["524288"]["status"] == "measured"
    assert row_b["measurements"]["needles"]["depths"]["524288"]["passed"] == 5
    assert row_a["row_id"] != row_b["row_id"]


def test_append_to_sums_idempotent_and_leaves_other_lines_alone(tmp_path):
    """R3-3: re-listing is scoped to the exact path — no duplicates, no collateral."""
    d = tmp_path / "run"
    d.mkdir(parents=True, exist_ok=True)
    # a sibling whose name merely ENDS WITH rel, and the same basename in a subdir,
    # must survive untouched — created BEFORE make_run_dir so they are in the sums
    (d / "x-bitwidth-extended-depths.json").write_text('{"keep": 1}\n')
    (d / "sub").mkdir()
    (d / "sub" / "bitwidth-extended-depths.json").write_text('{"keep": 2}\n')
    d = make_run_dir(tmp_path)
    f = d / "bitwidth-extended-depths.json"
    f.write_text("{}\n")
    spark.append_to_sums(d, "bitwidth-extended-depths.json")
    before = (d / "SHA256SUMS").read_text()
    spark.append_to_sums(d, "bitwidth-extended-depths.json")   # idempotent: no rewrite
    assert (d / "SHA256SUMS").read_text() == before
    assert len([l for l in before.splitlines()
                if l.strip().endswith("  bitwidth-extended-depths.json")]) == 1
    assert "  x-bitwidth-extended-depths.json" in before
    assert "  sub/bitwidth-extended-depths.json" in before
    assert spark.verify_sums(d)["verified"] is True


def test_append_to_sums_does_not_launder_a_tampered_harness_file(tmp_path):
    """R3-3 guard: only the Bitwidth-owned path is ever re-listed.

    Fixing the stale-digest case must not become a way to make a tampered bundle
    verify: their result.json is still refused when it does not match the sums.
    """
    d = make_run_dir(tmp_path)
    (d / "bitwidth-extended-depths.json").write_text("{}\n")
    spark.append_to_sums(d, "bitwidth-extended-depths.json")
    (d / "result.json").write_text(json.dumps({**base_doc(), "model": "not-what-ran"},
                                             indent=2) + "\n")
    assert spark.verify_sums(d)["verified"] is False
    assert "result.json: sha256 mismatch" in str(spark.verify_sums(d)["bad"])


def test_cli_main_catches_oserror_with_distinct_exit(tmp_path, capsys, monkeypatch):
    """R3-2: main() turns a raw OSError (e.g. PermissionError on SHA256SUMS) into a
    named message and a distinct exit code, with no traceback."""
    from bitwidth_bench import cli

    d = make_run_dir(tmp_path)
    (d / "SHA256SUMS").chmod(0o444)
    try:
        def _boom(*a, **kw):
            raise PermissionError(13, "Permission denied", str(d / "SHA256SUMS"))
        monkeypatch.setattr(spark, "ingest", _boom)
        code = cli.main(["spark-ingest", str(d), "--served-context", "1048576",
                         "--channel", "community", "--submitter", "someone"])
        err = capsys.readouterr().err
        assert code == 5
        assert "SHA256SUMS" in err and "Permission denied" in err
        assert "Traceback" not in err
    finally:
        (d / "SHA256SUMS").chmod(0o644)


def _fake_run_spark(kw: dict, tmp_path: Path) -> dict:
    """Create the run directory the way their run.py would, from the fixture."""
    out = Path(kw["out"])
    out.mkdir(parents=True, exist_ok=True)
    doc = json.loads(FIXTURE.read_text())
    (out / "result.json").write_text(json.dumps(doc, indent=2) + "\n")
    (out / "CARD.md").write_text("# mock · SparkModelBench\n\nsynthetic fixture, not a measurement\n")
    files = sorted(f for f in out.rglob("*") if f.is_file())
    (out / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out)}\n" for f in files))
    return {"result": out / "result.json", "exit": 0}


def test_recompute_needles_headline_matches_measured_depths():
    """N-B: the headline must equal the sum of the measured depths."""
    nd = {"passed": 12, "total": 12, "pass_rate": 1.0, "wall_s": 10.0,
          "depths": {"16384": {"passed": 6, "total": 6, "wall_s": 5.0},
                     "262144": {"passed": 0, "total": 6, "wall_s": 5.0},
                     "1048576": {"skip": "context limit"}}}
    out = spark.recompute_needles_headline(nd)
    assert out["passed"] == 6 and out["total"] == 12
    assert out["pass_rate"] == 0.5
    assert out["wall_s"] == 10.0


def test_validate_row_rejects_needles_headline_inconsistent_with_depths(tmp_path):
    """N-B: a row claiming 12/12 while the depths sum to 12/24 must be rejected."""
    d = make_run_dir(tmp_path)
    row = spark.ingest(d, served_context=1_048_576)
    nd = row["measurements"]["needles"]
    # break the headline so it no longer equals the sum of the measured depths
    nd["passed"] = 12
    nd["total"] = 12
    nd["pass_rate"] = 1.0
    errs = spark.validate_row(row)
    assert any("does not equal the sum of measured depths" in e for e in errs)
    # the schema documents the contract (headline must equal the sum of the measured
    # depths) so the two validators agree on what a valid row is
    schema = json.loads((Path(__file__).resolve().parent.parent / "schema" /
                         "leaderboard.v1.schema.json").read_text())
    nd_schema = schema["properties"]["measurements"]["properties"]["needles"]["properties"]
    assert "sum of passed over the measured depths" in nd_schema["passed"]["description"]
    assert "sum of total over the measured depths" in nd_schema["total"]["description"]


def test_verify_sums_rejects_outside_symlink_without_raising(tmp_path):
    """N-C: a symlink whose target escapes the run dir is rejected, never a traceback."""
    d = make_run_dir(tmp_path)
    outside = tmp_path / "secret_outside.txt"
    outside.write_text("top secret\n")
    (d / "link.txt").symlink_to(outside)
    res = spark.verify_sums(d)
    assert res["verified"] is False
    assert any("symlink or path escapes" in b for b in res["bad"])
    # and through the real command: spark-ingest exits 5 with a clean message,
    # no ValueError traceback escaping main()
    from bitwidth_bench import cli
    code = cli.main(["spark-ingest", str(d), "--served-context", "1048576",
                     "--submitter", "someone", "--row", str(tmp_path / "r.json")])
    assert code == 5


def test_cli_dry_run_prints_the_real_gate(tmp_path, capsys):
    """N-E: --dry-run must print recommended_context(), not the stale 262,144 floor."""
    from bitwidth_bench import cli

    ap = tmp_path / "appliance.json"
    ap.write_text(json.dumps(MOCK_APPLIANCE))
    code = cli.main(["spark-run", "--base-url", "http://127.0.0.1:9", "--model", "mock-model",
                     "--metadata", str(ap), "--out-dir", str(tmp_path / "never"),
                     "--served-context", "262144", "--dry-run"])
    assert code == 0
    err = capsys.readouterr().err
    assert "264192" in err
    assert "262144" not in err.split("minimum for a real run is ")[1].split(".")[0]


# ---------------------------------------------------------------- LC-4: long-context headline (v1.1)


def test_default_lanes_include_long_decode_and_filter_for_their_runpy():
    assert "long_decode" in spark.DEFAULT_LANES
    assert "long_decode" not in spark.spark_lanes_only(spark.DEFAULT_LANES)
    assert spark.spark_lanes_only(spark.DEFAULT_LANES) == spark.SPARK_DEFAULT_LANES


def test_headline_block_picks_largest_measured_depth_at_or_above_262k(tmp_path):
    row = spark.ingest(make_run_dir(tmp_path), served_context=1_048_576,
                       long_decode=_fake_long_decode())
    assert spark.validate_row(row) == []
    # fixture measures prefill+needles at 524288; long_decode also measured there
    assert row["headline_context"] == 524288
    assert row["decode_tok_s_at_headline"] == 22.0
    assert row["ttft_s_at_headline"] == 0.017  # cold prefill, not long_decode TTFT
    assert row["needle_pass_at_headline"] == 0.0
    assert "bitwidth_long_decode_lane" in row["comparability"]["flags"]


def test_headline_absent_when_nothing_measured_at_262k(tmp_path):
    doc = base_doc()
    doc["lanes"]["prefill"] = {d: r for d, r in doc["lanes"]["prefill"].items()
                               if int(d) < 262_144}
    nd = doc["lanes"]["needles"]
    nd["depths"] = {d: r for d, r in nd["depths"].items() if int(d) < 262_144}
    row = spark.ingest(make_run_dir(tmp_path, doc), served_context=1_048_576)
    assert row["headline_context"] is None
    errs = spark.validate_row(row)
    assert any("no headline" in e for e in errs)


def test_legacy_v1_row_validates_without_headline(tmp_path):
    row = spark.ingest(make_run_dir(tmp_path), served_context=1_048_576)
    row["schema"] = "bitwidth-lb.v1"
    for k in spark.HEADLINE_FIELDS:
        row.pop(k, None)
    assert spark.validate_row(row) == []


def test_sort_by_headline_is_decode_tok_s_descending():
    rows = [
        {"decode_tok_s_at_headline": 10.0, "headline_context": 262144},
        {"decode_tok_s_at_headline": None, "headline_context": 262144},
        {"decode_tok_s_at_headline": 40.0, "headline_context": 524288},
    ]
    ordered = spark.sort_by_headline(rows)
    assert [r["decode_tok_s_at_headline"] for r in ordered] == [40.0, 10.0, None]


def test_schema_v1_1_requires_headline_fields():
    schema = json.loads((Path(__file__).resolve().parent.parent / "schema" /
                         "leaderboard.v1.schema.json").read_text())
    assert "bitwidth-lb.v1.1" in schema["properties"]["schema"]["enum"]
    for k in spark.HEADLINE_FIELDS:
        assert k in schema["properties"]
    then = schema["allOf"][1]["then"]
    assert then["required"] == list(spark.HEADLINE_FIELDS)
    assert then["properties"]["headline_context"]["minimum"] == 262144
    desc = schema["properties"]["decode_tok_s_at_headline"]["description"]
    assert "SORT" in desc and "headline" in desc.lower()


def test_render_report_leads_with_long_context_table(tmp_path):
    row = spark.ingest(make_run_dir(tmp_path), served_context=1_048_576,
                       long_decode=_fake_long_decode())
    text = spark.render_report(row)
    assert text.startswith("# Long-context headline")
    assert "## Long context" in text
    assert "| depth | TTFT (s) | prefill tok/s | decode tok/s | needle pass |" in text
    long_at = text.index("## Long context")
    short_at = text.index("## Secondary: short context")
    assert long_at < short_at
    assert "← headline" in text
    assert "524288" in text or "512K" in text
    # short-prompt decode must not appear before the long-context table
    assert text.index("### Decode (short prompts)") > short_at
    assert "must not lead" in text.lower() or "secondary" in text[short_at:short_at + 400].lower()


def test_cli_spark_run_defaults_long_decode_and_extended(tmp_path, capsys, monkeypatch):
    from bitwidth_bench import cli

    called = {"lanes": None, "ld": False, "ext": False}

    def fake_run(**kw):
        called["lanes"] = kw["lanes"]
        return _fake_run_spark(kw, tmp_path)

    monkeypatch.setattr(spark, "run_spark", fake_run)
    monkeypatch.setattr(spark, "run_long_decode",
                        lambda *a, **kw: called.__setitem__("ld", True) or _fake_long_decode())
    monkeypatch.setattr(spark, "measure_extended_prefill",
                        lambda *a, **kw: called.__setitem__("ext", True) or _fake_ext_pre())
    monkeypatch.setattr(spark, "measure_extended_needles",
                        lambda *a, **kw: _fake_ext_nd())
    ap = tmp_path / "appliance.json"
    ap.write_text(json.dumps(MOCK_APPLIANCE))
    row_path = tmp_path / "row.json"
    with MockEndpoint() as srv:
        code = cli.main(["spark-run", "--base-url", srv.url, "--model", "mock-model",
                         "--metadata", str(ap), "--out-dir", str(tmp_path / "run"),
                         "--served-context", "1048576", "--max-num-seqs", "4",
                         "--row", str(row_path)])
    assert code == 0, capsys.readouterr().err
    assert "long_decode" not in called["lanes"]
    assert called["ld"] is True and called["ext"] is True
    row = json.loads(row_path.read_text())
    assert row["schema"] == "bitwidth-lb.v1.1"
    assert row["headline_context"] == 524288
    assert row["decode_tok_s_at_headline"] == 22.0
    report = (tmp_path / "REPORT.md").read_text()
    assert report.startswith("# Long-context headline")
    assert "## Long context" in report
    assert "## Secondary: short context" in report
    assert spark.validate_row(row) == []


def test_cli_spark_run_opt_out_flags(tmp_path, capsys, monkeypatch):
    from bitwidth_bench import cli

    called = {"ld": False, "ext": False}
    monkeypatch.setattr(spark, "run_spark", lambda **kw: _fake_run_spark(kw, tmp_path))
    monkeypatch.setattr(spark, "run_long_decode",
                        lambda *a, **kw: called.__setitem__("ld", True) or _fake_long_decode())
    monkeypatch.setattr(spark, "measure_extended_prefill",
                        lambda *a, **kw: called.__setitem__("ext", True) or _fake_ext_pre())
    monkeypatch.setattr(spark, "measure_extended_needles",
                        lambda *a, **kw: _fake_ext_nd())
    ap = tmp_path / "appliance.json"
    ap.write_text(json.dumps(MOCK_APPLIANCE))
    with MockEndpoint() as srv:
        code = cli.main(["spark-run", "--base-url", srv.url, "--model", "mock-model",
                         "--metadata", str(ap), "--out-dir", str(tmp_path / "run"),
                         "--served-context", "1048576", "--no-long-decode",
                         "--no-extended-depths", "--row", str(tmp_path / "row.json")])
    assert code == 0, capsys.readouterr().err
    assert called["ld"] is False and called["ext"] is False


def test_cli_dry_run_plan_includes_long_decode_not_forwarded(tmp_path, capsys):
    from bitwidth_bench import cli

    ap = tmp_path / "appliance.json"
    ap.write_text(json.dumps(MOCK_APPLIANCE))
    code = cli.main(["spark-run", "--base-url", "http://127.0.0.1:9", "--model", "mock-model",
                     "--metadata", str(ap), "--out-dir", str(tmp_path / "never"), "--dry-run"])
    assert code == 0
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert "long_decode" in doc["plan"]["lanes"]
    assert doc["long_decode"] is True and doc["extended_depths"] is True
    assert "long_decode" not in doc["would_run"]
    assert "long_decode=on" in captured.err


def test_cli_ingest_writes_report_md(tmp_path, capsys):
    from bitwidth_bench import cli

    d = make_run_dir(tmp_path)
    row_path = tmp_path / "out" / "row.json"
    row_path.parent.mkdir()
    code = cli.main(["spark-ingest", str(d), "--served-context", "1048576",
                     "--channel", "community", "--submitter", "someone",
                     "--row", str(row_path)])
    assert code == 0, capsys.readouterr().err
    report = (row_path.parent / "REPORT.md").read_text()
    assert "## Long context" in report
    assert "← headline" in report
