"""bitwidth-bench command line.

  bitwidth-bench run --suite bitwidth-suite-v0 --out result.json
  bitwidth-bench run --suite bitwidth-suite-v1 --out result.json   (adds 1/2/4/8/10 concurrent streams)
  bitwidth-bench serve-bench --base-url http://127.0.0.1:8000 --served-model NAME --runtime vLLM --out lab.json
  bitwidth-bench submit result.json        (token from env BITWIDTH_BENCH_TOKEN)

  bitwidth-bench spark-run --base-url http://127.0.0.1:8000 --model NAME --metadata appliance.json \
      --served-context 264192 --out-dir runs/x --row row.json      (SparkModelBench, suite-v2;
                                                                   long_decode + 512K/1M depths on by default)
  bitwidth-bench spark-ingest runs/x --served-context 264192 --row row.json   (our run or an outside submission)
  bitwidth-bench lb-validate row.json      (check a leaderboard row against the schema rules)
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from . import __version__
from . import ms_client
from . import spark
from .core import (
    USER_AGENT, BenchFailure, PowerSampler, ServerProcess, build_record, concurrency_block, download_model,
    find_llama_bench, find_llama_server, host_facts, is_pinned, load_suite, nvidia_info, parse_llama_json,
    run_llama_bench, server_argv, server_build, suite_commands, suite_model, verify_model,
)
from .redact import Redactor

DEFAULT_API = "https://bitwidth.ai/backend"
DEFAULT_MODEL_DIR = Path(os.environ.get("BITWIDTH_BENCH_MODELS", Path.home() / ".cache" / "bitwidth-bench" / "models"))


def _err(msg: str) -> None:
    print(f"bitwidth-bench: {msg}", file=sys.stderr)


def _progress(label: str, total: int):
    last = [0.0]

    def tick(done: int) -> None:
        now = time.time()
        if now - last[0] > 2 or done >= total:
            last[0] = now
            print(f"  {label}: {done * 100 // max(1, total)}%", file=sys.stderr)

    return tick


def _unified_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    return None


def parse_streams(raw: str | None, conc: dict[str, Any]) -> list[int]:
    allowed = list(conc.get("levels") or ms_client.LEVELS)
    if not raw:
        return allowed
    try:
        levels = sorted({int(x) for x in str(raw).split(",") if x.strip()})
    except ValueError:
        raise BenchFailure("--streams takes a comma list such as 1,2,4,8,10", 2)
    bad = [n for n in levels if n not in allowed]
    if bad or not levels:
        raise BenchFailure("--streams must be a subset of " + ",".join(map(str, allowed)), 2)
    if 1 not in levels:
        raise BenchFailure("--streams must include 1", 2)
    return levels


def _measure_kwargs(conc: dict[str, Any], levels: list[int]) -> dict[str, Any]:
    return dict(levels=levels, prompt_tokens=int(conc["prompt_tokens"]), gen_tokens=int(conc["gen_tokens"]),
                rounds=int(conc["rounds"]), ttft_min_samples=int(conc["ttft_min_samples"]),
                warmup=[n for n in conc.get("warmup") or [] if n <= max(levels)],
                temperature=conc.get("temperature", 0), seed=int(conc.get("seed", 1)),
                idle_s=float(conc.get("idle_s", 2)), round_timeout_s=float(conc.get("round_timeout_s", 600)))


# Request shapes for the multi-stream test. "suite" is the official bitwidth-suite-v1 shape from the
# manifest (512-token prompts, 256 generated tokens). "sparkrun" is an optional, non-default shape that
# matches the sparkrun / llama-benchy example (pp 2048, tg 128). Its results are labeled non-suite.
SHAPES: dict[str, dict[str, int] | None] = {"suite": None, "sparkrun": {"prompt_tokens": 2048, "gen_tokens": 128}}
# 2048 prompt + 128 generated tokens do not fit the suite's 1024-token slot, so the sparkrun shape
# raises the per-slot context limit of the llama-server the runner starts.
SPARKRUN_KV_PER_SLOT = 2560
NON_SUITE_KIND = "non-suite"
NON_SUITE_NOTE = ("Non-suite multi-stream run: 2048-token prompts and 128 generated tokens, "
                  "not the bitwidth-suite-v1 shape (512 and 256). Not an official suite-v1 result.")


def apply_shape(conc: dict[str, Any], shape: str | None) -> tuple[dict[str, Any], bool]:
    alt = SHAPES.get(shape or "suite")
    if alt is None:
        return conc, False
    return {**conc, **alt}, True


def server_argv_for_shape(argv: list[str], alt: bool) -> list[str]:
    argv = list(argv)
    if alt and "--kv-unified-per-slot" in argv:
        i = argv.index("--kv-unified-per-slot")
        if i + 1 < len(argv):
            argv[i + 1] = str(max(int(argv[i + 1]), SPARKRUN_KV_PER_SLOT))
    return argv


def check_dump_shape(dump: dict[str, Any], conc: dict[str, Any], shape: str | None) -> None:
    if (shape or "suite") == "suite":
        return  # the record is labeled from the shape that was actually measured
    sh = dump.get("shape") or {}
    for k in ("prompt_tokens", "gen_tokens"):
        if sh.get(k) is not None and int(sh[k]) != int(conc[k]):
            raise BenchFailure(f"the --from-raw-http file was measured with {k}={sh[k]}, but this run asks for {conc[k]}; "
                               "pass the matching --shape", 2)


def shape_differs(block: dict[str, Any] | None, manifest: dict[str, Any] | None) -> bool:
    if not block or not manifest:
        return False
    sh = block.get("shape") or {}
    return any(sh.get(k) is not None and int(sh[k]) != int(manifest[k]) for k in ("prompt_tokens", "gen_tokens"))


def mark_non_suite(rec: dict[str, Any]) -> None:
    c = rec.setdefault("community", {})
    c["kind"] = NON_SUITE_KIND
    c["description"] = (NON_SUITE_NOTE + " " + c["description"]) if c.get("description") else NON_SUITE_NOTE


def _log(msg: str) -> None:
    print("  " + msg, file=sys.stderr)


def cmd_run(a: argparse.Namespace) -> int:
    suite = load_suite(a.suite)
    conc = suite.get("concurrency") if not a.skip_streams else None
    if getattr(a, "shape", "suite") != "suite" and not conc:
        raise BenchFailure("--shape sparkrun needs a suite with multi-stream tests (bitwidth-suite-v1) and no --skip-streams", 2)
    conc, alt_shape = apply_shape(conc, getattr(a, "shape", "suite")) if conc else (None, False)
    levels = parse_streams(a.streams, conc) if conc else []
    if a.from_raw_http and not conc:
        raise BenchFailure("--from-raw-http needs a suite with multi-stream tests (bitwidth-suite-v1) and no --skip-streams", 2)
    if a.from_raw and conc and not a.from_raw_http:
        raise BenchFailure("--from-raw with a multi-stream suite also needs --from-raw-http (or pass --skip-streams)", 2)
    keys = [m["key"] for m in suite["models"]] if a.model == "all" else [a.model]
    model_dir = Path(a.model_dir).expanduser()
    redactor = Redactor(paths=[str(model_dir), str(Path.cwd())])
    from_raw = a.from_raw or []
    if from_raw and len(keys) != 1:
        raise BenchFailure("--from-raw needs a single --model <manifest model id>", 2)

    gpu = nvidia_info(a.gpu_index) if not a.no_gpu_query else None
    if gpu and gpu.get("vram_total_mib") is None and "GB10" in (gpu.get("gpu") or ""):
        gpu["unified_gb"] = _unified_gb()
    host = host_facts()
    exe = None if from_raw else find_llama_bench(a.llama_bench)
    srv_exe = find_llama_server(a.llama_server) if (conc and not from_raw) else None

    # Live --dry-run: check the suite, the manifest and every model's size and
    # sha256, then print the llama-bench command lines and stop. llama-bench is
    # never executed (no model is loaded onto the GPU), nothing is downloaded,
    # written or sent. --from-raw --dry-run still builds and prints the JSON.
    plan_only = bool(a.dry_run and not from_raw)
    plan: list[tuple[str, list[str]]] = []
    results = []
    notes: list[str] = []
    for key in keys:
        model = suite_model(suite, key)
        started = time.time()
        power = memory = None
        if from_raw:
            raw_runs = [parse_llama_json(Path(p).read_text()) for p in from_raw]
        else:
            path = model_dir / model["file"]
            if not path.exists():
                if plan_only:
                    raise BenchFailure(f"{model['file']} not in {model_dir.name}/; --dry-run never downloads. "
                                       "Run without --dry-run and with --download to fetch it.", 3)
                if not a.download:
                    raise BenchFailure(f"{model['file']} not in {model_dir.name}/; pass --download to fetch it from Hugging Face "
                                       f"({model['size_bytes'] / 1e9:.1f} GB)", 3)
                print(f"downloading {model['file']} from Hugging Face (commit-pinned)...", file=sys.stderr)
                download_model(model, model_dir, progress=_progress("download", model["size_bytes"]))
            print(f"verifying sha256 of {model['file']}...", file=sys.stderr)
            verify_model(path, model, progress=_progress("sha256", model["size_bytes"]))
            if plan_only:
                plan.extend((key, argv) for argv in suite_commands(suite, model["file"]))
                if conc:
                    plan.append((key, ["llama-server", *server_argv_for_shape(server_argv(suite, model["file"]), alt_shape)[1:],
                                       "--host", "127.0.0.1", "--port", "<free>"]))
                continue
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(a.gpu_index)  # v0 is single GPU
            sampler = PowerSampler(a.gpu_index).start()
            raw_runs = []
            try:
                for argv in suite_commands(suite, model["file"]):
                    print("running: " + " ".join(argv), file=sys.stderr)
                    raw_runs.append(run_llama_bench(exe, argv, model_dir, env, a.timeout))
            finally:
                sampler.stop()
            power, memory = sampler.summary((gpu or {}).get("power_limit_w"), (gpu or {}).get("vram_total_mib"))
        concurrency = http_load = None
        if conc:
            srv_argv = server_argv_for_shape(server_argv(suite, model["file"]), alt_shape)
            if from_raw:
                dump = json.loads(Path(a.from_raw_http).read_text())
                check_dump_shape(dump, conc, getattr(a, "shape", "suite"))
                srv = dump.get("server") or {}
            else:
                srv = server_build(srv_exe)
                proc = ServerProcess(srv_exe, srv_argv, model_dir, env).start()
                sampler = PowerSampler(a.gpu_index).start()
                try:
                    print("starting llama-server (" + str(max(levels)) + " slots, loopback only)...", file=sys.stderr)
                    ep = ms_client.Endpoint(f"http://127.0.0.1:{proc.port}")
                    try:
                        ms_client.wait_healthy(ep, a.server_timeout, proc.alive)
                    except BenchFailure as e:
                        raise BenchFailure(f"{e} {proc.tail()}".strip(), e.code)
                    dump = ms_client.measure(ep, model=None, power=sampler, log=_log, **_measure_kwargs(conc, levels))
                finally:
                    sampler.stop()
                    proc.stop()
                dump["server"] = srv
                if a.save_http:
                    Path(a.save_http).write_text(json.dumps(dump) + "\n")
            summary = ms_client.summarize(dump)
            pin = suite["llama_cpp_pin"]["commit"]
            server_info = {"name": "llama-server", "build_commit": srv.get("build_commit"), "build_number": srv.get("build_number"),
                           "pinned": is_pinned(srv.get("build_commit"), pin),
                           "command": " ".join(srv_argv)}
            if not server_info["pinned"]:
                notes.append(f"llama-server build {srv.get('build_commit')} is not the suite pin {suite['llama_cpp_pin']['tag']}.")
            concurrency = concurrency_block(summary, method="openai-completions-stream", server=server_info)
            if levels != list(conc.get("levels") or []):
                concurrency["partial"] = True
            http_load = ms_client.raw_for_record(dump)
        built = build_record(
            suite=suite, model=model, raw_runs=raw_runs, gpu=gpu, host=host, power=power, memory=memory,
            started=started, finished=time.time(), description=redactor.text(a.description) if a.description else None,
            redactor=redactor, concurrency=concurrency, http_load=http_load,
        )
        if gpu and gpu.get("unified_gb"):
            built["record"]["hardware"]["vram_or_unified_gb"] = gpu["unified_gb"]
        if a.skip_streams and suite.get("compatible_with"):
            # Same llama-bench tests as the compatible suite: say so instead of claiming v1.
            built["record"]["community"]["suite_version"] = suite["compatible_with"][0]
        if alt_shape or shape_differs(concurrency, suite.get("concurrency")):
            mark_non_suite(built["record"])
            notes.append(NON_SUITE_NOTE)
        results.append(built["record"])
        notes.extend(built["notes"])

    if plan_only:
        print(f"dry run: suite {suite['suite_version']} and manifest checked; "
              f"{len(keys)} model{'s' if len(keys) != 1 else ''} verified (size and sha256).")
        print("llama-bench was not executed: no model was loaded, and nothing was downloaded, written or sent.")
        if conc:
            c = conc
            if alt_shape:
                print("non-suite shape: sparkrun-style (2048-token prompts, 128 generated tokens). " + NON_SUITE_NOTE)
            print(f"multi-stream plan: streams {','.join(map(str, levels))}, {c['rounds']} rounds each, "
                  f"{c['prompt_tokens']}-token prompts, {c['gen_tokens']} generated tokens (ignore_eos, temperature 0), "
                  f"TTFT topped up to {c['ttft_min_samples']} samples; llama-server was not started.")
        print(f"would run {len(plan)} command{'s' if len(plan) != 1 else ''} in the model directory, with CUDA_VISIBLE_DEVICES={a.gpu_index}:")
        for key, argv in plan:
            print(f"  [{key}] " + shlex.join([exe, *argv[1:]]))
        return 0

    sv = results[0]["community"]["suite_version"] if results else suite["suite_version"]
    doc: dict[str, Any] = {"bitwidth_bench": __version__, "suite_version": sv, "results": results}
    text = json.dumps(doc, indent=2)
    for n in sorted(set(notes)):
        _err("note: " + n)
    if a.dry_run or not a.out:
        print(text)
    if a.out and not a.dry_run:
        Path(a.out).write_text(text + "\n")
        if alt_shape:
            print(f"wrote {a.out} ({len(results)} result{'s' if len(results) != 1 else ''}). Non-suite (sparkrun-style shape): "
                  "it cannot be submitted as a suite result.", file=sys.stderr)
        else:
            print(f"wrote {a.out} ({len(results)} result{'s' if len(results) != 1 else ''}). Review it, then: bitwidth-bench submit {a.out}",
                  file=sys.stderr)
    return 0


def cmd_serve_bench(a: argparse.Namespace) -> int:
    """Multi-stream test against any OpenAI-compatible server. Writes a Lab packet (not a suite result)."""
    suite = load_suite(a.suite)
    conc = suite.get("concurrency")
    if not conc:
        raise BenchFailure(f"{a.suite} has no multi-stream tests; use bitwidth-suite-v1", 2)
    conc, alt_shape = apply_shape(conc, getattr(a, "shape", "suite"))
    levels = parse_streams(a.streams, conc)
    ep = ms_client.Endpoint(a.base_url, allow_remote=a.allow_remote)
    redactor = Redactor(paths=[str(Path.cwd())])
    kw = _measure_kwargs(conc, levels)
    if a.dry_run:
        print(f"dry run: would send {kw['rounds']} rounds at streams {','.join(map(str, levels))} to the server "
              f"({kw['prompt_tokens']}-token prompts, {kw['gen_tokens']} generated tokens"
              + (", sparkrun-style non-suite shape" if alt_shape else "") + "). Nothing was sent.")
        return 0
    if a.from_raw_http:
        dump = json.loads(Path(a.from_raw_http).read_text())
        check_dump_shape(dump, conc, getattr(a, "shape", "suite"))
    else:
        ms_client.wait_healthy(ep, 30)
        local = ep.host in ("127.0.0.1", "localhost", "::1")
        sampler = PowerSampler(a.gpu_index).start() if local and not a.no_gpu_query else None
        started = time.time()
        try:
            dump = ms_client.measure(ep, model=a.served_model, power=sampler, log=_log, **kw)
        finally:
            if sampler:
                sampler.stop()
        dump["started"], dump["finished"] = started, time.time()
        if a.save_http:
            Path(a.save_http).write_text(json.dumps(dump) + "\n")
    gpu = nvidia_info(a.gpu_index) if not a.no_gpu_query and ep.host in ("127.0.0.1", "localhost", "::1") else None
    summary = ms_client.summarize(dump)
    conc_block = concurrency_block(summary, method="openai-completions-stream",
                                   server={"name": a.runtime, "version": a.runtime_version, "pinned": False})
    if levels != list(conc.get("levels") or []):
        conc_block["partial"] = True
    iso = lambda t: None if t is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))
    rec = {
        "schema": "benchlab.v1", "status": "complete",
        "model": {"label": a.model_label or a.served_model, "repo": a.model_repo, "quant": a.quant},
        "hardware": {"gpu": (gpu or {}).get("gpu"), "gpu_count": a.gpu_count, "driver": (gpu or {}).get("driver"),
                     "cuda": (gpu or {}).get("cuda"), "power_limit_w": (gpu or {}).get("power_limit_w")},
        "engine": {"name": a.runtime, "version": a.runtime_version},
        "concurrency": conc_block,
        "timing": {"started_at": iso(dump.get("started")), "finished_at": iso(dump.get("finished"))},
        "community": {"suite_version": suite["suite_version"], "runner_version": __version__, "kind": "serve-bench",
                      "model_key": None, "description": redactor.text(a.description) if a.description else None},
        "raw": {"http_load": ms_client.raw_for_record(dump)},
    }
    if alt_shape and not rec["community"].get("description"):
        rec["community"]["description"] = NON_SUITE_NOTE
    clean = redactor.deep(rec)
    text = json.dumps(clean, indent=2)
    if a.out:
        Path(a.out).write_text(text + "\n")
        print(f"wrote {a.out}. This is a Bitwidth Labs packet (import_lab_result.py), not a suite result for submit.", file=sys.stderr)
    else:
        print(text)
    return 0


# ---------------------------------------------------------------- SparkModelBench (suite-v2)


def _read_served_context(a: argparse.Namespace) -> int | None:
    if getattr(a, "served_context", None):
        return int(a.served_context)
    if getattr(a, "metadata", None):
        try:
            v = json.loads(Path(a.metadata).read_text()).get("context_limit")
            return int(v) if isinstance(v, int) else None
        except (OSError, ValueError):
            return None
    return None


def _emit_row(row: dict[str, Any], a: argparse.Namespace) -> None:
    """Write the leaderboard row and the Bitwidth REPORT.md (long-context first)."""
    from . import spark
    text = json.dumps(row, indent=2)
    report = spark.render_report(row)
    report_path = getattr(a, "report", None)
    if a.row:
        Path(a.row).write_text(text + "\n")
        Path(report_path or Path(a.row).with_name("REPORT.md")).write_text(report)
    else:
        print(text)
        if report_path:
            Path(report_path).write_text(report)


def cmd_spark_run(a: argparse.Namespace) -> int:
    """Run the pinned SparkModelBench harness against an endpoint, then ingest to a row."""
    from . import spark

    pin = spark.check_pin(a.vendor, require_clean=not a.dry_run)
    prot = spark.protocol(a.vendor)
    # Their run.py never sees long_decode. DEFAULT_LANES includes it for the *plan*,
    # but the subprocess only gets SparkModelBench lanes.
    lanes = spark.spark_lanes_only(
        tuple(a.lanes.split(",")) if a.lanes else spark.DEFAULT_LANES)
    for lane in lanes:
        if lane not in spark.LANES:
            raise BenchFailure(f"unknown lane {lane!r}; choose from {', '.join(spark.LANES)}", 2)
    want_ld = bool(a.long_decode)
    want_ext = bool(getattr(a, "extended_depths", True))
    served = _read_served_context(a)
    plan_lanes = lanes + (("long_decode",) if want_ld else ())
    plan = spark.build_plan(served, lanes=plan_lanes, prot=prot)
    if not a.metadata or not Path(a.metadata).is_file():
        raise BenchFailure("--metadata is required: it is the appliance.json SparkModelBench records "
                           "(hardware, engine, image digest, context limit, scheduler)", 2)
    if a.dry_run:
        print(json.dumps({"harness": pin, "plan": plan,
                          "would_run": spark.spark_argv(a.base_url, a.model, Path(a.metadata),
                                                        Path(a.out_dir), lanes=lanes,
                                                        comparison_id=a.comparison_id, effort=a.effort,
                                                        portable=a.portable, trial=a.trial, vendor=a.vendor),
                          "long_decode": want_ld, "extended_depths": want_ext},
                         indent=2))
        print(f"\ndry run: nothing was sent and no directory was created. Served context {served}; "
              f"minimum for a real run is {spark.recommended_context(prot)}. "
              f"long_decode={'on' if want_ld else 'off'}; extended_depths={'on' if want_ext else 'off'}.",
              file=sys.stderr)
        return 0
    spark.enforce_context_rule(served, dry_run=False, prot=prot)
    res = spark.run_spark(base_url=a.base_url, model=a.model, metadata=Path(a.metadata), out=Path(a.out_dir),
                          lanes=lanes, comparison_id=a.comparison_id, effort=a.effort, portable=a.portable,
                          trial=a.trial, timeout=a.timeout, vendor=a.vendor, log=_log)
    if res["result"] is None:
        _err(f"the harness produced no result.json (exit {res['exit']}); see {a.out_dir}")
        return res["exit"] or 5
    long_decode = None
    if want_ld:
        _log("bitwidth long_decode lane (ours, not SparkModelBench)...")
        long_decode = spark.run_long_decode(a.base_url, a.model, served, allow_remote=a.allow_remote,
                                            rounds=a.long_decode_rounds, log=_log)
    extended = None
    if want_ext:
        _log("bitwidth extended depths (512K/1M prefill + needles, ours, not in their protocol)...")
        ext_pre = spark.measure_extended_prefill(a.base_url, a.model, served, log=_log)
        ext_nd = spark.measure_extended_needles(a.base_url, a.model, served, log=_log)
        # The measured extension depths go into a separate, clearly-labelled Bitwidth
        # file. Their result.json is kept exactly as their run.py wrote it, so the
        # bundle's SHA256SUMS still proves the raw files and the bundle stays
        # re-ingestable. ingest() merges the extension data into the row in memory.
        ext = {"prefill": ext_pre, "needles": ext_nd,
               "note": "Bitwidth extension depths measured with the pinned harness's own "
                       "bench functions; not part of the SparkModelBench protocol."}
        (Path(a.out_dir) / "bitwidth-extended-depths.json").write_text(json.dumps(ext, indent=2) + "\n")
        # Keep the bundle's SHA256SUMS proof complete: list the new Bitwidth file so
        # the bundle still verifies and stays re-ingestable. result.json is untouched.
        spark.append_to_sums(Path(a.out_dir), "bitwidth-extended-depths.json")
        extended = ext
        _log(f"extended depths written to bitwidth-extended-depths.json: "
             f"prefill {list(ext_pre)}, needles {list((ext_nd.get('depths') or {}))}")
    row = spark.ingest(Path(a.out_dir), served_context=served, max_num_seqs=a.max_num_seqs,
                       long_decode=long_decode, plan=plan, notes=a.description,
                       submitter={"name": "bitwidth-lab", "kind": "lab"}, channel="lab",
                       extended=extended)
    errs = spark.validate_row(row)
    _emit_row(row, a)
    for e in errs:
        _err("row invalid: " + e)
    # N-A: the flagship lab path must gate on the bundle's own SHA256SUMS proof, the
    # same way cmd_spark_ingest does. A row whose raw-file proof says "tampered"
    # must not publish with exit 0.
    if not a.allow_unverified_sums and not (row["raw"]["sha256sums"] or {}).get("verified"):
        _err("SHA256SUMS did not verify: " + str((row["raw"]["sha256sums"] or {}).get("reason")))
        return 5
    _log(f"harness exit {res['exit']}; row {'valid' if not errs else f'has {len(errs)} problem(s)'}")
    return 0 if not errs else 5


def cmd_spark_ingest(a: argparse.Namespace) -> int:
    """Ingest a SparkModelBench run directory (ours, or an outside submission) into a row."""
    from . import spark

    spark.check_pin(a.vendor, require_clean=True)  # refuse to label a row when our pin is not the clean, checked-out one
    if a.channel != "lab" and not a.submitter:
        raise BenchFailure(f"--submitter is required for channel {a.channel!r}: every outside row must name who "
                           "stands behind it", 2)
    served = _read_served_context(a)
    plan = spark.build_plan(served, prot=spark.protocol(a.vendor))
    submitter = None
    if a.submitter:
        submitter = {"name": a.submitter, "kind": "community", "contact": a.submitter_contact,
                     "source_url": a.submitter_url}
    long_decode = None
    if a.long_decode_json:
        long_decode = json.loads(Path(a.long_decode_json).read_text())
    # R3-1: a bundle that carries bitwidth-extended-depths.json beside result.json must
    # re-import with the same measurements and flags as spark-run produced. The default
    # is the file in the bundle dir (the retention note already promises it is there);
    # --extended-depths-json overrides it. ingest() verifies its sha256 against
    # SHA256SUMS before merging, so a tampered file is refused, not partially merged.
    extended_json = getattr(a, "extended_depths_json", None)
    if extended_json is None and (Path(a.dir) / "bitwidth-extended-depths.json").is_file():
        extended_json = str(Path(a.dir) / "bitwidth-extended-depths.json")
    row = spark.ingest(Path(a.dir), served_context=served, max_num_seqs=a.max_num_seqs,
                       submitter=submitter, channel=a.channel, long_decode=long_decode, plan=plan,
                       notes=a.description, extended_json=extended_json)
    errs = spark.validate_row(row)
    _emit_row(row, a)
    for e in errs:
        _err("row invalid: " + e)
    if not a.allow_unverified_sums and not (row["raw"]["sha256sums"] or {}).get("verified"):
        _err("SHA256SUMS did not verify: " + str((row["raw"]["sha256sums"] or {}).get("reason")))
        return 5
    return 0 if not errs else 5


def cmd_lb_validate(a: argparse.Namespace) -> int:
    """Validate one or more leaderboard rows (a row, or a file with {"results": [...]})."""
    from . import spark

    doc = json.loads(Path(a.file).read_text() if a.file != "-" else sys.stdin.read())
    rows = doc["results"] if isinstance(doc, dict) and isinstance(doc.get("results"), list) else \
        (doc if isinstance(doc, list) else [doc])
    bad = 0
    for i, row in enumerate(rows):
        errs = spark.validate_row(row)
        rid = (row or {}).get("row_id", f"#{i}")
        if errs:
            bad += 1
            print(f"{rid}: INVALID")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"{rid}: ok ({row.get('kind')}, {row.get('suite_version')}, "
                  f"{(row.get('provenance') or {}).get('channel')})")
    if bad:
        _err(f"{bad} of {len(rows)} row(s) would be refused by the leaderboard")
    return 1 if bad else 0


def load_results(path: str) -> list[dict[str, Any]]:
    text = sys.stdin.read() if path == "-" else Path(path).read_text()
    doc = json.loads(text)
    if isinstance(doc, dict) and isinstance(doc.get("results"), list):
        return doc["results"]
    if isinstance(doc, dict) and doc.get("schema") == "benchlab.v1":
        return [doc]
    raise BenchFailure("not a bitwidth-bench result file", 2)


_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
DEFAULT_HOST = "bitwidth.ai"


def check_api_url(api: str) -> str:
    """https only (http allowed for localhost); warn on a non-default host."""
    u = urllib.parse.urlsplit(api)
    host = (u.hostname or "").lower()
    if not host:
        raise BenchFailure(f"--api must be a full URL, got {api!r}", 2)
    if u.username or u.password:
        raise BenchFailure("--api must not contain credentials", 2)
    if u.scheme != "https" and not (u.scheme == "http" and host in _LOCAL_HOSTS):
        raise BenchFailure("--api must use https (plain http is allowed only for localhost)", 2)
    if host != DEFAULT_HOST and host not in _LOCAL_HOSTS:
        _err(f"warning: submitting to {host}, not {DEFAULT_HOST}. Your token will be sent there.")
    return api.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow redirects: the Authorization header must not be replayed elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        raise BenchFailure(f"refusing to follow HTTP {code} redirect; check --api", 3)


def _default_opener():
    return urllib.request.build_opener(_NoRedirect).open


def post_json(url: str, token: str, body: dict[str, Any], opener=None) -> tuple[int, dict[str, Any]]:
    opener = opener or _default_opener()
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST", headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + token, "User-Agent": USER_AGENT,
    })
    try:
        with opener(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read() or b"{}")
        except ValueError:
            payload = {"error": "http_%d" % e.code}
        return e.code, payload


def cmd_submit(a: argparse.Namespace) -> int:
    results = load_results(a.file)
    url = check_api_url(a.api) + "/bench/submit"
    if a.dry_run:
        print(json.dumps({"would_post_to": url, "results": results}, indent=2))
        return 0
    token = os.environ.get("BITWIDTH_BENCH_TOKEN", "").strip()
    if not token:
        raise BenchFailure("set BITWIDTH_BENCH_TOKEN (create one on your bitwidth.ai account page)", 2)
    for rec in results:
        # A bitwidth-lb.v1 row is not a llama.cpp suite record: the leaderboard API has no
        # v2 endpoint yet, so refuse rather than post a row the site would reject or mislabel.
        if rec.get("schema") in spark.ROW_SCHEMAS:
            raise BenchFailure("this is a bitwidth-lb.v1 / v1.1 leaderboard row (spark-run / spark-ingest). It is not "
                               "submitted by this runner: hand it to the leaderboard import, see "
                               "docs/LEADERBOARD-IMPORT.md", 2)
        kind = (rec.get("community") or {}).get("kind")
        if kind == "serve-bench":
            raise BenchFailure("serve-bench files are Bitwidth Labs packets, not suite results; they cannot be submitted", 2)
        if kind == NON_SUITE_KIND:
            raise BenchFailure("this file is labeled non-suite (sparkrun-style shape, 2048-token prompts and 128 generated tokens); "
                               "it cannot be submitted as a suite result", 2)
    failed = 0
    for rec in results:
        status, payload = post_json(url, token, rec)
        key = rec.get("community", {}).get("model_key", "?")
        if status == 201:
            r = payload.get("result", {})
            print(f"{key}: stored {r.get('id')} trust={r.get('trust_label')} https://bitwidth.ai/leaderboard/r/{r.get('id')}")
        else:
            failed += 1
            print(f"{key}: rejected ({status}) {payload.get('error')}{' at ' + payload['field'] if payload.get('field') else ''}")
    return 1 if failed else 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bitwidth-bench", description="bitwidth.ai community llama.cpp benchmark runner")
    p.add_argument("--version", action="version", version=f"bitwidth-bench {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the pinned suite and write a result file")
    r.add_argument("--suite", default="bitwidth-suite-v0")
    r.add_argument("--model", default="all", help="a manifest model id from the suite (for example qwen3.5-9b-q4_k_m or gpt-oss-20b-mxfp4; see the README for all fifteen) or all (default; runs every model, so name one model per run)")
    r.add_argument("--out", help="write the result file here (default: print)")
    r.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="where the pinned GGUFs live")
    r.add_argument("--download", action="store_true", help="fetch missing GGUFs from Hugging Face (commit-pinned)")
    r.add_argument("--llama-bench", help="path to llama-bench (default: PATH)")
    r.add_argument("--gpu-index", type=int, default=0)
    r.add_argument("--timeout", type=int, default=45 * 60, help="per llama-bench command, seconds")
    r.add_argument("--description", help="optional plain-text notes (URLs and paths are stripped)")
    r.add_argument("--from-raw", nargs="+", metavar="JSON", help="build from saved llama-bench -o json outputs instead of running")
    r.add_argument("--no-gpu-query", action="store_true", help=argparse.SUPPRESS)
    r.add_argument("--streams", help="multi-stream levels to run (default: all of 1,2,4,8,10; must include 1)")
    r.add_argument("--shape", choices=sorted(SHAPES), default="suite",
                   help="multi-stream request shape: suite (default; 512-token prompts, 256 generated tokens) or "
                        "sparkrun (optional, non-suite; 2048 and 128)")
    r.add_argument("--skip-streams", action="store_true", help="run the llama-bench tests only (a suite-v0 record)")
    r.add_argument("--llama-server", help="path to llama-server from the same llama.cpp pin (default: PATH)")
    r.add_argument("--server-timeout", type=int, default=900, help="seconds to wait for llama-server to load the model")
    r.add_argument("--save-http", metavar="JSON", help="also save the full multi-stream timings (for --from-raw-http)")
    r.add_argument("--from-raw-http", metavar="JSON", help="with --from-raw: rebuild the multi-stream part from a --save-http file")
    r.add_argument("--dry-run", action="store_true",
                   help="check the suite and model hashes, print the llama-bench commands, and exit; never runs llama-bench, "
                        "downloads, writes or sends anything (with --from-raw: print the JSON)")
    r.set_defaults(fn=cmd_run)

    b = sub.add_parser("serve-bench", help="multi-stream test against an OpenAI-compatible server (Bitwidth Labs packet)")
    b.add_argument("--base-url", required=True, help="server root, e.g. http://127.0.0.1:8000 (never written to the file)")
    b.add_argument("--served-model", help="model name the server expects in requests")
    b.add_argument("--runtime", required=True, help="runtime name, e.g. vLLM, SGLang, llama.cpp")
    b.add_argument("--runtime-version")
    b.add_argument("--model-label")
    b.add_argument("--model-repo")
    b.add_argument("--quant")
    b.add_argument("--gpu-count", type=int, default=1)
    b.add_argument("--gpu-index", type=int, default=0)
    b.add_argument("--suite", default="bitwidth-suite-v1")
    b.add_argument("--streams")
    b.add_argument("--shape", choices=sorted(SHAPES), default="suite",
                   help="request shape: suite (default; 512-token prompts, 256 generated tokens) or sparkrun (2048 and 128)")
    b.add_argument("--allow-remote", action="store_true", help="allow a non-loopback --base-url (no power sampling then)")
    b.add_argument("--description")
    b.add_argument("--out")
    b.add_argument("--save-http", metavar="JSON")
    b.add_argument("--from-raw-http", metavar="JSON")
    b.add_argument("--no-gpu-query", action="store_true", help=argparse.SUPPRESS)
    b.add_argument("--dry-run", action="store_true")
    b.set_defaults(fn=cmd_serve_bench)

    s = sub.add_parser("submit", help="upload a result file (token from env BITWIDTH_BENCH_TOKEN)")
    s.add_argument("file", help="result file from `run`, or - for stdin")
    s.add_argument("--api", default=os.environ.get("BITWIDTH_BENCH_API", DEFAULT_API))
    s.add_argument("--dry-run", action="store_true", help="print what would be sent, send nothing")
    s.set_defaults(fn=cmd_submit)

    def _common_spark(p: argparse.ArgumentParser) -> None:
        p.add_argument("--vendor", help="path to the vendored SparkModelBench checkout (default: vendor/sparkmodelbench)")

    k = sub.add_parser("spark-run", help="run the pinned SparkModelBench harness against an endpoint and ingest the row")
    k.add_argument("--base-url", required=True, help="server root, e.g. http://127.0.0.1:8000")
    k.add_argument("--model", required=True, help="served model id")
    k.add_argument("--metadata", required=True, help="appliance.json (hardware, engine, context_limit, scheduler)")
    k.add_argument("--out-dir", required=True, help="new directory for their raw result.json/CARD.md/SHA256SUMS")
    k.add_argument("--lanes", help="comma list from decode,prefill,c4,quality,needles,fidelity,concurrency "
                                  "(default: all but concurrency; long_decode is ours and is on by default)")
    k.add_argument("--served-context", type=int, help="served context of the endpoint; required for a real run "
                                                       f"and must be >= {spark.recommended_context()}")
    k.add_argument("--max-num-seqs", type=int, help="the server's max concurrent sequences, recorded in every row")
    k.add_argument("--comparison-id", default="bitwidth-lab")
    k.add_argument("--trial", help="shared text salt for a matched two-contender comparison")
    k.add_argument("--effort", choices=["low", "medium", "xhigh", "default"], default="low")
    k.add_argument("--portable", action="store_true", help="chat-only endpoint: skip exact prefill, standard C4 fields")
    k.add_argument("--long-decode", action=argparse.BooleanOptionalAction, default=True,
                   help="Bitwidth long-context decode lane (default: on). --no-long-decode opts out.")
    k.add_argument("--extended-depths", action=argparse.BooleanOptionalAction, default=True,
                   help="Bitwidth 512K/1M prefill and needles extension depths (default: on). "
                        "--no-extended-depths opts out.")
    k.add_argument("--allow-unverified-sums", action="store_true",
                   help="publish the row even when the bundle's SHA256SUMS do not verify (the row records it)")
    k.add_argument("--long-decode-rounds", type=int, default=3)
    k.add_argument("--allow-remote", action="store_true", help="allow a non-loopback base URL for our own lanes")
    k.add_argument("--timeout", type=int, default=5400, help="seconds for the whole harness run")
    k.add_argument("--description", help="notes for the row (paths, hosts and emails are stripped)")
    k.add_argument("--row", help="write the leaderboard row here (also writes sibling REPORT.md)")
    k.add_argument("--report", help="write the Bitwidth REPORT.md here (default: REPORT.md beside --row)")
    k.add_argument("--dry-run", action="store_true", help="print the pin, the plan and the command; send nothing")
    _common_spark(k)
    k.set_defaults(fn=cmd_spark_run)

    g = sub.add_parser("spark-ingest", help="ingest a SparkModelBench run dir (ours or an outside submission) into a row")
    g.add_argument("dir", help="directory holding their result.json (and CARD.md / SHA256SUMS)")
    g.add_argument("--served-context", type=int, help="served context; falls back to the appliance context_limit")
    g.add_argument("--max-num-seqs", type=int)
    g.add_argument("--channel", choices=["lab", "community", "import"], default="community",
                   help="lab for our own runs; community/import for outside submissions")
    g.add_argument("--submitter", help="who stands behind this row (required unless --channel lab)")
    g.add_argument("--submitter-contact", help="how we reached them (handle or email), recorded verbatim")
    g.add_argument("--submitter-url", help="link to their published run or PR")
    g.add_argument("--long-decode-json", help="merge a saved Bitwidth long_decode block into the row")
    g.add_argument("--extended-depths-json",
                   help="Bitwidth extension-depths block to merge (default: "
                        "bitwidth-extended-depths.json beside result.json, when present)")
    g.add_argument("--description", help="notes for the row")
    g.add_argument("--row", help="write the row here (default: print; also writes sibling REPORT.md)")
    g.add_argument("--report", help="write the Bitwidth REPORT.md here (default: REPORT.md beside --row)")
    g.add_argument("--allow-unverified-sums", action="store_true",
                   help="import even when their SHA256SUMS do not verify (the row records it)")
    _common_spark(g)
    g.set_defaults(fn=cmd_spark_ingest)

    v = sub.add_parser("lb-validate", help="check a leaderboard row against the schema rules")
    v.add_argument("file", help="row JSON, or - for stdin")
    v.set_defaults(fn=cmd_lb_validate)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.fn(a)
    except BenchFailure as e:
        _err(str(e))
        return e.code
    except json.JSONDecodeError as e:
        _err(f"invalid JSON: {e}")
        return 2
    except FileNotFoundError as e:
        _err(f"file not found: {e.filename or e}")
        return 2
    except AttributeError as e:
        _err(f"unexpected data shape (missing field: {e}): a file the command reads is not in the "
             "format this version expects")
        return 2
    except subprocess.TimeoutExpired as e:
        _err(f"timed out after {e.timeout}s: {e.cmd if isinstance(e.cmd, str) else 'subprocess'}")
        return 124
    except OSError as e:
        # R3-2: a read-only file (e.g. SHA256SUMS) must end the command with a named,
        # clean error and a distinct exit code — never a raw PermissionError traceback
        # after a multi-hour run.
        _err(f"cannot access {getattr(e, 'filename', None) or 'a file'}: {e.strerror or e}")
        return 5


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
