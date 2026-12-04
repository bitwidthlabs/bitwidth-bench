"""bitwidth-bench command line.

  bitwidth-bench run --suite bitwidth-suite-v0 --out result.json
  bitwidth-bench submit result.json        (token from env BITWIDTH_BENCH_TOKEN)
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from . import __version__
from .core import (
    USER_AGENT, BenchFailure, PowerSampler, build_record, download_model, find_llama_bench, host_facts,
    load_suite, nvidia_info, parse_llama_json, run_llama_bench, suite_commands, suite_model, verify_model,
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


def cmd_run(a: argparse.Namespace) -> int:
    suite = load_suite(a.suite)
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
        built = build_record(
            suite=suite, model=model, raw_runs=raw_runs, gpu=gpu, host=host, power=power, memory=memory,
            started=started, finished=time.time(), description=redactor.text(a.description) if a.description else None,
            redactor=redactor,
        )
        if gpu and gpu.get("unified_gb"):
            built["record"]["hardware"]["vram_or_unified_gb"] = gpu["unified_gb"]
        results.append(built["record"])
        notes.extend(built["notes"])

    if plan_only:
        print(f"dry run: suite {suite['suite_version']} and manifest checked; "
              f"{len(keys)} model{'s' if len(keys) != 1 else ''} verified (size and sha256).")
        print("llama-bench was not executed: no model was loaded, and nothing was downloaded, written or sent.")
        print(f"would run {len(plan)} command{'s' if len(plan) != 1 else ''} in the model directory, with CUDA_VISIBLE_DEVICES={a.gpu_index}:")
        for key, argv in plan:
            print(f"  [{key}] " + shlex.join([exe, *argv[1:]]))
        return 0

    doc: dict[str, Any] = {"bitwidth_bench": __version__, "suite_version": suite["suite_version"], "results": results}
    text = json.dumps(doc, indent=2)
    for n in sorted(set(notes)):
        _err("note: " + n)
    if a.dry_run or not a.out:
        print(text)
    if a.out and not a.dry_run:
        Path(a.out).write_text(text + "\n")
        print(f"wrote {a.out} ({len(results)} result{'s' if len(results) != 1 else ''}). Review it, then: bitwidth-bench submit {a.out}",
              file=sys.stderr)
    return 0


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
    r.add_argument("--dry-run", action="store_true",
                   help="check the suite and model hashes, print the llama-bench commands, and exit; never runs llama-bench, "
                        "downloads, writes or sends anything (with --from-raw: print the JSON)")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("submit", help="upload a result file (token from env BITWIDTH_BENCH_TOKEN)")
    s.add_argument("file", help="result file from `run`, or - for stdin")
    s.add_argument("--api", default=os.environ.get("BITWIDTH_BENCH_API", DEFAULT_API))
    s.add_argument("--dry-run", action="store_true", help="print what would be sent, send nothing")
    s.set_defaults(fn=cmd_submit)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.fn(a)
    except BenchFailure as e:
        _err(str(e))
        return e.code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
