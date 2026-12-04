"""Suite manifest, model verification, GPU facts, power sampling, llama-bench."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import __version__

SUITES_DIR = Path(__file__).resolve().parent
USER_AGENT = f"bitwidth-bench/{__version__}"


class BenchFailure(Exception):
    """A refusal or failure with a non-zero exit code."""

    def __init__(self, message: str, code: int = 2):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------- suite


# Fixed by the frozen spec; Benchmark Lab's manifest (suite-v0.json) carries
# models, the llama.cpp pin and command lines only. Kept identical to the API copy.
SUITE_METRICS = [
    {"key": "pp512", "n_prompt": 512, "n_gen": 0, "n_depth": 0},
    {"key": "pp4096", "n_prompt": 4096, "n_gen": 0, "n_depth": 0},
    {"key": "tg128", "n_prompt": 0, "n_gen": 128, "n_depth": 0},
    {"key": "tg128_d8192", "n_prompt": 0, "n_gen": 128, "n_depth": 8192},
]


def normalize_suite(doc: dict[str, Any]) -> dict[str, Any]:
    pin = doc["runtime_pin"]
    models = []
    for m in doc["models"]:
        base = re.sub(r"\.gguf$", "", m["file"], flags=re.I)
        q = re.search(r"-((?:UD-)?I?Q\d\w*|MXFP4(?:_MOE)?)$", base, re.I)
        models.append({
            "key": m["id"], "id": m["id"],
            "label": (base[: -len(q.group(0))] + " " + q.group(1)) if q else base,
            "quant": q.group(1) if q else None,
            "repo": m["repo"], "repo_commit": m["hf_commit"], "file": m["file"], "sha256": m["sha256"],
            "size_bytes": m["size_bytes"], "license": m.get("license"),
            "url": f"https://huggingface.co/{m['repo']}/resolve/{m['hf_commit']}/{m['file']}",
        })
    return {
        "suite_version": doc["suite_id"],
        "runtime": pin["name"],
        "llama_cpp_pin": {"tag": pin["version"], "commit": pin["commit"].lower()},
        "models": models,
        "commands": [c.split() for c in doc["commands"]],
        "metrics": SUITE_METRICS,
        "server": doc.get("server"),
        "concurrency": doc.get("concurrency"),
        "compatible_with": list(doc.get("compatible_with") or []),
        "manifest": doc,
    }


def load_suite(version: str = "bitwidth-suite-v0") -> dict[str, Any]:
    for f in sorted(SUITES_DIR.glob("suite-*.json")):
        doc = json.loads(f.read_text())
        if doc.get("suite_id") == version:
            return normalize_suite(doc)
    raise BenchFailure(f"unknown suite {version!r}", 2)


def suite_model(suite: dict[str, Any], key: str) -> dict[str, Any]:
    for m in suite["models"]:
        if m["key"] == key:
            return m
    raise BenchFailure(f"unknown model id {key!r} (use one of: {', '.join(m['id'] for m in suite['models'])})", 2)


# ---------------------------------------------------------------- model files


def sha256_file(path: Path, chunk: int = 8 * 1024 * 1024, progress: Callable[[int], None] | None = None) -> str:
    h = hashlib.sha256()
    done = 0
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
            done += len(b)
            if progress:
                progress(done)
    return h.hexdigest()


def verify_model(path: Path, model: dict[str, Any], progress: Callable[[int], None] | None = None) -> None:
    """Refuse any file whose size or sha256 does not match the suite pin."""
    if not path.is_file():
        raise BenchFailure(f"model file missing: {path.name}", 3)
    size = path.stat().st_size
    if size != model["size_bytes"]:
        raise BenchFailure(f"{path.name}: size {size} does not match the suite pin {model['size_bytes']}; refusing", 3)
    digest = sha256_file(path, progress=progress)
    if digest != model["sha256"]:
        raise BenchFailure(f"{path.name}: sha256 {digest} does not match the suite pin {model['sha256']}; refusing", 3)


def download_model(model: dict[str, Any], dest_dir: Path, opener: Callable[..., Any] = urllib.request.urlopen,
                   progress: Callable[[int], None] | None = None) -> Path:
    """Stream the commit-pinned Hugging Face file, hashing as it lands. Mismatch deletes it."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / model["file"]
    part = dest_dir / (model["file"] + ".part")
    req = urllib.request.Request(model["url"], headers={"User-Agent": USER_AGENT})
    h = hashlib.sha256()
    done = 0
    try:
        with opener(req, timeout=60) as resp, open(part, "wb") as out:
            while True:
                b = resp.read(4 * 1024 * 1024)
                if not b:
                    break
                out.write(b)
                h.update(b)
                done += len(b)
                if progress:
                    progress(done)
        if done != model["size_bytes"] or h.hexdigest() != model["sha256"]:
            raise BenchFailure(f"downloaded {model['file']} does not match the suite pin; deleted", 3)
        part.replace(final)
        return final
    finally:
        if part.exists():
            part.unlink()


# ---------------------------------------------------------------- GPU facts


def _run(argv: list[str], timeout: int = 20) -> str:
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return out.stdout if out.returncode == 0 else ""


def _num(v: str) -> float | None:
    v = (v or "").strip()
    try:
        return float(v)
    except ValueError:
        return None  # "[N/A]", "[Not Supported]" and friends


def nvidia_info(gpu_index: int = 0, run: Callable[[list[str]], str] = _run) -> dict[str, Any] | None:
    if not shutil.which("nvidia-smi") and run is _run:
        return None
    q = run(["nvidia-smi", "-i", str(gpu_index), "--query-gpu=name,memory.total,driver_version,power.limit",
             "--format=csv,noheader,nounits"])
    if not q.strip():
        return None
    parts = [p.strip() for p in q.strip().splitlines()[0].split(",")]
    while len(parts) < 4:
        parts.append("")
    head = run(["nvidia-smi"])
    m = re.search(r"CUDA Version:\s*([0-9.]+)", head or "")
    count = len([l for l in run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).splitlines() if l.strip()])
    vram = _num(parts[1])
    return {
        "gpu": parts[0],
        "vram_total_mib": int(vram) if vram is not None else None,
        "driver": parts[2] or None,
        "cuda": m.group(1) if m else None,
        "power_limit_w": _num(parts[3]),
        "visible_gpus": count or 1,
    }


def host_facts() -> dict[str, Any]:
    cpu = platform.processor() or ""
    if not cpu and Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {"cpu": cpu[:120] or None}


class PowerSampler:
    """nvidia-smi side sampler: power.draw and memory.used once a second."""

    def __init__(self, gpu_index: int = 0, interval_ms: int = 1000):
        self.gpu_index = gpu_index
        self.interval_ms = interval_ms
        self.samples: list[tuple[float | None, float | None]] = []
        self.times: list[float] = []
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> "PowerSampler":
        if not shutil.which("nvidia-smi"):
            return self
        self._proc = subprocess.Popen(
            ["nvidia-smi", "-i", str(self.gpu_index), "--query-gpu=power.draw,memory.used",
             "--format=csv,noheader,nounits", "-lms", str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        return self

    def _read(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            self.feed(line)

    def feed(self, line: str) -> None:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            self.samples.append((_num(parts[0]), _num(parts[1])))
            self.times.append(time.time())

    def window(self, t0: float, t1: float) -> list[float | None]:
        """Power samples (W) taken between t0 and t1 (time.time())."""
        return [w for (w, _), t in zip(self.samples, self.times) if t0 <= t <= t1]

    def stop(self) -> None:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self, cap_w: float | None, vram_total_mib: int | None) -> tuple[dict | None, dict | None]:
        watts = [w for w, _ in self.samples if w is not None]
        mem = [m for _, m in self.samples if m is not None]
        power = None
        if watts:
            power = {"cap_w": cap_w, "avg_w": round(statistics.fmean(watts), 1), "peak_w": round(max(watts), 1), "samples": len(watts)}
        memory = {"vram_used_mib_peak": max(mem), "vram_total_mib": vram_total_mib} if mem else None
        return power, memory


# ---------------------------------------------------------------- llama-bench


def find_llama_bench(explicit: str | None = None) -> str:
    exe = explicit or shutil.which("llama-bench")
    if not exe or not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
        raise BenchFailure("llama-bench not found. Install llama.cpp (pin: v1.0.0) or pass --llama-bench PATH.", 4)
    return exe


def suite_commands(suite: dict[str, Any], model_file: str) -> list[list[str]]:
    return [[model_file if a == "MODEL.gguf" else a for a in cmd] for cmd in suite["commands"]]


def run_llama_bench(exe: str, argv: list[str], cwd: Path, env: dict[str, str], timeout_s: int) -> list[dict[str, Any]]:
    try:
        out = subprocess.run([exe, *argv[1:]], cwd=str(cwd), env=env, capture_output=True, text=True,
                             timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        raise BenchFailure(f"llama-bench timed out after {timeout_s}s", 5)
    if out.returncode != 0:
        tail = (out.stderr or "").strip().splitlines()[-3:]
        raise BenchFailure("llama-bench failed (exit %d): %s" % (out.returncode, " | ".join(tail)), 5)
    return parse_llama_json(out.stdout)


def parse_llama_json(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    start = text.find("[")
    if start < 0:
        raise BenchFailure("llama-bench did not print JSON", 5)
    rows = json.loads(text[start:])
    if not isinstance(rows, list):
        raise BenchFailure("llama-bench JSON is not a list", 5)
    return rows


_COMMIT_IN_TEXT = re.compile(r"commit[\s:=]+([0-9a-f]{7,40})\b", re.I)


def extract_commit(row: dict[str, Any]) -> str | None:
    """The llama.cpp commit hash. Never infer pinning from a version string."""
    c = str(row.get("build_commit") or "").strip().lower()
    if re.fullmatch(r"[0-9a-f]{7,40}", c):
        return c
    for v in row.values():
        if isinstance(v, str):
            m = _COMMIT_IN_TEXT.search(v)
            if m:
                return m.group(1).lower()
    return None


def is_pinned(commit: str | None, pin: str) -> bool:
    """Pinned means the reported commit is a 7+ hex prefix of the suite's full pin commit."""
    return bool(commit and len(commit) >= 7 and pin and pin.lower().startswith(commit.lower()))


def test_key(row: dict[str, Any]) -> str | None:
    p, g, d = int(row.get("n_prompt") or 0), int(row.get("n_gen") or 0), int(row.get("n_depth") or 0)
    if p > 0 and g == 0:
        return f"pp{p}" + (f"_d{d}" if d else "")
    if g > 0 and p == 0:
        return f"tg{g}" + (f"_d{d}" if d else "")
    return None


def perf_rows(raw_runs: list[list[dict[str, Any]]], suite: dict[str, Any]) -> list[dict[str, Any]]:
    want = {m["key"]: m for m in suite["metrics"]}
    out: dict[str, dict[str, Any]] = {}
    for rows in raw_runs:
        for r in rows:
            k = test_key(r)
            if k in want and k not in out:
                out[k] = {
                    "test": k, "n_prompt": want[k]["n_prompt"], "n_gen": want[k]["n_gen"], "n_depth": want[k]["n_depth"],
                    "avg_ts": r.get("avg_ts"), "stddev_ts": r.get("stddev_ts"),
                    "samples_ts": r.get("samples_ts") if isinstance(r.get("samples_ts"), list) else None,
                }
    missing = [k for k in want if k not in out]
    if missing:
        raise BenchFailure("llama-bench output is missing suite tests: " + ", ".join(missing), 5)
    return [out[k] for k in want]


# ---------------------------------------------------------------- llama-server (multi-stream)


def find_llama_server(explicit: str | None = None) -> str:
    exe = explicit or shutil.which("llama-server")
    if not exe or not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
        raise BenchFailure("llama-server not found. Build it from the same llama.cpp pin (v1.0.0) or pass --llama-server PATH. "
                           "Use --skip-streams to run the llama-bench tests only.", 4)
    return exe


# Older builds: "version: 12359 (b1b770d9)". v1.0.0: "version: 1.0.0-dev (build 1, commit b1b770d)".
_VERSION_LINE = re.compile(r"version:\s*(\d+)\s*\(([0-9a-f]{7,40})\)", re.I)
_VERSION_LINE_V1 = re.compile(r"version:[^\n(]*\(\s*build\s+(\d+)\s*,\s*commit\s+([0-9a-f]{7,40})\s*\)", re.I)


def server_build(exe: str, run: Callable[[list[str]], str] | None = None) -> dict[str, Any]:
    """llama-server --version: 'version: <number> (<commit>)' or, from v1.0.0, 'version: 1.0.0 (build N, commit <hex>)' (stderr in some builds)."""
    if run is None:
        try:
            p = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30, check=False)
            text = (p.stdout or "") + (p.stderr or "")
        except (OSError, subprocess.TimeoutExpired):
            text = ""
    else:
        text = run([exe, "--version"])
    m = _VERSION_LINE.search(text or "") or _VERSION_LINE_V1.search(text or "")
    return {"build_number": int(m.group(1)) if m else None, "build_commit": m.group(2).lower() if m else None}


def server_argv(suite: dict[str, Any], model_file: str) -> list[str]:
    cmd = (suite.get("server") or {}).get("command") or ""
    return [model_file if a == "MODEL.gguf" else a for a in cmd.split()]


def free_port() -> int:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerProcess:
    """llama-server on loopback only. Host and port never reach the record."""

    def __init__(self, exe: str, argv: list[str], cwd: Path, env: dict[str, str]):
        self.port = free_port()
        self.argv = [exe, *argv[1:], "--host", "127.0.0.1", "--port", str(self.port)]
        self.cwd, self.env = cwd, env
        self.proc: subprocess.Popen[bytes] | None = None
        self._log = None

    def start(self) -> "ServerProcess":
        import tempfile
        self._log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(self.argv, cwd=str(self.cwd), env=self.env, stdout=self._log, stderr=subprocess.STDOUT)
        return self

    def alive(self) -> bool:
        return bool(self.proc and self.proc.poll() is None)

    def tail(self, n: int = 3) -> str:
        if not self._log:
            return ""
        self._log.seek(0)
        lines = self._log.read().decode(errors="ignore").strip().splitlines()[-n:]
        return " | ".join(lines)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:  # pragma: no cover
                self.proc.kill()
        if self._log:
            self._log.close()
            self._log = None


def concurrency_block(summary: dict[str, Any], *, method: str, server: dict[str, Any]) -> dict[str, Any]:
    return {"method": method, "client": summary.get("client"), "prompt_mode": summary.get("prompt_mode"),
            "server": server, "shape": summary.get("shape"), "levels": summary.get("levels")}


def build_record(*, suite: dict[str, Any], model: dict[str, Any], raw_runs: list[list[dict[str, Any]]],
                 gpu: dict[str, Any] | None, host: dict[str, Any], power: dict | None, memory: dict | None,
                 started: float, finished: float, description: str | None, redactor,
                 concurrency: dict[str, Any] | None = None, http_load: list | None = None) -> dict[str, Any]:
    first = next((r for rows in raw_runs for r in rows), {})
    backend = str(first.get("backends") or "").split(",")[0].strip() or ("CUDA" if gpu else None)
    gpu_name = (gpu or {}).get("gpu") or str(first.get("gpu_info") or "").split(",")[0].strip() or None
    commit = extract_commit(first)
    number = first.get("build_number") if isinstance(first.get("build_number"), int) else None
    cmds = [" ".join(c) for c in suite_commands(suite, model["file"])]
    vram = (gpu or {}).get("vram_total_mib")
    iso = lambda t: _dt.datetime.fromtimestamp(t, _dt.timezone.utc).isoformat().replace("+00:00", "Z")
    rec = {
        "schema": "benchlab.v1",
        "status": "complete",
        "model": {
            "repo": model["repo"], "commit_sha": model.get("repo_commit"), "file": model["file"],
            "sha256": model["sha256"], "size_bytes": model["size_bytes"], "params": model.get("params"),
            "active_params": None, "quant": model["quant"], "license": model.get("license"),
            "file_gb": round(model["size_bytes"] / 1e9, 2),
        },
        "hardware": {
            "gpu": gpu_name, "gpu_count": 1, "vram_total_mib": vram,
            "vram_or_unified_gb": round(vram / 1024, 1) if vram else None,
            "driver": (gpu or {}).get("driver"), "cuda": (gpu or {}).get("cuda"), "backend": backend,
            "cpu": host.get("cpu"), "power_limit_w": (gpu or {}).get("power_limit_w"),
            "rented": False,
        },
        "engine": {
            "name": "llama.cpp",
            "version": f"{commit} ({number})" if commit else None,
            "build_commit": commit, "build_number": number, "image_digest": None,
            "command": cmds, "context": None,
            "kv_dtype": first.get("type_k"),
            "batch": f"{first.get('n_batch')}/{first.get('n_ubatch')}" if first.get("n_batch") else None,
            "flash_attn": "on",
        },
        "search": [], "quality": [], "quant_delta": [],
        "perf": perf_rows(raw_runs, suite),
        "memory": memory,
        "power": power,
        "timing": {"started_at": iso(started), "finished_at": iso(finished), "total_min": round((finished - started) / 60, 2)},
        "community": {
            "suite_version": suite["suite_version"], "runner_version": __version__, "model_key": model["key"],
            "description": description or None,
        },
        "raw": {"llama_bench": raw_runs},
    }
    if concurrency is not None:
        rec["concurrency"] = concurrency
        rec["raw"]["http_load"] = http_load or []
    pin = suite.get("llama_cpp_pin", {}).get("commit", "")
    notes = []
    if not is_pinned(commit, pin):
        notes.append(f"llama.cpp build {commit} is not the suite pin {suite['llama_cpp_pin']['tag']}; the server flags it other_build.")
    # Strip hosts, users, paths before anything leaves the machine.
    clean = redactor.deep(rec)
    clean["model"] = rec["model"]  # manifest values, no local data
    return {"record": clean, "notes": notes}
