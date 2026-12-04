"""Multi-stream load client: N concurrent streaming requests to an OpenAI-compatible server.

Stdlib only. One thread per stream, all released together from a barrier
(closed batch). Every request has exactly the same shape: a fixed prompt length
(token ids when the server has /tokenize), a fixed generation length with
ignore_eos, temperature 0, prompt cache off, and a unique prefix per stream and
round so no prefix is reused. Numbers are computed from the per-request
timings kept in the raw dump, so a saved dump rebuilds the same summary.
"""
from __future__ import annotations

import http.client
import json
import math
import statistics
import threading
import time
import urllib.parse
from typing import Any, Callable

from .core import BenchFailure

LEVELS = (1, 2, 4, 8, 10)
CLIENT_ID = "bitwidth-bench ms-client v1"

# Deterministic filler built from a fixed word list (no copyrighted text).
_WORDS = ("the of and to in is that for it as with on was by at from this be are or an which one all were "
          "time river stone light north water field market garden window letter summer number engine paper "
          "morning village bridge silver forest island valley harbor winter season signal mountain station").split()


def filler_text(n_words: int, seed: int = 1) -> str:
    x = seed & 0x7FFFFFFF or 1
    out = []
    for _ in range(n_words):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        out.append(_WORDS[x % len(_WORDS)])
    return " ".join(out) + "."


def percentile(xs: list[float], p: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default)."""
    v = sorted(x for x in xs if x is not None)
    if not v:
        return None
    if len(v) == 1:
        return v[0]
    k = (len(v) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _r(v: float | None, d: int = 3) -> float | None:
    return None if v is None else round(v, d)


class Endpoint:
    """http(s)://host:port of an OpenAI-compatible server (root, not /v1)."""

    def __init__(self, base_url: str, *, allow_remote: bool = False):
        u = urllib.parse.urlsplit(base_url.rstrip("/"))
        if u.scheme not in ("http", "https") or not u.hostname:
            raise BenchFailure("--base-url must be http(s)://host:port", 2)
        if u.hostname not in ("127.0.0.1", "localhost", "::1") and not allow_remote:
            raise BenchFailure("--base-url is not loopback; pass --allow-remote to benchmark a server on another machine", 2)
        self.scheme, self.host, self.port = u.scheme, u.hostname, u.port or (443 if u.scheme == "https" else 80)
        self.prefix = (u.path or "").rstrip("/")
        if self.prefix.endswith("/v1"):
            self.prefix = self.prefix[:-3]

    def conn(self, timeout: float) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=timeout)

    def request(self, method: str, path: str, body: dict | None = None, timeout: float = 30) -> tuple[int, Any]:
        c = self.conn(timeout)
        try:
            data = json.dumps(body).encode() if body is not None else None
            c.request(method, self.prefix + path, body=data, headers={"Content-Type": "application/json"} if data else {})
            r = c.getresponse()
            raw = r.read()
            try:
                return r.status, json.loads(raw or b"null")
            except ValueError:
                return r.status, None
        except OSError:
            return 0, None
        finally:
            c.close()


def wait_healthy(ep: Endpoint, timeout_s: float, proc_alive: Callable[[], bool] | None = None) -> None:
    end = time.time() + timeout_s
    while time.time() < end:
        if proc_alive and not proc_alive():
            raise BenchFailure("the server exited before it became healthy", 6)
        code, _ = ep.request("GET", "/health", timeout=5)
        if code == 200:
            return
        time.sleep(1)
    raise BenchFailure(f"the server was not healthy after {int(timeout_s)}s", 6)


def tokenize(ep: Endpoint, text: str, model: str | None) -> list[int] | None:
    body: dict[str, Any] = {"content": text, "prompt": text, "add_special": False}
    if model:
        body["model"] = model
    code, out = ep.request("POST", "/tokenize", body)
    if code != 200 or not isinstance(out, dict) or not isinstance(out.get("tokens"), list):
        return None
    toks = out["tokens"]
    if toks and isinstance(toks[0], dict):  # llama-server with_pieces
        toks = [t.get("id") for t in toks]
    return [int(t) for t in toks if isinstance(t, int)] or None


class PromptFactory:
    """Exactly `prompt_tokens` token ids per request with a unique leading prefix."""

    def __init__(self, ep: Endpoint, model: str | None, prompt_tokens: int, seed: int = 1):
        self.n = prompt_tokens
        self.ep, self.model = ep, model
        self.base = tokenize(ep, filler_text(prompt_tokens * 2, seed), model)
        self.mode = "token_ids" if self.base and len(self.base) >= prompt_tokens else "text"
        self._words = filler_text(int(prompt_tokens * 0.75), seed)

    def make(self, tag: str) -> Any:
        if self.mode == "text":
            return f"Request {tag}. " + self._words
        head = tokenize(self.ep, f"Request {tag}. ", self.model) or []
        return (head + self.base)[: self.n]


def stream_one(ep: Endpoint, body: dict[str, Any], timeout: float, clock: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    """One streaming /v1/completions call. Times are clock() seconds."""
    rec: dict[str, Any] = {"t_send": None, "t_first": None, "t_end": None, "chunks": 0, "gaps_ms": [],
                           "n_in": None, "n_out": None, "ok": False, "error": None}
    c = ep.conn(timeout)
    try:
        data = json.dumps(body).encode()
        rec["t_send"] = clock()
        c.request("POST", ep.prefix + "/v1/completions", body=data,
                  headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        r = c.getresponse()
        if r.status != 200:
            rec["error"] = f"http_{r.status}"
            r.read()
            return rec
        last = None
        while True:
            line = r.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                ev = json.loads(payload)
            except ValueError:
                continue
            now = clock()
            ch = ev.get("choices") or []
            if ch and (ch[0].get("text") or "") != "":
                if rec["t_first"] is None:
                    rec["t_first"] = now
                elif last is not None:
                    rec["gaps_ms"].append(round((now - last) * 1000, 3))
                last = now
                rec["chunks"] += 1
            u = ev.get("usage")
            if isinstance(u, dict):
                rec["n_in"] = u.get("prompt_tokens")
                rec["n_out"] = u.get("completion_tokens")
        rec["t_end"] = last if last is not None else clock()
        if rec["n_out"] is None:
            rec["n_out"] = rec["chunks"]
        rec["ok"] = rec["t_first"] is not None
    except (OSError, http.client.HTTPException) as e:
        rec["error"] = type(e).__name__
    finally:
        c.close()
    return rec


def run_round(ep: Endpoint, bodies: list[dict[str, Any]], timeout: float) -> list[dict[str, Any]]:
    n = len(bodies)
    out: list[dict[str, Any] | None] = [None] * n
    barrier = threading.Barrier(n)

    def work(i: int) -> None:
        try:
            barrier.wait(timeout=30)
        except threading.BrokenBarrierError:
            pass
        out[i] = stream_one(ep, bodies[i], timeout)

    ts = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout + 60)
    return [o or {"ok": False, "error": "timeout"} for o in out]


def round_valid(reqs: list[dict[str, Any]], gen_tokens: int) -> bool:
    return all(r.get("ok") and r.get("n_out") == gen_tokens for r in reqs)


def _rel(reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Times relative to the first send in the round, for the raw dump."""
    t0 = min(r["t_send"] for r in reqs if r.get("t_send") is not None)
    out = []
    for r in reqs:
        rr = {k: r.get(k) for k in ("n_in", "n_out", "chunks", "ok", "error")}
        for k in ("t_send", "t_first", "t_end"):
            rr[k] = None if r.get(k) is None else round(r[k] - t0, 6)
        rr["gaps_ms"] = r.get("gaps_ms") or []
        out.append(rr)
    return out


def measure(ep: Endpoint, *, model: str | None, levels: list[int], prompt_tokens: int, gen_tokens: int, rounds: int,
            ttft_min_samples: int, warmup: list[int], temperature: float = 0, seed: int = 1, idle_s: float = 2,
            round_timeout_s: float = 600, power: Any = None, log: Callable[[str], None] = lambda s: None) -> dict[str, Any]:
    """Run every level and return the raw dump (input to summarize())."""
    pf = PromptFactory(ep, model, prompt_tokens, seed)
    counter = [0]

    def body(max_tokens: int) -> dict[str, Any]:
        counter[0] += 1
        b: dict[str, Any] = {"prompt": pf.make(f"{seed}-{counter[0]}"), "max_tokens": max_tokens, "temperature": temperature,
                             "seed": seed, "stream": True, "stream_options": {"include_usage": True},
                             "ignore_eos": True, "cache_prompt": False}
        if model:
            b["model"] = model
        return b

    for n in warmup:
        log(f"warmup: {n} stream{'s' if n != 1 else ''}")
        run_round(ep, [body(gen_tokens) for _ in range(n)], round_timeout_s)
        time.sleep(idle_s)

    out_levels = []
    for n in levels:
        lvl: dict[str, Any] = {"streams": n, "rounds": [], "topup_ttft_s": [], "power": [], "failed_rounds": 0, "status": "complete"}
        done = 0
        while done < rounds:
            log(f"{n} stream{'s' if n != 1 else ''}: round {done + 1}/{rounds}")
            w0 = time.time()
            reqs = run_round(ep, [body(gen_tokens) for _ in range(n)], round_timeout_s)
            w1 = time.time()
            if not round_valid(reqs, gen_tokens):
                lvl["failed_rounds"] += 1
                if lvl["failed_rounds"] >= 2:
                    lvl["status"] = "failed"
                    break
                time.sleep(idle_s)
                continue
            lvl["rounds"].append(_rel(reqs))
            if power is not None:
                lvl["power"].extend(power.window(w0, w1))
            done += 1
            time.sleep(idle_s)
        if lvl["status"] == "complete":
            have = n * rounds
            tries = 0
            while have < ttft_min_samples and tries < 100:
                tries += 1
                reqs = run_round(ep, [body(1) for _ in range(n)], round_timeout_s)
                for r in reqs:
                    if r.get("ok") and r.get("t_first") is not None:
                        lvl["topup_ttft_s"].append(round(r["t_first"] - r["t_send"], 6))
                        have += 1
                time.sleep(min(idle_s, 0.5))
        out_levels.append(lvl)
    return {"client": CLIENT_ID, "prompt_mode": pf.mode,
            "shape": {"prompt_tokens": prompt_tokens, "gen_tokens": gen_tokens, "temperature": temperature, "seed": seed,
                      "ignore_eos": True, "cache_prompt": False, "arrival": "closed-batch", "rounds": rounds,
                      "ttft_min_samples": ttft_min_samples, "warmup": list(warmup)},
            "levels": out_levels}


def summarize_level(lvl: dict[str, Any], ttft_min_samples: int) -> dict[str, Any]:
    n = lvl["streams"]
    out: dict[str, Any] = {"streams": n, "status": lvl.get("status", "complete"), "rounds": len(lvl.get("rounds") or [])}
    rounds = lvl.get("rounds") or []
    if out["status"] != "complete" or not rounds:
        out["status"] = "failed"
        for k in ("agg_decode_tok_s", "per_stream_decode_tok_s", "e2e_tok_s", "prefill_tok_s", "ttft_s", "itl_ms", "power"):
            out[k] = None
        return out
    aggs, e2es, pres, per, ttft, gaps = [], [], [], [], [], []
    for reqs in rounds:
        rates = []
        for r in reqs:
            dt = r["t_end"] - r["t_first"]
            if r["n_out"] and r["n_out"] > 1 and dt > 0:
                rates.append((r["n_out"] - 1) / dt)
            ttft.append(r["t_first"] - r["t_send"])
            gaps.extend(r.get("gaps_ms") or [])
        per.extend(rates)
        aggs.append(sum(rates))
        t0 = min(r["t_send"] for r in reqs)
        wall = max(r["t_end"] for r in reqs) - t0
        if wall > 0:
            e2es.append(sum(r["n_out"] for r in reqs) / wall)
        pf = max(r["t_first"] for r in reqs) - t0
        n_in = [r["n_in"] for r in reqs if isinstance(r.get("n_in"), (int, float))]
        if pf > 0 and len(n_in) == len(reqs):
            pres.append(sum(n_in) / pf)
    ttft.extend(lvl.get("topup_ttft_s") or [])
    out["agg_decode_tok_s"] = {"median": _r(statistics.median(aggs)), "min": _r(min(aggs)), "max": _r(max(aggs))}
    out["per_stream_decode_tok_s"] = {"median": _r(statistics.median(per)) if per else None, "p10": _r(percentile(per, 10))}
    out["e2e_tok_s"] = _r(statistics.median(e2es)) if e2es else None
    out["prefill_tok_s"] = _r(statistics.median(pres)) if pres else None
    enough = len(ttft) >= ttft_min_samples
    out["ttft_s"] = {"p50": _r(percentile(ttft, 50), 4), "p95": _r(percentile(ttft, 95), 4) if enough else None, "samples": len(ttft)}
    out["itl_ms"] = {"p50": _r(percentile(gaps, 50), 2), "p95": _r(percentile(gaps, 95), 2)} if gaps else None
    watts = [w for w in (lvl.get("power") or []) if w is not None]
    out["power"] = {"avg_w": round(statistics.fmean(watts), 1), "peak_w": round(max(watts), 1), "samples": len(watts)} if watts else None
    return out


def summarize(dump: dict[str, Any]) -> dict[str, Any]:
    shape = dump.get("shape") or {}
    need = int(shape.get("ttft_min_samples") or 20)
    return {"client": dump.get("client", CLIENT_ID), "prompt_mode": dump.get("prompt_mode"), "shape": shape,
            "levels": [summarize_level(l, need) for l in dump.get("levels") or []]}


def raw_for_record(dump: dict[str, Any]) -> list[dict[str, Any]]:
    """Per-request timings without inter-token gaps (keeps the record small)."""
    out = []
    for l in dump.get("levels") or []:
        out.append({"streams": l["streams"], "status": l.get("status"), "failed_rounds": l.get("failed_rounds", 0),
                    "topup_ttft_s": l.get("topup_ttft_s") or [],
                    "rounds": [[{k: v for k, v in r.items() if k != "gaps_ms"} for r in reqs] for reqs in l.get("rounds") or []]})
    return out
