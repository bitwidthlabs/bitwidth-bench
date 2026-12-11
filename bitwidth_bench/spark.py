"""SparkModelBench lane: pin check, plan, context rule, ingest, validation.

The harness itself is Enntity Labs' SparkModelBench (AGPL-3.0-only), vendored as a
pinned Git submodule at ``vendor/sparkmodelbench``. This module never edits or copies
their files: it imports nothing from them, launches their ``run.py`` as a subprocess,
and reads back the ``result.json`` / ``CARD.md`` / ``SHA256SUMS`` they produce.

Everything Bitwidth adds on top (the 512K/1M depth extension, the long-context decode
lane, the leaderboard row, comparability flags) is labelled as ours, so a reader can
tell a published SparkModelBench number from a Bitwidth extension.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .core import BenchFailure
from .redact import Redactor

# ---------------------------------------------------------------- pins

VENDOR_DIR = Path(__file__).resolve().parent.parent / "vendor" / "sparkmodelbench"
PINNED_SHA = "a90736ba4becf1ef35970f0a2232881c162776ad"
UPSTREAM_URL = "https://github.com/Enntity/sparkmodelbench"
UPSTREAM_LICENSE = "AGPL-3.0-only"
# RigMark and RigMark Quality are MIT, pinned as *their* nested submodules.
NESTED_PINS = {
    "upstream/rigmark": "946394fa53db83a6865f6e3ae56594e1c299fb2a",
    "upstream/rigmark-quality": "452be9d2a9bb19c1085b8048991f6263df9f1b5f",
}
# Their result.json reports the same commits keyed by directory basename.
NESTED_PINS_BASE = {k.split("/")[-1]: v for k, v in NESTED_PINS.items()}
HARNESS_NAME = "sparkmodelbench"
# LC-4 (Wes, Dec 7 11:52 ET): long context is the headline. Rows are emitted as
# bitwidth-lb.v1.1, which adds the four headline fields; the API still accepts the v1
# rows already recorded, so both are listed and validate_row branches on the value.
ROW_SCHEMA = "bitwidth-lb.v1.1"          # the leaderboard row contract (schema/leaderboard.v1.schema.json)
ROW_SCHEMAS = ("bitwidth-lb.v1", "bitwidth-lb.v1.1")
HEADLINE_SCHEMA_MIN = "bitwidth-lb.v1.1"  # rows at or above this must carry the headline block
SUITE_ID = "bitwidth-suite-v2"          # SparkModelBench protocol v2 is the core suite
PREV_SUITE_IDS = ("bitwidth-suite-v0", "bitwidth-suite-v1")

# Wes's rule (Dec 5 2026): a real run must be served at at least this context.
MIN_SERVED_CONTEXT = 262_144
# LC-4: the headline is taken from the largest measured depth at or above this. A row
# with nothing measured here has no headline and must not be published as one.
HEADLINE_MIN_DEPTH = 262_144
# Anything at or above this depth belongs in the report's long-context table; below it
# the numbers are secondary context only (docs/REPORTING.md).
LONG_DEPTH_MIN = 131_072
# Their protocol.json prefill depths; anything above these is a Bitwidth extension.
BASE_PREFILL_DEPTHS = (8192, 32768, 65536, 131072, 262144)
EXT_PREFILL_DEPTHS = (524288, 1048576)
# Their needles depths (rows are theirs); the three above are ours.
BASE_NEEDLE_DEPTHS = {16384: 560, 32768: 1120, 65536: 2240, 131072: 4250}
EXT_NEEDLE_DEPTHS = {262144: 8500, 524288: 17000, 1048576: 34000}
# Long-context decode + TTFT (LC-2 fold-in): ours, no SparkModelBench equivalent.
LONG_DECODE_DEPTHS = (131072, 262144, 524288, 1048576)
LONG_DECODE_TOKENS = 128
# Output reserve RigMark uses when checking a depth against the context limit.
PREFILL_RESERVE = 8
LANES = ("decode", "prefill", "c4", "quality", "needles", "fidelity", "concurrency")
# Their protocol lanes. long_decode is ours (run by us, not by their run.py).
SPARK_DEFAULT_LANES = ("decode", "prefill", "c4", "quality", "needles", "fidelity")
OUR_LANES = ("long_decode",)
# LC-4: the default for `run`/`spark-run` is the whole long-context set — their protocol
# lanes plus our long_decode lane plus the 512K/1M extension depths. Long context is the
# headline, so it is no longer opt-in: --no-long-decode / --no-extended-depths opt OUT.
DEFAULT_LANES = SPARK_DEFAULT_LANES + OUR_LANES
HEADLINE_FIELDS = ("headline_context", "decode_tok_s_at_headline",
                   "ttft_s_at_headline", "needle_pass_at_headline")
# Leaderboard default sort: decode tok/s at the headline depth, descending.
HEADLINE_SORT_KEY = "decode_tok_s_at_headline"


def spark_lanes_only(lanes: tuple[str, ...]) -> tuple[str, ...]:
    """Lanes their run.py understands. ``long_decode`` is ours and is never forwarded."""
    return tuple(l for l in lanes if l not in OUR_LANES)

# ---------------------------------------------------------------- pin check


def vendor_head(vendor: Path | None = None, run: Callable[..., Any] = subprocess.check_output) -> str | None:
    """HEAD of the vendored checkout, or None when it is not initialised."""
    v = Path(vendor or VENDOR_DIR)
    if not (v / "run.py").is_file():
        return None
    try:
        return run(["git", "-C", str(v), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        raise BenchFailure(f"{v} has a run.py but git cannot read its HEAD; it is not a checkout of "
                           f"{UPSTREAM_URL}. Run: git submodule update --init --recursive", 4)


def check_pin(vendor: Path | None = None, *, require_clean: bool = False) -> dict[str, Any]:
    """Return the pin facts, or raise. Never benchmark against an unpinned harness."""
    v = Path(vendor or VENDOR_DIR)
    head = vendor_head(v)
    if head is None:
        raise BenchFailure(
            f"SparkModelBench is not checked out at {v.relative_to(v.parent.parent)}. "
            f"Run: git submodule update --init --recursive  (pinned {UPSTREAM_URL}@{PINNED_SHA[:12]})", 4)
    if head != PINNED_SHA:
        raise BenchFailure(f"vendored SparkModelBench is at {head}, not the pinned {PINNED_SHA}; "
                           "git submodule update --checkout vendor/sparkmodelbench", 4)
    if require_clean:
        dirty = subprocess.run(["git", "-C", str(v), "status", "--porcelain"], capture_output=True,
                               text=True, check=False).stdout.strip()
        if dirty:
            raise BenchFailure("vendored SparkModelBench has local modifications; a measured run must use the "
                               f"clean pinned tree ({PINNED_SHA[:12]}). Publish any change upstream first — "
                               "see docs/LICENSE-SPARK.md.", 4)
    nested = nested_checkout(v)
    for name, want in NESTED_PINS.items():
        if nested.get(name) != want:
            raise BenchFailure(
                f"vendored SparkModelBench has {name} checked out at {nested.get(name)}, not the pinned {want}. "
                "RigMark / RigMark Quality are MIT and are the tools that produce the numbers, so they are pinned "
                f"too: git -C {v} submodule update --init --recursive", 4)
    return {"sha": head, "url": UPSTREAM_URL, "license": UPSTREAM_LICENSE,
            "protocol_version": protocol(v)["version"], "nested": dict(NESTED_PINS)}


def protocol(vendor: Path | None = None) -> dict[str, Any]:
    """Their protocol.json, read (never edited) from the pinned checkout."""
    p = Path(vendor or VENDOR_DIR) / "protocol.json"
    if not p.is_file():
        raise BenchFailure(f"{p} missing; run git submodule update --init --recursive", 4)
    return json.loads(p.read_text())


def nested_pins(vendor: Path | None = None) -> dict[str, str]:
    """gitlink shas of RigMark / RigMark Quality as pinned by the vendored tree."""
    v = Path(vendor or VENDOR_DIR)
    out: dict[str, str] = {}
    try:
        for line in subprocess.run(["git", "-C", str(v), "ls-tree", "HEAD", "upstream/"],
                                   capture_output=True, text=True, check=True).stdout.splitlines():
            m = re.match(r"160000 commit ([0-9a-f]{40})\s+upstream/(\S+)", line)
            if m:
                out[m.group(2)] = m.group(1)
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def nested_checkout(vendor: Path | None = None) -> dict[str, str]:
    """HEAD of each nested submodule as actually checked out on disk.

    Their run.py refuses to start unless the nested checkouts match the gitlinks, and it
    is the tree that produces the numbers, so we verify the same thing before launching it
    and before labelling an ingested row. An uninitialised submodule has no entry here.
    """
    v = Path(vendor or VENDOR_DIR)
    out: dict[str, str] = {}
    for name in NESTED_PINS:
        d = v / name
        if not (d / ".git").exists():
            continue
        try:
            out[name] = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"],
                                       capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            out[name] = "unreadable"
    return out


# ---------------------------------------------------------------- plan / context rule


def _status_for(depth: int, served: int | None, reserve: int) -> tuple[str, str | None]:
    if served is None:
        return "unsupported", "served context unknown; refusing to run this depth"
    if depth + reserve > served:
        return "unsupported", f"depth {depth} + reserve {reserve} exceeds served context {served}"
    return "planned", None


def _needle_depths(prot: dict[str, Any] | None) -> dict[int, int]:
    if prot and prot.get("needles", {}).get("depths"):
        return {int(x["depth"]): int(x["rows"]) for x in prot["needles"]["depths"]}
    return dict(BASE_NEEDLE_DEPTHS)


def _depth_supported(depth: int, ctx: int | None, reserve: int) -> tuple[str, str | None]:
    """Whether a depth can be measured at the given context limit (their own gate)."""
    if ctx is None:
        return "unsupported", "served context unknown; refusing to run this depth"
    if depth + reserve > ctx:
        return "unsupported", f"depth {depth} + reserve {reserve} exceeds context limit {ctx}"
    return "planned", None


def build_plan(served_context: int | None, *, lanes: tuple[str, ...] = DEFAULT_LANES,
               long_decode_tokens: int = LONG_DECODE_TOKENS,
               prot: dict[str, Any] | None = None) -> dict[str, Any]:
    """What this endpoint can actually be measured at, with every skip explained.

    Depths above SparkModelBench's protocol are Bitwidth extensions and are flagged,
    so they can never be confused with a number published on their leaderboard.
    """
    pver = (prot or {}).get("version", "?")
    plan: dict[str, Any] = {"served_context": served_context,
                            "min_served_context": MIN_SERVED_CONTEXT,
                            "recommended_context": recommended_context(prot),
                            "context_rule_ok": bool(served_context and served_context >= MIN_SERVED_CONTEXT),
                            "lanes": {}}
    if "prefill" in lanes:
        base = [int(d) for d in (prot or {}).get("prefill_depths") or BASE_PREFILL_DEPTHS]
        rows = {}
        for d in base:
            st, why = _status_for(d, served_context, PREFILL_RESERVE)
            rows[str(d)] = {"status": st, "reason": why, "extension": False}
        for d in EXT_PREFILL_DEPTHS:
            st, why = _status_for(d, served_context, PREFILL_RESERVE)
            rows[str(d)] = {"status": st, "reason": why, "extension": True,
                            "note": f"Bitwidth extension: not in SparkModelBench protocol v{pver}"}
        plan["lanes"]["prefill"] = {"pairs": (prot or {}).get("prefill_pairs", 3), "depths": rows}
    if "needles" in lanes:
        nd = _needle_depths(prot)
        # Their needles lane reserves its own output budget (max_tokens) against the limit.
        nd_reserve = int((prot or {}).get("needles", {}).get("max_tokens", 2048))
        rows = {}
        for d in sorted({**nd, **EXT_NEEDLE_DEPTHS}):
            st, why = _status_for(d, served_context, nd_reserve)
            rows[str(d)] = {"status": st, "reason": why, "rows": (nd if d in nd else EXT_NEEDLE_DEPTHS)[d],
                            "extension": d not in nd,
                            "note": None if d in nd else f"Bitwidth extension: not in protocol v{pver}"}
        plan["lanes"]["needles"] = {
            "depths": rows,
            "tables_per_depth": (prot or {}).get("needles", {}).get("tables_per_depth", 2),
            "queries_per_table": (prot or {}).get("needles", {}).get("queries_per_table", 3)}
    if "long_decode" in lanes:
        rows = {}
        for d in LONG_DECODE_DEPTHS:
            st, why = _status_for(d, served_context, long_decode_tokens)
            rows[str(d)] = {"status": st, "reason": why, "gen_tokens": long_decode_tokens,
                            "extension": True,
                            "note": "Bitwidth lane: SparkModelBench has no long-context decode"}
        plan["lanes"]["long_decode"] = {"depths": rows}
    for lane in lanes:
        if lane not in plan["lanes"]:
            plan["lanes"][lane] = {"status": "planned", "source": HARNESS_NAME}
    return plan


def recommended_context(prot: dict[str, Any] | None = None) -> int:
    """Smallest served context that runs every depth in *their* protocol AND our 256K
    extension needle depth.

    RigMark checks depth + 8 for prefill and depth + max_tokens (2048) for needles, so a
    server at exactly Wes's 262,144 minimum silently skips the 256K prefill depth. The
    256K extension needle depth (the smallest in EXT_NEEDLE_DEPTHS) needs
    depth + max_tokens = 264,192. The gate protects the headline 256K extension depth;
    the 512K/1M extension depths need more headroom and are recorded as unsupported
    (with a reason) on a server that cannot serve them, never silently dropped.
    """
    p = prot or {}
    pre = [int(d) for d in p.get("prefill_depths") or BASE_PREFILL_DEPTHS]
    nd = [int(x["depth"]) for x in (p.get("needles") or {}).get("depths") or []] or list(BASE_NEEDLE_DEPTHS)
    reserve_nd = int((p.get("needles") or {}).get("max_tokens", 2048))
    # The gate protects the 256K extension needle depth (the smallest in
    # EXT_NEEDLE_DEPTHS), not the 1M one: a 256K server must be able to run the
    # headline extension depth, and the 512K/1M depths are recorded unsupported.
    ext_nd = min(EXT_NEEDLE_DEPTHS) if EXT_NEEDLE_DEPTHS else 0
    return max(max(pre) + PREFILL_RESERVE, max(nd) + reserve_nd, ext_nd + reserve_nd, MIN_SERVED_CONTEXT)


def enforce_context_rule(served_context: int | None, *, dry_run: bool = False,
                         prot: dict[str, Any] | None = None) -> None:
    """Wes's rule: no real run below the recommended context. A dry run may proceed.

    The gate is recommended_context() (= 264,192 for protocol v2, which includes the
    256K extension needle depth), not MIN_SERVED_CONTEXT (262,144): RigMark checks
    depth + 8 for prefill and depth + max_tokens for needles, so a server at exactly
    262,144 silently drops the 256K prefill and 256K needles depths. The 512K/1M
    extension depths need more headroom and are recorded as unsupported on a server
    that cannot serve them, never silently dropped.
    """
    if dry_run:
        return
    rec = recommended_context(prot)
    if served_context is None:
        raise BenchFailure("--served-context is required: the leaderboard records the served context of every run "
                           f"and refuses a real run below {rec}", 2)
    if served_context < rec:
        raise BenchFailure(
            f"served context {served_context} is below the required minimum {rec}. "
            "Refusing to start a real run: the 256K prefill, 256K needles and 256K extension "
            "needle depths would be silently skipped (RigMark checks depth + reserve against "
            f"the context limit). Re-serve the model at >= {rec} "
            f"(e.g. --ctx-size {rec} / --max-model-len {rec}), or use --dry-run to see the "
            "plan. The 512K/1M extension depths need more headroom and are recorded as "
            "unsupported on a server that cannot serve them.", 2)


# ---------------------------------------------------------------- run their harness


def spark_argv(base_url: str, model: str, metadata: Path, out: Path, *, lanes: tuple[str, ...],
               comparison_id: str, effort: str, portable: bool, trial: str | None,
               vendor: Path | None = None) -> list[str]:
    v = Path(vendor or VENDOR_DIR)
    cmd = [sys.executable or "python3", str(v / "run.py"), "--base-url", base_url, "--model", model,
           "--metadata", str(Path(metadata).resolve()), "--out", str(Path(out).resolve()),
           "--lanes", *lanes, "--comparison-id", comparison_id, "--effort", effort]
    if portable:
        cmd.append("--portable")
    if trial:
        cmd.extend(["--trial", trial])
    return cmd


def run_spark(*, base_url: str, model: str, metadata: Path, out: Path, lanes: tuple[str, ...] = DEFAULT_LANES,
              comparison_id: str = "bitwidth-lab", effort: str = "low", portable: bool = False,
              trial: str | None = None, timeout: int = 5400, vendor: Path | None = None,
              runner: Callable[..., Any] = subprocess.run, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Launch the pinned SparkModelBench run.py. Returns {exit, result, out}."""
    check_pin(vendor, require_clean=True)
    lanes = spark_lanes_only(lanes)
    for lane in lanes:
        if lane not in LANES:
            raise BenchFailure(f"unknown SparkModelBench lane {lane!r}; choose from {', '.join(LANES)}", 2)
    if "quality" in lanes:
        _qbin = Path(vendor or VENDOR_DIR) / "upstream" / "rigmark-quality" / "rigmark"
        if not _qbin.is_file() or not os.access(_qbin, os.X_OK):
            raise BenchFailure(
                f"quality lane requires the rigmark-quality binary at {_qbin}, which is missing or not "
                "executable. Run: git -C vendor/sparkmodelbench submodule update --init --recursive", 4)
    out = Path(out)
    if out.exists():
        raise BenchFailure(f"{out} already exists; SparkModelBench writes one directory per run", 2)
    write = log or (lambda m: print("  " + m, file=sys.stderr))
    write(f"launching pinned {HARNESS_NAME}@{PINNED_SHA[:12]} run.py (lanes: {','.join(lanes)})")
    argv = spark_argv(base_url, model, metadata, out, lanes=lanes, comparison_id=comparison_id,
                      effort=effort, portable=portable, trial=trial, vendor=vendor)
    env = dict(os.environ)
    p = runner(argv, cwd=str(Path(vendor or VENDOR_DIR)), capture_output=True, text=True,
               timeout=timeout, env=env, check=False)
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "").strip().splitlines()[-3:]
        write("harness exited %d: %s" % (p.returncode, " | ".join(tail)))
    summary = out / "result.json"
    return {"exit": p.returncode, "stdout": p.stdout or "", "stderr": p.stderr or "",
            "result": json.loads(summary.read_text()) if summary.is_file() else None, "out": str(out)}


# ---------------------------------------------------------------- ingest


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_sums(out_dir: Path) -> dict[str, Any]:
    """Check their SHA256SUMS against the files on disk. Fail closed.

    A bundle is verified only if: SHA256SUMS exists and lists at least one file;
    every listed path resolves to a regular file *inside* out_dir (no absolute
    paths, no ``..`` escape); every file actually on disk is listed (an unlisted
    file is a tampered or incomplete bundle — SHA256SUMS itself is exempt, it
    cannot list itself); and every digest matches.
    """
    d = Path(out_dir).resolve()
    sums = d / "SHA256SUMS"
    if not sums.is_file():
        return {"verified": False, "reason": "SHA256SUMS missing", "checked": 0, "bad": []}
    checked, bad = 0, []
    listed: set[Path] = set()
    for line in sums.read_text().splitlines():
        m = re.match(r"([0-9a-f]{64})\s+\*?(.+)$", line.strip())
        if not m:
            bad.append("unparsable line: " + line[:80])
            continue
        digest, rel = m.group(1), m.group(2).strip()
        checked += 1
        # Path containment: the listed path must stay inside out_dir.
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            bad.append(f"{rel}: path escapes the run directory")
            continue
        f = (d / rel).resolve()
        if d not in f.parents and f != d:
            bad.append(f"{rel}: path escapes the run directory")
            continue
        listed.add(f)
        if not f.is_file():
            bad.append(f"{rel}: missing")
        elif sha256_file(f) != digest:
            bad.append(f"{rel}: sha256 mismatch")
    if not listed and not bad:
        bad.append("SHA256SUMS lists no files")
    # Every file on disk must be accounted for in the sums file. A symlink whose
    # target escapes the run directory is rejected (B3 containment); the relative
    # path is computed containment-safely so a bad entry never raises.
    on_disk = {f.resolve() for f in d.rglob("*") if f.is_file() and f.name != "SHA256SUMS"}
    for f in sorted(on_disk - listed):
        if f.is_symlink() or d not in f.parents:
            bad.append(f"{_safe_rel(f, d)}: symlink or path escapes the run directory")
        else:
            bad.append(f"{_safe_rel(f, d)}: not listed in SHA256SUMS")
    return {"verified": not bad, "reason": None if not bad else "; ".join(bad)[:400],
            "checked": checked, "bad": bad}


def append_to_sums(out_dir: Path, rel: str) -> None:
    """Make the bundle's SHA256SUMS list *rel* with its CURRENT digest (idempotent).

    Used when a Bitwidth-labelled file (bitwidth-extended-depths.json) is added to
    the run directory after their run.py wrote the sums: the proof must still cover
    every file on disk, so the new file is listed and the bundle stays re-ingestable.
    Their result.json is never touched.

    Idempotent means "the sums end up describing the file that is on disk", not "leave
    any line naming this path alone". A re-measured extension file replaces its own
    stale line; matching on the path alone used to keep the OLD digest, and then
    ingest() correctly refused the bundle ("sha256 … is not listed in SHA256SUMS") —
    the fail-closed rule and the idempotence rule fought each other and the operator
    lost the row. Only the Bitwidth-owned file is ever rewritten here, so this cannot
    launder a tampered harness file: their result.json/CARD.md lines are left as-is,
    and verify_sums() still reports a mismatch for any file we did not re-write.
    """
    d = Path(out_dir)
    f = d / rel
    digest = sha256_file(f)
    sums = d / "SHA256SUMS"
    existing = sums.read_text().splitlines() if sums.is_file() else []

    def parsed(line: str) -> tuple[str | None, str | None]:
        m = re.match(r"([0-9a-f]{64})\s+\*?(.+)$", line.strip())
        return (m.group(1), m.group(2).strip()) if m else (None, None)

    # Already lists this path with this digest: nothing to do (the idempotent case).
    if any(p == (digest, rel) for p in map(parsed, existing)):
        return
    # Drop the line naming this same path — a re-measured file leaves a STALE digest
    # behind, and ingest() would then refuse the whole bundle — and re-list it with the
    # current digest. Matched on the parsed path exactly, so a sibling whose name merely
    # ends with rel, or the same basename in another subdirectory, is never touched.
    kept = [l for l in existing if parsed(l)[1] != rel]
    try:
        sums.write_text("".join(l + "\n" for l in kept) + f"{digest}  {rel}\n")
    except OSError as e:
        # R3-2: a read-only or otherwise unwritable SHA256SUMS must fail with a
        # clean, named error (and a distinct exit code), not a raw PermissionError
        # traceback at the end of a multi-hour run.
        raise BenchFailure(
            f"cannot update {sums}: {e.strerror or e} — the bundle's SHA256SUMS must list "
            f"{rel} to stay re-ingestable; make the file writable and re-run", 5) from e


def _safe_rel(f: Path, d: Path) -> str:
    """Relative path that never raises, even when f escapes d."""
    try:
        return str(f.relative_to(d))
    except ValueError:
        return str(f)


def _median(xs: list[Any]) -> float | None:
    v = [x for x in xs if isinstance(x, (int, float)) and not isinstance(x, bool)]
    if not v:
        return None
    v.sort()
    n = len(v)
    return round(v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2, 4)


def _flatten_prefill(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Their prefill lane is {depth: {cold|warm_replay: {ttft_s, tokens_s, cached_tokens}}}."""
    out: dict[str, Any] = {}
    for depth, record in (raw or {}).items():
        try:
            di = int(depth)
        except (TypeError, ValueError):
            continue
        row: dict[str, Any] = {"status": "measured", "extension": di not in BASE_PREFILL_DEPTHS}
        if "skip" in record:
            row.update(status="unsupported", reason=str(record["skip"]))
            out[str(depth)] = row
            continue
        for kind in ("cold", "warm_replay"):
            side = record.get(kind) or {}
            row[kind] = {"ttft_s": side.get("ttft_s"), "tokens_s": side.get("tokens_s"),
                         "cached_tokens_median": _median(side.get("cached_tokens") or [])}
        cold = row.get("cold") or {}
        row["cold_cache_evidence"] = "unverified" if cold.get("cached_tokens_median") else "cached_tokens=0"
        out[str(depth)] = row
    return out


def _flatten_needles(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Their needles lane is {passed,total,pass_rate,wall_s,depths:{depth:{...}|{skip:...}}}."""
    out: dict[str, Any] = {}
    if not raw:
        return out
    for k in ("passed", "total", "pass_rate", "wall_s"):
        if k in raw:
            out[k] = raw[k]
    depths: dict[str, Any] = {}
    for depth, row in (raw.get("depths") or raw).items():
        try:
            di = int(depth)
        except (TypeError, ValueError):
            continue
        if not isinstance(row, dict):
            continue
        d: dict[str, Any] = {"status": "measured", "extension": di not in BASE_NEEDLE_DEPTHS}
        if "skip" in row:
            d.update(status="unsupported", reason=str(row["skip"]))
        else:
            for k in ("passed", "total", "prompt_tokens_median", "wall_s"):
                if k in row:
                    d[k] = row[k]
        depths[str(depth)] = d
    out["depths"] = depths
    return out


def recompute_needles_headline(nd: dict[str, Any]) -> dict[str, Any]:
    """Recompute the needles top-level passed/total/pass_rate/wall_s from the
    measured depths so the headline always equals the sum of what was actually run.

    After the --extended-depths merge the original headline describes only the base
    protocol run while the depths carry the extension rows; a row claiming 12/12
    pass_rate 1.0 while the depths sum to 12/24 is self-inconsistent and must not
    be published.
    """
    if not isinstance(nd, dict):
        return nd
    depths = nd.get("depths") or {}
    passed = total = 0
    wall = 0.0
    have = False
    for row in depths.values():
        # A measured depth is one without a skip and with a passed/total pair.
        if not isinstance(row, dict) or "skip" in row:
            continue
        p, t = row.get("passed"), row.get("total")
        if _num(p) and _num(t):
            passed += int(p)
            total += int(t)
            have = True
        w = row.get("wall_s")
        if _num(w):
            wall += float(w)
    if have:
        nd["passed"] = passed
        nd["total"] = total
        nd["pass_rate"] = round(passed / total, 6) if total else None
        nd["wall_s"] = round(wall, 4)
    return nd


def _flatten_decode(raw: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for workload, row in (raw or {}).items():
        out[workload] = {"tokens_s": row.get("tokens_s"), "last_s": row.get("last_s"),
                         "gate": row.get("gate"), "output_tokens_median": _median(row.get("output_tokens") or [])}
    return out


def _flatten_concurrency(raw: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for level, row in (raw or {}).items():
        out[str(level)] = {"aggregate_tokens_s": row.get("aggregate_tokens_s"),
                           "stream_tokens_s": row.get("stream_tokens_s"),
                           "stream_ttft_s": row.get("stream_ttft_s")}
    return out


def _int_or_none(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def comparability_flags(doc: dict[str, Any], plan: dict[str, Any] | None = None,
                        *, max_num_seqs: int | None = None,
                        extended: dict[str, Any] | None = None,
                        long_decode: dict[str, Any] | None = None) -> list[str]:
    """Flags about *how* this was measured. Deliberately separate from the suite version,
    so a v2 row measured in chat-only portable mode is never compared to a strict one."""
    flags: list[str] = []
    if doc.get("portable"):
        flags.append("chat_only_portable")
    if (doc.get("effort") or "low") != "low":
        flags.append("effort:" + str(doc.get("effort")))
    if max_num_seqs is None:
        # Scheduler concurrency decides whether a long prefill blocks other streams; a row
        # without it cannot be compared on scheduling behaviour at all.
        flags.append("max_num_seqs_unknown")
    lanes = doc.get("lanes") or {}
    for depth, row in (lanes.get("prefill") or {}).items():
        if isinstance(row, dict) and "skip" in row:
            flags.append(f"prefill_skipped:{depth}")
    for depth, row in ((lanes.get("needles") or {}).get("depths") or {}).items():
        if isinstance(row, dict) and "skip" in row:
            flags.append(f"needles_skipped:{depth}")
    fid = lanes.get("fidelity") or {}
    if fid and not fid.get("supported", True):
        flags.append("fidelity_unsupported")
    for lane in sorted(doc.get("errors") or {}):
        flags.append(f"lane_error:{lane}")
    if "concurrency" not in lanes:
        flags.append("concurrency_not_run")
    # bitwidth_extended_depths is derived from the MEASURED DATA, not the plan: a bundle
    # that only ran their protocol depths must not carry the flag. Their raw rows carry no
    # status, so "measured" means: not a skip, and outside their protocol depths.
    meas = doc.get("lanes") or {}
    ext_pre = [d for d, r in (meas.get("prefill") or {}).items()
               if isinstance(r, dict) and "skip" not in r
               and _int_or_none(d) is not None and _int_or_none(d) not in BASE_PREFILL_DEPTHS]
    ext_nd = [d for d, r in ((meas.get("needles") or {}).get("depths") or {}).items()
              if isinstance(r, dict) and "skip" not in r
              and _int_or_none(d) is not None and _int_or_none(d) not in BASE_NEEDLE_DEPTHS]
    # --extended-depths writes the measured extension rows to a separate labelled
    # file (their result.json is never rewritten), so the flag must also be derived
    # from that data, not only from the bundle.
    if extended:
        ext_pre = ext_pre or [d for d, r in (extended.get("prefill") or {}).items()
                               if isinstance(r, dict) and "skip" not in r]
        ext_nd = ext_nd or [d for d, r in ((extended.get("needles") or {}).get("depths") or {}).items()
                            if isinstance(r, dict) and "skip" not in r]
    if ext_pre or ext_nd:
        flags.append("bitwidth_extended_depths")
    # bitwidth_long_decode_lane is derived from the measured data, not the plan:
    # a default-on CLI that then recorded nothing must not flag a row as if the
    # lane ran. (Same rule as bitwidth_extended_depths.)
    if long_decode:
        flags.append("bitwidth_long_decode_lane")
    return sorted(set(flags))


def _clean_submitter(sub: dict[str, Any] | None, red: Redactor) -> dict[str, Any] | None:
    """Scrub a submitter block, but keep the link that proves it (public URL by design).

    Everything else about an outside submission is free text and gets the same treatment as
    the rest of the row. source_url is the one field whose whole purpose is to be followed,
    so it is validated instead of redacted: https, no credentials, no loopback or private
    address, no local hostname.
    """
    if not isinstance(sub, dict):
        return sub
    out = dict(red.deep({k: v for k, v in sub.items() if k != "source_url"}))
    url = sub.get("source_url")
    if url:
        import ipaddress
        parsed = urllib.parse.urlsplit(str(url))
        host = (parsed.hostname or "").lower()
        private = not host or host in ("localhost",) or host.endswith(".local") or host.endswith(".internal")
        if not private:
            try:
                ip = ipaddress.ip_address(host)
                private = ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_unspecified
            except ValueError:
                pass  # not an IP literal; hostname check above is sufficient
        if parsed.scheme != "https" or parsed.username or parsed.password or private:
            raise BenchFailure("provenance.submitter.source_url must be a public https URL with no credentials "
                               f"(host {host or url!r} is not acceptable); describe the source in --description instead", 2)
        out["source_url"] = str(url)
    return out


def ingest(out_dir: Path, *, served_context: int | None, max_num_seqs: int | None = None,
           submitter: dict[str, Any] | None = None, channel: str = "lab",
           long_decode: dict[str, Any] | None = None, plan: dict[str, Any] | None = None,
           notes: str | None = None, extended: dict[str, Any] | None = None,
           extended_json: str | Path | None = None) -> dict[str, Any]:
    """Turn a SparkModelBench run directory into a bitwidth-lb.v1.1 row.

    Works for our own runs and for outside submissions that arrive in their format.
    Raw files are kept as produced; nothing here rewrites them.

    *extended* is the Bitwidth extension-depths block (bitwidth-extended-depths.json):
    its measured prefill/needles rows are merged into the row's measurements in
    memory, and the needles headline is recomputed from the merged depths so the
    published pass rate always equals the sum of the measured depths.

    *extended_json* loads that block from a file (spark-ingest's path). The file's
    sha256 is verified against the bundle's SHA256SUMS before it is merged — the
    same fail-closed rule as every other file in the bundle. A bundle whose
    extension file does not match the sums is refused, not partially merged.
    """
    if extended_json is not None:
        ej = Path(extended_json)
        if not ej.is_file():
            raise BenchFailure(f"{ej}: extension-depths file not found", 2)
        try:
            extended = json.loads(ej.read_text())
        except json.JSONDecodeError as e:
            raise BenchFailure(f"{ej}: not valid JSON: {e}", 2) from e
        if not isinstance(extended, dict):
            raise BenchFailure(f"{ej}: extension-depths block must be a JSON object", 2)
        # Fail closed: the extension file's digest must be listed in the bundle's
        # SHA256SUMS with a matching sha256 — the same rule as every other file in
        # the bundle. A bundle whose extension file does not match the sums is
        # refused, not partially merged. (The row's own SHA256SUMS verification,
        # with --allow-unverified-sums, still applies to the rest of the bundle.)
        ext_sha = sha256_file(ej)
        sums_path = Path(out_dir) / "SHA256SUMS"
        if not sums_path.is_file():
            raise BenchFailure(
                f"{ej}: {sums_path} is missing — the extension-depths file has no "
                "SHA256SUMS proof and the bundle is refused", 2)
        d = Path(out_dir).resolve()
        if not any((m := re.match(r"([0-9a-f]{64})\s+\*?(.+)$", l.strip()))
                   and m.group(1) == ext_sha and (d / m.group(2).strip()).resolve() == ej.resolve()
                   for l in sums_path.read_text().splitlines()):
            raise BenchFailure(
                f"{ej}: sha256 {ext_sha[:12]}… is not listed in {sums_path} — "
                "a tampered or incomplete bundle is refused, not partially merged", 2)
    d = Path(out_dir)
    rp = d / "result.json"
    if not rp.is_file():
        raise BenchFailure(f"{d}: result.json missing; it is the file SparkModelBench writes", 2)
    doc = json.loads(rp.read_text())
    missing = [k for k in ("suite", "protocol", "upstreams", "model", "appliance", "lanes") if k not in doc]
    if missing:
        raise BenchFailure(f"{rp}: not a SparkModelBench result.json (missing {', '.join(missing)})", 2)
    card = d / "CARD.md"
    sums = verify_sums(d)
    app = doc.get("appliance") or {}
    # B4: the bundle's own context_limit is the trusted value. The CLI flag may only
    # lower it (e.g. the operator knows the effective limit is smaller), never raise it.
    bundle_ctx = app.get("context_limit")
    if bundle_ctx is not None and (not isinstance(bundle_ctx, int) or bundle_ctx < 1):
        raise BenchFailure(
            f"bundle appliance.context_limit is {bundle_ctx!r}; it must be a positive integer "
            "or absent. The served context is trusted from the bundle, not from an unchecked CLI flag.", 2)
    if served_context is not None and bundle_ctx is not None and served_context > bundle_ctx:
        raise BenchFailure(
            f"--served-context {served_context} exceeds the bundle's declared context_limit {bundle_ctx}. "
            "The bundle is the trusted source; re-run with a context limit that matches the server.", 2)
    # Their result.json can carry the operator's paths, host names and emails (the appliance
    # metadata is free text, and so are lane error strings). A row is a publishable artifact,
    # so everything except the file fingerprints we compute ourselves goes through the
    # Redactor, the same one the llama.cpp runner scrubs records with.
    red = Redactor(paths=[str(d), str(Path.cwd())])
    clean = red.deep
    meta = {
        "harness": {"name": HARNESS_NAME, "upstream_sha": doc.get("suite"), "pinned_sha": PINNED_SHA,
                    "upstream_url": UPSTREAM_URL, "license": UPSTREAM_LICENSE,
                    "protocol_version": (doc.get("protocol") or {}).get("version"),
                    "upstreams": doc.get("upstreams") or {},
                    "runner_version": f"bitwidth-bench/{__version__}"},
        "model": {"id": doc.get("model"), "repo": app.get("model"), "revision": app.get("model_revision"),
                  "quantisation": app.get("quantisation"), "kv_cache_dtype": app.get("kv_cache_dtype"),
                  "drafter": app.get("drafter")},
        "serving": {"engine": app.get("serving_engine"), "image_digest": app.get("serving_image"),
                    "hardware": app.get("hardware"), "topology": app.get("topology"),
                    "link_speed": app.get("negotiated_link_speed"), "scheduler": app.get("scheduler"),
                    "competing_traffic": app.get("competing_traffic"),
                    "served_context": served_context if served_context is not None else app.get("context_limit"),
                    "max_num_seqs": max_num_seqs, "portable": bool(doc.get("portable")),
                    "effort": doc.get("effort")},
        "trial": doc.get("trial"), "comparison_id": doc.get("comparison_id"),
        "requested": doc.get("requested"),
    }
    measurements = {
        "decode": _flatten_decode(doc.get("lanes", {}).get("decode")),
        "prefill": _flatten_prefill(doc.get("lanes", {}).get("prefill")),
        "needles": _flatten_needles(doc.get("lanes", {}).get("needles")),
        "c4": doc.get("lanes", {}).get("c4") or {},
        "quality": doc.get("lanes", {}).get("quality") or {},
        "fidelity": doc.get("lanes", {}).get("fidelity") or {},
        "concurrency": _flatten_concurrency(doc.get("lanes", {}).get("concurrency")),
    }
    if long_decode:
        measurements["long_decode"] = long_decode
    if extended:
        ext_pre = _flatten_prefill(extended.get("prefill"))
        if ext_pre:
            measurements["prefill"].update(ext_pre)
        ext_nd = _flatten_needles(extended.get("needles"))
        if ext_nd:
            merged = dict(measurements.get("needles") or {})
            merged["depths"] = {**(merged.get("depths") or {}), **(ext_nd.get("depths") or {})}
            for k in ("passed", "total", "pass_rate", "wall_s"):
                if k in ext_nd and k not in merged:
                    merged[k] = ext_nd[k]
            measurements["needles"] = recompute_needles_headline(merged)
    hl = headline_block(measurements)
    row = {
        "schema": ROW_SCHEMA,
        "row_id": None,
        "kind": "sparkmodelbench",
        "suite_version": SUITE_ID,
        "recorded_at": _dt_now(),
        **hl,
        "provenance": {
            "channel": channel,
            "submitter": _clean_submitter(
                submitter or ({"name": "bitwidth-lab", "kind": "lab"} if channel == "lab" else None), red),
            "trust": "bitwidth-verified" if channel == "lab" else "community",
            "notes": clean(notes),
        },
        "metadata": clean(meta),
        "measurements": clean(measurements),
        "comparability": {"flags": comparability_flags(doc, plan, max_num_seqs=max_num_seqs,
                                                        extended=extended, long_decode=long_decode),
                          "suite_version": SUITE_ID,
                          "protocol_version": (doc.get("protocol") or {}).get("version")},
        "raw": {"dir": red.text(d.name) or None, "sha256sums": clean(sums),
                "result_json_sha256": sha256_file(rp),
                "card_md_sha256": sha256_file(card) if card.is_file() else None,
                "files": sorted(({"path": str(f.relative_to(d)), "sha256": sha256_file(f),
                                  "bytes": f.stat().st_size} for f in d.rglob("*") if f.is_file()),
                                key=lambda x: x["path"]),
                "extended_depths_sha256": (sha256_file(d / "bitwidth-extended-depths.json")
                                           if (d / "bitwidth-extended-depths.json").is_file() else None),
                "retention": "keep result.json, CARD.md, SHA256SUMS and bitwidth-extended-depths.json beside this row"},
        "errors": clean(doc.get("errors") or {}),
    }
    row["row_id"] = row_id(row)
    return row


def _measured_depths(meas: dict[str, Any]) -> set[int]:
    """Token depths that actually produced a measured row (not skip/unsupported)."""
    out: set[int] = set()
    for src in ((meas.get("prefill") or {}), (meas.get("long_decode") or {})):
        for depth, r in src.items():
            d = _int_or_none(depth)
            if d is not None and isinstance(r, dict) and r.get("status") == "measured":
                out.add(d)
    for depth, r in ((meas.get("needles") or {}).get("depths") or {}).items():
        d = _int_or_none(depth)
        if d is not None and isinstance(r, dict) and r.get("status") == "measured":
            out.add(d)
    return out


def headline_block(meas: dict[str, Any]) -> dict[str, Any]:
    """Four LC-4 headline fields from the largest measured depth ≥ HEADLINE_MIN_DEPTH.

    decode tok/s comes from the long_decode lane at that depth; TTFT from cold
    prefill (falling back to long_decode TTFT); needle pass is passed/total at
    that depth. A metric that was not measured at the headline depth is null,
    never guessed. Nothing measured at ≥ 262144 → all four fields null (the
    row has no headline and must not be published as one).
    """
    empty = {k: None for k in HEADLINE_FIELDS}
    candidates = {d for d in _measured_depths(meas) if d >= HEADLINE_MIN_DEPTH}
    if not candidates:
        return empty
    depth = max(candidates)
    key = str(depth)
    ld = (meas.get("long_decode") or {}).get(key) or {}
    pre = (meas.get("prefill") or {}).get(key) or {}
    nd = ((meas.get("needles") or {}).get("depths") or {}).get(key) or {}
    decode = ld.get("tokens_s") if isinstance(ld, dict) and ld.get("status") == "measured" else None
    ttft = None
    if isinstance(pre, dict) and pre.get("status") == "measured":
        ttft = (pre.get("cold") or {}).get("ttft_s")
    if not _num(ttft) and isinstance(ld, dict) and ld.get("status") == "measured":
        ttft = ld.get("ttft_s")
    needle = None
    if (isinstance(nd, dict) and nd.get("status") == "measured"
            and _num(nd.get("passed")) and _num(nd.get("total")) and nd["total"]):
        needle = round(float(nd["passed"]) / float(nd["total"]), 6)
    return {
        "headline_context": depth,
        "decode_tok_s_at_headline": decode if _num(decode) else None,
        "ttft_s_at_headline": ttft if _num(ttft) else None,
        "needle_pass_at_headline": needle,
    }


def sort_by_headline(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Default leaderboard order: decode tok/s at headline depth, descending.

    Rows with no headline (null decode) sink. Stable for equal keys.
    """
    def key(r: dict[str, Any]) -> tuple[int, float]:
        v = r.get(HEADLINE_SORT_KEY)
        return (1, float(v)) if _num(v) else (0, 0.0)
    return sorted(rows, key=key, reverse=True)


def _fmt_num(v: Any, digits: int = 3) -> str:
    if not _num(v):
        return "—"
    if isinstance(v, int) or (isinstance(v, float) and v == int(v) and abs(v) >= 10):
        return str(int(v))
    return f"{float(v):.{digits}f}".rstrip("0").rstrip(".")


def _fmt_depth(d: int) -> str:
    if d >= 1_048_576 and d % 1_048_576 == 0:
        return f"{d // 1_048_576}M ({d})"
    if d >= 1024:
        k = d / 1024
        label = f"{int(k)}K" if k == int(k) else f"{k:g}K"
        return f"{label} ({d})"
    return str(d)


def render_report(row: dict[str, Any]) -> str:
    """Bitwidth REPORT.md: long-context table first, short context under Secondary.

    Their CARD.md is left untouched (AGPL harness output). This report is ours and
    is what AgentOS jobs and article writers lead with. See docs/REPORTING.md.
    """
    md = row.get("metadata") or {}
    model = (md.get("model") or {}).get("id") or "unknown-model"
    served = (md.get("serving") or {}).get("served_context")
    meas = row.get("measurements") or {}
    hl_ctx = row.get("headline_context")
    lines: list[str] = []
    lines.append(f"# Long-context headline — {model}")
    lines.append("")
    lines.append("Long context is the performance standard (Wes, 7 Dec 2026). Every report")
    lines.append("leads with 262,144 tokens minimum, plus 512K / 1M where the endpoint served")
    lines.append("them. Short-context decode and multi-stream sit under **Secondary: short")
    lines.append("context**. Numbers below are from this row; they are not a substitute for")
    lines.append("the harness CARD.md.")
    lines.append("")
    if _num(hl_ctx):
        lines.append(f"**Headline depth:** {_fmt_depth(int(hl_ctx))}  ·  "
                     f"decode {_fmt_num(row.get('decode_tok_s_at_headline'))} tok/s  ·  "
                     f"TTFT {_fmt_num(row.get('ttft_s_at_headline'))} s  ·  "
                     f"needle pass {_fmt_num(row.get('needle_pass_at_headline'), 4)}")
    else:
        lines.append("**No headline.** Nothing was measured at depth ≥ 262,144. This row must "
                     "not be published as a long-context result.")
    if _num(served):
        lines.append(f"**Served context:** {int(served):,}  ·  **max_num_seqs:** "
                     f"{(md.get('serving') or {}).get('max_num_seqs') or 'unknown'}")
    lines.append("")
    lines.append("## Long context")
    lines.append("")
    lines.append("| depth | TTFT (s) | prefill tok/s | decode tok/s | needle pass |")
    lines.append("|-------|----------|---------------|--------------|-------------|")
    depths: set[int] = set()
    for src in ((meas.get("prefill") or {}), (meas.get("long_decode") or {})):
        for k in src:
            d = _int_or_none(k)
            if d is not None and d >= LONG_DEPTH_MIN:
                depths.add(d)
    for k in ((meas.get("needles") or {}).get("depths") or {}):
        d = _int_or_none(k)
        if d is not None and d >= LONG_DEPTH_MIN:
            depths.add(d)
    # Always show the canonical long-context ladder so 512K/1M appear even when
    # unsupported, rather than disappearing from the table.
    depths.update(d for d in (*LONG_DECODE_DEPTHS, *EXT_PREFILL_DEPTHS, 262_144) if d >= LONG_DEPTH_MIN)
    for d in sorted(depths):
        key = str(d)
        pre = (meas.get("prefill") or {}).get(key) or {}
        ld = (meas.get("long_decode") or {}).get(key) or {}
        nd = ((meas.get("needles") or {}).get("depths") or {}).get(key) or {}
        mark = " ← headline" if _num(hl_ctx) and d == int(hl_ctx) else ""
        ttft = "—"
        pret = "—"
        if isinstance(pre, dict) and pre.get("status") == "measured":
            ttft = _fmt_num((pre.get("cold") or {}).get("ttft_s"))
            pret = _fmt_num((pre.get("cold") or {}).get("tokens_s"))
        elif isinstance(pre, dict) and pre.get("status") in ("unsupported", "skipped", "error"):
            ttft = pre.get("status") or "—"
        if ttft == "—" and isinstance(ld, dict) and ld.get("status") == "measured":
            ttft = _fmt_num(ld.get("ttft_s"))
        dec = "—"
        if isinstance(ld, dict) and ld.get("status") == "measured":
            dec = _fmt_num(ld.get("tokens_s"))
        elif isinstance(ld, dict) and ld.get("status") in ("unsupported", "skipped", "error"):
            dec = ld.get("status") or "—"
        needle = "—"
        if isinstance(nd, dict) and nd.get("status") == "measured" and _num(nd.get("passed")) and _num(nd.get("total")):
            needle = f"{int(nd['passed'])}/{int(nd['total'])}"
        elif isinstance(nd, dict) and nd.get("status") in ("unsupported", "skipped", "error"):
            needle = nd.get("status") or "—"
        lines.append(f"| {_fmt_depth(d)}{mark} | {ttft} | {pret} | {dec} | {needle} |")
    lines.append("")
    flags = (row.get("comparability") or {}).get("flags") or []
    if flags:
        lines.append("Comparability flags: `" + "`, `".join(flags) + "`.")
        lines.append("")
    lines.append("## Secondary: short context")
    lines.append("")
    lines.append("Short-context decode (RigMark short prompts) and multi-stream numbers are")
    lines.append("secondary. They must not lead a report, a leaderboard row, or an article.")
    lines.append("")
    dec = meas.get("decode") or {}
    if dec:
        lines.append("### Decode (short prompts)")
        lines.append("")
        lines.append("| workload | tok/s | time to last (s) |")
        lines.append("|----------|-------|------------------|")
        for name, rec in dec.items():
            if not isinstance(rec, dict):
                continue
            lines.append(f"| {name} | {_fmt_num(rec.get('tokens_s'))} | {_fmt_num(rec.get('last_s'))} |")
        lines.append("")
    conc = meas.get("concurrency") or {}
    if conc:
        lines.append("### Multi-stream")
        lines.append("")
        lines.append("| streams | aggregate tok/s | per-stream tok/s | per-stream TTFT (s) |")
        lines.append("|---------|-----------------|------------------|---------------------|")
        for name, rec in conc.items():
            if not isinstance(rec, dict):
                continue
            lines.append(f"| {name} | {_fmt_num(rec.get('aggregate_tokens_s'))} | "
                         f"{_fmt_num(rec.get('stream_tokens_s'))} | {_fmt_num(rec.get('stream_ttft_s'))} |")
        lines.append("")
    c4 = meas.get("c4") or {}
    if c4:
        lines.append("C4 (staggered four-stream field guide) was run; see CARD.md / measurements.c4.")
        lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"schema `{row.get('schema')}`  ·  suite `{row.get('suite_version')}`  ·  "
                 f"row `{row.get('row_id')}`  ·  see docs/REPORTING.md")
    lines.append("")
    return "\n".join(lines)


def row_id(row: dict[str, Any]) -> str:
    """Deterministic id: same inputs, same id, so a re-import does not duplicate a row."""
    md = row.get("metadata") or {}
    # R3-1: the extension-depths fingerprint participates in the id, so a bundle with
    # 512K/1M rows and one without can never collide under the same row_id.
    src = "|".join([str(row.get("kind")), str((md.get("model") or {}).get("id")),
                    str((md.get("harness") or {}).get("upstream_sha")), str(md.get("trial")),
                    str((row.get("raw") or {}).get("result_json_sha256"))[:16],
                    str((row.get("raw") or {}).get("extended_depths_sha256"))])
    return "lb-" + hashlib.sha256(src.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- extended depths (B2)
# The 512K/1M prefill and needles depths are Bitwidth extensions. They are measured with
# the same bench functions their run.py uses, so the numbers are produced by the pinned
# harness code, not hand-written. Depths above the context limit are recorded unsupported.


def measure_extended_prefill(base_url: str, model: str, context_limit: int | None, *,
                             depths: tuple[int, ...] = EXT_PREFILL_DEPTHS,
                             pairs: int = 3, comparison_id: str = "bitwidth-extended",
                             log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Measure prefill at Bitwidth extension depths using their bench.run_prefill.

    Returns the same shape as their run.py prefill lane: {depth: {cold|warm_replay: {...}}}.
    Depths above context_limit are recorded unsupported with a reason.
    """
    from . import ms_client  # noqa: F401  (ensures the module is importable)
    import sys as _sys
    _sys.path.insert(0, str(Path(VENDOR_DIR) / "upstream" / "rigmark"))
    import bench as _bench  # type: ignore[import-untyped]

    write = log or (lambda m: None)
    base = _bench.validate_base_url(base_url)
    client = _bench.Client(base, os.getenv("OPENAI_API_KEY", ""), 1800)
    prompts, _ = _bench.load_prompts(Path(VENDOR_DIR) / "upstream" / "rigmark" / "prompts.json")
    out: dict[str, Any] = {}
    for depth in depths:
        st, why = _depth_supported(int(depth), context_limit, PREFILL_RESERVE)
        if st != "planned":
            out[str(depth)] = {"skip": why}
            write(f"extended_prefill/{depth}: unsupported — {why}")
            continue
        try:
            record = _bench.run_prefill(client, model, prompts, [int(depth)], pairs, comparison_id)[str(depth)]
            out[str(depth)] = {k: {"ttft_s": v["ttft_seconds"]["median"],
                                   "tokens_s": v["effective_prefill_tokens_per_second"]["median"],
                                   "cached_tokens": [r["cached_prompt_tokens"] for r in v["runs"]]}
                               for k, v in record.items()}
            write(f"extended_prefill/{depth}: measured")
        except (RuntimeError, ValueError, KeyError, OSError) as exc:
            out[str(depth)] = {"skip": f"measurement error: {str(exc)[:200]}"}
            write(f"extended_prefill/{depth}: error — {str(exc)[:100]}")
    return out


def measure_extended_needles(base_url: str, model: str, context_limit: int | None, *,
                             depths: dict[int, int] | None = None,
                             effort: str = "low",
                             log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Measure needles at Bitwidth extension depths using their needles.run_needles.

    Returns the same shape as their run.py needles lane: {passed, total, pass_rate, wall_s, depths}.
    Depths above context_limit are recorded unsupported with a reason.
    """
    import sys as _sys
    _sys.path.insert(0, str(Path(VENDOR_DIR)))
    _sys.path.insert(0, str(Path(VENDOR_DIR) / "upstream" / "rigmark"))
    import needles as _needles  # type: ignore[import-untyped]
    from bench import normalise_base_url  # type: ignore[import-untyped]

    write = log or (lambda m: None)
    # _needles._ask appends "/v1/chat/completions" itself, so it needs the server ROOT.
    # Callers pass the OpenAI base URL (…/v1), which would produce /v1/v1/… and make
    # every extended-needle request fail instantly as a 0/6 "measurement". Same
    # normalisation measure_extended_prefill gets via _bench.validate_base_url.
    base_url = normalise_base_url(base_url)
    ext_depths = depths or EXT_NEEDLE_DEPTHS
    prot = protocol()
    nd_settings = prot.get("needles", {})
    max_tokens = int(nd_settings.get("max_tokens", 2048))

    # Build a settings dict with only the extension depths we want to measure.
    ext_specs = [{"depth": d, "rows": r} for d, r in sorted(ext_depths.items())]
    ext_settings = {**nd_settings, "depths": ext_specs}

    try:
        summary, _raw = _needles.run_needles(
            base_url, model, os.getenv("OPENAI_API_KEY", ""),
            context_limit, effort, ext_settings)
        # Their run_needles counts a request that RAISED as a failed retrieval: passed=0,
        # total=6, prompt_tokens=None. A depth where every request errored therefore looks
        # exactly like a model that read 524K tokens and answered nothing — a fabricated
        # quality number, and it poisons needle_pass_at_headline. Use their per-case error
        # records (raw["cases"]) to tell "the model failed retrieval" from "no request ever
        # reached the model", and record the latter as a measurement error. A depth whose
        # cases all returned content but no usage still counts as measured, so a server
        # that omits `usage` is not silently disqualified. (Their files are never edited;
        # this is our labelled extension lane.)
        cases_by_depth: dict[str, list[dict[str, Any]]] = {}
        for c in (_raw or {}).get("cases") or []:
            cases_by_depth.setdefault(str(c.get("depth")), []).append(c)
        depths = summary.get("depths") or {}
        for dkey, row in list(depths.items()):
            if not isinstance(row, dict) or "skip" in row:
                continue
            cs = cases_by_depth.get(dkey) or []
            if cs and all(c.get("error") for c in cs):
                why = str(next((c.get("error") for c in cs if c.get("error")), ""))[:160]
                depths[dkey] = {"skip": f"measurement error: all {len(cs)} requests at depth "
                                        f"{dkey} failed — {why} (not a retrieval failure; check the "
                                        "real prompt size against the served context before re-running)"}
                write(f"extended_needles/{dkey}: reclassified 0/{row.get('total')} as measurement "
                      f"error — every request failed: {why[:80]}")
        summary = recompute_needles_headline({**summary, "depths": depths})
        write(f"extended_needles: measured {summary.get('passed')}/{summary.get('total')}")
        return summary
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        # If the whole run fails, record each depth as unsupported.
        out: dict[str, Any] = {"passed": 0, "total": 0, "pass_rate": None, "wall_s": 0.0, "depths": {}}
        for d in ext_depths:
            st, why = _depth_supported(int(d), context_limit, max_tokens)
            if st != "planned":
                out["depths"][str(d)] = {"skip": why}
            else:
                out["depths"][str(d)] = {"skip": f"measurement error: {str(exc)[:200]}"}
        write(f"extended_needles: all depths unsupported — {str(exc)[:100]}")
        return out


# ---------------------------------------------------------------- long-context decode
# LC-2 fold-in: SparkModelBench measures decode only on RigMark's short prompts and
# prefill only at long depth. Nothing in their suite reports decode tok/s or TTFT *at*
# 128K/256K/512K/1M, which is what a long-context user actually feels. This lane is ours.


def run_long_decode(base_url: str, model: str, served_context: int | None, *,
                    depths: tuple[int, ...] = LONG_DECODE_DEPTHS, gen_tokens: int = LONG_DECODE_TOKENS,
                    rounds: int = 3, seed: int = 1, timeout_s: float = 1800.0,
                    allow_remote: bool = False, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Decode tok/s and TTFT at long depth, with a recorded 'unsupported' above the served context.

    Prompts are built from /tokenize token ids when the server offers it (exact depth),
    otherwise from deterministic filler text; the mode is recorded either way.
    """
    from . import ms_client

    write = log or (lambda m: None)
    ep = ms_client.Endpoint(base_url, allow_remote=allow_remote)
    out: dict[str, Any] = {}
    for depth in depths:
        st, why = _status_for(int(depth), served_context, gen_tokens)
        if st != "planned":
            out[str(depth)] = {"status": "unsupported", "reason": why, "extension": True}
            continue
        rows: list[dict[str, Any]] = []
        mode = "text"
        for r in range(rounds):
            pf = ms_client.PromptFactory(ep, model, int(depth), seed=seed + r)
            mode = pf.mode
            body = {"model": model, "prompt": pf.make(f"lc-{depth}-{r}"), "max_tokens": gen_tokens,
                    "temperature": 0.0, "ignore_eos": True, "stream": True,
                    "stream_options": {"include_usage": True}, "seed": seed + r}
            t0 = time.time()
            try:
                rec = ms_client.stream_one(ep, body, timeout_s)
            except OSError as exc:
                rows.append({"run": r + 1, "error": str(exc)[:200]})
                continue
            # Same definition RigMark uses: TTFT from send to first measurable event,
            # decode rate over the first-to-last chunk window, (n_out - 1) numerator.
            ttft = (round(rec["t_first"] - rec["t_send"], 6)
                    if rec.get("t_first") is not None and rec.get("t_send") is not None else None)
            n_out = rec.get("n_out")
            window = (rec["t_end"] - rec["t_first"]
                      if rec.get("t_end") is not None and rec.get("t_first") is not None else None)
            rate = (round((n_out - 1) / window, 3) if isinstance(n_out, int) and n_out > 1
                    and window is not None and window > 0 else None)
            rows.append({"run": r + 1, "ok": bool(rec.get("ok")), "ttft_s": ttft,
                         "prompt_tokens": rec.get("n_in"), "completion_tokens": n_out,
                         "decode_tokens_s": rate, "chunks": rec.get("chunks"),
                         "wall_s": round(time.time() - t0, 2), "error": rec.get("error")})
        ok = [x for x in rows if x.get("ok") and _num(x.get("decode_tokens_s"))]
        out[str(depth)] = {
            "status": "measured" if ok else "error",
            "reason": None if ok else "no usable sample: " + str(next((x.get("error") for x in rows if x.get("error")), "no output")),
            "extension": True, "prompt_mode": mode, "gen_tokens": gen_tokens, "rounds": rounds,
            "tokens_s": _median([x["decode_tokens_s"] for x in ok]) if ok else None,
            "ttft_s": _median([x["ttft_s"] for x in ok if _num(x.get("ttft_s"))]) if ok else None,
            "prompt_tokens_median": _median([x["prompt_tokens"] for x in ok if _num(x.get("prompt_tokens"))]) if ok else None,
            "runs": rows,
        }
        write(f"long_decode/{depth}: " + (f"{out[str(depth)]['tokens_s']} tok/s" if ok else out[str(depth)]["reason"]))
    return out


# ---------------------------------------------------------------- validation
# Hand-rolled so the runner stays dependency-free. schema/leaderboard.v1.schema.json is
# the contract the API validates against with jsonschema.

_REQUIRED = {
    "schema": str, "row_id": str, "kind": str, "suite_version": str, "recorded_at": str,
    "provenance": dict, "metadata": dict, "measurements": dict, "comparability": dict, "raw": dict,
}
_KINDS = {"sparkmodelbench", "bitwidth-suite"}
_CHANNELS = {"lab", "community", "import"}
_TRUST = {"bitwidth-verified", "community", "unverified"}
_DEPTH_STATUS = {"measured", "planned", "unsupported", "skipped", "error"}


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_row(row: dict[str, Any]) -> list[str]:
    """Return a list of human-readable problems. Empty list means the row is importable."""
    errs: list[str] = []
    if not isinstance(row, dict):
        return ["row is not an object"]
    for k, t in _REQUIRED.items():
        if k not in row:
            errs.append(f"missing {k}")
        elif not isinstance(row[k], t):
            errs.append(f"{k} must be {t.__name__}")
    if row.get("schema") not in ROW_SCHEMAS:
        errs.append(f"schema must be one of {', '.join(ROW_SCHEMAS)}, got {row.get('schema')!r}")
    if row.get("kind") not in _KINDS:
        errs.append(f"kind must be one of {sorted(_KINDS)}")
    if not re.fullmatch(r"lb-[0-9a-f]{16}", str(row.get("row_id"))):
        errs.append("row_id must match lb-[0-9a-f]{16}")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T[0-9:]+Z", str(row.get("recorded_at"))):
        errs.append("recorded_at must be a UTC ISO-8601 string")

    prov = row.get("provenance") or {}
    if prov.get("channel") not in _CHANNELS:
        errs.append(f"provenance.channel must be one of {sorted(_CHANNELS)}")
    if prov.get("trust") not in _TRUST:
        errs.append(f"provenance.trust must be one of {sorted(_TRUST)}")
    sub = prov.get("submitter")
    if not isinstance(sub, dict) or not str(sub.get("name") or "").strip():
        errs.append("provenance.submitter.name is required (who stands behind this row)")

    md = row.get("metadata") or {}
    har = md.get("harness") or {}
    if row.get("kind") == "sparkmodelbench":
        if not re.fullmatch(r"[0-9a-f]{40}", str(har.get("upstream_sha"))):
            errs.append("metadata.harness.upstream_sha must be the 40-hex SparkModelBench commit that ran")
        if har.get("upstream_sha") != PINNED_SHA:
            errs.append(f"metadata.harness.upstream_sha {har.get('upstream_sha')} is not the pinned {PINNED_SHA}")
        if not isinstance(har.get("protocol_version"), int):
            errs.append("metadata.harness.protocol_version is required (suite comparability)")
        if not re.fullmatch(r"[0-9a-f]{40}", str((har.get("upstreams") or {}).get("rigmark"))):
            errs.append("metadata.harness.upstreams.rigmark pin is required")
        # The nested MIT tools produce the numbers, so their pins are part of the contract.
        # Their result.json keys upstreams by directory basename ("rigmark", "rigmark-quality").
        for name, want in NESTED_PINS_BASE.items():
            got = (har.get("upstreams") or {}).get(name)
            if got != want:
                errs.append(f"metadata.harness.upstreams.{name} {got} is not the pinned {want}")
    if not str((md.get("model") or {}).get("id") or "").strip():
        errs.append("metadata.model.id is required")
    serv = md.get("serving") or {}
    ctx = serv.get("served_context")
    if ctx is not None and (not _num(ctx) or ctx < 1):
        errs.append("metadata.serving.served_context must be a positive integer")
    if row.get("kind") == "sparkmodelbench" and ctx is None:
        errs.append("metadata.serving.served_context is required for a sparkmodelbench row "
                    "(the bundle's context_limit is the trusted value; null is not acceptable)")
    if row.get("kind") == "sparkmodelbench" and _num(ctx) and ctx < recommended_context():
        errs.append(f"metadata.serving.served_context {ctx} is below the required minimum "
                    f"{recommended_context()} (recommended_context: RigMark checks depth + reserve)")
    if serv.get("max_num_seqs") is not None and not _num(serv["max_num_seqs"]):
        errs.append("metadata.serving.max_num_seqs must be a number when recorded")

    meas = row.get("measurements") or {}
    for depth, r in (meas.get("prefill") or {}).items():
        if not re.fullmatch(r"\d+", str(depth)):
            errs.append(f"measurements.prefill key {depth!r} must be a token depth")
        if r.get("status") not in _DEPTH_STATUS:
            errs.append(f"measurements.prefill[{depth}].status must be one of {sorted(_DEPTH_STATUS)}")
        if r.get("status") == "unsupported" and not r.get("reason"):
            errs.append(f"measurements.prefill[{depth}] is unsupported without a recorded reason")
        if r.get("status") == "measured":
            for side in ("cold", "warm_replay"):
                if not _num((r.get(side) or {}).get("ttft_s")):
                    errs.append(f"measurements.prefill[{depth}].{side}.ttft_s is required for a measured depth")
    nd = meas.get("needles") or {}
    for depth, r in (nd.get("depths") or {}).items():
        if r.get("status") not in _DEPTH_STATUS:
            errs.append(f"measurements.needles.depths[{depth}].status must be one of {sorted(_DEPTH_STATUS)}")
        if r.get("status") == "unsupported" and not r.get("reason"):
            errs.append(f"measurements.needles.depths[{depth}] is unsupported without a recorded reason")
        if r.get("status") == "measured" and not (_num(r.get("passed")) and _num(r.get("total"))):
            errs.append(f"measurements.needles.depths[{depth}] needs passed and total for a measured depth")
    # N-B: the headline must equal the sum of the measured depths. A row that claims
    # 12/12 pass_rate 1.0 while the depths sum to 12/24 is self-inconsistent.
    _meas_nd = [r for r in (nd.get("depths") or {}).values()
                if isinstance(r, dict) and r.get("status") == "measured"
                and _num(r.get("passed")) and _num(r.get("total"))]
    if _meas_nd:
        _sp = sum(int(r["passed"]) for r in _meas_nd)
        _st = sum(int(r["total"]) for r in _meas_nd)
        if _num(nd.get("passed")) and int(nd["passed"]) != _sp:
            errs.append(f"measurements.needles.passed {nd['passed']} does not equal the sum of measured depths ({_sp})")
        if _num(nd.get("total")) and int(nd["total"]) != _st:
            errs.append(f"measurements.needles.total {nd['total']} does not equal the sum of measured depths ({_st})")
    for depth, r in (meas.get("long_decode") or {}).items():
        if r.get("status") not in _DEPTH_STATUS:
            errs.append(f"measurements.long_decode[{depth}].status must be one of {sorted(_DEPTH_STATUS)}")
        if r.get("status") == "measured" and not _num(r.get("tokens_s")):
            errs.append(f"measurements.long_decode[{depth}].tokens_s is required for a measured depth")

    # LC-4: v1.1 rows must carry a headline taken from the largest measured depth
    # ≥ 262144. A v1 row (already published) is not required to have one.
    if row.get("schema") in ROW_SCHEMAS and row.get("schema") != "bitwidth-lb.v1":
        hl = row.get("headline_context")
        if not _num(hl) or int(hl) < HEADLINE_MIN_DEPTH:
            errs.append("headline_context is required on a bitwidth-lb.v1.1 row "
                        f"(largest measured depth ≥ {HEADLINE_MIN_DEPTH}); this row has no "
                        "headline and must not be published as one")
        else:
            derived = headline_block(meas)
            if derived.get("headline_context") != int(hl):
                errs.append(f"headline_context {hl} does not match the largest measured "
                            f"depth ≥ {HEADLINE_MIN_DEPTH} ({derived.get('headline_context')})")
            for k in HEADLINE_FIELDS:
                if k not in row:
                    errs.append(f"{k} is required on a bitwidth-lb.v1.1 row")

    comp = row.get("comparability") or {}
    if not isinstance(comp.get("flags"), list) or any(not isinstance(f, str) for f in comp.get("flags") or []):
        errs.append("comparability.flags must be a list of strings")
    if comp.get("suite_version") != row.get("suite_version"):
        errs.append("comparability.suite_version must equal the row's suite_version")

    raw = row.get("raw") or {}
    if not re.fullmatch(r"[0-9a-f]{64}", str(raw.get("result_json_sha256"))):
        errs.append("raw.result_json_sha256 is required (the ingested file must be fingerprinted)")
    if not isinstance(raw.get("sha256sums"), dict) or "verified" not in raw.get("sha256sums", {}):
        errs.append("raw.sha256sums.verified is required (their SHA256SUMS must be checked, never assumed)")
    return errs


def _dt_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
