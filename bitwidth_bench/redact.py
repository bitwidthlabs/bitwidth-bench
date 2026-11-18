"""Strip hostnames, usernames, file paths, IPs and emails before upload."""
from __future__ import annotations

import getpass
import os
import re
import socket
from typing import Any, Iterable

_ABS_POSIX = re.compile(r"(?<![\w.])(?:~/|/)(?:[\w.@+-]+/)*[\w.@+-]+")
_WIN = re.compile(r"\b[A-Za-z]:\\(?:[^\\\s\"'<>|]+\\?)*")
_UNC = re.compile(r"\\\\[^\s\"'<>|]+")
_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IPV6 = re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{0,4}\b")
# Linear: starts only at a token boundary (lookbehind) and every part is bounded.
_EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){0,8}\.[A-Za-z]{2,24}(?![A-Za-z])"
)
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>\"'`]+", re.I)


def local_identifiers() -> list[str]:
    """Host and user names of this machine, longest first."""
    names: set[str] = set()
    for fn in (socket.gethostname, socket.getfqdn):
        try:
            v = fn()
        except Exception:  # pragma: no cover
            v = ""
        if v:
            names.add(v)
            names.add(v.split(".")[0])
    for v in (os.environ.get("USER"), os.environ.get("LOGNAME"), os.environ.get("USERNAME"), os.environ.get("COMPUTERNAME")):
        if v:
            names.add(v)
    try:
        names.add(getpass.getuser())
    except Exception:  # pragma: no cover
        pass
    return sorted((n for n in names if n and len(n) >= 3 and n.lower() not in {"localhost", "root"}), key=len, reverse=True)


class Redactor:
    def __init__(self, identifiers: Iterable[str] | None = None, paths: Iterable[str] | None = None):
        ids = list(identifiers if identifiers is not None else local_identifiers())
        self._ids = [re.compile(r"(?<![\w-])" + re.escape(i) + r"(?![\w-])", re.I) for i in ids if i]
        home = os.path.expanduser("~")
        extra = [p for p in (paths or []) if p]
        self._paths = sorted({p for p in [home, *extra] if p and p not in ("/", "")}, key=len, reverse=True)

    def text(self, s: str, *, keep_urls: bool = False) -> str:
        if not isinstance(s, str):
            return s
        out = s
        out = _EMAIL.sub("[email]", out)
        if not keep_urls:
            out = _URL.sub("[link]", out)
        out = _UNC.sub("[path]", out)
        out = _WIN.sub(lambda m: _keep_gguf(m.group(0), "\\"), out)
        out = _ABS_POSIX.sub(lambda m: _keep_gguf(m.group(0), "/"), out)
        out = _IPV4.sub("[ip]", out)
        out = _IPV6.sub("[ip]", out)
        for p in self._paths:
            out = out.replace(p, "[path]")
        for rx in self._ids:
            out = rx.sub("[redacted]", out)
        return out

    def deep(self, value: Any, key: str | None = None) -> Any:
        if isinstance(value, str):
            if key == "model_filename":
                return os.path.basename(value.replace("\\", "/"))
            return self.text(value)
        if isinstance(value, list):
            return [self.deep(v, key) for v in value]
        if isinstance(value, dict):
            return {k: self.deep(v, k) for k, v in value.items()}
        return value


def _keep_gguf(m: str, sep: str) -> str:
    base = m.rstrip(sep).split(sep)[-1]
    # A bare "/x" with one segment could be an option or a ratio; only strip real paths.
    if sep == "/" and m.count("/") < 2 and not m.startswith("~"):
        return m
    return base if base.lower().endswith(".gguf") else "[path]"
