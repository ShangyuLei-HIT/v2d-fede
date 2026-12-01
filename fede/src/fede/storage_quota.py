"""Recognize durable native-child Public quota failures before another dispatch.

A child can fail a large media write while still managing to write a small JSON
receipt. Missing a host-side OSError must not turn that event into another root.
Only explicit EDQUOT/errno122 operating-system evidence is classified here.
"""
from __future__ import annotations

import errno
import hashlib
import json
import re
from pathlib import Path

_QUOTA = re.compile(rb"(?:\[Errno\s+122\]|\berrno\s*[=:]\s*122\b|\bEDQUOT\b|Disk quota exceeded)", re.IGNORECASE)
_LOGS = ("worker.log", "native.log", "program.stderr", "stderr.log", "stdout.log", "native.stderr")


def _typed(value):
    if isinstance(value, dict):
        if value.get("errno") == errno.EDQUOT or value.get("error_code") == "EDQUOT":
            return True
        return any(_typed(child) for child in value.values())
    if isinstance(value, (list, tuple)):
        return any(_typed(child) for child in value)
    if isinstance(value, str):
        return bool(_QUOTA.search(value.encode("utf-8")))
    return False


def native_quota_evidence(directory, raw=None):
    """Return the existing evidence locator without attempting any new writes."""
    directory = Path(directory)
    if raw is not None and _typed(raw):
        return {"kind": "native_receipt_explicit_edquot", "errno": errno.EDQUOT,
                "native_directory": str(directory)}
    for name in ("result.json", "supervisor_result.json", "supervisor_receipt.json", "lifecycle.json"):
        path = directory / name
        if path.is_file():
            try:
                value = json.loads(path.read_bytes())
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if _typed(value):
                return {"kind": "native_receipt_explicit_edquot", "errno": errno.EDQUOT, "path": str(path)}
    for name in _LOGS:
        path = directory / name
        if path.is_file():
            with path.open("rb") as stream:
                for number, line in enumerate(stream, 1):
                    if _QUOTA.search(line):
                        return {"kind": "native_log_explicit_edquot", "errno": errno.EDQUOT,
                                "path": str(path), "line": number,
                                "line_sha256": "sha256:" + hashlib.sha256(line).hexdigest()}
    return None


def raise_if_native_quota(directory, raw=None):
    evidence = native_quota_evidence(directory, raw)
    if evidence:
        error = OSError(errno.EDQUOT, "native child reported Public storage quota exhaustion; further dispatch prohibited")
        error.native_quota_evidence = evidence
        raise error
