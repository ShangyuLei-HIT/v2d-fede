"""Measured provider service waits, separate from native execution wall time.

The black-box provider cannot distinguish queue, network and model service
latency. The entire synchronous call is therefore one measured infrastructure
wait. Only host code owns this clock; generated programs never receive it.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import tempfile
import time
from contextlib import contextmanager
from collections.abc import Mapping

POLICY = {"mode": "exclude_from_execution_wall_v1"}
SCHEMA = "fede.eal.provider_wait_clock.v1"
LATENCY_SCOPE = "undifferentiated queue/network/model service latency"


def validate_provider_wait_policy(value):
    if value is None:
        return None
    if not isinstance(value, Mapping) or dict(value) != POLICY:
        raise ValueError("provider_wait_policy must explicitly select exclude_from_execution_wall_v1")
    return dict(POLICY)


def process_identity(pid=None):
    pid = os.getpid() if pid is None else pid
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": pid, "start_ticks": int(fields[19]),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}


def _finite_time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def interval_seconds(intervals, *, beginning=None, ending=None):
    """Union duration clipped to one phase; nested waits never count twice."""
    lower = 0. if beginning is None else beginning
    upper = math.inf if ending is None else ending
    spans = sorted((max(lower, row[0]), min(upper, row[1])) for row in intervals
                   if min(upper, row[1]) > max(lower, row[0]))
    duration, tail = 0., -math.inf
    for start, end in spans:
        duration += max(0., end - max(start, tail))
        tail = max(tail, end)
    return duration


class ProviderWaitClock:
    def __init__(self, *, budget_hash, policy_started_monotonic, clock=time.monotonic, output=None):
        self.budget_hash, self.policy_started_monotonic = budget_hash, policy_started_monotonic
        self.clock, self.output = clock, None if output is None else Path(output)
        self.owner, self.intervals, self.active_interval = process_identity(), [], None
        self.depth, self.sequence = 0, 0

    def bind_output(self, root):
        wanted = Path(root) / "provider_wait"
        if self.output is not None and self.output.resolve() != wanted.resolve():
            raise ValueError("provider wait clock cannot switch physical root")
        self.output = wanted

    def snapshot(self, *, now=None):
        now = self.clock() if now is None else now
        spans = [(row["started_monotonic"], row["ended_monotonic"]) for row in self.intervals]
        completed = interval_seconds(spans)
        if self.active_interval is not None:
            spans.append((self.active_interval["started_monotonic"], now))
        total = interval_seconds(spans)
        return {"schema": SCHEMA, "budget_hash": self.budget_hash, "owner": copy.deepcopy(self.owner),
            "policy_started_monotonic": self.policy_started_monotonic, "updated_monotonic": now,
            "completed_wait_seconds": completed, "provider_wait_seconds": total,
            "active_wait_seconds": total - completed, "intervals": copy.deepcopy(self.intervals),
            "active_interval": copy.deepcopy(self.active_interval), "latency_scope": LATENCY_SCOPE}

    def elapsed(self, *, beginning=None, ending=None):
        now = self.clock() if ending is None else ending
        rows = [(row["started_monotonic"], row["ended_monotonic"]) for row in self.intervals]
        if self.active_interval is not None:
            rows.append((self.active_interval["started_monotonic"], now))
        return interval_seconds(rows, beginning=beginning, ending=now)

    def _publish(self, kind, row):
        if self.output is None:
            return
        self.output.mkdir(parents=True, exist_ok=True)
        event = {"schema": SCHEMA, "budget_hash": self.budget_hash, "owner": self.owner,
                 "event": kind, **row}
        with (self.output / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        fd, name = tempfile.mkstemp(prefix=".status-", dir=self.output)
        with os.fdopen(fd, "w") as stream:
            json.dump(self.snapshot(), stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, self.output / "status.json")
        directory_fd = os.open(self.output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    @contextmanager
    def wait(self, *, kind="provider_call", request_id=None):
        outer = self.depth == 0
        if outer:
            self.sequence += 1
            self.active_interval = {"interval_id": self.sequence, "started_monotonic": self.clock(),
                                    "kind": kind, "request_id": request_id}
            # Dispatch only after durable start evidence is available.
            self._publish("started", self.active_interval)
        self.depth += 1
        error = None
        try:
            yield self
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            self.depth -= 1
            if outer:
                row = {**self.active_interval, "ended_monotonic": self.clock(),
                       "outcome": "failed" if error else "returned", "error_type": error}
                self.intervals.append(row)
                self.active_interval = None
                self._publish("ended", row)


def read_provider_wait_clock(root, budget_hash, *, now=None, identity=None, beginning=None, ending=None):
    """Read only verified host-owned intervals; missing/corrupt state earns no time.

    A live interval requires the exact currently running process identity. A
    completed interval may outlive its worker, within the same monotonic boot.
    Optional bounds return the union overlap with a single watchdog phase.
    """
    now = time.monotonic() if now is None else now
    fallback = {"schema": SCHEMA, "valid": False, "status": "invalid", "provider_wait_seconds": 0.,
                "total_provider_wait_seconds": 0., "completed_wait_seconds": 0.,
                "active_wait_seconds": 0., "intervals": [], "active_interval": None}
    try:
        value = json.loads((Path(root) / "provider_wait/status.json").read_text())
    except FileNotFoundError:
        return {**fallback, "status": "missing"}
    except (OSError, ValueError, TypeError):
        return fallback
    try:
        if value.get("schema") != SCHEMA or value.get("budget_hash") != budget_hash:
            raise ValueError("wait clock identity changed")
        owner = value["owner"]
        if set(owner) != {"pid", "start_ticks", "boot_id"} or any(
                type(owner[key]) is not int or owner[key] <= 0 for key in ("pid", "start_ticks")):
            raise ValueError("invalid wait clock owner")
        if identity is not None and owner != identity:
            raise ValueError("wait clock worker differs")
        if owner["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip():
            raise ValueError("wait clock belongs to a different monotonic boot")
        try:
            state = Path(f"/proc/{owner['pid']}/stat").read_text().rsplit(")", 1)[1].split()[0]
            live = process_identity(owner["pid"]) == owner and state not in {"Z", "X"}
        except (OSError, ValueError, IndexError):
            live = False
        if not _finite_time(now) or not _finite_time(value["policy_started_monotonic"]):
            raise ValueError("invalid wait clock time")
        updated = value["updated_monotonic"]
        if not _finite_time(updated) or updated > now:
            raise ValueError("wait clock moved backwards")
        if beginning is not None and not _finite_time(beginning) or ending is not None and not _finite_time(ending):
            raise ValueError("invalid phase boundary")
        spans, previous = [], value["policy_started_monotonic"]
        for index, row in enumerate(value["intervals"], 1):
            start, end = row["started_monotonic"], row["ended_monotonic"]
            if (row["interval_id"] != index or not _finite_time(start) or not _finite_time(end)
                    or not previous <= start <= end <= updated):
                raise ValueError("invalid completed wait interval")
            spans.append((start, end))
            previous = end
        completed = interval_seconds(spans)
        if not math.isclose(completed, value["completed_wait_seconds"], abs_tol=1e-7):
            raise ValueError("wait duration differs from measured intervals")
        active = value["active_interval"]
        if active is not None:
            start = active["started_monotonic"]
            if (not live or active["interval_id"] != len(value["intervals"]) + 1
                    or not _finite_time(start) or not previous <= start <= updated):
                raise ValueError("active wait lacks its actual live owner")
            spans.append((start, now))
        total = interval_seconds(spans)
        clipped = interval_seconds(spans, beginning=beginning, ending=now if ending is None else min(now, ending))
        return {**value, "valid": True, "status": "valid", "provider_wait_seconds": clipped,
                "total_provider_wait_seconds": total, "completed_wait_seconds": completed,
                "active_wait_seconds": total - completed}
    except (KeyError, TypeError, ValueError, IndexError, OSError):
        return fallback
