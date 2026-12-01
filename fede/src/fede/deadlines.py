"""Hash-bound, restart-safe wall budgets shared by orchestration layers.

Monotonic deadlines are authoritative within one boot. A persisted wall anchor
charges downtime across reboots; restoring a receipt never grants a fresh budget.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from fede_runtime.ids import canonical_bytes, sha256_bytes


class DeadlineExceeded(TimeoutError):
    pass


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


@dataclass
class Deadline:
    scope: str
    limit_s: float
    reserve_s: float = 0.
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    wall_clock: Callable[[], float] = field(default=time.time, repr=False)
    boot: str = field(default_factory=boot_id)
    started_monotonic: float = field(init=False)
    started_wall: float = field(init=False)

    def __post_init__(self):
        if not self.scope or not math.isfinite(self.limit_s) or self.limit_s <= 0:
            raise ValueError("deadline requires a scope and positive finite wall limit")
        if not math.isfinite(self.reserve_s) or not 0 <= self.reserve_s < self.limit_s:
            raise ValueError("finalization reserve must fit the frozen wall limit")
        self.started_monotonic, self.started_wall = self.clock(), self.wall_clock()

    @property
    def budget_hash(self):
        return sha256_bytes(canonical_bytes({"scope": self.scope, "limit_s": self.limit_s,
                                              "reserve_s": self.reserve_s}))

    def remaining(self, *, include_reserve=False):
        elapsed = max(0., self.clock() - self.started_monotonic)
        return max(0., self.limit_s - elapsed - (0. if include_reserve else self.reserve_s))

    def admit(self, requested_s=None):
        available = self.remaining()
        if requested_s is not None and (not math.isfinite(requested_s) or requested_s <= 0):
            raise ValueError("requested timeout must be positive and finite")
        if available <= 0:
            raise DeadlineExceeded(self.scope + " exhausted before dispatch; finalization reserved")
        return min(available, requested_s) if requested_s is not None else available

    def child(self, scope, limit_s, *, reserve_s=0.):
        return Deadline(scope, self.admit(limit_s), reserve_s, self.clock, self.wall_clock, self.boot)

    def checkpoint(self):
        return {"schema": "fede.deadline.v1", "scope": self.scope, "limit_s": self.limit_s,
                "reserve_s": self.reserve_s, "budget_hash": self.budget_hash, "boot_id": self.boot,
                "started_monotonic": self.started_monotonic, "started_wall": self.started_wall,
                "saved_monotonic": self.clock(), "saved_wall": self.wall_clock(),
                "remaining_wall_s": self.remaining(include_reserve=True)}

    @classmethod
    def restore(cls, receipt, *, clock=time.monotonic, wall_clock=time.time, boot=None):
        value = cls(receipt["scope"], receipt["limit_s"], receipt["reserve_s"],
                    clock, wall_clock, boot if boot is not None else boot_id())
        if receipt.get("schema") != "fede.deadline.v1" or receipt["budget_hash"] != value.budget_hash:
            raise ValueError("deadline identity or budget changed")
        saved = receipt["remaining_wall_s"]
        if not math.isfinite(saved) or not 0 <= saved <= value.limit_s:
            raise ValueError("invalid persisted remaining budget")
        if value.boot == receipt["boot_id"]:
            if clock() < receipt["saved_monotonic"]:
                raise ValueError("monotonic clock moved backwards within a boot")
            remaining = min(saved - (clock() - receipt["saved_monotonic"]),
                            value.limit_s - (clock() - receipt["started_monotonic"]))
        else:
            # A backwards real clock cannot safely restore a wall deadline.
            if wall_clock() < receipt["saved_wall"]:
                raise ValueError("cannot restore deadline after a backwards wall clock")
            remaining = saved - (wall_clock() - receipt["saved_wall"])
        value.started_monotonic = clock() - (value.limit_s - max(0., remaining))
        value.started_wall = receipt["started_wall"]
        return value
