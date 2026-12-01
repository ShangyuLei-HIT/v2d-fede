"""Deterministic expert failure-injection specifications."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MODES = (
    "no_grasp",
    "slip",
    "translation",
    "rotation",
    "no_rotation",
    "wrong_action",
    "wrong_object",
)


@dataclass(frozen=True)
class InjectionSpec:
    mode: str
    params: dict[str, Any]
    source: str = "expert"

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"unknown injection mode: {self.mode}")

    def as_dict(self):
        return {"mode": self.mode, "params": self.params, "source": self.source}


def halton(index: int, base: int) -> float:
    result = 0.0
    fraction = 1.0 / base
    n = index
    while n:
        result += fraction * (n % base)
        n //= base
        fraction /= base
    return result


def make_injection(index: int, mode: str) -> InjectionSpec:
    if mode not in MODES:
        raise ValueError(mode)
    params = {"u": halton(index + 1, 2), "v": halton(index + 1, 3)}
    if mode == "translation":
        params["delta_m"] = 0.02 + 0.04 * params["u"]
    if mode == "rotation":
        params["degrees"] = 15 + 15 * params["u"]
    return InjectionSpec(mode, params)
