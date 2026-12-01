"""A native tick clock, with the SDK's accumulated engine time kept separately."""
from __future__ import annotations

import math
import struct

PROFILE = {"schema": "fede.eal.native_step_clock.v1",
           "simulation_time_source": "native_physics_tick_over_frozen_rate",
           "engine_time_source": "SDK_accumulated_world_time",
           "engine_dt_representations": ["configured_float64", "configured_float32"]}


def capture(physics_tick, physics_hz, engine_time_seconds):
    if type(physics_tick) is not int or physics_tick < 0:
        raise ValueError("native step clock needs an exact nonnegative physics tick")
    if (type(physics_hz) not in (int, float) or not math.isfinite(physics_hz) or physics_hz <= 0
            or type(engine_time_seconds) not in (int, float)
            or not math.isfinite(engine_time_seconds) or engine_time_seconds < 0):
        raise ValueError("native step clock needs a finite physical rate and engine time")
    return {"sim_time": physics_tick / physics_hz, "engine_time_seconds": engine_time_seconds}


def validate(step, profile, physics_hz, *, time_tolerance_s):
    if profile != PROFILE:
        raise ValueError("native step clock protocol differs")
    actual = capture(step["physics_tick"], physics_hz, step.get("engine_time_seconds"))
    if type(step.get("sim_time")) not in (int, float) or step["sim_time"] != actual["sim_time"]:
        raise ValueError("native step time differs from its exact physics tick clock")
    dt = 1. / physics_hz
    native_dt = struct.unpack("f", struct.pack("f", dt))[0]
    expected = [step["physics_tick"] * value for value in (dt, native_dt)]
    if not any(abs(actual["engine_time_seconds"] - value) <= time_tolerance_s for value in expected):
        raise ValueError("native SDK engine time differs from configured/native physical ticks")
