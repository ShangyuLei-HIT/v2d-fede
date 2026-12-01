"""Operational measurement of a native step; no control or predicate changes."""
from __future__ import annotations

from .timing import get_timing_recorder, timing_measure


def timed_physics_step(world):
    """Measure wall time and actual clock advancement, including partial failure."""
    if get_timing_recorder() is None:
        return world.step(render=False)

    def clock(name):
        try:
            return getattr(world, name)
        except Exception:
            return None

    before_time, before_tick = clock("current_time"), clock("current_time_step_index")
    with timing_measure("native.physics.step", category="native_physics") as measured:
        try:
            return world.step(render=False)
        finally:
            after_time, after_tick = clock("current_time"), clock("current_time_step_index")
            measured["metrics"].update(
                actual_sim_seconds=(float(after_time - before_time)
                    if before_time is not None and after_time is not None else None),
                physics_ticks=(int(after_tick - before_tick)
                    if before_tick is not None and after_tick is not None else None),
            )
