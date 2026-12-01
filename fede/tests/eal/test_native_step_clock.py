"""Keep accumulated SDK rounding separate from exact native tick time."""
import copy
import struct

import pytest

from fede.eal.native_step_clock import PROFILE, capture, validate
from fede.eal.tote_replay import NATIVE_STEP_PROFILE, _validated_native_commands
from test_tote_native_replay import journal_pair, rewrite_journal


@pytest.mark.parametrize("hz,tick", [(120, 603), (1000, 10001), (1000, 10000001)])
def test_sdk_float32_accumulation_does_not_change_the_physical_tick_clock(hz, tick):
    dt = struct.unpack("f", struct.pack("f", 1. / hz))[0]
    engine = tick * dt
    step = {"physics_tick": tick, **capture(tick, hz, engine)}
    assert step["sim_time"] == tick / hz
    assert abs(step["sim_time"] - engine) > NATIVE_STEP_PROFILE["time_s"]
    validate(step, PROFILE, hz, time_tolerance_s=NATIVE_STEP_PROFILE["time_s"])


@pytest.mark.parametrize("change", ["missing_engine", "engine_jump", "nan", "shift_tick_time", "wrong_protocol"])
def test_clock_faults_are_rejected_without_increasing_any_native_tolerance(change):
    hz, tick = 120, 603
    step = {"physics_tick": tick, **capture(tick, hz, tick * (1. / hz))}
    profile = copy.deepcopy(PROFILE)
    if change == "missing_engine": del step["engine_time_seconds"]
    elif change == "engine_jump": step["engine_time_seconds"] += .001
    elif change == "nan": step["engine_time_seconds"] = float("nan")
    elif change == "shift_tick_time": step["sim_time"] += 1e-9  # Even less than the old tolerance is not the exact clock.
    else: profile["simulation_time_source"] = "controller_estimate"
    with pytest.raises(ValueError):
        validate(step, profile, hz, time_tolerance_s=NATIVE_STEP_PROFILE["time_s"])


def test_new_clock_is_checked_when_reopening_every_committed_physics_step(tmp_path):
    source, _ = journal_pair(tmp_path)
    source["native_episode_context"]["native_step_clock"] = copy.deepcopy(PROFILE)
    native_dt = struct.unpack("f", struct.pack("f", 1. / 120))[0]

    def bind(rows):
        for row in rows:
            if row["phase"] == "step":
                row.update(capture(row["physics_tick"], 120, row["physics_tick"] * native_dt))

    rewrite_journal(source, bind)
    assert len(list(_validated_native_commands(source))) == 2

    def corrupt(rows):
        next(row for row in rows if row["phase"] == "step")["engine_time_seconds"] += .001

    rewrite_journal(source, corrupt)
    with pytest.raises(ValueError, match="engine time"):
        list(_validated_native_commands(source))


def test_legacy_journal_is_not_silently_reinterpreted_as_the_new_protocol(tmp_path):
    source, _ = journal_pair(tmp_path)
    assert "native_step_clock" not in source["native_episode_context"]
    assert len(list(_validated_native_commands(source))) == 2

    def add_undeclared(rows):
        next(row for row in rows if row["phase"] == "step")["engine_time_seconds"] = 0.

    rewrite_journal(source, add_undeclared)
    with pytest.raises(ValueError, match="lacks its declared"):
        list(_validated_native_commands(source))
