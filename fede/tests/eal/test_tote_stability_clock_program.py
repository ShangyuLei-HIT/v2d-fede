"""CPU clock/host-API fixtures, never native trajectory acceptance evidence."""
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.backends.isaac_tote import IsaacToteBackend
from fede.eal.interactive_trial import compile_trial_program
from fede.eal.tote_native_api import ToteDataEngineAPI, _ToteNativeView


PROGRAM = Path(__file__).resolve().parents[2] / "tools/fede/functional_alignment_programs/tote_v10.py"


@pytest.fixture
def namespace():
    return compile_trial_program(PROGRAM.read_text(), str(PROGRAM), execution_mode="native_api_program").__globals__


class ClockAPI(ToteDataEngineAPI):
    """Real observation projection/command validation with a CPU clock fault fixture."""
    def __init__(self, hz=1000, *, missing_clock=False, short_ticks=False, invalid_sim_time=False):
        self.rate = hz
        self.engine_step = float(np.float32(1./hz))
        world = SimpleNamespace(current_time_step_index=123400, current_time=123400*self.engine_step)
        self.backend = object.__new__(IsaacToteBackend)
        self.backend.__dict__.update(world=world, dt=1./hz, profile={"id": "g1_dex3", "joints": {}},
            manifest={"physics_hz": hz}, scene_contract={}, spec={"goal": {"product_ids": ["a", "b"]}},
            position_targets={}, velocity_targets={},
            actor_policy_observation=lambda sample: copy.deepcopy(sample["robot_observable"]),
            _offline_workcell_task=lambda: {})
        self.missing_clock, self.short_ticks = missing_clock, short_ticks
        self.invalid_sim_time = invalid_sim_time
        self.commands = []
        self.pump = SimpleNamespace(command=self.advance)
        self.refresh()

    def refresh(self):
        world = self.backend.world
        tick = world.current_time_step_index
        canonical = tick/self.rate
        clock = {"source": "native_physics_tick_over_frozen_rate", "physics_hz": self.rate,
                 "engine_time_seconds": world.current_time}
        sample = {"sample_id": f"cpu_fixture_s{tick}", "physics_tick": tick,
            "sim_time": canonical + (.001 if self.invalid_sim_time else 0.),
            "world_fact": {"physics_valid": True, **({} if self.missing_clock else {"clock": clock})},
            "robot_observable": {"sim_time": canonical}}
        # Exercise the actual host shape consumed by ToteDataEngineAPI.observe.
        self._observation = IsaacToteBackend.data_engine_observation(self.backend, sample)

    def advance(self, command):
        self.commands.append(copy.deepcopy(command))
        ticks = command["hold_ticks"] - (1 if self.short_ticks else 0)
        world = self.backend.world
        world.current_time_step_index += ticks
        world.current_time += ticks*self.engine_step
        self.refresh()

    def get_controller_metadata(self):
        return {"duration": {"quantum_seconds": 1./self.rate, "maximum_seconds": .1}}

    def get_robot_state(self):
        # Preserve exactly the engine timestamp semantics of the real native view.
        return {"timestamp_s": _ToteNativeView.time.fget(SimpleNamespace(backend=self.backend))}

    def _record(self, *args, **kwargs):
        return None


@pytest.mark.parametrize("hz", [1000, 120])
def test_float32_engine_drift_is_provenance_while_actual_canonical_ticks_decide(namespace, hz):
    api, memory = ClockAPI(hz), {}
    initial_goal = copy.deepcopy(api.backend.spec["goal"])
    namespace["wait_native_stability_window"](api, memory, "first", .5)
    namespace["wait_native_stability_window"](api, memory, "second", .5)
    windows = memory["combination_stability_windows"]
    for row in windows:
        assert row["complete"] is True
        assert row["observed_native_ticks"] == row["requested_native_ticks"] == hz//2
        assert row["observed_duration_from_native_ticks_s"] == .5
        assert row["observed_start"]["sim_time"] == row["observed_start"]["physics_tick"]/hz
        assert row["observed_end"]["sim_time"] == row["observed_end"]["physics_tick"]/hz
        assert abs(row["engine_elapsed_seconds"]-.5) > 1e-9
    assert windows[1]["observed_start"]["physics_tick"] == windows[0]["observed_end"]["physics_tick"]
    assert api.backend.spec["goal"] == initial_goal
    assert all(set(command) == {"hold_ticks"} for command in api.commands)


def test_missing_canonical_clock_fails_before_any_physics_command(namespace):
    api, memory = ClockAPI(missing_clock=True), {}
    with pytest.raises(ValueError, match="canonical observed physics_tick/sim_time"):
        namespace["wait_native_stability_window"](api, memory, "missing", .5)
    assert api.commands == []
    assert memory["combination_stability_windows"][0]["complete"] is False


def test_short_actual_tick_window_fails_with_exact_requested_observed_counts(namespace):
    api, memory = ClockAPI(short_ticks=True), {}
    with pytest.raises(ValueError, match="declared physical ticks and duration"):
        namespace["wait_native_stability_window"](api, memory, "short", .5)
    row = memory["combination_stability_windows"][0]
    assert row["complete"] is False
    assert row["requested_native_ticks"] == 500
    assert row["observed_native_ticks"] == 495
    assert row["observed_duration_from_native_ticks_s"] == .495


def test_canonical_time_must_match_the_host_observed_tick_and_frozen_rate(namespace):
    api, memory = ClockAPI(invalid_sim_time=True), {}
    with pytest.raises(ValueError, match="canonical observed physics_tick/sim_time"):
        namespace["wait_native_stability_window"](api, memory, "inconsistent", .5)
    assert api.commands == []
