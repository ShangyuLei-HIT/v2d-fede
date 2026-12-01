"""Exercise real probe callbacks under the continuous native episode guard."""
import json
from pathlib import Path

import pytest

from fede.eal.comparison import budget_for
from fede.eal.g1_tote_grasp_probe import G1ToteGraspProbe
from fede.eal.native_budget import (NativeBudgetExceeded, NativeBudgetGuard,
                                    activate_native_budget_guard)
from fede.eal.schema import sha256


def fixture():
    public = {"goal": {"old_bin_id": "old", "spare_bin_ids": []},
        "workcell": {"nominal_totes": [{"id": "old", "position_xyz": [0., 1., 1.],
            "rotation_xyzw": [0., 0., 0., 1.], "half_extents_xyz": [.3, .2, .21]}]}}
    probe = G1ToteGraspProbe(public)
    q = probe.profile["native_robot_manifest"]["initial_joint_positions"]
    actor = {"sim_time": 30., "joint_names": list(q), "joint_positions": list(q.values()),
             "odometry": {"position_xyz": [0., 0., .7], "quaternion_xyzw": [0., 0., 0., 1.]}}
    probe.phase, probe.phase_time = "stow", 0.
    config = json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text())
    return probe, actor, public, budget_for(config, "tote_exchange", 1, 1000)


def test_frozen_episode_budget_allows_slow_probe_phase_without_restarting_guard():
    probe, actor, public, budget = fixture()
    clock = [10.]
    guard = NativeBudgetGuard(budget, clock=lambda: clock[0])
    guard.before_command(100)
    guard.after_command(100)
    started, used = guard.started, dict(guard.used)
    with activate_native_budget_guard(guard):
        command = probe(actor, public)
        assert command["joint_positions"]["left_shoulder_pitch_joint"] == -2.8
        actor["sim_time"] = 60.
        clock[0] = 25.
        assert probe(actor, public) is not None
    assert probe.report["status"] == "running"
    assert probe.report["time_budget"] == {"authority": "frozen_native_episode_budget",
        "budget_hash": sha256(budget), "private_phase_limit_seconds": None,
        "phase_elapsed_sim_seconds": 60.}
    assert guard.started == started and guard.used == used and probe.phase_time == 0.


def test_unbudgeted_diagnostic_retains_its_declared_legacy_phase_cap():
    probe, actor, public, _ = fixture()
    assert probe(actor, public) is None
    assert probe.report["reason"] == "native_phase_timeout:stow"
    assert probe.report["time_budget"]["private_phase_limit_seconds"] == 15.


def test_probe_cannot_extend_exhausted_frozen_wall_budget():
    probe, actor, public, budget = fixture()
    clock = [0.]
    guard = NativeBudgetGuard(budget, clock=lambda: clock[0])
    clock[0] = budget["policy_wall_seconds"]
    with activate_native_budget_guard(guard), pytest.raises(NativeBudgetExceeded, match="policy wall"):
        probe(actor, public)
    assert guard.used["native_commands"] == guard.used["physics_ticks"] == 0


def test_probe_does_not_grant_ticks_after_frozen_simulation_budget_is_used():
    probe, actor, public, budget = fixture()
    guard = NativeBudgetGuard(budget, clock=lambda: 0.)
    guard.before_command(budget["physics_ticks"])
    guard.after_command(budget["physics_ticks"])
    with activate_native_budget_guard(guard):
        assert probe(actor, public) is not None
        with pytest.raises(NativeBudgetExceeded, match="physics_ticks"):
            guard.before_command(1)
    assert guard.used["physics_ticks"] == budget["physics_ticks"]
    assert guard.used["native_commands"] == 1
