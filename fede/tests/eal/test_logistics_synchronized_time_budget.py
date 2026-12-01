"""CPU command-accounting regressions; no planner service or native physics."""
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.logistics_skills import LogisticsSkills


@pytest.fixture
def motor_fixture(monkeypatch):
    """Stub sensor/provider boundaries; execute and settle use production code."""
    def create(points=3, actual_dt=.08):
        skills = LogisticsSkills.__new__(LogisticsSkills)
        measured = {"left_joint": 0., "right_joint": 0.}
        calls, planned = [], []

        def command(value):
            calls.append(value)
            # A lagged endpoint needs one additional tracking command.
            if len(calls) >= 4:
                measured.update(left_joint=1., right_joint=1.)

        skills.owner = SimpleNamespace(command=command, _knowledge={
            "robot_profile": {"id": "g1_dex3"},
            "action_contract": {"duration": {"quantum_seconds": .001, "maximum_seconds": .1}}})
        monkeypatch.setattr(skills, "_names", lambda arm: [arm + "_joint"])
        monkeypatch.setattr(skills, "_measured_joints", lambda: measured.copy())
        monkeypatch.setattr(skills, "_motor_references", lambda paths: None)
        monkeypatch.setattr(skills, "_limits", lambda arm: np.array([[-3., 3.]]))
        monkeypatch.setattr(skills, "_validate_joints", lambda arm, values: np.asarray(values))
        monkeypatch.setattr(skills, "get_robot_state", lambda: {"CPU_fixture_only": True})

        def plan(targets, strategy):
            planned.append(targets)
            return {"ok": True, "trajectory": {
                "embodiment": "g1_dex3", "collision_aware": False,
                "joint_positions": {arm: [[1.]] * points for arm in ("left", "right")},
                "joint_names": {arm: [arm + "_joint"] for arm in ("left", "right")},
                "expected_start": {arm: [0.] for arm in ("left", "right")},
                "dt_s": actual_dt}}

        monkeypatch.setattr(skills, "plan_synchronized_motion", plan)
        return skills, calls, planned
    return create


def move(skills, **kwargs):
    return skills.move_synchronized({"left": [1.], "right": [1.]},
        max_steps=400, strategy={"trajectory_planner": "curobo", "dt_s": .04}, **kwargs)


def test_actual_planner_period_rejects_overlong_path_before_first_command(motor_fixture):
    skills, calls, planned = motor_fixture(points=201, actual_dt=.08)
    result = move(skills, max_sim_seconds=16.)
    assert len(planned) == 1 and calls == []
    assert not result["ok"] and result["error"]["type"] == "planning_budget"
    assert result["diagnostics"]["steps_executed"] == 0


@pytest.mark.parametrize("budget,count,ok", [(.24, 3, False), (.4, 4, True)])
def test_complete_path_and_endpoint_tracking_share_actual_time_limit(motor_fixture, budget, count, ok):
    skills, calls, _ = motor_fixture()
    result = move(skills, max_sim_seconds=budget)
    assert len(calls) == result["steps_executed"] == count
    assert sum(row["seconds"] for row in calls) <= budget + 1e-12
    assert result["ok"] is ok
    if not ok:
        assert result["status"] == "step_limit"


def test_omitted_and_None_budget_keep_original_path_and_tracking_behavior(motor_fixture):
    results = []
    for kwargs in ({}, {"max_sim_seconds": None}):
        skills, calls, _ = motor_fixture()
        result = move(skills, **kwargs)
        assert result["ok"] and result["steps_executed"] == 4
        results.append((result, calls))
    assert results[0] == results[1]


@pytest.mark.parametrize("budget", [True, False, 0., -1., float("inf"), float("nan"), "16"])
def test_bad_budget_rejects_before_planning_or_commands(motor_fixture, budget):
    skills, calls, planned = motor_fixture()
    with pytest.raises(ValueError, match="simulated-time budget"):
        move(skills, max_sim_seconds=budget)
    assert planned == calls == []


@pytest.mark.parametrize("actual_dt", [True, False, 0., -1., float("inf"), float("nan")])
def test_bad_decoded_period_rejects_before_commands(motor_fixture, actual_dt):
    skills, calls, _ = motor_fixture(points=1, actual_dt=actual_dt)
    result = move(skills, max_sim_seconds=16.)
    assert not result["ok"] and result["error"]["type"] == "invalid_plan"
    assert calls == []
