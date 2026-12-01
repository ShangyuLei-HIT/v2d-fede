"""Pure CPU host/TaskProgram contracts, never physical-pass evidence."""
from pathlib import Path
from types import SimpleNamespace
import copy

import pytest

from fede.eal import g1_clearance_rest_v2 as host_module
from fede.eal.interactive_trial import compile_trial_program
from fede.eal.trial_capabilities import PlanningCapabilities


@pytest.fixture
def recovery():
    controller = host_module.G1ClearanceRestController.__new__(host_module.G1ClearanceRestController)
    names = {side: [side + "_" + part + "_joint" for part in (
        "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
        "wrist_roll", "wrist_pitch", "wrist_yaw")] for side in ("left", "right")}
    nominal = {side: dict(zip(names[side], [.2, sign * .2, 0., .6, 0., 0., 0.]))
        for side, sign in (("left", 1), ("right", -1))}
    fresh = {name: value for arm in nominal.values() for name, value in arm.items()}
    fresh.update(left_shoulder_roll_joint=1.17, right_shoulder_roll_joint=-1.21)
    actor = {"sim_time": 1., "joint_names": list(fresh), "joint_positions": list(fresh.values()),
        "joint_velocities": [0.] * len(fresh)}
    controller._pick_rest = {"targets": nominal, "requested_time": 0.}
    controller.clearance = {"redock_complete": False, "dock_pose": [0., 0., 0.]}
    controller.report = {"status": "running", "rest_preparation_request": {
        "schema": host_module.SCHEMA, "protocol": host_module.PROTOCOL,
        "token": host_module.PROTOCOL + ":CPU-root-local", "requested_time_s": 0.,
        "joint_goal_space": "measured_joint_position", "host_deadline_sim_time_s": 60.,
        "action": {"method": "move_synchronized_sequence", "tolerance_rad": .01,
            "maximum_total_steps": 400, "maximum_sim_seconds": 16.,
            "requested_dt_s": .04, "strategy": {"trajectory_planner": "curobo"}}}}
    controller.grasp = SimpleNamespace(hold_ticks=40)
    controller._publish_clearance_stages(actor, 1.)
    return controller, actor, names


@pytest.fixture
def restore():
    # Derive the repository from the production module, not a diagnostic path.
    root = Path(host_module.__file__).resolve().parents[3]
    path = root / "tools/fede/functional_alignment_programs/tote_v17_g1_clearance_rest_v2.py"
    policy = compile_trial_program(path.read_text(), str(path), execution_mode="native_api_program")
    return policy.__globals__["restore_clearance_rest_v2"]


class NativeReadback:
    """Stub API boundary, containing no recovery/controller implementation."""
    def __init__(self, actor, names, fail_stage=None):
        self.time, self.names, self.fail_stage = 1., names, fail_stage
        measured = dict(zip(actor["joint_names"], actor["joint_positions"]))
        self.joints = {side: [measured[name] for name in arm] for side, arm in names.items()}
        self.calls = []

    def get_robot_state(self):
        return {"embodiment": "g1_dex3", "timestamp_s": self.time,
            "arms": {side: {"joint_names": names, "joint_positions": self.joints[side]}
                for side, names in self.names.items()}}

    def get_controller_metadata(self):
        return {"duration": {"quantum_seconds": .001}}

    def move_synchronized(self, goals, **kwargs):
        index = len(self.calls)
        self.calls.append({"goals": copy.deepcopy(goals), **kwargs})
        if index == self.fail_stage:
            return {"ok": False, "error": {"type": "no_solution"}}
        count = (3, 2, 1)[index]
        self.time += count * .04
        self.joints = copy.deepcopy(goals)
        return {"ok": True, "steps_executed": count}


def status(controller):
    return {"protocol": host_module.PROTOCOL, "status": "running",
        "request": controller.report["rest_preparation_request"]}


def test_real_host_status_exposes_v2_request_and_scope(recovery):
    controller, _, _ = recovery
    caps = PlanningCapabilities("tote_exchange", "g1_dex3", {"agent_profile": "offline_data_engine"})
    caps._controller_protocol, caps._controller = host_module.PROTOCOL, controller
    produced = caps.controller_status()
    assert produced["protocol"] == host_module.PROTOCOL
    assert produced["controller_scope"] == "unscored_loaded_tote_tools_clearance_v2"
    assert produced["request"] == controller.report["rest_preparation_request"]


def test_three_stages_use_fresh_goals_shared_budget_and_no_success_replay(recovery, restore):
    controller, actor, names = recovery
    request = status(controller)["request"]
    api, memory = NativeReadback(actor, names), {}
    assert restore(api, memory, status(controller))
    assert len(api.calls) == 3
    assert api.calls[0]["goals"]["left"][1] == 1.17  # fresh retreat readback
    assert [row["max_sim_seconds"] for row in api.calls] == pytest.approx([16., 15.88, 15.8])
    assert all(row["strategy"] == {"trajectory_planner": "curobo", "dt_s": .04} for row in api.calls)
    ledger = memory["root_local_clearance_rest_recoveries"][request["token"]]
    assert ledger["status"] == "restored" and ledger["steps_executed"] == 6
    assert [row["remaining_total_steps"] for row in ledger["stages"]] == [400, 397, 395]
    assert [row["parent_token"] for row in ledger["stages"]] == [request["token"]] * 3
    assert restore(api, memory, status(controller)) is False and len(api.calls) == 3


def test_failed_stage_stops_later_stages_and_forbids_parent_replay(recovery, restore):
    controller, actor, names = recovery
    request = status(controller)["request"]
    api, memory = NativeReadback(actor, names, fail_stage=1), {}
    with pytest.raises(ValueError, match="did not converge"):
        restore(api, memory, status(controller))
    assert len(api.calls) == 2
    ledger = memory["root_local_clearance_rest_recoveries"][request["token"]]
    assert ledger["status"] == ledger["stages"][-1]["status"] == "failed_or_uncertain"
    with pytest.raises(ValueError, match="replay forbidden"):
        restore(api, memory, status(controller))
    assert len(api.calls) == 2


def test_exhausted_shared_budget_prevents_next_stage_call(recovery, restore):
    controller, actor, names = recovery
    request = status(controller)["request"]
    request["action"]["maximum_total_steps"] = 5
    api, memory = NativeReadback(actor, names), {}
    with pytest.raises(ValueError, match="budget exhausted"):
        restore(api, memory, status(controller))
    assert len(api.calls) == 2
    assert memory["root_local_clearance_rest_recoveries"][request["token"]]["steps_executed"] == 5


def test_host_refuses_full4_verification_before_real_redock(recovery):
    controller, actor, _ = recovery
    assert controller._finish_clearance_rest_v2(actor, {}, 2.) is None
    assert controller.report["status"] == "failed"
    assert controller.report["reason"] == "fresh_host_verification_before_actual_redock"


def test_host_arm_window_is_not_reset_at_stage_boundaries(recovery):
    controller, actor, _ = recovery
    actor["sim_time"] = 17.01
    delivered = {"robot_observable": actor, "world_fact": {"physics_valid": True, "robot_fallen": False}}
    assert controller._run(delivered, {}) is None
    assert controller.report["reason"] == "clearance_rest_v2_arm_window_expired"


def test_delayed_consumer_charges_host_arm_window_without_reset(recovery, restore):
    controller, actor, names = recovery
    request = status(controller)["request"]
    api, memory = NativeReadback(actor, names), {}
    api.time += .5
    assert restore(api, memory, status(controller))
    assert [row["max_sim_seconds"] for row in api.calls] == pytest.approx([15.5, 15.38, 15.3])
    ledger = memory["root_local_clearance_rest_recoveries"][request["token"]]
    assert ledger["consumer_admission_delay_s"] == pytest.approx(.5)
    assert ledger["actual_arm_sim_seconds"] == pytest.approx(.24)
    assert ledger["host_arm_elapsed_sim_seconds"] == pytest.approx(.74)


def test_half_second_late_admission_rejects_full_window_plan_before_executor(recovery, restore, monkeypatch):
    from fede.eal.logistics_skills import LogisticsSkills
    controller, actor, names = recovery
    api, memory = NativeReadback(actor, names), {}
    api.time += .5
    skills = LogisticsSkills.__new__(LogisticsSkills)
    executed = []
    def plan(goals, strategy):
        return {"ok": True, "trajectory": {"dt_s": .04,
            "joint_positions": {arm: [list(goal)] * 400 for arm, goal in goals.items()}}}
    monkeypatch.setattr(skills, "plan_synchronized_motion", plan)
    monkeypatch.setattr(skills, "execute_trajectory", lambda trajectory: executed.append(trajectory))
    def move(goals, **kwargs):
        api.calls.append({"goals": copy.deepcopy(goals), **kwargs})
        return skills.move_synchronized(goals, **kwargs)
    api.move_synchronized = move
    with pytest.raises(ValueError, match="did not converge"):
        restore(api, memory, status(controller))
    assert len(api.calls) == 1 and api.calls[0]["max_sim_seconds"] == pytest.approx(15.5)
    assert api.calls[0]["max_steps"] < 400 and executed == []
    ledger = memory["root_local_clearance_rest_recoveries"][status(controller)["request"]["token"]]
    assert ledger["status"] == "failed_or_uncertain" and ledger["steps_executed"] == 0
    assert ledger["host_arm_elapsed_sim_seconds"] == pytest.approx(.5)
    with pytest.raises(ValueError, match="replay forbidden"):
        restore(api, memory, status(controller))
    assert len(api.calls) == 1


def test_expired_host_arm_window_prevents_first_stage(recovery, restore):
    controller, actor, names = recovery
    api, memory = NativeReadback(actor, names), {}
    api.time += 16.5
    with pytest.raises(ValueError, match="budget exhausted"):
        restore(api, memory, status(controller))
    assert api.calls == []


@pytest.mark.parametrize("clock", [float("nan"), float("inf"), 2.])
def test_invalid_or_future_host_arm_start_rejects_before_stage(recovery, restore, clock):
    controller, actor, names = recovery
    status(controller)["request"]["arm_request_time_s"] = clock
    api, memory = NativeReadback(actor, names), {}
    with pytest.raises(ValueError, match="clock mismatch"):
        restore(api, memory, status(controller))
    assert api.calls == []
