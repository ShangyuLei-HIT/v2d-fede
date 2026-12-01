"""CPU guard/clock contracts; no result here counts as native trajectory evidence."""
import copy
from pathlib import Path

import pytest

from fede.eal.interactive_trial import compile_trial_program


PROGRAMS = Path(__file__).resolve().parents[2] / "tools/fede/functional_alignment_programs"


def namespace(name):
    path = PROGRAMS / name
    return compile_trial_program(path.read_text(), str(path), execution_mode="native_api_program").__globals__


@pytest.mark.parametrize("name", ["g1_sorting_v2.py", "tote_v9.py"])
def test_candidate_uses_published_restricted_api(name):
    namespace(name)


@pytest.mark.parametrize("failure", ["dual_plan", "dual_execution", "missing_readback"])
def test_dual_failure_retains_original_receipt_without_max_on_absent_data(failure):
    ns = namespace("g1_sorting_v2.py")
    original = {"ok": False, "error": {"type": "actual_native_failure", "message": "retained original receipt"}}

    class API:
        def __init__(self):
            self.state = {"arms": {arm: {"joint_positions": [0.]*7, "joint_names": [f"{arm}_{i}" for i in range(7)],
                "end_effector_pose": {"position": [0., 0., 1.], "quaternion_wxyz": [1., 0., 0., 0.]}}
                for arm in ["left", "right"]}}
            self.executions = 0

        def observe(self):
            return {"fixture": True}

        def get_robot_state(self):
            return copy.deepcopy(self.state)

        def get_task_context(self):
            return {}

        def read_skill(self, *args, **kwargs):
            return {"skill_id": "fixture", "version": 1, "skill_hash": "fixture"}

        def report_skill_usage(self, *args, **kwargs):
            return {}

        def get_task_metadata(self):
            return {}

        def get_controller_metadata(self):
            return {}

        def get_base_pose(self):
            return [0., 0., 0.]

        def get_observation(self):
            return {"fixture": True}

        def segment_text(self, *args):
            return {"masks": []}

        def plan_motion(self, target, **kwargs):
            return {"ok": True, "collision_aware": True,
                "trajectory": {"joint_positions": [target], "planning_context": {"scene_hash": "cpu_fixture", "attachments": []}}}

        def plan_synchronized_motion(self, target, **kwargs):
            if failure == "dual_plan":
                return copy.deepcopy(original)
            return {"ok": True, "collision_aware": True,
                "trajectory": {"joint_positions": {arm: [row] for arm, row in target.items()},
                    "planning_context": {"scene_hash": "cpu_fixture", "attachments": []}}}

        def execute_trajectory(self, trajectory):
            self.executions += 1
            if self.executions == 1:
                self.state["arms"]["left"]["joint_positions"][0] = .02
                return {"ok": True, "robot_state": copy.deepcopy(self.state)}
            if failure == "dual_execution":
                return copy.deepcopy(original)
            return {"ok": True}

    memory = {}
    api = API()
    with pytest.raises(ValueError) as error:
        ns["shared_tool_checks"](api, memory, {})
    assert "max() arg is an empty sequence" not in str(error.value)
    assert memory["dual_readback_status"]["missing_arms"] == ["left", "right"]
    assert memory["dual_measured_displacements_rad"] == {}
    if failure == "dual_plan":
        assert memory["dual_plan"]["error"] == original["error"]
        assert "dual_execution" not in memory
        assert api.executions == 1
    elif failure == "dual_execution":
        assert memory["dual_execution"] == original
    else:
        assert memory["dual_execution"] == {"ok": True}
        assert "readback missing" in str(error.value)


@pytest.mark.parametrize("quantum", [.001, 1./120., .004])
def test_stability_windows_span_at_least_half_second_in_real_native_clock(quantum):
    ns = namespace("tote_v9.py")

    class API:
        def __init__(self):
            self.clock = 12.
            self.commands = []

        def get_controller_metadata(self):
            return {"duration": {"quantum_seconds": quantum, "maximum_seconds": .1}}

        def get_robot_state(self):
            return {"timestamp_s": self.clock}

        def command(self, command):
            assert command["hold_ticks"]*quantum <= .1+1e-9
            self.clock += command["hold_ticks"]*quantum
            self.commands.append(command)

    api, memory = API(), {}
    for label in ["settle_before_first_sample", "between_stability_samples"]:
        ns["wait_native_stability_window"](api, memory, label, .5)
    windows = memory["combination_stability_windows"]
    assert len(windows) == 2
    assert all(row["complete"] and row["observed_sim_seconds"] >= .5-1e-9 for row in windows)
    assert windows[1]["observed_start_s"] == windows[0]["observed_end_s"]
    assert api.clock-12. >= 1.-1e-9


def test_short_observed_clock_is_rejected_even_when_command_count_looks_complete():
    ns = namespace("tote_v9.py")

    class API:
        def __init__(self):
            self.clock = 0.

        def get_controller_metadata(self):
            return {"duration": {"quantum_seconds": .001, "maximum_seconds": .1}}

        def get_robot_state(self):
            return {"timestamp_s": self.clock}

        def command(self, command):
            self.clock += .001  # CPU fault fixture: requested ticks were not advanced.

    memory = {}
    with pytest.raises(ValueError, match="observed stability window"):
        ns["wait_native_stability_window"](API(), memory, "fixture", .5)
    assert memory["combination_stability_windows"][0]["complete"] is False
