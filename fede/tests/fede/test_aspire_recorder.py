"""Synthetic recorder fixtures; real native acceptance is a separate run."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools.fede.aspire_recorder import AspireNativeRecorder


class Arm(SimpleNamespace):
    pass


class Gripper(SimpleNamespace):
    pass


class Native:
    def __init__(self):
        names = [f"robot{r}_joint{j}" for r in range(2) for j in range(9)]
        model = SimpleNamespace(jnt_type=np.array(([3] * 7 + [2] * 2) * 2),
            joint_name2id=lambda name: names.index(name), get_joint_qpos_addr=lambda name: names.index(name),
            get_joint_qvel_addr=lambda name: names.index(name))
        self.sim = SimpleNamespace(model=model, data=SimpleNamespace(qpos=np.zeros(25), qvel=np.zeros(24),
            time=0., warning=SimpleNamespace(number=np.zeros(8, dtype=int))))
        self.robots = []
        for index in range(2):
            start = index * 9
            arm = Arm(input_type="absolute", joint_names=names[start:start + 7],
                qpos_index=list(range(start, start + 7)), qvel_index=list(range(start, start + 7)))
            self.robots.append(SimpleNamespace(composite_controller=SimpleNamespace(part_controllers={"right": arm},
                _action_split_indexes={"right": (0, 7), "right_gripper": (7, 8)}),
                get_gripper_name=lambda name: "right_gripper", gripper={"right": Gripper()},
                gripper_joints={"right": names[start + 7:start + 9]}, recent_actions=SimpleNamespace(current=np.zeros(8))))
        self.action_spec = (np.array(([-10.] * 7 + [-1.]) * 2), np.array(([10.] * 7 + [1.]) * 2))
        self.control_timestep, self.model_timestep = .05, .002
        self.height_threshold, self.steps = .1, 0

    def _get_task_info(self):
        return False, self.steps > 0, 1.1 if self.steps > 0 else .8, .8

    def step(self, action):
        self.steps += 1
        self.sim.data.time += .05
        for index, robot in enumerate(self.robots):
            robot.recent_actions.current = np.asarray(action)[index * 8:(index + 1) * 8].copy()
        return {"agentview_image": np.full((4, 4, 3), self.steps, dtype=np.uint8)}, 0, False, {}


def fixture(tmp_path, *, rgb_stride=10):
    controller = tmp_path / "controller.json"
    controller.write_text('{"input_type":"absolute"}')
    native = Native()
    env = SimpleNamespace(robosuite_env=native, _sim_step_count=0, max_steps=5000)
    recorder = AspireNativeRecorder(tmp_path, env, controller, rgb_stride=rgb_stride)
    return native, env, recorder


def test_recorder_preserves_mixed_units_real_inputs_and_robot_only_encoder_map(tmp_path):
    native, env, recorder = fixture(tmp_path)
    contract = recorder.contract
    assert [c["unit"] for c in contract["action_components"]] == (["rad"] * 7 + ["normalized"]) * 2
    assert [c["position_unit"] for c in contract["proprio_components"]] == (["rad"] * 7 + ["m"] * 2) * 2
    assert max(c["qpos_index"] for c in contract["proprio_components"]) == 17
    assert contract["clock"]["environment_control_hz"] == 20
    assert contract["clock"]["model_physics_hz"] == 500
    assert contract["clock"]["expected_substeps"] == 25
    action = np.array(([.4] * 7 + [-1.]) * 2)
    pending = recorder.before_step(action)
    recorder.after_step(pending, native.step(action))
    env._sim_step_count += 1
    pointer = recorder.finalize({"execution_complete": True, "native_success": True, "program_ok": True})
    assert native.steps == 1
    assert pointer["manifest_ref"] == "native_stream/stream_manifest.json"
    stream = tmp_path / "native_stream"
    row = json.loads((stream / "actions.jsonl").read_text())
    assert row["requested_env_action"] == row["accepted_env_action"] == action.tolist()
    assert row["physics_substeps"] == 25 and row["start_sim_time"] == 0 and row["end_sim_time"] == .05
    samples = [json.loads(line) for line in (stream / "samples.jsonl").read_text().splitlines()]
    assert len(samples[0]["proprio_position"]) == 18 and len(samples[0]["teacher_state"]["qpos"]) == 25
    manifest = json.loads((stream / "stream_manifest.json").read_text())
    assert manifest["execution_valid"] is True and manifest["physics_valid"] is True
    assert manifest["terminated"] is True and manifest["truncated"] is False


def test_rgb_uses_past_capture_and_consumption_is_distinct_from_passive_recording(tmp_path):
    native, env, recorder = fixture(tmp_path, rgb_stride=2)
    public = {"agentview": {"images": {"rgb": np.zeros((4, 4, 3), dtype=np.uint8)}}}
    recorder.observe(public, rgb_tick=0, state_tick=0, consumed=False, source="reset_robot_camera")
    pending = recorder.before_step(np.zeros(16))
    assert pending["observation_rgb"]["capture_env_tick"] == 0
    assert pending["proprio_generated_program_consumed"] is False
    recorder.after_step(pending, native.step(np.zeros(16)))
    env._sim_step_count += 1
    recorder.observe(public, rgb_tick=1, state_tick=1, consumed=True, source="explicit_get_observation")
    pending = recorder.before_step(np.zeros(16))
    assert pending["observation_rgb"]["capture_env_tick"] == 1
    assert pending["proprio_generated_program_consumed"] is True
    recorder.after_step(pending, native.step(np.zeros(16)))
    env._sim_step_count += 1
    with pytest.raises(ValueError, match="future"):
        recorder.record_rgb(public["agentview"]["images"]["rgb"], tick=3)
    recorder.finalize({"execution_complete": True, "native_success": True, "program_ok": True})
    rows = [json.loads(line) for line in (tmp_path / "native_stream/actions.jsonl").read_text().splitlines()]
    assert rows[1]["observation_rgb"]["capture_env_tick"] == 1  # never post-step frame 2


def test_mismatched_native_acceptance_is_quarantined_not_replaced_by_qpos(tmp_path):
    native, _env, recorder = fixture(tmp_path)
    pending = recorder.before_step(np.zeros(16))
    outcome = native.step(np.ones(16))
    with pytest.raises(ValueError, match="accepted env input") as error:
        recorder.after_step(pending, outcome)
    recorder.failed_step(pending, error.value)
    recorder.finalize({"execution_complete": False, "native_success": None})
    manifest = json.loads((tmp_path / "native_stream/stream_manifest.json").read_text())
    assert manifest["execution_valid"] is False and manifest["uncertain_tail"]
    assert manifest["truncated"] is True and manifest["task_success"] is None


def test_delta_controller_cannot_be_labeled_absolute_radians(tmp_path):
    native, env, recorder = fixture(tmp_path)
    recorder.finalize({"execution_complete": True, "native_success": False})
    from tools.fede.aspire_recorder import action_contract
    native.robots[0].composite_controller.part_controllers["right"].input_type = "delta"
    with pytest.raises(ValueError, match="absolute"):
        action_contract(env, tmp_path / "controller.json")


def test_robot_observable_json_camera_copy_is_losslessly_recorded(tmp_path):
    _native, _env, recorder = fixture(tmp_path)
    pixels = np.full((4, 4, 3), 127, dtype=np.uint8)
    recorder.observe({"agentview": {"images": {"rgb": pixels.tolist()}}},
        rgb_tick=0, state_tick=0, consumed=True, source="robot_observable_cached_native_camera")
    assert recorder.latest_rgb["generated_program_consumed"] is True
    with pytest.raises(ValueError, match="uint8 RGB"):
        recorder.record_rgb((pixels.astype(float) + .1).tolist(), tick=0)
    recorder.finalize({"execution_complete": True, "native_success": False})
