"""Passive, mixed-unit Robosuite env.step recording for the selected two Pandas.

No observations, renders, forward calls or physics steps are added. Encoder
samples are recorded separately from actual generated-program consumption.
Environment inputs are independently checked against native recent_actions;
they are not mislabeled as per-substep motor torques.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
from pathlib import Path

import numpy as np

from fede.annotations import digest
from fede.rsi.program import write_new

RGB_SOURCES = ("reset_robot_camera", "explicit_get_observation",
               "robot_observable_cached_native_camera", "native_env_step_agentview")


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return "sha256:" + value.hexdigest()


def action_contract(env, controller_path, *, rgb_stride=10):
    """Read the actual runtime split, controller input type, joint indexes and clocks."""
    native = env.robosuite_env
    if len(native.robots) != 2 or type(rgb_stride) is not int or rgb_stride < 1:
        raise ValueError("selected recorder requires two Pandas and a positive RGB stride")
    actions, proprio, parts = [], [], []
    for robot_index, robot in enumerate(native.robots):
        composite = robot.composite_controller
        arm = composite.part_controllers["right"]
        split = {key: list(value) for key, value in composite._action_split_indexes.items()}
        grip_name = robot.get_gripper_name("right")
        if (getattr(arm, "input_type", None) != "absolute" or split.get("right") != [0, 7]
                or split.get(grip_name) != [7, 8] or len(arm.joint_names) != 7):
            raise ValueError("native controller is not the selected absolute 7-radian + gripper input contract")
        for name, qpos, qvel in zip(arm.joint_names, arm.qpos_index, arm.qvel_index):
            joint_id = native.sim.model.joint_name2id(name)
            if int(native.sim.model.jnt_type[joint_id]) != 3:
                raise ValueError("arm action joint is not a native revolute joint")
            actions.append({"index": len(actions), "name": name, "unit": "rad",
                "control_mode": "absolute_joint_position", "robot_index": robot_index})
            proprio.append({"name": name, "qpos_index": int(qpos), "qvel_index": int(qvel),
                "position_unit": "rad", "velocity_unit": "rad/s"})
        actions.append({"index": len(actions), "name": f"robot{robot_index}/right_gripper_control",
            "unit": "normalized", "control_mode": "normalized_gripper_command", "robot_index": robot_index})
        gripper = robot.gripper["right"]
        for name in robot.gripper_joints["right"]:
            joint_id = native.sim.model.joint_name2id(name)
            kind = int(native.sim.model.jnt_type[joint_id])
            if kind not in {2, 3}:
                raise ValueError("gripper encoder is not a scalar slide/hinge joint")
            unit = "m" if kind == 2 else "rad"
            proprio.append({"name": name, "qpos_index": int(native.sim.model.get_joint_qpos_addr(name)),
                "qvel_index": int(native.sim.model.get_joint_qvel_addr(name)),
                "position_unit": unit, "velocity_unit": unit + "/s"})
        parts.append({"robot_index": robot_index, "part_name": "right", "input_type": arm.input_type,
            "controller_class": type(arm).__module__ + "." + type(arm).__qualname__,
            "controller_source_sha256": file_hash(inspect.getfile(type(arm))),
            "gripper_class": type(gripper).__module__ + "." + type(gripper).__qualname__,
            "gripper_source_sha256": file_hash(inspect.getfile(type(gripper))), "action_split_indexes": split})
    low, high = (np.asarray(values, dtype=float) for values in native.action_spec)
    if low.shape != (16,) or high.shape != (16,) or len(proprio) != 18:
        raise ValueError("selected recorder requires actual 16 env inputs and 18 robot encoders")
    dt, model_dt = float(native.control_timestep), float(native.model_timestep)
    substeps = int(dt / model_dt)
    if not math.isclose(dt, substeps * model_dt, rel_tol=1e-8) or substeps < 1:
        raise ValueError("native environment/physics clock ratio is not integral")
    return {"schema": "fede.aspire.action_contract.v1", "control_surface": "robosuite_environment_step_input",
        "action_components": actions, "proprio_components": proprio,
        "action_spec": {"low": low.tolist(), "high": high.tolist()},
        "controller": {"input_type": "absolute", "config_sha256": file_hash(controller_path),
            "parts": parts, "env_step_source_sha256": file_hash(inspect.getfile(native.step)),
            "motor_substep_stream_recorded": False},
        "clock": {"environment_control_hz": 1. / dt, "model_physics_hz": 1. / model_dt,
            "control_timestep_s": dt, "model_timestep_s": model_dt, "expected_substeps": substeps,
            "tick_domain": "environment_action_edge"},
        "sensor_policy": {"rgb_sources": list(RGB_SOURCES), "rgb_camera": "agentview",
            "rgb_channel_role": "robot_observable", "channel_role": "robot_observable", "semantic_overlays": False,
            "rgb_record_stride_env_steps": rgb_stride, "native_camera_hz": None,
            "native_camera_max_hz": 1. / dt,
            "native_camera_schedule": "original env.step produces RGB unless skip_render_images; explicit observations also capture",
            "recorded_rgb_hz_without_explicit_consumption": None,
            "recorded_rgb_hz_upper_bound_from_stride": 1. / (dt * rgb_stride),
            "max_frame_age_env_ticks": 20,
            "explicit_consumption_adds_recorded_frames": True, "extra_renders_or_observations_added": False,
            "depth_recorded": False},
        "accepted_action_source": "native robot.recent_actions.current after original env.step returns",
        "proprio_source": "native robot joint encoder indexes; excludes object/free joints",
        "world_fact_location": "samples.teacher_state and native_predicates only; not online inputs"}


class AspireNativeRecorder:
    def __init__(self, output, env, controller_path, *, rgb_stride=10):
        self.root, self.env, self.native = Path(output) / "native_stream", env, env.robosuite_env
        self.root.mkdir(exist_ok=False)
        (self.root / "media").mkdir()
        self.contract = action_contract(env, controller_path, rgb_stride=rgb_stride)
        write_new(self.root / "contract.json", self.contract)
        self.handles = {name: (self.root / (name + ".jsonl")).open("x", encoding="utf-8")
                        for name in ("actions", "samples", "events")}
        self.origin = int(env._sim_step_count)
        self.count, self.sample_count = 0, 0
        self.active_tool, self.latest_rgb, self.last_sample = None, None, None
        self.latest_consumed_proprio_tick = None
        self.uncertain_tail = []
        self.finite, self.clock_valid, self.accepted_valid = True, True, True
        self.warning_valid = None
        try:
            import mujoco
            self.bad_warning_indexes = [int(getattr(mujoco.mjtWarning, name)) for name in
                ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC")]
        except (ImportError, AttributeError):
            self.bad_warning_indexes = None

    def _append(self, name, value):
        handle = self.handles[name]
        handle.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()

    @property
    def tick(self):
        return self.origin + self.count

    def observe(self, public, *, rgb_tick, state_tick, consumed, source):
        if consumed:
            self.latest_consumed_proprio_tick = int(state_tick)
        rgb = public.get("agentview", {}).get("images", {}).get("rgb")
        if rgb is not None:
            self.record_rgb(rgb, tick=int(rgb_tick), consumed=consumed, source=source)

    def record_rgb(self, rgb, *, tick, consumed=False, source="native_env_step_agentview"):
        if source not in RGB_SOURCES or tick > self.tick:
            raise ValueError("unrecorded source or future camera timestamp")
        import io

        from PIL import Image
        pixels = np.asarray(rgb)
        # robot_observable() returns a defensive JSON copy of the native uint8
        # image. Its integer lists preserve every pixel without rescaling.
        if (isinstance(rgb, list) and pixels.dtype.kind in {"i", "u"}
                and pixels.size and pixels.min() >= 0 and pixels.max() <= 255):
            pixels = pixels.astype(np.uint8)
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError("raw robot camera must be uint8 RGB")
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        data = buffer.getvalue()
        sha = "sha256:" + hashlib.sha256(data).hexdigest()
        relative = "media/" + sha.split(":")[1] + ".png"
        target = self.root / relative
        if not target.exists():
            with target.open("xb") as stream:
                stream.write(data)
        self.latest_rgb = {"ref": relative, "sha256": sha, "capture_env_tick": tick,
            "available_env_tick": tick, "source": source, "camera": "agentview",
            "generated_program_consumed": bool(consumed)}

    def _health(self):
        data = self.native.sim.data
        finite = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
        self.finite = self.finite and finite
        if self.bad_warning_indexes is not None:
            try:
                numbers = np.asarray(data.warning.number)
                healthy = all(int(numbers[index]) == 0 for index in self.bad_warning_indexes)
                self.warning_valid = healthy if self.warning_valid is None else self.warning_valid and healthy
            except (AttributeError, IndexError, TypeError):
                self.bad_warning_indexes = None
                self.warning_valid = None

    def _sample(self):
        data = self.native.sim.data
        self._health()
        donor, receiver, hammer_height, table_height = self.native._get_task_info()
        predicates = {"arm0_grasp_any": bool(donor), "arm1_grasp_handle": bool(receiver),
            "hammer_height_minus_table": float(hammer_height - table_height),
            "height_threshold": float(self.native.height_threshold),
            "native_success": bool(receiver and not donor and hammer_height - table_height > self.native.height_threshold)}
        value = {"sample_id": f"sample-{self.sample_count:08d}", "env_tick": self.tick,
            "sim_time": float(data.time),
            "proprio_position": [float(data.qpos[row["qpos_index"]]) for row in self.contract["proprio_components"]],
            "proprio_velocity": [float(data.qvel[row["qvel_index"]]) for row in self.contract["proprio_components"]],
            "proprio_availability": {"capture_env_tick": self.tick, "available_env_tick": self.tick,
                "source": "native_robot_encoder_indexes", "generated_program_consumed": self.latest_consumed_proprio_tick == self.tick},
            "rgb": self.latest_rgb, "native_predicates": predicates,
            "teacher_state": {"qpos": np.asarray(data.qpos).tolist(), "qvel": np.asarray(data.qvel).tolist()}}
        self._append("samples", value)
        self.sample_count += 1
        self.last_sample = value
        return value

    def before_step(self, action):
        requested = np.asarray(action, dtype=float)
        if requested.shape != (16,) or not np.isfinite(requested).all():
            raise ValueError("env.step input has a different action schema")
        pre = self.last_sample if self.last_sample is not None else self._sample()
        if pre["env_tick"] != self.tick or not math.isclose(pre["sim_time"], float(self.native.sim.data.time), abs_tol=1e-10):
            raise ValueError("native pre-state drift outside recorded action edges")
        usable_rgb = self.latest_rgb is not None and self.tick - self.latest_rgb["capture_env_tick"] <= 20
        return {"action_index": self.count, "pre_sample_id": pre["sample_id"], "start_env_tick": self.tick,
            "start_sim_time": pre["sim_time"], "requested_env_action": requested.tolist(),
            "program_span": dict(self.active_tool) if self.active_tool else None,
            "observation_rgb": dict(self.latest_rgb) if usable_rgb else None,
            "rgb_unavailable_reason": None if usable_rgb else "not_recorded_or_older_than_20_env_ticks",
            "latest_recorded_rgb_capture_env_tick": self.latest_rgb["capture_env_tick"] if self.latest_rgb else None,
            "proprio_generated_program_consumed": self.latest_consumed_proprio_tick == self.tick}

    def after_step(self, pending, outcome):
        accepted = np.concatenate([np.asarray(robot.recent_actions.current) for robot in self.native.robots])
        if accepted.shape != (16,) or not np.array_equal(accepted, pending["requested_env_action"]):
            self.accepted_valid = False
            raise ValueError("native accepted env input differs from requested action")
        self.count += 1
        if self.count % self.contract["sensor_policy"]["rgb_record_stride_env_steps"] == 0:
            rgb = outcome[0].get("agentview_image")
            if rgb is not None:
                self.record_rgb(np.asarray(rgb)[::-1], tick=self.tick)
        post = self._sample()
        dt = post["sim_time"] - pending["start_sim_time"]
        clock = self.contract["clock"]
        substeps = round(dt / clock["model_timestep_s"])
        valid_time = substeps == clock["expected_substeps"] and math.isclose(dt, clock["control_timestep_s"], rel_tol=1e-7, abs_tol=1e-10)
        self.clock_valid = self.clock_valid and valid_time
        self._append("actions", {**pending, "post_sample_id": post["sample_id"], "end_env_tick": self.tick,
            "end_sim_time": post["sim_time"], "physics_substeps": substeps,
            "accepted_env_action": accepted.tolist(), "valid": bool(valid_time),
            "action_status": "accepted_environment_input", "accepted_source": "native_robot_recent_actions"})

    def failed_step(self, pending, error):
        self.uncertain_tail.append({**pending, "error": {"type": type(error).__name__, "message": str(error)},
            "last_observed_sim_time": float(self.native.sim.data.time), "accepted_and_post_state_unknown": True})

    def tool_start(self, call_index, tool):
        previous = self.active_tool
        self.active_tool = {"call_index": call_index, "tool": tool, "start_env_tick": self.tick}
        self._append("events", {"kind": "tool_start", **self.active_tool})
        return previous

    def tool_end(self, previous, call):
        self._append("events", {"kind": "tool_end", "call_index": call["index"], "tool": call["tool"],
            "start_env_tick": self.active_tool["start_env_tick"], "end_env_tick": self.tick,
            "ok": call.get("ok"), "error": call.get("error")})
        self.active_tool = previous

    def finalize(self, result):
        for handle in self.handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        complete = result.get("execution_complete") is True
        numerical_health = self.finite and self.warning_valid if self.warning_valid is not None else None
        success = result.get("native_success") if complete else None
        horizon = int(self.env._sim_step_count) >= int(self.env.max_steps)
        truncated = bool(not complete or horizon)
        terminated = bool(complete and not truncated)
        manifest = {"schema": "fede.aspire.native_stream.v1", "contract_hash": digest(self.contract),
            "native_action_count": self.count, "sample_count": self.sample_count,
            "task_success": success, "execution_complete": complete, "terminated": terminated,
            "truncated": truncated, "termination_reason": "native_horizon" if horizon else
                "infrastructure_or_interruption" if not complete else "program_error" if result.get("program_ok") is False else "program_completed",
            "uncertain_tail": self.uncertain_tail,
            "execution_valid": bool(complete and self.count > 0 and self.sample_count == self.count + 1
                and not self.uncertain_tail and self.finite and self.clock_valid and self.accepted_valid),
            "physics_valid": numerical_health,
            "physics_validation_scope": "native_MuJoCo_finite_state_and_bad_qpos_qvel_qacc_warning_checks",
            "files": {str(path.relative_to(self.root)): file_hash(path) for path in sorted(self.root.rglob("*")) if path.is_file()}}
        write_new(self.root / "stream_manifest.json", manifest)
        return {"manifest_ref": "native_stream/stream_manifest.json", "manifest_sha256": file_hash(self.root / "stream_manifest.json")}
