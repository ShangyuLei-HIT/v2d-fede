"""Immutable ASPIRE Parquet transitions with explicit mixed-unit contracts.

The 16 requested/accepted environment controls are distinct from the 18 robot
proprioception values and the privileged native state. This is an ASPIRE export
schema, not a LeRobot compatibility claim or a reconstruction of motor torques.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from fede.annotations import digest
from fede.continuous_runtime import _publish

SCHEMA = "fede.aspire.parquet_dataset.v1"


def _file_hash(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _normalized_hash(value):
    return value if str(value).startswith("sha256:") else "sha256:" + str(value)


def _read(path):
    return json.loads(path.read_text())


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _inside(root, reference):
    relative = Path(reference)
    target = root / relative
    if relative.is_absolute() or ".." in relative.parts or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("source reference escapes its immutable attempt")
    return target


def _vector(value, size, name):
    if not isinstance(value, list) or len(value) != size or any(type(x) not in (int, float) for x in value):
        raise ValueError(f"{name} requires {size} numeric components")
    data = np.asarray(value, dtype=np.float64)
    if not np.isfinite(data).all():
        raise ValueError(name + " has a nonfinite component")
    return data.tolist()


def _check_outer(attempt, stream, manifest_path, manifest):
    result_path, artifact_path = attempt / "result.json", attempt / "artifact_manifest.json"
    if not result_path.is_file() or not artifact_path.is_file():
        raise ValueError("new ASPIRE export requires the outer native result and artifact seal")
    result, artifact = _read(result_path), _read(artifact_path)
    binding = result.get("native_stream", {})
    if (_inside(attempt, binding.get("manifest_ref", "")) != manifest_path
            or _normalized_hash(binding.get("manifest_sha256")) != _file_hash(manifest_path)):
        raise ValueError("outer result does not bind these native-stream bytes")
    entries = artifact.get("files", artifact.get("artifacts", []))
    covered = set()
    for entry in entries:
        path = _inside(attempt, entry["path"])
        if not path.is_file() or _file_hash(path) != _normalized_hash(entry["sha256"]):
            raise ValueError("outer native artifact changed: " + entry["path"])
        size = entry.get("size_bytes", entry.get("bytes"))
        if size is not None and path.stat().st_size != size:
            raise ValueError("outer native artifact size changed")
        covered.add(path.resolve())
    required = {result_path.resolve(), manifest_path.resolve()}
    required.update(_inside(stream, name).resolve() for name in manifest["files"])
    if not required.issubset(covered):
        raise ValueError("outer artifact seal omits native-stream/result files")
    if result.get("native_success") != manifest.get("task_success"):
        raise ValueError("stream task success contradicts the native evaluator")
    for key in ("execution_complete", "terminated", "truncated", "termination_reason"):
        if key in result and result[key] != manifest.get(key):
            raise ValueError("stream contradicts outer native result: " + key)
    return result, {"result_sha256": _file_hash(result_path), "artifact_manifest_sha256": _file_hash(artifact_path),
                    "stream_manifest_sha256": _file_hash(manifest_path)}


def _media(stream, descriptor, tick, media, *, max_age, require_images, files, sensor_policy):
    if descriptor is None:
        if require_images:
            raise ValueError("required past robot RGB frame is missing")
        return None
    if (sensor_policy.get("rgb_channel_role") != "robot_observable"
            or sensor_policy.get("semantic_overlays") is not False
            or descriptor.get("source") not in sensor_policy.get("rgb_sources", [])
            or descriptor.get("camera") != sensor_policy.get("rgb_camera")):
        raise ValueError("RGB is not an explicitly registered raw robot-observable sensor")
    capture, available = descriptor.get("capture_env_tick"), descriptor.get("available_env_tick")
    if (type(capture) is not int or type(available) is not int or not 0 <= capture <= available <= tick
            or tick - capture > max_age):
        raise ValueError("robot RGB is future-dated, misaligned or stale")
    path = _inside(stream, descriptor["ref"])
    sha = _file_hash(path)
    if (sha != _normalized_hash(descriptor["sha256"])
            or _normalized_hash(files.get(descriptor["ref"])) != sha):
        raise ValueError("robot RGB source hash changed")
    ref = "media/" + sha[7:] + path.suffix.lower()
    media[ref] = path
    # Only this allowlist becomes an observation. Native/teacher descriptions,
    # program comments and filenames never enter the robot observation view.
    return {"ref": ref, "sha256": sha, "capture_env_tick": capture,
            "available_env_tick": available, "age_env_ticks": tick - capture}


def _new_rows(attempt, *, view, require_images, allow_valid_prefix):
    stream = attempt / "native_stream"
    manifest_path = stream / "stream_manifest.json"
    manifest = _read(manifest_path)
    if manifest.get("schema") != "fede.aspire.native_stream.v1":
        raise ValueError("unsupported native stream schema")
    if (type(manifest.get("native_action_count")) is not int or type(manifest.get("sample_count")) is not int
            or type(manifest.get("terminated")) is not bool or type(manifest.get("truncated")) is not bool
            or manifest.get("task_success") is not None and type(manifest["task_success"]) is not bool):
        raise ValueError("native stream counts and terminal labels require explicit types")
    if not {"contract.json", "actions.jsonl", "samples.jsonl", "events.jsonl"}.issubset(manifest["files"]):
        raise ValueError("native stream seal omits core files")
    for name, sha in manifest["files"].items():
        path = _inside(stream, name)
        if not path.is_file() or _file_hash(path) != _normalized_hash(sha):
            raise ValueError("native stream file changed: " + name)
    contract = _read(stream / "contract.json")
    if contract.get("schema") != "fede.aspire.action_contract.v1" or digest(contract) != manifest["contract_hash"]:
        raise ValueError("native mixed-unit action contract changed")
    actions, samples, events = (_jsonl(stream / name) for name in ("actions.jsonl", "samples.jsonl", "events.jsonl"))
    if len(actions) != manifest["native_action_count"] or len(samples) != manifest["sample_count"] or len(samples) != len(actions) + 1 or not actions:
        raise ValueError("native stream requires N controls and N+1 aligned samples")
    if len(contract["action_components"]) != 16 or len(contract["proprio_components"]) != 18:
        raise ValueError("ASPIRE contract must distinguish 16 actions from 18 proprio components")
    controller = contract.get("controller", {})
    if (controller.get("input_type") != "absolute" or len(controller.get("parts", [])) != 2
            or not controller.get("config_sha256") or not controller.get("env_step_source_sha256")):
        raise ValueError("ASPIRE commands require pinned actual absolute-controller bindings")
    for index, part in enumerate(controller["parts"]):
        if (part.get("robot_index") != index or part.get("input_type") != "absolute"
                or part.get("action_split_indexes") != {"right": [0, 7], "right_gripper": [7, 8]}
                or not part.get("controller_source_sha256") or not part.get("gripper_source_sha256")):
            raise ValueError("native controller partition/source does not match two Panda 7+1 commands")
    for index, component in enumerate(contract["action_components"]):
        pair = (component.get("unit"), component.get("control_mode"))
        if component.get("index", index) != index or pair not in {
                ("rad", "absolute_joint_position"), ("normalized", "normalized_gripper_command")}:
            raise ValueError("mixed-unit control component is incomplete")
        if (pair[0] == "normalized") != (index % 8 == 7):
            raise ValueError("gripper and joint commands do not match native 7+1 partitions")
    for component in contract["proprio_components"]:
        if component.get("position_unit") not in {"rad", "m"} or component.get("velocity_unit") not in {"rad/s", "m/s"}:
            raise ValueError("proprioception units are incomplete")
    result, source = _check_outer(attempt, stream, manifest_path, manifest)
    prefix = manifest.get("execution_valid") is not True or bool(manifest.get("uncertain_tail"))
    if manifest.get("physics_valid") is False or prefix and not allow_valid_prefix:
        raise ValueError("invalid or uncertain execution requires explicit valid-prefix qualification")
    clock = contract["clock"]
    dt, physics_dt = float(clock["control_timestep_s"]), float(clock["model_timestep_s"])
    substeps = int(clock["expected_substeps"])
    if dt <= 0 or physics_dt <= 0 or not math.isclose(dt, physics_dt * substeps, abs_tol=1e-10):
        raise ValueError("native clock/substep contract is inconsistent")
    if (not math.isclose(float(clock["environment_control_hz"]), 1. / dt)
            or not math.isclose(float(clock["model_physics_hz"]), 1. / physics_dt)):
        raise ValueError("native sensor/control frequency differs from its declared physical clock")
    low = np.asarray(_vector(contract["action_spec"]["low"], 16, "action lower bound"))
    high = np.asarray(_vector(contract["action_spec"]["high"], 16, "action upper bound"))
    if (low > high).any():
        raise ValueError("invalid action bounds")
    if len({sample["sample_id"] for sample in samples}) != len(samples):
        raise ValueError("native sample identities are not unique")
    failed_calls = {event.get("call_index") for event in events if event.get("ok") is False}
    failed_intervals = [(event.get("start_env_tick"), event.get("end_env_tick")) for event in events
                        if event.get("ok") is False and type(event.get("start_env_tick")) is int and type(event.get("end_env_tick")) is int]
    media, rows = {}, []
    episode = result.get("physical_episode_id") or result.get("episode_id") or str(attempt.resolve())
    max_age = int(contract.get("max_frame_age_env_ticks", 20))
    for index, action in enumerate(actions):
        pre, post = samples[index:index+2]
        start, end = action["start_env_tick"], action["end_env_tick"]
        if (type(action.get("action_index")) is not int or action["action_index"] < 0
                or index > 0 and action["action_index"] <= actions[index-1]["action_index"]
                or type(start) is not int or type(end) is not int or start < 0
                or action.get("valid") is not True or action["pre_sample_id"] != pre["sample_id"]
                or action["post_sample_id"] != post["sample_id"] or start != pre["env_tick"]
                or end != post["env_tick"] or end - start != 1
                or action["physics_substeps"] != substeps):
            raise ValueError("native control edge does not align with its pre/post samples")
        for expected, actual in ((pre["sim_time"], action["start_sim_time"]),
                                 (post["sim_time"], action["end_sim_time"]), (dt, post["sim_time"] - pre["sim_time"])):
            if not math.isfinite(actual) or not math.isclose(expected, actual, rel_tol=1e-7, abs_tol=1e-8):
                raise ValueError("native control/sample physical time is inconsistent")
        for sample in (pre, post):
            state = sample.get("teacher_state", {})
            qpos = _vector(state.get("qpos"), 25, "native qpos")
            qvel = _vector(state.get("qvel"), 24, "native qvel")
            positions = _vector(sample["proprio_position"], 18, "native proprio position")
            velocities = _vector(sample["proprio_velocity"], 18, "native proprio velocity")
            for j, component in enumerate(contract["proprio_components"]):
                qi, vi = component.get("qpos_index"), component.get("qvel_index")
                if (type(qi) is not int or not 0 <= qi < 25 or type(vi) is not int or not 0 <= vi < 24
                        or positions[j] != qpos[qi] or velocities[j] != qvel[vi]):
                    raise ValueError("proprioception does not match its declared native joint-state indexes")
        requested = _vector(action["requested_env_action"], 16, "requested environment action")
        accepted = _vector(action["accepted_env_action"], 16, "accepted environment action")
        if requested != accepted or (np.asarray(accepted) < low).any() or (np.asarray(accepted) > high).any():
            raise ValueError("accepted controls differ from the declared native command contract")
        fault = action.get("fault_injection")
        fault_affected = False
        if fault is not None:
            if (result.get("execution_role") != "challenge_collection"
                    or fault.get("execution_role") != "challenge_collection"
                    or fault.get("mode") not in {"donor_first_grasp_dropout", "receiver_stuck_open", "donor_all_grasps_dropout"}
                    or type(fault.get("affected")) is not bool or type(fault.get("changed")) is not bool
                    or not fault.get("source_sha256") or not fault.get("native_mapping_source_sha256")):
                raise ValueError("actuator intervention must be a declared, source-bound challenge condition")
            original = _vector(fault.get("generator_requested_env_action"), 16, "original generated control")
            delivered = _vector(fault.get("delivered_env_action"), 16, "fault-delivered native control")
            indexes = fault.get("affected_action_indexes", [])
            if (not indexes or any(type(j) is not int or j not in {7, 15} for j in indexes)
                    or delivered != requested or fault["changed"] != (original != delivered)
                    or any(original[j] != delivered[j] for j in range(16) if j not in indexes)):
                raise ValueError("actuator fault metadata does not match its actual native delivered command")
            fault_affected = fault["affected"]
        observation = {"proprio_position": _vector(pre["proprio_position"], 18, "proprio position"),
            "proprio_velocity": _vector(pre["proprio_velocity"], 18, "proprio velocity"),
            "rgb": _media(stream, action.get("observation_rgb", pre.get("rgb")), start, media,
                          max_age=max_age, require_images=require_images, files=manifest["files"],
                          sensor_policy=contract.get("sensor_policy", {}))}
        next_observation = {"proprio_position": _vector(post["proprio_position"], 18, "post proprio position"),
            "proprio_velocity": _vector(post["proprio_velocity"], 18, "post proprio velocity")}
        tool_failed = action.get("program_span", {}).get("call_index") in failed_calls or any(
            a < end and b > start for a, b in failed_intervals)
        final = index == len(actions) - 1
        terminated = final and manifest.get("terminated") is True and not prefix
        truncated = final and (manifest.get("truncated") is True or prefix)
        labels = {"task_success": None if prefix else manifest.get("task_success"),
            "terminated": terminated, "truncated": truncated, "bootstrap": not terminated,
            "termination_reason": "qualified_prefix_of_uncertain_execution" if prefix else manifest.get("termination_reason"),
            "imitation_mask": not prefix and manifest.get("task_success") is True and manifest.get("physics_valid") is True and not tool_failed and not fault_affected,
            "failed_tool_interval": tool_failed, "native_predicates_before": pre.get("native_predicates", {}),
            "native_predicates_after": post.get("native_predicates", {})}
        if fault is not None:
            labels["fault_injection"] = fault
            labels["actuator_fault_affected"] = fault_affected
        row = {"episode_id": episode, "transition_index": index, "start_env_tick": start, "end_env_tick": end,
            "segment_id": "segment_" + source["stream_manifest_sha256"][7:23],
            "native_action_index": action["action_index"], "pre_sample_id": str(pre["sample_id"]),
            "post_sample_id": str(post["sample_id"]),
            "start_sim_time": pre["sim_time"], "end_sim_time": post["sim_time"],
            "physics_substeps": substeps, "action": accepted, "requested_action": requested,
            "observation": observation, "next_observation": next_observation,
            "labels_json": json.dumps(labels, sort_keys=True, allow_nan=False),
            "provenance_json": json.dumps({"contract_hash": manifest["contract_hash"], "view": view,
                "proprio_generated_program_consumed": action.get("proprio_generated_program_consumed") is True,
                "rgb_generated_program_consumed": action.get("observation_rgb", {}).get("generated_program_consumed") is True if action.get("observation_rgb") else False,
                "rgb_source": action.get("observation_rgb", {}).get("source") if action.get("observation_rgb") else None,
                "rgb_unavailable_reason": action.get("rgb_unavailable_reason"),
                "latest_recorded_rgb_capture_env_tick": action.get("latest_recorded_rgb_capture_env_tick"),
                "physics_valid": manifest.get("physics_valid"), "physics_validation_scope": manifest.get("physics_validation_scope"),
                "valid_prefix_only": prefix, "program_span": action.get("program_span"), "source": source}, sort_keys=True)}
        if view == "offline_teacher":
            row["teacher_json"] = json.dumps({"pre": pre.get("teacher_state"), "post": post.get("teacher_state")}, sort_keys=True, allow_nan=False)
        rows.append(row)
    public_contract = {key: contract[key] for key in ("schema", "clock", "action_spec", "sensor_policy", "controller") if key in contract}
    public_contract["action_components"] = [{k: row[k] for k in ("index", "name", "unit", "control_mode") if k in row}
                                            for row in contract["action_components"]]
    public_contract["proprio_components"] = [{k: row[k] for k in ("index", "name", "qpos_index", "qvel_index", "position_unit", "velocity_unit") if k in row}
                                            for row in contract["proprio_components"]]
    return rows, media, {"contract": contract if view == "offline_teacher" else public_contract, "contract_hash": manifest["contract_hash"],
        "source": source, "source_attempt": str(attempt.resolve()), "episode_id": episode,
        "split_group": result.get("root_physical_episode_id", episode), "legacy": False,
        "valid_prefix_only": prefix, "physics_valid": manifest.get("physics_valid"),
        "physics_validation_scope": manifest.get("physics_validation_scope"),
        "execution_valid": manifest.get("execution_valid"), "native_action_count": len(actions),
        "sample_count": len(samples), "task_success": manifest.get("task_success"),
        "terminated": manifest.get("terminated"), "truncated": manifest.get("truncated"),
        "termination_reason": manifest.get("termination_reason"),
        "source_identity": {key: result.get(key) for key in ("task", "seed", "physical_episode_id", "parent_attempt_id", "execution_role",
            "agent_bundle_hash", "program_bundle_hash", "program_hash", "budget_hash", "protocol_hash", "agent_profile")}}


def _legacy_rows(attempt):
    path = attempt / "host/trajectory.jsonl"
    if not path.is_file():
        raise ValueError("no supported ASPIRE native stream or explicit legacy teacher stream")
    raw = _jsonl(path)
    rows = [{"episode_id": str(attempt.resolve()), "transition_index": i,
        "teacher_json": json.dumps(item, sort_keys=True, allow_nan=False),
        "labels_json": json.dumps({"imitation_mask": False, "bootstrap": False, "terminated": False,
            "truncated": True, "task_success": None, "termination_reason": "legacy_alignment_units_unverified"}),
        "provenance_json": json.dumps({"legacy": True, "units": "unknown", "view": "offline_teacher"})}
        for i, item in enumerate(raw)]
    return rows, {}, {"legacy": True, "source_schema": "legacy_host_trajectory", "units": "unknown",
        "source_attempt": str(attempt.resolve()), "source_sha256": _file_hash(path),
        "split_group": "legacy_unverified_lineage", "contract_hash": None}


def _parquet_once(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    descriptor, temporary = tempfile.mkstemp(prefix=".parquet-", dir=path.parent)
    os.close(descriptor)
    try:
        pq.write_table(pa.Table.from_pylist(rows), temporary)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != Path(temporary).read_bytes():
                raise ValueError("immutable ASPIRE Parquet shard differs") from None
    finally:
        Path(temporary).unlink(missing_ok=True)


def _copy_media_once(destination, data):
    if destination.exists():
        if destination.read_bytes() != data:
            raise ValueError("ASPIRE media hash collision")
        return
    descriptor, temporary = tempfile.mkstemp(prefix=".media-", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.read_bytes() != data:
                raise ValueError("concurrent immutable ASPIRE media differs") from None
    finally:
        Path(temporary).unlink(missing_ok=True)


def export_aspire(attempt_dirs, output, *, view="online_runtime", require_images=False,
                  allow_valid_prefix=False):
    if view not in {"online_runtime", "offline_teacher"}:
        raise ValueError("ASPIRE view must be online_runtime or offline_teacher")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": SCHEMA, "view": view, "require_images": bool(require_images),
        "allow_valid_prefix": bool(allow_valid_prefix), "shards": [], "files": {}, "format": "Apache Parquet",
        "action_semantics": "16 accepted absolute joint-position / normalized-gripper environment commands; never next-qpos or motor-torque proxies",
        "input_allowlist": ["proprio_position", "proprio_velocity", "past_rgb_descriptor"],
        "labels_are_not_online_observations": True, "legacy_online_allowed": False,
        "sequence_unit": "one immutable shard/segment; never concatenate checkpoint branches sharing a physical episode id",
        "termination_encoding": "terminated/truncated apply only to the final edge; bootstrap is false for true terminals",
        "sensor_encoding": "only declared raw past robot frames within max age; no future frames or invented sensor frequency"}
    attempts = [Path(path).resolve() for path in attempt_dirs]
    if len(attempts) != len(set(attempts)):
        raise ValueError("duplicate source attempts must not double dataset/root counts")
    for attempt in attempts:
        if (attempt / "native_stream/stream_manifest.json").is_file():
            rows, media, metadata = _new_rows(attempt, view=view, require_images=require_images,
                                             allow_valid_prefix=allow_valid_prefix)
        else:
            if view != "offline_teacher":
                raise ValueError("legacy host trajectories are not qualified online robot observations")
            rows, media, metadata = _legacy_rows(attempt)
        if not rows:
            raise ValueError("zero-action/code errors are not robot trajectory shards")
        key = digest({"source": metadata, "view": view, "rows": rows})[7:]
        relative = "data/" + key + ".parquet"
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        _parquet_once(target, rows)
        manifest["files"][relative] = _file_hash(target)
        for ref, source in media.items():
            destination = output / ref
            destination.parent.mkdir(parents=True, exist_ok=True)
            data = source.read_bytes()
            _copy_media_once(destination, data)
            manifest["files"][ref] = _file_hash(destination)
        manifest["shards"].append({"path": relative, "rows": len(rows), **metadata})
    manifest["rows"] = sum(row["rows"] for row in manifest["shards"])
    manifest["dataset_hash"] = digest(manifest)
    _publish(output / "dataset_manifest.json", manifest)
    return manifest


class AspireDataset:
    def __init__(self, root):
        import pyarrow.parquet as pq
        self.root = Path(root)
        self.manifest = _read(self.root / "dataset_manifest.json")
        body = {k: v for k, v in self.manifest.items() if k != "dataset_hash"}
        if self.manifest.get("schema") != SCHEMA or digest(body) != self.manifest["dataset_hash"]:
            raise ValueError("ASPIRE dataset manifest changed")
        for name, sha in self.manifest["files"].items():
            if _file_hash(_inside(self.root, name)) != sha:
                raise ValueError("ASPIRE dataset shard or media changed")
        self.rows = [row for shard in self.manifest["shards"]
                     for row in pq.read_table(self.root / shard["path"]).to_pylist()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = copy.deepcopy(self.rows[index])
        row["labels"] = json.loads(row.pop("labels_json"))
        row["provenance"] = json.loads(row.pop("provenance_json"))
        if "teacher_json" in row:
            row["teacher"] = json.loads(row.pop("teacher_json"))
        if "action" in row:
            row["action"] = np.asarray(row["action"], dtype=np.float64)
            row["requested_action"] = np.asarray(row["requested_action"], dtype=np.float64)
            for observation in ("observation", "next_observation"):
                for key in ("proprio_position", "proprio_velocity"):
                    row[observation][key] = np.asarray(row[observation][key], dtype=np.float64)
        return row

    def load_rgb(self, index):
        from PIL import Image
        row = self[index]
        descriptor = row.get("observation", {}).get("rgb")
        if descriptor is None:
            return None
        path = _inside(self.root, descriptor["ref"])
        if _file_hash(path) != descriptor["sha256"]:
            raise ValueError("dataset RGB changed after loader admission")
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))

    def batch(self, indices):
        rows = [self[index] for index in indices]
        if any("action" not in row for row in rows):
            raise ValueError("legacy teacher inspection rows cannot become action-training batches")
        if len({row["provenance"]["contract_hash"] for row in rows}) > 1:
            raise ValueError("a training batch cannot silently mix different native action/unit contracts")
        return {"action": np.stack([row["action"] for row in rows]),
            "requested_action": np.stack([row["requested_action"] for row in rows]),
            "dt": np.asarray([row["end_sim_time"] - row["start_sim_time"] for row in rows]),
            "physics_substeps": np.asarray([row["physics_substeps"] for row in rows], dtype=np.int64),
            "proprio_position": np.stack([row["observation"]["proprio_position"] for row in rows]),
            "proprio_velocity": np.stack([row["observation"]["proprio_velocity"] for row in rows]),
            **{name: np.asarray([row["labels"][name] for row in rows], dtype=bool)
               for name in ("terminated", "truncated", "bootstrap", "imitation_mask")}}
