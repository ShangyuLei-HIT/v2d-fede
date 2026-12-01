"""Cold native tote replay validation, independent of the Fake T0 comparator.

The restore procedure opens the source USD again, repeats settling and submits
the recorded actuator commands to PhysX. A checkpoint is an action boundary in
that continuous replay; no body, joint or terminal state is assigned from a
snapshot. Passing this comparator establishes T1 only for the measured pair.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from pathlib import Path

from .adapters.base import action_digest, canonical_hash
from .replay import _evidence_error

TOLERANCES = {
    "position_m": 0.002,
    "angle_rad": 0.004,
    "linear_velocity_m_s": 0.02,
    "angular_velocity_rad_s": 0.02,
    "joint_position_si": 0.002,
    "joint_velocity_si_s": 0.02,
    "controller_target_si": 0.0,
    "time_s": 1e-8,
    "other_numeric": 1e-9,
}


# Independent from existing state/grader tolerances. This is a frozen comparison
# contract; passing only qualifies the measured native pair, never a scene family.
NATIVE_STEP_PROFILE = {
    "schema": "fede.eal.tote_native_step_tolerances.v1",
    "position_m": 0.002, "normal_component": 0.002,
    "impulse_Ns": 0.0001, "separation_m": 0.0002,
    "native_drive_target_si": 0.0, "time_s": 1e-8,
    "normal_unit_norm_tolerance": 0.01,
    "contact_matching": "oriented_actor_collider_type_then_complete_bipartite_points",
    "coverage": "every_physics_step_requires_reported_callback",
}


def _file_digest(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def native_result_hash(result):
    """Content identity excludes the local transport handle of sealed journals."""
    from .tote_native_journal import SCHEMA
    data = {k: v for k, v in result.items() if k not in {"native_step_journal_path", "native_media_attempt_path"}}
    reference = data.get("native_step_journal")
    if isinstance(reference, str):
        from .native_journal_codec import detect_codec, journal_filename
        codec = detect_codec(reference)
        data["native_step_journal"] = {"path": journal_filename(codec),
            "sha256": _file_digest(reference), "schema": SCHEMA,
            "committed_actions": len(result.get("actions", [])), **({"codec": codec} if codec != "jsonl" else {})}
    return canonical_hash(data)


def _journal_path(result):
    from .tote_native_journal import SCHEMA
    from .native_journal_codec import validate_codec, detect_codec
    reference = result.get("native_step_journal")
    if isinstance(reference, str) and reference:
        path, expected = Path(reference), None
    elif isinstance(reference, Mapping):
        required = {"path", "sha256", "schema"}
        if not required <= reference.keys() or reference.keys() - required - {"committed_actions", "codec"} or reference["schema"] != SCHEMA:
            raise ValueError("native journal reference schema is invalid")
        validate_codec(reference.get("codec", "jsonl"))
        if "committed_actions" in reference and (type(reference["committed_actions"]) is not int
                or reference["committed_actions"] != len(result["actions"])):
            raise ValueError("native journal descriptor has a different action count")
        logical = Path(reference["path"])
        if (logical.is_absolute() or ".." in logical.parts or str(logical) != reference["path"]
                or reference["path"] in {"", "."} or "\\" in reference["path"]):
            raise ValueError("native journal reference must be a canonical relative path")
        if not isinstance(reference["sha256"], str) or len(reference["sha256"].removeprefix("sha256:")) != 64:
            raise ValueError("native journal requires a content hash")
        handle = result.get("native_step_journal_path")
        if not handle:
            raise ValueError("native journal content has no verified local transport path")
        path, expected = Path(handle), reference["sha256"]
    else:
        raise ValueError("native journal reference is missing or malformed")
    if not path.is_file() or path.is_symlink():
        raise ValueError("native journal is missing or is an untrusted symlink")
    if expected is not None and _file_digest(path).removeprefix("sha256:") != expected.removeprefix("sha256:"):
        raise ValueError("native journal hash mismatch")
    if isinstance(reference, Mapping) and detect_codec(path) != reference.get("codec", "jsonl"):
        raise ValueError("native journal codec differs from its frozen descriptor")
    return path


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate_contacts(reports):
    if not isinstance(reports, list):
        raise TypeError("native contact reports must be an array")
    for report in reports:
        if not isinstance(report, dict) or set(report) != {
                "type", "collider0", "collider1", "actor0", "actor1", "points", "friction_anchors"}:
            raise ValueError("native contact report fields are incomplete")
        if not isinstance(report["type"], str) or report["type"].rsplit(".", 1)[-1] not in {
                "CONTACT_FOUND", "CONTACT_LOST", "CONTACT_PERSIST"}:
            raise ValueError("native contact report type is unknown")
        if any(not isinstance(report[k], str) or not report[k].startswith("/")
               for k in ("actor0", "actor1", "collider0", "collider1")):
            raise ValueError("native contact identity is not an absolute prim path")
        for field in ("points", "friction_anchors"):
            if not isinstance(report[field], list):
                raise TypeError("native contact point data is not an array")
            for point in report[field]:
                required = {"position_m", "impulse_Ns"} | ({"normal", "separation_m"} if field == "points" else set())
                if not isinstance(point, dict) or set(point) != required:
                    raise ValueError("native contact point fields are incomplete")
                for key in required - {"separation_m"}:
                    value = point[key]
                    if not isinstance(value, list) or len(value) != 3 or not all(_finite_number(v) for v in value):
                        raise ValueError("native contact vector is invalid")
                if field == "points":
                    if not _finite_number(point["separation_m"]):
                        raise ValueError("native contact separation is invalid")
                    if abs(math.sqrt(sum(v*v for v in point["normal"])) - 1) > NATIVE_STEP_PROFILE["normal_unit_norm_tolerance"]:
                        raise ValueError("native contact normal is not a unit vector")


def _g1_effort_limits(result, names):
    """Use the actual pinned source body/profile and controller hand fraction."""
    from .scenes.embodiments import native_profile
    from .scenes.catalog import sorting_runtime_contract
    profile = native_profile("g1_dex3")
    context = result["native_episode_context"]
    limits = profile["native_robot_manifest"]["joint_limits"]
    if (context.get("robot_profile_sha256") != canonical_hash(profile)
            or context.get("robot_asset_sha256", "").removeprefix("sha256:") != profile["usd_sha256"]
            or not isinstance(names, list) or len(names) != len(set(names)) or set(names) != set(limits)):
        raise ValueError("G1 native effort DOFs or frozen source profile differ")
    fraction = sorting_runtime_contract()["runtime_settings"]["effective"]["physics"]["hand_torque_fraction"]
    if not _finite_number(fraction) or not 0 < fraction <= 1:
        raise ValueError("G1 source hand torque fraction is invalid")
    if context.get("g1_motor_limits_sha256") != canonical_hash({
            "schema": "fede.eal.g1_source_motor_limits.v1", "profile_sha256": canonical_hash(profile),
            "hand_torque_fraction": fraction}):
        raise ValueError("G1 native motor limits are not bound to the frozen source controller settings")
    hands = set(profile["joint_groups"]["left_gripper"] + profile["joint_groups"]["right_gripper"])
    ceilings = [limits[name]["effort_nm"] * (fraction if name in hands else 1.) for name in names]
    if not all(_finite_number(value) and value > 0 for value in ceilings):
        raise ValueError("G1 source effort ceilings are incomplete")
    return ceilings


def _validate_g1_efforts(snapshot, ceilings, *, command_boundary=False, names=None, targets=None):
    import numpy as np
    fields = {"control_source", "native_dtype", "requested_efforts", "applied_efforts"}
    if command_boundary:
        fields |= {"joint_names", "position_targets", "velocity_targets"}
    if (not isinstance(snapshot, dict) or set(snapshot) != fields
            or snapshot.get("control_source") != "AMO_native_joint_efforts"
            or snapshot.get("native_dtype") not in {"float32", "float64"}):
        raise ValueError("G1 native effort evidence fields/source are incomplete")
    for field in ("requested_efforts", "applied_efforts"):
        value = snapshot[field]
        if not isinstance(value, list) or len(value) != len(ceilings) or not all(_finite_number(v) for v in value):
            raise ValueError("G1 native effort dimensions or values are invalid")
    expected = np.clip(snapshot["requested_efforts"], -np.asarray(ceilings), ceilings).astype(snapshot["native_dtype"]).tolist()
    if snapshot["applied_efforts"] != expected:
        raise ValueError("G1 native applied torques differ from source motor clipping")
    if command_boundary and (snapshot["joint_names"] != names or snapshot["position_targets"] != targets
            or set(targets) != set(names) or not all(_finite_number(v) for v in targets.values())
            or snapshot["velocity_targets"] != {}):
        raise ValueError("G1 native controller targets or ordered DOFs differ from recorded command")


def _validated_native_commands(result):
    """Stream complete commands and bind each physical row to sealed action edges."""
    from .tote_native_journal import committed_commands
    actions, observations = result["actions"], result["observations"]
    if len(observations) != len(actions) + 1:
        raise ValueError("native journal requires one pre/post sample for each action")
    frequency = result["native_episode_context"]["physics_hz"]
    if not _finite_number(frequency) or frequency <= 0:
        raise ValueError("native journal physics frequency is invalid")
    expected_dt, count = 1.0 / frequency, 0
    from .environment_actuator_evidence import validate_evidence, validate_state
    environment_evidence = validate_evidence(result)
    previous_environment_state = environment_evidence["initial_state"] if environment_evidence else None
    is_g1 = result.get("capability", {}).get("embodiment") == "g1_dex3"
    ceilings = _g1_effort_limits(result, observations[0]["world_fact"]["joint_names"]) if is_g1 else None
    journal_path = _journal_path(result)
    for command in committed_commands(journal_path):
        if command.get("committed") is not True:
            raise ValueError("native journal has an uncertain tail: " + str(command.get("reason")))
        if count >= len(actions):
            raise ValueError("native journal has extra commands beyond its action stream")
        edge, pre, post = actions[count], observations[count], observations[count+1]
        begin, applied, commit = command["begin"], command["applied"], command["commit"]
        for row in (begin, applied, *command["steps"], commit):
            if type(row["action_index"]) is not int or row["action_index"] != count or type(row["physics_tick"]) is not int:
                raise ValueError("native journal action/step coordinates must be exact integers")
        if (begin.get("pre_sample_id") != pre["sample_id"]
                or commit.get("post_sample_id") != post["sample_id"]
                or begin["physics_tick"] != pre["physics_tick"]
                or commit["physics_tick"] != post["physics_tick"]
                or begin.get("requested") != edge["requested"]
                or begin.get("clipped") != edge["clipped"]
                or commit.get("action_sha256") != canonical_hash(edge)):
            raise ValueError("native journal command is not bound to its recorded action/sample edges")
        if "executed_hold_ticks" in commit:
            from .policy_rejection import validate_elevation_motion_stop
            stop = commit["early_stop"]
            validate_elevation_motion_stop(stop, tick=post["physics_tick"], post=post)
            failure = result.get("policy_failure", result.get("reference_rejection", {}))
            if (failure.get("native_guard") != stop or commit["executed_hold_ticks"] != edge["hold_ticks"]
                    or edge.get("error_ref") != f"{journal_path.name}#early_stop:{count}"
                    or edge.get("applied") != {**edge["clipped"], "hold_ticks": edge["hold_ticks"]}):
                raise ValueError("native partial action is not bound to its typed physical rejection")
        elif edge.get("applied") != edge.get("clipped"):
            raise ValueError("native applied command differs without a typed partial hold")
        targets = applied.get("native_drive_targets")
        ordered_names = pre["world_fact"]["joint_names"]
        names = set(ordered_names)
        if is_g1:
            if post["world_fact"]["joint_names"] != ordered_names:
                raise ValueError("G1 native DOF order changed across physical boundaries")
            expected_targets = {**pre["world_fact"]["controller_state"]["position_targets"],
                                **edge["applied"]["joint_positions"]}
            _validate_g1_efforts(targets, ceilings, command_boundary=True, names=ordered_names, targets=expected_targets)
            if post["world_fact"]["controller_state"]["position_targets"] != expected_targets:
                raise ValueError("G1 post-state controller targets differ from submitted command")
        else:
            if not isinstance(targets, dict) or set(targets) != {"position_targets", "velocity_targets"}:
                raise ValueError("native drive target readback is incomplete")
            for values in targets.values():
                if not isinstance(values, dict) or set(values) != names or not all(_finite_number(v) for v in values.values()):
                    raise ValueError("native drive target dimensions or values are invalid")
        if not isinstance(applied.get("terminal_results"), list):
            raise TypeError("native applied terminal evidence is missing")
        if type(edge["hold_ticks"]) is not int or edge["hold_ticks"] < 1 or len(command["steps"]) != edge["hold_ticks"]:
            raise ValueError("native journal hold duration differs from action envelope")
        previous_time = pre["sim_time"]
        for index, step in enumerate(command["steps"], 1):
            if "native_step_clock" in result["native_episode_context"]:
                from .native_step_clock import validate as validate_step_clock
                validate_step_clock(step, result["native_episode_context"]["native_step_clock"], frequency,
                                    time_tolerance_s=NATIVE_STEP_PROFILE["time_s"])
            elif "engine_time_seconds" in step:
                raise ValueError("native SDK step time lacks its declared clock protocol")
            if (type(step["physics_tick"]) is not int or step["physics_tick"] != pre["physics_tick"] + index
                    or not _finite_number(step.get("dt")) or abs(step["dt"] - expected_dt) > NATIVE_STEP_PROFILE["time_s"]
                    or not _finite_number(step.get("sim_time"))
                    or abs(step["sim_time"] - previous_time - expected_dt) > NATIVE_STEP_PROFILE["time_s"]):
                raise ValueError("native journal physical step clock is invalid")
            previous_time = step["sim_time"]
            if (step.get("contact_coverage") != "reported" or type(step.get("contact_callback_count")) is not int
                    or step["contact_callback_count"] < 1):
                raise ValueError("native journal contact coverage is unknown or incomplete")
            _validate_contacts(step.get("contact_reports"))
            if environment_evidence:
                validate_state(step.get("environment_actuator_state"), environment_evidence["profiles"],
                    previous=previous_environment_state, dt=expected_dt)
                previous_environment_state = step["environment_actuator_state"]
            elif "environment_actuator_state" in step:
                raise ValueError("native environment targets lack their source profile and initial anchor")
            if is_g1:
                _validate_g1_efforts(step.get("native_effort_state"), ceilings)
                if step["native_effort_state"]["native_dtype"] != targets["native_dtype"]:
                    raise ValueError("G1 native torque dtype changed across a physical command")
            elif "native_effort_state" in step:
                raise ValueError("wheel-drive native step unexpectedly claims G1 effort controls")
        if abs(command["steps"][-1]["sim_time"] - post["sim_time"]) > NATIVE_STEP_PROFILE["time_s"]:
            raise ValueError("native journal final step does not reach its post sample")
        count += 1
        yield command
    if count != len(actions):
        raise ValueError("native journal is missing committed action boundaries")


def _point_pair(left, right):
    if set(left) != set(right):
        return None
    drift = {}
    for key, a in left.items():
        group = {"normal": "normal_component"}.get(key, key)
        b = right[key]
        error = max(abs(float(x)-float(y)) for x,y in zip(a,b)) if isinstance(a,list) else abs(float(a)-float(b))
        if not math.isfinite(error) or error > NATIVE_STEP_PROFILE[group]:
            return None
        drift[group] = error
    return drift


def _matching(left, right, compare):
    """Find a full matching; greedy ordering can reject valid near-coincident points."""
    if len(left) != len(right):
        return None
    candidates = {(i,j): compare(a,b) for i,a in enumerate(left) for j,b in enumerate(right)}
    match = {}
    def visit(i, seen):
        for j in range(len(right)):
            if j in seen or candidates[i,j] is None:
                continue
            seen.add(j)
            if j not in match or visit(match[j], seen):
                match[j] = i
                return True
        return False
    if not all(visit(i,set()) for i in range(len(left))):
        return None
    maximum = {}
    for j,i in match.items():
        for key,value in candidates[i,j].items():
            maximum[key] = max(maximum.get(key,0.),value)
    return maximum


def _report_pair(left, right):
    for key in ("actor0", "actor1", "collider0", "collider1", "type"):
        if left[key] != right[key]:
            return None
    maximum = {}
    for field in ("points", "friction_anchors"):
        matched = _matching(left[field],right[field],_point_pair)
        if matched is None:
            return None
        for key,value in matched.items():
            maximum[key] = max(maximum.get(key,0.),value)
    return maximum


def _match_reports(left, right):
    from collections import defaultdict
    groups = []
    for reports in (left, right):
        grouped = defaultdict(list)
        for row in reports:
            grouped[tuple(row[k] for k in ("actor0", "actor1", "collider0", "collider1", "type"))].append(row)
        groups.append(grouped)
    if groups[0].keys() != groups[1].keys():
        return None
    maximum = {}
    for key in groups[0]:
        matched = _matching(groups[0][key], groups[1][key], _report_pair)
        if matched is None:
            return None
        for metric, value in matched.items():
            maximum[metric] = max(maximum.get(metric, 0.), value)
    return maximum


def compare_native_step_journals(source, replayed, *, prefix_actions=None):
    """Compare complete physics evidence with fixed contact-specific tolerances."""
    from itertools import zip_longest
    from .environment_actuator_evidence import validate_evidence
    errors, mismatches, maximum, steps = [], [], {}, 0
    try:
        environment_source = validate_evidence(source)
        environment_replay = validate_evidence(replayed)
        if environment_source != environment_replay:
            mismatches.append({"field": "environment_actuator_evidence", "reason": "native_environment_initial_anchor_or_profile_mismatch"})
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        errors.append(str(exc))
    if "native_step_journal" not in source:
        if errors or mismatches:
            return {"required": True, "status": "not_verified" if errors else "fail",
                "physics_steps_compared": 0, "evidence_errors": errors, "mismatches": mismatches}
        return {"required": False, "status": "not_required", "reason": "legacy_source_without_native_step_journal"}
    if "native_step_journal" not in replayed:
        errors.append("replay native step journal is missing")
    else:
        try:
            left = _validated_native_commands(source)
            right = _validated_native_commands(replayed)
            source_samples = {row["sample_id"]: i for i,row in enumerate(source["observations"])}
            replay_samples = {row["sample_id"]: i for i,row in enumerate(replayed["observations"])}
            for index,(a,b) in enumerate(zip_longest(left,right)):
                if prefix_actions is not None and index >= prefix_actions:
                    if b is not None:
                        raise ValueError("native prefix journal contains an unrequested suffix")
                    continue  # Exhaust/validate the full source, never silently trim a corrupt tail.
                if a is None or b is None:
                    raise ValueError("native journal action counts differ")
                if a["begin"]["physics_tick"] != b["begin"]["physics_tick"]:
                    raise ValueError("native journal action clocks differ")
                targets_a,targets_b = a["applied"]["native_drive_targets"],b["applied"]["native_drive_targets"]
                if targets_a != targets_b:
                    mismatches.append({"action_index":index,"field":"native_drive_targets","reason":"exact_native_target_mismatch"})
                if _normalized(a["applied"]["terminal_results"],source_samples) != _normalized(b["applied"]["terminal_results"],replay_samples):
                    mismatches.append({"action_index":index,"field":"terminal_results","reason":"applied_terminal_results_mismatch"})
                if len(a["steps"]) != len(b["steps"]):
                    raise ValueError("native journal action hold duration differs")
                for x,y in zip(a["steps"],b["steps"]):
                    steps += 1
                    if (x["physics_tick"] != y["physics_tick"] or abs(x["sim_time"]-y["sim_time"]) > NATIVE_STEP_PROFILE["time_s"]
                            or x["contact_callback_count"] != y["contact_callback_count"]):
                        mismatches.append({"action_index":index,"physics_tick":x["physics_tick"],"reason":"step_clock_or_callback_count_mismatch"})
                    if x.get("native_effort_state") != y.get("native_effort_state"):
                        mismatches.append({"action_index": index, "physics_tick": x["physics_tick"],
                            "field": "native_effort_state", "reason": "exact_native_effort_mismatch"})
                    if x.get("environment_actuator_state") != y.get("environment_actuator_state"):
                        mismatches.append({"action_index": index, "physics_tick": x["physics_tick"],
                            "field": "environment_actuator_state", "reason": "exact_native_environment_target_mismatch"})
                    matched = _match_reports(x["contact_reports"],y["contact_reports"])
                    if matched is None:
                        mismatches.append({"action_index":index,"physics_tick":x["physics_tick"],"reason":"contact_geometry_or_impulse_mismatch"})
                    else:
                        for key,value in matched.items():
                            maximum[key] = max(maximum.get(key,0.),value)
        except (OSError,ValueError,TypeError,KeyError,IndexError,AttributeError) as exc:
            errors.append(str(exc))
    return {"required": True, "status": "not_verified" if errors else "fail" if mismatches else "pass",
            "profile": copy.deepcopy(NATIVE_STEP_PROFILE), "profile_sha256": canonical_hash(NATIVE_STEP_PROFILE),
            "physics_steps_compared":steps,"max_abs_drift":maximum,
            "evidence_errors":errors,"mismatches":mismatches}


def native_episode_context(backend):
    """Bind replay to the actual backend inputs, including initialization."""
    context = {
        "backend": "isaac_tote_exchange",
        "stage_sha256": backend.stage_hash,
        "scene_manifest_sha256": canonical_hash(backend.manifest),
        "source_scene_sha256": backend.manifest.get("source_scene_sha256"),
        "robot_profile_sha256": canonical_hash(backend.profile),
        "robot_asset_sha256": backend.profile["usd_sha256"],
        "task_spec_sha256": canonical_hash(backend.spec),
        "settle_steps": backend.settle_steps,
        "physics_hz": backend.manifest["physics_hz"],
        "render_enabled": backend.render,
        "simulator_version": getattr(backend, "simulator_version", "unknown"),
    }
    if getattr(backend, "native_step_clock", None) is not None:
        context["native_step_clock"] = copy.deepcopy(backend.native_step_clock)
    if getattr(backend, "native_initial_joint_state", None) is not None:
        context["native_initial_joint_state"] = copy.deepcopy(backend.native_initial_joint_state)
    if getattr(backend, "native_sdk_initial_joint_defaults", None) is not None:
        receipt = backend.native_sdk_initial_joint_defaults
        context["native_sdk_initial_joint_defaults"] = {key: copy.deepcopy(receipt[key]) for key in
            ("protocol", "native_dof_order", "source_positions_rad", "default_velocities_rad_s", "default_efforts_nm")}
    if backend.profile.get("id") == "g1_dex3":
        context["g1_motor_limits_sha256"] = canonical_hash({
            "schema": "fede.eal.g1_source_motor_limits.v1", "profile_sha256": context["robot_profile_sha256"],
            "hand_torque_fraction": backend.balance_controller.settings.hand_torque_fraction})
    from .environment_actuator_evidence import collect_profiles
    profiles,required=collect_profiles(getattr(backend,"elevation_stations",{}),
        backend.manifest.get("elevation_stations",{}) or {})
    if profiles or required:
        context.update(environment_actuator_evidence_required=required,
            environment_actuator_profiles=copy.deepcopy(profiles),
            environment_actuator_profiles_sha256=canonical_hash(profiles))
    scene = getattr(backend, "scene_contract", None)
    if scene is not None:
        context["procedural_scene"] = {key: scene[key] for key in
            ("scene_spec_hash", "scene_content_hash", "initialization_spec_hash")}
        context["execution_versions"] = copy.deepcopy(getattr(backend, "runtime_versions", {}))
    return context


def prepare_native_replay(source, profile, *, checkpoint_action_index=None,
                          allow_empty_source_suffix=False):
    """Validate the complete source stream before any stage is reopened.

    A branch supplies its own nonempty suffix, so it may reconstruct the last
    committed source boundary. Full source replay still requires both parts.
    Terminal history is checked in the live prefix before any child action.
    """
    from .backends.isaac_tote import validate_command

    error = _native_evidence_error(source)
    if error:
        raise ValueError("Native replay source: " + error)
    if _requires_native_media(source):
        _verified_tote_media(source)
    if "native_step_journal" in source:
        for _ in _validated_native_commands(source):
            pass  # Exhaust the durable journal before any stage is reopened.
    actions = source["actions"]
    if len(actions) < (1 if allow_empty_source_suffix else 2):
        required = "one committed native action" if allow_empty_source_suffix else "two native actions"
        raise ValueError("Prefix/suffix replay requires at least " + required)
    default_boundary = max(1, len(actions) // 2) if allow_empty_source_suffix else len(actions) // 2
    boundary = default_boundary if checkpoint_action_index is None else checkpoint_action_index
    last_boundary = len(actions) if allow_empty_source_suffix else len(actions) - 1
    if type(boundary) is not int or not 0 < boundary <= last_boundary:
        requirement = "a nonempty committed prefix" if allow_empty_source_suffix else "nonempty prefix and suffix"
        raise ValueError("checkpoint_action_index must leave " + requirement)
    commands = []
    for edge in actions:
        command = copy.deepcopy(edge["requested"])
        applied = validate_command(command, profile, physics_hz=source["native_episode_context"].get("physics_hz"))
        if applied != edge.get("clipped"):
            raise ValueError("Source requested/clipped/applied actuator evidence differs")
        if applied["hold_ticks"] != edge.get("hold_ticks"):
            from .policy_rejection import validate_elevation_motion_stop
            index = len(commands)
            failure = source.get("policy_failure", source.get("reference_rejection", {}))
            stop = failure.get("native_guard")
            if (index != len(actions) - 1 or type(edge.get("hold_ticks")) is not int
                    or not 0 < edge["hold_ticks"] < applied["hold_ticks"]
                    or edge.get("applied") != {**applied, "hold_ticks": edge["hold_ticks"]}):
                raise ValueError("Source action envelope has an unsupported partial hold")
            validate_elevation_motion_stop(stop, tick=edge["physics_tick_end"], post=source["observations"][index+1])
        elif applied != edge.get("applied"):
            raise ValueError("Source requested/clipped/applied actuator evidence differs")
        commands.append(command)
    if source.get("action_digest") != action_digest(actions):
        raise ValueError("Source action digest does not match its recorded stream")
    return commands, boundary


def _native_evidence_error(result):
    try:
        error = _evidence_error(result, result.get("actions", []),
            result.get("observations", []), result.get("events", []))
        if error:
            return error
        native = result.get("native_execution", {})
        capability = result.get("capability", {})
        expected_control = ("AMO_native_joint_efforts" if capability.get("embodiment") == "g1_dex3"
                            else "articulation_drive_targets")
        if (native.get("executed") is not True
                or native.get("state_source") != "PhysX tensors"
                or native.get("control_source") != expected_control):
            return "native_physx_actuator_provenance_missing"
        if capability.get("backend") != "isaac_tote_exchange":
            return "native_tote_backend_identity_missing"
        if capability.get("embodiment") == "g1_dex3" and "native_step_journal" not in result:
            return "native_g1_effort_journal_missing"
        context = result.get("native_episode_context", {})
        from .environment_actuator_evidence import validate_evidence
        validate_evidence(result)
        if (context.get("backend") != "isaac_tote_exchange"
                or context.get("simulator_version") in (None, "unknown")
                or type(context.get("settle_steps")) is not int
                or context["settle_steps"] < 0):
            return "native_initialization_context_missing"
        for key in ("stage_sha256", "scene_manifest_sha256", "robot_profile_sha256",
                    "robot_asset_sha256", "task_spec_sha256"):
            value = context.get(key, "").removeprefix("sha256:")
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                return "native_initialization_hash_missing:" + key
        observations = result["observations"]
        if len(observations) != len(result["actions"]) + 1:
            return "native_observation_edge_count_mismatch"
        if result.get("state_digest") != canonical_hash(observations[-1]["world_fact"]):
            return "native_final_digest_not_bound_to_world"
        for row in observations:
            world = row["world_fact"]
            required = {"robot_base_position", "robot_base_quaternion_xyzw", "joint_names",
                        "joint_positions", "joint_velocities", "controller_state",
                        "contact_pairs", "tote_exchange", "physics_valid", "robot_fallen"}
            if required - set(world):
                return "native_complete_world_state_missing:" + ",".join(sorted(required - set(world)))
            if world["physics_valid"] is not True:
                return "native_physics_state_invalid"
            if not world["joint_names"] or not (
                    len(world["joint_names"]) == len(world["joint_positions"]) == len(world["joint_velocities"])):
                return "native_joint_state_dimensions_invalid"
            if set(world["controller_state"]) != {"position_targets", "velocity_targets"}:
                return "native_controller_state_incomplete"
            tote = world["tote_exchange"]
            if not tote.get("bins") or not tote.get("products") or "terminal_receipts" not in tote:
                return "native_tote_inventory_incomplete"
            for body in [*tote["bins"].values(), *tote["products"].values()]:
                for key, size in (("position", 3), ("quaternion_xyzw", 4),
                                  ("linear_velocity", 3), ("angular_velocity", 3)):
                    if len(body.get(key, ())) != size:
                        return "native_rigid_body_state_incomplete:" + key
        return None
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        return "malformed_native_evidence:" + str(exc)


def _normalized(value, samples, *, remove_event_identity=False):
    if isinstance(value, Mapping):
        return {key: _normalized(item, samples, remove_event_identity=remove_event_identity)
            for key, item in value.items()
            if not (remove_event_identity and key in {"attempt_id", "event_id"})}
    if isinstance(value, (list, tuple)):
        return [_normalized(item, samples, remove_event_identity=remove_event_identity) for item in value]
    if isinstance(value, str):
        if value in samples:
            return f"sample_{samples[value]:07d}"
        if "#" in value:
            prefix, separator, reference = value.partition("#")
            sample_id, slash, suffix = reference.partition("/")
            if sample_id in samples:
                return f"{prefix}{separator}sample_{samples[sample_id]:07d}{slash}{suffix}"
    return value


def _tolerance(path):
    key = path.rsplit(".", 1)[-1].split("[")[0]
    if "controller_state" in path:
        return "controller_target_si"
    return {
        "position": "position_m", "position_xyz": "position_m", "robot_base_position": "position_m",
        "joint_positions": "joint_position_si", "joint_velocities": "joint_velocity_si_s",
        "linear_velocity": "linear_velocity_m_s", "angular_velocity": "angular_velocity_rad_s",
        "sim_time": "time_s",
    }.get(key, "other_numeric")


def _compare(left, right, path, drift, failures):
    """Compare every world field; unknown fields receive strict comparison."""
    if isinstance(left, Mapping):
        if not isinstance(right, Mapping) or set(left) != set(right):
            failures.append({"field": path, "reason": "mapping_fields_differ"})
            return
        for key in left:
            _compare(left[key], right[key], path + "." + key, drift, failures)
    elif isinstance(left, (list, tuple)):
        if not isinstance(right, (list, tuple)) or len(left) != len(right):
            failures.append({"field": path, "reason": "vector_dimensions_differ"})
            return
        if path.endswith("quaternion_xyzw"):
            if len(left) != 4:
                failures.append({"field": path, "reason": "quaternion_dimensions_invalid"})
                return
            a = math.sqrt(sum(float(x) ** 2 for x in left))
            b = math.sqrt(sum(float(x) ** 2 for x in right))
            if not 0.99 <= a <= 1.01 or not 0.99 <= b <= 1.01:
                failures.append({"field": path, "reason": "quaternion_norm_invalid"})
                return
            cosine = abs(sum(float(x) * float(y) for x, y in zip(left, right)) / (a * b))
            error = 2 * math.acos(min(1., cosine))
            drift["angle_rad"] = max(drift.get("angle_rad", 0.), error)
            if error > TOLERANCES["angle_rad"]:
                failures.append({"field": path, "reason": "tolerance_exceeded", "drift": error})
            return
        for index, (a, b) in enumerate(zip(left, right)):
            _compare(a, b, f"{path}[{index}]", drift, failures)
    elif isinstance(left, bool) or left is None or isinstance(left, str):
        if type(left) is not type(right) or left != right:
            failures.append({"field": path, "reason": "discrete_state_differs"})
    elif isinstance(left, (int, float)) and not isinstance(right, bool) and isinstance(right, (int, float)):
        error = abs(float(left) - float(right))
        group = _tolerance(path)
        drift[group] = max(drift.get(group, 0.), error)
        if not math.isfinite(error) or error > TOLERANCES[group]:
            failures.append({"field": path, "reason": "tolerance_exceeded", "drift": error})
    elif left != right:
        failures.append({"field": path, "reason": "state_type_or_value_differs"})


def _requires_native_media(result):
    return isinstance(result.get("native_episode_context", {}).get("procedural_scene"), dict)


def _verified_tote_media(result):
    from .native_media import validate_native_media

    path = result.get("native_media_attempt_path")
    if not isinstance(path, str) or not path:
        raise ValueError("New scene-contract media must be validated from a sealed native attempt")
    receipt = validate_native_media(path, task="tote_exchange")
    if (receipt["observations_sha256"] != canonical_hash(result.get("observations", []))
            or receipt["policy_consumption_sha256"] != canonical_hash({
                "consumed": result.get("policy_observation_sample_ids"),
                "policy": result.get("policy_observation_consumed")})):
        raise ValueError("Native media evidence differs from the supplied execution stream")
    return receipt


def build_native_tote_replay_report(source, replayed):
    """T1 gate for a cold native prefix plus suffix, including terminal state."""
    errors = []
    for label, result in (("source", source), ("replay", replayed)):
        error = _native_evidence_error(result)
        if error:
            errors.append(label + ":" + error)
    receipt = replayed.get("native_replay_receipt", {})
    source_actions, replay_actions = source.get("actions", []), replayed.get("actions", [])
    prefix = receipt.get("prefix_native_actions", -1)
    source_digest = action_digest(source_actions)
    replay_digest = action_digest(replay_actions)
    receipt_checks = {
        "receipt_schema": receipt.get("schema") == "fede.eal.native_tote_restore.v1",
        "cold_stage_reload": receipt.get("cold_stage_reload") is True,
        "restore_mode": receipt.get("restore_mode") == "cold_stage_prefix_replay",
        "no_snapshot_state_assignment": receipt.get("snapshot_state_assignment") is False,
        "source_bound": receipt.get("source_sha256") == native_result_hash(source),
        "separate_execution_identity": bool(source.get("attempt_id")) and source.get("attempt_id") != replayed.get("attempt_id"),
        "action_source_bound": receipt.get("source_action_digest") == source_digest,
        "initialization_matches": source.get("native_episode_context") == replayed.get("native_episode_context")
            == receipt.get("initialization_context"),
        "nonempty_prefix_suffix": type(prefix) is int and 0 < prefix < len(source_actions)
            and receipt.get("suffix_native_actions") == len(source_actions) - prefix,
        "action_stream_matches": source_digest == replay_digest == source.get("action_digest") == replayed.get("action_digest"),
    }
    errors.extend("restore:" + key for key, passed in receipt_checks.items() if not passed)
    maximum, trace, failures = {}, [], []
    source_obs, replay_obs = source.get("observations", []), replayed.get("observations", [])
    if not errors:
        if len(source_obs) != len(replay_obs):
            failures.append({"field": "observations", "reason": "sample_count_mismatch"})
        source_samples = {row["sample_id"]: index for index, row in enumerate(source_obs)}
        replay_samples = {row["sample_id"]: index for index, row in enumerate(replay_obs)}
        for index, (a, b) in enumerate(zip(source_obs, replay_obs)):
            drift, row_failures = {}, []
            for clock in ("local_tick", "physics_tick", "sim_time"):
                _compare(a[clock], b[clock], clock, drift, row_failures)
            for channel in ("world_fact",):
                _compare(_normalized(a[channel], source_samples), _normalized(b[channel], replay_samples),
                    channel, drift, row_failures)
            # The native camera image is not required to be pixel identical at T1.
            required_actor = {"joint_names", "joint_positions", "joint_velocities", "terminal_results"}
            actor_keys = (set(a["robot_observable"]) | set(b["robot_observable"]) | required_actor) - {
                "ego_image", "ego_depth", "camera_calibration"}
            for key in sorted(actor_keys):
                if key not in a["robot_observable"] or key not in b["robot_observable"]:
                    row_failures.append({"field": "robot_observable." + key, "reason": "actor_evidence_missing"})
                else:
                    _compare(_normalized(a["robot_observable"][key], source_samples),
                        _normalized(b["robot_observable"][key], replay_samples),
                        "robot_observable." + key, drift, row_failures)
            for key, value in drift.items():
                maximum[key] = max(maximum.get(key, 0.), value)
            failures.extend({"tick": a["local_tick"], **row} for row in row_failures)
            trace.append({"sample_index": index, "tick": a["local_tick"],
                "segment": "prefix" if index <= prefix else "suffix", "max_abs": drift,
                "passed": not row_failures})
        a_events = _normalized(source.get("events", []), source_samples, remove_event_identity=True)
        b_events = _normalized(replayed.get("events", []), replay_samples, remove_event_identity=True)
        _compare(a_events, b_events, "events", maximum, failures)
        a_judge = _normalized(source.get("judgement", {}), source_samples, remove_event_identity=True)
        b_judge = _normalized(replayed.get("judgement", {}), replay_samples, remove_event_identity=True)
        _compare(a_judge, b_judge, "judgement", maximum, failures)
        if source.get("outcome") != replayed.get("outcome"):
            failures.append({"field": "outcome", "reason": "grader_outcome_mismatch"})
        # Bind the reported checkpoint to the actual continuous prefix boundary.
        if receipt.get("checkpoint_local_tick") != source_obs[prefix]["local_tick"]:
            errors.append("restore:checkpoint_local_tick_mismatch")
        if receipt.get("checkpoint_world_sha256") != canonical_hash(replay_obs[prefix]["world_fact"]):
            errors.append("restore:checkpoint_state_not_bound_to_replayed_prefix")
    step_comparison = compare_native_step_journals(source, replayed)
    errors.extend("native_steps:" + message for message in step_comparison.get("evidence_errors", []))
    failures.extend({"field": "native_step_journal", **row} for row in step_comparison.get("mismatches", []))
    media_comparison = {"required": False, "status": "not_required_legacy_source"}
    if _requires_native_media(source) or _requires_native_media(replayed):
        from .native_media import compare_native_media
        try:
            media_comparison = {"required": True, **compare_native_media(
                _verified_tote_media(source), _verified_tote_media(replayed))}
            errors.extend("native_media:" + value for value in media_comparison["errors"])
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append("native_media:" + str(exc))
            media_comparison = {"required": True, "status": "not_verified", "errors": [str(exc)]}
    passed = not errors and not failures
    return {
        "schema": "fede.eal.native_tote_replay.v1",
        "status": "pass" if passed else ("not_verified" if errors else "fail"),
        "determinism_tier": "T1_state_tolerance" if passed else None,
        "scope": "measured_native_cold_prefix_suffix_pair",
        "source_attempt_id": source.get("attempt_id"), "replay_attempt_id": replayed.get("attempt_id"),
        "source_sha256": native_result_hash(source), "replay_sha256": native_result_hash(replayed),
        "source_action_digest": source_digest, "replay_action_digest": replay_digest,
        "source_task_success": source.get("task_success"), "replay_task_success": replayed.get("task_success"),
        "source_outcome": source.get("outcome"), "replay_outcome": replayed.get("outcome"),
        "restore_checks": receipt_checks, "restore_receipt": receipt,
        "prefix_native_actions": prefix, "suffix_native_actions": receipt.get("suffix_native_actions"),
        "native_actions_source": len(source_actions), "native_actions_replayed": len(replay_actions),
        "physics_substeps_source": sum(row.get("hold_ticks", 0) for row in source_actions),
        "physics_substeps_replayed": sum(row.get("hold_ticks", 0) for row in replay_actions),
        "tolerances": dict(TOLERANCES), "tolerance_profile_sha256": canonical_hash(TOLERANCES),
        "comparison_fields": ["all_world_facts", "rigid_body_pose_and_velocity", "joint_state",
            "controller_targets", "native_contact_pairs", "terminal_receipts", "task_events", "grader_conditions"]
            + (["all_physics_step_contacts", "native_drive_target_readback"] if step_comparison["required"] else []),
        "native_step_comparison": step_comparison,
        "native_media_comparison": media_comparison,
        "state_digest_raw_match": source.get("state_digest") == replayed.get("state_digest"),
        "state_digest_quantized_match": False,
        "max_abs_drift": maximum, "drift_trace": trace,
        "evidence_errors": errors, "mismatches": failures,
        "failure_reason": errors[0] if errors else (failures[0]["reason"] if failures else None),
    }


def load_tote_attempt(path):
    """Read immutable native source/replay evidence for independent re-audit."""
    import json

    from .recorder import read_finalized

    path = Path(path)
    read_finalized(path)
    metadata = json.loads((path / "execution_result.json").read_text())
    for key, filename in (("actions", "action_edges.jsonl"), ("observations", "observations.jsonl"),
                          ("events", "events.jsonl")):
        file = path / filename
        metadata[key] = [json.loads(line) for line in file.read_text().splitlines() if line.strip()] if file.exists() else []
    if "native_step_journal" in metadata:
        reference = metadata["native_step_journal"]
        if not isinstance(reference, dict):
            raise ValueError("sealed native journal must use a hash-bound relative reference")
        logical = reference.get("path", "")
        if not isinstance(logical, str) or Path(logical).is_absolute() or ".." in Path(logical).parts:
            raise ValueError("sealed native journal path escapes its attempt bundle")
        journal_path = path / logical
        current = path
        for part in Path(logical).parts:
            current /= part
            if current.is_symlink():
                raise ValueError("sealed native journal path contains a symlink")
        if not journal_path.resolve().is_relative_to(path.resolve()):
            raise ValueError("sealed native journal path escapes its attempt bundle")
        metadata["native_step_journal_path"] = str(journal_path.resolve())
        _journal_path(metadata)  # The sealed file manifest and this explicit reference must both agree.
    if _requires_native_media(metadata):
        metadata["native_media_attempt_path"] = str(path.resolve())
        _verified_tote_media(metadata)
    from .environment_actuator_evidence import validate_evidence
    if validate_evidence(metadata) is not None:
        for _ in _validated_native_commands(metadata):
            pass  # Validate every declared machine target before metrics use the loaded attempt.
    return metadata


def compare_native_prefix(source, observations, judge, spec, *, check_history=True,
                          native_journal_path=None, native_actions=None, environment_actuator_evidence=None):
    """Check every reconstructed edge and the complete grader history so far.

    Called before any child suffix is submitted. Tolerances remain identical to
    the frozen tote T1 comparator; source task failure is not itself an error.
    """
    from .tasks.tote_exchange import ToteExchangeEvaluator
    if not observations or len(observations) > len(source["observations"]):
        raise ValueError("Invalid native prefix observation count")
    count = len(observations)
    source_samples = {row["sample_id"]: index for index, row in enumerate(source["observations"][:count])}
    child_samples = {row["sample_id"]: index for index, row in enumerate(observations)}
    original, child = source["observations"][count - 1], observations[-1]
    if _requires_native_media(source):
        original_actor, child_actor = original["robot_observable"], child["robot_observable"]
        if (not child_actor.get("ego_image") or not child_actor.get("ego_depth")
                or child_actor.get("camera_calibration") != original_actor.get("camera_calibration")
                or any(child_actor[field].get("physics_tick") != child["physics_tick"]
                       for field in ("ego_image", "ego_depth"))):
            raise ValueError("Native prefix RGB-D capture/calibration differs before suffix")
    errors, drift = [], {}
    for key in ("physics_tick", "sim_time", "local_tick"):
        _compare(original[key], child[key], key, drift, errors)
    _compare(_normalized(original["world_fact"], source_samples),
             _normalized(child["world_fact"], child_samples), "world_fact", drift, errors)
    if errors:
        raise ValueError("Native prefix differs before suffix: " + str(errors[:5]))
    if not check_history:
        return
    # Re-score the recorded source prefix, including stable windows, inventory,
    # event debounce and terminal locks. It is never initialized from the suffix.
    expected = ToteExchangeEvaluator(spec, attempt_id=child["attempt_id"], branch_epoch=child["branch_epoch"])
    for row in source["observations"][:count]:
        mapped = copy.deepcopy(row)
        mapped.update(attempt_id=child["attempt_id"], branch_epoch=child["branch_epoch"])
        expected.observe(mapped)
    _compare(_normalized(expected.result(), source_samples, remove_event_identity=True),
             _normalized(judge.result(), child_samples, remove_event_identity=True),
             "grader", drift, errors)
    if errors:
        raise ValueError("Native prefix grader history differs: " + str(errors[:5]))
    if "native_step_journal" in source:
        if native_journal_path is None or native_actions is None:
            raise ValueError("Native prefix requires complete per-step journal evidence before suffix")
        report = compare_native_step_journals(source, {
            "native_step_journal": str(native_journal_path), "actions": native_actions,
            "observations": observations, "native_episode_context": source["native_episode_context"],
            **({"environment_actuator_evidence": environment_actuator_evidence} if environment_actuator_evidence is not None else {})},
            prefix_actions=count - 1)
        if report["status"] != "pass":
            raise ValueError("Native prefix step evidence differs before suffix: " + str(report))
