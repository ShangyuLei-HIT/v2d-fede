"""Independent frozen sorting-state comparison; no inherited tote certification.

These candidate tolerances are explicit inputs to initial-state qualification.
A passed initialization comparison is not a T1 trajectory certificate. Full
sorting T1 additionally requires all motor edges, contact/device events, media,
and reconstructed controller history to pass in independent native processes.
"""
from __future__ import annotations

import math
from copy import deepcopy

from .native_history_stream import history_hash as sha256


def validate_evaluator_journal(journal, action_count):
    """Explicit script annotations are evaluator inputs, never restored state."""
    if (not isinstance(journal, dict) or set(journal) != {"schema", "inputs", "termination_reason"}
            or journal["schema"] != "fede.eal.sorting_evaluator_inputs.v1"
            or journal["termination_reason"] not in {"native_error", "actions_complete"}
            or not isinstance(journal["inputs"], list)):
        raise ValueError("missing or invalid sorting evaluator input journal")
    previous = 0
    for row in journal["inputs"]:
        if (not isinstance(row, dict) or set(row) != {"action_boundary", "entry"}
                or type(row["action_boundary"]) is not int
                or not previous <= row["action_boundary"] <= action_count
                or not isinstance(row["entry"], dict)):
            raise ValueError("sorting evaluator input boundary is invalid")
        sha256(row)  # Reject nonfinite or unsupported input values.
        previous = row["action_boundary"]


def compare_sorting_execution(source, replay, *, audit_directory=None):
    """Audit sealed execution contents; process certification remains a later gate."""
    from .adapters.base import action_digest
    from .validate import check_action_alignment

    from .sorting_actuators import DRIVES, EFFORT, validate_drive_result
    errors, maxima = [], {}
    reports = []
    from .native_history_stream import is_disk_sequence, AppendJsonlSequence, new_history_directory
    streamed = is_disk_sequence(source.get("native_edges")) or is_disk_sequence(replay.get("native_edges"))
    if streamed:
        from pathlib import Path
        audit_directory = Path(audit_directory) if audit_directory is not None else new_history_directory()
        reports = AppendJsonlSequence(audit_directory/"edge_comparisons.jsonl")
    for name, result in (("source", source), ("replay", replay)):
        try:
            actions, observations, edges = result["actions"], result["observations"], result["native_edges"]
            if (result["status"] != "valid" or not actions or result.get("uncertain_tail")
                    or len(edges) != len(actions) or len(observations) != len(actions) + 1
                    or result["action_digest"] != action_digest(actions)
                    or result.get("native_execution", {}).get("executed") is not True
                    or result["native_execution"].get("state_source") != "PhysX tensors"
                    or result["native_execution"].get("control_source") not in {EFFORT, DRIVES}):
                raise ValueError("incomplete native execution")
            validate_drive_result(result)
            check_action_alignment(actions, observations=observations, events=result["events"])
            validate_evaluator_journal(result.get("evaluator_input_journal"), len(actions))
            controller_reconstruction_plan(edges)
            if observations[0]["world_fact"] != edges[0]["begin"]["pre"]:
                raise ValueError("initial observation is not the native readback")
            for observation in observations:
                physics = observation["world_fact"]["physics"]
                actor = observation["robot_observable"]
                if (observation["sim_time"] != physics["time"]
                        or actor.get("joint_positions") != physics["qpos"][7:]
                        or actor.get("joint_velocities") != physics["qvel"][6:]):
                    raise ValueError("canonical clock/proprioception differs from actual native readback")
            for index, (action, edge) in enumerate(zip(actions, edges)):
                if (observations[index+1]["world_fact"] != edge["commit"]["post"]
                        or action["physics_tick"] != edge["begin"]["physics_tick"]
                        or observations[index+1]["physics_tick"] != edge["commit"]["physics_tick_end"]
                        or any(action[key] != edge["begin"][key] for key in ("requested", "clipped"))
                        or action["applied"] != edge["applied"]["applied"]):
                    raise ValueError("canonical edge is not bound to its actual native submit/readback")
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(name + ":" + str(exc))
    if not errors:
        first, second = source["native_edges"], replay["native_edges"]
        if len(first) != len(second):
            errors.append("native action count differs")
        for index, (a, b) in enumerate(zip(first, second)):
            report = compare_sorting_native_edge(a, b)
            reports.append({"action_index": index, **report})
            if report["status"] != "pass":
                errors.append("native edge differs: " + str(index))
        for key in ("initial_state", "final_boundary_state"):
            report = compare_sorting_initial_state(source.get(key), replay.get(key))
            maxima[key] = report["max_errors"]
            if report["status"] != "pass":
                errors.append(key + " differs")
        for key in ("native_command_tail", "native_final_provenance", "evaluator_input_journal",
                    "outcome", "task_success", "native_episode_context"):
            if source.get(key) != replay.get(key):
                errors.append(key + " differs")
        # Record IDs are namespaces. Their event order and every semantic field
        # remain exact, and action-to-event links are compared by ordinal.
        def normalized_events(result):
            identifiers = {row["event_id"]: index for index, row in enumerate(result["events"])}
            rows = [{key: value for key, value in row.items()
                     if key not in {"event_id", "attempt_id", "branch_epoch"}} for row in result["events"]]
            links = ([identifiers[item] for item in action["event_ids"]] for action in result["actions"])
            return rows, links
        source_events,source_links = normalized_events(source)
        replay_events,replay_links = normalized_events(replay)
        if source_events != replay_events or any(a != b for a,b in zip(source_links,replay_links)):
            errors.append("canonical device events or action event links differ")
        # Recomputed graders must agree including their retained original failure
        # verdict. No failure field, event or termination reason is ignored.
        if source.get("task_verdict") != replay.get("task_verdict"):
            errors.append("recomputed final grader differs")
        receipt = replay.get("replay_validation", {})
        if (receipt.get("status") != "pass" or receipt.get("snapshot_assignment") is not False
                or (receipt.get("controller_history") != "recomputed_by_actual_controller" or "AMO_history" in receipt
                    if source.get("native_execution", {}).get("control_source") == DRIVES
                    else receipt.get("AMO_history") != "recomputed_by_actual_controller")
                or receipt.get("replayed_source_actions") != len(first)
                or receipt.get("source_action_digest") != source["action_digest"]
                or receipt.get("post_cold_start_gate", {}).get("scope") != "actual_reconstructed_native_world"
                or receipt.get("post_cold_start_gate", {}).get("status") != "passed"):
            errors.append("full native cold reconstruction evidence is incomplete")
    if streamed:
        reports = reports.snapshot()
        reports = {"schema":"fede.eal.comparison_audit_rows.v1","path":str(reports.path.resolve()),
                   "sha256":reports.sha256,"count":len(reports)}
    return {"schema": "fede.eal.sorting_full_comparison.v1", "status": "pass" if not errors else "fail",
            "errors": errors, "edge_comparisons": reports, "max_errors": maxima,
            "profile_sha256": sha256(SORTING_REPLAY_PROFILE), "native_t1_certified": False,
            "scope": "full_native_stream_events_grader; independent_process_gate_pending"}

SORTING_REPLAY_PROFILE = {
    "schema": "fede.eal.sorting_replay_profile.v1", "version": "sorting_native_v1",
    "status": "candidate_pending_native_T1_campaign",
    "position_m": .001, "orientation_rad": .002, "joint_position_rad": .001,
    "linear_velocity_m_s": .01, "angular_velocity_rad_s": .01,
    "joint_velocity_rad_s": .01, "effort_nm": 0., "controller_target_si": 0.,
    "contact_force_n": .05, "contact_impulse_ns": .0001,
    "contact_separation_m": .0002, "time_s": 1e-8, "other_numeric": 1e-8,
    "discrete_contacts_events_ids": "exact",
}


def compare_sorting_initial_state(source, cold):
    """Compare actual native readbacks with task-specific units and structure."""
    profile = deepcopy(SORTING_REPLAY_PROFILE)
    differences, maxima = [], {}

    def mismatch(path, kind, **extra):
        if len(differences) < 200:
            differences.append({"path": path, "kind": kind, **extra})

    def scalar(a, b, path, tolerance_key):
        if type(a) not in (int, float) or type(b) not in (int, float) or not math.isfinite(a) or not math.isfinite(b):
            mismatch(path, "nonfinite_or_nonnumeric")
            return
        error = abs(a - b)
        maxima[tolerance_key] = max(maxima.get(tolerance_key, 0.), error)
        if error > profile[tolerance_key]:
            mismatch(path, "numeric_drift", measured=error, tolerance=profile[tolerance_key])

    def vector(a, b, path, tolerance_key):
        if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
            mismatch(path, "shape")
            return
        for index, (first, second) in enumerate(zip(a, b)):
            scalar(first, second, f"{path}/{index}", tolerance_key)

    def quaternion(a, b, path):
        if (not isinstance(a, list) or not isinstance(b, list) or len(a) != 4 or len(b) != 4
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in a + b)):
            mismatch(path, "quaternion_shape_or_finite")
            return
        na, nb = math.sqrt(sum(x*x for x in a)), math.sqrt(sum(x*x for x in b))
        if abs(na - 1.) > 1e-5 or abs(nb - 1.) > 1e-5:
            mismatch(path, "quaternion_not_normalized")
            return
        angle = 2 * math.acos(min(1., abs(sum(x*y for x, y in zip(a, b)) / (na*nb))))
        maxima["orientation_rad"] = max(maxima.get("orientation_rad", 0.), angle)
        if angle > profile["orientation_rad"]:
            mismatch(path, "angular_drift", measured=angle, tolerance=profile["orientation_rad"])

    def numeric_key(path):
        if "quaternion" in path:
            return "other_numeric"
        if "force" in path or "peak_n" in path or "robust_peak" in path:
            return "contact_force_n"
        if "impulse" in path:
            return "contact_impulse_ns"
        if "separation" in path:
            return "contact_separation_m"
        if "linear_velocity" in path:
            return "linear_velocity_m_s"
        if "angular_velocity" in path:
            return "angular_velocity_rad_s"
        if "/position/" in path or "/corners/" in path or "previous_position/" in path:
            return "position_m"
        if "joint_efforts_measured" in path:
            return "contact_force_n"
        if any(key in path for key in ("command_", "/controller/", "/ctrl/")):
            return "controller_target_si"
        if "time" in path:
            return "time_s"
        return "other_numeric"

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            # Native reset's epoch is a record namespace, not physical state.
            ignored = {"epoch"} if path in {"", "/physics"} else set()
            if set(a) - ignored != set(b) - ignored:
                mismatch(path, "field_set", source=sorted(set(a)-ignored), cold=sorted(set(b)-ignored))
            for name in sorted((set(a) & set(b)) - ignored):
                first, second = a[name], b[name]
                child = path + "/" + name
                if name == "qpos":
                    if not isinstance(first, list) or not isinstance(second, list) or len(first) != len(second) or len(first) < 8:
                        mismatch(child, "robot_qpos_shape")
                    else:
                        vector(first[:3], second[:3], child + "/base", "position_m")
                        quaternion(first[3:7], second[3:7], child + "/orientation")
                        vector(first[7:], second[7:], child + "/joints", "joint_position_rad")
                elif name == "qvel":
                    if not isinstance(first, list) or not isinstance(second, list) or len(first) != len(second) or len(first) < 7:
                        mismatch(child, "robot_qvel_shape")
                    else:
                        vector(first[:3], second[:3], child + "/linear", "linear_velocity_m_s")
                        vector(first[3:6], second[3:6], child + "/angular", "angular_velocity_rad_s")
                        vector(first[6:], second[6:], child + "/joints", "joint_velocity_rad_s")
                elif name in {"quaternion_wxyz", "quaternion_xyzw", "attempt_quaternion"} and first is not None:
                    quaternion(first, second, child)
                else:
                    walk(first, second, child)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                mismatch(path, "list_length", source=len(a), cold=len(b))
            for index, (first, second) in enumerate(zip(a, b)):
                walk(first, second, f"{path}/{index}")
        elif type(a) in (int, float) and type(b) in (int, float):
            scalar(a, b, path, numeric_key(path))
        elif type(a) is not type(b) or a != b:
            mismatch(path, "discrete_value")

    if not isinstance(source, dict) or not isinstance(cold, dict):
        mismatch("", "missing_native_state")
    else:
        physics = source.get("physics", source)
        if not {"qpos", "qvel", "objects", "physics_valid", "logistics_cycle"} <= set(physics):
            mismatch("", "incomplete_native_sorting_state")
        walk(source, cold, "")
    return {"schema": "fede.eal.sorting_initial_comparison.v1",
        "status": "pass" if not differences else "fail", "scope": "native_initial_state_only",
        "profile": profile, "profile_sha256": sha256(profile), "max_errors": maxima,
        "differences": differences, "native_t1_certified": False, "determinism_tier": None}


def compare_sorting_native_edge(source, actual):
    """Compare one real apply boundary, controller memory, contacts and devices."""
    from .sorting_actuators import DRIVES, control_mode, validate_drive_applied
    differences, maxima = [], {}
    for label, edge in (("source", source), ("actual", actual)):
        try:
            validate_drive_applied(edge["begin"], edge["applied"])
        except (ValueError, TypeError, KeyError) as exc:
            differences.append({"path": label, "kind": "invalid_actuator_evidence", "reason": str(exc)})
    for phase in ("begin", "applied", "commit"):
        if not isinstance(source.get(phase), dict) or not isinstance(actual.get(phase), dict):
            differences.append({"path": phase, "kind": "missing_native_phase"})
            continue
        first, second = source[phase], actual[phase]
        fields = {"schema", "phase", "physics_tick"}
        fields |= {"requested", "clipped", "dof_names", "control_boundary", "hold_ticks", "source", "reconstruction"} if phase == "begin" else set()
        fields |= {"applied", "hold_ticks"} if phase == "applied" else set()
        fields |= {"physics_tick_end"} if phase == "commit" else set()
        if source.get("begin", {}).get("control_mode") == DRIVES or actual.get("begin", {}).get("control_mode") == DRIVES:
            fields |= {"control_mode"} if phase in {"begin", "applied"} else set()
            fields |= {"native_readback"} if phase == "applied" else set()
        for key in sorted(fields):
            if key not in first or key not in second or first[key] != second[key]:
                differences.append({"path": phase + "/" + key, "kind": "exact_edge_mismatch"})
        state_key = {"begin": "pre", "commit": "post"}.get(phase)
        if state_key:
            report = compare_sorting_initial_state(first.get(state_key), second.get(state_key))
            differences.extend({**item, "path": phase + "/" + state_key + item["path"]} for item in report["differences"])
            for key, value in report["max_errors"].items():
                maxima[key] = max(maxima.get(key, 0.), value)
            for state in (first.get(state_key, {}), second.get(state_key, {})):
                if state.get("controller", {}).get("history_evidence", {}).get("status") != "measured":
                    differences.append({"path": phase + "/" + state_key + "/controller/history_evidence", "kind": "unmeasured_controller_history" if source.get("begin", {}).get("control_mode") == DRIVES else "unmeasured_AMO_history"})
    return {"status": "pass" if not differences else "fail", "differences": differences[:200],
            "max_errors": maxima, "scope": "actual_motor_physics_contacts_devices_and_controller_memory",
            "profile_sha256": sha256(SORTING_REPLAY_PROFILE)}


def _controller_reconstruction_units(edges, *, prefix_count=None):
    """Partition an immutable committed prefix into real controller calculations.

    A prefix may end inside a control cycle; only a subsequent explicit effort
    suffix is supported there. No controller target/history is assigned from a
    recorded state. Missing input journals fail closed instead of guessing.
    """
    count = len(edges) if prefix_count is None else prefix_count
    if type(count) is not int or not 0 <= count <= len(edges):
        raise ValueError("sorting prefix count is outside the committed source")
    index = 0
    while index < count:
        edge = edges[index]
        record = edge.get("begin", {}).get("reconstruction")
        if not isinstance(record, dict) or record.get("schema") != "logistics.controller_inputs.v2":
            raise ValueError("source has no complete controller input journal; effort-only diagnostics cannot branch")
        provenance = record.get("provenance")
        if (not isinstance(provenance, dict) or set(provenance) != {"active_intent_name", "active_intent_id", "script_recording"}
                or type(provenance.get("script_recording")) is not bool
                or any(provenance.get(key) is not None and not isinstance(provenance[key], str)
                       for key in ("active_intent_name", "active_intent_id"))):
            raise ValueError("source lacks explicit command provenance")
        commands = record.get("commands")
        if not isinstance(commands, list):
            raise TypeError("controller input journal commands must be an ordered list")
        if record.get("mode") == "direct_effort_tick":
            if any(command.get("method") != "joint_efforts" for command in commands):
                raise ValueError("direct effort suffix contains a higher-level command")
            if type(record.get("control_boundary")) is not bool:
                raise ValueError("direct effort suffix lacks an explicit control boundary")
            yield {"mode": "direct_effort_tick", "start": index, "stop": index+1,
                          "commands": deepcopy(commands), "control_boundary": record["control_boundary"],
                          "provenance": deepcopy(provenance)}
            index += 1
            continue
        substeps = record.get("substeps")
        if (record.get("mode") != "control_cycle" or record.get("substep_index") != 0
                or type(substeps) is not int or substeps < 1 or type(record.get("velocity_timeout_checked")) is not bool
                or record.get("cycle_start_tick") != edge["begin"].get("physics_tick")):
            raise ValueError("controller reconstruction must begin at a recorded control-cycle boundary")
        stop = min(count, index + substeps)
        for current in range(index, stop):
            following = edges[current].get("begin", {}).get("reconstruction", {})
            # A previously branched source can end its cycle with explicit torque.
            if current > index and following.get("mode") == "direct_effort_tick":
                stop = current
                break
            expected = {**record, "substep_index": current-index, "commands": commands if current == index else []}
            if following != expected:
                raise ValueError("controller input journal has a missing or altered substep")
            if edges[current]["begin"].get("control_boundary") != (current-index == substeps-1):
                raise ValueError("controller input journal disagrees with scanner/control timing")
        yield {"mode": "control_cycle", "start": index, "stop": stop,
            "commands": deepcopy(commands), "velocity_timeout_checked": record["velocity_timeout_checked"],
            "provenance": deepcopy(provenance),
            "physics_ticks": stop-index, "complete_control_cycle": stop-index == substeps}
        index = stop


def controller_reconstruction_plan(edges, *, prefix_count=None):
    from .native_history_stream import is_disk_sequence
    if not is_disk_sequence(edges):
        return list(_controller_reconstruction_units(edges,prefix_count=prefix_count))
    # Validate the complete source before the first motor submission.
    for _ in _controller_reconstruction_units(edges,prefix_count=prefix_count):
        pass
    return _controller_reconstruction_units(edges,prefix_count=prefix_count)
