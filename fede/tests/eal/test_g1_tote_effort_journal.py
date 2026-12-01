"""CPU doubles prove journal contracts, never a successful native G1 task."""
import copy
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from test_tote_native_replay import journal_pair, rewrite_journal
from test_tote_policy_rejection import _budgeted_backend, _with_station

from fede.eal.adapters.base import AdapterError, canonical_hash
from fede.eal.backends.isaac_tote import IsaacToteBackend
from fede.eal.scenes.embodiments import native_profile
from fede.eal.tote_replay import (
    _validated_native_commands, build_native_tote_replay_report, native_result_hash,
    prepare_native_replay,
)


def g1_pair(tmp_path):
    source, replay = journal_pair(tmp_path)
    profile = native_profile("g1_dex3")
    names = list(profile["native_robot_manifest"]["joint_limits"])
    requested = [0.] * len(names)
    requested[0] = 200.  # The source left hip ceiling is 88 Nm.
    thumb = names.index("right_hand_thumb_0_joint")
    requested[thumb] = 5.  # Source 2.45 Nm times frozen 0.8 hand fraction.
    applied = [0.] * len(names)
    applied[0], applied[thumb] = 88., float(np.float32(2.45 * .8))
    effort = {"control_source": "AMO_native_joint_efforts", "native_dtype": "float32",
        "requested_efforts": requested, "applied_efforts": applied}
    targets = {name: 0. for name in names}
    for result in (source, replay):
        result["capability"]["embodiment"] = "g1_dex3"
        result["native_execution"]["control_source"] = "AMO_native_joint_efforts"
        result["native_episode_context"].update(physics_hz=1000,
            robot_profile_sha256=canonical_hash(profile), robot_asset_sha256=profile["usd_sha256"])
        result["native_episode_context"]["g1_motor_limits_sha256"] = canonical_hash({
            "schema": "fede.eal.g1_source_motor_limits.v1", "profile_sha256": canonical_hash(profile),
            "hand_torque_fraction": .8})
        for row in result["observations"]:
            row["sim_time"] = row["physics_tick"] / 1000
            row["world_fact"].update(joint_names=names.copy(), joint_positions=[0.] * len(names),
                joint_velocities=[0.] * len(names), controller_state={"position_targets": targets.copy(), "velocity_targets": {}})
            row["robot_observable"].update(joint_names=names.copy(), joint_positions=[0.] * len(names),
                joint_velocities=[0.] * len(names))
        result["final_state"] = copy.deepcopy(result["observations"][-1]["world_fact"])
        result["state_digest"] = canonical_hash(result["final_state"])
        def convert(rows):
            for row in rows:
                if row["phase"] == "applied":
                    row["native_drive_targets"] = {**copy.deepcopy(effort), "joint_names": names.copy(),
                        "position_targets": targets.copy(), "velocity_targets": {}}
                if row["phase"] == "step":
                    row.update(dt=.001, sim_time=row["physics_tick"] / 1000,
                        native_effort_state=copy.deepcopy(effort))
        rewrite_journal(result, convert)
    rebind(source, replay)
    return source, replay, profile


def rebind(source, replay):
    receipt = replay["native_replay_receipt"]
    receipt["source_sha256"] = native_result_hash(source)
    receipt["initialization_context"] = copy.deepcopy(source["native_episode_context"])
    receipt["checkpoint_world_sha256"] = canonical_hash(replay["observations"][1]["world_fact"])


def test_g1_source_clipped_efforts_cover_every_native_step_and_replay(tmp_path):
    source, replay, profile = g1_pair(tmp_path)
    commands = list(_validated_native_commands(source))
    assert len(commands) == 2 and sum(len(row["steps"]) for row in commands) == 12
    assert commands[0]["steps"][0]["native_effort_state"]["applied_efforts"][0] == 88.
    assert prepare_native_replay(source, profile)[0] == [{"hold_ticks": 6}, {"hold_ticks": 6}]
    report = build_native_tote_replay_report(source, replay)
    assert report["status"] == "pass" and report["native_step_comparison"]["physics_steps_compared"] == 12


@pytest.mark.parametrize("damage", ["old_applied", "missing_step", "extra_field", "wrong_dof_order", "wrong_dimension",
    "nonfinite", "over_effort", "wrong_hand_clip", "wrong_native_dtype", "invented_profile", "wrong_target", "invented_motor_limits"])
def test_g1_incomplete_or_forged_native_efforts_cannot_qualify(tmp_path, damage):
    source, replay, profile = g1_pair(tmp_path)
    def mutate(rows):
        applied = next(row["native_drive_targets"] for row in rows if row["phase"] == "applied")
        step = next(row for row in rows if row["phase"] == "step")
        effort = step["native_effort_state"]
        if damage == "old_applied":
            for key in ("requested_efforts", "joint_names", "native_dtype"): applied.pop(key)
        elif damage == "missing_step": step.pop("native_effort_state")
        elif damage == "extra_field": effort["allow_uncapped"] = True
        elif damage == "wrong_dof_order": applied["joint_names"].reverse()
        elif damage == "wrong_dimension": effort["applied_efforts"].pop()
        elif damage == "nonfinite": effort["requested_efforts"][0] = float("nan")
        elif damage == "over_effort": effort["applied_efforts"][0] = 89.
        elif damage == "wrong_hand_clip":
            index = applied["joint_names"].index("right_hand_thumb_0_joint")
            effort["applied_efforts"][index] = float(np.float32(2.45))
        elif damage == "wrong_native_dtype": effort["native_dtype"] = "int32"
        elif damage == "wrong_target": applied["position_targets"][applied["joint_names"][0]] = .1
    if damage == "invented_profile":
        source["native_episode_context"]["robot_profile_sha256"] = "0" * 64
    elif damage == "invented_motor_limits":
        source["native_episode_context"]["g1_motor_limits_sha256"] = "0" * 64
    else:
        rewrite_journal(source, mutate)
    rebind(source, replay)
    with pytest.raises((ValueError, TypeError)):
        list(_validated_native_commands(source))
    with pytest.raises((ValueError, TypeError)):
        prepare_native_replay(source, profile)
    assert build_native_tote_replay_report(source, replay)["status"] != "pass"


def test_g1_transient_effort_drift_is_detected_with_identical_final_states(tmp_path):
    source, replay, _ = g1_pair(tmp_path)
    def mutate(rows):
        effort = next(row for row in rows if row["phase"] == "step")["native_effort_state"]
        effort["requested_efforts"][1] = effort["applied_efforts"][1] = .125
    rewrite_journal(replay, mutate)
    rebind(source, replay)
    assert source["state_digest"] == replay["state_digest"]
    report = build_native_tote_replay_report(source, replay)
    assert report["status"] == "fail"
    assert any(row.get("reason") == "exact_native_effort_mismatch" for row in report["native_step_comparison"]["mismatches"])


def test_g1_native_effort_readback_is_physx_not_controller_copy():
    backend = IsaacToteBackend.__new__(IsaacToteBackend)
    measured = np.array([88., .25], dtype=np.float32)
    backend.robot = SimpleNamespace(dof_names=["hip", "hand"], get_applied_joint_efforts=lambda: measured.copy())
    backend.position_targets = {"hip": 0., "hand": .1}
    backend.balance_controller = SimpleNamespace(last_requested_efforts=np.array([200., .25]), last_efforts=np.array([88., .25]))
    row = backend._native_drive_targets()
    assert row["joint_names"] == ["hip", "hand"] and row["native_dtype"] == "float32"
    assert row["requested_efforts"][0] == 200. and row["applied_efforts"][0] == 88.
    measured[0] = 87.
    with pytest.raises(AdapterError, match="readback differs"):
        backend._native_drive_targets()


def test_g1_journal_captures_efforts_applied_before_each_actual_step(tmp_path):
    from fede.eal.tote_native_journal import committed_commands
    backend = _budgeted_backend()
    _with_station(backend, journal_root=tmp_path)
    backend._native_drive_targets = MethodType(IsaacToteBackend._native_drive_targets, backend)
    backend.balance_controller = SimpleNamespace(last_requested_efforts=np.zeros(2), last_efforts=np.zeros(2))
    backend.robot = SimpleNamespace(dof_names=["wheel", "arm"],
        get_applied_joint_efforts=lambda: backend.balance_controller.last_efforts.astype(np.float32))
    def balance_step():
        current = backend.world.tick + 1
        backend.balance_controller.last_requested_efforts[:] = [current, -current]
        backend.balance_controller.last_efforts[:] = [current, -current]
    backend._balance_step = balance_step
    commands = iter([{"hold_ticks": 3}, None])
    result = backend.run_attempt({"attempt_id": "step_efforts", "policy": lambda *a: next(commands)})
    journal = list(committed_commands(result["native_step_journal_path"]))
    assert journal[0]["applied"]["native_drive_targets"]["applied_efforts"] == [0., 0.]
    assert [row["native_effort_state"]["applied_efforts"] for row in journal[0]["steps"]] == [[1., -1.], [2., -2.], [3., -3.]]
    assert result["native_budget_enforcement"]["used"]["physics_ticks"] == backend.world.tick == 3
