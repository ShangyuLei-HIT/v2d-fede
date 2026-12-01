from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pytest
from robotwin_worker.executor import BlockExecutor
from robotwin_worker.facade import Facade
from robotwin_worker.grader import FrozenGrader
from robotwin_worker.task_runtime import RoboTwinTaskRuntime

from fede.recovery.native import concatenate_path, prefix_segments, recover_attempt
from fede_runtime.stream import NativeActionStream, read_stream

PROGRAM = """PROGRAM = {"schema": "fede.program.v1", "recovery_strategy": "retry_same"}
def block_01_retry(self):
    self.delay(1)
"""


def stream(path, values):
    recorder = NativeActionStream(["joint"], ["robot"])
    for i, value in enumerate(values, 1):
        recorder.append(
            tick=i,
            drive_pos=[value],
            drive_vel=[0],
            qf=[0],
            qpos=[value],
            qvel=[0],
            gripper_val=[0, 0],
            seg=1 if i == len(values) else 0,
        )
    recorder.write(path)


def test_complete_recovery_paths_preserve_prefix_at_second_depth(tmp_path):
    parent, child, grandchild = [
        tmp_path / name for name in ("parent.npz", "child.npz", "grandchild.npz")
    ]
    stream(parent, [1, 2, 3])
    stream(child, [4, 5])
    stream(grandchild, [6])
    full = tmp_path / "full.npz"
    concatenate_path(parent, child, 2, full)
    second = tmp_path / "second.npz"
    concatenate_path(full, grandchild, 4, second)
    result = read_stream(second)
    np.testing.assert_array_equal(result["drive_pos"].ravel(), [1, 2, 4, 5, 6])
    np.testing.assert_array_equal(result["tick"], [1, 2, 3, 4, 5])


def test_preblock_branch_clips_parent_provenance_at_second_depth():
    parent = {
        "attempt_id": "child",
        "segments": [
            {"kind": "pre_failure", "tick0": 0, "tick1": 2, "attempt_id": "root"},
            {"kind": "recovery", "tick0": 2, "tick1": 6},
            {"kind": "settle", "tick0": 6, "tick1": 8},
        ],
    }
    assert prefix_segments(parent, 4) == [
        {"kind": "pre_failure", "tick0": 0, "tick1": 2, "attempt_id": "root"},
        {"kind": "recovery", "tick0": 2, "tick1": 4, "attempt_id": "child"},
    ]
    assert parent["segments"][1]["tick1"] == 6
    assert prefix_segments(parent, 0) == []


def test_strict_grade_requires_distinct_physical_ticks():
    class Task:
        def check_success(self):
            return True

    grader = FrozenGrader(Task(), sustain_checks=3)
    for _ in range(10):
        grader.check(1)
    assert grader.verdict().hb_strict.value == "fail"
    grader.check(2)
    grader.check(3)
    assert grader.verdict().hb_strict.value == "success"
    assert grader.protocol_provenance()["sustain_checks"] == 3


def test_prefix_grader_preserves_absolute_ticks_and_does_not_recount_boundary():
    task = type("Task", (), {"check_success": lambda self: True})()
    prefix = FrozenGrader(task, sustain_checks=3)
    prefix.check(1)
    prefix.check(2)
    continuation = FrozenGrader(task, sustain_checks=3)
    continuation.inherit_prefix(prefix, 2)
    continuation.check(0)
    assert continuation.success_checks == 2
    assert continuation.verdict().hb_strict.value == "fail"
    continuation.check(1)
    assert continuation.verdict().hb_strict.value == "success"
    assert continuation.first_success_tick == 1
    assert continuation._last_tick == 3
    with pytest.raises(ValueError, match="protocol"):
        FrozenGrader(task, sustain_checks=2).inherit_prefix(prefix, 2)
    with pytest.raises(ValueError, match="tick"):
        FrozenGrader(task, sustain_checks=3).inherit_prefix(prefix, 1)


def test_transient_success_survives_native_prefix_replay_and_next_block(tmp_path):
    from types import SimpleNamespace

    def runtime():
        result = RoboTwinTaskRuntime(".")
        physical = {"tick": 0}

        def step():
            physical["tick"] += 1

        result.task = SimpleNamespace(
            scene=SimpleNamespace(step=step),
            check_success=lambda: physical["tick"] == 1,
            planned_joints_legal=lambda: True,
        )
        return result

    original = runtime()
    parent = original.run_attempt(
        {
            "program": PROGRAM.replace("self.delay(1)", "self.delay(2)"),
            "out_dir": str(tmp_path / "parent"),
            "pause_after_program": True,
            "sustain_checks": 3,
        }
    )
    assert parent["paused"] and parent["verdict"]["rt_native"] == "success"
    child_runtime = runtime()
    checkpoint = child_runtime.replay(
        {
            "stream_ref": parent["stream_ref"],
            "checkpoint_tick": 2,
            "stop_at_checkpoint": True,
            "sustain_checks": 3,
            "expected_checkpoint_digest": parent["state_digest"],
        }
    )
    assert checkpoint["checkpoint_digest_match"] is True
    child = child_runtime.run_attempt(
        {
            "program": PROGRAM,
            "out_dir": str(tmp_path / "child"),
            "pause_after_program": True,
            "inherit_prefix_grader": True,
            "sustain_checks": 3,
        }
    )
    assert child["status"] == "valid" and child["paused"]
    assert child["verdict"]["rt_native"] == "success"
    assert child["verdict"]["hb_strict"] == "fail"
    assert child["verdict"]["first_success_tick"] == 1
    assert child["grader_tick_offset"] == 2
    assert child_runtime._verified_prefix_grader is None
    full = tmp_path / "full.npz"
    concatenate_path(parent["stream_ref"], child["stream_ref"], 2, full)
    verified = runtime().replay({"stream_ref": str(full), "sustain_checks": 3})
    assert verified["verdict"] == child["verdict"]
    unavailable = child_runtime.run_attempt(
        {
            "program": PROGRAM,
            "inherit_prefix_grader": True,
            "sustain_checks": 3,
        }
    )
    assert unavailable["status"] == "infra_error"
    assert "unavailable" in unavailable["reason"]


def test_block_checkpoint_captures_original_state_digest():
    facade = Facade()
    facade._checkpoint_digest = lambda: "sha256:original"
    result = BlockExecutor(facade).run(PROGRAM)
    assert result.ok
    assert result.blocks[0]["start_state_digest"] == "sha256:original"


def test_native_action_gate_rejects_discarded_plan_without_executing():
    facade = Facade()
    facade._native_action_contract = True
    result = BlockExecutor(facade).run("""PROGRAM = {"schema": "fede.program.v1"}
def block_01_bad(self):
    self.open_gripper(ArmTag("left"))
""")
    assert not result.ok
    assert result.error.startswith("code_contract:")
    assert "discarded" in result.error
    assert facade.tick == 0
    assert not facade.api_calls


def test_native_zero_prefix_requires_original_digest(tmp_path):
    runtime = RoboTwinTaskRuntime(".")
    runtime.task = type("Task", (), {"plan_success": False})()
    runtime.digest = lambda: "sha256:setup"
    runtime.run_attempt = lambda request: {"status": "valid"}
    parent = tmp_path / "stream.npz"
    stream(parent, [0])
    result = runtime.recover(
        {
            "stream_ref": str(parent),
            "checkpoint_tick": 0,
            "checkpoint_kind": "pre_failure_block",
            "program": PROGRAM,
            "require_checkpoint_digest": True,
            "expected_checkpoint_digest": "sha256:wrong",
        }
    )
    assert result["status"] == "restore_failed"
    assert runtime.task.plan_success is False
    result = runtime.recover(
        {
            "stream_ref": str(parent),
            "checkpoint_tick": 0,
            "checkpoint_kind": "pre_failure_block",
            "program": PROGRAM,
            "require_checkpoint_digest": True,
            "expected_checkpoint_digest": "sha256:setup",
        }
    )
    assert result["checkpoint"]["digest_match"] is True
    assert runtime.task.plan_success is True


@pytest.mark.parametrize("profile,privilege,prompt", [
    ("offline_data_engine", "P2", "P0+P1+P2"), ("online_runtime", "perceived", "P0+P1")])
def test_recovery_orchestration_keeps_parent_and_fresh_replays(tmp_path, profile, privilege, prompt):
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    stream(parent_dir / "stream.npz", [1, 2])
    parent = {
        "status": "valid",
        "attempt_id": "root",
        "ticks": 2,
        "stream_ref": str(parent_dir / "stream.npz"),
        "state_digest": "sha256:parent",
        "verdict": {"hb_strict": "fail", "rt_native": "fail"},
        "failure": {"recoverable": True},
        "settle": {"recorded": True},
    }
    calls = []

    class Client:
        async def start_episode(self, spec):
            calls.append("start")
            assert spec["agent_profile"] == profile and spec["program_privilege"] == privilege
            return {"setup_digest": "sha256:setup"}

        async def recover(self, request):
            calls.append("recover")
            assert request["program_privilege"] == privilege
            assert request["expected_checkpoint_digest"] == "sha256:parent"
            suffix = Path(request["out_dir"])
            suffix.mkdir()
            stream(suffix / "stream.npz", [3])
            return {
                "status": "valid",
                "checkpoint": {"digest_match": True},
                "recovery": {
                    "stream_ref": str(suffix / "stream.npz"),
                    "ticks": 1,
                    "state_digest": "sha256:child",
                    "verdict": {"hb_strict": "success", "rt_native": "success"},
                },
            }

        async def replay(self, request):
            calls.append("replay")
            assert len(read_stream(request["stream_ref"])["tick"]) == 3
            return {
                "status": "valid",
                "digest_match": True,
                "verdict": {"hb_strict": "success", "rt_native": "success"},
            }

    @asynccontextmanager
    async def factory():
        yield Client()

    result = asyncio.run(
        recover_attempt(factory, {"agent_profile": profile, "program_privilege": privilege,
            "prompt_privilege": prompt}, parent, PROGRAM, tmp_path / "child", attempt_id="child")
    )
    assert result["status"] == "valid"
    assert result["parent_bundle_immutable"]
    assert result["ticks"] == 3
    assert calls == ["start", "recover", "start", "replay"]
    assert result["verdict"]["provisional"] is False
    assert result["agent_profile"] == profile and result["information_access"]["program_privilege"] == privilege


def test_unsettled_parent_cannot_claim_failure_settled(tmp_path):
    parent = {
        "status": "valid",
        "stream_ref": str(tmp_path / "parent" / "stream.npz"),
        "verdict": {"hb_strict": "fail"},
        "failure": {"recoverable": True},
        "ticks": 4,
    }
    with pytest.raises(ValueError, match="recorded settle"):
        asyncio.run(
            recover_attempt(None, {}, parent, PROGRAM, tmp_path / "child", attempt_id="child")
        )


def test_native_failure_hold_is_recorded_in_parent_stream(tmp_path):
    from types import SimpleNamespace

    runtime = RoboTwinTaskRuntime(".")
    runtime.task = SimpleNamespace(
        scene=SimpleNamespace(step=lambda: None),
        check_success=lambda: False,
        planned_joints_legal=lambda: True,
    )
    result = runtime.run_attempt(
        {
            "program": PROGRAM,
            "attempt_id": "parent",
            "out_dir": str(tmp_path / "parent"),
            "settle_ticks": 4,
            "sustain_checks": 3,
        }
    )
    assert result["ticks"] == 5
    assert result["settle"]["recorded"] is True
    assert result["failure"]["type"] == "premature_finish"
    assert result["failure"]["recoverable"] is True
    arrays = read_stream(result["stream_ref"])
    np.testing.assert_array_equal(arrays["seg"], [0, 1, 1, 1, 1])


def test_native_success_sustain_hold_is_physical_and_recorded(tmp_path):
    from types import SimpleNamespace

    runtime = RoboTwinTaskRuntime(".")
    runtime.task = SimpleNamespace(
        scene=SimpleNamespace(step=lambda: None),
        check_success=lambda: True,
        planned_joints_legal=lambda: True,
    )
    result = runtime.run_attempt(
        {
            "program": PROGRAM,
            "attempt_id": "success",
            "out_dir": str(tmp_path / "success"),
            "settle_ticks": 4,
            "sustain_checks": 3,
        }
    )
    assert result["ticks"] == 3
    assert result["verdict"]["hb_strict"] == "success"
    assert len(read_stream(result["stream_ref"])["tick"]) == 3


def test_expert_always_preserves_original_state_values(tmp_path):
    from types import SimpleNamespace

    class Task:
        scene = SimpleNamespace(step=lambda: None)

        def check_success(self):
            return False

        def planned_joints_legal(self):
            return True

        def play_once(self):
            self.scene.step()

    runtime = RoboTwinTaskRuntime(".")
    runtime.task = Task()
    result = runtime.run_expert({"out_dir": str(tmp_path / "expert")})
    assert result["status"] == "valid"
    assert "state_values" in result
    assert runtime._hash_values(result["state_values"]) == result["state_digest"]


def test_state_tolerance_never_changes_digest_evidence():
    comparison = RoboTwinTaskRuntime.state_comparison(["actor", 1.0], ["actor", 1.0 + 4e-7])
    assert comparison["state_match"] is True
    assert comparison["max_abs_error"] > 0
    assert (
        RoboTwinTaskRuntime.state_comparison(["actor", 1.0], ["actor", 1.01])["state_match"]
        is False
    )
    assert (
        RoboTwinTaskRuntime.state_comparison(["actor", 1.0], ["other", 1.0])["state_match"] is False
    )
    assert RoboTwinTaskRuntime.state_comparison(None, ["actor", 1.0])["state_match"] is None


def test_tuple_joint_legality_cannot_turn_false_into_success():
    from types import SimpleNamespace

    grader = FrozenGrader(
        SimpleNamespace(check_success=lambda: True, planned_joints_legal=lambda: (False, 0.2)),
        sustain_checks=2,
    )
    grader.check(1)
    grader.check(2)
    assert grader.verdict().rt_native.value == "success"
    assert grader.verdict().hb_strict.value == "fail"


def test_replay_does_not_invent_physx_wake_but_preserves_native_repeat():
    from types import SimpleNamespace

    calls = []
    joint = SimpleNamespace(
        get_drive_target=lambda: [0.2],
        get_drive_velocity_target=lambda: [0.0],
        set_drive_target=lambda value: calls.append(("position", value)),
        set_drive_velocity_target=lambda value: calls.append(("velocity", value)),
    )
    entity = SimpleNamespace(
        get_active_joints=lambda: [joint],
        get_qf=lambda: np.array([1.0]),
        set_qf=lambda value: calls.append(("force", value.tolist())),
    )
    RoboTwinTaskRuntime._apply_recorded_control(entity, [0.2], [0.0], np.array([1.0]))
    assert calls == []
    RoboTwinTaskRuntime._apply_recorded_control(entity, [0.2], [0.0], np.array([1.0]), reapply=True)
    assert [kind for kind, _ in calls] == ["position", "velocity", "force"]


def test_recorder_preserves_explicit_control_application_mask(tmp_path):
    from robotwin_worker.instrument import Recorder

    recorder = Recorder(tmp_path, ["joint"], ["robot"])
    for tick, mask in ((1, [1]), (2, [0])):
        recorder.record_tick(
            tick=tick,
            drive_pos=[0.1],
            drive_vel=[0],
            qf=[0],
            qpos=[0.1],
            qvel=[0],
            gripper_val=[1, 1],
            drive_reapply=mask,
        )
    values = read_stream(recorder.write())
    np.testing.assert_array_equal(values["drive_reapply"], [[1], [0]])


def test_native_stream_records_active_api_block_and_restores_nested_context(tmp_path):
    import json
    from types import SimpleNamespace

    runtime = RoboTwinTaskRuntime(".")

    def move(*actions):
        runtime.facade.mark("inside_move")
        runtime.task.scene.step()

    runtime.task = SimpleNamespace(
        scene=SimpleNamespace(step=lambda: None),
        check_success=lambda: False,
        planned_joints_legal=lambda: True,
        open_gripper=lambda arm, pos: (arm, []),
        move=move,
    )
    result = runtime.run_attempt(
        {
            "program": """PROGRAM = {"schema": "fede.program.v1"}
def block_01_move(self):
    self.move(self.open_gripper(ArmTag("left")))
def block_02_hold(self):
    self.delay(1)
""",
            "out_dir": str(tmp_path),
            "settle_ticks": 1,
        }
    )
    assert result["status"] == "valid"
    values = read_stream(result["stream_ref"])
    np.testing.assert_array_equal(values["api_call_id"], ["api-000002", "", ""])
    np.testing.assert_array_equal(values["block_idx"], [1, 2, -1])
    calls = [json.loads(line) for line in (tmp_path / "api_calls.jsonl").read_text().splitlines()]
    assert [row["api"] for row in calls] == ["open_gripper", "move", "mark"]
    assert (calls[1]["tick0"], calls[1]["tick1"]) == (0, 1)
    assert all(row["block_id"] == "block_01_move" for row in calls)
    assert result["marks"] == [{"name": "inside_move", "tick": 0}]
    assert runtime.facade._active_api_call_id == ""
    assert runtime.facade._active_block_idx == -1
