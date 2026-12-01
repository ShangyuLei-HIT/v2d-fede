from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from robotwin_worker.executor import BlockExecutor
from robotwin_worker.facade import Facade
from robotwin_worker.task_runtime import RoboTwinTaskRuntime


class _DummyScene:
    def step(self):
        return None


class _DummyRobot:
    def get_left_arm_jointState(self):
        return [0.0]

    def get_right_arm_jointState(self):
        return [0.0]

    def get_left_gripper_val(self):
        return 1.0

    def get_right_gripper_val(self):
        return 1.0


class _DummyTask:
    scene = _DummyScene()
    robot = _DummyRobot()

    def check_success(self):
        return True

from fede.graph import AttemptGraph, GraphError
from fede.store import CampaignStore, ImmutableBundleError
from fede_runtime.contracts import (
    Attempt,
    AttemptKind,
    Checkpoint,
    CheckpointKind,
    Outcome,
    Status,
    Verdict,
    VerdictRecord,
    derive_attempt_outcome,
)
from fede_runtime.fake_world import FakeWorld, four_outcome_fixture
from fede_runtime.gate import check_program
from fede_runtime.monitors import EventMonitor, MonitorConfig
from fede_runtime.stream import NativeActionStream, read_stream, replay_prefix, stream_digest


def _attempt(aid: str, kind: AttemptKind, verdict: Verdict = Verdict.FAIL, **kwargs):
    return Attempt(
        attempt_id=aid,
        episode_id="ep_test",
        attempt_kind=kind,
        status=Status.VALID,
        verdict=VerdictRecord(rt_native=verdict, hb_strict=verdict),
        **kwargs,
    )


def test_outcome_contract_is_closed_and_fixture_covers_all_labels():
    assert {item.value for item in Outcome} == {
        "first_success",
        "episode_recovery_success",
        "correction_still_fail",
        "complete_fail",
    }
    fixture = four_outcome_fixture()
    assert derive_attempt_outcome(fixture["first_success"]) is Outcome.FIRST_SUCCESS
    assert derive_attempt_outcome(fixture["complete_fail"]) is Outcome.COMPLETE_FAIL
    assert derive_attempt_outcome(fixture["episode_recovery_success"]) is Outcome.EPISODE_RECOVERY_SUCCESS
    assert derive_attempt_outcome(fixture["correction_still_fail"]) is Outcome.CORRECTION_STILL_FAIL


def test_graph_rejects_cross_episode_checkpoint_and_wrong_parent():
    root = _attempt("at_root", AttemptKind.INITIAL, end_tick=20)
    graph = AttemptGraph.from_records([root])
    checkpoint = Checkpoint(
        checkpoint_id="cp_1",
        source_attempt_id=root.attempt_id,
        episode_id=root.episode_id,
        kind=CheckpointKind.FAILURE_SETTLED,
        tick=10,
        state_digest="sha256:x",
    )
    graph.add_checkpoint(checkpoint)
    child = _attempt(
        "at_child",
        AttemptKind.RECOVERY,
        parent_attempt_id=root.attempt_id,
        checkpoint_id=checkpoint.checkpoint_id,
        depth=1,
    )
    graph.add_attempt(child)
    graph.validate(max_depth=2)
    with pytest.raises(GraphError):
        graph.add_checkpoint(
            Checkpoint(
                checkpoint_id="cp_bad",
                source_attempt_id=root.attempt_id,
                episode_id="ep_other",
                tick=1,
                state_digest="sha256:y",
            )
        )


def test_store_resumes_incomplete_bundle_but_freezes_finalized_bundle():
    with tempfile.TemporaryDirectory() as temp:
        store = CampaignStore(temp, "campaign")
        attempt = _attempt("at_1", AttemptKind.INITIAL)
        store.begin_attempt(attempt, files={"stdout.txt": "partial"})
        store.begin_attempt(attempt, files={"stderr.txt": "resumed"})
        store.finalize_attempt(attempt.attempt_id, attempt.episode_id)
        with pytest.raises(ImmutableBundleError):
            store.begin_attempt(attempt, files={"stdout.txt": "changed"})
        store.close()


def test_gate_rejects_escape_patterns_and_accepts_program_shape():
    valid = 'PROGRAM = {"schema": "fede.program.v1"}\ndef block_01_ok(self):\n    self.mark("x")\n'
    assert check_program(valid, self_attrs={"mark"}).ok
    for source in (
        "import os\n" + valid,
        'PROGRAM = {"schema": "fede.program.v1"}\ndef block_01_ok(self):\n    return getattr(self, "mark")\n',
        'PROGRAM = {"schema": "fede.program.v1"}\ndef block_01_ok(self):\n    return np.random.rand()\n',
    ):
        assert not check_program(source).ok


def test_stream_prefix_replay_and_digest_detect_mutation():
    stream = NativeActionStream(("joint",), ("arm",))
    for tick in range(4):
        stream.append(
            tick=tick,
            drive_pos=[tick],
            drive_vel=[1],
            qf=[0],
            qpos=[tick],
            qvel=[1],
            gripper_val=[0.1 * tick, 1.0 - 0.1 * tick],
        )
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "stream.npz"
        stream.write(path)
        loaded = read_stream(path)
    prefix = replay_prefix(loaded, 3)
    assert prefix["tick"].tolist() == [0, 1, 2]
    assert prefix["gripper_val"].shape == (3, 2)
    original = stream.digest()
    loaded["qpos"][0, 0] += 0.5
    assert original != stream_digest(loaded)


def test_fake_world_prefix_replay_is_deterministic_and_monitor_detects_drop():
    world = FakeWorld()
    actions = [{"velocity": np.array([0.1, 0.0, 0.0])} for _ in range(3)]
    world.replay(actions)
    snapshot = world.snapshot()
    restored = FakeWorld.restore(snapshot)
    assert restored.digest() == world.digest()
    monitor = EventMonitor(MonitorConfig(table_z=0.0, table_margin=0.01))
    monitor.observe({"tick": 0, "actors": [{"name": "object", "pose": (0, 0, 0.1), "velocity": (0, 0, 0)}]})
    events = monitor.observe(
        {
            "tick": 1,
            "actors": [{"name": "object", "pose": (0, 0, -0.1), "velocity": (0, 0, 0)}],
            "joint_qvel": (0, 0, 0),
        }
    )
    assert any(event.type == "object_off_table" for event in events)

    miss = EventMonitor().observe(
        {
            "tick": 2,
            "actors": [{"name": "object", "pose": (0, 0, 0.1), "velocity": (0, 0, 0)}],
            "gripper_closed": {"object": True},
            "held": {"object": None},
        }
    )
    assert any(event.type == "grasp_miss" for event in miss)


def test_executor_keeps_facade_globals_and_memory_between_blocks():
    source = '''PROGRAM = {"schema": "fede.program.v1"}
def block_01_set(self):
    self.mem["value"] = int(np.array([3])[0])
def block_02_read(self):
    self.mark(str(self.mem["value"]))
'''
    facade = Facade()
    result = BlockExecutor(facade).run(source)
    assert result.ok
    assert facade.mem["value"] == 3
    assert [row["api"] for row in facade.api_calls] == ["mark"]


def test_task_runtime_executes_a_program_through_the_same_facade():
    runtime = RoboTwinTaskRuntime(".")
    runtime.task = _DummyTask()
    runtime.spec = {"seed": 0}
    result = runtime.run_attempt(
        {
            "attempt_id": "at_dummy",
            "program": 'PROGRAM = {"schema": "fede.program.v1"}\n'
            'def block_01_mark(self):\n    self.mark("x")\n',
        }
    )
    assert result["status"] == "valid"
    assert result["verdict"]["hb_strict"] == "success"
