from __future__ import annotations

from robotwin_worker.server import WorkerState
from robotwin_worker.task_runtime import RoboTwinTaskRuntime

from fede_runtime.fake_world import FakeWorker


def _checkpoint(worker: FakeWorker) -> dict:
    worker.world.step([0.2, 0.0, 0.0])
    return worker.world.checkpoint()


def test_fake_recovery_exposes_missing_checkpoint_digest_without_passing_gate():
    worker = FakeWorker()
    worker.start_episode({"task": "fake", "seed": 0})
    checkpoint = _checkpoint(worker)

    result = worker.recover(
        {
            "attempt_id": "child",
            "parent_attempt_id": "parent",
            "checkpoint": checkpoint,
            "recovery_actions": [[0.0, 0.0, 0.0]],
        }
    )

    assert result["status"] == "valid"
    assert result["checkpoint"]["digest_match"] is None
    assert result["checkpoint"]["digest_status"] == "unavailable"
    assert result["recovery"]["verdict"]["hb_strict"] == "success"


def test_fake_recovery_rejects_checkpoint_digest_mismatch():
    worker = FakeWorker()
    worker.start_episode({"task": "fake", "seed": 0})
    checkpoint = _checkpoint(worker)

    result = worker.recover(
        {
            "attempt_id": "child",
            "checkpoint": checkpoint,
            "expected_checkpoint_digest": "sha256:wrong",
            "recovery_actions": [],
        }
    )

    assert result["status"] == "restore_failed"
    assert result["checkpoint"]["digest_match"] is False
    assert result["checkpoint"]["digest_status"] == "mismatch"


def test_fake_recovery_accepts_matching_checkpoint_digest():
    worker = FakeWorker()
    worker.start_episode({"task": "fake", "seed": 0})
    checkpoint = _checkpoint(worker)

    # Restore once to obtain the digest that a separate calibration replay
    # would provide, then require that digest on the recovery branch.
    expected = worker.world.digest()
    result = worker.recover(
        {
            "attempt_id": "child",
            "checkpoint": checkpoint,
            "expected_checkpoint_digest": expected,
            "recovery_actions": [],
        }
    )

    assert result["status"] == "valid"
    assert result["checkpoint"]["digest_match"] is True
    assert result["checkpoint"]["digest_status"] == "match"


def test_worker_state_dispatches_recovery_endpoint_without_simulator():
    state = WorkerState(".", fake=True)
    state.handle({"op": "episode.start", "episode_spec": {"task": "fake", "seed": 0}})
    checkpoint = _checkpoint(state._runtime)

    result = state.handle(
        {
            "op": "attempt.recover",
            "attempt_id": "child",
            "checkpoint": checkpoint,
            "recovery_actions": [],
        }
    )

    assert result["schema"] == "fede.native.recovery.v1"
    assert result["checkpoint"]["digest_status"] == "unavailable"


def test_native_recovery_endpoint_keeps_checkpoint_digest_semantics_explicit(tmp_path):
    runtime = RoboTwinTaskRuntime(".")
    runtime.task = object()
    seen = {}

    def fake_replay(request):
        seen["replay"] = request
        return {
            "status": "valid",
            "checkpoint_state_digest": "sha256:actual",
            "checkpoint_digest_match": None,
            "replayed_ticks": 3,
        }

    def fake_attempt(request):
        seen["attempt"] = request
        return {"status": "valid", "verdict": {"hb_strict": "success"}}

    runtime.replay = fake_replay
    runtime.run_attempt = fake_attempt
    stream_path = tmp_path / "stream.npz"
    stream_path.write_bytes(b"placeholder")
    result = runtime.recover(
        {
            "attempt_id": "child",
            "parent_attempt_id": "parent",
            "stream_ref": str(stream_path),
            "checkpoint_tick": 3,
            "program": 'PROGRAM = {"schema": "fede.program.v1"}',
            "parent_bundle_sha256_before": "sha256:parent",
            "parent_bundle_sha256_after": "sha256:parent",
        }
    )

    assert result["status"] == "valid"
    assert result["checkpoint"]["digest_status"] == "unavailable"
    assert result["parent_bundle_immutable"] is True
    assert seen["replay"]["stop_at_checkpoint"] is True
    assert seen["attempt"]["attempt_kind"] == "recovery"
