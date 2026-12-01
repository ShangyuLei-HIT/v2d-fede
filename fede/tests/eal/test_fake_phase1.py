from __future__ import annotations

from fede.eal.adapters.fake import FAULTS, FakeAdapter
from fede.eal.replay import build_replay_report
from fede.eal.validate import causal_gate, check_action_alignment, privacy_gate


def _success_actions():
    return [
        {"velocity": [0, 0, 0], "gripper_closed": True, "stage": "grasp"},
        *([{"velocity": [0.25, 0, 0], "gripper_closed": True, "stage": "transport"}] * 4),
        {"velocity": [0, 0, 0], "gripper_closed": False, "stage": "place"},
    ]


def test_fake_success_has_native_pre_post_alignment_and_bitwise_replay():
    adapter = FakeAdapter(seed=7)
    adapter.start_episode({"episode_id": "ep_fake"})
    source = adapter.run_attempt({"attempt_id": "root", "actions": _success_actions()})
    assert source["outcome"] == "first_success"
    assert check_action_alignment(source["actions"])["status"] == "valid"
    replay = adapter.replay({"attempt_id": "cold", "actions": source["actions"]})
    report = build_replay_report(source, replay)
    assert report.status == "pass"
    assert report.physics_digest_match
    assert report.event_match_counts["fn"] == report.event_match_counts["fp"] == 0


def test_fake_failure_checkpoint_and_recovery_child_are_distinct():
    adapter = FakeAdapter(seed=3)
    adapter.start_episode({"episode_id": "ep_branch"})
    failed = adapter.run_attempt({"attempt_id": "root", "failure": "object_drop", "failure_at": 2})
    assert failed["outcome"] == "complete_fail"
    checkpoint = failed["checkpoint"]
    assert checkpoint and checkpoint["restore_mode"] == "replay_prefix"
    child = adapter.run_attempt(
        {
            "attempt_id": "child",
            "attempt_kind": "recovery",
            "checkpoint": checkpoint,
            "actions": _success_actions(),
        }
    )
    assert child["outcome"] == "episode_recovery_success"
    assert child["attempt_id"] != failed["attempt_id"]


def test_fault_matrix_is_closed_and_injection_is_recorded():
    for fault in sorted(FAULTS):
        adapter = FakeAdapter(seed=1)
        adapter.start_episode({"episode_id": f"ep_{fault}"})
        result = adapter.run_attempt({"attempt_id": "a", "failure": fault, "failure_at": 0})
        assert result["injected_failure"]["config"]
        assert result["injected_failure"]["sha256"].startswith("sha256:")
        assert result["status"] in {"valid", "physics_invalid"}


def test_privacy_and_causal_gates_are_explicit():
    assert privacy_gate([])["unauthorized_reads"] == 0
    assert causal_gate([])["violations"] == 0
