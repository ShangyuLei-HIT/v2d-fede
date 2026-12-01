"""Preflight orchestration fixtures; no subprocess or GPU execution is allowed."""
import json

import pytest

from tools.fede import preflight_compact_recording as module


def test_fixed_hold_uses_existing_native_api_without_a_model_or_zero_torques():
    from types import SimpleNamespace
    from fede.eal.offline_cap import _execute
    commands = []
    measured = {"joint_positions": [0.] * 7, "end_effector_pose": {"position": [0., 0., 0.],
        "quaternion_wxyz": [1., 0., 0., 0.], "frame": "world"}}
    api = SimpleNamespace(command=commands.append, get_robot_state=lambda: {"arms": {"left": measured, "right": measured}},
        solve_ik=lambda *args, **kwargs: {"ok": True, "joint_positions": [0.] * 7}, plan_motion=lambda *args, **kwargs: {"ok": True},
        localize_object=lambda *args, **kwargs: {"ok": True})
    _execute(module.PROGRAM, api)
    assert commands == [{"seconds": .2, "base_velocity": [0., 0., 0.]}]


def test_default_cli_only_prepares_inputs(monkeypatch, tmp_path):
    campaign, output = tmp_path / "campaign", tmp_path / "output"
    monkeypatch.setattr(module, "prepare", lambda *args: {
        "campaign": str(campaign), "output": str(output), "jobs": [{}] * 4})
    monkeypatch.setattr(module, "execute", lambda *args: pytest.fail("native dispatch without --execute"))
    assert module.main(["--campaign", str(campaign), "--output", str(output)]) == 0


def test_dispatch_is_fresh_serial_and_never_replays_an_existing_intent(monkeypatch, tmp_path):
    campaign, output = tmp_path / "campaign", tmp_path / "output"
    campaign.mkdir(); output.mkdir()
    jobs = [{"job_id": robot + "__" + label, "robot": robot, "profile": label,
             "scene_manifest": str(tmp_path / "scene.json"),
             "effective_budget": {"provider_calls": 40}, "budget_hash": "fixture_budget",
             "work_order": {"targets": ["fixture"]}, "sorting_history": history,
             "sorting_journal_codec": journal, "episode": {"execution_seed": 1}}
            for robot in module.ROBOTS for label, (history, journal) in module.PROFILES.items()]
    prepared = {"campaign": str(campaign), "output": str(output), "jobs": jobs,
                "program": {"path": str(tmp_path / "fixed.py")}}
    monkeypatch.setattr(module, "verify_prepared", lambda value: None)
    monkeypatch.setattr(module, "source_versions", lambda *args: {"fixture": "same_frozen_version"})
    monkeypatch.setattr(module, "summarize_native", lambda job, *args: {
        "robot": job["robot"], "profile": job["profile"], "native_action_count": 200,
        "action_digest": "same", "recording_bytes": 20 if job["profile"] == "compact" else 100,
        "policy_wall_seconds": 1. if job["profile"] == "compact" else 4.})
    calls = []
    def runner(scene, output, **kwargs):
        calls.append((scene, output, kwargs))
        assert not kwargs["cap_generate"]
        assert "actions" not in kwargs and "policy" not in kwargs
        return {"fixture": True}
    summary = module.execute(prepared, runner=runner)
    assert len(calls) == 4
    assert summary["contributes_to_campaign_success"] is False
    assert summary["native_t1_certified"] is False
    assert all(row["policy_speedup"] == 4. for row in summary["comparisons"])
    with pytest.raises(ValueError, match="replay"):
        module.execute(prepared, runner=lambda *a, **k: pytest.fail("replayed existing intent"))


def test_native_summary_checks_decoded_evidence_and_keeps_task_failure_unscored(tmp_path):
    from test_compact_sorting_certification import _fixture, _seal
    source = _fixture("tiago")
    bundle = _seal(source, tmp_path / "archive")
    native = tmp_path / "native"; native.mkdir()
    for name, value in {"result.json": {}, "budget_policy_start.json": {"setup_wall_seconds": 2.},
                        "budget_policy_end.json": {"policy_wall_seconds": .5}}.items():
        (native / name).write_text(json.dumps(value))
    (native / "native_edges.jsonl").write_text("fixture_only\n")
    job = {"job_id": "fixture", "robot": "pal_tiago_dual", "profile": "compact",
           "expected_native_actions": len(source["actions"])}
    result = {"status": "valid", "bundle": str(bundle),
              "native_execution_verification_status": "passed"}
    summary = module.summarize_native(job, result, native, 3.)
    assert summary["native_action_count"] == 4
    assert summary["native_task_success"] is False
    assert summary["contributes_to_campaign_success"] is False
    assert summary["native_t1_certified"] is False
    with pytest.raises(ValueError, match="counts/completion"):
        module.summarize_native({**job, "expected_native_actions": 200}, result, native, 3.)
